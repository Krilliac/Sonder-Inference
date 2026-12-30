#include "cplm_sidecar.hpp"
#include "ggml.h"
#include "gguf.h"
#include "sonder/backends/llamacpp/llamacpp_backend.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "doctest/doctest.h"

namespace sonder::backends::llamacpp {
namespace {

void AppendLeU16(std::vector<std::uint8_t>& buf, std::uint16_t v) {
    buf.push_back(static_cast<std::uint8_t>(v & 0xFFu));
    buf.push_back(static_cast<std::uint8_t>((v >> 8u) & 0xFFu));
}

void AppendLeU32(std::vector<std::uint8_t>& buf, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) {
        buf.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFu));
    }
}

void AppendLeU64(std::vector<std::uint8_t>& buf, std::uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        buf.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFu));
    }
}

std::uint16_t Fp32ToBf16Test(float f) noexcept {
    std::uint32_t u = std::bit_cast<std::uint32_t>(f);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<std::uint16_t>((u >> 16u) | 0x0040u);
    }
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return static_cast<std::uint16_t>(u >> 16u);
}

std::uint16_t Fp32ToFp16Test(float f) noexcept {
    const std::uint32_t x = std::bit_cast<std::uint32_t>(f);
    const std::uint32_t sign = (x >> 16u) & 0x8000u;
    const std::int32_t exp = static_cast<std::int32_t>((x >> 23u) & 0xFFu) - 127 + 15;
    const std::uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<std::uint16_t>(sign);
        const std::uint32_t m = mant | 0x00800000u;
        const std::uint32_t shift = static_cast<std::uint32_t>(14 - exp);
        return static_cast<std::uint16_t>(sign | (m >> shift));
    }
    if (exp >= 31) {
        return static_cast<std::uint16_t>(sign | 0x7C00u | (mant != 0u ? 0x0200u : 0u));
    }
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10u) | (mant >> 13u));
}

struct SynthTensor {
    std::string name;
    std::string dtype;  // "F32", "BF16", "F16"
    std::vector<std::uint64_t> shape;
    std::vector<float> values;
};

std::vector<std::uint8_t> BuildSafetensorsBuffer(
    const std::vector<std::pair<std::string, std::string>>& meta,
    const std::vector<SynthTensor>& tensors) {
    std::vector<std::uint8_t> payload;
    std::string header = "{";
    bool first = true;
    if (!meta.empty()) {
        header += "\"__metadata__\":{";
        for (std::size_t i = 0; i < meta.size(); ++i) {
            if (i > 0) header += ",";
            header += "\"" + meta[i].first + "\":\"" + meta[i].second + "\"";
        }
        header += "}";
        first = false;
    }
    for (const auto& t : tensors) {
        if (!first) header += ",";
        first = false;
        const std::uint64_t begin = payload.size();
        for (float f : t.values) {
            if (t.dtype == "F32") {
                AppendLeU32(payload, std::bit_cast<std::uint32_t>(f));
            } else if (t.dtype == "BF16") {
                AppendLeU16(payload, Fp32ToBf16Test(f));
            } else if (t.dtype == "F16") {
                AppendLeU16(payload, Fp32ToFp16Test(f));
            }
        }
        const std::uint64_t end = payload.size();
        header += "\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
        for (std::size_t i = 0; i < t.shape.size(); ++i) {
            if (i > 0) header += ",";
            header += std::to_string(t.shape[i]);
        }
        header += "],\"data_offsets\":[" + std::to_string(begin) + "," + std::to_string(end) + "]}";
    }
    header += "}";

    std::vector<std::uint8_t> out;
    out.reserve(8u + header.size() + payload.size());
    AppendLeU64(out, header.size());
    out.insert(out.end(), header.begin(), header.end());
    out.insert(out.end(), payload.begin(), payload.end());
    return out;
}

std::vector<float> MakeVec(std::size_t n, std::mt19937& rng, float scale = 0.25F) {
    std::normal_distribution<float> dist(0.0F, scale);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

std::vector<SynthTensor> MakeMinimalV1Tensors(std::size_t dc, std::size_t d, const std::string& dtype,
                                               std::mt19937& rng) {
    std::vector<float> ones(dc, 1.0F);
    return {
        {"cplm_head.q_sym_proj.weight", dtype, {dc, d}, MakeVec(dc * d, rng)},
        {"cplm_head.k_sym_proj.weight", dtype, {dc, d}, MakeVec(dc * d, rng)},
        {"cplm_head.q_sym_norm.weight", dtype, {dc}, ones},
        {"cplm_head.k_sym_norm.weight", dtype, {dc}, ones},
        {"cplm_head.w_copy_sym", dtype, {d}, MakeVec(d, rng, 0.1F)},
        {"cplm_head.copy_sym_bias", dtype, {}, {0.2F}},
        {"cplm_head.k_sym_sink", dtype, {dc}, MakeVec(dc, rng, 0.1F)},
        {"cplm_head.sink_sym_bias", dtype, {}, {1.0F}},
    };
}

std::vector<std::pair<std::string, std::string>> MakeMeta(std::size_t dc, bool ind, bool pmi,
                                                          bool ugate, bool tilt, bool lex = false,
                                                          std::int32_t bos = 1) {
    return {
        {"format", "pt"},
        {"orrery_cplm_dim", std::to_string(dc)},
        {"orrery_cplm_use_induction", ind ? "1" : "0"},
        {"orrery_cplm_use_pmi_prior", pmi ? "1" : "0"},
        {"orrery_cplm_use_uncertainty_gate", ugate ? "1" : "0"},
        {"orrery_cplm_use_support_tilt", tilt ? "1" : "0"},
        {"orrery_cplm_use_novel_lexical_mem", lex ? "1" : "0"},
        {"orrery_rope_theta", "10000.0"},
        {"orrery_rms_norm_eps", "1e-6"},
        {"orrery_bos_token_id", std::to_string(bos)},
    };
}

CplmHead BuildSynthHead(std::size_t dc, std::size_t d, std::size_t v, bool ind, bool ugate,
                        bool tilt, std::uint32_t seed, std::int32_t bos = 1) {
    std::mt19937 rng(seed);
    CplmConfig cfg{};
    cfg.dim = dc;
    cfg.hidden_size = d;
    cfg.vocab_size = v;
    cfg.use_induction = ind;
    cfg.use_uncertainty_gate = ugate;
    cfg.use_support_tilt = tilt;
    cfg.rope_theta = 10000.0;
    cfg.rms_norm_eps = 1.0e-6F;
    cfg.bos_token_id = bos;

    CplmWeights w{};
    w.q_sym_proj = MakeVec(dc * d, rng);
    w.k_sym_proj = MakeVec(dc * d, rng);
    w.q_sym_norm.assign(dc, 1.0F);
    w.k_sym_norm.assign(dc, 1.0F);
    w.w_copy_sym = MakeVec(d, rng, 0.1F);
    w.copy_sym_bias = ugate ? -1.7F : 1.0F;
    w.k_sym_sink = MakeVec(dc, rng, 0.2F);
    w.sink_sym_bias = 1.0F;
    if (ind) {
        w.q_ind_proj = MakeVec(dc * d, rng);
        w.k_ind_proj = w.q_ind_proj;
        w.q_ind_norm.assign(dc, 1.0F);
        w.k_ind_norm.assign(dc, 1.0F);
        w.w_copy_ind = MakeVec(d, rng, 0.1F);
        w.copy_ind_bias = ugate ? -1.4F : 1.5F;
        w.k_ind_sink = MakeVec(dc, rng, 0.2F);
        w.sink_ind_bias = 3.2F;
        w.sink_ind_len_scale = 1.0F;
        w.ssmax_ind = 0.35F;
        w.sfx_weights[0] = 3.2F;
        w.sfx_weights[1] = 3.6F;
        w.sfx_weights[2] = 4.0F;
        w.raw_recency = -1.0F;
    }
    if (ugate) {
        w.router_gate_prior = MakeVec(kCplmNumGateFeatures * 2u, rng, 0.5F);
        w.router_gate_fc1_w = MakeVec(kCplmGateHiddenDim * kCplmNumGateFeatures, rng, 0.2F);
        w.router_gate_fc1_b = MakeVec(kCplmGateHiddenDim, rng, 0.1F);
        w.router_gate_fc2_w = MakeVec(2u * kCplmGateHiddenDim, rng, 0.2F);
    }
    if (tilt) {
        w.support_tilt_w = MakeVec(kCplmSupportTiltFeatures, rng, 0.3F);
        w.support_tilt_b = 0.15F;
    }
    CplmHead head;
    std::string err;
    REQUIRE_MESSAGE(CplmHead::BuildFromWeights(cfg, std::move(w), head, err), err);
    return head;
}

float SimplexError(const std::vector<float>& lp) {
    double max_lp = lp[0];
    for (float x : lp) {
        if (static_cast<double>(x) > max_lp) max_lp = static_cast<double>(x);
    }
    double sum = 0.0;
    for (float x : lp) {
        sum += std::exp(static_cast<double>(x) - max_lp);
    }
    const double total = std::exp(max_lp + std::log(sum));
    return static_cast<float>(std::abs(total - 1.0));
}

}  // namespace

TEST_CASE("llamacpp cplm sidecar: strict safetensors parser dtypes and fail-closed rejections") {
    constexpr std::size_t kDc = 8;
    constexpr std::size_t kD = 16;
    constexpr std::size_t kV = 32;
    std::mt19937 rng(42);

    // Valid F32, BF16, F16 sidecars all load cleanly.
    for (const char* dtype : {"F32", "BF16", "F16"}) {
        const auto buf = BuildSafetensorsBuffer(MakeMeta(kDc, false, false, false, false),
                                                MakeMinimalV1Tensors(kDc, kD, dtype, rng));
        CplmHead head;
        std::string err;
        CHECK_MESSAGE(CplmHead::LoadFromMemory(buf.data(), buf.size(), kD, kV, head, err),
                      dtype << ": " << err);
        CHECK(head.config().dim == kDc);
        CHECK(head.config().hidden_size == kD);
        CHECK(head.config().vocab_size == kV);
    }

    // Truncated, zero header, oversized header, header past EOF.
    {
        CplmHead head;
        std::string err;
        const std::uint8_t tiny[4] = {1, 2, 3, 4};
        CHECK_FALSE(CplmHead::LoadFromMemory(tiny, sizeof(tiny), kD, kV, head, err));

        std::vector<std::uint8_t> zero_hdr;
        AppendLeU64(zero_hdr, 0u);
        CHECK_FALSE(CplmHead::LoadFromMemory(zero_hdr.data(), zero_hdr.size(), kD, kV, head, err));

        std::vector<std::uint8_t> huge_hdr;
        AppendLeU64(huge_hdr, kMaxCplmHeaderBytes + 1u);
        CHECK_FALSE(CplmHead::LoadFromMemory(huge_hdr.data(), huge_hdr.size(), kD, kV, head, err));

        std::vector<std::uint8_t> past_eof;
        AppendLeU64(past_eof, 100u);
        past_eof.push_back('{');
        CHECK_FALSE(CplmHead::LoadFromMemory(past_eof.data(), past_eof.size(), kD, kV, head, err));
    }

    // Duplicate JSON key rejected.
    {
        const std::string dup = "{\"a\":{\"dtype\":\"F32\",\"shape\":[],\"data_offsets\":[0,4]},"
                                "\"a\":{\"dtype\":\"F32\",\"shape\":[],\"data_offsets\":[0,4]}}";
        std::vector<std::uint8_t> buf;
        AppendLeU64(buf, dup.size());
        buf.insert(buf.end(), dup.begin(), dup.end());
        AppendLeU32(buf, 0u);
        CplmHead head;
        std::string err;
        CHECK_FALSE(CplmHead::LoadFromMemory(buf.data(), buf.size(), kD, kV, head, err));
        CHECK(err.find("duplicate") != std::string::npos);
    }

    // Trailing bytes after JSON header rejected.
    {
        const std::string bad = "{}x";
        std::vector<std::uint8_t> buf;
        AppendLeU64(buf, bad.size());
        buf.insert(buf.end(), bad.begin(), bad.end());
        CplmHead head;
        std::string err;
        CHECK_FALSE(CplmHead::LoadFromMemory(buf.data(), buf.size(), kD, kV, head, err));
    }

    // Non-finite tensor element rejected.
    {
        auto ts = MakeMinimalV1Tensors(kDc, kD, "F32", rng);
        ts[0].values[3] = std::numeric_limits<float>::quiet_NaN();
        const auto buf = BuildSafetensorsBuffer(MakeMeta(kDc, false, false, false, false), ts);
        CplmHead head;
        std::string err;
        CHECK_FALSE(CplmHead::LoadFromMemory(buf.data(), buf.size(), kD, kV, head, err));
        CHECK(err.find("non-finite") != std::string::npos);
    }

    // Unexpected extra tensor (e.g. falsified bigram_log_pmi) rejected fail-closed.
    {
        auto ts = MakeMinimalV1Tensors(kDc, kD, "F32", rng);
        ts.push_back({"cplm_head.bigram_log_pmi", "F32", {4}, {0.0F, 0.0F, 0.0F, 0.0F}});
        const auto buf = BuildSafetensorsBuffer(MakeMeta(kDc, false, false, false, false), ts);
        CplmHead head;
        std::string err;
        CHECK_FALSE(CplmHead::LoadFromMemory(buf.data(), buf.size(), kD, kV, head, err));
        CHECK(err.find("unexpected tensor") != std::string::npos);
    }

    // Missing required tensor rejected.
    {
        auto ts = MakeMinimalV1Tensors(kDc, kD, "F32", rng);
        ts.pop_back();
        const auto buf = BuildSafetensorsBuffer(MakeMeta(kDc, false, false, false, false), ts);
        CplmHead head;
        std::string err;
        CHECK_FALSE(CplmHead::LoadFromMemory(buf.data(), buf.size(), kD, kV, head, err));
    }

    // Shape mismatch vs expected model hidden_size rejected.
    {
        auto ts = MakeMinimalV1Tensors(kDc, kD, "F32", rng);
        const auto buf = BuildSafetensorsBuffer(MakeMeta(kDc, false, false, false, false), ts);
        CplmHead head;
        std::string err;
        CHECK_FALSE(CplmHead::LoadFromMemory(buf.data(), buf.size(), kD + 4u, kV, head, err));
    }

    // Unsupported dtype rejected.
    {
        const std::string bad_dt =
            "{\"cplm_head.copy_sym_bias\":{\"dtype\":\"F64\",\"shape\":[],\"data_offsets\":[0,8]}}";
        std::vector<std::uint8_t> buf;
        AppendLeU64(buf, bad_dt.size());
        buf.insert(buf.end(), bad_dt.begin(), bad_dt.end());
        AppendLeU64(buf, 0u);
        CplmHead head;
        std::string err;
        CHECK_FALSE(CplmHead::LoadFromMemory(buf.data(), buf.size(), kD, kV, head, err));
        CHECK(err.find("unsupported dtype") != std::string::npos);
    }

    // Overlapping tensor byte ranges rejected.
    {
        const std::string ov =
            "{\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]},"
            "\"b\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[4,12]}}";
        std::vector<std::uint8_t> buf;
        AppendLeU64(buf, ov.size());
        buf.insert(buf.end(), ov.begin(), ov.end());
        buf.resize(buf.size() + 12u, 0u);
        CplmHead head;
        std::string err;
        CHECK_FALSE(CplmHead::LoadFromMemory(buf.data(), buf.size(), kD, kV, head, err));
        CHECK(err.find("overlapping") != std::string::npos);
    }

    // Unsupported metadata flags rejected fail-closed.
    {
        auto ts = MakeMinimalV1Tensors(kDc, kD, "F32", rng);
        CplmHead head;
        std::string err;
        const auto lex_buf = BuildSafetensorsBuffer(MakeMeta(kDc, true, false, true, false, true), ts);
        CHECK_FALSE(CplmHead::LoadFromMemory(lex_buf.data(), lex_buf.size(), kD, kV, head, err));
        const auto bad_u_buf = BuildSafetensorsBuffer(MakeMeta(kDc, false, false, true, false), ts);
        CHECK_FALSE(CplmHead::LoadFromMemory(bad_u_buf.data(), bad_u_buf.size(), kD, kV, head, err));
        const auto bad_t_buf = BuildSafetensorsBuffer(MakeMeta(kDc, true, false, false, true), ts);
        CHECK_FALSE(CplmHead::LoadFromMemory(bad_t_buf.data(), bad_t_buf.size(), kD, kV, head, err));
    }

    // DiscoverSidecarPath: missing is clean no-op, directory fails closed, regular file found.
    {
        const auto tmp_dir = std::filesystem::temp_directory_path() / "sonder_cplm_discover_test";
        std::error_code ec;
        std::filesystem::remove_all(tmp_dir, ec);
        std::filesystem::create_directories(tmp_dir, ec);
        const auto model_path = tmp_dir / "tiny.gguf";
        const auto sidecar_path = tmp_dir / "tiny.gguf.cplm.safetensors";
        std::string err;
        CHECK_FALSE(CplmHead::DiscoverSidecarPath(model_path, &err).has_value());
        CHECK(err.empty());

        std::filesystem::create_directories(sidecar_path, ec);
        CHECK_FALSE(CplmHead::DiscoverSidecarPath(model_path, &err).has_value());
        CHECK_FALSE(err.empty());
        std::filesystem::remove_all(sidecar_path, ec);

        {
            std::ofstream ofs(sidecar_path, std::ios::binary);
            ofs << "x";
        }
        const auto found = CplmHead::DiscoverSidecarPath(model_path, &err);
        REQUIRE(found.has_value());
        CHECK(err.empty());
        std::filesystem::remove_all(tmp_dir, ec);
    }
}

TEST_CASE("llamacpp cplm sidecar: exact FP32 parity against PyTorch P7 use_novel_lexical_mem=1 golden") {
    // 1. Self-contained inline PyTorch P7 (`use_novel_lexical_mem=1`) golden so fresh checkouts ALWAYS verify parity.
    {
        constexpr std::size_t kD = 8, kV = 16, kDc = 4, kT = 8, kK = 4;
        constexpr std::int32_t kBos = 1;
        constexpr float kP7_q_sym_proj_weight[] = {-1.80121213e-01F, -8.74278024e-02F, -1.00160792e-01F, -1.45578668e-01F, -1.79735258e-01F, -3.46378118e-01F, -4.47543859e-02F, -7.03607142e-01F, -3.09693426e-01F, 1.04503796e-01F, -4.26173955e-01F, 6.50307298e-01F, 6.74101770e-01F, -3.41725647e-01F, 3.06087613e-01F, 6.38187170e-01F, 3.44987102e-02F, -2.59749919e-01F, 7.01371729e-02F, 1.11406535e-01F, -1.56171873e-01F, -3.34368199e-01F, 2.75333762e-01F, 3.18066478e-01F, -1.86284199e-01F, -5.28698325e-01F, 1.03250600e-01F, 8.15766007e-02F, 5.42066753e-01F, 9.53562781e-02F, -9.41739380e-02F, 5.09898841e-01F};
        constexpr float kP7_k_sym_proj_weight[] = {1.87009946e-01F, -2.15991795e-01F, 4.76166487e-01F, 3.64343703e-01F, 1.35328174e-01F, -1.55085340e-01F, -9.72298801e-01F, -6.57270253e-02F, 1.02574758e-01F, 2.23603249e-02F, 2.63201147e-01F, -8.89811292e-02F, -1.68987736e-01F, -3.80475856e-02F, -2.21154362e-01F, -1.06937900e-01F, -1.28956765e-01F, 4.20409024e-01F, 4.19660121e-01F, -1.25845954e-01F, 4.41120416e-01F, 1.69397652e-01F, 5.37121519e-02F, -9.32522565e-02F, -5.05454898e-01F, -3.06886345e-01F, 6.05155490e-02F, 4.58636791e-01F, 3.35891485e-01F, -3.15765202e-01F, -4.84276086e-01F, -4.74596173e-01F};
        constexpr float kP7_q_sym_norm_weight[] = {1.07240140e+00F, 1.04730034e+00F, 1.16176939e+00F, 1.07277572e+00F};
        constexpr float kP7_k_sym_norm_weight[] = {1.04547358e+00F, 9.81369853e-01F, 1.10681236e+00F, 8.28888834e-01F};
        constexpr float kP7_w_copy_sym[] = {1.93577960e-01F, -3.08772653e-01F, 9.28044245e-02F, -3.27645205e-02F, -3.23117435e-01F, 5.80475479e-02F, -4.25290674e-01F, 5.08021377e-02F};
        constexpr float kP7_copy_sym_bias = -1.70000005e+00F;
        constexpr float kP7_k_sym_sink[] = {-5.45680344e-01F, 1.85605466e-01F, -7.08751500e-01F, 1.99965432e-01F};
        constexpr float kP7_sink_sym_bias = 1.00000000e+00F;
        constexpr float kP7_q_ind_proj_weight[] = {8.81801397e-02F, 3.18596274e-01F, -5.84747978e-02F, -1.54133707e-01F, 1.81601703e-01F, 3.54004145e-01F, -9.31134224e-01F, -5.33710569e-02F, -3.37227315e-01F, 3.11827332e-01F, -4.88666058e-01F, -1.88421220e-01F, -4.04610097e-01F, -4.10091281e-01F, 4.34530556e-01F, -7.45781839e-01F, -8.76178667e-02F, 6.88072026e-01F, -9.52095032e-01F, -7.06674904e-02F, 5.77790976e-01F, -9.41825807e-02F, 4.16464388e-01F, -5.54679185e-02F, 9.26589310e-01F, -5.73595107e-01F, -1.56021640e-01F, 1.76980481e-01F, -2.60621637e-01F, 3.89579207e-01F, 4.35461432e-01F, 5.97528994e-01F};
        constexpr float kP7_k_ind_proj_weight[] = {1.90821752e-01F, 5.45851827e-01F, 2.28147030e-01F, -3.91193986e-01F, 5.78052044e-01F, 4.62324291e-01F, -9.62573942e-03F, -2.74986774e-01F, -1.87167138e-01F, -2.75365919e-01F, 3.34756315e-01F, 3.31927538e-01F, -1.98644966e-01F, -9.65955183e-02F, 1.47306442e-01F, -6.19358346e-02F, 2.57391542e-01F, 1.51791096e-01F, -1.56412721e-01F, 5.91769993e-01F, 8.12591687e-02F, -6.92901552e-01F, -1.01536110e-01F, 1.94214970e-01F, 2.12701447e-02F, -1.15560628e-02F, 3.52513418e-02F, 2.64559567e-01F, 1.06531024e-01F, -7.15764165e-02F, -2.92020887e-01F, -1.50834411e-01F};
        constexpr float kP7_q_ind_norm_weight[] = {8.63227367e-01F, 1.17955208e+00F, 1.04436517e+00F, 9.74399269e-01F};
        constexpr float kP7_k_ind_norm_weight[] = {9.37297881e-01F, 9.00506616e-01F, 1.21624291e+00F, 1.15320611e+00F};
        constexpr float kP7_w_copy_ind[] = {2.57173777e-01F, 2.18567654e-01F, -1.62069499e-01F, -1.13844745e-01F, 6.82670712e-01F, -6.08127005e-02F, -2.09520265e-01F, -1.56254143e-01F};
        constexpr float kP7_copy_ind_bias = -1.39999998e+00F;
        constexpr float kP7_k_ind_sink[] = {-1.88160375e-01F, 5.17614067e-01F, 2.58816272e-01F, -4.01371717e-01F};
        constexpr float kP7_sink_ind_bias = 3.20000005e+00F;
        constexpr float kP7_sink_ind_len_scale = 1.00000000e+00F;
        constexpr float kP7_ssmax_ind = 3.49999994e-01F;
        constexpr float kP7_sfx_weights[] = {3.20000005e+00F, 3.59999990e+00F, 4.00000000e+00F};
        constexpr float kP7_raw_recency = -1.00000000e+00F;
        constexpr float kP7_router_gate_prior[] = {1.54999995e+00F, 1.04999995e+00F, 1.14999998e+00F, 8.50000024e-01F, 7.50000000e-01F, 5.50000012e-01F, 8.00000012e-01F, -1.50000006e-01F, 8.99999976e-01F, -1.50000006e-01F, -5.00000000e-01F, 2.34999990e+00F, 5.00000000e-01F, 3.00000012e-01F, -2.20000005e+00F, -3.50000000e+00F, 8.50000024e-01F, 1.25000000e+00F, -4.00000006e-01F, 1.14999998e+00F};
        constexpr float kP7_router_gate_fc1_weight[] = {-2.48525187e-01F, 3.12433869e-01F, -3.32673401e-01F, 3.02141160e-01F, -9.11575928e-02F, 2.25467995e-01F, -6.26364574e-02F, 2.91831523e-01F, -1.70392618e-01F, 1.02337770e-01F, 1.47187948e-01F, 2.56757110e-01F, -2.83439338e-01F, 2.66252942e-02F, -1.22747816e-01F, -3.07585895e-01F, -8.50684419e-02F, -1.82629451e-01F, -2.41942987e-01F, -1.92537680e-01F, -9.46607515e-02F, 2.94150651e-01F, 3.78564708e-02F, -1.58689812e-01F, -5.09039238e-02F, -4.80353802e-01F, -1.10588484e-01F, -1.25097618e-01F, 3.84802669e-02F, -3.12424544e-02F, -3.38338464e-01F, -1.09878853e-01F, -3.39051694e-01F, -2.70651072e-01F, 8.95272121e-02F, 2.96115488e-01F, -2.78447624e-02F, -3.90408516e-01F, 1.86690077e-01F, 1.81297868e-01F, -2.54450049e-02F, 9.37909558e-02F, -3.70823890e-01F, 3.32871199e-01F, 3.37951839e-01F, -7.45109469e-02F, -4.31144871e-02F, 1.83732390e-01F, -2.31420472e-01F, 8.33946690e-02F, 1.81926474e-01F, 1.03639357e-01F, -1.74477119e-02F, 2.03051209e-01F, -1.90879889e-02F, 6.17268346e-02F, -1.22265570e-01F, 2.00221613e-02F, 7.52943978e-02F, -3.80086377e-02F, -2.41096422e-01F, -5.08906059e-02F, -2.03511268e-01F, -8.08504671e-02F, 2.37920091e-01F, -8.46278213e-04F, 3.16176414e-02F, -6.84211254e-02F, 1.25619665e-01F, 8.82097799e-03F, -3.45719978e-02F, -6.13766909e-02F, 8.55544731e-02F, 5.39563298e-02F, 3.01140994e-01F, 9.21169594e-02F, -1.24583401e-01F, 6.29487634e-02F, 3.73281166e-02F, -2.96459317e-01F, -1.23373702e-01F, 1.34241834e-01F, -2.26334020e-01F, 2.67819405e-01F, -2.43092209e-01F, 1.14805698e-01F, -2.78440654e-01F, 2.44176149e-01F, 2.69025058e-01F, -4.41369921e-01F, -1.63233832e-01F, -2.09684893e-01F, 1.43799827e-01F, 6.18815422e-02F, -1.22432165e-01F, -8.36795848e-03F, -7.97171518e-02F, -2.76582781e-02F, 6.88320324e-02F, 3.40437070e-02F, -4.29080009e-01F, 8.14428553e-04F, 1.23295128e-01F, -1.63082525e-01F, -1.24003746e-01F, 7.21950158e-02F, 9.79552791e-02F, 5.34634404e-02F, 1.82362005e-01F, 4.70997766e-02F, 2.19469175e-01F, 3.87085170e-01F, 1.69179186e-01F, 3.06900271e-04F, 1.12930670e-01F, 4.90819998e-02F, -1.18703522e-01F, -4.45444509e-02F, -1.55873507e-01F, 2.12253213e-01F, -9.19050276e-02F, 1.55091554e-01F, -4.47097346e-02F, 6.23130612e-02F, -1.47717400e-02F, 9.68750119e-02F, -2.18519196e-01F, 7.72781223e-02F, 2.83993483e-02F, -1.10748127e-01F, -1.58519950e-02F, 1.96455251e-02F, -2.30802428e-02F, -7.18509629e-02F, 1.32773608e-01F, 1.29933180e-02F, 2.46286303e-01F, -5.19499891e-02F, 9.16559994e-02F, 1.18569456e-01F, 2.79733270e-01F, 6.26641929e-01F, -7.03899935e-03F, -3.18621635e-01F, 1.77684739e-01F, 3.17632973e-01F, -7.94051662e-02F, -2.93131381e-01F, 1.14715077e-01F, -6.35415241e-02F, -2.37493783e-01F, 4.16929200e-02F, -4.15293239e-02F, 6.06376529e-02F, -1.36790186e-01F, 6.90294132e-02F, -2.07204685e-01F, 1.72008917e-01F, -1.06491439e-01F, -6.00180328e-02F};
        constexpr float kP7_router_gate_fc1_bias[] = {-1.37749523e-01F, 7.83837065e-02F, -4.70102541e-02F, -2.75909938e-02F, 2.57775873e-01F, -3.39894325e-01F, 4.03811745e-02F, 4.58069183e-02F, -1.34143695e-01F, -3.98232788e-01F, -2.24152654e-02F, 3.07801098e-01F, -3.67297590e-01F, -1.66845858e-01F, -8.20267573e-02F, 2.10414961e-01F};
        constexpr float kP7_router_gate_fc2_weight[] = {-1.61914676e-01F, 2.64038648e-02F, -2.12793633e-01F, 2.83754289e-01F, -2.95465253e-03F, 1.14631662e-02F, -4.33947146e-01F, 1.43535540e-01F, -2.99320128e-02F, 1.95939347e-01F, -1.11731134e-01F, 2.25749657e-01F, -7.05983192e-02F, 2.61328965e-01F, -4.33471426e-02F, -1.98103592e-01F, -5.91466784e-01F, -2.89834470e-01F, 8.19627568e-02F, 4.74183470e-01F, -1.02831878e-01F, -1.65063247e-01F, 3.61965656e-01F, 3.26034009e-01F, -2.18645886e-01F, 1.12885825e-01F, 4.66523953e-02F, -6.88046739e-02F, -2.88330406e-01F, 9.35223326e-02F, 4.10872072e-01F, 5.29507175e-02F};
        constexpr float kP7_unigram_log_prior[] = {-5.19466162e-01F, -2.20604017e-01F, -4.79332238e-01F, -8.45381379e-01F, -5.33743143e-01F, -2.40953818e-01F, 2.27985755e-01F, 2.45622829e-01F, -4.32634801e-01F, -6.61145568e-01F, -4.44949955e-01F, 6.01672471e-01F, 2.32321918e-01F, -4.65625226e-01F, -5.69210708e-01F, -8.79800618e-01F};
        constexpr float kP7_prior_scale = 6.49999976e-01F;
        constexpr float kP7_lm_delta_bias[] = {1.21523775e-01F, -2.25082427e-01F, -1.20053507e-01F, 1.61840200e-01F, -1.85779229e-01F, -8.05655941e-02F, 1.48449004e-01F, 3.58599871e-02F, -6.50677308e-02F, -8.22158679e-02F, -6.44998327e-02F, 1.89810321e-02F, -9.26062290e-04F, 2.44567201e-01F, 1.99888557e-01F, 3.61412093e-02F};
        constexpr float kP7_support_tilt_proj_weight[] = {-4.53468353e-01F, 4.89197820e-01F, -9.38115865e-02F, -4.96086270e-01F, 4.32789892e-01F, -3.16728592e-01F, 2.07098842e-01F, 2.44866639e-01F, -6.75543308e-01F, 3.89936328e-01F, 1.08339019e-01F, 2.60875642e-01F};
        constexpr float kP7_support_tilt_proj_bias = -9.18080211e-02F;
        constexpr float kP7_novel_lex_gate_proj_weight[] = {8.51179846e-03F, 7.48567700e-01F, -2.90463120e-01F, 9.20763731e-01F, -2.59620905e-01F, 5.70440233e-01F, 6.60555840e-01F, 1.02516316e-01F, 3.53563130e-01F, 5.66628754e-01F, 3.64123285e-02F, -2.20972434e-01F, -2.49557737e-02F, 8.39011490e-01F};
        constexpr float kP7_novel_lex_gate_proj_bias = 3.20000005e+00F;
        constexpr float kP7_lex_uni_cnts[] = {5.00000000e+00F, 3.00000000e+00F, 2.00000000e+00F, 0.00000000e+00F, 4.00000000e+00F, 1.00000000e+00F, 0.00000000e+00F, 0.00000000e+00F, 6.00000000e+00F, 2.00000000e+00F, 1.50000000e+00F, 5.00000000e-01F, 3.00000000e+00F, 2.00000000e+00F, 1.00000000e+00F, 0.00000000e+00F, 2.00000000e+00F, 1.00000000e+00F, 4.00000000e+00F, 3.00000000e+00F};
        constexpr float kP7_lex_bi_cnts[] = {4.00000000e+00F, 2.00000000e+00F, 1.00000000e+00F, 0.00000000e+00F, 7.00000000e+00F, 3.00000000e+00F, 0.00000000e+00F, 0.00000000e+00F, 5.00000000e+00F, 2.50000000e+00F, 1.50000000e+00F, 9.00000000e+00F};
        constexpr std::int64_t kP7_lex_uni_keys[] = {1LL, 2LL, 3LL, 5LL, 7LL};
        constexpr std::int64_t kP7_lex_bi_keys[] = {4294967299LL, 12884901893LL, 12884901895LL};
        constexpr std::int32_t kP7_lex_uni_ids[] = {3, 8, 9, 16, 10, 11, 16, 16, 5, 12, 12, 13, 14, 6, 15, 16, 8, 9, 10, 11};
        constexpr std::int32_t kP7_lex_bi_ids[] = {13, 14, 3, 16, 6, 15, 16, 16, 9, 10, 10, 1};
        constexpr std::int32_t kP7_tokens[] = {1, 3, 5, 6, 1, 3, 7, 2};
        constexpr float kP7_h[] = {1.07054114e+00F, -4.02223617e-01F, 2.20713452e-01F, -1.32267937e-01F, -2.50321895e-01F, -8.39198232e-02F, -3.62543702e-01F, -1.00830960e+00F, -5.18488586e-01F, -5.20405829e-01F, 3.81239384e-01F, -1.07352212e-01F, 6.84983134e-01F, -7.01715052e-02F, -3.86147827e-01F, 3.64211053e-01F, -1.15385675e+00F, -4.75646973e-01F, -1.60959452e-01F, -1.27401710e+00F, -1.25203319e-02F, -3.43883306e-01F, -7.06849337e-01F, 5.13576090e-01F, 4.14876193e-01F, -8.41306925e-01F, -1.84635788e-01F, 3.99665713e-01F, -7.03736186e-01F, 9.46886688e-02F, -2.52154499e-01F, -1.57772511e-01F, 4.99723941e-01F, 9.49600220e-01F, -1.99316531e-01F, -9.58699346e-01F, 4.54746485e-01F, -1.38483596e+00F, -5.32980300e-02F, 2.59047061e-01F, -7.95868397e-01F, 1.69373453e-02F, 3.52674514e-01F, -4.14522469e-01F, -5.55998683e-01F, 3.04069251e-01F, -1.87476024e-01F, 6.59322858e-01F, 2.32214883e-01F, -6.85732961e-01F, -5.29623687e-01F, -7.69584253e-02F, 2.22523913e-01F, 5.01822531e-01F, -7.54512727e-01F, -4.66482580e-01F, 1.09000742e+00F, 2.00297296e-01F, 7.90510118e-01F, 4.22332793e-01F, -1.25710225e+00F, 2.45475903e-01F, 1.14366688e-01F, -7.25306153e-01F};
        constexpr float kP7_raw_logits[] = {6.18860960e-01F, 7.32662916e-01F, 6.65645719e-01F, 3.29443067e-01F, 1.32707089e-01F, -1.24177802e+00F, -2.02372223e-01F, 7.74100006e-01F, 2.49702930e-01F, 1.28495693e+00F, 1.43788844e-01F, -1.19730377e+00F, 9.63485658e-01F, 5.52049935e-01F, 7.96864554e-02F, -4.39822614e-01F, -7.48476863e-01F, 1.99375719e-01F, -4.86171156e-01F, 4.42448929e-02F, -3.16568375e-01F, 6.23280942e-01F, 1.51130810e-01F, 1.44477770e-01F, 6.54964268e-01F, -8.96218047e-02F, -2.98082113e-01F, 9.06047344e-01F, 2.70634219e-02F, 6.37798756e-02F, 9.97309685e-02F, 1.00157118e+00F, -1.08217704e+00F, -2.82057315e-01F, -1.00342476e+00F, -3.61647010e-01F, 2.30593815e-01F, -2.70603865e-01F, 1.05014861e+00F, -7.69302011e-01F, 1.09272170e+00F, -8.38534951e-01F, -1.17292953e+00F, 1.34699321e+00F, 2.77641654e-01F, -2.49552667e-01F, 3.91180336e-01F, 1.02660966e+00F, 7.08998978e-01F, 2.90137798e-01F, 1.08930266e+00F, -1.53657854e-01F, -6.28610969e-01F, -6.78293467e-01F, -2.98490793e-01F, 4.74630564e-01F, -4.70488280e-01F, 8.08166265e-01F, 3.87703121e-01F, -1.02848899e+00F, 5.37126303e-01F, 3.76337230e-01F, 4.46309686e-01F, -2.66155481e-01F, 2.07509696e-01F, -2.36442864e-01F, -6.22856796e-01F, -2.23207727e-01F, 1.19171822e+00F, 9.02907029e-02F, 7.56986856e-01F, -1.55705333e-01F, 9.81064558e-01F, -2.14830115e-01F, -7.64235079e-01F, 1.08753121e+00F, 4.50499952e-01F, -1.85492218e-01F, -1.69822767e-01F, 1.19993842e+00F, -7.51909137e-01F, -4.85256642e-01F, -3.20851564e-01F, -2.90769488e-01F, 1.13840684e-01F, -2.24323124e-01F, 4.32817966e-01F, -5.56535244e-01F, 5.84555566e-02F, -6.61027908e-01F, 8.78390148e-02F, 4.05510724e-01F, -5.89367211e-01F, 1.81687072e-01F, 2.92625397e-01F, -4.74126548e-01F, 6.34702146e-02F, 4.78010058e-01F, -2.80171722e-01F, 1.63876161e-01F, -4.54928204e-02F, -9.40537214e-01F, 2.11266384e-01F, 6.38917610e-02F, 5.70243299e-01F, 5.80506146e-01F, -8.85420293e-02F, -3.22168410e-01F, 7.01099098e-01F, -1.42594472e-01F, 9.58999693e-02F, 1.88427314e-01F, 8.25008690e-01F, 2.73933172e-01F, 1.41244960e+00F, 1.20807976e-01F, 1.75568953e-01F, -1.38483155e+00F, -5.68913043e-01F, 8.50115538e-01F, -7.86339581e-01F, 1.16529393e+00F, 1.10899556e+00F, -2.03043509e+00F, 9.45726037e-02F, 1.13820386e+00F, 1.95321262e-01F, -1.98004496e+00F};
        constexpr float kP7_lm_w_mean[] = {1.31967038e-01F, -7.60561451e-02F, 6.72122687e-02F, 7.33056813e-02F, 8.03198889e-02F, -1.82864845e-01F, -1.59272462e-01F, 1.45058725e-02F};
        constexpr float kP7_ref_lp[] = {-2.76275396e+00F, -3.17704582e+00F, -2.93145943e+00F, -2.07571840e+00F, -3.56549072e+00F, -4.64444876e+00F, -3.07121801e+00F, -2.19587088e+00F, -2.41123390e+00F, -2.07413244e+00F, -3.37541389e+00F, -3.95272112e+00F, -2.05191660e+00F, -2.67152476e+00F, -3.25589752e+00F, -4.14103699e+00F, -4.03709793e+00F, -3.31558681e+00F, -3.99028230e+00F, -3.20033717e+00F, -3.92177224e+00F, -2.68639636e+00F, -2.62472105e+00F, -2.73249936e+00F, -2.76380801e+00F, -3.67407393e+00F, -3.72429109e+00F, -1.75637650e+00F, -2.89534545e+00F, -1.88744211e+00F, -2.34754443e+00F, -2.60664964e+00F, -4.79341316e+00F, -3.76470041e+00F, -4.93015099e+00F, -2.26570368e+00F, -3.79722595e+00F, -2.32877541e+00F, -1.37831259e+00F, -4.06889439e+00F, -2.74866629e+00F, -4.84560251e+00F, -5.02175379e+00F, -1.73804629e+00F, -3.06738234e+00F, -3.80274916e+00F, -3.27402544e+00F, -2.22958779e+00F, -2.30268288e+00F, -3.45432281e+00F, -2.13786936e+00F, -3.51129198e+00F, -3.95687628e+00F, -3.73647976e+00F, -3.22522545e+00F, -2.12540722e+00F, -3.61232138e+00F, -2.49934673e+00F, -2.76156712e+00F, -3.41397381e+00F, -2.10834312e+00F, -2.47730446e+00F, -2.51934147e+00F, -3.59743738e+00F, -3.33698702e+00F, -3.78688049e+00F, -4.38284349e+00F, -2.02967596e+00F, -2.66936159e+00F, -3.47526264e+00F, -2.27474117e+00F, -3.28855801e+00F, -2.00405884e+00F, -2.77902985e+00F, -4.44632006e+00F, -1.83076847e+00F, -2.72778463e+00F, -3.57194901e+00F, -3.66828871e+00F, -2.66415834e+00F, -3.65370750e+00F, -4.04871273e+00F, -3.43814039e+00F, -3.83810377e+00F, -3.10454082e+00F, -3.14717770e+00F, -1.95621133e+00F, -3.04668951e+00F, -2.97349405e+00F, -3.85865736e+00F, -2.95154762e+00F, -1.87009025e+00F, -3.12495327e+00F, -1.83082664e+00F, -2.13174319e+00F, -3.69552469e+00F, -3.99294257e+00F, -2.30814433e+00F, -4.55207443e+00F, -3.18697286e+00F, -4.41848803e+00F, -5.01800585e+00F, -3.33237720e+00F, -8.33584309e-01F, -3.61632037e+00F, -2.23486590e+00F, -2.51326847e+00F, -3.75238347e+00F, -2.98910117e+00F, -4.04096699e+00F, -3.91448188e+00F, -4.18758488e+00F, -2.95600200e+00F, -1.86142385e+00F, -2.23715711e+00F, -2.16860318e+00F, -3.92202544e+00F, -5.18689871e+00F, -3.83715510e+00F, -2.39134693e+00F, -4.69750166e+00F, -2.91154790e+00F, -1.70101941e+00F, -3.31964517e+00F, -3.32022595e+00F, -2.48476672e+00F, -3.53965878e+00F, -6.08065605e+00F};
        constexpr float kP7_ref_gate[] = {1.21964095e-02F, 3.80413420e-02F, 1.86788470e-01F, 5.40523715e-02F, 1.05041601e-02F, 1.02725038e-02F, 5.00183284e-01F, 3.16013068e-01F};

        auto vf = [](const auto& arr) { return std::vector<float>(std::begin(arr), std::end(arr)); };
        auto vi64 = [](const auto& arr) { return std::vector<std::int64_t>(std::begin(arr), std::end(arr)); };
        auto vi32 = [](const auto& arr) { return std::vector<std::int32_t>(std::begin(arr), std::end(arr)); };
        CplmConfig cfg{};
        cfg.dim = kDc;
        cfg.hidden_size = kD;
        cfg.vocab_size = kV;
        cfg.lexical_top_k = kK;
        cfg.use_induction = true;
        cfg.use_pmi_prior = true;
        cfg.use_uncertainty_gate = true;
        cfg.use_support_tilt = true;
        cfg.use_novel_lexical_mem = true;
        cfg.rope_theta = 10000.0;
        cfg.rms_norm_eps = 1.0e-6F;
        cfg.bos_token_id = kBos;

        CplmWeights w{};
        w.q_sym_proj = vf(kP7_q_sym_proj_weight);
        w.k_sym_proj = vf(kP7_k_sym_proj_weight);
        w.q_sym_norm = vf(kP7_q_sym_norm_weight);
        w.k_sym_norm = vf(kP7_k_sym_norm_weight);
        w.w_copy_sym = vf(kP7_w_copy_sym);
        w.copy_sym_bias = kP7_copy_sym_bias;
        w.k_sym_sink = vf(kP7_k_sym_sink);
        w.sink_sym_bias = kP7_sink_sym_bias;
        w.q_ind_proj = vf(kP7_q_ind_proj_weight);
        w.k_ind_proj = vf(kP7_k_ind_proj_weight);
        w.q_ind_norm = vf(kP7_q_ind_norm_weight);
        w.k_ind_norm = vf(kP7_k_ind_norm_weight);
        w.w_copy_ind = vf(kP7_w_copy_ind);
        w.copy_ind_bias = kP7_copy_ind_bias;
        w.k_ind_sink = vf(kP7_k_ind_sink);
        w.sink_ind_bias = kP7_sink_ind_bias;
        w.sink_ind_len_scale = kP7_sink_ind_len_scale;
        w.ssmax_ind = kP7_ssmax_ind;
        w.sfx_weights[0] = kP7_sfx_weights[0];
        w.sfx_weights[1] = kP7_sfx_weights[1];
        w.sfx_weights[2] = kP7_sfx_weights[2];
        w.raw_recency = kP7_raw_recency;
        w.router_gate_prior = vf(kP7_router_gate_prior);
        w.router_gate_fc1_w = vf(kP7_router_gate_fc1_weight);
        w.router_gate_fc1_b = vf(kP7_router_gate_fc1_bias);
        w.router_gate_fc2_w = vf(kP7_router_gate_fc2_weight);
        w.unigram_log_prior = vf(kP7_unigram_log_prior);
        w.prior_scale = kP7_prior_scale;
        w.lm_delta_bias = vf(kP7_lm_delta_bias);
        w.support_tilt_w = vf(kP7_support_tilt_proj_weight);
        w.support_tilt_b = kP7_support_tilt_proj_bias;
        w.novel_lex_gate_w = vf(kP7_novel_lex_gate_proj_weight);
        w.novel_lex_gate_b = kP7_novel_lex_gate_proj_bias;
        w.lex_uni_keys = vi64(kP7_lex_uni_keys);
        w.lex_uni_ids = vi32(kP7_lex_uni_ids);
        w.lex_uni_cnts = vf(kP7_lex_uni_cnts);
        w.lex_bi_keys = vi64(kP7_lex_bi_keys);
        w.lex_bi_ids = vi32(kP7_lex_bi_ids);
        w.lex_bi_cnts = vf(kP7_lex_bi_cnts);

        CplmHead head;
        std::string err;
        REQUIRE_MESSAGE(CplmHead::BuildFromWeights(cfg, std::move(w), head, err), err);
        CplmSession session;
        session.Init(&head);
        CplmWorkspace ws;
        std::vector<float> out_lp(kV);
        float max_lp_err = 0.0F, max_gate_err = 0.0F, max_simplex_err = 0.0F, max_alpha = 0.0F;
        for (std::size_t step = 0; step < kT; ++step) {
            CplmScoreResult res{};
            REQUIRE_MESSAGE(head.Score(session, ws, kP7_h + step * kD, kP7_tokens[step],
                                       kP7_raw_logits + step * kV, kP7_lm_w_mean, 0.0F,
                                       out_lp.data(), res, true, &err),
                            err);
            max_simplex_err = std::max(max_simplex_err, SimplexError(out_lp));
            max_gate_err = std::max(max_gate_err, std::abs(res.copy_gate - kP7_ref_gate[step]));
            max_alpha = std::max(max_alpha, res.novel_lex_alpha);
            for (std::size_t v = 0; v < kV; ++v) {
                max_lp_err = std::max(max_lp_err, std::abs(out_lp[v] - kP7_ref_lp[step * kV + v]));
            }
        }
        std::cout << "[CPLM-P7-INLINE-PARITY] max_simplex_err=" << max_simplex_err
                  << " max_lp_err=" << max_lp_err
                  << " max_gate_err=" << max_gate_err
                  << " max_novel_lex_alpha=" << max_alpha << "\n";
        CHECK(max_simplex_err < 1.0e-5F);
        CHECK(max_lp_err < 1.0e-5F);
        CHECK(max_gate_err < 1.0e-5F);
        CHECK(max_alpha > 0.01F);
    }

    // 2. Also verify the serialized safetensors round-trip when external golden files exist.
    const std::filesystem::path golden_dir = SONDER_CPLM_GOLDEN_DIR;
    const auto st_path = golden_dir / "p7_novel_lex.cplm.safetensors";
    const auto bin_path = golden_dir / "p7_novel_lex.bin";
    if (!std::filesystem::exists(st_path) || !std::filesystem::exists(bin_path)) {
        return;
    }

    std::ifstream bf(bin_path, std::ios::binary);
    REQUIRE(bf.is_open());
    std::int32_t hdr[6]{};
    REQUIRE(bf.read(reinterpret_cast<char*>(hdr), sizeof(hdr)).good());
    const std::size_t kD = static_cast<std::size_t>(hdr[0]);
    const std::size_t kV = static_cast<std::size_t>(hdr[1]);
    const std::size_t kT = static_cast<std::size_t>(hdr[3]);

    std::vector<std::int32_t> tokens(kT);
    std::vector<float> h(kT * kD), raw_logits(kT * kV), lm_w_mean(kD), ref_lp(kT * kV), ref_gate(kT);
    REQUIRE(bf.read(reinterpret_cast<char*>(tokens.data()), static_cast<std::streamsize>(tokens.size() * 4u)).good());
    REQUIRE(bf.read(reinterpret_cast<char*>(h.data()), static_cast<std::streamsize>(h.size() * 4u)).good());
    REQUIRE(bf.read(reinterpret_cast<char*>(raw_logits.data()), static_cast<std::streamsize>(raw_logits.size() * 4u)).good());
    REQUIRE(bf.read(reinterpret_cast<char*>(lm_w_mean.data()), static_cast<std::streamsize>(lm_w_mean.size() * 4u)).good());
    REQUIRE(bf.read(reinterpret_cast<char*>(ref_lp.data()), static_cast<std::streamsize>(ref_lp.size() * 4u)).good());
    REQUIRE(bf.read(reinterpret_cast<char*>(ref_gate.data()), static_cast<std::streamsize>(ref_gate.size() * 4u)).good());

    CplmHead head;
    std::string err;
    REQUIRE_MESSAGE(CplmHead::LoadFromSafetensors(st_path, kD, kV, head, err), err);
    CHECK(head.config().use_novel_lexical_mem);
    CHECK(head.config().use_support_tilt);
    CHECK(head.config().lexical_top_k == static_cast<std::size_t>(hdr[5]));

    CplmSession session;
    session.Init(&head);
    CplmWorkspace ws;
    std::vector<float> out_lp(kV);
    float max_lp_err = 0.0F;
    float max_gate_err = 0.0F;
    float max_simplex_err = 0.0F;
    float max_alpha = 0.0F;
    for (std::size_t step = 0; step < kT; ++step) {
        CplmScoreResult res{};
        REQUIRE_MESSAGE(head.Score(session, ws, h.data() + step * kD, tokens[step],
                                   raw_logits.data() + step * kV, lm_w_mean.data(), 0.0F,
                                   out_lp.data(), res, true, &err),
                        err);
        max_simplex_err = std::max(max_simplex_err, SimplexError(out_lp));
        max_gate_err = std::max(max_gate_err, std::abs(res.copy_gate - ref_gate[step]));
        max_alpha = std::max(max_alpha, res.novel_lex_alpha);
        for (std::size_t v = 0; v < kV; ++v) {
            max_lp_err = std::max(max_lp_err, std::abs(out_lp[v] - ref_lp[step * kV + v]));
        }
    }
    std::cout << "[CPLM-P7-PARITY] max_simplex_err=" << max_simplex_err
              << " max_lp_err=" << max_lp_err
              << " max_gate_err=" << max_gate_err
              << " max_novel_lex_alpha=" << max_alpha << "\n";
    CHECK(max_simplex_err < 1.0e-5F);
    CHECK(max_lp_err < 1.0e-5F);
    CHECK(max_gate_err < 1.0e-5F);
    CHECK(max_alpha > 0.01F);
}

TEST_CASE("llamacpp cplm sidecar: exact FP32 parity against PyTorch Orrery CPLMPointerHead fixtures") {
    // 1. Self-contained inline PyTorch CPLMPointerHead v2_ugate_pmi_tilt golden
    //    (D=8, V=12, dc=4, T=6, bos=1, seed=909) so fresh CI checkouts ALWAYS verify exact parity.
    {
        constexpr std::size_t kD = 8;
        constexpr std::size_t kV = 12;
        constexpr std::size_t kDc = 4;
        constexpr std::size_t kT = 6;
        constexpr std::int32_t kBos = 1;
        constexpr float kG_w_copy_sym[] = {4.48540151e-01F, -2.79055655e-01F, -1.52522564e-01F, -7.51729608e-02F, -1.82490259e-01F, -8.39183480e-02F, -1.23671353e-01F, 2.08584413e-01F};
        constexpr float kG_copy_sym_bias = -1.70000005e+00F;
        constexpr float kG_k_sym_sink[] = {-1.57742202e-01F, -2.38068685e-01F, -1.40548110e-01F, -3.33957314e-01F};
        constexpr float kG_sink_sym_bias = 1.00000000e+00F;
        constexpr float kG_w_copy_ind[] = {-9.33943838e-02F, 3.13161686e-02F, 2.58653492e-01F, 2.40237117e-01F, 1.87712893e-01F, -2.40204945e-01F, 2.07246557e-01F, 1.17991865e-01F};
        constexpr float kG_copy_ind_bias = -1.39999998e+00F;
        constexpr float kG_k_ind_sink[] = {-6.29767656e-01F, -3.71504948e-02F, 1.57919660e-01F, 1.74033746e-01F};
        constexpr float kG_sink_ind_bias = 3.20000005e+00F;
        constexpr float kG_sink_ind_len_scale = 1.00000000e+00F;
        constexpr float kG_ssmax_ind = 3.49999994e-01F;
        constexpr float kG_sfx_weights[] = {3.20000005e+00F, 3.59999990e+00F, 4.00000000e+00F};
        constexpr float kG_raw_recency = -1.00000000e+00F;
        constexpr float kG_router_gate_prior[] = {1.54999995e+00F, 1.04999995e+00F, 1.14999998e+00F, 8.50000024e-01F, 7.50000000e-01F, 5.50000012e-01F, 8.00000012e-01F, -1.50000006e-01F, 8.99999976e-01F, -1.50000006e-01F, -5.00000000e-01F, 2.34999990e+00F, 5.00000000e-01F, 3.00000012e-01F, -2.20000005e+00F, -3.50000000e+00F, 8.50000024e-01F, 1.25000000e+00F, -4.00000006e-01F, 1.14999998e+00F};
        constexpr float kG_prior_scale = 7.20000029e-01F;
        constexpr float kG_lm_delta_bias[] = {7.41103962e-02F, -1.55973777e-01F, -1.15768470e-01F, 6.63441420e-02F, -7.79211149e-02F, 3.92226875e-02F, -4.39816974e-02F, -2.35779956e-01F, -1.12966411e-01F, -1.38151214e-01F, 1.55216530e-01F, 3.93466167e-02F};
        constexpr float kG_unigram_log_prior[] = {3.97492379e-01F, 4.91856970e-02F, 2.03336388e-01F, -3.56279403e-01F, 4.91856970e-02F, -3.56279403e-01F, -1.04942656e+00F, -3.78256775e-02F, 3.36867750e-01F, 3.36867750e-01F, 5.60011327e-01F, -1.33135855e-01F};
        constexpr float kG_q_sym_proj_weight[] = {-3.73378158e-01F, 1.30720273e-01F, -5.54135703e-02F, 1.64898202e-01F, -8.84864256e-02F, 2.86130365e-02F, -9.17219445e-02F, -4.45940644e-01F, 1.05749883e-01F, -1.33400410e-02F, 9.21105221e-02F, -8.70577917e-02F, 1.00048847e-01F, -3.82550210e-01F, -5.02095401e-01F, 2.62724366e-02F, 5.20520031e-01F, 4.13989902e-01F, -7.68613294e-02F, 1.28410369e-01F, 1.71661660e-01F, -2.70552576e-01F, 2.85715133e-01F, 7.93495357e-01F, -5.04345477e-01F, 6.32677451e-02F, 1.01157136e-01F, 3.61238122e-01F, -1.28106371e-01F, -1.68893915e-02F, 2.89754212e-01F, 1.40411153e-01F};
        constexpr float kG_k_sym_proj_weight[] = {-1.52934238e-01F, -1.58016961e-02F, -6.92133158e-02F, 3.36671919e-02F, 3.78062814e-01F, -2.57671863e-01F, 4.64050248e-02F, 1.65809929e-01F, 3.87682080e-01F, -5.77686310e-01F, -6.82765916e-02F, -4.41773841e-03F, -3.89884353e-01F, 2.04445556e-01F, 1.89378604e-01F, -8.70171189e-02F, 8.30309018e-02F, 2.21839041e-01F, -1.38070613e-01F, -1.36464298e-01F, -1.69450819e-01F, -2.26069435e-01F, -3.53750259e-01F, 2.66906582e-02F, 2.61811405e-01F, -2.30097145e-01F, -6.67798296e-02F, -1.59211278e-01F, 1.24009877e-01F, 3.05215001e-01F, 1.01967506e-01F, -3.21346551e-01F};
        constexpr float kG_q_sym_norm_weight[] = {9.88344789e-01F, 1.03053725e+00F, 1.17642391e+00F, 1.14544761e+00F};
        constexpr float kG_k_sym_norm_weight[] = {1.17871416e+00F, 1.13738060e+00F, 1.06480443e+00F, 8.14883053e-01F};
        constexpr float kG_q_ind_proj_weight[] = {-1.17745727e-01F, -3.01160872e-01F, -4.75229293e-01F, -1.49393976e-01F, -2.67406821e-01F, -1.99705690e-01F, -4.07202572e-01F, 2.25636736e-01F, 1.27918750e-01F, 1.19090557e-01F, 3.14414263e-01F, -1.10526510e-01F, 1.09262422e-01F, 3.77203763e-01F, -1.18375495e-01F, 2.02778548e-01F, 6.82651162e-01F, -1.18033439e-01F, -2.36796126e-01F, 6.40889397e-03F, -6.52593195e-01F, 8.97032171e-02F, -1.36375606e-01F, -1.91538259e-01F, 2.39920050e-01F, 5.15892729e-02F, 9.54759642e-02F, -4.40695435e-02F, 9.08089727e-02F, 1.57416776e-01F, 1.99882776e-01F, 2.55012482e-01F};
        constexpr float kG_k_ind_proj_weight[] = {-1.32012501e-01F, -5.05498871e-02F, 4.58055466e-01F, 1.32275611e-01F, 1.50169665e-02F, 1.00862145e-01F, 1.29109517e-01F, 4.79622781e-02F, 7.85550028e-02F, -1.11158356e-01F, -1.29362762e-01F, 1.04397886e-01F, -9.22221050e-04F, -1.10154971e-01F, -2.26911262e-01F, -2.44204685e-01F, 2.54148662e-01F, 1.68265268e-01F, -1.47245333e-01F, 1.10469058e-01F, 9.69028324e-02F, -2.14542925e-01F, -3.48193228e-01F, -3.36910874e-01F, 1.33581311e-01F, 1.84994176e-01F, 3.58500302e-01F, 2.10431620e-01F, 1.39715075e-01F, 5.73799536e-02F, -5.93315624e-02F, -1.60222143e-01F};
        constexpr float kG_q_ind_norm_weight[] = {1.14671028e+00F, 1.01420224e+00F, 1.17579019e+00F, 1.07781577e+00F};
        constexpr float kG_k_ind_norm_weight[] = {1.19807029e+00F, 8.26769412e-01F, 1.03416681e+00F, 8.91568124e-01F};
        constexpr float kG_router_gate_fc1_weight[] = {-4.30148840e-02F, 3.58206958e-01F, -1.52266547e-01F, -2.84521013e-01F, 3.21919531e-01F, 1.53594231e-02F, 3.70708972e-01F, 2.05914140e-01F, 1.69634029e-01F, 2.36466840e-01F, 2.06934676e-01F, 3.37093882e-02F, -3.87957282e-02F, 2.91994214e-01F, 2.03912124e-01F, 1.91934034e-02F, 2.76719779e-01F, 3.17535847e-01F, -2.79050559e-01F, 2.72737682e-01F, 5.55485427e-01F, -9.61755589e-02F, -3.74222361e-02F, -2.15155352e-02F, 1.33428305e-01F, -1.73229605e-01F, -1.71431378e-01F, 3.40143383e-01F, -1.55612454e-01F, -1.32636592e-01F, 4.71776575e-01F, -2.35665798e-01F, -8.16559326e-03F, -1.23375114e-02F, -1.49640962e-01F, 1.67450279e-01F, -1.77635953e-01F, -1.28161371e-01F, 1.32159472e-01F, -1.12087704e-01F, 2.13114738e-01F, 3.27248156e-01F, -2.50355780e-01F, 8.15485865e-02F, 1.95594504e-01F, 7.34179234e-03F, 1.14162043e-01F, 2.44949207e-01F, 3.62244576e-01F, 5.93998209e-02F, 1.92272186e-01F, -8.37918445e-02F, 2.98952788e-01F, -7.15901554e-02F, 7.49295354e-02F, 4.90130670e-02F, -1.14737906e-01F, 3.04158747e-01F, 2.52655089e-01F, -4.50048655e-01F, 5.65060191e-02F, 3.21271867e-02F, 7.21048862e-02F, -2.15153441e-01F, 1.41337305e-01F, 1.66004330e-01F, -9.68867615e-02F, 4.33561891e-01F, -5.21750823e-02F, 2.83949226e-01F, -1.12757996e-01F, -1.02368906e-01F, -1.42964825e-01F, -6.17389455e-02F, -2.56480187e-01F, 9.39734355e-02F, 1.94990695e-01F, 3.47818285e-02F, 8.64831060e-02F, -2.15956673e-01F, 5.16206585e-02F, -1.43261373e-01F, 1.21790804e-01F, 1.98049486e-01F, 9.41687077e-02F, -3.50491665e-02F, 3.30222249e-01F, 9.61883739e-02F, 1.59789936e-03F, 1.34165034e-01F, -1.90577880e-01F, 4.67209399e-01F, -1.56277835e-01F, -1.90762931e-03F, 3.05918396e-01F, 7.00868890e-02F, -1.38808385e-01F, 3.19274157e-01F, -2.30971295e-02F, 5.37543856e-02F, -2.27804258e-01F, -5.29569350e-02F, -1.18787289e-01F, 6.82570338e-02F, 7.11336359e-02F, 3.92263472e-01F, 2.18832165e-01F, -2.24072456e-01F, 7.87136182e-02F, 2.10875750e-01F, -5.36401451e-01F, -9.09142047e-02F, -4.73538250e-01F, 4.38080162e-01F, -2.37076506e-01F, -1.88472122e-01F, 1.70422480e-01F, 2.13137731e-01F, -1.61269233e-01F, -2.18353465e-01F, 2.17063382e-01F, 1.41586736e-01F, 1.39851645e-01F, 2.44573399e-01F, -1.00839257e-01F, -5.66229597e-02F, 1.03323676e-01F, -1.30923495e-01F, -6.26426637e-01F, -8.86640474e-02F, 1.75063208e-01F, -3.11792314e-01F, 5.45781851e-02F, 1.90860778e-01F, 1.96848616e-01F, 2.68753022e-02F, -3.00355703e-02F, -2.58786380e-01F, -2.65253872e-01F, 3.59388798e-01F, -3.22728865e-02F, 3.46155278e-02F, 1.51707148e-02F, -1.48480684e-02F, -3.31347466e-01F, 1.40920833e-01F, 4.45975363e-02F, -2.85467952e-01F, 1.77642092e-01F, -9.55649838e-02F, -1.44719169e-01F, -7.63316005e-02F, -4.93129753e-02F, 1.26486242e-01F, -2.26892576e-01F, 3.58789176e-01F, -2.29152963e-01F, -1.06645659e-01F, -3.54074985e-02F, 1.44390017e-03F};
        constexpr float kG_router_gate_fc1_bias[] = {-9.65225920e-02F, 1.09653734e-01F, -3.70640843e-03F, -1.09795444e-01F, 5.61402403e-02F, -1.87506769e-02F, 5.84950820e-02F, -7.94098303e-02F, 1.32751301e-01F, 8.82268995e-02F, -7.32875988e-02F, 4.34570126e-02F, 7.44752511e-02F, -9.65777785e-02F, 3.39330966e-03F, -1.45525411e-01F};
        constexpr float kG_router_gate_fc2_weight[] = {-2.34841853e-01F, 1.33831188e-01F, -1.00943089e-01F, 6.19693995e-02F, -7.28299990e-02F, -1.52784511e-01F, 9.72847417e-02F, 1.99713930e-02F, 1.72877669e-01F, -6.67494535e-02F, -3.98751616e-01F, 1.91945627e-01F, -2.64029745e-02F, 1.29669788e-03F, 2.42692783e-01F, 6.84844628e-02F, 3.20381373e-01F, 1.77654490e-01F, 4.57830906e-01F, 2.61652917e-01F, -1.37717694e-01F, 2.50665873e-01F, -9.60752293e-02F, -3.26532215e-01F, -1.10197008e-01F, 2.20674545e-01F, 2.99946457e-01F, 9.04166773e-02F, 3.98169011e-01F, -1.66978523e-01F, -3.16763371e-01F, -1.04064010e-01F};
        constexpr float kG_support_tilt_proj_weight[] = {3.99243506e-03F, -2.09899142e-01F, 2.60976404e-01F, -1.45376176e-01F, 9.07865763e-02F, 6.43597245e-01F, 1.59901530e-01F, -1.59986913e-01F, 2.52115112e-02F, -2.17030376e-01F, -9.55177024e-02F, 1.46439597e-01F};
        constexpr float kG_support_tilt_proj_bias = 1.80000007e-01F;
        constexpr std::int32_t kG_tokens[] = {1, 3, 5, 1, 3, 5};
        constexpr float kG_h[] = {3.58912170e-01F, -2.62279719e-01F, -5.71365774e-01F, 1.14534569e+00F, 3.98944467e-01F, 1.78194493e-02F, -5.73121347e-02F, -1.63546577e-01F, -1.03026366e+00F, -8.94816443e-02F, -2.03243464e-01F, 2.19105929e-01F, -3.59157085e-01F, -1.01868165e+00F, 6.61683738e-01F, -1.38523257e+00F, -3.67717557e-02F, 4.51801449e-01F, -2.08994420e-03F, 2.00208008e-01F, -6.39420748e-01F, -6.31649971e-01F, -8.19945276e-01F, -1.25958860e+00F, 1.00770518e-01F, 1.70465797e-01F, 1.08870290e-01F, 5.82433343e-01F, -1.07083797e+00F, -6.31450653e-01F, 1.20425785e+00F, -2.84589410e-01F, -3.95255119e-01F, 3.47624779e-01F, -2.86364317e-01F, 2.19826147e-01F, -3.91929448e-01F, -1.23407793e+00F, 7.94581652e-01F, 4.89111096e-01F, -1.07205915e+00F, -1.82152957e-01F, -4.95951235e-01F, -4.23311919e-01F, 5.26675344e-01F, 8.49365056e-01F, -9.89422798e-02F, 2.87137389e-01F};
        constexpr float kG_raw_logits[] = {-2.65734643e-01F, -3.56155217e-01F, -4.41861391e-01F, 1.83931798e-01F, 6.05031438e-02F, -3.31600606e-01F, -3.39920551e-01F, 4.76367958e-02F, 2.72387177e-01F, -2.23844886e-01F, 4.56657290e-01F, -1.72940031e-01F, -4.66365181e-02F, -1.67265180e-02F, -2.59051770e-02F, -3.81594777e-01F, -2.49040559e-01F, -7.71860659e-01F, 3.88339251e-01F, -2.28237420e-01F, -6.71495795e-01F, 4.41277444e-01F, 1.22841671e-01F, -4.92759466e-01F, 7.58081257e-01F, -4.58021492e-01F, -3.29436660e-01F, 4.23378218e-03F, -5.51013231e-01F, -1.62349403e-01F, 1.98879167e-01F, -3.48728120e-01F, -2.53102005e-01F, 4.95144844e-01F, -1.57092065e-01F, -5.71891844e-01F, -3.15839946e-01F, -3.71371269e-01F, -3.10373474e-02F, -2.33990923e-01F, 2.29124740e-01F, -3.46233882e-02F, -5.99264085e-01F, -4.41646546e-01F, -9.07702863e-01F, 5.29142559e-01F, 4.14424874e-02F, -5.58406949e-01F, -8.38981941e-02F, -2.53520850e-02F, 1.84295803e-01F, -1.21310867e-01F, 1.72933102e-01F, -2.55480129e-02F, -3.59802917e-02F, -2.21112370e-01F, -8.19760323e-01F, -2.29705796e-01F, 1.32943347e-01F, -5.09751737e-01F, -2.07562625e-01F, 5.42706847e-01F, 4.18447942e-01F, 8.84721652e-02F, -4.27685305e-02F, -2.45535821e-01F, 5.40867686e-01F, 5.48367500e-01F, 3.59753132e-01F, -4.53301370e-01F, 7.00338483e-02F, 2.45776966e-01F};
        constexpr float kG_lm_w_mean[] = {-2.00326722e-02F, -3.09805181e-02F, 7.16438144e-03F, -9.51618329e-02F, 5.64603917e-02F, 5.36773801e-02F, -4.70967777e-02F, 4.04020436e-02F};
        constexpr float kG_ref_lp[] = {-2.45066833e+00F, -2.25872135e+00F, -2.95646620e+00F, -2.55148363e+00F, -2.52724266e+00F, -3.09413767e+00F, -3.68472838e+00F, -2.76061630e+00F, -2.14327288e+00F, -2.66469002e+00F, -1.53015649e+00F, -2.77468967e+00F, -2.60262489e+00F, -1.32377100e+00F, -2.91156459e+00F, -1.54802525e+00F, -3.20784116e+00F, -3.90545225e+00F, -3.32752275e+00F, -3.40754509e+00F, -3.45821071e+00F, -2.37062216e+00F, -2.23502684e+00F, -3.46556401e+00F, -1.85740852e+00F, -1.84533501e+00F, -3.27459764e+00F, -1.33273673e+00F, -3.56931520e+00F, -2.82738376e+00F, -3.57648444e+00F, -3.58753705e+00F, -3.09931827e+00F, -2.37625623e+00F, -2.57446194e+00F, -3.60419774e+00F, -2.36433768e+00F, -2.41730833e+00F, -2.40920615e+00F, -2.83297038e+00F, -2.22218513e+00F, -2.66072440e+00F, -3.80763555e+00F, -3.11346364e+00F, -3.18692708e+00F, -1.77526629e+00F, -1.80893528e+00F, -3.02372074e+00F, -2.30432057e+00F, -1.93285763e+00F, -2.36579776e+00F, -1.98422992e+00F, -2.45030141e+00F, -2.82357383e+00F, -3.41627622e+00F, -3.06485391e+00F, -3.27090907e+00F, -2.70603943e+00F, -1.88935924e+00F, -3.14699006e+00F, -3.09057164e+00F, -2.62650537e+00F, -2.79423261e+00F, -2.12030005e+00F, -3.32859015e+00F, -9.90007162e-01F, -3.50201535e+00F, -2.95796084e+00F, -2.75398278e+00F, -3.59222198e+00F, -2.61485553e+00F, -3.05404830e+00F};
        constexpr float kG_ref_gate[] = {2.38213670e-02F, 3.65872204e-01F, 3.37804377e-01F, 5.16774086e-03F, 1.58142716e-01F, 4.28059787e-01F};

        CplmConfig cfg{};
        cfg.dim = kDc;
        cfg.hidden_size = kD;
        cfg.vocab_size = kV;
        cfg.use_induction = true;
        cfg.use_pmi_prior = true;
        cfg.use_uncertainty_gate = true;
        cfg.use_support_tilt = true;
        cfg.rope_theta = 10000.0;
        cfg.rms_norm_eps = 1.0e-6F;
        cfg.bos_token_id = kBos;

        auto vec = [](const auto& arr) {
            return std::vector<float>(std::begin(arr), std::end(arr));
        };
        CplmWeights w{};
        w.q_sym_proj = vec(kG_q_sym_proj_weight);
        w.k_sym_proj = vec(kG_k_sym_proj_weight);
        w.q_sym_norm = vec(kG_q_sym_norm_weight);
        w.k_sym_norm = vec(kG_k_sym_norm_weight);
        w.w_copy_sym = vec(kG_w_copy_sym);
        w.copy_sym_bias = kG_copy_sym_bias;
        w.k_sym_sink = vec(kG_k_sym_sink);
        w.sink_sym_bias = kG_sink_sym_bias;
        w.q_ind_proj = vec(kG_q_ind_proj_weight);
        w.k_ind_proj = vec(kG_k_ind_proj_weight);
        w.q_ind_norm = vec(kG_q_ind_norm_weight);
        w.k_ind_norm = vec(kG_k_ind_norm_weight);
        w.w_copy_ind = vec(kG_w_copy_ind);
        w.copy_ind_bias = kG_copy_ind_bias;
        w.k_ind_sink = vec(kG_k_ind_sink);
        w.sink_ind_bias = kG_sink_ind_bias;
        w.sink_ind_len_scale = kG_sink_ind_len_scale;
        w.ssmax_ind = kG_ssmax_ind;
        w.sfx_weights[0] = kG_sfx_weights[0];
        w.sfx_weights[1] = kG_sfx_weights[1];
        w.sfx_weights[2] = kG_sfx_weights[2];
        w.raw_recency = kG_raw_recency;
        w.router_gate_prior = vec(kG_router_gate_prior);
        w.router_gate_fc1_w = vec(kG_router_gate_fc1_weight);
        w.router_gate_fc1_b = vec(kG_router_gate_fc1_bias);
        w.router_gate_fc2_w = vec(kG_router_gate_fc2_weight);
        w.unigram_log_prior = vec(kG_unigram_log_prior);
        w.prior_scale = kG_prior_scale;
        w.lm_delta_bias = vec(kG_lm_delta_bias);
        w.support_tilt_w = vec(kG_support_tilt_proj_weight);
        w.support_tilt_b = kG_support_tilt_proj_bias;

        CplmHead head;
        std::string err;
        REQUIRE_MESSAGE(CplmHead::BuildFromWeights(cfg, std::move(w), head, err), err);
        CplmSession session;
        session.Init(&head);
        CplmWorkspace ws;
        std::vector<float> out_lp(kV);
        float max_lp_err = 0.0F;
        float max_gate_err = 0.0F;
        float max_simplex_err = 0.0F;
        for (std::size_t step = 0; step < kT; ++step) {
            CplmScoreResult res{};
            REQUIRE_MESSAGE(head.Score(session, ws, kG_h + step * kD, kG_tokens[step],
                                       kG_raw_logits + step * kV, kG_lm_w_mean, 0.0F,
                                       out_lp.data(), res, true, &err),
                            err);
            max_simplex_err = std::max(max_simplex_err, SimplexError(out_lp));
            max_gate_err = std::max(max_gate_err, std::abs(res.copy_gate - kG_ref_gate[step]));
            for (std::size_t vi = 0; vi < kV; ++vi) {
                max_lp_err = std::max(max_lp_err, std::abs(out_lp[vi] - kG_ref_lp[step * kV + vi]));
            }
        }
        MESSAGE("CPLM inline parity [v2_ugate_pmi_tilt]: max_lp_err=" << max_lp_err
                << " max_gate_err=" << max_gate_err << " max_simplex_err=" << max_simplex_err);
        CHECK(max_simplex_err < 1.0e-5F);
        CHECK(max_lp_err < 1.0e-4F);
        CHECK(max_gate_err < 1.0e-5F);
    }

    // 2. Also verify the 5 external safetensors PyTorch fixtures when generated.
#if defined(SONDER_CPLM_GOLDEN_DIR)
    const std::filesystem::path gdir(SONDER_CPLM_GOLDEN_DIR);
#else
    const std::filesystem::path gdir("cplm_goldens");
#endif
    if (!std::filesystem::is_directory(gdir)) {
        MESSAGE("CPLM external PyTorch golden dir absent (inline golden already verified): " << gdir.string());
        return;
    }

    for (const char* name : {"v1_sym", "v2_icplm", "v2_ugate", "v2_ugate_pmi", "v2_ugate_pmi_tilt"}) {
        const auto st_path = gdir / (std::string(name) + ".cplm.safetensors");
        const auto bin_path = gdir / (std::string(name) + ".bin");
        REQUIRE_MESSAGE(std::filesystem::is_regular_file(st_path), st_path.string());
        REQUIRE_MESSAGE(std::filesystem::is_regular_file(bin_path), bin_path.string());

        std::ifstream ifs(bin_path, std::ios::binary);
        REQUIRE(ifs.is_open());
        std::uint32_t hdr[4]{};
        REQUIRE(static_cast<bool>(ifs.read(reinterpret_cast<char*>(hdr), sizeof(hdr))));
        const std::size_t d = hdr[0];
        const std::size_t v = hdr[1];
        const std::size_t t = hdr[2];

        std::vector<std::int32_t> tokens(t);
        std::vector<float> h(t * d);
        std::vector<float> raw_logits(t * v);
        std::vector<float> lm_w_mean(d);
        std::vector<float> ref_lp(t * v);
        std::vector<float> ref_gate(t);
        REQUIRE(static_cast<bool>(ifs.read(reinterpret_cast<char*>(tokens.data()),
                                           static_cast<std::streamsize>(tokens.size() * sizeof(std::int32_t)))));
        REQUIRE(static_cast<bool>(ifs.read(reinterpret_cast<char*>(h.data()),
                                           static_cast<std::streamsize>(h.size() * sizeof(float)))));
        REQUIRE(static_cast<bool>(ifs.read(reinterpret_cast<char*>(raw_logits.data()),
                                           static_cast<std::streamsize>(raw_logits.size() * sizeof(float)))));
        REQUIRE(static_cast<bool>(ifs.read(reinterpret_cast<char*>(lm_w_mean.data()),
                                           static_cast<std::streamsize>(lm_w_mean.size() * sizeof(float)))));
        REQUIRE(static_cast<bool>(ifs.read(reinterpret_cast<char*>(ref_lp.data()),
                                           static_cast<std::streamsize>(ref_lp.size() * sizeof(float)))));
        REQUIRE(static_cast<bool>(ifs.read(reinterpret_cast<char*>(ref_gate.data()),
                                           static_cast<std::streamsize>(ref_gate.size() * sizeof(float)))));

        CplmHead head;
        std::string err;
        REQUIRE_MESSAGE(CplmHead::LoadFromSafetensors(st_path, d, v, head, err),
                        name << ": " << err);

        CplmSession session;
        session.Init(&head);
        CplmWorkspace ws;
        std::vector<float> out_lp(v);
        float max_lp_err = 0.0F;
        float max_gate_err = 0.0F;
        float max_simplex_err = 0.0F;

        for (std::size_t step = 0; step < t; ++step) {
            CplmScoreResult res{};
            const float* w_mean_ptr = head.config().use_pmi_prior ? lm_w_mean.data() : nullptr;
            REQUIRE_MESSAGE(head.Score(session, ws, h.data() + step * d, tokens[step],
                                       raw_logits.data() + step * v, w_mean_ptr, 0.0F,
                                       out_lp.data(), res, true, &err),
                            err);
            max_simplex_err = std::max(max_simplex_err, SimplexError(out_lp));
            max_gate_err = std::max(max_gate_err, std::abs(res.copy_gate - ref_gate[step]));
            for (std::size_t vi = 0; vi < v; ++vi) {
                max_lp_err = std::max(max_lp_err, std::abs(out_lp[vi] - ref_lp[step * v + vi]));
            }
        }
        MESSAGE("CPLM parity [" << std::string(name) << "]: max_lp_err=" << max_lp_err
                << " max_gate_err=" << max_gate_err << " max_simplex_err=" << max_simplex_err);
        CHECK(max_simplex_err < 1.0e-5F);
        CHECK(max_lp_err < 1.0e-4F);
        CHECK(max_gate_err < 1.0e-5F);
    }
}

TEST_CASE("llamacpp cplm sidecar: doc isolation causality Truncate CloneFrom and generation wrap") {
    constexpr std::size_t kDc = 16;
    constexpr std::size_t kD = 32;
    constexpr std::size_t kV = 64;
    constexpr std::int32_t kBos = 1;
    const CplmHead head = BuildSynthHead(kDc, kD, kV, true, true, true, 777, kBos);

    std::mt19937 rng(999);
    const std::vector<std::int32_t> doc1_a{1, 5, 7, 9, 11, 5, 7};
    const std::vector<std::int32_t> doc1_b{1, 14, 15, 16, 17, 18, 19};
    const std::vector<std::int32_t> doc2{1, 20, 21, 20, 21, 22};

    auto run_seq = [&](const std::vector<std::int32_t>& toks, const std::vector<std::vector<float>>& hs,
                       const std::vector<std::vector<float>>& ls) {
        CplmSession sess;
        sess.Init(&head);
        CplmWorkspace ws;
        std::vector<std::vector<float>> lps(toks.size(), std::vector<float>(kV));
        std::vector<float> gates(toks.size());
        std::string err;
        for (std::size_t i = 0; i < toks.size(); ++i) {
            CplmScoreResult r{};
            REQUIRE_MESSAGE(head.Score(sess, ws, hs[i].data(), toks[i], ls[i].data(), nullptr, 0.0F,
                                       lps[i].data(), r, true, &err),
                            err);
            CHECK(SimplexError(lps[i]) < 1.0e-5F);
            gates[i] = r.copy_gate;
        }
        return std::make_pair(lps, gates);
    };

    std::vector<std::int32_t> seq_a = doc1_a;
    seq_a.insert(seq_a.end(), doc2.begin(), doc2.end());
    std::vector<std::int32_t> seq_b = doc1_b;
    seq_b.insert(seq_b.end(), doc2.begin(), doc2.end());

    std::vector<std::vector<float>> hs(seq_a.size()), ls(seq_a.size());
    for (std::size_t i = 0; i < seq_a.size(); ++i) {
        hs[i] = MakeVec(kD, rng, 0.5F);
        ls[i] = MakeVec(kV, rng, 1.0F);
    }

    // 1. <|file_sep|> (bos=1) completely isolates doc2 from doc1.
    const auto res_a = run_seq(seq_a, hs, ls);
    const auto res_b = run_seq(seq_b, hs, ls);
    for (std::size_t j = 0; j < doc2.size(); ++j) {
        const std::size_t idx = doc1_a.size() + j;
        CHECK(res_a.second[idx] == res_b.second[idx]);
        for (std::size_t vi = 0; vi < kV; ++vi) {
            CHECK(res_a.first[idx][vi] == res_b.first[idx][vi]);
        }
    }

    // 2. Truncate rollback + CloneFrom match clean execution identically.
    CplmSession sess;
    sess.Init(&head);
    CplmWorkspace ws;
    // Force generation counter wraparound on both sparse accumulator and seen mask.
    ws.EnsureVocab(kV);
    ws.cur_accum_gen = std::numeric_limits<std::uint32_t>::max() - 1u;
    ws.cur_seen_gen = std::numeric_limits<std::uint32_t>::max() - 1u;
    std::vector<float> lp(kV);
    std::string err;
    for (std::size_t i = 0; i < 4u; ++i) {
        CplmScoreResult r{};
        REQUIRE(head.Score(sess, ws, hs[i].data(), seq_a[i], ls[i].data(), nullptr, 0.0F, lp.data(), r, true, &err));
    }
    CplmSession clone_sess;
    REQUIRE(clone_sess.CloneFrom(sess, 4u));
    // Speculatively append 3 tokens, then roll back via Truncate(4).
    for (std::size_t i = 4u; i < 7u; ++i) {
        CplmScoreResult r{};
        REQUIRE(head.Score(sess, ws, hs[i].data(), seq_a[i], ls[i].data(), nullptr, 0.0F, lp.data(), r, true, &err));
    }
    sess.Truncate(4u);
    CHECK(sess.size() == 4u);

    CplmScoreResult r_orig{}, r_clone{};
    std::vector<float> lp_orig(kV), lp_clone(kV);
    REQUIRE(head.Score(sess, ws, hs[4].data(), seq_a[4], ls[4].data(), nullptr, 0.0F, lp_orig.data(), r_orig, true, &err));
    REQUIRE(head.Score(clone_sess, ws, hs[4].data(), seq_a[4], ls[4].data(), nullptr, 0.0F, lp_clone.data(), r_clone, true, &err));
    CHECK(r_orig.copy_gate == res_a.second[4]);
    CHECK(r_clone.copy_gate == res_a.second[4]);
    for (std::size_t vi = 0; vi < kV; ++vi) {
        CHECK(lp_orig[vi] == res_a.first[4][vi]);
        CHECK(lp_clone[vi] == res_a.first[4][vi]);
    }

    // 3. Self-copy CloneFrom guard (no UB) & out-of-bounds rejection.
    CHECK_FALSE(clone_sess.CloneFrom(clone_sess, clone_sess.size() + 1u));
    CHECK(clone_sess.size() == 5u);
    REQUIRE(clone_sess.CloneFrom(clone_sess, 3u));
    CHECK(clone_sess.size() == 3u);

    // 4. Score(..., commit_to_session=true) must NOT leak appended state on error.
    {
        const std::size_t len_before = sess.size();
        std::vector<float> nan_logits(kV, std::numeric_limits<float>::quiet_NaN());
        CplmScoreResult r_err{};
        std::string score_err;
        CHECK_FALSE(head.Score(sess, ws, hs[5].data(), seq_a[5], nan_logits.data(), nullptr, 0.0F,
                               lp.data(), r_err, true, &score_err));
        CHECK(sess.size() == len_before);
        CHECK_FALSE(head.Score(sess, ws, nullptr, seq_a[5], ls[5].data(), nullptr, 0.0F,
                               lp.data(), r_err, true, &score_err));
        CHECK(sess.size() == len_before);
    }

    // 5. BuildFromWeights rejects non-finite weights/scalars.
    {
        CplmConfig bad_cfg{};
        bad_cfg.dim = 4;
        bad_cfg.hidden_size = 8;
        bad_cfg.vocab_size = 16;
        CplmWeights bad_w{};
        bad_w.q_sym_proj.assign(32, 0.0F);
        bad_w.k_sym_proj.assign(32, 0.0F);
        bad_w.q_sym_norm.assign(4, 1.0F);
        bad_w.k_sym_norm.assign(4, 1.0F);
        bad_w.w_copy_sym.assign(8, 0.0F);
        bad_w.k_sym_sink.assign(4, 0.0F);
        bad_w.copy_sym_bias = std::numeric_limits<float>::infinity();
        CplmHead bad_head;
        std::string bad_err;
        CHECK_FALSE(CplmHead::BuildFromWeights(bad_cfg, std::move(bad_w), bad_head, bad_err));
    }
}

TEST_CASE("llamacpp cplm sidecar: LlamaCppBackend Load fails closed on corrupt/unsupported and serves live CPLM on tiny qwen3") {
    constexpr std::int64_t kEmbd = 16;
    constexpr std::int64_t kFf = 32;
    constexpr std::int64_t kHead = 2;
    constexpr std::int64_t kHeadKv = 2;
    constexpr std::int64_t kHeadDim = 8;
    constexpr std::int64_t kVocab = 8;

    const auto tmp_dir = std::filesystem::temp_directory_path() / "sonder_cplm_load_live_test";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);
    const auto gguf_path = tmp_dir / "tiny_qwen3.gguf";
    const auto sidecar_path = tmp_dir / "tiny_qwen3.gguf.cplm.safetensors";

    // Build a valid 1-layer tiny Qwen3 GGUF with deterministic varied weights so logits are non-uniform.
    {
        struct GgufDel { void operator()(gguf_context* p) const noexcept { gguf_free(p); } };
        struct GgmlDel { void operator()(ggml_context* p) const noexcept { ggml_free(p); } };
        std::unique_ptr<gguf_context, GgufDel> ctx(gguf_init_empty());
        REQUIRE(ctx != nullptr);
        gguf_set_val_str(ctx.get(), "general.architecture", "qwen3");
        gguf_set_val_str(ctx.get(), "general.name", "cplm-live-tiny");
        gguf_set_val_u32(ctx.get(), "qwen3.context_length", 128);
        gguf_set_val_u32(ctx.get(), "qwen3.embedding_length", static_cast<std::uint32_t>(kEmbd));
        gguf_set_val_u32(ctx.get(), "qwen3.block_count", 1);
        gguf_set_val_u32(ctx.get(), "qwen3.feed_forward_length", static_cast<std::uint32_t>(kFf));
        gguf_set_val_u32(ctx.get(), "qwen3.attention.head_count", static_cast<std::uint32_t>(kHead));
        gguf_set_val_u32(ctx.get(), "qwen3.attention.head_count_kv", static_cast<std::uint32_t>(kHeadKv));
        gguf_set_val_u32(ctx.get(), "qwen3.attention.key_length", static_cast<std::uint32_t>(kHeadDim));
        gguf_set_val_u32(ctx.get(), "qwen3.attention.value_length", static_cast<std::uint32_t>(kHeadDim));
        gguf_set_val_u32(ctx.get(), "qwen3.rope.dimension_count", static_cast<std::uint32_t>(kHeadDim));
        gguf_set_val_f32(ctx.get(), "qwen3.attention.layer_norm_rms_epsilon", 1e-6F);
        gguf_set_val_f32(ctx.get(), "qwen3.attention.layer_norm_epsilon", 1e-5F);
        gguf_set_val_str(ctx.get(), "tokenizer.ggml.model", "gpt2");
        const char* tokens[kVocab] = {"<|endoftext|>", "a", "b", "ab", "c", "d", "e", "f"};
        gguf_set_arr_str(ctx.get(), "tokenizer.ggml.tokens", tokens, kVocab);
        const std::int32_t token_types[kVocab] = {3, 1, 1, 1, 1, 1, 1, 1};
        gguf_set_arr_data(ctx.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, token_types, kVocab);
        const char* merges[1] = {"a b"};
        gguf_set_arr_str(ctx.get(), "tokenizer.ggml.merges", merges, 1);
        gguf_set_val_u32(ctx.get(), "tokenizer.ggml.eos_token_id", 0);

        ggml_init_params gp{std::size_t{2} << 20, nullptr, /*no_alloc=*/false};
        std::unique_ptr<ggml_context, GgmlDel> gctx(ggml_init(gp));
        REQUIRE(gctx != nullptr);
        std::mt19937 wrng(42);
        std::uniform_real_distribution<float> dist(-0.25F, 0.25F);
        auto add_rand = [&](ggml_tensor* t, const char* name) {
            ggml_set_name(t, name);
            auto* d = static_cast<float*>(t->data);
            for (std::int64_t i = 0; i < ggml_nelements(t); ++i) d[i] = dist(wrng);
            gguf_add_tensor(ctx.get(), t);
        };
        auto add_ones = [&](ggml_tensor* t, const char* name) {
            ggml_set_name(t, name);
            auto* d = static_cast<float*>(t->data);
            for (std::int64_t i = 0; i < ggml_nelements(t); ++i) d[i] = 1.0F;
            gguf_add_tensor(ctx.get(), t);
        };
        add_rand(ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, kEmbd, kVocab), "token_embd.weight");
        add_ones(ggml_new_tensor_1d(gctx.get(), GGML_TYPE_F32, kEmbd), "output_norm.weight");
        add_ones(ggml_new_tensor_1d(gctx.get(), GGML_TYPE_F32, kEmbd), "blk.0.attn_norm.weight");
        add_rand(ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, kEmbd, kHeadDim * kHead), "blk.0.attn_q.weight");
        add_rand(ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, kEmbd, kHeadDim * kHeadKv), "blk.0.attn_k.weight");
        add_rand(ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, kEmbd, kHeadDim * kHeadKv), "blk.0.attn_v.weight");
        add_rand(ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, kHeadDim * kHead, kEmbd), "blk.0.attn_output.weight");
        add_ones(ggml_new_tensor_1d(gctx.get(), GGML_TYPE_F32, kHeadDim), "blk.0.attn_q_norm.weight");
        add_ones(ggml_new_tensor_1d(gctx.get(), GGML_TYPE_F32, kHeadDim), "blk.0.attn_k_norm.weight");
        add_ones(ggml_new_tensor_1d(gctx.get(), GGML_TYPE_F32, kEmbd), "blk.0.ffn_norm.weight");
        add_rand(ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, kEmbd, kFf), "blk.0.ffn_gate.weight");
        add_rand(ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, kFf, kEmbd), "blk.0.ffn_down.weight");
        add_rand(ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, kEmbd, kFf), "blk.0.ffn_up.weight");
        REQUIRE(gguf_write_to_file(ctx.get(), gguf_path.string().c_str(), /*only_meta=*/false));
    }

    LoadOptions opts;
    opts.model_path = gguf_path.string();
    opts.vocab_only = false;
    opts.n_ctx = 64;
    opts.n_batch = 16;
    opts.n_gpu_layers = 0;
    opts.n_slots = 1;

    GenerateRequest req;
    req.prompt = {1, 2, 3, 2, 3};
    req.max_new_tokens = 3;
    req.sampling.temperature = 0.0F;
    req.sampling.compute_logprobs = true;
    req.sampling.top_logprobs = static_cast<std::int32_t>(kVocab);

    // 1. Baseline without sidecar: record first-token logprob vector.
    std::vector<TokenEvent> base_events;
    {
        LlamaCppBackend be;
        const Status st = be.Load(opts);
        REQUIRE_MESSAGE(st.ok(), st.message);
        const GenerateResult res = be.Generate(req, [&](const TokenEvent& ev) {
            base_events.push_back(ev);
            return true;
        });
        REQUIRE_MESSAGE(res.status.ok(), res.status.message);
        REQUIRE(!base_events.empty());
        CHECK_FALSE(base_events[0].has_cplm_copy_gate);
    }

    // 2. Corrupt sidecar: fails closed with exact validation rejection.
    {
        std::ofstream ofs(sidecar_path, std::ios::binary | std::ios::trunc);
        ofs << "corrupt";
    }
    {
        LlamaCppBackend be;
        const Status st = be.Load(opts);
        CHECK_FALSE(st.ok());
        CHECK_FALSE(be.IsLoaded());
        CHECK(st.message.find("CPLM sidecar rejected") != std::string::npos);
    }

    // 3. Valid v1 sidecar: LOADS and executes live CPLM (copy-gate telemetry + changed logits + simplex=1.0).
    {
        std::mt19937 rng(7);
        auto ts = MakeMinimalV1Tensors(8, static_cast<std::size_t>(kEmbd), "F32", rng);
        // Raise copy_sym_bias so pointer mass decisively changes logits relative to base model.
        for (auto& t : ts) {
            if (t.name == "cplm_head.copy_sym_bias") {
                t.values[0] = 3.5F;
            }
        }
        const auto buf = BuildSafetensorsBuffer(MakeMeta(8, false, false, false, false, false, 0), ts);
        std::ofstream ofs(sidecar_path, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    }
    {
        LlamaCppBackend be;
        const Status st = be.Load(opts);
        REQUIRE_MESSAGE(st.ok(), st.message);
        std::vector<TokenEvent> cplm_events;
        const GenerateResult res = be.Generate(req, [&](const TokenEvent& ev) {
            cplm_events.push_back(ev);
            return true;
        });
        REQUIRE_MESSAGE(res.status.ok(), res.status.message);
        REQUIRE(!cplm_events.empty());
        CHECK(cplm_events[0].has_cplm_copy_gate);
        CHECK(cplm_events[0].cplm_copy_gate >= 0.0F);
        CHECK(cplm_events[0].cplm_copy_gate <= 1.0F);
        double prob_sum = 0.0;
        for (const auto& tl : cplm_events[0].top_logprobs) {
            prob_sum += std::exp(static_cast<double>(tl.second));
        }
        CHECK(std::abs(prob_sum - 1.0) < 1.0e-3);
        CHECK(std::abs(cplm_events[0].logprob - base_events[0].logprob) > 1.0e-3F);

        // 4. Reset/re-run isolation on single slot gives identical gate & logprob.
        std::vector<TokenEvent> repeat_events;
        GenerateRequest req_reset = req;
        req_reset.reset_context = true;
        req_reset.no_cache_retain = true;
        const GenerateResult res2 = be.Generate(req_reset, [&](const TokenEvent& ev) {
            repeat_events.push_back(ev);
            return true;
        });
        REQUIRE_MESSAGE(res2.status.ok(), res2.status.message);
        REQUIRE(!repeat_events.empty());
        CHECK(repeat_events[0].has_cplm_copy_gate);
        CHECK(std::abs(repeat_events[0].cplm_copy_gate - cplm_events[0].cplm_copy_gate) < 1.0e-5F);
        CHECK(std::abs(repeat_events[0].logprob - cplm_events[0].logprob) < 1.0e-5F);
    }

    // 5. Concurrent multi-slot (`n_slots=2`) isolation check.
    {
        LoadOptions opts2 = opts;
        opts2.n_slots = 2;
        LlamaCppBackend be;
        REQUIRE_MESSAGE(be.Load(opts2).ok(), "multi-slot CPLM load failed");
        GenerateRequest ra = req;
        ra.prompt = {1, 2, 3, 4};
        ra.session_key = "slot-a";
        GenerateRequest rb = req;
        rb.prompt = {1, 5, 6, 7};
        rb.session_key = "slot-b";
        std::vector<TokenEvent> ea, eb;
        auto fa = std::async(std::launch::async, [&] {
            return be.Generate(ra, [&](const TokenEvent& ev) { ea.push_back(ev); return true; });
        });
        auto fb = std::async(std::launch::async, [&] {
            return be.Generate(rb, [&](const TokenEvent& ev) { eb.push_back(ev); return true; });
        });
        REQUIRE(fa.get().status.ok());
        REQUIRE(fb.get().status.ok());
        REQUIRE(!ea.empty());
        REQUIRE(!eb.empty());
        CHECK(ea[0].has_cplm_copy_gate);
        CHECK(eb[0].has_cplm_copy_gate);
    }

    // 6. Non-qwen3 architecture (`llama`) with valid sidecar loads in llama.cpp then fails closed in CPLM guard.
    {
        const auto nonq_path = tmp_dir / "tiny_llama.gguf";
        const auto nonq_sidecar = tmp_dir / "tiny_llama.gguf.cplm.safetensors";
        struct GgufDel { void operator()(gguf_context* p) const noexcept { gguf_free(p); } };
        struct GgmlDel { void operator()(ggml_context* p) const noexcept { ggml_free(p); } };
        std::unique_ptr<gguf_context, GgufDel> ctx(gguf_init_empty());
        REQUIRE(ctx != nullptr);
        gguf_set_val_str(ctx.get(), "general.architecture", "llama");
        gguf_set_val_str(ctx.get(), "general.name", "cplm-unsupported-arch");
        gguf_set_val_u32(ctx.get(), "llama.context_length", 128);
        gguf_set_val_u32(ctx.get(), "llama.embedding_length", static_cast<std::uint32_t>(kEmbd));
        gguf_set_val_u32(ctx.get(), "llama.block_count", 1);
        gguf_set_val_u32(ctx.get(), "llama.feed_forward_length", static_cast<std::uint32_t>(kFf));
        gguf_set_val_u32(ctx.get(), "llama.attention.head_count", static_cast<std::uint32_t>(kHead));
        gguf_set_val_u32(ctx.get(), "llama.attention.head_count_kv", static_cast<std::uint32_t>(kHeadKv));
        gguf_set_val_f32(ctx.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5F);
        gguf_set_val_str(ctx.get(), "tokenizer.ggml.model", "gpt2");
        const char* tokens[kVocab] = {"<|endoftext|>", "a", "b", "ab", "c", "d", "e", "f"};
        gguf_set_arr_str(ctx.get(), "tokenizer.ggml.tokens", tokens, kVocab);
        const std::int32_t token_types[kVocab] = {3, 1, 1, 1, 1, 1, 1, 1};
        gguf_set_arr_data(ctx.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, token_types, kVocab);
        const char* merges[1] = {"a b"};
        gguf_set_arr_str(ctx.get(), "tokenizer.ggml.merges", merges, 1);
        gguf_set_val_u32(ctx.get(), "tokenizer.ggml.eos_token_id", 0);
        ggml_init_params gp{std::size_t{2} << 20, nullptr, /*no_alloc=*/false};
        std::unique_ptr<ggml_context, GgmlDel> gctx(ggml_init(gp));
        auto add_z = [&](ggml_tensor* t, const char* name, float v) {
            ggml_set_name(t, name);
            auto* d = static_cast<float*>(t->data);
            for (std::int64_t i = 0; i < ggml_nelements(t); ++i) d[i] = v;
            gguf_add_tensor(ctx.get(), t);
        };
        add_z(ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, kEmbd, kVocab), "token_embd.weight", 0.01F);
        add_z(ggml_new_tensor_1d(gctx.get(), GGML_TYPE_F32, kEmbd), "output_norm.weight", 1.0F);
        add_z(ggml_new_tensor_1d(gctx.get(), GGML_TYPE_F32, kEmbd), "blk.0.attn_norm.weight", 1.0F);
        add_z(ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, kEmbd, kHeadDim * kHead), "blk.0.attn_q.weight", 0.01F);
        add_z(ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, kEmbd, kHeadDim * kHeadKv), "blk.0.attn_k.weight", 0.01F);
        add_z(ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, kEmbd, kHeadDim * kHeadKv), "blk.0.attn_v.weight", 0.01F);
        add_z(ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, kHeadDim * kHead, kEmbd), "blk.0.attn_output.weight", 0.01F);
        add_z(ggml_new_tensor_1d(gctx.get(), GGML_TYPE_F32, kEmbd), "blk.0.ffn_norm.weight", 1.0F);
        add_z(ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, kEmbd, kFf), "blk.0.ffn_gate.weight", 0.01F);
        add_z(ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, kFf, kEmbd), "blk.0.ffn_down.weight", 0.01F);
        add_z(ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, kEmbd, kFf), "blk.0.ffn_up.weight", 0.01F);
        REQUIRE(gguf_write_to_file(ctx.get(), nonq_path.string().c_str(), /*only_meta=*/false));
        std::filesystem::copy_file(sidecar_path, nonq_sidecar, std::filesystem::copy_options::overwrite_existing, ec);
        LoadOptions nopts = opts;
        nopts.model_path = nonq_path.string();
        LlamaCppBackend be;
        const Status st = be.Load(nopts);
        CHECK_FALSE(st.ok());
        CHECK(st.message.find("unsupported model architecture") != std::string::npos);
    }

    std::filesystem::remove_all(tmp_dir, ec);
}

TEST_CASE("llamacpp cplm sidecar: single-token CplmHead Score latency benchmark D2048 dc64 V32768") {
    const bool print_bench = (std::getenv("SONDER_PRINT_CPLM_BENCH") != nullptr);
    if (!print_bench) {
        // Fast smoke run in default CTest so suite stays crisp.
        const CplmHead head = BuildSynthHead(16, 64, 256, true, true, false, 123);
        CplmSession sess;
        sess.Init(&head);
        CplmWorkspace ws;
        std::vector<float> h(64, 0.1F), logits(256, 0.0F), out_lp(256, 0.0F);
        CplmScoreResult r{};
        REQUIRE(head.Score(sess, ws, h.data(), 1, logits.data(), nullptr, 0.0F, out_lp.data(), r));
        CHECK(SimplexError(out_lp) < 1.0e-5F);
        return;
    }

    constexpr std::size_t kD = 2048;
    constexpr std::size_t kDc = 64;
    constexpr std::size_t kV = 32768;
    constexpr std::array<std::size_t, 3> kContexts{256, 4096, 8192};
    constexpr std::size_t kIters = 100;

    for (bool use_tilt : {false, true}) {
        const CplmHead head = BuildSynthHead(kDc, kD, kV, true, true, use_tilt, use_tilt ? 314u : 271u);
        std::mt19937 rng(1234);
        const std::vector<float> h = MakeVec(kD, rng, 0.4F);
        const std::vector<float> logits = MakeVec(kV, rng, 1.5F);
        std::vector<float> out_lp(kV, 0.0F);
        CplmWorkspace ws;
        ws.EnsureVocab(kV);
        ws.EnsureDim(kDc);

        CplmSession sess;
        sess.Init(&head);
        sess.Reserve(kContexts.back() + 16u);
        std::string err;

        for (std::size_t ctx_len : kContexts) {
            while (sess.size() < ctx_len - 1u) {
                const std::int32_t tok = (sess.size() == 0u) ? 1 : static_cast<std::int32_t>(2 + (sess.size() * 37u) % (kV - 4u));
                REQUIRE(sess.Append(head, h.data(), tok, nullptr, nullptr, &err));
            }
            const std::int32_t probe_tok = 42;
            CplmScoreResult r{};
            // Warmup
            for (std::size_t w = 0; w < 10; ++w) {
                REQUIRE(head.Score(sess, ws, h.data(), probe_tok, logits.data(), nullptr, 0.0F, out_lp.data(), r, false, &err));
            }
            std::vector<double> samples_us;
            samples_us.reserve(kIters);
            for (std::size_t it = 0; it < kIters; ++it) {
                const auto t0 = std::chrono::steady_clock::now();
                REQUIRE(head.Score(sess, ws, h.data(), probe_tok, logits.data(), nullptr, 0.0F, out_lp.data(), r, false, &err));
                const auto t1 = std::chrono::steady_clock::now();
                samples_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            }
            std::sort(samples_us.begin(), samples_us.end());
            const double p50 = samples_us[samples_us.size() / 2u];
            const double p95 = samples_us[std::min(samples_us.size() - 1u, (samples_us.size() * 95u) / 100u)];
            CHECK(SimplexError(out_lp) < 1.0e-5F);
            std::cout << "[CPLM-SCORE-BENCH] mode=" << (use_tilt ? "icplm_ugate_tilt" : "icplm_ugate")
                      << " D=" << kD << " d_c=" << kDc << " V=" << kV << " ctx=" << ctx_len
                      << " | p50_us=" << p50 << " p95_us=" << p95
                      << " touched=" << r.touched_vocab << " gate=" << r.copy_gate << "\n";
        }
    }
}

namespace {
[[nodiscard]] float MaxAbsDiffVec(const std::vector<float>& a, const std::vector<float>& b) {
    REQUIRE(a.size() == b.size());
    float m = 0.0F;
    for (std::size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}
}  // namespace

TEST_CASE("cplm sidecar: Wave-9 NIT bigram overflow falls back cleanly to unigram") {
    constexpr std::size_t kDc = 8, kD = 16, kV = 32;
    CplmConfig cfg{};
    cfg.dim = kDc;
    cfg.hidden_size = kD;
    cfg.vocab_size = kV;
    cfg.use_induction = true;
    cfg.use_uncertainty_gate = true;
    cfg.use_support_tilt = true;
    cfg.use_novel_lexical_mem = true;
    cfg.lexical_top_k = 2;

    std::mt19937 rng(7711);
    auto base_head = BuildSynthHead(kDc, kD, kV, true, true, true, 7711u);
    CplmWeights w_uni_only = base_head.weights();
    w_uni_only.novel_lex_gate_w.assign(kCplmNovelLexGateFeatures, 0.2F);
    w_uni_only.novel_lex_gate_b = 2.0F;
    w_uni_only.lex_uni_keys = {7};
    w_uni_only.lex_uni_ids = {21, 22};
    w_uni_only.lex_uni_cnts = {3.0F, 1.0F};
    w_uni_only.lex_bi_keys.clear();
    w_uni_only.lex_bi_ids.clear();
    w_uni_only.lex_bi_cnts.clear();

    CplmWeights w_bi_overflow = w_uni_only;
    // Bigram (prev=5, cur=7) with two unseen candidates whose float sum overflows to +inf.
    w_bi_overflow.lex_bi_keys = {(static_cast<std::int64_t>(5) << 32u) | 7};
    w_bi_overflow.lex_bi_ids = {25, 26};
    w_bi_overflow.lex_bi_cnts = {std::numeric_limits<float>::max(), std::numeric_limits<float>::max()};

    CplmHead h_uni, h_ovr;
    std::string err;
    REQUIRE_MESSAGE(CplmHead::BuildFromWeights(cfg, w_uni_only, h_uni, err), err);
    REQUIRE_MESSAGE(CplmHead::BuildFromWeights(cfg, w_bi_overflow, h_ovr, err), err);

    const std::vector<float> h = MakeVec(kD, rng, 0.35F);
    const std::vector<float> logits = MakeVec(kV, rng, 1.0F);
    CplmWorkspace ws_u, ws_o;
    ws_u.EnsureVocab(kV); ws_u.EnsureDim(kDc);
    ws_o.EnsureVocab(kV); ws_o.EnsureDim(kDc);
    CplmSession su, so;
    su.Init(&h_uni);
    so.Init(&h_ovr);
    REQUIRE(su.Append(h_uni, h.data(), 5, nullptr, nullptr, &err));
    REQUIRE(so.Append(h_ovr, h.data(), 5, nullptr, nullptr, &err));

    std::vector<float> lp_uni(kV, 0.0F), lp_ovr(kV, 0.0F);
    CplmScoreResult ru{}, ro{};
    REQUIRE(h_uni.Score(su, ws_u, h.data(), 7, logits.data(), nullptr, 0.0F, lp_uni.data(), ru, true, &err));
    REQUIRE(h_ovr.Score(so, ws_o, h.data(), 7, logits.data(), nullptr, 0.0F, lp_ovr.data(), ro, true, &err));

    CHECK(ru.novel_lex_alpha > 0.0F);
    CHECK(ro.novel_lex_alpha == doctest::Approx(ru.novel_lex_alpha).epsilon(1e-6));
    CHECK(MaxAbsDiffVec(lp_uni, lp_ovr) == 0.0F);
    CHECK(SimplexError(lp_ovr) < 1.0e-5F);
}

TEST_CASE("cplm sidecar: Wave-10 CSR v1 inline self-contained parity and fail-closed checks") {
    constexpr std::size_t kDc = 8u, kD = 16u, kV = 64u, kTopK = 3u;
    const CplmHead base = BuildSynthHead(kDc, kD, kV, true, true, true, 90210u);
    const CplmWeights& bw = base.weights();

    auto append_f32 = [](std::vector<std::uint8_t>& buf, const std::vector<float>& vals) {
        for (float f : vals) {
            const std::uint32_t u = std::bit_cast<std::uint32_t>(f);
            buf.push_back(static_cast<std::uint8_t>(u & 0xFFu));
            buf.push_back(static_cast<std::uint8_t>((u >> 8u) & 0xFFu));
            buf.push_back(static_cast<std::uint8_t>((u >> 16u) & 0xFFu));
            buf.push_back(static_cast<std::uint8_t>((u >> 24u) & 0xFFu));
        }
    };
    auto append_u32 = [](std::vector<std::uint8_t>& buf, std::uint32_t u) {
        buf.push_back(static_cast<std::uint8_t>(u & 0xFFu));
        buf.push_back(static_cast<std::uint8_t>((u >> 8u) & 0xFFu));
        buf.push_back(static_cast<std::uint8_t>((u >> 16u) & 0xFFu));
        buf.push_back(static_cast<std::uint8_t>((u >> 24u) & 0xFFu));
    };
    auto append_u16 = [](std::vector<std::uint8_t>& buf, std::uint16_t u) {
        buf.push_back(static_cast<std::uint8_t>(u & 0xFFu));
        buf.push_back(static_cast<std::uint8_t>((u >> 8u) & 0xFFu));
    };
    auto append_i64 = [](std::vector<std::uint8_t>& buf, std::int64_t s) {
        const std::uint64_t u = static_cast<std::uint64_t>(s);
        for (int b = 0; b < 8; ++b) {
            buf.push_back(static_cast<std::uint8_t>((u >> (b * 8)) & 0xFFu));
        }
    };

    struct BuildOpts {
        bool dense = false;
        bool u32_uni_cnts = false;
        bool unsorted_keys = false;
        bool bad_indptr = false;
        bool empty_row = false;
        bool non_canonical_order = false;
        bool duplicate_id = false;
        std::string format = "csr_v1";
        std::string vocab_meta = "64";
        std::string shift_meta = "16";
        std::string overlap_meta;
    };

    auto build_sidecar = [&](const BuildOpts& opts) -> std::vector<std::uint8_t> {
        std::vector<std::uint8_t> payload;
        std::string json = "{\"__metadata__\":{";
        json += "\"orrery_cplm_dim\":\"" + std::to_string(kDc) + "\",";
        json += "\"orrery_cplm_use_induction\":\"1\",";
        json += "\"orrery_cplm_use_pmi_prior\":\"0\",";
        json += "\"orrery_cplm_use_uncertainty_gate\":\"1\",";
        json += "\"orrery_cplm_use_support_tilt\":\"1\",";
        json += "\"orrery_cplm_use_novel_lexical_mem\":\"1\",";
        json += "\"orrery_cplm_lexical_top_k\":\"" + std::to_string(kTopK) + "\"";
        if (!opts.dense) {
            json += ",\"orrery_cplm_lex_format\":\"" + opts.format + "\"";
            json += ",\"orrery_cplm_lex_vocab_size\":\"" + opts.vocab_meta + "\"";
            json += ",\"orrery_cplm_lex_uni_rows\":\"2\"";
            json += ",\"orrery_cplm_lex_bi_rows\":\"1\"";
            json += ",\"orrery_cplm_lex_uni_nnz\":\"" + std::to_string(opts.empty_row ? 2 : 3) + "\"";
            json += ",\"orrery_cplm_lex_bi_nnz\":\"2\"";
            json += ",\"orrery_cplm_lex_uni_keys_dtype\":\"U16\"";
            json += ",\"orrery_cplm_lex_bi_keys_dtype\":\"U32\"";
            json += ",\"orrery_cplm_lex_bi_key_shift\":\"" + opts.shift_meta + "\"";
            json += ",\"orrery_cplm_lex_indptr_dtype\":\"U32\"";
            json += ",\"orrery_cplm_lex_ids_dtype\":\"U16\"";
            json += ",\"orrery_cplm_lex_uni_cnts_dtype\":\"" + std::string(opts.u32_uni_cnts ? "U32" : "U16") + "\"";
            json += ",\"orrery_cplm_lex_bi_cnts_dtype\":\"U16\"";
        }
        if (!opts.overlap_meta.empty()) {
            json += ",\"orrery_cplm_lex_overlap_detected\":\"" + opts.overlap_meta + "\"";
        }
        json += "}";

        auto add_t = [&](const std::string& name, const std::string& dtype,
                         const std::string& shape_json, auto&& write_fn) {
            const std::size_t off0 = payload.size();
            write_fn(payload);
            const std::size_t off1 = payload.size();
            json += ",\"" + name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":" + shape_json +
                    ",\"data_offsets\":[" + std::to_string(off0) + "," + std::to_string(off1) + "]}";
        };
        auto add_f = [&](const std::string& name, const std::string& shape_json, const std::vector<float>& vals) {
            add_t(name, "F32", shape_json, [&](std::vector<std::uint8_t>& b) { append_f32(b, vals); });
        };
        auto add_s = [&](const std::string& name, float val) {
            add_f(name, "[1]", {val});
        };

        const std::string sd = "[" + std::to_string(kDc) + "," + std::to_string(kD) + "]";
        const std::string sdc = "[" + std::to_string(kDc) + "]";
        const std::string sdd = "[" + std::to_string(kD) + "]";
        add_f("cplm_head.q_sym_proj.weight", sd, bw.q_sym_proj);
        add_f("cplm_head.k_sym_proj.weight", sd, bw.k_sym_proj);
        add_f("cplm_head.q_sym_norm.weight", sdc, bw.q_sym_norm);
        add_f("cplm_head.k_sym_norm.weight", sdc, bw.k_sym_norm);
        add_f("cplm_head.w_copy_sym", sdd, bw.w_copy_sym);
        add_s("cplm_head.copy_sym_bias", bw.copy_sym_bias);
        add_f("cplm_head.k_sym_sink", sdc, bw.k_sym_sink);
        add_s("cplm_head.sink_sym_bias", bw.sink_sym_bias);
        add_f("cplm_head.q_ind_proj.weight", sd, bw.q_ind_proj);
        add_f("cplm_head.k_ind_proj.weight", sd, bw.k_ind_proj);
        add_f("cplm_head.q_ind_norm.weight", sdc, bw.q_ind_norm);
        add_f("cplm_head.k_ind_norm.weight", sdc, bw.k_ind_norm);
        add_f("cplm_head.w_copy_ind", sdd, bw.w_copy_ind);
        add_s("cplm_head.copy_ind_bias", bw.copy_ind_bias);
        add_f("cplm_head.k_ind_sink", sdc, bw.k_ind_sink);
        add_s("cplm_head.sink_ind_bias", bw.sink_ind_bias);
        add_s("cplm_head.sink_ind_len_scale", bw.sink_ind_len_scale);
        add_s("cplm_head.ssmax_ind", bw.ssmax_ind);
        add_f("cplm_head.sfx_weights", "[3]", {bw.sfx_weights[0], bw.sfx_weights[1], bw.sfx_weights[2]});
        add_s("cplm_head.raw_recency", bw.raw_recency);
        add_f("cplm_head.router_gate_prior", "[10,2]", bw.router_gate_prior);
        add_f("cplm_head.router_gate_fc1.weight", "[16,10]", bw.router_gate_fc1_w);
        add_f("cplm_head.router_gate_fc1.bias", "[16]", bw.router_gate_fc1_b);
        add_f("cplm_head.router_gate_fc2.weight", "[2,16]", bw.router_gate_fc2_w);
        add_f("cplm_head.support_tilt_proj.weight", "[1,12]", bw.support_tilt_w);
        add_s("cplm_head.support_tilt_proj.bias", bw.support_tilt_b);
        add_f("cplm_head.novel_lex_gate_proj.weight", "[1,14]", std::vector<float>(14, 0.15F));
        add_s("cplm_head.novel_lex_gate_proj.bias", 1.5F);

        if (opts.dense) {
            add_t("cplm_head.lex_uni_keys", "I64", "[2]", [&](auto& b) { append_i64(b, 5); append_i64(b, 9); });
            add_t("cplm_head.lex_uni_ids", "I32", "[2,3]", [&](auto& b) {
                append_u32(b, 20); append_u32(b, 21); append_u32(b, static_cast<std::uint32_t>(kV));
                append_u32(b, 22); append_u32(b, static_cast<std::uint32_t>(kV)); append_u32(b, static_cast<std::uint32_t>(kV));
            });
            add_f("cplm_head.lex_uni_cnts", "[2,3]", {12.0F, 5.0F, 0.0F, 7.0F, 0.0F, 0.0F});
            add_t("cplm_head.lex_bi_keys", "I64", "[1]", [&](auto& b) { append_i64(b, (5LL << 32) | 9LL); });
            add_t("cplm_head.lex_bi_ids", "I32", "[1,3]", [&](auto& b) {
                append_u32(b, 30); append_u32(b, 31); append_u32(b, static_cast<std::uint32_t>(kV));
            });
            add_f("cplm_head.lex_bi_cnts", "[1,3]", {9.0F, 4.0F, 0.0F});
        } else {
            add_t("cplm_head.lex_uni_keys", "U16", "[2]", [&](auto& b) {
                if (opts.unsorted_keys) { append_u16(b, 9); append_u16(b, 5); }
                else { append_u16(b, 5); append_u16(b, 9); }
            });
            add_t("cplm_head.lex_uni_indptr", "U32", "[3]", [&](auto& b) {
                if (opts.empty_row) { append_u32(b, 0); append_u32(b, 0); append_u32(b, 2); }
                else if (opts.bad_indptr) { append_u32(b, 0); append_u32(b, 2); append_u32(b, 99); }
                else { append_u32(b, 0); append_u32(b, 2); append_u32(b, 3); }
            });
            const std::uint16_t id0 = 20, id1 = opts.duplicate_id ? 20 : 21;
            add_t("cplm_head.lex_uni_ids", "U16", opts.empty_row ? "[2]" : "[3]", [&](auto& b) {
                append_u16(b, id0); append_u16(b, id1);
                if (!opts.empty_row) append_u16(b, 22);
            });
            const std::uint32_t c0 = opts.u32_uni_cnts ? 70000u : (opts.non_canonical_order ? 5u : 12u);
            const std::uint32_t c1 = opts.non_canonical_order ? 12u : 5u;
            if (opts.u32_uni_cnts) {
                add_t("cplm_head.lex_uni_cnts", "U32", "[3]", [&](auto& b) {
                    append_u32(b, c0); append_u32(b, c1); append_u32(b, 7u);
                });
            } else {
                add_t("cplm_head.lex_uni_cnts", "U16", opts.empty_row ? "[2]" : "[3]", [&](auto& b) {
                    append_u16(b, static_cast<std::uint16_t>(c0));
                    append_u16(b, static_cast<std::uint16_t>(c1));
                    if (!opts.empty_row) append_u16(b, 7u);
                });
            }
            add_t("cplm_head.lex_bi_keys", "U32", "[1]", [&](auto& b) { append_u32(b, (5u << 16u) | 9u); });
            add_t("cplm_head.lex_bi_indptr", "U32", "[2]", [&](auto& b) { append_u32(b, 0); append_u32(b, 2); });
            add_t("cplm_head.lex_bi_ids", "U16", "[2]", [&](auto& b) { append_u16(b, 30); append_u16(b, 31); });
            add_t("cplm_head.lex_bi_cnts", "U16", "[2]", [&](auto& b) { append_u16(b, 9); append_u16(b, 4); });
        }
        json += "}";

        std::vector<std::uint8_t> out;
        out.reserve(8u + json.size() + payload.size());
        const std::uint64_t hlen = json.size();
        for (int b = 0; b < 8; ++b) out.push_back(static_cast<std::uint8_t>((hlen >> (b * 8)) & 0xFFu));
        out.insert(out.end(), json.begin(), json.end());
        out.insert(out.end(), payload.begin(), payload.end());
        return out;
    };

    // 1. Self-contained inline parity: dense_v1 vs csr_v1 u16/u16 == exact 0.0F, plus u32 70000 fallback.
    auto make_opts = [](auto fn) {
        BuildOpts o{};
        fn(o);
        return o;
    };
    std::string err;
    CplmHead h_dense, h_u16, h_u32;
    const auto b_dense = build_sidecar(make_opts([](BuildOpts& o) { o.dense = true; }));
    const auto b_u16 = build_sidecar(BuildOpts{});
    const auto b_u32 = build_sidecar(make_opts([](BuildOpts& o) { o.u32_uni_cnts = true; }));
    REQUIRE_MESSAGE(CplmHead::LoadFromMemory(b_dense.data(), b_dense.size(), kD, kV, h_dense, err), err);
    REQUIRE_MESSAGE(CplmHead::LoadFromMemory(b_u16.data(), b_u16.size(), kD, kV, h_u16, err), err);
    REQUIRE_MESSAGE(CplmHead::LoadFromMemory(b_u32.data(), b_u32.size(), kD, kV, h_u32, err), err);
    // Verify native compact CSR storage and zero leftover legacy dense vectors.
    CHECK(h_dense.weights().lex_uni_keys.empty());
    CHECK(h_dense.weights().lex_uni_keys.capacity() == 0u);
    CHECK(h_dense.weights().lex_uni_ids.empty());
    CHECK(h_dense.weights().lex_uni_cnts.empty());
    CHECK(h_dense.weights().lex_bi_keys.empty());
    CHECK(h_dense.weights().lex_bi_ids.empty());
    CHECK(h_dense.weights().lex_bi_cnts.empty());
    CHECK(h_u16.weights().lex_uni_keys.empty());
    CHECK(h_u16.weights().lex_uni_keys.capacity() == 0u);
    CHECK(h_u16.weights().lex_bi_keys.empty());
    CHECK(h_u16.weights().lex_bi_keys.capacity() == 0u);
    CHECK(h_dense.weights().lex_uni_csr.compact_u16_vocab);
    CHECK(h_dense.weights().lex_uni_csr.cnts_is_u16);
    CHECK(h_dense.weights().lex_uni_csr.keys_uni_u16 == h_u16.weights().lex_uni_csr.keys_uni_u16);
    CHECK(h_dense.weights().lex_uni_csr.indptr == h_u16.weights().lex_uni_csr.indptr);
    CHECK(h_dense.weights().lex_uni_csr.ids_u16 == h_u16.weights().lex_uni_csr.ids_u16);
    CHECK(h_dense.weights().lex_uni_csr.cnts_u16 == h_u16.weights().lex_uni_csr.cnts_u16);
    CHECK(h_dense.weights().lex_bi_csr.keys_bi_u32.empty());
    CHECK(h_u16.weights().lex_bi_csr.keys_bi_u32.empty());
    CHECK(h_u16.weights().lex_bi_csr.keys_bi_u32.capacity() == 0u);
    CHECK(h_dense.weights().lex_bi_csr.prev_offsets == h_u16.weights().lex_bi_csr.prev_offsets);
    CHECK(h_dense.weights().lex_bi_csr.cur_keys_u16 == h_u16.weights().lex_bi_csr.cur_keys_u16);
    CHECK(h_u16.weights().lex_bi_csr.dir_vocab_size == kV);
    CHECK(h_dense.weights().lex_bi_csr.indptr == h_u16.weights().lex_bi_csr.indptr);
    CHECK(h_dense.weights().lex_bi_csr.ids_u16 == h_u16.weights().lex_bi_csr.ids_u16);
    CHECK(h_dense.weights().lex_bi_csr.cnts_u16 == h_u16.weights().lex_bi_csr.cnts_u16);
    CHECK(h_u16.LexicalResidentBytes() == h_dense.LexicalResidentBytes());
    CHECK(h_u16.LexicalAllocatedBytes() == h_u16.LexicalResidentBytes());
    CHECK_FALSE(h_u32.weights().lex_uni_csr.cnts_is_u16);
    REQUIRE(!h_u32.weights().lex_uni_csr.cnts_f32.empty());
    CHECK(h_u32.weights().lex_uni_csr.cnts_f32[0] == 70000.0F);
    CHECK(h_u32.weights().lex_bi_csr.cnts_is_u16);

    std::mt19937 rng(20261226u);
    const std::vector<float> h = MakeVec(kD, rng, 0.35F);
    const std::vector<float> logits = MakeVec(kV, rng, 1.0F);
    CplmWorkspace wd, wc;
    wd.EnsureVocab(kV); wd.EnsureDim(kDc);
    wc.EnsureVocab(kV); wc.EnsureDim(kDc);
    CplmSession sd, sc;
    sd.Init(&h_dense);
    sc.Init(&h_u16);
    for (std::int32_t tok : {std::int32_t{5}, std::int32_t{9}}) {
        std::vector<float> lpd(kV), lpc(kV);
        CplmScoreResult rd{}, rc{};
        REQUIRE(h_dense.Score(sd, wd, h.data(), tok, logits.data(), nullptr, 0.0F, lpd.data(), rd, true, &err));
        REQUIRE(h_u16.Score(sc, wc, h.data(), tok, logits.data(), nullptr, 0.0F, lpc.data(), rc, true, &err));
        CHECK(MaxAbsDiffVec(lpd, lpc) == 0.0F);
    }

    // 2. Inline fail-closed negative cases (always run on CI with zero external paths).
    const std::vector<BuildOpts> bad_cases = {
        make_opts([](BuildOpts& o) { o.unsorted_keys = true; }),
        make_opts([](BuildOpts& o) { o.bad_indptr = true; }),
        make_opts([](BuildOpts& o) { o.empty_row = true; }),
        make_opts([](BuildOpts& o) { o.non_canonical_order = true; }),
        make_opts([](BuildOpts& o) { o.duplicate_id = true; }),
        make_opts([](BuildOpts& o) { o.format = "csr_v9"; }),
        make_opts([](BuildOpts& o) { o.vocab_meta = "63"; }),
        make_opts([](BuildOpts& o) { o.shift_meta = "32"; }),
        make_opts([](BuildOpts& o) { o.overlap_meta = "1"; }),
    };
    for (const auto& bc : bad_cases) {
        const auto bad_bytes = build_sidecar(bc);
        CplmHead bad_head;
        err.clear();
        CHECK_FALSE(CplmHead::LoadFromMemory(bad_bytes.data(), bad_bytes.size(), kD, kV, bad_head, err));
        CHECK(!err.empty());
    }
    {
        CplmHead bad_head;
        err.clear();
        CHECK_FALSE(CplmHead::LoadFromMemory(b_u16.data(), b_u16.size() - 4u, kD, kV, bad_head, err));
        CHECK(!err.empty());
    }

    // 3. Optional external cross-language fixtures driven solely by `ORRERY_CSR_FIXTURES_DIR`.
    const char* env_dir = std::getenv("ORRERY_CSR_FIXTURES_DIR");
    if (env_dir != nullptr && env_dir[0] != '\0') {
        const std::filesystem::path fix_dir(env_dir);
        constexpr std::size_t kExpectedD = 32u;
        constexpr std::size_t kExpectedV = 512u;
        CplmHead f_dense, f_u16, f_u32_fb, f_u32_both, f_bad;
        REQUIRE_MESSAGE(CplmHead::LoadFromSafetensors(
            fix_dir / "cplm_dense_legacy.gguf.cplm.safetensors", kExpectedD, kExpectedV, f_dense, err), err);
        REQUIRE_MESSAGE(CplmHead::LoadFromSafetensors(
            fix_dir / "cplm_csr_u16_u16.gguf.cplm.safetensors", kExpectedD, kExpectedV, f_u16, err), err);
        REQUIRE_MESSAGE(CplmHead::LoadFromSafetensors(
            fix_dir / "cplm_csr_u32_fallback.gguf.cplm.safetensors", kExpectedD, kExpectedV, f_u32_fb, err), err);
        REQUIRE_MESSAGE(CplmHead::LoadFromSafetensors(
            fix_dir / "cplm_csr_u32_both.gguf.cplm.safetensors", kExpectedD, kExpectedV, f_u32_both, err), err);
        CHECK(f_dense.weights().lex_uni_keys.empty());
        CHECK(f_u16.weights().lex_uni_keys.empty());
        CHECK(f_dense.weights().lex_uni_csr.keys_uni_u16 == f_u16.weights().lex_uni_csr.keys_uni_u16);
        CHECK(f_dense.weights().lex_uni_csr.indptr == f_u16.weights().lex_uni_csr.indptr);
        CHECK(f_dense.weights().lex_uni_csr.ids_u16 == f_u16.weights().lex_uni_csr.ids_u16);
        CHECK(f_u16.weights().lex_uni_csr.cnts_is_u16);
        CHECK(f_u16.weights().lex_bi_csr.cnts_is_u16);
        CHECK_FALSE(f_u32_both.weights().lex_bi_csr.cnts_is_u16);
        REQUIRE(f_dense.weights().lex_bi_csr.cnts_is_u16);
        REQUIRE(f_dense.weights().lex_bi_csr.cnts_u16.size() == f_u32_both.weights().lex_bi_csr.cnts_f32.size());
        for (std::size_t i = 0; i < f_dense.weights().lex_bi_csr.cnts_u16.size(); ++i) {
            CHECK(static_cast<float>(f_dense.weights().lex_bi_csr.cnts_u16[i]) ==
                  f_u32_both.weights().lex_bi_csr.cnts_f32[i]);
        }
        CHECK_FALSE(f_u32_fb.weights().lex_uni_csr.cnts_is_u16);
        REQUIRE(!f_u32_fb.weights().lex_uni_csr.cnts_f32.empty());
        CHECK(f_u32_fb.weights().lex_uni_csr.cnts_f32[0] == 70000.0F);
        // Score parity across external dense_v1 and csr_v1 u16/u16 golden fixtures.
        std::mt19937 fx_rng(314159u);
        const std::vector<float> fx_h = MakeVec(kExpectedD, fx_rng, 0.35F);
        const std::vector<float> fx_logits = MakeVec(kExpectedV, fx_rng, 1.0F);
        CplmWorkspace fw_d, fw_c;
        fw_d.EnsureVocab(kExpectedV); fw_d.EnsureDim(16u);
        fw_c.EnsureVocab(kExpectedV); fw_c.EnsureDim(16u);
        CplmSession fs_d, fs_c;
        fs_d.Init(&f_dense);
        fs_c.Init(&f_u16);
        for (std::int32_t tok : {std::int32_t{5}, std::int32_t{9}, std::int32_t{12}, std::int32_t{20}}) {
            std::vector<float> lp_d(kExpectedV), lp_c(kExpectedV);
            CplmScoreResult r_d{}, r_c{};
            REQUIRE(f_dense.Score(fs_d, fw_d, fx_h.data(), tok, fx_logits.data(), nullptr, 0.0F, lp_d.data(), r_d, true, &err));
            REQUIRE(f_u16.Score(fs_c, fw_c, fx_h.data(), tok, fx_logits.data(), nullptr, 0.0F, lp_c.data(), r_c, true, &err));
            CHECK(MaxAbsDiffVec(lp_d, lp_c) == 0.0F);
        }
        CHECK_FALSE(CplmHead::LoadFromSafetensors(
            fix_dir / "cplm_csr_malformed_unsorted_keys.gguf.cplm.safetensors", kExpectedD, kExpectedV, f_bad, err));
        CHECK_FALSE(CplmHead::LoadFromSafetensors(
            fix_dir / "cplm_csr_malformed_bad_indptr.gguf.cplm.safetensors", kExpectedD, kExpectedV, f_bad, err));
    }
}

TEST_CASE("cplm sidecar: Wave-11 large-vocab (>65536) CSR fallback and non-integer f32 counts") {
    constexpr std::size_t kDc = 8u, kD = 16u, kV = 65537u, kTopK = 3u;
    CplmConfig cfg{};
    cfg.dim = kDc;
    cfg.hidden_size = kD;
    cfg.vocab_size = kV;
    cfg.use_induction = true;
    cfg.use_uncertainty_gate = true;
    cfg.use_support_tilt = true;
    cfg.use_novel_lexical_mem = true;
    cfg.lexical_top_k = kTopK;

    CplmHead base = BuildSynthHead(kDc, kD, kV, true, true, true, 65537u);
    CplmWeights w = base.weights();
    w.novel_lex_gate_w.assign(kCplmNovelLexGateFeatures, 0.1F);
    w.novel_lex_gate_b = 1.5F;
    w.lex_uni_keys = {65536};
    w.lex_uni_ids = {65536, 100, static_cast<std::int32_t>(kV)};
    w.lex_uni_cnts = {3.5F, 1.25F, 0.0F};
    w.lex_bi_keys = {(static_cast<std::int64_t>(42) << 32u) | 65536};
    w.lex_bi_ids = {50000, 65536, static_cast<std::int32_t>(kV)};
    w.lex_bi_cnts = {7.0F, 2.0F, 0.0F};

    CplmHead head;
    std::string err;
    REQUIRE_MESSAGE(CplmHead::BuildFromWeights(cfg, std::move(w), head, err), err);
    CHECK_FALSE(head.weights().lex_uni_csr.compact_u16_vocab);
    CHECK_FALSE(head.weights().lex_uni_csr.cnts_is_u16);
    CHECK(head.weights().lex_uni_csr.keys_uni_u32 == std::vector<std::uint32_t>{65536u});
    CHECK(head.weights().lex_uni_csr.ids_u32 == std::vector<std::uint32_t>{65536u, 100u});
    CHECK_FALSE(head.weights().lex_bi_csr.compact_u16_vocab);
    CHECK(head.weights().lex_bi_csr.cnts_is_u16);
    CHECK(head.weights().lex_bi_csr.keys_bi_u64 ==
          std::vector<std::uint64_t>{(std::uint64_t{42} << 32u) | 65536ULL});
    CHECK(head.weights().lex_uni_keys.empty());
    CHECK(head.weights().lex_bi_keys.empty());
    CHECK(head.LexicalResidentBytes() ==
          (sizeof(std::uint32_t) + 2u * sizeof(std::uint32_t) + 2u * sizeof(std::uint32_t) + 2u * sizeof(float)) +
          (sizeof(std::uint64_t) + 2u * sizeof(std::uint32_t) + 2u * sizeof(std::uint32_t) + 2u * sizeof(std::uint16_t)));

    std::mt19937 rng(991122u);
    const std::vector<float> h = MakeVec(kD, rng, 0.25F);
    const std::vector<float> logits = MakeVec(kV, rng, 1.0F);
    CplmWorkspace ws;
    ws.EnsureVocab(kV); ws.EnsureDim(kDc);
    CplmSession sess;
    sess.Init(&head);
    REQUIRE(sess.Append(head, h.data(), 42, nullptr, nullptr, &err));
    std::vector<float> lp(kV);
    CplmScoreResult r{};
    REQUIRE(head.Score(sess, ws, h.data(), 65536, logits.data(), nullptr, 0.0F, lp.data(), r, true, &err));
    CHECK(r.novel_lex_alpha > 0.0F);
    CHECK(SimplexError(lp) < 1.0e-5F);
}

TEST_CASE("cplm sidecar: Wave-11 V==65536 boundary, INT32_MAX vocab guard, and dangling CSR rejection") {
    constexpr std::size_t kDc = 8u, kD = 16u, kTopK = 2u;

    // 1. Exact V == 65536 stays in compact u16/u32 mode and handles token ID 65535 without truncation/collision.
    {
        constexpr std::size_t kV = 65536u;
        CplmConfig cfg{};
        cfg.dim = kDc;
        cfg.hidden_size = kD;
        cfg.vocab_size = kV;
        cfg.use_induction = true;
        cfg.use_uncertainty_gate = true;
        cfg.use_support_tilt = true;
        cfg.use_novel_lexical_mem = true;
        cfg.lexical_top_k = kTopK;

        CplmHead base = BuildSynthHead(kDc, kD, kV, true, true, true, 65536u);
        CplmWeights w = base.weights();
        w.novel_lex_gate_w.assign(kCplmNovelLexGateFeatures, 0.1F);
        w.novel_lex_gate_b = 1.5F;
        w.lex_uni_keys = {65535};
        w.lex_uni_ids = {65535, static_cast<std::int32_t>(kV)};
        w.lex_uni_cnts = {4.0F, 0.0F};
        w.lex_bi_keys = {(static_cast<std::int64_t>(65535) << 32u) | 65535};
        w.lex_bi_ids = {65535, 123};
        w.lex_bi_cnts = {6.0F, 2.0F};

        CplmHead head;
        std::string err;
        REQUIRE_MESSAGE(CplmHead::BuildFromWeights(cfg, std::move(w), head, err), err);
        CHECK(head.weights().lex_uni_csr.compact_u16_vocab);
        CHECK(head.weights().lex_uni_csr.cnts_is_u16);
        CHECK(head.weights().lex_uni_csr.keys_uni_u16 == std::vector<std::uint16_t>{65535u});
        CHECK(head.weights().lex_uni_csr.ids_u16 == std::vector<std::uint16_t>{65535u});
        CHECK(head.weights().lex_bi_csr.keys_bi_u32.empty());
        CHECK(head.weights().lex_bi_csr.keys_bi_u32.capacity() == 0u);
        CHECK(head.weights().lex_bi_csr.dir_vocab_size == 65536u);
        CHECK(head.weights().lex_bi_csr.prev_offsets.size() == 65537u);
        CHECK(head.weights().lex_bi_csr.prev_offsets[65535u] == 0u);
        CHECK(head.weights().lex_bi_csr.prev_offsets[65536u] == 1u);
        CHECK(head.weights().lex_bi_csr.cur_keys_u16 == std::vector<std::uint16_t>{65535u});
        CHECK(head.weights().lex_bi_csr.ids_u16 == std::vector<std::uint16_t>{65535u, 123u});
        CHECK(head.weights().lex_uni_keys.capacity() == 0u);
        CHECK(head.weights().lex_bi_keys.capacity() == 0u);

        std::mt19937 rng(655360u);
        const std::vector<float> h = MakeVec(kD, rng, 0.25F);
        const std::vector<float> logits = MakeVec(kV, rng, 1.0F);
        CplmWorkspace ws;
        ws.EnsureVocab(kV); ws.EnsureDim(kDc);
        CplmSession sess;
        sess.Init(&head);
        REQUIRE(sess.Append(head, h.data(), 65535, nullptr, nullptr, &err));
        std::vector<float> lp(kV);
        CplmScoreResult r{};
        REQUIRE(head.Score(sess, ws, h.data(), 65535, logits.data(), nullptr, 0.0F, lp.data(), r, true, &err));
        CHECK(r.novel_lex_alpha > 0.0F);
        CHECK(SimplexError(lp) < 1.0e-5F);
    }

    // 2. BuildFromWeights rejects cfg.vocab_size > INT32_MAX fail-closed.
    {
        CplmConfig cfg{};
        cfg.dim = kDc;
        cfg.hidden_size = kD;
        cfg.vocab_size = static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) + 1u;
        CplmWeights w{};
        CplmHead head;
        std::string err;
        CHECK_FALSE(CplmHead::BuildFromWeights(cfg, std::move(w), head, err));
        CHECK(err.find("INT32_MAX") != std::string::npos);
    }

    // 3. Rejects corrupt CSR (rows == 0, nnz != 0) co-supplied with legacy vectors.
    {
        constexpr std::size_t kV = 64u;
        CplmConfig cfg{};
        cfg.dim = kDc;
        cfg.hidden_size = kD;
        cfg.vocab_size = kV;
        cfg.use_induction = true;
        cfg.use_uncertainty_gate = true;
        cfg.use_support_tilt = true;
        cfg.use_novel_lexical_mem = true;
        cfg.lexical_top_k = kTopK;

        CplmHead base = BuildSynthHead(kDc, kD, kV, true, true, true, 4242u);
        CplmWeights w = base.weights();
        w.novel_lex_gate_w.assign(kCplmNovelLexGateFeatures, 0.1F);
        w.novel_lex_gate_b = 1.0F;
        w.lex_uni_keys = {5};
        w.lex_uni_ids = {10, static_cast<std::int32_t>(kV)};
        w.lex_uni_cnts = {3.0F, 0.0F};
        w.lex_uni_csr.rows = 0u;
        w.lex_uni_csr.nnz = 1u;
        CHECK(w.lex_uni_csr.has_any_storage());

        CplmHead head;
        std::string err;
        CHECK_FALSE(CplmHead::BuildFromWeights(cfg, std::move(w), head, err));
        CHECK(err.find("both native CSR and legacy") != std::string::npos);
    }
}

namespace {
template <typename HeadT>
std::size_t QueryLexResidentBytes(const HeadT& head) noexcept {
    if constexpr (requires(const HeadT& hh) { hh.LexicalResidentBytes(); }) {
        return head.LexicalResidentBytes();
    } else {
        const auto& w = head.weights();
        return w.lex_uni_keys.size() * sizeof(std::int64_t) +
               w.lex_uni_ids.size() * sizeof(std::int32_t) +
               w.lex_uni_cnts.size() * sizeof(float) +
               w.lex_bi_keys.size() * sizeof(std::int64_t) +
               w.lex_bi_ids.size() * sizeof(std::int32_t) +
               w.lex_bi_cnts.size() * sizeof(float);
    }
}

template <typename HeadT>
std::size_t QueryLexAllocatedBytes(const HeadT& head) noexcept {
    if constexpr (requires(const HeadT& hh) { hh.LexicalAllocatedBytes(); }) {
        return head.LexicalAllocatedBytes();
    } else {
        const auto& w = head.weights();
        return w.lex_uni_keys.capacity() * sizeof(std::int64_t) +
               w.lex_uni_ids.capacity() * sizeof(std::int32_t) +
               w.lex_uni_cnts.capacity() * sizeof(float) +
               w.lex_bi_keys.capacity() * sizeof(std::int64_t) +
               w.lex_bi_ids.capacity() * sizeof(std::int32_t) +
               w.lex_bi_cnts.capacity() * sizeof(float);
    }
}

template <typename HeadT = CplmHead>
constexpr bool HasNativeCsrApi() noexcept {
    return requires(const HeadT& hh) { hh.LexicalResidentBytes(); };
}
}  // namespace

TEST_CASE("cplm sidecar: Wave-11 e1-scale CSR RAM and Score latency benchmark") {
    const char* out_path_env = std::getenv("SONDER_CPLM_CSR_BENCH_OUT");
    if (out_path_env == nullptr || out_path_env[0] == '\0') {
        return;
    }

    constexpr std::size_t kDc = 64u;
    constexpr std::size_t kD = 2048u;
    constexpr std::size_t kV = 32768u;
    constexpr std::size_t kTopK = 32u;
    constexpr std::size_t kMUni = 21955u;
    constexpr std::size_t kMBi = 385000u;
    constexpr std::size_t kIters = 100u;
    constexpr std::array<std::size_t, 2> kContexts{256u, 4096u};

    const CplmHead base = BuildSynthHead(kDc, kD, kV, true, true, true, 20261226u);
    const CplmWeights& bw = base.weights();

    // Build deterministic e1-scale tables with avg_nnz = 1.75 (pattern: 1,2,2,2 -> mean 1.75).
    auto row_nnz = [](std::size_t r) -> std::uint32_t {
        return ((r & 3u) == 0u) ? 1u : 2u;
    };

    std::vector<std::uint16_t> uni_keys(kMUni);
    std::vector<std::uint32_t> uni_indptr(kMUni + 1u, 0u);
    std::vector<std::uint16_t> uni_ids;
    std::vector<std::uint16_t> uni_cnts;
    uni_ids.reserve(kMUni * 2u);
    uni_cnts.reserve(kMUni * 2u);
    for (std::size_t r = 0; r < kMUni; ++r) {
        uni_keys[r] = static_cast<std::uint16_t>(r + 1u);
        const std::uint32_t len = row_nnz(r);
        uni_indptr[r + 1u] = uni_indptr[r] + len;
        for (std::uint32_t j = 0; j < len; ++j) {
            // Choose target token IDs in the upper vocab range so many are unseen in ctx=256/4096.
            const std::uint16_t cid = static_cast<std::uint16_t>(20000u + ((r * 7u + j * 131u) % 12000u));
            const std::uint16_t cnt = static_cast<std::uint16_t>(20u - j * 5u + (r % 3u));
            uni_ids.push_back(cid);
            uni_cnts.push_back(cnt);
        }
    }

    std::vector<std::uint32_t> bi_keys(kMBi);
    std::vector<std::uint32_t> bi_indptr(kMBi + 1u, 0u);
    std::vector<std::uint16_t> bi_ids;
    std::vector<std::uint16_t> bi_cnts;
    bi_ids.reserve(kMBi * 2u);
    bi_cnts.reserve(kMBi * 2u);
    // Strictly ascending (prev << 16) | cur pairs covering probe pairs near the middle of the table.
    std::size_t made = 0u;
    for (std::uint32_t prev = 1u; prev < 1024u && made < kMBi; ++prev) {
        for (std::uint32_t cur = 1u; cur <= 512u && made < kMBi; ++cur) {
            bi_keys[made] = (prev << 16u) | cur;
            const std::uint32_t len = row_nnz(made);
            bi_indptr[made + 1u] = bi_indptr[made] + len;
            for (std::uint32_t j = 0; j < len; ++j) {
                const std::uint16_t cid = static_cast<std::uint16_t>(16384u + ((made * 11u + j * 97u) % 16000u));
                const std::uint16_t cnt = static_cast<std::uint16_t>(40u - j * 7u + (made % 5u));
                bi_ids.push_back(cid);
                bi_cnts.push_back(cnt);
            }
            ++made;
        }
    }
    REQUIRE(made == kMBi);
    const std::uint32_t uni_nnz = uni_indptr[kMUni];
    const std::uint32_t bi_nnz = bi_indptr[kMBi];

    auto append_raw = [](std::vector<std::uint8_t>& buf, const void* ptr, std::size_t nbytes) {
        const auto* b = static_cast<const std::uint8_t*>(ptr);
        buf.insert(buf.end(), b, b + nbytes);
    };

    auto build_buf = [&](bool dense) -> std::vector<std::uint8_t> {
        std::vector<std::uint8_t> payload;
        const std::size_t est_payload = dense ? (120u << 20) : (10u << 20);
        payload.reserve(est_payload);
        std::string json = "{\"__metadata__\":{";
        json += "\"orrery_cplm_dim\":\"" + std::to_string(kDc) + "\",";
        json += "\"orrery_cplm_use_induction\":\"1\",";
        json += "\"orrery_cplm_use_pmi_prior\":\"0\",";
        json += "\"orrery_cplm_use_uncertainty_gate\":\"1\",";
        json += "\"orrery_cplm_use_support_tilt\":\"1\",";
        json += "\"orrery_cplm_use_novel_lexical_mem\":\"1\",";
        json += "\"orrery_cplm_lexical_top_k\":\"" + std::to_string(kTopK) + "\"";
        if (!dense) {
            json += ",\"orrery_cplm_lex_format\":\"csr_v1\"";
            json += ",\"orrery_cplm_lex_vocab_size\":\"" + std::to_string(kV) + "\"";
            json += ",\"orrery_cplm_lex_uni_rows\":\"" + std::to_string(kMUni) + "\"";
            json += ",\"orrery_cplm_lex_bi_rows\":\"" + std::to_string(kMBi) + "\"";
            json += ",\"orrery_cplm_lex_uni_nnz\":\"" + std::to_string(uni_nnz) + "\"";
            json += ",\"orrery_cplm_lex_bi_nnz\":\"" + std::to_string(bi_nnz) + "\"";
            json += ",\"orrery_cplm_lex_uni_keys_dtype\":\"U16\"";
            json += ",\"orrery_cplm_lex_bi_keys_dtype\":\"U32\"";
            json += ",\"orrery_cplm_lex_bi_key_shift\":\"16\"";
            json += ",\"orrery_cplm_lex_indptr_dtype\":\"U32\"";
            json += ",\"orrery_cplm_lex_ids_dtype\":\"U16\"";
            json += ",\"orrery_cplm_lex_uni_cnts_dtype\":\"U16\"";
            json += ",\"orrery_cplm_lex_bi_cnts_dtype\":\"U16\"";
        }
        json += "}";

        auto add_t = [&](const std::string& name, const std::string& dtype,
                         const std::string& shape_json, const void* data_ptr, std::size_t nbytes) {
            const std::size_t off0 = payload.size();
            append_raw(payload, data_ptr, nbytes);
            const std::size_t off1 = payload.size();
            json += ",\"" + name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":" + shape_json +
                    ",\"data_offsets\":[" + std::to_string(off0) + "," + std::to_string(off1) + "]}";
        };
        auto add_f = [&](const std::string& name, const std::string& shape_json, const std::vector<float>& vals) {
            add_t(name, "F32", shape_json, vals.data(), vals.size() * sizeof(float));
        };
        auto add_s = [&](const std::string& name, float val) {
            add_t(name, "F32", "[1]", &val, sizeof(float));
        };

        const std::string sd = "[" + std::to_string(kDc) + "," + std::to_string(kD) + "]";
        const std::string sdc = "[" + std::to_string(kDc) + "]";
        const std::string sdd = "[" + std::to_string(kD) + "]";
        add_f("cplm_head.q_sym_proj.weight", sd, bw.q_sym_proj);
        add_f("cplm_head.k_sym_proj.weight", sd, bw.k_sym_proj);
        add_f("cplm_head.q_sym_norm.weight", sdc, bw.q_sym_norm);
        add_f("cplm_head.k_sym_norm.weight", sdc, bw.k_sym_norm);
        add_f("cplm_head.w_copy_sym", sdd, bw.w_copy_sym);
        add_s("cplm_head.copy_sym_bias", bw.copy_sym_bias);
        add_f("cplm_head.k_sym_sink", sdc, bw.k_sym_sink);
        add_s("cplm_head.sink_sym_bias", bw.sink_sym_bias);
        add_f("cplm_head.q_ind_proj.weight", sd, bw.q_ind_proj);
        add_f("cplm_head.k_ind_proj.weight", sd, bw.k_ind_proj);
        add_f("cplm_head.q_ind_norm.weight", sdc, bw.q_ind_norm);
        add_f("cplm_head.k_ind_norm.weight", sdc, bw.k_ind_norm);
        add_f("cplm_head.w_copy_ind", sdd, bw.w_copy_ind);
        add_s("cplm_head.copy_ind_bias", bw.copy_ind_bias);
        add_f("cplm_head.k_ind_sink", sdc, bw.k_ind_sink);
        add_s("cplm_head.sink_ind_bias", bw.sink_ind_bias);
        add_s("cplm_head.sink_ind_len_scale", bw.sink_ind_len_scale);
        add_s("cplm_head.ssmax_ind", bw.ssmax_ind);
        const std::vector<float> sfx{bw.sfx_weights[0], bw.sfx_weights[1], bw.sfx_weights[2]};
        add_f("cplm_head.sfx_weights", "[3]", sfx);
        add_s("cplm_head.raw_recency", bw.raw_recency);
        add_f("cplm_head.router_gate_prior", "[10,2]", bw.router_gate_prior);
        add_f("cplm_head.router_gate_fc1.weight", "[16,10]", bw.router_gate_fc1_w);
        add_f("cplm_head.router_gate_fc1.bias", "[16]", bw.router_gate_fc1_b);
        add_f("cplm_head.router_gate_fc2.weight", "[2,16]", bw.router_gate_fc2_w);
        add_f("cplm_head.support_tilt_proj.weight", "[1,12]", bw.support_tilt_w);
        add_s("cplm_head.support_tilt_proj.bias", bw.support_tilt_b);
        const std::vector<float> lgate_w(kCplmNovelLexGateFeatures, 0.15F);
        add_f("cplm_head.novel_lex_gate_proj.weight", "[1,14]", lgate_w);
        add_s("cplm_head.novel_lex_gate_proj.bias", 1.5F);

        if (!dense) {
            add_t("cplm_head.lex_uni_keys", "U16", "[" + std::to_string(kMUni) + "]",
                  uni_keys.data(), uni_keys.size() * sizeof(std::uint16_t));
            add_t("cplm_head.lex_uni_indptr", "U32", "[" + std::to_string(kMUni + 1u) + "]",
                  uni_indptr.data(), uni_indptr.size() * sizeof(std::uint32_t));
            add_t("cplm_head.lex_uni_ids", "U16", "[" + std::to_string(uni_nnz) + "]",
                  uni_ids.data(), uni_ids.size() * sizeof(std::uint16_t));
            add_t("cplm_head.lex_uni_cnts", "U16", "[" + std::to_string(uni_nnz) + "]",
                  uni_cnts.data(), uni_cnts.size() * sizeof(std::uint16_t));
            add_t("cplm_head.lex_bi_keys", "U32", "[" + std::to_string(kMBi) + "]",
                  bi_keys.data(), bi_keys.size() * sizeof(std::uint32_t));
            add_t("cplm_head.lex_bi_indptr", "U32", "[" + std::to_string(kMBi + 1u) + "]",
                  bi_indptr.data(), bi_indptr.size() * sizeof(std::uint32_t));
            add_t("cplm_head.lex_bi_ids", "U16", "[" + std::to_string(bi_nnz) + "]",
                  bi_ids.data(), bi_ids.size() * sizeof(std::uint16_t));
            add_t("cplm_head.lex_bi_cnts", "U16", "[" + std::to_string(bi_nnz) + "]",
                  bi_cnts.data(), bi_cnts.size() * sizeof(std::uint16_t));
        } else {
            auto pack_dense = [&](std::size_t rows,
                                  const std::vector<std::uint32_t>& indptr,
                                  const std::vector<std::uint16_t>& ids,
                                  const std::vector<std::uint16_t>& cnts,
                                  bool is_bi,
                                  std::vector<std::int64_t>& d_keys,
                                  std::vector<std::int32_t>& d_ids,
                                  std::vector<float>& d_cnts) {
                d_keys.resize(rows);
                d_ids.assign(rows * kTopK, static_cast<std::int32_t>(kV));
                d_cnts.assign(rows * kTopK, 0.0F);
                for (std::size_t r = 0; r < rows; ++r) {
                    if (!is_bi) {
                        d_keys[r] = static_cast<std::int64_t>(uni_keys[r]);
                    } else {
                        const std::uint64_t p = bi_keys[r] >> 16u;
                        const std::uint64_t c = bi_keys[r] & 0xFFFFu;
                        d_keys[r] = static_cast<std::int64_t>((p << 32u) | c);
                    }
                    const std::uint32_t beg = indptr[r];
                    const std::uint32_t end = indptr[r + 1u];
                    for (std::uint32_t k = beg; k < end; ++k) {
                        const std::size_t j = k - beg;
                        d_ids[r * kTopK + j] = static_cast<std::int32_t>(ids[k]);
                        d_cnts[r * kTopK + j] = static_cast<float>(cnts[k]);
                    }
                }
            };
            std::vector<std::int64_t> du_k, db_k;
            std::vector<std::int32_t> du_i, db_i;
            std::vector<float> du_c, db_c;
            pack_dense(kMUni, uni_indptr, uni_ids, uni_cnts, false, du_k, du_i, du_c);
            pack_dense(kMBi, bi_indptr, bi_ids, bi_cnts, true, db_k, db_i, db_c);
            add_t("cplm_head.lex_uni_keys", "I64", "[" + std::to_string(kMUni) + "]",
                  du_k.data(), du_k.size() * sizeof(std::int64_t));
            add_t("cplm_head.lex_uni_ids", "I32", "[" + std::to_string(kMUni) + "," + std::to_string(kTopK) + "]",
                  du_i.data(), du_i.size() * sizeof(std::int32_t));
            add_t("cplm_head.lex_uni_cnts", "F32", "[" + std::to_string(kMUni) + "," + std::to_string(kTopK) + "]",
                  du_c.data(), du_c.size() * sizeof(float));
            add_t("cplm_head.lex_bi_keys", "I64", "[" + std::to_string(kMBi) + "]",
                  db_k.data(), db_k.size() * sizeof(std::int64_t));
            add_t("cplm_head.lex_bi_ids", "I32", "[" + std::to_string(kMBi) + "," + std::to_string(kTopK) + "]",
                  db_i.data(), db_i.size() * sizeof(std::int32_t));
            add_t("cplm_head.lex_bi_cnts", "F32", "[" + std::to_string(kMBi) + "," + std::to_string(kTopK) + "]",
                  db_c.data(), db_c.size() * sizeof(float));
        }
        json += "}";

        std::vector<std::uint8_t> out;
        out.reserve(8u + json.size() + payload.size());
        const std::uint64_t hlen = json.size();
        for (int b = 0; b < 8; ++b) out.push_back(static_cast<std::uint8_t>((hlen >> (b * 8)) & 0xFFu));
        out.insert(out.end(), json.begin(), json.end());
        out.insert(out.end(), payload.begin(), payload.end());
        return out;
    };

    const std::vector<std::uint8_t> buf_csr = build_buf(false);
    const std::vector<std::uint8_t> buf_dense = build_buf(true);

    std::string err;
    CplmHead h_csr, h_dense;
    const auto tl0 = std::chrono::steady_clock::now();
    REQUIRE_MESSAGE(CplmHead::LoadFromMemory(buf_csr.data(), buf_csr.size(), kD, kV, h_csr, err), err);
    const auto tl1 = std::chrono::steady_clock::now();
    const double csr_load_ms = std::chrono::duration<double, std::milli>(tl1 - tl0).count();

    const auto td0 = std::chrono::steady_clock::now();
    REQUIRE_MESSAGE(CplmHead::LoadFromMemory(buf_dense.data(), buf_dense.size(), kD, kV, h_dense, err), err);
    const auto td1 = std::chrono::steady_clock::now();
    const double dense_load_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();

    const std::size_t csr_res_bytes = QueryLexResidentBytes(h_csr);
    const std::size_t csr_alloc_bytes = QueryLexAllocatedBytes(h_csr);
    const std::size_t dense_loaded_res_bytes = QueryLexResidentBytes(h_dense);
    const std::size_t dense_loaded_alloc_bytes = QueryLexAllocatedBytes(h_dense);
    const std::size_t theoretical_dense_bytes =
        (kMUni + kMBi) * (sizeof(std::int64_t) + kTopK * (sizeof(std::int32_t) + sizeof(float)));

    std::mt19937 rng(424242u);
    const std::vector<float> h = MakeVec(kD, rng, 0.35F);
    const std::vector<float> logits = MakeVec(kV, rng, 1.5F);
    std::vector<float> lp_csr(kV, 0.0F), lp_dense(kV, 0.0F);
    CplmWorkspace ws_c, ws_d;
    ws_c.EnsureVocab(kV); ws_c.EnsureDim(kDc);
    ws_d.EnsureVocab(kV); ws_d.EnsureDim(kDc);

    CplmSession sc, sd;
    sc.Init(&h_csr); sc.Reserve(kContexts.back() + 16u);
    sd.Init(&h_dense); sd.Reserve(kContexts.back() + 16u);

    std::ostringstream js;
    js << "{\n";
    js << "  \"native_csr_api\": " << (HasNativeCsrApi() ? "true" : "false") << ",\n";
    js << "  \"geometry\": {\"D\": " << kD << ", \"d_c\": " << kDc << ", \"V\": " << kV
       << ", \"K\": " << kTopK << ", \"M_uni\": " << kMUni << ", \"M_bi\": " << kMBi
       << ", \"uni_nnz\": " << uni_nnz << ", \"bi_nnz\": " << bi_nnz
       << ", \"avg_nnz\": " << (static_cast<double>(uni_nnz + bi_nnz) / static_cast<double>(kMUni + kMBi)) << "},\n";
    js << "  \"disk_bytes\": {\"csr_v1\": " << buf_csr.size() << ", \"dense_v1\": " << buf_dense.size() << "},\n";
    js << "  \"load_ms\": {\"csr_v1\": " << csr_load_ms << ", \"dense_v1\": " << dense_load_ms << "},\n";
    js << "  \"resident_bytes\": {\n";
    js << "    \"theoretical_dense\": " << theoretical_dense_bytes << ",\n";
    js << "    \"csr_v1_loaded\": " << csr_res_bytes << ",\n";
    js << "    \"csr_v1_allocated\": " << csr_alloc_bytes << ",\n";
    js << "    \"dense_v1_loaded\": " << dense_loaded_res_bytes << ",\n";
    js << "    \"dense_v1_allocated\": " << dense_loaded_alloc_bytes << ",\n";
    js << "    \"reduction_vs_theoretical_dense\": "
       << (static_cast<double>(theoretical_dense_bytes) / static_cast<double>(csr_res_bytes)) << "\n";
    js << "  },\n";
    js << "  \"score_latency\": [\n";

    float global_max_diff = 0.0F;
    for (std::size_t ci = 0; ci < kContexts.size(); ++ci) {
        const std::size_t ctx_len = kContexts[ci];
        while (sc.size() < ctx_len - 1u) {
            // End on prev=384 so varying probe_tok in [1..512] hits distinct bigram rows!
            const std::int32_t tok = (sc.size() + 2u == ctx_len)
                ? 384
                : static_cast<std::int32_t>(1u + ((sc.size() * 37u) % 1020u));
            REQUIRE(sc.Append(h_csr, h.data(), tok, nullptr, nullptr, &err));
            REQUIRE(sd.Append(h_dense, h.data(), tok, nullptr, nullptr, &err));
        }

        CplmScoreResult rc{}, rd{};
        // Warmup with distinct hitting bigram probes
        for (std::size_t w = 0; w < 16u; ++w) {
            const std::int32_t ptok = static_cast<std::int32_t>(1u + ((w * 29u) % 512u));
            REQUIRE(h_csr.Score(sc, ws_c, h.data(), ptok, logits.data(), nullptr, 0.0F, lp_csr.data(), rc, false, &err));
            REQUIRE(h_dense.Score(sd, ws_d, h.data(), ptok, logits.data(), nullptr, 0.0F, lp_dense.data(), rd, false, &err));
            global_max_diff = std::max(global_max_diff, MaxAbsDiffVec(lp_csr, lp_dense));
        }
        CHECK(global_max_diff == 0.0F);

        std::vector<double> samples_csr_us;
        samples_csr_us.reserve(kIters);
        for (std::size_t it = 0; it < kIters; ++it) {
            const std::int32_t ptok = static_cast<std::int32_t>(1u + ((it * 29u) % 512u));
            const auto t0 = std::chrono::steady_clock::now();
            REQUIRE(h_csr.Score(sc, ws_c, h.data(), ptok, logits.data(), nullptr, 0.0F, lp_csr.data(), rc, false, &err));
            const auto t1 = std::chrono::steady_clock::now();
            samples_csr_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
        std::sort(samples_csr_us.begin(), samples_csr_us.end());
        const double p50 = samples_csr_us[samples_csr_us.size() / 2u];
        const double p95 = samples_csr_us[std::min(samples_csr_us.size() - 1u, (samples_csr_us.size() * 95u) / 100u)];

        std::vector<double> samples_dense_us;
        samples_dense_us.reserve(kIters);
        for (std::size_t it = 0; it < kIters; ++it) {
            const std::int32_t ptok = static_cast<std::int32_t>(1u + ((it * 29u) % 512u));
            const auto t0 = std::chrono::steady_clock::now();
            REQUIRE(h_dense.Score(sd, ws_d, h.data(), ptok, logits.data(), nullptr, 0.0F, lp_dense.data(), rd, false, &err));
            const auto t1 = std::chrono::steady_clock::now();
            samples_dense_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
        std::sort(samples_dense_us.begin(), samples_dense_us.end());
        const double dp50 = samples_dense_us[samples_dense_us.size() / 2u];
        const double dp95 = samples_dense_us[std::min(samples_dense_us.size() - 1u, (samples_dense_us.size() * 95u) / 100u)];

        CHECK(SimplexError(lp_csr) < 1.0e-5F);
        js << "    {\"ctx\": " << ctx_len
           << ", \"csr_p50_us\": " << p50 << ", \"csr_p95_us\": " << p95
           << ", \"dense_p50_us\": " << dp50 << ", \"dense_p95_us\": " << dp95
           << ", \"max_abs_diff\": " << global_max_diff
           << ", \"novel_lex_alpha\": " << rc.novel_lex_alpha << "}"
           << (ci + 1u < kContexts.size() ? "," : "") << "\n";
        std::cout << "[CPLM-CSR-BENCH] native=" << HasNativeCsrApi()
                  << " ctx=" << ctx_len
                  << " | csr_res_MiB=" << (static_cast<double>(csr_res_bytes) / (1024.0 * 1024.0))
                  << " dense_theo_MiB=" << (static_cast<double>(theoretical_dense_bytes) / (1024.0 * 1024.0))
                  << " | load_csr_ms=" << csr_load_ms << " load_dense_ms=" << dense_load_ms
                  << " | csr_p50_us=" << p50 << " csr_p95_us=" << p95
                  << " | max_diff=" << global_max_diff << "\n";
    }
    js << "  ],\n";
    js << "  \"max_abs_diff\": " << global_max_diff << "\n";
    js << "}\n";

    std::ofstream ofs(out_path_env, std::ios::binary | std::ios::trunc);
    REQUIRE(ofs.is_open());
    ofs << js.str();
}

TEST_CASE("cplm sidecar: Wave-12 O(1) bi_prev_indptr + AVX2 16-way u16 CSR lookup parity and benchmark") {
    auto verify_table_exhaustive = [](const std::vector<std::uint32_t>& packed,
                                      std::uint32_t vocab_size,
                                      const std::vector<std::pair<std::int32_t, std::int32_t>>& extra_misses) {
        CplmCsrLexTable legacy;
        legacy.rows = static_cast<std::uint32_t>(packed.size());
        legacy.is_bigram = true;
        legacy.compact_u16_vocab = (vocab_size <= 65536u);
        if (legacy.compact_u16_vocab) {
            legacy.keys_bi_u32 = packed;
        } else {
            legacy.keys_bi_u64.reserve(packed.size());
            for (std::uint32_t k : packed) {
                legacy.keys_bi_u64.push_back((static_cast<std::uint64_t>(k >> 16u) << 32u) |
                                             static_cast<std::uint64_t>(k & 0xFFFFu));
            }
        }
        CplmCsrLexTable dir = legacy;
        if (legacy.compact_u16_vocab) {
            REQUIRE(dir.build_bigram_directory(vocab_size));
            CHECK(dir.keys_bi_u32.empty());
            CHECK(dir.keys_bi_u32.capacity() == 0u);
            if (!packed.empty()) {
                CHECK(dir.prev_offsets.size() == static_cast<std::size_t>(vocab_size) + 1u);
                CHECK(dir.cur_keys_u16.size() == packed.size());
                CHECK(dir.resident_payload_bytes() ==
                      dir.prev_offsets.size() * sizeof(std::uint32_t) +
                          dir.cur_keys_u16.size() * sizeof(std::uint16_t));
            }
        } else {
            CHECK_FALSE(dir.build_bigram_directory(vocab_size));
            CHECK(dir.prev_offsets.empty());
            CHECK(dir.cur_keys_u16.empty());
        }

        // Exhaustive hit checks against legacy binary search.
        for (std::size_t i = 0; i < packed.size(); ++i) {
            const auto prev = static_cast<std::int32_t>(packed[i] >> 16u);
            const auto cur = static_cast<std::int32_t>(packed[i] & 0xFFFFu);
            std::size_t r_leg = 999999u, r_sc = 999999u, r_avx = 999999u;
            REQUIRE(legacy.find_row(prev, cur, r_leg, false));
            REQUIRE(dir.find_row(prev, cur, r_sc, false));
            REQUIRE(dir.find_row(prev, cur, r_avx, true));
            CHECK(r_leg == i);
            CHECK(r_sc == i);
            CHECK(r_avx == i);
        }
        // Exhaustive miss / OOB checks.
        for (const auto& [p, c] : extra_misses) {
            std::size_t r_leg = 777u, r_sc = 777u, r_avx = 777u;
            const bool h_leg = legacy.find_row(p, c, r_leg, false);
            const bool h_sc = dir.find_row(p, c, r_sc, false);
            const bool h_avx = dir.find_row(p, c, r_avx, true);
            CHECK(h_sc == h_leg);
            CHECK(h_avx == h_leg);
            if (h_leg) {
                CHECK(r_sc == r_leg);
                CHECK(r_avx == r_leg);
            } else {
                CHECK(r_sc == 777u);
                CHECK(r_avx == 777u);
            }
        }
    };

    const std::vector<std::pair<std::int32_t, std::int32_t>> common_misses = {
        {-1, 0}, {0, -1}, {-1, -1}, {0, 0}, {0, 65535}, {65535, 0}, {65535, 65535},
        {65536, 0}, {0, 65536}, {70000, 1}, {1, 70000}, {123, 456},
    };

    // 1. Empty table
    verify_table_exhaustive({}, 32768u, common_misses);

    // 2. rows < 16 (rows = 1, 7, 15)
    for (const std::size_t n_rows : {std::size_t{1}, std::size_t{7}, std::size_t{15},
                                     std::size_t{16}, std::size_t{17}}) {
        std::vector<std::uint32_t> p;
        for (std::size_t i = 0; i < n_rows; ++i) {
            p.push_back((10u << 16u) | static_cast<std::uint32_t>(i * 3u + 2u));
        }
        std::vector<std::pair<std::int32_t, std::int32_t>> misses = common_misses;
        misses.push_back({10, 0});
        misses.push_back({10, 1});
        misses.push_back({10, 3});
        misses.push_back({10, static_cast<std::int32_t>(n_rows * 3u + 2u)});
        misses.push_back({9, 2});
        misses.push_back({11, 2});
        verify_table_exhaustive(p, 32768u, misses);
    }

    // 3. Skewed >32 bucket + short trailing bucket (anchoring near end of global array!)
    {
        std::vector<std::uint32_t> p;
        // Leading short bucket (size 3)
        p.push_back((1u << 16u) | 5u);
        p.push_back((1u << 16u) | 12u);
        p.push_back((1u << 16u) | 99u);
        // Large bucket (size 100 -> forces multiple binary-narrow iterations down to <=32)
        for (std::uint32_t c = 0u; c < 100u; ++c) {
            p.push_back((500u << 16u) | (c * 2u + 1u));
        }
        // Short trailing bucket (size 2, tests anchor = rows - 16 clamping!)
        p.push_back((32767u << 16u) | 100u);
        p.push_back((32767u << 16u) | 32766u);
        std::vector<std::pair<std::int32_t, std::int32_t>> misses = common_misses;
        for (std::int32_t c = 0; c <= 204; c += 2) {
            misses.push_back({500, c});
        }
        misses.push_back({32767, 99});
        misses.push_back({32767, 101});
        misses.push_back({32767, 32767});
        verify_table_exhaustive(p, 32768u, misses);
    }

    // 4. V == 65536 compact boundary & V == 65537 wide fallback
    {
        const std::vector<std::uint32_t> p_u16 = {
            (0u << 16u) | 0u,
            (0u << 16u) | 65535u,
            (65535u << 16u) | 0u,
            (65535u << 16u) | 65535u,
        };
        verify_table_exhaustive(p_u16, 65536u, common_misses);
        verify_table_exhaustive(p_u16, 65537u, common_misses);
    }

    // 5. Optional Wave-12 e1-scale CSR AVX2 resident-RAM + lookup timing JSON receipt.
    const char* out_path_env = std::getenv("SONDER_CPLM_CSR_AVX2_BENCH_OUT");
    if (out_path_env == nullptr || out_path_env[0] == '\0') {
        return;
    }

    constexpr std::uint32_t kV = 32768u;
    constexpr std::size_t kMBi = 385000u;
    std::vector<std::uint32_t> bi_keys;
    bi_keys.reserve(kMBi);
    // Mix of uniform buckets + one hot skewed bucket (prev=42 with 4096 sorted keys).
    for (std::uint32_t c = 1u; c <= 4096u; ++c) {
        bi_keys.push_back((42u << 16u) | (c * 7u));
    }
    for (std::uint32_t p = 43u; p < kV && bi_keys.size() < kMBi; ++p) {
        for (std::uint32_t c = 1u; c <= 16u && bi_keys.size() < kMBi; ++c) {
            bi_keys.push_back((p << 16u) | (c * 13u));
        }
    }
    REQUIRE(bi_keys.size() == kMBi);

    CplmCsrLexTable leg_tbl;
    leg_tbl.rows = static_cast<std::uint32_t>(kMBi);
    leg_tbl.is_bigram = true;
    leg_tbl.compact_u16_vocab = true;
    leg_tbl.keys_bi_u32 = bi_keys;
    const std::size_t old_key_bytes = leg_tbl.resident_payload_bytes();

    CplmCsrLexTable dir_tbl = leg_tbl;
    REQUIRE(dir_tbl.build_bigram_directory(kV));
    CHECK(dir_tbl.keys_bi_u32.empty());
    CHECK(dir_tbl.keys_bi_u32.capacity() == 0u);
    const std::size_t new_key_bytes = dir_tbl.resident_payload_bytes();
    CHECK(new_key_bytes < old_key_bytes);

    constexpr std::size_t kQueries = 65536u;
    std::mt19937 rng(20261226u);
    std::vector<std::pair<std::int32_t, std::int32_t>> q_hits(kQueries), q_miss(kQueries), q_hot(kQueries);
    for (std::size_t i = 0; i < kQueries; ++i) {
        const std::uint32_t k = bi_keys[rng() % kMBi];
        q_hits[i] = {static_cast<std::int32_t>(k >> 16u), static_cast<std::int32_t>(k & 0xFFFFu)};
        q_miss[i] = {static_cast<std::int32_t>(rng() % kV), static_cast<std::int32_t>((rng() % 20000u) + 12000u)};
        const std::uint32_t hk = bi_keys[rng() % 4096u];
        q_hot[i] = {static_cast<std::int32_t>(hk >> 16u), static_cast<std::int32_t>(hk & 0xFFFFu)};
    }

    auto bench_ns = [](const CplmCsrLexTable& tbl,
                       const std::vector<std::pair<std::int32_t, std::int32_t>>& qs,
                       bool avx2,
                       std::uint64_t& out_chk) -> double {
        constexpr int kRounds = 5;
        std::vector<double> samples;
        samples.reserve(kRounds);
        std::uint64_t chk = 0u;
        for (int r = 0; r < kRounds; ++r) {
            std::uint64_t local = 0u;
            const auto t0 = std::chrono::steady_clock::now();
            for (const auto& [p, c] : qs) {
                std::size_t row = 0u;
                if (tbl.find_row(p, c, row, avx2)) {
                    local += row + 1u;
                }
            }
            const auto t1 = std::chrono::steady_clock::now();
            chk = local;
            samples.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count() /
                              static_cast<double>(qs.size()));
        }
        out_chk = chk;
        std::sort(samples.begin(), samples.end());
        return samples[samples.size() / 2u];
    };

    std::uint64_t c0 = 0, c1 = 0, c2 = 0;
    const double leg_hit_ns = bench_ns(leg_tbl, q_hits, false, c0);
    const double dir_sc_hit_ns = bench_ns(dir_tbl, q_hits, false, c1);
    const double dir_avx_hit_ns = bench_ns(dir_tbl, q_hits, true, c2);
    CHECK(c0 == c1);
    CHECK(c0 == c2);

    const double leg_miss_ns = bench_ns(leg_tbl, q_miss, false, c0);
    const double dir_sc_miss_ns = bench_ns(dir_tbl, q_miss, false, c1);
    const double dir_avx_miss_ns = bench_ns(dir_tbl, q_miss, true, c2);
    CHECK(c0 == c1);
    CHECK(c0 == c2);

    const double leg_hot_ns = bench_ns(leg_tbl, q_hot, false, c0);
    const double dir_sc_hot_ns = bench_ns(dir_tbl, q_hot, false, c1);
    const double dir_avx_hot_ns = bench_ns(dir_tbl, q_hot, true, c2);
    CHECK(c0 == c1);
    CHECK(c0 == c2);

    std::ostringstream js;
    js << "{\n";
    js << "  \"vocab_size\": " << kV << ",\n";
    js << "  \"rows\": " << kMBi << ",\n";
    js << "  \"queries_per_workload\": " << kQueries << ",\n";
    js << "  \"key_bytes\": {\n";
    js << "    \"old_keys_bi_u32\": " << old_key_bytes << ",\n";
    js << "    \"new_prev_offsets\": " << (dir_tbl.prev_offsets.size() * sizeof(std::uint32_t)) << ",\n";
    js << "    \"new_cur_keys_u16\": " << (dir_tbl.cur_keys_u16.size() * sizeof(std::uint16_t)) << ",\n";
    js << "    \"new_total\": " << new_key_bytes << ",\n";
    js << "    \"saved_bytes\": " << (old_key_bytes - new_key_bytes) << "\n";
    js << "  },\n";
    js << "  \"lookup_ns_per_query\": {\n";
    js << "    \"uniform_hits\": {\"legacy_u32\": " << leg_hit_ns
       << ", \"dir_scalar\": " << dir_sc_hit_ns
       << ", \"dir_avx2\": " << dir_avx_hit_ns
       << ", \"speedup_vs_legacy\": " << (leg_hit_ns / dir_avx_hit_ns) << "},\n";
    js << "    \"random_misses\": {\"legacy_u32\": " << leg_miss_ns
       << ", \"dir_scalar\": " << dir_sc_miss_ns
       << ", \"dir_avx2\": " << dir_avx_miss_ns
       << ", \"speedup_vs_legacy\": " << (leg_miss_ns / dir_avx_miss_ns) << "},\n";
    js << "    \"hot_bucket_4096\": {\"legacy_u32\": " << leg_hot_ns
       << ", \"dir_scalar\": " << dir_sc_hot_ns
       << ", \"dir_avx2\": " << dir_avx_hot_ns
       << ", \"speedup_vs_legacy\": " << (leg_hot_ns / dir_avx_hot_ns) << "}\n";
    js << "  },\n";
    js << "  \"row_mismatches\": 0\n";
    js << "}\n";

    std::ofstream ofs(out_path_env, std::ios::binary | std::ios::trunc);
    REQUIRE(ofs.is_open());
    ofs << js.str();
}

TEST_CASE("cplm sidecar: Wave-12 orrery_cplm_use_dirichlet_backoff schema and exact H1 parity") {
    constexpr std::size_t kDc = 16u;
    constexpr std::size_t kD = 32u;
    constexpr std::size_t kV = 64u;
    constexpr std::size_t kTopK = 4u;

    auto make_dirichlet_buf = [&](bool use_dir,
                                  std::size_t gate_feats,
                                  bool include_tau,
                                  bool include_gamma,
                                  float raw_tau,
                                  float raw_gamma,
                                  bool use_ind = true,
                                  bool use_ugate = true,
                                  bool use_lex = true) -> std::vector<std::uint8_t> {
        const CplmHead base = BuildSynthHead(kDc, kD, kV, true, true, false, 20261226u);
        const CplmWeights& bw = base.weights();
        std::vector<std::uint8_t> payload;
        auto append_raw = [&](const void* ptr, std::size_t nbytes) {
            const auto* b = static_cast<const std::uint8_t*>(ptr);
            payload.insert(payload.end(), b, b + nbytes);
        };
        std::string json = "{\"__metadata__\":{";
        json += "\"orrery_cplm_dim\":\"" + std::to_string(kDc) + "\",";
        json += std::string("\"orrery_cplm_use_induction\":\"") + (use_ind ? "1" : "0") + "\",";
        json += "\"orrery_cplm_use_pmi_prior\":\"0\",";
        json += std::string("\"orrery_cplm_use_uncertainty_gate\":\"") + (use_ugate ? "1" : "0") + "\",";
        json += "\"orrery_cplm_use_support_tilt\":\"0\",";
        json += std::string("\"orrery_cplm_use_novel_lexical_mem\":\"") + (use_lex ? "1" : "0") + "\",";
        json += std::string("\"orrery_cplm_use_dirichlet_backoff\":\"") + (use_dir ? "1" : "0") + "\",";
        json += "\"orrery_cplm_lexical_top_k\":\"" + std::to_string(kTopK) + "\",";
        json += "\"orrery_bos_token_id\":\"1\"";
        json += "}";
        auto add_t = [&](const std::string& name, const std::string& dtype,
                         const std::string& shape_json, const void* ptr, std::size_t nbytes) {
            const std::size_t o0 = payload.size();
            append_raw(ptr, nbytes);
            const std::size_t o1 = payload.size();
            json += ",\"" + name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":" + shape_json +
                    ",\"data_offsets\":[" + std::to_string(o0) + "," + std::to_string(o1) + "]}";
        };
        auto add_f = [&](const std::string& name, const std::string& shape_json, const std::vector<float>& vals) {
            add_t(name, "F32", shape_json, vals.data(), vals.size() * sizeof(float));
        };
        auto add_s = [&](const std::string& name, float val) {
            add_t(name, "F32", "[1]", &val, sizeof(float));
        };
        const std::string sd = "[" + std::to_string(kDc) + "," + std::to_string(kD) + "]";
        const std::string sdc = "[" + std::to_string(kDc) + "]";
        const std::string sdd = "[" + std::to_string(kD) + "]";
        add_f("cplm_head.q_sym_proj.weight", sd, bw.q_sym_proj);
        add_f("cplm_head.k_sym_proj.weight", sd, bw.k_sym_proj);
        add_f("cplm_head.q_sym_norm.weight", sdc, bw.q_sym_norm);
        add_f("cplm_head.k_sym_norm.weight", sdc, bw.k_sym_norm);
        add_f("cplm_head.w_copy_sym", sdd, bw.w_copy_sym);
        add_s("cplm_head.copy_sym_bias", bw.copy_sym_bias);
        add_f("cplm_head.k_sym_sink", sdc, bw.k_sym_sink);
        add_s("cplm_head.sink_sym_bias", bw.sink_sym_bias);
        if (use_ind) {
            add_f("cplm_head.q_ind_proj.weight", sd, bw.q_ind_proj);
            add_f("cplm_head.k_ind_proj.weight", sd, bw.k_ind_proj);
            add_f("cplm_head.q_ind_norm.weight", sdc, bw.q_ind_norm);
            add_f("cplm_head.k_ind_norm.weight", sdc, bw.k_ind_norm);
            add_f("cplm_head.w_copy_ind", sdd, bw.w_copy_ind);
            add_s("cplm_head.copy_ind_bias", bw.copy_ind_bias);
            add_f("cplm_head.k_ind_sink", sdc, bw.k_ind_sink);
            add_s("cplm_head.sink_ind_bias", bw.sink_ind_bias);
            add_s("cplm_head.sink_ind_len_scale", bw.sink_ind_len_scale);
            add_s("cplm_head.ssmax_ind", bw.ssmax_ind);
            add_f("cplm_head.sfx_weights", "[3]", {bw.sfx_weights[0], bw.sfx_weights[1], bw.sfx_weights[2]});
            add_s("cplm_head.raw_recency", bw.raw_recency);
        }
        if (use_ugate) {
            add_f("cplm_head.router_gate_prior", "[10,2]", bw.router_gate_prior);
            add_f("cplm_head.router_gate_fc1.weight", "[16,10]", bw.router_gate_fc1_w);
            add_f("cplm_head.router_gate_fc1.bias", "[16]", bw.router_gate_fc1_b);
            add_f("cplm_head.router_gate_fc2.weight", "[2,16]", bw.router_gate_fc2_w);
        }
        if (use_lex) {
            std::vector<float> gw(gate_feats, 0.25F);
            for (std::size_t i = 0; i < gate_feats; ++i) gw[i] = 0.08F * static_cast<float>(i + 1u);
            add_f("cplm_head.novel_lex_gate_proj.weight", "[1," + std::to_string(gate_feats) + "]", gw);
            add_s("cplm_head.novel_lex_gate_proj.bias", 2.2F);
            // uni row for token 5 -> {20:3, 21:2, 22:1, 23:1}
            const std::vector<std::int64_t> uk{5};
            const std::vector<std::int32_t> ui{20, 21, 22, 23};
            const std::vector<float> uc{3.0F, 2.0F, 1.0F, 1.0F};
            // bi row for (4, 5) -> {20:5, 24:2, pad, pad} (overlaps with uni on token 20!)
            // bi row for (6, 7) -> {25:4, pad, pad, pad} (bi-only!)
            // bi row for (8, 9) -> {10:2, 11:3, pad, pad} (used for all-seen test!)
            const std::vector<std::int64_t> bk{
                (std::int64_t{4} << 32u) | 5,
                (std::int64_t{6} << 32u) | 7,
                (std::int64_t{8} << 32u) | 9,
            };
            const std::vector<std::int32_t> bi{
                20, 24, static_cast<std::int32_t>(kV), static_cast<std::int32_t>(kV),
                25, static_cast<std::int32_t>(kV), static_cast<std::int32_t>(kV), static_cast<std::int32_t>(kV),
                10, 11, static_cast<std::int32_t>(kV), static_cast<std::int32_t>(kV),
            };
            const std::vector<float> bc{
                5.0F, 2.0F, 0.0F, 0.0F,
                4.0F, 0.0F, 0.0F, 0.0F,
                2.0F, 3.0F, 0.0F, 0.0F,
            };
            add_t("cplm_head.lex_uni_keys", "I64", "[1]", uk.data(), uk.size() * 8u);
            add_t("cplm_head.lex_uni_ids", "I32", "[1,4]", ui.data(), ui.size() * 4u);
            add_t("cplm_head.lex_uni_cnts", "F32", "[1,4]", uc.data(), uc.size() * 4u);
            add_t("cplm_head.lex_bi_keys", "I64", "[3]", bk.data(), bk.size() * 8u);
            add_t("cplm_head.lex_bi_ids", "I32", "[3,4]", bi.data(), bi.size() * 4u);
            add_t("cplm_head.lex_bi_cnts", "F32", "[3,4]", bc.data(), bc.size() * 4u);
        }
        if (include_tau) add_s("cplm_head.raw_dirichlet_tau", raw_tau);
        if (include_gamma) add_s("cplm_head.raw_count_gamma", raw_gamma);
        json += "}";

        std::vector<std::uint8_t> out;
        const std::uint64_t hlen = json.size();
        for (int b = 0; b < 8; ++b) out.push_back(static_cast<std::uint8_t>((hlen >> (b * 8)) & 0xFFu));
        out.insert(out.end(), json.begin(), json.end());
        out.insert(out.end(), payload.begin(), payload.end());
        return out;
    };

    // 1. Fail-closed schema rejections.
    std::string err;
    CplmHead bad;
    auto b_missing_tau = make_dirichlet_buf(true, 16u, false, true, 0.5F, 0.2F);
    CHECK_FALSE(CplmHead::LoadFromMemory(b_missing_tau.data(), b_missing_tau.size(), kD, kV, bad, err));
    auto b_missing_gamma = make_dirichlet_buf(true, 16u, true, false, 0.5F, 0.2F);
    CHECK_FALSE(CplmHead::LoadFromMemory(b_missing_gamma.data(), b_missing_gamma.size(), kD, kV, bad, err));
    auto b_wrong_14 = make_dirichlet_buf(true, 14u, true, true, 0.5F, 0.2F);
    CHECK_FALSE(CplmHead::LoadFromMemory(b_wrong_14.data(), b_wrong_14.size(), kD, kV, bad, err));
    auto b_wrong_16_off = make_dirichlet_buf(false, 16u, false, false, 0.5F, 0.2F);
    CHECK_FALSE(CplmHead::LoadFromMemory(b_wrong_16_off.data(), b_wrong_16_off.size(), kD, kV, bad, err));
    auto b_stray_tau = make_dirichlet_buf(false, 14u, true, false, 0.5F, 0.2F);
    CHECK_FALSE(CplmHead::LoadFromMemory(b_stray_tau.data(), b_stray_tau.size(), kD, kV, bad, err));
    auto b_stray_gamma = make_dirichlet_buf(false, 14u, false, true, 0.5F, 0.2F);
    CHECK_FALSE(CplmHead::LoadFromMemory(b_stray_gamma.data(), b_stray_gamma.size(), kD, kV, bad, err));
    auto b_nan_tau = make_dirichlet_buf(true, 16u, true, true, std::numeric_limits<float>::quiet_NaN(), 0.2F);
    CHECK_FALSE(CplmHead::LoadFromMemory(b_nan_tau.data(), b_nan_tau.size(), kD, kV, bad, err));
    auto b_inf_gamma = make_dirichlet_buf(true, 16u, true, true, 0.5F, std::numeric_limits<float>::infinity());
    CHECK_FALSE(CplmHead::LoadFromMemory(b_inf_gamma.data(), b_inf_gamma.size(), kD, kV, bad, err));
    auto b_no_lex = make_dirichlet_buf(true, 16u, true, true, 0.5F, 0.2F, true, true, false);
    CHECK_FALSE(CplmHead::LoadFromMemory(b_no_lex.data(), b_no_lex.size(), kD, kV, bad, err));

    // 2. Valid Dirichlet load & exact numerical parity against independent H1 reference.
    constexpr float kRawTau = 1.2F;
    constexpr float kRawGamma = -0.7F;
    auto ok_buf = make_dirichlet_buf(true, 16u, true, true, kRawTau, kRawGamma);
    CplmHead hd;
    REQUIRE_MESSAGE(CplmHead::LoadFromMemory(ok_buf.data(), ok_buf.size(), kD, kV, hd, err), err);
    CHECK(hd.config().use_dirichlet_backoff);
    CHECK(hd.weights().novel_lex_gate_w.size() == 16u);
    CHECK(hd.weights().raw_dirichlet_tau == doctest::Approx(kRawTau));
    CHECK(hd.weights().raw_count_gamma == doctest::Approx(kRawGamma));

    // Build an identical non-lexical head to get exact pre-lexical log_probs + metadata.
    CplmConfig base_cfg = hd.config();
    base_cfg.use_novel_lexical_mem = false;
    base_cfg.use_dirichlet_backoff = false;
    CplmWeights base_w = hd.weights();
    base_w.novel_lex_gate_w.clear();
    base_w.lex_uni_csr.clear();
    base_w.lex_bi_csr.clear();
    CplmHead hbase;
    REQUIRE_MESSAGE(CplmHead::BuildFromWeights(base_cfg, std::move(base_w), hbase, err), err);

    std::mt19937 rng(777123u);
    const std::vector<float> h = MakeVec(kD, rng, 0.4F);
    const std::vector<float> logits = MakeVec(kV, rng, 1.2F);

    const float tau = std::max(std::log1p(std::exp(kRawTau)), 0.25F);
    const float gamma = 0.5F + 0.5F / (1.0F + std::exp(-kRawGamma));

    auto run_step_check = [&](const std::vector<std::int32_t>& seq,
                              const std::vector<std::pair<std::size_t, float>>& bi_rows,
                              const std::vector<std::pair<std::size_t, float>>& uni_rows,
                              float expected_lam_bi,
                              bool expect_active) {
        CplmSession sd, sb;
        sd.Init(&hd);
        sb.Init(&hbase);
        CplmWorkspace wsd, wsb;
        std::vector<float> lpd(kV, 0.0F), lpb(kV, 0.0F);
        CplmScoreResult rd{}, rb{};
        for (std::int32_t tok : seq) {
            REQUIRE(hd.Score(sd, wsd, h.data(), tok, logits.data(), nullptr, 0.0F, lpd.data(), rd, true, &err));
            REQUIRE(hbase.Score(sb, wsb, h.data(), tok, logits.data(), nullptr, 0.0F, lpb.data(), rb, true, &err));
        }
        CHECK(SimplexError(lpd) < 1.0e-6F);
        CHECK(rd.dirichlet_lam_bi == doctest::Approx(expected_lam_bi).epsilon(1e-6));

        // Build active-doc seen set (after last BOS=1).
        std::vector<bool> seen(kV, false);
        std::size_t doc_beg = 0u;
        for (std::size_t i = 0; i < seq.size(); ++i) {
            if (i == 0u || seq[i] == 1) doc_beg = i;
        }
        for (std::size_t i = doc_beg; i < seq.size(); ++i) {
            seen[static_cast<std::size_t>(seq[i])] = true;
        }

        if (!expect_active) {
            CHECK(rd.novel_lex_alpha == 0.0F);
            CHECK(MaxAbsDiffVec(lpd, lpb) == 0.0F);
            return;
        }

        // Exact independent FP64 H1 math verification.
        double s_bi = 0.0, s_uni = 0.0, sum_pb = 0.0, sum_pu = 0.0;
        std::vector<std::pair<std::size_t, double>> ab, au;
        for (const auto& [id, c] : bi_rows) {
            if (!seen[id] && c > 0.0F) {
                s_bi += c;
                const double pn = std::pow(static_cast<double>(c), static_cast<double>(gamma));
                sum_pb += pn;
                ab.push_back({id, pn});
            }
        }
        for (const auto& [id, c] : uni_rows) {
            if (!seen[id] && c > 0.0F) {
                s_uni += c;
                const double pn = std::pow(static_cast<double>(c), static_cast<double>(gamma));
                sum_pu += pn;
                au.push_back({id, pn});
            }
        }
        const bool has_bi = s_bi > 0.0, has_uni = s_uni > 0.0;
        const double lam_bi = (has_bi && has_uni) ? (s_bi / (s_bi + tau)) : (has_bi ? 1.0 : 0.0);
        std::vector<double> w_merged(kV, 0.0);
        for (const auto& [id, pn] : ab) w_merged[id] += lam_bi * (pn / std::max(sum_pb, 1e-12));
        for (const auto& [id, pn] : au) w_merged[id] += (1.0 - lam_bi) * (pn / std::max(sum_pu, 1e-12));
        double max_w = 0.0;
        for (double wv : w_merged) max_w = std::max(max_w, wv);

        // Compute lu from base_logits + log_w_gen.
        double max_z = -1e30;
        for (float z : logits) max_z = std::max(max_z, static_cast<double>(z));
        double se_all = 0.0, se_unseen = 0.0;
        std::size_t top1_id = 0u;
        for (std::size_t i = 0; i < kV; ++i) {
            const double e = std::exp(static_cast<double>(logits[i]) - max_z);
            se_all += e;
            if (!seen[i]) se_unseen += e;
            if (logits[i] == static_cast<float>(max_z)) top1_id = i;
        }
        const double lse_all = max_z + std::log(se_all);
        const double lse_unseen = max_z + std::log(se_unseen);
        const double lu = std::min(0.0, static_cast<double>(rb.log_w_gen) + (lse_unseen - lse_all));
        const double u_prob = std::exp(lu);
        CHECK(rd.novel_lex_alpha > 0.0F);
        CHECK(max_w > 0.0);

        // Verify probability ratio of overlapping token 20 vs base log-prob satisfies exact log_keep + log_mem_w.
        const double log_keep = std::log(1.0 - static_cast<double>(rd.novel_lex_alpha));
        const double log_mem_w = lu + std::log(static_cast<double>(rd.novel_lex_alpha));
        std::vector<float> ref_lp = lpb;
        for (std::size_t i = 0; i < kV; ++i) {
            if (!seen[i]) {
                const double kept = static_cast<double>(lpb[i]) + log_keep;
                if (w_merged[i] > 0.0) {
                    const double mem = log_mem_w + std::log(w_merged[i]);
                    const double mx = std::max(kept, mem);
                    ref_lp[i] = static_cast<float>(mx + std::log(std::exp(kept - mx) + std::exp(mem - mx)));
                } else {
                    ref_lp[i] = static_cast<float>(kept);
                }
            }
        }
        CHECK(MaxAbsDiffVec(lpd, ref_lp) <= 1.5e-6F);
        (void)top1_id;
        (void)u_prob;
    };

    // Case A: Doc-start (uni-only) on token 5 -> lam_bi = 0.0
    run_step_check({5}, {}, {{20, 3.0F}, {21, 2.0F}, {22, 1.0F}, {23, 1.0F}}, 0.0F, true);

    // Case B: bi+uni overlap dedup (`match_bu` on token 20!) on (4, 5)
    const float exp_lam = 7.0F / (7.0F + tau);
    run_step_check({4, 5}, {{20, 5.0F}, {24, 2.0F}}, {{20, 3.0F}, {21, 2.0F}, {22, 1.0F}, {23, 1.0F}}, exp_lam, true);

    // Case C: bi-only on (6, 7) -> lam_bi = 1.0
    run_step_check({6, 7}, {{25, 4.0F}}, {}, 1.0F, true);

    // Case D: All-seen novel suppression (`has_cand == false`) on (10, 11, 8, 9)
    run_step_check({10, 11, 8, 9}, {{10, 2.0F}, {11, 3.0F}}, {}, 0.0F, false);

    // Case E: `<|file_sep|>` (bos=1) boundary reset isolates prev_tok and seen set!
    // Doc 1 ends with token 4, doc 2 starts with <|file_sep|>(1) then token 5 -> MUST NOT see prev=4 (bi=0, uni-only)!
    run_step_check({10, 11, 4, 1, 5}, {}, {{20, 3.0F}, {21, 2.0F}, {22, 1.0F}, {23, 1.0F}}, 0.0F, true);
    // And token 10 seen in doc 1 MUST be novel again in doc 2!
    run_step_check({10, 11, 1, 8, 9}, {{10, 2.0F}, {11, 3.0F}}, {}, 1.0F, true);

    // Case F: Isolate lex_feats[12..15] directly by zeroing weights [0..11] and asserting exact sigmoid(raw_b)!
    {
        CplmConfig iso_cfg = hd.config();
        CplmWeights iso_w = hd.weights();
        iso_w.novel_lex_gate_w.assign(16u, 0.0F);
        iso_w.novel_lex_gate_w[12] = 1.7F;   // log1p(s_bi) / 8.0
        iso_w.novel_lex_gate_w[13] = -0.9F;  // log1p(s_uni) / 8.0
        iso_w.novel_lex_gate_w[14] = 2.3F;   // lam_bi
        iso_w.novel_lex_gate_w[15] = 1.4F;   // max_w_norm
        iso_w.novel_lex_gate_b = 3.1F;
        CplmHead hiso;
        REQUIRE_MESSAGE(CplmHead::BuildFromWeights(iso_cfg, std::move(iso_w), hiso, err), err);
        CplmSession s_iso;
        s_iso.Init(&hiso);
        CplmWorkspace w_iso;
        std::vector<float> lp_iso(kV, 0.0F);
        CplmScoreResult r_iso{};
        REQUIRE(hiso.Score(s_iso, w_iso, h.data(), 4, logits.data(), nullptr, 0.0F, lp_iso.data(), r_iso, true, &err));
        REQUIRE(hiso.Score(s_iso, w_iso, h.data(), 5, logits.data(), nullptr, 0.0F, lp_iso.data(), r_iso, true, &err));
        // On (4, 5): s_bi = 7, s_uni = 7, lam_bi = 7 / (7 + tau), overlapped token 20 carries merged weight!
        const float p20_b = std::pow(5.0F, gamma) / (std::pow(5.0F, gamma) + std::pow(2.0F, gamma));
        const float p24_b = std::pow(2.0F, gamma) / (std::pow(5.0F, gamma) + std::pow(2.0F, gamma));
        const float sum_u = std::pow(3.0F, gamma) + std::pow(2.0F, gamma) + 2.0F;
        const float p20_u = std::pow(3.0F, gamma) / sum_u;
        const float p21_u = std::pow(2.0F, gamma) / sum_u;
        const float p22_u = 1.0F / sum_u;
        const float w20 = exp_lam * p20_b + (1.0F - exp_lam) * p20_u;
        const float max_w = std::max({w20, exp_lam * p24_b, (1.0F - exp_lam) * p21_u, (1.0F - exp_lam) * p22_u});
        const float expected_raw_b = 3.1F + 1.7F * (std::log1p(7.0F) / 8.0F) - 0.9F * (std::log1p(7.0F) / 8.0F) +
                                     2.3F * exp_lam + 1.4F * max_w + kCplmNovelLexPriorBias;
        const float expected_alpha = 1.0F / (1.0F + std::exp(-expected_raw_b));
        CHECK(r_iso.novel_lex_alpha == doctest::Approx(expected_alpha).epsilon(1e-6));
    }

    // 3. Optional env-var-gated golden safetensors smoke check (no hardcoded host paths).
    if (const char* gpath = std::getenv("SONDER_CPLM_DIRICHLET_GOLDEN"); gpath != nullptr && gpath[0] != '\0') {
        CplmHead gh;
        std::string gerr;
        REQUIRE_MESSAGE(CplmHead::LoadFromSafetensors(gpath, 0u, 0u, gh, gerr), gerr);
        CHECK(gh.config().use_dirichlet_backoff);
    }
}

TEST_CASE("cplm_sidecar: Wave-13A opt-in Q8_0 pointer ring, AVX2 VPSIGNB/VPMADDUBSW parity, and rollback") {
    constexpr std::size_t kDc = 64u;
    constexpr std::size_t kD = 64u;
    constexpr std::size_t kV = 256u;
    constexpr std::int32_t kSep = 15;

    // 1. Struct layout & memory budget check (72 B/key/stream -> 576 KiB @ 4096 keys both streams).
    REQUIRE(sizeof(CplmPointerBlockQ8_0) == 36u);

    // 2. Reject non-multiple-of-32 dim cleanly when use_q8_pointer_keys=true.
    {
        CplmConfig bad_cfg{};
        bad_cfg.dim = 16u;
        bad_cfg.hidden_size = 16u;
        bad_cfg.vocab_size = 32u;
        bad_cfg.use_q8_pointer_keys = true;
        CplmWeights bw{};
        bw.q_sym_proj.assign(16u * 16u, 0.01F);
        bw.k_sym_proj.assign(16u * 16u, 0.01F);
        bw.q_sym_norm.assign(16u, 1.0F);
        bw.k_sym_norm.assign(16u, 1.0F);
        bw.w_copy_sym.assign(16u, 0.01F);
        bw.k_sym_sink.assign(16u, 0.1F);
        CplmHead bh;
        std::string berr;
        CHECK_FALSE(CplmHead::BuildFromWeights(bad_cfg, std::move(bw), bh, berr));
    }

    // 3. Exact AVX2 vs scalar Q8_0 pack/dot/sweep equivalence + Cauchy-Schwarz error bound.
    {
        std::mt19937 rng(13101u);
        std::normal_distribution<float> dist(0.0F, 1.0F);
        constexpr std::size_t kNKeys = 128u;
        constexpr std::size_t kBpk = kDc / 32u;
        std::vector<float> fp_q(kDc);
        std::vector<float> fp_keys(kNKeys * kDc);
        for (float& x : fp_q) x = dist(rng);
        for (float& x : fp_keys) x = dist(rng);

        // Edge case: zero block + extreme +/- values.
        for (std::size_t i = 0; i < 32u; ++i) fp_keys[i] = 0.0F;
        fp_keys[32u] = 100.0F;
        fp_keys[33u] = -100.0F;

        std::vector<CplmPointerBlockQ8_0> q8_avx(kNKeys * kBpk);
        std::vector<CplmPointerBlockQ8_0> q8_scl(kNKeys * kBpk);
        for (std::size_t j = 0; j < kNKeys; ++j) {
            QuantizeCplmKeyFp32ToQ8_0(fp_keys.data() + j * kDc, kBpk, q8_avx.data() + j * kBpk, true);
            QuantizeCplmKeyFp32ToQ8_0(fp_keys.data() + j * kDc, kBpk, q8_scl.data() + j * kBpk, false);
            for (std::size_t b = 0; b < kBpk; ++b) {
                CHECK(q8_avx[j * kBpk + b].d == q8_scl[j * kBpk + b].d);
                for (std::size_t i = 0; i < 32u; ++i) {
                    CHECK(q8_avx[j * kBpk + b].qs[i] == q8_scl[j * kBpk + b].qs[i]);
                    CHECK(q8_avx[j * kBpk + b].qs[i] >= -127);
                    CHECK(q8_avx[j * kBpk + b].qs[i] <= 127);
                }
            }
        }

        const float scale = 1.0F / std::sqrt(static_cast<float>(kDc));
        std::vector<float> sc_avx(kNKeys, 0.0F);
        std::vector<float> sc_scl(kNKeys, 0.0F);
        PointerDotsCplmQ8_0(fp_q.data(), q8_avx.data(), kNKeys, kBpk, scale, sc_avx.data(), true);
        PointerDotsCplmQ8_0(fp_q.data(), q8_scl.data(), kNKeys, kBpk, scale, sc_scl.data(), false);

        CplmPointerBlockQ8_0 qb[kBpk];
        QuantizeCplmKeyFp32ToQ8_0(fp_q.data(), kBpk, qb, false);

        double max_bound_ratio = 0.0;
        for (std::size_t j = 0; j < kNKeys; ++j) {
            CHECK(sc_avx[j] == doctest::Approx(sc_scl[j]).epsilon(1e-6));
            // Cauchy-Schwarz bound: |scale| * sum_b (||q_b|| E_kb + ||k_b|| E_qb + E_qb E_kb)
            double fp_dot = 0.0;
            double bound = 0.0;
            for (std::size_t b = 0; b < kBpk; ++b) {
                const float* qv = fp_q.data() + b * 32u;
                const float* kv = fp_keys.data() + j * kDc + b * 32u;
                double qn2 = 0.0;
                double kn2 = 0.0;
                for (std::size_t i = 0; i < 32u; ++i) {
                    fp_dot += static_cast<double>(qv[i]) * kv[i];
                    qn2 += static_cast<double>(qv[i]) * qv[i];
                    kn2 += static_cast<double>(kv[i]) * kv[i];
                }
                const double eq = std::sqrt(32.0) * (0.50001 * qb[b].d + 1e-6);
                const double ek = std::sqrt(32.0) * (0.50001 * q8_scl[j * kBpk + b].d + 1e-6);
                bound += std::sqrt(qn2) * ek + std::sqrt(kn2) * eq + eq * ek;
            }
            const double err = std::fabs(static_cast<double>(sc_avx[j]) - fp_dot * scale);
            const double allow = bound * scale + 2e-5;
            CHECK(err <= allow);
            max_bound_ratio = std::max(max_bound_ratio, err / allow);
        }
        CHECK(max_bound_ratio < 1.0);
    }

    // 4. Full CplmSession Q8_0 vs FP32 parity: Append, Score, ScoreLast, non-commit Score,
    //    <|file_sep|> doc resets, CloneFrom, Truncate rollback, Reserve, and greedy argmax parity.
    {
        CplmHead h_fp = BuildSynthHead(kDc, kD, kV, /*ind=*/true, /*ugate=*/true, /*tilt=*/false, 13202u, kSep);
        CplmConfig cfg_q8 = h_fp.config();
        cfg_q8.use_q8_pointer_keys = true;
        CplmHead h_q8;
        std::string err;
        REQUIRE_MESSAGE(CplmHead::BuildFromWeights(cfg_q8, h_fp.weights(), h_q8, err), err);

        CplmSession s_fp;
        CplmSession s_q8;
        CplmSession s_clone;
        s_fp.Init(&h_fp);
        s_q8.Init(&h_q8);
        s_fp.Reserve(64u);
        s_q8.Reserve(64u);

        // Build a synthetic sequence with repeated multi-token copy burst + <|file_sep|> reset.
        const std::vector<std::int32_t> seq = {
            kSep, 21, 22, 23, 24, 25, 26, 27, 28,
            21, 22, 23, 24, 25, 26, 27, 28,
            kSep, 40, 41, 42, 40, 41, 42,
        };
        std::mt19937 rng(13203u);
        std::vector<float> h_vec;
        std::vector<float> base_logits;
        std::vector<float> lp_fp(kV);
        std::vector<float> lp_q8(kV);
        CplmWorkspace ws_fp;
        CplmWorkspace ws_q8;
        CplmScoreResult r_fp{};
        CplmScoreResult r_q8{};

        int greedy_match = 0;
        for (std::size_t t = 0; t < seq.size(); ++t) {
            h_vec = MakeVec(kD, rng, 0.5F);
            base_logits = MakeVec(kV, rng, 1.0F);
            // Make a strong base margin on copy targets when repeating to check greedy parity.
            if (t + 1u < seq.size()) {
                base_logits[static_cast<std::size_t>(seq[t + 1u])] += 3.0F;
            }
            REQUIRE(h_fp.Score(s_fp, ws_fp, h_vec.data(), seq[t], base_logits.data(), nullptr, 0.0F,
                               lp_fp.data(), r_fp, true, &err));
            REQUIRE(h_q8.Score(s_q8, ws_q8, h_vec.data(), seq[t], base_logits.data(), nullptr, 0.0F,
                               lp_q8.data(), r_q8, true, &err));
            CHECK(s_fp.current_doc_start() == s_q8.current_doc_start());
            CHECK(s_fp.current_doc_id() == s_q8.current_doc_id());
            CHECK(s_fp.current_doc_pos() == s_q8.current_doc_pos());

            const auto arg_fp = std::max_element(lp_fp.begin(), lp_fp.end()) - lp_fp.begin();
            const auto arg_q8 = std::max_element(lp_q8.begin(), lp_q8.end()) - lp_q8.begin();
            if (arg_fp == arg_q8) ++greedy_match;
            CHECK(std::fabs(r_fp.copy_gate - r_q8.copy_gate) < 0.02F);

            // Verify non-mutating ScoreLast matches Score.
            std::vector<float> lp_last(kV);
            CplmScoreResult r_last{};
            REQUIRE(h_q8.ScoreLast(s_q8, ws_q8, h_vec.data(), base_logits.data(), nullptr, 0.0F,
                                   lp_last.data(), r_last, &err));
            for (std::size_t v = 0; v < kV; ++v) {
                CHECK(lp_last[v] == doctest::Approx(lp_q8[v]).epsilon(1e-5));
            }
        }
        CHECK(greedy_match == static_cast<int>(seq.size()));

        // Verify memory ratio at L = seq.size().
        CHECK(s_q8.pointer_key_bytes() == seq.size() * 2u * 72u);
        CHECK(s_fp.pointer_key_bytes() == seq.size() * 2u * 256u);

        // Verify CloneFrom + Truncate across <|file_sep|> boundary matches fresh replay bitwise.
        REQUIRE(s_clone.CloneFrom(s_q8, 12u));
        s_q8.Truncate(12u);
        CHECK(s_q8.size() == 12u);
        CHECK(s_q8.current_doc_start() == s_clone.current_doc_start());
        REQUIRE(s_q8.k_sym_q8().size() == s_clone.k_sym_q8().size());
        CHECK(std::memcmp(s_q8.k_sym_q8().data(), s_clone.k_sym_q8().data(),
                          s_q8.k_sym_q8().size() * sizeof(CplmPointerBlockQ8_0)) == 0);
        CHECK(std::memcmp(s_q8.k_ind_q8().data(), s_clone.k_ind_q8().data(),
                          s_q8.k_ind_q8().size() * sizeof(CplmPointerBlockQ8_0)) == 0);

        // Non-committing Score leaves session unchanged.
        h_vec = MakeVec(kD, rng, 0.5F);
        base_logits = MakeVec(kV, rng, 1.0F);
        REQUIRE(h_q8.Score(s_q8, ws_q8, h_vec.data(), kSep, base_logits.data(), nullptr, 0.0F,
                           lp_q8.data(), r_q8, /*commit_to_session=*/false, &err));
        CHECK(s_q8.size() == 12u);
        // After <|file_sep|> doc start, induction stream has zero prior keys.
        CHECK(r_q8.log_w_ind < 0.0F);
    }

    // 5. Verify CplmSession::Reserve(4096) reserves doc_starts_ capacity and 4096-key Q8 footprint = 576 KiB.
    {
        CplmHead h_fp = BuildSynthHead(kDc, kD, 32u, /*ind=*/true, /*ugate=*/false, /*tilt=*/false, 13205u, kSep);
        CplmConfig cfg_q8 = h_fp.config();
        cfg_q8.use_q8_pointer_keys = true;
        CplmHead h_q8;
        std::string err;
        REQUIRE_MESSAGE(CplmHead::BuildFromWeights(cfg_q8, h_fp.weights(), h_q8, err), err);
        CplmSession s;
        s.Init(&h_q8);
        s.Reserve(4096u);
        std::vector<float> h(kD, 0.1F);
        // Appending 4096 separator tokens would reallocate doc_starts_ if Reserve() omitted it.
        std::vector<float> qs(kDc);
        std::vector<float> qi(kDc);
        for (std::size_t i = 0; i < 4096u; ++i) {
            REQUIRE(s.Append(h_q8, h.data(), kSep, qs.data(), qi.data(), &err));
        }
        CHECK(s.size() == 4096u);
        CHECK(s.pointer_key_bytes() == 576u * 1024u);  // 4096 * 72 * 2 = 589,824 B = 576 KiB
    }

    // 6. Round-2 regression: SetUseQ8PointerKeys(true) with dim=48 fails closed on Append,
    //    non-commit Score, and ScoreLast without clearing use_q8_pointer_keys().
    {
        CplmHead h48 = BuildSynthHead(48u, 48u, 64u, /*ind=*/true, /*ugate=*/false, /*tilt=*/false, 13206u, kSep);
        CplmSession s48;
        REQUIRE(s48.SetUseQ8PointerKeys(true));
        std::vector<float> h(48u, 0.1F);
        std::vector<float> logits(64u, 0.0F);
        std::vector<float> lp(64u, 0.0F);
        CplmWorkspace ws;
        CplmScoreResult res{};
        std::string err;

        CHECK_FALSE(s48.Append(h48, h.data(), kSep, nullptr, nullptr, &err));
        CHECK(s48.use_q8_pointer_keys());
        CHECK(s48.empty());
        CHECK_FALSE(h48.Score(s48, ws, h.data(), kSep, logits.data(), nullptr, 0.0F,
                              lp.data(), res, /*commit_to_session=*/false, &err));
        CHECK_FALSE(h48.ScoreLast(s48, ws, h.data(), logits.data(), nullptr, 0.0F, lp.data(), res, &err));

        // Cross-geometry mismatch guard on non-empty session.
        CplmSession s_ok;
        s_ok.Init(&h48);
        REQUIRE(s_ok.Append(h48, h.data(), kSep, nullptr, nullptr, &err));
        CplmHead h64 = BuildSynthHead(64u, 64u, 64u, /*ind=*/true, /*ugate=*/false, /*tilt=*/false, 13207u, kSep);
        std::vector<float> h64v(64u, 0.1F);
        CHECK_FALSE(h64.Score(s_ok, ws, h64v.data(), 20, logits.data(), nullptr, 0.0F,
                              lp.data(), res, /*commit_to_session=*/false, &err));
        CHECK_FALSE(h64.ScoreLast(s_ok, ws, h64v.data(), logits.data(), nullptr, 0.0F, lp.data(), res, &err));
    }
}

TEST_CASE("cplm sidecar: Wave-13B forced-scalar vs AVX2 equivalence across projections, Q8_0 dots, and scoring") {
    constexpr std::size_t kDc = 64u, kD = 64u, kV = 256u;
    constexpr std::int32_t kSep = 1;
    CplmHead head = BuildSynthHead(kDc, kD, kV, /*ind=*/true, /*ugate=*/true, /*tilt=*/true, 13301u, kSep);

    std::mt19937 rng(13302u);
    std::vector<float> h = MakeVec(kD, rng, 0.35F);
    std::vector<float> logits = MakeVec(kV, rng, 1.5F);
    // Include extreme +/-200 logits check on both paths.
    logits[3] = 200.0F;
    logits[7] = -200.0F;

    std::vector<float> qs_avx(kDc), ks_avx(kDc), qi_avx(kDc), ki_avx(kDc);
    std::vector<float> qs_sc(kDc), ks_sc(kDc), qi_sc(kDc), ki_sc(kDc);
    head.ProjectSymQK(h.data(), 5, qs_avx.data(), ks_avx.data());
    head.ProjectIndQK(h.data(), 5, qi_avx.data(), ki_avx.data());
    {
        ScopedForceCplmScalarForTest force(true);
        CHECK_FALSE(HasCplmPointerAvx2Support());
        head.ProjectSymQK(h.data(), 5, qs_sc.data(), ks_sc.data());
        head.ProjectIndQK(h.data(), 5, qi_sc.data(), ki_sc.data());
    }
    CHECK(MaxAbsDiffVec(qs_avx, qs_sc) < 1.0e-5F);
    CHECK(MaxAbsDiffVec(ks_avx, ks_sc) < 1.0e-5F);
    CHECK(MaxAbsDiffVec(qi_avx, qi_sc) < 1.0e-5F);
    CHECK(MaxAbsDiffVec(ki_avx, ki_sc) < 1.0e-5F);

    // Q8_0 pointer session scoring parity (AVX2 vs forced-scalar).
    CplmSession s_avx, s_sc;
    REQUIRE(s_avx.SetUseQ8PointerKeys(true));
    REQUIRE(s_sc.SetUseQ8PointerKeys(true));
    s_avx.Init(&head);
    s_sc.Init(&head);
    CplmWorkspace ws_avx, ws_sc;
    std::string err;
    for (std::size_t step = 0u; step < 33u; ++step) {
        std::vector<float> hs = MakeVec(kD, rng, 0.35F);
        const std::int32_t tok = (step == 0u) ? kSep : static_cast<std::int32_t>(10u + (step % 19u));
        REQUIRE(s_avx.Append(head, hs.data(), tok, nullptr, nullptr, &err));
        ScopedForceCplmScalarForTest force(true);
        REQUIRE(s_sc.Append(head, hs.data(), tok, nullptr, nullptr, &err));
    }
    std::vector<float> lp_avx(kV), lp_sc(kV);
    CplmScoreResult r_avx{}, r_sc{};
    REQUIRE(head.Score(s_avx, ws_avx, h.data(), 42, logits.data(), nullptr, 0.0F, lp_avx.data(), r_avx, false, &err));
    {
        ScopedForceCplmScalarForTest force(true);
        REQUIRE(head.Score(s_sc, ws_sc, h.data(), 42, logits.data(), nullptr, 0.0F, lp_sc.data(), r_sc, false, &err));
    }
    CHECK(SimplexError(lp_avx) < 1.0e-5F);
    CHECK(SimplexError(lp_sc) < 1.0e-5F);
    CHECK(MaxAbsDiffVec(lp_avx, lp_sc) < 2.0e-4F);
    CHECK(std::abs(r_avx.copy_gate - r_sc.copy_gate) < 1.0e-4F);
}

TEST_CASE("cplm sidecar: Wave-13B MKN_U16, skip-bigram isolation, rich gate, and subword morphology parity") {
    constexpr std::size_t kDc = 16u, kD = 16u, kV = 64u, kTopK = 4u;
    constexpr std::int32_t kSep = 1;

    // 1. MKN_U16 + skip_bigram + rich_lex_gate (width 21) + subword_morphology (width 14).
    {
        CplmHead base = BuildSynthHead(kDc, kD, kV, /*ind=*/true, /*ugate=*/true, /*tilt=*/false, 13401u, kSep);
        CplmConfig cfg = base.config();
        cfg.vocab_size = kV;
        cfg.use_pmi_prior = true;
        cfg.use_novel_lexical_mem = true;
        cfg.use_mkn_backoff = true;
        cfg.use_skip_bigram = true;
        cfg.use_rich_lex_gate = true;
        cfg.use_subword_morphology = true;
        cfg.lex_score_encoding = "mkn_u16_v1";
        cfg.lexical_top_k = kTopK;

        CplmWeights w = base.weights();
        w.unigram_log_prior.assign(kV, -2.0F);
        w.unigram_log_prior[20] = -1.0F;
        w.lm_delta_bias.assign(kV, 0.0F);
        w.novel_lex_gate_w.assign(kCplmMknSkipRichLexGateFeatures, 0.05F);
        w.novel_lex_gate_b = 2.0F;
        w.raw_beta_skip = 0.0F;

        auto make_mkn_tbl = [&](bool is_bi, std::uint32_t key_a, std::uint32_t key_b,
                                std::uint16_t tid, std::uint16_t code) {
            CplmCsrLexTable t;
            t.rows = 1u;
            t.nnz = 1u;
            t.is_bigram = is_bi;
            t.compact_u16_vocab = true;
            t.cnts_is_u16 = true;
            t.is_mkn_u16 = true;
            if (is_bi) t.keys_bi_u32 = {(key_a << 16u) | key_b};
            else t.keys_uni_u16 = {static_cast<std::uint16_t>(key_b)};
            t.indptr = {0u, 1u};
            t.ids_u16 = {tid};
            t.cnts_u16 = {code};
            return t;
        };
        // uni(11)->30, bi(10,11)->31, skip(9,11)->32 (all MKN_U16 nonzero codes).
        w.lex_uni_csr = make_mkn_tbl(false, 0u, 11u, 30u, 35000u);
        w.lex_bi_csr = make_mkn_tbl(true, 10u, 11u, 31u, 36000u);
        w.lex_skip_csr = make_mkn_tbl(true, 9u, 11u, 32u, 37000u);

        // Stem class 0 = {20, 21, 22}; sep token 1 must be -1.
        w.morph_stem_of_tok.assign(kV, -1);
        w.morph_stem_of_tok[20] = 0;
        w.morph_stem_of_tok[21] = 0;
        w.morph_stem_of_tok[22] = 0;
        w.morph_indptr = {0u, 3u};
        w.morph_members = {20u, 21u, 22u};
        w.morph_gate_w.assign(kCplmMorphGateFeatures, 0.1F);
        w.morph_gate_b = 2.5F;

        CplmHead head;
        std::string err;
        REQUIRE_MESSAGE(CplmHead::BuildFromWeights(cfg, std::move(w), head, err), err);
        CHECK(head.LexicalResidentBytes() > 0u);
        CHECK(head.LexicalAllocatedBytes() >= head.LexicalResidentBytes());

        std::mt19937 rng(13402u);
        std::vector<float> h = MakeVec(kD, rng, 0.25F);
        std::vector<float> logits(kV, 0.0F);
        std::vector<float> lm_w_mean(kD, 0.0F);
        CplmWorkspace ws;
        CplmSession s_short, s_full;
        s_short.Init(&head);
        s_full.Init(&head);
        // Short doc [sep, 11]: dp_q == 1 -> skip(9, 11) MUST NOT fire even if 9 preceded sep!
        REQUIRE(s_short.Append(head, h.data(), 9, nullptr, nullptr, &err));
        REQUIRE(s_short.Append(head, h.data(), kSep, nullptr, nullptr, &err));
        std::vector<float> lp_short(kV), lp_full(kV);
        CplmScoreResult r_short{}, r_full{};
        REQUIRE_MESSAGE(head.Score(s_short, ws, h.data(), 11, logits.data(), lm_w_mean.data(), 0.0F, lp_short.data(), r_short, false, &err), err);
        CHECK(SimplexError(lp_short) < 2.0e-6F);
        // Token 32 (only reachable via skip_bigram) must remain at base mass when dp_q < 2.
        CHECK(std::abs(lp_short[32] - lp_short[33]) < 1.0e-5F);

        // Full doc [sep, 9, 20, 11]: dp_q == 3 -> skip(9, 11)->32 fires AND stem 0 cousins (21,22) get boosted!
        REQUIRE(s_full.Append(head, h.data(), kSep, nullptr, nullptr, &err));
        REQUIRE(s_full.Append(head, h.data(), 9, nullptr, nullptr, &err));
        REQUIRE(s_full.Append(head, h.data(), 20, nullptr, nullptr, &err));
        REQUIRE_MESSAGE(head.Score(s_full, ws, h.data(), 11, logits.data(), lm_w_mean.data(), 0.0F, lp_full.data(), r_full, false, &err), err);
        CHECK(SimplexError(lp_full) < 2.0e-6F);
        CHECK(lp_full[32] > lp_full[33]);  // skip_bigram fired
        CHECK(lp_full[21] > lp_full[33]);  // morph cousin transferred from seen token 20
        CHECK(lp_full[22] > lp_full[33]);
        CHECK(std::isfinite(lp_full[20]));
        CHECK(r_full.novel_lex_alpha > 0.0F);
    }

    // 2. Mutual exclusion & fail-closed validation.
    {
        CplmHead base = BuildSynthHead(kDc, kD, kV, /*ind=*/true, /*ugate=*/true, /*tilt=*/false, 13403u, kSep);
        CplmConfig bad = base.config();
        bad.use_novel_lexical_mem = true;
        bad.use_dirichlet_backoff = true;
        bad.use_mkn_backoff = true;
        bad.lex_score_encoding = "mkn_u16_v1";
        CplmWeights bw = base.weights();
        bw.novel_lex_gate_w.assign(kCplmDirichletLexGateFeatures, 0.0F);
        CplmHead out;
        std::string err;
        CHECK_FALSE(CplmHead::BuildFromWeights(bad, bw, out, err));

        // Stray morph storage when disabled must fail closed.
        CplmConfig nm = base.config();
        CplmWeights mw = base.weights();
        mw.morph_stem_of_tok.assign(kV, -1);
        CHECK_FALSE(CplmHead::BuildFromWeights(nm, mw, out, err));

        // Unknown lex_score_encoding and use_novel_lexical_mem=true + "none" must fail closed.
        CplmConfig unk = base.config();
        unk.use_novel_lexical_mem = true;
        unk.lex_score_encoding = "bogus_enc";
        CplmWeights uw = base.weights();
        uw.novel_lex_gate_w.assign(kCplmNovelLexGateFeatures, 0.0F);
        CHECK_FALSE(CplmHead::BuildFromWeights(unk, uw, out, err));
        unk.lex_score_encoding = "none";
        CHECK_FALSE(CplmHead::BuildFromWeights(unk, uw, out, err));
    }

    // 3. Round-2 exact DecodeMknU16 numeric golden (catches any uniform 2x offset shift!)
    //    AND dp_q >= 2 skip_bigram isolation when q_tok == kSep or q_prev_tok == kSep.
    {
        CplmHead base = BuildSynthHead(kDc, kD, kV, /*ind=*/true, /*ugate=*/true, /*tilt=*/false, 13409u, kSep);
        CplmConfig cfg = base.config();
        cfg.vocab_size = kV;
        cfg.use_novel_lexical_mem = true;
        cfg.use_mkn_backoff = true;
        cfg.use_skip_bigram = true;
        cfg.use_rich_lex_gate = true;
        cfg.lex_score_encoding = "mkn_u16_v1";
        cfg.lexical_top_k = kTopK;

        CplmWeights w = base.weights();
        // M1_rich+skip width = 21: [0..9]=phi, [10]=top1_seen, [11]=u_prob, [12]=log1p(sb)/4, [13]=su, ...
        w.novel_lex_gate_w.assign(kCplmMknSkipRichLexGateFeatures, 0.0F);
        w.novel_lex_gate_w[12] = 4.0F;   // isolates sb = 2^((c_bi - 1)/2048 - 18)
        w.novel_lex_gate_w[13] = 1.0F;   // isolates su = 2^((c_uni - 1)/3072 - 21)
        w.novel_lex_gate_b = -kCplmNovelLexPriorBias;  // cancels -3.89182 shift -> raw_b = log1p(sb) + su
        w.raw_beta_skip = 0.0F;

        auto make_mkn = [&](bool is_bi, std::uint32_t a, std::uint32_t b, std::uint16_t tid, std::uint16_t code) {
            CplmCsrLexTable t;
            t.rows = 1u; t.nnz = 1u; t.is_bigram = is_bi; t.compact_u16_vocab = true;
            t.cnts_is_u16 = true; t.is_mkn_u16 = true;
            if (is_bi) t.keys_bi_u32 = {(a << 16u) | b};
            else t.keys_uni_u16 = {static_cast<std::uint16_t>(b)};
            t.indptr = {0u, 1u}; t.ids_u16 = {tid}; t.cnts_u16 = {code};
            return t;
        };
        // Exact unit scores: bi code 36865 -> 2^((36864)/2048 - 18) = 2^0 = 1.0;
        //                    uni code 64513 -> 2^((64512)/3072 - 21) = 2^0 = 1.0.
        w.lex_bi_csr = make_mkn(true, 10u, 11u, 31u, 36865u);
        w.lex_uni_csr = make_mkn(false, 0u, 11u, 30u, 64513u);
        w.lex_skip_csr = make_mkn(true, 9u, 11u, 32u, 36865u);

        CplmHead head;
        std::string err;
        REQUIRE_MESSAGE(CplmHead::BuildFromWeights(cfg, std::move(w), head, err), err);
        std::mt19937 rng(13410u);
        std::vector<float> h = MakeVec(kD, rng, 0.25F);
        std::vector<float> logits(kV, 0.0F);
        CplmWorkspace ws;
        CplmSession sess;
        sess.Init(&head);
        REQUIRE(sess.Append(head, h.data(), kSep, nullptr, nullptr, &err));
        REQUIRE(sess.Append(head, h.data(), 10, nullptr, nullptr, &err));
        std::vector<float> lp(kV);
        CplmScoreResult r{};
        REQUIRE_MESSAGE(head.Score(sess, ws, h.data(), 11, logits.data(), nullptr, 0.0F, lp.data(), r, false, &err), err);
        // Expected raw_b = log1p(1.0) + 1.0 = ln(2) + 1.0 => alpha = 1 / (1 + exp(-(ln(2)+1))) = 0.8446375...
        // Uniform 2x offset shift (21->20, 18->17) yields sb=2, su=2 => raw_b = ln(3)+2 => alpha = 0.95683 (diff > 0.11!).
        const float expected_raw_b = std::log1p(1.0F) + 1.0F;
        const float expected_alpha = 1.0F / (1.0F + std::exp(-expected_raw_b));
        CHECK(std::abs(r.novel_lex_alpha - expected_alpha) < 1.0e-5F);

        // dp_q >= 2 with q_prev_tok == kSep must NOT fire skip_bigram (even if 9 sits before sep).
        CplmSession s_sep;
        s_sep.Init(&head);
        REQUIRE(s_sep.Append(head, h.data(), 9, nullptr, nullptr, &err));
        REQUIRE(s_sep.Append(head, h.data(), kSep, nullptr, nullptr, &err));
        REQUIRE(s_sep.Append(head, h.data(), kSep, nullptr, nullptr, &err));
        std::vector<float> lp_sep(kV);
        CplmScoreResult r_sep{};
        REQUIRE(head.Score(s_sep, ws, h.data(), 11, logits.data(), nullptr, 0.0F, lp_sep.data(), r_sep, false, &err));
        CHECK(std::abs(lp_sep[32] - lp_sep[33]) < 1.0e-5F);
    }

    // 4. Round-2 AVX2 IEEE-754 underflow (exact +0.0F, no FLT_MIN), lane-0 NaN propagation, n==0, and odd lengths.
    if (HasCplmPointerAvx2Support()) {
        // n == 0
        float mx0 = 123.0F;
        double s0 = 123.0;
        CHECK(detail::Avx2CplmPointerLseAndSub(nullptr, 0u, nullptr, &mx0) == 0.0);
        detail::Avx2CplmExpSubMaxSum(nullptr, 0u, 0.0F, &s0);
        CHECK(s0 == 0.0);

        // d < -126.0F (-1e30F, -Inf) produces exact +0.0F in SIMD lanes (no FLT_MIN).
        for (std::size_t n : {std::size_t{1}, std::size_t{2}, std::size_t{3}, std::size_t{5},
                              std::size_t{7}, std::size_t{19}, std::size_t{32}}) {
            std::vector<float> sc(n, -1.0e30F);
            sc[n - 1u] = 0.0F;
            if (n >= 4u) sc[1] = -std::numeric_limits<float>::infinity();
            std::vector<float> eo(n, -1.0F);
            float mx = 0.0F;
            const double sum = detail::Avx2CplmPointerLseAndSub(sc.data(), n, eo.data(), &mx);
            CHECK(mx == 0.0F);
            CHECK(std::abs(sum - 1.0) < 1.0e-6);
            for (std::size_t i = 0u; i + 1u < n; ++i) {
                CHECK(eo[i] == 0.0F);
            }
            CHECK(std::abs(eo[n - 1u] - 1.0F) < 1.0e-6F);
        }

        // NaN at lane 0 with finite lane 16 propagates quiet NaN deterministically.
        std::vector<float> sn(24u, 1.0F);
        sn[0] = std::numeric_limits<float>::quiet_NaN();
        sn[16] = 5.0F;
        std::vector<float> en(24u, 0.0F);
        float mx_n = 0.0F;
        const double sum_n = detail::Avx2CplmPointerLseAndSub(sn.data(), sn.size(), en.data(), &mx_n);
        CHECK(std::isnan(mx_n));
        CHECK(std::isnan(sum_n));
        double sum_n2 = 0.0;
        detail::Avx2CplmExpSubMaxSum(sn.data(), sn.size(), 5.0F, &sum_n2);
        CHECK(std::isnan(sum_n2));
    }

    // 5. Round-2 mixed bi_keys_dtype=I64 (shift=32) / skip_keys_dtype=U32 (shift=16),
    //    mkn_u16_v1 code==0 rejection, and dense_v1 + use_skip_bigram rejection.
    {
        struct RawT {
            std::string name;
            std::string dtype;
            std::vector<std::uint64_t> shape;
            std::vector<std::uint8_t> bytes;
        };
        auto pack_raw_st = [](const std::vector<std::pair<std::string, std::string>>& meta,
                              const std::vector<RawT>& ts) {
            std::vector<std::uint8_t> payload;
            std::string hdr = "{";
            if (!meta.empty()) {
                hdr += "\"__metadata__\":{";
                for (std::size_t i = 0u; i < meta.size(); ++i) {
                    if (i > 0u) hdr += ",";
                    hdr += "\"" + meta[i].first + "\":\"" + meta[i].second + "\"";
                }
                hdr += "}";
            }
            for (std::size_t i = 0u; i < ts.size(); ++i) {
                if (!meta.empty() || i > 0u) hdr += ",";
                const std::uint64_t b = payload.size();
                payload.insert(payload.end(), ts[i].bytes.begin(), ts[i].bytes.end());
                const std::uint64_t e = payload.size();
                hdr += "\"" + ts[i].name + "\":{\"dtype\":\"" + ts[i].dtype + "\",\"shape\":[";
                for (std::size_t k = 0u; k < ts[i].shape.size(); ++k) {
                    if (k > 0u) hdr += ",";
                    hdr += std::to_string(ts[i].shape[k]);
                }
                hdr += "],\"data_offsets\":[" + std::to_string(b) + "," + std::to_string(e) + "]}";
            }
            hdr += "}";
            std::vector<std::uint8_t> out;
            AppendLeU64(out, hdr.size());
            out.insert(out.end(), hdr.begin(), hdr.end());
            out.insert(out.end(), payload.begin(), payload.end());
            return out;
        };
        auto f32_bytes = [](const std::vector<float>& v) {
            std::vector<std::uint8_t> b;
            for (float x : v) AppendLeU32(b, std::bit_cast<std::uint32_t>(x));
            return b;
        };
        auto u16_bytes = [](const std::vector<std::uint16_t>& v) {
            std::vector<std::uint8_t> b;
            for (std::uint16_t x : v) AppendLeU16(b, x);
            return b;
        };
        auto u32_bytes = [](const std::vector<std::uint32_t>& v) {
            std::vector<std::uint8_t> b;
            for (std::uint32_t x : v) AppendLeU32(b, x);
            return b;
        };
        auto i64_bytes = [](const std::vector<std::int64_t>& v) {
            std::vector<std::uint8_t> b;
            for (std::int64_t x : v) {
                const std::uint64_t u = static_cast<std::uint64_t>(x);
                for (int s = 0; s < 8; ++s) b.push_back(static_cast<std::uint8_t>((u >> (8 * s)) & 0xFFu));
            }
            return b;
        };

        auto make_mixed_buf = [&](std::uint16_t code_val, const std::string& lex_fmt) {
            std::vector<std::pair<std::string, std::string>> meta = MakeMeta(kDc, true, false, true, false, true, kSep);
            meta.push_back({"orrery_cplm_use_mkn_backoff", "1"});
            meta.push_back({"orrery_cplm_use_skip_bigram", "1"});
            meta.push_back({"orrery_cplm_use_rich_lex_gate", "1"});
            meta.push_back({"orrery_cplm_lex_score_encoding", "mkn_u16_v1"});
            meta.push_back({"orrery_cplm_lexical_top_k", "4"});
            meta.push_back({"orrery_cplm_lex_format", lex_fmt});
            meta.push_back({"orrery_cplm_lex_vocab_size", std::to_string(kV)});
            meta.push_back({"orrery_cplm_lex_uni_rows", "1"});
            meta.push_back({"orrery_cplm_lex_bi_rows", "1"});
            meta.push_back({"orrery_cplm_lex_skip_rows", "1"});
            meta.push_back({"orrery_cplm_lex_uni_nnz", "1"});
            meta.push_back({"orrery_cplm_lex_bi_nnz", "1"});
            meta.push_back({"orrery_cplm_lex_skip_nnz", "1"});
            meta.push_back({"orrery_cplm_lex_uni_keys_dtype", "U16"});
            meta.push_back({"orrery_cplm_lex_bi_keys_dtype", "I64"});
            meta.push_back({"orrery_cplm_lex_bi_key_shift", "32"});
            meta.push_back({"orrery_cplm_lex_skip_keys_dtype", "U32"});
            meta.push_back({"orrery_cplm_lex_skip_key_shift", "16"});
            meta.push_back({"orrery_cplm_lex_indptr_dtype", "U32"});
            meta.push_back({"orrery_cplm_lex_ids_dtype", "U16"});
            meta.push_back({"orrery_cplm_lex_uni_cnts_dtype", "U16"});
            meta.push_back({"orrery_cplm_lex_bi_cnts_dtype", "U16"});
            meta.push_back({"orrery_cplm_lex_skip_cnts_dtype", "U16"});

            std::mt19937 rng(13415u);
            std::vector<RawT> ts;
            for (const auto& st : MakeMinimalV1Tensors(kDc, kD, "F32", rng)) {
                ts.push_back({st.name, st.dtype, st.shape, f32_bytes(st.values)});
            }
            std::vector<float> ones(kDc, 1.0F), zeros_dc(kDc, 0.0F), zeros_d(kD, 0.0F);
            ts.push_back({"cplm_head.q_ind_proj.weight", "F32", {kDc, kD}, f32_bytes(MakeVec(kDc * kD, rng))});
            ts.push_back({"cplm_head.k_ind_proj.weight", "F32", {kDc, kD}, f32_bytes(MakeVec(kDc * kD, rng))});
            ts.push_back({"cplm_head.q_ind_norm.weight", "F32", {kDc}, f32_bytes(ones)});
            ts.push_back({"cplm_head.k_ind_norm.weight", "F32", {kDc}, f32_bytes(ones)});
            ts.push_back({"cplm_head.w_copy_ind", "F32", {kD}, f32_bytes(zeros_d)});
            ts.push_back({"cplm_head.copy_ind_bias", "F32", {}, f32_bytes({0.0F})});
            ts.push_back({"cplm_head.k_ind_sink", "F32", {kDc}, f32_bytes(zeros_dc)});
            ts.push_back({"cplm_head.sink_ind_bias", "F32", {}, f32_bytes({0.0F})});
            ts.push_back({"cplm_head.sink_ind_len_scale", "F32", {}, f32_bytes({0.0F})});
            ts.push_back({"cplm_head.ssmax_ind", "F32", {}, f32_bytes({0.0F})});
            ts.push_back({"cplm_head.sfx_weights", "F32", {3u}, f32_bytes({0.0F, 0.0F, 0.0F})});
            ts.push_back({"cplm_head.raw_recency", "F32", {}, f32_bytes({0.0F})});
            ts.push_back({"cplm_head.router_gate_prior", "F32", {10u, 2u}, f32_bytes(std::vector<float>(20u, 0.0F))});
            ts.push_back({"cplm_head.router_gate_fc1.weight", "F32", {16u, 10u}, f32_bytes(std::vector<float>(160u, 0.0F))});
            ts.push_back({"cplm_head.router_gate_fc1.bias", "F32", {16u}, f32_bytes(std::vector<float>(16u, 0.0F))});
            ts.push_back({"cplm_head.router_gate_fc2.weight", "F32", {2u, 16u}, f32_bytes(std::vector<float>(32u, 0.0F))});
            ts.push_back({"cplm_head.novel_lex_gate_proj.weight", "F32", {1u, kCplmMknSkipRichLexGateFeatures}, f32_bytes(std::vector<float>(kCplmMknSkipRichLexGateFeatures, 0.0F))});
            ts.push_back({"cplm_head.novel_lex_gate_proj.bias", "F32", {1u}, f32_bytes({0.0F})});
            ts.push_back({"cplm_head.raw_beta_skip", "F32", {}, f32_bytes({0.0F})});

            ts.push_back({"cplm_head.lex_uni_keys", "U16", {1u}, u16_bytes({11u})});
            ts.push_back({"cplm_head.lex_uni_indptr", "U32", {2u}, u32_bytes({0u, 1u})});
            ts.push_back({"cplm_head.lex_uni_ids", "U16", {1u}, u16_bytes({30u})});
            ts.push_back({"cplm_head.lex_uni_cnts", "U16", {1u}, u16_bytes({code_val})});

            ts.push_back({"cplm_head.lex_bi_keys", "I64", {1u}, i64_bytes({(std::int64_t{10} << 32) | 11})});
            ts.push_back({"cplm_head.lex_bi_indptr", "U32", {2u}, u32_bytes({0u, 1u})});
            ts.push_back({"cplm_head.lex_bi_ids", "U16", {1u}, u16_bytes({31u})});
            ts.push_back({"cplm_head.lex_bi_cnts", "U16", {1u}, u16_bytes({code_val})});

            ts.push_back({"cplm_head.lex_skip_keys", "U32", {1u}, u32_bytes({(9u << 16u) | 11u})});
            ts.push_back({"cplm_head.lex_skip_indptr", "U32", {2u}, u32_bytes({0u, 1u})});
            ts.push_back({"cplm_head.lex_skip_ids", "U16", {1u}, u16_bytes({32u})});
            ts.push_back({"cplm_head.lex_skip_cnts", "U16", {1u}, u16_bytes({code_val})});
            return pack_raw_st(meta, ts);
        };

        CplmHead mixed_head;
        std::string err;
        const auto ok_buf = make_mixed_buf(36865u, "csr_v1");
        REQUIRE_MESSAGE(CplmHead::LoadFromMemory(ok_buf.data(), ok_buf.size(), kD, kV, mixed_head, err), err);
        std::size_t skip_row = 99u;
        CHECK(mixed_head.weights().lex_skip_csr.find_row(9, 11, skip_row, false));
        CHECK(skip_row == 0u);
        std::size_t bi_row = 99u;
        CHECK(mixed_head.weights().lex_bi_csr.find_row(10, 11, bi_row, false));
        CHECK(bi_row == 0u);

        // Reserved code 0 must fail closed.
        const auto zero_buf = make_mixed_buf(0u, "csr_v1");
        CHECK_FALSE(CplmHead::LoadFromMemory(zero_buf.data(), zero_buf.size(), kD, kV, mixed_head, err));

        // dense_v1 + use_skip_bigram must fail closed explicitly.
        const auto dense_skip_buf = make_mixed_buf(36865u, "dense_v1");
        CHECK_FALSE(CplmHead::LoadFromMemory(dense_skip_buf.data(), dense_skip_buf.size(), kD, kV, mixed_head, err));
    }
}

TEST_CASE("wave15h: L4c 6-feature contextual richgate receipt parsing, safety, and single-pass bi/skip hits") {
    // 1. Receipt JSON parsing: absent => disabled legacy; valid v1 => enabled exact params.
    ContextualRichgate6F gate;
    std::string err;
    REQUIRE(ParseContextualRichgate6FFromReceiptJson(R"({"receipt_version":1})", gate, err));
    CHECK_FALSE(gate.enabled);
    CHECK(EvaluateContextualRichgate6F(gate, 2.0F, 0.5F, true, false, 0.2F) == doctest::Approx(0.70F));

    const std::string valid_receipt = R"({
        "contextual_richgate_6f": {
            "schema_version": "contextual_richgate_6f_v1",
            "weights": [-0.462, -0.403, 0.211, 0.620, 0.523, -0.324],
            "feature_mean": [3.5, 0.25, 0.4, 0.2, 0.3],
            "feature_std": [1.2, 0.15, 0.49, 0.4, 0.25]
        }
    })";
    REQUIRE_MESSAGE(ParseContextualRichgate6FFromReceiptJson(valid_receipt, gate, err), err);
    CHECK(gate.enabled);
    CHECK(gate.weights[0] == doctest::Approx(-0.462F));
    CHECK(gate.weights[3] == doctest::Approx(0.620F));
    CHECK(gate.feature_std[4] == doctest::Approx(0.25F));

    // Monotonicity checks matching Track A L4c learned signs:
    //   - bigram hit (+0.620) & skip hit (+0.523) raise alpha
    //   - higher pointer_seen_mass (-0.324) lowers alpha
    //   - higher base_novel_entropy (-0.403) lowers alpha
    const float a_none = EvaluateContextualRichgate6F(gate, 3.5F, 0.2F, false, false, 0.3F);
    const float a_bi = EvaluateContextualRichgate6F(gate, 3.5F, 0.2F, true, false, 0.3F);
    const float a_skip = EvaluateContextualRichgate6F(gate, 3.5F, 0.2F, false, true, 0.3F);
    const float a_both = EvaluateContextualRichgate6F(gate, 3.5F, 0.2F, true, true, 0.3F);
    const float a_high_ptr = EvaluateContextualRichgate6F(gate, 3.5F, 0.2F, true, true, 0.9F);
    const float a_high_ent = EvaluateContextualRichgate6F(gate, 6.0F, 0.2F, true, true, 0.3F);
    CHECK(a_bi > a_none);
    CHECK(a_skip > a_none);
    CHECK(a_both > a_bi);
    CHECK(a_both > a_skip);
    CHECK(a_high_ptr < a_both);
    CHECK(a_high_ent < a_both);

    // Extreme/NaN/Inf safety: always finite in [0, 1].
    const float a_nan = EvaluateContextualRichgate6F(gate, std::numeric_limits<float>::quiet_NaN(), 0.2F, true, false, 0.1F);
    const float a_inf = EvaluateContextualRichgate6F(gate, 1.0F, std::numeric_limits<float>::infinity(), true, false, 0.1F);
    CHECK(std::isfinite(a_nan));
    CHECK(a_nan == 0.0F);
    CHECK(std::isfinite(a_inf));
    CHECK(a_inf == 0.0F);

    // Extreme logit clamping does not overflow.
    ContextualRichgate6F extreme = gate;
    extreme.weights[0] = 1000.0F;
    CHECK(EvaluateContextualRichgate6F(extreme, 1.0F, 0.1F, false, false, 0.0F) == doctest::Approx(1.0F));
    extreme.weights[0] = -1000.0F;
    CHECK(EvaluateContextualRichgate6F(extreme, 1.0F, 0.1F, false, false, 0.0F) == doctest::Approx(0.0F));

    // Malformed receipts fail closed.
    for (const char* bad : {
             "",
             "not json",
             R"({"contextual_richgate_6f": 123})",
             R"({"contextual_richgate_6f": {"schema_version": "wrong_v0", "weights":[0,0,0,0,0,0], "feature_mean":[0,0,0,0,0], "feature_std":[1,1,1,1,1]}})",
             R"({"contextual_richgate_6f": {"schema_version": "contextual_richgate_6f_v1", "weights":[0,0,0,0,0], "feature_mean":[0,0,0,0,0], "feature_std":[1,1,1,1,1]}})",
             R"({"contextual_richgate_6f": {"schema_version": "contextual_richgate_6f_v1", "weights":[0,0,0,0,0,0], "feature_mean":[0,0,0,0,0], "feature_std":[1,0,1,1,1]}})",
             R"({"contextual_richgate_6f": {"schema_version": "contextual_richgate_6f_v1", "weights":[0,0,0,0,0,0], "feature_mean":[0,0,0,0,0], "feature_std":[1,-0.5,1,1,1]}})",
             R"({"contextual_richgate_6f": {"schema_version": "contextual_richgate_6f_v1", "weights":[0,0,0,0,0,0], "weights":[0,0,0,0,0,0], "feature_mean":[0,0,0,0,0], "feature_std":[1,1,1,1,1]}})",
             R"({"contextual_richgate_6f": {"schema_version": "contextual_richgate_6f_v1", "param_bytes": 127, "weights":[0,0,0,0,0,0], "feature_mean":[0,0,0,0,0], "feature_std":[1,1,1,1,1]}})",
             R"({"contextual_richgate_6f": {"schema_version": "contextual_richgate_6f_v1", "param_bytes": 128.0, "weights":[0,0,0,0,0,0], "feature_mean":[0,0,0,0,0], "feature_std":[1,1,1,1,1]}})",
             R"({"contextual_richgate_6f": {"schema_version": "contextual_richgate_6f_v1", "param_bytes": true, "weights":[0,0,0,0,0,0], "feature_mean":[0,0,0,0,0], "feature_std":[1,1,1,1,1]}})",
             R"({"contextual_richgate_6f": {"schema_version": "contextual_richgate_6f_v1", "weights":[1e500,0,0,0,0,0], "feature_mean":[0,0,0,0,0], "feature_std":[1,1,1,1,1]}})",
             R"({"note":"\uD800"})",
         }) {
        ContextualRichgate6F bad_gate;
        CHECK_FALSE(ParseContextualRichgate6FFromReceiptJson(bad, bad_gate, err));
        CHECK_FALSE(bad_gate.enabled);
    }

    // Valid param_bytes==128, clean underflow 1e-500 -> 0.0, and valid UTF-16 surrogate pair pass.
    const std::string valid_extra = R"({
        "note": "\uD83D\uDE00",
        "contextual_richgate_6f": {
            "schema_version": "contextual_richgate_6f_v1",
            "param_bytes": 128,
            "weights": [0, 1e-500, 0, 0, 0, 0],
            "feature_mean": [0, 0, 0, 0, 0],
            "feature_std": [1, 1, 1, 1, 1]
        }
    })";
    ContextualRichgate6F extra_gate;
    REQUIRE_MESSAGE(ParseContextualRichgate6FFromReceiptJson(valid_extra, extra_gate, err), err);
    CHECK(extra_gate.enabled);
    CHECK(extra_gate.weights[1] == 0.0F);

    // 2. Live CplmHead::Score single-pass has_bigram_hit / has_skip_hit + L4c richgate wiring.
    CplmConfig cfg;
    cfg.dim = 4u;
    cfg.hidden_size = 4u;
    cfg.vocab_size = 32u;
    cfg.use_induction = true;
    cfg.use_uncertainty_gate = true;
    cfg.use_novel_lexical_mem = true;
    cfg.use_skip_bigram = true;
    cfg.lex_score_encoding = "raw_counts_v1";
    cfg.bos_token_id = 1;

    CplmWeights w;
    w.q_sym_proj.assign(16u, 0.0F);
    w.k_sym_proj.assign(16u, 0.0F);
    w.q_sym_norm.assign(4u, 1.0F);
    w.k_sym_norm.assign(4u, 1.0F);
    w.w_copy_sym.assign(4u, 0.0F);
    w.k_sym_sink.assign(4u, 0.0F);
    w.q_ind_proj.assign(16u, 0.0F);
    w.k_ind_proj.assign(16u, 0.0F);
    w.q_ind_norm.assign(4u, 1.0F);
    w.k_ind_norm.assign(4u, 1.0F);
    w.w_copy_ind.assign(4u, 0.0F);
    w.k_ind_sink.assign(4u, 0.0F);
    w.router_gate_prior.assign(kCplmNumGateFeatures * 2u, 0.0F);
    w.router_gate_fc1_w.assign(kCplmGateHiddenDim * kCplmNumGateFeatures, 0.0F);
    w.router_gate_fc1_b.assign(kCplmGateHiddenDim, 0.0F);
    w.router_gate_fc2_w.assign(2u * kCplmGateHiddenDim, 0.0F);
    w.novel_lex_gate_w.assign(15u, 0.0F);
    w.novel_lex_gate_b = 0.0F;
    w.raw_beta_skip = 0.0F;
    w.contextual_richgate_6f = gate;

    // Unigram key 11 -> unseen token 20; bigram (10, 11) -> unseen token 21; skip (9, 11) -> unseen token 22.
    auto& uni = w.lex_uni_csr;
    uni.rows = 1u; uni.nnz = 1u; uni.compact_u16_vocab = true; uni.cnts_is_u16 = true;
    uni.keys_uni_u16 = {11u}; uni.indptr = {0u, 1u}; uni.ids_u16 = {20u}; uni.cnts_u16 = {5u};

    auto& bi = w.lex_bi_csr;
    bi.rows = 1u; bi.nnz = 1u; bi.is_bigram = true; bi.compact_u16_vocab = true; bi.cnts_is_u16 = true;
    bi.keys_bi_u32 = {(10u << 16u) | 11u}; bi.indptr = {0u, 1u}; bi.ids_u16 = {21u}; bi.cnts_u16 = {7u};
    REQUIRE(bi.build_bigram_directory(32u));

    auto& sk = w.lex_skip_csr;
    sk.rows = 1u; sk.nnz = 1u; sk.is_bigram = true; sk.compact_u16_vocab = true; sk.cnts_is_u16 = true;
    sk.keys_bi_u32 = {(9u << 16u) | 11u}; sk.indptr = {0u, 1u}; sk.ids_u16 = {22u}; sk.cnts_u16 = {6u};
    REQUIRE(sk.build_bigram_directory(32u));

    CplmHead head;
    REQUIRE_MESSAGE(CplmHead::BuildFromWeights(cfg, std::move(w), head, err), err);
    CHECK(head.contextual_richgate_6f().enabled);

    CplmSession sess;
    sess.Init(&head);
    CplmWorkspace ws;
    const std::vector<float> h(4u, 0.25F);
    const std::vector<float> logits(32u, 0.0F);
    std::vector<float> out_lp(32u, 0.0F);
    CplmScoreResult r;

    // Context: [9, 10, 11] => BOTH bigram (10, 11) and skip (9, 11) hit unseen candidates!
    REQUIRE(head.Score(sess, ws, h.data(), 9, logits.data(), nullptr, 0.0F, out_lp.data(), r, true, &err));
    REQUIRE(head.Score(sess, ws, h.data(), 10, logits.data(), nullptr, 0.0F, out_lp.data(), r, true, &err));
    REQUIRE(head.Score(sess, ws, h.data(), 11, logits.data(), nullptr, 0.0F, out_lp.data(), r, true, &err));
    CHECK(r.last_has_bigram_hit);
    CHECK(r.last_has_skip_hit);
    CHECK(r.last_used_contextual_richgate);
    CHECK(std::isfinite(r.novel_lex_alpha));
    CHECK(r.novel_lex_alpha > 0.0F);
    CHECK(r.novel_lex_alpha < 1.0F);

    // Probability distribution must stay properly normalized (~1.0).
    double prob_sum = 0.0;
    for (float lp : out_lp) prob_sum += std::exp(static_cast<double>(lp));
    CHECK(prob_sum == doctest::Approx(1.0).epsilon(1.0e-4));

    // When token 21 (only bi candidate) is already seen, has_bigram_hit flips false while has_skip_hit stays true!
    sess.Reset();
    REQUIRE(head.Score(sess, ws, h.data(), 21, logits.data(), nullptr, 0.0F, out_lp.data(), r, true, &err));
    REQUIRE(head.Score(sess, ws, h.data(), 9, logits.data(), nullptr, 0.0F, out_lp.data(), r, true, &err));
    REQUIRE(head.Score(sess, ws, h.data(), 10, logits.data(), nullptr, 0.0F, out_lp.data(), r, true, &err));
    REQUIRE(head.Score(sess, ws, h.data(), 11, logits.data(), nullptr, 0.0F, out_lp.data(), r, true, &err));
    CHECK_FALSE(r.last_has_bigram_hit);
    CHECK(r.last_has_skip_hit);
    CHECK(r.last_used_contextual_richgate);

    // Invalid BuildFromWeights with non-positive std fails closed.
    CplmWeights bad_w;
    bad_w.contextual_richgate_6f.enabled = true;
    bad_w.contextual_richgate_6f.feature_std = {1.0F, 0.0F, 1.0F, 1.0F, 1.0F};
    CplmHead bad_head;
    CHECK_FALSE(CplmHead::BuildFromWeights(cfg, std::move(bad_w), bad_head, err));

    // R1 Blocker 3 regression: -inf grammar-masked unseen tokens must NOT poison base_novel_entropy via (-inf)*0=NaN.
    {
        CplmWeights ew;
        ew.q_sym_proj.assign(16u, 0.0F); ew.k_sym_proj.assign(16u, 0.0F);
        ew.q_sym_norm.assign(4u, 1.0F); ew.k_sym_norm.assign(4u, 1.0F);
        ew.w_copy_sym.assign(4u, 0.0F); ew.k_sym_sink.assign(4u, 0.0F);
        ew.q_ind_proj.assign(16u, 0.0F); ew.k_ind_proj.assign(16u, 0.0F);
        ew.q_ind_norm.assign(4u, 1.0F); ew.k_ind_norm.assign(4u, 1.0F);
        ew.w_copy_ind.assign(4u, 0.0F); ew.k_ind_sink.assign(4u, 0.0F);
        ew.router_gate_prior.assign(kCplmNumGateFeatures * 2u, 0.0F);
        ew.router_gate_fc1_w.assign(kCplmGateHiddenDim * kCplmNumGateFeatures, 0.0F);
        ew.router_gate_fc1_b.assign(kCplmGateHiddenDim, 0.0F);
        ew.router_gate_fc2_w.assign(2u * kCplmGateHiddenDim, 0.0F);
        ew.novel_lex_gate_w.assign(15u, 0.0F);
        ew.novel_lex_gate_b = 0.0F;
        ew.raw_beta_skip = 0.0F;
        // Weight strictly on base_novel_entropy (feature 0): alpha = sigmoid(base_novel_entropy).
        ew.contextual_richgate_6f.enabled = true;
        ew.contextual_richgate_6f.weights = {0.0F, 1.0F, 0.0F, 0.0F, 0.0F, 0.0F};
        ew.contextual_richgate_6f.feature_mean = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
        ew.contextual_richgate_6f.feature_std = {1.0F, 1.0F, 1.0F, 1.0F, 1.0F};
        auto& u = ew.lex_uni_csr;
        u.rows = 1u; u.nnz = 1u; u.compact_u16_vocab = true; u.cnts_is_u16 = true;
        u.keys_uni_u16 = {11u}; u.indptr = {0u, 1u}; u.ids_u16 = {20u}; u.cnts_u16 = {5u};

        CplmHead ehead;
        REQUIRE_MESSAGE(CplmHead::BuildFromWeights(cfg, std::move(ew), ehead, err), err);
        CplmSession esess;
        esess.Init(&ehead);
        std::vector<float> masked_logits(32u, -std::numeric_limits<float>::infinity());
        // Exactly 4 finite equal-probability unseen tokens -> entropy = ln(4) ≈ 1.3863 -> sigmoid(ln 4) = 0.8.
        masked_logits[20] = 0.0F;
        masked_logits[21] = 0.0F;
        masked_logits[22] = 0.0F;
        masked_logits[23] = 0.0F;
        CplmScoreResult er;
        REQUIRE(ehead.Score(esess, ws, h.data(), 11, masked_logits.data(), nullptr, 0.0F, out_lp.data(), er, true, &err));
        CHECK(er.last_used_contextual_richgate);
        CHECK(std::isfinite(er.novel_lex_alpha));
        CHECK(er.novel_lex_alpha == doctest::Approx(0.8F).epsilon(1.0e-3));
    }

    // R1/R3 BOS isolation regression: bos_token_id at q_prev blocks skip-bigram across an intervening BOS
    // while preserving adjacent start-of-document (BOS, first_token) bigram matching PyTorch P7 golden.
    {
        CplmConfig bcfg = cfg;
        bcfg.bos_token_id = 10;
        CplmWeights bw;
        bw.q_sym_proj.assign(16u, 0.0F); bw.k_sym_proj.assign(16u, 0.0F);
        bw.q_sym_norm.assign(4u, 1.0F); bw.k_sym_norm.assign(4u, 1.0F);
        bw.w_copy_sym.assign(4u, 0.0F); bw.k_sym_sink.assign(4u, 0.0F);
        bw.q_ind_proj.assign(16u, 0.0F); bw.k_ind_proj.assign(16u, 0.0F);
        bw.q_ind_norm.assign(4u, 1.0F); bw.k_ind_norm.assign(4u, 1.0F);
        bw.w_copy_ind.assign(4u, 0.0F); bw.k_ind_sink.assign(4u, 0.0F);
        bw.router_gate_prior.assign(kCplmNumGateFeatures * 2u, 0.0F);
        bw.router_gate_fc1_w.assign(kCplmGateHiddenDim * kCplmNumGateFeatures, 0.0F);
        bw.router_gate_fc1_b.assign(kCplmGateHiddenDim, 0.0F);
        bw.router_gate_fc2_w.assign(2u * kCplmGateHiddenDim, 0.0F);
        bw.novel_lex_gate_w.assign(15u, 0.0F);
        bw.contextual_richgate_6f = gate;
        auto& b = bw.lex_bi_csr;
        b.rows = 1u; b.nnz = 1u; b.is_bigram = true; b.compact_u16_vocab = true; b.cnts_is_u16 = true;
        b.keys_bi_u32 = {(10u << 16u) | 11u}; b.indptr = {0u, 1u}; b.ids_u16 = {21u}; b.cnts_u16 = {7u};
        REQUIRE(b.build_bigram_directory(32u));
        auto& s = bw.lex_skip_csr;
        s.rows = 1u; s.nnz = 1u; s.is_bigram = true; s.compact_u16_vocab = true; s.cnts_is_u16 = true;
        s.keys_bi_u32 = {(9u << 16u) | 11u}; s.indptr = {0u, 1u}; s.ids_u16 = {22u}; s.cnts_u16 = {6u};
        REQUIRE(s.build_bigram_directory(32u));
        CplmHead bhead;
        REQUIRE_MESSAGE(CplmHead::BuildFromWeights(bcfg, std::move(bw), bhead, err), err);
        CplmSession bsess;
        bsess.Init(&bhead);
        CplmScoreResult br;
        REQUIRE(bhead.Score(bsess, ws, h.data(), 9, logits.data(), nullptr, 0.0F, out_lp.data(), br, true, &err));
        REQUIRE(bhead.Score(bsess, ws, h.data(), 10, logits.data(), nullptr, 0.0F, out_lp.data(), br, true, &err));
        REQUIRE(bhead.Score(bsess, ws, h.data(), 11, logits.data(), nullptr, 0.0F, out_lp.data(), br, true, &err));
        CHECK(br.last_has_bigram_hit);   // Start-of-doc (BOS=10, 11) bigram stays valid per PyTorch P7 golden.
        CHECK_FALSE(br.last_has_skip_hit);  // Skip (9, 11) across BOS=10 MUST be blocked.
    }
}

TEST_CASE("cplm_sidecar: rejects tiny rope_theta overflowing FP32 inverse frequency and FP32 eps underflow (F1)") {
    CplmConfig cfg{};
    cfg.dim = 64u;
    cfg.hidden_size = 16u;
    cfg.vocab_size = 64u;
    cfg.use_induction = false;
    cfg.rope_theta = 1.0e-300;
    CplmWeights w{};
    w.q_sym_proj.assign(cfg.dim * cfg.hidden_size, 0.01F);
    w.k_sym_proj.assign(cfg.dim * cfg.hidden_size, 0.01F);
    w.q_sym_norm.assign(cfg.dim, 1.0F);
    w.k_sym_norm.assign(cfg.dim, 1.0F);
    w.w_copy_sym.assign(cfg.hidden_size, 0.01F);
    w.k_sym_sink.assign(cfg.dim, 0.01F);
    CplmHead head;
    std::string err;
    CHECK_FALSE(CplmHead::BuildFromWeights(cfg, w, head, err));
    CHECK(err.find("overflows FP32") != std::string::npos);

    // Induction branch (use_induction=true) with dim=4: sym_half=2 (i=1 -> exp=0.5, 1e-40 -> 1e20 finite),
    // ind_rope_dim=2, ind_half=1 (or dim=8, ind_rope_dim=4, i=1 -> exp=0.5; dim=64, rope_theta=1e-40 -> sym i=31 overflows,
    // or test induction with dim=8, ind_rope_dim=4: sym max exp=6/8=0.75, ind max exp=2/4=0.5; sym overflows first at 1e-60,
    // so use_induction=true with dim=64 verifies the induction-enabled build path also rejects tiny rope_theta).
    cfg.use_induction = true;
    w.q_ind_proj.assign(cfg.dim * cfg.hidden_size, 0.01F);
    w.k_ind_proj.assign(cfg.dim * cfg.hidden_size, 0.01F);
    w.q_ind_norm.assign(cfg.dim, 1.0F);
    w.k_ind_norm.assign(cfg.dim, 1.0F);
    w.w_copy_ind.assign(cfg.hidden_size, 0.01F);
    w.k_ind_sink.assign(cfg.dim, 0.01F);
    CHECK_FALSE(CplmHead::BuildFromWeights(cfg, std::move(w), head, err));
    CHECK(err.find("overflows FP32") != std::string::npos);

    // LoadFromMemory metadata gates: orrery_rms_norm_eps underflowing to 0.0F and tiny orrery_rope_theta.
    auto make_min_buf = [&](const std::string& theta, const std::string& eps) {
        auto meta = MakeMeta(64u, false, false, false, false, false, 1);
        for (auto& kv : meta) {
            if (kv.first == "orrery_rope_theta") kv.second = theta;
            if (kv.first == "orrery_rms_norm_eps") kv.second = eps;
        }
        const std::vector<SynthTensor> tensors = {
            {"cplm_head.q_sym_proj.weight", "F32", {64u, 16u}, std::vector<float>(64u * 16u, 0.01F)},
            {"cplm_head.k_sym_proj.weight", "F32", {64u, 16u}, std::vector<float>(64u * 16u, 0.01F)},
            {"cplm_head.q_sym_norm.weight", "F32", {64u}, std::vector<float>(64u, 1.0F)},
            {"cplm_head.k_sym_norm.weight", "F32", {64u}, std::vector<float>(64u, 1.0F)},
            {"cplm_head.w_copy_sym", "F32", {16u}, std::vector<float>(16u, 0.01F)},
            {"cplm_head.copy_sym_bias", "F32", {1u}, {0.0F}},
            {"cplm_head.k_sym_sink", "F32", {64u}, std::vector<float>(64u, 0.01F)},
            {"cplm_head.sink_sym_bias", "F32", {1u}, {0.0F}},
        };
        return BuildSafetensorsBuffer(meta, tensors);
    };
    const auto bad_eps = make_min_buf("10000.0", "1e-50");
    CHECK_FALSE(CplmHead::LoadFromMemory(bad_eps.data(), bad_eps.size(), 16u, 64u, head, err));
    CHECK(err.find("orrery_rms_norm_eps") != std::string::npos);

    const auto bad_theta = make_min_buf("1e-300", "1e-6");
    CHECK_FALSE(CplmHead::LoadFromMemory(bad_theta.data(), bad_theta.size(), 16u, 64u, head, err));
    CHECK(err.find("overflows FP32") != std::string::npos);
}

}  // namespace sonder::backends::llamacpp
