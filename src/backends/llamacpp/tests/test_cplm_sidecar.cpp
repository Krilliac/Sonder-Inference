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
#include <iostream>
#include <limits>
#include <memory>
#include <random>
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
            "{\"cplm_head.copy_sym_bias\":{\"dtype\":\"I32\",\"shape\":[],\"data_offsets\":[0,4]}}";
        std::vector<std::uint8_t> buf;
        AppendLeU64(buf, bad_dt.size());
        buf.insert(buf.end(), bad_dt.begin(), bad_dt.end());
        AppendLeU32(buf, 0u);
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

TEST_CASE("llamacpp cplm sidecar: LlamaCppBackend Load fails closed on corrupt or valid sidecar") {
    constexpr std::int64_t kEmbd = 16;
    constexpr std::int64_t kFf = 32;
    constexpr std::int64_t kHead = 2;
    constexpr std::int64_t kHeadKv = 2;
    constexpr std::int64_t kHeadDim = 8;
    constexpr std::int64_t kVocab = 8;

    const auto tmp_dir = std::filesystem::temp_directory_path() / "sonder_cplm_load_failclosed";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);
    const auto gguf_path = tmp_dir / "tiny_qwen3.gguf";
    const auto sidecar_path = tmp_dir / "tiny_qwen3.gguf.cplm.safetensors";

    // Build a valid 1-layer tiny Qwen3 GGUF matching the repo's test helper geometry.
    {
        struct GgufDel { void operator()(gguf_context* p) const noexcept { gguf_free(p); } };
        struct GgmlDel { void operator()(ggml_context* p) const noexcept { ggml_free(p); } };
        std::unique_ptr<gguf_context, GgufDel> ctx(gguf_init_empty());
        REQUIRE(ctx != nullptr);
        gguf_set_val_str(ctx.get(), "general.architecture", "qwen3");
        gguf_set_val_str(ctx.get(), "general.name", "cplm-failclosed-tiny");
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
        auto add_fill = [&](ggml_tensor* t, const char* name, float v) {
            ggml_set_name(t, name);
            auto* d = static_cast<float*>(t->data);
            for (std::int64_t i = 0; i < ggml_nelements(t); ++i) d[i] = v;
            gguf_add_tensor(ctx.get(), t);
        };
        add_fill(ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, kEmbd, kVocab), "token_embd.weight", 0.01F);
        add_fill(ggml_new_tensor_1d(gctx.get(), GGML_TYPE_F32, kEmbd), "output_norm.weight", 1.0F);
        add_fill(ggml_new_tensor_1d(gctx.get(), GGML_TYPE_F32, kEmbd), "blk.0.attn_norm.weight", 1.0F);
        add_fill(ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, kEmbd, kHeadDim * kHead), "blk.0.attn_q.weight", 0.01F);
        add_fill(ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, kEmbd, kHeadDim * kHeadKv), "blk.0.attn_k.weight", 0.01F);
        add_fill(ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, kEmbd, kHeadDim * kHeadKv), "blk.0.attn_v.weight", 0.01F);
        add_fill(ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, kHeadDim * kHead, kEmbd), "blk.0.attn_output.weight", 0.01F);
        add_fill(ggml_new_tensor_1d(gctx.get(), GGML_TYPE_F32, kHeadDim), "blk.0.attn_q_norm.weight", 1.0F);
        add_fill(ggml_new_tensor_1d(gctx.get(), GGML_TYPE_F32, kHeadDim), "blk.0.attn_k_norm.weight", 1.0F);
        add_fill(ggml_new_tensor_1d(gctx.get(), GGML_TYPE_F32, kEmbd), "blk.0.ffn_norm.weight", 1.0F);
        add_fill(ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, kEmbd, kFf), "blk.0.ffn_gate.weight", 0.01F);
        add_fill(ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, kFf, kEmbd), "blk.0.ffn_down.weight", 0.01F);
        add_fill(ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, kEmbd, kFf), "blk.0.ffn_up.weight", 0.01F);
        REQUIRE(gguf_write_to_file(ctx.get(), gguf_path.string().c_str(), /*only_meta=*/false));
    }

    LoadOptions opts;
    opts.model_path = gguf_path.string();
    opts.vocab_only = false;
    opts.n_ctx = 32;
    opts.n_batch = 8;
    opts.n_gpu_layers = 0;
    opts.n_slots = 1;

    // 1. Without sidecar: loads cleanly.
    {
        LlamaCppBackend be;
        const Status st = be.Load(opts);
        CHECK_MESSAGE(st.ok(), st.message);
    }

    // 2. With corrupt sidecar: fails closed with exact validation rejection.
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

    // 3. With valid v1 sidecar (use_pmi_prior=0): still fails closed (no silent no-op serving base logits).
    {
        std::mt19937 rng(7);
        const auto buf = BuildSafetensorsBuffer(MakeMeta(8, false, false, false, false, false, 0),
                                                MakeMinimalV1Tensors(8, static_cast<std::size_t>(kEmbd), "F32", rng));
        std::ofstream ofs(sidecar_path, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    }
    {
        LlamaCppBackend be;
        const Status st = be.Load(opts);
        CHECK_FALSE(st.ok());
        CHECK_FALSE(be.IsLoaded());
        CHECK(st.message.find("not yet wired") != std::string::npos);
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

}  // namespace sonder::backends::llamacpp
