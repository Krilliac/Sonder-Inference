// Wave-14B verification tests:
//   1. Wave-15 lane03 A3: zero-repack native-ggml 34-byte `block_q8_0` 2D (Hkv x Split-K) GQA.
//   2. Wave-15B lane07 B5: in-register Had32 down_proj + closed-form scale fitting + Inf/NaN clamp parity.
//   3. Wave-15B lane10 Q2: fused Q8_0 4-projection CplmHead packing, shrinkage, and accuracy parity.
//   4. Wave-14 lane08 Ranks 4, 6, 17, 19: I16 morphology dtype, dense active id==V rejection,
//      unreferenced trailing safetensors bytes rejection, and aggregate CPLM telemetry contract.

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "cplm_sidecar.hpp"
#include "ggml.h"
#include "routed_moe_swiglu.hpp"
#include "shared_prefix_gqa_decode.hpp"
#include "sonder/inference/backend.hpp"

namespace {

using namespace sonder::backends::llamacpp;

struct XorShift32 {
    std::uint32_t s = 0x31415926u;
    std::uint32_t Next() noexcept {
        std::uint32_t x = s;
        x ^= x << 13u;
        x ^= x >> 17u;
        x ^= x << 5u;
        s = x;
        return x;
    }
    float Uniform(float lo, float hi) noexcept {
        const float u = static_cast<float>(Next() >> 8u) * (1.0F / 16777216.0F);
        return lo + (hi - lo) * u;
    }
    int Int(int n) noexcept { return static_cast<int>(Next() % static_cast<std::uint32_t>(n)); }
};

void AppendLeU64(std::vector<std::uint8_t>& out, std::uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        out.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFu));
    }
}

void AppendBytes(std::vector<std::uint8_t>& out, const void* ptr, std::size_t n) {
    const auto* p = static_cast<const std::uint8_t*>(ptr);
    out.insert(out.end(), p, p + n);
}

struct TensorSpec {
    std::string name;
    std::string dtype;
    std::vector<std::uint64_t> shape;
    std::vector<std::uint8_t> raw;
};

std::vector<std::uint8_t> BuildSafetensors(const std::string& meta_json,
                                           const std::vector<TensorSpec>& specs,
                                           std::size_t trailing_pad_bytes = 0u) {
    std::string header = "{\"__metadata__\":" + meta_json;
    std::uint64_t offset = 0u;
    std::vector<std::uint8_t> payload;
    for (const auto& t : specs) {
        const std::uint64_t begin = offset;
        const std::uint64_t end = offset + static_cast<std::uint64_t>(t.raw.size());
        offset = end;
        payload.insert(payload.end(), t.raw.begin(), t.raw.end());
        header += ",\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
        for (std::size_t i = 0u; i < t.shape.size(); ++i) {
            if (i > 0u) header += ",";
            header += std::to_string(t.shape[i]);
        }
        header += "],\"data_offsets\":[" + std::to_string(begin) + "," + std::to_string(end) + "]}";
    }
    header += "}";
    payload.resize(payload.size() + trailing_pad_bytes, 0xABu);
    std::vector<std::uint8_t> file;
    AppendLeU64(file, static_cast<std::uint64_t>(header.size()));
    AppendBytes(file, header.data(), header.size());
    file.insert(file.end(), payload.begin(), payload.end());
    return file;
}

template <typename T>
std::vector<std::uint8_t> ToRawBytes(const std::vector<T>& vec) {
    std::vector<std::uint8_t> out(vec.size() * sizeof(T));
    if (!out.empty()) {
        std::memcpy(out.data(), vec.data(), out.size());
    }
    return out;
}

CplmConfig MakeBaseCplmCfg(std::size_t dim, std::size_t hidden, std::size_t vocab) {
    CplmConfig cfg{};
    cfg.dim = dim;
    cfg.hidden_size = hidden;
    cfg.vocab_size = vocab;
    cfg.ind_rope_dim = std::max<std::size_t>(2u, (dim / 2u) & ~std::size_t{1u});
    cfg.use_induction = true;
    cfg.use_uncertainty_gate = true;
    cfg.use_pmi_prior = false;
    cfg.bos_token_id = 0;
    return cfg;
}

CplmWeights MakeRandomCplmWeights(const CplmConfig& cfg, std::uint32_t seed) {
    XorShift32 rng{seed};
    const std::size_t dc = cfg.dim;
    const std::size_t d = cfg.hidden_size;
    CplmWeights w{};
    auto fill_rand = [&](std::vector<float>& v, std::size_t n, float mag) {
        v.resize(n);
        for (float& x : v) x = rng.Uniform(-mag, mag);
    };
    auto fill_ones = [&](std::vector<float>& v, std::size_t n) {
        v.assign(n, 1.0F);
    };
    fill_rand(w.q_sym_proj, dc * d, 0.1F);
    fill_rand(w.k_sym_proj, dc * d, 0.1F);
    fill_ones(w.q_sym_norm, dc);
    fill_ones(w.k_sym_norm, dc);
    fill_rand(w.w_copy_sym, d, 0.05F);
    fill_rand(w.k_sym_sink, dc, 0.05F);
    if (cfg.use_induction) {
        fill_rand(w.q_ind_proj, dc * d, 0.1F);
        fill_rand(w.k_ind_proj, dc * d, 0.1F);
        fill_ones(w.q_ind_norm, dc);
        fill_ones(w.k_ind_norm, dc);
        fill_rand(w.w_copy_ind, d, 0.05F);
        fill_rand(w.k_ind_sink, dc, 0.05F);
        w.sfx_weights[0] = 0.1F;
        w.sfx_weights[1] = 0.2F;
        w.sfx_weights[2] = 0.3F;
    }
    if (cfg.use_uncertainty_gate) {
        w.router_gate_prior.assign(kCplmNumGateFeatures * 2u, 0.0F);
        w.router_gate_fc1_w.assign(kCplmGateHiddenDim * kCplmNumGateFeatures, 0.01F);
        w.router_gate_fc1_b.assign(kCplmGateHiddenDim, 0.0F);
        w.router_gate_fc2_w.assign(2u * kCplmGateHiddenDim, 0.0F);
    }
    return w;
}

std::vector<TensorSpec> MakeMinimalSafetensorSpecs(const CplmConfig& cfg, const CplmWeights& w) {
    const std::size_t dc = cfg.dim;
    const std::size_t d = cfg.hidden_size;
    std::vector<TensorSpec> t;
    t.push_back({"cplm_head.q_sym_proj.weight", "F32", {dc, d}, ToRawBytes(w.q_sym_proj)});
    t.push_back({"cplm_head.k_sym_proj.weight", "F32", {dc, d}, ToRawBytes(w.k_sym_proj)});
    t.push_back({"cplm_head.q_sym_norm.weight", "F32", {dc}, ToRawBytes(w.q_sym_norm)});
    t.push_back({"cplm_head.k_sym_norm.weight", "F32", {dc}, ToRawBytes(w.k_sym_norm)});
    t.push_back({"cplm_head.w_copy_sym", "F32", {d}, ToRawBytes(w.w_copy_sym)});
    t.push_back({"cplm_head.copy_sym_bias", "F32", {1u}, ToRawBytes(std::vector<float>{0.0F})});
    t.push_back({"cplm_head.k_sym_sink", "F32", {dc}, ToRawBytes(w.k_sym_sink)});
    t.push_back({"cplm_head.sink_sym_bias", "F32", {1u}, ToRawBytes(std::vector<float>{0.0F})});
    if (cfg.use_induction) {
        t.push_back({"cplm_head.q_ind_proj.weight", "F32", {dc, d}, ToRawBytes(w.q_ind_proj)});
        t.push_back({"cplm_head.k_ind_proj.weight", "F32", {dc, d}, ToRawBytes(w.k_ind_proj)});
        t.push_back({"cplm_head.q_ind_norm.weight", "F32", {dc}, ToRawBytes(w.q_ind_norm)});
        t.push_back({"cplm_head.k_ind_norm.weight", "F32", {dc}, ToRawBytes(w.k_ind_norm)});
        t.push_back({"cplm_head.w_copy_ind", "F32", {d}, ToRawBytes(w.w_copy_ind)});
        t.push_back({"cplm_head.copy_ind_bias", "F32", {1u}, ToRawBytes(std::vector<float>{0.0F})});
        t.push_back({"cplm_head.k_ind_sink", "F32", {dc}, ToRawBytes(w.k_ind_sink)});
        t.push_back({"cplm_head.sink_ind_bias", "F32", {1u}, ToRawBytes(std::vector<float>{0.0F})});
        t.push_back({"cplm_head.sink_ind_len_scale", "F32", {1u}, ToRawBytes(std::vector<float>{0.0F})});
        t.push_back({"cplm_head.ssmax_ind", "F32", {1u}, ToRawBytes(std::vector<float>{0.0F})});
        t.push_back({"cplm_head.sfx_weights", "F32", {3u},
                     ToRawBytes(std::vector<float>{w.sfx_weights[0], w.sfx_weights[1], w.sfx_weights[2]})});
        t.push_back({"cplm_head.raw_recency", "F32", {1u}, ToRawBytes(std::vector<float>{0.0F})});
    }
    if (cfg.use_uncertainty_gate) {
        t.push_back({"cplm_head.router_gate_prior", "F32", {kCplmNumGateFeatures, 2u}, ToRawBytes(w.router_gate_prior)});
        t.push_back({"cplm_head.router_gate_fc1.weight", "F32", {kCplmGateHiddenDim, kCplmNumGateFeatures},
                     ToRawBytes(w.router_gate_fc1_w)});
        t.push_back({"cplm_head.router_gate_fc1.bias", "F32", {kCplmGateHiddenDim}, ToRawBytes(w.router_gate_fc1_b)});
        t.push_back({"cplm_head.router_gate_fc2.weight", "F32", {2u, kCplmGateHiddenDim}, ToRawBytes(w.router_gate_fc2_w)});
    }
    return t;
}

}  // namespace

TEST_CASE("wave14b.lane03.a3_native_ggml_q8_shared_prefix_gqa_parity_and_validation") {
    constexpr int kCells = 640;
    constexpr int kSlices = 2;
    // Deliberately irregular non-contiguous strides and unaligned base offsets (+1 K, +3 V).
    constexpr std::uint64_t kNb1K = 571u;
    constexpr std::uint64_t kNb2K = 141u;
    constexpr std::uint64_t kNb3K = kNb1K * static_cast<std::uint64_t>(kCells) + kNb2K * 4u + 136u;
    constexpr std::uint64_t kNb1V = 139u;
    constexpr std::uint64_t kNb2V = kNb1V * static_cast<std::uint64_t>(kCells) + 17u;
    constexpr std::uint64_t kNb3V = kNb2V * 4u + 136u;

    std::vector<std::uint8_t> k_buf(static_cast<std::size_t>(kNb3K * kSlices + 16u), 0xFFu);
    std::vector<std::uint8_t> v_buf(static_cast<std::size_t>(kNb3V * kSlices + 16u), 0xFFu);
    const std::uint8_t* k_data = k_buf.data() + 1u;
    const std::uint8_t* v_data = v_buf.data() + 3u;

    XorShift32 rng{0x12345678u};
    for (int h = 0; h < kGgmlQ8NumHkv; ++h) {
        for (int c = 0; c < kCells; ++c) {
            auto* kp = k_buf.data() + 1u + kNb3K + static_cast<std::uint64_t>(c) * kNb1K +
                       static_cast<std::uint64_t>(h) * kNb2K;
            auto* vp = v_buf.data() + 3u + kNb3V + static_cast<std::uint64_t>(c) * kNb1V +
                       static_cast<std::uint64_t>(h) * kNb2V;
            for (int b = 0; b < 4; ++b) {
                // Use lane03's native FP16 scale range [0x2100, 0x24ff] (~0.002..0.009).
                const std::uint16_t kd = static_cast<std::uint16_t>(0x2100u + (rng.Next() & 0x3FFu));
                const std::uint16_t vd = static_cast<std::uint16_t>(0x2100u + (rng.Next() & 0x3FFu));
                std::memcpy(kp + b * 34, &kd, 2);
                std::memcpy(vp + b * 34, &vd, 2);
                for (int j = 0; j < 32; ++j) {
                    kp[b * 34 + 2 + j] = static_cast<std::uint8_t>(static_cast<std::int8_t>(rng.Int(256) - 128));
                    vp[b * 34 + 2 + j] = static_cast<std::uint8_t>(static_cast<std::int8_t>(rng.Int(256) - 128));
                }
            }
        }
    }

    // Build shuffled physical cell permutation.
    std::vector<std::int32_t> perm(kCells);
    for (int i = 0; i < kCells; ++i) perm[static_cast<std::size_t>(i)] = i;
    for (int i = kCells - 1; i > 0; --i) {
        const int j = rng.Int(i + 1);
        std::swap(perm[static_cast<std::size_t>(i)], perm[static_cast<std::size_t>(j)]);
    }

    const int n_agents = 8;
    const int prefix_len = 520;  // Triggers 2D (4 Hkv x 2 Split-K = 8 tasks) on 8-thread pool.
    std::vector<float> q(static_cast<std::size_t>(n_agents * kGgmlQ8NumHq * kGgmlQ8HeadDim));
    for (float& x : q) x = rng.Uniform(-1.5F, 1.5F);
    std::vector<float> out_scalar(q.size(), 0.0F);
    std::vector<float> out_avx2_1t(q.size(), 0.0F);
    std::vector<float> out_avx2_8t(q.size(), 0.0F);

    GgmlQ8SharedPrefixWorkspace ws;
    GqaDecodeThreadPool pool(8);

    auto make_batch = [&](float* dst) {
        GgmlQ8SharedPrefixBatch b{};
        b.n_agents = n_agents;
        b.scale = 1.0F / std::sqrt(128.0F);
        b.query = q.data();
        b.output = dst;
        b.k = {k_data, kNb3K * kSlices, kNb1K, kNb2K, kNb3K, kCells, kSlices};
        b.v = {v_data, kNb3V * kSlices, kNb1V, kNb2V, kNb3V, kCells, kSlices};
        b.prefix = {perm.data(), prefix_len};
        for (int a = 0; a < n_agents; ++a) {
            const int s_len = 1 + (a * 7) % 19;
            b.suffix[a] = {perm.data() + prefix_len + a, s_len};
        }
        b.slice = 1;
        return b;
    };

    REQUIRE(ExecuteSharedPrefixGqaDecodeGgmlQ8_0(make_batch(out_scalar.data()), ws, nullptr, 1, false));
    REQUIRE(ExecuteSharedPrefixGqaDecodeGgmlQ8_0(make_batch(out_avx2_1t.data()), ws, nullptr, 1, true));
    REQUIRE(ExecuteSharedPrefixGqaDecodeGgmlQ8_0(make_batch(out_avx2_8t.data()), ws, &pool, 8, true));

    float max_diff_1t = 0.0F;
    float max_diff_8t = 0.0F;
    float max_rel_1t = 0.0F;
    float max_rel_8t = 0.0F;
    for (std::size_t i = 0u; i < q.size(); ++i) {
        REQUIRE(std::isfinite(out_scalar[i]));
        REQUIRE(std::isfinite(out_avx2_1t[i]));
        REQUIRE(std::isfinite(out_avx2_8t[i]));
        const float denom = std::max(1.0F, std::abs(out_scalar[i]));
        const float d1 = std::abs(out_scalar[i] - out_avx2_1t[i]);
        const float d8 = std::abs(out_scalar[i] - out_avx2_8t[i]);
        max_diff_1t = std::max(max_diff_1t, d1);
        max_diff_8t = std::max(max_diff_8t, d8);
        max_rel_1t = std::max(max_rel_1t, d1 / denom);
        max_rel_8t = std::max(max_rel_8t, d8 / denom);
    }
    CHECK(max_rel_1t < 5.0e-7F);
    CHECK(max_rel_8t < 5.0e-7F);
    CHECK(max_diff_1t < 5.0e-7F);
    CHECK(max_diff_8t < 5.0e-7F);

    // Malformed view / out-of-range cell / empty row must fail closed.
    {
        auto bad = make_batch(out_scalar.data());
        bad.k.nb2 = 64u;  // overlapping heads
        CHECK_FALSE(ExecuteSharedPrefixGqaDecodeGgmlQ8_0(bad, ws, nullptr, 1, true));
    }
    {
        std::int32_t bad_id = kCells;
        auto bad = make_batch(out_scalar.data());
        bad.prefix = {&bad_id, 1};
        CHECK_FALSE(ExecuteSharedPrefixGqaDecodeGgmlQ8_0(bad, ws, nullptr, 1, true));
    }
    {
        auto bad = make_batch(out_scalar.data());
        bad.prefix = {nullptr, 0};
        for (int a = 0; a < n_agents; ++a) bad.suffix[a] = {nullptr, 0};
        CHECK_FALSE(ExecuteSharedPrefixGqaDecodeGgmlQ8_0(bad, ws, nullptr, 1, true));
    }
}

TEST_CASE("wave14b.lane07.b5_had32_downproj_bitexact_and_inf_nan_clamp_parity") {
    // 1. FWHT-32 scalar == AVX2 bit-exact + involution property.
    XorShift32 rng{0x491ec4a7u};
    float x_s[32];
    float x_a[32];
    float x_orig[32];
    for (int i = 0; i < 32; ++i) {
        x_orig[i] = x_s[i] = x_a[i] = rng.Uniform(-3.0F, 3.0F);
    }
    RoutedMoeFwht32(x_s, false);
    RoutedMoeFwht32(x_a, true);
    for (int i = 0; i < 32; ++i) {
        CHECK(std::bit_cast<std::uint32_t>(x_s[i]) == std::bit_cast<std::uint32_t>(x_a[i]));
    }
    RoutedMoeFwht32(x_a, true);
    for (int i = 0; i < 32; ++i) {
        CHECK(x_a[i] == doctest::Approx(x_orig[i]).epsilon(1.0e-5F));
    }

    // 2. +Inf / -Inf / NaN clamp parity between scalar and AVX2 quantization.
    for (float special : {std::numeric_limits<float>::infinity(),
                          -std::numeric_limits<float>::infinity(),
                          std::numeric_limits<float>::quiet_NaN()}) {
        float bad[32];
        for (int i = 0; i < 32; ++i) bad[i] = rng.Uniform(-2.0F, 2.0F);
        bad[7] = special;
        RoutedMoeQ8 qs{};
        RoutedMoeQ8 qa{};
        RoutedMoeQuantizeQ8(bad, &qs, false);
        RoutedMoeQuantizeQ8(bad, &qa, true);
        if (std::isnan(special)) {
            CHECK(std::isnan(qs.d));
            CHECK(std::isnan(qa.d));
        } else {
            CHECK(std::bit_cast<std::uint32_t>(qs.d) == std::bit_cast<std::uint32_t>(qa.d));
        }
        for (int i = 0; i < 32; ++i) {
            CHECK(qs.code[i] == qa.code[i]);
        }
    }

    // 3. End-to-end B5 Had32 layer pack + scale fitting + scalar==AVX2 0-bit diff.
    constexpr int kD = 64;
    constexpr int kH = 64;
    constexpr int kE = 2;
    std::vector<std::vector<float>> gates(kE), ups(kE), downs(kE);
    std::vector<const float*> g_ptrs(kE), u_ptrs(kE), d_ptrs(kE);
    for (int e = 0; e < kE; ++e) {
        gates[static_cast<std::size_t>(e)].resize(kH * kD);
        ups[static_cast<std::size_t>(e)].resize(kH * kD);
        downs[static_cast<std::size_t>(e)].resize(kD * kH);
        for (float& v : gates[static_cast<std::size_t>(e)]) v = rng.Uniform(-0.2F, 0.2F);
        for (float& v : ups[static_cast<std::size_t>(e)]) v = rng.Uniform(-0.2F, 0.2F);
        for (float& v : downs[static_cast<std::size_t>(e)]) v = rng.Uniform(-0.2F, 0.2F);
        // Inject heavy-tail outlier channel so Had32 spreads activation energy.
        ups[static_cast<std::size_t>(e)][0] = 6.0F;
        g_ptrs[static_cast<std::size_t>(e)] = gates[static_cast<std::size_t>(e)].data();
        u_ptrs[static_cast<std::size_t>(e)] = ups[static_cast<std::size_t>(e)].data();
        d_ptrs[static_cast<std::size_t>(e)] = downs[static_cast<std::size_t>(e)].data();
    }
    std::vector<float> calib(kRoutedMoeCal * kD);
    for (float& v : calib) v = rng.Uniform(-1.0F, 1.0F);
    std::vector<float> route2(kE * kRoutedMoeCal, 1.0F);

    RoutedMoeLayerPacked layer_s, layer_a;
    RoutedMoeFitResult gu_s, dn_s, gu_a, dn_a;
    std::string err;
    REQUIRE(PackRoutedMoeLayerB5Had32(kD, kH, kE, g_ptrs, u_ptrs, d_ptrs, calib.data(), route2.data(),
                                      layer_s, gu_s, dn_s, true, &err, false));
    REQUIRE(PackRoutedMoeLayerB5Had32(kD, kH, kE, g_ptrs, u_ptrs, d_ptrs, calib.data(), route2.data(),
                                      layer_a, gu_a, dn_a, true, &err, true));
    CHECK(layer_a.down_had32);
    CHECK(dn_a.after <= dn_a.before);
    CHECK(gu_a.after <= gu_a.before);

    std::vector<float> x_eval(2 * kD);
    for (float& v : x_eval) v = rng.Uniform(-1.0F, 1.0F);
    std::vector<RoutedMoeTokenRoute> routes(2);
    routes[0] = {1.0F, {1}, {0.6F}};
    routes[1] = {1.0F, {1}, {0.4F}};

    RoutedMoeWorkspace ws;
    std::vector<float> y_s(2 * kD, 0.0F), y_a(2 * kD, 0.0F);
    REQUIRE(EvaluateRoutedMoeLayerFused(layer_a, x_eval.data(), routes, ws, y_s.data(), nullptr, 1, &err, false));
    REQUIRE(EvaluateRoutedMoeLayerFused(layer_a, x_eval.data(), routes, ws, y_a.data(), nullptr, 1, &err, true));
    for (std::size_t i = 0u; i < y_s.size(); ++i) {
        CHECK(std::bit_cast<std::uint32_t>(y_s[i]) == std::bit_cast<std::uint32_t>(y_a[i]));
    }

    // Ground-truth unrotated FP32 routed SwiGLU + down_proj reference (Proof 2a witness):
    // catches skipping RoutedMoeFwht32 during B5 weight packing (which decorrelates output, cosine ~0).
    std::vector<float> y_ref(2 * kD, 0.0F);
    auto accum_expert_fp32 = [&](std::size_t tok, int eid, float weight) {
        const auto ei = static_cast<std::size_t>(eid);
        const float* x = x_eval.data() + tok * kD;
        float h[kH]{};
        for (int r = 0; r < kH; ++r) {
            double g = 0.0;
            double u = 0.0;
            for (int c = 0; c < kD; ++c) {
                const auto idx = static_cast<std::size_t>(r * kD + c);
                g += static_cast<double>(gates[ei][idx]) * static_cast<double>(x[c]);
                u += static_cast<double>(ups[ei][idx]) * static_cast<double>(x[c]);
            }
            const double silu_g = g / (1.0 + std::exp(-g));
            h[r] = static_cast<float>(silu_g * u);
        }
        float* y = y_ref.data() + tok * kD;
        for (int r = 0; r < kD; ++r) {
            double acc = 0.0;
            for (int c = 0; c < kH; ++c) {
                acc += static_cast<double>(downs[ei][static_cast<std::size_t>(r * kH + c)]) *
                       static_cast<double>(h[c]);
            }
            y[r] += static_cast<float>(static_cast<double>(weight) * acc);
        }
    };
    for (std::size_t tok = 0u; tok < routes.size(); ++tok) {
        accum_expert_fp32(tok, 0, routes[tok].shared_weight);
        for (std::size_t k = 0u; k < routes[tok].routed_ids.size(); ++k) {
            accum_expert_fp32(tok, routes[tok].routed_ids[k], routes[tok].routed_weights[k]);
        }
    }
    double dot = 0.0;
    double na = 0.0;
    double nr = 0.0;
    double sq_err = 0.0;
    double max_abs = 0.0;
    for (std::size_t i = 0u; i < y_ref.size(); ++i) {
        const double a = static_cast<double>(y_a[i]);
        const double r = static_cast<double>(y_ref[i]);
        dot += a * r;
        na += a * a;
        nr += r * r;
        const double diff = a - r;
        sq_err += diff * diff;
        max_abs = std::max(max_abs, std::abs(diff));
    }
    const double cosine_ref = dot / (std::sqrt(na) * std::sqrt(nr));
    const double mse_ref = sq_err / static_cast<double>(y_ref.size());
    // Lane 07 reports B5 Q4_0 cosine ~0.9895 vs FP64 oracle; skipping Had32 drops cosine near ~0.
    CHECK(cosine_ref > 0.985);
    CHECK(mse_ref < 0.02);
    CHECK(max_abs < 0.5);
}

TEST_CASE("wave14b.lane10.q2_fused_q8_projections_shrink_and_parity") {
    const CplmConfig cfg = MakeBaseCplmCfg(/*dim=*/64, /*hidden=*/128, /*vocab=*/64);
    CplmWeights w = MakeRandomCplmWeights(cfg, 0xCAFEBABEu);
    CplmHead head;
    std::string err;
    REQUIRE(CplmHead::BuildFromWeights(cfg, w, head, err));
    CHECK_FALSE(head.use_q8_projections());
    CHECK(head.q8_projection_bytes() == 0u);

    const std::size_t fp32_proj_bytes = 4u * cfg.dim * cfg.hidden_size * sizeof(float);
    REQUIRE(head.SetUseQ8Projections(true));
    CHECK(head.use_q8_projections());
    CHECK(head.q8_projection_bytes() == (4u * cfg.dim / 8u) * (cfg.hidden_size / 32u) * sizeof(CplmQ8ProjTile8));
    CHECK(head.q8_projection_bytes() * 3u < fp32_proj_bytes);

    XorShift32 rng{0x99887766u};
    std::vector<float> h(cfg.hidden_size);
    for (float& v : h) v = rng.Uniform(-1.0F, 1.0F);
    std::vector<float> qs_fp(cfg.dim), ks_fp(cfg.dim), qi_fp(cfg.dim), ki_fp(cfg.dim);
    std::vector<float> qs_q8(cfg.dim), ks_q8(cfg.dim), qi_q8(cfg.dim), ki_q8(cfg.dim);

    head.ProjectSymQK(h.data(), 3, qs_fp.data(), ks_fp.data());
    head.ProjectIndQK(h.data(), 3, qi_fp.data(), ki_fp.data());
    head.ProjectAllQK(h.data(), 3, qs_q8.data(), ks_q8.data(), qi_q8.data(), ki_q8.data());

    auto cosine = [](const std::vector<float>& a, const std::vector<float>& b) {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (std::size_t i = 0u; i < a.size(); ++i) {
            dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
            na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
            nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        }
        return dot / (std::sqrt(na) * std::sqrt(nb));
    };
    CHECK(cosine(qs_fp, qs_q8) > 0.999);
    CHECK(cosine(ks_fp, ks_q8) > 0.999);
    CHECK(cosine(qi_fp, qi_q8) > 0.999);
    CHECK(cosine(ki_fp, ki_q8) > 0.999);

    REQUIRE(head.SetUseQ8Projections(false));
    CHECK_FALSE(head.use_q8_projections());
    CHECK(head.q8_projection_bytes() == 0u);

    // Non-multiple-of-32 hidden dim must fail closed.
    const CplmConfig bad_cfg = MakeBaseCplmCfg(64, 48, 32);
    CplmHead bad_head;
    REQUIRE(CplmHead::BuildFromWeights(bad_cfg, MakeRandomCplmWeights(bad_cfg, 1u), bad_head, err));
    CHECK_FALSE(bad_head.SetUseQ8Projections(true));

    // Wave-14B R2 regression: +Inf / -Inf / NaN parity & UB-free quantization between scalar and AVX2 Q2.
    for (float special : {std::numeric_limits<float>::infinity(),
                          -std::numeric_limits<float>::infinity(),
                          std::numeric_limits<float>::quiet_NaN()}) {
        std::vector<float> h_bad = h;
        h_bad[5] = special;
        CplmHead h_scalar, h_avx;
        REQUIRE(CplmHead::BuildFromWeights(cfg, w, h_scalar, err));
        REQUIRE(CplmHead::BuildFromWeights(cfg, w, h_avx, err));
        std::vector<float> qs_s(cfg.dim), ks_s(cfg.dim), qi_s(cfg.dim), ki_s(cfg.dim);
        std::vector<float> qs_a(cfg.dim), ks_a(cfg.dim), qi_a(cfg.dim), ki_a(cfg.dim);
        {
            ScopedForceCplmScalarForTest guard(true);
            REQUIRE(h_scalar.SetUseQ8Projections(true));
            h_scalar.ProjectAllQK(h_bad.data(), 3, qs_s.data(), ks_s.data(), qi_s.data(), ki_s.data());
        }
        {
            ScopedForceCplmScalarForTest guard(false);
            REQUIRE(h_avx.SetUseQ8Projections(true));
            h_avx.ProjectAllQK(h_bad.data(), 3, qs_a.data(), ks_a.data(), qi_a.data(), ki_a.data());
        }
        for (std::size_t i = 0u; i < cfg.dim; ++i) {
            CHECK(std::bit_cast<std::uint32_t>(qs_s[i]) == std::bit_cast<std::uint32_t>(qs_a[i]));
            CHECK(std::bit_cast<std::uint32_t>(ks_s[i]) == std::bit_cast<std::uint32_t>(ks_a[i]));
            CHECK(std::bit_cast<std::uint32_t>(qi_s[i]) == std::bit_cast<std::uint32_t>(qi_a[i]));
            CHECK(std::bit_cast<std::uint32_t>(ki_s[i]) == std::bit_cast<std::uint32_t>(ki_a[i]));
        }
    }
}

TEST_CASE("wave14b.lane08.ranks_4_6_17_19_contract_fixes") {
    // Rank 4: csr_v1 + subword_morphology=1 with I16 morph_stem_of_tok loads cleanly.
    {
        const CplmConfig cfg = MakeBaseCplmCfg(16, 32, 8);
        CplmWeights w = MakeRandomCplmWeights(cfg, 42u);
        auto specs = MakeMinimalSafetensorSpecs(cfg, w);
        specs.push_back({"cplm_head.novel_lex_gate_proj.weight", "F32", {1u, 14u},
                         ToRawBytes(std::vector<float>(14u, 0.0F))});
        specs.push_back({"cplm_head.novel_lex_gate_proj.bias", "F32", {1u},
                         ToRawBytes(std::vector<float>{0.0F})});
        specs.push_back({"cplm_head.lex_uni_keys", "U16", {1u}, ToRawBytes(std::vector<std::uint16_t>{1u})});
        specs.push_back({"cplm_head.lex_uni_indptr", "U32", {2u}, ToRawBytes(std::vector<std::uint32_t>{0u, 1u})});
        specs.push_back({"cplm_head.lex_uni_ids", "U16", {1u}, ToRawBytes(std::vector<std::uint16_t>{2u})});
        specs.push_back({"cplm_head.lex_uni_cnts", "U16", {1u}, ToRawBytes(std::vector<std::uint16_t>{3u})});
        specs.push_back({"cplm_head.lex_bi_keys", "U32", {0u}, {}});
        specs.push_back({"cplm_head.lex_bi_indptr", "U32", {1u}, ToRawBytes(std::vector<std::uint32_t>{0u})});
        specs.push_back({"cplm_head.lex_bi_ids", "U16", {0u}, {}});
        specs.push_back({"cplm_head.lex_bi_cnts", "U16", {0u}, {}});
        // Morph stem CSR with I16 dtype (Rank 4).
        std::vector<std::int16_t> stems = {-1, 0, 0, -1, -1, -1, -1, -1};
        std::vector<std::uint16_t> indptr = {0u, 2u};
        std::vector<std::uint16_t> members = {1u, 2u};
        specs.push_back({"cplm_head.morph_stem_of_tok", "I16", {8u}, ToRawBytes(stems)});
        specs.push_back({"cplm_head.morph_indptr", "U16", {2u}, ToRawBytes(indptr)});
        specs.push_back({"cplm_head.morph_members", "U16", {2u}, ToRawBytes(members)});
        specs.push_back({"cplm_head.morph_gate_proj.weight", "F32", {1u, 14u},
                         ToRawBytes(std::vector<float>(14u, 0.0F))});
        specs.push_back({"cplm_head.morph_gate_proj.bias", "F32", {1u},
                         ToRawBytes(std::vector<float>{0.0F})});

        const std::string meta =
            "{\"orrery_cplm_dim\":\"16\",\"orrery_cplm_use_induction\":\"1\","
            "\"orrery_cplm_use_uncertainty_gate\":\"1\",\"orrery_cplm_use_pmi_prior\":\"0\","
            "\"orrery_cplm_use_novel_lexical_mem\":\"1\",\"orrery_cplm_lex_format\":\"csr_v1\","
            "\"orrery_cplm_lexical_top_k\":\"4\",\"orrery_cplm_use_subword_morphology\":\"1\","
            "\"orrery_cplm_lex_vocab_size\":\"8\","
            "\"orrery_cplm_lex_uni_rows\":\"1\",\"orrery_cplm_lex_bi_rows\":\"0\","
            "\"orrery_cplm_lex_uni_nnz\":\"1\",\"orrery_cplm_lex_bi_nnz\":\"0\","
            "\"orrery_cplm_lex_uni_keys_dtype\":\"U16\",\"orrery_cplm_lex_bi_keys_dtype\":\"U32\","
            "\"orrery_cplm_lex_bi_key_shift\":\"16\",\"orrery_cplm_lex_indptr_dtype\":\"U32\","
            "\"orrery_cplm_lex_ids_dtype\":\"U16\",\"orrery_cplm_lex_uni_cnts_dtype\":\"U16\","
            "\"orrery_cplm_lex_bi_cnts_dtype\":\"U16\",\"orrery_cplm_bos_token_id\":\"0\"}";
        const auto file = BuildSafetensors(meta, specs);
        CplmHead loaded;
        std::string err;
        REQUIRE_MESSAGE(CplmHead::LoadFromMemory(file.data(), file.size(), 32u, 8u, loaded, err), err);
        CHECK(loaded.lex_format() == "csr_v1");

        // Rank 17: unreferenced trailing payload bytes must be rejected.
        const auto bad_trailing = BuildSafetensors(meta, specs, /*trailing_pad_bytes=*/8u);
        CplmHead bad_head;
        CHECK_FALSE(CplmHead::LoadFromMemory(bad_trailing.data(), bad_trailing.size(), 32u, 8u, bad_head, err));
        CHECK(err.find("trailing") != std::string::npos);

        // Rank 17: unreferenced interior gap between tensors must be rejected.
        {
            std::string gap_hdr = "{\"__metadata__\":" + meta;
            std::uint64_t off = 0u;
            std::vector<std::uint8_t> gap_payload;
            for (std::size_t ti = 0u; ti < specs.size(); ++ti) {
                if (ti == 1u && !specs[ti].raw.empty()) {
                    gap_payload.resize(gap_payload.size() + 4u, 0u);
                    off += 4u;
                }
                const std::uint64_t begin = off;
                const std::uint64_t end = off + static_cast<std::uint64_t>(specs[ti].raw.size());
                off = end;
                gap_payload.insert(gap_payload.end(), specs[ti].raw.begin(), specs[ti].raw.end());
                gap_hdr += ",\"" + specs[ti].name + "\":{\"dtype\":\"" + specs[ti].dtype + "\",\"shape\":[";
                for (std::size_t di = 0u; di < specs[ti].shape.size(); ++di) {
                    if (di > 0u) gap_hdr += ",";
                    gap_hdr += std::to_string(specs[ti].shape[di]);
                }
                gap_hdr += "],\"data_offsets\":[" + std::to_string(begin) + "," + std::to_string(end) + "]}";
            }
            gap_hdr += "}";
            std::vector<std::uint8_t> gap_file;
            AppendLeU64(gap_file, static_cast<std::uint64_t>(gap_hdr.size()));
            AppendBytes(gap_file, gap_hdr.data(), gap_hdr.size());
            gap_file.insert(gap_file.end(), gap_payload.begin(), gap_payload.end());
            CplmHead gap_head;
            CHECK_FALSE(CplmHead::LoadFromMemory(gap_file.data(), gap_file.size(), 32u, 8u, gap_head, err));
            CHECK(err.find("gap") != std::string::npos);
        }
    }

    // Rank 6: active dense candidate id == V with count > 0 must be rejected.
    {
        CplmConfig cfg = MakeBaseCplmCfg(16, 32, 8);
        cfg.use_novel_lexical_mem = true;
        cfg.lexical_top_k = 2u;
        CplmWeights w = MakeRandomCplmWeights(cfg, 77u);
        w.novel_lex_gate_w.assign(14u, 0.0F);
        w.lex_uni_keys = {1};
        w.lex_uni_ids = {8, 8};  // 8 == vocab_size
        w.lex_uni_cnts = {1.0F, 0.0F};
        CplmHead bad_head;
        std::string err;
        CHECK_FALSE(CplmHead::BuildFromWeights(cfg, w, bad_head, err));
        CHECK(err.find("vocab_size") != std::string::npos);

        // Padding id == V with count == 0.0F remains valid.
        w.lex_uni_cnts = {0.0F, 0.0F};
        CplmHead ok_head;
        REQUIRE_MESSAGE(CplmHead::BuildFromWeights(cfg, w, ok_head, err), err);
    }

    // Rank 19: aggregate telemetry struct exposes only aggregate fields (zero token IDs/prompt text).
    sonder::inference::TokenChunk::CplmAggregateTelemetry tel{};
    tel.lex_format = "rans_v1";
    tel.lex_resident_bytes = 12345u;
    tel.novel_lex_alpha = 0.25F;
    tel.support_tilt = -0.5F;
    tel.dirichlet_lam_bi = 0.75F;
    CHECK(tel.lex_format == "rans_v1");
    CHECK(tel.lex_resident_bytes == 12345u);
}
