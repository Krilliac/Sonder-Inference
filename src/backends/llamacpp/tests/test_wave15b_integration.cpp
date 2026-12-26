// Wave-15B integration tests covering:
//   Part 1: Wave-16 lane04 K1 fused predispatch + EvaluateRoutedMoeLayerWithPredispatch parity.
//   Part 2: All 9 Daybreak wave16/lane01 findings (Ranks 1..9).
//   Part 3: Top 4 wave16/lane07 orphaned seams (Ranks 2, 6, 11, 19).

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "batch_scheduler.hpp"
#include "cplm_sidecar.hpp"
#include "routed_moe_swiglu.hpp"
#include "routed_predispatch.hpp"
#include "shared_prefix_gqa_decode.hpp"
#include "sonder/backends/llamacpp/llamacpp_backend.h"

namespace {

using namespace sonder::backends::llamacpp;
namespace pd = sonder::backends::llamacpp::predispatch;

struct Rng32 {
    std::uint32_t s = 0xC001D00Du;
    std::uint32_t Next() noexcept {
        s ^= s << 13u;
        s ^= s >> 17u;
        s ^= s << 5u;
        return s;
    }
    float SignedUnit() noexcept {
        return static_cast<float>(Next() & 65535u) / 32768.0F - 1.0F;
    }
};

double Cosine(const double* a, const double* b, std::size_t n) {
    double dot = 0.0, aa = 0.0, bb = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        dot += a[i] * b[i];
        aa += a[i] * a[i];
        bb += b[i] * b[i];
    }
    if (aa == 0.0 || bb == 0.0) return aa == bb ? 1.0 : 0.0;
    return dot / (std::sqrt(aa) * std::sqrt(bb));
}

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

template <typename T>
std::vector<std::uint8_t> ToRawBytes(const std::vector<T>& vec) {
    std::vector<std::uint8_t> out(vec.size() * sizeof(T));
    if (!out.empty()) std::memcpy(out.data(), vec.data(), out.size());
    return out;
}

std::vector<std::uint8_t> BuildSafetensors(const std::string& meta_json,
                                           const std::vector<TensorSpec>& specs) {
    std::string header = "{\"__metadata__\":" + meta_json;
    std::uint64_t off = 0u;
    std::vector<std::uint8_t> payload;
    for (const auto& t : specs) {
        const std::uint64_t begin = off;
        const std::uint64_t end = off + static_cast<std::uint64_t>(t.raw.size());
        off = end;
        payload.insert(payload.end(), t.raw.begin(), t.raw.end());
        header += ",\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
        for (std::size_t i = 0u; i < t.shape.size(); ++i) {
            if (i > 0u) header += ",";
            header += std::to_string(t.shape[i]);
        }
        header += "],\"data_offsets\":[" + std::to_string(begin) + "," + std::to_string(end) + "]}";
    }
    header += "}";
    std::vector<std::uint8_t> file;
    AppendLeU64(file, static_cast<std::uint64_t>(header.size()));
    AppendBytes(file, header.data(), header.size());
    file.insert(file.end(), payload.begin(), payload.end());
    return file;
}

CplmConfig MakeCplmCfg(std::size_t dim, std::size_t hidden, std::size_t vocab) {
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

CplmWeights MakeCplmWeights(const CplmConfig& cfg, std::uint32_t seed, float mag = 0.25F) {
    Rng32 rng{seed};
    CplmWeights w{};
    auto fill = [&](std::vector<float>& v, std::size_t n, float m) {
        v.resize(n);
        for (float& x : v) x = rng.SignedUnit() * m;
    };
    const std::size_t dc = cfg.dim;
    const std::size_t d = cfg.hidden_size;
    fill(w.q_sym_proj, dc * d, mag);
    fill(w.k_sym_proj, dc * d, mag);
    w.q_sym_norm.assign(dc, 1.0F);
    w.k_sym_norm.assign(dc, 1.0F);
    fill(w.w_copy_sym, d, 0.1F);
    w.copy_sym_bias = 0.0F;
    fill(w.k_sym_sink, dc, 0.1F);
    w.sink_sym_bias = 0.0F;
    fill(w.q_ind_proj, dc * d, mag);
    fill(w.k_ind_proj, dc * d, mag);
    w.q_ind_norm.assign(dc, 1.0F);
    w.k_ind_norm.assign(dc, 1.0F);
    fill(w.w_copy_ind, d, 0.1F);
    w.copy_ind_bias = 0.0F;
    fill(w.k_ind_sink, dc, 0.1F);
    w.sink_ind_bias = 0.0F;
    w.sink_ind_len_scale = 0.0F;
    w.ssmax_ind = 0.0F;
    w.sfx_weights[0] = 0.0F;
    w.sfx_weights[1] = 0.0F;
    w.sfx_weights[2] = 0.0F;
    w.raw_recency = 0.0F;
    fill(w.router_gate_prior, kCplmNumGateFeatures * 2u, 0.05F);
    fill(w.router_gate_fc1_w, kCplmGateHiddenDim * kCplmNumGateFeatures, 0.05F);
    w.router_gate_fc1_b.assign(kCplmGateHiddenDim, 0.0F);
    fill(w.router_gate_fc2_w, 2u * kCplmGateHiddenDim, 0.05F);
    return w;
}

std::vector<std::uint8_t> BuildCplmSidecarBytes(const CplmConfig& cfg, const CplmWeights& w,
                                                const std::string& receipt_sha256) {
    std::string meta =
        "{\"orrery_cplm_version\":\"2\""
        ",\"orrery_cplm_dim\":\"" + std::to_string(cfg.dim) + "\""
        ",\"orrery_cplm_hidden_size\":\"" + std::to_string(cfg.hidden_size) + "\""
        ",\"orrery_cplm_vocab_size\":\"" + std::to_string(cfg.vocab_size) + "\""
        ",\"orrery_cplm_ind_rope_dim\":\"" + std::to_string(cfg.ind_rope_dim) + "\""
        ",\"orrery_cplm_use_induction\":\"1\""
        ",\"orrery_cplm_use_uncertainty_gate\":\"1\""
        ",\"orrery_cplm_use_pmi_prior\":\"0\""
        ",\"orrery_cplm_use_novel_lexical_mem\":\"1\""
        ",\"orrery_cplm_lex_format\":\"csr_v1\""
        ",\"orrery_cplm_lexical_top_k\":\"4\""
        ",\"orrery_cplm_lex_vocab_size\":\"" + std::to_string(cfg.vocab_size) + "\""
        ",\"orrery_cplm_lex_uni_rows\":\"1\",\"orrery_cplm_lex_bi_rows\":\"0\""
        ",\"orrery_cplm_lex_uni_nnz\":\"1\",\"orrery_cplm_lex_bi_nnz\":\"0\""
        ",\"orrery_cplm_lex_uni_keys_dtype\":\"U16\",\"orrery_cplm_lex_bi_keys_dtype\":\"U32\""
        ",\"orrery_cplm_lex_bi_key_shift\":\"16\",\"orrery_cplm_lex_indptr_dtype\":\"U32\""
        ",\"orrery_cplm_lex_ids_dtype\":\"U16\",\"orrery_cplm_lex_uni_cnts_dtype\":\"U16\""
        ",\"orrery_cplm_lex_bi_cnts_dtype\":\"U16\""
        ",\"orrery_cplm_bos_token_id\":\"0\"";
    if (!receipt_sha256.empty()) {
        meta += ",\"orrery_cplm_lex_receipt_sha256\":\"" + receipt_sha256 + "\"";
    }
    meta += "}";

    const std::size_t dc = cfg.dim;
    const std::size_t d = cfg.hidden_size;
    std::vector<TensorSpec> specs = {
        {"cplm_head.q_sym_proj.weight", "F32", {dc, d}, ToRawBytes(w.q_sym_proj)},
        {"cplm_head.k_sym_proj.weight", "F32", {dc, d}, ToRawBytes(w.k_sym_proj)},
        {"cplm_head.q_sym_norm.weight", "F32", {dc}, ToRawBytes(w.q_sym_norm)},
        {"cplm_head.k_sym_norm.weight", "F32", {dc}, ToRawBytes(w.k_sym_norm)},
        {"cplm_head.w_copy_sym", "F32", {d}, ToRawBytes(w.w_copy_sym)},
        {"cplm_head.copy_sym_bias", "F32", {1}, ToRawBytes(std::vector<float>{w.copy_sym_bias})},
        {"cplm_head.k_sym_sink", "F32", {dc}, ToRawBytes(w.k_sym_sink)},
        {"cplm_head.sink_sym_bias", "F32", {1}, ToRawBytes(std::vector<float>{w.sink_sym_bias})},
        {"cplm_head.q_ind_proj.weight", "F32", {dc, d}, ToRawBytes(w.q_ind_proj)},
        {"cplm_head.k_ind_proj.weight", "F32", {dc, d}, ToRawBytes(w.k_ind_proj)},
        {"cplm_head.q_ind_norm.weight", "F32", {dc}, ToRawBytes(w.q_ind_norm)},
        {"cplm_head.k_ind_norm.weight", "F32", {dc}, ToRawBytes(w.k_ind_norm)},
        {"cplm_head.w_copy_ind", "F32", {d}, ToRawBytes(w.w_copy_ind)},
        {"cplm_head.copy_ind_bias", "F32", {1}, ToRawBytes(std::vector<float>{w.copy_ind_bias})},
        {"cplm_head.k_ind_sink", "F32", {dc}, ToRawBytes(w.k_ind_sink)},
        {"cplm_head.sink_ind_bias", "F32", {1}, ToRawBytes(std::vector<float>{w.sink_ind_bias})},
        {"cplm_head.sink_ind_len_scale", "F32", {1}, ToRawBytes(std::vector<float>{w.sink_ind_len_scale})},
        {"cplm_head.ssmax_ind", "F32", {1}, ToRawBytes(std::vector<float>{w.ssmax_ind})},
        {"cplm_head.sfx_weights", "F32", {3}, ToRawBytes(std::vector<float>{w.sfx_weights[0], w.sfx_weights[1], w.sfx_weights[2]})},
        {"cplm_head.raw_recency", "F32", {1}, ToRawBytes(std::vector<float>{w.raw_recency})},
        {"cplm_head.router_gate_prior", "F32", {kCplmNumGateFeatures, 2u}, ToRawBytes(w.router_gate_prior)},
        {"cplm_head.router_gate_fc1.weight", "F32", {kCplmGateHiddenDim, kCplmNumGateFeatures}, ToRawBytes(w.router_gate_fc1_w)},
        {"cplm_head.router_gate_fc1.bias", "F32", {kCplmGateHiddenDim}, ToRawBytes(w.router_gate_fc1_b)},
        {"cplm_head.router_gate_fc2.weight", "F32", {2u, kCplmGateHiddenDim}, ToRawBytes(w.router_gate_fc2_w)},
        {"cplm_head.novel_lex_gate_proj.weight", "F32", {1u, 14u}, ToRawBytes(std::vector<float>(14u, 0.0F))},
        {"cplm_head.novel_lex_gate_proj.bias", "F32", {1u}, ToRawBytes(std::vector<float>{0.0F})},
        {"cplm_head.lex_uni_keys", "U16", {1u}, ToRawBytes(std::vector<std::uint16_t>{1u})},
        {"cplm_head.lex_uni_indptr", "U32", {2u}, ToRawBytes(std::vector<std::uint32_t>{0u, 1u})},
        {"cplm_head.lex_uni_ids", "U16", {1u}, ToRawBytes(std::vector<std::uint16_t>{2u})},
        {"cplm_head.lex_uni_cnts", "U16", {1u}, ToRawBytes(std::vector<std::uint16_t>{3u})},
        {"cplm_head.lex_bi_keys", "U32", {0u}, {}},
        {"cplm_head.lex_bi_indptr", "U32", {1u}, ToRawBytes(std::vector<std::uint32_t>{0u})},
        {"cplm_head.lex_bi_ids", "U16", {0u}, {}},
        {"cplm_head.lex_bi_cnts", "U16", {0u}, {}},
    };
    return BuildSafetensors(meta, specs);
}

}  // namespace

TEST_CASE("wave15b part1: K1 predispatch parity, threading, prefetch hints, and MoE integration") {
    if (!HasRoutedMoeAvx2Support()) {
        return;
    }
    constexpr int kDim = pd::width;  // 2048
    constexpr int kFfn = 64;
    constexpr int kRouted = 8;
    constexpr int kTotalExperts = 1 + kRouted;  // expert 0 = shared, 1..8 = routed

    Rng32 rng{0x15B004u};
    std::vector<float> x(kDim), gamma(kDim), rows(static_cast<std::size_t>(kRouted) * kDim);
    for (int i = 0; i < kDim; ++i) {
        x[static_cast<std::size_t>(i)] = rng.SignedUnit();
        gamma[static_cast<std::size_t>(i)] = 1.0F + 0.05F * rng.SignedUnit();
    }
    for (float& v : rows) v = rng.SignedUnit() / 32.0F;

    // Build tiny 2048x64 packed layer (1 shared + 8 routed experts).
    std::vector<std::vector<float>> gates(kTotalExperts), ups(kTotalExperts), downs(kTotalExperts);
    std::vector<const float*> g_ptrs(kTotalExperts), u_ptrs(kTotalExperts), d_ptrs(kTotalExperts);
    for (int e = 0; e < kTotalExperts; ++e) {
        gates[static_cast<std::size_t>(e)].resize(static_cast<std::size_t>(kFfn) * kDim);
        ups[static_cast<std::size_t>(e)].resize(static_cast<std::size_t>(kFfn) * kDim);
        downs[static_cast<std::size_t>(e)].resize(static_cast<std::size_t>(kDim) * kFfn);
        for (float& v : gates[static_cast<std::size_t>(e)]) v = rng.SignedUnit() * 0.05F;
        for (float& v : ups[static_cast<std::size_t>(e)]) v = rng.SignedUnit() * 0.05F;
        for (float& v : downs[static_cast<std::size_t>(e)]) v = rng.SignedUnit() * 0.05F;
        g_ptrs[static_cast<std::size_t>(e)] = gates[static_cast<std::size_t>(e)].data();
        u_ptrs[static_cast<std::size_t>(e)] = ups[static_cast<std::size_t>(e)].data();
        d_ptrs[static_cast<std::size_t>(e)] = downs[static_cast<std::size_t>(e)].data();
    }
    RoutedMoeLayerPacked layer;
    std::string err;
    REQUIRE_MESSAGE(PackRoutedMoeLayerRtn(kDim, kFfn, kTotalExperts, g_ptrs, u_ptrs, d_ptrs, layer, &err), err);

    std::vector<const RoutedMoePair*> first_ptrs(kRouted);
    for (int i = 0; i < kRouted; ++i) {
        first_ptrs[static_cast<std::size_t>(i)] = layer.experts[static_cast<std::size_t>(i + 1)].gate_up.data();
    }

    auto router = std::make_unique<pd::Router>();
    REQUIRE(pd::Prepare(*router, rows.data(), kRouted, first_ptrs.data()));

    // K0 vs K1 parity and 1T == 2T == 4T bitwise determinism.
    RoutedMoeTeam team2(2), team4(4);
    for (int k : {1, 2}) {
        std::array<RoutedMoeQ8, pd::blocks> q0{}, q1{}, q2{}, q4{};
        pd::Route r0{}, r1{}, r2{}, r4{};
        REQUIRE(pd::Separate(rows.data(), kRouted, x.data(), gamma.data(), 1e-5F, k, q0.data(), r0));
        REQUIRE(pd::Fused(*router, x.data(), gamma.data(), 1e-5F, k, q1.data(), r1));
        REQUIRE(pd::Fused(*router, x.data(), gamma.data(), 1e-5F, k, q2.data(), r2, &team2));
        REQUIRE(pd::Fused(*router, x.data(), gamma.data(), 1e-5F, k, q4.data(), r4, &team4));
        CHECK(std::memcmp(q1.data(), q2.data(), sizeof(q1)) == 0);
        CHECK(std::memcmp(q1.data(), q4.data(), sizeof(q1)) == 0);
        CHECK(std::memcmp(&r1, &r2, sizeof(r1)) == 0);
        CHECK(std::memcmp(&r1, &r4, sizeof(r1)) == 0);
        for (int j = 0; j < k; ++j) {
            CHECK(r1.ids[j] == r0.ids[j]);
            CHECK(std::abs(r1.weights[j] - r0.weights[j]) < 1e-5F);
        }
        std::vector<double> d0(kDim), d1(kDim);
        for (int b = 0; b < pd::blocks; ++b) {
            for (int j = 0; j < 32; ++j) {
                d0[static_cast<std::size_t>(b * 32 + j)] = static_cast<double>(q0[b].d) * q0[b].code[j];
                d1[static_cast<std::size_t>(b * 32 + j)] = static_cast<double>(q1[b].d) * q1[b].code[j];
            }
        }
        CHECK(Cosine(d0.data(), d1.data(), kDim) >= 0.99999);
    }

    // End-to-end EvaluateRoutedMoeLayerWithPredispatch vs manual Fused->Evaluate parity (shared expert 0 offset!).
    RoutedMoeWorkspace ws_pd, ws_ref;
    std::vector<float> y_pd(kDim, 0.0F), y_ref(kDim, 0.0F), y_scalar(kDim, 0.0F);
    pd::Route route_pd{};
    REQUIRE_MESSAGE(EvaluateRoutedMoeLayerWithPredispatch(layer, *router, x.data(), gamma.data(), 1e-5F, 2,
                                                          0.75F, ws_pd, y_pd.data(), &route_pd, &team2, 2, &err, true),
                    err);
    // Reference: run K1 once, build normalized y_norm manually? Better: compare against scalar K1+Evaluate!
    REQUIRE_MESSAGE(EvaluateRoutedMoeLayerWithPredispatch(layer, *router, x.data(), gamma.data(), 1e-5F, 2,
                                                          0.75F, ws_ref, y_scalar.data(), nullptr, nullptr, 1, &err, false),
                    err);
    std::vector<double> ypd_d(kDim), ysc_d(kDim);
    for (int i = 0; i < kDim; ++i) {
        ypd_d[static_cast<std::size_t>(i)] = y_pd[static_cast<std::size_t>(i)];
        ysc_d[static_cast<std::size_t>(i)] = y_scalar[static_cast<std::size_t>(i)];
    }
    CHECK(Cosine(ypd_d.data(), ysc_d.data(), kDim) >= 0.9999);

    // Independent FP32 reference check for shared-expert-0's exact contribution inside
    // EvaluateRoutedMoeLayerWithPredispatch (closes Wave-15B verifier note from d913a670).
    {
        std::vector<float> y_zero_shared(kDim, 0.0F);
        REQUIRE_MESSAGE(EvaluateRoutedMoeLayerWithPredispatch(layer, *router, x.data(), gamma.data(), 1e-5F, 2,
                                                              0.0F, ws_ref, y_zero_shared.data(), nullptr, &team2, 2, &err, true),
                        err);
        // Compute pure FP32 RMSNorm(x) * gamma and pure FP32 shared expert 0: down * (SiLU(gate * xn) * (up * xn)) * 0.75.
        double energy = 0.0;
        for (int i = 0; i < kDim; ++i) {
            const double xi = static_cast<double>(x[static_cast<std::size_t>(i)]);
            energy += xi * xi;
        }
        const double inv_rms = 1.0 / std::sqrt(energy / static_cast<double>(kDim) + 1e-5);
        std::vector<double> xn(kDim);
        for (int i = 0; i < kDim; ++i) {
            xn[static_cast<std::size_t>(i)] =
                static_cast<double>(x[static_cast<std::size_t>(i)]) * inv_rms *
                static_cast<double>(gamma[static_cast<std::size_t>(i)]);
        }
        std::vector<double> h_fp32(kFfn, 0.0);
        for (int r = 0; r < kFfn; ++r) {
            double g = 0.0, u = 0.0;
            const std::size_t row_off = static_cast<std::size_t>(r) * kDim;
            for (int c = 0; c < kDim; ++c) {
                g += static_cast<double>(g_ptrs[0][row_off + c]) * xn[static_cast<std::size_t>(c)];
                u += static_cast<double>(u_ptrs[0][row_off + c]) * xn[static_cast<std::size_t>(c)];
            }
            const double silu_g = g / (1.0 + std::exp(-g));
            h_fp32[static_cast<std::size_t>(r)] = silu_g * u;
        }
        std::vector<double> shared_fp32(kDim, 0.0);
        std::vector<double> shared_delta(kDim, 0.0);
        double max_abs_delta = 0.0;
        for (int r = 0; r < kDim; ++r) {
            double acc = 0.0;
            const std::size_t row_off = static_cast<std::size_t>(r) * kFfn;
            for (int c = 0; c < kFfn; ++c) {
                acc += static_cast<double>(d_ptrs[0][row_off + c]) * h_fp32[static_cast<std::size_t>(c)];
            }
            shared_fp32[static_cast<std::size_t>(r)] = 0.75 * acc;
            shared_delta[static_cast<std::size_t>(r)] =
                static_cast<double>(y_pd[static_cast<std::size_t>(r)]) -
                static_cast<double>(y_zero_shared[static_cast<std::size_t>(r)]);
            max_abs_delta = std::max(max_abs_delta, std::abs(shared_delta[static_cast<std::size_t>(r)]));
        }
        CHECK(max_abs_delta > 1e-4);
        CHECK(Cosine(shared_delta.data(), shared_fp32.data(), kDim) >= 0.99);
    }

    // Invalid argument checks.
    CHECK_FALSE(EvaluateRoutedMoeLayerWithPredispatch(layer, *router, x.data(), gamma.data(), -1.0F, 2, 1.0F, ws_pd, y_pd.data()));
    CHECK_FALSE(EvaluateRoutedMoeLayerWithPredispatch(layer, *router, x.data(), gamma.data(), 1e-5F, 3, 1.0F, ws_pd, y_pd.data()));
    RoutedMoeLayerPacked wrong_dim = layer;
    wrong_dim.dim = 64;
    CHECK_FALSE(EvaluateRoutedMoeLayerWithPredispatch(wrong_dim, *router, x.data(), gamma.data(), 1e-5F, 2, 1.0F, ws_pd, y_pd.data()));
    RoutedMoeLayerPacked too_few_experts = layer;
    too_few_experts.num_experts = kRouted;  // missing space for shared expert 0
    too_few_experts.experts.resize(kRouted);
    CHECK_FALSE(EvaluateRoutedMoeLayerWithPredispatch(too_few_experts, *router, x.data(), gamma.data(), 1e-5F, 2, 1.0F, ws_pd, y_pd.data()));

    // Measure lightweight 1T K0 vs K1 median latency (no flaky assertion).
    std::array<RoutedMoeQ8, pd::blocks> q_bench{};
    pd::Route r_bench{};
    for (int i = 0; i < 64; ++i) {
        (void)pd::Separate(rows.data(), kRouted, x.data(), gamma.data(), 1e-5F, 2, q_bench.data(), r_bench);
        (void)pd::Fused(*router, x.data(), gamma.data(), 1e-5F, 2, q_bench.data(), r_bench);
    }
    constexpr int kIters = 501;
    std::vector<long long> t0(kIters), t1(kIters);
    for (int i = 0; i < kIters; ++i) {
        const auto a = std::chrono::steady_clock::now();
        (void)pd::Separate(rows.data(), kRouted, x.data(), gamma.data(), 1e-5F, 2, q_bench.data(), r_bench);
        const auto b = std::chrono::steady_clock::now();
        (void)pd::Fused(*router, x.data(), gamma.data(), 1e-5F, 2, q_bench.data(), r_bench);
        const auto c = std::chrono::steady_clock::now();
        t0[static_cast<std::size_t>(i)] = std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count();
        t1[static_cast<std::size_t>(i)] = std::chrono::duration_cast<std::chrono::nanoseconds>(c - b).count();
    }
    std::sort(t0.begin(), t0.end());
    std::sort(t1.begin(), t1.end());
    std::printf("[wave15b] K1 1T E=8 k=2 median: K0=%lld ns, K1=%lld ns, speedup=%.2fx\n",
                t0[kIters / 2], t1[kIters / 2],
                t1[kIters / 2] > 0 ? static_cast<double>(t0[kIters / 2]) / static_cast<double>(t1[kIters / 2]) : 0.0);
}

TEST_CASE("wave15b part2: Daybreak lane01 Ranks 1, 2, 3, 8 (MoE geometry, dense tail, overflow, tolerance)") {
    // Rank 1: FitRoutedMoeLayerCoupledScales rejects empty gate_up / down and unaligned geometry.
    {
        RoutedMoeLayerPacked bad;
        bad.dim = 32;
        bad.ffn_dim = 32;
        bad.num_experts = 1;
        bad.experts.resize(1);  // empty gate_up and down
        std::vector<float> g(32 * 32, 0.1F), u(32 * 32, 0.1F), cal(kRoutedMoeCal * 32, 0.1F), r2(kRoutedMoeCal, 1.0F);
        RoutedMoeFitResult res;
        std::string err;
        CHECK_FALSE(FitRoutedMoeLayerCoupledScales(bad, {g.data()}, {u.data()}, cal.data(), r2.data(), res, &err));
        bad.dim = 30;
        CHECK_FALSE(FitRoutedMoeLayerCoupledScales(bad, {g.data()}, {u.data()}, cal.data(), r2.data(), res, &err));
    }

    // Rank 2: RoutedMoeDenseFp32Mix handles k < 0, k == 0, and non-multiple-of-32 tails without cross-row reads.
    {
        float y_neg[8]{1, 2, 3, 4, 5, 6, 7, 8};
        float x_dummy[1]{1.0F};
        float w_dummy[8]{1.0F};
        RoutedMoeDenseFp32Mix(w_dummy, x_dummy, -5, y_neg, 1.0F, false, true);
        CHECK(y_neg[0] == 1.0F);

        float y_zero[8]{1, 2, 3, 4, 5, 6, 7, 8};
        RoutedMoeDenseFp32Mix(w_dummy, x_dummy, 0, y_zero, 2.0F, false, true);
        for (float v : y_zero) CHECK(v == 0.0F);

        for (int k : {1, 7, 9, 31, 33, 65}) {
            std::vector<float> w(static_cast<std::size_t>(8 * k + 64), 1.0e6F);
            std::vector<float> x(static_cast<std::size_t>(k + 64), 2.0F);
            for (int r = 0; r < 8; ++r) {
                for (int j = 0; j < k; ++j) {
                    w[static_cast<std::size_t>(r * k + j)] = static_cast<float>((r + 1) + (j % 5) * 0.25F);
                }
            }
            for (int j = 0; j < k; ++j) {
                x[static_cast<std::size_t>(j)] = static_cast<float>((j % 7) - 3) * 0.5F;
            }
            float y_avx[8]{}, y_sc[8]{};
            RoutedMoeDenseFp32Mix(w.data(), x.data(), k, y_avx, 0.75F, false, true);
            RoutedMoeDenseFp32Mix(w.data(), x.data(), k, y_sc, 0.75F, false, false);
            for (int r = 0; r < 8; ++r) {
                CHECK(std::abs(y_avx[r] - y_sc[r]) <= 1e-4F * std::max(1.0F, std::abs(y_sc[r])));
            }
        }
    }

    // Rank 3: Checked size_t overflow guards in Pack/Fit/Evaluate.
    {
        RoutedMoeLayerPacked huge;
        huge.dim = 1048576;
        huge.ffn_dim = 1048576;
        huge.num_experts = 1;
        huge.experts.resize(1);
        float dummy = 0.0F;
        std::string err;
        RoutedMoeFitResult fit_res;
        RoutedMoeWorkspace ws;
        std::vector<RoutedMoeTokenRoute> routes(1);
        CHECK_FALSE(PackRoutedMoeLayerRtn(huge.dim, huge.ffn_dim, 1, {&dummy}, {&dummy}, {&dummy}, huge, &err));
        CHECK_FALSE(FitRoutedMoeLayerCoupledScales(huge, {&dummy}, {&dummy}, &dummy, &dummy, fit_res, &err));
        CHECK_FALSE(EvaluateRoutedMoeLayerFused(huge, &dummy, routes, ws, &dummy, nullptr, 1, &err));
    }

    // Rank 8: Bounded FP32 reduction tolerance witness on canceling [2^24, 1, ..., -2^24].
    {
        std::vector<float> w(8 * 32, 1.0F);
        std::vector<float> x(32, 0.0F);
        x[0] = 16777216.0F;
        x[1] = 1.0F;
        x[16] = -16777216.0F;
        float y_avx[8]{}, y_sc[8]{};
        RoutedMoeDenseFp32Mix(w.data(), x.data(), 32, y_avx, 1.0F, false, true);
        RoutedMoeDenseFp32Mix(w.data(), x.data(), 32, y_sc, 1.0F, false, false);
        CHECK(std::isfinite(y_avx[0]));
        CHECK(std::isfinite(y_sc[0]));
        CHECK(std::abs(y_avx[0] - y_sc[0]) <= 1.0F);
    }
}

TEST_CASE("wave15b part2: Daybreak lane01 Ranks 4, 5, 6 (CPLM Q2 scale overflow, speculative parity, hidden>4096)") {
    // Rank 4: binary16 scale overflow disables Q2 and retains finite FP32 fallback.
    {
        CplmConfig cfg = MakeCplmCfg(16, 32, 8);
        CplmWeights w = MakeCplmWeights(cfg, 44u, 0.1F);
        std::fill(w.q_sym_proj.begin(), w.q_sym_proj.end(), 1.0e7F);  // scale ~78740 > 65504
        CplmHead head;
        std::string err;
        REQUIRE_MESSAGE(CplmHead::BuildFromWeights(cfg, w, head, err), err);
        CHECK_FALSE(head.SetUseQ8Projections(true));
        CHECK_FALSE(head.use_q8_projections());
        std::vector<float> h(32, 1.0F), qs(16), ks(16), qi(16), ki(16);
        head.ProjectAllQK(h.data(), 0, qs.data(), ks.data(), qi.data(), ki.data());
        for (float v : qs) CHECK(std::isfinite(v));
        for (float v : ks) CHECK(std::isfinite(v));
    }

    // Rank 5: non-mutating ScoreWithHelper matches committed Score / ScoreLast when Q2 is active (both FP32 and Q8 keys).
    for (bool q8_keys : {false, true}) {
        CplmConfig cfg = MakeCplmCfg(32, 64, 16);
        CplmWeights w = MakeCplmWeights(cfg, 55u, 0.2F);
        CplmHead head;
        std::string err;
        REQUIRE_MESSAGE(CplmHead::BuildFromWeights(cfg, w, head, err), err);
        REQUIRE(head.SetUseQ8Projections(true));
        REQUIRE(head.use_q8_projections());

        CplmSession s_commit, s_spec;
        s_commit.Init(&head);
        s_spec.Init(&head);
        if (q8_keys) {
            REQUIRE(s_commit.SetUseQ8PointerKeys(true));
            REQUIRE(s_spec.SetUseQ8PointerKeys(true));
        }
        CplmWorkspace ws;
        ws.EnsureVocab(16);
        ws.EnsureDim(32);
        Rng32 rng{0x55AAu};
        std::vector<float> h(64), logits(16), lp_commit(16), lp_spec(16), lp_last(16);
        for (float& v : h) v = rng.SignedUnit();
        for (float& v : logits) v = rng.SignedUnit();
        CplmScoreResult rc{}, rs{}, rl{};
        REQUIRE(head.Score(s_commit, ws, h.data(), 0, logits.data(), nullptr, 0.0F, lp_commit.data(), rc, true, &err));
        REQUIRE(head.Score(s_spec, ws, h.data(), 0, logits.data(), nullptr, 0.0F, lp_spec.data(), rs, true, &err));
        for (float& v : h) v = rng.SignedUnit();
        REQUIRE(head.ScoreWithHelper(s_spec, ws, h.data(), 3, logits.data(), nullptr, 0.0F, lp_spec.data(), rs, nullptr, false, &err));
        REQUIRE(head.ScoreWithHelper(s_commit, ws, h.data(), 3, logits.data(), nullptr, 0.0F, lp_commit.data(), rc, nullptr, true, &err));
        REQUIRE(head.ScoreLast(s_commit, ws, h.data(), logits.data(), nullptr, 0.0F, lp_last.data(), rl, &err));
        for (std::size_t v = 0; v < 16; ++v) {
            CHECK(lp_spec[v] == doctest::Approx(lp_commit[v]).epsilon(1e-6));
            CHECK(lp_last[v] == doctest::Approx(lp_commit[v]).epsilon(1e-6));
        }
        CHECK(rs.touched_vocab == rc.touched_vocab);
    }

    // Rank 6: hidden_size=4128 (>4096) with Q2 enabled works via preallocated CplmWorkspace and never terminates without scratch.
    {
        CplmConfig cfg = MakeCplmCfg(16, 4128, 8);
        CplmWeights w = MakeCplmWeights(cfg, 66u, 0.05F);
        CplmHead head;
        std::string err;
        REQUIRE_MESSAGE(CplmHead::BuildFromWeights(cfg, w, head, err), err);
        REQUIRE(head.SetUseQ8Projections(true));
        CplmWorkspace ws;
        ws.EnsureDim(16);
        ws.EnsureVocab(8);
        ws.EnsureQ8Proj(4128, 16, true);
        std::vector<float> h(4128, 0.1F), qs1(16), ks1(16), qi1(16), ki1(16), qs2(16), ks2(16), qi2(16), ki2(16);
        // With preallocated workspace scratch: runs Q2 path cleanly.
        head.ProjectAllQK(h.data(), 0, qs1.data(), ks1.data(), qi1.data(), ki1.data(),
                          ws.q8_proj_in.data(), ws.q8_proj_in.size(),
                          ws.q8_proj_out.data(), ws.q8_proj_out.size());
        // Legacy 6-arg noexcept overload without scratch: falls back safely without allocating/terminating.
        head.ProjectAllQK(h.data(), 0, qs2.data(), ks2.data(), qi2.data(), ki2.data());
        for (float v : qs1) CHECK(std::isfinite(v));
        for (float v : qs2) CHECK(std::isfinite(v));
    }
}

TEST_CASE("wave15b part2: Daybreak lane01 Rank 7 (GQA Q8_0 max_threads cap)") {
    constexpr int kCells = 64;
    constexpr int kHeadDim = 128;
    constexpr int kBlocks = kHeadDim / 32;
    constexpr std::uint64_t kBlockBytes = 34u;
    constexpr std::uint64_t kRowBytes = static_cast<std::uint64_t>(kBlocks) * kBlockBytes;
    constexpr std::uint64_t kNb2 = static_cast<std::uint64_t>(kCells) * kRowBytes;
    constexpr std::uint64_t kTotalBytes = static_cast<std::uint64_t>(kGgmlQ8NumHkv) * kNb2;

    std::vector<std::uint8_t> k_buf(kTotalBytes, 0u), v_buf(kTotalBytes, 0u);
    std::vector<std::int32_t> prefix_ids(kCells);
    for (int i = 0; i < kCells; ++i) prefix_ids[static_cast<std::size_t>(i)] = i;
    std::vector<float> q(static_cast<std::size_t>(kGgmlQ8NumHq * kHeadDim), 0.1F);
    std::vector<float> out1(q.size(), 0.0F), out2(q.size(), 0.0F);

    GgmlQ8SharedPrefixBatch batch{};
    batch.n_agents = 1;
    batch.scale = 1.0F / std::sqrt(static_cast<float>(kHeadDim));
    batch.query = q.data();
    batch.k = {k_buf.data(), k_buf.size(), kRowBytes, kNb2, kTotalBytes, kCells, 1};
    batch.v = {v_buf.data(), v_buf.size(), kRowBytes, kNb2, kTotalBytes, kCells, 1};
    batch.prefix = {prefix_ids.data(), kCells};
    batch.output = out1.data();

    GgmlQ8SharedPrefixWorkspace ws{};
    GqaDecodeThreadPool pool(8);
    REQUIRE(ExecuteSharedPrefixGqaDecodeGgmlQ8_0(batch, ws, &pool, /*max_threads=*/1, true));
    batch.output = out2.data();
    REQUIRE(ExecuteSharedPrefixGqaDecodeGgmlQ8_0(batch, ws, &pool, /*max_threads=*/2, true));
    for (std::size_t i = 0; i < out1.size(); ++i) {
        CHECK(out1[i] == out2[i]);
    }
}

TEST_CASE("wave15b part3: lane07 Ranks 2, 6, 11, 19 seams") {
    // Rank 2: EvaluateFusedQ4CpuMoeEligibility covers all requested/effective/fallback states.
    {
        const auto dis = EvaluateFusedQ4CpuMoeEligibility(false, true, true, true);
        CHECK_FALSE(dis.requested);
        CHECK_FALSE(dis.effective);
        CHECK(dis.fallback_reason == "disabled");

        const auto gpu = EvaluateFusedQ4CpuMoeEligibility(true, false, true, true);
        CHECK(gpu.requested);
        CHECK_FALSE(gpu.effective);
        CHECK(gpu.fallback_reason == "gpu_offload_active");

        const auto no_isa = EvaluateFusedQ4CpuMoeEligibility(true, true, false, true);
        CHECK(no_isa.fallback_reason == "missing_avx2_fma_f16c");

        const auto bad_layout = EvaluateFusedQ4CpuMoeEligibility(true, true, true, false);
        CHECK(bad_layout.fallback_reason == "unsupported_model_layout");

        const auto ok = EvaluateFusedQ4CpuMoeEligibility(true, true, true, true);
        CHECK(ok.requested);
        CHECK(ok.effective);
        CHECK(ok.fallback_reason.empty());

        LlamaCppBackend be;
        const auto d = be.GetFusedQ4CpuMoeDiagnostics();
        CHECK_FALSE(d.requested);
        CHECK_FALSE(d.effective);
        CHECK(d.executed == 0u);
    }

    // Rank 6: AdaptiveBudgetDecision output from PlanLatencyAwareBatchStep + unloaded backend default.
    {
        StepCostEstimator est;
        BatchPlannerConfig cfg;
        cfg.default_foreground_itl_ms = 20.0;
        cfg.min_mixed_prefill_tokens = 32;
        BatchSlotPlanView decode_slot{};
        decode_slot.slot_index = 0;
        decode_slot.phase = BatchSlotPhase::kDecode;
        decode_slot.target_itl_ms = 20.0;
        BatchSlotPlanView prefill_slot{};
        prefill_slot.slot_index = 1;
        prefill_slot.phase = BatchSlotPhase::kPrefill;
        prefill_slot.prompt_len = 256;
        prefill_slot.prefill_offset = 0;
        std::size_t rr = 0;
        AdaptiveBudgetDecision dec{};
        const BatchSlotPlanView slots[2]{decode_slot, prefill_slot};
        const PlannedBatchStep step = PlanLatencyAwareBatchStep(slots, 512, 1024, 4, rr, 10000, est, cfg, &dec);
        CHECK_FALSE(step.items.empty());
        CHECK(dec.total_token_budget > 0);
        CHECK(dec.tightest_itl_ms.has_value());
        CHECK(*dec.tightest_itl_ms == doctest::Approx(20.0));

        LlamaCppBackend be;
        const auto diag = be.GetBatchPlannerDiagnostics();
        CHECK(diag.planned_steps == 0u);
        CHECK(diag.observed_steps == 0u);
        CHECK(diag.retry_steps == 0u);
        CHECK(diag.aborted_plans == 0u);
    }

    // Rank 11: touched_vocab aggregate populated in CplmScoreResult and zero on unloaded backend.
    {
        LlamaCppBackend be;
        const auto cd = be.GetCplmDiagnostics();
        CHECK(cd.scored_tokens == 0u);
        CHECK(cd.total_touched_vocab == 0u);
        CHECK(cd.max_touched_vocab == 0u);
        CHECK(cd.last_touched_vocab == 0u);
    }

    // Rank 19: lex_receipt_sha256() present vs absent on legacy sidecars and cleared on reload.
    {
        CplmConfig cfg = MakeCplmCfg(16, 32, 8);
        CplmWeights w = MakeCplmWeights(cfg, 19u, 0.1F);
        const std::string receipt = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        const auto with_rec = BuildCplmSidecarBytes(cfg, w, receipt);
        const auto legacy = BuildCplmSidecarBytes(cfg, w, "");

        CplmHead head;
        std::string err;
        REQUIRE_MESSAGE(CplmHead::LoadFromMemory(with_rec.data(), with_rec.size(), 32u, 8u, head, err), err);
        CHECK(head.lex_receipt_sha256() == receipt);

        // Reload with legacy sidecar clears prior receipt identifier.
        REQUIRE_MESSAGE(CplmHead::LoadFromMemory(legacy.data(), legacy.size(), 32u, 8u, head, err), err);
        CHECK(head.lex_receipt_sha256().empty());

        LlamaCppBackend be;
        CHECK(be.GetModelInfo().cplm_lex_receipt_sha256.empty());
    }
}

TEST_CASE("wave15b part2: Daybreak lane01 Rank 9 (multi-model stats snapshot isolation & last_touched_vocab)") {
    ModelBackendStatsSnapshot a{};
    a.model_id = 1u;
    a.queue_stats.pending_requests = 1u;
    a.cplm.scored_tokens = 2u;
    a.cplm.total_touched_vocab = 14u;
    a.cplm.max_touched_vocab = 9u;
    a.cplm.last_touched_vocab = 7u;

    ModelBackendStatsSnapshot b_idle{};
    b_idle.model_id = 2u;
    b_idle.queue_stats.pending_requests = 4u;
    b_idle.cplm.scored_tokens = 0u;
    b_idle.cplm.last_touched_vocab = 0u;

    // Idle second model must never clobber A's last_touched_vocab.
    {
        const ModelBackendStatsSnapshot both[2]{a, b_idle};
        const auto agg = AggregateModelBackendStats(both);
        CHECK(agg.queue_stats.pending_requests == 5u);
        CHECK(agg.cplm.scored_tokens == 2u);
        CHECK(agg.cplm.total_touched_vocab == 14u);
        CHECK(agg.cplm.last_touched_vocab == 7u);
    }

    // Active B contributes, then unregistering B drops B's stats while preserving A's.
    ModelBackendStatsSnapshot b_active = b_idle;
    b_active.queue_stats.pending_requests = 9u;
    b_active.cplm.scored_tokens = 1u;
    b_active.cplm.total_touched_vocab = 99u;
    b_active.cplm.max_touched_vocab = 99u;
    b_active.cplm.last_touched_vocab = 99u;
    std::vector<ModelBackendStatsSnapshot> active{a, b_active};
    {
        const auto agg = AggregateModelBackendStats(active);
        CHECK(agg.queue_stats.pending_requests == 10u);
        CHECK(agg.cplm.scored_tokens == 3u);
        CHECK(agg.cplm.total_touched_vocab == 113u);
        CHECK(agg.cplm.max_touched_vocab == 99u);
        CHECK(agg.cplm.last_touched_vocab == 99u);
    }
    active.erase(std::remove_if(active.begin(), active.end(),
                                [](const ModelBackendStatsSnapshot& s) { return s.model_id == 2u; }),
                 active.end());
    {
        const auto agg = AggregateModelBackendStats(active);
        CHECK(agg.queue_stats.pending_requests == 1u);
        CHECK(agg.cplm.scored_tokens == 2u);
        CHECK(agg.cplm.total_touched_vocab == 14u);
        CHECK(agg.cplm.max_touched_vocab == 9u);
        CHECK(agg.cplm.last_touched_vocab == 7u);
    }
    active.clear();
    {
        const auto agg = AggregateModelBackendStats(active);
        CHECK(agg.queue_stats.pending_requests == 0u);
        CHECK(agg.cplm.scored_tokens == 0u);
        CHECK(agg.cplm.last_touched_vocab == 0u);
    }
}
