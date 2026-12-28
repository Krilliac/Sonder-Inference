// Wave-15N CTest verification suite covering Groups A, B, and C:
//   - Group A: C-locale fail-closed parsing, MKN_U16 ComputeTree2LazyBucket decoding,
//              RefreshSoftLease false-return -> kMiss, lane03 residual other-bucket &
//              masked Gumbel merge, and opt-in wave15n_lazy_tree2.hpp calibration guard.
//   - Group B: lane08 SelectBackgroundNonVcacheGroupCpus + sonder_w2_repack_avx2 scalar parity,
//              Seam 1 (2x12 & flat-24 TREE2 budget mirror, greedy_dynamic_opt_in,
//              greedy_fixed_budget, Orrery 9f feature order, health JSON tree2_budget_*),
//              Seam 3 (>2^53-1 decimal-string u64 counters), Seam 5 (PQ2 routed MoE dispatch),
//              Seam 6 (speculative_distribution fields), Seam 10 (exact Wave-8 symbols).
//   - Group C: Wave-10 AST orphans (current_draft_cap, plan_in_flight, mean_batch_sequences).

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "cplm_sidecar.hpp"
#include "cplm_tree_driver.hpp"
#include "ocsr14_unpack.hpp"
#include "radix_cache.hpp"
#include "routed_cpu_moe.hpp"
#include "sonder/backends/llamacpp/llamacpp_backend.h"
#include "sonder/inference/backends/llamacpp.hpp"
#include "sonder/inference/engine.hpp"
#include "sonder/inference/json.hpp"
#include "sonder/inference/scheduler/scheduler.hpp"
#include "sonder/inference/scheduler/stats.hpp"
#include "sonder/inference/speculative_verifier.hpp"
#include "vcache_topology.hpp"

#if defined(SONDER_WAVE15K)
#include "sonder_w2_repack_avx2.h"
#include "wave15k_head.h"
#include "wave15n_lazy_tree2.hpp"
#endif

namespace {

using namespace sonder::backends::llamacpp;
namespace si = sonder::inference;
namespace sch = sonder::inference::scheduler;
namespace ts = sonder::backends::llamacpp::tree_spec;

std::string Base64Encode(const std::vector<std::uint8_t>& bytes) {
    static constexpr char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((bytes.size() + 2u) / 3u) * 4u);
    std::size_t i = 0u;
    while (i + 3u <= bytes.size()) {
        const std::uint32_t v = (static_cast<std::uint32_t>(bytes[i]) << 16u) |
                                (static_cast<std::uint32_t>(bytes[i + 1u]) << 8u) |
                                static_cast<std::uint32_t>(bytes[i + 2u]);
        out.push_back(kTab[(v >> 18u) & 0x3Fu]);
        out.push_back(kTab[(v >> 12u) & 0x3Fu]);
        out.push_back(kTab[(v >> 6u) & 0x3Fu]);
        out.push_back(kTab[v & 0x3Fu]);
        i += 3u;
    }
    if (i < bytes.size()) {
        const std::uint32_t v = (static_cast<std::uint32_t>(bytes[i]) << 16u) |
                                (i + 1u < bytes.size() ? static_cast<std::uint32_t>(bytes[i + 1u]) << 8u : 0u);
        out.push_back(kTab[(v >> 18u) & 0x3Fu]);
        out.push_back(kTab[(v >> 12u) & 0x3Fu]);
        out.push_back(i + 1u < bytes.size() ? kTab[(v >> 6u) & 0x3Fu] : '=');
        out.push_back('=');
    }
    return out;
}

std::string Sha256Hex(std::string_view s) {
    const auto digest = Ocsr14Sha256(reinterpret_cast<const std::uint8_t*>(s.data()), s.size());
    return Ocsr14BytesToHex(digest.data(), digest.size());
}

std::pair<std::string, std::string> PackF32Payload(const float* data, std::size_t n) {
    std::vector<std::uint8_t> raw(n * 4u);
    for (std::size_t i = 0u; i < n; ++i) {
        const std::uint32_t bits = std::bit_cast<std::uint32_t>(data[i]);
        raw[i * 4u + 0u] = static_cast<std::uint8_t>(bits & 0xFFu);
        raw[i * 4u + 1u] = static_cast<std::uint8_t>((bits >> 8u) & 0xFFu);
        raw[i * 4u + 2u] = static_cast<std::uint8_t>((bits >> 16u) & 0xFFu);
        raw[i * 4u + 3u] = static_cast<std::uint8_t>((bits >> 24u) & 0xFFu);
    }
    const auto d = Ocsr14Sha256(raw.data(), raw.size());
    return {Base64Encode(raw), Ocsr14BytesToHex(d.data(), d.size())};
}

std::string FormatFloatMirror2x12(const std::array<float, 24>& w) {
    auto fmt_row = [&](std::size_t off) {
        std::string s = "[";
        for (std::size_t i = 0u; i < 12u; ++i) {
            if (i > 0u) s.push_back(',');
            char buf[64]{};
            std::snprintf(buf, sizeof(buf), "%.9g", static_cast<double>(w[off + i]));
            s += buf;
        }
        s.push_back(']');
        return s;
    };
    return "[" + fmt_row(0u) + "," + fmt_row(12u) + "]";
}

std::string FormatFloatMirrorFlat24(const std::array<float, 24>& w) {
    std::string s = "[";
    for (std::size_t i = 0u; i < 24u; ++i) {
        if (i > 0u) s.push_back(',');
        char buf[64]{};
        std::snprintf(buf, sizeof(buf), "%.9g", static_cast<double>(w[i]));
        s += buf;
    }
    s.push_back(']');
    return s;
}

#if defined(SONDER_WAVE15K)
float ScalarF16ToF32(std::uint16_t h) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16u;
    const std::uint32_t exp = (h >> 10u) & 0x1Fu;
    const std::uint32_t mant = h & 0x3FFu;
    if (exp == 0u) {
        if (mant == 0u) return std::bit_cast<float>(sign);
        float v = std::ldexp(static_cast<float>(mant), -24);
        return sign ? -v : v;
    }
    if (exp == 31u) {
        return std::bit_cast<float>(sign | 0x7F800000u | (mant << 13u));
    }
    return std::bit_cast<float>(sign | ((exp + 112u) << 23u) | (mant << 13u));
}

void ScalarHad32(const float* in, float* out) noexcept {
    float buf[32];
    for (int i = 0; i < 32; ++i) buf[i] = in[i];
    const int strides[] = {8, 16, 1, 2, 4};
    for (int stride : strides) {
        for (int i = 0; i < 32; i += 2 * stride) {
            for (int j = 0; j < stride; ++j) {
                const float a = buf[i + j];
                const float b = buf[i + j + stride];
                buf[i + j] = a + b;
                buf[i + j + stride] = a - b;
            }
        }
    }
    constexpr float kNorm = 0.1767766952966369F;
    for (int i = 0; i < 32; ++i) out[i] = buf[i] * kNorm;
}

std::uint16_t ScalarEncodeGridScale(int c) noexcept {
    const float d = static_cast<float>(c) * 0.0625F;
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(d);
    const std::uint32_t exp = ((bits >> 23u) & 0xFFu) - 112u;
    const std::uint32_t mant = (bits >> 13u) & 0x3FFu;
    return static_cast<std::uint16_t>((exp << 10u) | mant);
}
#endif

}  // namespace

TEST_CASE("wave15n Group A: RefreshSoftLease false-return yields kMiss on ApplyKvPrefixHintJson") {
    LlamaCppBackend be;
    const std::string p_hex(64u, 'a');
    const std::string s_hex(64u, 'b');
    const std::string cal_sha(64u, 'c');
    const std::string pfx_sha(64u, 'd');
    KvPrefixHintIdentity auth{p_hex, s_hex, "m1", "t1", "c1"};
    const std::vector<Token> tokens{10, 20, 30, 40};
    const std::uint64_t bytes = 4096u;
    const std::uint64_t est_tokens = (bytes + 3u) / 4u;
    const std::string slot_hex = Sha256Hex("[\"" + s_hex + "\",\"" + pfx_sha + "\"]");
    std::uint64_t seed = 0u;
    for (std::size_t i = 0u; i < 8u; ++i) {
        const char c = slot_hex[i];
        seed = seed * 16u + static_cast<std::uint64_t>(c <= '9' ? c - '0' : c - 'a' + 10);
    }
    const std::uint64_t slot_hint = seed % 8u;
    const std::string hint_id = Sha256Hex(
        "[\"sonder.runtime.kv_prefix_hint/1\",\"" + p_hex + "\",\"" + s_hex + "\",\"" +
        pfx_sha + "\"," + std::to_string(bytes) + "," + std::to_string(est_tokens) +
        ",1,1,1,\"" + cal_sha + "\",1000," + std::to_string(slot_hint) + ",1]");
    const std::string hint_json =
        "{\"calibration_sha256\":\"" + cal_sha +
        "\",\"estimated_shared_tokens\":" + std::to_string(est_tokens) +
        ",\"generation\":1,\"hint_id\":\"" + hint_id +
        "\",\"mode\":\"pin_existing_only\",\"policy_epoch\":1"
        ",\"prefix_sha256\":\"" + pfx_sha +
        "\",\"principal_sha256\":\"" + p_hex +
        "\",\"revision\":1,\"schema\":\"sonder.runtime.kv_prefix_hint/1\""
        ",\"scope_sha256\":\"" + s_hex +
        "\",\"selection_epoch\":1,\"shared_byte_len\":" + std::to_string(bytes) +
        ",\"slot_hint\":" + std::to_string(slot_hint) + ",\"ttl_ms\":1000}";
#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
    REQUIRE(be.AuthorizeKvPrefixHintScope(auth, cal_sha, pfx_sha, bytes, 1u, 1u, 1u, 1u, tokens));
    // Prefix is NOT in radix_cache -> RefreshSoftLease returns false -> must report kMiss!
    CHECK(be.ApplyKvPrefixHintJson(auth, hint_json) == KvPrefixHintOutcome::kMiss);
#else
    CHECK_FALSE(be.AuthorizeKvPrefixHintScope(auth, cal_sha, pfx_sha, bytes, 1u, 1u, 1u, 1u, tokens));
    CHECK(be.ApplyKvPrefixHintJson(auth, hint_json) == KvPrefixHintOutcome::kDenied);
#endif
}

TEST_CASE("wave15n Group A: lane03 residual other-bucket, masked Gumbel merge & Lazy TREE2 guard") {
#if defined(SONDER_WAVE15K)
    if (!HasRoutedMoeAvx2Support()) return;
    constexpr int kVocab = 32;
    constexpr int kBlocks = 1;
    std::array<W15KWeight, kVocab * kBlocks> w{};
    for (int v = 0; v < kVocab; ++v) {
        w[v].d = 0x3C00;  // 1.0 in FP16
        const std::int8_t code = static_cast<std::int8_t>(v % 3);
        std::fill_n(w[v].q, 32, code);
    }
    W15KAct act{};
    act.d = 0.0625F;
    std::fill_n(act.code, 32, std::int8_t{1});

    W15KPlan plan{};
    plan.vocab = kVocab;
    plan.blocks = kBlocks;
    plan.batch = 1;
    plan.k = 4;
    plan.temperature = 0.8F;
    plan.lse = 1;
    plan.row[0].seed = 0x12345678ULL;
    plan.row[0].count = 2;
    plan.row[0].id[0] = 3;
    plan.row[0].id[1] = 19;

    REQUIRE(w15k_validate(&plan, w.data(), w.size(), &act, 1u) == 1);
    W15KPart whole_part{};
    W15KResult whole_res{};
    REQUIRE(w15k_run(&plan, w.data(), &act, 0, kVocab / 8, &whole_part) == 1);
    REQUIRE(w15k_merge(&plan, &whole_part, 1, &whole_res) == 1);

    W15KPart split_parts[2]{};
    W15KResult split_res{};
    REQUIRE(w15k_run(&plan, w.data(), &act, 0, 2, &split_parts[0]) == 1);
    REQUIRE(w15k_run(&plan, w.data(), &act, 2, 4, &split_parts[1]) == 1);
    REQUIRE(w15k_merge(&plan, split_parts, 2, &split_res) == 1);

    CHECK(split_res.sample.id == whole_res.sample.id);
    CHECK(split_res.outside.id == whole_res.outside.id);
    CHECK(split_res.outside.id >= 0);
    CHECK(split_res.outside.id != 3);
    CHECK(split_res.outside.id != 19);
    CHECK(split_res.outside_mass == doctest::Approx(whole_res.outside_mass).epsilon(1e-12));
    CHECK(split_res.outside_mass > 0.0);
    CHECK(split_res.outside_mass < split_res.mass);

    // Check greedy bitwise parity across 1-part, 2-part, and 4-part merges.
    plan.temperature = 0.0F;
    W15KPart gp1{}, gp2[2]{}, gp4[4]{};
    W15KResult gr1{}, gr2{}, gr4{};
    REQUIRE(w15k_run(&plan, w.data(), &act, 0, kVocab / 8, &gp1) == 1);
    REQUIRE(w15k_merge(&plan, &gp1, 1, &gr1) == 1);
    REQUIRE(w15k_run(&plan, w.data(), &act, 0, 2, &gp2[0]) == 1);
    REQUIRE(w15k_run(&plan, w.data(), &act, 2, 4, &gp2[1]) == 1);
    REQUIRE(w15k_merge(&plan, gp2, 2, &gr2) == 1);
    for (int p = 0; p < 4; ++p) {
        REQUIRE(w15k_run(&plan, w.data(), &act, p, p + 1, &gp4[p]) == 1);
    }
    REQUIRE(w15k_merge(&plan, gp4, 4, &gr4) == 1);
    CHECK(gr1.greedy.id == gr1.sample.id);
    CHECK(std::bit_cast<std::uint32_t>(gr1.greedy.z) == std::bit_cast<std::uint32_t>(gr1.sample.z));
    CHECK(gr2.greedy.id == gr1.greedy.id);
    CHECK(std::bit_cast<std::uint32_t>(gr2.greedy.z) == std::bit_cast<std::uint32_t>(gr1.greedy.z));
    CHECK(gr4.greedy.id == gr1.greedy.id);
    CHECK(std::bit_cast<std::uint32_t>(gr4.greedy.z) == std::bit_cast<std::uint32_t>(gr1.greedy.z));

    // Tiny-temperature (1e-8F) translation invariance across logit shifts -64, 0, +32, +128.
    {
        W15KAct shift_act{};
        shift_act.d = 1.0F;
        std::fill_n(shift_act.code, 32, std::int8_t{1});
        W15KPlan splan = plan;
        splan.temperature = 1e-8F;
        splan.row[0].seed = 0xCAFEBABEULL;
        auto run_shift = [&](std::int8_t qval) {
            std::array<W15KWeight, kVocab * kBlocks> sw{};
            for (int v = 0; v < kVocab; ++v) {
                sw[v].d = 0x3C00;
                std::fill_n(sw[v].q, 32, qval);
            }
            W15KPart sp[4]{};
            W15KResult sr{};
            for (int p = 0; p < 4; ++p) {
                REQUIRE(w15k_run(&splan, sw.data(), &shift_act, p, p + 1, &sp[p]) == 1);
            }
            REQUIRE(w15k_merge(&splan, sp, 4, &sr) == 1);
            return sr;
        };
        const auto s_neg64 = run_shift(-2);
        const auto s_zero  = run_shift(0);
        const auto s_pos32 = run_shift(1);
        const auto s_pos128 = run_shift(4);
        CHECK(s_neg64.greedy.z == -64.0F);
        CHECK(s_zero.greedy.z == 0.0F);
        CHECK(s_pos32.greedy.z == 32.0F);
        CHECK(s_pos128.greedy.z == 128.0F);
        CHECK(s_neg64.sample.id == s_zero.sample.id);
        CHECK(s_pos32.sample.id == s_zero.sample.id);
        CHECK(s_pos128.sample.id == s_zero.sample.id);
        CHECK(s_neg64.outside.id == s_zero.outside.id);
        CHECK(s_pos32.outside.id == s_zero.outside.id);
        CHECK(s_pos128.outside.id == s_zero.outside.id);

        // Non-uniform logits shifted by -64, 0, +32, +128 (distinct per-token slope) at T=1e-8F.
        auto run_nonuniform_shift = [&](int shift_q) {
            std::array<W15KWeight, kVocab * kBlocks> sw{};
            for (int v = 0; v < kVocab; ++v) {
                sw[v].d = 0x3C00;
                // Distinct small per-vocab variation (0 or 1 in first block lane, base shift elsewhere).
                std::fill_n(sw[v].q, 32, static_cast<std::int8_t>(shift_q));
                sw[v].q[0] = static_cast<std::int8_t>(shift_q + (v % 3));
            }
            W15KPart sp[4]{};
            W15KResult sr{};
            for (int p = 0; p < 4; ++p) {
                REQUIRE(w15k_run(&splan, sw.data(), &shift_act, p, p + 1, &sp[p]) == 1);
            }
            REQUIRE(w15k_merge(&splan, sp, 4, &sr) == 1);
            return sr;
        };
        const auto nu_neg64 = run_nonuniform_shift(-2);
        const auto nu_zero  = run_nonuniform_shift(0);
        const auto nu_pos32 = run_nonuniform_shift(1);
        const auto nu_pos128 = run_nonuniform_shift(4);
        CHECK(nu_neg64.sample.id == nu_zero.sample.id);
        CHECK(nu_pos32.sample.id == nu_zero.sample.id);
        CHECK(nu_pos128.sample.id == nu_zero.sample.id);
        CHECK(nu_neg64.outside.id == nu_zero.outside.id);
        CHECK(nu_pos32.outside.id == nu_zero.outside.id);
        CHECK(nu_pos128.outside.id == nu_zero.outside.id);
        CHECK(nu_zero.greedy.z == 2.0F);
        CHECK(nu_pos128.greedy.z == 130.0F);
    }

    // Check Lazy TREE2 calibration-stability guard rejects negative cuts & non-monotonic costs.
    wave15n::Policy pol{};
    pol.gate.root_cut = 0.2;
    pol.gate.child_cut = 0.5;
    pol.gate.table[5] = {0.8F, 0.7F};
    pol.cost = {100.0, 130.0, 170.0, 210.0};
    pol.preview_cost = 10.0;
    CHECK(pol.calibrated_stable());
    CHECK(pol.gate.choose(5) == wave15n::Action::preview);
    CHECK(pol.preview(0.7, 0.2, 0.6) >= 2);

    // Negative cut rejected!
    pol.gate.root_cut = -0.05;
    CHECK_FALSE(pol.calibrated_stable());
    CHECK(pol.gate.choose(5) == wave15n::Action::ordinary);
    CHECK(pol.preview(0.7, 0.2, 0.6) == 1);

    // Non-monotonic prices rejected!
    pol.gate.root_cut = 0.2;
    pol.cost = {100.0, 150.0, 120.0, 210.0};
    CHECK_FALSE(pol.calibrated_stable());
    CHECK(pol.preview(0.7, 0.2, 0.6) == 1);

    // End-to-end configure + draw + resolve on a valid preview result.
    wave15n::Draft d{3, 19, 7, 0.7, 0.3};
    W15KPlan lplan{};
    lplan.vocab = kVocab;
    lplan.blocks = kBlocks;
    lplan.batch = 2;
    lplan.temperature = 0.8F;
    REQUIRE(wave15n::configure(lplan, d));
    CHECK(lplan.lse == 1);
    CHECK(lplan.row[0].count == 1);
    CHECK(lplan.row[0].id[0] == 3);
    const std::array<double, 5> u_vals{0.99, 0.99, 0.99, 0.99, 0.99};
    const auto dr = wave15n::draw(split_res, plan.row[0], 0.8F, 0.7, 0.3, u_vals);
    CHECK(dr.token >= 0);
    CHECK(dr.token < kVocab);
#endif
}

TEST_CASE("wave15n Group B: SelectBackgroundNonVcacheGroupCpus & sonder_w2_repack_avx2 parity") {
    VcacheTopologySummary asym{};
    asym.asymmetric_vcache = true;
    asym.vcache_domain_index = 0u;
    asym.max_l3_bytes = 96ull * 1024ull * 1024ull;
    asym.min_l3_bytes = 32ull * 1024ull * 1024ull;
    L3DomainInfo ccd0{};
    ccd0.group = 0;
    ccd0.mask = 0x0FFFu;
    ccd0.cache_bytes = 96ull * 1024ull * 1024ull;
    ccd0.physical_core_group_cpus = {{0, 0}, {0, 2}, {0, 4}, {0, 6}};
    L3DomainInfo ccd1{};
    ccd1.group = 0;
    ccd1.mask = 0xFFF000u;
    ccd1.cache_bytes = 32ull * 1024ull * 1024ull;
    ccd1.physical_core_group_cpus = {{0, 12}, {0, 14}, {0, 16}, {0, 18}};
    asym.l3_domains = {ccd0, ccd1};
    asym.vcache_physical_core_group_cpus = ccd0.physical_core_group_cpus;

    VcachePinConfig cfg{};
    // Disabled by default -> empty.
    CHECK(SelectBackgroundNonVcacheGroupCpus(asym, cfg, 2u).empty());

    cfg.enable_vcache_pinning = true;
    const auto bg = SelectBackgroundNonVcacheGroupCpus(asym, cfg, 3u);
    REQUIRE(bg.size() == 3u);
    CHECK(bg[0].logical_cpu == 12u);
    CHECK(bg[1].logical_cpu == 14u);
    CHECK(bg[2].logical_cpu == 16u);

    // Symmetric / single-CCD host -> empty.
    VcacheTopologySummary sym = asym;
    sym.asymmetric_vcache = false;
    sym.min_l3_bytes = sym.max_l3_bytes;
    CHECK(SelectBackgroundNonVcacheGroupCpus(sym, cfg, 2u).empty());

    VcacheTopologySummary single = asym;
    single.l3_domains = {ccd0};
    CHECK(SelectBackgroundNonVcacheGroupCpus(single, cfg, 2u).empty());

    // Overlapping masks rejected.
    VcacheTopologySummary overlap = asym;
    overlap.l3_domains[1].mask |= ccd0.mask;
    CHECK(SelectBackgroundNonVcacheGroupCpus(overlap, cfg, 2u).empty());

#if defined(SONDER_WAVE15K)
    if (!HasRoutedMoeAvx2Support()) return;
    // w2_had32 parity vs scalar.
    std::array<float, 32> in32{}, out_avx{}, out_sca{};
    for (int i = 0; i < 32; ++i) in32[i] = static_cast<float>((i % 9) - 4) * 0.75F;
    w2_had32(in32.data(), out_avx.data());
    ScalarHad32(in32.data(), out_sca.data());
    for (int i = 0; i < 32; ++i) {
        CHECK(out_avx[i] == doctest::Approx(out_sca[i]).epsilon(1e-6));
    }
    // w2_repack_pq2 parity vs scalar oracle.
    std::array<float, 128> pq_in{};
    for (int i = 0; i < 128; ++i) pq_in[i] = static_cast<float>((i * 13) % 17 - 8) * 0.25F;
    std::array<std::uint8_t, W2_PQ2_BYTES> pq_out{};
    w2_repack_pq2(pq_in.data(), pq_out.data(), 1u);
    std::array<float, 128> pq_tr{};
    for (int g = 0; g < 4; ++g) ScalarHad32(pq_in.data() + g * 32, pq_tr.data() + g * 32);
    int best_c = 1;
    double best_err = std::numeric_limits<double>::infinity();
    for (int c = 1; c <= 32; ++c) {
        const double d = static_cast<double>(c) * 0.0625;
        double err = 0.0;
        for (int i = 0; i < 128; ++i) {
            const double q = std::clamp(std::nearbyint(static_cast<double>(pq_tr[i]) / d), -1.0, 2.0);
            const double diff = static_cast<double>(pq_tr[i]) - q * d;
            err += diff * diff;
        }
        if (err < best_err) { best_err = err; best_c = c; }
    }
    const std::uint16_t pq_bits = static_cast<std::uint16_t>(pq_out[0]) | (static_cast<std::uint16_t>(pq_out[1]) << 8u);
    CHECK(pq_bits == ScalarEncodeGridScale(best_c));
    CHECK(ScalarF16ToF32(pq_bits) == doctest::Approx(best_c * 0.0625));
    // Verify EVERY packed PQ2_0 code byte (out[2..33]) against scalar oracle.
    {
        const double d = static_cast<double>(best_c) * 0.0625;
        for (int i = 0; i < 128; i += 4) {
            int q[4];
            for (int k = 0; k < 4; ++k) {
                q[k] = static_cast<int>(std::clamp(std::nearbyint(static_cast<double>(pq_tr[i + k]) / d), -1.0, 2.0)) + 1;
            }
            const std::uint8_t expect = static_cast<std::uint8_t>(q[0] | (q[1] << 2) | (q[2] << 4) | (q[3] << 6));
            CHECK(pq_out[2 + i / 4] == expect);
        }
    }

    // w2_repack_q4 parity vs scalar oracle.
    std::array<std::uint8_t, W2_Q4_BYTES> q4_out{};
    w2_repack_q4(in32.data(), q4_out.data(), 1u);
    int q4_best_c = 1;
    double q4_best_err = std::numeric_limits<double>::infinity();
    for (int c = 1; c <= 32; ++c) {
        const double d = static_cast<double>(c) * 0.0625;
        double err = 0.0;
        for (int i = 0; i < 32; ++i) {
            const double q = std::clamp(std::nearbyint(static_cast<double>(out_sca[i]) / d), -8.0, 7.0);
            const double diff = static_cast<double>(out_sca[i]) - q * d;
            err += diff * diff;
        }
        if (err < q4_best_err) { q4_best_err = err; q4_best_c = c; }
    }
    const std::uint16_t q4_bits = static_cast<std::uint16_t>(q4_out[0]) | (static_cast<std::uint16_t>(q4_out[1]) << 8u);
    CHECK(q4_bits == ScalarEncodeGridScale(q4_best_c));
    // Verify EVERY packed Q4_0 code byte (out[2..17]) against scalar oracle.
    {
        const double d = static_cast<double>(q4_best_c) * 0.0625;
        for (int j = 0; j < 16; ++j) {
            const int lo = static_cast<int>(std::clamp(std::nearbyint(static_cast<double>(out_sca[j]) / d), -8.0, 7.0)) + 8;
            const int hi = static_cast<int>(std::clamp(std::nearbyint(static_cast<double>(out_sca[j + 16]) / d), -8.0, 7.0)) + 8;
            CHECK(q4_out[2 + j] == static_cast<std::uint8_t>(lo | (hi << 4)));
        }
    }
#endif
}

TEST_CASE("wave15n Group B: Seam 1 2x12 budget mirror, greedy_dynamic_opt_in, fixed budget & Orrery 9f order") {
    std::array<float, 24> bw{};
    bw[0] = -8.0F;   // greedy low primary conf
    bw[9] = 5.0F;    // greedy high sibling conf -> dynamic picks B=3
    bw[12] = -2.0F;
    bw[15] = 8.0F;   // pointer_top_if_primary (index 3)
    bw[16] = -8.0F;  // lex_top_if_primary (index 4)
    const auto [b64, psha] = PackF32Payload(bw.data(), bw.size());

    // Orrery 2x12 nested weights_f32 + greedy_dynamic_opt_in + greedy_fixed_budget (canonical sorted keys).
    const std::string nested_obj =
        "{\"greedy_dynamic_opt_in\":true,\"greedy_fixed_budget\":3,"
        "\"param_bytes\":96,\"payload_b64\":\"" + b64 + "\",\"payload_sha256\":\"" + psha + "\","
        "\"price_profile\":[1.0,1.31,1.627,1.962],"
        "\"schema_version\":\"cplm_tree2_budget_controller_v1\","
        "\"weights_f32\":" + FormatFloatMirror2x12(bw) + "}";
    const std::string nested_sha = Sha256Hex(nested_obj);
    Tree2BudgetController bc{};
    std::string err;
    REQUIRE_MESSAGE(ParseTree2BudgetControllerFromReceiptJson(
        "{\"schema_version\":\"orrery_cplm_lex_activation_v1\","
        "\"tree2_budget_sha256\":\"" + nested_sha + "\","
        "\"cplm_tree2_budget_controller\":" + nested_obj + "}", bc, err), err);
    CHECK(bc.enabled);
    CHECK(bc.dynamic_greedy);
    CHECK(bc.greedy_fixed_budget == 3);

    // Flat-24 compatibility still works, and error diagnostics name cplm_tree2_budget_controller.
    const std::string flat_obj =
        "{\"schema_version\":\"cplm_tree2_budget_controller_v1\",\"param_bytes\":96,"
        "\"payload_b64\":\"" + b64 + "\",\"payload_sha256\":\"" + psha + "\","
        "\"weights_f32\":" + FormatFloatMirrorFlat24(bw) + ","
        "\"price_profile\":[1.0,1.31,1.627,1.962],"
        "\"greedy_fixed_budget\":4}";
    Tree2BudgetController bc_flat{};
    REQUIRE_MESSAGE(ParseTree2BudgetControllerFromReceiptJson(
        "{\"cplm_tree2_budget_controller\":" + flat_obj + "}", bc_flat, err), err);
    CHECK(bc_flat.enabled);
    CHECK(bc_flat.greedy_fixed_budget == 4);

    // Fixed greedy budget honored when dynamic_greedy is false.
    Tree2BudgetFeatures f{};
    f.has_primary = true;
    f.has_sibling = true;
    f.has_child = true;
    CHECK(SelectTree2SpeculativeBudget(bc_flat, f, 0.0F, 32, 32, 4, 1) == 4);

    // Conflicting greedy_dynamic_opt_in vs dynamic_greedy fails closed!
    Tree2BudgetController bad{};
    const std::string conflict_obj =
        "{\"schema_version\":\"cplm_tree2_budget_controller_v1\",\"param_bytes\":96,"
        "\"payload_b64\":\"" + b64 + "\",\"payload_sha256\":\"" + psha + "\","
        "\"price_profile\":[1.0,1.31,1.627,1.962],"
        "\"greedy_dynamic_opt_in\":true,\"dynamic_greedy\":false}";
    CHECK_FALSE(ParseTree2BudgetControllerFromReceiptJson(
        "{\"cplm_tree2_budget_controller\":" + conflict_obj + "}", bad, err));

    // Wrong length error names cplm_tree2_budget_controller (NOT contextual_richgate_6f).
    const std::string bad_len_obj =
        "{\"schema_version\":\"cplm_tree2_budget_controller_v1\",\"param_bytes\":96,"
        "\"payload_b64\":\"" + b64 + "\",\"payload_sha256\":\"" + psha + "\","
        "\"weights_f32\":[1,2,3],"
        "\"price_profile\":[1.0,1.31,1.627,1.962]}";
    CHECK_FALSE(ParseTree2BudgetControllerFromReceiptJson(
        "{\"cplm_tree2_budget_controller\":" + bad_len_obj + "}", bad, err));
    CHECK(err.find("cplm_tree2_budget_controller") != std::string::npos);
    CHECK(err.find("contextual_richgate_6f") == std::string::npos);

    // Huge integer token for greedy_fixed_budget must fail closed without float->int64 UB.
    const std::string huge_gf_obj =
        "{\"schema_version\":\"cplm_tree2_budget_controller_v1\",\"param_bytes\":96,"
        "\"payload_b64\":\"" + b64 + "\",\"payload_sha256\":\"" + psha + "\","
        "\"price_profile\":[1.0,1.31,1.627,1.962],"
        "\"greedy_fixed_budget\":100000000000000000000}";
    CHECK_FALSE(ParseTree2BudgetControllerFromReceiptJson(
        "{\"cplm_tree2_budget_controller\":" + huge_gf_obj + "}", bad, err));

    // Scientific-notation strict numeric parsing check (and reject non-finite overflow).
    {
        double loc_out = 0.0;
        std::string loc_err;
        CHECK_FALSE(sonder::backends::llamacpp::detail::ParseScientificDoubleWithLocale(
            "1.25e-2", 7u, false, true, nullptr, loc_out, loc_err));
        CHECK(loc_err.find("C numeric locale unavailable") != std::string::npos);
    }
    const std::string sci_obj =
        "{\"schema_version\":\"cplm_tree2_budget_controller_v1\",\"param_bytes\":96,"
        "\"payload_b64\":\"" + b64 + "\",\"payload_sha256\":\"" + psha + "\","
        "\"price_profile\":[1e0,1.31e0,1.627e0,1.962e0]}";
    Tree2BudgetController sci_bc{};
    REQUIRE_MESSAGE(ParseTree2BudgetControllerFromReceiptJson(
        "{\"cplm_tree2_budget_controller\":" + sci_obj + "}", sci_bc, err), err);
    CHECK(sci_bc.prices.b2 == doctest::Approx(1.31));
    const std::string ovf_obj =
        "{\"schema_version\":\"cplm_tree2_budget_controller_v1\",\"param_bytes\":96,"
        "\"payload_b64\":\"" + b64 + "\",\"payload_sha256\":\"" + psha + "\","
        "\"price_profile\":[1e0,1e999,1.627e0,1.962e0]}";
    CHECK_FALSE(ParseTree2BudgetControllerFromReceiptJson(
        "{\"cplm_tree2_budget_controller\":" + ovf_obj + "}", bad, err));

    // Split pointer/lexical score slots: pointer primary boosts B>=2, lexical primary drives B=1 via bw[16]=-8.
    f.has_split_primary_scores = true;
    f.pointer_top_if_primary = 1.0;
    f.lex_top_if_primary = 0.0;
    f.secondary_conf = 0.0;
    CHECK(SelectTree2SpeculativeBudget(bc, f, 0.8F, 32, 32, 4, 1) >= 2);
    f.pointer_top_if_primary = 0.0;
    f.lex_top_if_primary = 1.0;
    CHECK(SelectTree2SpeculativeBudget(bc, f, 0.8F, 32, 32, 4, 1) == 1);

    // Child router branch switch: independent child_pointer_match_prob / child_lexical_match_prob
    // and child score masking drive B=4 vs B=3 cleanly!
    Tree2BudgetFeatures fc{};
    fc.has_primary = true;
    fc.has_sibling = true;
    fc.has_child = true;
    fc.has_split_primary_scores = true;
    fc.pointer_top_if_primary = 1.0;
    fc.has_child_features = true;
    fc.child_pointer_top_if_primary = 0.0;
    fc.child_lex_top_if_primary = 1.0;  // lexical branch on child with bw[16] = -8 -> c ≈ 0 -> skips B=4
    CHECK(SelectTree2SpeculativeBudget(bc, fc, 0.8F, 32, 32, 4, 1) < 4);
    fc.child_pointer_top_if_primary = 1.0;
    fc.child_lex_top_if_primary = 0.0;  // pointer branch on child with bw[15] = +8 -> c ≈ 1 -> picks B=4
    fc.secondary_conf = 0.0;
    CHECK(SelectTree2SpeculativeBudget(bc, fc, 0.8F, 32, 32, 4, 1) == 4);
}

TEST_CASE("wave15n Group A: MKN_U16 ComputeTree2LazyBucket decodes weights and matches Orrery 1..10 deciles") {
    constexpr std::size_t kD = 8u, kDc = 4u, kV = 64u, kSep = 15u;
    CplmConfig cfg{};
    cfg.dim = kDc;
    cfg.hidden_size = kD;
    cfg.vocab_size = kV;
    cfg.use_induction = true;
    cfg.use_uncertainty_gate = true;
    cfg.use_novel_lexical_mem = true;
    cfg.use_mkn_backoff = true;
    cfg.lex_score_encoding = "mkn_u16_v1";
    cfg.lexical_top_k = 2u;
    cfg.bos_token_id = static_cast<std::int32_t>(kSep);

    CplmWeights w{};
    w.q_sym_proj.assign(kDc * kD, 0.01F);
    w.k_sym_proj.assign(kDc * kD, 0.01F);
    w.q_sym_norm.assign(kDc, 1.0F);
    w.k_sym_norm.assign(kDc, 1.0F);
    w.w_copy_sym.assign(kD, 0.01F);
    w.k_sym_sink.assign(kDc, 0.01F);
    w.q_ind_proj.assign(kDc * kD, 0.01F);
    w.k_ind_proj.assign(kDc * kD, 0.01F);
    w.q_ind_norm.assign(kDc, 1.0F);
    w.k_ind_norm.assign(kDc, 1.0F);
    w.w_copy_ind.assign(kD, 0.01F);
    w.k_ind_sink.assign(kDc, 0.01F);
    w.sfx_weights[0] = 0.0F;
    w.sfx_weights[1] = 0.0F;
    w.sfx_weights[2] = 0.0F;
    w.router_gate_fc1_w.assign(16u * 10u, 0.0F);
    w.router_gate_fc1_b.assign(16u, 0.0F);
    w.router_gate_fc2_w.assign(2u * 16u, 0.0F);
    w.router_gate_prior.assign(20u, 0.0F);
    w.novel_lex_gate_w.assign(kCplmMknCardLexGateFeatures, 0.0F);
    w.novel_lex_gate_b = 0.0F;

    // Unigram row for token 7 with MKN_U16 codes [30730, 27658] (gap = 3072 -> decoded ratio = 2/(2+1) = 0.6667).
    // Raw u16 ratio = 30730/58388 = 0.5263 -> Orrery code 6 (old buggy SI gave 5).
    // Decoded MKN_U16 ratio = 0.6667 -> Orrery code 1 + min(9, floor(10 * 0.6667)) = 7!
    w.lex_uni_csr.rows = 1u;
    w.lex_uni_csr.nnz = 2u;
    w.lex_uni_csr.is_bigram = false;
    w.lex_uni_csr.compact_u16_vocab = true;
    w.lex_uni_csr.cnts_is_u16 = true;
    w.lex_uni_csr.is_mkn_u16 = true;
    w.lex_uni_csr.keys_uni_u16 = {7u};
    w.lex_uni_csr.indptr = {0u, 2u};
    w.lex_uni_csr.ids_u16 = {10u, 11u};
    w.lex_uni_csr.cnts_u16 = {30730u, 27658u};

    CplmHead head;
    std::string err;
    REQUIRE_MESSAGE(CplmHead::BuildFromWeights(cfg, std::move(w), head, err), err);
    CHECK(head.ComputeTree2LazyBucket(-1, 7, false) == 7u);
    CHECK(head.ComputeTree2LazyBucket(-1, 7, true) == 7u);
}

TEST_CASE("wave15n Group B: Seam 5 dispatch & Seam 10 exact Wave-8 symbols + Group C Wave-10 orphans") {
    LlamaCppBackend be;
    // Null-vocab guard: unloaded backend operations must fail safely without dereferencing null vocab.
    std::string piece;
    CHECK_FALSE(be.TokenToPiece(0, piece).ok());
    CHECK_FALSE(be.Detokenize(std::array<Token, 1>{0}, piece).ok());
    CHECK(be.GetModelInfo().n_vocab == 0);

    // Seam 5: disabled/unbound by default -> TryDispatchPq2RoutedMoe cleanly returns false without re-binding.
    const int ids[4][3]{};
    const float weights[4][3]{};
    float y[128]{};
    CHECK_FALSE(be.TryDispatchPq2RoutedMoe(1, 1, ids, weights, nullptr, 0u, nullptr, 0u, y, 128u));
    CHECK(be.GetModelInfo().pq2_routed_moe_resident_bytes == 0u);

    // Seam 5: bind a real synthetic PQ2 bank on a LlamaCppBackend with
    // enable_pq2_routed_cpu_moe=true and dispatch through cpu_moe::Evaluate ->
    // TryDispatchPq2RoutedMoe -> ExecutePq2RoutedMoe: layer_id=0 dispatches PQ2
    // (executed == 1, resident_bytes == pq2_bank.size()) and mismatched layer_id=1
    // falls back cleanly to Q4_0 (executed stays 1).
#if defined(SONDER_WAVE15L)
    if (HasRoutedMoeAvx2Support()) {
        constexpr int kW = predispatch::width;
        constexpr int kF = 128;
        constexpr int kRouted = 3;
        constexpr int kTotal = kRouted + 1;  // shared + 3 routed
        const std::size_t col_blocks = static_cast<std::size_t>(kW) / 128u;
        const std::size_t matrix_bytes = col_blocks * static_cast<std::size_t>(kF) * 34u;
        std::vector<std::uint8_t> pq2_bank(static_cast<std::size_t>(kTotal) * 3u * matrix_bytes, 0xAAu);
        // Set each 34-byte PQ2 block's fp16 scale to 0x2000 (1/128) so outputs are finite and non-zero.
        for (std::size_t off = 0u; off < pq2_bank.size(); off += 34u) {
            pq2_bank[off] = 0x00u;
            pq2_bank[off + 1u] = 0x20u;
        }
        LlamaCppBackend pq2_be;
        pq2_be.SetPq2RoutedCpuMoeEnabledForTest(true, 0);
        REQUIRE(pq2_be.BindPq2RoutedBank(pq2_bank.data(), pq2_bank.size(),
                                         kTotal, kW, kF, /*down_had32=*/false, /*layer_id=*/0));
        CHECK(pq2_be.GetPq2RoutedCpuMoeDiagnostics().resident_bytes == pq2_bank.size());
        // GetModelInfo() returns default ModelInfo{} while !IsLoaded(); observed_footprint() reads GetPq2RoutedCpuMoeDiagnostics().
        CHECK(pq2_be.GetModelInfo().pq2_routed_moe_resident_bytes == 0u);
        CHECK(pq2_be.GetPq2RoutedCpuMoeDiagnostics().executed == 0u);

        RoutedMoeLayerPacked packed{};
        packed.dim = kW;
        packed.ffn_dim = kF;
        packed.num_experts = kTotal;
        packed.down_had32 = false;
        packed.experts.resize(kTotal);
        for (int e = 0; e < kTotal; ++e) {
            packed.experts[e].gate_up.resize(static_cast<std::size_t>(kF / 32) * 4u * static_cast<std::size_t>(kW / 32));
            packed.experts[e].down.resize(static_cast<std::size_t>(kW / 8) * static_cast<std::size_t>(kF / 32));
        }
        std::vector<float> router_rows(static_cast<std::size_t>(kRouted) * static_cast<std::size_t>(kW), 0.01F);
        std::vector<float> gamma(static_cast<std::size_t>(kW), 1.0F);
        cpu_moe::Layer pq_layer{};
        REQUIRE(cpu_moe::Prepare(pq_layer, packed, router_rows, gamma, 1e-5F, 1.0F));
        pq_layer.layer_id = 0;
        pq_layer.pq2_routed_ctx = &pq2_be;
        pq_layer.pq2_routed_dispatch = [](void* ctx, int layer_id, int expected_experts, int expected_ffn,
                                          int batch, int slots,
                                          const int (&r_ids)[4][3], const float (&r_w)[4][3],
                                          const RoutedMoeQ8* x, std::size_t nx,
                                          RoutedMoeQ8* h, std::size_t nh,
                                          float* out_y, std::size_t ny) noexcept -> bool {
            auto* backend = static_cast<LlamaCppBackend*>(ctx);
            return backend != nullptr &&
                   backend->TryDispatchPq2RoutedMoe(batch, slots, r_ids, r_w,
                                                    x, nx, h, nh, out_y, ny,
                                                    layer_id, expected_experts, expected_ffn);
        };
        std::vector<float> x_in(static_cast<std::size_t>(kW), 0.1F);
        std::vector<float> y_out(static_cast<std::size_t>(kW), 0.0F);
        cpu_moe::Scratch scratch{};
        RoutedMoeTeam team(1);
        REQUIRE(cpu_moe::Evaluate(pq_layer, 1, x_in.data(), y_out.data(), scratch, team));
        CHECK(pq2_be.GetPq2RoutedCpuMoeDiagnostics().executed == 1u);
        CHECK(pq2_be.GetPq2RoutedCpuMoeDiagnostics().resident_bytes == pq2_bank.size());
        CHECK(std::isfinite(y_out[0]));
        CHECK(y_out[0] != 0.0F);

        // Mismatched layer_id=1 must decline PQ2 dispatch and fall back cleanly to Q4_0.
        pq_layer.layer_id = 1;
        std::fill(y_out.begin(), y_out.end(), -1.0F);
        REQUIRE(cpu_moe::Evaluate(pq_layer, 1, x_in.data(), y_out.data(), scratch, team));
        CHECK(pq2_be.GetPq2RoutedCpuMoeDiagnostics().executed == 1u);
        CHECK(y_out[0] == doctest::Approx(0.0F));
    }
#endif

    // Seam 5: exact observed_footprint() workspace bytes saturating helper.
    CHECK(si::llamacpp_detail::ComputeObservedRamWorkspaceBytesForTest(1000u, 83871744u) == 83872744u);
    CHECK(si::llamacpp_detail::ComputeObservedRamWorkspaceBytesForTest(
              std::numeric_limits<std::uint64_t>::max() - 10u, 100u) ==
          std::numeric_limits<std::uint64_t>::max());

    // Seam 1: exact production helper emits tree2_budget_* in BOTH cplm health JSON branches.
    const std::string bc_sha_hex(64u, 'd');
    for (bool has_stats : {true, false}) {
        const std::string cplm_json = si::llamacpp_detail::BuildCplmTree2BudgetDiagnosticsJsonForTest(
            has_stats, true, "cplm_tree2_budget_controller_v1", bc_sha_hex);
        CHECK(cplm_json.find("\"tree2_budget_active\":true") != std::string::npos);
        CHECK(cplm_json.find("\"tree2_budget_schema\":\"cplm_tree2_budget_controller_v1\"") != std::string::npos);
        CHECK(cplm_json.find("\"tree2_budget_sha256\":\"" + bc_sha_hex + "\"") != std::string::npos);
    }

    // Seam 3: exact production BuildPrefixCheckpointEventJsonForTest emits safe int vs decimal-string u64.
    const std::string cp_json = si::llamacpp_detail::BuildPrefixCheckpointEventJsonForTest(
        16, 1.5, "hit_host",
        {{"safe_val", 9007199254740991ULL}, {"unsafe_val", 9007199254740993ULL}});
    CHECK(cp_json.find("\"safe_val\":9007199254740991") != std::string::npos);
    CHECK(cp_json.find("\"unsafe_val\":\"9007199254740993\"") != std::string::npos);

    // Seam 6: exact production BuildSpeculativeDistributionJsonForTest emits all 7 fields.
    const std::string core_sdist = si::llamacpp_detail::BuildSpeculativeDistributionJsonForTest(
        si::SpeculativeVerificationMode::StochasticRejection, 10u, 1024u, 0.7, 0.3, 0.5, true);
    for (const char* key : {"\"verifier_mode\"", "\"sample_count\"", "\"window_capacity\"",
                            "\"mean_expected_acceptance\"", "\"mean_tv_distance\"",
                            "\"observed_accept_rate\"", "\"finite\""}) {
        CHECK(core_sdist.find(key) != std::string::npos);
    }

    // Seam 10: exact Wave-8 symbol callers on LlamaCppBackend and core Backend (single-lock).
    const std::vector<Token> pfx{1, 2, 3};
    CHECK(be.EraseCachedPrefix("scope", pfx).invalidated_entries == 0u);
    CHECK_FALSE(be.InspectCachedPrefix("scope", pfx).present);
    auto core = si::make_llamacpp_backend({});
    REQUIRE(core != nullptr);
    CHECK(si::invalidate_llamacpp_prefix(*core, "scope", pfx).invalidated_entries == 0u);
    CHECK(si::explain_llamacpp_prefix_json(*core, "scope", pfx).find("\"present\":false") != std::string::npos);

    const std::vector<double> p{0.5, 0.5};
    const std::vector<double> q{0.2, 0.8};
    double exp_acc = 0.0, tv = 0.0;
    REQUIRE(be.ValidateProposalDistributionPair(p, q, exp_acc, tv));
    CHECK(exp_acc == doctest::Approx(0.7));
    CHECK(tv == doctest::Approx(0.3));
    // Cold first observation in SpeculativeVerifier invokes public Wave-8 helpers and formats 7-field JSON (Seam 6).
    si::SpeculativeVerifierConfig vcfg{};
    vcfg.mode = si::SpeculativeVerificationMode::StochasticRejection;
    vcfg.observe_distributions = true;
    si::SpeculativeVerifier sv(vcfg);
    REQUIRE(sv.observe_proposal_distribution(p, q, 1));
    const std::string sdist_json = sv.format_distribution_diagnostics_json();
    for (const char* key : {"\"verifier_mode\"", "\"sample_count\"", "\"window_capacity\"",
                            "\"mean_expected_acceptance\"", "\"mean_tv_distance\"",
                            "\"observed_accept_rate\"", "\"finite\""}) {
        CHECK(sdist_json.find(key) != std::string::npos);
    }

    // Wave-10 Rank #2: unloaded backend reports inactive ngram_mod draft cap.
    const auto nm = be.GetNgramModDiagnostics();
    CHECK_FALSE(nm.active);
    CHECK(nm.current_draft_cap == 0u);

    // Wave-10 Ranks #6 & #10: Scheduler plan_in_flight & SchedulerStats mean_batch_sequences.
    sch::SchedulerConfig scfg{};
    scfg.max_step_tokens = 64;
    scfg.max_step_sequences = 4;
    sch::SimClock clk;
    sch::FixedKvCapacity kv(32, 4);
    sch::Scheduler sched(scfg, clk, kv);
    CHECK_FALSE(sched.plan_in_flight());
    CHECK(sched.stats().mean_batch_sequences() == 0.0);

    sch::RequestSpec r1{};
    r1.id = 1;
    r1.prompt_tokens = 4;
    r1.max_new_tokens = 2;
    REQUIRE(sched.submit(r1, 0).accepted);
    const auto plan = sched.plan_step();
    CHECK(sched.plan_in_flight());
    clk.advance(1000);
    sched.complete_step(plan, {});
    CHECK_FALSE(sched.plan_in_flight());
    const auto st = sched.stats();
    CHECK(st.mean_batch_sequences() == doctest::Approx(1.0));
    CHECK(std::isfinite(st.mean_batch_sequences()));

    // SchedulerCounters optional fields preserve absence by default and carry values when set.
    si::SchedulerCounters counters{};
    CHECK_FALSE(counters.plan_in_flight.has_value());
    CHECK_FALSE(counters.mean_batch_sequences.has_value());
    counters.plan_in_flight = sched.plan_in_flight();
    counters.mean_batch_sequences = st.mean_batch_sequences();
    CHECK(counters.plan_in_flight == false);
    CHECK(*counters.mean_batch_sequences == doctest::Approx(1.0));
}
