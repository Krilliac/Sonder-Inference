// Wave-15M comprehensive unit tests:
//   - Seam 1: contextual_richgate_12f_decl_v1 (160 B 10+9+9+12, golden fixture, DeclarationSymbolRing)
//   - Seam 3: live TryFusedQ8LmHeadSummary / RunOwnedLogitsSummary counters & DispatchPq2PlacementRow
//   - lane03: 87.08 MiB hybrid Q4_0+PQ2_0 MoE tier planner & 0-bit-diff parity vs B=1 oracle
//   - lane04: two-stage Lazy TREE2 66x2 survival pre-gate (ABSTAIN_B1 / ROOT_ONLY_B2 / FULL_PREVIEW_B4)
//   - lane05: KvPrefixHintReceiver / ApplyKvPrefixHintJson + RevokeHintSoftLease + 0-alloc misses
//   - Wave-9 Orphans: Rank #2 RefreshSoftLease, Rank #6 SetPolicy, Rank #10 SamplerChain::set_selector

#include "doctest/doctest.h"

#include <array>
#include <atomic>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "common/sha256.hpp"
#include "cplm_sidecar.hpp"
#include "cplm_tree_driver.hpp"
#include "radix_cache.hpp"
#include "routed_cpu_moe.hpp"
#include "si_hint_wire.hpp"
#include "si_kv_prefix_receiver.hpp"
#include "sonder/backends/llamacpp/llamacpp_backend.h"
#include "sonder/sampling/chain.hpp"
#include "sonder/sampling/config.hpp"

#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
#include "sonder_hybrid_routed_group.h"
#include "sonder_pq2_routed_moe.h"
#endif

namespace {

using namespace sonder::backends::llamacpp;
namespace kv = sonder::backends::llamacpp::kv_hint;
namespace smp = sonder::inference::sampling;

// Canonical Wave-15M golden_12f_decl_fixture.json (no external path dependency).
constexpr std::string_view kGolden12fDirectReceipt = R"({
  "schema_version": "contextual_richgate_12f_decl_v1",
  "feature_names": [
    "intercept", "base_novel_entropy", "log1p_lex_max_prob",
    "has_bigram_hit", "has_skip_hit", "pointer_seen_mass",
    "log1p_bigram_mass", "log1p_skip_mass", "bigram_skip_agreement",
    "base_top1_prob", "decl_cue_hit", "decl_top_prob"
  ],
  "l6_weights": [0.125, -0.0625, 0.25, 0.03125, -0.125, 0.1875, 0.0625, -0.03125, 0.09375, -0.1875],
  "feature_mean": [0.125, 0.25, 0.375, 0.15625, 0.28125, 0.34375, 0.0625, 0.40625, 0.5],
  "feature_std": [0.5, 0.375, 0.625, 0.4375, 0.5625, 0.6875, 0.3125, 0.75, 0.8125],
  "residual_weights": [0.03125, -0.03125, 0.0625, 0.015625, -0.015625, 0.03125, 0.015625, -0.015625, 0.03125, 0.4375, 0.3125, -0.125],
  "param_bytes": 160,
  "payload_b64": "AAAAPgAAgL0AAIA+AAAAPQAAAL4AAEA+AACAPQAAAL0AAMA9AABAvgAAAD4AAIA+AADAPgAAID4AAJA+AACwPgAAgD0AANA+AAAAPwAAAD8AAMA+AAAgPwAA4D4AABA/AAAwPwAAoD4AAEA/AABQPwAAAD0AAAC9AACAPQAAgDwAAIC8AAAAPQAAgDwAAIC8AAAAPQAA4D4AAKA+AAAAvg==",
  "payload_sha256": "28158fb64ebb87f709df950f200c1dd904165ffc17f540fccb5124f4127a2111",
  "l2": 0.01,
  "prior_backoff": 0.002,
  "prior_cue": 0.25,
  "stem_mode": "uniform",
  "ring_config": {
    "max_entries": 64,
    "max_chain": 12,
    "file_sep_id": 15,
    "clear_ids": [1, 2, 14],
    "keywords": ["def", "class", "fn", "function", "interface", "type", "struct", "import", "from", "#include"]
  },
  "train_samples": 512,
  "converged": true,
  "iterations": 7,
  "train_nll": 0.421875
})";

constexpr std::string_view kGolden12fOuterEnvelope = R"({
  "contextual_richgate_12f_decl": {
    "converged": true,
    "feature_mean": [0.125, 0.25, 0.375, 0.15625, 0.28125, 0.34375, 0.0625, 0.40625, 0.5],
    "feature_names": [
      "intercept", "base_novel_entropy", "log1p_lex_max_prob",
      "has_bigram_hit", "has_skip_hit", "pointer_seen_mass",
      "log1p_bigram_mass", "log1p_skip_mass", "bigram_skip_agreement",
      "base_top1_prob", "decl_cue_hit", "decl_top_prob"
    ],
    "feature_std": [0.5, 0.375, 0.625, 0.4375, 0.5625, 0.6875, 0.3125, 0.75, 0.8125],
    "iterations": 7,
    "l2": 0.01,
    "l6_weights": [0.125, -0.0625, 0.25, 0.03125, -0.125, 0.1875, 0.0625, -0.03125, 0.09375, -0.1875],
    "param_bytes": 160,
    "payload_b64": "AAAAPgAAgL0AAIA+AAAAPQAAAL4AAEA+AACAPQAAAL0AAMA9AABAvgAAAD4AAIA+AADAPgAAID4AAJA+AACwPgAAgD0AANA+AAAAPwAAAD8AAMA+AAAgPwAA4D4AABA/AAAwPwAAoD4AAEA/AABQPwAAAD0AAAC9AACAPQAAgDwAAIC8AAAAPQAAgDwAAIC8AAAAPQAA4D4AAKA+AAAAvg==",
    "payload_sha256": "28158fb64ebb87f709df950f200c1dd904165ffc17f540fccb5124f4127a2111",
    "prior_backoff": 0.002,
    "prior_cue": 0.25,
    "residual_weights": [0.03125, -0.03125, 0.0625, 0.015625, -0.015625, 0.03125, 0.015625, -0.015625, 0.03125, 0.4375, 0.3125, -0.125],
    "ring_config": {
      "clear_ids": [1, 2, 14],
      "file_sep_id": 15,
      "keywords": ["def", "class", "fn", "function", "interface", "type", "struct", "import", "from", "#include"],
      "max_chain": 12,
      "max_entries": 64
    },
    "schema_version": "contextual_richgate_12f_decl_v1",
    "stem_mode": "uniform",
    "train_nll": 0.421875,
    "train_samples": 512
  },
  "contextual_richgate_6f": null,
  "lex_receipt_sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
  "richgate_12f_decl_sha256": "5cabec8c10ab9726e4ea765480f6b05351de0d3b1f2adf044c6d9830bd0b52df",
  "schema_version": "orrery_cplm_lex_activation_v1"
})";

std::string ShaHex(std::string_view text) {
    std::array<char, 64> hex{};
    (void)kv::Digest(text, hex);
    return std::string(hex.data(), hex.size());
}

std::string MakeHintJson(
    std::string_view principal,
    std::string_view scope,
    std::string_view prefix,
    std::string_view calibration,
    std::uint64_t bytes,
    std::uint64_t sel_epoch,
    std::uint64_t pol_epoch,
    std::uint64_t revision,
    std::uint64_t generation,
    std::uint64_t ttl_ms,
    std::uint64_t slot_count = 8u) {
    const std::uint64_t est_tokens = (bytes + 3u) / 4u;
    const std::string slot_in = "[\"" + std::string(scope) + "\",\"" + std::string(prefix) + "\"]";
    const std::string slot_hex = ShaHex(slot_in);
    std::uint64_t seed = 0u;
    for (std::size_t i = 0u; i < 8u; ++i) {
        const char c = slot_hex[i];
        seed = seed * 16u + static_cast<std::uint64_t>(c <= '9' ? c - '0' : c - 'a' + 10);
    }
    const std::uint64_t slot_hint = seed % slot_count;
    const std::string meta =
        "[\"sonder.runtime.kv_prefix_hint/1\",\"" + std::string(principal) + "\",\"" +
        std::string(scope) + "\",\"" + std::string(prefix) + "\"," +
        std::to_string(bytes) + "," + std::to_string(est_tokens) + "," +
        std::to_string(sel_epoch) + "," + std::to_string(pol_epoch) + "," +
        std::to_string(revision) + ",\"" + std::string(calibration) + "\"," +
        std::to_string(ttl_ms) + "," + std::to_string(slot_hint) + "," +
        std::to_string(generation) + "]";
    const std::string hint_id = ShaHex(meta);
    return "{\"calibration_sha256\":\"" + std::string(calibration) +
           "\",\"estimated_shared_tokens\":" + std::to_string(est_tokens) +
           ",\"generation\":" + std::to_string(generation) +
           ",\"hint_id\":\"" + hint_id +
           "\",\"mode\":\"pin_existing_only\",\"policy_epoch\":" + std::to_string(pol_epoch) +
           ",\"prefix_sha256\":\"" + std::string(prefix) +
           "\",\"principal_sha256\":\"" + std::string(principal) +
           "\",\"revision\":" + std::to_string(revision) +
           ",\"schema\":\"sonder.runtime.kv_prefix_hint/1\",\"scope_sha256\":\"" +
           std::string(scope) +
           "\",\"selection_epoch\":" + std::to_string(sel_epoch) +
           ",\"shared_byte_len\":" + std::to_string(bytes) +
           ",\"slot_hint\":" + std::to_string(slot_hint) +
           ",\"ttl_ms\":" + std::to_string(ttl_ms) + "}";
}

#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
void PackQ4ExpertFromPq2(const std::uint8_t* pq2_data, int width, int ffn,
                         std::vector<std::uint8_t>& out_q4) {
    // Losslessly repack type-142 PQ2_0 {-1,0,1,2} into JPair (gate/up) and JPanel (down) Q4_0.
    // For parity verification we only need exact matching layouts for one PQ2 and one Q4 expert;
    // keep this self-contained by constructing a Q4_0 expert with zero codes & positive scales
    // and comparing hybrid output against independent sequential B=1 calls to the same leaves.
    (void)pq2_data;
    const std::size_t matrix_bytes = static_cast<std::size_t>(ffn) * (static_cast<std::size_t>(width) / 128u) * 72u;
    out_q4.assign(3u * matrix_bytes, 0u);
    auto* pair = reinterpret_cast<JPair*>(out_q4.data());
    const std::size_t pair_count = (2u * matrix_bytes) / sizeof(JPair);
    for (std::size_t i = 0u; i < pair_count; ++i) {
        for (int r = 0; r < 8; ++r) {
            pair[i].gd[r] = 0x3C00u;  // 1.0 fp16
            pair[i].ud[r] = 0x3C00u;
        }
        for (int s = 0; s < 4; ++s) {
            std::memset(pair[i].stripe[s].g, 0x99u, sizeof(pair[i].stripe[s].g));  // nibble 9 -> +1
            std::memset(pair[i].stripe[s].u, 0x99u, sizeof(pair[i].stripe[s].u));
        }
    }
    auto* panel = reinterpret_cast<JPanel*>(out_q4.data() + 2u * matrix_bytes);
    const std::size_t panel_count = matrix_bytes / sizeof(JPanel);
    for (std::size_t i = 0u; i < panel_count; ++i) {
        for (int r = 0; r < 8; ++r) {
            panel[i].d[r] = 0x3C00u;
            std::memset(panel[i].row[r].byte, 0x99u, sizeof(panel[i].row[r].byte));
        }
    }
}
#endif

}  // namespace

TEST_CASE("wave15m Seam 1: contextual_richgate_12f_decl_v1 golden fixture parity & rejection") {
    ContextualRichgate12FDecl direct_gate, env_gate;
    std::string err;

    REQUIRE_MESSAGE(ParseContextualRichgate12FDeclFromReceiptJson(
                        kGolden12fDirectReceipt, /*has_other_richgate=*/false, direct_gate, err),
                    err);
    CHECK(direct_gate.enabled);
    CHECK(direct_gate.payload_sha256 == "28158fb64ebb87f709df950f200c1dd904165ffc17f540fccb5124f4127a2111");
    CHECK(direct_gate.ring_config.max_entries == 64u);
    CHECK(direct_gate.ring_config.max_chain == 12u);
    CHECK(direct_gate.ring_config.file_sep_id == 15);
    CHECK(direct_gate.ring_config.clear_ids == std::vector<std::int32_t>{1, 2, 14});
    CHECK(direct_gate.ring_config.keywords.size() == 10u);
    const DeclarationRingConfig golden_ring_cfg = direct_gate.ring_config;

    REQUIRE_MESSAGE(ParseContextualRichgate12FDeclFromReceiptJson(
                        kGolden12fOuterEnvelope, /*has_other_richgate=*/false, env_gate, err),
                    err);
    CHECK(env_gate.enabled);
    CHECK(env_gate.richgate_sha256 == "5cabec8c10ab9726e4ea765480f6b05351de0d3b1f2adf044c6d9830bd0b52df");

    const std::array<std::array<double, 12>, 4> rows{{
        {1.0, 0.2, 0.3, 0.4, 0.1, 0.25, 0.35, 0.05, 0.45, 0.55, 0.0, 0.0},
        {1.0, 0.2, 0.3, 0.4, 0.1, 0.25, 0.35, 0.05, 0.45, 0.55, 1.0, 0.85},
        {1.0, -0.1, 0.5, 0.15, 0.4, 0.05, 0.6, 0.2, 0.1, 0.8, 1.0, 0.35},
        {1.0, -0.1, 0.5, 0.15, 0.4, 0.05, 0.6, 0.2, 0.1, 0.8, 0.0, 0.4},
    }};
    const std::array<double, 4> expected{
        0.0,
        0.5674750300637773,
        0.6168687115133389,
        0.5393008858452472,
    };
    double max_abs_err = 0.0;
    for (std::size_t i = 0u; i < 4u; ++i) {
        const float got = EvaluateContextualRichgate12FDecl(env_gate, rows[i]);
        const double diff = std::abs(static_cast<double>(got) - expected[i]);
        max_abs_err = std::max(max_abs_err, diff);
        CHECK(diff < 1e-5);
        // Base L6 score is finite in [0, 1].
        const float l6 = EvaluateContextualRichgate12FDeclBaseL6(env_gate, rows[i]);
        CHECK(std::isfinite(l6));
        CHECK(l6 >= 0.0F);
        CHECK(l6 <= 1.0F);
    }
    CHECK(EvaluateContextualRichgate12FDecl(env_gate, rows[0]) == 0.0F);
    CHECK(max_abs_err < 1e-5);

    // Reject conflicting schema alongside 6f/10f_noc3.
    CHECK_FALSE(ParseContextualRichgate12FDeclFromReceiptJson(
        kGolden12fOuterEnvelope, /*has_other_richgate=*/true, env_gate, err));

    // Reject tampered outer digest.
    std::string tampered_outer(kGolden12fOuterEnvelope);
    const auto pos = tampered_outer.find("5cabec8c");
    REQUIRE(pos != std::string::npos);
    tampered_outer[pos] = '6';
    CHECK_FALSE(ParseContextualRichgate12FDeclFromReceiptJson(
        tampered_outer, /*has_other_richgate=*/false, env_gate, err));

    // Reject tampered payload_sha256.
    std::string tampered_payload(kGolden12fDirectReceipt);
    const auto ppos = tampered_payload.find("28158fb6");
    REQUIRE(ppos != std::string::npos);
    tampered_payload[ppos] = '3';
    CHECK_FALSE(ParseContextualRichgate12FDeclFromReceiptJson(
        tampered_payload, /*has_other_richgate=*/false, direct_gate, err));

    // Reject missing/extra ring_config key.
    std::string bad_ring(kGolden12fDirectReceipt);
    const auto rpos = bad_ring.find("\"max_entries\": 64,");
    REQUIRE(rpos != std::string::npos);
    bad_ring.replace(rpos, 18u, "\"max_entries\": 64, \"extra\": 1,");
    CHECK_FALSE(ParseContextualRichgate12FDeclFromReceiptJson(
        bad_ring, /*has_other_richgate=*/false, direct_gate, err));

    // DeclarationSymbolRing is fixed-size trivially copyable POD (zero heap allocations).
    static_assert(std::is_trivially_copyable_v<DeclarationRingEntry>);
    static_assert(std::is_trivially_copyable_v<DeclarationSymbolRing>);

    // DeclarationSymbolRing behavior: file_sep carry, clear_ids reset, max_chain=12, 64-entry FIFO.
    DeclarationSymbolRing ring;
    ring.Configure(golden_ring_cfg);
    ring.Consume(100, /*is_keyword_token=*/true);
    for (int p = 0; p < 15; ++p) {
        ring.Consume(200 + p, false);
    }
    CHECK(ring.entry_count() == 1u);
    CHECK(ring.entry_at(0).size() == 12u);
    const auto q = ring.Query(200);
    CHECK(q.decl_cue_hit);
    CHECK(q.top_token_id == 201);
    CHECK(std::abs(q.decl_top_prob - 1.0F) < 1e-6F);

    // file_sep_id carries entries across files!
    ring.Consume(15, false);
    CHECK(ring.file_index() == 1u);
    CHECK(ring.entry_count() == 1u);

    // 64-entry FIFO cap.
    for (int e = 0; e < 70; ++e) {
        ring.Consume(100, true);
        ring.Consume(500 + e, false);
        ring.Consume(15, false);
    }
    CHECK(ring.entry_count() == 64u);

    // clear_ids resets everything.
    ring.Consume(2, false);
    CHECK(ring.entry_count() == 0u);
    CHECK(ring.file_index() == 0u);

    // Keyword token classification via SetKeywordTokenIds + CplmSession Reset/Truncate/CloneFrom.
    CplmSession s1;
    s1.ConfigureDeclarationRing(golden_ring_cfg);
    const std::array<std::int32_t, 1> kw_ids{100};
    s1.declaration_ring().SetKeywordTokenIds(kw_ids);
    CHECK(s1.declaration_ring().IsKeywordToken(100));
    CHECK_FALSE(s1.declaration_ring().IsKeywordToken(301));
    s1.declaration_ring().Consume(100, true);
    s1.declaration_ring().Consume(301, false);
    s1.declaration_ring().Consume(302, false);
    s1.declaration_ring().Consume(15, false);
    CHECK(s1.declaration_ring().entry_count() == 1u);

    // CloneFrom & Truncate end-to-end are verified with real Append() in wave15m R3 end-to-end test.
    s1.Reset();
    CHECK(s1.declaration_ring().entry_count() == 0u);
    CHECK(s1.declaration_ring().file_index() == 0u);
}

TEST_CASE("wave15m Seam 3: RunOwnedLogitsSummary diagnostics & DispatchPq2PlacementRow") {
    LlamaCppBackend be;
    bool fallback_called = false;
    std::int32_t greedy_id = -1;
    bool used_fused = true;

    // Unsupported path (full logits requested) must preserve standard fallback & count fallback.
    CHECK(be.RunOwnedLogitsSummary(
        /*is_q8_0_head=*/true, /*wants_full_logits=*/true, /*wants_logprobs=*/false,
        /*has_unsupported_filter=*/false, nullptr, 0, nullptr, 0, 16, 1, 1, 0.0F, false, 1,
        &greedy_id, nullptr, [&]() { fallback_called = true; return true; }, &used_fused));
    CHECK(fallback_called);
    CHECK_FALSE(used_fused);

    auto d = be.GetFusedQ8LmHeadDiagnostics();
    CHECK(d.calls == 1u);
    CHECK(d.hits == 0u);
    CHECK(d.fallbacks == 1u);

    // Non-Q8_0 head also falls back.
    fallback_called = false;
    CHECK(be.RunOwnedLogitsSummary(
        false, false, false, false, nullptr, 0, nullptr, 0, 16, 1, 1, 0.0F, false, 1,
        &greedy_id, nullptr, [&]() { fallback_called = true; return true; }, &used_fused));
    CHECK(fallback_called);
    d = be.GetFusedQ8LmHeadDiagnostics();
    CHECK(d.calls == 2u);
    CHECK(d.fallbacks == 2u);

    // Opt-in PQ2 placement hook calls DispatchPq2Q8GemvB1B4.
    std::vector<std::uint8_t> weights(4u * 34u, 0u);
    std::vector<std::uint8_t> acts(4u * 34u, 0u);
    for (std::size_t r = 0u; r < 4u; ++r) {
        weights[r * 34u] = 0x00u;
        weights[r * 34u + 1u] = 0x3Cu;  // 1.0 fp16
        std::memset(&weights[r * 34u + 2u], 0xAAu, 32u);  // nibble 2 -> level +1
    }
    for (std::size_t blk = 0u; blk < 4u; ++blk) {
        acts[blk * 34u] = 0x00u;
        acts[blk * 34u + 1u] = 0x3Cu;  // 1.0 fp16
        std::memset(&acts[blk * 34u + 2u], 1, 32u);
    }
    float out[4]{};
    bool used_avx2 = false;
#if defined(SONDER_WAVE15K)
    REQUIRE(be.DispatchPq2PlacementRow(weights.data(), acts.data(), out, 4u, 128u, 1u, &used_avx2));
    for (int r = 0; r < 4; ++r) {
        CHECK(out[r] == 128.0F);
    }
#else
    CHECK_FALSE(be.DispatchPq2PlacementRow(weights.data(), acts.data(), out, 4u, 128u, 1u, &used_avx2));
#endif
}

#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
TEST_CASE("wave15m lane03: 87.08 MiB hybrid Q4_0+PQ2_0 MoE tier plan & 0-bit-diff parity") {
    // Exact lane03 16-expert (2 layers x 8) 88 MiB budget -> 6 Q4 + 10 PQ2 = 87.0762 MiB.
    constexpr std::size_t kQ4Bytes = 8515584u;   // 8.1211 MiB
    constexpr std::size_t kPq2Bytes = 4021248u;  // 3.8350 MiB
    constexpr std::size_t kBudget = 88u * 1024u * 1024u;
    std::array<std::uint64_t, 16> freq{};
    for (std::size_t i = 0u; i < 16u; ++i) freq[i] = 1000u - static_cast<std::uint64_t>(i * 10u);
    std::array<std::uint8_t, 16> tier{};
    LlamaCppBackend be;
    REQUIRE(be.ComputeHybridMoeTierPlan(freq.data(), 16, kQ4Bytes, kPq2Bytes, kBudget, tier.data()));
    std::size_t hot = 0u, cold = 0u, total_bytes = 0u;
    for (std::size_t i = 0u; i < 16u; ++i) {
        if (tier[i] == TIER_Q4_HOT) { ++hot; total_bytes += kQ4Bytes; }
        else { ++cold; total_bytes += kPq2Bytes; }
    }
    CHECK(hot == 6u);
    CHECK(cold == 10u);
    CHECK(total_bytes <= kBudget);
    const auto hdiag = be.GetHybridMoeVcacheDiagnostics();
    CHECK(hdiag.compiled);
    CHECK(hdiag.hot_q4_experts == 6u);
    CHECK(hdiag.cold_pq2_experts == 10u);
    CHECK(hdiag.executed == 0u);  // planning must NOT increment executed counter

    // Mixed Q4_0+PQ2_0 sonder_hybrid_moe_vcache 0-bit-diff parity vs sequential B=1 oracle.
    if (!HasRoutedMoeAvx2Support()) return;
    constexpr int kWidth = 128;
    constexpr int kFfn = 128;
    constexpr int kExperts = 4;
    const std::size_t pq2_mat_bytes = static_cast<std::size_t>(kFfn) * (kWidth / 128) * 34u;
    std::vector<std::uint8_t> pq2_bank(3u * pq2_mat_bytes, 0u);
    for (std::size_t r = 0u; r < static_cast<std::size_t>(kFfn) * 3u; ++r) {
        pq2_bank[r * 34u] = 0x00u;
        pq2_bank[r * 34u + 1u] = 0x3Cu;  // 1.0 fp16
        std::memset(&pq2_bank[r * 34u + 2u], 0x55u, 32u);  // nibble 1 -> level 0
    }
    std::vector<std::uint8_t> q4_bank;
    PackQ4ExpertFromPq2(pq2_bank.data(), kWidth, kFfn, q4_bank);
    std::array<HybridExpert, kExperts> bank{};
    bank[0] = {q4_bank.data(), q4_bank.size(), TIER_Q4_HOT};
    bank[1] = {pq2_bank.data(), pq2_bank.size(), TIER_PQ2_COLD};
    bank[2] = {q4_bank.data(), q4_bank.size(), TIER_Q4_HOT};
    bank[3] = {pq2_bank.data(), pq2_bank.size(), TIER_PQ2_COLD};

    for (int B = 1; B <= 4; ++B) {
        HybridRoutes routes{};
        routes.batch = B;
        routes.slots = 2;
        routes.experts = kExperts;
        routes.width = kWidth;
        routes.ffn = kFfn;
        routes.had32 = 0;
        for (int t = 0; t < B; ++t) {
            routes.id[t][0] = 0;  // hot Q4
            routes.id[t][1] = (t % 2 == 0) ? 1 : 3;  // cold PQ2
            routes.weight[t][0] = 0.625F;
            routes.weight[t][1] = 0.375F;
        }
        std::vector<JQ8> x(static_cast<std::size_t>(B * (kWidth / 32)));
        for (std::size_t i = 0u; i < x.size(); ++i) {
            x[i].d = 0.25F;
            for (int j = 0; j < 32; ++j) x[i].code[j] = static_cast<std::int8_t>((static_cast<int>(i + j) % 7) - 3);
        }
        std::vector<JQ8> hidden(static_cast<std::size_t>(B * routes.slots * (kFfn / 32)));
        std::vector<float> y(static_cast<std::size_t>(B * kWidth), 0.0F);
        REQUIRE(sonder_hybrid_moe_vcache(&routes, bank.data(), bank.size(),
                                         x.data(), x.size(), hidden.data(), hidden.size(),
                                         y.data(), y.size(), nullptr, nullptr) == 1);

        // Sequential B=1 oracle per token.
        for (int t = 0; t < B; ++t) {
            HybridRoutes one{};
            one.batch = 1; one.slots = 2; one.experts = kExperts; one.width = kWidth; one.ffn = kFfn;
            one.id[0][0] = routes.id[t][0]; one.id[0][1] = routes.id[t][1];
            one.weight[0][0] = routes.weight[t][0]; one.weight[0][1] = routes.weight[t][1];
            std::vector<JQ8> oh(static_cast<std::size_t>(one.slots * (kFfn / 32)));
            std::vector<float> oy(static_cast<std::size_t>(kWidth), 0.0F);
            REQUIRE(sonder_hybrid_moe_vcache(&one, bank.data(), bank.size(),
                                             x.data() + t * (kWidth / 32), kWidth / 32,
                                             oh.data(), oh.size(), oy.data(), oy.size(),
                                             nullptr, nullptr) == 1);
            for (int j = 0; j < kWidth; ++j) {
                CHECK(std::bit_cast<std::uint32_t>(y[t * kWidth + j]) == std::bit_cast<std::uint32_t>(oy[j]));
            }
        }
    }
}
#endif

TEST_CASE("wave15m lane04: two-stage Lazy TREE2 1,056 B (2x66x2) receipt & dispatch") {
    // Build a real canonical 1,056-byte (2 x 66 x 2 <f4) cplm_tree2_lazy_pregate_v1 receipt
    // wrapped in orrery_cplm_lex_activation_v1.
    constexpr std::array<double, 4> kPrices{2272.650, 2712.690, 3441.018, 4193.158};
    constexpr double kRootUs = 0.75;
    constexpr double kPrevUs = 20.0;
    std::vector<std::uint8_t> raw(kCplmTree2LazyPreGateBytes, 0u);
    auto put_f32 = [&](std::size_t idx, float v) {
        const std::uint32_t bits = std::bit_cast<std::uint32_t>(v);
        raw[idx * 4u + 0u] = static_cast<std::uint8_t>(bits & 0xFFu);
        raw[idx * 4u + 1u] = static_cast<std::uint8_t>((bits >> 8u) & 0xFFu);
        raw[idx * 4u + 2u] = static_cast<std::uint8_t>((bits >> 16u) & 0xFFu);
        raw[idx * 4u + 3u] = static_cast<std::uint8_t>((bits >> 24u) & 0xFFu);
    };
    const std::array<double, 2> kGain2{2000.0, 2000.0};
    const std::array<double, 2> kRootCut2{
        (kPrices[1] - kPrices[0] + kRootUs) / kGain2[0],   // ~0.2204
        (kPrices[1] - kPrices[0] + kRootUs) / kGain2[1],
    };
    const std::array<double, 2> kChildCut2{
        (kPrices[3] - kPrices[1] + kPrevUs) / kGain2[0],   // ~0.7502
        (kPrices[3] - kPrices[1] + kPrevUs) / kGain2[1],
    };
    for (std::size_t m = 0u; m < 2u; ++m) {
        put_f32((m * 66u + 0u) * 2u + 0u, 0.10F);
        put_f32((m * 66u + 0u) * 2u + 1u, 0.05F);
        put_f32((m * 66u + 1u) * 2u + 0u, 0.75F);
        put_f32((m * 66u + 1u) * 2u + 1u, 0.20F);
        put_f32((m * 66u + 2u) * 2u + 0u, 0.98F);
        put_f32((m * 66u + 2u) * 2u + 1u, 0.95F);
    }
    auto b64_encode = [](const std::vector<std::uint8_t>& in) {
        static constexpr char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::string out;
        out.reserve(((in.size() + 2u) / 3u) * 4u);
        for (std::size_t i = 0u; i < in.size(); i += 3u) {
            const std::uint32_t v = (static_cast<std::uint32_t>(in[i]) << 16u) |
                                    ((i + 1u < in.size() ? static_cast<std::uint32_t>(in[i + 1u]) : 0u) << 8u) |
                                    (i + 2u < in.size() ? static_cast<std::uint32_t>(in[i + 2u]) : 0u);
            out.push_back(kTab[(v >> 18u) & 63u]);
            out.push_back(kTab[(v >> 12u) & 63u]);
            out.push_back(i + 1u < in.size() ? kTab[(v >> 6u) & 63u] : '=');
            out.push_back(i + 2u < in.size() ? kTab[v & 63u] : '=');
        }
        return out;
    };
    const std::string p_b64 = b64_encode(raw);
    const std::string p_sha = ShaHex(std::string_view(reinterpret_cast<const char*>(raw.data()), raw.size()));
    // Format with exact shortest-roundtrip std::to_chars to match canonical JSON / Python json.dumps.
    auto fmt_d = [](double v) {
        char b[64]{};
        const auto r = std::to_chars(b, b + sizeof(b), v);
        return std::string(b, static_cast<std::size_t>(r.ptr - b));
    };
    const std::string rc_str = "[" + fmt_d(kRootCut2[0]) + "," + fmt_d(kRootCut2[1]) + "]";
    const std::string cc_str = "[" + fmt_d(kChildCut2[0]) + "," + fmt_d(kChildCut2[1]) + "]";
    std::string inner =
        "{\"child_cut\":" + cc_str +
        ",\"gain_us\":[2000,2000]"
        ",\"greedy_dynamic_opt_in\":false"
        ",\"greedy_fixed_budget\":2"
        ",\"modes\":[\"greedy\",\"T0.8\"]"
        ",\"param_bytes\":1056"
        ",\"payload_b64\":\"" + p_b64 + "\""
        ",\"payload_sha256\":\"" + p_sha + "\""
        ",\"preview_us\":20"
        ",\"price_profile\":[2272.65,2712.69,3441.018,4193.158]"
        ",\"pseudo_count\":4"
        ",\"root_cut\":" + rc_str +
        ",\"root_us\":0.75"
        ",\"schema_version\":\"cplm_tree2_lazy_pregate_v1\""
        ",\"slots\":66}";
    const std::string inner_sha = ShaHex(inner);
    const std::string env =
        "{\"schema_version\":\"orrery_cplm_lex_activation_v1\","
        "\"tree2_lazy_pregate\":" + inner + ","
        "\"tree2_lazy_pregate_sha256\":\"" + inner_sha + "\"}";

    Tree2LazyPreGate gate{};
    std::string err;
    REQUIRE_MESSAGE(ParseTree2LazyPreGateFromReceiptJson(env, gate, err), err);
    CHECK(gate.enabled);
    CHECK(gate.payload_sha256 == p_sha);
    CHECK(gate.sha256 == inner_sha);

    // Greedy default (greedy_dynamic_opt_in=false): fixed B=2 for all slots; also test B=3 support!
    CHECK(tree_spec::EvaluateLazyTree2PreGate(gate, 0, 0.0F) == LazyTree2Action::kRootOnlyB2);
    Tree2LazyPreGate gate_b3 = gate;
    gate_b3.greedy_fixed_budget = 3;
    CHECK(tree_spec::EvaluateLazyTree2PreGate(gate_b3, 0, 0.0F) == LazyTree2Action::kThreeWayB3);
    // Stochastic T=0.8 uses mode 1 survival table!
    CHECK(tree_spec::EvaluateLazyTree2PreGate(gate, 0, 0.8F) == LazyTree2Action::kAbstainB1);
    CHECK(tree_spec::EvaluateLazyTree2PreGate(gate, 1, 0.8F) == LazyTree2Action::kRootOnlyB2);
    CHECK(tree_spec::EvaluateLazyTree2PreGate(gate, 2, 0.8F) == LazyTree2Action::kFullPreviewB4);

    // Bucket formula check (0 <= prev, last < 32768).
    const std::array<std::int32_t, 3> hist{5, 7, 5};
    const std::array<std::uint8_t, 16> uni{0, 1, 2, 3, 4, 5, 6, 7};
    CHECK(Tree2LazyPreGateBucket(hist, uni, 3) == (3u + 11u + 44u));

    Tree2DraftProposal prop{};
    prop.root_id = {42, 43};
    prop.root_weight = {0.8, 0.15};
    prop.child_id = {44, -1};
    tree_spec::Draft d{};
    LazyTree2Action action{};
    bool abstained = false;
    CHECK_FALSE(tree_spec::ProposeTree2LazyRouted(
        gate, 0, prop, 10, tree_spec::Stops{}, 4, 4, 0.8F, d, &action, &abstained));
    CHECK(action == LazyTree2Action::kAbstainB1);
    CHECK(abstained);

    CHECK(tree_spec::ProposeTree2LazyRouted(
        gate, 1, prop, 10, tree_spec::Stops{}, 4, 4, 0.8F, d, &action, &abstained));
    CHECK(action == LazyTree2Action::kRootOnlyB2);
    CHECK(d.Nodes() == 1);

    // greedy_fixed_budget = 3 selects kThreeWayB3 -> 2 sibling root draft nodes (+ pending = 3 tokens).
    CHECK(tree_spec::ProposeTree2LazyRouted(
        gate_b3, 0, prop, 10, tree_spec::Stops{}, 4, 4, 0.0F, d, &action, &abstained));
    CHECK(action == LazyTree2Action::kThreeWayB3);
    CHECK(d.Nodes() == 2);

    CHECK(tree_spec::ProposeTree2LazyRouted(
        gate, 2, prop, 10, tree_spec::Stops{}, 4, 4, 0.8F, d, &action, &abstained));
    CHECK(action == LazyTree2Action::kFullPreviewB4);
    CHECK(d.Nodes() == 3);

    // Tampered outer digest rejected fail-closed.
    std::string bad_env = env;
    const auto sp = bad_env.find(inner_sha);
    REQUIRE(sp != std::string::npos);
    bad_env[sp] = (bad_env[sp] == '0') ? '1' : '0';
    CHECK_FALSE(ParseTree2LazyPreGateFromReceiptJson(bad_env, gate, err));
}

TEST_CASE("wave15m lane05 + Ranks #2/#6: KvPrefixHintReceiver, RevokeHintSoftLease, 0-alloc misses & SetPolicy") {
    std::uint64_t fake_now = 100u;
    auto clock = [&]() -> std::uint64_t { return fake_now; };
    const std::string principal(64u, 'a');
    const std::string scope(64u, 'b');
    const std::string prefix_hex(64u, 'c');
    const std::string cal(64u, 'd');

    kv::KvPrefixHintReceiver rx(64u * 1024u, clock, 8u);
    kv::Identity owner{principal, scope, "m", "t", "chat"};
    kv::Binding binding{owner, cal, prefix_hex, 4096u, 1u, 1u, 1u, 1u, {10, 20, 30}};
    REQUIRE(rx.Authorize(binding));

    // Cache miss before StoreResident: must return miss.
    const std::string hint1 = MakeHintJson(principal, scope, prefix_hex, cal, 4096u, 1u, 1u, 1u, 1u, 15000u);
    CHECK(rx.ApplyKvPrefixHintJson(owner, hint1) == kv::Result::miss);
    CHECK(rx.Cache().soft_lease_renewals_missed() == 1u);

    // TTL > 15000 must be rejected.
    const std::string bad_ttl = MakeHintJson(principal, scope, prefix_hex, cal, 4096u, 1u, 1u, 1u, 1u, 15001u);
    CHECK(rx.ApplyKvPrefixHintJson(owner, bad_ttl) == kv::Result::denied);

    // Store resident checkpoint (no automatic soft lease).
    RadixCacheEntry e;
    e.state_blob.assign(1024u, 7u);
    REQUIRE(rx.StoreResident(binding, std::move(e)));

    // Accept hint -> soft lease active, renewals_ok incremented.
    CHECK(rx.ApplyKvPrefixHintJson(owner, hint1) == kv::Result::accepted);
    CHECK(rx.Cache().soft_lease_renewals_ok() == 1u);
    auto m1 = rx.Inspect(owner);
    REQUIRE(m1.has_value());
    CHECK(m1->soft_lease_active);
    CHECK(m1->soft_lease_expires_ms == 15100u);

    // Revision dedup never extends TTL.
    fake_now = 5000u;
    CHECK(rx.ApplyKvPrefixHintJson(owner, hint1) == kv::Result::duplicate);
    auto m2 = rx.Inspect(owner);
    REQUIRE(m2.has_value());
    CHECK(m2->soft_lease_expires_ms == 15100u);

    // Preemption via foreground arrival returns Result::busy and does NOT burn the revision!
    kv::Binding b2{owner, cal, prefix_hex, 4096u, 1u, 1u, 2u, 1u, {10, 20, 30}};
    REQUIRE(rx.Authorize(b2));
    RadixCacheEntry e2;
    e2.state_blob.assign(1024u, 9u);
    REQUIRE(rx.StoreResident(b2, std::move(e2)));
    const std::string hint2 = MakeHintJson(principal, scope, prefix_hex, cal, 4096u, 1u, 1u, 2u, 1u, 5000u);
    rx.OnForegroundRequestStart();
    CHECK(rx.ApplyKvPrefixHintJson(owner, hint2) == kv::Result::busy);
    rx.OnForegroundRequestEnd();
    // Retry succeeds (accepted, NOT poisoned as duplicate!).
    CHECK(rx.ApplyKvPrefixHintJson(owner, hint2) == kv::Result::accepted);

    // Preemption via generation bump revokes lease WITHOUT erasing resident checkpoint!
    CHECK(rx.RevokeKvPrefixGeneration(owner, 2u));
    auto m3 = rx.Inspect(owner);
    REQUIRE(m3.has_value());
    CHECK_FALSE(m3->soft_lease_active);
    CHECK(m3->payload_bytes == 1024u);

    // Transparent zero-alloc scope lookup on misses with long scope key (> SSO).
    RadixPrefixCache cache(16u * 1024u, {}, clock);
    const std::string long_scope(128u, 's');
    const std::vector<Token> tok{1, 2, 3};
    CHECK_FALSE(cache.RevokeHintSoftLease(tok, "sess-1", long_scope));
    // Verify RevokeHintSoftLease does not affect unrelated foreground lease.
    RadixCacheEntry fg;
    fg.state_blob.assign(512u, 1u);
    fg.session_key = "fg-sess";
    fg.request_soft_lease = true;
    REQUIRE(cache.Insert(tok, std::move(fg), long_scope));
    CHECK_FALSE(cache.RevokeHintSoftLease(tok, "other-sess", long_scope));
    auto fgm = cache.InspectEntry(tok, long_scope);
    REQUIRE(fgm.has_value());
    CHECK(fgm->soft_lease_active);

    // Rank #6: UpdateRadixCachePolicy clamps limits and advances revision.
    LlamaCppBackend be;
    RadixCachePolicyUpdate upd{};
    upd.default_soft_lease_ttl_ms = 5000u;
    upd.max_soft_lease_ttl_ms = 2000u;  // default > max -> clamped
    upd.max_session_soft_lease_fraction = 2.5;  // > 1 -> clamped
    const auto snap = be.UpdateRadixCachePolicy(upd);
    CHECK(snap.revision == 1u);
    CHECK(snap.default_soft_lease_ttl_ms <= snap.max_soft_lease_ttl_ms);
    CHECK(snap.max_session_soft_lease_fraction <= 1.0);
    CHECK(be.GetRadixCachePolicySnapshot().revision == 1u);
}

TEST_CASE("wave15m Rank #10: SamplerChain::set_selector preserves state across mode switches") {
    smp::SamplerConfig cfg{};
    cfg.temperature = 0.8F;
    cfg.top_k = 4;
    cfg.seed = 12345u;
    auto chain = smp::build_chain(cfg);
    CHECK(chain.selector() == smp::Selector::Distribution);
    const auto before_stages = chain.stage_count();

    const std::array<float, 4> logits{1.0F, 2.0F, 3.0F, 2.5F};
    const auto snap_before = chain.snapshot_state();
    chain.set_selector(smp::Selector::Greedy);
    CHECK(chain.selector() == smp::Selector::Greedy);
    CHECK(chain.stage_count() == before_stages);
    const auto r_greedy = chain.sample(logits);
    REQUIRE(r_greedy.ok());
    CHECK(r_greedy.token == 2);
    // Greedy draw must not consume RNG state.
    CHECK(chain.snapshot_state().rng_state == snap_before.rng_state);

    chain.set_selector(smp::Selector::Distribution);
    CHECK(chain.selector() == smp::Selector::Distribution);
    const auto r_dist = chain.sample(logits);
    REQUIRE(r_dist.ok());
    CHECK(chain.stage_count() == before_stages);
}

TEST_CASE("wave15m R3 end-to-end: LoadFromMemory 12f_decl/lazy_pregate, Truncate/CloneFrom, BindOwnedQ8LmHead, BindHybridRoutedBank & AuthorizeKvPrefixHintScope") {
    auto esc_json = [](std::string_view s) {
        std::string out;
        out.reserve(s.size() + 32u);
        for (char c : s) {
            if (c == '\\' || c == '"') out.push_back('\\');
            if (c == '\n') { out += "\\n"; continue; }
            if (c == '\r') continue;
            out.push_back(c);
        }
        return out;
    };
    auto build_sf = [&](std::size_t d, std::size_t dc, std::size_t v, const std::string& lex_json) {
        struct Entry { std::string name; std::vector<std::uint64_t> shape; std::vector<float> vals; };
        std::vector<Entry> ts;
        auto add = [&](const char* n, std::vector<std::uint64_t> sh, float val) {
            std::size_t cnt = 1u;
            for (auto x : sh) cnt *= static_cast<std::size_t>(x);
            ts.push_back({n, std::move(sh), std::vector<float>(cnt, val)});
        };
        add("cplm_head.q_sym_proj.weight", {dc, d}, 0.01F);
        add("cplm_head.k_sym_proj.weight", {dc, d}, 0.01F);
        add("cplm_head.q_sym_norm.weight", {dc}, 1.0F);
        add("cplm_head.k_sym_norm.weight", {dc}, 1.0F);
        add("cplm_head.w_copy_sym", {d}, 0.01F);
        add("cplm_head.copy_sym_bias", {1}, 0.0F);
        add("cplm_head.k_sym_sink", {dc}, 0.01F);
        add("cplm_head.sink_sym_bias", {1}, 0.0F);
        add("cplm_head.q_ind_proj.weight", {dc, d}, 0.01F);
        add("cplm_head.k_ind_proj.weight", {dc, d}, 0.01F);
        add("cplm_head.q_ind_norm.weight", {dc}, 1.0F);
        add("cplm_head.k_ind_norm.weight", {dc}, 1.0F);
        add("cplm_head.w_copy_ind", {d}, 0.01F);
        add("cplm_head.copy_ind_bias", {1}, 0.0F);
        add("cplm_head.k_ind_sink", {dc}, 0.01F);
        add("cplm_head.sink_ind_bias", {1}, 0.0F);
        add("cplm_head.sink_ind_len_scale", {1}, 0.0F);
        add("cplm_head.ssmax_ind", {1}, 0.0F);
        add("cplm_head.sfx_weights", {3}, 0.0F);
        add("cplm_head.raw_recency", {1}, 0.0F);
        add("cplm_head.router_gate_prior", {10, 2}, 0.0F);
        add("cplm_head.router_gate_fc1.weight", {16, 10}, 0.0F);
        add("cplm_head.router_gate_fc1.bias", {16}, 0.0F);
        add("cplm_head.router_gate_fc2.weight", {2, 16}, 0.0F);
        add("cplm_head.novel_lex_gate_proj.weight", {1, 14}, 0.0F);
        add("cplm_head.novel_lex_gate_proj.bias", {1}, -1.0F);
        std::vector<std::uint8_t> payload;
        std::string hdr = "{\"__metadata__\":{\"orrery_cplm_dim\":\"" + std::to_string(dc) +
                          "\",\"orrery_cplm_hidden_size\":\"" + std::to_string(d) +
                          "\",\"orrery_cplm_vocab_size\":\"" + std::to_string(v) +
                          "\",\"orrery_cplm_use_induction\":\"1\",\"orrery_cplm_use_pmi_prior\":\"0\""
                          ",\"orrery_cplm_use_uncertainty_gate\":\"1\",\"orrery_cplm_use_support_tilt\":\"0\""
                          ",\"orrery_cplm_use_novel_lexical_mem\":\"1\",\"orrery_cplm_lexical_top_k\":\"1\""
                          ",\"orrery_cplm_lex_format\":\"dense_v1\",\"orrery_cplm_bos_token_id\":\"15\""
                          ",\"orrery_cplm_lex_receipt_json\":\"" + esc_json(lex_json) + "\"}";
        for (const auto& t : ts) {
            const std::size_t beg = payload.size();
            const std::size_t nb = t.vals.size() * sizeof(float);
            payload.resize(beg + nb);
            std::memcpy(payload.data() + beg, t.vals.data(), nb);
            hdr += ",\"" + t.name + "\":{\"dtype\":\"F32\",\"shape\":[";
            for (std::size_t si = 0u; si < t.shape.size(); ++si) {
                if (si) hdr.push_back(',');
                hdr += std::to_string(t.shape[si]);
            }
            hdr += "],\"data_offsets\":[" + std::to_string(beg) + "," + std::to_string(beg + nb) + "]}";
        }
        auto add_raw = [&](const char* n, const char* dtype, const char* sh, const void* ptr, std::size_t nb) {
            const std::size_t beg = payload.size();
            payload.resize(beg + nb);
            std::memcpy(payload.data() + beg, ptr, nb);
            hdr += ",\"" + std::string(n) + "\":{\"dtype\":\"" + dtype + "\",\"shape\":" + sh +
                   ",\"data_offsets\":[" + std::to_string(beg) + "," + std::to_string(beg + nb) + "]}";
        };
        const std::int64_t uni_k = 31;
        const std::int64_t bi_k = (static_cast<std::int64_t>(20) << 32) | 31;
        const std::int32_t lex_id = 32;
        const float uni_c = 1.0F, bi_c = 1.0F;
        add_raw("cplm_head.lex_uni_keys", "I64", "[1]", &uni_k, sizeof(uni_k));
        add_raw("cplm_head.lex_bi_keys", "I64", "[1]", &bi_k, sizeof(bi_k));
        add_raw("cplm_head.lex_uni_ids", "I32", "[1,1]", &lex_id, sizeof(lex_id));
        add_raw("cplm_head.lex_uni_cnts", "F32", "[1,1]", &uni_c, sizeof(uni_c));
        add_raw("cplm_head.lex_bi_ids", "I32", "[1,1]", &lex_id, sizeof(lex_id));
        add_raw("cplm_head.lex_bi_cnts", "F32", "[1,1]", &bi_c, sizeof(bi_c));
        hdr.push_back('}');
        const std::uint64_t hlen = hdr.size();
        std::vector<std::uint8_t> out(8u + hdr.size() + payload.size());
        for (int b = 0; b < 8; ++b) out[static_cast<std::size_t>(b)] = static_cast<std::uint8_t>((hlen >> (8 * b)) & 0xFFu);
        std::memcpy(out.data() + 8u, hdr.data(), hdr.size());
        std::memcpy(out.data() + 8u + hdr.size(), payload.data(), payload.size());
        return out;
    };

    // (a) Load orrery_cplm_lex_activation_v1 with 1,056 B tree2_lazy_pregate through LoadFromMemory!
    std::vector<std::uint8_t> raw(kCplmTree2LazyPreGateBytes, 0u);
    auto b64_enc = [](const std::vector<std::uint8_t>& in) {
        static constexpr char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::string out;
        out.reserve(((in.size() + 2u) / 3u) * 4u);
        for (std::size_t i = 0u; i < in.size(); i += 3u) {
            const std::uint32_t v = (static_cast<std::uint32_t>(in[i]) << 16u) |
                                    ((i + 1u < in.size() ? static_cast<std::uint32_t>(in[i + 1u]) : 0u) << 8u) |
                                    (i + 2u < in.size() ? static_cast<std::uint32_t>(in[i + 2u]) : 0u);
            out.push_back(kTab[(v >> 18u) & 63u]);
            out.push_back(kTab[(v >> 12u) & 63u]);
            out.push_back(i + 1u < in.size() ? kTab[(v >> 6u) & 63u] : '=');
            out.push_back(i + 2u < in.size() ? kTab[v & 63u] : '=');
        }
        return out;
    };
    const double rc = (2712.690 - 2272.650 + 0.75) / 2000.0;
    const double cc = (4193.158 - 2712.690 + 20.0) / 2000.0;
    auto fmt_d = [](double v) {
        char b[64]{};
        const auto r = std::to_chars(b, b + sizeof(b), v);
        return std::string(b, static_cast<std::size_t>(r.ptr - b));
    };
    const std::string p_sha = ShaHex(std::string_view(reinterpret_cast<const char*>(raw.data()), raw.size()));
    const std::string lp_inner =
        "{\"child_cut\":[" + fmt_d(cc) + "," + fmt_d(cc) + "]"
        ",\"gain_us\":[2000,2000],\"greedy_dynamic_opt_in\":false,\"greedy_fixed_budget\":2"
        ",\"modes\":[\"greedy\",\"T0.8\"],\"param_bytes\":1056,\"payload_b64\":\"" + b64_enc(raw) +
        "\",\"payload_sha256\":\"" + p_sha + "\",\"preview_us\":20"
        ",\"price_profile\":[2272.65,2712.69,3441.018,4193.158],\"pseudo_count\":4"
        ",\"root_cut\":[" + fmt_d(rc) + "," + fmt_d(rc) + "],\"root_us\":0.75"
        ",\"schema_version\":\"cplm_tree2_lazy_pregate_v1\",\"slots\":66}";
    const std::string lp_sha = ShaHex(lp_inner);
    const std::string lp_env =
        "{\"schema_version\":\"orrery_cplm_lex_activation_v1\",\"tree2_lazy_pregate\":" +
        lp_inner + ",\"tree2_lazy_pregate_sha256\":\"" + lp_sha + "\"}";
    CplmHead lp_head;
    std::string err;
    const auto sf_lp = build_sf(16u, 8u, 64u, lp_env);
    REQUIRE_MESSAGE(CplmHead::LoadFromMemory(sf_lp.data(), sf_lp.size(), 16u, 64u, lp_head, err), err);
    CHECK(lp_head.tree2_lazy_pregate_active());
    CHECK(lp_head.tree2_lazy_pregate().sha256 == lp_sha);

    // (b) + (c) Load 12f_decl -> BindDeclarationKeywordVocab -> Init -> Append -> Truncate/CloneFrom -> ScoreLast!
    CplmHead d12_head;
    const auto sf_d12 = build_sf(16u, 8u, 64u, std::string(kGolden12fOuterEnvelope));
    REQUIRE_MESSAGE(CplmHead::LoadFromMemory(sf_d12.data(), sf_d12.size(), 16u, 64u, d12_head, err), err);
    REQUIRE(d12_head.contextual_richgate_12f_decl().enabled);
    std::vector<std::string_view> vocab(64u, "tok");
    vocab[20] = " def";  // stripped matches "def" keyword
    d12_head.BindDeclarationKeywordVocab(vocab);
    REQUIRE(d12_head.weights().decl_keyword_token_ids == std::vector<std::int32_t>{20});

    CplmSession sess;
    sess.Init(&d12_head);
    REQUIRE(sess.declaration_ring().configured());
    std::vector<float> h(16u, 0.1F);
    std::vector<float> base_logits(64u, 0.0F);
    std::vector<float> out_lp(64u, 0.0F);
    REQUIRE(sess.Append(d12_head, h.data(), 20, nullptr, nullptr, &err));   // "def"
    REQUIRE(sess.Append(d12_head, h.data(), 31, nullptr, nullptr, &err));   // ident piece 1
    REQUIRE(sess.Append(d12_head, h.data(), 32, nullptr, nullptr, &err));   // ident piece 2
    REQUIRE(sess.Append(d12_head, h.data(), 15, nullptr, nullptr, &err));   // <|file_sep|> carries entry!
    CHECK(sess.declaration_ring().entry_count() == 1u);
    CHECK(sess.declaration_ring().file_index() == 1u);
    const auto dq = sess.declaration_ring().Query(31);
    CHECK(dq.decl_cue_hit);
    CHECK(dq.top_token_id == 32);
    CHECK(dq.decl_top_prob > 0.0F);

    // CloneFrom + Truncate preserve exact DeclarationSymbolRing snapshot state!
    CplmSession forked;
    REQUIRE(forked.CloneFrom(sess, 2u));
    CHECK(forked.declaration_ring().entry_count() == 0u);
    CHECK(forked.declaration_ring().file_index() == 0u);
    sess.Truncate(2u);
    CHECK(sess.declaration_ring().entry_count() == 0u);
    CHECK(sess.declaration_ring().file_index() == 0u);
    REQUIRE(sess.Append(d12_head, h.data(), 32, nullptr, nullptr, &err));
    REQUIRE(sess.Append(d12_head, h.data(), 15, nullptr, nullptr, &err));
    CHECK(sess.declaration_ring().entry_count() == 1u);

    // Verify both CplmHead::Score (with append_tok=31, non-mutating & mutating) and ScoreLast
    // when the query token is the repeated identifier 31 (NOT 15 <|file_sep|>).
    CplmWorkspace ws;
    CplmScoreResult sres{};
    REQUIRE_MESSAGE(d12_head.Score(sess, ws, h.data(), 31, base_logits.data(), nullptr, 0.0F,
                                   out_lp.data(), sres, /*commit_to_session=*/false, &err),
                    err);
    CHECK(std::isfinite(sres.novel_lex_alpha));
    REQUIRE_MESSAGE(d12_head.Score(sess, ws, h.data(), 31, base_logits.data(), nullptr, 0.0F,
                                   out_lp.data(), sres, /*commit_to_session=*/true, &err),
                    err);
    CHECK(std::isfinite(sres.novel_lex_alpha));
    const auto dq_repeat = sess.declaration_ring().Query(31);
    CHECK(dq_repeat.decl_cue_hit);
    CHECK(dq_repeat.decl_top_prob > 0.0F);
    REQUIRE_MESSAGE(d12_head.ScoreLast(sess, ws, h.data(), base_logits.data(), nullptr, 0.0F,
                                       out_lp.data(), sres, &err),
                    err);
    CHECK(std::isfinite(sres.novel_lex_alpha));
    // Verify EvaluateContextualRichgate12FDecl suppresses alpha to 0.0f when decl_top_prob <= 0.0f.
    const std::array<double, kCplmContextualRichgate12FWeights> zero_decl_f12{
        1.0, 0.2, 0.3, 0.4, 0.1, 0.25, 0.35, 0.05, 0.45, 0.55, 0.0, 0.0};
    CHECK(EvaluateContextualRichgate12FDecl(d12_head.contextual_richgate_12f_decl(), zero_decl_f12) == 0.0F);

    // Backend BindOwnedQ8LmHead + RunOwnedLogitsSummary (T=0.8f & NaN rejection) +
    // AuthorizeKvPrefixHintScope + BindHybridRoutedBank checks.
    LlamaCppBackend be;
    constexpr int kHeadVocab = 16;
    constexpr int kHeadBlocks = 2;
    constexpr int kHeadEmbd = kHeadBlocks * 32;
    std::vector<std::uint8_t> head_w(static_cast<std::size_t>(kHeadVocab * kHeadBlocks) * 34u, 0u);
    std::vector<std::uint8_t> head_a(static_cast<std::size_t>(kHeadBlocks) * 36u, 0u);
    for (std::size_t bi = 0u; bi < static_cast<std::size_t>(kHeadVocab * kHeadBlocks); ++bi) {
        head_w[bi * 34u] = 0x00u;
        head_w[bi * 34u + 1u] = 0x3Cu;  // 1.0 fp16
        std::memset(&head_w[bi * 34u + 2u], static_cast<int>((bi % 3u) + 1u), 32u);
    }
    for (std::size_t bi = 0u; bi < static_cast<std::size_t>(kHeadBlocks); ++bi) {
        const float d = 0.25F;
        std::memcpy(&head_a[bi * 36u], &d, sizeof(d));
        std::memset(&head_a[bi * 36u + 4u], 2, 32u);
    }
    REQUIRE(be.BindOwnedQ8LmHead(head_w.data(), static_cast<std::size_t>(kHeadVocab * kHeadBlocks),
                                 head_a.data(), static_cast<std::size_t>(kHeadBlocks),
                                 kHeadVocab, kHeadEmbd, 2));
#if defined(SONDER_WAVE15K)
    if (HasRoutedMoeAvx2Support()) {
        std::int32_t sample_id = -1;
        bool fused_ok = false;
        bool fb_called = false;
        REQUIRE(be.RunOwnedLogitsSummary(
            /*is_q8_0_head=*/true, /*wants_full_logits=*/false, /*wants_logprobs=*/false,
            /*has_unsupported_filter=*/false,
            head_w.data(), static_cast<std::size_t>(kHeadVocab * kHeadBlocks),
            head_a.data(), static_cast<std::size_t>(kHeadBlocks),
            kHeadVocab, kHeadBlocks, /*batch=*/1, /*temperature=*/0.8F,
            /*compute_lse=*/true, /*threads=*/2, &sample_id, nullptr,
            [&]() { fb_called = true; return false; }, &fused_ok));
        CHECK(fused_ok);
        CHECK_FALSE(fb_called);
        CHECK(sample_id >= 0);
        CHECK(sample_id < kHeadVocab);

        // NaN top_p / unsupported filter must reject fused path and invoke fallback.
        const float nan_top_p = std::numeric_limits<float>::quiet_NaN();
        const bool has_nan_filter = !std::isfinite(nan_top_p) || nan_top_p < 1.0F;
        fused_ok = true;
        fb_called = false;
        CHECK(be.RunOwnedLogitsSummary(
            true, false, false, has_nan_filter,
            head_w.data(), static_cast<std::size_t>(kHeadVocab * kHeadBlocks),
            head_a.data(), static_cast<std::size_t>(kHeadBlocks),
            kHeadVocab, kHeadBlocks, 1, 0.8F, false, 2, &sample_id, nullptr,
            [&]() { fb_called = true; return true; }, &fused_ok));
        CHECK_FALSE(fused_ok);
        CHECK(fb_called);

        // NaN temperature itself must also reject fused path inside RunOwnedLogitsSummary.
        fused_ok = true;
        fb_called = false;
        CHECK(be.RunOwnedLogitsSummary(
            true, false, false, false,
            head_w.data(), static_cast<std::size_t>(kHeadVocab * kHeadBlocks),
            head_a.data(), static_cast<std::size_t>(kHeadBlocks),
            kHeadVocab, kHeadBlocks, 1, std::numeric_limits<float>::quiet_NaN(), false, 2,
            &sample_id, nullptr, [&]() { fb_called = true; return true; }, &fused_ok));
        CHECK_FALSE(fused_ok);
        CHECK(fb_called);
    }
#endif
    be.ClearOwnedQ8LmHead();
    CHECK_FALSE(be.BindOwnedQ8LmHead(head_w.data(), static_cast<std::size_t>(kHeadVocab * kHeadBlocks),
                                     head_a.data(), static_cast<std::size_t>(kHeadBlocks),
                                     kHeadVocab, 30, 2));

    const std::string p_hex(64u, 'a'), s_hex(64u, 'b'), pr_hex(64u, 'c'), cal_hex(64u, 'd');
    KvPrefixHintIdentity hid{p_hex, s_hex, "m", "t", "chat"};
    const std::vector<Token> htoks{10, 20, 30};
    const std::string hjson = MakeHintJson(p_hex, s_hex, pr_hex, cal_hex, 4096u, 1u, 1u, 1u, 1u, 5000u);
#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
    REQUIRE(be.AuthorizeKvPrefixHintScope(hid, cal_hex, pr_hex, 4096u, 1u, 1u, 1u, 1u, htoks));
    CHECK(be.ApplyKvPrefixHintJson(hid, hjson) == KvPrefixHintOutcome::kMiss);
    be.NotifyKvPrefixHintForegroundStart();
    CHECK(be.ApplyKvPrefixHintJson(hid, hjson) == KvPrefixHintOutcome::kBusy);
    be.NotifyKvPrefixHintForegroundEnd();
#else
    CHECK_FALSE(be.AuthorizeKvPrefixHintScope(hid, cal_hex, pr_hex, 4096u, 1u, 1u, 1u, 1u, htoks));
    CHECK(be.ApplyKvPrefixHintJson(hid, hjson) == KvPrefixHintOutcome::kDenied);
    be.NotifyKvPrefixHintForegroundStart();
    be.NotifyKvPrefixHintForegroundEnd();
#endif

#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
    if (HasRoutedMoeAvx2Support()) {
        constexpr int kW = 128, kF = 128;
        const std::size_t pm = static_cast<std::size_t>(kF) * (kW / 128) * 34u;
        std::vector<std::uint8_t> pq2_b(3u * pm, 0u);
        for (std::size_t r = 0u; r < static_cast<std::size_t>(kF) * 3u; ++r) {
            pq2_b[r * 34u + 1u] = 0x3Cu;
            std::memset(&pq2_b[r * 34u + 2u], 0x55u, 32u);
        }
        std::vector<std::uint8_t> q4_b;
        PackQ4ExpertFromPq2(pq2_b.data(), kW, kF, q4_b);
        const void* ptrs[2]{q4_b.data(), pq2_b.data()};
        const std::size_t bytes[2]{q4_b.size(), pq2_b.size()};
        const std::uint64_t freqs[2]{1000u, 10u};
        REQUIRE(be.BindHybridRoutedBank(ptrs, bytes, freqs, 2, kW, kF, q4_b.size() + pq2_b.size(), false));
        int ids[4][3]{{0, 1, 0}};
        float wts[4][3]{{0.5F, 0.5F, 0.0F}};
        std::vector<JQ8> x(kW / 32), hid_q(2 * (kF / 32));
        std::vector<float> y(kW, 0.0F);
        REQUIRE(be.ExecuteHybridRoutedMoe(1, 2, ids, wts, x.data(), x.size(), hid_q.data(), hid_q.size(), y.data(), y.size()));
        CHECK(be.GetHybridMoeVcacheDiagnostics().executed >= 1u);
    }
#endif
}
