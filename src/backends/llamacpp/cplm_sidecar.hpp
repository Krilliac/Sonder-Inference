// Native C++ `<model>.gguf.cplm.safetensors` Copy-Pointer Language Model head (`S1` / Track C).
//
// Exact inference parity with Orrery `CPLMPointerHead` (`modeling_orrery.py`):
//   - Strict `safetensors` parser & validator (header size cap, overflow-safe byte-range & overlap
//     checks, dtype BF16/F16/F32, exact ranks/shapes, finiteness, metadata compatibility).
//   - Missing optional sidecar is a clean no-op; corrupt/incompatible present sidecar fails closed.
//   - `<|file_sep|>` (`bos_token_id`) intra-document boundary isolation.
//   - Exact split-half RoPE (full on symbol stream, trailing `ind_rope_dim` partial on induction stream).
//   - QK-RMSNorm + unit-weight RMSNorm sinks + Scalable-Softmax + length-calibrated induction sink +
//     1/2/3-gram exact suffix match bonuses + log-recency decay.
//   - Wave-7 10-feature uncertainty + pointer-margin gate (shift-invariant `z_lm = 0`).
//   - Optional PMI unigram log-prior + Output Embedding Centering + delta bias.
//   - Optional `support_tilt` (`12->1` support-partitioned log-odds tilt).
//   - Generation-stamped sparse `LogAddExp` vocabulary fusion (`O(|S_t|)` nonlinear log-adds).
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "cplm_sidecar_avx2_internal.hpp"

namespace sonder::backends::llamacpp {

inline constexpr std::size_t kMaxCplmHeaderBytes = 16u * 1024u * 1024u;  // 16 MiB JSON header cap
inline constexpr std::size_t kCplmNumGateFeatures = 10u;
inline constexpr std::size_t kCplmGateHiddenDim = 16u;
inline constexpr std::size_t kCplmSupportTiltFeatures = 12u;
inline constexpr std::size_t kCplmNovelLexGateFeatures = 14u;
inline constexpr std::size_t kCplmDirichletLexGateFeatures = 16u;
inline constexpr std::size_t kCplmH3SkipLexGateFeatures = 18u;
inline constexpr std::size_t kCplmMknCardLexGateFeatures = 14u;
inline constexpr std::size_t kCplmMknSkipCardLexGateFeatures = 15u;
inline constexpr std::size_t kCplmMknRichLexGateFeatures = 18u;
inline constexpr std::size_t kCplmMknSkipRichLexGateFeatures = 21u;
inline constexpr std::size_t kCplmMorphGateFeatures = 14u;
inline constexpr std::size_t kCplmContextualRichgateFeatures = 5u;
inline constexpr std::size_t kCplmContextualRichgateWeights = 6u;
inline constexpr std::size_t kCplmContextualRichgate10FFeatures = 9u;
inline constexpr std::size_t kCplmContextualRichgate10FWeights = 10u;
inline constexpr std::size_t kCplmContextualRichgate10FBytes = 112u;
inline constexpr std::string_view kCplmContextualRichgate10FSchema = "contextual_richgate_10f_noc3_v1";
inline constexpr std::size_t kCplmTree2DraftGateHeads = 2u;
inline constexpr std::size_t kCplmTree2DraftGateFeatures = 16u;
inline constexpr std::size_t kCplmTree2DraftGateBytes = 128u;
inline constexpr std::string_view kCplmTree2DraftGateSchema = "cplm_tree2_draft_gate_2x16_v1";
inline constexpr std::size_t kCplmTree2BudgetControllerWeights = 24u;
inline constexpr std::size_t kCplmTree2BudgetControllerBytes = 96u;
inline constexpr std::size_t kCplmTree2BudgetPrimaryFeatures = 9u;
inline constexpr std::size_t kCplmTree2BudgetSiblingFeatures = 3u;
inline constexpr std::string_view kCplmTree2BudgetControllerSchema = "cplm_tree2_budget_controller_v1";
inline constexpr float kCplmNovelLexPriorBias = -3.89182F;
inline constexpr float kCplmMorphPriorShift = -3.5F;
inline constexpr float kCplmLegacyRichgateCap = 0.70F;

// Wave-15H Track A (L4c) calibrated 6-feature contextual logistic lexical gate:
//   x = [base_novel_entropy, log1p(max(0, lex_max_prob)),
//        has_bigram_hit ? 1 : 0, has_skip_hit ? 1 : 0, pointer_seen_mass]
//   z = clamp(w[0] + sum_{j=1..5} w[j] * ((x[j-1] - mean[j-1]) / std[j-1]), -30, 30)
//   alpha = sigmoid(z)
// Zero extra disk/resident bytes on the OCSR14 lexical archive. When `enabled == false`,
// legacy fixed/learned scalar gating is preserved unchanged.
struct ContextualRichgate6F {
    bool enabled = false;
    std::array<float, kCplmContextualRichgateWeights> weights{};
    std::array<float, kCplmContextualRichgateFeatures> feature_mean{};
    std::array<float, kCplmContextualRichgateFeatures> feature_std{1.0F, 1.0F, 1.0F, 1.0F, 1.0F};
    std::string richgate_sha256;  // optional normalized lowercase 64-hex digest from receipt JSON
};

// Pure evaluator for ContextualRichgate6F (overflow/NaN/Inf-safe; returns value in [0, 1]).
// When `!gate.enabled`, returns `kCplmLegacyRichgateCap` (0.70).
[[nodiscard]] float EvaluateContextualRichgate6F(
    const ContextualRichgate6F& gate,
    float base_novel_entropy,
    float lex_max_prob,
    bool has_bigram_hit,
    bool has_skip_hit,
    float pointer_seen_mass) noexcept;

// Parses optional `"contextual_richgate_6f"` object (`schema_version == "contextual_richgate_6f_v1"`)
// from a lexical sidecar receipt JSON string.
//   - Missing key: sets `out_gate = {}` (`enabled = false`) and returns true.
//   - Present key: validates schema_version, finite weights[6], finite feature_mean[5], and
//     finite strictly-positive feature_std[5]; rejects malformed input fail-closed.
[[nodiscard]] bool ParseContextualRichgate6FFromReceiptJson(
    std::string_view json_text,
    ContextualRichgate6F& out_gate,
    std::string& err_out);

// Wave-21/22 (L6a_noC3) calibrated 10-feature contextual logistic lexical gate:
//   x = [base_novel_entropy, log1p(lex_max_prob), has_bigram_hit, has_skip_hit,
//        pointer_seen_mass, log1p_bigram_mass, log1p_skip_mass,
//        bigram_skip_agreement, base_top1_prob]
//   param_bytes = (10 + 9 + 9) * 4 = 112.
struct ContextualRichgate10FNoc3 {
    bool enabled = false;
    std::array<float, kCplmContextualRichgate10FWeights> weights{};
    std::array<float, kCplmContextualRichgate10FFeatures> feature_mean{};
    std::array<float, kCplmContextualRichgate10FFeatures> feature_std{
        1.0F, 1.0F, 1.0F, 1.0F, 1.0F, 1.0F, 1.0F, 1.0F, 1.0F};
    std::string richgate_sha256;  // optional normalized lowercase 64-hex digest from receipt JSON
};

[[nodiscard]] float EvaluateContextualRichgate10FNoc3(
    const ContextualRichgate10FNoc3& gate,
    float base_novel_entropy,
    float lex_max_prob,
    bool has_bigram_hit,
    bool has_skip_hit,
    float pointer_seen_mass,
    float log1p_bigram_mass,
    float log1p_skip_mass,
    float bigram_skip_agreement,
    float base_top1_prob) noexcept;

[[nodiscard]] bool ParseContextualRichgate10FNoc3FromReceiptJson(
    std::string_view json_text,
    ContextualRichgate10FNoc3& out_gate,
    std::string& err_out);

// Wave-15K Seam 1: validates optional `contextual_richgate_12f_decl` and
// `richgate_12f_decl_sha256` keys; rejects malformed/orphan digests and surfaces
// an explicit unsupported verdict when 12f_decl is present without ring activation.
[[nodiscard]] bool ValidateContextualRichgate12FDeclFromReceiptJson(
    std::string_view json_text,
    bool has_other_richgate,
    std::string& err_out);

// Wave-22 lane04 D2_routed 128-byte 2-head match-gated TREE2 draft gate.
// Strictly separate from target richgate (`ContextualRichgate6F`).
// Heads: [0] = "pointer", [1] = "lexical"; each row has 16 IEEE-754 float32 weights.
struct Tree2DraftGate {
    bool enabled = false;
    std::array<std::array<float, kCplmTree2DraftGateFeatures>, kCplmTree2DraftGateHeads> weights{};
    std::string sha256;  // optional normalized lowercase 64-hex digest from receipt JSON
};

// Allocation-free D2_routed proposal emitted from an immutable prefix snapshot.
struct Tree2DraftProposal {
    std::array<std::int32_t, 2> root_id{-1, -1};
    std::array<double, 2> root_weight{0.0, 0.0};
    std::array<std::int32_t, 2> child_id{-1, -1};
    std::array<double, 2> confidence{0.0, 0.0};
    double lex_top2_mass = 0.0;
    double entropy_top1_top2_rem = 0.0;
    double suffix_len_over_sqrt_lag = 0.0;
    double decl_cue = 0.0;
    bool routed_lexical_primary = false;
};

// Wave-24 lane04 positive B1..B4 verification price profile for the 96 B TREE2 budget controller.
struct Tree2BudgetPrices {
    double b1 = 1.0;
    double b2 = 1.310;
    double b3 = 1.627;
    double b4 = 1.962;

    [[nodiscard]] bool valid() const noexcept {
        return std::isfinite(b1) && b1 > 0.0 &&
               std::isfinite(b2) && b2 > 0.0 &&
               std::isfinite(b3) && b3 > 0.0 &&
               std::isfinite(b4) && b4 > 0.0;
    }
};

// Wave-24 lane04 96-byte (<24f) dynamic TREE2 budget controller.
// Weights [0..11]: greedy (T == 0) — 9 primary/child + 3 sibling logistic coefficients.
// Weights [12..23]: stochastic (T > 0) — 9 primary/child + 3 sibling logistic coefficients.
struct Tree2BudgetController {
    bool enabled = false;
    bool dynamic_greedy = false;
    std::array<float, kCplmTree2BudgetControllerWeights> weights{};
    Tree2BudgetPrices prices{};
    std::string payload_sha256;  // lowercase 64-hex SHA-256 of decoded 96-byte payload
    std::string sha256;          // optional lowercase 64-hex outer `tree2_budget_sha256`
};

// Per-prefix feature snapshot supplied to `SelectTree2SpeculativeBudget`.
struct Tree2BudgetFeatures {
    double pointer_match_prob = 0.0;
    double lexical_match_prob = 0.0;
    double primary_top_score = 0.0;
    double lex_top2_mass = 0.0;
    double entropy_top1_top2_rem = 0.0;
    double suffix_len_over_sqrt_lag = 0.0;
    double decl_cue = 0.0;
    double secondary_conf = 0.0;
    double other_raw_score = 0.0;
    bool has_primary = false;
    bool has_sibling = false;
    bool has_child = false;
};

// Parses optional `"cplm_tree2_budget_controller"` (`schema_version == "cplm_tree2_budget_controller_v1"`,
// `param_bytes == 96`, canonical 96-byte `payload_b64`, required lowercase 64-hex `payload_sha256`,
// 24 finite float32 weights, positive B1..B4 price profile, and outer `tree2_budget_sha256` verification
// when present). Fails closed on tampering, mismatch, or invalid schema/weights/prices.
[[nodiscard]] bool ParseTree2BudgetControllerFromReceiptJson(
    std::string_view json_text,
    Tree2BudgetController& out_ctrl,
    std::string& err_out);

// Selects speculative verification budget B in {1, 2, 3, 4}:
//   - Greedy (`temperature <= 0.0F`) defaults to `B = 2` when controller is active unless
//     `ctrl.dynamic_greedy` is explicitly enabled.
//   - Stochastic (`temperature > 0.0F`) scores B=1..4 using expected accepted token count
//     divided by normalized verification price (+ optional preview overhead ratio).
//   - Clamps safely against `remaining_max_tokens`, `context_room`, `kv_room`, and `scratch_seqs`
//     (B=3,4 require `scratch_seqs > 0`).
[[nodiscard]] int SelectTree2SpeculativeBudget(
    const Tree2BudgetController& ctrl,
    const Tree2BudgetFeatures& feats,
    float temperature,
    int remaining_max_tokens,
    int context_room,
    int kv_room,
    int scratch_seqs,
    double preview_overhead_ratio = 0.0) noexcept;

// Parses optional `"tree2_draft_gate"` object (`schema_version == "cplm_tree2_draft_gate_2x16_v1"`)
// and optional paired `"tree2_draft_sha256"` (64-hex) from a lexical sidecar receipt JSON string.
//   - Missing key (with no `"tree2_draft_sha256"`): sets `out_gate = {}` (`enabled = false`), returns true.
//   - Orphan `"tree2_draft_sha256"` without `"tree2_draft_gate"`, malformed hex, stale/forged outer
//     digest, missing outer digest inside `orrery_cplm_lex_activation_v1`, unknown `target_schema`,
//     wrong param_bytes, mismatched heads / canonical 16 feature_names, wrong shape, or non-finite
//     weights fail closed.
[[nodiscard]] bool ParseTree2DraftGateFromReceiptJson(
    std::string_view json_text,
    Tree2DraftGate& out_gate,
    std::string& err_out);

// RAII test hook: forces baseline scalar execution across all CPLM sidecar kernels on the
// calling thread (ProjectSymQK, ProjectIndQK, dots, vocab stats, fill, tilt, CSR lookup).
class ScopedForceCplmScalarForTest {
public:
    explicit ScopedForceCplmScalarForTest(bool force = true) noexcept;
    ~ScopedForceCplmScalarForTest() noexcept;
    ScopedForceCplmScalarForTest(const ScopedForceCplmScalarForTest&) = delete;
    ScopedForceCplmScalarForTest& operator=(const ScopedForceCplmScalarForTest&) = delete;

private:
    bool prev_ = false;
};

struct CplmConfig {
    std::size_t dim = 64;             // `d_c` (`orrery_cplm_dim`)
    std::size_t hidden_size = 0;      // `D`
    std::size_t vocab_size = 0;       // `V`
    std::size_t ind_rope_dim = 0;     // `max(2, (dim / 2) & ~1)` when `use_induction`
    std::size_t lexical_top_k = 32;   // `orrery_cplm_lexical_top_k`
    bool use_induction = false;
    bool use_pmi_prior = false;
    bool use_uncertainty_gate = false;
    bool use_support_tilt = false;
    bool use_novel_lexical_mem = false;
    bool use_dirichlet_backoff = false;
    bool use_mkn_backoff = false;        // Wave-13A MKN_U16 backoff (mutually exclusive with dirichlet).
    bool use_skip_bigram = false;        // Wave-13A 3rd skip-bigram CSR table (`dp_q >= 2` isolated).
    bool use_rich_lex_gate = false;      // Wave-13A rich lexical gate features (`18`/`21` widths).
    bool use_subword_morphology = false; // Wave-13A subword morphology stem CSR + causal cousin transfer.
    std::string lex_score_encoding = "raw_counts_v1";  // "raw_counts_v1" (or "count_v1"), "mkn_u16_v1", or "none".
    bool use_q8_pointer_keys = false;    // Opt-in 72 B/key/stream symmetric Q8_0 pointer ring (`dim % 32 == 0`).
    bool use_q8_projections = false;      // Wave-15B lane10 Q2 fused Q8_0 4-projection (`dim % 8 == 0 && D % 32 == 0`).
    bool use_stats_worker = false;        // Wave-15I Orphan #2: opt-in owned CplmStatsWorker for Score/ScoreLast.
    double rope_theta = 10000.0;
    float rms_norm_eps = 1.0e-6F;
    std::int32_t bos_token_id = -1;   // `< 0` disables `<|file_sep|>` doc resets
};

struct CplmCsrLexTable {
    std::uint32_t rows = 0u;
    std::uint32_t nnz = 0u;
    bool is_bigram = false;
    bool compact_u16_vocab = false;  // true when vocab_size <= 65536
    bool cnts_is_u16 = false;        // true when counts are lossless uint16_t in [1, 65535]
    bool is_mkn_u16 = false;         // true when cnts_u16 holds MKN_U16 codes (code 0 reserved)

    // Exactly one key representation is populated when rows > 0:
    //   !is_bigram &&  compact_u16_vocab -> keys_uni_u16 (2 B/row)
    //   !is_bigram && !compact_u16_vocab -> keys_uni_u32 (4 B/row)
    //    is_bigram &&  compact_u16_vocab -> prev_offsets (4 B/(V+1)) + cur_keys_u16 (2 B/row)
    //                                       (replaces keys_bi_u32, released with 0 capacity)
    //    is_bigram && !compact_u16_vocab -> keys_bi_u64  (8 B/row, (prev << 32) | cur)
    std::vector<std::uint16_t> keys_uni_u16;
    std::vector<std::uint32_t> keys_uni_u32;
    std::vector<std::uint32_t> keys_bi_u32;
    std::vector<std::uint64_t> keys_bi_u64;
    // O(1) prefix directory for compact bigram tables (is_bigram && compact_u16_vocab):
    std::vector<std::uint32_t> prev_offsets;  // length dir_vocab_size + 1 (128 KiB at V=32768)
    std::vector<std::uint16_t> cur_keys_u16;  // length rows (2 B/row)
    std::uint32_t dir_vocab_size = 0u;

    // Length rows + 1 when rows > 0 (4 B/row).
    std::vector<std::uint32_t> indptr;

    // Exactly one ids vector is populated when nnz > 0:
    //    compact_u16_vocab -> ids_u16 (2 B/nnz)
    //   !compact_u16_vocab -> ids_u32 (4 B/nnz)
    std::vector<std::uint16_t> ids_u16;
    std::vector<std::uint32_t> ids_u32;

    // Exactly one counts vector is populated when nnz > 0:
    //    cnts_is_u16 -> cnts_u16 (2 B/nnz)
    //   !cnts_is_u16 -> cnts_f32 (4 B/nnz)
    std::vector<std::uint16_t> cnts_u16;
    std::vector<float> cnts_f32;

    [[nodiscard]] bool empty() const noexcept { return rows == 0u; }

    [[nodiscard]] bool has_any_storage() const noexcept {
        return rows != 0u || nnz != 0u || dir_vocab_size != 0u || !indptr.empty() ||
               !keys_uni_u16.empty() || !keys_uni_u32.empty() ||
               !keys_bi_u32.empty() || !keys_bi_u64.empty() ||
               !prev_offsets.empty() || !cur_keys_u16.empty() ||
               !ids_u16.empty() || !ids_u32.empty() ||
               !cnts_u16.empty() || !cnts_f32.empty();
    }

    [[nodiscard]] std::size_t resident_bytes() const noexcept {
        return keys_uni_u16.size() * sizeof(std::uint16_t) +
               keys_uni_u32.size() * sizeof(std::uint32_t) +
               keys_bi_u32.size() * sizeof(std::uint32_t) +
               keys_bi_u64.size() * sizeof(std::uint64_t) +
               prev_offsets.size() * sizeof(std::uint32_t) +
               cur_keys_u16.size() * sizeof(std::uint16_t) +
               indptr.size() * sizeof(std::uint32_t) +
               ids_u16.size() * sizeof(std::uint16_t) +
               ids_u32.size() * sizeof(std::uint32_t) +
               cnts_u16.size() * sizeof(std::uint16_t) +
               cnts_f32.size() * sizeof(float);
    }

    [[nodiscard]] std::size_t resident_payload_bytes() const noexcept {
        return resident_bytes();
    }

    [[nodiscard]] std::size_t allocated_bytes() const noexcept {
        return keys_uni_u16.capacity() * sizeof(std::uint16_t) +
               keys_uni_u32.capacity() * sizeof(std::uint32_t) +
               keys_bi_u32.capacity() * sizeof(std::uint32_t) +
               keys_bi_u64.capacity() * sizeof(std::uint64_t) +
               prev_offsets.capacity() * sizeof(std::uint32_t) +
               cur_keys_u16.capacity() * sizeof(std::uint16_t) +
               indptr.capacity() * sizeof(std::uint32_t) +
               ids_u16.capacity() * sizeof(std::uint16_t) +
               ids_u32.capacity() * sizeof(std::uint32_t) +
               cnts_u16.capacity() * sizeof(std::uint16_t) +
               cnts_f32.capacity() * sizeof(float);
    }

    // Builds O(1) prefix directory (`prev_offsets[vocab_size + 1]` + `cur_keys_u16[rows]`) for
    // compact u16 bigram tables and releases `keys_bi_u32` (0 capacity). Returns false on invalid input.
    bool build_bigram_directory(std::uint32_t vocab_size) noexcept;

    // Exact row lookup using O(1) directory + AVX2 16-way u16 probe (or scalar lower_bound fallback).
    [[nodiscard]] bool find_row(std::int32_t prev_tok, std::int32_t cur_tok,
                                std::size_t& out_row, bool allow_avx2 = true) const noexcept;

    void clear() noexcept {
        rows = 0u;
        nnz = 0u;
        dir_vocab_size = 0u;
        is_bigram = false;
        compact_u16_vocab = false;
        cnts_is_u16 = false;
        is_mkn_u16 = false;
        std::vector<std::uint16_t>{}.swap(keys_uni_u16);
        std::vector<std::uint32_t>{}.swap(keys_uni_u32);
        std::vector<std::uint32_t>{}.swap(keys_bi_u32);
        std::vector<std::uint64_t>{}.swap(keys_bi_u64);
        std::vector<std::uint32_t>{}.swap(prev_offsets);
        std::vector<std::uint16_t>{}.swap(cur_keys_u16);
        std::vector<std::uint32_t>{}.swap(indptr);
        std::vector<std::uint16_t>{}.swap(ids_u16);
        std::vector<std::uint32_t>{}.swap(ids_u32);
        std::vector<std::uint16_t>{}.swap(cnts_u16);
        std::vector<float>{}.swap(cnts_f32);
    }
};

struct CplmWeights {
    // Symbol stream (always required)
    std::vector<float> q_sym_proj;      // [d_c, D]
    std::vector<float> k_sym_proj;      // [d_c, D]
    std::vector<float> q_sym_norm;      // [d_c]
    std::vector<float> k_sym_norm;      // [d_c]
    std::vector<float> w_copy_sym;      // [D]
    float copy_sym_bias = 0.0F;
    std::vector<float> k_sym_sink;      // [d_c]
    float sink_sym_bias = 0.0F;

    // Induction stream (required iff `use_induction`)
    std::vector<float> q_ind_proj;      // [d_c, D]
    std::vector<float> k_ind_proj;      // [d_c, D]
    std::vector<float> q_ind_norm;      // [d_c]
    std::vector<float> k_ind_norm;      // [d_c]
    std::vector<float> w_copy_ind;      // [D]
    float copy_ind_bias = 0.0F;
    std::vector<float> k_ind_sink;      // [d_c]
    float sink_ind_bias = 0.0F;
    float sink_ind_len_scale = 0.0F;
    float ssmax_ind = 0.0F;
    float sfx_weights[3]{};
    float raw_recency = 0.0F;

    // Uncertainty gate (required iff `use_uncertainty_gate`)
    std::vector<float> router_gate_prior;     // [10, 2] row-major
    std::vector<float> router_gate_fc1_w;     // [16, 10] row-major
    std::vector<float> router_gate_fc1_b;     // [16]
    std::vector<float> router_gate_fc2_w;     // [2, 16] row-major

    // PMI prior + output centering (required iff `use_pmi_prior`)
    std::vector<float> unigram_log_prior;     // [V]
    float prior_scale = 0.0F;
    std::vector<float> lm_delta_bias;         // [V]

    // Optional support tilt (required iff `use_support_tilt`)
    std::vector<float> support_tilt_w;        // [12] (from [1, 12])
    float support_tilt_b = 0.0F;              // scalar (from [1])

    // Optional disjoint exclusive novel-token lexical memory (required iff `use_novel_lexical_mem`).
    std::vector<float> novel_lex_gate_w;      // [14/15/16/18/21] matching Orrery cplm_novel_lex_gate_in_features
    float novel_lex_gate_b = 0.0F;            // scalar (from [1])
    float raw_dirichlet_tau = 0.0F;           // scalar (required iff `use_dirichlet_backoff`)
    float raw_count_gamma = 0.0F;             // scalar (required iff `use_dirichlet_backoff`)
    float raw_skip_tau = 0.0F;                // scalar (optional/required with skip+dirichlet or skip+mkn)
    float raw_beta_skip = 0.0F;               // scalar (optional/required with skip)
    // Native compact in-RAM CSR tables (always used by CplmHead::ScoreInternal).
    CplmCsrLexTable lex_uni_csr;
    CplmCsrLexTable lex_bi_csr;
    CplmCsrLexTable lex_skip_csr;
    // Optional subword morphology CSR (Wave-12 Lane 02 / Wave-13A Orrery parity).
    std::vector<std::int16_t> morph_stem_of_tok;  // [V], -1 = ineligible, else stem class id in [0, C)
    std::vector<std::uint16_t> morph_indptr;      // [C + 1], monotonic, indptr[0]==0, indptr[C]==members.size()
    std::vector<std::uint16_t> morph_members;     // [I], token ids < V matching stem_of_tok[id]==stem
    std::vector<float> morph_gate_w;              // [14] (NUM_GATE_FEATURES + 4)
    float morph_gate_b = 0.0F;                    // scalar
    // Legacy dense input vectors kept for backward-compatible BuildFromWeights callers and dense_v1 loads;
    // BuildFromWeights compacts them into lex_*_csr and clears/shrinks these to 0 bytes.
    std::vector<std::int64_t> lex_uni_keys;   // [M_uni], strictly sorted ascending
    std::vector<std::int32_t> lex_uni_ids;    // [M_uni * K_lex]
    std::vector<float> lex_uni_cnts;          // [M_uni * K_lex]
    std::vector<std::int64_t> lex_bi_keys;    // [M_bi], strictly sorted ascending
    std::vector<std::int32_t> lex_bi_ids;     // [M_bi * K_lex]
    std::vector<float> lex_bi_cnts;           // [M_bi * K_lex]
    // Optional Wave-15H L4c 6-feature contextual logistic lexical gate (disabled by default).
    ContextualRichgate6F contextual_richgate_6f{};
    // Optional Wave-21/22 L6a_noC3 10-feature contextual logistic lexical gate (mutually exclusive with 6f).
    ContextualRichgate10FNoc3 contextual_richgate_10f_noc3{};
    // Optional Wave-22 lane04 D2_routed 128-byte 2-head TREE2 draft gate (strictly separate from target gate).
    Tree2DraftGate tree2_draft_gate{};
    // Optional Wave-24 lane04 96-byte (<24f) dynamic TREE2 budget controller.
    Tree2BudgetController tree2_budget_controller{};
};

struct CplmScoreResult {
    float copy_gate = 0.0F;
    float log_w_lm0 = 0.0F;
    float log_w_sym = 0.0F;
    float log_w_ind = 0.0F;
    float log_w_gen = 0.0F;
    float log_z = 0.0F;
    float support_tilt_delta = 0.0F;
    float novel_lex_alpha = 0.0F;
    float dirichlet_lam_bi = 0.0F;
    float lse_base = 0.0F;
    std::size_t touched_vocab = 0;
    float lse_ind_all = 0.0F;
    float lse_sym_all = 0.0F;
    bool last_has_bigram_hit = false;
    bool last_has_skip_hit = false;
    bool last_used_contextual_richgate = false;
};

// Reusable scratch buffers for zero-allocation steady-state `CplmHead::Score`.
struct CplmWorkspace {
    std::vector<std::uint32_t> accum_gen;
    std::vector<float> accum_val;
    std::vector<std::int32_t> touched_ids;
    std::uint32_t cur_accum_gen = 0;

    std::vector<std::uint32_t> seen_gen;
    std::uint32_t cur_seen_gen = 0;

    // Pre-allocated generation-stamped flat scratch for zero-allocation subword morphology.
    std::vector<std::uint32_t> morph_stem_stamp;
    std::vector<std::size_t> morph_occ;
    std::vector<double> morph_wleft;
    std::vector<double> morph_shift;
    std::vector<double> morph_votes;
    std::vector<std::int32_t> morph_active_stems;
    std::uint32_t cur_morph_gen = 0;

    std::vector<float> sc_sym;
    std::vector<float> sc_ind;
    std::vector<float> la_sym;
    std::vector<float> la_ind;
    std::vector<float> log_dist;  // precomputed std::log(d) for d in [1, max_doc_len]
    std::vector<float> logits_buf;
    std::vector<float> q_sym;
    std::vector<float> k_sym;
    std::vector<float> q_ind;
    std::vector<float> k_ind;
    std::vector<CplmQ8ProjInputBlock> q8_proj_in;
    std::vector<float> q8_proj_out;

    void EnsureVocab(std::size_t vocab_size);
    void EnsureDim(std::size_t dim);
    void EnsureQ8Proj(std::size_t hidden_size, std::size_t dim, bool use_induction);
    void EnsureDocLen(std::size_t doc_len);
    void EnsureMorph(std::size_t num_stems);
    std::uint32_t NextAccumGen();
    std::uint32_t NextSeenGen();
    std::uint32_t NextMorphGen() noexcept;
};

class CplmHead;

// Persistent single-helper worker for Wave-14 lane07 2-thread overlapped CPLM scoring.
// Computes neural logit `logsumexp` + entropy stats on immutable `base_logits` concurrently
// while the calling thread projects queries and scans Q8_0 pointer keys.
// Release/acquire handshake guarantees zero mutation races and bit-exact 1T == 2T output.
class CplmStatsWorker {
public:
    CplmStatsWorker();
    ~CplmStatsWorker();
    CplmStatsWorker(const CplmStatsWorker&) = delete;
    CplmStatsWorker& operator=(const CplmStatsWorker&) = delete;

    void Begin(const float* logits, std::size_t vocab_size,
               const std::uint32_t* seen_gen, std::uint32_t cur_gen,
               bool use_avx2) noexcept;
    [[nodiscard]] detail::CplmVocabStatsRaw Finish() noexcept;

private:
    std::atomic<int> state_{0};  // 0=idle, 1=busy, 2=stop
    std::mutex mu_;
    std::condition_variable cv_;
    const float* logits_ = nullptr;
    std::size_t vocab_size_ = 0u;
    const std::uint32_t* seen_gen_ = nullptr;
    std::uint32_t cur_gen_ = 0u;
    bool use_avx2_ = true;
    detail::CplmVocabStatsRaw result_{};
    std::thread thread_;
};

class CplmSession {
public:
    void Init(const CplmHead* head);
    void Reset() noexcept;
    void Truncate(std::size_t new_len) noexcept;
    bool CloneFrom(const CplmSession& src, std::size_t prefix_len);
    void Reserve(std::size_t capacity);
    // Opt-in quantized Q8_0 pointer key storage (`72 B/key/stream` at `dim == 64`).
    // Fails closed (`false`) if session is non-empty or initialized with `dim % 32 != 0`.
    bool SetUseQ8PointerKeys(bool enabled) noexcept;

    [[nodiscard]] std::size_t size() const noexcept { return tokens_.size(); }
    [[nodiscard]] bool empty() const noexcept { return tokens_.empty(); }
    [[nodiscard]] bool use_q8_pointer_keys() const noexcept { return use_q8_pointer_keys_; }
    [[nodiscard]] std::size_t pointer_key_bytes() const noexcept {
        return use_q8_pointer_keys_
                   ? (k_sym_q8_.size() + k_ind_q8_.size()) * sizeof(CplmPointerBlockQ8_0)
                   : (k_sym_.size() + k_ind_.size()) * sizeof(float);
    }
    [[nodiscard]] std::size_t current_doc_start() const noexcept {
        return doc_starts_.empty() ? 0u : doc_starts_.back();
    }
    [[nodiscard]] std::int32_t current_doc_id() const noexcept {
        return doc_ids_.empty() ? 0 : doc_ids_.back();
    }
    [[nodiscard]] std::int32_t current_doc_pos() const noexcept {
        return doc_pos_.empty() ? 0 : doc_pos_.back();
    }
    [[nodiscard]] std::span<const std::int32_t> tokens() const noexcept { return tokens_; }
    [[nodiscard]] std::span<const std::int32_t> doc_ids() const noexcept { return doc_ids_; }
    [[nodiscard]] std::span<const std::int32_t> doc_pos() const noexcept { return doc_pos_; }
    [[nodiscard]] std::span<const float> k_sym() const noexcept { return k_sym_; }
    [[nodiscard]] std::span<const float> k_ind() const noexcept { return k_ind_; }
    [[nodiscard]] std::span<const CplmPointerBlockQ8_0> k_sym_q8() const noexcept { return k_sym_q8_; }
    [[nodiscard]] std::span<const CplmPointerBlockQ8_0> k_ind_q8() const noexcept { return k_ind_q8_; }

    // Appends one position using `head`. Optionally writes projected+RoPE'd `q_sym`/`q_ind`.
    // When `projection_ws` is provided, its preallocated Q8 projection scratch is reused.
    bool Append(const CplmHead& head, const float* h_normed, std::int32_t token_id,
                float* out_q_sym = nullptr, float* out_q_ind = nullptr,
                std::string* err_out = nullptr, CplmWorkspace* projection_ws = nullptr);

private:
    friend class CplmHead;

    std::size_t dim_ = 0;
    std::size_t blocks_per_key_ = 0;
    bool use_induction_ = false;
    bool use_q8_pointer_keys_ = false;
    std::int32_t bos_token_id_ = -1;
    std::vector<std::int32_t> tokens_;
    std::vector<std::int32_t> doc_ids_;
    std::vector<std::int32_t> doc_pos_;
    std::vector<std::size_t> doc_starts_;
    std::vector<float> k_sym_;  // [L, d_c] when `!use_q8_pointer_keys_`
    std::vector<float> k_ind_;  // [L, d_c] when `use_induction_ && !use_q8_pointer_keys_`
    std::vector<CplmPointerBlockQ8_0> k_sym_q8_;  // [L, d_c / 32] when `use_q8_pointer_keys_`
    std::vector<CplmPointerBlockQ8_0> k_ind_q8_;  // [L, d_c / 32] when `use_induction_ && use_q8_pointer_keys_`
    std::vector<CplmQ8ProjInputBlock> q8_proj_in_;
    std::vector<float> q8_proj_out_;
};

class CplmHead {
public:
    CplmHead();
    ~CplmHead();
    CplmHead(CplmHead&&) noexcept;
    CplmHead& operator=(CplmHead&&) noexcept;
    CplmHead(const CplmHead&) = delete;
    CplmHead& operator=(const CplmHead&) = delete;

    // Returns `<model_path>.cplm.safetensors` if it exists as a regular file, `nullopt` if absent.
    // On unexpected stat/type error (e.g. directory at sidecar path), returns `nullopt` and populates `err_out`.
    static std::optional<std::filesystem::path> DiscoverSidecarPath(
        const std::filesystem::path& model_path, std::string* err_out = nullptr);

    static bool LoadFromSafetensors(const std::filesystem::path& path,
                                    std::size_t expected_hidden_size,
                                    std::size_t expected_vocab_size,
                                    CplmHead& out_head,
                                    std::string& err_out);

    static bool LoadFromMemory(const void* data, std::size_t size,
                               std::size_t expected_hidden_size,
                               std::size_t expected_vocab_size,
                               CplmHead& out_head,
                               std::string& err_out);

    static bool BuildFromWeights(const CplmConfig& cfg, CplmWeights weights,
                                 CplmHead& out_head, std::string& err_out);

    [[nodiscard]] const CplmConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] const CplmWeights& weights() const noexcept { return w_; }
    [[nodiscard]] const std::string& lex_receipt_sha256() const noexcept { return lex_receipt_sha256_; }
    [[nodiscard]] const std::string& lex_format() const noexcept { return lex_format_; }
    [[nodiscard]] const ContextualRichgate6F& contextual_richgate_6f() const noexcept {
        return w_.contextual_richgate_6f;
    }
    [[nodiscard]] const ContextualRichgate10FNoc3& contextual_richgate_10f_noc3() const noexcept {
        return w_.contextual_richgate_10f_noc3;
    }
    [[nodiscard]] bool richgate_active() const noexcept {
        return w_.contextual_richgate_6f.enabled || w_.contextual_richgate_10f_noc3.enabled;
    }
    [[nodiscard]] std::string_view richgate_schema() const noexcept {
        if (w_.contextual_richgate_10f_noc3.enabled) {
            return kCplmContextualRichgate10FSchema;
        }
        return w_.contextual_richgate_6f.enabled ? std::string_view("contextual_richgate_6f_v1")
                                                 : std::string_view{};
    }
    [[nodiscard]] const std::string& richgate_sha256() const noexcept {
        return w_.contextual_richgate_10f_noc3.enabled ? w_.contextual_richgate_10f_noc3.richgate_sha256
                                                       : w_.contextual_richgate_6f.richgate_sha256;
    }
    [[nodiscard]] const Tree2DraftGate& tree2_draft_gate() const noexcept {
        return w_.tree2_draft_gate;
    }
    [[nodiscard]] bool tree2_draft_active() const noexcept {
        return w_.tree2_draft_gate.enabled;
    }
    [[nodiscard]] std::string_view tree2_draft_schema() const noexcept {
        return w_.tree2_draft_gate.enabled ? kCplmTree2DraftGateSchema : std::string_view{};
    }
    [[nodiscard]] const std::string& tree2_draft_sha256() const noexcept {
        return w_.tree2_draft_gate.sha256;
    }
    [[nodiscard]] const Tree2BudgetController& tree2_budget_controller() const noexcept {
        return w_.tree2_budget_controller;
    }
    [[nodiscard]] bool tree2_budget_active() const noexcept {
        return w_.tree2_budget_controller.enabled;
    }
    [[nodiscard]] std::string_view tree2_budget_schema() const noexcept {
        return w_.tree2_budget_controller.enabled ? kCplmTree2BudgetControllerSchema : std::string_view{};
    }
    [[nodiscard]] const std::string& tree2_budget_sha256() const noexcept {
        return w_.tree2_budget_controller.sha256;
    }
    // Allocation-free, immutable-snapshot D2_routed TREE2 draft proposer matching wave22/lane04 sidecar04.cpp.
    // Never mutates live pointer or KV state. Returns false when disabled or when prefix is empty.
    [[nodiscard]] bool ProposeTree2RoutedDraft(
        std::span<const std::int32_t> prefix_tokens,
        int max_children,
        std::int32_t eos_token_id,
        std::int32_t sep_token_id,
        Tree2DraftProposal& out_proposal) const noexcept;
    // Wave-15I Orphan #2: opt-in owned CplmStatsWorker for Score / ScoreLast.
    void SetUseStatsWorker(bool enabled);
    void ResetStatsWorker() noexcept;
    [[nodiscard]] bool use_stats_worker() const noexcept;
    [[nodiscard]] std::uint64_t stats_worker_calls() const noexcept;
    // Wave-15I Orphan #9: opt-in owned Ocsr14Decoder4T reused across .ocsr14 sidecar loads.
    void SetUseParallelOcsr14Decoder(bool enabled);
    void ResetOcsr14Decoder() noexcept;
    [[nodiscard]] bool use_parallel_ocsr14_decoder() const noexcept { return use_parallel_ocsr14_decoder_; }
    [[nodiscard]] std::uint64_t ocsr14_decoder_calls() const noexcept;
    [[nodiscard]] std::size_t LexicalResidentBytes() const noexcept;
    [[nodiscard]] std::size_t LexicalAllocatedBytes() const noexcept;
    // Wave-15B lane10 Q2 fused Q8_0 4-projection toggle (`[q_sym; k_sym; q_ind; k_ind]`).
    // Init-time configuration mutator: must not race concurrent session readers.
    // Returns false and disables Q8 on invalid shape, allocation failure, nonfinite weights,
    // or a block scale above FP16's finite maximum of 65504.
    // When `scale_rejected` is non-null, it is set true for the recoverable FP16 range failure.
    bool SetUseQ8Projections(bool enabled, bool* scale_rejected = nullptr) noexcept;
    [[nodiscard]] bool use_q8_projections() const noexcept { return use_q8_projections_; }
    [[nodiscard]] std::size_t q8_projection_bytes() const noexcept {
        return q8_proj_tiles_.size() * sizeof(CplmQ8ProjTile8);
    }
    [[nodiscard]] std::span<const float> inv_freq_sym() const noexcept { return inv_freq_sym_; }
    [[nodiscard]] std::span<const float> inv_freq_ind() const noexcept { return inv_freq_ind_; }
    [[nodiscard]] std::span<const float> k_sym_sink_normed() const noexcept { return k_sym_sink_normed_; }
    [[nodiscard]] std::span<const float> k_ind_sink_normed() const noexcept { return k_ind_sink_normed_; }

    // Projects `h_normed` into RoPE'd Q and K vectors for `doc_pos` (used by `CplmSession::Append`).
    void ProjectSymQK(const float* h_normed, std::int32_t doc_pos, float* out_q, float* out_k) const noexcept;
    void ProjectIndQK(const float* h_normed, std::int32_t doc_pos, float* out_q, float* out_k) const noexcept;
    // Projects all active Q/K streams in one pass (uses fused Q8_0 4-projection when enabled).
    void ProjectAllQK(const float* h_normed, std::int32_t doc_pos,
                      float* out_q_sym, float* out_k_sym,
                      float* out_q_ind, float* out_k_ind) const noexcept;
    // Zero-allocation overload using caller-preallocated Q8 projection scratch buffers.
    void ProjectAllQK(const float* h_normed, std::int32_t doc_pos,
                      float* out_q_sym, float* out_k_sym,
                      float* out_q_ind, float* out_k_ind,
                      CplmQ8ProjInputBlock* q8_in_scratch, std::size_t q8_in_cap,
                      float* q8_out_scratch, std::size_t q8_out_cap) const noexcept;

    // Computes normalized CPLM log-probabilities `[V]` and `copy_gate` scalar for step `t`.
    // When `commit_to_session == true` (default), appends `(h_normed, current_token_id)` into `session`
    // before scoring (causal: symbol stream sees `j <= t`, induction stream sees `j < t`).
    // When `commit_to_session == false`, does NOT mutate `session` (uses temporary single-step Q/K).
    // `lm_w_mean_opt` (length `D`) is required when `cfg.use_pmi_prior == true` unless `h_dot_w_mean_override` is used.
    bool Score(CplmSession& session, CplmWorkspace& ws, const float* h_normed,
               std::int32_t current_token_id, const float* base_logits,
               const float* lm_w_mean_opt, float softcap,
               float* out_log_probs, CplmScoreResult& out_result,
               bool commit_to_session = true, std::string* err_out = nullptr) const;

    // Opt-in 2-thread overlapped variant (Wave-14 lane07): when `helper != nullptr`,
    // overlaps neural vocab stats computation on immutable logits with query projection
    // and Q8_0 pointer scanning. Bit-exact parity with 1T `Score`.
    bool ScoreWithHelper(CplmSession& session, CplmWorkspace& ws, const float* h_normed,
                         std::int32_t current_token_id, const float* base_logits,
                         const float* lm_w_mean_opt, float softcap,
                         float* out_log_probs, CplmScoreResult& out_result,
                         CplmStatsWorker* helper,
                         bool commit_to_session = true, std::string* err_out = nullptr) const;

    // Computes normalized CPLM log-probabilities `[V]` for the LAST already-appended token in `session`.
    // Does not mutate `session`. Useful for batched/speculative verification.
    bool ScoreLast(const CplmSession& session, CplmWorkspace& ws, const float* h_normed,
                   const float* base_logits, const float* lm_w_mean_opt, float softcap,
                   float* out_log_probs, CplmScoreResult& out_result,
                   std::string* err_out = nullptr) const;

    bool ScoreLastWithHelper(const CplmSession& session, CplmWorkspace& ws, const float* h_normed,
                             const float* base_logits, const float* lm_w_mean_opt, float softcap,
                             float* out_log_probs, CplmScoreResult& out_result,
                             CplmStatsWorker* helper,
                             std::string* err_out = nullptr) const;

private:
    bool Finalize(std::string& err_out);
    bool ScoreInternal(const std::int32_t* tok_ptr, const float* k_sym_ptr, const float* k_ind_ptr,
                       const CplmPointerBlockQ8_0* k_sym_q8_ptr, const CplmPointerBlockQ8_0* k_ind_q8_ptr,
                       std::size_t doc_start, std::size_t doc_len, std::int32_t dp_q,
                       const float* q_sym, const float* q_ind,
                       CplmWorkspace& ws, const float* h_normed,
                       const float* base_logits, const float* lm_w_mean_opt, float softcap,
                       float* out_log_probs, CplmScoreResult& out_result,
                       std::string* err_out,
                       CplmStatsWorker* helper = nullptr,
                       bool helper_already_started = false,
                       const detail::CplmVocabStatsRaw* precomputed_stats = nullptr) const;

    struct HelperState;

    CplmConfig cfg_{};
    CplmWeights w_{};
    std::string lex_receipt_sha256_;
    std::string lex_format_ = "none";
    bool use_q8_projections_ = false;
    bool use_stats_worker_ = false;
    bool use_parallel_ocsr14_decoder_ = false;
    mutable std::unique_ptr<HelperState> helper_state_;
    std::vector<CplmQ8ProjTile8> q8_proj_tiles_;
    std::vector<float> inv_freq_sym_;       // [d_c / 2]
    std::vector<float> inv_freq_ind_;       // [ind_rope_dim / 2]
    std::vector<float> k_sym_sink_normed_;  // [d_c]
    std::vector<float> k_ind_sink_normed_;  // [d_c]
    float inv_sqrt_dim_ = 0.0F;
    float sfx_c1_ = 0.0F;
    float sfx_c2_ = 0.0F;
    float sfx_c3_ = 0.0F;
    float recency_coef_ = 0.0F;
    float ssmax_coef_ = 0.0F;
    float sink_len_coef_ = 0.0F;
    float ln_vocab_ = 1.0F;
};

// Public CPU helpers for opt-in `Q8_0` pointer key quantization and `VPSIGNB`/`VPMADDUBSW` scoring.
// Invariant: `CplmPointerBlockQ8_0::qs` codes MUST lie in `[-127, 127]` (never `-128`) so
// `VPSIGNB` + `VPMADDUBSW` remains strictly overflow-free (`2 * 127^2 = 32258 < 32767`).
[[nodiscard]] bool HasCplmPointerAvx2Support() noexcept;
void QuantizeCplmKeyFp32ToQ8_0(const float* src, std::size_t num_blocks32,
                               CplmPointerBlockQ8_0* dst, bool allow_avx2 = true) noexcept;
[[nodiscard]] float DotCplmKeyQ8_0(const CplmPointerBlockQ8_0* a, const CplmPointerBlockQ8_0* b,
                                    std::size_t num_blocks32, bool allow_avx2 = true) noexcept;
void PointerDotsCplmQ8_0(const float* q_fp32, const CplmPointerBlockQ8_0* keys, std::size_t n_keys,
                         std::size_t num_blocks32, float scale, float* out_scores,
                         bool allow_avx2 = true);

}  // namespace sonder::backends::llamacpp
