// Sonder Inference: offline simulator for the engine's MoE expert cache
// (phase P0 of the adaptive expert promotion design; bench/README.md
// "MoE expert cache: trace capture and offline simulator").
//
// The pinned llama.cpp keeps the most used host-resident MoE experts in device
// memory in a ClassLRU cache (src/llama-moe-cache.cpp at the pin in
// cmake/llamacpp-pin.json). When the environment variable
// LLAMA_MOE_CACHE_TRACE names a file, the engine writes the experts selected by
// every cache lookup to it. This module reads such a trace and replays it
// through a copy of the cache logic, so admission policies can be compared
// without a model, a GPU or an engine change:
//
//   - stock:    the engine's behaviour (every miss uploaded, or a fixed CPU share);
//   - adaptive: the proposed per-miss admission rule (margin and minimum CRF);
//   - oracle:   Belady's rule with knowledge of the future, as a reference;
//   - routing locality figures for the traced model.
//
// The trace reader and the ClassLRU replay are ported from llama.cpp's
// scripts/moe-cache-tune.py and src/llama-moe-cache.cpp (MIT, Copyright (c)
// 2023-2026 The ggml authors; see NOTICE and docs/LICENSE_REVIEW.md). The
// adaptive rule, the oracle, the locality figures and the verdict are SI's.
//
// Ownership and threading: every type here is a plain value (copyable,
// movable, no shared state). Functions are pure apart from load_*/run_* doing
// file and stream I/O; they are safe to call from several threads on distinct
// arguments. Nothing here runs on a decode path.
#pragma once

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "sonder/inference/error.hpp"

namespace sonder::inference::bench {

// ---------------------------------------------------------------------------
// Trace (engine format "MCT1", little endian)

// The four bytes every engine trace starts with.
inline constexpr std::string_view kMoeCacheTraceMagic = "MCT1";

// Limits checked before a trace is used. A trace is an untrusted file.
inline constexpr std::size_t kMaxMoeTraceFileBytes = std::size_t{1} << 30;
inline constexpr std::uint32_t kMaxMoeTraceLayers = 4096;
inline constexpr std::uint32_t kMaxMoeTraceExperts = 65536;
inline constexpr std::uint64_t kMaxMoeTraceLayerExperts = std::uint64_t{1} << 24;  // n_layer * n_expert
inline constexpr std::uint32_t kMaxMoeTraceTensors = 16;

// One group of layers that share an expert bank and one LRU on one device.
struct MoeTraceGroup {
    std::uint32_t device = 0;
    std::uint32_t n_expert = 0;
    std::vector<std::uint32_t> layers;
    double split = 1.0;      // this device's share of the cache budget
    double split_sum = 1.0;  // sum of the shares of all devices
    std::uint64_t host_bytes = 0;         // host expert bytes of this group
    std::uint64_t device_host_bytes = 0;  // host expert bytes of the whole device
    std::uint64_t alignment = 1;          // device buffer alignment
    std::vector<std::uint64_t> tensor_expert_bytes;  // bytes of one expert, per expert tensor

    // Bytes uploaded when one expert of this group enters the cache.
    [[nodiscard]] std::uint64_t expert_bytes() const noexcept;
};

// One cache lookup: the experts each token of a small batch selected in one
// layer. The ids live in MoeCacheTrace::ids, token after token, n_used each.
struct MoeTraceRecord {
    std::int32_t layer = 0;
    std::int32_t n_used = 0;
    std::uint64_t first_id = 0;
    std::uint32_t n_ids = 0;
};

struct MoeCacheTrace {
    std::uint32_t n_layer = 0;
    std::uint32_t n_expert_used = 0;
    std::vector<MoeTraceGroup> groups;
    std::vector<MoeTraceRecord> records;
    std::vector<std::int32_t> ids;

    void add_record(std::int32_t layer, std::int32_t n_used, const std::vector<std::int32_t>& record_ids);
    [[nodiscard]] std::span<const std::int32_t> ids_of(const MoeTraceRecord& record) const noexcept;
};

// Checks every invariant the simulator relies on (limits above, each layer in
// at most one group, every record in a traced layer, ids within the group's
// expert count, sizes that cannot overflow).
[[nodiscard]] Status validate_moe_cache_trace(const MoeCacheTrace& trace);

// Parses and validates the engine's trace bytes. Refuses anything that does
// not start with kMoeCacheTraceMagic or is truncated.
[[nodiscard]] Result<MoeCacheTrace> parse_moe_cache_trace(std::string_view bytes);
[[nodiscard]] Result<MoeCacheTrace> load_moe_cache_trace(const std::string& path);

// The engine's byte format for a trace (used for synthetic traces in tests).
[[nodiscard]] std::string serialize_moe_cache_trace(const MoeCacheTrace& trace);

// ---------------------------------------------------------------------------
// Admission rule (design section 4.2), a pure function of one miss

struct MoeAdmissionParams {
    double margin = 0.5;   // a miss must beat the victim's CRF by this fraction
    double min_crf = 1.5;  // and have at least this decayed use count
};

struct MoeAdmissionInput {
    float miss_crf = 1.0F;       // CRF of the miss after this use is counted (>= 1)
    float victim_crf = 0.0F;     // decayed CRF of the slot the miss would take
    bool victim_empty = false;   // that slot holds no expert
    bool cpu_slot_free = false;  // the CPU can compute this miss for every token that selected it
};

// true: upload the miss (evicting the victim); false: compute it on the CPU.
// Rule order: empty victim, no CPU slot, then the margin and minimum-CRF test.
// The design's forced-upload and upload-budget rules need run-time state a
// trace does not carry and are not part of the offline rule.
[[nodiscard]] bool moe_admit_upload(const MoeAdmissionInput& in, const MoeAdmissionParams& params) noexcept;

// ---------------------------------------------------------------------------
// Replay

enum class MoeSimPolicy {
    stock,     // the engine: every miss uploaded, or cpu_share of them on the CPU once full
    adaptive,  // moe_admit_upload decides per miss; CPU slots are allocated like share > 0
};

struct MoeSimConfig {
    std::uint64_t cache_mib = 0;  // --moe-cache-mib of the simulated run
    MoeSimPolicy policy = MoeSimPolicy::stock;
    double cpu_share = 0.0;       // stock only: the engine's --moe-cache-cpu-share, 0..1
    MoeAdmissionParams admission; // adaptive only
    std::uint64_t skip_tokens = 0;  // tokens replayed for cache state but not counted
};

struct MoeSimResult {
    std::uint64_t tokens = 0;             // counted tokens (after skip_tokens)
    std::uint64_t lookups = 0;            // counted lookups served by the cache
    std::uint64_t uncached_lookups = 0;   // counted lookups the simulated cache cannot serve
    std::uint64_t uncached_experts = 0;   // distinct experts of those lookups
    // Distinct experts per layer per lookup, the engine's basis. "small" is the
    // engine's "ubatch <= 8" class, the one decode falls in.
    std::uint64_t hits_small = 0;
    std::uint64_t misses_small = 0;
    std::uint64_t hits = 0;
    std::uint64_t misses = 0;
    std::uint64_t uploads = 0;         // misses uploaded into the cache
    std::uint64_t uploaded_bytes = 0;
    std::uint64_t cpu_misses = 0;      // misses computed on the CPU
    std::vector<std::uint32_t> group_slots;  // cache slots per trace group (0: not cached)

    [[nodiscard]] std::optional<double> hit_rate_small() const noexcept;
    [[nodiscard]] std::optional<double> hit_rate() const noexcept;
    [[nodiscard]] double uploaded_bytes_per_token() const noexcept;
    [[nodiscard]] double cpu_misses_per_token() const noexcept;
};

[[nodiscard]] Result<MoeSimResult> simulate_moe_cache(const MoeCacheTrace& trace, const MoeSimConfig& config);

// Reference run with knowledge of the future: on a miss with the cache full it
// evicts the resident whose next use is farthest away, and leaves the miss out
// when the miss itself is used later than every resident (counted as a CPU
// miss). lookahead_tokens > 0 limits how far ahead it can see (about that many
// tokens); 0 sees the whole trace. Belady's rule is optimal for one access at
// a time; with several experts per lookup it is a close reference for the hit
// rate, not a proven bound. It uses the stock slot count (no CPU slots).
[[nodiscard]] Result<MoeSimResult> simulate_moe_cache_oracle(const MoeCacheTrace& trace, std::uint64_t cache_mib,
                                                             std::uint64_t skip_tokens = 0,
                                                             std::uint64_t lookahead_tokens = 0);

// ---------------------------------------------------------------------------
// Routing locality of the traced model

struct MoeLocalityConfig {
    std::uint64_t skip_tokens = 0;
    std::uint32_t segment_tokens = 16;  // segment length for segment_coverage, >= 2
};

// Both figures are SI's own definitions, motivated by the local routing
// consistency measures of arXiv 2505.16056; they are not that paper's metrics.
struct MoeRoutingLocality {
    // Share of a token's selected experts that the previous token selected in
    // the same layer, over all layers. nullopt without two tokens in a layer.
    std::optional<double> adjacent_reuse;
    std::uint64_t adjacent_selections = 0;
    // Per layer and per run of segment_tokens tokens: the share of expert
    // selections that fall on the segment's segment_set_size most selected
    // experts (twice the experts per token, at most the layer's expert count).
    // It is the hit rate of the best fixed set of that size for the segment.
    // nullopt when no layer has a complete segment.
    std::optional<double> segment_coverage;
    std::uint64_t segments = 0;
    std::uint32_t segment_tokens = 0;
    std::uint32_t segment_set_size = 0;
};

[[nodiscard]] Result<MoeRoutingLocality> measure_moe_routing_locality(const MoeCacheTrace& trace,
                                                                      const MoeLocalityConfig& config = {});

// ---------------------------------------------------------------------------
// P0 sweep and go/no-go verdict (design section 7.1)

inline constexpr double kMoeSweepMargins[] = {0.0, 0.25, 0.5, 1.0};
inline constexpr double kMoeSweepMinCrfs[] = {1.0, 1.5, 2.0};
// A setting passes on a trace when it cuts uploaded bytes per token by at
// least this many percent at an equal or higher hit rate than stock.
inline constexpr std::uint64_t kMoeGateUploadCutPercent = 20;
inline constexpr std::size_t kMoeGateMinTraces = 2;      // of the design's three prompt classes
inline constexpr std::size_t kMoeGatePromptClasses = 3;

struct MoeAnalysisConfig {
    std::uint64_t cache_mib = 0;
    std::uint64_t skip_tokens = 0;
    std::optional<double> fixed_share;       // also replay stock with this CPU share
    std::uint64_t oracle_lookahead_tokens = 0;
    std::uint32_t segment_tokens = 16;
};

struct MoeSweepRow {
    MoeAdmissionParams admission;
    MoeSimResult result;
    bool passes_gate = false;  // against the same trace's stock run
};

struct MoeTraceReport {
    std::string name;
    std::uint32_t n_layer = 0;
    std::uint32_t n_expert_used = 0;
    std::uint32_t max_n_expert = 0;
    MoeSimResult stock;
    std::optional<MoeSimResult> fixed_share;
    double fixed_share_value = 0.0;
    std::vector<MoeSweepRow> sweep;  // kMoeSweepMargins x kMoeSweepMinCrfs, margin-major
    MoeSimResult oracle;
    MoeRoutingLocality locality;
};

// The gate for one setting on one trace (kMoeGateUploadCutPercent, hit rate on the
// engine's small-batch basis). False when stock uploads nothing or either run
// has no small-batch lookups.
[[nodiscard]] bool moe_setting_passes_gate(const MoeSimResult& stock, const MoeSimResult& candidate) noexcept;

[[nodiscard]] Result<MoeTraceReport> analyze_moe_cache_trace(std::string name, const MoeCacheTrace& trace,
                                                             const MoeAnalysisConfig& config);

enum class MoeGoNoGo {
    go,            // one setting passes the gate on at least kMoeGateMinTraces traces
    no_go,         // no setting does, and the prompt classes not given could not change that
    insufficient,  // fewer than kMoeGateMinTraces traces, or fewer than kMoeGatePromptClasses and the
                   // missing ones could still bring the best setting to kMoeGateMinTraces
};

[[nodiscard]] const char* to_string(MoeGoNoGo decision) noexcept;

struct MoeVerdict {
    MoeGoNoGo decision = MoeGoNoGo::insufficient;
    std::size_t traces = 0;
    // The setting that passes on the most traces (first in sweep order on a
    // tie); nullopt when no setting passes anywhere.
    std::optional<MoeAdmissionParams> best;
    std::size_t best_passes = 0;
    std::string reason;
};

// All reports must come from analyze_moe_cache_trace (same sweep grid).
[[nodiscard]] MoeVerdict moe_p0_verdict(std::span<const MoeTraceReport> reports);

[[nodiscard]] std::string render_moe_cache_sim_report(std::span<const MoeTraceReport> reports,
                                                      const MoeVerdict& verdict);

// The sonder-moe-cache-sim command line. Exit codes: 0 analysis printed
// (whatever the verdict), 1 a trace could not be read or replayed, 2 usage.
[[nodiscard]] std::string render_moe_cache_sim_help();
int run_moe_cache_sim_cli(const std::vector<std::string>& args, std::ostream& out, std::ostream& err);

}  // namespace sonder::inference::bench
