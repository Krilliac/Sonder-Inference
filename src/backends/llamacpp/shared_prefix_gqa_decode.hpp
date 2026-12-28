// L2-Tiled Shared-Prefix Multi-Agent GQA KV-Read Decode Fusion (`blood.cpp` / `Hydragen`)
// + Block-Scaled `Q8_0` & Orthogonal Walsh-Hadamard `KVarN-Q8_0` Shared-Prefix Tile Scans.
//
// Pairs with `prefix_coalescer.hpp` (which coalesces cold multi-agent prefill via
// `llama_memory_seq_cp`):
//   1. `SharedPrefixDecodePlanner` clusters active `attention_only` decoding slots
//      sharing a common committed token prefix `>= min_shared_prefix_tokens` (and matching
//      physical unified-KV cell lineage when `require_physical_kv_sharing=true`) into
//      contiguous shared-prefix decode groups for cache-warm `llama_batch` ordering, tracks
//      planned/coalescable shared-prefix KV-token reads (`kv_token_reads_saved`), and exposes
//      lock-free stats via `LlamaCppBackend::GetSharedPrefixDecodeStats()`. Note that `llama_decode`
//      still runs upstream `ggml` per-sequence attention until custom-op kernel wiring.
//   2. `ExecuteSharedPrefixGqaDecodeBf16` / `ExecuteSharedPrefixGqaDecodeQ8_0` are
//      standalone CPU L2-tiled GQA attention kernels that read each `[0, shared_len)` KV tile
//      ONCE across all `N * (H_q / H_kv)` agent queries simultaneously, accumulate exact FP32
//      online-softmax `(m, l, o)` state, and fuse each agent's private `[shared_len, shared_len + suffix_len_i)`
//      divergent suffix via exact log-sum-exp rescaling.
//   3. `QuantizeSharedKvBf16ToQ8_0(..., /*apply_hadamard32=*/true)` implements `KVarN`
//      orthogonal 32-point Fast Walsh-Hadamard pre-rotation on shared-prefix K & V:
//      queries rotate once before the tile scan and shared-prefix outputs inverse-rotate
//      once after the tile scan (zero per-token FWHT inside the hot KV loop!), smoothing
//      channel outliers while cutting shared-KV memory bandwidth an extra `1.88x`.
#pragma once

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <limits>
#include <mutex>
#include <span>
#include <thread>
#include <vector>

#include "batch_scheduler.hpp"
#include "shared_prefix_gqa_decode_avx2_internal.hpp"
#include "sonder/backends/llamacpp/llamacpp_backend.h"
#include "sonder/inference/model_architecture.hpp"

struct ggml_context;
struct ggml_tensor;

namespace sonder::backends::llamacpp {

// ---- Low-level IEEE BF16 & Block-32 Q8_0 / FWHT-32 Helpers ----

[[nodiscard]] inline float Bf16ToFp32(std::uint16_t b) noexcept {
    return std::bit_cast<float>(static_cast<std::uint32_t>(b) << 16u);
}

[[nodiscard]] inline std::uint16_t Fp32ToBf16Rne(float f) noexcept {
    std::uint32_t u = std::bit_cast<std::uint32_t>(f);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<std::uint16_t>((u >> 16u) | 0x0040u);  // quiet NaN
    }
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return static_cast<std::uint16_t>(u >> 16u);
}

// In-place normalized orthogonal 32-point Fast Walsh-Hadamard Transform:
//   y = (1 / sqrt(32)) * H_32 * x, satisfying H^T = H and H * H = I_32.
// No-op if `data == nullptr`, `head_dim == 0`, or `head_dim % 32 != 0`.
void ApplyNormalizedFwht32InPlace(float* data, std::size_t head_dim, bool allow_avx2 = true) noexcept;

// Quantizes BF16 shared-prefix KV `[num_kv_heads, shared_len, head_dim]`
// (`head_dim` must be a multiple of 32) into `SharedKvBlockQ8_0` tiles.
// When `apply_hadamard32` is true, applies orthogonal 32-point FWHT prior to Q8_0
// quantization (`KVarN` outlier smoothing). Safe against NaN/Inf and size_t overflow.
void QuantizeSharedKvBf16ToQ8_0(const std::uint16_t* src_bf16,
                                std::size_t num_kv_heads,
                                std::size_t shared_len,
                                std::size_t head_dim,
                                SharedKvBlockQ8_0* dst_blocks,
                                bool apply_hadamard32 = false,
                                bool allow_avx2 = true) noexcept;

// Reports whether runtime CPU + OS context support AVX2 + FMA (`OSXSAVE` + YMM XCR0 + AVX2 + FMA).
[[nodiscard]] bool HasSharedPrefixAvx2FmaSupport() noexcept;

// Reports whether runtime CPU + OS context also support F16C (required for hardware FP16 `Q4_0` scales).
[[nodiscard]] bool HasSharedPrefixAvx2FmaF16cSupport() noexcept;

// Scalar bit-level IEEE binary16 <-> FP32 conversion (RNE rounding, zero UB).
[[nodiscard]] float Fp16ToFp32(std::uint16_t h) noexcept;
[[nodiscard]] std::uint16_t Fp32ToFp16Rne(float f) noexcept;

// Orthogonal `FIR-Had32` 128-D transform `T = (I4 x H32) S P` (forward) or `T^T = P^T S (I4 x H32)` (inverse).
// When `use_fir_interleave` is false, computes plain `(I4 x H32)`. No-op on null pointers.
void ApplyFirHad32Transform128(const float* src128, float* dst128, bool inverse,
                               bool use_fir_interleave = true, bool allow_avx2 = true) noexcept;

// Quantizes BF16 shared-prefix KV `[num_kv_heads, shared_len, head_dim]` into 18-byte ggml `Q4_0` blocks.
// `alpha == 0.0F` selects blockwise SSE-minimizing clipping from `{1.0F, 0.94F, 0.88F}`.
// When `use_fir_interleave` is true, requires `apply_hadamard32 == true` and `head_dim == 128`.
void QuantizeSharedKvBf16ToQ4_0(const std::uint16_t* src_bf16,
                                std::size_t num_kv_heads,
                                std::size_t shared_len,
                                std::size_t head_dim,
                                SharedKvBlockQ4_0* dst_blocks,
                                bool apply_hadamard32 = true,
                                bool use_fir_interleave = true,
                                float alpha = 0.0F,
                                bool allow_avx2 = true) noexcept;

// ---- Reusable Lightweight Worker Pool for Multi-Head GQA Execution ----

class GqaDecodeThreadPool {
public:
    explicit GqaDecodeThreadPool(std::size_t num_threads = 1);
    // Test-injectable constructor: invokes `before_spawn(worker_idx)` before creating each worker
    // thread (`0 <= worker_idx < num_threads - 1`) to deterministically test partial startup failure
    // cleanup without `std::terminate`.
    GqaDecodeThreadPool(std::size_t num_threads, const std::function<void(std::size_t)>& before_spawn);
    ~GqaDecodeThreadPool();

    GqaDecodeThreadPool(const GqaDecodeThreadPool&) = delete;
    GqaDecodeThreadPool& operator=(const GqaDecodeThreadPool&) = delete;

    [[nodiscard]] std::size_t num_threads() const noexcept { return workers_.size() + 1u; }

    // Executes `fn(task_idx)` for `task_idx` in `[0, num_tasks)`. Thread-safe across concurrent callers
    // and drains active workers cleanly even if `fn` throws.
    void ParallelFor(std::size_t num_tasks, const std::function<void(std::size_t)>& fn);

private:
    void WorkerLoop(std::size_t worker_id);

    std::mutex dispatch_mu_;
    std::mutex mu_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    std::vector<std::thread> workers_;
    const std::function<void(std::size_t)>* current_fn_ = nullptr;
    std::size_t num_tasks_ = 0;
    std::atomic<std::size_t> next_task_{0};
    std::size_t active_workers_ = 0;
    std::uint64_t generation_ = 0;
    std::mutex err_mu_;
    std::exception_ptr first_exception_{};
    bool stop_ = false;
};

// ---- GQA Geometry & Kernel Entrypoints ----

struct SharedPrefixGqaGeometry {
    std::size_t num_agents = 0;     // N >= 1
    std::size_t num_q_heads = 0;    // H_q >= 1, divisible by H_kv
    std::size_t num_kv_heads = 0;   // H_kv >= 1
    std::size_t head_dim = 0;       // D >= 1 (multiple of 32 required for Q8_0 / KVarN)
    std::size_t shared_len = 0;     // S_pre >= 0
    std::size_t tile_tokens = 256;  // L2 tile size (default 256 tokens = 128 KiB BF16 K+V @ 4 KV x 128D)
};

// ---- 2D (H_kv x Split-K) Deterministic Online-Softmax Plan & Partitioning ----

struct SplitKRange {
    std::size_t begin = 0;
    std::size_t count = 0;
};

struct SplitKPlan {
    SharedPrefixGqaGeometry geom{};
    std::size_t groups = 0;
    std::size_t rows = 0;
    std::size_t splits = 1;
    std::size_t tasks = 0;
    std::size_t scalar_pitch = 0;
    std::size_t vector_pitch = 0;
    std::size_t floats = 0;
    bool borrow_fp32 = false;
};

// Plans a 2D (H_kv x S) shared-prefix partition with at least one full tile and >= 256 tokens
// per split (falls back to S = 1 when `threads <= num_kv_heads` or `shared_len < 512`).
[[nodiscard]] bool MakeSplitKPlan(const SharedPrefixGqaGeometry& geom,
                                  std::size_t threads,
                                  bool borrow_fp32,
                                  SplitKPlan& out) noexcept;

// Returns the disjoint shared-prefix token span `[begin, begin + count)` for `split in [0, p.splits)`.
[[nodiscard]] SplitKRange PartitionSplitK(const SplitKPlan& p, std::size_t split) noexcept;

// Deterministically merges online-softmax partial `(mb, lb, ub)` into `(m, l, u)`.
void MergeOnlineSoftmaxRow(float& m, float& l, float* u,
                           float mb, float lb, const float* ub,
                           std::size_t dim) noexcept;

// Computes exact KV cache bytes read across one layer for telemetry/benchmark verification (0 on overflow).
[[nodiscard]] std::size_t ComputeUncoalescedKvBytesBf16(const SharedPrefixGqaGeometry& geom,
                                                        std::span<const std::size_t> suffix_lens) noexcept;

[[nodiscard]] std::size_t ComputeFusedKvBytesBf16(const SharedPrefixGqaGeometry& geom,
                                                  std::span<const std::size_t> suffix_lens) noexcept;

[[nodiscard]] std::size_t ComputeFusedKvBytesQ8_0(const SharedPrefixGqaGeometry& geom,
                                                  std::span<const std::size_t> suffix_lens) noexcept;

[[nodiscard]] std::size_t ComputeFusedKvBytesQ4_0(const SharedPrefixGqaGeometry& geom,
                                                  std::span<const std::size_t> suffix_lens) noexcept;

// Baseline uncoalesced tiled Flash-Decode: each agent sweeps `[0, shared_len)` + `[0, suffix_len_i)`
// independently (`N` redundant reads of `k_shared_bf16` / `v_shared_bf16`) in ONE thread-pool dispatch.
bool ExecuteUncoalescedGqaDecodeBf16(const SharedPrefixGqaGeometry& geom,
                                     const std::uint16_t* q_agents_bf16,
                                     const std::uint16_t* k_shared_bf16,
                                     const std::uint16_t* v_shared_bf16,
                                     std::span<const std::uint16_t* const> k_suffix_per_agent,
                                     std::span<const std::uint16_t* const> v_suffix_per_agent,
                                     std::span<const std::size_t> suffix_lens,
                                     std::uint16_t* out_bf16,
                                     float* out_fp32 = nullptr,
                                     GqaDecodeThreadPool* pool = nullptr,
                                     bool allow_avx2 = true) noexcept;

// Equal-dispatch uncoalesced distinct-slot DRAM baseline: each agent `i` sweeps its own physical
// `[0, shared_len)` KV buffer `k_shared_per_agent[i]` / `v_shared_per_agent[i]` + private suffix
// inside ONE thread-pool dispatch across KV heads (eliminating `N`x condvar dispatch overhead so
// benchmarks measure pure KV memory-traffic savings).
bool ExecuteUncoalescedGqaDecodePerAgentBf16(const SharedPrefixGqaGeometry& geom,
                                             const std::uint16_t* q_agents_bf16,
                                             std::span<const std::uint16_t* const> k_shared_per_agent,
                                             std::span<const std::uint16_t* const> v_shared_per_agent,
                                             std::span<const std::uint16_t* const> k_suffix_per_agent,
                                             std::span<const std::uint16_t* const> v_suffix_per_agent,
                                             std::span<const std::size_t> suffix_lens,
                                             std::uint16_t* out_bf16,
                                             float* out_fp32 = nullptr,
                                             GqaDecodeThreadPool* pool = nullptr,
                                             bool allow_avx2 = true) noexcept;

// Standalone CPU L2-tiled single-read shared-prefix multi-agent BF16 GQA decode (`blood.cpp` / `Hydragen`).
// Reads each `[t0, t1)` tile of `k_shared_bf16` / `v_shared_bf16` ONCE across all `N * (H_q / H_kv)`
// queries simultaneously, then merges per-agent BF16 divergent suffixes via exact online softmax `(m, l, o)`.
bool ExecuteSharedPrefixGqaDecodeBf16(const SharedPrefixGqaGeometry& geom,
                                      const std::uint16_t* q_agents_bf16,
                                      const std::uint16_t* k_shared_bf16,
                                      const std::uint16_t* v_shared_bf16,
                                      std::span<const std::uint16_t* const> k_suffix_per_agent,
                                      std::span<const std::uint16_t* const> v_suffix_per_agent,
                                      std::span<const std::size_t> suffix_lens,
                                      std::uint16_t* out_bf16,
                                      float* out_fp32 = nullptr,
                                      GqaDecodeThreadPool* pool = nullptr,
                                      bool allow_avx2 = true) noexcept;

// Standalone CPU L2-tiled single-read shared-prefix multi-agent `Q8_0` / `KVarN-Q8_0` GQA decode.
bool ExecuteSharedPrefixGqaDecodeQ8_0(const SharedPrefixGqaGeometry& geom,
                                      const std::uint16_t* q_agents_bf16,
                                      const SharedKvBlockQ8_0* k_shared_q8,
                                      const SharedKvBlockQ8_0* v_shared_q8,
                                      std::span<const std::uint16_t* const> k_suffix_per_agent,
                                      std::span<const std::uint16_t* const> v_suffix_per_agent,
                                      std::span<const std::size_t> suffix_lens,
                                      std::uint16_t* out_bf16,
                                      float* out_fp32 = nullptr,
                                      bool hadamard32_rotated = false,
                                      GqaDecodeThreadPool* pool = nullptr,
                                      bool allow_avx2 = true) noexcept;

// Standalone CPU L2-tiled single-read shared-prefix multi-agent `FIR-Had32-Q4_0` / `Had32-Q4_0` GQA decode.
// Reads each `[t0, t1)` tile of 18-byte ggml `Q4_0` K/V (`45 MiB` logical K+V @ 20L x 4KV x 4096 x 128D)
// ONCE across all `N * (H_q / H_kv)` queries simultaneously, inverse-transforms `T^T` once per partial
// numerator, and resumes on raw BF16 private suffixes via exact online softmax `(m, l, o)`.
// Supports full 2D `(H_kv x Split-K)` multi-threading.
bool ExecuteSharedPrefixGqaDecodeQ4_0(const SharedPrefixGqaGeometry& geom,
                                      const std::uint16_t* q_agents_bf16,
                                      const SharedKvBlockQ4_0* k_shared_q4,
                                      const SharedKvBlockQ4_0* v_shared_q4,
                                      std::span<const std::uint16_t* const> k_suffix_per_agent,
                                      std::span<const std::uint16_t* const> v_suffix_per_agent,
                                      std::span<const std::size_t> suffix_lens,
                                      std::uint16_t* out_bf16,
                                      float* out_fp32 = nullptr,
                                      bool hadamard32_rotated = true,
                                      bool fir_interleave = true,
                                      GqaDecodeThreadPool* pool = nullptr,
                                      bool allow_avx2 = true) noexcept;

// ---- Continuous-Batching Decode Shared-Prefix Coalescer (pairs with `PrefixCoalescer`) ----

struct SharedPrefixDecodePlannerConfig {
    bool enabled = true;
    sonder::inference::ModelArchitecture architecture =
        sonder::inference::ModelArchitecture::attention_only;
    bool has_valid_checkpoint = false;
    std::size_t min_shared_prefix_tokens = kDefaultMinCoalescePrefixTokens;
    std::size_t swa_window_tokens = 0;  // 0 = full global causal attention; >0 = bypass if kv_pos > swa_window
    std::uint64_t kv_bytes_per_token = 0;  // physical KV bytes per token for planned vs executed byte accounting
};

struct DecodeSlotPrefixView {
    std::size_t slot_index = 0;
    std::span<const Token> committed_tokens;
    std::size_t kv_pos = 0;
    // When `require_physical_kv_sharing` is true (live `LlamaCppBackend`), slots only coalesce
    // when they share a non-zero `physical_kv_lineage` established by `llama_memory_seq_cp`,
    // capped to `physical_shared_kv_len` (preventing false telemetry on disjoint KV cells).
    bool require_physical_kv_sharing = false;
    std::uint64_t physical_kv_lineage = 0;
    std::size_t physical_shared_kv_len = 0;
};

struct SharedPrefixDecodeGroup {
    std::vector<std::size_t> slot_indices;
    std::size_t shared_prefix_len = 0;
    std::vector<std::size_t> suffix_lens;
    std::uint64_t kv_token_reads_uncoalesced = 0;
    std::uint64_t kv_token_reads_fused = 0;
    std::uint64_t kv_token_reads_saved = 0;
};

struct SharedPrefixDecodeStepPlan {
    std::vector<SharedPrefixDecodeGroup> groups;
    std::uint64_t fused_groups = 0;
    std::uint64_t fused_agents = 0;
    std::uint64_t kv_token_reads_uncoalesced = 0;
    std::uint64_t kv_token_reads_fused = 0;
    std::uint64_t kv_token_reads_saved = 0;
};

class SharedPrefixDecodePlanner {
public:
    explicit SharedPrefixDecodePlanner(SharedPrefixDecodePlannerConfig cfg = {}) noexcept : config_(cfg) {}

    void Configure(SharedPrefixDecodePlannerConfig cfg) noexcept {
        config_ = cfg;
        stats_ = {};
    }

    void Reset() noexcept { stats_ = {}; }

    [[nodiscard]] const SharedPrefixDecodePlannerConfig& config() const noexcept { return config_; }
    [[nodiscard]] SharedPrefixDecodeStats stats() const noexcept { return stats_; }

    [[nodiscard]] bool IsEnabled() const noexcept {
        const bool arch_ok =
            (config_.architecture == sonder::inference::ModelArchitecture::attention_only) ||
            config_.has_valid_checkpoint;
        return config_.enabled && arch_ok && config_.min_shared_prefix_tokens > 0u;
    }

    // Clusters active `kDecode` slots sharing `>= min_shared_prefix_tokens` into disjoint groups
    // and reorders `planned_items` so sibling decode items pack contiguously for L2-resident
    // shared-prefix execution (leaving prefill items and inter-group arrival order preserved).
    [[nodiscard]] SharedPrefixDecodeStepPlan PlanStep(std::span<const DecodeSlotPrefixView> decode_views,
                                                      std::vector<PlannedBatchItem>& planned_items) const;

    // Commits telemetry after a successful decode step (`rc == 0`).
    // `kernel_executed` is false when `llama_decode` ran upstream per-sequence attention (accounting
    // planned/coalescable savings only) and true when a single-read fused GQA kernel physically elided
    // the shared-prefix KV reads.
    void CommitStep(const SharedPrefixDecodeStepPlan& step_plan, bool kernel_executed = false) noexcept {
        if (step_plan.fused_groups == 0u || step_plan.kv_token_reads_saved == 0u) {
            stats_.active_coalesced_agents = 0u;
            return;
        }
        ++stats_.fused_decode_steps;
        stats_.fused_decode_groups += step_plan.fused_groups;
        stats_.active_coalesced_agents = step_plan.fused_agents;
        stats_.peak_coalesced_agents = std::max(stats_.peak_coalesced_agents, step_plan.fused_agents);
        stats_.cumulative_coalesced_agent_steps += step_plan.fused_agents;
        stats_.kv_token_reads_saved += step_plan.kv_token_reads_saved;
        const std::uint64_t step_saved_bytes =
            (config_.kv_bytes_per_token > 0u &&
             step_plan.kv_token_reads_saved > (std::numeric_limits<std::uint64_t>::max() / config_.kv_bytes_per_token))
                ? std::numeric_limits<std::uint64_t>::max()
                : (step_plan.kv_token_reads_saved * config_.kv_bytes_per_token);
        stats_.planned_saved_kv_bytes =
            (stats_.planned_saved_kv_bytes > std::numeric_limits<std::uint64_t>::max() - step_saved_bytes)
                ? std::numeric_limits<std::uint64_t>::max()
                : (stats_.planned_saved_kv_bytes + step_saved_bytes);
        if (kernel_executed) {
            stats_.executed_kv_token_reads_saved += step_plan.kv_token_reads_saved;
            stats_.executed_saved_kv_bytes =
                (stats_.executed_saved_kv_bytes > std::numeric_limits<std::uint64_t>::max() - step_saved_bytes)
                    ? std::numeric_limits<std::uint64_t>::max()
                    : (stats_.executed_saved_kv_bytes + step_saved_bytes);
        }
    }

    // Commits a decode step using exact callback-measured executed savings from live `llama_decode`
    // (`ggml_custom_4d` hook invoked per layer), keeping planned and executed counters strictly separate.
    void CommitStepExecuted(const SharedPrefixDecodeStepPlan& step_plan,
                            std::uint64_t executed_saved_reads,
                            std::uint64_t executed_saved_bytes) noexcept {
        if (step_plan.fused_groups == 0u || step_plan.kv_token_reads_saved == 0u) {
            stats_.active_coalesced_agents = 0u;
            return;
        }
        ++stats_.fused_decode_steps;
        stats_.fused_decode_groups += step_plan.fused_groups;
        stats_.active_coalesced_agents = step_plan.fused_agents;
        stats_.peak_coalesced_agents = std::max(stats_.peak_coalesced_agents, step_plan.fused_agents);
        stats_.cumulative_coalesced_agent_steps += step_plan.fused_agents;
        stats_.kv_token_reads_saved += step_plan.kv_token_reads_saved;
        const std::uint64_t planned_bytes =
            (config_.kv_bytes_per_token > 0u &&
             step_plan.kv_token_reads_saved > (std::numeric_limits<std::uint64_t>::max() / config_.kv_bytes_per_token))
                ? std::numeric_limits<std::uint64_t>::max()
                : (step_plan.kv_token_reads_saved * config_.kv_bytes_per_token);
        stats_.planned_saved_kv_bytes =
            (stats_.planned_saved_kv_bytes > std::numeric_limits<std::uint64_t>::max() - planned_bytes)
                ? std::numeric_limits<std::uint64_t>::max()
                : (stats_.planned_saved_kv_bytes + planned_bytes);
        stats_.executed_kv_token_reads_saved =
            (stats_.executed_kv_token_reads_saved > std::numeric_limits<std::uint64_t>::max() - executed_saved_reads)
                ? std::numeric_limits<std::uint64_t>::max()
                : (stats_.executed_kv_token_reads_saved + executed_saved_reads);
        stats_.executed_saved_kv_bytes =
            (stats_.executed_saved_kv_bytes > std::numeric_limits<std::uint64_t>::max() - executed_saved_bytes)
                ? std::numeric_limits<std::uint64_t>::max()
                : (stats_.executed_saved_kv_bytes + executed_saved_bytes);
    }

    // Clears instantaneous `active_coalesced_agents` gauge when a non-coalesced decode step runs or
    // when active decoding drains to idle, while preserving cumulative step/byte counters.
    void ClearActiveStep() noexcept { stats_.active_coalesced_agents = 0u; }

private:
    SharedPrefixDecodePlannerConfig config_{};
    SharedPrefixDecodeStats stats_{};
};

// Tracks unified-KV `llama_memory_seq_cp` physical prefix-sharing lineage across slots
// so `SharedPrefixDecodePlanner` only coalesces slots that still share physical KV cells,
// and clears/clamps lineage whenever `ResetAllSlots()` or an `exclusive_task` (`GenerateSingleLocked`)
// mutates one or all slots outside `BatchWorkerLoop::admit_request`.
class SlotSharedKvLineageTable {
public:
    void Resize(std::size_t num_slots) {
        lineage_.assign(num_slots, 0u);
        shared_len_.assign(num_slots, 0u);
        next_lineage_ = 1u;
    }

    [[nodiscard]] std::size_t size() const noexcept { return lineage_.size(); }

    void ClearAll() noexcept {
        std::fill(lineage_.begin(), lineage_.end(), 0u);
        std::fill(shared_len_.begin(), shared_len_.end(), 0u);
    }

    void ClearSlot(std::size_t idx) noexcept {
        if (idx < lineage_.size()) {
            lineage_[idx] = 0u;
            shared_len_[idx] = 0u;
        }
    }

    void ClampSlot(std::size_t idx, std::size_t keep_len) noexcept {
        if (idx >= lineage_.size()) {
            return;
        }
        if (keep_len == 0u || lineage_[idx] == 0u) {
            lineage_[idx] = 0u;
            shared_len_[idx] = 0u;
        } else {
            shared_len_[idx] = std::min(shared_len_[idx], keep_len);
        }
    }

    void LinkClone(std::size_t src_idx, std::size_t dst_idx, std::size_t shared_len) noexcept {
        if (src_idx >= lineage_.size() || dst_idx >= lineage_.size() || src_idx == dst_idx || shared_len == 0u) {
            return;
        }
        // Clear any prior lineage on `dst_idx` first (its KV was wiped prior to `seq_cp`).
        ClearSlot(dst_idx);
        const std::uint64_t src_lid = lineage_[src_idx];
        bool src_has_live_peers = false;
        if (src_lid != 0u) {
            for (std::size_t i = 0; i < lineage_.size(); ++i) {
                if (i != src_idx && i != dst_idx && lineage_[i] == src_lid) {
                    src_has_live_peers = true;
                    break;
                }
            }
        }
        if (!src_has_live_peers) {
            // Either `src_idx` had no lineage yet or was the sole surviving member of an older
            // lineage: mint a fresh lineage anchored at the exact newly cloned `[0, shared_len)`.
            const std::uint64_t lid = next_lineage_++;
            lineage_[src_idx] = lid;
            shared_len_[src_idx] = shared_len;
            lineage_[dst_idx] = lid;
            shared_len_[dst_idx] = shared_len;
            return;
        }
        // `src_idx` already shares `src_lid` with one or more peer slots `[0, shared_len_[src_idx])`.
        // Any tokens in `[shared_len_[src_idx], shared_len)` were decoded independently by `src_idx`
        // into private KV cells NOT shared with those older peers, so bound the group's common
        // physical prefix conservatively by `min(shared_len_[src_idx], shared_len)` (never `max`!).
        lineage_[dst_idx] = src_lid;
        shared_len_[dst_idx] = std::min(shared_len_[src_idx], shared_len);
    }

    void OnExclusiveTaskCompleted(std::size_t touched_slot,
                                  bool wiped_all_slots,
                                  std::span<const std::size_t> surviving_slot_lens) noexcept {
        if (wiped_all_slots) {
            ClearAll();
            return;
        }
        ClearSlot(touched_slot);
        const std::size_t n = std::min(lineage_.size(), surviving_slot_lens.size());
        for (std::size_t i = 0; i < n; ++i) {
            if (i == touched_slot) {
                continue;
            }
            ClampSlot(i, surviving_slot_lens[i]);
        }
    }

    [[nodiscard]] std::uint64_t lineage(std::size_t idx) const noexcept {
        return (idx < lineage_.size()) ? lineage_[idx] : 0u;
    }

    [[nodiscard]] std::size_t shared_len(std::size_t idx) const noexcept {
        return (idx < shared_len_.size()) ? shared_len_[idx] : 0u;
    }

private:
    std::vector<std::uint64_t> lineage_;
    std::vector<std::size_t> shared_len_;
    std::uint64_t next_lineage_ = 1u;
};

// ---- Opt-In CPU `ggml_custom_4d` Shared-Prefix GQA Execution Hook (Priority 4 / Track C) ----

struct SharedPrefixCustom4dOpState {
    SharedPrefixGqaGeometry geom{};
    std::span<const std::uint16_t* const> k_suffix_per_agent{};
    std::span<const std::uint16_t* const> v_suffix_per_agent{};
    std::span<const std::size_t> suffix_lens{};
    bool allow_avx2 = true;
    GqaDecodeThreadPool* pool = nullptr;
    // Output receipts populated strictly when the `ggml_custom_4d` callback actually executes.
    bool executed = false;
    bool ok = false;
    std::uint64_t kv_bytes_uncoalesced = 0;
    std::uint64_t kv_bytes_fused = 0;
    std::uint64_t executed_saved_kv_bytes = 0;
};

// Builds a CPU `ggml_custom_4d` node (`args = {q_agents, k_shared, v_shared}`) that executes
// single-read shared-prefix BF16 GQA attention into an F32 or BF16 output tensor of shape
// `[head_dim, num_q_heads, num_agents, 1]`. Returns `nullptr` (fail-closed) on invalid geometry,
// non-BF16/non-contiguous inputs, or unverified `seq_cp` lineage when provided.
[[nodiscard]] ggml_tensor* BuildSharedPrefixGqaCustom4dOp(
    ggml_context* ctx,
    ggml_tensor* q_agents_bf16,
    ggml_tensor* k_shared_bf16,
    ggml_tensor* v_shared_bf16,
    SharedPrefixCustom4dOpState& state,
    const SlotSharedKvLineageTable* lineage_table = nullptr,
    std::span<const std::size_t> slot_indices = {},
    bool output_fp32 = false) noexcept;

struct SharedPrefixCustom4dExecutionResult {
    bool ok = false;
    bool hook_executed = false;
    std::uint64_t planned_saved_kv_bytes = 0;
    std::uint64_t executed_saved_kv_bytes = 0;
    std::uint64_t kv_bytes_uncoalesced = 0;
    std::uint64_t kv_bytes_fused = 0;
};

// Executes a standalone `ggml_cgraph` containing `BuildSharedPrefixGqaCustom4dOp` on CPU
// via `ggml_graph_compute_with_ctx`, tracking `planned_saved_kv_bytes` and
// `executed_saved_kv_bytes` separately so unexecuted plans never masquerade as executed savings.
[[nodiscard]] SharedPrefixCustom4dExecutionResult ExecuteSharedPrefixGqaCustom4dGraph(
    const SharedPrefixGqaGeometry& geom,
    const std::uint16_t* q_agents_bf16,
    const std::uint16_t* k_shared_bf16,
    const std::uint16_t* v_shared_bf16,
    std::span<const std::uint16_t* const> k_suffix_per_agent,
    std::span<const std::uint16_t* const> v_suffix_per_agent,
    std::span<const std::size_t> suffix_lens,
    std::uint16_t* out_bf16,
    float* out_fp32 = nullptr,
    const SlotSharedKvLineageTable* lineage_table = nullptr,
    std::span<const std::size_t> slot_indices = {},
    bool enable_hook = true,
    bool allow_avx2 = true,
    GqaDecodeThreadPool* pool = nullptr) noexcept;

// ---- Wave-15 lane03 A3: Zero-Repack Native-ggml 34-Byte `block_q8_0` 2D (Hkv x Split-K) Shared-Prefix GQA ----

struct GgmlQ8KvView {
    const std::uint8_t* data = nullptr;
    std::uint64_t bytes = 0;
    std::uint64_t nb1 = 0;
    std::uint64_t nb2 = 0;
    std::uint64_t nb3 = 0;
    int cells = 0;
    int slices = 1;
};

struct GgmlQ8CellList {
    const std::int32_t* ids = nullptr;
    int count = 0;
};

struct GgmlQ8SharedPrefixBatch {
    int n_agents = 0;                         // 1..16
    float scale = 1.0F;
    const float* query = nullptr;             // [n_agents][16][128]
    GgmlQ8KvView k;
    GgmlQ8KvView v;
    GgmlQ8CellList prefix;
    GgmlQ8CellList suffix[kGgmlQ8MaxAgents]{};
    float* output = nullptr;                  // [n_agents][16][128]
    float* trace = nullptr;                   // optional [n_agents][16][trace_stride]
    int trace_stride = 0;
    int slice = 0;
};

struct GgmlQ8SharedPrefixWorkspace {
    GgmlQ8ScanRow partial[kGgmlQ8MaxSplit][kGgmlQ8NumHkv][kGgmlQ8MaxRows];
    // Avoid expanding a 288 KiB aggregate initializer in every caller on MSVC.
    GgmlQ8SharedPrefixWorkspace() noexcept {
        for (auto& split : partial)
            for (auto& head : split)
                for (auto& row : head) row = {};
    }
};

// Runtime CPUID+OSXSAVE+XGETBV check for AVX2+FMA+F16C (with default RNE rounding, FTZ/DAZ off).
[[nodiscard]] bool HasGgmlQ8Avx2FmaF16cSupport() noexcept;

// Executes zero-repack native-ggml 34-byte `block_q8_0` shared-prefix GQA (`head_dim=128, Hq=16, Hkv=4`).
// Consumes arbitrary non-overlapping `nb1`/`nb2` strides directly with physical `seq_cp` cell gather,
// exact accumulator-domain `Q8_1` query packing, non-saturating `VPMADDUBSW` dot, and 2D (Hkv x Split-K)
// online-softmax reduction. Fails closed (`false`) on invalid views, overlaps, or out-of-range cell IDs.
bool ExecuteSharedPrefixGqaDecodeGgmlQ8_0(const GgmlQ8SharedPrefixBatch& batch,
                                          GgmlQ8SharedPrefixWorkspace& workspace,
                                          GqaDecodeThreadPool* pool = nullptr,
                                          int max_threads = 8,
                                          bool allow_avx2 = true) noexcept;

// Native Q4 uses the same borrowed view geometry and caller-owned workspace as Q8.
// Calls are synchronous; callers serialize access to the workspace. No ownership transfer.
using GgmlQ4KvView = GgmlQ8KvView;
using GgmlQ4CellList = GgmlQ8CellList;
using GgmlQ4SharedPrefixBatch = GgmlQ8SharedPrefixBatch;
using GgmlQ4SharedPrefixWorkspace = GgmlQ8SharedPrefixWorkspace;

// Raw-basis 18-byte GGML Q4_0 K AND V, Hq=16/Hkv=4/D=128; never FIR/Hadamard.
// Query packing follows ggml's native Q8_0 CPU traits. Scratch stays in the caller workspace
// and bounded task stacks; the scan allocates no heap memory and never repacks KV.
bool ExecuteSharedPrefixGqaDecodeGgmlQ4_0(const GgmlQ4SharedPrefixBatch& batch,
                                          GgmlQ4SharedPrefixWorkspace& workspace,
                                          GqaDecodeThreadPool* pool = nullptr,
                                          int max_threads = 8,
                                          bool allow_avx2 = true) noexcept;

// ---- Live `llama_decode` CPU Shared-Prefix FlashAttention Hook (Patch 0009) ----

struct LiveSharedPrefixFaGroupHint {
    std::size_t tok_start = 0;            // First token index in `llama_batch`
    std::size_t num_agents = 0;           // Contiguous sibling decode tokens (>= 2)
    std::size_t verified_shared_len = 0;  // Capped by `SlotSharedKvLineageTable` (`seq_cp` physical KV)
};

struct LiveSharedPrefixFaLayerState {
    struct LiveSharedPrefixFaHookState* owner = nullptr;
    float kq_scale = 1.0F;
    int layer_idx = -1;
    bool executed = false;
    bool ok = false;
    std::uint64_t executed_saved_kv_reads = 0;
    std::uint64_t executed_saved_kv_bytes = 0;
};

struct LiveSharedPrefixFaHookState {
    std::size_t batch_n_tokens = 0;
    std::vector<LiveSharedPrefixFaGroupHint> groups;
    bool allow_avx2 = true;
    bool enable_q4_native = false;  // Native raw-basis 18-byte Q4_0 K/V; separate from FIR Q4.
    bool enable_q8_native = false;  // Opt-in native ggml Q8_0 (34-B block_q8_0) callback handling.
    GqaDecodeThreadPool* pool = nullptr;
    // Deque guarantees stable element addresses across per-layer `emplace_back` until `llama_decode` returns.
    std::deque<LiveSharedPrefixFaLayerState> layer_states;
    // Reusable per-`llama_decode` Split-K partial-state arena (zero per-layer heap churn, bound by pointer before ParallelFor).
    std::vector<float> splitk_arena;
    // Reusable native-ggml Q8_0 scratch owned per callback host (never shared across concurrent calls).
    GgmlQ8SharedPrefixWorkspace native_q8_ws{};
    std::vector<float> native_q8_packed_q;
    std::vector<float> native_q8_packed_out;
    std::atomic<std::uint64_t> callback_invocations{0};
    std::atomic<std::uint64_t> failed_layers{0};
    std::atomic<std::uint64_t> executed_saved_kv_reads{0};
    std::atomic<std::uint64_t> executed_saved_kv_bytes{0};
};

// `llama_sonder_shared_prefix_fa_hook_fn`-compatible entrypoint installed around eligible
// CPU-only BF16, Q8_0 or Q4_0 unified-KV decode steps inside `LlamaCppBackend`.
ggml_tensor* BuildLiveSharedPrefixFaCustom4dNode(ggml_context* ctx,
                                                 ggml_tensor* q,
                                                 ggml_tensor* k,
                                                 ggml_tensor* v,
                                                 ggml_tensor* kq_mask,
                                                 ggml_tensor* kv_rows,
                                                 float kq_scale,
                                                 int il,
                                                 void* user_data) noexcept;

}  // namespace sonder::backends::llamacpp
