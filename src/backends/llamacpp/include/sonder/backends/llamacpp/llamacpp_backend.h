// Sonder Inference - llama.cpp backend.
//
// Thin, policy-free adapter over the llama.cpp C API. It owns one model and one
// context, and exposes load/unload, tokenization, prefill + streaming decode
// with cooperative cancellation, device enumeration, and telemetry hooks.
//
// No llama.cpp header is included here; all llama.cpp types stay in the .cpp.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "sonder/backends/llamacpp/aux_stream_gate.hpp"
#include "sonder/inference/device.hpp"
#include "sonder/inference/model_architecture.hpp"
#include "sonder/inference/request_priority.hpp"
#include "sonder/inference/speculative_verifier.hpp"
#include "sonder/inference/swa_policy.hpp"
#include "sonder/inference/vulkan_igpu_pin.hpp"

namespace sonder::backends::llamacpp {

using Token = std::int32_t;

enum class ErrorCode {
    kOk = 0,
    kInvalidArgument,
    kFileNotFound,
    kLoadFailed,
    kNotLoaded,
    kTokenizeFailed,
    kContextOverflow,
    kDecodeFailed,
    kUnsupported,
    kOverloaded,  // pending-request queue admission bound hit; retryable
};

struct Status {
    ErrorCode code = ErrorCode::kOk;
    std::string message;

    [[nodiscard]] bool ok() const noexcept { return code == ErrorCode::kOk; }
    static Status Ok() { return {}; }
    static Status Error(ErrorCode c, std::string msg) { return {c, std::move(msg)}; }
};

[[nodiscard]] std::string_view ToString(ErrorCode code) noexcept;

// Places weight tensors whose name matches `pattern` (ECMAScript regex, matched
// anywhere in the name as llama.cpp does) in `device`'s memory instead of the
// default layer placement. `device` is "cpu" or a llama.cpp device name such
// as "Vulkan0" or "CUDA0" (see EnumerateDevices). First match wins.
struct TensorOverride {
    std::string pattern;
    std::string device;
};

// MoE expert weights (llama.cpp's --cpu-moe): keep them in system RAM while
// attention and shared weights stay on the GPU. For MoE models larger than
// VRAM this beats offloading whole layers, since only a few experts run per
// token.
inline constexpr const char* kMoeExpertTensorPattern = R"(\.ffn_(up|down|gate)_(ch|)exps)";

// Element type of the K or V cache (llama.cpp's --cache-type-k/-v). ToString
// returns ggml's type names ("f16", "q8_0", "iq4_nl", ...), which llama.cpp's
// own CLI also accepts. Extended types (f8_e4m3, q2_0, pq2_0) require a
// llama.cpp/ggml build that defines the corresponding GGML_TYPE_* enum value.
enum class KvCacheType {
    kF16,
    kF32,
    kBF16,
    kQ8_0,
    kQ5_1,
    kQ5_0,
    kQ4_1,
    kQ4_0,
    kIQ4_NL,
    kF8_E4M3,
    kQ2_0,
    kPQ2_0,
};

// When llama.cpp uses Flash Attention (--flash-attn). kAuto lets llama.cpp
// decide per model and device; it is llama.cpp's default.
enum class FlashAttention { kAuto, kDisabled, kEnabled };

// How llama.cpp distributes model weights and KV cache across GPUs
// (--split-mode). kLayer matches llama.cpp's default.
enum class SplitMode { kNone, kLayer, kRow };

// Load-time down-projection encoding for fused Q4_0 CPU MoE (Wave-15G).
enum class CpuMoeDownEncoding : std::uint8_t {
    kAuto = 0,                 // Detect GGUF `sonder.moe.down_had32`; else Native.
    kNative = 1,               // Ordinary GGUF Q4_0 down weights (B3 execution).
    kAlreadyHad32Rotated = 2,  // Pre-rotated Had32 Q4_0 down weights (bit-exact copy).
    kB5Had32 = 3,              // Opt-in FP32 Had32 rotation + Q4_0 requant via PackRoutedMoeLayerB5Had32.
};

[[nodiscard]] inline std::string_view ToString(CpuMoeDownEncoding enc) noexcept {
    switch (enc) {
        case CpuMoeDownEncoding::kAuto: return "auto";
        case CpuMoeDownEncoding::kNative: return "native";
        case CpuMoeDownEncoding::kAlreadyHad32Rotated: return "already_had32_rotated";
        case CpuMoeDownEncoding::kB5Had32: return "b5_had32";
    }
    return "auto";
}

// In-process speculative decoding strategy.
enum class SpeculativeType { kNone, kAuto, kNgram, kNgramMod, kSuffix, kDraftMtp };

// Verification coupling policy for speculative decoding.
using SpeculativeVerificationMode = sonder::inference::SpeculativeVerificationMode;

// Maximum number of GPU entries accepted in LoadOptions::tensor_split and
// LoadOptions::devices (matches llama_max_devices() in pinned llama.cpp).
inline constexpr std::size_t kMaxTensorSplitDevices = 16;

// Maximum number of cached KV sequence slots (1..kMaxSlots).
inline constexpr std::uint32_t kMaxSlots = 16;

// Maximum sequences packed into a single multi-sequence embedding/rerank batch.
inline constexpr std::uint32_t kMaxEmbedSequences = 64;
inline constexpr std::uint32_t kDefaultEmbedBatchTokens = 2048;
inline constexpr std::uint32_t kDefaultEmbedMaxSequences = 16;
inline constexpr std::uint32_t kDefaultEmbedMaxTotalTokens = 262144;

// Maximum draft tokens per speculative step and per-strategy defaults.
inline constexpr std::int32_t kMaxSpecDraftTokens = 64;
inline constexpr std::int32_t kDefaultNgramDraftMax = 8;
inline constexpr std::int32_t kDefaultNgramModDraftMax = 64;
inline constexpr std::int32_t kDefaultSuffixDraftMax = 16;
inline constexpr std::int32_t kDefaultMtpDraftMax = 3;

// Bounded L2 host-RAM KV/SSM prefix cache cap (MiB) and dynamic MoE expert cache cap (MiB).
inline constexpr std::uint32_t kMaxCacheRamMiB = 65536;
inline constexpr std::uint32_t kMaxMoeCacheMiB = 262144;

// Upper bound for LoadOptions::prefill_budget_busy (same ceiling as serve's --batch-size).
inline constexpr std::uint32_t kMaxPrefillBudgetBusy = 4194304;

// Cold shared-prefix prefill coalescing defaults and bounds.
inline constexpr std::uint32_t kDefaultMinCoalescePrefixTokens = 64;
inline constexpr std::uint32_t kDefaultMaxCoalesceFollowers = 8;
inline constexpr std::uint32_t kDefaultMaxCoalesceWaitMs = 5000;
inline constexpr std::uint32_t kMaxCoalesceWaitMs = 600000;

// Maximum top-K alternative logprobs returned per generated token.
inline constexpr std::int32_t kMaxTopLogprobs = 20;

// Strict multimodal media payload limits (max 8 images, max 16 MiB each).
inline constexpr std::size_t kMaxMediaImages = 8;
inline constexpr std::size_t kMaxMediaBlobBytes = std::size_t{16} << 20;

// Native Generate() pending-request queue defaults and upper bounds.
inline constexpr std::size_t kDefaultMaxPendingPromptBytes = std::size_t{64} << 20;
inline constexpr std::size_t kMaxPendingRequests = 1024;
inline constexpr std::size_t kMaxPendingPromptBytes = std::size_t{1024} << 20;

[[nodiscard]] std::string_view ToString(KvCacheType type) noexcept;
[[nodiscard]] std::string_view ToString(FlashAttention mode) noexcept;
[[nodiscard]] std::string_view ToString(SplitMode mode) noexcept;
[[nodiscard]] std::string_view ToString(SpeculativeType type) noexcept;
[[nodiscard]] std::string_view ToString(SpeculativeVerificationMode mode) noexcept;
// Case-insensitive; returns false and leaves `out` untouched for an unknown name.
[[nodiscard]] bool ParseKvCacheType(std::string_view name, KvCacheType& out) noexcept;
// Accepts "auto", "on"/"enabled" and "off"/"disabled" (case-insensitive).
[[nodiscard]] bool ParseFlashAttention(std::string_view name, FlashAttention& out) noexcept;
// Accepts "none", "layer", and "row" (case-insensitive); leaves `out` untouched on failure.
[[nodiscard]] bool ParseSplitMode(std::string_view name, SplitMode& out) noexcept;
// Accepts "none", "auto", "ngram", "ngram-mod", "suffix", and "draft-mtp" (case-insensitive).
[[nodiscard]] bool ParseSpeculativeType(std::string_view name, SpeculativeType& out) noexcept;
// Accepts "target_match"/"target-match" and "stochastic_rejection"/"stochastic-rejection".
[[nodiscard]] bool ParseSpeculativeVerificationMode(std::string_view name,
                                                    SpeculativeVerificationMode& out) noexcept;
// True when the built-in proposer for `type` produces real stochastic proposal
// probability distributions `q` (false for deterministic suffix/n-gram and greedy MTP).
[[nodiscard]] bool ProposerSuppliesStochasticProbabilities(SpeculativeType type) noexcept;
// Resolves the effective verification mode for a loaded speculative proposer.
[[nodiscard]] SpeculativeVerificationMode ResolveSpeculativeVerificationMode(
    SpeculativeVerificationMode requested, SpeculativeType active_spec,
    bool proposer_has_probabilities = false) noexcept;
// True for block-quantized types (everything except f32, f16 and bf16).
[[nodiscard]] bool IsQuantized(KvCacheType type) noexcept;
// True if this llama.cpp/ggml build defines the corresponding GGML_TYPE_*.
[[nodiscard]] bool IsKvCacheTypeSupported(KvCacheType type) noexcept;

struct LoadOptions {
    std::string model_path;       // GGUF file
    std::uint32_t n_ctx = 2048;   // 0 = model training context
    std::uint32_t n_batch = 512;  // max tokens per llama_decode during prefill
    // Physical micro-batch (llama.cpp n_ubatch): tokens per compute graph
    // inside one llama_decode. 0 = llama.cpp's default (512) capped at
    // n_batch; otherwise it must be <= n_batch.
    std::uint32_t n_ubatch = 0;
    std::int32_t n_threads = 0;   // 0 = llama.cpp default
    std::int32_t n_gpu_layers = 0;  // CPU-only by default; -1 = offload all
    bool vocab_only = false;      // tokenizer metadata only, no weights
    bool use_mmap = true;
    std::vector<TensorOverride> tensor_overrides;  // applied in order
    // KV cache element types and Flash Attention; the defaults are llama.cpp's
    // defaults. A quantized V cache needs Flash Attention, so kDisabled with a
    // quantized type_v is rejected (kAuto lets llama.cpp switch it on).
    KvCacheType type_k = KvCacheType::kF16;
    KvCacheType type_v = KvCacheType::kF16;
    FlashAttention flash_attn = FlashAttention::kAuto;
    // Explicit ggml device names (e.g. "CUDA0", "ROCm0", "Vulkan0", "CUDA1")
    // passed as a null-terminated llama_model_params::devices list. Non-empty
    // is an exact allowlist: only these devices are used (an integrated GPU is
    // used only when named), and names that are the same physical GPU seen
    // through two backends are reduced to the first one named. Empty selects
    // automatically via SelectDevices(): discrete GPUs only (one backend per
    // physical card), never an integrated GPU; CPU-only when no discrete GPU
    // exists. Names match case-insensitively (as ggml does). A CPU entry is
    // accepted and is the CPU offload device. Validated upfront before loading.
    std::vector<std::string> devices;
    // Primary GPU index used for the full model when split_mode == kNone and
    // for scratch / non-split tensors. Must be >= 0.
    std::int32_t main_gpu = 0;
    // Multi-GPU split strategy; kLayer matches llama.cpp's default.
    SplitMode split_mode = SplitMode::kLayer;
    // Relative proportions of layers/rows across GPUs (empty = llama.cpp
    // default). When non-empty: at most kMaxTensorSplitDevices (16) finite,
    // non-negative values with at least one strictly positive entry.
    std::vector<float> tensor_split;
    // Lock model weights in RAM. Mapped via llama.cpp b11195's load_mode:
    // use_mmap + use_mlock -> LLAMA_LOAD_MODE_MMAP_MLOCK; !use_mmap +
    // use_mlock -> LLAMA_LOAD_MODE_MLOCK; !use_mmap && !use_mlock ->
    // LLAMA_LOAD_MODE_NONE.
    bool use_mlock = false;
    // Use a unified KV buffer across slots/sequences when supported by llama.cpp.
    bool kv_unified = true;
    // Reuse longest matching prompt KV prefix across consecutive turns.
    bool prefix_cache = true;
    // Coalesce simultaneous cold shared-prefix prefills on attention-only models
    // (when n_slots > 1 and prefix_cache is enabled). Explicitly bypassed on
    // hybrid/recurrent models without a valid checkpoint.
    bool prefix_coalesce = true;
    // Opt-in live CPU `ggml_custom_4d` shared-prefix BF16/Q8_0/Q4_0 GQA execution hook (Patch 0009,
    // default off). When enabled on eligible CPU-only unified-KV contexts, `llama_decode`
    // invokes the hook for verified `seq_cp` decode groups and records callback-measured
    // `executed_saved_kv_bytes` separately from `planned_saved_kv_bytes`.
    bool enable_shared_prefix_gqa_cpu_hook = false;
    // Opt-in symmetric Q8_0 pointer key ring on loaded CPLM sidecar sessions (default off).
    // Fails closed at load time when an active CPLM sidecar has `dim % 32 != 0`.
    bool enable_cplm_q8_pointer_keys = false;
    // Opt-in Wave-15B lane10 Q2 fused Q8_0 4-projection on loaded CPLM sidecar (default off).
    bool enable_cplm_q8_projections = false;
    // Opt-in CPU GLM4MoE native Q4_0 B3/K1 for compatible top-2 layers and 1..8 input rows.
    bool enable_fused_q4_cpu_moe_swiglu = false;
    // Opt-in Wave-33 adaptive Top-P / dynamic-k routed CPU MoE policy (0.0 = disabled / fixed top-2 default).
    // When in (0.0, 1.0] alongside `enable_fused_q4_cpu_moe_swiglu`, selects 1..max_k routed experts per token.
    float moe_adaptive_top_p = 0.0F;
    // Upper bound on routed experts per token when `moe_adaptive_top_p > 0.0` (0 = default 4; valid range 0..4).
    int moe_adaptive_max_k = 0;
    // Opt-in Wave-15L V-Cache capacity tier: PQ2_0 x Q8_0 grouped routed MoE (default off; Q4_0 stays default).
    bool enable_pq2_routed_cpu_moe = false;
    // Opt-in Wave-15N lazy TREE2 policy dispatch using wave15n_lazy_tree2.hpp (default off).
    bool enable_wave15n_lazy_tree2 = false;
    // Opt-in speculative verifier distribution observation (expected acceptance + TV distance).
    bool spec_observe_distributions = false;
    // Load-time down-projection encoding for fused Q4_0 CPU MoE (default kAuto).
    CpuMoeDownEncoding cpu_moe_down_encoding = CpuMoeDownEncoding::kAuto;
    std::uint32_t min_coalesce_prefix_tokens = kDefaultMinCoalescePrefixTokens;
    std::uint32_t max_followers_per_producer = kDefaultMaxCoalesceFollowers;
    std::uint32_t max_coalesce_wait_ms = kDefaultMaxCoalesceWaitMs;
    // Number of cached KV sequence slots (1..kMaxSlots).
    std::uint32_t n_slots = 1;
    // In-process speculative decoding strategy: "none", "auto", "ngram",
    // "ngram-mod", "suffix", or "draft-mtp".
    std::string spec_type = "none";
    // Max draft tokens per speculative step (0 = automatic default for spec_type).
    std::int32_t spec_draft_max = 0;
    // Hint from SpecControllerConfig::MayUseMtp() / MaxPlannedDraft() so Load()
    // prepares MTP weights/context and output-row capacity for per-route rules
    // even when base spec_type is "none" or another strategy.
    bool spec_may_use_mtp = false;
    bool spec_may_use_p_min = false;
    std::int32_t spec_max_route_draft = 0;
    std::int32_t spec_mtp_route_draft = 0;
    // Verification policy for speculative decoding (TargetMatch default vs
    // opt-in StochasticRejection when a stochastic proposer supplies real q).
    SpeculativeVerificationMode spec_verification_mode = SpeculativeVerificationMode::TargetMatch;
    // Bounded L2 host-RAM prefix state cache budget in MiB (0 = disabled, max kMaxCacheRamMiB).
    std::uint32_t cache_ram_mib = 0;
    // Context checkpoint spacing in tokens (normal / dense for hybrid & recurrent models) and per-slot cap.
    std::uint32_t checkpoint_spacing_tokens = 2048;
    std::uint32_t checkpoint_dense_spacing_tokens = 1024;
    std::uint32_t checkpoint_max_per_slot = 8;
    // Dynamic GPU cache in MiB for host-resident MoE experts (0 = disabled, max kMaxMoeCacheMiB).
    std::uint32_t moe_cache_mib = 0;
    // Unused/rejected by the direct llamacpp backend (no execution consumer):
    // must remain 0.0; non-zero or non-finite values fail with invalid_argument.
    double moe_cache_cpu_share = 0.0;
    // Optional multimodal projector GGUF path (--mmproj); requires SONDER_WITH_MTMD=ON.
    std::string mmproj_path;
    // Sliding-window attention KV policy: Full (default, swa_full = true) or
    // CompactIfQualified (opt-in compact SWA with min_retained_pos rollback guard).
    sonder::inference::SwaKvMode swa_kv_mode = sonder::inference::SwaKvMode::Full;
    // Default inter-token latency (ITL) target in milliseconds applied to
    // interactive/foreground decoding slots when a request does not specify an
    // explicit `target_itl_ms` (0 disables the implicit foreground ITL cap).
    double default_foreground_itl_ms = 50.0;
    // Busy-time prefill budget: maximum prompt tokens the batch worker packs
    // into one mixed step while any slot is decoding (0 = no extra cap; the
    // step stays bounded by min(n_batch, n_ubatch) and the ITL planner).
    // 0..kMaxPrefillBudgetBusy. Pure-prefill steps and single-request decode
    // are unaffected (named after upstream llama.cpp PR #30992's
    // --prefill-budget-busy, which the pinned llama.cpp does not have).
    std::uint32_t prefill_budget_busy = 0;
    // Physical (batch-slot) preemption limits; defaults match
    // PhysicalPreemptionCostParams. Carried through to those params only: they
    // have NO runtime effect yet. Nothing assigns a real requeue_count (it is
    // always 0), and nothing acts on PhysicalPreemptionChoice::hit_requeue_limit
    // (the preemption loop always suspends the chosen victim).
    std::uint32_t preempt_max_requeue_count = 8;
    std::uint32_t preempt_anti_starvation_cap = 3;
    // Consecutive sustained single-request decode steps required after batch
    // suspension before reactivating per-request speculation (0..1024).
    std::uint32_t spec_reactivation_cooldown_steps = 4;
    // Opt-in bounded small-batch concurrent linear speculation (default false).
    bool spec_batch_enabled = false;
    // Maximum active decode slots eligible for concurrent linear speculation (1..kMaxSlots).
    std::uint32_t spec_batch_max_slots = 4;
    // Maximum aggregate draft tokens verified across all concurrent slots per step (0 = default 16).
    std::int32_t spec_batch_max_aggregate_draft_tokens = 16;
    // Configurable multi-sequence embedding/rerank batch token budget (0 = auto).
    std::uint32_t embed_batch_tokens = kDefaultEmbedBatchTokens;
    // Maximum sequences packed per embedding/rerank forward pass (0 = auto, max kMaxEmbedSequences).
    std::uint32_t embed_max_sequences = kDefaultEmbedMaxSequences;
    // In-process workload role, CUDA stream priorities, and decode-aware auxiliary gate (NAT-12).
    WorkloadRole workload_role = WorkloadRole::kMainDecode;
    StreamPriority main_stream_priority = StreamPriority::kHigh;
    StreamPriority aux_stream_priority = StreamPriority::kLow;
    AuxGateConfig aux_gate{};
    std::shared_ptr<DecodeAwareAuxGate> shared_aux_gate = nullptr;
    // Opt-in startup greedy smoke test (default off): after a successful load
    // Load() decodes a short fixed prompt greedily and fails the load with
    // kLoadFailed when logits are non-finite/uniform, step 0 emits an immediate
    // EOG token (0 non-EOG tokens), or the continuation is degenerate (see
    // EvaluateSmokeLogits / EvaluateSmokeTokens). Ignored for vocab_only loads,
    // encoder-only models, and pooled contexts (embedding MEAN/CLS/LAST or
    // reranker RANK).
    bool startup_smoke_test = false;
    // Per-request embedding limits on the tokenized inputs (0 = no limit). A single input is
    // always bounded by the context window as well.
    std::uint32_t embed_max_total_tokens = kDefaultEmbedMaxTotalTokens;
    std::uint32_t embed_max_input_tokens = 0;
    // Deep graph eval telemetry (strictly opt-in at TelemetryLevel::deep; below deep
    // cb_eval is never installed on llama_context_params).
    bool graph_telemetry_enabled = false;
    std::uint32_t graph_telemetry_sample_every = 1;
    bool graph_telemetry_timings = true;
    // Maximum requests allowed to wait in `pending_queue` while execution slots
    // are busy (0 = auto: max(4, n_slots * 4), max kMaxPendingRequests).
    std::size_t max_pending_requests = 0;
    // Maximum aggregate prompt + restore-state + media payload bytes held across
    // waiting requests in `pending_queue` (0 = kDefaultMaxPendingPromptBytes,
    // max kMaxPendingPromptBytes).
    std::size_t max_pending_prompt_bytes = 0;
};

// Checks placement options (main_gpu >= 0, split_mode, tensor_split finite /
// non-negative / at least one positive / max 16, non-empty device names).
// Pure: no file access and no llama.cpp calls. Load() runs this before
// touching the model file.
[[nodiscard]] Status ValidatePlacementOptions(const LoadOptions& options);

// Checks the context options above (micro-batch vs batch, quantized V cache
// vs Flash Attention). Pure: no file access and no llama.cpp calls. Load()
// runs it before touching the model file. Always Ok for vocab_only loads,
// which create no context.
[[nodiscard]] Status ValidateContextOptions(const LoadOptions& options);

// True when the linked llama.cpp carries prism.hadamard.* / FWHT runtime
// support (decided at configure time from the resolved llama.cpp sources;
// SONDER_LLAMACPP_HAS_PRISM_HADAMARD). Mainline >= b11556 / v1.0.0 and the
// PrismML-Eng fork have it; older trees such as b11195 do not.
[[nodiscard]] constexpr bool LinkedLlamaSupportsPrismHadamard() noexcept {
#if defined(SONDER_LLAMACPP_HAS_PRISM_HADAMARD)
    return true;
#else
    return false;
#endif
}

// True when a GGUF metadata key marks a Hadamard-folded (Bonsai / Prism)
// model: any key under the "prism.hadamard." namespace.
[[nodiscard]] bool IsPrismHadamardKey(std::string_view key) noexcept;

// Pure guard decision. `gguf_keys` are the model's metadata keys. Returns
// kUnsupported with an explanatory message when the model is Hadamard-folded
// and `runtime_supports_hadamard` is false; Ok otherwise.
[[nodiscard]] Status EvaluateHadamardGuard(const std::vector<std::string>& gguf_keys,
                                           bool runtime_supports_hadamard,
                                           std::string_view model_path = {});

// Reads only the metadata key names of a GGUF file (no tensor data). Returns
// kLoadFailed if the file cannot be parsed.
[[nodiscard]] Status ReadGgufKeys(const std::string& path, std::vector<std::string>& keys);

// Pure logit sanity check for one greedy step of the startup smoke test.
// Fails with kLoadFailed on empty logits, any non-finite logit (NaN/Inf), or
// degenerate uniform logits (all values identical when vocab > 1). On Ok,
// writes the first argmax token id to `argmax_out`.
[[nodiscard]] Status EvaluateSmokeLogits(std::span<const float> logits, std::int32_t& argmax_out);

// Pure sanity heuristic for the startup smoke test. `tokens` are the greedy
// continuation, `logits_finite` whether every inspected logit was finite.
// Fails on non-finite logits, an empty continuation, or a degenerate one
// (all tokens identical when at least kSmokeMinTokens were produced).
inline constexpr std::size_t kSmokeMinTokens = 4;
[[nodiscard]] Status EvaluateSmokeTokens(const std::vector<std::int32_t>& tokens, bool logits_finite);

namespace detail {

// RAII test seam for exercising the Hadamard refusal path in Load() even when
// linked against a llama.cpp build that supports prism.hadamard (such as v1.0.0).
// Not exposed in LoadOptions or user configuration.
class ScopedPrismHadamardSupportOverrideForTest {
public:
    explicit ScopedPrismHadamardSupportOverrideForTest(bool runtime_supported) noexcept;
    ~ScopedPrismHadamardSupportOverrideForTest() noexcept;
    ScopedPrismHadamardSupportOverrideForTest(const ScopedPrismHadamardSupportOverrideForTest&) = delete;
    ScopedPrismHadamardSupportOverrideForTest& operator=(const ScopedPrismHadamardSupportOverrideForTest&) = delete;

private:
    int previous_ = -1;
};

// RAII test seam for injecting a deterministic decode return code on the N-th
// 1-based decode batch inside Load()'s RunStartupSmokeTest, exercising mid-decode
// fault handling and bound device-health transitions without GPU fault hardware.
class ScopedSmokeDecodeFaultInjectorForTest {
public:
    explicit ScopedSmokeDecodeFaultInjectorForTest(std::uint32_t fail_on_call,
                                                   std::int32_t fault_rc = -3) noexcept;
    ~ScopedSmokeDecodeFaultInjectorForTest() noexcept;
    ScopedSmokeDecodeFaultInjectorForTest(const ScopedSmokeDecodeFaultInjectorForTest&) = delete;
    ScopedSmokeDecodeFaultInjectorForTest& operator=(const ScopedSmokeDecodeFaultInjectorForTest&) = delete;

    [[nodiscard]] static std::uint32_t CallsObserved() noexcept;
};

// RAII test seam that makes the continuous-batching worker wait (one-shot, up to
// `timeout_ms`) until at least `min_pending` requests are queued before admitting
// the first request from idle. Eliminates OS-thread-scheduling flakes when testing
// concurrent cold-prefix coalescing under heavy CPU contention.
class ScopedWaitForPendingBeforeFirstAdmitForTest {
public:
    explicit ScopedWaitForPendingBeforeFirstAdmitForTest(std::size_t min_pending,
                                                         std::uint32_t timeout_ms = 5000u) noexcept;
    ~ScopedWaitForPendingBeforeFirstAdmitForTest() noexcept;
    ScopedWaitForPendingBeforeFirstAdmitForTest(const ScopedWaitForPendingBeforeFirstAdmitForTest&) = delete;
    ScopedWaitForPendingBeforeFirstAdmitForTest& operator=(const ScopedWaitForPendingBeforeFirstAdmitForTest&) = delete;
};

}  // namespace detail

// The llama_model_params values a Load() with given options passes to
// llama.cpp, read back from the real parameter struct. For tests and
// diagnostics.
struct ModelParamsSummary {
    std::int32_t n_gpu_layers = 0;
    std::int32_t main_gpu = 0;
    std::string split_mode;
    std::string load_mode;
    bool vocab_only = false;
    bool has_tensor_split = false;
    bool has_devices = false;
    bool load_mtp = false;
};

// The llama_context_params values a Load() with given options passes to
// llama.cpp, read back from the real parameter struct. Names come from
// llama.cpp itself (ggml_type_name; llama_flash_attn_type_name gives "auto",
// "enabled" or "disabled"). For tests and diagnostics.
struct ContextParamsSummary {
    std::uint32_t n_ctx = 0;
    std::uint32_t n_batch = 0;
    std::uint32_t n_ubatch = 0;
    std::uint32_t n_seq_max = 1;
    std::string type_k;
    std::string type_v;
    std::string flash_attn;
    bool offload_kqv = true;
    bool no_perf = true;
    bool kv_unified = false;
    bool op_offload = false;
    bool swa_full = true;
    std::uint64_t moe_cache_size = 0;
    std::uint32_t n_rs_seq = 0;
    std::uint32_t n_outputs_max_per_seq = 0;
    std::uint32_t n_outputs_max = 0;
    bool has_eval_callback = false;
    bool mtp_draft = false;  // read from the built params: ctx_type == LLAMA_CONTEXT_TYPE_MTP (always false without SONDER_LLAMACPP_HAS_MTP)
};

struct SamplingParams {
    float temperature = 0.0F;  // <= 0 selects greedy decoding
    std::int32_t top_k = 40;   // <= 0 disables
    float top_p = 0.95F;       // >= 1 disables
    float min_p = 0.0F;        // <= 0 disables
    float repeat_penalty = 1.0F;       // 1 disables
    std::int32_t repeat_last_n = 64;   // penalty window; 0 disables, -1 = whole context
    float presence_penalty = 0.0F;     // 0 disables
    float frequency_penalty = 0.0F;    // 0 disables
    float typical_p = 1.0F;            // >= 1 disables
    std::vector<std::pair<Token, float>> logit_bias;  // token -> additive bias (-inf bans)
    std::uint32_t seed = 0xC0FFEEU;    // 0xFFFFFFFF = random
    std::string grammar;               // optional GBNF grammar constraining output (root rule)
    // Lazy grammar: when grammar_lazy is set the grammar stays dormant until the output matches a
    // trigger. trigger_patterns are regexes matched from the start of the generated text (the
    // grammar is fed from the first capture group); trigger_tokens trigger on the token itself.
    // A lazy grammar needs a non-empty grammar and at least one trigger.
    bool grammar_lazy = false;
    std::vector<std::string> trigger_patterns;
    std::vector<Token> trigger_tokens;
    // Texts that must each tokenize (special tokens parsed) to exactly one token id, else the
    // request fails with kInvalidArgument. This deliberately diverges from llama-server, which
    // silently skips such texts. Resolved once per request.
    std::vector<std::string> preserved_tokens;
    // JSON Schema text (normalised by the caller) enforced through llguidance instead of `grammar`.
    // Needs a build with SONDER_WITH_LLGUIDANCE=ON: otherwise the request fails with
    // kInvalidArgument rather than running unconstrained. Cannot be combined with grammar_lazy.
    std::string llguidance_json_schema{};
    // Tokens pre-accepted into a non-lazy grammar before generation (for example the generation
    // prompt already present in the prompt). Requires a non-lazy grammar. If the grammar rejects
    // one (out of range, or masked by the grammar, which includes end-of-generation tokens), it is
    // rebuilt once without the prefill and a warning is logged.
    // EXPERIMENTAL / currently unreachable from the product: nothing in the runtime or HTTP layer
    // sets this field yet. Whoever wires a producer owns the policy llama.cpp's common sampler
    // applies: it prefills only for OUTPUT_FORMAT and TOOL_CALLS grammars and skips a leading
    // space token. SI leaves both choices to the caller; a prefill that gets dropped on rebuild
    // can leave a grammar that does not match output starting mid-structure.
    std::vector<Token> grammar_prefill;
    bool compute_logprobs = false;     // compute exact log-softmax logprob for each emitted token
    std::int32_t top_logprobs = 0;     // number of top alternative logprobs (0..kMaxTopLogprobs)
    // Telemetry-only probability probe (0..kMaxTopLogprobs; 0 = off). Computes
    // sampled token probability + top-K alternatives for TokenEvent without
    // populating caller logprobs unless compute_logprobs is true. Stride and
    // max_events let the backend skip candidate extraction on strided or capped
    // tokens while still reporting the sampled token's scalar probability.
    std::int32_t telemetry_top_k = 0;
    std::uint32_t telemetry_candidates_stride = 1;      // 0 treated as 1
    std::uint32_t telemetry_candidates_max_events = 0;  // 0 = uncapped
};

[[nodiscard]] Status Validate(const SamplingParams& params);

enum class StopReason {
    kNone = 0,
    kEndOfGeneration,  // model emitted an end-of-generation token
    kMaxTokens,
    kCancelled,
    kContextFull,
    kError,
    kSuspended,        // parked at a backend safe point with physical slot reclaimed
};

[[nodiscard]] std::string_view ToString(StopReason reason) noexcept;

// Non-blocking selective suspension action returned at backend-owned safe points.
enum class SuspendAction : std::uint8_t {
    kContinue = 0,
    kYieldRecompute = 1,
    kYieldSpill = 2,
};

struct SafePointInfo {
    std::size_t slot_index = 0;
    std::size_t prompt_tokens = 0;
    std::size_t prefill_completed_tokens = 0;
    std::int32_t generated_tokens = 0;
    std::int64_t kv_pos = 0;
    std::size_t active_peers = 0;
    bool in_prefill = false;
};

struct SafePointDecision {
    SuspendAction action = SuspendAction::kContinue;
    std::size_t max_spill_bytes = std::size_t{512} << 20;
};

// Polled inline on the execution / batch worker thread between prefill chunks
// and after emitting tokens. MUST NOT BLOCK.
using SafePointCallback = std::function<SafePointDecision(const SafePointInfo&)>;

// Maximum serialized byte size accepted by CaptureSequenceState / RestoreSequenceState.
inline constexpr std::size_t kMaxSequenceStateBytes = std::size_t{512} << 20;

struct GenerateRequest {
    std::vector<Token> prompt;     // already tokenized; must be non-empty
    std::int32_t max_new_tokens = 128;
    SamplingParams sampling{};
    bool reset_context = true;     // clear KV memory before prefill (ignored when prefix_cache reuses a slot)
    // Optional conversation/slot affinity key for multi-slot KV prefix caching.
    std::string session_key;
    // Opaque request id of the caller, for kv.sequence.usage ownership only. Never
    // a session key or content; empty = unknown (the event then omits the id).
    std::string owner_tag;
    // Optional atomic sequence-state restore before suffix prefill. When
    // non-empty and 0 < restore_tokens < prompt.size(), Generate() clears
    // memory, restores sequence 0 state, and prefills only prompt[restore_tokens..).
    std::span<const std::uint8_t> restore_state{};
    std::size_t restore_tokens = 0;
    std::function<void()> on_state_restored;
    // Optional atomic prefill-boundary capture: when > n_past and <= prompt.size(),
    // Generate() splits prefill at `capture_at_tokens`, captures sequence 0 state
    // before decoding tail prompt or completion tokens, and invokes `on_state_captured`.
    std::size_t capture_at_tokens = 0;
    std::size_t max_capture_bytes = kMaxSequenceStateBytes;
    std::function<void(std::vector<std::uint8_t>)> on_state_captured;
    // Optional multimodal media blobs (e.g. PNG/JPEG bytes, max kMaxMediaImages,
    // max kMaxMediaBlobBytes each). Requires mmproj_path loaded with libmtmd.
    std::vector<std::vector<std::uint8_t>> media_blobs;
    // Optional prompt text with media markers when media_blobs is non-empty.
    // When empty, `prompt` is detokenized and missing markers are prepended.
    std::string media_prompt_text;
    // Preferred G0028-safe structured multimodal segments preserving per-part
    // `parse_special` boundaries and explicit media bitmap indices (no marker
    // string parsing on untrusted user text).
    struct MediaPromptPart {
        std::string text;
        bool parse_special = false;
        std::optional<std::size_t> media_index = std::nullopt;
    };
    std::vector<MediaPromptPart> media_prompt_parts;
    // Scheduling priority class and optional latency targets (ms) for the
    // latency-aware continuous-batching physical planner.
    sonder::inference::RequestPriority priority = sonder::inference::RequestPriority::subagent;
    std::optional<double> target_ttft_ms = std::nullopt;
    std::optional<double> target_itl_ms = std::nullopt;
    // Opt-in per-request stage timing hooks (false by default: zero extra clocks).
    bool enable_stage_profiling = false;
    // Optional non-blocking safe-point suspension hook (Item #9).
    SafePointCallback on_safe_point;
    // Scheduler priority rank (lower = more urgent) for physical KV-pressure
    // selective victim selection when idle eviction is insufficient.
    int priority_rank = 0;
    // Allow cost-aware spill to serialized sequence state when preempted.
    bool allow_preempt_spill = false;
    // Prior requeue count (for anti-starvation protection on physical pressure).
    std::uint32_t requeue_count = 0;
    // Optional per-request speculative decoding overrides chosen by SpecController.
    std::optional<SpeculativeType> spec_override = std::nullopt;
    std::optional<std::int32_t> spec_draft_max_override = std::nullopt;
    double spec_p_min = 0.0;
    std::string spec_fallback_reason_override{};
    // Policy configured before controller overrides (acceptance disable, determinism, etc.),
    // used for EffectiveExecutionReport configured_spec_method / configured_draft_limit.
    std::string spec_configured_method{};
    std::optional<std::int32_t> spec_configured_draft_limit = std::nullopt;
    // Token ids whose text TokenEvent::text renders with special=true (sorted ascending, each in
    // [0, n_vocab), else the request fails with kInvalidArgument); every other id renders as
    // before. Meant for ChatFmtPlan::preserved_token_ids, so tool-call and channel markers that
    // are control tokens (harmony <|channel|>, ...) reach the output parser, as llama-server does
    // for its preserved tokens. Empty (the default) changes nothing.
    std::vector<Token> render_special_tokens{};
    // Privacy opt-out (propagated from X-Sonder-No-Capture): when true, do not reuse or retain
    // this request's prompt/output tokens in shared KV prefix slots, L2 radix cache, host
    // checkpoints, prefix coalescer, or global speculative decoding tables.
    bool no_cache_retain = false;
    // Trusted tenant/credential cache-partition key (empty = local single-tenant default).
    // Cross-slot prefix matching, active-slot `seq_cp` cloning, cold prefix coalescing, L2 radix
    // cache, and host checkpoints are strictly isolated across distinct `cache_scope` values.
    std::string cache_scope{};
};

// One event per generated token. After the last token a final event with
// token == -1 may carry leftover bytes of an incomplete UTF-8 sequence.
struct TokenEvent {
    Token token = 0;
    std::string text;         // UTF-8 complete text released by this token (may be empty)
    std::int32_t index = 0;   // 0-based index among generated tokens
    bool has_logprob = false;
    float logprob = 0.0F;
    std::vector<std::pair<Token, float>> top_logprobs{};
    // Telemetry-only sampled token probability and top-K alternatives
    // (populated when SamplingParams::telemetry_top_k > 0).
    bool has_sampled_probability = false;
    float sampled_probability = 0.0F;
    bool sampled_probability_post_sampling = false;
    std::vector<std::pair<Token, float>> sampled_candidates{};
    // Bytes of an incomplete UTF-8 sequence still held back after this token
    // (0 = the text released so far ends on a character boundary).
    std::uint32_t utf8_pending_bytes = 0;
    // Optional CPLM pointer-sidecar copy-gate mass (`1 - p_lm` in `[0, 1]`) when active.
    bool has_cplm_copy_gate = false;
    float cplm_copy_gate = 0.0F;
    // Aggregate Wave-14 lane08 Rank 19 CPLM sidecar telemetry (no token IDs or prompt text).
    bool has_cplm_telemetry = false;
    std::string cplm_lex_format{};
    std::uint64_t cplm_lex_resident_bytes = 0;
    float cplm_novel_lex_alpha = 0.0F;
    float cplm_support_tilt = 0.0F;
    float cplm_dirichlet_lam_bi = 0.0F;
    std::uint64_t cplm_touched_vocab = 0;
};
using TokenCallback = std::function<bool(const TokenEvent&)>;
// Polled between tokens, between prefill batches, and from llama.cpp's abort
// callback inside llama_decode; return true to cancel. Must be thread-safe.
using CancelPredicate = std::function<bool()>;

// Opt-in per-request stage timing breakdown captured inside LlamaCppBackend.
// Unmeasured phases remain std::nullopt.
struct GenerateStageTimings {
    bool enabled = false;
    std::optional<double> cache_lookup_ms;
    std::optional<double> l2_restore_ms;
    std::optional<double> prefill_ms;
    std::optional<double> draft_ms;
    std::optional<double> verify_ms;
    std::optional<double> rollback_ms;
    std::optional<double> sampling_ms;
    bool stages_may_overlap = false;
};

struct GenerateResult {
    Status status{};
    StopReason stop_reason = StopReason::kNone;
    std::int32_t prompt_tokens = 0;          // newly evaluated prompt tokens
    std::int32_t cached_tokens = 0;          // total physical prompt tokens reused (device + host L2)
    std::int32_t generated_tokens = 0;
    std::int32_t draft_tokens = 0;           // speculative draft tokens proposed
    std::int32_t draft_accepted_tokens = 0;  // speculative draft tokens accepted
    SpeculativeVerificationMode spec_verifier_mode = SpeculativeVerificationMode::TargetMatch;
    std::uint64_t spec_residual_resamples = 0;
    double spec_verify_overhead_us = 0.0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    bool state_restored = false;
    Status restore_status{};
    bool state_captured = false;
    Status capture_status{};
    // Selective safe-point suspension / physical preemption metadata.
    bool suspended = false;
    bool physical_slot_reclaimed = false;
    SuspendAction suspend_action = SuspendAction::kContinue;
    std::size_t suspended_token_position = 0;
    std::vector<Token> suspended_tokens;
    std::vector<std::uint8_t> suspended_state_blob;

    // Separate physical cache tier accounting:
    // - device_prefix_reused_tokens: in-VRAM same-slot or cross-slot seq_cp reuse
    // - device_cross_slot_reused_tokens: subset reused via cross-slot seq_cp
    // - host_l2_restored_tokens / host_l2_restore_ms: physical L2 host-RAM restore
    std::int32_t device_prefix_reused_tokens = 0;
    std::int32_t device_cross_slot_reused_tokens = 0;
    std::int32_t host_l2_restored_tokens = 0;
    double host_l2_restore_ms = 0.0;

    // Effective speculative execution evidence for this request.
    std::string configured_spec_method;
    std::string effective_spec_method;
    std::int32_t configured_draft_limit = 0;
    std::int32_t effective_draft_limit = 0;
    std::string spec_fallback_reason;
    std::string draft_identity;
    bool spec_transitioned_during_request = false;

    // Opt-in stage timing breakdown (enabled == false unless requested).
    GenerateStageTimings stage_timings{};

    // True when llama.cpp backend sampling (`llama_set_sampler`) was bound for
    // this request's target sampler chain.
    bool backend_sampling_active = false;
    // True when Generate() rejected this request prior to queueing because
    // `max_pending_requests` or `max_pending_prompt_bytes` was exceeded.
    bool queue_overloaded = false;

    // Successful physical checkpoint transfers. Zero time = unavailable.
    std::uint64_t spill_ns = 0;
    std::uint64_t restore_ns = 0;
    std::uint64_t restored_bytes = 0;

    [[nodiscard]] double decode_tokens_per_second() const noexcept;
    [[nodiscard]] double prefill_tokens_per_second() const noexcept;
    [[nodiscard]] double spec_accept_rate() const noexcept;
};

// Resolved load-time speculative decoding state for diagnostics/capability checks.
struct SpeculativeLoadInfo {
    std::string configured_method = "none";
    std::string effective_method = "none";
    std::int32_t configured_draft_max = 0;
    std::int32_t effective_draft_max = 0;
    std::string fallback_reason;
    std::string draft_identity;
    bool mtp_build_supported = false;
    bool mtp_model_supported = false;
    bool l2_cache_enabled = false;
    std::int32_t hybrid_rs_cap = 0;
    bool can_hybrid_spec_ckpt = false;
    std::int32_t ctx_outputs_max_per_seq = 0;
};

enum class PoolingType {
    kUnspecified = -1,
    kNone = 0,
    kMean = 1,
    kCls = 2,
    kLast = 3,
    kRank = 4,
};

struct EmbedOptions {
    bool normalize = true;
    std::optional<std::size_t> dimensions = std::nullopt;
    PoolingType pooling = PoolingType::kUnspecified;
    std::uint32_t max_batch_tokens = 0;   // 0 = LoadOptions / auto budget
    std::uint32_t max_sequences = 0;      // 0 = LoadOptions / auto cap
};

struct EmbedOutput {
    std::vector<std::vector<float>> embeddings;
    std::int32_t prompt_tokens = 0;
    double eval_ms = 0.0;
    std::size_t dimensions = 0;
    PoolingType pooling = PoolingType::kUnspecified;
    std::size_t batches_executed = 0;
    std::size_t gated_slices = 0;
    double gate_wait_ms = 0.0;
};

struct ScoreOutput {
    std::vector<double> scores;  // raw RANK pooling score per pair in exact input order
    std::int32_t prompt_tokens = 0;
    double eval_ms = 0.0;
    std::size_t batches_executed = 0;
    std::size_t gated_slices = 0;
    double gate_wait_ms = 0.0;
};

enum class DeviceKind { kCpu, kGpu, kIntegratedGpu, kAccelerator, kOther };

struct DeviceInfo {
    std::string name;
    std::string description;
    DeviceKind kind = DeviceKind::kOther;
    std::uint64_t memory_free_bytes = 0;
    std::uint64_t memory_total_bytes = 0;
    std::optional<sonder::inference::GgmlDeviceTelemetry> telemetry{};
    // Lower-case PCI bus id ("0000:c1:00.0") when the ggml backend reports one;
    // empty when unknown. Equal non-empty ids are the same physical device.
    std::string device_id{};
};

[[nodiscard]] std::string_view ToString(DeviceKind kind) noexcept;

// Canonicalizes a PCI bus id (e.g. CUDA's "00000000:01:00.0" or mixed-case
// "0000:C1:00.0") to lower-case "0000:01:00.0", preserving any virtual-device
// suffix such as "-v0". Non-BDF identifiers are trimmed and lower-cased.
[[nodiscard]] std::string NormalizePciBusId(std::string_view raw);

// Result of SelectDevices(): `names` are the ggml device names to hand to
// llama.cpp (possibly empty = CPU only); `tensor_split` and `main_gpu` are
// re-indexed onto `names` when duplicate views or unlisted iGPUs are removed;
// `notes` explain every device that was left out, for logging.
struct DeviceSelection {
    std::vector<std::string> names;
    std::vector<float> tensor_split;
    std::int32_t main_gpu = 0;
    std::vector<std::string> notes;
};

// Pure device-selection policy (no ggml calls; unit-testable with mock lists).
//  - `allowlist` non-empty: every name must exist in `available` (case-insensitive
//    match, else kInvalidArgument) and is used even if it is an integrated GPU
//    or the CPU. Later names that are the same physical GPU as an earlier one
//    are dropped, and `tensor_split` / `main_gpu` are re-indexed onto `names`.
//  - `allowlist` empty: all kGpu devices, never kIntegratedGpu. When one
//    physical GPU appears under several backends the non-Vulkan backend wins.
//    If no discrete GPU exists, a non-empty `tensor_split` or `main_gpu > 0`
//    fails with kInvalidArgument. When iGPUs or duplicate views are skipped,
//    `tensor_split` and `main_gpu` are re-indexed onto the surviving discrete GPUs.
// Two non-CPU devices are the same physical GPU when their normalized non-empty
// device_id match, or (when at least one id is unknown) when they come from
// different backends and have matching description and non-zero total memory.
[[nodiscard]] Status SelectDevices(const std::vector<DeviceInfo>& available,
                                   const std::vector<std::string>& allowlist, DeviceSelection* out);
[[nodiscard]] Status SelectDevices(const std::vector<DeviceInfo>& available,
                                   const std::vector<std::string>& allowlist,
                                   const std::vector<float>& tensor_split, std::int32_t main_gpu,
                                   DeviceSelection* out);

struct ModelInfo {
    std::string description;
    std::uint64_t size_bytes = 0;
    std::uint64_t n_params = 0;
    std::int32_t n_vocab = 0;
    std::uint32_t n_ctx = 0;  // context actually allocated (0 when vocab_only)
    std::uint64_t cplm_lexical_resident_bytes = 0;
    std::uint64_t cplm_lexical_allocated_bytes = 0;
    std::uint64_t cplm_q8_projection_bytes = 0;
    std::string cplm_lex_receipt_sha256{};
    bool cplm_richgate_active = false;
    std::string cplm_richgate_schema{};
    std::string cplm_richgate_sha256{};
    bool cplm_tree2_draft_active = false;
    std::string cplm_tree2_draft_schema{};
    std::string cplm_tree2_draft_sha256{};
    bool cplm_tree2_budget_active = false;
    std::string cplm_tree2_budget_schema{};
    std::string cplm_tree2_budget_sha256{};
    bool cplm_tree2_lazy_active = false;
    std::string cplm_tree2_lazy_schema{};
    std::string cplm_tree2_lazy_sha256{};
    std::uint64_t pq2_routed_moe_resident_bytes = 0;
    std::string kv_rotation_support{"unknown"};
    std::string kv_rotation_reason{};
    sonder::inference::ModelArchitecture architecture =
        sonder::inference::ModelArchitecture::attention_only;
};

enum class TelemetryKind {
    kModelLoaded,
    kModelUnloaded,
    kPrefillDone,
    kTokenDecoded,
    kGenerationDone,
    kPrefixCheckpoint,
};

struct TelemetryEvent {
    TelemetryKind kind{};
    std::int32_t tokens = 0;   // tokens covered by this event
    double elapsed_ms = 0.0;   // wall time covered by this event
    std::string detail;
    std::vector<std::pair<std::string, std::uint64_t>> fields{};
};

using TelemetrySink = std::function<void(const TelemetryEvent&)>;

struct GraphEvalSummary;
using GraphEvalSink = std::function<void(const GraphEvalSummary&)>;

// Telemetry counters for cold shared-prefix prefill coalescing.
struct PrefixCoalescerStats {
    std::uint64_t coalesced_groups = 0;
    std::uint64_t coalesced_followers = 0;
    std::uint64_t coalesced_tokens_saved = 0;
    std::uint64_t coalesce_fallbacks_timeout = 0;
    std::uint64_t coalesce_fallbacks_producer_failed = 0;
    std::uint64_t active_groups = 0;
    std::uint64_t active_slots = 0;
    std::uint64_t producer_slots = 0;
    std::uint64_t held_follower_slots = 0;
};

// Telemetry counters for shared-prefix multi-agent GQA decode group scheduling.
// In `LlamaCppBackend::BatchWorkerLoop` (`kv_unified=true`), tracks active decode steps where
// >= 2 non-`no_cache_retain` slots physically share cloned unified-KV prefix cells (`llama_memory_seq_cp`)
// and packs sibling decode items contiguously in `llama_batch` for cache-warm `seq_cp` execution.
// NOTE: `llama_decode` itself still evaluates upstream `ggml` attention per sequence
// (`ExecuteSharedPrefixGqaDecodeBf16` / `ExecuteSharedPrefixGqaDecodeQ8_0` in `shared_prefix_gqa_decode.hpp`
// provide the standalone CPU L2-tiled single-read kernel), so `kv_token_reads_saved` counts
// *planned/coalescable* shared-prefix KV-token reads across physical `seq_cp` groups
// (`(group_size - 1) * shared_prefix_len`) rather than reads physically elided inside `llama_decode`.
// Wire the `ggml` custom-op kernel (or rename the counter) before emitting `kv_token_reads_saved`
// as physical KV bandwidth savings in live telemetry.
struct SharedPrefixDecodeStats {
    std::uint64_t fused_decode_steps = 0;
    std::uint64_t fused_decode_groups = 0;
    // Instantaneous count of coalesced agents in the most recent decode step (0 when idle / uncoalesced).
    std::uint64_t active_coalesced_agents = 0;
    // High-water instantaneous count of concurrent coalesced agents observed in a single decode step.
    std::uint64_t peak_coalesced_agents = 0;
    // Cumulative sum of coalesced agent-steps across all `fused_decode_steps`.
    std::uint64_t cumulative_coalesced_agent_steps = 0;
    // Planned/coalescable shared-prefix KV-token reads across physical `seq_cp` groups.
    std::uint64_t kv_token_reads_saved = 0;
    // Shared-prefix KV-token reads physically elided by single-read fused GQA kernel execution.
    std::uint64_t executed_kv_token_reads_saved = 0;
    // Planned/coalescable vs physically executed KV-byte reads saved (`reads_saved * kv_bytes_per_token`).
    std::uint64_t planned_saved_kv_bytes = 0;
    std::uint64_t executed_saved_kv_bytes = 0;
};

// Diagnostics for `LoadOptions::enable_fused_q4_cpu_moe_swiglu` (Wave-16 lane07 Rank 2).
struct FusedQ4CpuMoeDiagnostics {
    bool requested = false;
    bool effective = false;
    std::uint64_t executed = 0;
    std::string fallback_reason{};
    bool down_had32 = false;
    std::string down_encoding = "native";
    std::uint64_t resident_bytes = 0;
};

// Diagnostics for opt-in Wave-33 adaptive Top-P / dynamic-k routed CPU MoE
// (`LoadOptions::moe_adaptive_top_p` / `LoadOptions::moe_adaptive_max_k`).
struct AdaptiveCpuMoeDiagnostics {
    bool requested = false;
    bool effective = false;
    float top_p = 0.0F;
    int min_k = 1;
    int max_k = 0;
    std::uint64_t tokens = 0;
    std::uint64_t active_experts = 0;
    double mean_active_k = 0.0;
    std::uint64_t k1_hits = 0;
    std::uint64_t k3_4_hits = 0;
    std::uint64_t shortfall_hits = 0;
    std::string fallback_reason{};
};

// Diagnostics for opt-in Wave-15L PQ2_0 x Q8_0 grouped routed MoE V-Cache capacity tier.
// Q4_0 remains the default execution path when Q4_0 weights are loaded/fit.
struct Pq2RoutedCpuMoeDiagnostics {
    bool requested = false;
    bool compiled = false;
    bool effective = false;
    bool down_had32 = false;
    std::uint64_t executed = 0;
    std::uint64_t resident_bytes = 0;
    std::string encoding = "pq2_0_q8_0";
    std::string fallback_reason{};
};

// Result of scoped prefix invalidation (`EraseCachedPrefix` -> `RadixPrefixCache::ErasePrefix`).
struct PrefixEraseResult {
    std::size_t invalidated_entries = 0;
    std::uint64_t cache_revision = 0;
    std::size_t retained_bytes = 0;
};

// Closed numeric explanation snapshot for `InspectCachedPrefix` (`RadixPrefixCache::InspectEntry`).
// Omits raw session IDs and token contents.
struct CachedPrefixExplanation {
    bool present = false;
    std::uint64_t cache_revision = 0;
    std::size_t bytes = 0;
    std::size_t token_count = 0;
    std::uint64_t hit_count = 0;
    double cost_estimate = 0.0;
    bool lease_active = false;
    bool pinned = false;
    double eviction_score = 0.0;
    std::size_t pinned_entries = 0;
};

// Wave-15M Seam 3: bounded fused Q8_0 lm_head summary call/hit/fallback counters.
struct FusedQ8LmHeadDiagnostics {
    std::uint64_t calls = 0;
    std::uint64_t hits = 0;
    std::uint64_t fallbacks = 0;
    std::uint64_t topk_gumbel_calls = 0;
    std::uint64_t topk_gumbel_hits = 0;
    std::uint64_t topk_gumbel_fallbacks = 0;
    std::uint64_t wave15i_calls = 0;
    std::uint64_t wave15i_hits = 0;
    std::uint64_t wave15i_fallbacks = 0;
};

// Wave-15S: lock-free per-call speculative row verification diagnostics for VerifyTreeDraftRow.
struct TreeDraftVerifyDiagnostics {
    std::uint64_t calls = 0;
    std::uint64_t invalid_fallbacks = 0;
    std::uint64_t accepted_draws = 0;
    std::uint64_t resampled_draws = 0;
    std::uint64_t total_attempts = 0;
};

// Wave-15M lane05: native `sonder.runtime.kv_prefix_hint/1` receiver outcome.
enum class KvPrefixHintOutcome : std::uint8_t {
    kAccepted = 0,
    kDuplicate = 1,
    kDenied = 2,
    kMiss = 3,
    kBusy = 4,
};
struct KvPrefixHintIdentity {
    std::string principal;
    std::string scope;
    std::string model;
    std::string tokenizer;
    std::string chat_template;
};
struct KvPrefixHintBinding {
    KvPrefixHintIdentity owner;
    std::string calibration_sha256;
    std::string prefix_sha256;
    std::uint64_t shared_bytes = 0;
    std::uint64_t selection_epoch = 0;
    std::uint64_t policy_epoch = 0;
    std::uint64_t revision = 0;
    std::uint64_t generation = 0;
    std::vector<Token> tokens;
};

// Wave-15Q Group C #1: redacted read-only snapshot from KvPrefixHintReceiver::Inspect.
// Omits raw session IDs and token contents.
struct KvPrefixHintInspectMetrics {
    std::size_t payload_bytes = 0;
    std::size_t metadata_overhead_bytes = 0;
    std::size_t retained_bytes = 0;
    std::size_t token_count = 0;
    std::uint64_t reuse_count = 0;
    std::size_t shared_prefix_children = 0;
    std::uint64_t last_access_ms = 0;
    bool soft_lease_active = false;
    std::uint64_t soft_lease_expires_ms = 0;
    double last_restore_ms = 0.0;
    double predicted_restore_ms = 0.0;
    double recompute_ms = 0.0;
    double value_score = 0.0;
    std::size_t pin_count = 0;
    std::size_t dft_state_blob_bytes = 0;
    std::size_t mtp_pending_h_len = 0;
    std::uint64_t pinned_entries = 0;
    std::size_t session_total_bytes = 0;
};

// Layout-verified public POD mirrors for Wave-15I Q8_0 lm_head and CPLM tree row verification.
// Kept independent of internal AVX2 / llama.cpp headers so llamacpp_backend.h stays portable.
struct alignas(4) Q8LmHeadActBlock {
    float d = 0.0F;
    std::int8_t code[32]{};
};
struct Q8LmHeadTopKItem {
    float z = 0.0F;
    std::int32_t id = -1;
};
struct TreeDraftProposal {
    Token token = -1;
    double weight = 0.0;
};
struct TreeDraftDraw {
    Token token = -1;
    bool accepted = false;
    int attempts = 0;
};

// Wave-15Q Group B: deterministic RDNA2 iGPU vs CCD1 AVX2 W2 repack tier selection.
enum class W2RepackExecutionTier : std::uint8_t {
    kCpuCcd1Avx2 = 0,
    kIgpuRdna2Background = 1,
};

struct W2RepackTierDecision {
    W2RepackExecutionTier tier = W2RepackExecutionTier::kCpuCcd1Avx2;
    std::size_t group_count = 0;
    bool meets_2048_floor = false;
    bool igpu_isolated_verified = false;
    double estimated_ccd1_us = 0.0;
    double estimated_igpu_us = 0.0;
    const char* reason = "below_2048_group_floor";
};

[[nodiscard]] W2RepackTierDecision SelectW2RepackExecutionTier(
    std::size_t group_count,
    bool igpu_available,
    double ccd1_us_per_group = 0.15071,
    bool training_active_zero_vram = false,
    double igpu_us_per_group = 0.02533,
    double igpu_dispatch_overhead_us = 40.0) noexcept;

[[nodiscard]] W2RepackTierDecision SelectW2RepackExecutionTierWithPin(
    std::size_t group_count,
    const sonder::inference::VulkanIgpuPin& pin,
    std::span<const sonder::inference::VulkanIgpuPin::Observed> observed_devices,
    double ccd1_us_per_group = 0.15071,
    bool training_active_zero_vram = false,
    double igpu_us_per_group = 0.02533,
    double igpu_dispatch_overhead_us = 40.0) noexcept;

// Wave-15O Group A: opt-in background CCD1-pinned W2 Had32 scale-repack diagnostics.
struct W2RepackDiagnostics {
    std::uint64_t calls = 0;
    std::uint64_t pq2_groups = 0;  // 4 Had32 32-element groups per 128-element PQ2_0 wire block
    std::uint64_t q4_groups = 0;   // 1 Had32 32-element group per 32-element Q4_0 wire block
    bool ccd1_pinned = false;
    std::uint64_t last_elapsed_us = 0;
};

// Wave-15O Group B: bounded opt-in wave15n_lazy_tree2 policy & dispatch diagnostics.
struct Tree2LazyDiagnostics {
    bool active = false;
    std::uint64_t calls = 0;
    std::uint64_t ordinary_b1 = 0;
    std::uint64_t root_b2 = 0;
    std::uint64_t preview_evals = 0;
    std::uint64_t greedy_fixed_b3_plus = 0;
    std::uint64_t fallback_uncalibrated = 0;
    std::string schema{};
    std::string sha256{};
};

struct Wave15nLazyDraft {
    std::int32_t primary = -1;
    std::int32_t sibling = -1;
    std::int32_t child = -1;
    double first_weight = 0.0;
    double second_weight = 0.0;
    double prob_primary = 0.0;
    double prob_sibling = 0.0;
    double prob_child_given_primary = 0.0;
};

struct Wave15nLazyEvalRequest {
    std::span<const std::int32_t> history{};
    int uni_decile = 0;  // 0..10
    int bi_decile = 0;   // 0..10
    int vocab = 0;
    int blocks = 1;
    int remaining = 1;
    float temperature = 0.0F;
    std::int32_t eos_token_id = -1;
    std::int32_t sep_token_id = -1;
    std::array<double, 4> head_batch_costs{};
    double preview_cost = 0.0;
    std::array<float, 66u * 2u> survival_pairs{};  // flattened [primary, joint] per slot
    double root_cut = 0.0;
    double child_cut = 0.0;
    std::string_view schema{};
    std::string_view sha256{};
    const void* w15k_weights = nullptr;
    std::size_t w15k_weight_count = 0;
    const void* w15k_acts = nullptr;
    std::size_t w15k_act_count = 0;
    std::uint64_t rng_seed = 0x12345678ULL;
    std::array<double, 20> accept_uniforms{};
    bool has_greedy_fixed_budget = false;
    bool greedy_dynamic_opt_in = true;
    int greedy_fixed_budget = 2;
};

struct Wave15nLazyEvalResult {
    bool used_lazy_policy = false;
    bool fallback_uncalibrated = false;
    std::uint8_t action = 0;  // 0=ordinary, 1=root, 2=preview
    int selected_budget = 1;  // 1..4
    bool configured_ok = false;
    bool resolved_ok = false;
    int emitted_count = 0;
    std::array<std::int32_t, 3> emitted_tokens{};
    int attempts = 0;
    int accepted = 0;
    int retries = 0;
};

// Wave-15M Rank #2: bounded Radix soft-lease renewal counters (no session/prefix text).
struct RadixSoftLeaseDiagnostics {
    std::uint64_t renewals_ok = 0;
    std::uint64_t renewals_missed = 0;
    std::uint64_t pinned_entries = 0;
    std::uint64_t hint_pinned_entries = 0;
    std::size_t active_leases = 0;
    std::size_t session_soft_lease_cap_bytes = 0;
};

// Wave-15M Rank #6: validated live Radix cache-policy update & sanitized snapshot.
struct RadixCachePolicyUpdate {
    std::uint64_t default_soft_lease_ttl_ms = 30'000;
    std::uint64_t max_soft_lease_ttl_ms = 120'000;
    double max_session_soft_lease_fraction = 0.50;
    std::size_t max_session_soft_lease_bytes = 0;
    double max_session_cache_fraction = 1.0;
    double soft_lease_boost = 4.0;
    double recency_half_life_ms = 60'000.0;
};

struct RadixCachePolicySnapshot {
    std::uint64_t revision = 0;
    std::uint64_t default_soft_lease_ttl_ms = 30'000;
    std::uint64_t max_soft_lease_ttl_ms = 120'000;
    double max_session_soft_lease_fraction = 0.50;
    std::size_t max_session_soft_lease_bytes = 0;
    double max_session_cache_fraction = 1.0;
    double soft_lease_boost = 4.0;
    double recency_half_life_ms = 60'000.0;
};

// Wave-15M lane03: hybrid Q4_0+PQ2_0 MoE vcache tiering diagnostics.
struct HybridMoeVcacheDiagnostics {
    bool compiled = false;
    std::uint64_t executed = 0;
    std::uint64_t hot_q4_experts = 0;
    std::uint64_t cold_pq2_experts = 0;
};

[[nodiscard]] std::string FormatCachedPrefixExplanationJson(const CachedPrefixExplanation& exp) noexcept;

// Pure eligibility helper for Wave-15L PQ2_0 x Q8_0 routed CPU MoE capacity tier.
[[nodiscard]] inline Pq2RoutedCpuMoeDiagnostics EvaluatePq2RoutedCpuMoeEligibility(
    bool requested, bool compiled, bool cpu_only, bool has_avx2,
    bool has_pq2_bank, bool layout_compatible,
    bool down_had32 = false, std::uint64_t resident_bytes = 0) {
    Pq2RoutedCpuMoeDiagnostics out{};
    out.requested = requested;
    out.compiled = compiled;
    out.down_had32 = down_had32;
    out.resident_bytes = resident_bytes;
    if (!requested) {
        out.fallback_reason = "disabled";
        return out;
    }
    if (!compiled) {
        out.fallback_reason = "wave15l_not_compiled";
        return out;
    }
    if (!cpu_only) {
        out.fallback_reason = "gpu_offload_active";
        return out;
    }
    if (!has_avx2) {
        out.fallback_reason = "missing_avx2_fma_f16c";
        return out;
    }
    if (!has_pq2_bank) {
        out.fallback_reason = "no_pq2_bank_loaded";
        return out;
    }
    if (!layout_compatible) {
        out.fallback_reason = "incompatible_layer_layout";
        return out;
    }
    out.effective = true;
    return out;
}

// Pure eligibility helper for CPU Q4 MoE SwiGLU fusion (Wave-16 lane07 Rank 2).
[[nodiscard]] inline FusedQ4CpuMoeDiagnostics EvaluateFusedQ4CpuMoeEligibility(
    bool requested, bool cpu_only, bool has_avx2, bool layout_compatible) {
    FusedQ4CpuMoeDiagnostics out{};
    out.requested = requested;
    if (!requested) {
        out.fallback_reason = "disabled";
        return out;
    }
    if (!cpu_only) {
        out.fallback_reason = "gpu_offload_active";
        return out;
    }
    if (!has_avx2) {
        out.fallback_reason = "missing_avx2_fma_f16c";
        return out;
    }
    if (!layout_compatible) {
        out.fallback_reason = "unsupported_model_layout";
        return out;
    }
    out.effective = true;
    return out;
}

// Pure eligibility helper for opt-in Wave-33 adaptive Top-P routed CPU MoE.
[[nodiscard]] inline AdaptiveCpuMoeDiagnostics EvaluateAdaptiveCpuMoeEligibility(
    bool requested, float top_p, int max_k, bool fused_q4_requested,
    bool fused_q4_effective, std::string_view fused_q4_fallback_reason) {
    AdaptiveCpuMoeDiagnostics out{};
    out.requested = requested;
    if (!requested) {
        out.fallback_reason = "disabled";
        return out;
    }
    out.top_p = top_p;
    out.min_k = 1;
    out.max_k = max_k;
    if (!fused_q4_requested) {
        out.fallback_reason = "fused_q4_cpu_moe_disabled";
        return out;
    }
    if (!fused_q4_effective) {
        out.fallback_reason = fused_q4_fallback_reason.empty()
                                  ? std::string("unsupported_model_layout")
                                  : std::string(fused_q4_fallback_reason);
        return out;
    }
    out.effective = true;
    return out;
}

// Diagnostics from `PlanLatencyAwareBatchStep`'s `AdaptiveBudgetDecision` (Wave-16 lane07 Rank 6).
struct BatchPlannerDiagnostics {
    std::uint64_t planned_steps = 0;
    std::uint64_t observed_steps = 0;
    std::uint64_t floor_bound_steps = 0;
    std::uint64_t starvation_floor_steps = 0;
    std::uint64_t min_chunk_floor_steps = 0;
    std::uint64_t retry_steps = 0;
    std::uint64_t aborted_plans = 0;
    std::uint64_t active_preemptions = 0;
    std::uint64_t preemption_spills = 0;
    std::uint64_t preemption_recomputes = 0;
    std::uint64_t preemption_budget_exceeded = 0;
    std::uint64_t preemption_requeue_limit_hits = 0;
    std::uint64_t preemption_protected_bypasses = 0;
    double last_predicted_step_ms = 0.0;
    double last_observed_step_ms = 0.0;
    double last_target_itl_ms = 0.0;
    double last_preemption_recompute_cost_us = 0.0;
    double last_preemption_spill_cost_us = 0.0;
    std::int32_t last_effective_budget = 0;
    std::int32_t last_prefill_budget = 0;
    bool last_used_cost_estimator = false;
    bool last_used_fallback_default = false;
    bool has_last_preemption_choice = false;
    bool last_preemption_used_spill = false;
    double estimator_last_observed_ms = 0.0;
    std::uint64_t estimator_total_samples = 0;
    std::uint64_t estimator_decode_samples = 0;
    std::uint64_t estimator_mixed_samples = 0;
    double estimator_base_ms = 0.0;
    double estimator_ms_per_decode_token = 0.0;
    double estimator_ms_per_kv_ktoken = 0.0;
    std::uint64_t spec_batch_suspends = 0;
    std::uint64_t spec_permanently_disabled_slots = 0;
    std::uint64_t spec_max_low_concurrency_steps = 0;
    std::uint64_t spec_reactivations = 0;
    std::uint8_t spec_last_suspend_reason = 0;
};

// Bounded aggregate CPLM scorer diagnostics (Wave-16 lane07 Rank 11; zero token IDs/contents).
struct CplmDiagnostics {
    std::uint64_t scored_tokens = 0;
    std::uint64_t total_touched_vocab = 0;
    std::uint64_t max_touched_vocab = 0;
    std::uint64_t last_touched_vocab = 0;
    std::uint64_t q8_projection_bytes = 0;
    std::uint64_t max_pointer_key_bytes = 0;
    std::uint64_t resident_payload_bytes = 0;
};

// Cumulative per-loaded-context compact sliding-window rollback diagnostics (W19-N04).
// `compact_active` is false when compact SWA is unavailable/inactive (omitted from status JSON).
struct SwaRollbackDiagnostics {
    bool compact_active = false;
    std::uint64_t rollback_checks = 0;
    std::uint64_t rollback_rejections = 0;
};

// Bounded read-only SuffixMatcher adaptive cost diagnostics (Wave-15K Rank #13).
struct SuffixCostDiagnostics {
    bool active = false;
    double baseline_ms_per_tok = 0.0;
    double suffix_ms_per_tok = 0.0;
    std::uint32_t baseline_samples = 0;
    std::uint32_t suffix_samples = 0;
    std::uint32_t regression_count = 0;
    bool cost_paused = false;
    // Latest sampled matcher lifetime gauge; replacement can lower it.
    std::uint64_t latest_matcher_session_ring_compactions = 0;
};

// Telemetry counters for prefix-cache context checkpoints and host-RAM LRU tier.
struct PrefixCheckpointCounters {
    std::uint64_t checkpoints_planned = 0;
    std::uint64_t checkpoints_captured = 0;
    std::uint64_t captured_bytes = 0;
    std::uint64_t slot_hits = 0;
    std::uint64_t host_hits = 0;
    std::uint64_t misses = 0;
    std::uint64_t restored_tokens = 0;
    std::uint64_t host_puts = 0;
    std::uint64_t host_evictions = 0;
    std::uint64_t host_rejected = 0;
    std::uint64_t host_bytes = 0;
    std::uint64_t host_entries = 0;
};

// Runtime counters and active limits for the native Generate() pending queue.
struct QueueStats {
    std::size_t pending_requests = 0;
    std::size_t pending_prompt_bytes = 0;
    std::size_t max_pending_requests = 0;
    std::size_t max_pending_prompt_bytes = 0;
    std::uint64_t rejected_requests = 0;
    std::uint64_t cancelled_pending_requests = 0;
};

// Wave-10 Rank #2: instantaneous bounded ngram_mod draft cap observed under table ownership.
struct NgramModDiagnostics {
    bool active = false;
    std::size_t current_draft_cap = 0;
};

// Bounded read-only ConcurrentSpecCostGate regression diagnostics (Wave-15Z).
struct ConcurrentSpecCostDiagnostics {
    double plain_ms_per_tok_ema = 0.0;
    double spec_ms_per_tok_ema = 0.0;
    std::uint32_t plain_samples = 0;
    std::uint32_t spec_samples = 0;
    std::uint32_t cooldown_remaining = 0;
    std::uint32_t regression_trips = 0;
    bool regressed = false;
};

// Per-model backend stats snapshot keyed by `model_id` (Daybreak Rank 9).
struct ModelBackendStatsSnapshot {
    std::uint64_t model_id = 0;
    QueueStats queue_stats{};
    PrefixCoalescerStats prefix_coalescer_stats{};
    SharedPrefixDecodeStats shared_prefix_decode_stats{};
    PrefixCheckpointCounters prefix_checkpoint_stats{};
    std::uint64_t kv_observe_dropped = 0;
    FusedQ4CpuMoeDiagnostics fused_q4_moe{};
    AdaptiveCpuMoeDiagnostics adaptive_cpu_moe{};
    Pq2RoutedCpuMoeDiagnostics pq2_routed_moe{};
    FusedQ8LmHeadDiagnostics fused_q8_lm_head{};
    TreeDraftVerifyDiagnostics tree_draft_verify{};
    RadixSoftLeaseDiagnostics radix_soft_leases{};
    RadixCachePolicySnapshot radix_cache_policy{};
    HybridMoeVcacheDiagnostics hybrid_moe_vcache{};
    sonder::inference::SpeculativeDistributionDiagnostics spec_dist{};
    BatchPlannerDiagnostics batch_planner{};
    CplmDiagnostics cplm{};
    SwaRollbackDiagnostics swa_rollback{};
    SuffixCostDiagnostics suffix_cost{};
    NgramModDiagnostics ngram_mod{};
    W2RepackDiagnostics w2_repack{};
    Tree2LazyDiagnostics tree2_lazy{};
    ConcurrentSpecCostDiagnostics concurrent_spec_cost_gate{};
};

// Aggregates snapshots for currently active models without letting idle models clobber `last_*` fields.
[[nodiscard]] inline ModelBackendStatsSnapshot AggregateModelBackendStats(
    std::span<const ModelBackendStatsSnapshot> snapshots) {
    ModelBackendStatsSnapshot agg{};
    double conc_plain_wsum = 0.0;
    std::uint64_t conc_plain_w = 0u;
    double conc_spec_wsum = 0.0;
    std::uint64_t conc_spec_w = 0u;
    std::uint64_t conc_plain_samples = 0u;
    std::uint64_t conc_spec_samples = 0u;
    std::uint64_t conc_regression_trips = 0u;
    for (const ModelBackendStatsSnapshot& s : snapshots) {
        agg.queue_stats.pending_requests += s.queue_stats.pending_requests;
        agg.queue_stats.pending_prompt_bytes += s.queue_stats.pending_prompt_bytes;
        if (s.queue_stats.max_pending_requests > agg.queue_stats.max_pending_requests) {
            agg.queue_stats.max_pending_requests = s.queue_stats.max_pending_requests;
        }
        if (s.queue_stats.max_pending_prompt_bytes > agg.queue_stats.max_pending_prompt_bytes) {
            agg.queue_stats.max_pending_prompt_bytes = s.queue_stats.max_pending_prompt_bytes;
        }
        agg.queue_stats.rejected_requests += s.queue_stats.rejected_requests;
        agg.queue_stats.cancelled_pending_requests += s.queue_stats.cancelled_pending_requests;

        agg.prefix_coalescer_stats.coalesced_groups += s.prefix_coalescer_stats.coalesced_groups;
        agg.prefix_coalescer_stats.coalesced_followers += s.prefix_coalescer_stats.coalesced_followers;
        agg.prefix_coalescer_stats.coalesced_tokens_saved += s.prefix_coalescer_stats.coalesced_tokens_saved;
        agg.prefix_coalescer_stats.coalesce_fallbacks_timeout += s.prefix_coalescer_stats.coalesce_fallbacks_timeout;
        agg.prefix_coalescer_stats.coalesce_fallbacks_producer_failed +=
            s.prefix_coalescer_stats.coalesce_fallbacks_producer_failed;
        agg.prefix_coalescer_stats.active_groups += s.prefix_coalescer_stats.active_groups;
        agg.prefix_coalescer_stats.active_slots += s.prefix_coalescer_stats.active_slots;
        agg.prefix_coalescer_stats.producer_slots += s.prefix_coalescer_stats.producer_slots;
        agg.prefix_coalescer_stats.held_follower_slots += s.prefix_coalescer_stats.held_follower_slots;

        agg.shared_prefix_decode_stats.fused_decode_steps += s.shared_prefix_decode_stats.fused_decode_steps;
        agg.shared_prefix_decode_stats.fused_decode_groups += s.shared_prefix_decode_stats.fused_decode_groups;
        agg.shared_prefix_decode_stats.active_coalesced_agents +=
            s.shared_prefix_decode_stats.active_coalesced_agents;
        if (s.shared_prefix_decode_stats.peak_coalesced_agents >
            agg.shared_prefix_decode_stats.peak_coalesced_agents) {
            agg.shared_prefix_decode_stats.peak_coalesced_agents = s.shared_prefix_decode_stats.peak_coalesced_agents;
        }
        agg.shared_prefix_decode_stats.cumulative_coalesced_agent_steps +=
            s.shared_prefix_decode_stats.cumulative_coalesced_agent_steps;
        agg.shared_prefix_decode_stats.kv_token_reads_saved += s.shared_prefix_decode_stats.kv_token_reads_saved;
        agg.shared_prefix_decode_stats.executed_kv_token_reads_saved +=
            s.shared_prefix_decode_stats.executed_kv_token_reads_saved;
        agg.shared_prefix_decode_stats.planned_saved_kv_bytes += s.shared_prefix_decode_stats.planned_saved_kv_bytes;
        agg.shared_prefix_decode_stats.executed_saved_kv_bytes += s.shared_prefix_decode_stats.executed_saved_kv_bytes;

        agg.prefix_checkpoint_stats.checkpoints_planned += s.prefix_checkpoint_stats.checkpoints_planned;
        agg.prefix_checkpoint_stats.checkpoints_captured += s.prefix_checkpoint_stats.checkpoints_captured;
        agg.prefix_checkpoint_stats.captured_bytes += s.prefix_checkpoint_stats.captured_bytes;
        agg.prefix_checkpoint_stats.slot_hits += s.prefix_checkpoint_stats.slot_hits;
        agg.prefix_checkpoint_stats.host_hits += s.prefix_checkpoint_stats.host_hits;
        agg.prefix_checkpoint_stats.misses += s.prefix_checkpoint_stats.misses;
        agg.prefix_checkpoint_stats.restored_tokens += s.prefix_checkpoint_stats.restored_tokens;
        agg.prefix_checkpoint_stats.host_puts += s.prefix_checkpoint_stats.host_puts;
        agg.prefix_checkpoint_stats.host_evictions += s.prefix_checkpoint_stats.host_evictions;
        agg.prefix_checkpoint_stats.host_rejected += s.prefix_checkpoint_stats.host_rejected;
        agg.prefix_checkpoint_stats.host_bytes += s.prefix_checkpoint_stats.host_bytes;
        agg.prefix_checkpoint_stats.host_entries += s.prefix_checkpoint_stats.host_entries;

        agg.kv_observe_dropped += s.kv_observe_dropped;

        agg.fused_q4_moe.requested = agg.fused_q4_moe.requested || s.fused_q4_moe.requested;
        agg.fused_q4_moe.effective = agg.fused_q4_moe.effective || s.fused_q4_moe.effective;
        agg.fused_q4_moe.executed += s.fused_q4_moe.executed;
        agg.fused_q4_moe.down_had32 = agg.fused_q4_moe.down_had32 || s.fused_q4_moe.down_had32;
        if (!s.fused_q4_moe.down_encoding.empty() && s.fused_q4_moe.down_encoding != "native") {
            agg.fused_q4_moe.down_encoding = s.fused_q4_moe.down_encoding;
        }
        agg.fused_q4_moe.resident_bytes += s.fused_q4_moe.resident_bytes;
        if (!s.fused_q4_moe.fallback_reason.empty()) {
            agg.fused_q4_moe.fallback_reason = s.fused_q4_moe.fallback_reason;
        }
        agg.adaptive_cpu_moe.requested = agg.adaptive_cpu_moe.requested || s.adaptive_cpu_moe.requested;
        agg.adaptive_cpu_moe.effective = agg.adaptive_cpu_moe.effective || s.adaptive_cpu_moe.effective;
        if (s.adaptive_cpu_moe.top_p > agg.adaptive_cpu_moe.top_p) {
            agg.adaptive_cpu_moe.top_p = s.adaptive_cpu_moe.top_p;
        }
        if (s.adaptive_cpu_moe.max_k > agg.adaptive_cpu_moe.max_k) {
            agg.adaptive_cpu_moe.max_k = s.adaptive_cpu_moe.max_k;
        }
        agg.adaptive_cpu_moe.tokens += s.adaptive_cpu_moe.tokens;
        agg.adaptive_cpu_moe.active_experts += s.adaptive_cpu_moe.active_experts;
        agg.adaptive_cpu_moe.k1_hits += s.adaptive_cpu_moe.k1_hits;
        agg.adaptive_cpu_moe.k3_4_hits += s.adaptive_cpu_moe.k3_4_hits;
        agg.adaptive_cpu_moe.shortfall_hits += s.adaptive_cpu_moe.shortfall_hits;
        agg.adaptive_cpu_moe.mean_active_k =
            agg.adaptive_cpu_moe.tokens > 0u
                ? static_cast<double>(agg.adaptive_cpu_moe.active_experts) /
                      static_cast<double>(agg.adaptive_cpu_moe.tokens)
                : 0.0;
        if (agg.adaptive_cpu_moe.effective) {
            agg.adaptive_cpu_moe.fallback_reason.clear();
        } else if (!s.adaptive_cpu_moe.fallback_reason.empty()) {
            if (agg.adaptive_cpu_moe.fallback_reason.empty() ||
                (agg.adaptive_cpu_moe.fallback_reason == "disabled" &&
                 s.adaptive_cpu_moe.fallback_reason != "disabled") ||
                (s.adaptive_cpu_moe.fallback_reason != "disabled" &&
                 s.adaptive_cpu_moe.fallback_reason < agg.adaptive_cpu_moe.fallback_reason)) {
                agg.adaptive_cpu_moe.fallback_reason = s.adaptive_cpu_moe.fallback_reason;
            }
        }
        agg.pq2_routed_moe.requested = agg.pq2_routed_moe.requested || s.pq2_routed_moe.requested;
        agg.pq2_routed_moe.compiled = agg.pq2_routed_moe.compiled || s.pq2_routed_moe.compiled;
        agg.pq2_routed_moe.effective = agg.pq2_routed_moe.effective || s.pq2_routed_moe.effective;
        agg.pq2_routed_moe.down_had32 = agg.pq2_routed_moe.down_had32 || s.pq2_routed_moe.down_had32;
        agg.pq2_routed_moe.executed += s.pq2_routed_moe.executed;
        agg.pq2_routed_moe.resident_bytes += s.pq2_routed_moe.resident_bytes;
        if (!s.pq2_routed_moe.fallback_reason.empty()) {
            agg.pq2_routed_moe.fallback_reason = s.pq2_routed_moe.fallback_reason;
        }
        if (s.ngram_mod.active) {
            agg.ngram_mod.active = true;
            agg.ngram_mod.current_draft_cap = s.ngram_mod.current_draft_cap;
        }
        agg.fused_q8_lm_head.calls += s.fused_q8_lm_head.calls;
        agg.fused_q8_lm_head.hits += s.fused_q8_lm_head.hits;
        agg.fused_q8_lm_head.fallbacks += s.fused_q8_lm_head.fallbacks;
        agg.fused_q8_lm_head.topk_gumbel_calls += s.fused_q8_lm_head.topk_gumbel_calls;
        agg.fused_q8_lm_head.topk_gumbel_hits += s.fused_q8_lm_head.topk_gumbel_hits;
        agg.fused_q8_lm_head.topk_gumbel_fallbacks += s.fused_q8_lm_head.topk_gumbel_fallbacks;
        agg.fused_q8_lm_head.wave15i_calls += s.fused_q8_lm_head.wave15i_calls;
        agg.fused_q8_lm_head.wave15i_hits += s.fused_q8_lm_head.wave15i_hits;
        agg.fused_q8_lm_head.wave15i_fallbacks += s.fused_q8_lm_head.wave15i_fallbacks;
        agg.tree_draft_verify.calls += s.tree_draft_verify.calls;
        agg.tree_draft_verify.invalid_fallbacks += s.tree_draft_verify.invalid_fallbacks;
        agg.tree_draft_verify.accepted_draws += s.tree_draft_verify.accepted_draws;
        agg.tree_draft_verify.resampled_draws += s.tree_draft_verify.resampled_draws;
        agg.tree_draft_verify.total_attempts += s.tree_draft_verify.total_attempts;
        agg.radix_soft_leases.renewals_ok += s.radix_soft_leases.renewals_ok;
        agg.radix_soft_leases.renewals_missed += s.radix_soft_leases.renewals_missed;
        agg.radix_soft_leases.pinned_entries += s.radix_soft_leases.pinned_entries;
        agg.radix_soft_leases.hint_pinned_entries += s.radix_soft_leases.hint_pinned_entries;
        agg.radix_soft_leases.active_leases += s.radix_soft_leases.active_leases;
        agg.radix_soft_leases.session_soft_lease_cap_bytes =
            std::max(agg.radix_soft_leases.session_soft_lease_cap_bytes,
                     s.radix_soft_leases.session_soft_lease_cap_bytes);
        if (s.radix_cache_policy.revision >= agg.radix_cache_policy.revision) {
            agg.radix_cache_policy = s.radix_cache_policy;
        }
        agg.hybrid_moe_vcache.compiled = agg.hybrid_moe_vcache.compiled || s.hybrid_moe_vcache.compiled;
        agg.hybrid_moe_vcache.executed += s.hybrid_moe_vcache.executed;
        agg.hybrid_moe_vcache.hot_q4_experts =
            std::max(agg.hybrid_moe_vcache.hot_q4_experts, s.hybrid_moe_vcache.hot_q4_experts);
        agg.hybrid_moe_vcache.cold_pq2_experts =
            std::max(agg.hybrid_moe_vcache.cold_pq2_experts, s.hybrid_moe_vcache.cold_pq2_experts);
        if (s.spec_dist.sample_count > 0u) {
            const double prev_n = static_cast<double>(agg.spec_dist.sample_count);
            const double cur_n = static_cast<double>(s.spec_dist.sample_count);
            const double tot_n = prev_n + cur_n;
            agg.spec_dist.mean_expected_acceptance =
                (agg.spec_dist.mean_expected_acceptance * prev_n +
                 s.spec_dist.mean_expected_acceptance * cur_n) / tot_n;
            agg.spec_dist.mean_tv_distance =
                (agg.spec_dist.mean_tv_distance * prev_n +
                 s.spec_dist.mean_tv_distance * cur_n) / tot_n;
            agg.spec_dist.observed_accept_rate =
                (agg.spec_dist.observed_accept_rate * prev_n +
                 s.spec_dist.observed_accept_rate * cur_n) / tot_n;
            agg.spec_dist.sample_count += s.spec_dist.sample_count;
            agg.spec_dist.window_capacity = std::max(agg.spec_dist.window_capacity, s.spec_dist.window_capacity);
            agg.spec_dist.verifier_mode = s.spec_dist.verifier_mode;
            agg.spec_dist.finite = agg.spec_dist.finite && s.spec_dist.finite;
        }

        if (s.swa_rollback.compact_active) {
            agg.swa_rollback.compact_active = true;
            agg.swa_rollback.rollback_checks += s.swa_rollback.rollback_checks;
            agg.swa_rollback.rollback_rejections += s.swa_rollback.rollback_rejections;
        }
        if (s.suffix_cost.active) {
            agg.suffix_cost.active = true;
            agg.suffix_cost.latest_matcher_session_ring_compactions =
                std::max(agg.suffix_cost.latest_matcher_session_ring_compactions,
                         s.suffix_cost.latest_matcher_session_ring_compactions);
            agg.suffix_cost.baseline_samples += s.suffix_cost.baseline_samples;
            agg.suffix_cost.suffix_samples += s.suffix_cost.suffix_samples;
            agg.suffix_cost.regression_count += s.suffix_cost.regression_count;
            agg.suffix_cost.cost_paused = agg.suffix_cost.cost_paused || s.suffix_cost.cost_paused;
            if (s.suffix_cost.baseline_samples > 0u) {
                agg.suffix_cost.baseline_ms_per_tok = s.suffix_cost.baseline_ms_per_tok;
            }
            if (s.suffix_cost.suffix_samples > 0u) {
                agg.suffix_cost.suffix_ms_per_tok = s.suffix_cost.suffix_ms_per_tok;
            }
        }

        const auto sat_add_u64 = [](std::uint64_t& dst, std::uint64_t delta) noexcept {
            dst = (dst > std::numeric_limits<std::uint64_t>::max() - delta)
                      ? std::numeric_limits<std::uint64_t>::max()
                      : (dst + delta);
        };
        sat_add_u64(agg.batch_planner.planned_steps, s.batch_planner.planned_steps);
        sat_add_u64(agg.batch_planner.observed_steps, s.batch_planner.observed_steps);
        sat_add_u64(agg.batch_planner.floor_bound_steps, s.batch_planner.floor_bound_steps);
        sat_add_u64(agg.batch_planner.starvation_floor_steps, s.batch_planner.starvation_floor_steps);
        sat_add_u64(agg.batch_planner.min_chunk_floor_steps, s.batch_planner.min_chunk_floor_steps);
        sat_add_u64(agg.batch_planner.retry_steps, s.batch_planner.retry_steps);
        sat_add_u64(agg.batch_planner.aborted_plans, s.batch_planner.aborted_plans);
        sat_add_u64(agg.batch_planner.active_preemptions, s.batch_planner.active_preemptions);
        sat_add_u64(agg.batch_planner.preemption_spills, s.batch_planner.preemption_spills);
        sat_add_u64(agg.batch_planner.preemption_recomputes, s.batch_planner.preemption_recomputes);
        sat_add_u64(agg.batch_planner.preemption_budget_exceeded, s.batch_planner.preemption_budget_exceeded);
        sat_add_u64(agg.batch_planner.preemption_requeue_limit_hits, s.batch_planner.preemption_requeue_limit_hits);
        sat_add_u64(agg.batch_planner.preemption_protected_bypasses, s.batch_planner.preemption_protected_bypasses);
        if (s.batch_planner.has_last_preemption_choice ||
            s.batch_planner.preemption_spills > 0u ||
            s.batch_planner.preemption_recomputes > 0u) {
            agg.batch_planner.has_last_preemption_choice = true;
            agg.batch_planner.last_preemption_recompute_cost_us = s.batch_planner.last_preemption_recompute_cost_us;
            agg.batch_planner.last_preemption_spill_cost_us = s.batch_planner.last_preemption_spill_cost_us;
            agg.batch_planner.last_preemption_used_spill = s.batch_planner.last_preemption_used_spill;
        }
        if (s.batch_planner.observed_steps > 0u) {
            agg.batch_planner.last_predicted_step_ms = s.batch_planner.last_predicted_step_ms;
            agg.batch_planner.last_observed_step_ms = s.batch_planner.last_observed_step_ms;
            agg.batch_planner.last_target_itl_ms = s.batch_planner.last_target_itl_ms;
            agg.batch_planner.last_effective_budget = s.batch_planner.last_effective_budget;
            agg.batch_planner.last_prefill_budget = s.batch_planner.last_prefill_budget;
            agg.batch_planner.last_used_cost_estimator = s.batch_planner.last_used_cost_estimator;
            agg.batch_planner.last_used_fallback_default = s.batch_planner.last_used_fallback_default;
        }
        sat_add_u64(agg.batch_planner.estimator_total_samples, s.batch_planner.estimator_total_samples);
        sat_add_u64(agg.batch_planner.estimator_decode_samples, s.batch_planner.estimator_decode_samples);
        sat_add_u64(agg.batch_planner.estimator_mixed_samples, s.batch_planner.estimator_mixed_samples);
        sat_add_u64(agg.batch_planner.spec_batch_suspends, s.batch_planner.spec_batch_suspends);
        sat_add_u64(agg.batch_planner.spec_permanently_disabled_slots,
                    s.batch_planner.spec_permanently_disabled_slots);
        sat_add_u64(agg.batch_planner.spec_reactivations, s.batch_planner.spec_reactivations);
        if (s.batch_planner.spec_max_low_concurrency_steps > agg.batch_planner.spec_max_low_concurrency_steps) {
            agg.batch_planner.spec_max_low_concurrency_steps = s.batch_planner.spec_max_low_concurrency_steps;
        }
        if (s.batch_planner.spec_last_suspend_reason != 0u) {
            agg.batch_planner.spec_last_suspend_reason = s.batch_planner.spec_last_suspend_reason;
        }
        if (s.batch_planner.estimator_total_samples > 0u) {
            agg.batch_planner.estimator_last_observed_ms = s.batch_planner.estimator_last_observed_ms;
            if (std::isfinite(s.batch_planner.estimator_base_ms) && s.batch_planner.estimator_base_ms >= 0.0) {
                agg.batch_planner.estimator_base_ms = s.batch_planner.estimator_base_ms;
            }
            if (std::isfinite(s.batch_planner.estimator_ms_per_decode_token) &&
                s.batch_planner.estimator_ms_per_decode_token >= 0.0) {
                agg.batch_planner.estimator_ms_per_decode_token = s.batch_planner.estimator_ms_per_decode_token;
            }
            if (std::isfinite(s.batch_planner.estimator_ms_per_kv_ktoken) &&
                s.batch_planner.estimator_ms_per_kv_ktoken >= 0.0) {
                agg.batch_planner.estimator_ms_per_kv_ktoken = s.batch_planner.estimator_ms_per_kv_ktoken;
            }
        }

        agg.cplm.scored_tokens += s.cplm.scored_tokens;
        agg.cplm.total_touched_vocab += s.cplm.total_touched_vocab;
        if (s.cplm.max_touched_vocab > agg.cplm.max_touched_vocab) {
            agg.cplm.max_touched_vocab = s.cplm.max_touched_vocab;
        }
        if (s.cplm.scored_tokens > 0u) {
            agg.cplm.last_touched_vocab = s.cplm.last_touched_vocab;
        }
        agg.cplm.q8_projection_bytes =
            (agg.cplm.q8_projection_bytes > std::numeric_limits<std::uint64_t>::max() - s.cplm.q8_projection_bytes)
                ? std::numeric_limits<std::uint64_t>::max()
                : (agg.cplm.q8_projection_bytes + s.cplm.q8_projection_bytes);
        if (s.cplm.max_pointer_key_bytes > agg.cplm.max_pointer_key_bytes) {
            agg.cplm.max_pointer_key_bytes = s.cplm.max_pointer_key_bytes;
        }
        agg.cplm.resident_payload_bytes =
            (agg.cplm.resident_payload_bytes >
             std::numeric_limits<std::uint64_t>::max() - s.cplm.resident_payload_bytes)
                ? std::numeric_limits<std::uint64_t>::max()
                : (agg.cplm.resident_payload_bytes + s.cplm.resident_payload_bytes);

        if (s.w2_repack.calls > 0u) {
            agg.w2_repack.calls += s.w2_repack.calls;
            agg.w2_repack.pq2_groups += s.w2_repack.pq2_groups;
            agg.w2_repack.q4_groups += s.w2_repack.q4_groups;
            agg.w2_repack.ccd1_pinned = s.w2_repack.ccd1_pinned;
            if (s.w2_repack.last_elapsed_us > 0u) {
                agg.w2_repack.last_elapsed_us = s.w2_repack.last_elapsed_us;
            }
        }

        if (s.tree2_lazy.active || s.tree2_lazy.calls > 0u) {
            agg.tree2_lazy.active = agg.tree2_lazy.active || s.tree2_lazy.active;
            agg.tree2_lazy.calls += s.tree2_lazy.calls;
            agg.tree2_lazy.ordinary_b1 += s.tree2_lazy.ordinary_b1;
            agg.tree2_lazy.root_b2 += s.tree2_lazy.root_b2;
            agg.tree2_lazy.preview_evals += s.tree2_lazy.preview_evals;
            agg.tree2_lazy.greedy_fixed_b3_plus += s.tree2_lazy.greedy_fixed_b3_plus;
            agg.tree2_lazy.fallback_uncalibrated += s.tree2_lazy.fallback_uncalibrated;
            if (!s.tree2_lazy.schema.empty()) {
                agg.tree2_lazy.schema = s.tree2_lazy.schema;
            }
            if (!s.tree2_lazy.sha256.empty()) {
                agg.tree2_lazy.sha256 = s.tree2_lazy.sha256;
            }
        }

        const auto& cg = s.concurrent_spec_cost_gate;
        conc_plain_samples += cg.plain_samples;
        conc_spec_samples += cg.spec_samples;
        conc_regression_trips += cg.regression_trips;
        if (cg.plain_samples > 0u && std::isfinite(cg.plain_ms_per_tok_ema) &&
            cg.plain_ms_per_tok_ema > 0.0) {
            conc_plain_wsum += cg.plain_ms_per_tok_ema * static_cast<double>(cg.plain_samples);
            conc_plain_w += cg.plain_samples;
        }
        if (cg.spec_samples > 0u && std::isfinite(cg.spec_ms_per_tok_ema) &&
            cg.spec_ms_per_tok_ema > 0.0) {
            conc_spec_wsum += cg.spec_ms_per_tok_ema * static_cast<double>(cg.spec_samples);
            conc_spec_w += cg.spec_samples;
        }
        if (cg.cooldown_remaining > agg.concurrent_spec_cost_gate.cooldown_remaining) {
            agg.concurrent_spec_cost_gate.cooldown_remaining = cg.cooldown_remaining;
        }
        agg.concurrent_spec_cost_gate.regressed =
            agg.concurrent_spec_cost_gate.regressed || cg.regressed;
    }
    const auto clamp_u32 = [](std::uint64_t v) noexcept -> std::uint32_t {
        return static_cast<std::uint32_t>(
            std::min<std::uint64_t>(v, std::numeric_limits<std::uint32_t>::max()));
    };
    agg.concurrent_spec_cost_gate.plain_samples = clamp_u32(conc_plain_samples);
    agg.concurrent_spec_cost_gate.spec_samples = clamp_u32(conc_spec_samples);
    agg.concurrent_spec_cost_gate.regression_trips = clamp_u32(conc_regression_trips);
    if (conc_plain_w > 0u && std::isfinite(conc_plain_wsum) && conc_plain_wsum > 0.0) {
        const double avg = conc_plain_wsum / static_cast<double>(conc_plain_w);
        agg.concurrent_spec_cost_gate.plain_ms_per_tok_ema =
            (std::isfinite(avg) && avg > 0.0) ? avg : 0.0;
    }
    if (conc_spec_w > 0u && std::isfinite(conc_spec_wsum) && conc_spec_wsum > 0.0) {
        const double avg = conc_spec_wsum / static_cast<double>(conc_spec_w);
        agg.concurrent_spec_cost_gate.spec_ms_per_tok_ema =
            (std::isfinite(avg) && avg > 0.0) ? avg : 0.0;
    }
    return agg;
}

// One chat message for chat-template formatting (role: system, user,
// assistant, tool).
struct ChatTurn {
    std::string role;
    std::string content;
};

// Backend capabilities advertised to the core (see docs/BACKENDS.md).
struct Capabilities {
    bool tokenization = true;
    bool batched_prefill = true;
    bool streaming_decode = true;
    bool cancellation = true;
    bool kv_export = false;
    bool kv_import = false;
    bool prefix_reuse = true;
    bool speculative_decode = true;
    bool structured_output = true;
    bool embeddings = true;
    bool recurrent_checkpoint = true;
    bool continuous_batch_decode = true;
    bool logprobs = true;
    bool reranking = true;
    bool execution_checkpoint = true;
    bool selective_preemption = true;
};

// Severity of a llama.cpp/ggml log line. The values mirror ggml_log_level.
enum class LogLevel : int { kNone = 0, kDebug = 1, kInfo = 2, kWarn = 3, kError = 4, kCont = 5 };

// Destination of the llama.cpp log lines that pass the filter (warnings and
// errors; everything with SONDER_LLAMACPP_VERBOSE=1). `text` is a complete
// piece of text including its newline, valid for the call only. The sink is
// called from whatever thread llama.cpp logs on, so it must not block (queue
// the text and return) and must not throw. A null sink (the default) writes
// to stderr synchronously. Any thread.
using LogSink = void (*)(const char* text);
void SetLogSink(LogSink sink) noexcept;

// What llama.cpp's log callback does with one line: filters by `level`, then
// hands the text to the sink. Public so tests can drive it without a model.
void RouteLog(LogLevel level, const char* text);

class KvTelemetry;  // kv_telemetry.hpp

// Template-aware chat formatting types (chat_format.h; include it to call the chat-template
// members below).
struct ChatFmtRequest;
struct ChatFmtPlan;
class ChatFmtStream;
struct ChatTemplateInfo;

// FIM control tokens of a vocabulary; -1 (llama.cpp's LLAMA_TOKEN_NULL) means absent.
struct FimTokens {
    std::int32_t pre = -1;  // <|fim_prefix|>
    std::int32_t suf = -1;  // <|fim_suffix|>
    std::int32_t mid = -1;  // <|fim_middle|>
    std::int32_t pad = -1;  // <|fim_pad|>
    std::int32_t rep = -1;  // <|repo_name|>
    std::int32_t sep = -1;  // <|file_sep|>
    std::int32_t bos = -1;
    bool add_bos = false;
    // Prompt-style FIM needs all three of prefix, suffix and middle.
    [[nodiscard]] bool usable() const noexcept { return pre >= 0 && suf >= 0 && mid >= 0; }
};

class LlamaCppBackend {
public:
    LlamaCppBackend();
    ~LlamaCppBackend();
    LlamaCppBackend(const LlamaCppBackend&) = delete;
    LlamaCppBackend& operator=(const LlamaCppBackend&) = delete;
    LlamaCppBackend(LlamaCppBackend&&) noexcept;
    LlamaCppBackend& operator=(LlamaCppBackend&&) noexcept;

    [[nodiscard]] static std::string_view Name() noexcept { return "llama.cpp"; }
    [[nodiscard]] static std::string_view UpstreamVersion() noexcept;  // pinned tag
    [[nodiscard]] static Capabilities GetCapabilities() noexcept { return {}; }
    [[nodiscard]] static bool HasMtpBuildSupport() noexcept;
    [[nodiscard]] static bool HasMtmdBuildSupport() noexcept;
    // Devices ggml can see in this build (CPU always; CUDA/Vulkan/Metal when compiled in).
    [[nodiscard]] static std::vector<DeviceInfo> EnumerateDevices();
    // Parsed ggml device capability lines captured from llama.cpp/ggml log output
    // (including DEBUG-level `ggml_vulkan:` lines when SONDER_LLAMACPP_VERBOSE is unset).
    [[nodiscard]] static std::vector<sonder::inference::GgmlDeviceTelemetry> CapturedGgmlDevices();
    static void ClearCapturedGgmlDevices() noexcept;
    // Applies SelectDevices() to EnumerateDevices() and resolves the result.
    // `resolved` may come back empty on success (CPU only).
    [[nodiscard]] static Status ResolveModelDevices(const std::vector<std::string>& allowlist,
                                                    std::vector<void*>* resolved,
                                                    DeviceSelection* selection = nullptr);
    // Device the multimodal projector (mtmd/clip) must use for a resolved
    // device list: the selected main_gpu accelerator in SplitMode::kNone, else
    // the first non-CPU device, so the projector stays inside the allowlist.
    // nullptr when the list holds no accelerator (projector on CPU; the caller
    // must then also disable mtmd's GPU use, since a null device makes clip
    // pick any GPU, including an integrated one).
    [[nodiscard]] static void* ProjectorDevice(const std::vector<void*>& resolved,
                                               SplitMode split_mode = SplitMode::kLayer,
                                               std::int32_t main_gpu = 0);
    // Checks each ggml device name (non-empty, registered in this build via
    // ggml_backend_dev_by_name, at most llama_max_devices()). On success,
    // `resolved` (if non-null) receives one opaque ggml_backend_dev_t per
    // device, in order (not null-terminated). Needs no model file.
    [[nodiscard]] static Status ResolveDevices(const std::vector<std::string>& device_names,
                                               std::vector<void*>* resolved = nullptr);
    // Checks each override (non-empty valid regex, device present in this
    // build). On success, `buffer_types` (if non-null) receives one opaque
    // ggml buffer type per override, in order. Needs no model file.
    [[nodiscard]] static Status ResolveTensorOverrides(const std::vector<TensorOverride>& overrides,
                                                       std::vector<void*>* buffer_types = nullptr);
    [[nodiscard]] static std::string SystemInfo();
    // Model parameters Load() would use for `options`, and llama.cpp's own
    // llama_model_default_params(). Need no model file.
    [[nodiscard]] static ModelParamsSummary ModelParamsFor(const LoadOptions& options);
    [[nodiscard]] static ModelParamsSummary UpstreamModelDefaults();
    // Context parameters Load() would use for `options`, and llama.cpp's own
    // llama_context_default_params(). Need no model file.
    [[nodiscard]] static ContextParamsSummary ContextParamsFor(const LoadOptions& options);
    // Draft (MTP) context parameters InitMtp() would start from for `options`:
    // ContextParamsFor() with the draft-context overrides applied (no MoE cache,
    // MTP ctx_type, n_ctx = main_n_ctx, single-token output limits).
    [[nodiscard]] static ContextParamsSummary MtpContextParamsFor(const LoadOptions& options,
                                                                  std::uint32_t main_n_ctx);
    [[nodiscard]] static ContextParamsSummary UpstreamContextDefaults();

    Status Load(const LoadOptions& options);
    void Unload() noexcept;
    [[nodiscard]] bool IsLoaded() const noexcept;
    [[nodiscard]] bool HasMmproj() const noexcept;
    [[nodiscard]] std::uint32_t SlotCount() const noexcept;
    [[nodiscard]] SpeculativeVerificationMode RequestedSpecVerificationMode() const noexcept;
    [[nodiscard]] SpeculativeVerificationMode EffectiveSpecVerificationMode() const noexcept;
    [[nodiscard]] ModelInfo GetModelInfo() const;
    // The loaded model's block count as llama.cpp places layers over it
    // (n_layer_all: llama_model_n_layer + llama_model_n_layer_nextn, i.e. the GGUF
    // block_count) and how many of the last blocks are NextN/MTP blocks. Zeros when
    // no model is loaded; nextn is 0 on a build without MTP support.
    struct LayerInfo {
        std::int32_t block_count = 0;
        std::int32_t nextn_layers = 0;
    };
    [[nodiscard]] LayerInfo GetLayerInfo() const;
    // ggml names of the devices llama.cpp was actually given by the last successful
    // Load() (CPU entry included). Empty when n_gpu_layers was 0, the selection was
    // empty (CPU-only), or no model is loaded.
    [[nodiscard]] std::vector<std::string> EffectiveDeviceNames() const;
    [[nodiscard]] SpeculativeLoadInfo GetSpeculativeInfo() const;

    // parse_special: treat control-token text (e.g. "<|im_start|>") as the
    // special token rather than plain text; needed for chat-templated prompts.
    Status Tokenize(std::string_view text, bool add_special, std::vector<Token>& out,
                    bool parse_special = false) const;
    // special=true renders control tokens as their text (e.g. "<|im_end|>") instead of "".
    Status TokenToPiece(Token token, std::string& out, bool special = false) const;
    // Diagnostic/test hook: builds the sampler for `params` against the loaded vocab, feeds
    // `accepted` to its grammar sampler, then reports per vocab id whether the grammar leaves the
    // token unmasked (1) or masked (0). Without a grammar every token is unmasked. Works on
    // vocab-only loads. Returns the same errors Generate() would for invalid sampling params.
    Status ProbeGrammarMask(const SamplingParams& params, std::span<const Token> accepted,
                            std::vector<std::uint8_t>& allowed) const;
    // Accept-only form of ProbeGrammarMask: builds the sampler for `params` and feeds `accepted` to
    // its grammar sampler strictly (no rebuild on rejection). Ok when every token is accepted or
    // `params` has no grammar; kDecodeFailed "accepted tokens violate the grammar" on a rejection;
    // otherwise the same errors as ProbeGrammarMask. Computes no vocab mask (no n_vocab-sized
    // allocation), so it is cheap enough for a per-request decision. Works on vocab-only loads.
    Status ProbeGrammarAccepts(const SamplingParams& params, std::span<const Token> accepted) const;
    Status Detokenize(std::span<const Token> tokens, std::string& out, bool remove_special = false,
                      bool unparse_special = false) const;
    [[nodiscard]] bool IsEndOfGeneration(Token token) const;

    // Fill-in-the-middle control tokens of the loaded vocabulary (-1 = absent; all -1 when
    // nothing is loaded). `add_bos` and `bos` mirror llama_vocab_get_add_bos / llama_vocab_bos.
    [[nodiscard]] FimTokens GetFimTokens() const;

    // Chat template stored in the GGUF metadata (tokenizer.chat_template), or
    // empty when the model has none / nothing is loaded.
    [[nodiscard]] std::string ChatTemplate() const;
    // Formats `messages` with the model's chat template (llama.cpp's built-in
    // template matcher, not a Jinja engine). kInvalidArgument when the model
    // has no template or llama.cpp does not recognise it; callers fall back
    // to a generic prompt format in that case.
    Status ApplyChatTemplate(const std::vector<ChatTurn>& messages, bool add_assistant, std::string& out) const;
    // Same, with an explicit template: a Jinja template string or a built-in
    // name such as "chatml", "llama3", "mistral-v7". Needs no loaded model.
    static Status FormatChat(std::string_view chat_template, const std::vector<ChatTurn>& messages,
                             bool add_assistant, std::string& out);

    // Template-aware chat formatting through llama.cpp's Jinja chat stack (chat_format.h).
    // InitChatTemplates parses the loaded model's template, or `template_override_source` when
    // non-empty, and replaces any earlier result; failure is not fatal (GetChatTemplateInfo then
    // reports available=false and a bounded error) and the legacy ApplyChatTemplate path is
    // unaffected. kUnsupported when built without SONDER_LLAMACPP_CHAT_TEMPLATES. Call after
    // Load(); Unload() drops the templates (it waits for a call in flight, which then returns
    // normally). Not concurrent with Load.
    Status InitChatTemplates(std::string_view template_override_source = {});
    [[nodiscard]] ChatTemplateInfo GetChatTemplateInfo() const;
    // Renders `request` through the initialised templates (kUnsupported before InitChatTemplates
    // succeeded). Safe to call concurrently with itself, with InitChatTemplates and with Unload:
    // the call holds the model-lifetime lock shared until it returns, Unload takes it exclusively
    // before freeing the model, and a call that starts during or after Unload returns
    // kUnsupported. `stream` may outlive the backend.
    Status PlanChat(const ChatFmtRequest& request, ChatFmtPlan& plan, std::unique_ptr<ChatFmtStream>& stream) const;

    GenerateResult Generate(const GenerateRequest& request, const TokenCallback& on_token,
                            const CancelPredicate& should_cancel = {});

    // Computes dense embeddings for one or more tokenized inputs using an
    // isolated lazy multi-sequence embedding context so live KV prefix caches stay intact.
    Status Embed(const std::vector<std::vector<Token>>& inputs, bool normalize, EmbedOutput& out,
                 const CancelPredicate& should_cancel = {});
    Status Embed(const std::vector<std::vector<Token>>& inputs, const EmbedOptions& options, EmbedOutput& out,
                 const CancelPredicate& should_cancel = {});

    // True when the loaded model supports native RANK pooling / cross-encoder scoring.
    [[nodiscard]] bool SupportsReranking() const noexcept;
    // Native embedding output dimension of the loaded model (0 when unloaded).
    [[nodiscard]] std::int32_t EmbeddingDimensions() const noexcept;
    // Formats a (query, document) pair into tokens for a cross-encoder reranker
    // (honoring a GGUF `rerank` template with G0028 special-token isolation, or
    // standard BOS/EOS/SEP framing).
    Status FormatRerankPair(std::string_view query, std::string_view document, std::vector<Token>& out) const;
    // Scores pre-tokenized (query, document) pairs using an isolated lazy RANK
    // pooling context with length-aware multi-sequence batching, preserving exact
    // original input order. Fails closed with kUnsupported on non-reranker models.
    Status ScorePairs(const std::vector<std::vector<Token>>& pairs, ScoreOutput& out,
                      const CancelPredicate& should_cancel = {}, std::uint32_t max_batch_tokens = 0,
                      std::uint32_t max_sequences = 0);

    // Captures sequence 0 state (KV + recurrent/SSM state) via llama_state_seq_get_*.
    Status CaptureSequenceState(std::vector<std::uint8_t>& out_bytes,
                                std::size_t max_bytes = kMaxSequenceStateBytes);
    // Restores sequence 0 state via llama_state_seq_set_data.
    Status RestoreSequenceState(std::span<const std::uint8_t> bytes,
                                std::size_t max_bytes = kMaxSequenceStateBytes);
    // Persists a single sequence slot (`SNDRSLOT`) strictly confined inside `root_dir`.
    Status SaveSlot(std::int32_t slot_id, std::string_view root_dir, std::string_view slot_filename);
    // Restores a single sequence slot (`SNDRSLOT`) strictly confined inside `root_dir`,
    // verifying model header identity, KV cache types, context length, and payload SHA-256
    // before mutating the slot or KV cache.
    Status RestoreSlot(std::int32_t slot_id, std::string_view root_dir, std::string_view slot_filename);
    // Performs a real KV-cache context shift on `slot_id`: removes positions [n_keep, n_keep + n_discard),
    // shifts remaining positions >= n_keep + n_discard left by -n_discard, updates slot tokens/SWA state,
    // and emits `kv.shifted` via `KvTelemetry`.
    Status ShiftSlot(std::int32_t slot_id, std::int32_t n_keep, std::int32_t n_discard);

    // Optional lock-free-when-unset callback invoked for each routed expert selected by live CPU MoE.
    using MoeRoutingObserver = std::function<void(std::uint32_t layer_id, std::uint32_t expert_id)>;
    void SetMoeRoutingObserver(MoeRoutingObserver observer);

    void SetTelemetrySink(TelemetrySink sink);
    // Test hook: invokes production EmitPrefixCheckpoint under telemetry_mu.
    void EmitPrefixCheckpointForTest(std::string_view event, std::size_t tokens, double ms) const;
    // Physical KV telemetry (kv_telemetry.hpp). Set before Load(): the backend
    // queues kv.pool.configured when the context is created, kv.usage as slots
    // change and kv.evicted on idle-slot eviction; the owner drains the queue.
    void SetKvTelemetry(std::shared_ptr<KvTelemetry> kv);
    void SetGraphEvalSink(GraphEvalSink sink);
    [[nodiscard]] PrefixCoalescerStats GetPrefixCoalescerStats() const noexcept;
    [[nodiscard]] SharedPrefixDecodeStats GetSharedPrefixDecodeStats() const noexcept;
    [[nodiscard]] std::shared_ptr<DecodeAwareAuxGate> GetAuxGate() const noexcept;
    [[nodiscard]] std::string GetAuxExecutionDomain() const;
    [[nodiscard]] PrefixCheckpointCounters GetPrefixCheckpointStats() const noexcept;
    // Cumulative kv.sequence.usage observations lost to an allocation failure (0 when unloaded).
    [[nodiscard]] std::uint64_t GetKvObserveDropped() const noexcept;
    [[nodiscard]] QueueStats GetQueueStats() const noexcept;
    [[nodiscard]] FusedQ4CpuMoeDiagnostics GetFusedQ4CpuMoeDiagnostics() const;
    [[nodiscard]] AdaptiveCpuMoeDiagnostics GetAdaptiveCpuMoeDiagnostics() const;
    [[nodiscard]] Pq2RoutedCpuMoeDiagnostics GetPq2RoutedCpuMoeDiagnostics() const;
    // Wave-15L Part A: opt-in PQ2_0 x Q8_0 routed CPU MoE bank binding & dispatch.
    bool BindPq2RoutedBank(const void* bank_ptr, std::size_t bank_bytes,
                           int experts, int width, int ffn, bool down_had32 = false,
                           int layer_id = 0);
    [[nodiscard]] bool ExecutePq2RoutedMoe(int batch, int slots,
                                           const int (&ids)[4][3],
                                           const float (&weights)[4][3],
                                           const void* x_jq8, std::size_t nx,
                                           void* hidden_jq8, std::size_t nh,
                                           float* y, std::size_t ny,
                                           int expected_layer_id = -1,
                                           int expected_experts = 0,
                                           int expected_ffn = 0) noexcept;
    // Seam 5: opt-in hot-step CPU routed-MoE dispatch hook for a bank previously bound
    // via `BindPq2RoutedBank` at load/placement time. Never re-binds on the hot path;
    // returns false cleanly when unbound, mismatched, disabled, or ineligible so callers fall back.
    [[nodiscard]] bool TryDispatchPq2RoutedMoe(int batch, int slots,
                                               const int (&ids)[4][3],
                                               const float (&weights)[4][3],
                                               const void* x_jq8, std::size_t nx,
                                               void* hidden_jq8, std::size_t nh,
                                               float* y, std::size_t ny,
                                               int expected_layer_id = -1,
                                               int expected_experts = 0,
                                               int expected_ffn = 0) noexcept;
    void SetPq2RoutedCpuMoeEnabledForTest(bool enabled, int n_gpu_layers = 0) noexcept;
    // Wave-10 Rank #2: instantaneous ngram_mod draft cap snapshot.
    [[nodiscard]] NgramModDiagnostics GetNgramModDiagnostics() const noexcept;
    // Wave-15L Part C: Rank #2 scoped prefix invalidation, Rank #6 redacted prefix explanation,
    // and Ranks #10/#14 speculative verifier distribution observation.
    PrefixEraseResult EraseCachedPrefix(std::string_view cache_scope, std::span<const Token> prefix);
    [[nodiscard]] CachedPrefixExplanation InspectCachedPrefix(std::string_view cache_scope,
                                                              std::span<const Token> prefix) const;
    bool ObserveProposalDistribution(std::span<const double> target_probs,
                                     std::span<const double> proposal_probs,
                                     int accepted_outcome = -1) noexcept;
    bool ObserveSlotSpeculativeDistribution(std::int32_t slot_id,
                                            std::span<const double> target_probs,
                                            std::span<const double> proposal_probs,
                                            int accepted_outcome = -1) noexcept;
    // Wave-15P: purges cross-request SuffixMatcher history and active state safely.
    void ResetSuffixMatcher() noexcept;
    // Wave-15Q: non-blocking sticky privacy reset (purges immediately if idle; arms worker drain if busy).
    void RequestSuffixResetAsync() noexcept;
    [[nodiscard]] bool IsSuffixResetPending() const noexcept;
    // Test-only inspection helpers for verifying suffix-ring purge and radix hard-pin projection.
    [[nodiscard]] std::uint64_t SuffixResetCompletedEpochsForTest() const noexcept;
    [[nodiscard]] std::size_t SuffixSessionRingSizeForTest() const noexcept;
    [[nodiscard]] bool HasSuffixDraftForTest(std::span<const Token> query) const noexcept;
    void ClearHostPrefixCachesForTest() noexcept;
    void SetMaxPendingRequestsForTest(std::size_t max_pending) noexcept;
    void WithPinnedRadixEntryForTest(std::string_view cache_scope,
                                     std::span<const Token> prefix,
                                     std::size_t blob_bytes,
                                     const std::function<void()>& fn);
    // Wave-15V: opt-in deterministic mid-drain test hook invoked inside
    // DrainPendingL2HintRevokesLocked right after PopPendingL2Revoke returns true
    // and before radix_control_mu is acquired. Acquires kv_hint_l2_drain_mu so no
    // in-flight callback runs after SetMidDrainL2RevokeHookForTest(nullptr, nullptr)
    // returns (callers blocking inside a callback latch must release the latch
    // before clearing/replacing the hook). Zero-overhead no-op when unset or when
    // SONDER_WAVE15M is disabled.
    void SetMidDrainL2RevokeHookForTest(void (*fn)(void*) noexcept, void* ctx) noexcept;
    // Wave-15T: exercises prefix_coalescer admission + SyncCoalescerStats() -> teardown
    // so tests verify non-zero backend active_slots, active_groups, and RoleOf counts.
    void WithCoalescerGroupForTest(std::string_view cache_scope,
                                   std::span<const Token> prefix,
                                   std::size_t follower_count,
                                   const std::function<void()>& fn);
    // Wave-15T: returns total L2 Radix bytes accounted to `session_id` (0 when absent/unloaded).
    [[nodiscard]] std::size_t GetRadixSessionBytes(std::string_view session_id) const noexcept;
    // Wave-15T: links an already-inserted L2 Radix checkpoint with matching authorized
    // kv_hint_receiver rows without nesting radix_control_mu and kv_hint_receiver.mu_.
    // Drains pending L2 hint revokes first so previously revoked links are retired cleanly.
    [[nodiscard]] bool RegisterKvPrefixResidentFromL2(
        std::span<const Token> tokens,
        std::string_view session_key,
        std::string_view cache_scope,
        std::size_t bytes,
        bool require_scope_match = false) noexcept;
    [[nodiscard]] bool ValidateProposalDistributionPair(std::span<const double> target_probs,
                                                        std::span<const double> proposal_probs,
                                                        double& out_expected_accept,
                                                        double& out_tv_distance) const noexcept;
    [[nodiscard]] sonder::inference::SpeculativeDistributionDiagnostics
    GetSpeculativeDistributionDiagnostics() const noexcept;
    [[nodiscard]] std::string FormatSpeculativeDistributionDiagnosticsJson() const;
    // Wave-15O Orphan #3: resets windowed speculative TV/acceptance observations without wiping cumulative metrics.
    void ResetSpeculativeDistributionWindow() noexcept;
    // Wave-15O Group A: strictly opt-in background CCD1-pinned W2 Had32 scale-repack calibration API.
    Status CalibrateW2RepackPq2(std::span<const float> input,
                                std::span<std::uint8_t> output,
                                bool pin_background_ccd1 = true);
    Status CalibrateW2RepackQ4(std::span<const float> input,
                               std::span<std::uint8_t> output,
                               bool pin_background_ccd1 = true);
    [[nodiscard]] W2RepackDiagnostics GetW2RepackDiagnostics() const noexcept;
    // Wave-15O Group B: strictly opt-in live wave15n_lazy_tree2 policy dispatch & verification API.
    void SetWave15nLazyTree2Enabled(bool enabled) noexcept;
    [[nodiscard]] bool IsWave15nLazyTree2Enabled() const noexcept;
    [[nodiscard]] Tree2LazyDiagnostics GetTree2LazyDiagnostics() const;
    [[nodiscard]] Wave15nLazyEvalResult EvaluateWave15nLazyTree2(
        const Wave15nLazyEvalRequest& req,
        const std::function<void(Wave15nLazyDraft&)>& fill_root,
        const std::function<void(Wave15nLazyDraft&)>& fill_preview);
    [[nodiscard]] BatchPlannerDiagnostics GetBatchPlannerDiagnostics() const;
    // Wave-15K production hooks for Rank #2 (single-slot scoped LoRA override)
    // and Rank #10 (CPU-only single-flight offline STT slice job).
    Status ExecuteScopedLoraSingleSlot(
        const std::vector<std::pair<std::string, float>>& adapters,
        const std::function<Status()>& generate_fn,
        bool* out_restored = nullptr);
    Status RunOfflineCpuSttJob(
        std::uint64_t total_pcm_samples,
        std::uint32_t sample_rate_hz,
        std::uint32_t frame_hop_samples,
        std::uint32_t encoder_downsample,
        std::uint32_t overlap_tokens,
        const std::function<Status(std::size_t slice_index, std::uint64_t offset, std::uint64_t count, bool decode_active)>& run_slice,
        const std::function<bool()>& should_cancel = {});
    // Wave-15K production caller for TryWave15kOrWave15iHead (B=1..4 Q8_0 lm_head summary).
    [[nodiscard]] bool TryFusedQ8LmHeadSummary(
        const void* q8_weights,
        std::size_t weight_blocks,
        const void* hidden_acts,
        std::size_t act_blocks,
        int vocab,
        int blocks,
        int batch,
        float temperature,
        bool compute_lse,
        int threads,
        std::int32_t* out_greedy_ids,
        double* out_logsumexp = nullptr) const;
    // Wave-15M Seam 3: bind validated owned Q8_0 lm_head summary descriptor (`n_embd % 32 == 0`).
    bool BindOwnedQ8LmHead(const void* q8_weights,
                           std::size_t weight_blocks,
                           const void* hidden_acts,
                           std::size_t act_blocks,
                           int n_vocab,
                           int n_embd,
                           int threads = 2) noexcept;
    void ClearOwnedQ8LmHead() noexcept;
    // Wave-15M Seam 3: owned decode logits-summary path. Uses fused Q8_0 head only when
    // quantization is Q8_0, batch in [1..4], and full logits/logprobs/unsupported filters
    // are NOT requested; invokes `standard_fallback` otherwise.
    [[nodiscard]] bool RunOwnedLogitsSummary(
        bool is_q8_0_head,
        bool wants_full_logits,
        bool wants_logprobs,
        bool has_unsupported_filter,
        const void* q8_weights,
        std::size_t weight_blocks,
        const void* hidden_acts,
        std::size_t act_blocks,
        int vocab,
        int blocks,
        int batch,
        float temperature,
        bool compute_lse,
        int threads,
        std::int32_t* out_greedy_ids,
        double* out_logsumexp,
        const std::function<bool()>& standard_fallback,
        bool* out_used_fused = nullptr) const;
    [[nodiscard]] FusedQ8LmHeadDiagnostics GetFusedQ8LmHeadDiagnostics() const noexcept;
    // Wave-15R: production callers for SampleFusedQ8HeadGumbel and TryWave15iHead on the
    // thread-safe owned Q8_0 lm_head snapshot (zero logit-buffer allocation).
    [[nodiscard]] int SampleOwnedQ8LmHeadTopK(
        std::span<const Q8LmHeadActBlock> x,
        float temperature,
        int k,
        std::uint64_t seed,
        std::span<Q8LmHeadTopKItem> out_sorted) const noexcept;
    [[nodiscard]] bool TrySampleOwnedQ8LmHeadWave15i(
        std::span<const Q8LmHeadActBlock> x,
        int top_k,
        float temperature,
        float min_p,
        bool temperature_before_min_p,
        std::uint64_t seed,
        bool token_only_unconstrained,
        int& out_chosen) const noexcept;
    // Wave-15R: production bridge calling TreeDriver::VerifySpeculativeRow -> VerifyRow.
    [[nodiscard]] TreeDraftDraw VerifyTreeDraftRow(
        std::span<double> logits,
        std::span<Token> order,
        double temperature,
        double top_p,
        std::span<const TreeDraftProposal> kids,
        const std::function<double()>& next_uniform) const noexcept;
    [[nodiscard]] TreeDraftVerifyDiagnostics GetTreeDraftVerifyDiagnostics() const noexcept;
    // Wave-15M Seam 3: opt-in CPU quantized placement hook invoking `DispatchPq2Q8GemvB1B4`.
    [[nodiscard]] bool DispatchPq2PlacementRow(
        const std::uint8_t* weights,
        const std::uint8_t* activations,
        float* output,
        std::size_t rows,
        std::size_t columns,
        unsigned batch,
        bool* out_used_avx2 = nullptr) const noexcept;
    // Wave-15M Rank #2: owned session prefix-cache lease renewal (`RadixPrefixCache::RefreshSoftLease`).
    bool RefreshCachedPrefixSoftLease(std::string_view cache_scope,
                                      std::span<const Token> prefix,
                                      std::string_view session_id,
                                      std::uint64_t ttl_ms = 0);
    [[nodiscard]] RadixSoftLeaseDiagnostics GetRadixSoftLeaseDiagnostics() const noexcept;
    // Wave-15M lane05: native `sonder.runtime.kv_prefix_hint/1` receiver dispatch & scope auth.
    bool AuthorizeKvPrefixHintScope(const KvPrefixHintIdentity& owner,
                                    std::string_view calibration_sha256,
                                    std::string_view prefix_sha256,
                                    std::uint64_t shared_bytes,
                                    std::uint64_t selection_epoch,
                                    std::uint64_t policy_epoch,
                                    std::uint64_t revision,
                                    std::uint64_t generation,
                                    std::span<const Token> tokens);
    [[nodiscard]] KvPrefixHintOutcome ApplyKvPrefixHintJson(
        const KvPrefixHintIdentity& auth,
        std::string_view json);
    // Wave-15O Orphan #1: advance floor and revoke active soft leases in L1 & linked L2.
    [[nodiscard]] bool RevokeKvPrefixHintGeneration(
        const KvPrefixHintIdentity& auth,
        std::uint64_t minimum_generation);
    [[nodiscard]] bool RevokeKvPrefixHintJson(
        const KvPrefixHintIdentity& auth,
        std::string_view json);
    [[nodiscard]] bool RevokeKvPrefixHintByPrincipalScope(
        std::string_view principal,
        std::string_view scope,
        std::uint64_t minimum_generation) noexcept;
    // Wave-15O Orphan #2: authenticated foreground prefix-checkpoint publication (request_soft_lease=false).
    // Wave-15Q: preserves optional dft_state_blob & mtp_pending_h (rejecting non-finite floats).
    [[nodiscard]] bool PublishVerifiedForegroundPrefix(
        const KvPrefixHintBinding& verified_binding,
        std::span<const std::uint8_t> state_blob,
        double estimated_recompute_ms = 0.0,
        std::span<const std::uint8_t> dft_state_blob = {},
        std::span<const float> mtp_pending_h = {});
    // Wave-15Q Group C #1: owner-authenticated read-only inspection of resident KV prefix hints.
    [[nodiscard]] std::optional<KvPrefixHintInspectMetrics> InspectKvPrefixHint(
        const KvPrefixHintIdentity& owner_identity) const;
    // Wave-15R: principal+scope inspection with optional exact model/tokenizer/chat_template filters.
    [[nodiscard]] std::optional<KvPrefixHintInspectMetrics> InspectKvPrefixHintByPrincipalScope(
        std::string_view principal,
        std::string_view scope,
        std::string_view model_filter = {},
        std::string_view tokenizer_filter = {},
        std::string_view chat_template_filter = {}) const;
    // Wave-15R: wires RadixPrefixCache::SetClock across both L2 radix_cache and L1 kv_hint_receiver.
    void SetRadixCacheClock(std::function<std::uint64_t()> clock_ms);
    [[nodiscard]] std::size_t GetPendingL2HintRevokeCount() const noexcept;
    // Wave-15Q Group B / C #2: pin-verified W2 repack execution tier selection (zero VRAM probes).
    [[nodiscard]] W2RepackTierDecision PlanW2RepackTier(
        std::size_t group_count,
        const sonder::inference::VulkanIgpuPin& pin,
        std::span<const sonder::inference::VulkanIgpuPin::Observed> observed_devices,
        double ccd1_us_per_group = 0.15071,
        bool training_active_zero_vram = false,
        double igpu_us_per_group = 0.02533,
        double igpu_dispatch_overhead_us = 40.0) const noexcept;
    void NotifyKvPrefixHintForegroundStart() noexcept;
    void NotifyKvPrefixHintForegroundEnd();
    // Wave-15P: reaps expired soft-leased prefix hints in L1 and drains pending L2 revocations.
    bool TickKvPrefixHints() noexcept;
    // Wave-15M Rank #6: live cache-policy reconfiguration (`RadixPrefixCache::SetPolicy`).
    RadixCachePolicySnapshot UpdateRadixCachePolicy(const RadixCachePolicyUpdate& update);
    [[nodiscard]] RadixCachePolicySnapshot GetRadixCachePolicySnapshot() const noexcept;
    // Wave-15M lane03: hybrid Q4_0+PQ2_0 MoE tier planner and execution wrappers.
    bool BindHybridRoutedBank(const void* const* expert_ptrs,
                              const std::size_t* expert_bytes,
                              const std::uint64_t* expert_freq,
                              int num_experts,
                              int width,
                              int ffn,
                              std::size_t vcache_budget_bytes,
                              bool had32 = false);
    [[nodiscard]] bool ExecuteHybridRoutedMoe(int batch, int slots,
                                              const int (&ids)[4][3],
                                              const float (&weights)[4][3],
                                              const void* x_jq8, std::size_t nx,
                                              void* hidden_jq8, std::size_t nh,
                                              float* y, std::size_t ny) noexcept;
    [[nodiscard]] bool ComputeHybridMoeTierPlan(
        const std::uint64_t* expert_freq,
        int num_experts,
        std::size_t q4_expert_bytes,
        std::size_t pq2_expert_bytes,
        std::size_t vcache_budget_bytes,
        std::uint8_t* out_tier) const noexcept;
    [[nodiscard]] HybridMoeVcacheDiagnostics GetHybridMoeVcacheDiagnostics() const noexcept;

    [[nodiscard]] CplmDiagnostics GetCplmDiagnostics() const noexcept;
    [[nodiscard]] SwaRollbackDiagnostics GetSwaRollbackDiagnostics() const noexcept;
    [[nodiscard]] SuffixCostDiagnostics GetSuffixCostDiagnostics() const noexcept;
    [[nodiscard]] ConcurrentSpecCostDiagnostics GetConcurrentSpecCostDiagnostics() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// ---- Helpers (pure; no llama.cpp dependency; unit-tested standalone) ----

// Splits a byte stream produced by token pieces into complete UTF-8 text.
// Token pieces can end in the middle of a multi-byte code point; this holds
// the incomplete tail until the next piece completes it.
class Utf8StreamBuffer {
public:
    // Appends bytes and returns the longest complete UTF-8 prefix accumulated.
    std::string Push(std::string_view bytes);
    // Returns whatever is left (possibly an invalid partial sequence).
    std::string Flush();
    [[nodiscard]] std::size_t pending() const noexcept { return pending_.size(); }

private:
    std::string pending_;
};

// Length of the longest prefix of `s` that does not end in an incomplete
// UTF-8 sequence. Invalid bytes are treated as complete single bytes.
[[nodiscard]] std::size_t CompleteUtf8Prefix(std::string_view s) noexcept;

// Fills ev.text / ev.utf8_pending_bytes from one token piece. Shared by every
// decode path so the callback always sees the same UTF-8 signal.
inline void PushTokenPiece(Utf8StreamBuffer& utf8, std::string_view piece, TokenEvent& ev) {
    ev.text = utf8.Push(piece);
    ev.utf8_pending_bytes = static_cast<std::uint32_t>(utf8.pending());
}

// End-of-generation flush: a leftover incomplete UTF-8 tail goes out as one
// token == -1 event. Empties `utf8` even when there is no callback.
inline void FlushUtf8Tail(Utf8StreamBuffer& utf8, const TokenCallback* on_token, std::int32_t generated_tokens) {
    std::string tail = utf8.Flush();
    if (tail.empty() || on_token == nullptr || !*on_token) return;
    TokenEvent ev;
    ev.token = -1;
    ev.text = std::move(tail);
    ev.index = generated_tokens;
    (*on_token)(ev);
}

// Result of applying a server-wide --context-length to one model.
struct ContextClampDecision {
    std::uint32_t n_ctx = 0;  // context to load with (0 = llama.cpp default)
    bool clamped = false;     // true when n_ctx was lowered below the request
    std::string log;          // one-line explanation; empty unless clamped
};

// A server-wide context length must not push an embedding/rerank model past
// its n_ctx_train; generative models keep the requested value. There is no
// per-model override: the clamp applies to every embedding/rerank model.
[[nodiscard]] ContextClampDecision ClampContextForModel(std::uint32_t requested_n_ctx, std::uint32_t n_ctx_train,
                                                        bool embedding_or_rerank);

// Length of the longest common prefix between two token spans.
[[nodiscard]] std::size_t LongestCommonPrefix(std::span<const Token> a, std::span<const Token> b) noexcept;

// Telemetry-only sampled token probability and top-K alternatives (prob in [0, 1]).
struct SampledProbInfo {
    bool valid = false;
    float probability = 0.0F;
    bool post_sampling = false;
    std::vector<std::pair<Token, float>> candidates;
};

// Pure mirror of llama_token_data for header-free probability helpers.
struct CandidateLogitProb {
    Token id = -1;
    float logit = 0.0F;
    float p = 0.0F;
};

// Per-token exact log-softmax probability and top-K alternatives.
struct TokenLogprobInfo {
    bool valid = false;
    float logprob = 0.0F;
    std::vector<std::pair<Token, float>> top_logprobs;
    SampledProbInfo sampled_prob{};
    bool has_cplm_copy_gate = false;
    float cplm_copy_gate = 0.0F;
    bool has_cplm_telemetry = false;
    std::string cplm_lex_format{};
    std::uint64_t cplm_lex_resident_bytes = 0;
    float cplm_novel_lex_alpha = 0.0F;
    float cplm_support_tilt = 0.0F;
    float cplm_dirichlet_lam_bi = 0.0F;
    std::uint64_t cplm_touched_vocab = 0;
};

// Computes exact log-softmax logprob for `chosen_token` and up to `top_k`
// highest-probability (token, logprob) pairs (descending logprob, tie-broken
// by smaller token id) using numerically stable max-subtraction.
[[nodiscard]] TokenLogprobInfo ComputeTokenLogprobs(std::span<const float> logits, Token chosen_token,
                                                    std::int32_t top_k);

// Converts exact pre-sampling log-softmax info into telemetry SampledProbInfo
// (post_sampling = false), keeping at most `top_k` entries sorted by
// probability descending then token id ascending. When `collect_candidates` is
// false, populates only the sampled token's scalar probability.
[[nodiscard]] SampledProbInfo BuildPreSamplingProbInfo(const TokenLogprobInfo& lp, Token chosen_token,
                                                       std::int32_t top_k, bool collect_candidates = true);

// Extracts post-sampling telemetry probability and top-K alternatives from
// surviving sampler candidates (post_sampling = true). When `has_probs` is
// true, reads `c.p`; otherwise runs numerically stable softmax over `c.logit`.
// When `collect_candidates` is false, populates only the sampled token's
// scalar probability without collecting or sorting top-K alternatives.
[[nodiscard]] SampledProbInfo ComputePostSamplingProbInfo(std::span<const CandidateLogitProb> candidates,
                                                          bool has_probs, Token chosen_token, std::int32_t top_k,
                                                          bool collect_candidates = true);

// Extracts post-sampling telemetry probability and top-K alternatives directly
// from a dense vocab-indexed probability vector (index == token id) in O(K)
// memory without copying the full vocabulary into scratch storage.
[[nodiscard]] SampledProbInfo ComputePostSamplingProbInfoFromDenseProbs(std::span<const double> probs,
                                                                        Token chosen_token, std::int32_t top_k,
                                                                        bool collect_candidates = true);

// Validates multimodal media payloads against kMaxMediaImages (8) and
// kMaxMediaBlobBytes (16 MiB per image), rejecting empty blobs.
[[nodiscard]] Status ValidateMediaBlobs(const std::vector<std::vector<std::uint8_t>>& media_blobs);

// Per-slot prefix cache metadata used for slot selection.
struct PrefixSlotMeta {
    std::int32_t id = 0;
    std::vector<Token> tokens;
    std::string session_key;
    std::string cache_scope;
    std::uint64_t last_used = 0;
    // KV ownership (kv.sequence.usage). `owner_tag` is the request that last held
    // the slot (it stays after release); `last_active_ms` is the steady clock in ms
    // when the slot was last chosen or released, 0 = never.
    std::string owner_tag;
    bool active = false;
    std::uint64_t last_active_ms = 0;
};

struct SlotSelection {
    std::size_t slot_index = 0;
    std::size_t matched_prefix = 0;  // clamped to min(lcp, prompt.size() - 1)
};

// Selects a KV slot for `prompt`, optional `session_key`, and tenant `cache_scope`:
//   1. Exact non-empty `session_key` match within the same `cache_scope`
//   2. Longest common token prefix (> 0) within the same `cache_scope`, tie-broken by MRU
//   3. Least recently used slot (lowest `last_used`, with `matched_prefix = 0`)
// `matched_prefix` is clamped to `prompt.size() - 1` (0 when prompt has <= 1
// token) so at least one prompt token is always decoded for fresh logits.
[[nodiscard]] SlotSelection SelectPrefixSlot(std::span<const PrefixSlotMeta> slots, std::span<const Token> prompt,
                                             std::string_view session_key,
                                             std::string_view cache_scope = {}) noexcept;

// Fast, allocation-light rolling 4-gram / 3-gram self-speculation matcher.
// Stores indices into the caller's token history in flat fixed-size hash tables
// (no per-token heap allocations).
class NgramMatcher {
public:
    explicit NgramMatcher(bool exact_scan_fallback = false);

    void Reset();
    // Indexes history positions [from_index, to_index). Callers must index only
    // positions strictly before the current tail position used for Draft().
    void IndexRange(std::span<const Token> history, std::size_t from_index, std::size_t to_index);
    // Appends up to `max_draft` candidate tokens into `out` (cleared first)
    // matching the 4-gram (or 3-gram fallback) ending at `history.back()`.
    void Draft(std::span<const Token> history, std::size_t max_draft, std::vector<Token>& out) const;

private:
    static constexpr std::size_t kTableBits = 14;
    static constexpr std::size_t kTableSize = std::size_t{1} << kTableBits;
    static constexpr std::size_t kTableMask = kTableSize - 1;
    static constexpr std::size_t kFallbackScanLimit = 2048;

    bool exact_scan_fallback_ = false;
    std::vector<std::int32_t> pos4_;
    std::vector<std::int32_t> pos3_;
};

// Persistent O(1) modular-hash n-gram table for `ngram-mod` self-speculation
// (matches PrismML / llama.cpp common_ngram_mod: 4M flat entries = 16 MiB RAM,
// n_match = 24, n_min = 48, n_max = 64, cross-request persistence with
// occupancy and low-acceptance streak reset, plus adaptive draft length).
class NgramModTable {
public:
    static constexpr Token kEmpty = -1;
    static constexpr std::size_t kDefaultTableSize = std::size_t{4} << 20;  // 4M entries (16 MiB)
    static constexpr std::size_t kDefaultMatchLen = 24;
    static constexpr std::size_t kDefaultMinDraft = 48;
    static constexpr std::size_t kDefaultMaxDraft = static_cast<std::size_t>(kDefaultNgramModDraftMax);

    explicit NgramModTable(std::size_t n_match = kDefaultMatchLen, std::size_t table_size = kDefaultTableSize,
                           std::size_t n_min = kDefaultMinDraft, std::size_t n_max = kDefaultMaxDraft);

    void Configure(std::size_t n_min, std::size_t n_max);
    void Reset();

    // Indexes prompt tokens into the persistent table and resets per-request
    // adaptive state. Resets the table only if occupancy exceeds 25%.
    void BeginRequest(std::span<const Token> prompt);
    // Indexes all n-gram windows whose start position lies in [from_index, to_index)
    // and whose next-token target lies inside `history`. Returns the next start index.
    std::size_t IndexRange(std::span<const Token> history, std::size_t from_index, std::size_t to_index);
    // Chains up to `min(max_draft, n_max)` tokens starting from the trailing
    // `n_match - 1` tokens of `history` plus `id_last`. Returns empty if fewer
    // than `min(n_min, max_draft)` tokens chain from the table.
    void Draft(std::span<const Token> history, Token id_last, std::size_t max_draft, std::vector<Token>& out);
    // Updates adaptive draft length and low-acceptance streak guard.
    // Returns true if the table was reset due to repeated low acceptance.
    bool Observe(std::size_t drafted, std::size_t accepted);

    [[nodiscard]] std::size_t n_match() const noexcept { return n_match_; }
    [[nodiscard]] std::size_t n_min() const noexcept { return n_min_; }
    [[nodiscard]] std::size_t n_max() const noexcept { return n_max_; }
    [[nodiscard]] std::size_t current_draft_cap() const noexcept { return n_cur_; }
    [[nodiscard]] std::size_t used() const noexcept { return used_; }
    [[nodiscard]] std::size_t size() const noexcept { return entries_.size(); }

private:
    [[nodiscard]] std::size_t IndexOf(const Token* tokens) const noexcept;
    void Add(const Token* tokens) noexcept;
    [[nodiscard]] Token Get(const Token* tokens) const noexcept;

    std::size_t n_match_ = kDefaultMatchLen;
    std::size_t n_min_ = kDefaultMinDraft;
    std::size_t n_max_ = kDefaultMaxDraft;
    std::size_t n_cur_ = kDefaultMaxDraft;
    std::size_t used_ = 0;
    std::size_t table_mask_ = 0;
    int low_streak_ = 0;
    std::vector<Token> entries_;
    std::vector<Token> scratch_;
};

// Adaptive speculative draft-length controller for n-gram self-speculation.
// Ramps up toward `max_draft` on high acceptance (>= 50%), shrinks on moderate
// acceptance, and pauses briefly (with periodic small probes) when rolling
// acceptance falls below 20% so unpredictable prose incurs near-zero overhead.
class AdaptiveDraftController {
public:
    explicit AdaptiveDraftController(std::int32_t max_draft = kDefaultNgramDraftMax);

    void Reset(std::int32_t max_draft);
    // Number of draft tokens to propose on the next step (0 while paused).
    [[nodiscard]] std::int32_t NextDraftLength() const noexcept;
    // Advances one non-speculative step while paused (counts down cooldown).
    void NoteSkippedStep() noexcept;
    // Records outcome of a speculative verification step (drafted > 0).
    void Observe(std::int32_t drafted, std::int32_t accepted) noexcept;

    [[nodiscard]] double acceptance_ema() const noexcept { return acceptance_ema_; }
    [[nodiscard]] std::int32_t max_draft() const noexcept { return max_draft_; }
    [[nodiscard]] bool paused() const noexcept { return cooldown_remaining_ > 0; }

private:
    std::int32_t max_draft_ = kDefaultNgramDraftMax;
    std::int32_t current_draft_ = kDefaultNgramDraftMax;
    std::int32_t cooldown_remaining_ = 0;
    std::int32_t cooldown_period_ = 8;
    std::int32_t steps_observed_ = 0;
    std::int32_t total_drafted_ = 0;
    double acceptance_ema_ = 0.5;
};

// Test seam: builds the request's sampler chain exactly as Generate() does (no model needed; the
// grammar stages are not reachable without a vocab), seeds it with `prompt`, applies it to `logits`
// and reports the chosen token id. Intended for greedy params (temperature <= 0).
[[nodiscard]] Status SelectGreedyWithPromptSeedForTest(const SamplingParams& params,
                                                       std::span<const std::int32_t> prompt,
                                                       std::span<const float> logits, std::int32_t n_ctx,
                                                       std::int32_t& selected);

}  // namespace sonder::backends::llamacpp
