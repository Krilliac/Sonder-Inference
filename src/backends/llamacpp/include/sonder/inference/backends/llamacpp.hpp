// Sonder Inference: direct llama.cpp/GGML backend factory (module
// src/backends/llamacpp, built when SONDER_WITH_LLAMA_CPP=ON).
//
// Available only when SONDER_HAS_LLAMACPP_BACKEND is defined.
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "sonder/inference/backend.hpp"
#include "sonder/inference/speculative_verifier.hpp"
#include "sonder/inference/swa_policy.hpp"
#include "sonder/inference/telemetry.hpp"

namespace sonder::inference {

inline constexpr const char* kLlamaCppBackendName = "llamacpp";

// One LoRA adapter file + scale attached to a named LoRA alias.
struct LlamaCppLoraAdapterOption {
    std::string path;
    float scale = 1.0f;
};

// Named LoRA alias mapping an alias string to a base model + one or more adapters.
struct LlamaCppLoraAliasOption {
    std::string alias;
    std::string base_model;
    std::vector<LlamaCppLoraAdapterOption> adapters;
};

struct LlamaCppBackendOptions {
    // Directories scanned (non-recursively) by list_models() for *.gguf files.
    // load_model() accepts either a GGUF path or a file name found here.
    std::vector<std::string> model_dirs;
    std::uint32_t context_length = 4096;  // 0 = model training context
    std::uint32_t batch_size = 512;       // max prompt tokens per llama_decode
    std::int32_t threads = 0;             // 0 = llama.cpp default
    // Layers offloaded for "gpu:*" device ids (-1 = all). "cpu:*" always uses 0.
    std::int32_t gpu_layers = -1;
    // Tensor placement overrides as (regex pattern, device) pairs, e.g.
    // {"\.ffn_(up|down|gate)_(ch|)exps", "cpu"} keeps MoE experts in RAM.
    // Device is "cpu" or a llama.cpp device name ("Vulkan0", "CUDA0").
    std::vector<std::pair<std::string, std::string>> tensor_overrides;
    // Physical micro-batch (llama.cpp n_ubatch). 0 = llama.cpp's default (512)
    // capped at batch_size; otherwise must be <= batch_size.
    std::uint32_t ubatch_size = 0;
    // KV cache element types: "auto" (default: resolves per model to q8_0 when
    // the model's head dims are multiples of 32 and flash_attention != "off",
    // otherwise f16), or an explicit type: q8_0, f16, f32, bf16, q5_1, q5_0,
    // q4_1, q4_0 (K requires kv_k_q4_allowed + model rotation), iq4_nl, f8_e4m3 (CUDA-only).
    std::string kv_cache_type_k = "auto";
    std::string kv_cache_type_v = "auto";
    // Explicit opt-in permitting q4_0 for K when the model supports Hadamard K rotation.
    bool kv_k_q4_allowed = false;
    // Flash Attention: auto (default, llama.cpp decides), on or off. A
    // quantized V cache needs it: "off" with a quantized V type is rejected.
    std::string flash_attention = "auto";
    // Explicit ggml device names (e.g. "CUDA0", "ROCm0", "Vulkan0", "CUDA1")
    // for vendor-targeted or multi-GPU offloading. Non-empty is an exact
    // allowlist (case-insensitive names; an iGPU is used only when named; two
    // backend views of one card collapse to the first named). Empty = automatic:
    // discrete GPUs only, never an iGPU, CPU-only when there is none. A load
    // request's ModelLoadOptions::devices overrides this per model.
    std::vector<std::string> devices;
    // Primary GPU index for single-GPU mode (split_mode == "none") and
    // non-split / scratch tensors. Must be >= 0.
    std::int32_t main_gpu = 0;
    // Multi-GPU split mode: "layer" (default), "none" (single GPU), or "row".
    std::string split_mode = "layer";
    // Relative split proportions across GPUs (empty = equal / llama.cpp
    // default). When non-empty: at most 16 finite, non-negative entries with
    // at least one strictly positive value.
    std::vector<float> tensor_split;
    // Lock model weights in RAM (llama.cpp load_mode mlock / mmap+mlock).
    bool use_mlock = false;
    // Memory-map GGUF weights (true = mmap default; false = direct read, e.g. load-mode=none).
    bool use_mmap = true;
    // Use a unified KV buffer across slots/sequences when supported by llama.cpp.
    bool kv_unified = true;
    // Reuse longest matching prompt KV prefix across consecutive turns.
    bool prefix_cache = true;
    // Coalesce simultaneous cold shared-prefix prefills on attention-only models
    // (requires slots > 1 and prefix_cache = true; bypassed on hybrid/recurrent).
    bool prefix_coalesce = true;
    // Opt-in live CPU `ggml_custom_4d` shared-prefix BF16/Q8_0/Q4_0 GQA execution hook (default off).
    bool enable_shared_prefix_gqa_cpu_hook = false;
    // Opt-in symmetric Q8_0 pointer key ring on loaded CPLM sidecar sessions (default off).
    bool enable_cplm_q8_pointer_keys = false;
    // Opt-in Wave-15B lane10 Q2 fused Q8_0 4-projection on loaded CPLM sidecar (default off).
    bool enable_cplm_q8_projections = false;
    // Opt-in CPU GLM4MoE native Q4_0 B3/K1 for compatible top-2 layers and 1..8 input rows.
    bool enable_fused_q4_cpu_moe_swiglu = false;
    // Opt-in Wave-33 adaptive Top-P / dynamic-k routed CPU MoE threshold:
    // 0.0 (default) keeps fixed top-2 behavior; (0.0, 1.0] enables adaptive Top-P selection
    // on `InstallCpuMoe` layers when `enable_fused_q4_cpu_moe_swiglu` is active.
    float moe_adaptive_top_p = 0.0F;
    // Upper bound on active routed experts per token when `moe_adaptive_top_p > 0.0`
    // (0 = default 4; otherwise 1..4).
    int moe_adaptive_max_k = 0;
    // Load-time down-projection encoding for fused Q4_0 CPU MoE:
    // "auto" (default; detects GGUF `sonder.moe.down_had32`), "native",
    // "already_had32_rotated", or "b5_had32".
    std::string cpu_moe_down_encoding = "auto";
    // Bounded pending queue limits forwarded into LoadOptions (0 = backend default).
    std::size_t max_pending_requests = 0;
    std::size_t max_pending_prompt_bytes = 0;
    std::uint32_t min_coalesce_prefix_tokens = 64;
    std::uint32_t max_followers_per_producer = 8;
    std::uint32_t max_coalesce_wait_ms = 5000;
    // Number of cached KV sequence slots (1..16). Values > 1 allow interleaved
    // conversations (matched by session_key or longest common prefix) without
    // evicting each other's prefix cache.
    std::uint32_t slots = 1;
    // In-process speculative decoding strategy: "none" (default), "auto"
    // (draft-mtp if model has MTP layers, else ngram-mod), "ngram",
    // "ngram-mod", "suffix", or "draft-mtp".
    std::string spec_type = "none";
    // Max draft tokens per speculative step (0 = automatic default for spec_type).
    std::int32_t spec_draft_max = 0;
    // Minimum draft-token probability for model-based speculation ([0, 1], default 0.0).
    double spec_p_min = 0.0;
    // Per-route / per-task-class speculation rules (<selector>=<policy>), parsed by ParseSpecRule().
    std::vector<std::string> spec_route_rules{};
    // Determinism mode: disables model-based drafting (draft-model / draft-mtp).
    bool deterministic = false;
    // Speculative decoding verification policy: TargetMatch (default reference
    // path) vs opt-in StochasticRejection (Leviathan et al. sum min(p, q) +
    // residual (p - q)_+ resampling). StochasticRejection activates only when
    // a stochastic proposer supplies real post-processor proposal probabilities;
    // greedy MTP and deterministic suffix/n-gram proposers stay on TargetMatch.
    SpeculativeVerificationMode spec_verification_mode = SpeculativeVerificationMode::TargetMatch;
    // Opt-in Wave-15N lazy TREE2 policy dispatch using wave15n_lazy_tree2.hpp (default off).
    bool enable_wave15n_lazy_tree2 = false;
    // Bounded L2 host-RAM prefix state cache budget in MiB (0 = disabled, max 65536).
    std::uint32_t cache_ram_mib = 0;
    // Context checkpoint spacing in tokens (normal / dense for hybrid & recurrent models) and per-slot cap.
    std::uint32_t checkpoint_spacing_tokens = 2048;
    std::uint32_t checkpoint_dense_spacing_tokens = 1024;
    std::uint32_t checkpoint_max_per_slot = 8;
    // Dynamic GPU cache in MiB for host-resident MoE experts (0 = disabled, max 262144).
    std::uint32_t moe_cache_mib = 0;
    // Unused/rejected by the direct llamacpp backend (no execution consumer):
    // must remain 0.0; non-zero or non-finite values fail with invalid_argument.
    double moe_cache_cpu_share = 0.0;
    // Optional multimodal projector GGUF path (--mmproj); requires libmtmd build.
    std::string mmproj_path;
    // Sliding-window attention KV policy: Full (default, safe for arbitrary
    // prefix trims/rewinds/speculative rollbacks) or CompactIfQualified
    // (opt-in compact SWA cache guarded by min_retained_pos watermark checks).
    SwaKvMode swa_kv_mode = SwaKvMode::Full;
    // Default inter-token latency (ITL) target in milliseconds for foreground
    // (`interactive`) decoding requests without an explicit `target_itl_ms`
    // (0 disables the implicit foreground ITL cap).
    double default_foreground_itl_ms = 50.0;
    // Busy-time prefill budget: max prompt tokens per mixed batch step while any
    // slot is decoding (0 = no extra cap). `serve --prefill-budget-busy`,
    // launch-profile key `prefill_budget_busy`. 0..4194304.
    std::uint32_t prefill_budget_busy = 0;
    // Physical preemption limits (mirror SchedulingOptions::max_requeue_count and
    // anti_starvation_preemption_cap; `serve` forwards the engine's values).
    // Forwarded to PhysicalPreemptionCostParams but NOT yet effective: requeue
    // counting is not wired (requeue_count is always 0) and nothing acts on
    // hit_requeue_limit.
    std::uint32_t preempt_max_requeue_count = 8;
    std::uint32_t preempt_anti_starvation_cap = 3;
    // Consecutive sustained single-request decode steps required after batch
    // suspension before reactivating per-request speculation (0..1024).
    std::uint32_t spec_reactivation_cooldown_steps = 4;
    // Opt-in bounded small-batch concurrent linear speculation (default false).
    bool spec_batch_enabled = false;
    // Maximum active decode slots eligible for concurrent linear speculation (1..16).
    std::uint32_t spec_batch_max_slots = 4;
    // Maximum aggregate draft tokens verified across all concurrent slots per step (0 = default 16).
    std::int32_t spec_batch_max_aggregate_draft_tokens = 16;
    // Configurable multi-sequence embedding/rerank batch token budget (0 = auto).
    std::uint32_t embed_batch_tokens = 2048;
    // Maximum sequences packed per embedding/rerank forward pass (0 = auto, max 64).
    std::uint32_t embed_max_sequences = 16;
    // In-process workload role ("main_decode" or "auxiliary"), CUDA stream priorities
    // ("high", "default", "low"), and decode-aware auxiliary gate settings (NAT-12).
    std::string workload_role = "main_decode";
    std::string main_stream_priority = "high";
    std::string aux_stream_priority = "low";
    bool aux_gate_enabled = true;
    double max_aux_duty_cycle = 0.05;
    std::uint32_t aux_active_slice_tokens = 512;
    std::uint32_t aux_active_max_sequences = 4;
    std::uint32_t aux_max_decode_hold_ms = 25;
    // Optional root directories constraining allowed LoRA adapter files (defaults to model_dirs when empty).
    std::vector<std::string> lora_roots{};
    // Named LoRA aliases mapping alias -> base model + one or more (adapter, scale) pairs.
    std::vector<LlamaCppLoraAliasOption> lora_aliases{};
    // Opt-in startup greedy smoke test after load (default off).
    bool startup_smoke_test = false;
    // Template-aware chat (wf/si-design-chat-templates-2026-11-29.md 5.3, 5.8). Defaults keep the
    // pre-template behaviour; the serve flags --chat-template-engine, --chat-template-file,
    // --native-tools, --tool-call-format and --tool-grammar set these. A host process can also set
    // SONDER_LLAMACPP_CHAT_TEMPLATE_ENGINE and SONDER_LLAMACPP_NATIVE_TOOLS (read once when the
    // backend is created, overriding the two
    // defaults below only when the option still has its default value).
    //
    // chat_template_engine: "legacy" (default here: llama_chat_apply_template). NOTE: "legacy" does
    // not guarantee legacy-only rendering: when llama.cpp's built-in matcher cannot match the
    // model's template (or the override), the backend falls back to the Jinja engine at load
    // time, even when "legacy" was set explicitly. Templates the matcher handles still render
    // through llama_chat_apply_template. "auto"
    // (the model's own Jinja template when it initialises, else legacy) or "jinja" (load fails
    // when the template does not initialise). With the jinja engine, a chat with no tools and no
    // tool history renders through the model's template, so enable_thinking / reasoning_effort
    // reach it and reasoning is split by the template's own parser.
    std::string chat_template_engine = "legacy";
    // Jinja source replacing the GGUF template (empty = the GGUF's). Read once at load: at most
    // 256 KiB, UTF-8, no NUL byte. Used by both engines.
    std::string chat_template_file;
    // native_tools: advertise Capability::tool_calling, so the HTTP layer passes tools through
    // structured and stops injecting its own tool prompt; the backend then renders tools itself
    // (template-native on the jinja engine when the template supports tools, else SI's Hermes
    // prompt, grammar and parser) and streams tool-call deltas. Default off.
    bool native_tools = false;
    // With native_tools: "auto" (template-native when possible) or "hermes" (always SI's format).
    std::string tool_call_format = "auto";
    // Template-built tool grammar: "lazy" (armed by the template's triggers, as llama-server),
    // "forced" (only for tool_choice required / named) or "off" (parse only).
    std::string tool_grammar = "lazy";
    // Per-request embedding limits on the tokenized inputs (0 = no limit). A single input is
    // always bounded by the context window as well.
    std::uint32_t embed_max_total_tokens = 262144;
    std::uint32_t embed_max_input_tokens = 0;
    // Telemetry verbosity for backend-internal instrumentation. Layer and
    // operator graph telemetry (and Capability::layer_telemetry) activate
    // strictly at TelemetryLevel::deep; below deep no ggml callback is installed.
    TelemetryLevel telemetry_level = TelemetryLevel::standard;
    // Sample graph eval telemetry every N evals when telemetry_level == deep (>= 1).
    std::uint32_t graph_telemetry_sample_every = 1;
    // Collect per-layer / per-op wall timings on sampled evals at deep level.
    bool graph_telemetry_timings = true;
    // Optional non-owning TelemetryBus. It receives backend.layer.timing and
    // backend.operator.activity events at TelemetryLevel::deep, and the
    // kv.sequence.usage events the backend emits directly at TelemetryLevel::standard.
    TelemetryBus* telemetry_bus = nullptr;
    // Id of the owning Engine. kv.sequence.usage emitted directly on the bus uses it as
    // `run_id` and `session_id`, as the engine does for the same event when batched.
    // Empty keeps the `telemetry_context` / backend-name defaults.
    std::string telemetry_engine_id;
    // Optional correlation context for emitted graph telemetry events.
    TelemetryContext telemetry_context{};
};

// Checks the llama.cpp context and placement options (KV cache types,
// flash_attention, ubatch_size vs batch_size, split_mode, main_gpu,
// tensor_split, device name syntax) without loading anything. load_model()
// applies the same checks; hosts call this to reject bad flags at startup.
// Errors: invalid_argument.
Status validate_llamacpp_options(const LlamaCppBackendOptions& options);

std::shared_ptr<Backend> make_llamacpp_backend(LlamaCppBackendOptions options = {});

#define SONDER_HAS_LLAMACPP_DEVICE_HEALTH_API 1
inline constexpr std::string_view kLlamaCppDeviceUnhealthyError = "device_unhealthy";
[[nodiscard]] bool is_llamacpp_device_unhealthy_error(const Status& status) noexcept;
Status recover_llamacpp_device(Backend& backend, std::string_view device);

// Wave-15L scoped prefix cache control & redacted explanation helpers (Ranks #2 & #6).
struct LlamaCppPrefixEraseSummary {
    std::size_t invalidated_entries = 0;
    std::uint64_t cache_revision = 0;
    std::size_t retained_bytes = 0;
};
[[nodiscard]] LlamaCppPrefixEraseSummary invalidate_llamacpp_prefix(
    Backend& backend, std::string_view cache_scope, std::span<const TokenId> prefix);
[[nodiscard]] std::string explain_llamacpp_prefix_json(
    const Backend& backend, std::string_view cache_scope, std::span<const TokenId> prefix);

// Wave-15M native kv_prefix_hint/1 receiver and live Radix cache-policy control helpers.
enum class LlamaCppKvPrefixHintOutcome : std::uint8_t {
    kAccepted = 0,
    kDuplicate = 1,
    kDenied = 2,
    kMiss = 3,
    kBusy = 4,
};
struct LlamaCppKvPrefixHintIdentity {
    std::string principal;
    std::string scope;
    std::string model;
    std::string tokenizer;
    std::string chat_template;
};
[[nodiscard]] LlamaCppKvPrefixHintOutcome apply_llamacpp_kv_prefix_hint_json(
    Backend& backend, const LlamaCppKvPrefixHintIdentity& auth, std::string_view json);
[[nodiscard]] bool revoke_llamacpp_kv_prefix_hint_json(
    Backend& backend, const LlamaCppKvPrefixHintIdentity& auth, std::string_view json);

struct LlamaCppVerifiedPrefixBinding {
    std::string principal;
    std::string scope;
    std::string model;
    std::string tokenizer;
    std::string chat_template;
    std::string calibration_sha256;
    std::string prefix_sha256;
    std::uint64_t shared_bytes = 0;
    std::uint64_t selection_epoch = 0;
    std::uint64_t policy_epoch = 0;
    std::uint64_t revision = 0;
    std::uint64_t generation = 0;
    std::vector<TokenId> tokens;
    std::vector<std::uint8_t> dft_state_blob;
    std::vector<float> mtp_pending_h;
};
struct LlamaCppKvPrefixHintMetrics {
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
[[nodiscard]] std::optional<LlamaCppKvPrefixHintMetrics> inspect_llamacpp_kv_prefix_hint(
    const Backend& backend,
    std::string_view model_id,
    const LlamaCppKvPrefixHintIdentity& owner);
[[nodiscard]] bool authorize_llamacpp_kv_prefix_hint(
    Backend& backend,
    std::string_view model_id,
    const LlamaCppVerifiedPrefixBinding& binding);
[[nodiscard]] bool publish_llamacpp_verified_foreground_prefix(
    Backend& backend,
    std::string_view model_id,
    const LlamaCppVerifiedPrefixBinding& binding,
    std::span<const std::uint8_t> state_blob,
    double estimated_recompute_ms = 0.0);

struct LlamaCppRadixPolicyUpdate {
    std::uint64_t default_soft_lease_ttl_ms = 30'000;
    std::uint64_t max_soft_lease_ttl_ms = 120'000;
    double max_session_soft_lease_fraction = 0.50;
    std::size_t max_session_soft_lease_bytes = 0;
    double max_session_cache_fraction = 1.0;
    double soft_lease_boost = 4.0;
    double recency_half_life_ms = 60'000.0;
};
struct LlamaCppRadixPolicySnapshot {
    std::uint64_t revision = 0;
    std::uint64_t default_soft_lease_ttl_ms = 30'000;
    std::uint64_t max_soft_lease_ttl_ms = 120'000;
    double max_session_soft_lease_fraction = 0.50;
    std::size_t max_session_soft_lease_bytes = 0;
    double max_session_cache_fraction = 1.0;
    double soft_lease_boost = 4.0;
    double recency_half_life_ms = 60'000.0;
};
[[nodiscard]] LlamaCppRadixPolicySnapshot update_llamacpp_radix_cache_policy(
    Backend& backend, const LlamaCppRadixPolicyUpdate& update);

namespace llamacpp_detail {
// Production JSON builders used directly by LlamaCppCoreBackend::runtime_status()
// and exposed here for exact-path unit tests (zero duplicated test logic).
[[nodiscard]] std::string BuildPrefixCheckpointEventJsonForTest(
    std::int32_t tokens,
    double elapsed_ms,
    const std::string& detail,
    const std::vector<std::pair<std::string, std::uint64_t>>& fields);
[[nodiscard]] std::string BuildCplmTree2BudgetDiagnosticsJsonForTest(
    bool has_backend_stats,
    bool active,
    const std::string& schema,
    const std::string& sha256);
[[nodiscard]] std::string BuildW2RepackDiagnosticsJsonForTest(
    std::uint64_t calls,
    std::uint64_t pq2_groups,
    std::uint64_t q4_groups,
    bool ccd1_pinned,
    std::uint64_t last_elapsed_us);
[[nodiscard]] std::string BuildCplmTree2LazyDiagnosticsJsonForTest(
    bool has_backend_stats,
    bool active,
    const std::string& schema,
    const std::string& sha256,
    std::uint64_t calls,
    std::uint64_t ordinary_b1,
    std::uint64_t root_b2,
    std::uint64_t preview_evals,
    std::uint64_t fallback_uncalibrated,
    std::uint64_t greedy_fixed_b3_plus = 0u);
[[nodiscard]] std::string BuildSpeculativeDistributionJsonForTest(
    SpeculativeVerificationMode mode,
    std::uint64_t sample_count,
    std::uint64_t window_capacity,
    double mean_expected_acceptance,
    double mean_tv_distance,
    double observed_accept_rate,
    bool finite);
[[nodiscard]] std::uint64_t ComputeObservedRamWorkspaceBytesForTest(
    std::uint64_t fused_q4_bytes,
    std::uint64_t pq2_routed_bytes) noexcept;
}  // namespace llamacpp_detail

}  // namespace sonder::inference
