// Sonder Inference: shared backend construction and environment defaults for
// command-line hosts (`sonder-infer serve`, and the other sonder-infer
// commands once they adopt it). Part of the server module (SONDER_HAS_SERVER);
// see docs/SERVER.md.
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "sonder/inference/backend.hpp"
#include "sonder/inference/engine.hpp"
#include "sonder/inference/error.hpp"
#include "sonder/inference/json.hpp"
#include "sonder/inference/swa_policy.hpp"
#include "sonder/inference/telemetry.hpp"

namespace sonder::inference {

struct BackendSetup {
    std::string backend;  // "mock", "ollama", "ollama_cloud", "llamacpp" or "llamaserver"
    // Ollama base URL; empty uses the backend default (http://127.0.0.1:11434).
    std::string ollama_url;
    // Allow a non-loopback Ollama host. Remote hosts also need https://, which
    // requires a SONDER_WITH_TLS=ON build (not wired into the default build).
    bool ollama_allow_remote = false;
    // llama.cpp: directories scanned for *.gguf files.
    std::vector<std::string> model_dirs;
    // llama.cpp: layers offloaded for gpu:* devices (-1 = all) and context
    // length (0 = model training context); unset keeps the backend defaults.
    std::optional<std::int32_t> llamacpp_gpu_layers;
    std::optional<std::uint32_t> llamacpp_context_length;
    // llama.cpp: tensor placement overrides, "PATTERN=DEVICE" each
    // (see parse_tensor_override). Applied in order; first match wins.
    std::vector<std::string> llamacpp_tensor_overrides;
    // llama.cpp context options; unset keeps the backend defaults (batch 512,
    // micro-batch = llama.cpp default capped at batch, f16 K and V cache,
    // flash attention auto). See LlamaCppBackendOptions.
    std::optional<std::uint32_t> llamacpp_batch_size;
    std::optional<std::uint32_t> llamacpp_ubatch_size;
    std::optional<std::string> llamacpp_kv_cache_type_k;
    std::optional<std::string> llamacpp_kv_cache_type_v;
    std::optional<bool> llamacpp_kv_k_q4_allowed{};
    std::optional<std::string> llamacpp_flash_attention;
    std::optional<std::int32_t> llamacpp_threads;
    std::optional<bool> llamacpp_use_mmap;
    std::optional<bool> llamacpp_kv_unified;
    std::optional<bool> llamacpp_prefix_cache;
    std::optional<std::uint32_t> llamacpp_slots;
    std::optional<std::string> llamacpp_spec_type;
    std::optional<std::int32_t> llamacpp_spec_draft_max;
    std::optional<std::uint32_t> llamacpp_moe_cache_mib;
    std::optional<double> llamacpp_moe_cache_cpu_share;
    std::optional<std::uint32_t> llamacpp_cache_ram_mib;
    std::optional<std::string> llamacpp_mmproj_path;
    std::optional<SwaKvMode> llamacpp_swa_kv_mode;
    // llama.cpp: run the post-load greedy smoke test (default off).
    std::optional<bool> llamacpp_startup_smoke_test{};
    // llama.cpp: busy-time prefill budget, max prompt tokens per mixed batch step
    // while any slot decodes (LlamaCppBackendOptions::prefill_budget_busy; 0 = no cap).
    std::optional<std::uint32_t> llamacpp_prefill_budget_busy;
    // llama.cpp: further LlamaCppBackendOptions knobs reachable from `serve`
    // (docs/SERVER.md). Unset keeps the backend defaults.
    std::optional<bool> llamacpp_use_mlock;
    std::optional<bool> llamacpp_prefix_coalesce;
    std::optional<bool> llamacpp_enable_shared_prefix_gqa_cpu_hook;
    std::optional<bool> llamacpp_enable_fused_q4_cpu_moe_swiglu;
    std::optional<float> llamacpp_moe_adaptive_top_p;
    std::optional<int> llamacpp_moe_adaptive_max_k;
    std::optional<std::size_t> llamacpp_max_pending_requests;
    std::optional<std::size_t> llamacpp_max_pending_prompt_bytes;
    std::optional<std::uint32_t> llamacpp_checkpoint_spacing_tokens;
    std::optional<std::uint32_t> llamacpp_checkpoint_dense_spacing_tokens;
    std::optional<std::uint32_t> llamacpp_checkpoint_max_per_slot;
    // "<selector>=<policy>" rules, checked by the backend (ParseSpecRule).
    std::vector<std::string> llamacpp_spec_route_rules;
    std::optional<bool> llamacpp_spec_batch_enabled;
    std::optional<std::uint32_t> llamacpp_spec_batch_max_slots;
    std::optional<std::int32_t> llamacpp_spec_batch_max_aggregate_draft_tokens;
    std::optional<std::uint32_t> llamacpp_embed_batch_tokens;
    std::optional<std::uint32_t> llamacpp_embed_max_sequences;
    // Deep telemetry sampling (only read at TelemetryLevel::deep).
    std::optional<std::uint32_t> llamacpp_graph_telemetry_sample_every;
    std::optional<bool> llamacpp_graph_telemetry_timings;
    // Template-aware chat and native tools (LlamaCppBackendOptions::chat_template_engine,
    // chat_template_file, native_tools, tool_call_format, tool_grammar). Unset keeps
    // the backend defaults ("legacy", "", false, "auto", "lazy").
    std::optional<std::string> llamacpp_chat_template_engine;
    std::optional<std::string> llamacpp_chat_template_file;
    std::optional<bool> llamacpp_native_tools;
    std::optional<std::string> llamacpp_tool_call_format;
    std::optional<std::string> llamacpp_tool_grammar;
    // LoRA: root directories that bound adapter files (empty = model_dirs) and
    // named aliases. Mirrors LlamaCppLoraAliasOption so this header does not
    // need the optional backend header.
    struct LlamaCppLoraAliasConfig {
        std::string alias;
        std::string base_model;
        std::vector<std::pair<std::string, float>> adapters;  // path, scale
    };
    std::vector<std::string> llamacpp_lora_roots;
    std::vector<LlamaCppLoraAliasConfig> llamacpp_lora_aliases;
    // MOCK backend: artificial per-token latency.
    std::chrono::microseconds mock_token_delay{0};
    // MOCK backend: >= 0 injects a backend error after that many tokens
    // (failure-path tests; MockBackendOptions::fail_after_tokens).
    std::int32_t mock_fail_after_tokens = -1;

    // External llama-server configuration. These fields deliberately mirror
    // the JSON schema so the server and CLI share one loader without exposing
    // the optional backend header in the always-built server module.
    std::string llamaserver_config;
    std::string llamaserver_mode;  // attach (default) or spawn
    std::string llamaserver_url;
    std::string llamaserver_executable;
    std::vector<std::string> llamaserver_args;
    bool llamaserver_allow_remote = false;
    bool llamaserver_native_completion = true;
    std::string llamaserver_grammar;
    std::uint64_t llamaserver_connect_timeout_ms = 3000;
    std::uint64_t llamaserver_request_timeout_ms = 300000;
    std::uint64_t llamaserver_startup_timeout_ms = 60000;
    std::uint64_t llamaserver_poll_interval_ms = 50;
    std::uint64_t llamaserver_shutdown_timeout_ms = 2000;
    std::uint64_t llamaserver_restart_backoff_ms = 100;
    std::uint64_t llamaserver_max_restart_backoff_ms = 2000;
    std::uint64_t llamaserver_max_restarts = 3;
    std::string llamaserver_ca_bundle_path;
    std::string llamaserver_pinned_sha256;
    std::string llamaserver_pinned_cert_path;
    bool llamaserver_insecure_skip_verify = false;
    std::string llamaserver_server_name;
    std::uint64_t llamaserver_handshake_timeout_ms = 10000;
    // Spawn-mode runtime diagnostics (JSON "spill_guard", "log_file",
    // "kv_pairing_check"; docs/integration/vram-spill.md).
    bool llamaserver_spill_guard = true;
    std::string llamaserver_spill_policy = "warn";  // warn, refuse or auto_fit
    std::uint64_t llamaserver_spill_threshold_mib = 256;
    std::uint64_t llamaserver_spill_baseline_mib = 0;
    std::uint64_t llamaserver_spill_baseline_per_1k_ctx_mib = 0;
    std::uint64_t llamaserver_spill_sample_interval_ms = 5000;
    double llamaserver_fit_step_factor = 0.85;
    std::uint64_t llamaserver_fit_step_align = 1024;
    std::uint64_t llamaserver_fit_min_ctx = 8192;
    std::uint64_t llamaserver_fit_max_attempts = 4;
    // Integrated UMA mode ("off", "on", or "auto"; default "off" preserves
    // discrete-GPU behavior). Propagates to residency unless overridden there.
    std::string llamaserver_spill_uma_mode = "off";
    // Spawn/attach child stall watchdog (JSON "stall_guard").
    bool llamaserver_stall_guard = true;
    std::uint64_t llamaserver_stall_seconds = 90;
    std::string llamaserver_stall_policy = "warn";  // warn or restart; cancel with generic_progress
    bool llamaserver_stall_generic_progress = false;
    // Slow OpenAI-compatible upstreams (docs/integration/colibri.md).
    std::string llamaserver_api_key_env;
    std::uint64_t llamaserver_idle_timeout_ms = 0;           // 0 = off
    std::uint64_t llamaserver_first_content_timeout_ms = 0;  // 0 = off
    std::uint64_t llamaserver_keepalive_gap_ms = 10000;
    bool llamaserver_unlimited_request_timeout = false;
    bool llamaserver_upstream_grammar = true;
    // Nested JSON "spill_guard.residency" mirror. Kept independent of the
    // optional llamaserver backend header so config loading remains available
    // in builds without that backend.
    struct LlamaServerResidencyConfig {
        bool enabled = true;
        bool expect_gpu = false;
        std::uint64_t min_dedicated_mib = 512;
        std::uint64_t consecutive_samples = 3;
        double eviction_fraction = 0.25;
        std::uint64_t eviction_mib = 2048;
        std::string on_eviction = "warn";
        std::uint64_t max_eviction_restarts = 1;
        // Empty inherits llamaserver_spill_uma_mode; otherwise "off", "on", or "auto".
        std::string uma_mode;
    } llamaserver_residency;
    // Spawn-mode host RAM admission and floor guard (JSON "host_memory").
    // The two estimate fields are not read from JSON: serve fills them from
    // the active launch profile's VRAM estimate (VramEstimate::
    // host_resident_bytes / host_private_bytes).
    struct LlamaServerHostMemoryConfig {
        std::uint64_t estimated_resident_bytes = 0;
        std::uint64_t estimated_private_bytes = 0;
        // VramEstimate::host_estimate_lower_bound; not read from JSON.
        bool estimate_lower_bound = false;
        std::uint64_t reserve_mib = 2048;
        bool override_refusal = false;
        bool floor_enabled = false;
        std::string floor_policy = "warn";  // warn, stop_admission or restart_smaller_ctx
        std::uint64_t floor_mib = 0;
        std::uint64_t resume_mib = 0;
        std::uint64_t consecutive_samples = 2;
        std::uint64_t sample_interval_ms = 5000;
        std::uint64_t restart_cooldown_ms = 60000;
        std::uint64_t max_restarts = 1;
    } llamaserver_host_memory;
    std::string llamaserver_log_file;
    bool llamaserver_kv_pairing_check = true;
    // JSON "context_length" (served context when /props is unavailable) and
    // "slot_affinity" (id_slot pinning; docs/integration/llama-server.md).
    std::uint64_t llamaserver_context_length = 0;
    bool llamaserver_slot_affinity = true;
    std::vector<std::pair<std::string, std::string>> llamaserver_environment;
    // Isolated llama.cpp RPC worker (JSON "rpc_worker", spawn mode only;
    // docs/integration/rpc-worker.md). Mirrors LlamaServerRpcWorkerOptions;
    // the backend validates the server literals before any child starts.
    struct LlamaServerRpcWorkerConfig {
        // Same bounds as LlamaServerRpcWorkerOptions (static_assert in
        // backend_setup.cpp when the llamaserver backend is built).
        static constexpr std::size_t kMaxServers = 16;
        static constexpr std::size_t kMaxServerChars = 21;
        bool enabled = false;
        std::vector<std::string> servers;
        bool allow_public_addresses = false;
    } llamaserver_rpc_worker;
    // Optional llama-server prefix warm-up. Kept here as mirrors so the
    // always-built server/CLI setup loader does not depend on the optional
    // llamaserver backend header.
    std::string llamaserver_warmup_messages_file;
    json::Object llamaserver_warmup_chat_template_kwargs;
    bool llamaserver_warmup_all_slots = true;
    std::vector<std::uint32_t> llamaserver_warmup_slots;
    bool llamaserver_warmup_on_restart = true;
    std::size_t llamaserver_warmup_max_prefix_chars = 262144;
    // Opt-in workload-aware adaptive speculation controller (JSON
    // "adaptive_speculation"). Kept independent of the optional llamaserver
    // backend header so config loading stays available in all builds.
    struct LlamaServerAdaptiveSpeculationConfig {
        bool enabled = false;
        std::uint32_t min_draft_n = 0;
        std::uint32_t initial_draft_n = 3;
        std::uint32_t max_draft_n = 6;
        std::size_t window_size = 16;
        std::size_t min_samples = 4;
        double pause_acceptance_threshold = 0.25;
        double step_down_acceptance_threshold = 0.45;
        double step_up_acceptance_threshold = 0.72;
        std::uint32_t cooldown_requests = 8;
        std::uint32_t probe_draft_n = 1;
        std::uint64_t min_draft_tokens_per_sample = 4;
    } llamaserver_adaptive_speculation;

    // Ollama Cloud provider ("ollama_cloud"), loaded from the strict JSON of
    // load_ollama_cloud_config() (docs/integration/ollama-cloud.md). Mirrors
    // are kept here so config loading does not need the optional backend
    // header. The API key itself is never stored here, only where it lives.
    std::string ollama_cloud_config{};     // path of the loaded file
    std::string ollama_cloud_base_url{};   // empty = https://ollama.com
    std::string ollama_cloud_api_key_env{};   // variable NAME, e.g. OLLAMA_API_KEY
    std::string ollama_cloud_api_key_file{};  // path of a file holding only the key
    std::vector<std::string> ollama_cloud_models{};  // the cloud allowlist
    std::uint64_t ollama_cloud_connect_timeout_ms = 10000;
    std::uint64_t ollama_cloud_request_timeout_ms = 900000;
    std::uint64_t ollama_cloud_idle_timeout_ms = 120000;
    std::string ollama_cloud_ca_bundle_path{};
    // "allow_custom_endpoint": a base_url other than https://ollama.com (port
    // 443) is refused unless this is true; the key is sent to that host.
    bool ollama_cloud_allow_custom_endpoint = false;
    // "max_response_bytes": raw bytes per response, 1..64 MiB (default 64 MiB).
    std::uint64_t ollama_cloud_max_response_bytes = std::uint64_t{64} << 20;

    // Host telemetry forwarded to backends that emit their own events. Not
    // read from JSON: `sonder-infer serve` fills both from --telemetry-level
    // and its engine's TelemetryBus before make_backend(). Only the llamacpp
    // backend reads them today: at TelemetryLevel::deep it installs the ggml
    // graph callback and emits backend.layer.timing /
    // backend.operator.activity (no request text) onto telemetry_bus; below
    // deep nothing is installed, so the default keeps the existing cost.
    TelemetryLevel telemetry_level = TelemetryLevel::standard;
    // Non-owning; must outlive every backend built from this setup (serve's
    // Engine owns the bus and drops its backends before destroying it).
    TelemetryBus* telemetry_bus = nullptr;
    // Owning engine's id: run_id/session_id of directly emitted kv.sequence.usage events.
    std::string telemetry_engine_id;
    // Physical-preemption limits for the llamacpp batch worker. Not read from
    // JSON: `sonder-infer serve` fills them from its engine's SchedulingOptions
    // (max_requeue_count, anti_starvation_preemption_cap). Unset keeps the
    // backend defaults (8 and 3).
    std::optional<std::uint32_t> llamacpp_preempt_max_requeue_count;
    std::optional<std::uint32_t> llamacpp_preempt_anti_starvation_cap;
};

// Values taken from the environment when the matching option is absent:
//   backend    <- SONDER_INFER_BACKEND
//   model      <- SONDER_INFER_MODEL
//   ollama_url <- SONDER_OLLAMA_URL, then OLLAMA_HOST (normalized)
struct BackendEnvDefaults {
    std::optional<std::string> backend;
    std::optional<std::string> model;
    std::optional<std::string> ollama_url;
};

// Reads the defaults through `lookup` (std::getenv when empty). Empty
// variables count as unset.
using EnvLookup = std::function<std::optional<std::string>(const char* name)>;
BackendEnvDefaults backend_env_defaults(const EnvLookup& lookup = {});

// Turns an OLLAMA_HOST value ("host", "host:port", "http://host:port",
// "0.0.0.0") into a base URL. A wildcard bind address maps to 127.0.0.1 and
// a missing port to 11434.
std::string normalize_ollama_host(std::string_view value);

// Splits "PATTERN=DEVICE" at the last '=' (patterns may contain '=').
// Errors: invalid_argument when either side is empty or '=' is missing.
Result<std::pair<std::string, std::string>> parse_tensor_override(std::string_view spec);

// Loads the strict llamaserver JSON object into setup. Unknown keys and
// malformed types are rejected before any executable is started.
Status load_llamaserver_config(const std::string& path, BackendSetup& setup);

// Loads the strict ollama_cloud JSON object (base_url, allow_custom_endpoint,
// api_key_env | api_key_file, models, connect/request/idle_timeout_ms,
// max_response_bytes, ca_bundle_path) into setup. Unknown keys are rejected;
// an inline "api_key" is refused with a pointer to api_key_env /
// api_key_file. A base_url off the Ollama Cloud origin needs
// "allow_custom_endpoint": true. Messages never contain key material and
// never quote base_url.
Status load_ollama_cloud_config(const std::string& path, BackendSetup& setup);

// Pattern for MoE expert weights (llama.cpp's --cpu-moe); `--moe-experts cpu`
// adds "<this>=cpu" ahead of any explicit --tensor-override.
inline constexpr const char* kMoeExpertTensorOverridePattern = R"(\.ffn_(up|down|gate)_(ch|)exps)";

// Backends compiled into this build, in a stable order ("mock" first).
std::vector<std::string> available_backend_names();

// True for backends whose output is synthetic (the MOCK backend).
bool is_synthetic_backend(std::string_view name) noexcept;

// Points `setup` at the engine that will own the backend: its telemetry bus and its id
// (run_id/session_id of directly emitted kv.sequence.usage). Every host that builds a
// backend for an Engine calls this, so the bus and the id cannot be set apart.
void attach_engine_telemetry(BackendSetup& setup, Engine& engine);

// Builds the named backend. Errors: invalid_argument for an unknown name or
// invalid backend options, unsupported for a backend this build does not
// include.
Result<std::shared_ptr<Backend>> make_backend(const BackendSetup& setup);

// Checks backend-specific options without building anything: for "llamacpp"
// in a build that has it, the tensor override syntax and the context options
// (validate_llamacpp_options). Other backends, and llamacpp options in a
// build without llama.cpp, are not checked here. Errors: invalid_argument.
Status validate_backend_setup(const BackendSetup& setup);

}  // namespace sonder::inference
