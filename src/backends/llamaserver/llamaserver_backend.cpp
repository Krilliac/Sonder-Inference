#include "sonder/inference/backends/llamaserver.hpp"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "adaptive_speculation.hpp"
#include "llamaserver_options.hpp"
#include "llamaserver_protocol.hpp"
#include "llamaserver_stream.hpp"
#include "net/http_client.hpp"
#include "prefix_warmup.hpp"
#include "rpc_worker.hpp"
#include "slot_affinity.hpp"
#include "supervisor.hpp"

namespace sonder::inference {
namespace {

std::string find_arg_value(const std::vector<std::string> &args, std::string_view short_flag,
                           std::string_view long_flag) {
    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string_view arg = args[i];
        if ((!short_flag.empty() && arg == short_flag) || (!long_flag.empty() && arg == long_flag)) {
            if (i + 1u < args.size())
                return args[i + 1u];
            return {};
        }
        if (!long_flag.empty() && arg.size() > long_flag.size() + 1u &&
            arg.compare(0, long_flag.size(), long_flag) == 0 && arg[long_flag.size()] == '=') {
            return std::string(arg.substr(long_flag.size() + 1u));
        }
    }
    return {};
}

std::string build_target_identity(const LlamaServerBackendOptions &options,
                                  const std::vector<std::string> &launch_args,
                                  const ModelDescriptor &descriptor,
                                  const llamaserver::ServerProps &props) {
    std::string raw;
    if (options.mode == LlamaServerMode::spawn) {
        raw = "spawn|exe=" + options.executable;
        if (std::string model_arg = find_arg_value(launch_args, "-m", "--model"); !model_arg.empty())
            raw += "|model_path=" + model_arg;
        else if (std::string hf_arg = find_arg_value(launch_args, "-hf", "--hf-repo"); !hf_arg.empty())
            raw += "|hf=" + hf_arg;
    } else {
        raw = "attach|url=" + options.base_url;
    }
    raw += "|id=" + descriptor.name;
    if (!descriptor.quantization.empty())
        raw += "|q=" + descriptor.quantization;
    if (descriptor.size_bytes > 0u)
        raw += "|bytes=" + std::to_string(descriptor.size_bytes);
    if (props.n_ctx > 0u)
        raw += "|ctx=" + std::to_string(props.n_ctx);
    if (props.total_slots > 0u)
        raw += "|slots=" + std::to_string(props.total_slots);
    return llamaserver::normalize_speculation_identity(raw);
}

std::string build_draft_identity(const LlamaServerBackendOptions &options,
                                 const std::vector<std::string> &launch_args) {
    std::string raw;
    const std::string spec_type = find_arg_value(launch_args, "", "--spec-type");
    const std::string draft_model = find_arg_value(launch_args, "-md", "--model-draft");
    if (!spec_type.empty())
        raw += "type=" + spec_type;
    if (!draft_model.empty()) {
        if (!raw.empty())
            raw += '|';
        raw += "draft_path=" + draft_model;
    }
    if (raw.empty())
        raw = (options.mode == LlamaServerMode::spawn) ? "spawn_default" : "upstream_default";
    return llamaserver::normalize_speculation_identity(raw);
}

class ActiveGenerationGuard {
  public:
    explicit ActiveGenerationGuard(std::atomic<std::uint32_t> &counter) noexcept
        : counter_(&counter), active_count_(counter.fetch_add(1u, std::memory_order_acq_rel) + 1u) {}
    ~ActiveGenerationGuard() noexcept {
        if (counter_ != nullptr)
            counter_->fetch_sub(1u, std::memory_order_acq_rel);
    }
    ActiveGenerationGuard(const ActiveGenerationGuard &) = delete;
    ActiveGenerationGuard &operator=(const ActiveGenerationGuard &) = delete;
    [[nodiscard]] std::uint32_t active_count() const noexcept { return active_count_; }

  private:
    std::atomic<std::uint32_t> *counter_ = nullptr;
    std::uint32_t active_count_ = 1u;
};

class ProbeGuard {
  public:
    ProbeGuard(llamaserver::AdaptiveSpeculationPolicy *policy,
               llamaserver::SpeculationContextKey key,
               bool active,
               std::uint64_t probe_id) noexcept
        : policy_(policy), key_(std::move(key)), active_(active), probe_id_(probe_id) {}
    ~ProbeGuard() noexcept {
        if (active_ && policy_ != nullptr) {
            try {
                policy_->cancel_probe(key_, probe_id_);
            } catch (...) {
            }
        }
    }
    ProbeGuard(const ProbeGuard &) = delete;
    ProbeGuard &operator=(const ProbeGuard &) = delete;
    void disarm() noexcept { active_ = false; }

  private:
    llamaserver::AdaptiveSpeculationPolicy *policy_ = nullptr;
    llamaserver::SpeculationContextKey key_;
    bool active_ = false;
    std::uint64_t probe_id_ = 0;
};

void record_speculation_observation(llamaserver::AdaptiveSpeculationPolicy *policy,
                                    const GenerateStats &stats,
                                    const llamaserver::SpeculationContextKey &key,
                                    const llamaserver::SpeculationDecision &decision,
                                    double measured_decode_span_ms,
                                    ProbeGuard &probe_guard) {
    if (policy == nullptr)
        return;
    const bool has_timings = stats.backend_timings.has_value();
    if (!has_timings && stats.eval_ns == 0u && measured_decode_span_ms <= 0.0 &&
        !stats.predicted_tokens_per_second.has_value()) {
        return;
    }

    llamaserver::SpeculationObservation obs;
    if (has_timings) {
        obs = llamaserver::observation_from_timings(*stats.backend_timings, key.workload);
    } else {
        obs.workload = key.workload;
        obs.predicted_n = stats.completion_tokens;
        obs.draft_n = stats.draft_tokens.value_or(0u);
        obs.draft_n_accepted = std::min(stats.draft_accepted_tokens.value_or(0u), obs.draft_n);
        if (stats.prompt_eval_ns > 0u)
            obs.prompt_or_restore_ms = static_cast<double>(stats.prompt_eval_ns) / 1e6;
    }
    obs.context_key = key;
    obs.has_context_key = true;
    obs.draft_n_used = decision.draft_n_max;

    // Prefer non-overlapping decode-only duration: backend predicted_ms, then
    // backend eval_ns, then observed post-TTFT decode wall span (strictly
    // excluding prompt prefill / prefix-restore latency).
    if (obs.decode_elapsed_ms <= 0.0) {
        if (stats.eval_ns > 0u) {
            obs.decode_elapsed_ms = static_cast<double>(stats.eval_ns) / 1e6;
        } else if (std::isfinite(measured_decode_span_ms) && measured_decode_span_ms > 0.0 &&
                   obs.predicted_n > 1u) {
            obs.decode_elapsed_ms = measured_decode_span_ms;
        }
    }
    if (obs.prompt_or_restore_ms <= 0.0 && stats.prompt_eval_ns > 0u)
        obs.prompt_or_restore_ms = static_cast<double>(stats.prompt_eval_ns) / 1e6;
    if (obs.decode_tps <= 0.0 && stats.predicted_tokens_per_second.has_value() &&
        std::isfinite(*stats.predicted_tokens_per_second) && *stats.predicted_tokens_per_second > 0.0) {
        obs.decode_tps = *stats.predicted_tokens_per_second;
    }
    obs.is_probe = decision.is_probe;
    obs.probe_id = decision.probe_id;
    probe_guard.disarm();
    policy->observe(obs);
}

std::string path_basename_only(std::string_view path) {
    const std::size_t slash = path.find_last_of("/\\");
    return std::string(slash == std::string_view::npos ? path : path.substr(slash + 1));
}

struct ParsedUpstreamSpecConfig {
    bool has_spec_flag = false;
    std::string configured_method;
    std::optional<std::uint32_t> configured_draft_limit;
    std::string draft_identity;
};

ParsedUpstreamSpecConfig parse_upstream_spec_config(const LlamaServerBackendOptions &options) {
    ParsedUpstreamSpecConfig out;
    if (!options.native_completion) {
        out.configured_method = "none";
        return out;
    }
    const auto &args = options.args;
    const auto take_value = [&args](std::size_t &idx) -> std::string_view {
        const std::string &raw = args[idx];
        const std::size_t eq = raw.find('=');
        if (eq != std::string::npos) {
            return std::string_view(raw).substr(eq + 1);
        }
        if (idx + 1 < args.size()) {
            return args[++idx];
        }
        return {};
    };
    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string_view raw = args[i];
        const std::size_t eq = raw.find('=');
        const std::string_view flag = eq == std::string_view::npos ? raw : raw.substr(0, eq);
        if (flag == "--spec-type") {
            const std::string_view val = take_value(i);
            if (!val.empty()) {
                out.has_spec_flag = true;
                out.configured_method = std::string(val);
            }
        } else if (flag == "--model-draft" || flag == "-md") {
            const std::string_view val = take_value(i);
            if (!val.empty()) {
                out.has_spec_flag = true;
                out.draft_identity = path_basename_only(val);
                if (out.configured_method.empty()) {
                    out.configured_method = "draft-model";
                }
            }
        } else if (flag == "--draft" || flag == "--draft-max") {
            const std::string_view val = take_value(i);
            std::uint32_t parsed = 0;
            const auto res = std::from_chars(val.data(), val.data() + val.size(), parsed);
            if (res.ec == std::errc{} && res.ptr == val.data() + val.size()) {
                out.has_spec_flag = true;
                out.configured_draft_limit = parsed;
            }
        } else if (flag == "--lookup-cache-static" || flag == "--lookup-cache-dynamic") {
            (void)take_value(i);
            out.has_spec_flag = true;
            if (out.configured_method.empty()) {
                out.configured_method = "ngram-cache";
            }
        } else if (flag == "--spec-ngram-size-n") {
            (void)take_value(i);
            out.has_spec_flag = true;
            if (out.configured_method.empty()) {
                out.configured_method = "ngram";
            }
        }
    }
    if (options.adaptive_speculation.enabled) {
        out.has_spec_flag = true;
        if (out.configured_method.empty()) {
            out.configured_method = "adaptive";
        }
        if (!out.configured_draft_limit.has_value()) {
            out.configured_draft_limit = options.adaptive_speculation.initial_draft_n;
        }
    }
    return out;
}

class LlamaServerModel;
class LlamaServerBackendImpl final : public LlamaServerBackend,
                                     public std::enable_shared_from_this<LlamaServerBackendImpl> {
  public:
    explicit LlamaServerBackendImpl(LlamaServerBackendOptions options)
        : options_(std::move(options)),
          validation_(llamaserver::validate_backend_options(options_)),
          parsed_spec_(parse_upstream_spec_config(options_)) {
        if (validation_.ok() && options_.adaptive_speculation.enabled && options_.native_completion) {
            adaptive_spec_ = std::make_unique<llamaserver::AdaptiveSpeculationPolicy>(
                llamaserver::to_adaptive_speculation_config(options_.adaptive_speculation));
        }
        if (validation_.ok() && !options_.warmup.messages_file.empty())
            warmup_ = std::make_shared<llamaserver::PrefixWarmup>(options_);
        if (validation_.ok() && options_.mode == LlamaServerMode::spawn) {
            llamaserver::SupervisorOptions s;
            s.environment = options_.environment;
            s.executable = options_.executable;
            // rpc_worker (validated above) prepends --rpc; operator args never carry it.
            s.arguments = llamaserver::rpc_worker_arguments(options_.rpc_worker, options_.args);
            s.readiness_timeout = options_.startup_timeout;
            s.health_poll_interval = options_.poll_interval;
            s.restart_initial_backoff = options_.restart_backoff;
            s.restart_max_backoff = options_.max_restart_backoff;
            s.shutdown_timeout = options_.shutdown_timeout;
            s.max_restarts = options_.max_restarts;
            s.spill_guard = llamaserver::to_spill_guard_options(options_.spill_guard, options_.args);
            (void)llamaserver::to_host_memory_options(options_.host_memory, s.host_memory);  // policy validated above
            s.log_file = options_.diagnostics.log_file;
            s.kv_pairing_check = options_.diagnostics.kv_pairing_check;
            s.warmup = warmup_;
            s.native_completion = options_.native_completion;
            s.stall_guard.enabled = options_.stall_guard.enabled;
            s.stall_guard.stall_seconds = options_.stall_guard.stall_seconds;
            s.stall_guard.policy = options_.stall_guard.policy;
            supervisor_ = std::make_unique<llamaserver::Supervisor>(std::move(s));
        }
        if (validation_.ok() && warmup_ && options_.mode == LlamaServerMode::attach)
            warmup_->start(options_.base_url, true);
        if (validation_.ok() && options_.native_completion && options_.mode == LlamaServerMode::attach) {
            // prepare preserves the validated URL and all existing TLS policy.
            const auto request = prepare("GET", "", {}, {});
            if (request.ok()) {
                llamaserver::SupervisorOptions s;
                s.attached_endpoint = request.value();
                s.arguments = options_.args;
                s.spill_guard.enabled = false;
                s.spill_guard.sample_interval = options_.spill_guard.sample_interval;
                s.kv_pairing_check = false;
                s.stall_guard.enabled = options_.stall_guard.enabled;
                s.stall_guard.stall_seconds = options_.stall_guard.stall_seconds;
                s.stall_guard.policy = options_.stall_guard.policy;
                attached_monitor_ = std::make_unique<llamaserver::Supervisor>(std::move(s));
            }
        }
    }
    ~LlamaServerBackendImpl() override {
        if (supervisor_)
            supervisor_->stop();
        stop_attached_monitor();
        if (warmup_)
            warmup_->stop();
    }
    bool sonder_serve_compat() const noexcept { return sonder_serve_compat_.load(std::memory_order_acquire); }
    bool effective_native_completion() const noexcept { return options_.native_completion && !sonder_serve_compat(); }
    void ensure_attached_monitor_started() const {
        if (sonder_serve_compat())
            return;
        std::lock_guard<std::mutex> lock(monitor_mutex_);
        if (attached_monitor_ && !attached_monitor_started_) {
            attached_monitor_started_ = true;
            // Observer startup failure remains diagnostic, never changes requests.
            (void)attached_monitor_->start();
        }
    }
    void note_sonder_serve_upstream() {
        sonder_serve_compat_.store(true, std::memory_order_release);
        stop_attached_monitor();
    }
    std::string name() const override { return kLlamaServerBackendName; }
    std::string description() const override {
        return options_.mode == LlamaServerMode::spawn ? "Supervised external llama-server"
                                                       : "OpenAI-compatible HTTP upstream";
    }
    BackendCapabilities capabilities() const override {
        BackendCapabilities c;
        c.add(Capability::streaming)
            .add(Capability::remote_process)
            .add(Capability::embeddings)
            .add(Capability::tool_calling)
            .add(Capability::multimodal)
            .add(Capability::logprobs);
        if (options_.upstream_grammar || !options_.grammar.empty())
            c.add(Capability::structured_output);
        // These indicate delegation support, not measured acceleration or KV ownership.
        const bool native = effective_native_completion();
        if (native)
            c.add(Capability::speculative_decode).add(Capability::prefix_reuse);
        if (native || sonder_serve_compat())
            c.add(Capability::reranking);
        return c;
    }
    std::vector<CapabilityStatusEntry> capability_statuses() const override {
        const bool native = effective_native_completion();
        std::vector<CapabilityStatusEntry> out;
        {
            CapabilityStatus s;
            s.adapter_supports = capability_state_from_bool(native);
            s.build_supports = CapabilityState::unknown;  // external executable capability is not proven by adapter
            if (!native) {
                s.configured = CapabilityState::no;
                s.observed_active = CapabilityState::no;
                s.note = sonder_serve_compat() ? "sonder_serve_openai_compat" : "generic_openai_mode";
            } else {
                if (parsed_spec_.has_spec_flag) {
                    s.configured = CapabilityState::yes;
                } else if (options_.mode == LlamaServerMode::spawn) {
                    s.configured = CapabilityState::no;
                } else {
                    s.configured = CapabilityState::unknown;
                }
                s.observed_active =
                    observed_speculation_active_.load(std::memory_order_relaxed) ? CapabilityState::yes
                                                                                 : CapabilityState::unknown;
                s.note = "delegated_upstream";
            }
            s.qualified_beneficial = CapabilityState::unknown;
            out.emplace_back("speculative_decode", std::move(s));
        }
        {
            CapabilityStatus s;
            s.adapter_supports = capability_state_from_bool(native);
            s.build_supports = CapabilityState::unknown;
            s.configured = capability_state_from_bool(native);
            if (!native) {
                s.observed_active = CapabilityState::no;
                s.note = sonder_serve_compat() ? "sonder_serve_openai_compat" : "generic_openai_mode";
            } else {
                s.observed_active =
                    observed_prefix_reuse_.load(std::memory_order_relaxed) ? CapabilityState::yes
                                                                           : CapabilityState::unknown;
                s.note = "delegated_upstream";
            }
            s.qualified_beneficial = CapabilityState::unknown;
            out.emplace_back("prefix_reuse", std::move(s));
        }
        {
            CapabilityStatus s;
            s.adapter_supports = CapabilityState::no;
            s.build_supports = CapabilityState::unknown;
            s.configured = CapabilityState::unknown;
            s.observed_active = CapabilityState::unknown;
            s.qualified_beneficial = CapabilityState::unknown;
            s.note = "upstream_owned";
            out.emplace_back("host_l2_cache", std::move(s));
        }
        {
            const bool grammar_ok = options_.upstream_grammar || !options_.grammar.empty();
            CapabilityStatus s;
            s.adapter_supports = capability_state_from_bool(grammar_ok);
            s.build_supports = grammar_ok ? CapabilityState::unknown : CapabilityState::no;
            s.configured = capability_state_from_bool(!options_.grammar.empty() || grammar_ok);
            s.observed_active = grammar_ok ? CapabilityState::unknown : CapabilityState::no;
            s.qualified_beneficial = CapabilityState::unknown;
            s.note = "delegated_upstream";
            out.emplace_back("structured_output", std::move(s));
        }
        for (const char *cap_name : {"embeddings", "tool_calling", "multimodal", "logprobs"}) {
            CapabilityStatus s;
            s.adapter_supports = CapabilityState::yes;
            s.build_supports = CapabilityState::unknown;
            s.configured = CapabilityState::unknown;
            s.observed_active = CapabilityState::unknown;
            s.qualified_beneficial = CapabilityState::unknown;
            s.note = "delegated_upstream";
            out.emplace_back(cap_name, std::move(s));
        }
        {
            const bool rerank_ok = native || sonder_serve_compat();
            CapabilityStatus s;
            s.adapter_supports = capability_state_from_bool(rerank_ok);
            s.build_supports = rerank_ok ? CapabilityState::unknown : CapabilityState::no;
            s.configured = rerank_ok ? CapabilityState::unknown : CapabilityState::no;
            s.observed_active = rerank_ok ? CapabilityState::unknown : CapabilityState::no;
            s.qualified_beneficial = CapabilityState::unknown;
            s.note = rerank_ok ? "delegated_upstream" : "generic_openai_mode";
            out.emplace_back("reranking", std::move(s));
        }
        {
            CapabilityStatus s;
            s.adapter_supports = CapabilityState::no;
            s.build_supports = CapabilityState::no;
            s.configured = CapabilityState::no;
            s.observed_active = CapabilityState::no;
            s.qualified_beneficial = CapabilityState::unknown;
            out.emplace_back("recurrent_checkpoint", std::move(s));
        }
        return out;
    }
    const ParsedUpstreamSpecConfig &parsed_spec_config() const noexcept { return parsed_spec_; }
    void record_execution_observation(const EffectiveExecutionReport &report) {
        if (report.speculation_observed_active == CapabilityState::yes) {
            observed_speculation_active_.store(true, std::memory_order_relaxed);
        }
        if (report.cache.device_prefix_reused_tokens.has_value() && *report.cache.device_prefix_reused_tokens > 0u) {
            observed_prefix_reuse_.store(true, std::memory_order_relaxed);
        }
        std::lock_guard<std::mutex> lock(exec_report_mutex_);
        last_execution_report_ = bound_effective_execution_report(report);
    }
    EffectiveExecutionReport snapshot_effective_execution() const {
        {
            std::lock_guard<std::mutex> lock(exec_report_mutex_);
            if (last_execution_report_.has_value()) {
                return *last_execution_report_;
            }
        }
        EffectiveExecutionReport eff;
        if (!effective_native_completion()) {
            eff.configured_spec_method = "none";
            eff.effective_spec_method = "none";
            eff.fallback_reason = std::string(kSpecReasonNotSupported);
            eff.speculation_observed_active = CapabilityState::no;
        } else {
            eff.configured_spec_method = parsed_spec_.configured_method;
            eff.configured_draft_limit = parsed_spec_.configured_draft_limit;
            eff.draft_identity = parsed_spec_.draft_identity;
            eff.speculation_observed_active = CapabilityState::unknown;
        }
        return bound_effective_execution_report(std::move(eff));
    }
    // /props is fetched during model discovery and cached per upstream
    // instance.  Admission may use this snapshot without issuing network I/O
    // from a const query; zero means that the upstream did not report slots.
    std::size_t max_concurrent_requests() const override {
        std::lock_guard<std::mutex> lock(props_mutex_);
        return props_fetched_ ? static_cast<std::size_t>(props_.total_slots) : 0;
    }
    Result<std::string> probe() override {
        auto models = list_models();
        if (!models.ok())
            return models.status();
        if (sonder_serve_compat())
            return std::string("sonder-infer serve (OpenAI-compatible HTTP API)");
        return std::string("OpenAI-compatible HTTP API");  // no fabricated upstream version
    }
    Result<std::vector<ModelDescriptor>> list_models() override {
        auto response = request("GET", "/v1/models", {});
        if (!response.ok())
            return response.status();
        auto parsed = json::parse(response.value());
        if (!parsed.ok())
            return llamaserver::protocol_error("malformed /v1/models response");
        if (options_.mode == LlamaServerMode::attach && options_.native_completion) {
            if (is_sonder_serve_envelope(parsed.value())) {
                note_sonder_serve_upstream();
            } else {
                ensure_attached_monitor_started();
            }
        }
        const auto *data = parsed->find("data");
        if (!data || !data->is_array())
            return llamaserver::protocol_error("missing model data array");
        std::vector<ModelDescriptor> models;
        for (const auto &item : data->as_array()) {
            const auto *id = item.find("id");
            if (!id || !id->is_string() || id->as_string().empty())
                return llamaserver::protocol_error("missing model id");
            ModelDescriptor model;
            model.name = id->as_string();
            model.backend = kLlamaServerBackendName;
            model.resident = false;
            if (const auto *sonder_item = item.find("sonder"); sonder_item && sonder_item->is_object()) {
                if (const auto *ctx = sonder_item->find("context_length");
                    ctx && ctx->is_integer() && ctx->as_int(0) > 0) {
                    model.context_length = ctx->as_uint();
                }
                if (const auto *res = sonder_item->find("resident"); res && res->is_bool()) {
                    model.resident = res->as_bool();
                }
            }
            models.push_back(std::move(model));
        }
        return models;
    }
    Result<std::shared_ptr<BackendModel>> load_model(const ModelLoadOptions &options) override;
    Status save_slot(std::uint32_t slot, const std::string &filename) override {
        return slot_action(slot, filename, "save");
    }
    Status restore_slot(std::uint32_t slot, const std::string &filename) override {
        return slot_action(slot, filename, "restore");
    }
    const LlamaServerBackendOptions &options() const { return options_; }
    llamaserver::AdaptiveSpeculationPolicy *adaptive_speculation() const noexcept { return adaptive_spec_.get(); }
    std::atomic<std::uint32_t> &active_generations() noexcept { return active_generations_; }
    std::vector<std::string> effective_launch_args() const {
        return supervisor_ ? supervisor_->launch_arguments() : options_.args;
    }
    // Native attach observes the upstream without owning its process. Generic
    // OpenAI attach stays silent unless prefix warm-up was configured.
    std::optional<BackendRuntimeStatus> runtime_status() const override {
        ensure_attached_monitor_started();
        std::optional<BackendRuntimeStatus> monitor_status;
        {
            std::lock_guard<std::mutex> lock(monitor_mutex_);
            if (attached_monitor_)
                monitor_status = attached_monitor_->runtime_status();
        }
        const bool native = effective_native_completion();
        const bool generic_report = options_.stall_guard.generic_progress || !options_.api_key_env.empty();
        if (!supervisor_ && !monitor_status.has_value() && !warmup_ && !(adaptive_spec_ && native) && !generic_report)
            return std::nullopt;
        auto status = supervisor_              ? supervisor_->runtime_status()
                      : monitor_status         ? std::move(*monitor_status)
                                               : BackendRuntimeStatus{};
        if (!options_.api_key_env.empty()) {
            // Name of the variable only; the header value is always redacted.
            if (!status.diagnostics)
                status.diagnostics.emplace();
            status.diagnostics->set("upstream_auth",
                                    json::Object{{"header", "Authorization"},
                                                 {"api_key_env", options_.api_key_env},
                                                 {"value", net::redacted_header_value("Authorization", "")}});
        }
        if (adaptive_spec_ && native) {
            if (!status.diagnostics)
                status.diagnostics.emplace();
            status.diagnostics->set("adaptive_speculation", adaptive_spec_->status_json());
        }
        if (options_.rpc_worker.enabled && supervisor_) {
            // Validated, operator-pinned IPv4:PORT literals; no secrets.
            json::Array servers;
            for (const auto &server : options_.rpc_worker.servers)
                servers.emplace_back(server);
            if (!status.diagnostics)
                status.diagnostics.emplace();
            status.diagnostics->set("rpc_worker", json::Object{{"isolated_child", true},
                                                               {"servers", std::move(servers)}});
        }
        if (options_.stall_guard.generic_progress) {
            std::lock_guard<std::mutex> lock(stall_mutex_);
            json::Object stall{{"generic_progress", true},
                               {"policy", options_.stall_guard.policy},
                               {"stall_seconds", static_cast<std::int64_t>(options_.stall_guard.stall_seconds.count())},
                               {"events", static_cast<std::int64_t>(stall_events_)}};
            status.stall = std::move(stall);
            if (stall_events_ != 0)
                status.warnings.push_back(stall_warning_);
        }
        if (warmup_) {
            status.warmup = warmup_->status();
            const auto warnings = warmup_->warnings();
            status.warnings.insert(status.warnings.end(), warnings.begin(), warnings.end());
        }
        status.capability_statuses = capability_statuses();
        status.effective_execution = snapshot_effective_execution();
        return status;
    }

    Result<std::string> endpoint(const CancellationToken &cancel) {
        if (!validation_.ok())
            return validation_;
        if (cancel.cancelled())
            return Status(ErrorCode::cancelled, "llamaserver: request cancelled");
        if (!supervisor_)
            return options_.base_url;
        auto port = supervisor_->start(cancel);
        if (!port.ok())
            return port.status();
        return "http://127.0.0.1:" + std::to_string(port.value());
    }
    Result<net::HttpRequest> prepare(std::string_view method, std::string_view path, std::string body,
                                     const CancellationToken &cancel, std::uint16_t leased_port = 0) {
        auto base = leased_port != 0 ? Result<std::string>("http://127.0.0.1:" + std::to_string(leased_port))
                                     : endpoint(cancel);
        if (!base.ok())
            return base.status();
        auto url = net::parse_url(base.value());
        if (!url.ok())
            return url.status();
        net::HttpRequest request;
        request.method = method;
        request.host = url->host;
        request.port = url->port;
        request.target = (url->path == "/" ? "" : url->path) + std::string(path);
        request.body = std::move(body);
        request.connect_timeout = options_.connect_timeout;
        request.total_timeout = options_.request_timeout;
        request.use_tls = url->scheme == "https";
        if (request.use_tls) {
            request.tls.ca_bundle_path = options_.tls.ca_bundle_path;
            request.tls.pinned_sha256 = options_.tls.pinned_sha256;
            request.tls.pinned_cert_path = options_.tls.pinned_cert_path;
            request.tls.insecure_skip_verify = options_.tls.insecure_skip_verify;
            request.tls.server_name = options_.tls.server_name;
            request.tls.handshake_timeout = options_.tls.handshake_timeout;
        }
        if (!options_.api_key_env.empty() && !supervisor_) {
            // Read per request so a rotated token is picked up; never cached
            // in options_, never logged.
            auto key = llamaserver::read_api_key(options_.api_key_env);
            if (!key.ok())
                return key.status();
            request.headers.emplace_back("Authorization", "Bearer " + key.value());
        }
        return request;
    }
    Result<std::string> request(std::string_view method, std::string_view path, std::string body) {
        auto activity = acquire_request({});
        if (!activity.ok())
            return activity.status();
        auto prepared = prepare(method, path, std::move(body), {}, activity->port());
        if (!prepared.ok())
            return prepared.status();
        std::string response_body;
        const auto response = net::http_request_buffered(prepared.value(), response_body, {}, 4 * 1024 * 1024);
        if (!response.ok())
            return response.status();
        if (response->status != 200)
            return llamaserver::status_for_http(response->status);
        return response_body;
    }
    Result<std::string> request_embeddings(std::string body, const CancellationToken &cancel) {
        auto activity = acquire_request(cancel);
        if (!activity.ok())
            return activity.status();
        auto prepared = prepare("POST", "/v1/embeddings", std::move(body), cancel, activity->port());
        if (!prepared.ok())
            return prepared.status();
        std::string response_body;
        const auto response = net::http_request_buffered(prepared.value(), response_body, cancel, 64u * 1024u * 1024u);
        if (cancel.cancelled())
            return Status(ErrorCode::cancelled, "llamaserver: request cancelled");
        if (!response.ok())
            return response.status();
        if (response->status == 501)
            return Status(ErrorCode::unsupported, "llamaserver: upstream does not support embeddings");
        if (response->status != 200)
            return llamaserver::status_for_http(response->status);
        return response_body;
    }
    Result<std::string> request_rerank(std::string body, const CancellationToken &cancel) {
        auto activity = acquire_request(cancel);
        if (!activity.ok())
            return activity.status();
        auto prepared = prepare("POST", "/v1/rerank", std::move(body), cancel, activity->port());
        if (!prepared.ok())
            return prepared.status();
        std::string response_body;
        const auto response = net::http_request_buffered(prepared.value(), response_body, cancel, 64u * 1024u * 1024u);
        if (cancel.cancelled())
            return Status(ErrorCode::cancelled, "llamaserver: request cancelled");
        if (!response.ok())
            return response.status();
        if (response->status == 501 || response->status == 404)
            return Status(ErrorCode::unsupported, "llamaserver: upstream does not support reranking");
        if (response->status == 400)
            return Status(ErrorCode::invalid_argument, "llamaserver: upstream rejected rerank request");
        if (response->status != 200)
            return llamaserver::status_for_http(response->status);
        return response_body;
    }
    Result<GenerateStats> stream(std::string_view path, std::string body, const CancellationToken &cancel,
                                 const TokenCallback &callback, bool chat, bool separate_reasoning = false,
                                 bool tools_requested = false,
                                 const llamaserver::StreamProbabilities &probabilities = {}) {
        auto activity = acquire_request(cancel);
        if (!activity.ok())
            return activity.status();
        auto prepared = prepare("POST", path, std::move(body), cancel, activity->port());
        if (!prepared.ok())
            return prepared.status();
        auto request = std::move(prepared.value());
        // Frames that carried content or reasoning text (visible to the caller or
        // not). Empty keepalive deltas never count. Drives the first-content
        // timeout and the generic stall watchdog.
        std::uint64_t progress_events = 0;
        if (options_.mode == LlamaServerMode::attach) {
            request.unlimited_total = options_.unlimited_request_timeout;
            request.idle_timeout = options_.idle_timeout;
            request.first_progress_timeout = options_.first_content_timeout;
            if (options_.stall_guard.generic_progress) {
                request.progress_stall_timeout = options_.stall_guard.stall_seconds;
                if (options_.stall_guard.policy == "warn")
                    request.on_progress_stall = [this](std::chrono::milliseconds stalled) { record_stall(stalled); };
            }
            if (request.first_progress_timeout.count() > 0 || request.progress_stall_timeout.count() > 0)
                request.progress_counter = [&progress_events] { return progress_events; };
        }
        const bool native = !chat && effective_native_completion();
        return llamaserver::run_completion_stream(request, chat, native, separate_reasoning, cancel, callback,
                                                  progress_events, tools_requested,
                                                  llamaserver::kMaxToolCallDeltaBytes, probabilities);
    }

    // Generic-mode progress watchdog (warn policy), called from the request
    // thread by the HTTP client. Folds repeats into one bounded warning.
    void record_stall(std::chrono::milliseconds stalled) {
        std::lock_guard<std::mutex> lock(stall_mutex_);
        ++stall_events_;
        if (stall_warning_.code.empty()) {
            stall_warning_.code = "generic_stream_stalled";
            stall_warning_.source = "config";
            stall_warning_.message =
                "an upstream stream produced no content or reasoning text for longer than stall_guard.stall_seconds "
                "(keepalive-only periods do not count as progress)";
        }
        stall_warning_.count = stall_events_;
        stall_warning_.details = {{"last_stalled_ms", std::to_string(stalled.count())}};
    }

    // Served context and slot count: GET /props once per upstream instance
    // (endpoint, plus the launch argv in spawn mode, so a restart or an
    // auto_fit relaunch re-reads it). A missing or malformed /props caches
    // "unknown" (0) for that instance; options.context_length fills in n_ctx.
    llamaserver::ServerProps served_props(const CancellationToken &cancel) {
        if (sonder_serve_compat()) {
            llamaserver::ServerProps compat_props;
            compat_props.n_ctx = options_.context_length;
            return compat_props;
        }
        auto ep = endpoint(cancel);
        llamaserver::ServerProps props;
        if (ep.ok()) {
            std::string key = ep.value();
            if (supervisor_) {
                for (const auto &arg : supervisor_->launch_arguments()) {
                    key += '\n';
                    key += arg;
                }
            }
            bool cached = false;
            {
                std::lock_guard<std::mutex> lock(props_mutex_);
                if (props_fetched_ && props_key_ == key) {
                    props = props_;
                    cached = true;
                }
            }
            if (!cached) {
                bool definitive = false;
                props = fetch_props(cancel, definitive);
                // Transport failures, timeouts and transient statuses (e.g. 503
                // while loading) are retried on the next request, never cached.
                if (definitive && !cancel.cancelled()) {
                    std::lock_guard<std::mutex> lock(props_mutex_);
                    props_ = props;
                    props_key_ = std::move(key);
                    props_fetched_ = true;
                }
            }
        }
        if (props.n_ctx == 0)
            props.n_ctx = options_.context_length;
        return props;
    }
    // Request fields only llama.cpp understands; generic OpenAI mode gets none.
    llamaserver::RequestExtras extras(const llamaserver::ServerProps &props, std::string_view session_key,
                                      llamaserver::SlotAffinity::Lease &lease) {
        llamaserver::RequestExtras e;
        if (!effective_native_completion()) {
            e.generic_thinking = !sonder_serve_compat();
            return e;
        }
        e.cache_prompt = true;
        if (options_.slot_affinity) {
            lease = slots_.acquire(session_key, props.total_slots,
                                   warmup_ ? warmup_->warmed_slots() : std::vector<std::uint32_t>{});
            e.id_slot = lease.slot();
        }
        return e;
    }

  private:
    Result<llamaserver::Supervisor::RequestLease> acquire_request(const CancellationToken &cancel) {
        if (supervisor_)
            return supervisor_->acquire_request(cancel);
        return llamaserver::Supervisor::RequestLease{};
    }
    static bool is_sonder_serve_envelope(const json::Value &doc) noexcept {
        if (!doc.is_object())
            return false;
        const auto *sonder = doc.find("sonder");
        if (!sonder || !sonder->is_object())
            return false;
        const auto *api_v = sonder->find("api_version");
        return api_v != nullptr && api_v->is_integer() && api_v->as_int(0) >= 1;
    }
    void stop_attached_monitor() {
        std::unique_ptr<llamaserver::Supervisor> monitor;
        bool was_started = false;
        {
            std::lock_guard<std::mutex> lock(monitor_mutex_);
            monitor = std::move(attached_monitor_);
            was_started = attached_monitor_started_;
            attached_monitor_started_ = false;
        }
        if (monitor && was_started)
            monitor->stop();
    }
    // `definitive` is set only when the upstream gave a final answer (200 or
    // 404); anything else leaves it false so the caller does not cache it.
    llamaserver::ServerProps fetch_props(const CancellationToken &cancel, bool &definitive) {
        definitive = false;
        llamaserver::ServerProps props;
        auto activity = acquire_request(cancel);
        if (!activity.ok())
            return props;
        auto prepared = prepare("GET", "/props", {}, cancel, activity->port());
        if (!prepared.ok())
            return props;
        prepared->total_timeout = std::min(options_.request_timeout, std::chrono::milliseconds(30000));
        std::string body;
        const auto response = net::http_request_buffered(prepared.value(), body, cancel, 1024 * 1024);
        if (!response.ok())
            return props;
        if (response->status == 404) {
            definitive = true;
            if (options_.mode == LlamaServerMode::attach && options_.native_completion) {
                if (const auto err_json = json::parse(body); err_json.ok() && is_sonder_serve_envelope(err_json.value())) {
                    note_sonder_serve_upstream();
                } else {
                    ensure_attached_monitor_started();
                }
            }
        }
        if (response->status != 200)
            return props;
        definitive = true;
        ensure_attached_monitor_started();
        auto parsed = json::parse(body);
        if (!parsed.ok() || !llamaserver::parse_props(parsed.value(), props).ok())
            return {};
        return props;
    }
    Status slot_action(std::uint32_t slot, const std::string &filename, std::string_view action) {
        if (!validation_.ok())
            return validation_;
        if (!effective_native_completion())
            return {ErrorCode::unsupported, "llamaserver: slot API requires native mode"};
        if (filename.empty() || filename == "." || filename == ".." || filename.size() > 255 ||
            filename.find_first_of("/\\:") != std::string::npos || filename.back() == '.' ||
            filename.back() == ' ' || std::any_of(filename.begin(), filename.end(), [](unsigned char c) {
                return c < 32 || c == 127;
            })) {
            return {ErrorCode::invalid_argument, "llamaserver: slot filename must be a basename"};
        }
        const auto response =
            request("POST", "/slots/" + std::to_string(slot) + "?action=" + std::string(action),
                    json::Value(json::Object{{"filename", filename}}).dump());
        if (!response.ok())
            return response.status();
        auto result = json::parse(response.value());
        if (!result.ok() || !result->is_object())
            return llamaserver::protocol_error("malformed slot response");
        if (result->find("error"))
            return {ErrorCode::backend_error, "llamaserver: slot operation failed"};
        return {};
    }
    LlamaServerBackendOptions options_;
    Status validation_;
    std::unique_ptr<llamaserver::Supervisor> supervisor_;
    mutable std::mutex monitor_mutex_;
    mutable std::unique_ptr<llamaserver::Supervisor> attached_monitor_;
    mutable bool attached_monitor_started_ = false;
    std::atomic<bool> sonder_serve_compat_{false};
    mutable std::mutex props_mutex_;
    bool props_fetched_ = false;
    std::string props_key_;
    llamaserver::ServerProps props_;
    llamaserver::SlotAffinity slots_;
    std::shared_ptr<llamaserver::PrefixWarmup> warmup_;
    std::unique_ptr<llamaserver::AdaptiveSpeculationPolicy> adaptive_spec_;
    std::atomic<std::uint32_t> active_generations_{0};
    mutable std::mutex stall_mutex_;
    std::uint64_t stall_events_ = 0;
    BackendWarning stall_warning_;
    ParsedUpstreamSpecConfig parsed_spec_;
    std::atomic<bool> observed_speculation_active_{false};
    std::atomic<bool> observed_prefix_reuse_{false};
    mutable std::mutex exec_report_mutex_;
    std::optional<EffectiveExecutionReport> last_execution_report_;
};

void populate_llamaserver_effective_execution(LlamaServerBackendImpl &backend,
                                              const std::string &target_model,
                                              bool has_spec_decision,
                                              const llamaserver::SpeculationDecision &spec_decision,
                                              bool enable_stage_profiling,
                                              GenerateStats &stats) {
    const bool native = backend.effective_native_completion();
    const auto &parsed = backend.parsed_spec_config();
    EffectiveExecutionReport eff;
    eff.target_identity = target_model;
    eff.draft_identity = parsed.draft_identity;
    eff.configured_spec_method = parsed.configured_method;
    eff.configured_draft_limit = parsed.configured_draft_limit;

    if (!native) {
        eff.configured_spec_method = "none";
        eff.effective_spec_method = "none";
        eff.configured_draft_limit = 0u;
        eff.effective_draft_limit = 0u;
        eff.fallback_reason = std::string(kSpecReasonNotSupported);
        eff.speculation_observed_active = CapabilityState::no;
    } else if (has_spec_decision) {
        eff.effective_draft_limit = spec_decision.draft_n_max;
        if (spec_decision.is_baseline_probe && spec_decision.draft_n_max == 0u) {
            eff.effective_spec_method = "none";
            eff.fallback_reason = "baseline_calibration_probe";
        } else if (!spec_decision.is_probe && spec_decision.draft_n_max == 0u) {
            eff.effective_spec_method = "none";
            eff.fallback_reason = std::string(kSpecReasonDisabledByPolicy);
        } else {
            eff.effective_spec_method =
                parsed.configured_method.empty() ? std::string("adaptive") : parsed.configured_method;
        }
    } else if (parsed.has_spec_flag) {
        eff.effective_spec_method = parsed.configured_method;
        eff.effective_draft_limit = parsed.configured_draft_limit;
    }

    if (stats.token_counts_from_backend || stats.completion_tokens > 0u) {
        eff.committed_tokens = stats.completion_tokens;
    }
    eff.proposed_draft_tokens = stats.draft_tokens;
    eff.accepted_draft_tokens = stats.draft_accepted_tokens;
    if (native) {
        if (stats.draft_tokens.has_value()) {
            eff.speculation_observed_active =
                (*stats.draft_tokens > 0u) ? CapabilityState::yes : CapabilityState::no;
        } else {
            eff.speculation_observed_active = CapabilityState::unknown;
        }
    }

    // Physical device prefix reuse when reported by upstream (`cache_n` / `cached_tokens`);
    // host L2 restore is not separately reported by llama-server and remains explicitly unknown.
    eff.cache.device_prefix_reused_tokens = stats.cached_tokens;
    eff.cache.host_l2_restored_tokens = std::nullopt;
    eff.cache.host_l2_restore_ms = std::nullopt;

    EffectiveExecutionReport bounded = bound_effective_execution_report(std::move(eff));
    backend.record_execution_observation(bounded);
    stats.effective_execution = std::move(bounded);

    if (enable_stage_profiling) {
        StageTimings st;
        st.enabled = true;
        if (stats.backend_timings && stats.backend_timings->prompt_ms.has_value()) {
            st.prefill_ms = stats.backend_timings->prompt_ms;
        } else if (stats.prompt_eval_ns > 0u) {
            st.prefill_ms = static_cast<double>(stats.prompt_eval_ns) / 1e6;
        }
        // Remote upstream phases (cache_lookup, l2_restore, draft, verify,
        // rollback, sampling) are not separately observable and stay nullopt.
        stats.stage_timings = std::move(st);
    }
}

// Telemetry probability probe for one request. Against llama.cpp (native
// mode) and when the caller did not ask for logprobs, asks the upstream for
// post-sampling probabilities (n_probs + post_sampling_probs) and keeps them
// out of the caller's logprobs. A caller's own logprobs are reused as they
// are, with no request change. Skipped for chat with tools: llama-server
// refuses logprobs with tools + stream (server-common.cpp), so the probe is
// not smuggled past that check. Generic OpenAI upstreams get no probe.
llamaserver::StreamProbabilities telemetry_probabilities(std::int32_t telemetry_top_k, bool caller_logprobs,
                                                         bool has_tools, bool native,
                                                         llamaserver::RequestExtras &extras) {
    llamaserver::StreamProbabilities p;
    p.telemetry_top_k = std::clamp<std::int32_t>(telemetry_top_k, 0, kMaxTelemetryTopK);
    if (p.telemetry_top_k > 0 && !caller_logprobs && native && !has_tools) {
        extras.telemetry_n_probs = static_cast<std::uint32_t>(p.telemetry_top_k);
        p.expose_logprobs = false;
    }
    return p;
}

class LlamaServerModel final : public BackendModel {
  public:
    LlamaServerModel(std::shared_ptr<LlamaServerBackendImpl> backend, ModelDescriptor descriptor)
        : backend_(std::move(backend)), descriptor_(std::move(descriptor)) {}
    const ModelDescriptor &descriptor() const override { return descriptor_; }
    bool has_native_chat() const override { return true; }
    Result<GenerateStats> generate(const GenerateRequest &request, const CancellationToken &cancel,
                                   const TokenCallback &callback) override {
        if (auto status = validate(request.sampling); !status.ok())
            return status;
        const auto props = backend_->served_props(cancel);
        const std::uint64_t effective_n_ctx = props.n_ctx > 0 ? props.n_ctx : descriptor_.context_length;
        if (auto status = llamaserver::validate_sampling(request.sampling, effective_n_ctx); !status.ok())
            return status;
        ActiveGenerationGuard active_guard(backend_->active_generations());
        const bool native = backend_->effective_native_completion();
        auto *policy = native ? backend_->adaptive_speculation() : nullptr;
        llamaserver::SpeculationContextKey spec_key;
        bool has_spec_decision = false;
        llamaserver::SpeculationDecision spec_decision;
        if (policy != nullptr && !cancel.cancelled()) {
            const auto launch_args = backend_->effective_launch_args();
            spec_key.target_identity = build_target_identity(backend_->options(), launch_args, descriptor_, props);
            spec_key.draft_identity = build_draft_identity(backend_->options(), launch_args);
            spec_key.context_band =
                llamaserver::classify_context_band(llamaserver::estimate_generate_context_tokens(request));
            spec_key.concurrency_band = llamaserver::classify_concurrency_band(active_guard.active_count());
            spec_key.workload = llamaserver::classify_generate_workload(request, backend_->options().grammar);
            spec_decision = policy->recommend(spec_key);
            has_spec_decision = true;
        }
        ProbeGuard probe_guard(policy, spec_key, has_spec_decision && spec_decision.is_probe,
                               has_spec_decision ? spec_decision.probe_id : 0u);
        llamaserver::SlotAffinity::Lease lease;
        auto req_extras = backend_->extras(props, {}, lease);
        if (has_spec_decision)
            req_extras.spec_draft_n_max = spec_decision.draft_n_max;
        const auto probabilities =
            telemetry_probabilities(request.telemetry_top_k, request.sampling.logprobs, false, native, req_extras);
        auto body = llamaserver::build_completion_body(descriptor_.name, request, native, backend_->options().grammar,
                                                       req_extras);
        bool saw_first_token = false;
        std::chrono::steady_clock::time_point first_token_at{};
        TokenCallback timed_callback;
        if (has_spec_decision && callback) {
            timed_callback = [&](const TokenChunk &chunk) {
                if (!saw_first_token) {
                    saw_first_token = true;
                    first_token_at = std::chrono::steady_clock::now();
                }
                return callback(chunk);
            };
        }
        auto result = backend_->stream(native ? "/completion" : "/v1/completions", body.dump(), cancel,
                                       timed_callback ? timed_callback : callback, false, false, false,
                                       probabilities);
        const auto stream_end = std::chrono::steady_clock::now();
        if (result.ok()) {
            if (has_spec_decision) {
                const double decode_span_ms =
                    saw_first_token
                        ? std::chrono::duration<double, std::milli>(stream_end - first_token_at).count()
                        : 0.0;
                record_speculation_observation(policy, result.value(), spec_key, spec_decision, decode_span_ms,
                                               probe_guard);
            }
            populate_llamaserver_effective_execution(*backend_, descriptor_.name, has_spec_decision, spec_decision,
                                                     request.enable_stage_profiling, result.value());
        }
        return result;
    }
    Result<GenerateStats> chat(const ChatRequest &request, const CancellationToken &cancel,
                               const TokenCallback &callback) override {
        if (auto status = validate_chat_messages(request.messages); !status.ok())
            return status;
        if (auto status = validate(request.sampling); !status.ok())
            return status;
        const auto props = backend_->served_props(cancel);
        const std::uint64_t effective_n_ctx = props.n_ctx > 0 ? props.n_ctx : descriptor_.context_length;
        if (auto status = llamaserver::validate_sampling(request.sampling, effective_n_ctx); !status.ok())
            return status;
        ActiveGenerationGuard active_guard(backend_->active_generations());
        const bool native = backend_->effective_native_completion();
        auto *policy = native ? backend_->adaptive_speculation() : nullptr;
        llamaserver::SpeculationContextKey spec_key;
        bool has_spec_decision = false;
        llamaserver::SpeculationDecision spec_decision;
        if (policy != nullptr && !cancel.cancelled()) {
            const auto launch_args = backend_->effective_launch_args();
            spec_key.target_identity = build_target_identity(backend_->options(), launch_args, descriptor_, props);
            spec_key.draft_identity = build_draft_identity(backend_->options(), launch_args);
            spec_key.context_band =
                llamaserver::classify_context_band(llamaserver::estimate_chat_context_tokens(request));
            spec_key.concurrency_band = llamaserver::classify_concurrency_band(active_guard.active_count());
            spec_key.workload = llamaserver::classify_chat_workload(request, backend_->options().grammar);
            spec_decision = policy->recommend(spec_key);
            has_spec_decision = true;
        }
        ProbeGuard probe_guard(policy, spec_key, has_spec_decision && spec_decision.is_probe,
                               has_spec_decision ? spec_decision.probe_id : 0u);
        // The lease keeps the slot marked busy until the stream ends.
        llamaserver::SlotAffinity::Lease lease;
        auto req_extras = backend_->extras(props, request.session_key, lease);
        if (has_spec_decision)
            req_extras.spec_draft_n_max = spec_decision.draft_n_max;
        const bool tools_requested = llamaserver::chat_tools_requested(request);
        const auto probabilities =
            telemetry_probabilities(request.telemetry_top_k, request.sampling.logprobs, !request.tools.empty(),
                                    native, req_extras);
        auto body = llamaserver::build_chat_body(descriptor_.name, request, backend_->options().grammar, req_extras);
        bool saw_first_token = false;
        std::chrono::steady_clock::time_point first_token_at{};
        TokenCallback timed_callback;
        if (has_spec_decision && callback) {
            timed_callback = [&](const TokenChunk &chunk) {
                if (!saw_first_token) {
                    saw_first_token = true;
                    first_token_at = std::chrono::steady_clock::now();
                }
                return callback(chunk);
            };
        }
        auto result = backend_->stream("/v1/chat/completions", body.dump(), cancel,
                                       timed_callback ? timed_callback : callback, true,
                                       request.separate_reasoning, tools_requested, probabilities);
        const auto stream_end = std::chrono::steady_clock::now();
        if (result.ok()) {
            if (has_spec_decision) {
                const double decode_span_ms =
                    saw_first_token
                        ? std::chrono::duration<double, std::milli>(stream_end - first_token_at).count()
                        : 0.0;
                record_speculation_observation(policy, result.value(), spec_key, spec_decision, decode_span_ms,
                                               probe_guard);
            }
            populate_llamaserver_effective_execution(*backend_, descriptor_.name, has_spec_decision, spec_decision,
                                                     request.enable_stage_profiling, result.value());
        }
        return result;
    }
    Result<EmbedResult> embed(const EmbedRequest &request, const CancellationToken &cancel) override {
        if (cancel.cancelled())
            return Status(ErrorCode::cancelled, "llamaserver: request cancelled");
        if (request.inputs.empty())
            return Status(ErrorCode::invalid_argument, "llamaserver: embed inputs must be non-empty");
        if (request.pooling_type == EmbedPoolingType::rank)
            return Status(ErrorCode::invalid_argument,
                          "llamaserver backend does not support pooling_type 'rank' for dense embeddings");
        if (request.dimensions.has_value()) {
            if (*request.dimensions == 0)
                return Status(ErrorCode::invalid_argument, "llamaserver: embed dimensions must be positive");
            if (backend_->effective_native_completion())
                return Status(ErrorCode::invalid_argument,
                              "llamaserver backend does not support dimensions reduction");
        }
        json::Array input_arr;
        input_arr.reserve(request.inputs.size());
        for (const auto &text : request.inputs)
            input_arr.emplace_back(text);
        json::Object req_body{{"model", descriptor_.name}, {"input", std::move(input_arr)}};
        if (request.dimensions.has_value()) {
            req_body.set("dimensions", static_cast<std::uint64_t>(*request.dimensions));
        }
        if (!request.encoding_format.empty()) {
            req_body.set("encoding_format", request.encoding_format);
        }
        const auto t0 = std::chrono::steady_clock::now();
        auto response = backend_->request_embeddings(json::Value(std::move(req_body)).dump(), cancel);
        if (!response.ok())
            return response.status();
        auto parsed = json::parse(response.value());
        if (!parsed.ok() || !parsed->is_object())
            return llamaserver::protocol_error("malformed /v1/embeddings response");
        const auto *data = parsed->find("data");
        if (!data || !data->is_array())
            return llamaserver::protocol_error("missing data array in /v1/embeddings response");
        const auto &items = data->as_array();
        if (items.size() != request.inputs.size())
            return llamaserver::protocol_error("embedding count mismatch in /v1/embeddings response");
        EmbedResult result;
        result.model = descriptor_.name;
        result.pooling_type = request.pooling_type;
        result.encoding_format = request.encoding_format.empty() ? std::string("float") : request.encoding_format;
        result.embeddings.resize(items.size());
        std::vector<bool> populated(items.size(), false);
        for (std::size_t i = 0; i < items.size(); ++i) {
            const auto &item = items[i];
            if (!item.is_object())
                return llamaserver::protocol_error("malformed embedding entry");
            std::size_t slot = i;
            if (const auto *idx = item.find("index"); idx && idx->is_integer()) {
                const std::int64_t v = idx->as_int(-1);
                if (v < 0 || static_cast<std::size_t>(v) >= items.size())
                    return llamaserver::protocol_error("out-of-range embedding index");
                slot = static_cast<std::size_t>(v);
            }
            if (populated[slot])
                return llamaserver::protocol_error("duplicate embedding index");
            const auto *emb = item.find("embedding");
            if (!emb || !emb->is_array())
                return llamaserver::protocol_error("missing embedding vector");
            std::vector<float> vec;
            vec.reserve(emb->as_array().size());
            for (const auto &num : emb->as_array()) {
                if (!num.is_number() || !std::isfinite(num.as_double()))
                    return llamaserver::protocol_error("non-finite value in embedding vector");
                vec.push_back(static_cast<float>(num.as_double()));
            }
            if (request.dimensions.has_value() && vec.size() != *request.dimensions)
                return Status(ErrorCode::invalid_argument,
                              "upstream does not support dimensions=" + std::to_string(*request.dimensions) +
                                  " (returned " + std::to_string(vec.size()) + ")");
            result.embeddings[slot] = std::move(vec);
            populated[slot] = true;
        }
        if (!result.embeddings.empty()) {
            result.dimensions = result.embeddings.front().size();
        }
        if (const auto *usage = parsed->find("usage"); usage && usage->is_object()) {
            if (const auto *pt = usage->find("prompt_tokens"); pt && pt->is_integer() && pt->as_int(-1) >= 0) {
                result.prompt_tokens = pt->as_uint();
            }
        }
        result.eval_ns = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
        return result;
    }

    Result<RerankResult> rerank(const RerankRequest &request, const CancellationToken &cancel) override {
        if (cancel.cancelled())
            return Status(ErrorCode::cancelled, "llamaserver: request cancelled");
        if (Status st = validate_rerank_request(request); !st.ok())
            return st;
        return rerank_unchecked(request, cancel);
    }

    Result<ScoreResult> score(const ScoreRequest &request, const CancellationToken &cancel) override {
        if (cancel.cancelled())
            return Status(ErrorCode::cancelled, "llamaserver: request cancelled");
        if (Status st = validate_score_request(request); !st.ok())
            return st;
        const auto t0 = std::chrono::steady_clock::now();
        ScoreResult result;
        result.model = descriptor_.name;
        result.scores.resize(request.pairs.size());
        // Group pairs sharing the same text_1 into one upstream /v1/rerank call
        // and scatter scores back to their exact original input pair indices.
        std::vector<bool> done(request.pairs.size(), false);
        for (std::size_t i = 0; i < request.pairs.size(); ++i) {
            if (done[i])
                continue;
            if (cancel.cancelled())
                return Status(ErrorCode::cancelled, "llamaserver: request cancelled");
            RerankRequest sub;
            sub.request_id = request.request_id;
            sub.query = request.pairs[i].text_1;
            std::vector<std::size_t> orig_indices;
            for (std::size_t j = i; j < request.pairs.size(); ++j) {
                if (!done[j] && request.pairs[j].text_1 == sub.query) {
                    done[j] = true;
                    orig_indices.push_back(j);
                    sub.documents.push_back(request.pairs[j].text_2);
                }
            }
            auto ranked = rerank_unchecked(sub, cancel);
            if (!ranked.ok())
                return ranked.status();
            if (ranked.value().results.size() != orig_indices.size())
                return llamaserver::protocol_error("upstream /v1/rerank returned incomplete score group");
            result.prompt_tokens += ranked.value().prompt_tokens;
            for (const auto &item : ranked.value().results) {
                if (item.index >= orig_indices.size())
                    return llamaserver::protocol_error("out-of-range group index in /v1/rerank score");
                const std::size_t orig = orig_indices[item.index];
                result.scores[orig] = ScoreItem{orig, item.relevance_score};
            }
        }
        result.eval_ns = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
        return result;
    }

  private:
    Result<RerankResult> rerank_unchecked(const RerankRequest &request, const CancellationToken &cancel) {
        json::Array docs_arr;
        docs_arr.reserve(request.documents.size());
        for (const auto &doc : request.documents)
            docs_arr.emplace_back(doc);
        json::Object req_body{{"model", descriptor_.name},
                              {"query", request.query},
                              {"documents", std::move(docs_arr)}};
        if (request.top_n.has_value()) {
            req_body.set("top_n", static_cast<std::uint64_t>(std::min(*request.top_n, request.documents.size())));
        }
        const auto t0 = std::chrono::steady_clock::now();
        auto response = backend_->request_rerank(json::Value(std::move(req_body)).dump(), cancel);
        if (!response.ok())
            return response.status();
        auto parsed = json::parse(response.value());
        if (!parsed.ok() || !parsed->is_object())
            return llamaserver::protocol_error("malformed /v1/rerank response");
        const auto *results_v = parsed->find("results");
        if (!results_v || !results_v->is_array())
            return llamaserver::protocol_error("missing results array in /v1/rerank response");
        RerankResult result;
        result.model = descriptor_.name;
        const auto &items = results_v->as_array();
        std::vector<bool> seen(request.documents.size(), false);
        result.results.reserve(items.size());
        for (const auto &entry : items) {
            if (!entry.is_object())
                return llamaserver::protocol_error("malformed rerank result entry");
            const auto *idx_v = entry.find("index");
            if (!idx_v || !idx_v->is_integer())
                return llamaserver::protocol_error("missing integer index in /v1/rerank response");
            const std::int64_t idx_i = idx_v->as_int(-1);
            if (idx_i < 0 || static_cast<std::size_t>(idx_i) >= request.documents.size())
                return llamaserver::protocol_error("out-of-range index in /v1/rerank response");
            const std::size_t idx = static_cast<std::size_t>(idx_i);
            if (seen[idx])
                return llamaserver::protocol_error("duplicate index in /v1/rerank response");
            seen[idx] = true;
            const auto *score_v = entry.find("relevance_score");
            if (!score_v)
                score_v = entry.find("score");
            if (!score_v || !score_v->is_number() || !std::isfinite(score_v->as_double()))
                return llamaserver::protocol_error("missing finite relevance_score in /v1/rerank response");
            RerankItem item;
            item.index = idx;
            item.relevance_score = score_v->as_double();
            if (request.return_documents) {
                item.document = request.documents[idx];
            }
            result.results.push_back(std::move(item));
        }
        finalize_rerank_items(result.results, request.top_n);
        if (const auto *usage = parsed->find("usage"); usage && usage->is_object()) {
            if (const auto *pt = usage->find("prompt_tokens"); pt && pt->is_integer() && pt->as_int(-1) >= 0) {
                result.prompt_tokens = pt->as_uint();
            }
        }
        result.eval_ns = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
        return result;
    }

    std::shared_ptr<LlamaServerBackendImpl> backend_;
    ModelDescriptor descriptor_;
};

Result<std::shared_ptr<BackendModel>> LlamaServerBackendImpl::load_model(const ModelLoadOptions &options) {
    if (!validation_.ok())
        return validation_;
    if (options.model.empty())
        return Status(ErrorCode::invalid_argument, "llamaserver: model is required");
    // Verify readiness and the alias through discovery; never download or load
    // an unrelated model implicitly on a generic OpenAI upstream.
    auto models = list_models();
    if (!models.ok())
        return models.status();
    for (const auto &model : models.value()) {
        if (model.name == options.model) {
            // Readiness is proven: read the served context and slot count now,
            // so the first request does not pay for it.
            ModelDescriptor descriptor = model;
            if (const auto ctx = served_props({}).n_ctx; ctx > 0)
                descriptor.context_length = ctx;
            return std::shared_ptr<BackendModel>(
                std::make_shared<LlamaServerModel>(shared_from_this(), std::move(descriptor)));
        }
    }
    return Status(ErrorCode::not_found, "llamaserver: model is not advertised by upstream");
}

}  // namespace

std::shared_ptr<LlamaServerBackend> make_llamaserver_backend(LlamaServerBackendOptions options) {
    return std::make_shared<LlamaServerBackendImpl>(std::move(options));
}

}  // namespace sonder::inference
