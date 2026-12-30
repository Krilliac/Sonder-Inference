// Adapter: sonder::inference::Backend over the llama.cpp runtime wrapper.
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <unistd.h>
#endif

#include "common/diag_log.hpp"
#include "common/sha256.hpp"
#include "device_health.hpp"
#include "wave15k_diag_helpers.hpp"
#include "fim_prompt.hpp"
#include "graph_telemetry.hpp"
#include "si_hint_wire.hpp"
#include "kv_sequence_events.hpp"
#include "kv_telemetry.hpp"
#include "sonder/backends/llamacpp/llamacpp_backend.h"
#include "sonder/inference/backends/llamacpp.hpp"
#include "sonder/inference/coopmat_canary.hpp"
#include "sonder/inference/json.hpp"
#if defined(SONDER_HAS_SERVER)
#include "sonder/inference/moe_routing_telemetry.hpp"
#endif
#include "json_schema_normalize.hpp"
#include "kv_policy.hpp"
#include "llguidance_sampler.hpp"
#include "cancellable_lock.hpp"
#include "llamacpp_internal.hpp"
#include "lora_registry.hpp"
#include "reasoning_budget_controller.hpp"
#include "reasoning_budget_resume.hpp"
#include "tool_grammar_preflight.hpp"
#include "request_guards.hpp"
#include "spec_controller.hpp"

#include "devices/gpu_memory.hpp"

namespace sonder::inference {

namespace llamacpp_detail {

namespace {

constexpr std::size_t kWave15rWireMaxBytes = 4096u;

bool IsPrintableAsciiBounded(std::string_view s, std::size_t max_len) noexcept {
    if (s.size() > max_len) return false;
    for (const char ch : s) {
        const auto c = static_cast<unsigned char>(ch);
        if (c < 0x20u || c > 0x7Eu) return false;
    }
    return true;
}

struct KvPrefixInspectWireRequest {
    std::string principal_sha256;
    std::string scope_sha256;
    std::string model_id;
    std::string tokenizer;
    std::string chat_template;
};

Result<KvPrefixInspectWireRequest> ParseKvPrefixInspectRequestJson(std::string_view raw) {
    if (raw.empty() || raw.size() > kWave15rWireMaxBytes) {
        return Status(ErrorCode::invalid_argument, "invalid kv_prefix_inspect request size");
    }
    const auto parsed = json::parse(raw, json::ParseLimits{/*max_depth=*/4, /*max_values=*/32,
                                                           /*reject_duplicate_keys=*/true});
    if (!parsed.ok()) {
        return Status(ErrorCode::invalid_argument, "malformed kv_prefix_inspect JSON: " + parsed.status().message());
    }
    if (!parsed.value().is_object()) {
        return Status(ErrorCode::invalid_argument, "kv_prefix_inspect payload must be a JSON object");
    }
    const json::Object& obj = parsed.value().as_object();
    bool has_schema = false;
    bool has_principal = false;
    bool has_scope = false;
    KvPrefixInspectWireRequest req{};
    for (const auto& [k, v] : obj) {
        if (k == "schema") {
            if (!v.is_string() || v.as_string() != "sonder.runtime.kv_prefix_inspect/1") {
                return Status(ErrorCode::invalid_argument, "invalid schema for kv_prefix_inspect");
            }
            has_schema = true;
        } else if (k == "principal_sha256") {
            if (!v.is_string() || !sonder::backends::llamacpp::kv_hint::wire_detail::IsHex(v.as_string())) {
                return Status(ErrorCode::invalid_argument, "principal_sha256 must be 64 lowercase hex");
            }
            req.principal_sha256 = v.as_string();
            has_principal = true;
        } else if (k == "scope_sha256") {
            if (!v.is_string() || !sonder::backends::llamacpp::kv_hint::wire_detail::IsHex(v.as_string())) {
                return Status(ErrorCode::invalid_argument, "scope_sha256 must be 64 lowercase hex");
            }
            req.scope_sha256 = v.as_string();
            has_scope = true;
        } else if (k == "model_id") {
            if (!v.is_string() || !IsPrintableAsciiBounded(v.as_string(), 128u)) {
                return Status(ErrorCode::invalid_argument, "model_id must be printable ASCII <= 128 chars");
            }
            req.model_id = v.as_string();
        } else if (k == "tokenizer") {
            if (!v.is_string() || !IsPrintableAsciiBounded(v.as_string(), 128u)) {
                return Status(ErrorCode::invalid_argument, "tokenizer must be printable ASCII <= 128 chars");
            }
            req.tokenizer = v.as_string();
        } else if (k == "chat_template") {
            if (!v.is_string() || !IsPrintableAsciiBounded(v.as_string(), 128u)) {
                return Status(ErrorCode::invalid_argument, "chat_template must be printable ASCII <= 128 chars");
            }
            req.chat_template = v.as_string();
        } else {
            return Status(ErrorCode::invalid_argument, "unknown key in kv_prefix_inspect payload: " + k);
        }
    }
    if (!has_schema || !has_principal || !has_scope) {
        return Status(ErrorCode::invalid_argument,
                      "kv_prefix_inspect requires schema, principal_sha256, and scope_sha256");
    }
    return req;
}

struct W2RepackPlanWireRequest {
    std::string format;
    std::uint64_t blocks = 0;
    bool training_active = false;
    bool igpu_available = false;
    bool has_ccd1_us_per_group = false;
    double ccd1_us_per_group = 0.0;
};

Result<W2RepackPlanWireRequest> ParseW2RepackPlanRequestJson(std::string_view raw) {
    if (raw.empty() || raw.size() > kWave15rWireMaxBytes) {
        return Status(ErrorCode::invalid_argument, "invalid w2_repack_plan request size");
    }
    const auto parsed = json::parse(raw, json::ParseLimits{/*max_depth=*/4, /*max_values=*/32,
                                                           /*reject_duplicate_keys=*/true});
    if (!parsed.ok()) {
        return Status(ErrorCode::invalid_argument, "malformed w2_repack_plan JSON: " + parsed.status().message());
    }
    if (!parsed.value().is_object()) {
        return Status(ErrorCode::invalid_argument, "w2_repack_plan payload must be a JSON object");
    }
    const json::Object& obj = parsed.value().as_object();
    bool has_schema = false;
    bool has_format = false;
    bool has_blocks = false;
    bool has_training = false;
    W2RepackPlanWireRequest req{};
    for (const auto& [k, v] : obj) {
        if (k == "schema") {
            if (!v.is_string() || v.as_string() != "sonder.runtime.w2_repack_plan_request/1") {
                return Status(ErrorCode::invalid_argument, "invalid schema for w2_repack_plan");
            }
            has_schema = true;
        } else if (k == "format") {
            if (!v.is_string() || (v.as_string() != "pq2_0" && v.as_string() != "q4_0")) {
                return Status(ErrorCode::invalid_argument, "format must be pq2_0 or q4_0");
            }
            req.format = v.as_string();
            has_format = true;
        } else if (k == "blocks") {
            if (!v.is_integer()) {
                return Status(ErrorCode::invalid_argument, "blocks must be an integer");
            }
            const auto opt = v.try_as_int();
            if (!opt.has_value() || *opt < 0 || *opt > 16777216) {
                return Status(ErrorCode::invalid_argument, "blocks must be in [0, 16777216]");
            }
            req.blocks = static_cast<std::uint64_t>(*opt);
            has_blocks = true;
        } else if (k == "training_active") {
            if (!v.is_bool()) {
                return Status(ErrorCode::invalid_argument, "training_active must be a boolean");
            }
            req.training_active = v.as_bool();
            has_training = true;
        } else if (k == "igpu_available") {
            if (!v.is_bool()) {
                return Status(ErrorCode::invalid_argument, "igpu_available must be a boolean");
            }
            req.igpu_available = v.as_bool();
        } else if (k == "ccd1_us_per_group") {
            if (!v.is_number()) {
                return Status(ErrorCode::invalid_argument, "ccd1_us_per_group must be a number");
            }
            double d = 0.0;
            if (v.is_integer()) {
                const auto opt = v.try_as_int();
                if (!opt.has_value()) {
                    return Status(ErrorCode::invalid_argument, "ccd1_us_per_group out of range");
                }
                d = static_cast<double>(*opt);
            } else {
                d = v.as_double();
            }
            if (!std::isfinite(d) || !(d > 0.0) || d > 1000.0) {
                return Status(ErrorCode::invalid_argument, "ccd1_us_per_group must be finite in (0.0, 1000.0]");
            }
            req.ccd1_us_per_group = d;
            req.has_ccd1_us_per_group = true;
        } else {
            return Status(ErrorCode::invalid_argument, "unknown key in w2_repack_plan payload: " + k);
        }
    }
    if (!has_schema || !has_format || !has_blocks || !has_training) {
        return Status(ErrorCode::invalid_argument,
                      "w2_repack_plan requires schema, format, blocks, and training_active");
    }
    if (!req.has_ccd1_us_per_group) {
        req.ccd1_us_per_group = (req.format == "pq2_0") ? 0.15071 : 0.40463;
    }
    return req;
}

std::uint64_t SaturatingAddU64(std::uint64_t a, std::uint64_t b) noexcept {
    return a > std::numeric_limits<std::uint64_t>::max() - b
               ? std::numeric_limits<std::uint64_t>::max()
               : a + b;
}

std::uint64_t SafeMsToNs(double ms) noexcept {
    if (!std::isfinite(ms) || ms <= 0.0) return 0;
    constexpr double kMaxMs = static_cast<double>(std::numeric_limits<std::uint64_t>::max()) / 1e6;
    if (ms >= kMaxMs) return std::numeric_limits<std::uint64_t>::max();
    return static_cast<std::uint64_t>(ms * 1e6);
}

bool DeviceMatchesConfigured(const sonder::backends::llamacpp::DeviceInfo& d,
                             const std::vector<std::string>& configured_devices) {
    if (configured_devices.empty()) return true;
    const std::string name_lower = LowerAscii(d.name);
    for (const auto& cfg : configured_devices) {
        if (LowerAscii(cfg) == name_lower) return true;
    }
    return false;
}

}  // namespace

// Resolves LoadOptions::n_gpu_layers from backend options and a load request's
// device_id. Explicit "cpu:*" always uses 0; "gpu:*" requires a GPU backend
// and uses options.gpu_layers; empty device_id honors options.gpu_layers when
// explicit ggml devices are configured, otherwise defaults to 0 (CPU).
Result<std::int32_t> ResolveGpuLayers(const LlamaCppBackendOptions& options, std::string_view device_id,
                                      bool has_gpu_backend);

Result<std::int32_t> ResolveGpuLayers(const LlamaCppBackendOptions& options, std::string_view device_id,
                                      bool has_gpu_backend) {
    if (device_id.rfind("cpu", 0) == 0) {
        return std::int32_t{0};
    }
    if (device_id.empty()) {
        return options.devices.empty() ? std::int32_t{0} : options.gpu_layers;
    }
    if (device_id.rfind("gpu", 0) == 0) {
        if (!has_gpu_backend && options.devices.empty()) {
            return Status(ErrorCode::unsupported, "this llama.cpp build has no GPU backend");
        }
        return options.gpu_layers;
    }
    return Status(ErrorCode::unsupported, "unsupported device id for llamacpp: " + std::string(device_id));
}

ProcessGpuMemoryReading SummarizeGgmlDeviceMemory(
    const std::vector<sonder::backends::llamacpp::DeviceInfo>& devices,
    const std::vector<std::string>& configured_devices) {
    namespace lc = sonder::backends::llamacpp;
    std::uint64_t dedicated_used = 0;
    std::uint64_t shared_used = 0;
    bool any_valid = false;
    for (const auto& d : devices) {
        if (d.kind != lc::DeviceKind::kGpu && d.kind != lc::DeviceKind::kIntegratedGpu) continue;
        if (!DeviceMatchesConfigured(d, configured_devices)) continue;
        if (d.memory_total_bytes == 0 || d.memory_free_bytes > d.memory_total_bytes) continue;
        const std::uint64_t used = d.memory_total_bytes - d.memory_free_bytes;
        if (d.kind == lc::DeviceKind::kGpu) {
            dedicated_used = SaturatingAddU64(dedicated_used, used);
        } else {
            shared_used = SaturatingAddU64(shared_used, used);
        }
        any_valid = true;
    }

    ProcessGpuMemoryReading out;
    if (any_valid) {
        out.probe = "ggml";
        out.status = "ok";
        out.dedicated_bytes = dedicated_used;
        out.shared_bytes = shared_used;
    } else {
        out.probe = "none";
        out.status = "unsupported";
        out.error = "per-process GPU memory counters are not available on this platform";
    }
    return out;
}

bool HasIntegratedUmaTarget(const std::vector<sonder::backends::llamacpp::DeviceInfo>& devices,
                            const std::vector<std::string>& configured_devices) {
    namespace lc = sonder::backends::llamacpp;
    for (const auto& d : devices) {
        if (d.kind == lc::DeviceKind::kIntegratedGpu && DeviceMatchesConfigured(d, configured_devices)) {
            return true;
        }
    }
    return false;
}

void PopulateGenerateStats(const sonder::backends::llamacpp::GenerateResult& result,
                           std::size_t restore_tokens, std::uint64_t load_ns,
                           GenerateStats& stats) noexcept {
    stats.load_ns = load_ns;
    stats.token_counts_from_backend = true;

    const std::uint64_t evaluated =
        result.prompt_tokens > 0 ? static_cast<std::uint64_t>(result.prompt_tokens) : 0u;
    const std::uint64_t reported_cached =
        result.cached_tokens > 0 ? static_cast<std::uint64_t>(result.cached_tokens) : 0u;
    const std::uint64_t cached =
        result.state_restored ? (restore_tokens > 0 ? static_cast<std::uint64_t>(restore_tokens) : reported_cached)
                              : reported_cached;
    const std::uint64_t total_prompt = SaturatingAddU64(evaluated, cached);
    const std::uint64_t generated =
        result.generated_tokens > 0 ? static_cast<std::uint64_t>(result.generated_tokens) : 0u;
    const std::uint64_t draft =
        result.draft_tokens > 0 ? static_cast<std::uint64_t>(result.draft_tokens) : 0u;
    const std::uint64_t draft_accepted = std::min(
        draft, result.draft_accepted_tokens > 0 ? static_cast<std::uint64_t>(result.draft_accepted_tokens) : 0u);

    // Total prompt tokens (evaluated + cached) in stats.prompt_tokens, cached
    // reuse in stats.cached_tokens, and strictly uncached evaluated prompt
    // tokens in backend_timings.prompt_n.
    stats.prompt_tokens = total_prompt;
    stats.cached_tokens = cached;
    if (draft > 0) {
        stats.draft_tokens = draft;
        stats.draft_accepted_tokens = draft_accepted;
    } else {
        stats.draft_tokens.reset();
        stats.draft_accepted_tokens.reset();
    }
    stats.completion_tokens = generated;

    const double prefill_ms = (std::isfinite(result.prefill_ms) && result.prefill_ms > 0.0) ? result.prefill_ms : 0.0;
    const double decode_ms = (std::isfinite(result.decode_ms) && result.decode_ms > 0.0) ? result.decode_ms : 0.0;
    stats.prompt_eval_ns = SafeMsToNs(prefill_ms);
    stats.eval_ns = SafeMsToNs(decode_ms);
    if (decode_ms > 0.0 && generated > 0) {
        const double tps = static_cast<double>(generated) * 1000.0 / decode_ms;
        if (std::isfinite(tps) && tps > 0.0) {
            stats.predicted_tokens_per_second = tps;
        } else {
            stats.predicted_tokens_per_second.reset();
        }
    } else {
        stats.predicted_tokens_per_second.reset();
    }

    BackendTimings timings;
    timings.prompt_n = evaluated;
    timings.cache_n = cached;
    timings.spill_bytes = result.suspended_state_blob.size();
    timings.spill_ns = result.spill_ns;
    timings.restore_bytes = result.restored_bytes;
    timings.restore_ns = result.restore_ns;
    timings.prompt_ms = prefill_ms;
    timings.predicted_n = generated;
    timings.predicted_ms = decode_ms;
    if (draft > 0) {
        timings.draft_n = draft;
        timings.draft_n_accepted = draft_accepted;
    }
    stats.backend_timings = timings;

    EffectiveExecutionReport eff;
    eff.configured_spec_method = result.configured_spec_method;
    eff.effective_spec_method = result.effective_spec_method;
    if (result.configured_draft_limit > 0 || !result.configured_spec_method.empty()) {
        eff.configured_draft_limit =
            static_cast<std::uint32_t>(std::max<std::int32_t>(0, result.configured_draft_limit));
    }
    if (result.effective_draft_limit > 0 || !result.effective_spec_method.empty()) {
        eff.effective_draft_limit =
            static_cast<std::uint32_t>(std::max<std::int32_t>(0, result.effective_draft_limit));
    }
    eff.fallback_reason = result.spec_fallback_reason;
    eff.draft_identity = result.draft_identity;
    eff.backend_version = "llama.cpp " + std::string(sonder::backends::llamacpp::LlamaCppBackend::UpstreamVersion());
    eff.committed_tokens = generated;
    if (draft > 0 || !result.effective_spec_method.empty()) {
        eff.proposed_draft_tokens = draft;
        eff.accepted_draft_tokens = draft_accepted;
    }
    if (draft > 0) {
        eff.speculation_observed_active = CapabilityState::yes;
    } else if (!result.effective_spec_method.empty()) {
        eff.speculation_observed_active = CapabilityState::no;
    } else {
        eff.speculation_observed_active = CapabilityState::unknown;
    }
    eff.transitioned_during_request = result.spec_transitioned_during_request;

    // Physical 3-tier cache breakdown (logical_cache_hit_tokens stays unset
    // here because Session owns engine KvCacheManager accounting).
    if (result.host_l2_restored_tokens > 0) {
        eff.cache.host_l2_restored_tokens = static_cast<std::uint64_t>(result.host_l2_restored_tokens);
        if (std::isfinite(result.host_l2_restore_ms) && result.host_l2_restore_ms >= 0.0) {
            eff.cache.host_l2_restore_ms = result.host_l2_restore_ms;
        }
        eff.cache.device_prefix_reused_tokens =
            static_cast<std::uint64_t>(std::max<std::int32_t>(0, result.device_prefix_reused_tokens));
        if (result.device_cross_slot_reused_tokens > 0) {
            eff.cache.device_cross_slot_reused_tokens =
                static_cast<std::uint64_t>(result.device_cross_slot_reused_tokens);
        }
    } else if (result.device_prefix_reused_tokens > 0) {
        eff.cache.device_prefix_reused_tokens = static_cast<std::uint64_t>(result.device_prefix_reused_tokens);
        if (result.device_cross_slot_reused_tokens > 0) {
            eff.cache.device_cross_slot_reused_tokens =
                static_cast<std::uint64_t>(result.device_cross_slot_reused_tokens);
        }
        eff.cache.host_l2_restored_tokens = 0u;
    } else if (result.state_restored) {
        eff.cache.device_prefix_reused_tokens = 0u;
        eff.cache.host_l2_restored_tokens = cached;
    } else {
        eff.cache.device_prefix_reused_tokens = reported_cached;
        eff.cache.host_l2_restored_tokens = 0u;
    }
    stats.effective_execution = bound_effective_execution_report(std::move(eff));

    if (result.stage_timings.enabled) {
        StageTimings st;
        st.enabled = true;
        st.cache_lookup_ms = result.stage_timings.cache_lookup_ms;
        st.l2_restore_ms = result.stage_timings.l2_restore_ms;
        st.prefill_ms = result.stage_timings.prefill_ms;
        st.draft_ms = result.stage_timings.draft_ms;
        st.verify_ms = result.stage_timings.verify_ms;
        st.rollback_ms = result.stage_timings.rollback_ms;
        st.sampling_ms = result.stage_timings.sampling_ms;
        st.stages_may_overlap = result.stage_timings.stages_may_overlap;
        stats.stage_timings = std::move(st);
    } else {
        stats.stage_timings.reset();
    }
}

namespace lc = sonder::backends::llamacpp;

ErrorCode MapLlamaCppErrorCode(lc::ErrorCode code) {
    switch (code) {
        case lc::ErrorCode::kOk: return ErrorCode::ok;
        case lc::ErrorCode::kInvalidArgument: return ErrorCode::invalid_argument;
        case lc::ErrorCode::kFileNotFound: return ErrorCode::not_found;
        case lc::ErrorCode::kLoadFailed: return ErrorCode::backend_error;
        case lc::ErrorCode::kNotLoaded: return ErrorCode::invalid_state;
        case lc::ErrorCode::kTokenizeFailed: return ErrorCode::backend_error;
        case lc::ErrorCode::kContextOverflow: return ErrorCode::invalid_argument;
        case lc::ErrorCode::kDecodeFailed: return ErrorCode::backend_error;
        case lc::ErrorCode::kUnsupported: return ErrorCode::unsupported;
        case lc::ErrorCode::kOverloaded: return ErrorCode::unavailable;
    }
    return ErrorCode::internal;
}

}  // namespace llamacpp_detail

namespace {

namespace lc = sonder::backends::llamacpp;
namespace fs = std::filesystem;
using llamacpp_detail::ApplyNoThinkScaffolding;
using llamacpp_detail::PathFromUtf8;
using llamacpp_detail::PathToUtf8;
using llamacpp_detail::StopSequenceFilter;

// Drains every resident model's physical KV event queue into the (type, attributes)
// pairs the engine sampler emits. Each event carries per-model `model_id` (and
// `model` when known); the engine adds `backend`; `observed_ms` rides in attrs.
std::vector<std::pair<std::string, json::Object>> DrainKvEvents(lc::KvTelemetryRegistry& registry) {
    std::vector<std::pair<std::string, json::Object>> out;
    for (auto& ev : registry.DrainAll()) {
        json::Object attrs;
        for (auto& a : ev.attrs) {
            std::visit([&](auto&& v) { attrs.set(std::move(a.key), json::Value(std::forward<decltype(v)>(v))); },
                       std::move(a.value));
        }
        out.emplace_back(std::move(ev.type), std::move(attrs));
    }
    // kv.sequence.usage snapshots no direct emission delivered (no bus, or between
    // two direct emissions): the engine sampler adds `backend` and the level.
    for (auto& d : registry.DrainAllSequences()) {
        out.emplace_back("kv.sequence.usage",
                         lc::BuildKvSequenceUsageAttributes(d.snapshot, d.model_id, d.model, std::string_view{}));
    }
    return out;
}
using llamacpp_detail::ThinkingSplitResult;
using llamacpp_detail::ThinkingStreamSplitter;
using llamacpp_detail::ToLlamaSampling;

ErrorCode MapError(lc::ErrorCode code) { return llamacpp_detail::MapLlamaCppErrorCode(code); }

Status ToStatus(const lc::Status& s) { return s.ok() ? Status::success() : Status(MapError(s.code), s.message); }

void ForwardLogToDiagnosticQueue(const char* text) {
    if (text != nullptr) (void)diag::log(std::string(text));
}

std::uint64_t MsToNs(double ms) noexcept {
    if (!std::isfinite(ms) || ms <= 0.0) return 0;
    constexpr double kMaxMs = static_cast<double>(std::numeric_limits<std::uint64_t>::max()) / 1e6;
    if (ms >= kMaxMs) return std::numeric_limits<std::uint64_t>::max();
    return static_cast<std::uint64_t>(ms * 1e6);
}

std::uint64_t SaturatingAddBytes(std::uint64_t a, std::uint64_t b) noexcept {
    return a > std::numeric_limits<std::uint64_t>::max() - b
               ? std::numeric_limits<std::uint64_t>::max()
               : a + b;
}

std::uint32_t CurrentProcessId() noexcept {
#  if defined(_WIN32)
    return static_cast<std::uint32_t>(GetCurrentProcessId());
#  else
    const auto pid = ::getpid();
    return pid > 0 ? static_cast<std::uint32_t>(pid) : 0u;
#  endif
}

std::string FormatMiBText(std::uint64_t bytes) {
    constexpr std::uint64_t kMiB = 1024ull * 1024ull;
    return std::to_string(SaturatingAddBytes(bytes, kMiB / 2) / kMiB) + " MiB";
}

llamacpp_detail::ProcessGpuMemoryProbe MakeDefaultGpuMemoryProbe(std::vector<std::string> configured_devices) {
    auto os_source = llamaserver::make_gpu_counter_source();
    return [configured_devices = std::move(configured_devices),
            os_source = std::move(os_source)]() -> llamacpp_detail::ProcessGpuMemoryReading {
        if (os_source && os_source->supported()) {
            const std::uint32_t pid = CurrentProcessId();
            const auto counters = os_source->read(pid);
            if (counters.ok()) {
                const auto sample = llamaserver::summarize_gpu_counters(pid, counters.value());
                llamacpp_detail::ProcessGpuMemoryReading reading;
                reading.probe = os_source->name();
                reading.status = "ok";
                reading.dedicated_bytes = sample.dedicated_bytes;
                reading.shared_bytes = sample.shared_bytes;
                return reading;
            }
            if (counters.status().code() != ErrorCode::unsupported) {
                llamacpp_detail::ProcessGpuMemoryReading reading;
                reading.probe = os_source->name();
                reading.status = "error";
                reading.error = counters.status().message();
                return reading;
            }
        }
        const auto enumerated = lc::LlamaCppBackend::EnumerateDevices();
        lc::DeviceSelection used;
        if (lc::SelectDevices(enumerated, configured_devices, &used).ok()) {
            if (used.names.empty()) {
                llamacpp_detail::ProcessGpuMemoryReading none;
                none.probe = "none";
                none.status = "unsupported";
                none.error = "no GPU device selected";
                return none;
            }
            return llamacpp_detail::SummarizeGgmlDeviceMemory(enumerated, used.names);
        }
        return llamacpp_detail::SummarizeGgmlDeviceMemory(enumerated, configured_devices);
    };
}

namespace {

void ApplyCplmTree2BudgetFields(json::Object& cplm_obj,
                                bool active,
                                const std::string& schema,
                                const std::string& sha256) {
    if (active) {
        cplm_obj.set("tree2_budget_active", true);
        cplm_obj.set("tree2_budget_schema",
                     schema.empty() ? std::string("cplm_tree2_budget_controller_v1") : schema);
    } else if (!schema.empty()) {
        cplm_obj.set("tree2_budget_schema", schema);
    }
    if (!sha256.empty()) {
        cplm_obj.set("tree2_budget_sha256", sha256);
    }
}

void ApplyCplmTree2LazyFields(json::Object& cplm_obj,
                              bool active,
                              const std::string& schema,
                              const std::string& sha256) {
    if (active) {
        cplm_obj.set("tree2_lazy_active", true);
        cplm_obj.set("tree2_lazy_schema",
                     schema.empty() ? std::string("cplm_tree2_lazy_pregate_v1") : schema);
    } else if (!schema.empty()) {
        cplm_obj.set("tree2_lazy_schema", schema);
    }
    if (!sha256.empty()) {
        cplm_obj.set("tree2_lazy_sha256", sha256);
    }
}

json::Object BuildW2RepackObject(const lc::W2RepackDiagnostics& wr) {
    return json::Object{
        {"calls", wr.calls},
        {"pq2_groups", wr.pq2_groups},
        {"q4_groups", wr.q4_groups},
        {"groups", wr.pq2_groups + wr.q4_groups},
        {"ccd1_pinned", wr.ccd1_pinned},
        {"last_elapsed_us", wr.last_elapsed_us}};
}

json::Object BuildLazyTree2CountersObject(const lc::Tree2LazyDiagnostics& tl) {
    return json::Object{
        {"calls", tl.calls},
        {"ordinary_b1", tl.ordinary_b1},
        {"root_b2", tl.root_b2},
        {"preview_evals", tl.preview_evals},
        {"greedy_fixed_b3_plus", tl.greedy_fixed_b3_plus},
        {"fallback_uncalibrated", tl.fallback_uncalibrated}};
}

[[nodiscard]] std::uint64_t ComputeObservedRamWorkspaceBytes(
    std::uint64_t q4_bytes,
    std::uint64_t pq2_bytes) noexcept {
    return (q4_bytes > std::numeric_limits<std::uint64_t>::max() - pq2_bytes)
               ? std::numeric_limits<std::uint64_t>::max()
               : (q4_bytes + pq2_bytes);
}

json::Object BuildSpeculativeDistributionObject(
    const sonder::inference::SpeculativeDistributionDiagnostics& sd) {
    return json::Object{
        {"verifier_mode", std::string(sonder::inference::to_string(sd.verifier_mode))},
        {"sample_count", sd.sample_count},
        {"window_capacity", sd.window_capacity},
        {"mean_expected_acceptance", sd.mean_expected_acceptance},
        {"mean_tv_distance", sd.mean_tv_distance},
        {"observed_accept_rate", sd.observed_accept_rate},
        {"finite", sd.finite}};
}

json::Object BuildPrefixCheckpointEventObject(
    std::int32_t tokens,
    double elapsed_ms,
    const std::string& detail,
    const std::vector<std::pair<std::string, std::uint64_t>>& fields) {
    constexpr std::uint64_t kMaxJsSafeInt = 9007199254740991ULL;  // (1ULL << 53) - 1
    json::Object cp_fields;
    for (const auto& [k, v] : fields) {
        if (v <= kMaxJsSafeInt) {
            cp_fields.set(k, v);
        } else {
            cp_fields.set(k, std::to_string(v));
        }
    }
    return json::Object{
        {"tokens", static_cast<std::int64_t>(tokens)},
        {"elapsed_ms", elapsed_ms},
        {"detail", detail},
        {"fields", std::move(cp_fields)}};
}

}  // namespace

struct ActiveModelEntry {
    std::uint64_t id = 0;
    std::uint32_t n_ctx = 0;
    bool gpu_offload = false;
    bool uma_target = false;
    std::string target_identity;
    lc::SpeculativeLoadInfo spec_info;
    bool fim = false;  // the model's vocabulary has FIM prefix/suffix/middle tokens
    bool moe_active = false;
    std::string cplm_lex_receipt_sha256;  // optional bounded receipt SHA-256 (empty on legacy/non-CPLM)
    bool cplm_richgate_active = false;
    std::string cplm_richgate_schema;
    std::string cplm_richgate_sha256;
    bool cplm_tree2_draft_active = false;
    std::string cplm_tree2_draft_schema;
    std::string cplm_tree2_draft_sha256;
    bool cplm_tree2_budget_active = false;
    std::string cplm_tree2_budget_schema;
    std::string cplm_tree2_budget_sha256;
    bool cplm_tree2_lazy_active = false;
    std::string cplm_tree2_lazy_schema;
    std::string cplm_tree2_lazy_sha256;
    std::string kv_rotation_support{"unknown"};
    std::string kv_rotation_reason;
    std::vector<std::string> gpu_devices;
};

struct RuntimeState {
    static constexpr std::uint64_t kDefaultSpillThresholdBytes = 256ull * 1024ull * 1024ull;

    // Per-loaded-model physical KV event queues; drained by the engine sampler
    // through BackendRuntimeStatus::take_events so resident models stay isolated.
    std::shared_ptr<lc::KvTelemetryRegistry> kv_registry = std::make_shared<lc::KvTelemetryRegistry>();
#if defined(SONDER_HAS_SERVER)
    // Bounded Space-Saving heavy-hitter MoE routing telemetry (active only when CPU MoE / offload is on).
    std::shared_ptr<MoeRoutingTelemetry> moe_telemetry = std::make_shared<MoeRoutingTelemetry>();
#endif

    mutable std::mutex mutex;
    llamacpp_detail::ProcessGpuMemoryProbe probe;
    std::chrono::milliseconds sample_interval{1000};
    std::uint32_t configured_ctx = 0;
    bool force_uma_mode = false;
    std::optional<bool> force_gpu_offload;

    // Configured direct-backend feature knobs for honest 5-state capability reporting.
    std::string configured_spec_type = "none";
    std::int32_t configured_spec_draft_max = 0;
    bool configured_prefix_cache = true;
    std::uint32_t configured_slots = 1;
    std::uint32_t configured_cache_ram_mib = 0;
    bool configured_mmproj = false;
    bool configured_lora = false;
    bool configured_layer_telemetry = false;
    bool configured_native_tools = false;
    std::string configured_chat_engine = "legacy";
    bool configured_chat_template_override = false;

    // Template-aware chat evidence (design 5.3): the engine the latest load chose, and counters of
    // the fallbacks the request path took. Reported through capability_statuses() notes.
    bool chat_latest_jinja = false;
    bool chat_latest_template_tools = false;
    std::string chat_latest_handler;
    std::string chat_effective_template_sha256;
    std::uint64_t chat_jinja_requests = 0;
    std::uint64_t chat_template_fallbacks = 0;  // PlanChat failed: retried as sonder-hermes or legacy
    std::uint64_t chat_parse_fallbacks = 0;     // complete parse failed: raw tail delivered as content
    std::uint64_t chat_stream_losses = 0;       // complete parse diverged from the delivered deltas
    std::uint64_t chat_relaxed_tool_schemas = 0;
    std::uint64_t chat_budget_dropped = 0;      // reasoning budget not enforceable on the plan's syntax
    std::uint64_t chat_budget_close_rejected = 0;  // trip where the forced grammar refused the closer
    std::uint64_t chat_budget_mid_character = 0;  // forced resume with an incomplete UTF-8 character

    struct PrefixCheckpointTelemetryRecord {
        bool present = false;
        std::uint64_t model_id = 0;
        std::int32_t tokens = 0;
        double elapsed_ms = 0.0;
        std::string detail;
        std::vector<std::pair<std::string, std::uint64_t>> fields;
    };
    PrefixCheckpointTelemetryRecord last_prefix_checkpoint{};
    std::uint64_t chat_token_id_losses = 0;  // an id-matching parser got text without token ids

    bool has_sampled = false;
    bool probe_in_flight = false;
    std::chrono::steady_clock::time_point last_sample_time{};
    GpuMemoryStatus gpu_memory;
    std::uint64_t next_model_id = 1;
    std::vector<ActiveModelEntry> active_models;
    std::vector<std::pair<std::uint64_t, lc::LlamaCppBackend*>> active_runtimes;

    // Observed runtime evidence (updated on actual request completions).
    bool observed_speculation_active = false;
    bool observed_device_prefix_reuse = false;
    bool observed_host_l2_restore = false;
    bool observed_concurrent_batch = false;
    bool observed_layer_telemetry = false;
    // Value-sampled backend telemetry keyed by model_id (Daybreak Rank 9): unloading model B
    // while model A stays loaded removes B's snapshot so stale stats from B are never reported.
    std::vector<lc::ModelBackendStatsSnapshot> backend_stats_by_model;
    std::optional<EffectiveExecutionReport> last_execution_report;
    std::shared_ptr<lc::DeviceHealthTracker> device_health;

    RuntimeState(llamacpp_detail::ProcessGpuMemoryProbe probe_fn, std::chrono::milliseconds interval,
                 const LlamaCppBackendOptions& opts, bool uma_override, std::optional<bool> gpu_offload_override)
        : probe(std::move(probe_fn)),
          sample_interval(interval.count() < 0 ? std::chrono::milliseconds{0} : interval),
          configured_ctx(opts.context_length),
          force_uma_mode(uma_override),
          force_gpu_offload(gpu_offload_override),
          configured_spec_type(opts.spec_type),
          configured_spec_draft_max(opts.spec_draft_max),
          configured_prefix_cache(opts.prefix_cache),
          configured_slots(opts.slots),
          configured_cache_ram_mib(opts.cache_ram_mib),
          configured_mmproj(!opts.mmproj_path.empty()),
          configured_lora(!opts.lora_aliases.empty()),
          configured_layer_telemetry(lc::ShouldInstallGraphCallback(opts.telemetry_level)),
          configured_native_tools(opts.native_tools),
          configured_chat_engine(opts.chat_template_engine),
          configured_chat_template_override(!opts.chat_template_file.empty()),
          device_health(std::make_shared<lc::DeviceHealthTracker>(kLlamaCppBackendName)) {
        gpu_memory.probe = "none";
        gpu_memory.status = "not_sampled";
        gpu_memory.spill_threshold_bytes = kDefaultSpillThresholdBytes;
        gpu_memory.shared_baseline_bytes = 0;
    }

    std::shared_ptr<lc::DeviceHealthTracker> DeviceHealth() const {
        std::lock_guard<std::mutex> lock(mutex);
        return device_health;
    }

    void SetDeviceHealth(std::shared_ptr<lc::DeviceHealthTracker> dh) {
        std::lock_guard<std::mutex> lock(mutex);
        device_health = std::move(dh);
    }

    // True while at least one loaded model has FIM tokens (Capability::fim is advertised then).
    bool AnyFimModel() const {
        std::lock_guard<std::mutex> lock(mutex);
        return std::any_of(active_models.begin(), active_models.end(),
                           [](const ActiveModelEntry& e) noexcept { return e.fim; });
    }

    std::uint64_t RegisterModel(std::uint32_t n_ctx, bool gpu_offload, bool uma_target, std::string target_identity,
                                lc::SpeculativeLoadInfo spec_info, std::shared_ptr<lc::KvTelemetry> kv,
                                bool fim = false, bool moe_active = false,
                                std::string cplm_lex_receipt_sha256 = {},
                                bool cplm_richgate_active = false,
                                std::string cplm_richgate_schema = {},
                                std::string cplm_richgate_sha256 = {},
                                bool cplm_tree2_draft_active = false,
                                std::string cplm_tree2_draft_schema = {},
                                std::string cplm_tree2_draft_sha256 = {},
                                bool cplm_tree2_budget_active = false,
                                std::string cplm_tree2_budget_schema = {},
                                std::string cplm_tree2_budget_sha256 = {},
                                std::string kv_rotation_support = "unknown",
                                std::string kv_rotation_reason = {},
                                std::vector<std::string> gpu_devices = {},
                                bool cplm_tree2_lazy_active = false,
                                std::string cplm_tree2_lazy_schema = {},
                                std::string cplm_tree2_lazy_sha256 = {}) {
        std::uint64_t id = 0;
        {
            std::lock_guard<std::mutex> lock(mutex);
            id = next_model_id++;
            active_models.push_back(ActiveModelEntry{id, n_ctx, gpu_offload, uma_target, target_identity,
                                                     std::move(spec_info), fim, moe_active,
                                                     std::move(cplm_lex_receipt_sha256),
                                                     cplm_richgate_active,
                                                     std::move(cplm_richgate_schema),
                                                     std::move(cplm_richgate_sha256),
                                                     cplm_tree2_draft_active,
                                                     std::move(cplm_tree2_draft_schema),
                                                     std::move(cplm_tree2_draft_sha256),
                                                     cplm_tree2_budget_active,
                                                     std::move(cplm_tree2_budget_schema),
                                                     std::move(cplm_tree2_budget_sha256),
                                                     cplm_tree2_lazy_active,
                                                     std::move(cplm_tree2_lazy_schema),
                                                     std::move(cplm_tree2_lazy_sha256),
                                                     std::move(kv_rotation_support),
                                                     std::move(kv_rotation_reason),
                                                     std::move(gpu_devices)});
#if defined(SONDER_HAS_SERVER)
            if (moe_active && moe_telemetry) moe_telemetry->set_offload_active(true);
#endif
        }
        if (kv) {
            kv_registry->Register(id, std::move(target_identity), std::move(kv));
        }
        return id;
    }

    void UnregisterModel(std::uint64_t id) noexcept {
        {
            std::lock_guard<std::mutex> lock(mutex);
            active_models.erase(std::remove_if(active_models.begin(), active_models.end(),
                                               [id](const ActiveModelEntry& e) noexcept { return e.id == id; }),
                                active_models.end());
            backend_stats_by_model.erase(
                std::remove_if(backend_stats_by_model.begin(), backend_stats_by_model.end(),
                               [id](const lc::ModelBackendStatsSnapshot& s) noexcept { return s.model_id == id; }),
                backend_stats_by_model.end());
            if (last_prefix_checkpoint.model_id == id) {
                last_prefix_checkpoint = {};
            }
#if defined(SONDER_HAS_SERVER)
            if (moe_telemetry) {
                const bool any_moe = std::any_of(active_models.begin(), active_models.end(),
                    [](const ActiveModelEntry& e) noexcept { return e.moe_active; });
                moe_telemetry->set_offload_active(any_moe);
                if (!any_moe) moe_telemetry->reset();
            }
#endif
        }
        kv_registry->Unregister(id);
    }

    void RecordPrefixCheckpointEvent(std::uint64_t model_id, const lc::TelemetryEvent& e) {
        if (e.kind != lc::TelemetryKind::kPrefixCheckpoint) return;
        std::lock_guard<std::mutex> lock(mutex);
        last_prefix_checkpoint.present = true;
        last_prefix_checkpoint.model_id = model_id;
        last_prefix_checkpoint.tokens = e.tokens;
        last_prefix_checkpoint.elapsed_ms = e.elapsed_ms;
        last_prefix_checkpoint.detail = e.detail;
        last_prefix_checkpoint.fields = e.fields;
    }

    void RecordBackendStats(std::uint64_t model_id, const lc::LlamaCppBackend& runtime) {
        // Sample all stats by value outside any backend lock so RuntimeState never holds pointers.
        lc::ModelBackendStatsSnapshot snap{};
        snap.model_id = model_id;
        snap.queue_stats = runtime.GetQueueStats();
        snap.prefix_coalescer_stats = runtime.GetPrefixCoalescerStats();
        snap.shared_prefix_decode_stats = runtime.GetSharedPrefixDecodeStats();
        snap.prefix_checkpoint_stats = runtime.GetPrefixCheckpointStats();
        snap.kv_observe_dropped = runtime.GetKvObserveDropped();
        snap.fused_q4_moe = runtime.GetFusedQ4CpuMoeDiagnostics();
        snap.adaptive_cpu_moe = runtime.GetAdaptiveCpuMoeDiagnostics();
        snap.pq2_routed_moe = runtime.GetPq2RoutedCpuMoeDiagnostics();
        snap.fused_q8_lm_head = runtime.GetFusedQ8LmHeadDiagnostics();
        snap.tree_draft_verify = runtime.GetTreeDraftVerifyDiagnostics();
        snap.radix_soft_leases = runtime.GetRadixSoftLeaseDiagnostics();
        snap.radix_cache_policy = runtime.GetRadixCachePolicySnapshot();
        snap.hybrid_moe_vcache = runtime.GetHybridMoeVcacheDiagnostics();
        snap.spec_dist = runtime.GetSpeculativeDistributionDiagnostics();
        snap.batch_planner = runtime.GetBatchPlannerDiagnostics();
        snap.cplm = runtime.GetCplmDiagnostics();
        snap.swa_rollback = runtime.GetSwaRollbackDiagnostics();
        snap.suffix_cost = runtime.GetSuffixCostDiagnostics();
        snap.ngram_mod = runtime.GetNgramModDiagnostics();
        snap.w2_repack = runtime.GetW2RepackDiagnostics();
        snap.tree2_lazy = runtime.GetTree2LazyDiagnostics();
        snap.concurrent_spec_cost_gate = runtime.GetConcurrentSpecCostDiagnostics();
        std::lock_guard<std::mutex> lock(mutex);
        const bool is_active = std::any_of(active_models.begin(), active_models.end(),
                                           [model_id](const ActiveModelEntry& e) noexcept {
                                               return e.id == model_id;
                                           });
        if (!is_active) {
            return;
        }
        for (lc::ModelBackendStatsSnapshot& existing : backend_stats_by_model) {
            if (existing.model_id == model_id) {
                existing = std::move(snap);
                return;
            }
        }
        backend_stats_by_model.push_back(std::move(snap));
    }

    void BindRuntime(std::uint64_t model_id, lc::LlamaCppBackend* runtime) {
        if (model_id == 0 || runtime == nullptr) return;
        std::lock_guard<std::mutex> lock(mutex);
        active_runtimes.emplace_back(model_id, runtime);
    }

    void UnbindRuntime(std::uint64_t model_id) {
        std::lock_guard<std::mutex> lock(mutex);
        active_runtimes.erase(
            std::remove_if(active_runtimes.begin(), active_runtimes.end(),
                           [model_id](const auto& p) noexcept { return p.first == model_id; }),
            active_runtimes.end());
    }

    lc::PrefixEraseResult ErasePrefixAcrossActive(std::string_view cache_scope,
                                                  std::span<const lc::Token> prefix) {
        lc::PrefixEraseResult total{};
        std::lock_guard<std::mutex> lock(mutex);
        for (const auto& [id, rt] : active_runtimes) {
            (void)id;
            if (rt == nullptr) continue;
            const auto r = rt->EraseCachedPrefix(cache_scope, prefix);
            total.invalidated_entries += r.invalidated_entries;
            total.cache_revision = std::max(total.cache_revision, r.cache_revision);
            total.retained_bytes += r.retained_bytes;
        }
        return total;
    }

    std::string ExplainPrefixAcrossActiveJson(std::string_view cache_scope,
                                              std::span<const lc::Token> prefix) const {
        std::lock_guard<std::mutex> lock(mutex);
        for (const auto& [id, rt] : active_runtimes) {
            (void)id;
            if (rt == nullptr) continue;
            const auto exp = rt->InspectCachedPrefix(cache_scope, prefix);
            if (exp.present) {
                return lc::FormatCachedPrefixExplanationJson(exp);
            }
        }
        return lc::FormatCachedPrefixExplanationJson({});
    }

    void RecordExecution(const EffectiveExecutionReport& report) {
        std::lock_guard<std::mutex> lock(mutex);
        if (report.speculation_observed_active == CapabilityState::yes) {
            observed_speculation_active = true;
        }
        if (report.cache.device_prefix_reused_tokens.has_value() && *report.cache.device_prefix_reused_tokens > 0u) {
            observed_device_prefix_reuse = true;
        }
        if (report.cache.host_l2_restored_tokens.has_value() && *report.cache.host_l2_restored_tokens > 0u) {
            observed_host_l2_restore = true;
        }
        if (report.fallback_reason == kSpecReasonConcurrencyBatch) {
            observed_concurrent_batch = true;
        }
        last_execution_report = bound_effective_execution_report(report);
    }

    void RecordGraphTelemetryObserved() {
        std::lock_guard<std::mutex> lock(mutex);
        observed_layer_telemetry = true;
    }

    void RecordChatEngine(bool use_jinja, std::string handler, bool template_tools,
                          std::string effective_template_sha256 = {}) {
        std::lock_guard<std::mutex> lock(mutex);
        chat_latest_jinja = use_jinja;
        chat_latest_handler = std::move(handler);
        chat_latest_template_tools = template_tools;
        chat_effective_template_sha256 = std::move(effective_template_sha256);
    }

    enum class ChatEvent {
        kJinjaRequest,
        kTemplateFallback,
        kParseFallback,
        kStreamLoss,
        kRelaxedSchema,
        kBudgetDropped,
        kBudgetCloseRejected,
        kBudgetMidCharacter,
        kTokenIdLoss
    };
    void CountChatEvent(ChatEvent ev, std::uint64_t n = 1) {
        std::lock_guard<std::mutex> lock(mutex);
        switch (ev) {
            case ChatEvent::kJinjaRequest: chat_jinja_requests += n; break;
            case ChatEvent::kTemplateFallback: chat_template_fallbacks += n; break;
            case ChatEvent::kParseFallback: chat_parse_fallbacks += n; break;
            case ChatEvent::kStreamLoss: chat_stream_losses += n; break;
            case ChatEvent::kRelaxedSchema: chat_relaxed_tool_schemas += n; break;
            case ChatEvent::kBudgetDropped: chat_budget_dropped += n; break;
            case ChatEvent::kBudgetCloseRejected: chat_budget_close_rejected += n; break;
            case ChatEvent::kBudgetMidCharacter: chat_budget_mid_character += n; break;
            case ChatEvent::kTokenIdLoss: chat_token_id_losses += n; break;
        }
    }

    std::string ChatCountersNoteLocked() const {
        return "template_fallbacks=" + std::to_string(chat_template_fallbacks) +
               " parse_fallbacks=" + std::to_string(chat_parse_fallbacks) +
               " stream_losses=" + std::to_string(chat_stream_losses) +
               " relaxed_tool_schemas=" + std::to_string(chat_relaxed_tool_schemas) +
               " budget_dropped=" + std::to_string(chat_budget_dropped) +
               " budget_close_rejected=" + std::to_string(chat_budget_close_rejected) +
               " budget_mid_character=" + std::to_string(chat_budget_mid_character) +
               " token_id_losses=" + std::to_string(chat_token_id_losses);
    }

    std::vector<CapabilityStatusEntry> BuildCapabilityStatusesLocked() const {
        const ActiveModelEntry* latest = active_models.empty() ? nullptr : &active_models.back();
        const bool spec_configured = !configured_spec_type.empty() && configured_spec_type != "none";
        const bool mtp_requested = configured_spec_type == "draft-mtp";
        const bool mtp_build = lc::LlamaCppBackend::HasMtpBuildSupport();
        const bool mtmd_build = lc::LlamaCppBackend::HasMtmdBuildSupport();

        std::vector<CapabilityStatusEntry> out;
        {
            CapabilityStatus s;
            s.adapter_supports = CapabilityState::yes;
            if (mtp_requested) {
                s.build_supports = capability_state_from_bool(mtp_build);
                if (!mtp_build) {
                    s.note = "mtp_not_in_build";
                } else if (latest != nullptr && !latest->spec_info.mtp_model_supported) {
                    s.note = "mtp_not_in_model";
                }
            } else {
                s.build_supports = CapabilityState::yes;
            }
            s.configured = capability_state_from_bool(spec_configured);
            if (observed_speculation_active) {
                s.observed_active = CapabilityState::yes;
            } else if (!spec_configured) {
                s.observed_active = CapabilityState::no;
            } else if (latest != nullptr && latest->spec_info.effective_method == "none") {
                s.observed_active = CapabilityState::no;
                if (s.note.empty() && !latest->spec_info.fallback_reason.empty()) {
                    s.note = latest->spec_info.fallback_reason;
                }
            } else {
                s.observed_active = CapabilityState::unknown;
            }
            s.qualified_beneficial = CapabilityState::unknown;
            out.emplace_back("speculative_decode", std::move(s));
        }
        {
            CapabilityStatus s;
            s.adapter_supports = CapabilityState::yes;
            s.build_supports = CapabilityState::yes;
            s.configured = capability_state_from_bool(configured_prefix_cache);
            if (observed_device_prefix_reuse) {
                s.observed_active = CapabilityState::yes;
            } else if (!configured_prefix_cache) {
                s.observed_active = CapabilityState::no;
            } else {
                s.observed_active = CapabilityState::unknown;
            }
            s.qualified_beneficial = CapabilityState::unknown;
            out.emplace_back("prefix_reuse", std::move(s));
        }
        {
            CapabilityStatus s;
            s.adapter_supports = CapabilityState::yes;
            s.build_supports = CapabilityState::yes;
            s.configured = capability_state_from_bool(configured_cache_ram_mib > 0u);
            if (observed_host_l2_restore) {
                s.observed_active = CapabilityState::yes;
            } else if (configured_cache_ram_mib == 0u) {
                s.observed_active = CapabilityState::no;
            } else {
                s.observed_active = CapabilityState::unknown;
            }
            s.qualified_beneficial = CapabilityState::unknown;
            out.emplace_back("host_l2_cache", std::move(s));
        }
        {
            CapabilityStatus s;
            s.adapter_supports = CapabilityState::yes;
            s.build_supports = CapabilityState::yes;
            s.configured = capability_state_from_bool(configured_slots > 1u);
            if (observed_concurrent_batch) {
                s.observed_active = CapabilityState::yes;
            } else if (configured_slots <= 1u) {
                s.observed_active = CapabilityState::no;
            } else {
                s.observed_active = CapabilityState::unknown;
            }
            s.qualified_beneficial = CapabilityState::unknown;
            out.emplace_back("continuous_batch_decode", std::move(s));
        }
        {
            CapabilityStatus s;
            s.adapter_supports = CapabilityState::yes;
            s.build_supports = capability_state_from_bool(mtmd_build);
            s.configured = capability_state_from_bool(configured_mmproj);
            s.observed_active = (configured_mmproj && mtmd_build) ? CapabilityState::unknown : CapabilityState::no;
            s.qualified_beneficial = CapabilityState::unknown;
            if (!mtmd_build) s.note = "libmtmd_not_in_build";
            out.emplace_back("multimodal", std::move(s));
        }
        {
            CapabilityStatus s;
            s.adapter_supports = CapabilityState::yes;
            s.build_supports = CapabilityState::yes;
            s.configured = capability_state_from_bool(configured_lora);
            s.observed_active = configured_lora ? CapabilityState::unknown : CapabilityState::no;
            s.qualified_beneficial = CapabilityState::unknown;
            out.emplace_back("lora", std::move(s));
        }
        {
            CapabilityStatus s;
            s.adapter_supports = CapabilityState::yes;
            s.build_supports = CapabilityState::yes;
            s.configured = capability_state_from_bool(configured_layer_telemetry);
            if (observed_layer_telemetry) {
                s.observed_active = CapabilityState::yes;
            } else if (!configured_layer_telemetry) {
                s.observed_active = CapabilityState::no;
            } else {
                s.observed_active = CapabilityState::unknown;
            }
            s.qualified_beneficial = CapabilityState::unknown;
            out.emplace_back("layer_telemetry", std::move(s));
        }
        for (const char* cap_name :
             {"structured_output", "embeddings", "reranking", "logprobs", "recurrent_checkpoint",
              "execution_checkpoint", "selective_preemption"}) {
            CapabilityStatus s;
            s.adapter_supports = CapabilityState::yes;
            s.build_supports = CapabilityState::yes;
            s.configured = CapabilityState::yes;
            s.observed_active = CapabilityState::unknown;
            s.qualified_beneficial = CapabilityState::unknown;
            out.emplace_back(cap_name, std::move(s));
        }
        if (!configured_native_tools) {
            CapabilityStatus s;
            s.adapter_supports = CapabilityState::no;
            s.build_supports = CapabilityState::no;
            s.configured = CapabilityState::no;
            s.observed_active = CapabilityState::no;
            s.qualified_beneficial = CapabilityState::unknown;
            s.note = "server_prompt_injected_tools";
            out.emplace_back("tool_calling", std::move(s));
        } else {
            CapabilityStatus s;
            s.adapter_supports = CapabilityState::yes;
            s.build_supports = CapabilityState::yes;
            s.configured = CapabilityState::yes;
            s.observed_active = CapabilityState::unknown;
            s.qualified_beneficial = CapabilityState::unknown;
            s.note = std::string(chat_latest_jinja && chat_latest_template_tools ? "template_native"
                                                                                  : "sonder_hermes_fallback") +
                     " " + ChatCountersNoteLocked();
            out.emplace_back("tool_calling", std::move(s));
        }
        if (configured_chat_engine != "legacy") {
            CapabilityStatus s;
            s.adapter_supports = CapabilityState::yes;
            s.build_supports = lc::HasChatTemplateBuildSupport() ? CapabilityState::yes : CapabilityState::no;
            s.configured = CapabilityState::yes;
            s.observed_active = chat_jinja_requests > 0 ? CapabilityState::yes
                                : active_models.empty() ? CapabilityState::unknown
                                                        : (chat_latest_jinja ? CapabilityState::unknown : CapabilityState::no);
            s.qualified_beneficial = CapabilityState::unknown;
            s.note = "engine=" + std::string(chat_latest_jinja ? "jinja" : "legacy") +
                     (chat_latest_handler.empty() ? std::string() : " handler=" + chat_latest_handler) +
                     " jinja_requests=" + std::to_string(chat_jinja_requests) + " " + ChatCountersNoteLocked();
            out.emplace_back("chat_templates", std::move(s));
        }
        return out;
    }

    std::vector<CapabilityStatusEntry> CapabilityStatuses() const {
        std::lock_guard<std::mutex> lock(mutex);
        return BuildCapabilityStatusesLocked();
    }

    EffectiveExecutionReport BuildEffectiveExecutionLocked() const {
        if (last_execution_report.has_value()) {
            return *last_execution_report;
        }
        EffectiveExecutionReport eff;
        eff.backend_version = "llama.cpp " + std::string(lc::LlamaCppBackend::UpstreamVersion());
        eff.configured_spec_method = configured_spec_type.empty() ? "none" : configured_spec_type;
        if (configured_spec_draft_max > 0) {
            eff.configured_draft_limit = static_cast<std::uint32_t>(configured_spec_draft_max);
        }
        if (!active_models.empty()) {
            const ActiveModelEntry& latest = active_models.back();
            eff.target_identity = latest.target_identity;
            eff.configured_spec_method = latest.spec_info.configured_method;
            eff.effective_spec_method = latest.spec_info.effective_method;
            eff.configured_draft_limit =
                static_cast<std::uint32_t>(std::max<std::int32_t>(0, latest.spec_info.configured_draft_max));
            eff.effective_draft_limit =
                static_cast<std::uint32_t>(std::max<std::int32_t>(0, latest.spec_info.effective_draft_max));
            eff.fallback_reason = latest.spec_info.fallback_reason;
            eff.draft_identity = latest.spec_info.draft_identity;
            eff.speculation_observed_active =
                (latest.spec_info.effective_method == "none") ? CapabilityState::no : CapabilityState::unknown;
        } else if (eff.configured_spec_method == "none") {
            eff.effective_spec_method = "none";
            eff.configured_draft_limit = 0u;
            eff.effective_draft_limit = 0u;
            eff.speculation_observed_active = CapabilityState::no;
        } else {
            // Model not yet loaded: effective method is unknown until load resolves it.
            eff.speculation_observed_active = CapabilityState::unknown;
        }
        return bound_effective_execution_report(std::move(eff));
    }

    void RefreshGpuMemory(bool force) {
        llamacpp_detail::ProcessGpuMemoryProbe probe_fn;
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (!probe || probe_in_flight) return;
            const auto now = std::chrono::steady_clock::now();
            if (!force && has_sampled && sample_interval.count() > 0 && (now - last_sample_time) < sample_interval) {
                return;
            }
            probe_in_flight = true;
            probe_fn = probe;
        }

        struct InFlightGuard {
            RuntimeState& state;
            bool committed = false;
            ~InFlightGuard() noexcept {
                if (!committed) {
                    std::lock_guard<std::mutex> lock(state.mutex);
                    state.probe_in_flight = false;
                }
            }
        } guard{*this};

        llamacpp_detail::ProcessGpuMemoryReading reading;
        try {
            reading = probe_fn();
        } catch (const std::exception& ex) {
            reading.probe = "none";
            reading.status = "error";
            reading.error = ex.what();
        } catch (...) {
            reading.probe = "none";
            reading.status = "error";
            reading.error = "GPU memory probe failed";
        }

        {
            std::lock_guard<std::mutex> lock(mutex);
            has_sampled = true;
            last_sample_time = std::chrono::steady_clock::now();
            gpu_memory.probe = reading.probe.empty() ? "none" : reading.probe;
            if (reading.status == "ok") {
                gpu_memory.status = "ok";
                gpu_memory.error.clear();
                gpu_memory.dedicated_bytes = reading.dedicated_bytes;
                gpu_memory.shared_bytes = reading.shared_bytes;
                gpu_memory.peak_shared_bytes = std::max(gpu_memory.peak_shared_bytes, reading.shared_bytes);
                ++gpu_memory.samples;
            } else if (reading.status == "unsupported") {
                gpu_memory.status = "unsupported";
                gpu_memory.error = reading.error;
            } else {
                gpu_memory.status = "error";
                gpu_memory.error = reading.error.empty() ? "GPU memory probe failed" : reading.error;
            }
            probe_in_flight = false;
            guard.committed = true;
        }
    }

    BackendRuntimeStatus Snapshot() {
        RefreshGpuMemory(/*force=*/false);
        std::lock_guard<std::mutex> lock(mutex);

        bool any_gpu_offload = false;
        bool any_uma = false;
        std::optional<std::uint64_t> fitted_ctx;
        for (auto it = active_models.rbegin(); it != active_models.rend(); ++it) {
            if (!fitted_ctx.has_value() && it->n_ctx > 0) {
                fitted_ctx = it->n_ctx;
            }
            any_gpu_offload = any_gpu_offload || it->gpu_offload;
            any_uma = any_uma || it->uma_target;
        }
        const bool gpu_offload = force_gpu_offload.value_or(any_gpu_offload);
        const bool uma_mode = force_uma_mode || any_uma;

        BackendRuntimeStatus status;
        status.gpu_memory = gpu_memory;
        const std::uint64_t spill_limit =
            SaturatingAddBytes(status.gpu_memory.shared_baseline_bytes, status.gpu_memory.spill_threshold_bytes);
        status.gpu_memory.spilled = (status.gpu_memory.status == "ok") && gpu_offload && !uma_mode &&
                                    (status.gpu_memory.shared_bytes > spill_limit);

        status.context.policy = "warn";
        if (configured_ctx > 0) {
            status.context.configured_ctx = configured_ctx;
        }
        if (!fitted_ctx.has_value() && !active_models.empty() && configured_ctx > 0) {
            fitted_ctx = configured_ctx;
        }
        status.context.fitted_ctx = fitted_ctx;
        status.context.fit_attempts = 0;
        status.context.outcome = "not_needed";

        if (status.gpu_memory.spilled) {
            std::vector<std::pair<std::string, std::string>> details{
                {"dedicated_bytes", std::to_string(status.gpu_memory.dedicated_bytes)},
                {"shared_bytes", std::to_string(status.gpu_memory.shared_bytes)},
                {"shared_baseline_bytes", std::to_string(status.gpu_memory.shared_baseline_bytes)},
                {"spill_threshold_bytes", std::to_string(status.gpu_memory.spill_threshold_bytes)}};
            if (fitted_ctx) {
                details.emplace_back("ctx", std::to_string(*fitted_ctx));
            }
            status.warnings.push_back(BackendWarning{
                "vram_spill", "warning", "gpu_probe",
                "llamacpp keeps " + FormatMiBText(status.gpu_memory.shared_bytes) +
                    " in shared system memory (threshold " + FormatMiBText(status.gpu_memory.spill_threshold_bytes) +
                    " above a " + FormatMiBText(status.gpu_memory.shared_baseline_bytes) +
                    " baseline): VRAM overflowed into system RAM; lower context_length or KV cache precision",
                std::move(details), 1});
        }
        if (const auto canary = last_coopmat_canary_decision();
            canary.has_value() && canary->disable_coopmat &&
            canary->status != CoopmatCanaryStatus::skipped_env_disabled) {
            std::vector<std::pair<std::string, std::string>> details{
                {"status", to_string(canary->status)},
                {"env_applied", canary->env_applied ? "true" : "false"},
                {"reason", canary->reason}};
            std::string driver_summary;
            for (const auto& rec : canary->records) {
                if (!rec.disable_coopmat) continue;
                if (!rec.gpu_id.empty()) details.emplace_back("gpu_id", rec.gpu_id);
                if (!rec.gpu_name.empty()) details.emplace_back("gpu_name", rec.gpu_name);
                if (!rec.key.driver_build.empty()) {
                    details.emplace_back("driver_build", rec.key.driver_build);
                    driver_summary = rec.key.driver_build;
                }
                details.emplace_back("ubatch", std::to_string(rec.key.ubatch));
                details.emplace_back("from_cache", rec.from_cache ? "true" : "false");
                if (rec.exit_code != 0u) {
                    details.emplace_back("exit_code", std::to_string(rec.exit_code));
                }
                break;
            }
            std::string msg = "AMD Windows Vulkan cooperative-matrix canary failed";
            if (!driver_summary.empty()) {
                msg += " on driver " + driver_summary;
            }
            msg += "; activated GGML_VK_DISABLE_COOPMAT=1 fallback (" + canary->reason + ")";
            status.warnings.push_back(BackendWarning{
                "amd_vk_coopmat_disabled", "warning", "coopmat_canary", std::move(msg), std::move(details), 1});
        }
        status.capability_statuses = BuildCapabilityStatusesLocked();
        status.effective_execution = BuildEffectiveExecutionLocked();
        const bool has_backend_stats = !backend_stats_by_model.empty();
        bool has_any_lex_receipt = false;
        bool has_any_richgate = false;
        bool has_any_tree2_draft = false;
        bool has_any_tree2_budget = false;
        bool has_any_tree2_lazy = false;
        bool has_any_kv_rotation = !active_models.empty();
        for (const ActiveModelEntry& e : active_models) {
            if (!e.cplm_lex_receipt_sha256.empty()) {
                has_any_lex_receipt = true;
            }
            if (e.cplm_richgate_active || !e.cplm_richgate_sha256.empty()) {
                has_any_richgate = true;
            }
            if (e.cplm_tree2_draft_active || !e.cplm_tree2_draft_sha256.empty()) {
                has_any_tree2_draft = true;
            }
            if (e.cplm_tree2_budget_active || !e.cplm_tree2_budget_sha256.empty()) {
                has_any_tree2_budget = true;
            }
            if (e.cplm_tree2_lazy_active || !e.cplm_tree2_lazy_sha256.empty()) {
                has_any_tree2_lazy = true;
            }
        }
        if (configured_chat_template_override || has_backend_stats || has_any_lex_receipt ||
            has_any_richgate || has_any_tree2_draft || has_any_tree2_budget || has_any_tree2_lazy ||
            has_any_kv_rotation || last_prefix_checkpoint.present) {
            json::Object diag;
            if (configured_chat_template_override) {
                json::Object tpl{{"overridden", true}};
                if (!chat_effective_template_sha256.empty()) {
                    tpl.set("source_sha256", chat_effective_template_sha256);
                }
                diag.set("chat_template", std::move(tpl));
            }
            if (has_backend_stats) {
                const lc::ModelBackendStatsSnapshot agg = lc::AggregateModelBackendStats(backend_stats_by_model);
                const auto& queue_stats = agg.queue_stats;
                const auto& prefix_coalescer_stats = agg.prefix_coalescer_stats;
                const auto& shared_prefix_decode_stats = agg.shared_prefix_decode_stats;
                const auto& prefix_checkpoint_stats = agg.prefix_checkpoint_stats;
                const std::uint64_t kv_observe_dropped = agg.kv_observe_dropped;
                const auto& fused_q4_moe = agg.fused_q4_moe;
                const auto& batch_planner = agg.batch_planner;
                const auto& cplm = agg.cplm;
                const auto& swa_rollback = agg.swa_rollback;
                diag.set("queue", json::Object{
                    {"pending_requests", static_cast<std::uint64_t>(queue_stats.pending_requests)},
                    {"pending_prompt_bytes", static_cast<std::uint64_t>(queue_stats.pending_prompt_bytes)},
                    {"max_pending_requests", static_cast<std::uint64_t>(queue_stats.max_pending_requests)},
                    {"max_pending_prompt_bytes", static_cast<std::uint64_t>(queue_stats.max_pending_prompt_bytes)},
                    {"rejected_requests", queue_stats.rejected_requests},
                    {"cancelled_pending_requests", queue_stats.cancelled_pending_requests}});
                diag.set("prefix_coalescer", json::Object{
                    {"coalesced_groups", prefix_coalescer_stats.coalesced_groups},
                    {"coalesced_followers", prefix_coalescer_stats.coalesced_followers},
                    {"coalesced_tokens_saved", prefix_coalescer_stats.coalesced_tokens_saved},
                    {"coalesce_fallbacks_timeout", prefix_coalescer_stats.coalesce_fallbacks_timeout},
                    {"coalesce_fallbacks_producer_failed",
                     prefix_coalescer_stats.coalesce_fallbacks_producer_failed},
                    {"coalescer_active_groups", prefix_coalescer_stats.active_groups},
                    {"active_slots", prefix_coalescer_stats.active_slots},
                    {"producer_slots", prefix_coalescer_stats.producer_slots},
                    {"held_follower_slots", prefix_coalescer_stats.held_follower_slots}});
                diag.set("shared_prefix_decode", json::Object{
                    {"fused_decode_steps", shared_prefix_decode_stats.fused_decode_steps},
                    {"fused_decode_groups", shared_prefix_decode_stats.fused_decode_groups},
                    {"active_coalesced_agents",
                     static_cast<std::uint64_t>(shared_prefix_decode_stats.active_coalesced_agents)},
                    {"peak_coalesced_agents",
                     static_cast<std::uint64_t>(shared_prefix_decode_stats.peak_coalesced_agents)},
                    {"cumulative_coalesced_agent_steps",
                     shared_prefix_decode_stats.cumulative_coalesced_agent_steps},
                    {"planned_kv_token_reads_saved", shared_prefix_decode_stats.kv_token_reads_saved},
                    {"executed_kv_token_reads_saved",
                     shared_prefix_decode_stats.executed_kv_token_reads_saved},
                    {"planned_saved_kv_bytes", shared_prefix_decode_stats.planned_saved_kv_bytes},
                    {"executed_saved_kv_bytes", shared_prefix_decode_stats.executed_saved_kv_bytes}});
                diag.set("prefix_checkpoints", json::Object{
                    {"checkpoints_planned", prefix_checkpoint_stats.checkpoints_planned},
                    {"checkpoints_captured", prefix_checkpoint_stats.checkpoints_captured},
                    {"captured_bytes", prefix_checkpoint_stats.captured_bytes},
                    {"slot_hits", prefix_checkpoint_stats.slot_hits},
                    {"host_hits", prefix_checkpoint_stats.host_hits},
                    {"misses", prefix_checkpoint_stats.misses},
                    {"restored_tokens", prefix_checkpoint_stats.restored_tokens},
                    {"host_puts", prefix_checkpoint_stats.host_puts},
                    {"host_evictions", prefix_checkpoint_stats.host_evictions},
                    {"host_rejected", prefix_checkpoint_stats.host_rejected},
                    {"host_bytes", prefix_checkpoint_stats.host_bytes},
                    {"host_entries", prefix_checkpoint_stats.host_entries}});
                diag.set("kv_observe_dropped", kv_observe_dropped);
                diag.set("fused_q4_cpu_moe_swiglu", json::Object{
                    {"requested", fused_q4_moe.requested},
                    {"effective", fused_q4_moe.effective},
                    {"executed", fused_q4_moe.executed},
                    {"fallback_reason", fused_q4_moe.fallback_reason},
                    {"down_had32", fused_q4_moe.down_had32},
                    {"down_encoding", fused_q4_moe.down_encoding},
                    {"resident_bytes", fused_q4_moe.resident_bytes}});
                const auto& adaptive_moe = agg.adaptive_cpu_moe;
                diag.set("adaptive_top_p_cpu_moe", json::Object{
                    {"requested", adaptive_moe.requested},
                    {"effective", adaptive_moe.effective},
                    {"top_p", static_cast<double>(adaptive_moe.top_p)},
                    {"min_k", static_cast<std::int64_t>(adaptive_moe.min_k)},
                    {"max_k", static_cast<std::int64_t>(adaptive_moe.max_k)},
                    {"tokens", adaptive_moe.tokens},
                    {"active_experts", adaptive_moe.active_experts},
                    {"mean_active_k", adaptive_moe.mean_active_k},
                    {"k1_hits", adaptive_moe.k1_hits},
                    {"k3_4_hits", adaptive_moe.k3_4_hits},
                    {"shortfall_hits", adaptive_moe.shortfall_hits},
                    {"fallback_reason", adaptive_moe.fallback_reason}});
                const auto& pq2_moe = agg.pq2_routed_moe;
                if (pq2_moe.compiled || pq2_moe.requested || pq2_moe.effective || pq2_moe.executed > 0u) {
                    diag.set("pq2_routed_cpu_moe", json::Object{
                        {"requested", pq2_moe.requested},
                        {"compiled", pq2_moe.compiled},
                        {"effective", pq2_moe.effective},
                        {"down_had32", pq2_moe.down_had32},
                        {"executed", pq2_moe.executed},
                        {"resident_bytes", pq2_moe.resident_bytes},
                        {"encoding", pq2_moe.encoding},
                        {"fallback_reason", pq2_moe.fallback_reason}});
                }
                diag.set("fused_q8_lm_head", json::Object{
                    {"calls", agg.fused_q8_lm_head.calls},
                    {"hits", agg.fused_q8_lm_head.hits},
                    {"fallbacks", agg.fused_q8_lm_head.fallbacks},
                    {"topk_gumbel_calls", agg.fused_q8_lm_head.topk_gumbel_calls},
                    {"topk_gumbel_hits", agg.fused_q8_lm_head.topk_gumbel_hits},
                    {"topk_gumbel_fallbacks", agg.fused_q8_lm_head.topk_gumbel_fallbacks},
                    {"wave15i_calls", agg.fused_q8_lm_head.wave15i_calls},
                    {"wave15i_hits", agg.fused_q8_lm_head.wave15i_hits},
                    {"wave15i_fallbacks", agg.fused_q8_lm_head.wave15i_fallbacks}});
                diag.set("tree_draft_verify", json::Object{
                    {"calls", agg.tree_draft_verify.calls},
                    {"invalid_fallbacks", agg.tree_draft_verify.invalid_fallbacks},
                    {"accepted_draws", agg.tree_draft_verify.accepted_draws},
                    {"resampled_draws", agg.tree_draft_verify.resampled_draws},
                    {"total_attempts", agg.tree_draft_verify.total_attempts}});
                diag.set("radix_soft_leases", json::Object{
                    {"soft_lease_renewals_ok", agg.radix_soft_leases.renewals_ok},
                    {"soft_lease_renewals_missed", agg.radix_soft_leases.renewals_missed},
                    {"pinned_entries", agg.radix_soft_leases.pinned_entries},
                    {"hint_pinned_entries", agg.radix_soft_leases.hint_pinned_entries},
                    {"active_leases", static_cast<std::uint64_t>(agg.radix_soft_leases.active_leases)},
                    {"session_soft_lease_cap_bytes",
                     static_cast<std::uint64_t>(agg.radix_soft_leases.session_soft_lease_cap_bytes)}});
                diag.set("radix_cache_policy", json::Object{
                    {"revision", agg.radix_cache_policy.revision},
                    {"default_soft_lease_ttl_ms", agg.radix_cache_policy.default_soft_lease_ttl_ms},
                    {"max_soft_lease_ttl_ms", agg.radix_cache_policy.max_soft_lease_ttl_ms},
                    {"max_session_soft_lease_bytes", static_cast<std::uint64_t>(agg.radix_cache_policy.max_session_soft_lease_bytes)},
                    {"max_session_soft_lease_fraction", agg.radix_cache_policy.max_session_soft_lease_fraction},
                    {"max_session_cache_fraction", agg.radix_cache_policy.max_session_cache_fraction},
                    {"soft_lease_boost", agg.radix_cache_policy.soft_lease_boost},
                    {"recency_half_life_ms", agg.radix_cache_policy.recency_half_life_ms}});
                if (agg.hybrid_moe_vcache.compiled || agg.hybrid_moe_vcache.executed > 0u) {
                    diag.set("hybrid_moe_vcache", json::Object{
                        {"compiled", agg.hybrid_moe_vcache.compiled},
                        {"executed", agg.hybrid_moe_vcache.executed},
                        {"hot_q4_experts", agg.hybrid_moe_vcache.hot_q4_experts},
                        {"cold_pq2_experts", agg.hybrid_moe_vcache.cold_pq2_experts}});
                }
                if (agg.spec_dist.sample_count > 0u) {
                    diag.set("speculative_distribution",
                             BuildSpeculativeDistributionObject(agg.spec_dist));
                }
                if (agg.w2_repack.calls > 0u) {
                    diag.set("w2_repack", BuildW2RepackObject(agg.w2_repack));
                }
#if defined(SONDER_HAS_SERVER)
                if (moe_telemetry) {
                    const MoeRoutingSnapshot moe_snap = moe_telemetry->snapshot();
                    if (moe_snap.offload_active || moe_snap.total_routes > 0) {
                        diag.set("moe_routing_telemetry", moe_routing_telemetry_to_json(moe_snap));
                    }
                }
#endif
                diag.set("batch_planner", lc::BuildBatchPlannerDiagnosticsJson(batch_planner));
                diag.set("concurrent_spec_cost_gate",
                         lc::BuildConcurrentSpecCostGateDiagnosticsJson(agg.concurrent_spec_cost_gate));
                json::Object cplm_obj{
                    {"scored_tokens", cplm.scored_tokens},
                    {"total_touched_vocab", cplm.total_touched_vocab},
                    {"max_touched_vocab", cplm.max_touched_vocab},
                    {"last_touched_vocab", cplm.last_touched_vocab},
                    {"q8_projection_bytes", cplm.q8_projection_bytes},
                    {"max_pointer_key_bytes", cplm.max_pointer_key_bytes},
                    {"resident_payload_bytes", cplm.resident_payload_bytes},
                    {"richgate_active", false},
                    {"tree2_draft_active", false},
                    {"tree2_budget_active", false},
                    {"tree2_lazy_active", false}};
                for (const ActiveModelEntry& e : active_models) {
                    if (!e.cplm_lex_receipt_sha256.empty()) {
                        cplm_obj.set("lex_receipt_sha256", e.cplm_lex_receipt_sha256);
                    }
                    if (e.cplm_richgate_active) {
                        cplm_obj.set("richgate_active", true);
                        cplm_obj.set("richgate_schema",
                                     e.cplm_richgate_schema.empty()
                                         ? std::string("contextual_richgate_6f_v1")
                                         : e.cplm_richgate_schema);
                    }
                    if (!e.cplm_richgate_sha256.empty()) {
                        cplm_obj.set("richgate_sha256", e.cplm_richgate_sha256);
                    }
                    if (e.cplm_tree2_draft_active) {
                        cplm_obj.set("tree2_draft_active", true);
                        cplm_obj.set("tree2_draft_schema",
                                     e.cplm_tree2_draft_schema.empty()
                                         ? std::string("cplm_tree2_draft_gate_2x16_v1")
                                         : e.cplm_tree2_draft_schema);
                    }
                    if (!e.cplm_tree2_draft_sha256.empty()) {
                        cplm_obj.set("tree2_draft_sha256", e.cplm_tree2_draft_sha256);
                    }
                    ApplyCplmTree2BudgetFields(
                        cplm_obj, e.cplm_tree2_budget_active,
                        e.cplm_tree2_budget_schema, e.cplm_tree2_budget_sha256);
                    ApplyCplmTree2LazyFields(
                        cplm_obj, e.cplm_tree2_lazy_active,
                        e.cplm_tree2_lazy_schema, e.cplm_tree2_lazy_sha256);
                }
                if (agg.tree2_lazy.active || agg.tree2_lazy.calls > 0u) {
                    ApplyCplmTree2LazyFields(
                        cplm_obj, agg.tree2_lazy.active,
                        agg.tree2_lazy.schema, agg.tree2_lazy.sha256);
                }
                if (agg.tree2_lazy.calls > 0u) {
                    cplm_obj.set("lazy_tree2", BuildLazyTree2CountersObject(agg.tree2_lazy));
                }
                diag.set("cplm", std::move(cplm_obj));
                if (agg.ngram_mod.active) {
                    diag.set("ngram_mod", json::Object{
                        {"current_draft_cap", static_cast<std::uint64_t>(agg.ngram_mod.current_draft_cap)}});
                }
                if (swa_rollback.compact_active) {
                    diag.set("swa_rollback", json::Object{
                        {"rollback_checks", swa_rollback.rollback_checks},
                        {"rollback_rejections", swa_rollback.rollback_rejections}});
                }
                if (agg.suffix_cost.active) {
                    diag.set("suffix_cost", json::Object{
                        {"baseline_ms_per_tok", agg.suffix_cost.baseline_ms_per_tok},
                        {"suffix_ms_per_tok", agg.suffix_cost.suffix_ms_per_tok},
                        {"baseline_samples", static_cast<std::uint64_t>(agg.suffix_cost.baseline_samples)},
                        {"suffix_samples", static_cast<std::uint64_t>(agg.suffix_cost.suffix_samples)},
                        {"regression_count", static_cast<std::uint64_t>(agg.suffix_cost.regression_count)},
                        {"cost_paused", agg.suffix_cost.cost_paused},
                        {"latest_matcher_session_ring_compactions",
                         agg.suffix_cost.latest_matcher_session_ring_compactions}});
                }
            } else if (has_any_lex_receipt || has_any_richgate || has_any_tree2_draft ||
                       has_any_tree2_budget || has_any_tree2_lazy) {
                json::Object cplm_obj{
                    {"richgate_active", false},
                    {"tree2_draft_active", false},
                    {"tree2_budget_active", false},
                    {"tree2_lazy_active", false}};
                for (const ActiveModelEntry& e : active_models) {
                    if (!e.cplm_lex_receipt_sha256.empty()) {
                        cplm_obj.set("lex_receipt_sha256", e.cplm_lex_receipt_sha256);
                    }
                    if (e.cplm_richgate_active) {
                        cplm_obj.set("richgate_active", true);
                        cplm_obj.set("richgate_schema",
                                     e.cplm_richgate_schema.empty()
                                         ? std::string("contextual_richgate_6f_v1")
                                         : e.cplm_richgate_schema);
                    }
                    if (!e.cplm_richgate_sha256.empty()) {
                        cplm_obj.set("richgate_sha256", e.cplm_richgate_sha256);
                    }
                    if (e.cplm_tree2_draft_active) {
                        cplm_obj.set("tree2_draft_active", true);
                        cplm_obj.set("tree2_draft_schema",
                                     e.cplm_tree2_draft_schema.empty()
                                         ? std::string("cplm_tree2_draft_gate_2x16_v1")
                                         : e.cplm_tree2_draft_schema);
                    }
                    if (!e.cplm_tree2_draft_sha256.empty()) {
                        cplm_obj.set("tree2_draft_sha256", e.cplm_tree2_draft_sha256);
                    }
                    ApplyCplmTree2BudgetFields(
                        cplm_obj, e.cplm_tree2_budget_active,
                        e.cplm_tree2_budget_schema, e.cplm_tree2_budget_sha256);
                    ApplyCplmTree2LazyFields(
                        cplm_obj, e.cplm_tree2_lazy_active,
                        e.cplm_tree2_lazy_schema, e.cplm_tree2_lazy_sha256);
                }
                diag.set("cplm", std::move(cplm_obj));
            }
            if (has_any_kv_rotation) {
                const ActiveModelEntry& latest = active_models.back();
                diag.set("kv_rotation", json::Object{
                    {"support", latest.kv_rotation_support},
                    {"reason", latest.kv_rotation_reason}});
            }
            if (device_health && !active_models.empty()) {
                std::vector<std::string> inventory;
                for (const ActiveModelEntry& e : active_models) {
                    for (const std::string& d : e.gpu_devices) {
                        if (std::find(inventory.begin(), inventory.end(), d) == inventory.end()) {
                            inventory.push_back(d);
                        }
                    }
                }
                if (!inventory.empty()) {
                    json::Array dh_states;
                    for (const std::string& d : inventory) {
                        json::Object entry_obj;
                        if (lc::QueryValidatedDeviceHealthJson(*device_health, d, inventory, entry_obj)) {
                            dh_states.emplace_back(std::move(entry_obj));
                        }
                    }
                    if (!dh_states.empty()) {
                        diag.set("device_health_states", std::move(dh_states));
                    }
                }
            }
            if (last_prefix_checkpoint.present) {
                diag.set("last_prefix_checkpoint_event",
                         BuildPrefixCheckpointEventObject(
                             last_prefix_checkpoint.tokens,
                             last_prefix_checkpoint.elapsed_ms,
                             last_prefix_checkpoint.detail,
                             last_prefix_checkpoint.fields));
            }
            status.diagnostics = std::move(diag);
        }
        status.take_events = [dh = device_health, reg = kv_registry] {
            auto events = dh ? dh->DrainTelemetryEvents() : decltype(DrainKvEvents(*reg)){};
            if (reg) {
                auto kv_events = DrainKvEvents(*reg);
                events.insert(events.end(), std::make_move_iterator(kv_events.begin()),
                              std::make_move_iterator(kv_events.end()));
            }
            return events;
        };
        return status;
    }
};

// Copies the context and placement options into `lo` and validates them with
// the wrapper's pure validators (the same checks Load() runs).
Status ApplyBackendOptions(const LlamaCppBackendOptions& o, lc::LoadOptions& lo) {
    {
        llamacpp_detail::ChatTemplateEngine engine{};
        if (!llamacpp_detail::ParseChatTemplateEngine(o.chat_template_engine, engine)) {
            return Status(ErrorCode::invalid_argument, "unknown chat_template_engine '" + o.chat_template_engine +
                                                           "' (expected auto, jinja or legacy)");
        }
        llamacpp_detail::ToolCallFormat format{};
        if (!llamacpp_detail::ParseToolCallFormat(o.tool_call_format, format)) {
            return Status(ErrorCode::invalid_argument,
                          "unknown tool_call_format '" + o.tool_call_format + "' (expected auto or hermes)");
        }
        llamacpp_detail::ToolGrammarMode grammar{};
        if (!llamacpp_detail::ParseToolGrammarMode(o.tool_grammar, grammar)) {
            return Status(ErrorCode::invalid_argument,
                          "unknown tool_grammar '" + o.tool_grammar + "' (expected lazy, forced or off)");
        }
    }
    lo.n_ctx = o.context_length;
    lo.n_batch = o.batch_size;
    lo.n_ubatch = o.ubatch_size;
    lo.n_threads = o.threads;
    lo.devices = o.devices;
    lo.main_gpu = o.main_gpu;
    lo.tensor_split = o.tensor_split;
    lo.use_mlock = o.use_mlock;
    lo.use_mmap = o.use_mmap;
    lo.kv_unified = o.kv_unified;
    lo.prefix_cache = o.prefix_cache;
    lo.prefix_coalesce = o.prefix_coalesce;
    lo.enable_shared_prefix_gqa_cpu_hook = o.enable_shared_prefix_gqa_cpu_hook;
    lo.enable_cplm_q8_pointer_keys = o.enable_cplm_q8_pointer_keys;
    lo.enable_cplm_q8_projections = o.enable_cplm_q8_projections;
    lo.enable_wave15n_lazy_tree2 = o.enable_wave15n_lazy_tree2;
    lo.enable_fused_q4_cpu_moe_swiglu = o.enable_fused_q4_cpu_moe_swiglu;
    if (!std::isfinite(o.moe_adaptive_top_p) || o.moe_adaptive_top_p < 0.0F ||
        o.moe_adaptive_top_p > 1.0F) {
        return Status(ErrorCode::invalid_argument,
                      "moe_adaptive_top_p must be finite in [0.0, 1.0]");
    }
    if (o.moe_adaptive_max_k < 0 || o.moe_adaptive_max_k > 4) {
        return Status(ErrorCode::invalid_argument,
                      "moe_adaptive_max_k (" + std::to_string(o.moe_adaptive_max_k) +
                          ") must be in [0, 4]");
    }
    lo.moe_adaptive_top_p = o.moe_adaptive_top_p;
    lo.moe_adaptive_max_k = o.moe_adaptive_max_k;
    if (o.cpu_moe_down_encoding.empty() || o.cpu_moe_down_encoding == "auto") {
        lo.cpu_moe_down_encoding = lc::CpuMoeDownEncoding::kAuto;
    } else if (o.cpu_moe_down_encoding == "native") {
        lo.cpu_moe_down_encoding = lc::CpuMoeDownEncoding::kNative;
    } else if (o.cpu_moe_down_encoding == "already_had32_rotated") {
        lo.cpu_moe_down_encoding = lc::CpuMoeDownEncoding::kAlreadyHad32Rotated;
    } else if (o.cpu_moe_down_encoding == "b5_had32") {
        lo.cpu_moe_down_encoding = lc::CpuMoeDownEncoding::kB5Had32;
    } else {
        return Status(ErrorCode::invalid_argument,
                      "unknown cpu_moe_down_encoding '" + o.cpu_moe_down_encoding +
                          "' (expected auto, native, already_had32_rotated or b5_had32)");
    }
    lo.max_pending_requests = o.max_pending_requests;
    lo.max_pending_prompt_bytes = o.max_pending_prompt_bytes;
    lo.min_coalesce_prefix_tokens = o.min_coalesce_prefix_tokens;
    lo.max_followers_per_producer = o.max_followers_per_producer;
    lo.max_coalesce_wait_ms = o.max_coalesce_wait_ms;
    lo.n_slots = o.slots;
    lo.spec_type = o.spec_type;
    lo.spec_draft_max = o.spec_draft_max;
    lo.spec_verification_mode = o.spec_verification_mode;
    lo.cache_ram_mib = o.cache_ram_mib;
    lo.checkpoint_spacing_tokens = o.checkpoint_spacing_tokens;
    lo.checkpoint_dense_spacing_tokens = o.checkpoint_dense_spacing_tokens;
    lo.checkpoint_max_per_slot = o.checkpoint_max_per_slot;
    lo.moe_cache_mib = o.moe_cache_mib;
    lo.moe_cache_cpu_share = o.moe_cache_cpu_share;
    lo.mmproj_path = o.mmproj_path;
    lo.swa_kv_mode = o.swa_kv_mode;
    lo.default_foreground_itl_ms = o.default_foreground_itl_ms;
    lo.prefill_budget_busy = o.prefill_budget_busy;
    lo.preempt_max_requeue_count = o.preempt_max_requeue_count;
    lo.preempt_anti_starvation_cap = o.preempt_anti_starvation_cap;
    lo.spec_reactivation_cooldown_steps = o.spec_reactivation_cooldown_steps;
    lo.spec_batch_enabled = o.spec_batch_enabled;
    lo.spec_batch_max_slots = o.spec_batch_max_slots;
    lo.spec_batch_max_aggregate_draft_tokens = o.spec_batch_max_aggregate_draft_tokens;
    lo.embed_batch_tokens = o.embed_batch_tokens;
    lo.embed_max_sequences = o.embed_max_sequences;
    if (!lc::ParseWorkloadRole(o.workload_role, lo.workload_role)) {
        return Status(ErrorCode::invalid_argument,
                      "unknown workload_role '" + o.workload_role + "' (expected main_decode or auxiliary)");
    }
    if (!lc::ParseStreamPriority(o.main_stream_priority, lo.main_stream_priority)) {
        return Status(ErrorCode::invalid_argument,
                      "unknown main_stream_priority '" + o.main_stream_priority +
                          "' (expected default, high or low)");
    }
    if (!lc::ParseStreamPriority(o.aux_stream_priority, lo.aux_stream_priority)) {
        return Status(ErrorCode::invalid_argument,
                      "unknown aux_stream_priority '" + o.aux_stream_priority +
                          "' (expected default, high or low)");
    }
    lo.aux_gate.enabled = o.aux_gate_enabled;
    lo.aux_gate.max_aux_duty_cycle = o.max_aux_duty_cycle;
    lo.aux_gate.active_slice_max_tokens = o.aux_active_slice_tokens;
    lo.aux_gate.active_slice_max_sequences = o.aux_active_max_sequences;
    lo.aux_gate.max_decode_hold_ms = o.aux_max_decode_hold_ms;
    lo.startup_smoke_test = o.startup_smoke_test;
    lo.embed_max_total_tokens = o.embed_max_total_tokens;
    lo.embed_max_input_tokens = o.embed_max_input_tokens;
    if (o.graph_telemetry_sample_every == 0) {
        return Status(ErrorCode::invalid_argument, "graph_telemetry_sample_every must be >= 1");
    }
    lo.graph_telemetry_enabled = lc::ShouldInstallGraphCallback(o.telemetry_level);
    lo.graph_telemetry_sample_every = o.graph_telemetry_sample_every;
    lo.graph_telemetry_timings = o.graph_telemetry_timings;
    if (!lc::ParseSplitMode(o.split_mode, lo.split_mode)) {
        return Status(ErrorCode::invalid_argument,
                      "unknown split mode '" + o.split_mode + "' (expected none, layer or row)");
    }
    if (!lc::ParseFlashAttention(o.flash_attention, lo.flash_attn)) {
        return Status(ErrorCode::invalid_argument,
                      "unknown flash attention mode '" + o.flash_attention + "' (expected auto, on or off)");
    }
    if (Status kv_st = lc::ValidateKvPolicyOptions(
            o.kv_cache_type_k, o.kv_cache_type_v, o.kv_k_q4_allowed,
            lc::InferConfiguredKvDeviceKind(o.gpu_layers, o.devices), lo.type_k, lo.type_v, lo.flash_attn);
        !kv_st.ok()) {
        return kv_st;
    }
    if (lc::Status s = lc::ValidatePlacementOptions(lo); !s.ok()) {
        return ToStatus(s);
    }
    if (lc::Status s = lc::ValidateLoraAliasOptions(o.lora_aliases); !s.ok()) {
        return ToStatus(s);
    }
    if (lc::Status s = lc::ValidateContextOptions(lo); !s.ok()) {
        return ToStatus(s);
    }
    lc::SpecControllerConfig spec_cfg;
    std::string spec_err;
    if (!lc::BuildSpecControllerConfig(o, spec_cfg, spec_err)) {
        return Status(ErrorCode::invalid_argument, std::move(spec_err));
    }
    lo.spec_may_use_mtp = spec_cfg.MayUseMtp();
    lo.spec_may_use_p_min = spec_cfg.MayUsePMin();
    lo.spec_max_route_draft = spec_cfg.MaxPlannedDraft();
    lo.spec_mtp_route_draft = spec_cfg.MaxMtpRouteDraft();
    return Status::success();
}

bool IsGguf(const fs::path& p) {
    std::string ext = PathToUtf8(p.extension());
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return ext == ".gguf";
}

// Chat-template configuration of one loaded model, decided once in load_model (design 5.3).
// Immutable after construction of the model; read without a lock.
struct ChatTemplateConfig {
    llamacpp_detail::ChatTemplateEngine engine = llamacpp_detail::ChatTemplateEngine::kLegacy;
    bool use_jinja = false;     // DecideChatEngine for this model
    bool native_tools = false;  // LlamaCppBackendOptions::native_tools
    llamacpp_detail::ToolCallFormat tool_call_format = llamacpp_detail::ToolCallFormat::kAuto;
    llamacpp_detail::ToolGrammarMode tool_grammar = llamacpp_detail::ToolGrammarMode::kLazy;
    lc::ChatTemplateInfo info;    // filled when templates were initialised
    std::string override_source;  // chat_template_file contents ("" = the GGUF template)
};

// Template-plan extras for one generation (design 5.3 steps 6-7): the plan's grammar laziness,
// triggers, preserved tokens and prefill, the token ids rendered as special text, and the plan's
// stops. `output_transformed`: chunks pass through an adapter that may hold text back, so the
// backend's per-token telemetry stride must stay 1 (as for the reasoning splitter).
// `budget_close_through_grammar` (PlanBudgetMode::kEnforceThroughGrammar): the grammar is the plan's
// non-lazy grammar, so the resume after a reasoning-budget trip prefills it with grammar_prefill plus
// the re-fed reasoning and the closer instead of dropping the prefill (PlanBudgetResumePrefill), and
// `budget_end_tags` (PlanBudgetEndTags) are the plan's other end-of-reasoning markers the budget
// gate stops at. Empty otherwise. `token_track` (not owned; the template adapter's, null without
// one) receives every sampled token of the run before the budget gate, the budget closer's ids, and
// a discard of what a trip drops, so the adapter can feed the parser the ids of the bytes it
// delivers (SI #235); the copy made for the resumed run carries the same pointer.
struct ChatGenerationPlan {
    bool grammar_lazy = false;
    llamacpp_detail::ChatTokenTrack* token_track = nullptr;
    bool budget_close_through_grammar = false;
    llamacpp_detail::BudgetEndTags budget_end_tags;
    std::vector<std::string> trigger_patterns;
    std::vector<lc::Token> trigger_tokens;
    std::vector<std::string> preserved_tokens;
    std::vector<lc::Token> grammar_prefill;
    std::vector<lc::Token> render_special_tokens;
    std::vector<std::string> additional_stops;
    bool output_transformed = false;
};

// The id that keys tool-grammar preflight results (design 5.4): SHA-256 of the engine, the tool
// format and the effective template source's digest, so two formats never share a cached result.
std::string ChatFormatId(std::string_view engine, std::string_view format, std::string_view source_sha256) {
    std::string payload;
    payload.reserve(engine.size() + format.size() + source_sha256.size() + 2u);
    payload.append(engine);
    payload.push_back('\n');
    payload.append(format);
    payload.push_back('\n');
    payload.append(source_sha256);
    return detail::sha256_hex(payload);
}

class LlamaCppModel final : public BackendModel {
public:
    LlamaCppModel(ModelDescriptor desc, lc::LlamaCppBackend runtime, double load_ms, std::uint32_t slots,
                  std::shared_ptr<RuntimeState> runtime_state = nullptr, std::uint64_t runtime_model_id = 0,
                  std::vector<std::string> gpu_devices = {},
                  std::shared_ptr<lc::SpecController> spec_controller = nullptr,
                  lc::SpecModelCaps spec_caps = {}, ChatTemplateConfig chat_cfg = {},
                  std::optional<ModelOffloadSummary> offload = std::nullopt,
                  std::shared_ptr<lc::KvTelemetry> kv_telemetry = nullptr)
        : desc_(std::move(desc)),
          runtime_(std::move(runtime)),
          load_ns_(MsToNs(load_ms)),
          slots_(std::max<std::uint32_t>(1u, slots)),
          runtime_state_(std::move(runtime_state)),
          runtime_model_id_(runtime_model_id),
          chat_cfg_(std::move(chat_cfg)),
          tool_grammar_preflight_(llamacpp_detail::MakeLlamaCppToolGrammarCompiler(runtime_)),
          template_tool_preflight_(llamacpp_detail::MakeLlamaCppTemplateToolGrammarCompiler(runtime_)),
          gpu_devices_(std::move(gpu_devices)),
          spec_controller_(std::move(spec_controller)),
          spec_caps_(spec_caps),
          offload_(std::move(offload)),
          kv_telemetry_handle_(std::move(kv_telemetry)) {
        const std::string legacy_source =
            chat_cfg_.override_source.empty() ? runtime_.ChatTemplate() : chat_cfg_.override_source;
        chat_template_id_ = ChatFormatId(llamacpp_detail::ToString(chat_cfg_.engine), "sonder-hermes",
                                         detail::sha256_hex(legacy_source));
        template_tools_id_ = ChatFormatId("jinja", chat_cfg_.info.handler, chat_cfg_.info.source_sha256);
        if (spec_controller_) {
            const auto& sc = spec_controller_->config();
            const bool has_class_rule =
                std::any_of(sc.class_rules.begin(), sc.class_rules.end(), [](const auto& r) { return r.has_value(); });
            spec_controller_active_ = sc.auto_base || sc.base.mode != lc::SpecStrategy::kNone || sc.deterministic ||
                                      has_class_rule || !sc.routes.empty();
        }
        // The chat template is fixed once the model is loaded, so decide here
        // rather than under mutex_, which is held for a whole generation.
        // A named probe: GCC's -Wdangling-pointer flags an unnamed temporary here.
        const std::vector<lc::ChatTurn> probe{lc::ChatTurn{"user", "x"}};
        std::string ignored;
        native_chat_ = apply_legacy_template(probe, true, ignored).ok() || chat_cfg_.use_jinja;
        // Register external pointers only after every throwing constructor operation succeeds
        // so a failed ctor never leaves a dangling LlamaCppBackend* in active registries.
        bool dh_bound = false;
        if (runtime_state_ && !gpu_devices_.empty()) {
            if (auto dh = runtime_state_->DeviceHealth()) {
                lc::BindBackendDeviceHealth(&runtime_, std::move(dh), gpu_devices_);
                dh_bound = true;
            }
        }
        if (runtime_state_ && runtime_model_id_ != 0) {
            try {
                runtime_state_->BindRuntime(runtime_model_id_, &runtime_);
            } catch (...) {
                if (dh_bound) {
                    lc::UnbindBackendDeviceHealth(&runtime_);
                }
                throw;
            }
        }
    }

    ~LlamaCppModel() override {
        if (runtime_state_ && runtime_model_id_ != 0) {
            runtime_state_->UnbindRuntime(runtime_model_id_);
        }
        runtime_.Unload();
        runtime_.SetTelemetrySink({});
        lc::UnbindBackendDeviceHealth(&runtime_);
        if (runtime_state_ && runtime_model_id_ != 0) {
            runtime_state_->UnregisterModel(runtime_model_id_);
        }
    }

    [[nodiscard]] const ModelDescriptor& descriptor() const override { return desc_; }

    [[nodiscard]] std::optional<ModelOffloadSummary> offload_summary() const override { return offload_; }

    Status save_slot(std::int32_t slot_id, std::string_view root_dir, std::string_view slot_filename) override {
        return ToStatus(runtime_.SaveSlot(slot_id, root_dir, slot_filename));
    }

    Status restore_slot(std::int32_t slot_id, std::string_view root_dir, std::string_view slot_filename) override {
        return ToStatus(runtime_.RestoreSlot(slot_id, root_dir, slot_filename));
    }

    [[nodiscard]] std::optional<BackendModelFootprint> observed_footprint() const override {
        BackendModelFootprint fp{};
        const bool is_gpu = offload_ && offload_->gpu_layers > 0;
        const std::uint64_t bpt = kv_telemetry_handle_ ? kv_telemetry_handle_->BytesPerToken() : 0u;
        const std::uint64_t ctx = static_cast<std::uint64_t>(desc_.context_length);
        const std::uint64_t kv_bytes =
            (bpt == 0u || ctx == 0u)
                ? 0u
                : (bpt > std::numeric_limits<std::uint64_t>::max() / ctx
                       ? std::numeric_limits<std::uint64_t>::max()
                       : bpt * ctx);
        const auto moe_diag = runtime_.GetFusedQ4CpuMoeDiagnostics();
        const auto pq2_diag = runtime_.GetPq2RoutedCpuMoeDiagnostics();
        const auto cplm_diag = runtime_.GetCplmDiagnostics();
        const auto split = lc::ComputePartialOffloadWeightBytes(desc_.size_bytes, offload_);
        fp.ram_weights_bytes = split.ram_weights_bytes;
        fp.vram_weights_bytes = split.vram_weights_bytes;
        if (is_gpu) {
            fp.vram_kv_cache_bytes = kv_bytes;
        } else {
            fp.ram_kv_cache_bytes = kv_bytes;
        }
        const std::uint64_t base_workspace = ComputeObservedRamWorkspaceBytes(
            moe_diag.resident_bytes, pq2_diag.resident_bytes);
        fp.ram_workspace_bytes =
            (base_workspace > std::numeric_limits<std::uint64_t>::max() - cplm_diag.q8_projection_bytes)
                ? std::numeric_limits<std::uint64_t>::max()
                : (base_workspace + cplm_diag.q8_projection_bytes);
        return fp;
    }

    // tokenize/detokenize touch only the vocabulary, which is fixed at load and read-only afterwards
    // (llama.cpp's own server tokenizes on its HTTP threads while the decode loop runs). They take no
    // model lock: Session::run_request tokenizes a queued request before generate(), and waiting here
    // behind a running generation would put that request out of reach of its cancellation token.
    Result<std::vector<TokenId>> tokenize(std::string_view text) override {
        std::vector<lc::Token> tokens;
        if (lc::Status s = runtime_.Tokenize(text, /*add_special=*/true, tokens, /*parse_special=*/false); !s.ok()) {
            return ToStatus(s);
        }
        return tokens;
    }

    Result<std::string> detokenize(std::span<const TokenId> tokens) override {
        std::string text;
        if (lc::Status s = runtime_.Detokenize(tokens, text); !s.ok()) {
            return ToStatus(s);
        }
        return text;
    }

    static lc::PoolingType ToLcPooling(EmbedPoolingType pooling) noexcept {
        switch (pooling) {
            case EmbedPoolingType::unspecified: return lc::PoolingType::kUnspecified;
            case EmbedPoolingType::none: return lc::PoolingType::kNone;
            case EmbedPoolingType::mean: return lc::PoolingType::kMean;
            case EmbedPoolingType::cls: return lc::PoolingType::kCls;
            case EmbedPoolingType::last: return lc::PoolingType::kLast;
            case EmbedPoolingType::rank: return lc::PoolingType::kRank;
        }
        return lc::PoolingType::kUnspecified;
    }

    static EmbedPoolingType FromLcPooling(lc::PoolingType pooling) noexcept {
        switch (pooling) {
            case lc::PoolingType::kNone: return EmbedPoolingType::none;
            case lc::PoolingType::kMean: return EmbedPoolingType::mean;
            case lc::PoolingType::kCls: return EmbedPoolingType::cls;
            case lc::PoolingType::kLast: return EmbedPoolingType::last;
            case lc::PoolingType::kRank: return EmbedPoolingType::rank;
            case lc::PoolingType::kUnspecified:
            default: return EmbedPoolingType::unspecified;
        }
    }

    Result<EmbedResult> embed(const EmbedRequest& request, const CancellationToken& cancel) override {
        if (cancel.cancelled()) return Status(ErrorCode::cancelled, "cancelled before start");
        if (Status dh = check_device_health(); !dh.ok()) return dh;
        if (request.inputs.empty() && request.token_inputs.empty()) {
            return Status(ErrorCode::invalid_argument, "embed request inputs are empty");
        }
        if (!request.inputs.empty() && !request.token_inputs.empty()) {
            return Status(ErrorCode::invalid_argument, "embed request mixes text inputs and token inputs");
        }
        if (request.pooling_type == EmbedPoolingType::rank) {
            return Status(ErrorCode::invalid_argument,
                          "llamacpp backend does not support pooling_type 'rank' for dense embeddings");
        }
        std::unique_lock<lc::CancellableSharedMutex> lock;
        if (!lc::LockExclusiveCancellable(mutex_, lock, [&] { return cancel.cancelled(); })) {
            return Status(ErrorCode::cancelled, "cancelled while waiting for the model");
        }
        std::vector<std::vector<lc::Token>> tokenized;
        tokenized.reserve(request.inputs.size() + request.token_inputs.size());
        // Pre-tokenized inputs are evaluated exactly as given (no special tokens are added).
        for (const std::vector<TokenId>& ids : request.token_inputs) {
            if (ids.empty()) return Status(ErrorCode::invalid_argument, "embed token input is empty");
            tokenized.emplace_back(ids.begin(), ids.end());
        }
        for (const std::string& input : request.inputs) {
            if (cancel.cancelled()) return Status(ErrorCode::cancelled, "embedding cancelled");
            std::vector<lc::Token> toks;
            if (lc::Status s = runtime_.Tokenize(input, /*add_special=*/true, toks, /*parse_special=*/false); !s.ok()) {
                return ToStatus(s);
            }
            if (toks.empty()) {
                return Status(ErrorCode::invalid_argument, "embed input produced no tokens");
            }
            tokenized.push_back(std::move(toks));
        }
        lc::EmbedOptions emb_opts;
        emb_opts.normalize = request.normalize;
        emb_opts.dimensions = request.dimensions;
        emb_opts.pooling = ToLcPooling(request.pooling_type);
        lc::EmbedOutput emb_out;
        const lc::Status st =
            runtime_.Embed(tokenized, emb_opts, emb_out, [&] { return cancel.cancelled(); });
        if (!st.ok()) {
            if (cancel.cancelled()) return Status(ErrorCode::cancelled, "embedding cancelled");
            if (Status dh = check_device_health(); !dh.ok()) return dh;
            return ToStatus(st);
        }
        EmbedResult result;
        result.embeddings = std::move(emb_out.embeddings);
        result.prompt_tokens = static_cast<std::uint64_t>(emb_out.prompt_tokens);
        result.eval_ns = MsToNs(emb_out.eval_ms);
        result.dimensions = emb_out.dimensions;
        result.pooling_type = FromLcPooling(emb_out.pooling);
        result.encoding_format = request.encoding_format.empty() ? std::string("float") : request.encoding_format;
        result.model = desc_.name;
        return result;
    }

    Result<RerankResult> rerank(const RerankRequest& request, const CancellationToken& cancel) override {
        if (cancel.cancelled()) return Status(ErrorCode::cancelled, "cancelled before start");
        if (Status dh = check_device_health(); !dh.ok()) return dh;
        if (Status st = validate_rerank_request(request); !st.ok()) return st;
        std::unique_lock<lc::CancellableSharedMutex> lock;
        if (!lc::LockExclusiveCancellable(mutex_, lock, [&] { return cancel.cancelled(); })) {
            return Status(ErrorCode::cancelled, "cancelled while waiting for the model");
        }
        if (!runtime_.SupportsReranking()) {
            return Status(ErrorCode::unsupported,
                          "model '" + desc_.name + "' does not support reranking (RANK pooling is required)");
        }
        std::vector<std::vector<lc::Token>> tokenized_pairs;
        tokenized_pairs.reserve(request.documents.size());
        for (const std::string& doc : request.documents) {
            if (cancel.cancelled()) return Status(ErrorCode::cancelled, "reranking cancelled");
            std::vector<lc::Token> toks;
            if (lc::Status s = runtime_.FormatRerankPair(request.query, doc, toks); !s.ok()) {
                return ToStatus(s);
            }
            tokenized_pairs.push_back(std::move(toks));
        }
        lc::ScoreOutput score_out;
        const lc::Status st =
            runtime_.ScorePairs(tokenized_pairs, score_out, [&] { return cancel.cancelled(); });
        if (!st.ok()) {
            if (cancel.cancelled()) return Status(ErrorCode::cancelled, "reranking cancelled");
            if (Status dh = check_device_health(); !dh.ok()) return dh;
            return ToStatus(st);
        }
        if (score_out.scores.size() != request.documents.size()) {
            return Status(ErrorCode::backend_error, "llamacpp returned mismatched rerank score count");
        }
        RerankResult result;
        result.model = desc_.name;
        result.prompt_tokens = static_cast<std::uint64_t>(score_out.prompt_tokens);
        result.eval_ns = MsToNs(score_out.eval_ms);
        result.results.reserve(request.documents.size());
        for (std::size_t i = 0; i < request.documents.size(); ++i) {
            RerankItem item;
            item.index = i;
            item.relevance_score = score_out.scores[i];
            if (request.return_documents) {
                item.document = request.documents[i];
            }
            result.results.push_back(std::move(item));
        }
        finalize_rerank_items(result.results, request.top_n);
        return result;
    }

    Result<ScoreResult> score(const ScoreRequest& request, const CancellationToken& cancel) override {
        if (cancel.cancelled()) return Status(ErrorCode::cancelled, "cancelled before start");
        if (Status dh = check_device_health(); !dh.ok()) return dh;
        if (Status st = validate_score_request(request); !st.ok()) return st;
        std::unique_lock<lc::CancellableSharedMutex> lock;
        if (!lc::LockExclusiveCancellable(mutex_, lock, [&] { return cancel.cancelled(); })) {
            return Status(ErrorCode::cancelled, "cancelled while waiting for the model");
        }
        if (!runtime_.SupportsReranking()) {
            return Status(ErrorCode::unsupported,
                          "model '" + desc_.name + "' does not support pair scoring (RANK pooling is required)");
        }
        std::vector<std::vector<lc::Token>> tokenized_pairs;
        tokenized_pairs.reserve(request.pairs.size());
        for (const auto& pair : request.pairs) {
            if (cancel.cancelled()) return Status(ErrorCode::cancelled, "pair scoring cancelled");
            std::vector<lc::Token> toks;
            if (lc::Status s = runtime_.FormatRerankPair(pair.text_1, pair.text_2, toks); !s.ok()) {
                return ToStatus(s);
            }
            tokenized_pairs.push_back(std::move(toks));
        }
        lc::ScoreOutput score_out;
        const lc::Status st =
            runtime_.ScorePairs(tokenized_pairs, score_out, [&] { return cancel.cancelled(); });
        if (!st.ok()) {
            if (cancel.cancelled()) return Status(ErrorCode::cancelled, "pair scoring cancelled");
            if (Status dh = check_device_health(); !dh.ok()) return dh;
            return ToStatus(st);
        }
        if (score_out.scores.size() != request.pairs.size()) {
            return Status(ErrorCode::backend_error, "llamacpp returned mismatched pair score count");
        }
        ScoreResult result;
        result.model = desc_.name;
        result.prompt_tokens = static_cast<std::uint64_t>(score_out.prompt_tokens);
        result.eval_ns = MsToNs(score_out.eval_ms);
        result.scores.reserve(request.pairs.size());
        for (std::size_t i = 0; i < request.pairs.size(); ++i) {
            result.scores.push_back(ScoreItem{i, score_out.scores[i]});
        }
        return result;
    }

    Result<GenerateStats> generate(const GenerateRequest& request, const CancellationToken& cancel,
                                   const TokenCallback& on_chunk) override {
        if (Status dh = check_device_health(); !dh.ok()) return dh;
        if (Status v = validate(request.sampling); !v.ok()) return v;
        // The llama.cpp context size is fixed at load (ModelLoadOptions::context_length).
        // A smaller num_ctx is honoured by the engine's scheduling limit; a larger one
        // cannot be served without reloading.
        if (request.sampling.num_ctx > 0 && desc_.context_length > 0 &&
            static_cast<std::uint64_t>(request.sampling.num_ctx) > desc_.context_length) {
            return Status(ErrorCode::invalid_argument,
                          "num_ctx " + std::to_string(request.sampling.num_ctx) +
                              " exceeds the loaded llama.cpp context (" + std::to_string(desc_.context_length) +
                              "); reload with a larger context_length");
        }
        // When n_slots > 1 and no atomic checkpoint exchange is requested,
        // take a shared_lock so concurrent HTTP requests enter Generate()
        // simultaneously and are packed by the backend's continuous-batching
        // worker loop. Keep unique_lock for n_slots == 1 or atomic checkpoints.
        const bool concurrent_batch = (slots_ > 1u) && (request.checkpoint == nullptr);
        std::shared_lock<lc::CancellableSharedMutex> shared_guard;
        std::unique_lock<lc::CancellableSharedMutex> exclusive_guard;
        if (!acquire_model_lock(concurrent_batch, shared_guard, exclusive_guard, cancel)) {
            return Status(ErrorCode::cancelled, "cancelled while waiting for the model");
        }
        std::vector<lc::Token> prompt_tokens;
        if (request.fim.has_value()) {
            // Fill-in-the-middle: the control tokens go in by id and every request text is
            // tokenized as plain text, so request text cannot inject a control token.
            auto fim_tokens = fim_prompt_tokens(*request.fim);
            if (!fim_tokens.ok()) return fim_tokens.status();
            prompt_tokens = std::move(fim_tokens).value();
        } else if (lc::Status s =
                       runtime_.Tokenize(request.prompt, /*add_special=*/true, prompt_tokens, /*parse_special=*/false);
                   !s.ok()) {
            return ToStatus(s);
        }
        return run_tokens(std::move(prompt_tokens), request.sampling, cancel, on_chunk, request.session_key,
                          request.grammar, /*separate_reasoning=*/false, request.checkpoint, {}, {}, {},
                          request.priority_class, request.target_ttft_ms, request.target_itl_ms,
                          request.enable_stage_profiling, request.on_safe_point, request.suspended_state,
                          request.execution_resume, request.priority_rank, request.allow_preempt_spill,
                          /*start_in_thinking=*/false, /*llguidance_json_schema=*/{},
                          lc::ClassifyGenerateRequest(request), request.telemetry_top_k,
                          request.telemetry_candidates_stride, request.telemetry_candidates_max_events,
                          request.telemetry_capture_text, /*reasoning_budget=*/nullptr,
                          /*budget_start_in_thinking=*/false, request.requeue_count, /*chat_gen=*/nullptr,
                          request.request_id, request.no_cache_retain, request.cache_scope);
    }

    // Chat (design wf/si-design-chat-templates-2026-11-29.md 5.3). The route is chosen per request
    // (llamacpp_detail::SelectChatRoute): the legacy llama_chat_apply_template render, the model's
    // own Jinja template through the seam, or the legacy render with SI's Hermes tool format
    // handled in the backend. Template scaffolding is tokenized with parse_special=true while
    // untrusted message content is strictly tokenized with parse_special=false (G0028) on every
    // route. With the default options (engine legacy, native_tools off) every request takes the
    // legacy route, except that a template llama.cpp's built-in matcher cannot match makes the
    // load-time fallback (see the load path) choose the Jinja engine, even if legacy was set
    // explicitly; "legacy" does not force legacy-only rendering.
    Result<GenerateStats> chat(const ChatRequest& request, const CancellationToken& cancel,
                               const TokenCallback& on_chunk) override {
        if (Status dh = check_device_health(); !dh.ok()) return dh;
        if (Status v = validate_chat_messages(request.messages); !v.ok()) return v;
        if (Status v = validate(request.sampling); !v.ok()) return v;
        if (request.sampling.num_ctx > 0 && desc_.context_length > 0 &&
            static_cast<std::uint64_t>(request.sampling.num_ctx) > desc_.context_length) {
            return Status(ErrorCode::invalid_argument,
                          "num_ctx " + std::to_string(request.sampling.num_ctx) +
                              " exceeds the loaded llama.cpp context (" + std::to_string(desc_.context_length) +
                              "); reload with a larger context_length");
        }
        llamacpp_detail::ChatRouteInputs in;
        in.native_tools = chat_cfg_.native_tools;
        in.use_jinja = chat_cfg_.use_jinja;
        in.tool_call_format = chat_cfg_.tool_call_format;
        in.template_supports_tools = chat_cfg_.info.supports_tools;
        switch (llamacpp_detail::SelectChatRoute(in, request)) {
            case llamacpp_detail::ChatRoute::kJinja: return chat_jinja(request, cancel, on_chunk);
            case llamacpp_detail::ChatRoute::kHermes: return chat_hermes(request, cancel, on_chunk);
            case llamacpp_detail::ChatRoute::kLegacy: break;
        }
        return chat_legacy(request, cancel, on_chunk, /*run_preflight=*/true);
    }

private:
    // The prompt tokens of a FIM request (llamacpp_detail::AssembleFimPrompt over this model's
    // vocabulary). invalid_argument "model has no FIM tokens" when the vocabulary lacks them.
    Result<std::vector<lc::Token>> fim_prompt_tokens(const FimPrompt& fim) const {
        const lc::FimTokens t = runtime_.GetFimTokens();
        llamacpp_detail::FimVocab vocab;
        vocab.pre = t.pre;
        vocab.suf = t.suf;
        vocab.mid = t.mid;
        vocab.rep = t.rep;
        vocab.sep = t.sep;
        vocab.bos = t.bos;
        vocab.add_bos = t.add_bos;
        return llamacpp_detail::AssembleFimPrompt(
            vocab, fim, [this](std::string_view text, std::vector<std::int32_t>& out) {
                return ToStatus(runtime_.Tokenize(text, /*add_special=*/false, out, /*parse_special=*/false));
            });
    }

    // The legacy render: the effective template (chat_template_file when set, else the GGUF's)
    // through llama.cpp's built-in matcher.
    lc::Status apply_legacy_template(const std::vector<lc::ChatTurn>& turns, bool add_assistant,
                                     std::string& out) const {
        if (!chat_cfg_.override_source.empty()) {
            return lc::LlamaCppBackend::FormatChat(chat_cfg_.override_source, turns, add_assistant, out);
        }
        return runtime_.ApplyChatTemplate(turns, add_assistant, out);
    }

    void count_chat(RuntimeState::ChatEvent ev, std::uint64_t n = 1) const {
        if (runtime_state_ && n > 0) runtime_state_->CountChatEvent(ev, n);
    }

    // Native tools only: preflight with the strict-schema rule (design 5.4). Fills `tools` with the
    // tools to render (offending non-strict schemas relaxed).
    Status preflight_native_tools(const ChatRequest& request, llamacpp_detail::ToolGrammarPreflight& preflight,
                                  const std::string& format_id, std::vector<ToolDefinition>& tools) {
        tools = request.tools;
        if (!llamacpp_detail::ToolsActive(request)) return Status::success();
        const auto result = preflight.Preflight(format_id, request.tools);
        llamacpp_detail::NativeToolPolicyResult policy =
            llamacpp_detail::ApplyNativeToolSchemaPolicy(request.tools, result);
        if (!policy.status.ok()) return policy.status;
        count_chat(RuntimeState::ChatEvent::kRelaxedSchema, policy.relaxed);
        tools = std::move(policy.tools);
        return Status::success();
    }

    // Native tools in SI's Hermes format ("sonder-hermes", design 5.3): the prompt the HTTP
    // handlers used to inject (byte-identical), SI's forced GBNF for tool_choice required / named
    // unless the caller supplied a grammar, the legacy render, and ToolCallStreamParser on the
    // visible output (the legacy ThinkingStreamSplitter still splits reasoning first).
    Result<GenerateStats> chat_hermes(const ChatRequest& request, const CancellationToken& cancel,
                                      const TokenCallback& on_chunk) {
        std::vector<ToolDefinition> tools;
        if (Status s = preflight_native_tools(request, tool_grammar_preflight_, chat_template_id_, tools); !s.ok()) {
            return s;
        }
        ChatRequest hermes = request;
        hermes.messages = llamacpp_detail::InjectHermesToolPrompt(request.messages, tools, request.tool_choice,
                                                                  request.parallel_tool_calls);
        hermes.tools = tools;
        if (hermes.grammar.empty() && request.tool_choice.has_value() &&
            (request.tool_choice->mode == ToolChoiceMode::required ||
             request.tool_choice->mode == ToolChoiceMode::function)) {
            auto gbnf = server::detail::build_tool_call_gbnf(tools, *request.tool_choice);
            if (!gbnf.ok()) return gbnf.status();
            hermes.grammar = std::move(gbnf).value();
        }
        llamacpp_detail::HermesChunkAdapter adapter(request.request_id, request.parallel_tool_calls.value_or(true),
                                                    on_chunk);
        const TokenCallback wrapped = [&adapter](const TokenChunk& chunk) { return adapter.OnChunk(chunk); };
        auto result = chat_legacy(hermes, cancel, wrapped, /*run_preflight=*/false);
        if (!result.ok()) return result;
        GenerateStats stats = std::move(result.value());
        if (stats.stop_reason != StopReason::callback && stats.stop_reason != StopReason::suspended &&
            !adapter.stopped()) {
            if (!adapter.Flush()) stats.stop_reason = StopReason::callback;
        }
        stats.chunks = adapter.chunks();
        if (adapter.saw_tool_call() && (stats.stop_reason == StopReason::end_of_sequence ||
                                        stats.stop_reason == StopReason::stop_sequence)) {
            stats.stop_reason = StopReason::tool_calls;
        }
        return stats;
    }

    // Strict check that the non-lazy `grammar`, built from its root, accepts `tokens` in order (no
    // rebuild on rejection, unlike a SamplingParams::grammar_prefill). Accept-only
    // (ProbeGrammarAccepts): no vocab mask; one grammar build plus one accept per token, run once per
    // budgeted request and once per budget trip, never per generated token.
    bool grammar_accepts_tokens(const std::string& grammar, std::span<const lc::Token> tokens) const {
        lc::SamplingParams probe;
        probe.grammar = grammar;
        return runtime_.ProbeGrammarAccepts(probe, tokens).ok();
    }

    // The model's own template through the seam (design 5.3 jinja path). A PlanChat failure falls
    // back to sonder-hermes (active tools) or to the legacy render (no active tools), counted.
    Result<GenerateStats> chat_jinja(const ChatRequest& request, const CancellationToken& cancel,
                                     const TokenCallback& on_chunk) {
        const bool tools_active = llamacpp_detail::ToolsActive(request);
        std::vector<ToolDefinition> tools;
        if (chat_cfg_.native_tools) {
            if (Status s = preflight_native_tools(request, template_tool_preflight_, template_tools_id_, tools);
                !s.ok()) {
                return s;
            }
        }
        std::string llg_schema;
        if (lc::LlguidanceAvailable()) {
            auto llg = llamacpp_detail::LlguidanceSchemaForResponseFormat(request.response_format_type,
                                                                          request.response_format_schema);
            if (!llg.ok()) return llg.status();
            llg_schema = std::move(llg.value());
        }
        const bool concurrent_batch = (slots_ > 1u);
        std::shared_lock<lc::CancellableSharedMutex> shared_guard;
        std::unique_lock<lc::CancellableSharedMutex> exclusive_guard;
        if (!acquire_model_lock(concurrent_batch, shared_guard, exclusive_guard, cancel)) {
            return Status(ErrorCode::cancelled, "cancelled while waiting for the model");
        }
        llamacpp_detail::JinjaChatPrompt prompt = llamacpp_detail::BuildJinjaChatPrompt(
            request, tools, chat_cfg_.tool_grammar,
            [this](const lc::ChatFmtRequest& fmt, lc::ChatFmtPlan& plan, std::unique_ptr<lc::ChatFmtStream>& stream) {
                return runtime_.PlanChat(fmt, plan, stream);
            });
        if (!prompt.status.ok()) {
            if (!prompt.plan_failed) return prompt.status;
            count_chat(RuntimeState::ChatEvent::kTemplateFallback);
            if (shared_guard.owns_lock()) shared_guard.unlock();
            if (exclusive_guard.owns_lock()) exclusive_guard.unlock();
            if (tools_active && chat_cfg_.native_tools) return chat_hermes(request, cancel, on_chunk);
            return chat_legacy(request, cancel, on_chunk, /*run_preflight=*/!chat_cfg_.native_tools);
        }
        count_chat(RuntimeState::ChatEvent::kJinjaRequest);

        // Reasoning budget: the existing controller, fed a prompt that really ends inside <think>
        // when the template opened it. Dropped (counted) where it cannot be enforced: multimodal
        // prompts (as on the legacy path), a plan whose reasoning syntax is not <think>/</think>,
        // and a forced (non-lazy) template grammar that rejects the budget closer. A forced grammar
        // that accepts it keeps the budget: the closer is fed through the grammar and the gate also
        // stops at the plan's other end tags (SetUpPlanReasoningBudget, kEnforceThroughGrammar).
        std::optional<llamacpp_detail::ResolvedReasoningBudget> reasoning_budget =
            llamacpp_detail::ResolveReasoningBudget(request);
        if (!prompt.media_blobs.empty() || !prompt.media_prompt_parts.empty()) reasoning_budget.reset();
        const llamacpp_detail::ChatGrammarChoice grammar_choice =
            llamacpp_detail::ChooseChatGrammar(request, prompt.plan);
        const bool plan_grammar_used = grammar_choice.use_plan_grammar;
        llamacpp_detail::PlanBudgetSetup budget_setup;
        if (reasoning_budget) {
            llamacpp_detail::PlanBudgetHooks budget_hooks;
            budget_hooks.tokenize = [this](std::string_view text, bool parse_special, std::vector<lc::Token>& out) {
                return ToStatus(runtime_.Tokenize(text, /*add_special=*/false, out, parse_special));
            };
            budget_hooks.grammar_accepts = [this, &prompt](const std::vector<lc::Token>& tokens) {
                return grammar_accepts_tokens(prompt.plan.grammar, tokens);
            };
            budget_setup = llamacpp_detail::SetUpPlanReasoningBudget(prompt.plan, plan_grammar_used,
                                                                    reasoning_budget->message, budget_hooks);
            if (!budget_setup.status.ok()) return budget_setup.status;
            if (budget_setup.mode == llamacpp_detail::PlanBudgetMode::kDrop) {
                reasoning_budget.reset();
                count_chat(RuntimeState::ChatEvent::kBudgetDropped);
            }
        }
        const bool budget_through_grammar =
            reasoning_budget && budget_setup.mode == llamacpp_detail::PlanBudgetMode::kEnforceThroughGrammar;
        bool budget_closed_in_prompt = false;
        if (reasoning_budget && reasoning_budget->tokens == 0) {
            budget_closed_in_prompt = llamacpp_detail::ApplyBudgetZeroClose(prompt.segments, reasoning_budget->message);
        }
        const bool prompt_in_thinking = llamacpp_detail::PromptEndsInsideThink(prompt.segments);
        std::vector<lc::Token> prompt_tokens;
        const Status tok_status = tokenize_chat_segments(
            prompt.segments,
            [&](std::string_view piece, bool add_special, bool parse_special, std::vector<TokenId>& out) -> Status {
                return ToStatus(runtime_.Tokenize(piece, add_special, out, parse_special));
            },
            prompt_tokens);
        if (!tok_status.ok()) return tok_status;

        // Grammar ownership (design 5.4, ChooseChatGrammar).
        ChatGenerationPlan gen;
        std::string grammar = request.grammar;
        if (plan_grammar_used) {
            grammar = prompt.plan.grammar;
            gen.grammar_lazy = prompt.plan.grammar_lazy;
            gen.trigger_patterns = prompt.plan.trigger_patterns;
            gen.trigger_tokens = prompt.plan.trigger_tokens;
            gen.preserved_tokens = prompt.plan.preserved_tokens;
            gen.grammar_prefill = prompt.plan.grammar_prefill;
            if (budget_through_grammar) {
                gen.budget_close_through_grammar = true;
                gen.budget_end_tags = std::move(budget_setup.end_tags);
                // Budget 0: the prompt already carries the closer, so the grammar must have seen it.
                if (budget_closed_in_prompt) {
                    gen.grammar_prefill = llamacpp_detail::CarryGrammarPrefill(prompt.plan.grammar_prefill,
                                                                               budget_setup.closer);
                }
            }
        }
        if (grammar_choice.clear_llguidance_schema) llg_schema.clear();
        gen.render_special_tokens = prompt.plan.preserved_token_ids;
        gen.additional_stops = prompt.plan.additional_stops;

        // Output: the template parser when tool calls must be parsed or reasoning split; a caller
        // that asked for neither gets the raw text, as on the legacy path.
        const bool parse_output = tools_active || request.separate_reasoning;
        std::optional<llamacpp_detail::ChatStreamChunkAdapter> adapter;
        TokenCallback deliver_to = on_chunk;
        if (parse_output && prompt.stream) {
            gen.output_transformed = true;
            adapter.emplace(std::move(prompt.stream), request.request_id, on_chunk);
            // The adapter stays in place (never moved) until run_tokens returns.
            gen.token_track = &adapter->token_track();
            deliver_to = [&adapter](const TokenChunk& chunk) { return adapter->OnChunk(chunk); };
        }
        auto result = run_tokens(std::move(prompt_tokens), request.sampling, cancel, deliver_to, request.session_key,
                                 grammar, /*separate_reasoning=*/false, /*checkpoint=*/nullptr,
                                 std::move(prompt.media_blobs), {}, std::move(prompt.media_prompt_parts),
                                 request.priority_class, request.target_ttft_ms, request.target_itl_ms,
                                 request.enable_stage_profiling, {}, nullptr, nullptr, request.priority_rank,
                                 // Chat has no resume path yet: never spill.
                                 /*allow_preempt_spill=*/false, /*start_in_thinking=*/false, std::move(llg_schema),
                                 lc::ClassifyChatRequest(request), request.telemetry_top_k,
                                 request.telemetry_candidates_stride, request.telemetry_candidates_max_events,
                                 request.telemetry_capture_text, reasoning_budget ? &*reasoning_budget : nullptr,
                                 prompt_in_thinking, request.requeue_count, &gen, request.request_id,
                                 request.no_cache_retain, request.cache_scope);
        if (!result.ok() || !adapter) return result;
        GenerateStats stats = std::move(result.value());
        if (stats.stop_reason != StopReason::callback && stats.stop_reason != StopReason::suspended &&
            !adapter->stopped()) {
            if (!adapter->Finish()) stats.stop_reason = StopReason::callback;
            if (adapter->parse_fallback()) count_chat(RuntimeState::ChatEvent::kParseFallback);
            if (adapter->stream_loss()) count_chat(RuntimeState::ChatEvent::kStreamLoss);
        }
        // Whatever ended the request (Finish, a callback stop, a suspension, the adapter's own
        // downstream stop): text the parser already got without ids is a loss either way.
        if (adapter->token_id_loss()) count_chat(RuntimeState::ChatEvent::kTokenIdLoss);
        stats.chunks = adapter->chunks();
        if (adapter->saw_tool_call() && (stats.stop_reason == StopReason::end_of_sequence ||
                                         stats.stop_reason == StopReason::stop_sequence)) {
            stats.stop_reason = StopReason::tool_calls;
        }
        return stats;
    }

    // The pre-template chat path, unchanged: llama_chat_apply_template, or the generic
    // BackendModel::chat() prompt for a model without a usable template. `run_preflight` runs the
    // Hermes tool-grammar preflight for active tools (callers that already preflighted pass false).
    Result<GenerateStats> chat_legacy(const ChatRequest& request, const CancellationToken& cancel,
                                      const TokenCallback& on_chunk, bool run_preflight) {
        if (run_preflight && !request.tools.empty() &&
            !(request.tool_choice.has_value() && request.tool_choice->mode == ToolChoiceMode::none)) {
            const auto preflight = tool_grammar_preflight_.Preflight(chat_template_id_, request.tools);
            if (!preflight.ok) {
                return preflight.to_status();
            }
        }
        // Optional llguidance JSON-Schema path (SONDER_WITH_LLGUIDANCE). Computed before any
        // chat-template fallback so template-less models never drop the schema constraint onto
        // BackendModel::chat() -> generate(). With the option OFF, llg_schema stays empty.
        std::string llg_schema;
        if (lc::LlguidanceAvailable()) {
            auto llg = llamacpp_detail::LlguidanceSchemaForResponseFormat(request.response_format_type,
                                                                          request.response_format_schema);
            if (!llg.ok()) return llg.status();
            llg_schema = std::move(llg.value());
        }
        const bool concurrent_batch = (slots_ > 1u);
        std::shared_lock<lc::CancellableSharedMutex> shared_guard;
        std::unique_lock<lc::CancellableSharedMutex> exclusive_guard;
        if (!acquire_model_lock(concurrent_batch, shared_guard, exclusive_guard, cancel)) {
            return Status(ErrorCode::cancelled, "cancelled while waiting for the model");
        }
        llamacpp_detail::DirectChatPromptPlan plan = llamacpp_detail::BuildDirectChatPromptPlan(
            request,
            [&](const std::vector<lc::ChatTurn>& turns, bool add_assistant) -> Result<std::string> {
                std::string rendered;
                const lc::Status s = apply_legacy_template(turns, add_assistant, rendered);
                if (!s.ok()) return ToStatus(s);
                return rendered;
            });
        if (!plan.status.ok()) {
            if (plan.template_unsupported) {
                if (!plan.media_blobs.empty()) {
                    if (shared_guard.owns_lock()) shared_guard.unlock();
                    if (exclusive_guard.owns_lock()) exclusive_guard.unlock();
                    return Status(ErrorCode::invalid_argument,
                                  "multimodal chat requires a model with a chat template");
                }
                if (!llg_schema.empty()) {
                    std::vector<lc::Token> fallback_tokens;
                    const std::string prompt = format_chat_prompt(request.messages);
                    if (lc::Status s = runtime_.Tokenize(prompt, /*add_special=*/true, fallback_tokens,
                                                         /*parse_special=*/false);
                        !s.ok()) {
                        return ToStatus(s);
                    }
                    return run_tokens(std::move(fallback_tokens), request.sampling, cancel, on_chunk,
                                      request.session_key, request.grammar, /*separate_reasoning=*/false,
                                      /*checkpoint=*/nullptr, {}, {}, {}, request.priority_class,
                                      request.target_ttft_ms, request.target_itl_ms,
                                      request.enable_stage_profiling, {}, nullptr, nullptr,
                                      // Chat has no resume path yet: never spill.
                                      request.priority_rank, /*allow_preempt_spill=*/false,
                                      /*start_in_thinking=*/false, std::move(llg_schema),
                                      lc::ClassifyChatRequest(request), request.telemetry_top_k,
                                      request.telemetry_candidates_stride, request.telemetry_candidates_max_events,
                                      request.telemetry_capture_text, /*reasoning_budget=*/nullptr,
                                      /*budget_start_in_thinking=*/false, request.requeue_count,
                                      /*chat_gen=*/nullptr, request.request_id, request.no_cache_retain,
                                      request.cache_scope);
                }
                if (shared_guard.owns_lock()) shared_guard.unlock();
                if (exclusive_guard.owns_lock()) exclusive_guard.unlock();
                return BackendModel::chat(request, cancel, on_chunk);
            }
            return plan.status;
        }
        // Reasoning budget (reasoning_budget_tokens, enable_thinking=false or
        // reasoning_effort). Unset = nullopt = today's behaviour. Not applied to
        // multimodal prompts: their prompt parts are evaluated in one piece and
        // cannot be extended after a mid-generation stop.
        std::optional<llamacpp_detail::ResolvedReasoningBudget> reasoning_budget =
            llamacpp_detail::ResolveReasoningBudget(request);
        if (!plan.media_blobs.empty() || !plan.media_prompt_parts.empty()) reasoning_budget.reset();
        if (reasoning_budget && llamacpp_detail::BudgetMessageContainsCloseTag(reasoning_budget->message)) {
            return Status(ErrorCode::invalid_argument, "reasoning_budget_message must not contain </think>");
        }
        if (reasoning_budget && reasoning_budget->tokens == 0) {
            // The generation prompt already opened <think>: close it up front.
            llamacpp_detail::ApplyBudgetZeroClose(plan.segments, reasoning_budget->message);
        }
        const bool prompt_in_thinking = llamacpp_detail::PromptEndsInsideThink(plan.segments);
        std::vector<lc::Token> prompt_tokens;
        const Status tok_status = tokenize_chat_segments(
            plan.segments,
            [&](std::string_view piece, bool add_special, bool parse_special, std::vector<TokenId>& out) -> Status {
                return ToStatus(runtime_.Tokenize(piece, add_special, out, parse_special));
            },
            prompt_tokens);
        if (!tok_status.ok()) return tok_status;
        return run_tokens(std::move(prompt_tokens), request.sampling, cancel, on_chunk, request.session_key,
                          request.grammar, request.separate_reasoning, /*checkpoint=*/nullptr,
                          std::move(plan.media_blobs), {}, std::move(plan.media_prompt_parts),
                          request.priority_class, request.target_ttft_ms, request.target_itl_ms,
                          request.enable_stage_profiling, {}, nullptr, nullptr, request.priority_rank,
                          // Chat has no resume path yet: never spill.
                          /*allow_preempt_spill=*/false, request.separate_reasoning && prompt_in_thinking,
                          std::move(llg_schema), lc::ClassifyChatRequest(request), request.telemetry_top_k,
                          request.telemetry_candidates_stride, request.telemetry_candidates_max_events,
                          request.telemetry_capture_text, reasoning_budget ? &*reasoning_budget : nullptr,
                          prompt_in_thinking, request.requeue_count, /*chat_gen=*/nullptr, request.request_id,
                          request.no_cache_retain, request.cache_scope);
    }

public:
    [[nodiscard]] bool has_native_chat() const override { return native_chat_; }

    Result<RecurrentStateSnapshot> capture_recurrent_state(std::uint64_t token_position) override {
        if (Status dh = check_device_health(); !dh.ok()) return dh;
        if (token_position == 0) {
            return Status(ErrorCode::invalid_argument, "recurrent checkpoint token_position must be > 0");
        }
        std::unique_lock<lc::CancellableSharedMutex> lock(mutex_);
        RecurrentStateSnapshot snapshot;
        snapshot.token_position = token_position;
        if (lc::Status s = runtime_.CaptureSequenceState(snapshot.bytes, kMaxRecurrentCheckpointBytes); !s.ok()) {
            return ToStatus(s);
        }
        return snapshot;
    }

    Status restore_recurrent_state(std::span<const std::uint8_t> bytes) override {
        if (Status dh = check_device_health(); !dh.ok()) return dh;
        if (bytes.empty()) {
            return Status(ErrorCode::invalid_argument, "recurrent checkpoint snapshot is empty");
        }
        if (bytes.size() > kMaxRecurrentCheckpointBytes) {
            return Status(ErrorCode::invalid_argument,
                          "recurrent checkpoint snapshot exceeds kMaxRecurrentCheckpointBytes");
        }
        std::unique_lock<lc::CancellableSharedMutex> lock(mutex_);
        return ToStatus(runtime_.RestoreSequenceState(bytes, kMaxRecurrentCheckpointBytes));
    }

    Result<std::vector<std::uint8_t>> capture_execution_state(std::uint64_t token_position,
                                                              std::size_t max_bytes) override {
        (void)token_position;
        if (Status dh = check_device_health(); !dh.ok()) return dh;
        const std::size_t cap = std::min(max_bytes, kMaxRecurrentCheckpointBytes);
        if (cap == 0) {
            return Status(ErrorCode::invalid_argument, "execution state max_bytes must be > 0");
        }
        std::unique_lock<lc::CancellableSharedMutex> lock(mutex_);
        std::vector<std::uint8_t> bytes;
        if (lc::Status s = runtime_.CaptureSequenceState(bytes, cap); !s.ok()) {
            return ToStatus(s);
        }
        return bytes;
    }

    Status restore_execution_state(std::span<const std::uint8_t> bytes, std::uint64_t token_position) override {
        (void)token_position;
        if (Status dh = check_device_health(); !dh.ok()) return dh;
        if (bytes.empty()) {
            return Status(ErrorCode::invalid_argument, "execution state snapshot is empty");
        }
        if (bytes.size() > kMaxRecurrentCheckpointBytes) {
            return Status(ErrorCode::invalid_argument,
                          "execution state snapshot exceeds kMaxRecurrentCheckpointBytes");
        }
        std::unique_lock<lc::CancellableSharedMutex> lock(mutex_);
        return ToStatus(runtime_.RestoreSequenceState(bytes, kMaxRecurrentCheckpointBytes));
    }

private:
    // Caller holds mutex_. Prompt tokens are already produced across the
    // trusted/untrusted tokenization boundary.
    Result<GenerateStats> run_tokens(std::vector<lc::Token> prompt_tokens, const SamplingConfig& sampling,
                                     const CancellationToken& cancel, const TokenCallback& on_chunk,
                                     std::string_view session_key = {}, std::string_view grammar = {},
                                     bool separate_reasoning = false,
                                     RecurrentCheckpointExchange* checkpoint = nullptr,
                                     std::vector<std::vector<std::uint8_t>> media_blobs = {},
                                     std::string media_prompt_text = {},
                                     std::vector<lc::GenerateRequest::MediaPromptPart> media_prompt_parts = {},
                                     std::optional<RequestPriority> priority_class = std::nullopt,
                                     std::optional<double> target_ttft_ms = std::nullopt,
                                     std::optional<double> target_itl_ms = std::nullopt,
                                     bool enable_stage_profiling = false,
                                     const SuspendSafePointCallback& on_safe_point = {},
                                     SuspendedExecutionState* suspended_state = nullptr,
                                     const ExecutionResumeState* execution_resume = nullptr,
                                     int priority_rank = 0, bool allow_preempt_spill = false,
                                     bool start_in_thinking = false, std::string llguidance_json_schema = {},
                                     lc::SpecTaskClass spec_task = lc::SpecTaskClass::kChat,
                                     std::int32_t telemetry_top_k = 0,
                                     std::uint32_t telemetry_candidates_stride = 1,
                                     std::uint32_t telemetry_candidates_max_events = 0,
                                     bool telemetry_capture_text = false,
                                     const llamacpp_detail::ResolvedReasoningBudget* reasoning_budget = nullptr,
                                     bool budget_start_in_thinking = false,
                                     std::uint32_t requeue_count = 0,
                                     const ChatGenerationPlan* chat_gen = nullptr,
                                     std::string_view owner_tag = {},
                                     bool no_cache_retain = false,
                                     std::string_view cache_scope = {}) {
        if (cancel.cancelled()) return Status(ErrorCode::cancelled, "cancelled before start");

        lc::GenerateRequest req;
        req.prompt = std::move(prompt_tokens);
        if (req.prompt.empty()) return Status(ErrorCode::invalid_argument, "prompt produced no tokens");
        if (lc::Status s = lc::ValidateStopSequences(sampling.stop); !s.ok()) return ToStatus(s);
        lc::SpecDecision spec_decision;
        if (spec_controller_ && spec_controller_active_) {
            lc::SpecRequestContext sctx;
            sctx.route = desc_.name;
            sctx.task = spec_task;
            sctx.caps = spec_caps_;
            spec_decision = spec_controller_->Decide(sctx);
            lc::ApplySpecDecisionToRequest(spec_decision, req);
        }
        req.max_new_tokens = sampling.max_tokens;
        req.sampling = ToLlamaSampling(sampling);
        req.sampling.telemetry_top_k = std::clamp<std::int32_t>(telemetry_top_k, 0, kMaxTelemetryTopK);
        // Forward stride/cap to the backend when every non-EOG token produces a
        // visible chunk (no stop-sequence holdback or thinking splitter). When
        // holdback can suppress chunks, keep backend stride=1/cap=0 so Session's
        // authoritative stride/cap cannot desync from backend ordinals.
        const bool budget_active = reasoning_budget != nullptr && checkpoint == nullptr &&
                                   execution_resume == nullptr && !on_safe_point && media_blobs.empty() &&
                                   media_prompt_parts.empty() && media_prompt_text.empty();
        const bool output_transformed = chat_gen != nullptr && chat_gen->output_transformed;
        if (sampling.stop.empty() && !separate_reasoning && !budget_active && !output_transformed) {
            req.sampling.telemetry_candidates_stride = std::max<std::uint32_t>(1u, telemetry_candidates_stride);
            req.sampling.telemetry_candidates_max_events = telemetry_candidates_max_events;
        } else {
            req.sampling.telemetry_candidates_stride = 1u;
            req.sampling.telemetry_candidates_max_events = 0u;
        }
        req.sampling.grammar = std::string(grammar);
        req.sampling.llguidance_json_schema = std::move(llguidance_json_schema);
        if (chat_gen != nullptr) {
            // Template plan (design 5.3 steps 6-7). The grammar extras only mean something with
            // the plan's grammar, which chat_jinja passed as `grammar`.
            if (!req.sampling.grammar.empty()) {
                req.sampling.grammar_lazy = chat_gen->grammar_lazy;
                req.sampling.trigger_patterns = chat_gen->trigger_patterns;
                req.sampling.trigger_tokens = chat_gen->trigger_tokens;
                req.sampling.preserved_tokens = chat_gen->preserved_tokens;
                req.sampling.grammar_prefill = chat_gen->grammar_prefill;
            }
            req.render_special_tokens = chat_gen->render_special_tokens;
        }
        req.session_key = std::string(session_key);
        req.owner_tag = std::string(owner_tag);
        req.media_blobs = std::move(media_blobs);
        req.media_prompt_text = std::move(media_prompt_text);
        req.media_prompt_parts = std::move(media_prompt_parts);
        req.priority = priority_class.value_or(RequestPriority::subagent);
        req.target_ttft_ms = target_ttft_ms;
        req.target_itl_ms = target_itl_ms;
        req.enable_stage_profiling = enable_stage_profiling;
        req.priority_rank = priority_rank;
        req.allow_preempt_spill = allow_preempt_spill;
        req.requeue_count = requeue_count;
        req.no_cache_retain = no_cache_retain;
        req.cache_scope = std::string(cache_scope);
        if (execution_resume != nullptr) {
            if (!execution_resume->generated_token_ids.empty()) {
                req.prompt.insert(req.prompt.end(), execution_resume->generated_token_ids.begin(),
                                  execution_resume->generated_token_ids.end());
            }
            if (!execution_resume->backend_state_blob.empty() && execution_resume->token_position > 0 &&
                execution_resume->token_position < req.prompt.size()) {
                req.restore_state = execution_resume->backend_state_blob;
                req.restore_tokens = static_cast<std::size_t>(execution_resume->token_position);
            }
        }
        if (on_safe_point) {
            req.on_safe_point = [&on_safe_point](const lc::SafePointInfo& info) -> lc::SafePointDecision {
                SafePointContext ctx;
                ctx.prompt_tokens = info.prompt_tokens;
                ctx.prefill_completed_tokens = info.prefill_completed_tokens;
                ctx.generated_tokens = static_cast<std::uint64_t>(std::max<std::int32_t>(0, info.generated_tokens));
                ctx.kv_tokens = info.kv_pos > 0 ? static_cast<std::uint64_t>(info.kv_pos) : 0;
                ctx.active_peers = info.active_peers;
                ctx.in_prefill = info.in_prefill;
                const SuspendDecision d = on_safe_point(ctx);
                lc::SafePointDecision out;
                out.max_spill_bytes = std::min(d.max_spill_bytes, lc::kMaxSequenceStateBytes);
                switch (d.action) {
                    case SuspendAction::continue_running: out.action = lc::SuspendAction::kContinue; break;
                    case SuspendAction::yield_recompute: out.action = lc::SuspendAction::kYieldRecompute; break;
                    case SuspendAction::yield_spill: out.action = lc::SuspendAction::kYieldSpill; break;
                }
                return out;
            };
        }
        if (checkpoint != nullptr) {
            if (!checkpoint->restore_bytes.empty() && checkpoint->restore_token_position > 0 &&
                checkpoint->restore_token_position < req.prompt.size()) {
                req.restore_state = checkpoint->restore_bytes;
                req.restore_tokens = static_cast<std::size_t>(checkpoint->restore_token_position);
                if (checkpoint->on_restored) {
                    req.on_state_restored = [checkpoint] {
                        checkpoint->restored = true;
                        checkpoint->on_restored();
                    };
                }
            }
            if (checkpoint->capture_at_token_position > 0 &&
                checkpoint->capture_at_token_position <= req.prompt.size()) {
                req.capture_at_tokens = static_cast<std::size_t>(checkpoint->capture_at_token_position);
                req.max_capture_bytes = kMaxRecurrentCheckpointBytes;
                req.on_state_captured = [checkpoint](std::vector<std::uint8_t> bytes) {
                    checkpoint->captured = true;
                    if (checkpoint->on_captured) {
                        checkpoint->on_captured(checkpoint->capture_at_token_position, std::move(bytes));
                    } else {
                        checkpoint->captured_bytes = std::move(bytes);
                    }
                };
            }
        }

        GenerateStats stats;
        stats.load_ns = load_ns_;
        stats.token_counts_from_backend = true;
        StopSequenceFilter stop(chat_gen != nullptr && !chat_gen->additional_stops.empty()
                                    ? llamacpp_detail::MergeStopSequences(sampling.stop, chat_gen->additional_stops)
                                    : sampling.stop);
        // The template adapter's id side channel (SI #235): every event is recorded before the
        // budget gate, so the adapter can hand the parser the ids of exactly the bytes it gets.
        llamacpp_detail::ChatTokenTrack* const token_track = chat_gen != nullptr ? chat_gen->token_track : nullptr;
        if (execution_resume != nullptr && !execution_resume->stop_filter_pending.empty()) {
            stop.RestoreState(execution_resume->stop_filter_pending, execution_resume->stop_filter_stopped);
            // Defensive (chat runs never resume this way): restored bytes are delivered first, with no ids.
            if (token_track != nullptr) {
                token_track->AppendInjected(llamacpp_detail::kChatNoToken, execution_resume->stop_filter_pending);
            }
        }
        ThinkingStreamSplitter thinking_splitter(start_in_thinking);
        bool callback_stopped = false;
        std::optional<llamacpp_detail::BudgetTokenGate> budget_gate;
        if (budget_active) {
            budget_gate.emplace(reasoning_budget->tokens, budget_start_in_thinking,
                                static_cast<std::size_t>(std::max<std::int32_t>(sampling.max_tokens, 0)),
                                chat_gen != nullptr ? chat_gen->budget_end_tags : llamacpp_detail::BudgetEndTags{});
        }

        auto deliver_split = [&](std::string_view text_part, std::string_view reasoning_part,
                                 std::optional<float> logprob = std::nullopt,
                                 std::vector<TopLogprob> top_logprobs = {},
                                 const SampledTokenProbability* sampled_probability = nullptr,
                                 std::optional<float> cplm_copy_gate = std::nullopt,
                                 const TokenChunk::CplmAggregateTelemetry* cplm_telemetry = nullptr) {
            if (!reasoning_part.empty() && !callback_stopped) {
                TokenChunk rchunk{std::string_view{}, stats.chunks, reasoning_part};
                if (text_part.empty()) {
                    rchunk.cplm_copy_gate = cplm_copy_gate;
                    rchunk.cplm_telemetry = cplm_telemetry;
                }
                if (on_chunk && !on_chunk(rchunk)) {
                    callback_stopped = true;
                }
                ++stats.chunks;
            }
            if (!text_part.empty() && !callback_stopped) {
                TokenChunk chunk{text_part, stats.chunks, std::string_view{}};
                chunk.logprob = logprob;
                chunk.top_logprobs = std::move(top_logprobs);
                chunk.sampled_probability = sampled_probability;
                chunk.cplm_copy_gate = cplm_copy_gate;
                chunk.cplm_telemetry = cplm_telemetry;
                if (on_chunk && !on_chunk(chunk)) {
                    callback_stopped = true;
                }
                ++stats.chunks;
            }
        };

        auto deliver = [&](std::string_view text, std::optional<float> logprob = std::nullopt,
                           std::vector<TopLogprob> top_logprobs = {},
                           const SampledTokenProbability* sampled_probability = nullptr,
                           std::optional<float> cplm_copy_gate = std::nullopt,
                           const TokenChunk::CplmAggregateTelemetry* cplm_telemetry = nullptr) {
            if (text.empty() || callback_stopped) return;
            if (!separate_reasoning) {
                TokenChunk chunk{text, stats.chunks};
                chunk.logprob = logprob;
                chunk.top_logprobs = std::move(top_logprobs);
                chunk.sampled_probability = sampled_probability;
                chunk.cplm_copy_gate = cplm_copy_gate;
                chunk.cplm_telemetry = cplm_telemetry;
                if (on_chunk && !on_chunk(chunk)) callback_stopped = true;
                ++stats.chunks;
                return;
            }
            const ThinkingSplitResult split = thinking_splitter.Push(text);
            deliver_split(split.text, split.reasoning, logprob, std::move(top_logprobs), sampled_probability,
                          cplm_copy_gate, cplm_telemetry);
        };

        const bool has_stop_filter =
            !sampling.stop.empty() || (chat_gen != nullptr && !chat_gen->additional_stops.empty()) ||
            (execution_resume != nullptr &&
             (!execution_resume->stop_filter_pending.empty() || execution_resume->stop_filter_stopped));
        std::string stop_visible_buf;

        const lc::GenerateResult r = runtime_.Generate(
            req,
            [&](const lc::TokenEvent& ev) {
                if (token_track != nullptr) token_track->OnEvent(ev.token, ev.text, ev.utf8_pending_bytes);
                using BudgetVerdict = llamacpp_detail::BudgetTokenGate::Verdict;
                BudgetVerdict budget_verdict = BudgetVerdict::kDeliver;
                std::string_view event_text = ev.text;
                if (budget_gate) {
                    const llamacpp_detail::BudgetTokenGate::Step step =
                        budget_gate->OnEvent(ev.token, ev.text, ev.utf8_pending_bytes);
                    if (step.verdict == BudgetVerdict::kDrop) return false;
                    budget_verdict = step.verdict;
                    event_text = step.text;
                }
                std::optional<float> lp = ev.has_logprob ? std::optional<float>(ev.logprob) : std::nullopt;
                std::vector<TopLogprob> top_lps;
                if (ev.has_logprob && !ev.top_logprobs.empty()) {
                    top_lps.reserve(ev.top_logprobs.size());
                    for (const auto& [tok, tok_lp] : ev.top_logprobs) {
                        std::string piece;
                        const lc::Token arr[1] = {tok};
                        if (!runtime_.Detokenize(std::span<const lc::Token>(arr, 1), piece).ok()) {
                            piece = "<tok:" + std::to_string(tok) + ">";
                        }
                        top_lps.push_back(TopLogprob{std::move(piece), tok_lp});
                    }
                }
                std::string_view visible_text = event_text;
                if (has_stop_filter) {
                    stop_visible_buf = stop.Push(event_text);
                    visible_text = stop_visible_buf;
                }
                SampledTokenProbability sampled_prob;
                const SampledTokenProbability* sampled_prob_ptr = nullptr;
                if (!visible_text.empty() && !callback_stopped && ev.has_sampled_probability && ev.token >= 0) {
                    sampled_prob.token_id = ev.token;
                    sampled_prob.probability = ev.sampled_probability;
                    sampled_prob.post_sampling = ev.sampled_probability_post_sampling;
                    sampled_prob.candidates.reserve(ev.sampled_candidates.size());
                    for (const auto& [cand_tok, cand_prob] : ev.sampled_candidates) {
                        std::string piece;
                        if (telemetry_capture_text && !runtime_.TokenToPiece(cand_tok, piece).ok()) {
                            piece.clear();
                        }
                        sampled_prob.candidates.push_back(TokenCandidate{cand_tok, std::move(piece), cand_prob});
                    }
                    sampled_prob_ptr = &sampled_prob;
                }
                const std::optional<float> cplm_gate =
                    (ev.has_cplm_copy_gate && ev.token >= 0) ? std::optional<float>(ev.cplm_copy_gate) : std::nullopt;
                TokenChunk::CplmAggregateTelemetry cplm_telem{};
                const TokenChunk::CplmAggregateTelemetry* cplm_telem_ptr = nullptr;
                if (ev.has_cplm_telemetry && ev.token >= 0) {
                    cplm_telem.lex_format = ev.cplm_lex_format;
                    cplm_telem.lex_resident_bytes = ev.cplm_lex_resident_bytes;
                    if (std::isfinite(ev.cplm_novel_lex_alpha)) {
                        cplm_telem.novel_lex_alpha = ev.cplm_novel_lex_alpha;
                    }
                    if (std::isfinite(ev.cplm_support_tilt)) {
                        cplm_telem.support_tilt = ev.cplm_support_tilt;
                    }
                    if (std::isfinite(ev.cplm_dirichlet_lam_bi)) {
                        cplm_telem.dirichlet_lam_bi = ev.cplm_dirichlet_lam_bi;
                    }
                    cplm_telem_ptr = &cplm_telem;
                }
                deliver(visible_text, lp, std::move(top_lps), sampled_prob_ptr, cplm_gate, cplm_telem_ptr);
                if (budget_verdict == BudgetVerdict::kDeliverThenStop) return false;  // resumed below
                return !callback_stopped && (!has_stop_filter || !stop.matched());
            },
            [&] { return cancel.cancelled(); });

        if (checkpoint != nullptr) {
            checkpoint->restored = r.state_restored;
            if (!r.restore_status.ok()) {
                checkpoint->restore_error = ToStatus(r.restore_status);
            }
            checkpoint->captured = r.state_captured;
            if (!r.capture_status.ok()) {
                checkpoint->capture_error = ToStatus(r.capture_status);
            }
        }

        if (spec_controller_ && spec_controller_active_) {
            lc::FinishSpecRequest(*spec_controller_, spec_decision, desc_.name, spec_task, r.draft_tokens,
                                  r.draft_accepted_tokens,
                                  !r.status.ok() || r.stop_reason == lc::StopReason::kCancelled);
        }

        llamacpp_detail::PopulateGenerateStats(r, req.restore_tokens, load_ns_, stats);
        if (runtime_state_) {
            runtime_state_->RecordBackendStats(runtime_model_id_, runtime_);
        }
        if (stats.effective_execution) {
            stats.effective_execution->target_identity = desc_.name;
            if (runtime_state_) {
                runtime_state_->RecordExecution(*stats.effective_execution);
            }
        }

        if (!r.status.ok()) {
            if (Status dh = check_device_health(); !dh.ok()) return dh;
            return ToStatus(r.status);
        }

        if (budget_gate && budget_gate->tripped() && r.stop_reason == lc::StopReason::kCancelled &&
            !stop.matched() && !callback_stopped && !cancel.cancelled()) {
            // The reasoning budget was exhausted: close the think block and let
            // the model write its answer from prompt + reasoning so far.
            llamacpp_detail::BudgetResumeArgs resume;
            resume.prompt = std::move(req.prompt);
            if (budget_gate->controller().tripped_mid_character()) {
                count_chat(RuntimeState::ChatEvent::kBudgetMidCharacter);
            }
            resume.generated = budget_gate->TakeResumeTokens();
            resume.dropped_tail_tokens = budget_gate->dropped_tail_tokens();
            resume.max_tokens = sampling.max_tokens;
            std::uint64_t ctx_limit = desc_.context_length;
            if (sampling.num_ctx > 0) {
                const auto req_ctx = static_cast<std::uint64_t>(sampling.num_ctx);
                ctx_limit = ctx_limit == 0 ? req_ctx : std::min(ctx_limit, req_ctx);
            }
            resume.context_limit = ctx_limit;
            resume.message = reasoning_budget->message;
            resume.separate_reasoning = separate_reasoning;
            // A copy, not a move: the flush/closer hooks below still deliver through `deliver`,
            // which numbers chunks from this local `stats.chunks`; they report how many they used.
            resume.stats = stats;
            resume.on_chunk = on_chunk;
            llamacpp_detail::BudgetResumeHooks hooks;
            hooks.tokenize = [this](std::string_view text, bool parse_special, std::vector<lc::Token>& out) {
                const lc::Status s = runtime_.Tokenize(std::string(text), /*add_special=*/false, out, parse_special);
                return s.ok() ? Status::success() : ToStatus(s);
            };
            hooks.flush_pending = [&]() {
                const std::uint64_t before = stats.chunks;
                deliver(stop.Flush());
                if (separate_reasoning && !callback_stopped) {
                    const ThinkingSplitResult tail = thinking_splitter.Flush();
                    deliver_split(tail.text, tail.reasoning);
                }
                // Everything delivered from phase 1 is out; what the track still holds is what the
                // trip dropped (the gate's withheld tag, an open character). The closer replaces it.
                if (token_track != nullptr) token_track->DiscardUndelivered();
                return llamacpp_detail::BudgetDelivery{!callback_stopped, stats.chunks - before};
            };
            if (token_track != nullptr) {
                // The closer reaches the adapter as text: record its ids first, so the parser sees
                // "</think>" by id, per token where the pieces line up with the segment (a miss is
                // counted through the adapter's token_id_loss()).
                const auto piece_of = [this](std::int32_t tok, std::string& piece) {
                    return runtime_.TokenToPiece(tok, piece, /*special=*/true).ok();
                };
                hooks.on_closer = [token_track, piece_of](std::span<const llamacpp_detail::BudgetCloserSegment> segs) {
                    for (const llamacpp_detail::BudgetCloserSegment& seg : segs) {
                        token_track->AppendInjectedTokens(seg.text, seg.tokens, piece_of);
                    }
                };
            }
            hooks.deliver = [&](std::string_view visible, std::string_view reasoning) {
                const std::uint64_t before = stats.chunks;
                if (separate_reasoning) {
                    deliver_split(visible, reasoning);
                } else {
                    deliver(visible);
                }
                return llamacpp_detail::BudgetDelivery{!callback_stopped, stats.chunks - before};
            };
            // A template plan carries on into the resumed run (its grammar, stops and special
            // rendering). A forced plan grammar ran from the first generated token, so it is
            // prefilled with everything it would have seen up to the resumed prompt's end: the phase-1
            // prefill, the re-fed reasoning and the closer (the budget's forced close goes through the
            // grammar, as upstream). Phase 1's grammar accepted the re-fed tokens; the whole sequence
            // is checked strictly before anything is delivered (admit_close), because the sampler
            // would otherwise rebuild a rejected prefill from the grammar root. A refused close (the
            // trip landed where the grammar no longer allows "</think>", e.g. inside a tool call the
            // end tags did not catch) ends the request as max_tokens: the reasoning cap is honoured
            // and the stream is not cut by an error after it already started. Any other prefill is
            // dropped.
            llamacpp_detail::BudgetResumePrefill resume_prefill;
            const std::vector<lc::Token> no_prefill;
            hooks.admit_close = [&](std::span<const lc::Token> continuation) {
                const bool through_grammar =
                    chat_gen != nullptr && chat_gen->budget_close_through_grammar && !grammar.empty();
                const std::vector<lc::Token>& phase1_prefill =
                    chat_gen != nullptr ? chat_gen->grammar_prefill : no_prefill;
                resume_prefill = llamacpp_detail::PlanBudgetResumePrefill(
                    through_grammar, phase1_prefill, continuation, [this, &grammar](const std::vector<lc::Token>& tokens) {
                        return grammar_accepts_tokens(std::string(grammar), tokens);
                    });
                if (resume_prefill.outcome == llamacpp_detail::BudgetResumeOutcome::kRejected) {
                    count_chat(RuntimeState::ChatEvent::kBudgetCloseRejected);
                    return false;
                }
                return true;
            };
            hooks.run = [&](std::vector<lc::Token> next_prompt, std::int32_t max_tokens,
                            const TokenCallback& shifted) {
                SamplingConfig continued_sampling = sampling;
                continued_sampling.max_tokens = max_tokens;
                std::optional<ChatGenerationPlan> resumed_gen;
                if (chat_gen != nullptr) {
                    resumed_gen.emplace(*chat_gen);
                    resumed_gen->grammar_prefill = std::move(resume_prefill.prefill);
                }
                return run_tokens(std::move(next_prompt), continued_sampling, cancel, shifted, session_key, grammar,
                                  separate_reasoning, nullptr, {}, {}, {}, priority_class, target_ttft_ms,
                                  target_itl_ms, enable_stage_profiling, {}, nullptr, nullptr, priority_rank,
                                  allow_preempt_spill, /*start_in_thinking=*/false,
                                  req.sampling.llguidance_json_schema, spec_task, telemetry_top_k, 1u, 0u,
                                  telemetry_capture_text, /*reasoning_budget=*/nullptr,
                                  /*budget_start_in_thinking=*/false, requeue_count,
                                  resumed_gen ? &*resumed_gen : nullptr, owner_tag, no_cache_retain, cache_scope);
            };
            return llamacpp_detail::ResumeAfterReasoningBudget(std::move(resume), hooks);
        }

        // No trip: a partial "</think>" or partial plan end tag (e.g. "<tool_call>") the budget gate
        // still withholds (generation ended or was
        // suspended mid-tag) is ordinary text. It goes through the stop filter now, as it would have
        // at its own token without a budget, so a stop match, a suspension's stop_filter_pending and
        // the final flush all see it.
        bool held_completed_stop = false;
        if (budget_gate && !callback_stopped) {
            llamacpp_detail::HeldRelease held = llamacpp_detail::ReleaseHeldThroughStop(*budget_gate, stop);
            deliver(held.text);
            held_completed_stop = held.completed_stop;
        }

        switch (r.stop_reason) {
            case lc::StopReason::kEndOfGeneration: stats.stop_reason = StopReason::end_of_sequence; break;
            case lc::StopReason::kMaxTokens: stats.stop_reason = StopReason::max_tokens; break;
            case lc::StopReason::kContextFull: stats.stop_reason = StopReason::max_tokens; break;
            case lc::StopReason::kSuspended:
                stats.stop_reason = StopReason::suspended;
                if (suspended_state != nullptr) {
                    suspended_state->action = r.suspend_action == lc::SuspendAction::kYieldSpill
                                                  ? SuspendAction::yield_spill
                                                  : SuspendAction::yield_recompute;
                    suspended_state->token_position = r.suspended_token_position;
                    suspended_state->generated_tokens =
                        static_cast<std::uint64_t>(std::max<std::int32_t>(0, r.generated_tokens));
                    suspended_state->tokens = r.suspended_tokens;
                    suspended_state->backend_state_blob = r.suspended_state_blob;
                    suspended_state->stop_filter_pending = stop.held();
                    suspended_state->stop_filter_stopped = stop.matched();
                    suspended_state->physical_slot_reclaimed = r.physical_slot_reclaimed;
                }
                break;
            case lc::StopReason::kCancelled:
                if (stop.matched()) {
                    stats.stop_reason = StopReason::stop_sequence;
                } else if (callback_stopped) {
                    stats.stop_reason = StopReason::callback;
                } else {
                    return Status(ErrorCode::cancelled, "generation cancelled");
                }
                break;
            default: stats.stop_reason = StopReason::error; break;
        }
        if (held_completed_stop && stats.stop_reason != StopReason::error) {
            // Without the hold this stop sequence would have matched mid-stream and ended the run there.
            stats.stop_reason = StopReason::stop_sequence;
        }
        if (stats.stop_reason == StopReason::stop_sequence) {
            if (const auto matched = stop.matched_stop()) {
                stats.matched_stop = std::string(*matched);
            }
        }
        if (stats.stop_reason != StopReason::stop_sequence && stats.stop_reason != StopReason::callback &&
            stats.stop_reason != StopReason::suspended) {
            deliver(stop.Flush());
            if (separate_reasoning && !callback_stopped) {
                const ThinkingSplitResult tail = thinking_splitter.Flush();
                deliver_split(tail.text, tail.reasoning);
            }
        } else if (stats.stop_reason == StopReason::stop_sequence && separate_reasoning && !callback_stopped) {
            const ThinkingSplitResult tail = thinking_splitter.Flush();
            deliver_split(tail.text, tail.reasoning);
        }
        return stats;
    }

    [[nodiscard]] Status check_device_health() const {
        if (!runtime_state_ || gpu_devices_.empty()) {
            return Status::success();
        }
        const auto dh = runtime_state_->DeviceHealth();
        return dh ? dh->CheckDevicesStatus(gpu_devices_) : Status::success();
    }

    ModelDescriptor desc_;
    lc::LlamaCppBackend runtime_;
    std::uint64_t load_ns_ = 0;
    std::uint32_t slots_ = 1;
    std::shared_ptr<RuntimeState> runtime_state_;
    std::uint64_t runtime_model_id_ = 0;
    ChatTemplateConfig chat_cfg_;
    std::string chat_template_id_;   // preflight key for the sonder-hermes format
    std::string template_tools_id_;  // preflight key for the template-native format
    llamacpp_detail::ToolGrammarPreflight tool_grammar_preflight_;
    llamacpp_detail::ToolGrammarPreflight template_tool_preflight_;
    std::vector<std::string> gpu_devices_;
    std::shared_ptr<lc::SpecController> spec_controller_;
    lc::SpecModelCaps spec_caps_;
    const std::optional<ModelOffloadSummary> offload_;  // fixed at load
    const std::shared_ptr<lc::KvTelemetry> kv_telemetry_handle_;
    bool spec_controller_active_ = false;
    bool native_chat_ = false;  // set in the constructor, read-only afterwards
    // Waits for the model lock (shared when `shared`, else exclusive) without ignoring `cancel`:
    // a request queued behind a running generation returns as soon as it is cancelled.
    [[nodiscard]] bool acquire_model_lock(bool shared, std::shared_lock<lc::CancellableSharedMutex>& shared_guard,
                                          std::unique_lock<lc::CancellableSharedMutex>& exclusive_guard,
                                          const CancellationToken& cancel) const {
        const auto cancelled = [&] { return cancel.cancelled(); };
        return shared ? lc::LockSharedCancellable(mutex_, shared_guard, cancelled)
                      : lc::LockExclusiveCancellable(mutex_, exclusive_guard, cancelled);
    }

    // Held for a whole generation. Writer-preferring and cancellable (cancellable_lock.hpp): a queued
    // embed/rerank/score or exclusive generation is not starved by overlapping shared generations.
    mutable lc::CancellableSharedMutex mutex_;
};

// Live-check switches for the template-aware chat options until the server flags exist (design
// PR4): SONDER_LLAMACPP_CHAT_TEMPLATE_ENGINE=auto|jinja|legacy and SONDER_LLAMACPP_NATIVE_TOOLS=
// 1|0 (also true/false, on/off). Each applies only while its option still has its default value,
// so an explicit host setting always wins. An unrecognised value is ignored with one diagnostic
// line. Read once, when the backend is created.
LlamaCppBackendOptions ApplyChatEnvOverrides(LlamaCppBackendOptions o) {
    if (const char* engine = std::getenv("SONDER_LLAMACPP_CHAT_TEMPLATE_ENGINE");
        engine != nullptr && *engine != '\0' && o.chat_template_engine == "legacy") {
        llamacpp_detail::ChatTemplateEngine parsed{};
        if (llamacpp_detail::ParseChatTemplateEngine(engine, parsed)) {
            o.chat_template_engine = std::string(llamacpp_detail::ToString(parsed));
        } else {
            (void)diag::log("sonder llamacpp: ignoring SONDER_LLAMACPP_CHAT_TEMPLATE_ENGINE (expected auto, jinja or "
                            "legacy)\n");
        }
    }
    if (const char* native = std::getenv("SONDER_LLAMACPP_NATIVE_TOOLS");
        native != nullptr && *native != '\0' && !o.native_tools) {
        const std::string v = llamacpp_detail::LowerAscii(native);
        if (v == "1" || v == "true" || v == "on") {
            o.native_tools = true;
        } else if (v != "0" && v != "false" && v != "off") {
            (void)diag::log("sonder llamacpp: ignoring SONDER_LLAMACPP_NATIVE_TOOLS (expected 1 or 0)\n");
        }
    }
    return o;
}

// Reads chat_template_file (design 5.8): at most 256 KiB, valid UTF-8, no NUL byte. Errors never
// quote the file's contents.
Status ReadChatTemplateFile(const std::string& path, std::string& out) {
    out.clear();
    std::error_code ec;
    const fs::path p = PathFromUtf8(path);
    const auto size = fs::file_size(p, ec);
    if (ec) return Status(ErrorCode::not_found, "chat_template_file cannot be read: " + path);
    if (size > lc::kMaxChatTemplateSourceBytes) {
        return Status(ErrorCode::invalid_argument, "chat_template_file exceeds 256 KiB: " + path);
    }
    std::ifstream in(p, std::ios::binary);
    if (!in) return Status(ErrorCode::not_found, "chat_template_file cannot be read: " + path);
    out.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    if (out.size() > lc::kMaxChatTemplateSourceBytes) {
        return Status(ErrorCode::invalid_argument, "chat_template_file exceeds 256 KiB: " + path);
    }
    if (out.empty()) return Status(ErrorCode::invalid_argument, "chat_template_file is empty: " + path);
    if (out.find('\0') != std::string::npos) {
        return Status(ErrorCode::invalid_argument, "chat_template_file contains a NUL byte: " + path);
    }
    if (!llamacpp_detail::IsValidUtf8(out)) {
        return Status(ErrorCode::invalid_argument, "chat_template_file is not valid UTF-8: " + path);
    }
    return Status::success();
}

std::shared_ptr<lc::DecodeAwareAuxGate> MakeSharedAuxGate(const LlamaCppBackendOptions& o) {
    lc::AuxGateConfig cfg;
    cfg.enabled = o.aux_gate_enabled;
    cfg.max_aux_duty_cycle = o.max_aux_duty_cycle;
    cfg.active_slice_max_tokens = o.aux_active_slice_tokens;
    cfg.active_slice_max_sequences = o.aux_active_max_sequences;
    cfg.max_decode_hold_ms = o.aux_max_decode_hold_ms;
    if (!lc::ValidateAuxGateConfig(cfg).ok()) {
        cfg = lc::AuxGateConfig{};
    }
    return std::make_shared<lc::DecodeAwareAuxGate>(cfg);
}

class LlamaCppCoreBackend final : public Backend {
public:
    explicit LlamaCppCoreBackend(LlamaCppBackendOptions options,
                                 llamacpp_detail::ProcessGpuMemoryProbe probe = {},
                                 std::chrono::milliseconds sample_interval = std::chrono::milliseconds{1000},
                                 bool force_uma_mode = false,
                                 std::optional<bool> force_gpu_offload = std::nullopt)
        : options_(ApplyChatEnvOverrides(std::move(options))),
          runtime_state_(std::make_shared<RuntimeState>(
              probe ? std::move(probe) : MakeDefaultGpuMemoryProbe(options_.devices), sample_interval, options_,
              force_uma_mode, force_gpu_offload)),
          aux_gate_(MakeSharedAuxGate(options_)) {
        lc::BindCoreBackendDeviceHealth(
            this, runtime_state_->DeviceHealth(),
            [rs = runtime_state_](std::shared_ptr<lc::DeviceHealthTracker> dh) {
                if (dh) rs->SetDeviceHealth(std::move(dh));
            });
        lc::SpecControllerConfig spec_cfg;
        std::string spec_err;
        (void)lc::BuildSpecControllerConfig(options_, spec_cfg, spec_err);
        spec_controller_ = std::make_shared<lc::SpecController>(std::move(spec_cfg));
        // llama.cpp's log callback runs on inference threads: send its lines
        // through the non-blocking diagnostic queue, never to stderr directly.
        lc::SetLogSink(&ForwardLogToDiagnosticQueue);
    }

    ~LlamaCppCoreBackend() override { lc::UnbindCoreBackendDeviceHealth(this); }

    [[nodiscard]] std::string name() const override { return kLlamaCppBackendName; }
    [[nodiscard]] std::string description() const override {
        return "direct llama.cpp/GGML (" + std::string(lc::LlamaCppBackend::UpstreamVersion()) + "), in-process GGUF";
    }
    [[nodiscard]] BackendCapabilities capabilities() const override {
        BackendCapabilities caps;
        // Intentionally omit Capability::tool_calling: direct llama.cpp renders
        // chat via llama_chat_apply_template() and executes tool constraints when
        // the server layer synthesizes tool prompts + GBNF grammars on top of
        // Capability::structured_output (so health reports native_tools=true and
        // backend_native_tools=false accurately).
        caps.add(Capability::tokenization)
            .add(Capability::streaming)
            .add(Capability::batched_prefill)
            .add(Capability::prefix_reuse)
            .add(Capability::speculative_decode)
            .add(Capability::structured_output)
            .add(Capability::embeddings)
            .add(Capability::deterministic)
            .add(Capability::recurrent_checkpoint)
            .add(Capability::logprobs)
            .add(Capability::reranking)
            .add(Capability::execution_checkpoint)
            .add(Capability::selective_preemption)
            .add(Capability::lora);
        // Fill-in-the-middle is advertised while a loaded model's vocabulary has FIM tokens.
        if (runtime_state_ && runtime_state_->AnyFimModel()) {
            caps.add(Capability::fim);
        }
        if (options_.slots > 1u) {
            caps.add(Capability::continuous_batch_decode);
        }
        if (options_.native_tools) {
            // native_tools (design 5.3): the backend renders tools itself (template-native or
            // SI's Hermes format) and streams tool-call deltas.
            caps.add(Capability::tool_calling);
        }
        if (!options_.mmproj_path.empty()) {
            caps.add(Capability::multimodal);
        }
        if (lc::ShouldInstallGraphCallback(options_.telemetry_level)) {
            caps.add(Capability::layer_telemetry);
        }
        return caps;
    }
    [[nodiscard]] std::optional<BackendRuntimeStatus> runtime_status() const override {
        return runtime_state_->Snapshot();
    }
    [[nodiscard]] std::vector<CapabilityStatusEntry> capability_statuses() const override {
        return runtime_state_->CapabilityStatuses();
    }
    [[nodiscard]] std::size_t max_concurrent_requests() const override {
        return std::max<std::size_t>(1u, static_cast<std::size_t>(options_.slots));
    }

    Result<std::string> probe() override {
        std::string devices;
        for (const auto& d : lc::LlamaCppBackend::EnumerateDevices()) {
            if (!devices.empty()) devices += ", ";
            devices += d.name + "(" + std::string(lc::ToString(d.kind)) + ")";
        }
        return "llama.cpp " + std::string(lc::LlamaCppBackend::UpstreamVersion()) + " [" + devices + "]";
    }

    Result<std::vector<ModelDescriptor>> list_models() override {
        std::vector<ModelDescriptor> out;
        for (const auto& dir : options_.model_dirs) {
            std::error_code ec;
            for (fs::directory_iterator it(PathFromUtf8(dir), ec), end; !ec && it != end; it.increment(ec)) {
                if (!it->is_regular_file(ec) || !IsGguf(it->path())) continue;
                ModelDescriptor d;
                d.name = PathToUtf8(it->path().filename());
                d.backend = kLlamaCppBackendName;
                d.format = "gguf";
                d.size_bytes = it->file_size(ec);
                out.push_back(std::move(d));
            }
        }
        for (const auto& alias_opt : options_.lora_aliases) {
            if (alias_opt.alias.empty()) continue;
            const bool exists = std::any_of(out.begin(), out.end(),
                                            [&](const ModelDescriptor& m) { return m.name == alias_opt.alias; });
            if (exists) continue;
            ModelDescriptor d;
            d.name = alias_opt.alias;
            d.backend = kLlamaCppBackendName;
            d.format = "gguf";
            out.push_back(std::move(d));
        }
        std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.name < b.name; });
        return out;
    }

    Result<std::shared_ptr<BackendModel>> load_model(const ModelLoadOptions& options) override {
        if (options.model.empty()) return Status(ErrorCode::invalid_argument, "model path is empty");
        std::optional<lc::LoraAliasEntry> matched_alias;
        std::vector<std::string> effective_lora_roots;
        if (lc::Status s = lc::ResolveConfiguredLoraAlias(options.model, options_.lora_aliases, options_.lora_roots,
                                                          options_.model_dirs, matched_alias, effective_lora_roots);
            !s.ok()) {
            return ToStatus(s);
        }
        const std::string path = Resolve(matched_alias ? matched_alias->base_model : options.model);

        lc::LoadOptions lo;
        lo.model_path = path;
        // A per-model device allowlist overrides the backend-wide one.
        LlamaCppBackendOptions effective = options_;
        if (!options.devices.empty()) effective.devices = options.devices;
        if (Status s = ApplyBackendOptions(effective, lo); !s.ok()) return s;
        lo.shared_aux_gate = aux_gate_;
        for (const auto& [pattern, device] : options_.tensor_overrides) {
            lo.tensor_overrides.push_back({pattern, device});
        }
        const std::string_view dev = options.device_id;
        const auto health = runtime_state_ ? runtime_state_->DeviceHealth() : nullptr;
        if (health) {
            if (Status dh = health->CheckDevicesStatus(lc::CollectInitialGpuDevices(lo, dev)); !dh.ok()) {
                return dh;
            }
        }
        bool has_gpu = false;
        std::vector<lc::DeviceInfo> enumerated_devices;
        if (dev.rfind("gpu", 0) == 0) {
            enumerated_devices = lc::LlamaCppBackend::EnumerateDevices();
            for (const auto& d : enumerated_devices) {
                has_gpu = has_gpu || d.kind == lc::DeviceKind::kGpu || d.kind == lc::DeviceKind::kIntegratedGpu;
            }
        }
        std::string pinned_os_gpu_id;  // health gpus[].id of the adapter a gpu:N request was pinned to
        const auto gpu_layers = llamacpp_detail::ResolveGpuLayers(effective, dev, has_gpu);
        if (!gpu_layers.ok()) return gpu_layers.status();
        lo.n_gpu_layers = gpu_layers.value();
        if (lo.n_gpu_layers != 0) {
            if (enumerated_devices.empty() && lo.devices.empty()) {
                enumerated_devices = lc::LlamaCppBackend::EnumerateDevices();
            }
            const std::vector<GpuDeviceInfo> os_gpus =
                (dev.rfind("gpu:", 0) == 0 && lo.devices.empty() && lo.tensor_split.empty())
                    ? enumerate_gpu_devices()
                    : std::vector<GpuDeviceInfo>{};
            if (Status s = llamacpp_detail::ResolveGpuDevicePin(dev, enumerated_devices, lo.devices, lo.main_gpu,
                                                                lo.tensor_split, os_gpus, &pinned_os_gpu_id);
                !s.ok()) {
                return s;
            }
            if (dev.rfind("gpu", 0) == 0 && dev.rfind("gpu:", 0) != 0 && lo.devices.empty()) {
                lc::DeviceSelection auto_sel;
                if (!lc::SelectDevices(enumerated_devices, {}, &auto_sel).ok() || auto_sel.names.empty()) {
                    return Status(ErrorCode::not_found,
                                  "requested device '" + std::string(dev) +
                                      "' has no available discrete llama.cpp GPU (integrated GPUs require an explicit "
                                      "devices allowlist)");
                }
            }
        }
        std::vector<std::string> active_gpu_devices = lc::CollectActiveGpuDevices(lo, enumerated_devices, dev);
        if (health && !active_gpu_devices.empty()) {
            if (dev.rfind("gpu:", 0) == 0 && active_gpu_devices.size() == 1u) {
                (void)health->RegisterAlias(dev, active_gpu_devices[0]);
            }
            if (Status dh = health->CheckDevicesStatus(active_gpu_devices); !dh.ok()) {
                return dh;
            }
        }
        lc::KvRotationProbeResult kv_rot_probe{};
        if (Status s = lc::CheckKvPolicyAtLoad(lo, options_.kv_cache_type_k, options_.kv_cache_type_v,
                                               options_.kv_k_q4_allowed, enumerated_devices, path, &kv_rot_probe);
            !s.ok()) {
            return s;
        }

        lc::LlamaCppBackend runtime;
        if (health && !active_gpu_devices.empty()) {
            lc::BindBackendDeviceHealth(&runtime, health, active_gpu_devices);
        }
        auto load_ms_slot = std::make_shared<std::atomic<double>>(0.0);
        auto model_id_slot = std::make_shared<std::atomic<std::uint64_t>>(0u);
        auto kv_telemetry = std::make_shared<lc::KvTelemetry>();
        const std::shared_ptr<lc::KvTelemetry> kv_telemetry_handle = kv_telemetry;
        runtime.SetKvTelemetry(kv_telemetry);
#if defined(SONDER_HAS_SERVER)
        if (runtime_state_ && runtime_state_->moe_telemetry) {
            runtime.SetMoeRoutingObserver(
                [tel = runtime_state_->moe_telemetry](std::uint32_t layer_id, std::uint32_t expert_id) {
                    tel->record_expert_access(layer_id, expert_id, /*cache_hit=*/true);
                });
        }
#endif
        runtime.SetTelemetrySink([state = runtime_state_, load_ms_slot, model_id_slot](const lc::TelemetryEvent& e) {
            if (e.kind == lc::TelemetryKind::kModelLoaded) {
                load_ms_slot->store(e.elapsed_ms, std::memory_order_release);
            } else if (e.kind == lc::TelemetryKind::kPrefixCheckpoint && state) {
                state->RecordPrefixCheckpointEvent(model_id_slot->load(std::memory_order_acquire), e);
            }
        });
        if (lc::Status s = runtime.Load(lo); !s.ok()) {
            runtime.SetTelemetrySink({});
            if (health && !active_gpu_devices.empty()) {
                if (Status dh = health->CheckDevicesStatus(active_gpu_devices); !dh.ok()) {
                    return dh;
                }
            }
            return ToStatus(s);
        }
        const double load_ms = load_ms_slot->load(std::memory_order_acquire);
        if (matched_alias.has_value()) {
            if (lc::Status ls = lc::ApplyLoraAdapters(runtime, matched_alias->adapters, effective_lora_roots);
                !ls.ok()) {
                return ToStatus(ls);
            }
        }
        // Chat engine for this model, decided once (design 5.3). The option strings were checked
        // by ApplyBackendOptions above.
        ChatTemplateConfig chat_cfg;
        (void)llamacpp_detail::ParseChatTemplateEngine(options_.chat_template_engine, chat_cfg.engine);
        (void)llamacpp_detail::ParseToolCallFormat(options_.tool_call_format, chat_cfg.tool_call_format);
        (void)llamacpp_detail::ParseToolGrammarMode(options_.tool_grammar, chat_cfg.tool_grammar);
        chat_cfg.native_tools = options_.native_tools;
        if (!options_.chat_template_file.empty()) {
            if (Status s = ReadChatTemplateFile(options_.chat_template_file, chat_cfg.override_source); !s.ok()) {
                return s;
            }
        }
        if (chat_cfg.engine != llamacpp_detail::ChatTemplateEngine::kLegacy) {
            // A failed init is not fatal here: GetChatTemplateInfo reports it and DecideChatEngine
            // turns it into a legacy fallback (auto) or a load error (jinja).
            (void)runtime.InitChatTemplates(chat_cfg.override_source);
            chat_cfg.info = runtime.GetChatTemplateInfo();
            const llamacpp_detail::ChatEngineDecision decision =
                llamacpp_detail::DecideChatEngine(chat_cfg.engine, &chat_cfg.info);
            if (!decision.status.ok()) return decision.status;
            chat_cfg.use_jinja = decision.use_jinja;
        } else {
            // Default engine: keep the legacy renderer for every template llama.cpp's built-in
            // matcher handles. A model whose own template it cannot match (an Orrery or other
            // new-family GGUF) uses the Jinja engine instead of the generic "User:" prompt.
            const std::string legacy_source =
                chat_cfg.override_source.empty() ? runtime.ChatTemplate() : chat_cfg.override_source;
            if (!legacy_source.empty()) {
                const std::vector<lc::ChatTurn> probe{lc::ChatTurn{"user", "x"}};
                std::string rendered;
                const bool legacy_matches =
                    (chat_cfg.override_source.empty() ? runtime.ApplyChatTemplate(probe, true, rendered)
                                                      : lc::LlamaCppBackend::FormatChat(chat_cfg.override_source,
                                                                                        probe, true, rendered))
                        .ok();
                if (!legacy_matches) {
                    (void)runtime.InitChatTemplates(chat_cfg.override_source);
                    const lc::ChatTemplateInfo fallback_info = runtime.GetChatTemplateInfo();
                    if (llamacpp_detail::ShouldFallBackToJinja(chat_cfg.engine, true, legacy_matches,
                                                               &fallback_info)) {
                        chat_cfg.info = fallback_info;
                        chat_cfg.use_jinja = true;
                        // One line per model load: the load path runs once per model.
                        (void)diag::log("sonder llamacpp: chat template of '" + path +
                                        "' is not matched by llama.cpp's built-in templates; using the Jinja "
                                        "engine instead of the generic prompt\n");
                    }
                }
            }
        }
        std::string effective_tpl_sha256;
        if (!chat_cfg.override_source.empty()) {
            effective_tpl_sha256 = (chat_cfg.info.overridden && !chat_cfg.info.source_sha256.empty())
                                       ? chat_cfg.info.source_sha256
                                       : detail::sha256_hex(chat_cfg.override_source);
        }
        runtime_state_->RecordChatEngine(chat_cfg.use_jinja, chat_cfg.use_jinja ? chat_cfg.info.handler : std::string(),
                                         chat_cfg.use_jinja && chat_cfg.info.supports_tools,
                                         std::move(effective_tpl_sha256));
        // The name `model.load.completed` reports (descriptor name); also stamped on this model's
        // deep graph timing events so they join the load event.
        const std::string model_name = matched_alias ? matched_alias->alias : PathToUtf8(PathFromUtf8(path).filename());
        if (lc::ShouldInstallGraphCallback(options_.telemetry_level)) {
            TelemetryContext gctx = options_.telemetry_context;
            if (!options.model_instance_id.empty()) {
                gctx.model_instance_id = options.model_instance_id;
            }
            if (gctx.session_id.empty()) {
                gctx.session_id = kLlamaCppBackendName;
            }
            if (!gctx.device_id.has_value() && !options.device_id.empty()) {
                gctx.device_id = options.device_id;
            }
            TelemetryBus* bus = options_.telemetry_bus;
            const TelemetryLevel level = options_.telemetry_level;
            runtime.SetGraphEvalSink([state = runtime_state_, bus, gctx = std::move(gctx),
                                      level, model_name](const lc::GraphEvalSummary& summary) {
                if (state) state->RecordGraphTelemetryObserved();
                if (bus != nullptr) {
                    (void)lc::EmitGraphTelemetry(*bus, gctx, summary, level, kLlamaCppBackendName, model_name);
                }
            });
        }

        const lc::ModelInfo info = runtime.GetModelInfo();
        ModelDescriptor d;
        d.name = model_name;
        d.backend = kLlamaCppBackendName;
        d.format = "gguf";
        d.family = info.description;  // e.g. "llama 7B Q4_0"
        d.architecture = info.architecture;
        d.fim = runtime.GetFimTokens().usable();
        d.size_bytes = info.size_bytes;
        d.context_length = info.n_ctx;
        const std::size_t sp = info.description.find(' ');
        if (sp != std::string::npos) {
            d.family = info.description.substr(0, sp);
            const std::string rest = info.description.substr(sp + 1);
            const std::size_t sp2 = rest.find(' ');
            d.parameter_size = rest.substr(0, sp2);
            if (sp2 != std::string::npos) d.quantization = rest.substr(sp2 + 1);
        }
        bool uma_target = false;
        if (lo.n_gpu_layers != 0) {
            if (enumerated_devices.empty()) {
                enumerated_devices = lc::LlamaCppBackend::EnumerateDevices();
            }
            // Mirror the load's device selection: an iGPU that auto selection
            // skipped is not a UMA target.
            lc::DeviceSelection used;
            if (lc::SelectDevices(enumerated_devices, lo.devices, &used).ok()) {
                uma_target =
                    !used.names.empty() && llamacpp_detail::HasIntegratedUmaTarget(enumerated_devices, used.names);
            } else {
                uma_target = llamacpp_detail::HasIntegratedUmaTarget(enumerated_devices, lo.devices);
            }
        }
        const std::uint32_t loaded_slots = std::max<std::uint32_t>(1u, runtime.SlotCount());
        const lc::SpeculativeLoadInfo spec_info = runtime.GetSpeculativeInfo();
        const bool moe_active_for_model =
            runtime.GetFusedQ4CpuMoeDiagnostics().effective || lo.moe_cache_mib > 0;
        const std::string rot_support =
            !kv_rot_probe.reason.empty() ? std::string(lc::ToString(kv_rot_probe.support)) : info.kv_rotation_support;
        const std::string rot_reason =
            !kv_rot_probe.reason.empty() ? kv_rot_probe.reason : info.kv_rotation_reason;
        const std::uint64_t model_id = runtime_state_->RegisterModel(
            info.n_ctx, lo.n_gpu_layers != 0, uma_target, d.name, spec_info, std::move(kv_telemetry), d.fim,
            moe_active_for_model, info.cplm_lex_receipt_sha256,
            info.cplm_richgate_active, info.cplm_richgate_schema, info.cplm_richgate_sha256,
            info.cplm_tree2_draft_active, info.cplm_tree2_draft_schema, info.cplm_tree2_draft_sha256,
            info.cplm_tree2_budget_active, info.cplm_tree2_budget_schema, info.cplm_tree2_budget_sha256,
            rot_support, rot_reason, active_gpu_devices,
            info.cplm_tree2_lazy_active, info.cplm_tree2_lazy_schema, info.cplm_tree2_lazy_sha256);
        model_id_slot->store(model_id, std::memory_order_release);
        runtime_state_->RecordBackendStats(model_id, runtime);
        if (options_.telemetry_bus != nullptr) {
            // Direct kv.sequence.usage emission from the decode thread: a bounded,
            // non-blocking enqueue (rate limited by KvTelemetry). Without a bus the
            // sampler drain delivers the newest snapshot, labelled "batched".
            // The envelope matches the batched copy of the event (engine_context(): session_id
            // and run_id are the engine id), so a consumer grouping by run_id sees one stream.
            TelemetryContext kctx = lc::MakeKvSequenceContext(options_.telemetry_engine_id,
                                                              options_.telemetry_context, kLlamaCppBackendName);
            kv_telemetry_handle->SetSequenceSink([bus = options_.telemetry_bus, kctx = std::move(kctx), model_id,
                                                  model_name](const lc::KvSequenceSnapshot& snap) {
                return lc::EmitKvSequenceUsage(*bus, kctx, snap, model_id, model_name, kLlamaCppBackendName);
            });
        }
        runtime_state_->RefreshGpuMemory(/*force=*/true);
        lc::SpecModelCaps spec_caps;
        spec_caps.mtp_available = spec_info.mtp_build_supported && spec_info.mtp_model_supported;
        spec_caps.architecture = d.architecture;
        spec_caps.hybrid_rs_cap = spec_info.hybrid_rs_cap;
        spec_caps.can_hybrid_spec_ckpt = spec_info.can_hybrid_spec_ckpt;
        spec_caps.ctx_outputs_max_per_seq = spec_info.ctx_outputs_max_per_seq;
        // GPU placement for telemetry and health. llama.cpp is not asked what it placed, so this is
        // computed from the load options with llama.cpp's own layer arithmetic ("requested"), over
        // the devices Load() actually handed to llama.cpp.
        const lc::LlamaCppBackend::LayerInfo layers = runtime.GetLayerInfo();
        llamacpp_detail::LlamaCppOffloadInputs offload_in;
        offload_in.n_layer = layers.block_count - layers.nextn_layers;
        offload_in.n_layer_nextn = layers.nextn_layers;
        offload_in.n_gpu_layers = lo.n_gpu_layers;
        {
            const llamacpp_detail::EffectiveDeviceClass device_class = llamacpp_detail::ClassifyEffectiveDevices(
                runtime.EffectiveDeviceNames(), lc::LlamaCppBackend::EnumerateDevices());
            offload_in.gpu_device_count = device_class.gpu_count;
            offload_in.cpu_device_present = device_class.has_cpu;
        }
        offload_in.split_mode = lo.split_mode;
        offload_in.pinned_os_gpu_id = pinned_os_gpu_id;
        offload_in.tensor_overrides = !lo.tensor_overrides.empty();
        offload_in.moe_host_cache = options_.moe_cache_mib > 0;
        ModelOffloadSummary offload = llamacpp_detail::BuildLlamaCppOffloadSummary(offload_in);
        return std::shared_ptr<BackendModel>(std::make_shared<LlamaCppModel>(
            std::move(d), std::move(runtime), load_ms, loaded_slots, runtime_state_, model_id,
            std::move(active_gpu_devices), spec_controller_, spec_caps, std::move(chat_cfg), std::move(offload),
            kv_telemetry_handle));
    }

    Status RecoverDevice(std::string_view device) {
        const auto dh = runtime_state_ ? runtime_state_->DeviceHealth() : nullptr;
        if (!dh) {
            return Status(ErrorCode::internal, "device health tracker is not initialized");
        }
        return dh->RecoverDevice(device);
    }

    // Production cache-control entry points wiring Wave-8 orphans (`ErasePrefix` / `InspectEntry`)
    // against live registered model runtimes (zero dummy objects).
    lc::PrefixEraseResult InvalidateModelPrefix(std::string_view cache_scope,
                                                std::span<const lc::Token> prefix) {
        if (!runtime_state_) return {};
        return runtime_state_->ErasePrefixAcrossActive(cache_scope, prefix);
    }

    std::string ExplainModelPrefixJson(std::string_view cache_scope,
                                       std::span<const lc::Token> prefix) const {
        if (!runtime_state_) {
            return lc::FormatCachedPrefixExplanationJson({});
        }
        return runtime_state_->ExplainPrefixAcrossActiveJson(cache_scope, prefix);
    }

    LlamaCppKvPrefixHintOutcome ApplyKvPrefixHintJson(
        const LlamaCppKvPrefixHintIdentity& auth,
        std::string_view json) {
        if (!runtime_state_) return LlamaCppKvPrefixHintOutcome::kDenied;
        lc::KvPrefixHintIdentity id{auth.principal, auth.scope, auth.model, auth.tokenizer, auth.chat_template};
        std::lock_guard<std::mutex> lock(runtime_state_->mutex);
        for (const auto& [mid, rt] : runtime_state_->active_runtimes) {
            (void)mid;
            if (rt == nullptr) continue;
            const auto r = rt->ApplyKvPrefixHintJson(id, json);
            if (r != lc::KvPrefixHintOutcome::kDenied) {
                return static_cast<LlamaCppKvPrefixHintOutcome>(r);
            }
        }
        return LlamaCppKvPrefixHintOutcome::kDenied;
    }

    bool RevokeKvPrefixHintJson(
        const LlamaCppKvPrefixHintIdentity& auth,
        std::string_view json) {
        if (!runtime_state_) return false;
        lc::KvPrefixHintIdentity id{auth.principal, auth.scope, auth.model, auth.tokenizer, auth.chat_template};
        bool any_ok = false;
        std::lock_guard<std::mutex> lock(runtime_state_->mutex);
        for (const auto& [mid, rt] : runtime_state_->active_runtimes) {
            (void)mid;
            if (rt == nullptr) continue;
            if (rt->RevokeKvPrefixHintJson(id, json)) {
                any_ok = true;
            }
        }
        return any_ok;
    }

    Result<bool> revoke_kv_prefix_hint_json(std::string_view canonical_revoke_json) override {
        sonder::backends::llamacpp::kv_hint::RevokeHint rh{};
        if (!sonder::backends::llamacpp::kv_hint::ParseCanonicalRevoke(canonical_revoke_json, rh)) {
            return Status(ErrorCode::invalid_argument,
                          "invalid canonical sonder.runtime.kv_prefix_revoke/1 payload");
        }
        if (!runtime_state_) {
            return false;
        }
        bool any_ok = false;
        std::lock_guard<std::mutex> lock(runtime_state_->mutex);
        for (const auto& [mid, rt] : runtime_state_->active_runtimes) {
            (void)mid;
            if (rt == nullptr) continue;
            if (rt->RevokeKvPrefixHintByPrincipalScope(
                    rh.principal_sha256, rh.scope_sha256, rh.minimum_generation)) {
                any_ok = true;
            }
        }
        return any_ok;
    }

    Result<std::string> inspect_kv_prefix_hint_json(std::string_view request_json) const override {
        auto parsed = llamacpp_detail::ParseKvPrefixInspectRequestJson(request_json);
        if (!parsed.ok()) {
            return parsed.status();
        }
        const auto& req = parsed.value();
        std::optional<lc::KvPrefixHintInspectMetrics> found;
        if (runtime_state_) {
            std::lock_guard<std::mutex> lock(runtime_state_->mutex);
            for (const auto& [mid, rt] : runtime_state_->active_runtimes) {
                (void)mid;
                if (rt == nullptr) continue;
                auto m = rt->InspectKvPrefixHintByPrincipalScope(
                    req.principal_sha256, req.scope_sha256,
                    req.model_id, req.tokenizer, req.chat_template);
                if (m.has_value()) {
                    found = std::move(m);
                    break;
                }
            }
        }
        json::Object out{
            {"ok", true},
            {"schema", "sonder.inference.kv_prefix_inspect_receipt/1"},
            {"found", found.has_value()},
            {"payload_bytes", static_cast<std::uint64_t>(found ? found->payload_bytes : 0u)},
            {"dft_state_blob_bytes", static_cast<std::uint64_t>(found ? found->dft_state_blob_bytes : 0u)},
            {"mtp_pending_h_len", static_cast<std::uint64_t>(found ? found->mtp_pending_h_len : 0u)},
            {"token_count", static_cast<std::uint64_t>(found ? found->token_count : 0u)},
            {"reuse_count", found ? found->reuse_count : std::uint64_t{0}},
            {"soft_lease_active", found ? found->soft_lease_active : false},
            {"pin_count", static_cast<std::uint64_t>(found ? found->pin_count : 0u)},
            {"pinned_entries", found ? found->pinned_entries : std::uint64_t{0}},
        };
        return json::Value(std::move(out)).dump();
    }

    Result<std::string> plan_w2_repack_tier_json(std::string_view request_json) const override {
        auto parsed = llamacpp_detail::ParseW2RepackPlanRequestJson(request_json);
        if (!parsed.ok()) {
            return parsed.status();
        }
        const auto& req = parsed.value();
        const std::size_t had32_groups =
            static_cast<std::size_t>((req.format == "pq2_0") ? (req.blocks * 4u) : req.blocks);
        const lc::W2RepackTierDecision decision = lc::SelectW2RepackExecutionTier(
            had32_groups, req.igpu_available, req.ccd1_us_per_group, req.training_active);
        const std::string_view tier_name =
            (decision.tier == lc::W2RepackExecutionTier::kIgpuRdna2Background)
                ? "IGPU_RDNA2_AUX"
                : "CPU_CCD1_AVX2";
        json::Object out{
            {"ok", true},
            {"schema", "sonder.inference.w2_repack_plan_receipt/1"},
            {"format", req.format},
            {"blocks", req.blocks},
            {"had32_groups", static_cast<std::uint64_t>(decision.group_count)},
            {"execution_tier", tier_name},
            {"meets_2048_floor", decision.meets_2048_floor},
            {"igpu_isolated_verified", decision.igpu_isolated_verified},
            {"training_active", req.training_active},
            {"estimated_ccd1_us", decision.estimated_ccd1_us},
            {"estimated_igpu_us", decision.estimated_igpu_us},
            {"reason", decision.reason ? decision.reason : "unknown"},
        };
        return json::Value(std::move(out)).dump();
    }

    bool AuthorizeKvPrefixHintScope(
        std::string_view model_id,
        const LlamaCppVerifiedPrefixBinding& binding) {
        if (!runtime_state_ || model_id.empty() || binding.model != model_id) {
            return false;
        }
        try {
            lc::KvPrefixHintIdentity owner{
                binding.principal, binding.scope, binding.model, binding.tokenizer, binding.chat_template};
            std::vector<lc::Token> tokens(binding.tokens.begin(), binding.tokens.end());
            std::lock_guard<std::mutex> lock(runtime_state_->mutex);
            std::uint64_t target_id = 0;
            for (const auto& entry : runtime_state_->active_models) {
                if (entry.target_identity == model_id) {
                    target_id = entry.id;
                    break;
                }
            }
            if (target_id == 0) return false;
            for (const auto& [mid, rt] : runtime_state_->active_runtimes) {
                if (mid == target_id && rt != nullptr) {
                    return rt->AuthorizeKvPrefixHintScope(
                        owner, binding.calibration_sha256, binding.prefix_sha256,
                        binding.shared_bytes, binding.selection_epoch, binding.policy_epoch,
                        binding.revision, binding.generation, tokens);
                }
            }
            return false;
        } catch (...) {
            return false;
        }
    }

    bool PublishVerifiedForegroundPrefix(
        std::string_view model_id,
        const LlamaCppVerifiedPrefixBinding& binding,
        std::span<const std::uint8_t> state_blob,
        double estimated_recompute_ms) {
        if (!runtime_state_ || model_id.empty() || state_blob.empty() || binding.model != model_id) {
            return false;
        }
        try {
            lc::KvPrefixHintBinding b{};
            b.owner = {binding.principal, binding.scope, binding.model, binding.tokenizer, binding.chat_template};
            b.calibration_sha256 = binding.calibration_sha256;
            b.prefix_sha256 = binding.prefix_sha256;
            b.shared_bytes = binding.shared_bytes;
            b.selection_epoch = binding.selection_epoch;
            b.policy_epoch = binding.policy_epoch;
            b.revision = binding.revision;
            b.generation = binding.generation;
            b.tokens.assign(binding.tokens.begin(), binding.tokens.end());

            std::lock_guard<std::mutex> lock(runtime_state_->mutex);
            std::uint64_t target_id = 0;
            for (const auto& entry : runtime_state_->active_models) {
                if (entry.target_identity == model_id) {
                    target_id = entry.id;
                    break;
                }
            }
            if (target_id == 0) return false;
            for (const auto& [mid, rt] : runtime_state_->active_runtimes) {
                if (mid == target_id && rt != nullptr) {
                    return rt->PublishVerifiedForegroundPrefix(
                        b, state_blob, estimated_recompute_ms,
                        binding.dft_state_blob, binding.mtp_pending_h);
                }
            }
            return false;
        } catch (...) {
            return false;
        }
    }

    std::optional<LlamaCppKvPrefixHintMetrics> InspectKvPrefixHint(
        std::string_view model_id,
        const LlamaCppKvPrefixHintIdentity& owner) const {
        if (!runtime_state_ || model_id.empty() || owner.model != model_id) {
            return std::nullopt;
        }
        try {
            const lc::KvPrefixHintIdentity id{
                owner.principal, owner.scope, owner.model, owner.tokenizer, owner.chat_template};
            std::lock_guard<std::mutex> lock(runtime_state_->mutex);
            std::uint64_t target_id = 0;
            for (const auto& entry : runtime_state_->active_models) {
                if (entry.target_identity == model_id) {
                    target_id = entry.id;
                    break;
                }
            }
            if (target_id == 0) return std::nullopt;
            for (const auto& [mid, rt] : runtime_state_->active_runtimes) {
                if (mid == target_id && rt != nullptr) {
                    const auto m = rt->InspectKvPrefixHint(id);
                    if (!m.has_value()) {
                        return std::nullopt;
                    }
                    LlamaCppKvPrefixHintMetrics out{};
                    out.payload_bytes = m->payload_bytes;
                    out.metadata_overhead_bytes = m->metadata_overhead_bytes;
                    out.retained_bytes = m->retained_bytes;
                    out.token_count = m->token_count;
                    out.reuse_count = m->reuse_count;
                    out.shared_prefix_children = m->shared_prefix_children;
                    out.last_access_ms = m->last_access_ms;
                    out.soft_lease_active = m->soft_lease_active;
                    out.soft_lease_expires_ms = m->soft_lease_expires_ms;
                    out.last_restore_ms = m->last_restore_ms;
                    out.predicted_restore_ms = m->predicted_restore_ms;
                    out.recompute_ms = m->recompute_ms;
                    out.value_score = m->value_score;
                    out.pin_count = m->pin_count;
                    out.dft_state_blob_bytes = m->dft_state_blob_bytes;
                    out.mtp_pending_h_len = m->mtp_pending_h_len;
                    out.pinned_entries = m->pinned_entries;
                    out.session_total_bytes = m->session_total_bytes;
                    return out;
                }
            }
            return std::nullopt;
        } catch (...) {
            return std::nullopt;
        }
    }

    LlamaCppRadixPolicySnapshot UpdateRadixCachePolicy(const LlamaCppRadixPolicyUpdate& update) {
        LlamaCppRadixPolicySnapshot out{};
        if (!runtime_state_) return out;
        lc::RadixCachePolicyUpdate u{};
        u.default_soft_lease_ttl_ms = update.default_soft_lease_ttl_ms;
        u.max_soft_lease_ttl_ms = update.max_soft_lease_ttl_ms;
        u.max_session_soft_lease_fraction = update.max_session_soft_lease_fraction;
        u.max_session_soft_lease_bytes = update.max_session_soft_lease_bytes;
        u.max_session_cache_fraction = update.max_session_cache_fraction;
        u.soft_lease_boost = update.soft_lease_boost;
        u.recency_half_life_ms = update.recency_half_life_ms;
        std::lock_guard<std::mutex> lock(runtime_state_->mutex);
        for (const auto& [mid, rt] : runtime_state_->active_runtimes) {
            (void)mid;
            if (rt == nullptr) continue;
            const auto s = rt->UpdateRadixCachePolicy(u);
            if (s.revision >= out.revision) {
                out.revision = s.revision;
                out.default_soft_lease_ttl_ms = s.default_soft_lease_ttl_ms;
                out.max_soft_lease_ttl_ms = s.max_soft_lease_ttl_ms;
                out.max_session_soft_lease_fraction = s.max_session_soft_lease_fraction;
                out.max_session_soft_lease_bytes = s.max_session_soft_lease_bytes;
                out.max_session_cache_fraction = s.max_session_cache_fraction;
                out.soft_lease_boost = s.soft_lease_boost;
                out.recency_half_life_ms = s.recency_half_life_ms;
            }
        }
        return out;
    }

private:
    std::string Resolve(const std::string& model) const {
        std::error_code ec;
        if (fs::is_regular_file(PathFromUtf8(model), ec)) return model;
        for (const auto& dir : options_.model_dirs) {
            const fs::path candidate = PathFromUtf8(dir) / PathFromUtf8(model);
            if (fs::is_regular_file(candidate, ec)) return PathToUtf8(candidate);
        }
        return model;  // Load() reports not_found with the original name
    }

    LlamaCppBackendOptions options_;
    std::shared_ptr<RuntimeState> runtime_state_;
    std::shared_ptr<lc::DecodeAwareAuxGate> aux_gate_;
    std::shared_ptr<lc::SpecController> spec_controller_;
};

}  // namespace

namespace llamacpp_detail {

std::shared_ptr<Backend> MakeLlamaCppBackendForTest(LlamaCppBackendOptions options, ProcessGpuMemoryProbe probe,
                                                    std::chrono::milliseconds sample_interval, bool force_uma_mode,
                                                    std::optional<bool> force_gpu_offload) {
    return std::make_shared<LlamaCppCoreBackend>(std::move(options), std::move(probe), sample_interval, force_uma_mode,
                                                 force_gpu_offload);
}

std::string BuildPrefixCheckpointEventJsonForTest(
    std::int32_t tokens,
    double elapsed_ms,
    const std::string& detail,
    const std::vector<std::pair<std::string, std::uint64_t>>& fields) {
    return json::Value(BuildPrefixCheckpointEventObject(tokens, elapsed_ms, detail, fields)).dump();
}

std::string BuildCplmTree2BudgetDiagnosticsJsonForTest(
    bool has_backend_stats,
    bool active,
    const std::string& schema,
    const std::string& sha256) {
    json::Object cplm_obj{
        {"richgate_active", false},
        {"tree2_draft_active", false},
        {"tree2_budget_active", false}};
    if (has_backend_stats) {
        cplm_obj.set("scored_tokens", static_cast<std::uint64_t>(0));
    }
    ApplyCplmTree2BudgetFields(cplm_obj, active, schema, sha256);
    return json::Value(std::move(cplm_obj)).dump();
}

std::string BuildW2RepackDiagnosticsJsonForTest(
    std::uint64_t calls,
    std::uint64_t pq2_groups,
    std::uint64_t q4_groups,
    bool ccd1_pinned,
    std::uint64_t last_elapsed_us) {
    lc::W2RepackDiagnostics wr{};
    wr.calls = calls;
    wr.pq2_groups = pq2_groups;
    wr.q4_groups = q4_groups;
    wr.ccd1_pinned = ccd1_pinned;
    wr.last_elapsed_us = last_elapsed_us;
    return json::Value(BuildW2RepackObject(wr)).dump();
}

std::string BuildCplmTree2LazyDiagnosticsJsonForTest(
    bool has_backend_stats,
    bool active,
    const std::string& schema,
    const std::string& sha256,
    std::uint64_t calls,
    std::uint64_t ordinary_b1,
    std::uint64_t root_b2,
    std::uint64_t preview_evals,
    std::uint64_t fallback_uncalibrated,
    std::uint64_t greedy_fixed_b3_plus) {
    json::Object cplm_obj{
        {"richgate_active", false},
        {"tree2_draft_active", false},
        {"tree2_budget_active", false},
        {"tree2_lazy_active", false}};
    if (has_backend_stats) {
        cplm_obj.set("scored_tokens", static_cast<std::uint64_t>(0));
    }
    ApplyCplmTree2LazyFields(cplm_obj, active, schema, sha256);
    if (calls > 0u) {
        lc::Tree2LazyDiagnostics tl{};
        tl.active = active;
        tl.calls = calls;
        tl.ordinary_b1 = ordinary_b1;
        tl.root_b2 = root_b2;
        tl.preview_evals = preview_evals;
        tl.greedy_fixed_b3_plus = greedy_fixed_b3_plus;
        tl.fallback_uncalibrated = fallback_uncalibrated;
        cplm_obj.set("lazy_tree2", BuildLazyTree2CountersObject(tl));
    }
    return json::Value(std::move(cplm_obj)).dump();
}

std::string BuildSpeculativeDistributionJsonForTest(
    SpeculativeVerificationMode mode,
    std::uint64_t sample_count,
    std::uint64_t window_capacity,
    double mean_expected_acceptance,
    double mean_tv_distance,
    double observed_accept_rate,
    bool finite) {
    SpeculativeDistributionDiagnostics sd{};
    sd.verifier_mode = mode;
    sd.sample_count = sample_count;
    sd.window_capacity = window_capacity;
    sd.mean_expected_acceptance = mean_expected_acceptance;
    sd.mean_tv_distance = mean_tv_distance;
    sd.observed_accept_rate = observed_accept_rate;
    sd.finite = finite;
    return json::Value(BuildSpeculativeDistributionObject(sd)).dump();
}

std::uint64_t ComputeObservedRamWorkspaceBytesForTest(
    std::uint64_t fused_q4_bytes,
    std::uint64_t pq2_routed_bytes) noexcept {
    return ComputeObservedRamWorkspaceBytes(fused_q4_bytes, pq2_routed_bytes);
}

}  // namespace llamacpp_detail

bool is_llamacpp_device_unhealthy_error(const Status& status) noexcept {
    return lc::IsDeviceUnhealthyInferenceStatus(status);
}

Status recover_llamacpp_device(Backend& backend, std::string_view device) {
    auto* core = dynamic_cast<LlamaCppCoreBackend*>(&backend);
    if (core == nullptr) {
        return lc::RecoverCoreBackendDevice(backend, device);
    }
    return core->RecoverDevice(device);
}

LlamaCppPrefixEraseSummary invalidate_llamacpp_prefix(
    Backend& backend, std::string_view cache_scope, std::span<const TokenId> prefix) {
    LlamaCppPrefixEraseSummary out{};
    auto* core = dynamic_cast<LlamaCppCoreBackend*>(&backend);
    if (core == nullptr) {
        return out;
    }
    const lc::PrefixEraseResult res = core->InvalidateModelPrefix(cache_scope, prefix);
    out.invalidated_entries = res.invalidated_entries;
    out.cache_revision = res.cache_revision;
    out.retained_bytes = res.retained_bytes;
    return out;
}

std::string explain_llamacpp_prefix_json(
    const Backend& backend, std::string_view cache_scope, std::span<const TokenId> prefix) {
    const auto* core = dynamic_cast<const LlamaCppCoreBackend*>(&backend);
    if (core == nullptr) {
        return "{\"present\":false,\"cache_revision\":0,\"bytes\":0,\"token_count\":0,"
               "\"hit_count\":0,\"cost_estimate\":0.000000,\"lease_active\":false,"
               "\"pinned\":false,\"eviction_score\":0.000000,\"pinned_entries\":0}";
    }
    return core->ExplainModelPrefixJson(cache_scope, prefix);
}

LlamaCppKvPrefixHintOutcome apply_llamacpp_kv_prefix_hint_json(
    Backend& backend, const LlamaCppKvPrefixHintIdentity& auth, std::string_view json) {
    auto* core = dynamic_cast<LlamaCppCoreBackend*>(&backend);
    if (core == nullptr) {
        return LlamaCppKvPrefixHintOutcome::kDenied;
    }
    return core->ApplyKvPrefixHintJson(auth, json);
}

bool revoke_llamacpp_kv_prefix_hint_json(
    Backend& backend, const LlamaCppKvPrefixHintIdentity& auth, std::string_view json) {
    auto* core = dynamic_cast<LlamaCppCoreBackend*>(&backend);
    if (core == nullptr) {
        return false;
    }
    return core->RevokeKvPrefixHintJson(auth, json);
}

bool authorize_llamacpp_kv_prefix_hint(
    Backend& backend,
    std::string_view model_id,
    const LlamaCppVerifiedPrefixBinding& binding) {
    auto* core = dynamic_cast<LlamaCppCoreBackend*>(&backend);
    if (core == nullptr) {
        return false;
    }
    return core->AuthorizeKvPrefixHintScope(model_id, binding);
}

bool publish_llamacpp_verified_foreground_prefix(
    Backend& backend,
    std::string_view model_id,
    const LlamaCppVerifiedPrefixBinding& binding,
    std::span<const std::uint8_t> state_blob,
    double estimated_recompute_ms) {
    auto* core = dynamic_cast<LlamaCppCoreBackend*>(&backend);
    if (core == nullptr) {
        return false;
    }
    return core->PublishVerifiedForegroundPrefix(model_id, binding, state_blob, estimated_recompute_ms);
}

std::optional<LlamaCppKvPrefixHintMetrics> inspect_llamacpp_kv_prefix_hint(
    const Backend& backend,
    std::string_view model_id,
    const LlamaCppKvPrefixHintIdentity& owner) {
    const auto* core = dynamic_cast<const LlamaCppCoreBackend*>(&backend);
    if (core == nullptr) {
        return std::nullopt;
    }
    return core->InspectKvPrefixHint(model_id, owner);
}

LlamaCppRadixPolicySnapshot update_llamacpp_radix_cache_policy(
    Backend& backend, const LlamaCppRadixPolicyUpdate& update) {
    auto* core = dynamic_cast<LlamaCppCoreBackend*>(&backend);
    if (core == nullptr) {
        return {};
    }
    return core->UpdateRadixCachePolicy(update);
}

Status validate_llamacpp_options(const LlamaCppBackendOptions& options) {
    lc::LoadOptions lo;
    return ApplyBackendOptions(options, lo);
}

std::shared_ptr<Backend> make_llamacpp_backend(LlamaCppBackendOptions options) {
    return std::make_shared<LlamaCppCoreBackend>(std::move(options));
}

}  // namespace sonder::inference
