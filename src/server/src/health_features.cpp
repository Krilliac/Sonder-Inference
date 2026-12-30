#include "health_features.hpp"
#include "json_schema_gbnf.hpp"
#include "sonder/inference/engine.hpp"

#include <cstdint>
#include <optional>
#include <utility>

namespace sonder::inference::server::detail {

namespace {

constexpr std::uint64_t kBytesPerMiB = 1024ull * 1024ull;

json::Value reading_mib_json(const MemoryReading& reading) {
    if (!reading.is_known()) {
        return json::Value(nullptr);
    }
    return json::Value(reading.bytes_or(0) / kBytesPerMiB);
}

json::Value optional_u64_json(std::optional<std::uint64_t> value) {
    return value ? json::Value(*value) : json::Value(nullptr);
}

json::Object health_features_impl(std::string_view backend, const BackendCapabilities* capabilities,
                                  const ServerOptions& options, json::Object metadata) {
    json::Array features;
    if (backend == "llamaserver") {
        // Preserve the exact legacy 7-feature contract for llamaserver.
        for (const auto* name : {"thinking", "chat_template_kwargs", "enable_thinking", "reasoning_effort",
                                 "reasoning_budget", "prompt_cache_key", "priority_classes"}) {
            features.emplace_back(name);
        }
    } else if (!backend.empty() && backend != "mock") {
        // Derive non-mock backend features from server capabilities and backend Capability flags.
        features.emplace_back("native_tools");
        if (capabilities != nullptr && capabilities->has(Capability::tool_calling)) {
            features.emplace_back("backend_native_tools");
        }
        features.emplace_back("responses_api");
        features.emplace_back("priority_classes");
        if (capabilities != nullptr) {
            if (capabilities->has(Capability::streaming)) features.emplace_back("streaming");
            if (capabilities->has(Capability::tokenization)) features.emplace_back("tokenization");
            if (capabilities->has(Capability::batched_prefill)) features.emplace_back("batched_prefill");
            if (capabilities->has(Capability::continuous_batch_decode)) {
                features.emplace_back("continuous_batch_decode");
            }
            if (capabilities->has(Capability::prefix_reuse)) {
                features.emplace_back("prefix_reuse");
                features.emplace_back("prompt_cache_key");
            }
            if (capabilities->has(Capability::speculative_decode)) features.emplace_back("speculative_decode");
            if (capabilities->has(Capability::structured_output)) features.emplace_back("structured_output");
            if (capabilities->has(Capability::embeddings)) features.emplace_back("embeddings");
            if (capabilities->has(Capability::reranking)) features.emplace_back("reranking");
            if (capabilities->has(Capability::logprobs)) features.emplace_back("logprobs");
            if (capabilities->has(Capability::fim)) features.emplace_back("fim");
            if (capabilities->has(Capability::multimodal)) features.emplace_back("multimodal");
            if (capabilities->has(Capability::recurrent_checkpoint)) features.emplace_back("recurrent_checkpoint");
            if (capabilities->has(Capability::execution_checkpoint)) features.emplace_back("execution_checkpoint");
            if (capabilities->has(Capability::selective_preemption)) features.emplace_back("selective_preemption");
        }
    }
    metadata.set("features", std::move(features));
    json::Object pins{{"mode", options.pin_mode == PinMode::default_value ? "default" : "override"}};
    if (options.pin_enable_thinking) pins.set("enable_thinking", *options.pin_enable_thinking);
    if (options.pin_reasoning_effort) pins.set("reasoning_effort", *options.pin_reasoning_effort);
    if (options.pin_reasoning_budget_tokens) pins.set("reasoning_budget_tokens", *options.pin_reasoning_budget_tokens);
    if (options.pin_reasoning_budget_message) pins.set("reasoning_budget_message", *options.pin_reasoning_budget_message);
    metadata.set("pins", std::move(pins));
    return metadata;
}

json::Object grammar_engine_cap_json(const GrammarEngineCapabilities& caps) {
    return json::Object{
        {"name", caps.engine_name},
        {"compiled_in", caps.compiled_in},
        {"sampler_linked", caps.sampler_linked},
        {"active", caps.active},
        {"supports_json_object", caps.supports_json_object},
        {"supports_json_schema", caps.supports_json_schema},
        {"supports_regex", caps.supports_regex},
        {"supports_regex_subset", caps.supports_regex_subset},
        {"supports_structural_tags", caps.supports_structural_tags},
        {"max_schema_depth", static_cast<std::uint64_t>(caps.max_schema_depth)},
        {"max_unrolled_bounds", static_cast<std::uint64_t>(caps.max_unrolled_bounds)},
        {"max_bounded_integer_abs", caps.max_bounded_integer_abs},
        {"max_grammar_bytes", static_cast<std::uint64_t>(caps.max_grammar_bytes)},
        {"detail", caps.detail}};
}

}  // namespace

json::Object health_features(std::string_view backend, const ServerOptions& options, json::Object metadata) {
    return health_features_impl(backend, nullptr, options, std::move(metadata));
}

json::Object health_features(std::string_view backend, const BackendCapabilities& capabilities,
                             const ServerOptions& options, json::Object metadata) {
    return health_features_impl(backend, &capabilities, options, std::move(metadata));
}

json::Object health_features(const std::shared_ptr<Backend>& backend, const ServerOptions& options,
                             json::Object metadata) {
    if (!backend) {
        return health_features_impl("", nullptr, options, std::move(metadata));
    }
    const BackendCapabilities caps = backend->capabilities();
    return health_features_impl(backend->name(), &caps, options, std::move(metadata));
}

json::Object server_capabilities(const std::shared_ptr<Backend>& backend, const ServerOptions& options) {
    const BackendCapabilities bc = backend ? backend->capabilities() : BackendCapabilities{};
    const auto gbnf_caps = gbnf_structured_grammar_engine().capabilities();
    const auto llg_caps = llguidance_structured_grammar_engine().capabilities();
    const auto active_caps = default_structured_grammar_engine().capabilities();
    return json::Object{
        {"tools", true},
        {"native_tools", true},
        {"backend_native_tools", bc.has(Capability::tool_calling)},
        {"tool_choice", true},
        {"responses_api", true},
        {"response_store", !options.disable_response_store && options.response_history_ttl.count() > 0},
        {"sse_keepalive", options.stream_keepalive_interval.count() > 0},
        {"structured_output", bc.has(Capability::structured_output)},
        {"multimodal", bc.has(Capability::multimodal)},
        {"logprobs", bc.has(Capability::logprobs)},
        {"fim", bc.has(Capability::fim)},
        {"embeddings", bc.has(Capability::embeddings)},
        {"reranking", bc.has(Capability::reranking)},
        {"grammar_engine", json::Object{
            {"active_engine", active_caps.engine_name},
            {"sampler_linked", active_caps.sampler_linked},
            {"supports_json_object", active_caps.supports_json_object},
            {"supports_json_schema", active_caps.supports_json_schema},
            {"supports_regex", active_caps.supports_regex},
            {"supports_regex_subset", active_caps.supports_regex_subset},
            {"supports_structural_tags", active_caps.supports_structural_tags},
            {"engines", json::Object{
                {"gbnf", grammar_engine_cap_json(gbnf_caps)},
                {"llguidance", grammar_engine_cap_json(llg_caps)},
            }},
        }}};
}

json::Object capability_status_matrix(const std::shared_ptr<Backend>& backend, const ServerOptions& options,
                                      const std::optional<BackendRuntimeStatus>& runtime) {
    (void)options;
    const BackendCapabilities bc = backend ? backend->capabilities() : BackendCapabilities{};
    std::vector<CapabilityStatusEntry> merged;
    if (backend) {
        merged = backend->capability_statuses();
    }
    if (merged.empty() && runtime && !runtime->capability_statuses.empty()) {
        merged = runtime->capability_statuses;
    }

    auto has_entry = [&](std::string_view name) {
        for (const auto& entry : merged) {
            if (entry.first == name) {
                return true;
            }
        }
        return false;
    };
    auto ensure_from_flag = [&](const char* name, bool supported, const char* unsupported_note = nullptr) {
        if (has_entry(name)) {
            return;
        }
        CapabilityStatus st;
        st.adapter_supports = capability_state_from_bool(supported);
        st.build_supports = supported ? CapabilityState::unknown : CapabilityState::no;
        st.configured = supported ? CapabilityState::unknown : CapabilityState::no;
        st.observed_active = supported ? CapabilityState::unknown : CapabilityState::no;
        st.qualified_beneficial = CapabilityState::unknown;
        if (!supported && unsupported_note != nullptr) {
            st.note = unsupported_note;
        }
        merged.emplace_back(name, std::move(st));
    };

    ensure_from_flag("speculative_decode", bc.has(Capability::speculative_decode), "not_supported");
    ensure_from_flag("prefix_reuse", bc.has(Capability::prefix_reuse), "not_supported");
    if (!has_entry("host_l2_cache")) {
        CapabilityStatus l2;
        l2.adapter_supports = CapabilityState::no;
        l2.build_supports = CapabilityState::no;
        l2.configured = CapabilityState::no;
        l2.observed_active = CapabilityState::no;
        l2.qualified_beneficial = CapabilityState::unknown;
        merged.emplace_back("host_l2_cache", std::move(l2));
    }
    ensure_from_flag("continuous_batch_decode", bc.has(Capability::continuous_batch_decode), "not_supported");
    ensure_from_flag("structured_output", bc.has(Capability::structured_output), "not_supported");
    ensure_from_flag("multimodal", bc.has(Capability::multimodal), "not_supported");
    ensure_from_flag("logprobs", bc.has(Capability::logprobs), "not_supported");
    ensure_from_flag("embeddings", bc.has(Capability::embeddings), "not_supported");
    ensure_from_flag("reranking", bc.has(Capability::reranking), "not_supported");
    ensure_from_flag("tool_calling", bc.has(Capability::tool_calling), "not_supported");
    ensure_from_flag("recurrent_checkpoint", bc.has(Capability::recurrent_checkpoint), "not_supported");
    ensure_from_flag("execution_checkpoint", bc.has(Capability::execution_checkpoint), "not_supported");
    ensure_from_flag("selective_preemption", bc.has(Capability::selective_preemption), "not_supported");

    return to_json_capability_statuses(merged);
}

json::Object effective_execution_diagnostics(const std::shared_ptr<Backend>& backend, const ServerOptions& options,
                                             const std::optional<BackendRuntimeStatus>& runtime) {
    EffectiveExecutionReport report;
    if (runtime && runtime->effective_execution) {
        report = *runtime->effective_execution;
    } else if (backend && !backend->capabilities().has(Capability::speculative_decode)) {
        report.configured_spec_method = "none";
        report.effective_spec_method = "none";
        report.fallback_reason = std::string(kSpecReasonNotSupported);
        report.speculation_observed_active = CapabilityState::no;
    }
    json::Object out{{"capability_status", capability_status_matrix(backend, options, runtime)},
                        {"effective_execution", to_json(report)}};
    if (runtime && runtime->diagnostics) {
        if (const auto* moe_tel = runtime->diagnostics->find("moe_routing_telemetry")) {
            out.set("moe_routing_telemetry", *moe_tel);
        }
        if (const auto* fused_moe = runtime->diagnostics->find("fused_q4_cpu_moe_swiglu")) {
            out.set("fused_q4_cpu_moe_swiglu", *fused_moe);
        }
        if (const auto* adaptive_moe = runtime->diagnostics->find("adaptive_top_p_cpu_moe")) {
            out.set("adaptive_top_p_cpu_moe", *adaptive_moe);
        }
        if (const auto* pc = runtime->diagnostics->find("prefix_coalescer")) {
            out.set("prefix_coalescer", *pc);
        }
        if (const auto* fq8 = runtime->diagnostics->find("fused_q8_lm_head")) {
            out.set("fused_q8_lm_head", *fq8);
        }
        if (const auto* tdv = runtime->diagnostics->find("tree_draft_verify")) {
            out.set("tree_draft_verify", *tdv);
        }
        if (const auto* rsl = runtime->diagnostics->find("radix_soft_leases")) {
            out.set("radix_soft_leases", *rsl);
        }
        if (const auto* cscg = runtime->diagnostics->find("concurrent_spec_cost_gate")) {
            out.set("concurrent_spec_cost_gate", *cscg);
        }
    }
    return out;
}

json::Array gpu_inventory_json(const std::vector<GpuDeviceInfo>& gpus) {
    json::Array list;
    list.reserve(gpus.size());
    for (const auto& g : gpus) {
        json::Object entry{
            {"id", g.id},
            {"name", g.name},
            {"vendor", to_string(g.vendor)},
            {"vendor_id", g.vendor_id},
            {"device_id", g.device_id},
            {"dedicated_total_mib", reading_mib_json(g.dedicated_total)},
            {"dedicated_free_mib", reading_mib_json(g.dedicated_free)},
            {"shared_total_mib", reading_mib_json(g.shared_total)},
            {"effective_vram_mib", optional_u64_json(gpu_effective_vram_mib(g, false))},
            {"effective_free_vram_mib", optional_u64_json(gpu_effective_vram_mib(g, true))},
            {"is_integrated_uma", g.is_integrated_uma},
            {"backend_hint", g.backend_hint},
            {"source", g.source}};
        append_gpu_device_telemetry_json(entry, g);
        list.emplace_back(std::move(entry));
    }
    return list;
}

}  // namespace sonder::inference::server::detail
