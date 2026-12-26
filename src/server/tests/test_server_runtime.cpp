// Backend runtime status (GPU memory, context fit, warnings) on the health,
// models and telemetry surfaces: present only when the backend reports it,
// and absent (responses unchanged) for every backend that does not.
#include <doctest/doctest.h>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "server_test_support.hpp"

using namespace server_test;
namespace json = sonder::inference::json;

namespace {

// The MOCK backend plus a fixed runtime status, standing in for a spawned
// llama-server (whose status comes from its supervisor).
class RuntimeBackend final : public si::Backend {
public:
    [[nodiscard]] std::string name() const override { return inner_->name(); }
    [[nodiscard]] std::string description() const override { return "mock with runtime status"; }
    [[nodiscard]] si::BackendCapabilities capabilities() const override { return inner_->capabilities(); }
    si::Result<std::string> probe() override { return inner_->probe(); }
    si::Result<std::vector<si::ModelDescriptor>> list_models() override { return inner_->list_models(); }
    si::Result<std::shared_ptr<si::BackendModel>> load_model(const si::ModelLoadOptions& options) override {
        return inner_->load_model(options);
    }
    [[nodiscard]] std::optional<si::BackendRuntimeStatus> runtime_status() const override {
        std::lock_guard<std::mutex> lock(mu_);
        return status_;
    }
    void set(si::BackendRuntimeStatus status) {
        std::lock_guard<std::mutex> lock(mu_);
        status_ = std::move(status);
    }

private:
    std::shared_ptr<si::Backend> inner_ = si::make_mock_backend();
    mutable std::mutex mu_;
    si::BackendRuntimeStatus status_;
};

si::BackendRuntimeStatus spilled_status() {
    si::BackendRuntimeStatus s;
    s.gpu_memory.probe = "pdh";
    s.gpu_memory.status = "ok";
    s.gpu_memory.dedicated_bytes = 15266ull << 20;
    s.gpu_memory.shared_bytes = 388ull << 20;
    s.gpu_memory.peak_shared_bytes = 388ull << 20;
    s.gpu_memory.spill_threshold_bytes = 256ull << 20;
    s.gpu_memory.spilled = true;
    s.gpu_memory.samples = 1;
    s.gpu_memory.residency = si::GpuResidencyStatus{false, true, 15266ull << 20, 2889ull << 20, 0, "warn"};
    s.context.policy = "warn";
    s.context.configured_ctx = 100096;
    s.context.fitted_ctx = 100096;
    s.context.outcome = "not_needed";
    s.warnings.push_back(si::BackendWarning{"kv_kernel_f16_fallback", "warning", "log", "converted to f16",
                                            {{"k_type", "q8_0"}, {"v_type", "q5_1"}}, 1});
    s.warnings.push_back(si::BackendWarning{"vram_evicted", "warning", "gpu_probe", "dedicated residency dropped",
                                            {{"peak_dedicated_bytes", std::to_string(15266ull << 20)},
                                             {"observed_dedicated_bytes", std::to_string(2889ull << 20)}}, 1});
    return s;
}

std::set<std::string> keys(const json::Value& v) {
    std::set<std::string> out;
    for (const auto& m : v.as_object()) out.insert(m.first);
    return out;
}

}  // namespace

TEST_CASE("runtime: health and models are unchanged for backends without runtime status") {
    Fixture f;  // MOCK backend
    const json::Value h = get(f.port, "/v1/sonder/health").json();
    const auto& backend = h.find("backends")->as_array().at(0);
    const std::set<std::string> known{"name", "available", "capabilities", "version"};
    for (const auto& k : keys(backend)) CHECK_MESSAGE(known.count(k) == 1, k);
    CHECK(backend.find("runtime") == nullptr);
    const json::Value m = get(f.port, "/v1/models").json();
    const auto& ext = *m.find("data")->as_array().at(0).find("sonder");
    CHECK(ext.dump() == R"({"backend":"mock","default":true,"synthetic":true,"resident":true,"context_length":4096})");
    CHECK(f.of_type("backend.gpu_memory.sample").empty());
    CHECK(f.of_type("backend.warning").empty());
}

TEST_CASE("runtime: health and models add the backend's runtime status") {
    auto backend = std::make_shared<RuntimeBackend>();
    backend->set(spilled_status());
    auto o = Fixture::defaults();
    o.backend.backend.clear();
    o.backend_instance = backend;
    Fixture f(o);

    const json::Value h = get(f.port, "/v1/sonder/health").json();
    const auto& entry = h.find("backends")->as_array().at(0);
    // Existing fields keep their values; runtime is the only addition.
    CHECK(entry.find("name")->as_string() == "mock");
    CHECK(entry.find("available")->is_bool());
    const json::Value* runtime = entry.find("runtime");
    REQUIRE(runtime != nullptr);
    CHECK(runtime->find("gpu_memory")->find("shared_bytes")->as_uint() == (388ull << 20));
    CHECK(runtime->find("gpu_memory")->find("dedicated_bytes")->as_uint() == (15266ull << 20));
    CHECK(runtime->find("gpu_memory")->find("spilled")->as_bool());
    CHECK(runtime->find("gpu_memory")->find("residency")->find("vram_evicted")->as_bool());
    CHECK(runtime->find("gpu_memory")->find("residency")->find("peak_dedicated_bytes")->as_uint() == (15266ull << 20));
    CHECK(runtime->find("context")->find("fitted_ctx")->as_uint() == 100096u);
    const auto& warnings = runtime->find("warnings")->as_array();
    REQUIRE(warnings.size() == 2);
    CHECK(warnings[0].find("code")->as_string() == "kv_kernel_f16_fallback");
    CHECK(warnings[0].find("details")->find("v_type")->as_string() == "q5_1");
    CHECK(warnings[1].find("code")->as_string() == "vram_evicted");

    const json::Value m = get(f.port, "/v1/models").json();
    const auto& ext = *m.find("data")->as_array().at(0).find("sonder");
    CHECK(ext.find("backend")->as_string() == "mock");
    CHECK(ext.find("default")->as_bool());
    CHECK(ext.find("synthetic")->as_bool());
    const json::Value* model_runtime = ext.find("runtime");
    REQUIRE(model_runtime != nullptr);
    CHECK(model_runtime->dump() == runtime->dump());
}

TEST_CASE("runtime: the engine sampler emits GPU samples and each warning once") {
    auto sink = std::make_shared<si::MemoryTelemetrySink>();
    si::EngineOptions eo;
    eo.telemetry_sinks.push_back(sink);
    eo.sample_devices_on_start = false;
    eo.device_sample_interval = std::chrono::milliseconds(20);
    auto backend = std::make_shared<RuntimeBackend>();
    backend->set(spilled_status());
    std::vector<json::Value> samples;
    std::vector<json::Value> warnings;
    {
        si::Engine engine(eo);
        REQUIRE(engine.register_backend(backend).ok());
        const auto collect = [&] {
            engine.telemetry().flush();
            samples.clear();
            warnings.clear();
            for (const auto& line : sink->lines()) {
                auto v = json::parse(line);
                if (!v.ok()) continue;
                const auto& type = v.value().find("event_type")->as_string();
                if (type == "backend.gpu_memory.sample") samples.push_back(v.value());
                if (type == "backend.warning") warnings.push_back(v.value());
            }
        };
        REQUIRE(eventually([&] {
            collect();
            return !samples.empty() && !warnings.empty();
        }));
        // Same sample count and warnings: nothing new is emitted.
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        collect();
        CHECK(samples.size() == 1);
        CHECK(warnings.size() == 2);
        // A new sample and a new warning are emitted once each.
        auto next = spilled_status();
        next.gpu_memory.samples = 2;
        next.warnings.push_back(si::BackendWarning{"vram_spill", "warning", "gpu_probe", "spilled", {}, 1});
        backend->set(next);
        REQUIRE(eventually([&] {
            collect();
            return samples.size() == 2 && warnings.size() == 3;
        }));
    }
    const auto* attrs = samples.at(0).find("attributes");
    REQUIRE(attrs != nullptr);
    CHECK(attrs->find("backend")->as_string() == "mock");
    CHECK(attrs->find("shared_bytes")->as_uint() == (388ull << 20));
    CHECK(attrs->find("spilled")->as_bool());
    CHECK(attrs->find("residency")->find("vram_evicted")->as_bool());
    CHECK(attrs->find("fitted_ctx")->as_uint() == 100096u);
    CHECK(attrs->find("fit_outcome")->as_string() == "not_needed");
    const auto* w = warnings.at(2).find("attributes");
    REQUIRE(w != nullptr);
    CHECK(w->find("code")->as_string() == "vram_spill");
    CHECK(w->find("backend")->as_string() == "mock");
}

TEST_CASE("runtime: warm-up status is additive on health, models, and telemetry") {
    auto backend = std::make_shared<RuntimeBackend>();
    auto status = spilled_status();
    si::BackendWarmupStatus warmup;
    warmup.generation = 7;
    warmup.status = "complete";
    warmup.slots.push_back(si::BackendWarmupSlotStatus{2u, "complete", 123u, 117u, 42.5, ""});
    status.warmup = warmup;
    backend->set(status);

    auto o = Fixture::defaults();
    o.backend.backend.clear();
    o.backend_instance = backend;
    Fixture f(o);

    const auto health = get(f.port, "/v1/sonder/health").json();
    const auto *runtime = health.find("backends")->as_array().at(0).find("runtime");
    REQUIRE(runtime);
    const auto *health_warmup = runtime->find("warmup");
    REQUIRE(health_warmup);
    CHECK(health_warmup->find("generation")->as_uint() == 7);
    CHECK(health_warmup->find("status")->as_string() == "complete");
    REQUIRE(health_warmup->find("slots")->is_array());
    REQUIRE(health_warmup->find("slots")->as_array().size() == 1);
    const auto &slot = health_warmup->find("slots")->as_array().front();
    CHECK(slot.find("id_slot")->as_uint() == 2);
    CHECK(slot.find("prompt_tokens")->as_uint() == 123);
    CHECK(slot.find("cache_n")->as_uint() == 117);
    CHECK(slot.find("milliseconds")->as_double() == doctest::Approx(42.5));

    const auto models = get(f.port, "/v1/models").json();
    const auto *model_runtime = models.find("data")->as_array().at(0).find("sonder")->find("runtime");
    REQUIRE(model_runtime);
    CHECK(model_runtime->find("warmup")->dump() == health_warmup->dump());

    auto sink = std::make_shared<si::MemoryTelemetrySink>();
    si::EngineOptions eo;
    eo.telemetry_sinks.push_back(sink);
    eo.sample_devices_on_start = false;
    eo.device_sample_interval = std::chrono::milliseconds(20);
    {
        si::Engine engine(eo);
        REQUIRE(engine.register_backend(backend).ok());
        REQUIRE(eventually([&] {
            engine.telemetry().flush();
            std::size_t warmup_events = 0;
            for (const auto &line : sink->lines()) {
                auto event = json::parse(line);
                if (!event.ok() || event->find("event_type")->as_string() != "backend.warmup")
                    continue;
                ++warmup_events;
                const auto *attrs = event->find("attributes");
                if (!attrs || attrs->find("backend")->as_string() != "mock" ||
                    attrs->find("generation")->as_uint() != 7)
                    return false;
            }
            return warmup_events == 1;
        }));
        std::this_thread::sleep_for(std::chrono::milliseconds(60));
        engine.telemetry().flush();
        const auto lines = sink->lines();
        CHECK(std::count_if(lines.begin(), lines.end(), [](const std::string &line) {
                  const auto event = json::parse(line);
                  return event.ok() && event->find("event_type")->as_string() == "backend.warmup";
              }) == 1);
        status.warmup->generation = 8;
        status.warmup->slots.front().cache_n = 0;
        backend->set(status);
        REQUIRE(eventually([&] {
            engine.telemetry().flush();
            std::size_t count = 0;
            bool restarted = false;
            for (const auto& line : sink->lines()) {
                const auto event = json::parse(line);
                if (!event.ok() || event->find("event_type")->as_string() != "backend.warmup") continue;
                ++count;
                const auto* attrs = event->find("attributes");
                if (attrs->find("generation")->as_uint() == 8) {
                    restarted = attrs->find("id_slot")->as_uint() == 2 &&
                                attrs->find("prompt_tokens")->as_uint() == 123 &&
                                attrs->find("cache_n")->as_uint() == 0 &&
                                attrs->find("milliseconds")->as_double() == 42.5;
                }
            }
            return count == 2 && restarted;
        }));
    }
}

TEST_CASE("runtime: llamaserver config accepts spill_guard, log_file and kv_pairing_check strictly") {
    const auto unique = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto path = std::filesystem::temp_directory_path() /
                      ("sonder-llamaserver-spill-test-" + std::to_string(unique) + ".json");
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup() {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    } cleanup{path};
    const auto write = [&](const std::string& body) {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out << body;
    };
    // Absent keys keep the defaults (guard on, warn, 256 MiB, pairing check on).
    write(R"({"mode":"spawn","executable":"llama-server"})");
    si::BackendSetup defaults;
    REQUIRE(si::load_llamaserver_config(path.string(), defaults).ok());
    CHECK(defaults.llamaserver_spill_guard);
    CHECK(defaults.llamaserver_spill_policy == "warn");
    CHECK(defaults.llamaserver_spill_threshold_mib == 256);
    CHECK(defaults.llamaserver_spill_baseline_per_1k_ctx_mib == 0);
    CHECK(defaults.llamaserver_log_file.empty());
    CHECK(defaults.llamaserver_kv_pairing_check);

    write(R"({"mode":"spawn","executable":"llama-server","args":["-c","100096"],"log_file":"ls.log",)"
          R"("kv_pairing_check":false,"spill_guard":{"enabled":true,"policy":"auto_fit","threshold_mib":300,)"
          R"("baseline_mib":10,"baseline_per_1k_ctx_mib":2,"sample_interval_ms":2000,"fit_step_factor":0.8,"fit_step_align":512,)"
          R"("fit_min_ctx":16384,"fit_max_attempts":3}})");
    si::BackendSetup setup;
    auto status = si::load_llamaserver_config(path.string(), setup);
    REQUIRE_MESSAGE(status.ok(), status.to_string());
    CHECK(setup.llamaserver_spill_policy == "auto_fit");
    CHECK(setup.llamaserver_spill_threshold_mib == 300);
    CHECK(setup.llamaserver_spill_baseline_mib == 10);
    CHECK(setup.llamaserver_spill_baseline_per_1k_ctx_mib == 2);
    CHECK(setup.llamaserver_spill_sample_interval_ms == 2000);
    CHECK(setup.llamaserver_fit_step_factor == doctest::Approx(0.8));
    CHECK(setup.llamaserver_fit_step_align == 512);
    CHECK(setup.llamaserver_fit_min_ctx == 16384);
    CHECK(setup.llamaserver_fit_max_attempts == 3);
    CHECK(setup.llamaserver_log_file == "ls.log");
    CHECK_FALSE(setup.llamaserver_kv_pairing_check);

    write(R"({"mode":"spawn","executable":"llama-server","spill_guard":{"residency":{"enabled":true,"expect_gpu":true,"min_dedicated_mib":512,"consecutive_samples":4,"eviction_fraction":0.3,"eviction_mib":2048,"on_eviction":"restart","max_eviction_restarts":2}}})");
    si::BackendSetup residency;
    REQUIRE(si::load_llamaserver_config(path.string(), residency).ok());
    CHECK(residency.llamaserver_residency.enabled);
    CHECK(residency.llamaserver_residency.expect_gpu);
    CHECK(residency.llamaserver_residency.min_dedicated_mib == 512);
    CHECK(residency.llamaserver_residency.consecutive_samples == 4);
    CHECK(residency.llamaserver_residency.eviction_fraction == doctest::Approx(0.3));
    CHECK(residency.llamaserver_residency.eviction_mib == 2048);
    CHECK(residency.llamaserver_residency.on_eviction == "restart");
    CHECK(residency.llamaserver_residency.max_eviction_restarts == 2);

    for (const auto* body : {R"({"spill_guard":{"policy":"fit"}})", R"({"spill_guard":{"bogus":1}})",
                             R"({"spill_guard":[]})", R"({"spill_guard":{"threshold_mib":0}})",
                             R"({"spill_guard":{"fit_step_factor":1}})", R"({"spill_guard":{"fit_max_attempts":33}})",
                             R"({"spill_guard":{"sample_interval_ms":5}})", R"({"spill_guard":{"enabled":"yes"}})",
                             R"({"spill_guard":{"baseline_per_1k_ctx_mib":1025}})",
                             R"({"spill_guard":{"baseline_per_1k_ctx_mib":-1}})",
                             R"({"spill_guard":{"residency":{"bogus":1}}})",
                             R"({"spill_guard":{"residency":{"min_dedicated_mib":0}}})",
                             R"({"spill_guard":{"residency":{"consecutive_samples":1001}}})",
                             R"({"spill_guard":{"residency":{"eviction_fraction":1.1}}})",
                             R"({"spill_guard":{"residency":{"eviction_mib":1048577}}})",
                             R"({"spill_guard":{"residency":{"on_eviction":"refuse"}}})",
                             R"({"spill_guard":{"residency":{"max_eviction_restarts":33}}})",
                             R"({"spill_guard":{"residency":{"eviction_fraction":0,"eviction_mib":0}}})",
                             R"({"log_file":7})", R"({"kv_pairing_check":"on"})"}) {
        write(body);
        si::BackendSetup invalid;
        CHECK_MESSAGE(!si::load_llamaserver_config(path.string(), invalid).ok(), body);
    }

#if defined(SONDER_HAS_LLAMASERVER_BACKEND)
    // auto_fit without --ctx-size is rejected before anything is launched.
    si::BackendSetup no_ctx;
    no_ctx.backend = "llamaserver";
    no_ctx.llamaserver_mode = "spawn";
    no_ctx.llamaserver_executable = "llama-server-that-does-not-exist";
    no_ctx.llamaserver_spill_policy = "auto_fit";
    auto made = si::make_backend(no_ctx);
    REQUIRE(made.ok());
    CHECK(made.value()->list_models().status().code() == si::ErrorCode::invalid_argument);
    no_ctx.llamaserver_args = {"-c", "8192"};
    auto with_ctx = si::make_backend(no_ctx);
    REQUIRE(with_ctx.ok());
    const auto runtime = with_ctx.value()->runtime_status();
    REQUIRE(runtime.has_value());
    CHECK(runtime->context.policy == "auto_fit");
    CHECK(runtime->context.configured_ctx == 8192u);
#endif
}

TEST_CASE("runtime: llamaserver host_memory config is parsed strictly and reaches the supervisor") {
    const auto unique = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto path = std::filesystem::temp_directory_path() /
                      ("sonder-llamaserver-hostmem-test-" + std::to_string(unique) + ".json");
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup() {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    } cleanup{path};
    const auto write = [&](const std::string& body) {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out << body;
    };
    write(R"({"mode":"spawn","executable":"llama-server"})");
    si::BackendSetup defaults;
    REQUIRE(si::load_llamaserver_config(path.string(), defaults).ok());
    CHECK(defaults.llamaserver_host_memory.reserve_mib == 2048);
    CHECK_FALSE(defaults.llamaserver_host_memory.override_refusal);
    CHECK_FALSE(defaults.llamaserver_host_memory.floor_enabled);

    write(R"({"mode":"spawn","executable":"llama-server","host_memory":{"reserve_mib":4096,"override_refusal":true,)"
          R"("floor":{"enabled":true,"policy":"restart_smaller_ctx","floor_mib":8192,"resume_mib":12288,)"
          R"("consecutive_samples":3,"sample_interval_ms":2000,"restart_cooldown_ms":30000,"max_restarts":2}}})");
    si::BackendSetup setup;
    auto status = si::load_llamaserver_config(path.string(), setup);
    REQUIRE_MESSAGE(status.ok(), status.to_string());
    const auto& h = setup.llamaserver_host_memory;
    CHECK(h.reserve_mib == 4096);
    CHECK(h.override_refusal);
    CHECK(h.floor_enabled);
    CHECK(h.floor_policy == "restart_smaller_ctx");
    CHECK(h.floor_mib == 8192);
    CHECK(h.resume_mib == 12288);
    CHECK(h.consecutive_samples == 3);
    CHECK(h.sample_interval_ms == 2000);
    CHECK(h.restart_cooldown_ms == 30000);
    CHECK(h.max_restarts == 2);

    for (const char* body : {R"({"host_memory":7})", R"({"host_memory":{"bogus":1}})",
                             R"({"host_memory":{"reserve_mib":-1}})", R"({"host_memory":{"override_refusal":"yes"}})",
                             R"({"host_memory":{"floor":{"enabled":true}}})",
                             R"({"host_memory":{"floor":{"policy":"kill"}}})",
                             R"({"host_memory":{"floor":{"floor_mib":10,"resume_mib":5}}})",
                             R"({"host_memory":{"floor":{"consecutive_samples":0}}})",
                             R"({"host_memory":{"floor":{"unknown":1}}})"}) {
        write(body);
        si::BackendSetup invalid;
        CHECK_MESSAGE(!si::load_llamaserver_config(path.string(), invalid).ok(), body);
    }

#if defined(SONDER_HAS_LLAMASERVER_BACKEND)
    // A configured profile reaches the supervisor: an estimate larger than any
    // host's memory is refused before the (nonexistent) executable is spawned.
    si::BackendSetup refused = setup;
    refused.backend = "llamaserver";
    refused.llamaserver_mode = "spawn";
    refused.llamaserver_executable = "llama-server-that-does-not-exist";
    refused.llamaserver_host_memory.override_refusal = false;
    refused.llamaserver_host_memory.floor_enabled = false;
    refused.llamaserver_host_memory.estimated_resident_bytes = 1ull << 60;
    refused.llamaserver_host_memory.estimated_private_bytes = 1ull << 40;
    auto made = si::make_backend(refused);
    REQUIRE(made.ok());
    const auto listed = made.value()->list_models();
    REQUIRE_FALSE(listed.ok());
    CHECK(listed.status().message().find("host memory admission refused") != std::string::npos);

    // Without an estimate nothing is checked, so the failure is the missing executable instead.
    si::BackendSetup none = refused;
    none.llamaserver_host_memory.estimated_resident_bytes = 0;
    none.llamaserver_host_memory.estimated_private_bytes = 0;
    auto unchecked = si::make_backend(none);
    REQUIRE(unchecked.ok());
    const auto missing = unchecked.value()->list_models();
    REQUIRE_FALSE(missing.ok());
    CHECK(missing.status().message().find("host memory admission refused") == std::string::npos);

    // An unknown policy cannot reach a running supervisor.
    si::BackendSetup bad_policy = refused;
    bad_policy.llamaserver_host_memory.floor_policy = "kill";
    auto bad = si::make_backend(bad_policy);
    REQUIRE(bad.ok());
    CHECK(bad.value()->list_models().status().code() == si::ErrorCode::invalid_argument);
#endif
}
