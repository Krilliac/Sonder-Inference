// sonder-infer generate/chat/bench: --telemetry-level (and the engine's
// TelemetryBus) must reach the backends built through make_backend(), as
// `serve` does (VIS-00). Without it the llamacpp backend is built at the
// default level and backend.layer.timing / backend.operator.activity can never
// fire from the CLI. With no model loaded the observable seam is the backend's
// layer_telemetry capability, which llamacpp configures only at deep.
#include <doctest/doctest.h>

#include <memory>
#include <string>
#include <vector>

#include "cli_runtime.hpp"

namespace si = sonder::inference;
namespace ic = sonder::infer_cli;

#if defined(SONDER_HAS_SERVER) && defined(SONDER_HAS_LLAMACPP_BACKEND)
namespace {

bool layer_telemetry_configured(const std::string& level) {
    sonder::cli::Args a;
    a.command = "generate";
    a.values["telemetry-level"] = level;
    ic::BackendChoice choice;
    choice.backend = "llamacpp";
    std::unique_ptr<si::Engine> engine;
    int rc = 0;
    REQUIRE(ic::build_engine("generate", a, true, choice, engine, rc));
    REQUIRE(engine != nullptr);
    auto backend = engine->find_backend("llamacpp");
    REQUIRE(backend != nullptr);
    for (const auto& e : backend->capability_statuses()) {
        if (e.first == "layer_telemetry") return e.second.configured == si::CapabilityState::yes;
    }
    FAIL("llamacpp backend reports no layer_telemetry capability status");
    return false;
}

}  // namespace

TEST_CASE("cli --telemetry-level deep reaches the llamacpp backend (layer/operator emitters configured)") {
    CHECK(layer_telemetry_configured("deep"));
}

TEST_CASE("cli --telemetry-level standard/metrics/off keeps llamacpp layer telemetry off") {
    for (const char* level : {"off", "metrics", "standard"}) {
        CAPTURE(level);
        CHECK_FALSE(layer_telemetry_configured(level));
    }
}

TEST_CASE("cli backend setup carries the engine's bus and id (kv.sequence.usage run_id/session_id)") {
    sonder::cli::Args a;
    a.command = "generate";
    a.values["telemetry-level"] = "standard";
    ic::BackendChoice choice;
    choice.backend = "llamacpp";
    std::unique_ptr<si::Engine> engine;
    int rc = 0;
    REQUIRE(ic::build_engine("generate", a, true, choice, engine, rc));
    REQUIRE(engine != nullptr);
    const si::BackendSetup with_bus =
        ic::make_cli_backend_setup("llamacpp", choice, si::TelemetryLevel::standard, *engine, true);
    CHECK(with_bus.telemetry_bus == &engine->telemetry());
    CHECK_FALSE(engine->engine_id().empty());
    CHECK(with_bus.telemetry_engine_id == engine->engine_id());
    const si::BackendSetup no_bus =
        ic::make_cli_backend_setup("llamacpp", choice, si::TelemetryLevel::standard, *engine, false);
    CHECK(no_bus.telemetry_bus == nullptr);
    CHECK(no_bus.telemetry_engine_id.empty());
}
#endif
