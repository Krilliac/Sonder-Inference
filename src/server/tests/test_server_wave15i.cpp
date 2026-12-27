// Wave-15I server unit tests exercising REAL production helper functions:
//   - SI-02: detail::is_terminal_sse_frame (W3C multi-line SSE parser)
//   - SI-03: detail::is_partial_gpu_offload (0, partial, full, overrides, CPU output)
//   - SI-06: detail::compute_exact_kv_blocks (odd bpt, zero block size, UINT64_MAX overflow)

#include <doctest/doctest.h>

#include <cstdint>
#include <limits>
#include <optional>

#include "../src/server_endpoints.hpp"
#include "../src/wave15i_server_helpers.hpp"

namespace {
namespace si = sonder::inference;
namespace det = sonder::inference::server::detail;
}  // namespace

TEST_CASE("wave15i SI-02: production multi-line W3C is_terminal_sse_frame") {
    // Reject non-terminal JSON string deltas and multi-data / incomplete frames.
    CHECK_FALSE(det::is_terminal_sse_frame("data: {\"delta\":\"data: [DONE]\"}\n\n"));
    CHECK_FALSE(det::is_terminal_sse_frame("data: {\"delta\":\"event: message_stop\\ndata: [DONE]\"}\n\n"));
    CHECK_FALSE(det::is_terminal_sse_frame("data: [DONE]\n"));
    CHECK_FALSE(det::is_terminal_sse_frame("data: [DONE]\ndata: extra\n\n"));
    CHECK_FALSE(det::is_terminal_sse_frame("event: message_delta\ndata: {\"delta\":\"ok\"}\n\n"));
    CHECK_FALSE(det::is_terminal_sse_frame(": keepalive\n\n"));

    // Accept exact terminal frames including leading id:/retry:/comment lines and optional space after ':'.
    CHECK(det::is_terminal_sse_frame("data: [DONE]\n\n"));
    CHECK(det::is_terminal_sse_frame("data: [DONE]\r\n\r\n"));
    CHECK(det::is_terminal_sse_frame(": keepalive\ndata:[DONE]\n\n"));
    CHECK(det::is_terminal_sse_frame("id: 42\nevent: response.completed\ndata: {\"ok\":true}\n\n"));
    CHECK(det::is_terminal_sse_frame("retry: 1000\nevent:message_stop\ndata: {}\r\n\r\n"));
    CHECK(det::is_terminal_sse_frame("event: response.incomplete\ndata: {}\n\n"));
    CHECK(det::is_terminal_sse_frame("id: 7\n: comment\ndata: [DONE]\n\n"));
}

TEST_CASE("wave15i SI-03: production is_partial_gpu_offload classification") {
    CHECK_FALSE(det::is_partial_gpu_offload(std::nullopt));

    si::ModelOffloadSummary cpu{};
    cpu.gpu_layers = 0;
    cpu.total_layers = 32;
    cpu.output_on_gpu = false;
    CHECK_FALSE(det::is_partial_gpu_offload(cpu));

    si::ModelOffloadSummary partial{};
    partial.gpu_layers = 10;
    partial.total_layers = 32;
    partial.output_on_gpu = true;
    CHECK(det::is_partial_gpu_offload(partial));

    si::ModelOffloadSummary full{};
    full.gpu_layers = 32;
    full.total_layers = 32;
    full.output_on_gpu = true;
    full.tensor_overrides = false;
    CHECK_FALSE(det::is_partial_gpu_offload(full));

    si::ModelOffloadSummary overrides = full;
    overrides.tensor_overrides = true;
    CHECK(det::is_partial_gpu_offload(overrides));

    si::ModelOffloadSummary cpu_out = full;
    cpu_out.output_on_gpu = false;
    CHECK(det::is_partial_gpu_offload(cpu_out));
}

TEST_CASE("wave15i SI-06: production compute_exact_kv_blocks overflow-safe arithmetic") {
    CHECK(det::compute_exact_kv_blocks(64u, 5u, 16u) == 0u);  // 5 * 16 = 80 > 64
    CHECK(det::compute_exact_kv_blocks(80u, 5u, 16u) == 1u);
    CHECK(det::compute_exact_kv_blocks(64u, 4u, 16u) == 1u);
    CHECK(det::compute_exact_kv_blocks(64u, 3u, 16u) == 1u);  // 3 * 16 = 48 <= 64
    CHECK(det::compute_exact_kv_blocks(64u, 2u, 16u) == 2u);
    CHECK(det::compute_exact_kv_blocks(64u, 1u, 16u) == 4u);
    CHECK(det::compute_exact_kv_blocks(64u, 0u, 16u) == 0u);
    CHECK(det::compute_exact_kv_blocks(64u, 5u, 0u) == 0u);
    CHECK(det::compute_exact_kv_blocks(64u, std::numeric_limits<std::uint64_t>::max(), 16u) == 0u);
}

TEST_CASE("wave15k Seam 4: effective device_policy published in health and node JSON") {
    si::server::ServerOptions opts;
    opts.device = "igpu-only";
    det::ModelResidency residency(
        {},
        [](const std::string&) { return si::Status(si::ErrorCode::not_found, "none"); },
        [](det::Eviction&) {});
    const std::string inst = "inst-1";
    const std::string node = "node-1";
    const det::HealthSnapshot hs{
        opts, det::State::ready, false, "", nullptr, residency, {}, 0, 0, {0, 0, 0},
        {}, inst, node, std::chrono::steady_clock::now(), true, {}, {}, {}, {}};
    const det::NodeSnapshot ns{opts, false, "", nullptr, residency, inst, node, true};

    CHECK(det::build_health_body(hs).find("device_policy")->as_string() == "igpu-only");
    CHECK(det::build_node_body(ns).find("device_policy")->as_string() == "igpu-only");

    opts.device = "gpu:0";
    CHECK(det::build_health_body(hs).find("device_policy")->as_string() == "dgpu-preferred");
    CHECK(det::build_node_body(ns).find("device_policy")->as_string() == "dgpu-preferred");

    opts.device = "cpu-only";
    CHECK(det::build_health_body(hs).find("device_policy")->as_string() == "cpu-only");
    CHECK(det::build_node_body(ns).find("device_policy")->as_string() == "cpu-only");

    opts.device = "auto";
    si::server::ModelProfileBinding cpu_binding;
    cpu_binding.model = "m";
    cpu_binding.devices = {"cpu"};
    opts.profile_bindings.push_back(cpu_binding);
    CHECK(det::build_health_body(hs).find("device_policy")->as_string() == "cpu-only");
}
