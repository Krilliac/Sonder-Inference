// CPU-only Wave 16D production contracts. No accelerator kernels or model files.
#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "speculation_transition.hpp"
#include "wave15k_diag_helpers.hpp"

namespace wave16d_planner {
namespace lc = sonder::backends::llamacpp;
using P = lc::BatchPlannerDiagnostics;

TEST_CASE("wave16d recovery guards both signed operations and keeps block boundaries") {
    using Mode = lc::SlotSpecMode;
    constexpr auto max = std::numeric_limits<std::int64_t>::max();
    lc::SpeculationReactivationPolicy p;
    const auto required = [&](std::size_t n) {
        return lc::RequiredRemainingTokensForRecovery(Mode::kSuffix, n, p);
    };
    CHECK(required(4095) == 16);
    CHECK(required(4096) == 18);
    CHECK(required(std::numeric_limits<std::size_t>::max()) == 80);
    p.min_remaining_tokens_history = max;
    p.extra_remaining_per_4k_history = 1;
    CHECK(required(4096) == max);
    p.min_remaining_tokens_history = 7;
    p.extra_remaining_per_4k_history = max;
    CHECK(required(0) == 7);
    CHECK(required(8192) == max);
    p.extra_remaining_per_4k_history = (max - 7) / 2;
    CHECK(required(8192) == max);
    --p.extra_remaining_per_4k_history;
    CHECK(required(8192) == max - 2);
    p.min_remaining_tokens_history = std::numeric_limits<std::int64_t>::min();
    p.extra_remaining_per_4k_history = -1;
    CHECK(required(131072) == 1);
    CHECK(lc::RequiredRemainingTokensForRecovery(Mode::kNone, 0, p) == max);
    CHECK(lc::RequiredRemainingTokensForRecovery(Mode::kDraftMtp, 4096, p) == 8);
}

TEST_CASE("wave16d all sixteen planner and estimator sums saturate independently") {
    constexpr std::array<std::uint64_t P::*, 16> sums{
        &P::planned_steps, &P::observed_steps, &P::floor_bound_steps, &P::starvation_floor_steps,
        &P::min_chunk_floor_steps, &P::retry_steps, &P::aborted_plans, &P::active_preemptions,
        &P::preemption_spills, &P::preemption_recomputes, &P::preemption_budget_exceeded,
        &P::preemption_requeue_limit_hits, &P::preemption_protected_bypasses,
        &P::estimator_total_samples, &P::estimator_decode_samples, &P::estimator_mixed_samples};
    constexpr auto max = std::numeric_limits<std::uint64_t>::max();
    for (std::size_t i = 0; i < sums.size(); ++i) {
        CAPTURE(i);
        const auto member = sums[i];
        std::array<lc::ModelBackendStatsSnapshot, 2> models{};
        const auto sum = [&](std::uint64_t a, std::uint64_t b) {
            models[0].batch_planner.*member = a;
            models[1].batch_planner.*member = b;
            return lc::AggregateModelBackendStats(models).batch_planner.*member;
        };
        CHECK(sum(17, 23) == 40);
        CHECK(sum(max - 2, 2) == max);
        CHECK(sum(max - 1, 2) == max);
        CHECK(sum(max, max) == max);
    }
}

TEST_CASE("wave16d planner emits exactly 36 keys with nullable costs and a closed reason vocabulary") {
    constexpr std::array<std::string_view, 36> keys{
        "planned_steps", "observed_steps", "floor_bound_steps", "starvation_floor_steps", "min_chunk_floor_steps",
        "retry_steps", "aborted_plans", "active_preemptions", "preemption_spills", "preemption_recomputes",
        "preemption_budget_exceeded", "preemption_requeue_limit_hits", "preemption_protected_bypasses",
        "last_preemption_recompute_cost_us", "last_preemption_spill_cost_us", "last_preemption_used_spill",
        "last_victim_action", "last_predicted_step_ms", "last_observed_step_ms", "last_target_itl_ms",
        "last_effective_budget", "last_prefill_budget", "last_used_cost_estimator", "last_used_fallback_default",
        "estimator_total_samples", "estimator_decode_samples", "estimator_mixed_samples", "estimator_last_observed_ms",
        "estimator_base_ms", "estimator_ms_per_decode_token", "estimator_ms_per_kv_ktoken", "spec_batch_suspends",
        "spec_permanently_disabled_slots", "spec_max_low_concurrency_steps", "spec_reactivations",
        "spec_last_suspend_reason"};
    P p{};
    const auto empty = lc::BuildBatchPlannerDiagnosticsJson(p);
    REQUIRE(empty.size() == keys.size());
    for (const auto key : keys) REQUIRE(empty.contains(key));
    for (std::size_t i = 13; i < 17; ++i) CHECK(empty.find(keys[i])->is_null());
    constexpr std::array<std::string_view, 13> reasons{
        "none", "multi_request_batch", "pending_request", "exclusive_pending", "cancelled",
        "architecture_unsupported", "mtp_state_drifted", "budget_too_small", "cooldown_active",
        "verify_cost_regression", "slot_invalidated", "history_out_of_sync", "unknown"};
    for (std::size_t i = 0; i < reasons.size(); ++i) {
        p.spec_last_suspend_reason = static_cast<std::uint8_t>(i == 12 ? 255 : i);
        const auto wire = lc::BuildBatchPlannerDiagnosticsJson(p);
        CHECK(wire.find("spec_last_suspend_reason")->as_string() == reasons[i]);
    }
    p.estimator_base_ms = -0.0;
    p.estimator_ms_per_decode_token = std::numeric_limits<double>::quiet_NaN();
    p.estimator_ms_per_kv_ktoken = std::numeric_limits<double>::infinity();
    p.estimator_last_observed_ms = -1.0;
    const auto wire = lc::BuildBatchPlannerDiagnosticsJson(p);
    for (const auto key : {"estimator_base_ms", "estimator_ms_per_decode_token",
                           "estimator_ms_per_kv_ktoken", "estimator_last_observed_ms"}) {
        const auto value = wire.find(key)->as_double(-1.0);
        CHECK(value == 0.0);
        CHECK_FALSE(std::signbit(value));
    }
}

TEST_CASE("wave16d planner preserves sampled costs, maximum and last nonzero reason across models") {
    std::array<lc::ModelBackendStatsSnapshot, 3> models{};
    auto& a = models[0].batch_planner;
    auto& b = models[1].batch_planner;
    a.estimator_total_samples = 1;
    a.estimator_base_ms = 1.0;
    a.spec_last_suspend_reason = 9;
    a.preemption_spills = 1;
    a.last_preemption_used_spill = true;
    a.last_preemption_recompute_cost_us = 37;
    a.last_preemption_spill_cost_us = 19;
    a.spec_max_low_concurrency_steps = 7;
    b.spec_max_low_concurrency_steps = 3;
    b.estimator_total_samples = 2;
    b.estimator_base_ms = 2.5;
    b.estimator_ms_per_decode_token = 0.25;
    b.estimator_ms_per_kv_ktoken = 0.125;
    b.spec_last_suspend_reason = 2;
    models[2].batch_planner.estimator_base_ms = 99.0;  // no samples
    for (auto member : {&P::spec_batch_suspends, &P::spec_permanently_disabled_slots, &P::spec_reactivations}) {
        a.*member = std::numeric_limits<std::uint64_t>::max();
        b.*member = 1;
    }
    const auto wire = lc::BuildBatchPlannerDiagnosticsJson(lc::AggregateModelBackendStats(models).batch_planner);
    REQUIRE(wire.size() == 36);
    CHECK(wire.find("last_victim_action")->as_string() == "spill");
    CHECK(wire.find("last_preemption_recompute_cost_us")->as_double() == 37.0);
    CHECK(wire.find("last_preemption_spill_cost_us")->as_double() == 19.0);
    CHECK(wire.find("estimator_base_ms")->as_double() == 2.5);
    CHECK(wire.find("estimator_ms_per_decode_token")->as_double() == 0.25);
    CHECK(wire.find("estimator_ms_per_kv_ktoken")->as_double() == 0.125);
    CHECK(wire.find("spec_max_low_concurrency_steps")->as_uint() == 7);
    CHECK(wire.find("spec_last_suspend_reason")->as_string() == "pending_request");
    for (const auto key : {"spec_batch_suspends", "spec_permanently_disabled_slots", "spec_reactivations"}) {
        CHECK(wire.find(key)->as_uint() == std::numeric_limits<std::uint64_t>::max());
    }
}
}  // namespace wave16d_planner

#include "llamacpp_internal.hpp"
#include "reasoning_budget_controller.hpp"
#include "suffix_matcher.hpp"

namespace wave16d_suffix_budget_cases {
namespace lc = sonder::backends::llamacpp;
namespace detail = sonder::inference::llamacpp_detail;

TEST_CASE("wave16d S1: current matcher compaction gauge survives polling and resets on replacement") {
    auto matcher = std::make_unique<lc::SuffixMatcher>(64u, 64u);
    const std::array<lc::Token, 65> tokens{};
    matcher->IngestSessionSequence(tokens);
    const std::uint64_t first = matcher->session_ring_compactions();
    REQUIRE(first > 0u);
    CHECK(matcher->session_ring_compactions() == first);
    CHECK(matcher->session_ring_compactions() == first);
    matcher = std::make_unique<lc::SuffixMatcher>(64u, 64u);
    CHECK(matcher->session_ring_compactions() == 0u);
}

TEST_CASE("wave16d S1: aggregate uses the maximum active latest-matcher gauge") {
    std::array<lc::ModelBackendStatsSnapshot, 3> snapshots{};
    snapshots[0].suffix_cost.active = true;
    snapshots[0].suffix_cost.latest_matcher_session_ring_compactions = 7u;
    snapshots[1].suffix_cost.active = true;
    snapshots[1].suffix_cost.latest_matcher_session_ring_compactions = 11u;
    snapshots[2].suffix_cost.latest_matcher_session_ring_compactions =
        std::numeric_limits<std::uint64_t>::max();  // inactive snapshot is ignored
    const auto first = lc::AggregateModelBackendStats(snapshots);
    CHECK(first.suffix_cost.active);
    CHECK(first.suffix_cost.latest_matcher_session_ring_compactions == 11u);
    CHECK(lc::AggregateModelBackendStats(snapshots).suffix_cost.latest_matcher_session_ring_compactions == 11u);
    snapshots[0].suffix_cost.latest_matcher_session_ring_compactions = 0u;
    snapshots[1].suffix_cost.latest_matcher_session_ring_compactions = 0u;
    CHECK(lc::AggregateModelBackendStats(snapshots).suffix_cost.latest_matcher_session_ring_compactions == 0u);
    snapshots[0].suffix_cost.active = false;
    snapshots[1].suffix_cost.active = false;
    const auto inactive = lc::AggregateModelBackendStats(snapshots);
    CHECK_FALSE(inactive.suffix_cost.active);
    CHECK(inactive.suffix_cost.latest_matcher_session_ring_compactions == 0u);
}

// Borrows the request-local mutable gate and immutable pieces. Owns its UTF-8
// buffer/result; returns the string by value. Called synchronously on one test
// thread; no shared state. Allocations belong only to this synthetic test driver.
std::string feed_budget(detail::BudgetTokenGate& gate, const std::vector<std::string>& pieces) {
    lc::Utf8StreamBuffer utf8;
    std::string delivered;
    const lc::TokenCallback on_token = [&](const lc::TokenEvent& ev) {
        const auto step = gate.OnEvent(ev.token, ev.text, ev.utf8_pending_bytes);
        if (step.verdict == detail::BudgetTokenGate::Verdict::kDrop) return false;
        delivered.append(step.text);
        return step.verdict != detail::BudgetTokenGate::Verdict::kDeliverThenStop;
    };
    std::int32_t consumed = 0;
    for (const auto& piece : pieces) {
        lc::TokenEvent ev;
        ev.token = 100 + consumed;
        ev.index = consumed;
        lc::PushTokenPiece(utf8, piece, ev);
        ++consumed;
        if (!on_token(ev)) break;
    }
    lc::FlushUtf8Tail(utf8, &on_token, consumed);
    if (!gate.tripped()) delivered += gate.TakeHeld();
    return delivered;
}

TEST_CASE("wave16d S2: bounded UTF-8 wait identifies the dropped character before token replay") {
    detail::BudgetTokenGate gate(2, true, 64u, {});
    const std::string delivered = feed_budget(gate, {"a", "\xE2", "", "", "", "z"});
    REQUIRE(gate.tripped());
    CHECK(gate.controller().tripped_mid_character());
    CHECK(delivered == "a");
    CHECK(gate.TakeResumeTokens() == std::vector<lc::Token>{100});
    CHECK(gate.dropped_tail_tokens() == 4u);
    CHECK(gate.OnEvent(106, "z", 0u).verdict == detail::BudgetTokenGate::Verdict::kDrop);
}

TEST_CASE("wave16d S2: clean boundaries partial tags and natural ends are not mid-character") {
    SUBCASE("split character completes within the wait bound") {
        detail::BudgetTokenGate gate(1, true, 64u, {});
        CHECK(feed_budget(gate, {"\xF0", "\x9F", "\x98", "\x80", "z"}) == "\xF0\x9F\x98\x80");
        REQUIRE(gate.tripped());
        CHECK_FALSE(gate.controller().tripped_mid_character());
        CHECK(gate.TakeResumeTokens() == std::vector<lc::Token>{100, 101, 102, 103});
        CHECK(gate.dropped_tail_tokens() == 0u);
    }
    SUBCASE("partial close tag alone exhausts the wait") {
        detail::BudgetTokenGate gate(2, true, 64u, {});
        CHECK(feed_budget(gate, {"a", "<", "/", "th", "in", "k>"}) == "a");
        REQUIRE(gate.tripped());
        CHECK_FALSE(gate.controller().tripped_mid_character());
        CHECK(gate.TakeResumeTokens() == std::vector<lc::Token>{100});
        CHECK(gate.dropped_tail_tokens() == 4u);
    }
    SUBCASE("model closes reasoning naturally") {
        detail::BudgetTokenGate gate(10, true, 64u, {});
        CHECK(feed_budget(gate, {"a", "</think>", "answer"}) == "a</think>answer");
        CHECK_FALSE(gate.tripped());
        CHECK_FALSE(gate.controller().tripped_mid_character());
    }
    SUBCASE("generation ends before the budget trips") {
        detail::BudgetTokenGate gate(100, true, 64u, {});
        CHECK(feed_budget(gate, {"a", "\xE2"}) == "a\xE2");
        CHECK_FALSE(gate.tripped());
        CHECK_FALSE(gate.controller().tripped_mid_character());
    }
}
}  // namespace wave16d_suffix_budget_cases

#if defined(SONDER_HAS_LLAMASERVER_BACKEND)
#include "backends/llamaserver/supervisor.hpp"

TEST_CASE("wave16d S4: health snapshots share a bounded queue beyond supervisor lifetime") {
    namespace ls = sonder::inference::llamaserver;
    sonder::inference::BackendRuntimeStatus first;
    sonder::inference::BackendRuntimeStatus second;
    {
        ls::SupervisorOptions opts;
        opts.spill_guard.enabled = false;
        ls::Supervisor supervisor(std::move(opts));
        const auto events = supervisor.runtime_events();
        for (int i = 0; i < 66; ++i) events->push("synthetic", {{"sequence", i}});
        first = supervisor.runtime_status();
        second = supervisor.runtime_status();
        (void)supervisor.child_runtime_status();
    }
    REQUIRE(first.take_events);
    REQUIRE(second.take_events);
    const auto drained = first.take_events();
    REQUIRE(drained.size() == 65);
    for (std::size_t i = 0; i < 64; ++i) {
        REQUIRE(drained[i].second.contains("sequence"));
        CHECK(drained[i].second.find("sequence")->as_int(-1) == static_cast<std::int64_t>(i));
    }
    CHECK(drained.back().first == "backend.metrics.dropped");
    REQUIRE(drained.back().second.contains("dropped_events"));
    CHECK(drained.back().second.find("dropped_events")->as_uint() == 2);
    CHECK(second.take_events().empty());
    CHECK(first.take_events().empty());
}
#endif

#if defined(SONDER_HAS_SERVER)
#include "server/src/grammar_accounting.hpp"
#include "sonder/inference/launch_profile.hpp"
#include "sonder/inference/placement_planner.hpp"

TEST_CASE("wave16d S3: real matcher capacity accounting for streamed and complete feeds") {
    namespace gd = sonder::inference::server::detail;
    namespace gj = sonder::inference::json;
    const auto compiled = gd::gbnf_structured_grammar_engine().compile_json_object();
    REQUIRE(compiled.ok());
    const auto artifact = std::make_shared<const gd::CompiledGrammar>(compiled.value());
    gd::GrammarMatcher matcher(artifact, 4);
    REQUIRE(matcher.bind_for_request().ok());
    gd::GrammarAccounting accounting(&matcher);
    bool rejected = false;
    std::size_t steps = 0;

    SUBCASE("complete exactly at capacity") {
        accounting.accept_chunk("abcd");
        steps = 1;
    }
    SUBCASE("stream exactly at capacity") {
        accounting.accept_chunk("a");
        accounting.accept_chunk("b");
        accounting.accept_chunk("cd");
        steps = 3;
    }
    SUBCASE("stream rejects capacity plus one and retains first failure") {
        accounting.accept_chunk("ab");
        accounting.accept_chunk("cd");
        accounting.accept_chunk("e");
        REQUIRE(accounting.first_failure().has_value());
        const auto first_code = accounting.first_failure()->code();
        const std::string first_message = accounting.first_failure()->message();
        CHECK(first_message == "grammar matcher byte limit exceeded");
        accounting.accept_chunk("f");
        REQUIRE(accounting.first_failure().has_value());
        CHECK(accounting.first_failure()->code() == first_code);
        CHECK(accounting.first_failure()->message() == first_message);
        rejected = true;
        steps = 2;
    }
    SUBCASE("complete full overlimit chunk accepts zero bytes") {
        accounting.accept_chunk("abcde");
        rejected = true;
    }
    SUBCASE("multi-byte complete text counts bytes") {
        accounting.accept_chunk("\xc3\xa9\xc3\xa9");
        steps = 1;
    }
    SUBCASE("split UTF-8 stream counts the same accepted bytes") {
        accounting.accept_chunk(std::string_view("\xc3", 1));
        accounting.accept_chunk(std::string_view("\xa9\xc3", 2));
        accounting.accept_chunk(std::string_view("\xa9", 1));
        steps = 3;
    }
    SUBCASE("multi-byte stream plus one rejected without changing accepted bytes") {
        accounting.accept_chunk("\xc3\xa9");
        accounting.accept_chunk("\xc3\xa9");
        accounting.accept_chunk("x");
        rejected = true;
        steps = 2;
    }

    // Diagnostics are final-only; no caller-visible content enters metadata.
    gj::Object before;
    accounting.append_metadata(before);
    CHECK(before.empty());
    accounting.finish();
    accounting.finish();
    CHECK(matcher.finished());
    CHECK(matcher.token_steps() == steps);
    gj::Object meta;
    accounting.append_metadata(meta);
    REQUIRE(meta.find("grammar_bytes_fed") != nullptr);
    REQUIRE(meta.find("grammar_rejected") != nullptr);
    CHECK(meta.find("grammar_bytes_fed")->as_uint() == (steps == 0 ? 0u : 4u));
    CHECK(meta.find("grammar_rejected")->as_bool() == rejected);
    CHECK(meta.size() == 2);
    CHECK(accounting.first_failure().has_value() == rejected);
}

TEST_CASE("wave16d S3: missing and empty matcher diagnostics") {
    namespace gd = sonder::inference::server::detail;
    namespace gj = sonder::inference::json;
    SUBCASE("absent matcher omits fields even with content") {
        gd::GrammarAccounting accounting(nullptr);
        accounting.accept_chunk("never stored");
        accounting.finish();
        gj::Object meta;
        accounting.append_metadata(meta);
        CHECK(meta.empty());
        CHECK_FALSE(accounting.first_failure().has_value());
    }
    SUBCASE("bound matcher empty output reports zero and no rejection") {
        const auto compiled = gd::gbnf_structured_grammar_engine().compile_json_object();
        REQUIRE(compiled.ok());
        gd::GrammarMatcher matcher(std::make_shared<const gd::CompiledGrammar>(compiled.value()), 1);
        REQUIRE(matcher.bind_for_request().ok());
        gd::GrammarAccounting accounting(&matcher);
        accounting.accept_chunk("");
        accounting.finish();
        gj::Object meta;
        accounting.append_metadata(meta);
        REQUIRE(meta.find("grammar_bytes_fed") != nullptr);
        REQUIRE(meta.find("grammar_rejected") != nullptr);
        CHECK(meta.find("grammar_bytes_fed")->as_uint() == 0u);
        CHECK_FALSE(meta.find("grammar_rejected")->as_bool());
        CHECK(matcher.token_steps() == 0);
    }
    SUBCASE("unbound matcher failure is visible even without its rejected flag") {
        gd::GrammarMatcher matcher(nullptr, 1);
        gd::GrammarAccounting accounting(&matcher);
        accounting.accept_chunk("x");
        REQUIRE(accounting.first_failure().has_value());
        CHECK_FALSE(matcher.rejected());
        accounting.finish();
        gj::Object meta;
        accounting.append_metadata(meta);
        REQUIRE(meta.find("grammar_bytes_fed") != nullptr);
        REQUIRE(meta.find("grammar_rejected") != nullptr);
        CHECK(meta.find("grammar_bytes_fed")->as_uint() == 0u);
        CHECK(meta.find("grammar_rejected")->as_bool());
    }
}

namespace wave16d_b1 {
namespace si = sonder::inference;

// Helpers own their returned byte strings, borrow inputs only for the call,
// and run on the test thread without shared state or host/device probes.
void append_le(std::string& out, std::uint64_t value, unsigned bytes = 8) {
    for (unsigned i = 0; i < bytes; ++i) {
        out.push_back(static_cast<char>((value >> (8u * i)) & 0xffu));
    }
}

void append_string(std::string& out, std::string_view value) {
    append_le(out, static_cast<std::uint64_t>(value.size()));
    out.append(value);
}

std::string scalar(std::string_view key, std::uint64_t value,
                   std::uint32_t type = 4, unsigned bytes = 4) {
    std::string out;
    append_string(out, key);
    append_le(out, type, 4);
    append_le(out, value, bytes);
    return out;
}

std::string architecture() {
    std::string out;
    append_string(out, "general.architecture");
    append_le(out, 8, 4);
    append_string(out, "glm4moe");
    return out;
}

std::string header(const std::vector<std::string>& expert_entries, bool duplicate_architecture = false) {
    std::string out = "GGUF";
    append_le(out, 3, 4);
    append_le(out, 1);  // one F32 tensor, metadata and table only
    append_le(out, static_cast<std::uint64_t>(expert_entries.size()) +
                       (duplicate_architecture ? 3u : 2u));
    out += architecture();
    out += scalar("glm4moe.block_count", 1);
    for (const auto& entry : expert_entries) out += entry;
    if (duplicate_architecture) out += architecture();
    append_string(out, "blk.0.ffn.weight");
    append_le(out, 1, 4);  // rank
    append_le(out, 1);     // shape
    append_le(out, 0, 4);  // F32
    append_le(out, 0);     // offset (no payload read)
    return out;
}

si::PlacementPlan plan(const si::GgufModelInfo& model) {
    si::HostMemory host;
    host.total_physical = si::MemoryReading::known(8ull << 30);
    host.available_physical = si::MemoryReading::known(8ull << 30);
    si::PlacementPlanRequest request;
    request.device_policy = si::DeviceSelectionPolicy::kCpuOnly;
    request.model_path = "synthetic.gguf";
    request.target_ctx_size = 32;
    request.min_ctx_size = 32;
    request.allow_speculative = false;
    request.cpu_logical_cores = 2;
    request.cpu_physical_cores = 2;
    return si::plan_model_placement(model, {}, host, request);
}

void check_wire(const si::PlacementPlan& value, std::uint32_t total, std::uint32_t active) {
    const auto wire = si::placement_plan_to_json(value);
    const auto* pair = wire.find("routed_experts");
    REQUIRE(pair != nullptr);
    REQUIRE(pair->is_object());
    CHECK(pair->as_object().size() == 2);
    const auto* total_value = pair->find("total");
    const auto* active_value = pair->find("active");
    REQUIRE(total_value != nullptr);
    REQUIRE(active_value != nullptr);
    CHECK(total_value->is_integer());
    CHECK(active_value->is_integer());
    CHECK(total_value->as_uint() == total);
    CHECK(active_value->as_uint() == active);
}
}  // namespace wave16d_b1

TEST_CASE("wave16d B1 forwards inspected 8/2 routed counts independently of shared experts") {
    namespace b1 = wave16d_b1;
    for (const auto shared : {1u, 2u}) {
        auto inspected = b1::si::parse_gguf_model_info(b1::header({
            b1::scalar("glm4moe.expert_count", 8),
            b1::scalar("glm4moe.expert_used_count", 2),
            b1::scalar("glm4moe.expert_shared_count", shared)}));
        REQUIRE(inspected.ok());
        REQUIRE(inspected->routed_experts.has_value());
        CHECK(inspected->routed_experts->total == 8);
        CHECK(inspected->routed_experts->active == 2);
        const auto planned = b1::plan(inspected.value());
        REQUIRE(planned.routed_experts.has_value());
        CHECK(planned.routed_experts->total == 8);
        CHECK(planned.routed_experts->active == 2);
        // The plan owns a copy, independent of the inspected model's lifetime.
        inspected->routed_experts.reset();
        b1::check_wire(planned, 8, 2);
    }
}

TEST_CASE("wave16d B1 omits invalid and unavailable routed GGUF observations") {
    namespace b1 = wave16d_b1;
    const auto total = b1::scalar("glm4moe.expert_count", 8);
    const auto active = b1::scalar("glm4moe.expert_used_count", 2);
    const std::vector<std::vector<std::string>> cases{
        {},  // dense/old header
        {total},
        {active},
        {total, b1::scalar("glm4moe.expert_used_count", 9)},
        {total, b1::scalar("glm4moe.expert_used_count", 0)},
        {b1::scalar("glm4moe.expert_count", 0), active},
        {total, b1::scalar("glm4moe.expert_used_count", 0x40000000u, 6)}, // float32 2.0
        {total, b1::scalar("glm4moe.expert_used_count", 1, 7, 1)}, // bool
        {total, total, active},
        {total, active, active},
        {b1::scalar("qwen3.8.expert_count", 8), b1::scalar("qwen3.8.expert_used_count", 2)},
        {b1::scalar("glm4moe.expert_count", 0x100000000ull, 10, 8), active},
    };
    for (std::size_t i = 0; i < cases.size(); ++i) {
        CAPTURE(i);
        const auto inspected = b1::si::parse_gguf_model_info(b1::header(cases[i]));
        REQUIRE(inspected.ok());
        CHECK_FALSE(inspected->routed_experts.has_value());
        const auto planned = b1::plan(inspected.value());
        CHECK_FALSE(planned.routed_experts.has_value());
        CHECK_FALSE(b1::si::placement_plan_to_json(planned).contains("routed_experts"));
    }
    const auto duplicate_arch = b1::si::parse_gguf_model_info(b1::header({total, active}, true));
    REQUIRE(duplicate_arch.ok());
    CHECK_FALSE(duplicate_arch->routed_experts.has_value());
    CHECK_FALSE(b1::si::placement_plan_to_json(b1::plan(duplicate_arch.value())).contains("routed_experts"));
}

TEST_CASE("wave16d B1 preserves UINT32_MAX integer counts through the full path") {
    namespace b1 = wave16d_b1;
    const auto max = std::numeric_limits<std::uint32_t>::max();
    const auto inspected = b1::si::parse_gguf_model_info(b1::header({
        b1::scalar("glm4moe.expert_count", max), b1::scalar("glm4moe.expert_used_count", max)}));
    REQUIRE(inspected.ok());
    REQUIRE(inspected->routed_experts.has_value());
    b1::check_wire(b1::plan(inspected.value()), max, max);
}

TEST_CASE("wave16d B1 validates manually constructed model and plan counts") {
    namespace b1 = wave16d_b1;
    const std::vector<b1::si::RoutedExpertCounts> invalid{{0, 0}, {8, 0}, {0, 2}, {8, 9}};
    for (const auto& counts : invalid) {
        b1::si::GgufModelInfo model;
        model.routed_experts = counts;
        const auto planned = b1::plan(model);
        CHECK_FALSE(planned.routed_experts.has_value());
        CHECK_FALSE(b1::si::placement_plan_to_json(planned).contains("routed_experts"));
        b1::si::PlacementPlan constructed;
        constructed.routed_experts = counts;
        CHECK_FALSE(b1::si::placement_plan_to_json(constructed).contains("routed_experts"));
    }
    CHECK_FALSE(b1::si::placement_plan_to_json(b1::si::PlacementPlan{}).contains("routed_experts"));
}
#endif

#include <cstring>
#include <tuple>
#include "cplm_model_compat.hpp"
#include "cplm_sidecar.hpp"

namespace wave29_glm4moe_cplm {
namespace lc = sonder::backends::llamacpp;

std::vector<std::uint8_t> BuildMinRansSafetensors(std::string_view bos_token_id) {
    using Entry = std::tuple<std::string, std::string, std::vector<std::uint64_t>, std::vector<std::uint8_t>>;
    const auto f32 = [](std::size_t n, float v) {
        std::vector<std::uint8_t> b(n * 4u);
        for (std::size_t i = 0; i < n; ++i) std::memcpy(b.data() + i * 4u, &v, 4u);
        return b;
    };
    constexpr std::size_t d = 16u;
    constexpr std::size_t dc = 8u;
    const std::vector<Entry> entries = {
        {"cplm_head.q_sym_proj.weight", "F32", {dc, d}, f32(dc * d, 0.01F)},
        {"cplm_head.k_sym_proj.weight", "F32", {dc, d}, f32(dc * d, 0.01F)},
        {"cplm_head.q_sym_norm.weight", "F32", {dc}, f32(dc, 1.0F)},
        {"cplm_head.k_sym_norm.weight", "F32", {dc}, f32(dc, 1.0F)},
        {"cplm_head.w_copy_sym", "F32", {d}, f32(d, 0.01F)},
        {"cplm_head.copy_sym_bias", "F32", {1u}, f32(1u, 0.0F)},
        {"cplm_head.k_sym_sink", "F32", {dc}, f32(dc, 0.01F)},
        {"cplm_head.sink_sym_bias", "F32", {1u}, f32(1u, 0.0F)},
        {"cplm_head.q_ind_proj.weight", "F32", {dc, d}, f32(dc * d, 0.01F)},
        {"cplm_head.k_ind_proj.weight", "F32", {dc, d}, f32(dc * d, 0.01F)},
        {"cplm_head.q_ind_norm.weight", "F32", {dc}, f32(dc, 1.0F)},
        {"cplm_head.k_ind_norm.weight", "F32", {dc}, f32(dc, 1.0F)},
        {"cplm_head.w_copy_ind", "F32", {d}, f32(d, 0.01F)},
        {"cplm_head.copy_ind_bias", "F32", {1u}, f32(1u, 0.0F)},
        {"cplm_head.k_ind_sink", "F32", {dc}, f32(dc, 0.01F)},
        {"cplm_head.sink_ind_bias", "F32", {1u}, f32(1u, 0.0F)},
        {"cplm_head.sink_ind_len_scale", "F32", {1u}, f32(1u, 0.0F)},
        {"cplm_head.ssmax_ind", "F32", {1u}, f32(1u, 0.0F)},
        {"cplm_head.sfx_weights", "F32", {3u}, f32(3u, 0.0F)},
        {"cplm_head.raw_recency", "F32", {1u}, f32(1u, 0.0F)},
        {"cplm_head.router_gate_prior", "F32", {10u, 2u}, f32(20u, 0.0F)},
        {"cplm_head.router_gate_fc1.weight", "F32", {16u, 10u}, f32(160u, 0.0F)},
        {"cplm_head.router_gate_fc1.bias", "F32", {16u}, f32(16u, 0.0F)},
        {"cplm_head.router_gate_fc2.weight", "F32", {2u, 16u}, f32(32u, 0.0F)},
        {"cplm_head.novel_lex_gate_proj.weight", "F32", {1u, 15u}, f32(15u, 0.0F)},
        {"cplm_head.novel_lex_gate_proj.bias", "F32", {1u}, f32(1u, 0.0F)},
        {"cplm_head.raw_beta_skip", "F32", {1u}, f32(1u, 0.0F)},
    };
    std::string meta = "{\"orrery_cplm_dim\":\"8\""
                       ",\"orrery_cplm_use_induction\":\"1\""
                       ",\"orrery_cplm_use_uncertainty_gate\":\"1\""
                       ",\"orrery_cplm_use_novel_lexical_mem\":\"1\""
                       ",\"orrery_cplm_use_mkn_backoff\":\"1\""
                       ",\"orrery_cplm_use_skip_bigram\":\"1\""
                       ",\"orrery_cplm_lex_format\":\"rans_v1\""
                       ",\"orrery_bos_token_id\":\"" + std::string(bos_token_id) + "\"}";
    std::string hdr = "{\"__metadata__\":" + meta;
    std::uint64_t off = 0u;
    std::vector<std::uint8_t> payload;
    for (const auto& [name, dtype, shape, data] : entries) {
        hdr += ",\"" + name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":[";
        for (std::size_t i = 0; i < shape.size(); ++i) {
            if (i > 0u) hdr.push_back(',');
            hdr += std::to_string(shape[i]);
        }
        const std::uint64_t end = off + data.size();
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(end) + "]}";
        off = end;
        payload.insert(payload.end(), data.begin(), data.end());
    }
    hdr.push_back('}');
    std::vector<std::uint8_t> out(8u + hdr.size() + payload.size());
    const std::uint64_t hlen = hdr.size();
    for (int i = 0; i < 8; ++i) {
        out[static_cast<std::size_t>(i)] = static_cast<std::uint8_t>((hlen >> (8 * i)) & 0xFFu);
    }
    std::memcpy(out.data() + 8u, hdr.data(), hdr.size());
    std::memcpy(out.data() + 8u + hdr.size(), payload.data(), payload.size());
    return out;
}

TEST_CASE("wave29 glm4moe CPLM normalized embeddings gate, companion metadata matching, and OCSR14 sep==15 guard") {
    CHECK(lc::CplmSupportsNormalizedEmbeddings("qwen3"));
    CHECK(lc::CplmSupportsNormalizedEmbeddings("glm4moe"));
    CHECK_FALSE(lc::CplmSupportsNormalizedEmbeddings("llama"));
    CHECK_FALSE(lc::CplmSupportsNormalizedEmbeddings("qwen3moe"));
    CHECK_FALSE(lc::CplmSupportsNormalizedEmbeddings("GLM4MOE"));
    CHECK_FALSE(lc::CplmSupportsNormalizedEmbeddings(""));

    const lc::CplmCompanionMetadata valid{
        "glm4moe", 2048, 32768, 2048u, 32768u, 15, "2048", "32768", "15", "15", "0"};
    CHECK(lc::CplmCompanionMatchesModel(valid));

    auto qwen = valid;
    qwen.architecture = "qwen3";
    qwen.gguf_hidden = "";
    qwen.gguf_nextn = "";
    CHECK(lc::CplmCompanionMatchesModel(qwen));

    auto bad_sep = valid;
    bad_sep.sidecar_sep = 14;
    CHECK_FALSE(lc::CplmCompanionMatchesModel(bad_sep));

    auto omitted_sep_glm = valid;
    omitted_sep_glm.sidecar_sep = -1;
    CHECK_FALSE(lc::CplmCompanionMatchesModel(omitted_sep_glm));

    auto bad_fim = valid;
    bad_fim.gguf_fim_sep = "14";
    CHECK_FALSE(lc::CplmCompanionMatchesModel(bad_fim));

    auto bad_nextn = valid;
    bad_nextn.gguf_nextn = "1";
    CHECK_FALSE(lc::CplmCompanionMatchesModel(bad_nextn));

    auto missing_nextn = valid;
    missing_nextn.gguf_nextn = "";
    CHECK_FALSE(lc::CplmCompanionMatchesModel(missing_nextn));

    for (const char* wrong_sep : {"0", "14", "16", "32767"}) {
        const auto bytes = BuildMinRansSafetensors(wrong_sep);
        lc::CplmHead head;
        std::string err;
        CHECK_FALSE(lc::CplmHead::LoadFromMemory(bytes.data(), bytes.size(), 16u, 32768u, head, err));
        CHECK(err == "CPLM rans_v1 (OCSR14) requires sep_token_id == 15");
    }
    {
        // With sep_token_id == 15, LoadFromMemory passes the sep_token_id == 15 gate
        // and proceeds past it to the missing lex_rans_v1_blob tensor check.
        const auto bytes15 = BuildMinRansSafetensors("15");
        lc::CplmHead head;
        std::string err;
        CHECK_FALSE(lc::CplmHead::LoadFromMemory(bytes15.data(), bytes15.size(), 16u, 32768u, head, err));
        CHECK(err != "CPLM rans_v1 (OCSR14) requires sep_token_id == 15");
    }
    {
        // Omitted separator metadata (-1) must also fail closed for rans_v1 (F3).
        auto omitted_bytes = BuildMinRansSafetensors("15");
        const std::string needle = ",\"orrery_bos_token_id\":\"15\"";
        std::string as_str(omitted_bytes.begin() + 8, omitted_bytes.end());
        const auto pos = as_str.find(needle);
        REQUIRE(pos != std::string::npos);
        std::uint64_t hdr_len = 0;
        for (int i = 0; i < 8; ++i) hdr_len |= static_cast<std::uint64_t>(omitted_bytes[i]) << (8 * i);
        std::string hdr(omitted_bytes.begin() + 8, omitted_bytes.begin() + 8 + hdr_len);
        hdr.erase(pos, needle.size());
        std::vector<std::uint8_t> rebuilt(8u + hdr.size() + (omitted_bytes.size() - 8u - hdr_len));
        const std::uint64_t new_hlen = hdr.size();
        for (int i = 0; i < 8; ++i) rebuilt[i] = static_cast<std::uint8_t>((new_hlen >> (8 * i)) & 0xFFu);
        std::memcpy(rebuilt.data() + 8, hdr.data(), hdr.size());
        std::memcpy(rebuilt.data() + 8 + hdr.size(), omitted_bytes.data() + 8 + hdr_len,
                    omitted_bytes.size() - 8u - hdr_len);
        lc::CplmHead head;
        std::string err;
        CHECK_FALSE(lc::CplmHead::LoadFromMemory(rebuilt.data(), rebuilt.size(), 16u, 32768u, head, err));
        CHECK(err == "CPLM rans_v1 (OCSR14) requires sep_token_id == 15");
    }
}
}  // namespace wave29_glm4moe_cplm
