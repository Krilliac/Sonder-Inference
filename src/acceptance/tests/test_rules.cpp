#include <doctest/doctest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "sonder/inference/acceptance.hpp"

namespace acc = sonder::inference::acceptance;

namespace {

acc::Suite embedded() {
    auto loaded = acc::load_embedded_suite();
    REQUIRE_MESSAGE(loaded.ok(), loaded.status().to_string());
    return loaded.value();
}

// Grades of a backend that answers every probe from the answer key.
std::vector<acc::ProbeGrade> oracle_grades(const acc::Suite& suite) {
    std::vector<acc::ProbeGrade> grades;
    for (const acc::Probe& probe : suite.probes) grades.push_back(acc::grade_probe(probe, acc::oracle_transcript(probe)));
    return grades;
}

// Replaces the grade of `id` by the grade of a wrong (but well-formed) answer.
void make_wrong(const acc::Suite& suite, std::vector<acc::ProbeGrade>& grades, const std::string& id) {
    const acc::Probe* probe = suite.find(id);
    REQUIRE(probe != nullptr);
    acc::Transcript t = acc::oracle_transcript(*probe);
    if (probe->grader.kind == acc::GraderKind::tool_call) {
        t.tool_calls[0].arguments = R"({"path":"somewhere/else.toml"})";
    } else if (probe->grader.kind == acc::GraderKind::json_schema) {
        t.content = R"({"service":"relay-7","port":1,"ratio":0.25,"enabled":true,"tags":["alpha","beta"]})";
    } else if (probe->grader.kind == acc::GraderKind::digit_lines) {
        const auto at = t.content.find("1346269");
        REQUIRE(at != std::string::npos);
        t.content.replace(at, 7, "1,346,210");
    } else {
        t.content = "7";
    }
    for (acc::ProbeGrade& grade : grades) {
        if (grade.id == id) {
            grade = acc::grade_probe(*probe, t);
            REQUIRE(grade.status == acc::TierStatus::fail);
            REQUIRE(grade.protocol_ok);
            return;
        }
    }
    FAIL("no grade for " << id);
}

acc::TopK topk(std::initializer_list<std::pair<int, double>> probabilities) {
    acc::TopK out;
    for (const auto& [id, p] : probabilities) out.push_back({id, std::log(p)});
    return out;
}

acc::Tier2Sample agreeing_sample() {
    const acc::TopK k = topk({{1, 0.7}, {2, 0.2}, {3, 0.05}});
    return {k, k};
}

}  // namespace

TEST_SUITE("acceptance.rules") {

// One table over the whole enum. to_string() has no default branch, so a
// status added later must be named there, and then this table no longer covers
// every named status and the test fails until the new state is classified.
TEST_CASE("status algebra: only pass is a pass and only fail is a fail") {
    struct Row {
        acc::TierStatus status;
        const char* text;
        bool pass;
        bool fail;
    };
    const std::vector<Row> rows = {
        {acc::TierStatus::pass, "pass", true, false},
        {acc::TierStatus::fail, "fail", false, true},
        {acc::TierStatus::skipped, "skipped", false, false},
        {acc::TierStatus::timed_out, "timed_out", false, false},
        {acc::TierStatus::no_reference, "no_reference", false, false},
        {acc::TierStatus::not_exercised, "not_exercised", false, false},
        {acc::TierStatus::invalid, "invalid", false, false},
        {acc::TierStatus::unchecked, "unchecked", false, false},
        {acc::TierStatus::unsupported, "unsupported", false, false},
    };
    std::map<int, const Row*> by_value;
    for (const Row& row : rows) {
        CAPTURE(row.text);
        CHECK(acc::to_string(row.status) == row.text);
        CHECK(acc::is_pass(row.status) == row.pass);
        CHECK(acc::is_fail(row.status) == row.fail);
        by_value[static_cast<int>(row.status)] = &row;
    }
    CHECK(by_value.size() == rows.size());

    std::size_t named = 0;
    std::size_t passing = 0;
    for (int value = 0; value < 256; ++value) {
        const auto status = static_cast<acc::TierStatus>(static_cast<std::uint8_t>(value));
        if (acc::to_string(status).empty()) {
            // Not a status: must not read as a pass either.
            CHECK(!acc::is_pass(status));
            continue;
        }
        ++named;
        CAPTURE(value);
        CHECK_MESSAGE(by_value.count(value) == 1u, "status without a row in this table: " << acc::to_string(status));
        if (acc::is_pass(status)) ++passing;
    }
    CHECK(named == rows.size());
    CHECK(passing == 1u);
}

TEST_CASE("verdict: every non-run state of a required tier blocks accepted") {
    acc::VerdictInputs all_pass;
    all_pass.mode = acc::Mode::enforce;
    all_pass.tier0 = all_pass.tier1a = all_pass.anti_cache = all_pass.determinism = all_pass.tier1b = acc::TierStatus::pass;
    REQUIRE(acc::decide(all_pass) == acc::Verdict::accepted);  // the control: this input does accept

    const std::vector<acc::TierStatus> non_run = {
        acc::TierStatus::skipped,       acc::TierStatus::timed_out, acc::TierStatus::no_reference,
        acc::TierStatus::not_exercised, acc::TierStatus::invalid,   acc::TierStatus::unchecked,
        acc::TierStatus::unsupported,
    };
    const std::vector<acc::TierStatus acc::VerdictInputs::*> required = {
        &acc::VerdictInputs::tier0,       &acc::VerdictInputs::tier1a, &acc::VerdictInputs::anti_cache,
        &acc::VerdictInputs::determinism, &acc::VerdictInputs::tier1b,
    };
    for (const auto member : required) {
        for (const acc::TierStatus status : non_run) {
            acc::VerdictInputs in = all_pass;
            in.*member = status;
            CAPTURE(acc::to_string(status));
            CHECK(acc::decide(in) == acc::Verdict::unqualified);
        }
        acc::VerdictInputs failed = all_pass;
        failed.*member = acc::TierStatus::fail;
        CHECK(acc::decide(failed) == acc::Verdict::rejected);
    }
}

TEST_CASE("verdict: modes and anchor failure and speculation and tier 2 enforcement") {
    acc::VerdictInputs in;
    in.tier0 = in.tier1a = in.anti_cache = in.determinism = in.tier1b = acc::TierStatus::pass;

    SUBCASE("off is unchecked whatever the tiers say") {
        in.mode = acc::Mode::off;
        CHECK(acc::decide(in) == acc::Verdict::unchecked);
    }
    SUBCASE("record gives the verdict enforce would give") {
        in.mode = acc::Mode::record;
        CHECK(acc::decide(in) == acc::Verdict::accepted);
        in.tier1a = acc::TierStatus::fail;
        CHECK(acc::decide(in) == acc::Verdict::rejected);
    }
    SUBCASE("anchor_failed can never be accepted") {
        in.anchor_failed = true;
        CHECK(acc::decide(in) == acc::Verdict::unqualified);
    }
    SUBCASE("a speculative candidate needs tier 3") {
        in.speculative = true;
        CHECK(acc::decide(in) == acc::Verdict::unqualified);  // tier 3 unchecked
        in.tier3 = acc::TierStatus::not_exercised;
        CHECK(acc::decide(in) == acc::Verdict::unqualified);
        in.tier3 = acc::TierStatus::fail;
        CHECK(acc::decide(in) == acc::Verdict::rejected);
        in.tier3 = acc::TierStatus::pass;
        CHECK(acc::decide(in) == acc::Verdict::accepted);
    }
    SUBCASE("a non speculative candidate ignores tier 3") {
        in.tier3 = acc::TierStatus::not_exercised;
        CHECK(acc::decide(in) == acc::Verdict::accepted);
    }
    SUBCASE("tier 2 in record does not gate") {
        in.tier2 = acc::TierStatus::fail;
        CHECK(acc::decide(in) == acc::Verdict::accepted);
        in.tier2 = acc::TierStatus::no_reference;
        CHECK(acc::decide(in) == acc::Verdict::accepted);
    }
    SUBCASE("tier 2 enforced gates") {
        in.tier2_enforced = true;
        in.tier2 = acc::TierStatus::no_reference;
        CHECK(acc::decide(in) == acc::Verdict::unqualified);
        in.tier2 = acc::TierStatus::fail;
        CHECK(acc::decide(in) == acc::Verdict::rejected);
        in.tier2 = acc::TierStatus::pass;
        CHECK(acc::decide(in) == acc::Verdict::accepted);
    }
    SUBCASE("low power without tier 2 cannot yield accepted") {
        in.low_power = true;
        for (const acc::TierStatus status :
             {acc::TierStatus::unchecked, acc::TierStatus::no_reference, acc::TierStatus::skipped,
              acc::TierStatus::timed_out, acc::TierStatus::invalid}) {
            in.tier2 = status;
            CHECK(acc::decide(in) == acc::Verdict::unqualified);
        }
        in.tier2 = acc::TierStatus::fail;
        CHECK(acc::decide(in) == acc::Verdict::rejected);
        in.tier2 = acc::TierStatus::pass;
        CHECK(acc::decide(in) == acc::Verdict::accepted);
    }
}

TEST_CASE("mask: a probe is armed only when the anchor passed it twice") {
    const acc::Suite suite = embedded();
    const auto good = oracle_grades(suite);

    const acc::AnchorMask all = acc::build_mask(suite, good, good);
    CHECK(all.armed.size() == 9u);
    CHECK(all.unarmed.empty());
    CHECK(!all.low_power);
    CHECK(!all.anchor_failed);
    CHECK(all.is_armed("fib_list"));

    auto second = good;
    make_wrong(suite, second, "mul_4x4");
    const acc::AnchorMask one = acc::build_mask(suite, good, second);
    CHECK(one.armed.size() == 8u);
    CHECK(one.unarmed == std::vector<std::string>{"mul_4x4"});
    CHECK(!one.is_armed("mul_4x4"));
    CHECK(!one.low_power);
    CHECK(!one.anchor_failed);  // a wrong answer is not a broken anchor

    // Same result when the first pass is the wrong one.
    CHECK(acc::build_mask(suite, second, good).unarmed == std::vector<std::string>{"mul_4x4"});
}

TEST_CASE("mask: an unarmed probe never rejects a candidate") {
    const acc::Suite suite = embedded();
    const auto good = oracle_grades(suite);
    auto anchor = good;
    make_wrong(suite, anchor, "fib_list");
    const acc::AnchorMask mask = acc::build_mask(suite, anchor, anchor);
    REQUIRE(!mask.is_armed("fib_list"));

    // The candidate gives the same wrong answer the anchor gave.
    const acc::Tier1aResult same_wrong = acc::judge_tier1a(mask, anchor);
    CHECK(same_wrong.status == acc::TierStatus::pass);
    CHECK(same_wrong.armed_total == 8);
    CHECK(same_wrong.armed_passed == 8);
    CHECK(same_wrong.failed.empty());
    CHECK(same_wrong.reasons.empty());
    CHECK(same_wrong.unarmed_failed == std::vector<std::string>{"fib_list"});
    // F30 to F35 are recorded even though the probe is unarmed and never counted.
    REQUIRE(same_wrong.reported.size() == 6u);
    CHECK(same_wrong.reported[0].item == "F30");
    CHECK(same_wrong.reported[0].got == "832040");
    CHECK(same_wrong.reported[1].id == "fib_list");
    CHECK(same_wrong.reported[1].item == "F31");
    CHECK(same_wrong.reported[1].expected == "1346269");
    CHECK(same_wrong.reported[1].got == "1346210");
    CHECK(same_wrong.reported[5].item == "F35");
    CHECK(same_wrong.reported[5].got == "9227465");

    // RED side: the same wrong answer does reject when the probe is armed.
    const acc::AnchorMask armed = acc::build_mask(suite, good, good);
    const acc::Tier1aResult rejected = acc::judge_tier1a(armed, anchor);
    CHECK(rejected.status == acc::TierStatus::fail);
    CHECK(rejected.armed_total == 9);
    CHECK(rejected.armed_passed == 8);
    REQUIRE(rejected.reasons.size() == 1u);
    CHECK(rejected.reasons[0].str() == "exact_mismatch:fib_list:F31");
    REQUIRE(rejected.failed.size() == 1u);
    CHECK(rejected.failed[0].expected == "1346269");
    CHECK(rejected.failed[0].got == "1346210");
    REQUIRE(rejected.reported.size() == 6u);
    CHECK(rejected.reported[1].got == "1346210");

    // A clean candidate reports the same six items with the right values.
    const acc::Tier1aResult clean = acc::judge_tier1a(armed, good);
    CHECK(clean.status == acc::TierStatus::pass);
    REQUIRE(clean.reported.size() == 6u);
    for (const acc::FailedItem& item : clean.reported) {
        CAPTURE(item.item);
        CHECK(item.id == "fib_list");
        CHECK(!item.expected.empty());
        CHECK(item.got == item.expected);
    }
}

TEST_CASE("tier 1a: protocol faults reject even on an unarmed probe") {
    const acc::Suite suite = embedded();
    const auto good = oracle_grades(suite);
    auto anchor = good;
    make_wrong(suite, anchor, "mul_small");
    const acc::AnchorMask mask = acc::build_mask(suite, anchor, anchor);
    REQUIRE(!mask.is_armed("mul_small"));

    auto candidate = good;
    acc::Transcript truncated = acc::oracle_transcript(*suite.find("mul_small"));
    truncated.finish_reason = "length";
    candidate[0] = acc::grade_probe(*suite.find("mul_small"), truncated);
    REQUIRE(candidate[0].id == "mul_small");
    const acc::Tier1aResult result = acc::judge_tier1a(mask, candidate);
    CHECK(result.status == acc::TierStatus::fail);
    CHECK(acc::has_reason(result.reasons, acc::reason::truncated));
}

TEST_CASE("tier 1a: a missing armed grade is invalid and no grades is invalid") {
    const acc::Suite suite = embedded();
    const auto good = oracle_grades(suite);
    const acc::AnchorMask mask = acc::build_mask(suite, good, good);
    auto partial = good;
    partial.pop_back();
    CHECK(acc::judge_tier1a(mask, partial).status == acc::TierStatus::invalid);
    CHECK(acc::judge_tier1a(mask, {}).status == acc::TierStatus::invalid);
    CHECK(acc::judge_tier1a(mask, good).status == acc::TierStatus::pass);
}

TEST_CASE("power: fewer than five armed probes is low power") {
    const acc::Suite suite = embedded();
    const auto good = oracle_grades(suite);

    // Four unarmed leaves five armed: not low power (fib_list stays armed).
    auto anchor = good;
    for (const char* id : {"mul_small", "mul_3x3", "digit_copy", "json_object"}) make_wrong(suite, anchor, id);
    acc::AnchorMask mask = acc::build_mask(suite, anchor, anchor);
    CHECK(mask.armed.size() == 5u);
    CHECK(!mask.low_power);

    // A fifth unarmed probe leaves four armed: low power.
    make_wrong(suite, anchor, "tool_call");
    mask = acc::build_mask(suite, anchor, anchor);
    CHECK(mask.armed.size() == 4u);
    CHECK(mask.low_power);
    CHECK(acc::has_reason(mask.reasons, acc::reason::low_power));
}

TEST_CASE("power: fib_list and every multi digit multiplication unarmed is low power") {
    const acc::Suite suite = embedded();
    const auto good = oracle_grades(suite);
    auto anchor = good;
    for (const char* id : {"fib_list", "mul_3x3", "mul_4x4", "mul_4x4_b"}) make_wrong(suite, anchor, id);
    acc::AnchorMask mask = acc::build_mask(suite, anchor, anchor);
    CHECK(mask.armed.size() == 5u);
    CHECK(!mask.low_power);  // mul_5x4 is still armed

    make_wrong(suite, anchor, "mul_5x4");
    mask = acc::build_mask(suite, anchor, anchor);
    CHECK(mask.armed.size() == 4u);
    CHECK(mask.low_power);

    // The core rule alone: exactly the five core probes unarmed, on a suite whose count rule allows four armed.
    acc::Suite relaxed = suite;
    relaxed.power.min_armed = 4;
    mask = acc::build_mask(relaxed, anchor, anchor);
    CHECK(mask.armed.size() == 4u);
    CHECK(mask.low_power);
    relaxed.power.core.clear();
    CHECK(!acc::build_mask(relaxed, anchor, anchor).low_power);
}

TEST_CASE("power: low power without tier 2 cannot yield accepted") {
    const acc::Suite suite = embedded();
    const auto good = oracle_grades(suite);
    auto anchor = good;
    for (const char* id : {"fib_list", "mul_3x3", "mul_4x4", "mul_4x4_b", "mul_5x4"}) make_wrong(suite, anchor, id);
    const acc::AnchorMask mask = acc::build_mask(suite, anchor, anchor);
    REQUIRE(mask.low_power);
    const acc::Tier1aResult tier1a = acc::judge_tier1a(mask, good);
    REQUIRE(tier1a.status == acc::TierStatus::pass);

    acc::VerdictInputs in;
    in.low_power = mask.low_power;
    in.tier0 = in.anti_cache = in.determinism = in.tier1b = acc::TierStatus::pass;
    in.tier1a = tier1a.status;
    CHECK(acc::decide(in) == acc::Verdict::unqualified);
    in.tier2 = acc::TierStatus::pass;
    CHECK(acc::decide(in) == acc::Verdict::accepted);
}

TEST_CASE("mask: a protocol fault on the anchor is anchor_failed") {
    const acc::Suite suite = embedded();
    const auto good = oracle_grades(suite);
    auto broken = good;
    broken[2] = acc::grade_probe(suite.probes[2], acc::Transcript{});  // empty output
    const acc::AnchorMask mask = acc::build_mask(suite, good, broken);
    CHECK(mask.anchor_failed);
    CHECK(acc::has_reason(mask.reasons, acc::reason::anchor_failed));

    // An anchor that did not run every probe is failed too.
    auto partial = good;
    partial.pop_back();
    CHECK(acc::build_mask(suite, partial, good).anchor_failed);
    CHECK(acc::build_mask(suite, {}, {}).anchor_failed);
}

TEST_CASE("tolerance: divergence at margin below equal to and above tau_tie") {
    const std::vector<std::int32_t> base = {10, 11, 12, 13};
    const std::vector<std::int32_t> other = {10, 11, 99, 13};
    const double tau = 0.10;
    const auto margins = [](double at_two) {
        return std::vector<std::optional<double>>{2.0, 2.0, at_two, 2.0};
    };

    const acc::Divergence same = acc::compare_tokens(base, margins(0.01), base, tau);
    CHECK(same.kind == acc::DivergenceKind::identical);

    const acc::Divergence below = acc::compare_tokens(base, margins(0.0999), other, tau);
    CHECK(below.kind == acc::DivergenceKind::near_tie);
    CHECK(below.position == 2u);
    REQUIRE(below.margin.has_value());
    CHECK(*below.margin == doctest::Approx(0.0999));

    CHECK(acc::compare_tokens(base, margins(0.10), other, tau).kind == acc::DivergenceKind::divergent);
    CHECK(acc::compare_tokens(base, margins(0.1001), other, tau).kind == acc::DivergenceKind::divergent);
    CHECK(acc::compare_tokens(base, margins(1.0), other, tau).kind == acc::DivergenceKind::divergent);

    // Unknown, missing or non-finite margins never excuse a divergence.
    std::vector<std::optional<double>> unknown = {2.0, 2.0, std::nullopt, 2.0};
    CHECK(acc::compare_tokens(base, unknown, other, tau).kind == acc::DivergenceKind::divergent);
    CHECK(acc::compare_tokens(base, {}, other, tau).kind == acc::DivergenceKind::divergent);
    CHECK(acc::compare_tokens(base, margins(std::numeric_limits<double>::quiet_NaN()), other, tau).kind ==
          acc::DivergenceKind::divergent);
    CHECK(acc::compare_tokens(base, margins(-0.5), other, tau).kind == acc::DivergenceKind::divergent);

    // A length difference is a divergence at the end of the shorter sequence.
    const std::vector<std::int32_t> longer = {10, 11, 12, 13, 14};
    const acc::Divergence tail = acc::compare_tokens(base, margins(2.0), longer, tau);
    CHECK(tail.kind == acc::DivergenceKind::divergent);
    CHECK(tail.position == 4u);
    CHECK(!tail.margin.has_value());  // no stop-decision margin was given: unknown, so divergent
}

TEST_CASE("tolerance: a length difference is judged the same way in both directions") {
    const double tau = 0.10;
    const std::vector<std::int32_t> four = {10, 11, 12, 13};
    const std::vector<std::int32_t> five = {10, 11, 12, 13, 14};
    // Margins for the four tokens plus the baseline's decision to stop.
    const auto with_stop = [](double stop_margin) {
        return std::vector<std::optional<double>>{2.0, 2.0, 2.0, 2.0, stop_margin};
    };

    // The other arm runs past the baseline's end.
    const acc::Divergence close_stop = acc::compare_tokens(four, with_stop(0.01), five, tau);
    CHECK(close_stop.kind == acc::DivergenceKind::near_tie);
    CHECK(close_stop.position == 4u);
    REQUIRE(close_stop.margin.has_value());
    CHECK(*close_stop.margin == doctest::Approx(0.01));
    CHECK(acc::compare_tokens(four, with_stop(1.0), five, tau).kind == acc::DivergenceKind::divergent);
    CHECK(acc::compare_tokens(four, with_stop(0.10), five, tau).kind == acc::DivergenceKind::divergent);
    std::vector<std::optional<double>> unknown_stop = {2.0, 2.0, 2.0, 2.0, std::nullopt};
    CHECK(acc::compare_tokens(four, unknown_stop, five, tau).kind == acc::DivergenceKind::divergent);

    // The other arm stops where the baseline went on: the margin of the baseline's token there decides.
    const auto at_four = [](double margin) { return std::vector<std::optional<double>>{2.0, 2.0, 2.0, 2.0, margin}; };
    const acc::Divergence early = acc::compare_tokens(five, at_four(0.01), four, tau);
    CHECK(early.kind == acc::DivergenceKind::near_tie);
    CHECK(early.position == 4u);
    CHECK(acc::compare_tokens(five, at_four(1.0), four, tau).kind == acc::DivergenceKind::divergent);

    // Identical sequences stay identical whatever the extra margin says.
    CHECK(acc::compare_tokens(four, with_stop(0.01), four, tau).kind == acc::DivergenceKind::identical);
}

TEST_CASE("tier 3: identical arms pass and a wide divergence fails") {
    const acc::Suite suite = embedded();
    const auto good = oracle_grades(suite);
    acc::Tier3Input in;
    in.baseline_1a = good;
    in.speculative_1a = good;
    in.draft_accepted = 37;
    in.sibling_index = 4;
    for (int i = 0; i < 4; ++i) {
        acc::SpecPromptPair pair;
        pair.baseline_tokens = {1, 2, 3, 4, 5};
        pair.baseline_margins = {1.5, 1.5, 1.5, 1.5, 1.5};
        pair.speculative_tokens = pair.baseline_tokens;
        in.prompts.push_back(pair);
    }
    const acc::Tier3Result pass = acc::judge_tier3(in, 0.10);
    CHECK(pass.status == acc::TierStatus::pass);
    CHECK(pass.identical_prompts == 4);
    CHECK(pass.near_tie_divergences == 0);
    CHECK(pass.draft_accepted == 37);
    CHECK(pass.sibling_index == std::optional<std::int64_t>(4));

    SUBCASE("divergence at margin 1.0") {
        in.prompts[1].speculative_tokens[3] = 77;
        in.prompts[1].baseline_margins[3] = 1.0;
        const acc::Tier3Result r = acc::judge_tier3(in, 0.10);
        CHECK(r.status == acc::TierStatus::fail);
        CHECK(acc::has_reason(r.reasons, acc::reason::spec_divergence));
        CHECK(r.identical_prompts == 3);
    }
    SUBCASE("divergence at margin 0.01 passes with one near tie recorded") {
        in.prompts[1].speculative_tokens[3] = 77;
        in.prompts[1].baseline_margins[3] = 0.01;
        const acc::Tier3Result r = acc::judge_tier3(in, 0.10);
        CHECK(r.status == acc::TierStatus::pass);
        CHECK(r.reasons.empty());
        CHECK(r.identical_prompts == 3);
        CHECK(r.near_tie_divergences == 1);
    }
    SUBCASE("not exercised when no draft was accepted") {
        in.draft_accepted = 0;
        const acc::Tier3Result r = acc::judge_tier3(in, 0.10);
        CHECK(r.status == acc::TierStatus::not_exercised);
        CHECK(!acc::is_pass(r.status));
        CHECK(acc::has_reason(r.reasons, acc::reason::not_exercised));
    }
    SUBCASE("a divergence is still a failure when no draft was accepted") {
        in.draft_accepted = 0;
        in.prompts[0].speculative_tokens[0] = 9;
        CHECK(acc::judge_tier3(in, 0.10).status == acc::TierStatus::fail);
    }
    SUBCASE("a probe that passes without speculation and fails with it") {
        make_wrong(suite, in.speculative_1a, "mul_4x4");
        const acc::Tier3Result r = acc::judge_tier3(in, 0.10);
        CHECK(r.status == acc::TierStatus::fail);
        REQUIRE(!r.reasons.empty());
        CHECK(r.reasons[0].str() == "spec_changes_answer:mul_4x4");
    }
    SUBCASE("the same wrong answer in both arms is not a speculation fault") {
        make_wrong(suite, in.baseline_1a, "mul_4x4");
        make_wrong(suite, in.speculative_1a, "mul_4x4");
        CHECK(acc::judge_tier3(in, 0.10).status == acc::TierStatus::pass);
    }
    SUBCASE("no prompts or missing 1a grades is invalid") {
        acc::Tier3Input empty = in;
        empty.prompts.clear();
        CHECK(acc::judge_tier3(empty, 0.10).status == acc::TierStatus::invalid);
        acc::Tier3Input missing = in;
        missing.speculative_1a.pop_back();
        CHECK(acc::judge_tier3(missing, 0.10).status == acc::TierStatus::invalid);
    }
}

TEST_CASE("bucketed KL on hand computed distributions") {
    SUBCASE("identical distributions give zero") {
        const acc::TopK p = topk({{1, 0.5}, {2, 0.3}, {3, 0.1}});
        const acc::KlResult r = acc::bucketed_kl(p, p);
        CHECK(r.kl == doctest::Approx(0.0).epsilon(1e-9));
        CHECK(!r.clipped);
        CHECK(r.finite);
    }
    SUBCASE("same support") {
        // p = {0.5, 0.3, 0.1 | tail 0.1}, q = {0.4, 0.4, 0.1 | tail 0.1}
        // KL = 0.5 ln(0.5/0.4) + 0.3 ln(0.3/0.4) + 0 + 0 = 0.11157178 - 0.08630462
        const acc::KlResult r = acc::bucketed_kl(topk({{1, 0.5}, {2, 0.3}, {3, 0.1}}), topk({{2, 0.4}, {1, 0.4}, {3, 0.1}}));
        CHECK(r.kl == doctest::Approx(0.02526716).epsilon(1e-5));
        CHECK(!r.clipped);
    }
    SUBCASE("clipped: a reference token missing from the candidate top K") {
        // p = {A 0.9, B 0.05 | tail 0.05}; candidate top-2 = {C 0.6, A 0.3}.
        // B is missing: q_B = 0.3 (the candidate's smallest listed probability), clipped.
        // Candidate tail bound = 1 - 0.3 (found tokens only) = 0.7.
        // KL >= 0.9 ln(0.9/0.3) + 0.05 ln(0.05/0.3) + 0.05 ln(0.05/0.7)
        //     = 0.98875107 - 0.08958797 - 0.13195287 = 0.76721023
        const acc::KlResult r = acc::bucketed_kl(topk({{1, 0.9}, {2, 0.05}}), topk({{3, 0.6}, {1, 0.3}}));
        CHECK(r.clipped);
        CHECK(r.kl == doctest::Approx(0.76721023).epsilon(1e-5));
    }
    SUBCASE("the lower bound is floored at zero") {
        // p = {A 0.5, B 0.3, C 0.1 | 0.1}; candidate = {A 0.4, B 0.4, D 0.15}: the terms sum below zero.
        const acc::KlResult r = acc::bucketed_kl(topk({{1, 0.5}, {2, 0.3}, {3, 0.1}}), topk({{1, 0.4}, {2, 0.4}, {4, 0.15}}));
        CHECK(r.clipped);
        CHECK(r.kl == 0.0);
    }
    SUBCASE("non finite input is flagged, never a small number") {
        acc::TopK bad = topk({{1, 0.5}, {2, 0.3}});
        bad[1].logprob = std::numeric_limits<double>::quiet_NaN();
        CHECK(!acc::bucketed_kl(bad, topk({{1, 0.5}, {2, 0.3}})).finite);
        CHECK(!acc::bucketed_kl(topk({{1, 0.5}, {2, 0.3}}), bad).finite);
        CHECK(!acc::bucketed_kl({}, topk({{1, 0.5}})).finite);
        CHECK(!acc::bucketed_kl(topk({{1, 0.5}}), {}).finite);
    }
}

TEST_CASE("top 1 agreement with the near tie exemption") {
    const double tau = 0.10;
    const acc::TopK ref_wide = {{1, -0.2}, {2, -2.0}};
    const acc::TopK ref_tie = {{1, -0.70}, {2, -0.75}};  // margin 0.05
    const acc::TopK ref_edge = {{1, -0.70}, {2, -0.80}}; // margin 0.10: not below tau
    const acc::TopK same = {{1, -0.3}, {2, -1.5}};
    const acc::TopK flipped = {{2, -0.3}, {1, -1.5}};

    CHECK(acc::compare_top1(ref_wide, same, tau).agree);
    CHECK(!acc::compare_top1(ref_wide, same, tau).exempt);
    CHECK(!acc::compare_top1(ref_wide, flipped, tau).agree);
    CHECK(!acc::compare_top1(ref_wide, flipped, tau).exempt);
    CHECK(!acc::compare_top1(ref_tie, flipped, tau).agree);
    CHECK(acc::compare_top1(ref_tie, flipped, tau).exempt);
    CHECK(!acc::compare_top1(ref_edge, flipped, tau).exempt);
    // A reference with one alternative has no margin to excuse anything.
    CHECK(!acc::compare_top1(acc::TopK{{1, -0.1}}, flipped, tau).exempt);
    CHECK(!acc::compare_top1(ref_wide, {}, tau).agree);
}

TEST_CASE("tier 2 thresholds and statuses") {
    const acc::Tolerances tol = acc::default_tolerances(acc::ReferenceKind::r_kv);
    CHECK(tol.tau_tie == doctest::Approx(0.10));
    CHECK(tol.top1_min == 28);
    CHECK(tol.top1_of == 30);
    CHECK(tol.kl_max == doctest::Approx(0.02));
    const acc::Tolerances weight = acc::default_tolerances(acc::ReferenceKind::r_w);
    CHECK(weight.top1_min == 27);
    CHECK(weight.kl_max == doctest::Approx(0.05));

    std::vector<acc::Tier2Sample> samples(30, agreeing_sample());
    const acc::Tier2Sample disagree = {topk({{1, 0.7}, {2, 0.2}, {3, 0.05}}), topk({{2, 0.7}, {1, 0.2}, {3, 0.05}})};

    SUBCASE("all agree") {
        const acc::Tier2Result r = acc::judge_tier2(acc::ReferenceKind::r_kv, samples, tol);
        CHECK(r.status == acc::TierStatus::pass);
        CHECK(r.reference == "R-kv");
        CHECK(r.prompts == 30);
        CHECK(r.top1 == 30);
        CHECK(r.top1_exempt == 0);
        REQUIRE(r.kl_mean_lower_bound.has_value());
        CHECK(*r.kl_mean_lower_bound == doctest::Approx(0.0).epsilon(1e-9));
        CHECK(r.clipped == 0);
    }
    SUBCASE("top1_low: three disagreements fall below 28 of 30") {
        // Keep KL under the limit by loosening it: this case is about the count alone.
        acc::Tolerances loose = tol;
        loose.kl_max = 10.0;
        samples[0] = samples[1] = disagree;
        CHECK(acc::judge_tier2(acc::ReferenceKind::r_kv, samples, loose).status == acc::TierStatus::pass);  // 28 of 30
        samples[2] = disagree;
        const acc::Tier2Result r = acc::judge_tier2(acc::ReferenceKind::r_kv, samples, loose);
        CHECK(r.status == acc::TierStatus::fail);
        CHECK(r.top1 == 27);
        CHECK(acc::has_reason(r.reasons, acc::reason::top1_below));
        CHECK(!acc::has_reason(r.reasons, acc::reason::kl_exceeded));
        // The weight reference tolerates 27.
        acc::Tolerances loose_w = weight;
        loose_w.kl_max = 10.0;
        CHECK(acc::judge_tier2(acc::ReferenceKind::r_w, samples, loose_w).status == acc::TierStatus::pass);
    }
    SUBCASE("near ties are exempt from the count") {
        acc::Tolerances loose = tol;
        loose.kl_max = 10.0;
        const acc::Tier2Sample tie = {topk({{1, 0.41}, {2, 0.40}}), topk({{2, 0.41}, {1, 0.40}})};
        for (int i = 0; i < 5; ++i) samples[static_cast<std::size_t>(i)] = tie;
        const acc::Tier2Result r = acc::judge_tier2(acc::ReferenceKind::r_kv, samples, loose);
        CHECK(r.status == acc::TierStatus::pass);
        CHECK(r.top1 == 25);
        CHECK(r.top1_exempt == 5);
    }
    SUBCASE("kl_high") {
        // Top-1 agrees everywhere, but the candidate is far less sure: KL per prompt is about 0.39.
        const acc::Tier2Sample soft = {topk({{1, 0.9}, {2, 0.05}}), topk({{1, 0.5}, {2, 0.4}})};
        for (auto& sample : samples) sample = soft;
        const acc::Tier2Result r = acc::judge_tier2(acc::ReferenceKind::r_kv, samples, tol);
        CHECK(r.status == acc::TierStatus::fail);
        CHECK(r.top1 == 30);
        CHECK(acc::has_reason(r.reasons, acc::reason::kl_exceeded));
        CHECK(!acc::has_reason(r.reasons, acc::reason::top1_below));
        REQUIRE(r.kl_mean_lower_bound.has_value());
        CHECK(*r.kl_mean_lower_bound > 0.02);
    }
    SUBCASE("kl just under the limit passes and just over it fails") {
        const acc::Tier2Sample ordered = {topk({{1, 0.5}, {2, 0.3}, {3, 0.1}}), topk({{1, 0.41}, {2, 0.39}, {3, 0.1}})};
        for (auto& sample : samples) sample = ordered;
        acc::Tolerances t = tol;
        const double kl = acc::bucketed_kl(ordered.reference, ordered.candidate).kl;
        t.kl_max = kl + 1e-9;
        CHECK(acc::judge_tier2(acc::ReferenceKind::r_kv, samples, t).status == acc::TierStatus::pass);
        t.kl_max = kl - 1e-6;
        CHECK(acc::judge_tier2(acc::ReferenceKind::r_kv, samples, t).status == acc::TierStatus::fail);
    }
    SUBCASE("no samples is no_reference and a short set is invalid") {
        const acc::Tier2Result none = acc::judge_tier2(acc::ReferenceKind::r_w, {}, weight);
        CHECK(none.status == acc::TierStatus::no_reference);
        CHECK(none.reference == "R-w");
        CHECK(!none.kl_mean_lower_bound.has_value());
        samples.pop_back();
        const acc::Tier2Result shorter = acc::judge_tier2(acc::ReferenceKind::r_kv, samples, tol);
        CHECK(shorter.status == acc::TierStatus::invalid);
        CHECK(acc::has_reason(shorter.reasons, acc::reason::tier2_invalid));
    }
    SUBCASE("a non finite log probability fails as non_finite") {
        samples[7].candidate[0].logprob = std::numeric_limits<double>::quiet_NaN();
        const acc::Tier2Result r = acc::judge_tier2(acc::ReferenceKind::r_kv, samples, tol);
        CHECK(r.status == acc::TierStatus::fail);
        CHECK(acc::has_reason(r.reasons, acc::reason::non_finite));
        CHECK(!r.kl_mean_lower_bound.has_value());
    }
    SUBCASE("the flip count is carried, not gating") {
        acc::FlipCount flips;
        flips.flips = 9;
        flips.total = 9;
        const acc::Tier2Result r = acc::judge_tier2(acc::ReferenceKind::r_kv, samples, tol, flips);
        CHECK(r.status == acc::TierStatus::pass);
        CHECK(r.flips.flips == 9);
        CHECK(r.flips.rate() == std::optional<double>(1.0));
    }
}

TEST_CASE("flip rate counts answers that changed against the anchor") {
    const acc::Suite suite = embedded();
    const auto anchor = oracle_grades(suite);

    const acc::FlipCount none = acc::count_flips(anchor, anchor);
    CHECK(none.flips == 0);
    CHECK(none.total == 9);
    CHECK(none.rate() == std::optional<double>(0.0));

    auto candidate = anchor;
    make_wrong(suite, candidate, "mul_4x4");
    make_wrong(suite, candidate, "fib_list");
    const acc::FlipCount two = acc::count_flips(anchor, candidate);
    CHECK(two.flips == 2);
    CHECK(two.total == 9);
    REQUIRE(two.rate().has_value());
    CHECK(*two.rate() == doctest::Approx(2.0 / 9.0));

    // Wrong on both sides with the same answer is not a flip.
    CHECK(acc::count_flips(candidate, candidate).flips == 0);

    // Wrong on both sides with different answers is a flip.
    auto other = anchor;
    acc::Transcript t = acc::oracle_transcript(*suite.find("mul_4x4"));
    t.content = "8";
    for (auto& grade : other) {
        if (grade.id == "mul_4x4") grade = acc::grade_probe(*suite.find("mul_4x4"), t);
    }
    CHECK(acc::count_flips(candidate, other).flips == 2);  // mul_4x4 (7 vs 8) and fib_list

    // Probes present on one side only are not counted, and nothing compared has no rate.
    auto partial = anchor;
    partial.pop_back();
    CHECK(acc::count_flips(anchor, partial).total == 8);
    CHECK(!acc::count_flips({}, {}).rate().has_value());
}

TEST_CASE("anti cache: cached tokens and prompt count rules") {
    const auto sample = [](std::int64_t prompt, std::int64_t cached, std::optional<std::int64_t> expected) {
        acc::AntiCacheSample s;
        s.probe = "mul_small";
        s.prompt_tokens = prompt;
        s.cached_tokens = cached;
        s.expected_prompt_tokens = expected;
        return s;
    };
    SUBCASE("clean") {
        const acc::AntiCacheResult r = acc::judge_anti_cache({sample(40, 0, 40), sample(44, 0, 40)});
        CHECK(r.status == acc::TierStatus::pass);
        CHECK(r.cached_tokens_max == 0);
        CHECK(r.prompt_count_mismatches == 0);
    }
    SUBCASE("cache_hit") {
        const acc::AntiCacheResult r = acc::judge_anti_cache({sample(40, 0, 40), sample(40, 17, 40)});
        CHECK(r.status == acc::TierStatus::fail);
        CHECK(r.cached_tokens_max == 17);
        CHECK(acc::has_reason(r.reasons, acc::reason::cached_tokens));
    }
    SUBCASE("short_prompt_count") {
        const acc::AntiCacheResult r = acc::judge_anti_cache({sample(39, 0, 40)});
        CHECK(r.status == acc::TierStatus::fail);
        CHECK(r.prompt_count_mismatches == 1);
        CHECK(acc::has_reason(r.reasons, acc::reason::prompt_count_mismatch));
    }
    SUBCASE("more than the tolerance above the expected count") {
        CHECK(acc::judge_anti_cache({sample(45, 0, 40)}).status == acc::TierStatus::fail);
        CHECK(acc::judge_anti_cache({sample(45, 0, 40)}, 5).status == acc::TierStatus::pass);
    }
    SUBCASE("second_pass_cached: fewer prompt tokens than the first pass") {
        acc::AntiCacheSample s = sample(31, 0, std::nullopt);
        s.first_pass_prompt_tokens = 40;
        const acc::AntiCacheResult r = acc::judge_anti_cache({s});
        CHECK(r.status == acc::TierStatus::fail);
        CHECK(acc::has_reason(r.reasons, acc::reason::prompt_count_mismatch));
        s.prompt_tokens = 40;
        CHECK(acc::judge_anti_cache({s}).status == acc::TierStatus::pass);
    }
    SUBCASE("lower bound fallback") {
        acc::AntiCacheSample s = sample(12, 0, std::nullopt);
        s.prompt_tokens_lower_bound = 20;
        CHECK(acc::judge_anti_cache({s}).status == acc::TierStatus::fail);
        s.prompt_tokens = 25;
        CHECK(acc::judge_anti_cache({s}).status == acc::TierStatus::pass);
    }
    SUBCASE("missing evidence is unchecked, never a pass") {
        CHECK(acc::judge_anti_cache({}).status == acc::TierStatus::unchecked);
        acc::AntiCacheSample no_counters;
        no_counters.probe = "mul_small";
        no_counters.expected_prompt_tokens = 40;
        const acc::AntiCacheResult a = acc::judge_anti_cache({no_counters});
        CHECK(a.status == acc::TierStatus::unchecked);
        CHECK(a.unverified == 1);
        // Counters present but nothing to compare the prompt count against.
        const acc::AntiCacheResult b = acc::judge_anti_cache({sample(40, 0, std::nullopt)});
        CHECK(b.status == acc::TierStatus::unchecked);
        // A measured failure still wins over missing evidence elsewhere.
        CHECK(acc::judge_anti_cache({no_counters, sample(40, 3, 40)}).status == acc::TierStatus::fail);
    }
}

TEST_CASE("determinism: strict and tolerant classes") {
    const acc::Suite suite = embedded();
    const double tau = 0.10;
    acc::TwoPass passes;
    for (const acc::Probe& probe : suite.probes) {
        const acc::Transcript t = acc::oracle_transcript(probe);
        passes.ids.push_back(probe.id);
        passes.text1.push_back(t.content);
        passes.text2.push_back(t.content);
        passes.grades1.push_back(acc::grade_probe(probe, t));
        passes.grades2.push_back(acc::grade_probe(probe, t));
    }
    const std::size_t n = passes.ids.size();
    const acc::AnchorMask all_armed = acc::build_mask(suite, passes.grades1, passes.grades1);
    REQUIRE(all_armed.armed.size() == n);
    REQUIRE(passes.ids[0] == "mul_small");
    // Pass 2 of probe 0 says `content` (graded for real).
    const auto second_pass_says = [&](const std::string& content) {
        acc::Transcript t;
        t.content = content;
        t.finish_reason = "stop";
        passes.text2[0] = content;
        passes.grades2[0] = acc::grade_probe(suite.probes[0], t);
    };
    // Token evidence for probe 0: the passes differ at position 1, where pass 1 had `margin`.
    const auto tokens_differ_at_margin = [&](double margin) {
        passes.tokens1.assign(n, {});
        passes.tokens2.assign(n, {});
        passes.margins1.assign(n, {});
        passes.tokens1[0] = {40, 41, 42};
        passes.tokens2[0] = {40, 77, 42};
        passes.margins1[0] = {3.0, margin, 3.0};
    };

    SUBCASE("identical passes") {
        const acc::DeterminismResult r = acc::judge_determinism(passes, all_armed, {}, tau);
        CHECK(r.status == acc::TierStatus::pass);
        CHECK(r.cls == acc::DeterminismClass::strict);
        CHECK(r.aa_differing == std::optional<std::int64_t>(0));
        const acc::DeterminismResult t = acc::judge_determinism(passes, all_armed, {"tensor_split"}, tau);
        CHECK(t.status == acc::TierStatus::pass);
        CHECK(t.cls == acc::DeterminismClass::tolerant);
        CHECK(t.near_tie_differences == 0);
        CHECK(t.unverified == 0);
    }
    SUBCASE("aa_flip: text differs, strict class") {
        second_pass_says("The product is 84");
        REQUIRE(passes.grades2[0].status == acc::TierStatus::pass);
        const acc::DeterminismResult strict = acc::judge_determinism(passes, all_armed, {}, tau);
        CHECK(strict.status == acc::TierStatus::fail);
        CHECK(strict.aa_differing == std::optional<std::int64_t>(1));
        CHECK(acc::has_reason(strict.reasons, acc::reason::nondeterministic_output));
        // The strict class is about bytes: a near-tie does not excuse it, and neither does an empty mask.
        tokens_differ_at_margin(0.01);
        CHECK(acc::judge_determinism(passes, all_armed, {}, tau).status == acc::TierStatus::fail);
        CHECK(acc::judge_determinism(passes, acc::AnchorMask{}, {}, tau).status == acc::TierStatus::fail);
    }
    SUBCASE("tolerant class: a stable answer with different text passes only at a near tie") {
        second_pass_says("The product is 84");
        REQUIRE(passes.grades2[0].status == acc::TierStatus::pass);
        REQUIRE(passes.grades2[0].answer == passes.grades1[0].answer);
        const std::vector<std::string> declared = {"moe_cache_cpu_share"};

        tokens_differ_at_margin(0.01);
        const acc::DeterminismResult near = acc::judge_determinism(passes, all_armed, declared, tau);
        CHECK(near.status == acc::TierStatus::pass);
        CHECK(near.cls == acc::DeterminismClass::tolerant);
        CHECK(near.aa_differing == std::optional<std::int64_t>(1));
        CHECK(near.near_tie_differences == 1);
        CHECK(near.unverified == 0);
        CHECK(near.reasons.empty());
        CHECK(near.declared_sources == declared);

        // RED side: the same difference at a wide margin, and at exactly tau_tie, is not tolerated.
        for (const double margin : {1.0, 0.10}) {
            CAPTURE(margin);
            tokens_differ_at_margin(margin);
            const acc::DeterminismResult wide = acc::judge_determinism(passes, all_armed, declared, tau);
            CHECK(wide.status == acc::TierStatus::fail);
            REQUIRE(wide.reasons.size() == 1u);
            CHECK(wide.reasons[0].str() == "nondeterministic_output:mul_small");
            CHECK(wide.near_tie_differences == 0);
        }
    }
    SUBCASE("tolerant class: a text difference without token evidence is unchecked, never a pass") {
        second_pass_says("The product is 84");
        const std::vector<std::string> declared = {"moe_cache_cpu_share"};
        // No token evidence at all.
        const acc::DeterminismResult none = acc::judge_determinism(passes, all_armed, declared, tau);
        CHECK(none.status == acc::TierStatus::unchecked);
        CHECK(!acc::is_pass(none.status));
        CHECK(none.unverified == 1);
        CHECK(none.reasons.empty());
        // Tokens for one pass only.
        tokens_differ_at_margin(0.01);
        passes.tokens2[0].clear();
        CHECK(acc::judge_determinism(passes, all_armed, declared, tau).status == acc::TierStatus::unchecked);
        // The same tokens in both passes do not explain different text.
        tokens_differ_at_margin(0.01);
        passes.tokens2[0] = passes.tokens1[0];
        const acc::DeterminismResult same_tokens = acc::judge_determinism(passes, all_armed, declared, tau);
        CHECK(same_tokens.status == acc::TierStatus::unchecked);
        CHECK(same_tokens.unverified == 1);
        // Tokens but no margins: the margin is unknown, so the divergence is not a near-tie.
        tokens_differ_at_margin(0.01);
        passes.margins1.clear();
        CHECK(acc::judge_determinism(passes, all_armed, declared, tau).status == acc::TierStatus::fail);
        // A measured failure elsewhere still wins over missing evidence.
        passes.tokens1.clear();
        passes.tokens2.clear();
        passes.text2[1] = "7";
        acc::Transcript wrong;
        wrong.content = "7";
        wrong.finish_reason = "stop";
        passes.grades2[1] = acc::grade_probe(suite.probes[1], wrong);
        const acc::DeterminismResult mixed = acc::judge_determinism(passes, all_armed, declared, tau);
        CHECK(mixed.status == acc::TierStatus::fail);
        CHECK(mixed.unverified == 1);
    }
    SUBCASE("tolerant class still fails when the graded answer is unstable") {
        second_pass_says("85");
        const acc::DeterminismResult r = acc::judge_determinism(passes, all_armed, {"tensor_split"}, tau);
        CHECK(r.status == acc::TierStatus::fail);
        REQUIRE(r.reasons.size() == 1u);
        CHECK(r.reasons[0].str() == "unstable_answer:mul_small");
        // Wrong in pass 1 and right in pass 2 is just as unstable.
        std::swap(passes.text1[0], passes.text2[0]);
        std::swap(passes.grades1[0], passes.grades2[0]);
        const acc::DeterminismResult reversed = acc::judge_determinism(passes, all_armed, {"tensor_split"}, tau);
        CHECK(reversed.status == acc::TierStatus::fail);
        CHECK(acc::has_reason(reversed.reasons, acc::reason::unstable_answer));
    }
    SUBCASE("tolerant class: two different wrong answers on an armed probe are unstable") {
        second_pass_says("85");
        passes.grades1[0] = passes.grades2[0];
        passes.text1[0] = "85";
        second_pass_says("86");
        const acc::DeterminismResult r = acc::judge_determinism(passes, all_armed, {"tensor_split"}, tau);
        CHECK(r.status == acc::TierStatus::fail);
        REQUIRE(r.reasons.size() == 1u);
        CHECK(r.reasons[0].str() == "unstable_answer:mul_small");
    }
    SUBCASE("tolerant class: an armed probe must pass in both passes even when its wrong answer is stable") {
        second_pass_says("85");
        passes.grades1[0] = passes.grades2[0];
        passes.text1[0] = "85";
        const acc::DeterminismResult r = acc::judge_determinism(passes, all_armed, {"tensor_split"}, tau);
        CHECK(r.status == acc::TierStatus::fail);
        CHECK(r.aa_differing == std::optional<std::int64_t>(0));
        REQUIRE(r.reasons.size() == 1u);
        // Stable, so not `unstable_answer`: the grader's own reason is carried.
        CHECK(r.reasons[0].str() == "exact_mismatch:mul_small");
    }
    SUBCASE("tolerant class: an unarmed probe never counts for or against") {
        // The anchor got mul_small wrong in one of its passes, so the probe is unarmed.
        auto anchor_second = passes.grades1;
        make_wrong(suite, anchor_second, "mul_small");
        const acc::AnchorMask mask = acc::build_mask(suite, passes.grades1, anchor_second);
        REQUIRE(!mask.is_armed("mul_small"));
        REQUIRE(mask.armed.size() == n - 1);
        const std::vector<std::string> declared = {"tensor_split"};

        // The candidate flips on it between the passes: right, then wrong.
        second_pass_says("85");
        REQUIRE(passes.grades2[0].status == acc::TierStatus::fail);
        const acc::DeterminismResult flip = acc::judge_determinism(passes, mask, declared, tau);
        CHECK(flip.status == acc::TierStatus::pass);
        CHECK(flip.reasons.empty());
        CHECK(flip.aa_differing == std::optional<std::int64_t>(1));  // still recorded
        CHECK(flip.unverified == 0);

        // Different text with a wide margin on the unarmed probe does not count either.
        second_pass_says("The product is 84");
        tokens_differ_at_margin(1.0);
        CHECK(acc::judge_determinism(passes, mask, declared, tau).status == acc::TierStatus::pass);

        // RED side: the same flip rejects when the probe is armed ...
        second_pass_says("85");
        CHECK(acc::judge_determinism(passes, all_armed, declared, tau).status == acc::TierStatus::fail);
        // ... and an armed probe next to the unarmed one still counts.
        acc::Transcript wrong;
        wrong.content = "7";
        wrong.finish_reason = "stop";
        passes.text2[1] = "7";
        passes.grades2[1] = acc::grade_probe(suite.probes[1], wrong);
        const acc::DeterminismResult other = acc::judge_determinism(passes, mask, declared, tau);
        CHECK(other.status == acc::TierStatus::fail);
        REQUIRE(other.reasons.size() == 1u);
        CHECK(other.reasons[0].str() == "unstable_answer:" + passes.ids[1]);
    }
    SUBCASE("tolerant class with nothing armed passes without power, and the mask says low power") {
        auto wrong_everywhere = passes.grades1;
        for (const acc::Probe& probe : suite.probes) make_wrong(suite, wrong_everywhere, probe.id);
        const acc::AnchorMask mask = acc::build_mask(suite, wrong_everywhere, wrong_everywhere);
        REQUIRE(mask.armed.empty());
        REQUIRE(mask.low_power);
        const acc::DeterminismResult r = acc::judge_determinism(passes, mask, {"tensor_split"}, tau);
        CHECK(r.status == acc::TierStatus::pass);
        // decide() still refuses to accept on that alone.
        acc::VerdictInputs in;
        in.low_power = mask.low_power;
        in.tier0 = in.tier1a = in.anti_cache = in.tier1b = acc::TierStatus::pass;
        in.determinism = r.status;
        CHECK(acc::decide(in) == acc::Verdict::unqualified);
    }
    SUBCASE("mismatched or empty input is invalid") {
        acc::TwoPass empty;
        CHECK(acc::judge_determinism(empty, all_armed, {}, tau).status == acc::TierStatus::invalid);
        acc::TwoPass short_text = passes;
        short_text.text2.pop_back();
        CHECK(acc::judge_determinism(short_text, all_armed, {}, tau).status == acc::TierStatus::invalid);
        // Token evidence for some probes only is malformed input, not missing evidence.
        acc::TwoPass ragged = passes;
        ragged.tokens1.assign(n - 1, {});
        CHECK(acc::judge_determinism(ragged, all_armed, {"tensor_split"}, tau).status == acc::TierStatus::invalid);
        // Tolerant: an armed probe that was not run twice cannot be judged.
        acc::TwoPass dropped = passes;
        dropped.ids.pop_back();
        dropped.text1.pop_back();
        dropped.text2.pop_back();
        dropped.grades1.pop_back();
        dropped.grades2.pop_back();
        CHECK(acc::judge_determinism(dropped, all_armed, {"tensor_split"}, tau).status == acc::TierStatus::invalid);
        CHECK(acc::judge_determinism(dropped, all_armed, {}, tau).status == acc::TierStatus::pass);
    }
}

TEST_CASE("needle: plan is deterministic and facts sit at their depths") {
    const acc::Suite suite = embedded();
    REQUIRE(suite.needle.has_value());
    auto a = acc::build_needle(*suite.needle, 400);
    auto b = acc::build_needle(*suite.needle, 400);
    REQUIRE_MESSAGE(a.ok(), a.status().to_string());
    REQUIRE(b.ok());
    CHECK(a.value().prompt == b.value().prompt);
    REQUIRE(a.value().phrases.size() == 3u);
    REQUIRE(a.value().vaults.size() == 3u);
    CHECK(a.value().vaults[0] < a.value().vaults[1]);
    CHECK(a.value().vaults[1] < a.value().vaults[2]);

    const std::string& prompt = a.value().prompt;
    std::size_t previous = 0;
    for (std::size_t i = 0; i < 3; ++i) {
        const std::string fact = "vault " + std::to_string(a.value().vaults[i]) + ": " + a.value().phrases[i];
        const auto at = prompt.find(fact);
        REQUIRE(at != std::string::npos);
        CHECK(prompt.find(fact, at + 1) == std::string::npos);  // planted once
        CHECK(at > previous);
        previous = at;
        const double depth = static_cast<double>(at) / static_cast<double>(prompt.size());
        CHECK(depth == doctest::Approx(suite.needle->depths[i]).epsilon(0.08));
        // "<colour>-<animal>-<4 digits>"
        const std::string& phrase = a.value().phrases[i];
        REQUIRE(phrase.size() > 5u);
        CHECK(phrase[phrase.size() - 5] == '-');
        CHECK(phrase.substr(phrase.size() - 4).find_first_not_of("0123456789") == std::string::npos);
    }
    // Three distinct phrases.
    CHECK(a.value().phrases[0] != a.value().phrases[1]);
    CHECK(a.value().phrases[1] != a.value().phrases[2]);

    // A different seed plants different facts; a longer haystack is longer.
    acc::NeedleSpec other = *suite.needle;
    other.seed += 1;
    auto c = acc::build_needle(other, 400);
    REQUIRE(c.ok());
    CHECK(c.value().phrases != a.value().phrases);
    auto d = acc::build_needle(*suite.needle, 800);
    REQUIRE(d.ok());
    CHECK(d.value().prompt.size() > prompt.size());

    acc::NeedleSpec bad = *suite.needle;
    bad.colours.clear();
    CHECK(!acc::build_needle(bad, 400).ok());
    bad = *suite.needle;
    bad.depths.clear();
    CHECK(!acc::build_needle(bad, 400).ok());
}

TEST_CASE("needle: grading rules") {
    const acc::Suite suite = embedded();
    const acc::NeedleSpec& spec = *suite.needle;
    auto plan = acc::build_needle(spec, 400);
    REQUIRE(plan.ok());
    const std::int64_t ctx = 16384;  // haystack target 14336
    acc::Transcript good;
    good.content = plan.value().phrases[0] + "\n" + plan.value().phrases[1] + "\n" + plan.value().phrases[2];
    good.finish_reason = "stop";
    good.prompt_tokens = 14000;
    good.completion_tokens = 30;

    SUBCASE("all three found") {
        const acc::NeedleResult r = acc::grade_needle(spec, plan.value(), good, ctx);
        CHECK(r.status == acc::TierStatus::pass);
        CHECK(r.found == 3);
        CHECK(r.ctx_tokens == 14000);
        CHECK(r.finish == "stop");
    }
    SUBCASE("needle_miss: one phrase wrong") {
        acc::Transcript t = good;
        const auto at = t.content.find(plan.value().phrases[1]);
        t.content[at + plan.value().phrases[1].size() - 1] ^= 1;  // change the last digit
        const acc::NeedleResult r = acc::grade_needle(spec, plan.value(), t, ctx);
        CHECK(r.status == acc::TierStatus::fail);
        CHECK(r.found == 2);
        CHECK(acc::has_reason(r.reasons, acc::reason::needle_miss));
    }
    SUBCASE("needle_length: finish reason length") {
        acc::Transcript t = good;
        t.finish_reason = "length";
        const acc::NeedleResult r = acc::grade_needle(spec, plan.value(), t, ctx);
        CHECK(r.status == acc::TierStatus::fail);
        CHECK(acc::has_reason(r.reasons, acc::reason::truncated));
    }
    SUBCASE("more output tokens than the cap is truncated") {
        acc::Transcript t = good;
        t.completion_tokens = 65;
        CHECK(acc::has_reason(acc::grade_needle(spec, plan.value(), t, ctx).reasons, acc::reason::truncated));
    }
    SUBCASE("needle_short: the haystack filled half the context") {
        acc::Transcript t = good;
        t.prompt_tokens = 7168;
        const acc::NeedleResult r = acc::grade_needle(spec, plan.value(), t, ctx);
        CHECK(r.status == acc::TierStatus::invalid);
        CHECK(!acc::is_pass(r.status));
        CHECK(acc::has_reason(r.reasons, acc::reason::needle_invalid));
    }
    SUBCASE("fill window edges") {
        acc::Transcript t = good;
        t.prompt_tokens = 12903;  // 0.90 x 14336 = 12902.4
        CHECK(acc::grade_needle(spec, plan.value(), t, ctx).status == acc::TierStatus::pass);
        t.prompt_tokens = 12902;
        CHECK(acc::grade_needle(spec, plan.value(), t, ctx).status == acc::TierStatus::invalid);
        t.prompt_tokens = 14336;
        CHECK(acc::grade_needle(spec, plan.value(), t, ctx).status == acc::TierStatus::pass);
        t.prompt_tokens = 14337;
        CHECK(acc::grade_needle(spec, plan.value(), t, ctx).status == acc::TierStatus::invalid);
        t.prompt_tokens.reset();  // no count reported: cannot show the context was filled
        CHECK(acc::grade_needle(spec, plan.value(), t, ctx).status == acc::TierStatus::invalid);
    }
    SUBCASE("empty output is a tier 0 failure") {
        acc::Transcript t = good;
        t.content.clear();
        const acc::NeedleResult r = acc::grade_needle(spec, plan.value(), t, ctx);
        CHECK(r.status == acc::TierStatus::fail);
        CHECK(acc::has_reason(r.reasons, acc::reason::empty_output));
    }
}

}  // TEST_SUITE
