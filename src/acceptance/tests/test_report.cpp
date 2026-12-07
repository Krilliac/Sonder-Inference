#include <doctest/doctest.h>

#include <cstdint>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "sonder/inference/acceptance.hpp"

namespace acc = sonder::inference::acceptance;
namespace json = sonder::inference::json;

namespace {

acc::Suite embedded() {
    auto loaded = acc::load_embedded_suite();
    REQUIRE_MESSAGE(loaded.ok(), loaded.status().to_string());
    return loaded.value();
}

std::vector<acc::ProbeGrade> oracle_grades(const acc::Suite& suite) {
    std::vector<acc::ProbeGrade> grades;
    for (const acc::Probe& probe : suite.probes) grades.push_back(acc::grade_probe(probe, acc::oracle_transcript(probe)));
    return grades;
}

// Round-trips through text so the test sees what a reader of the file sees.
json::Value reparse(const json::Value& value) {
    auto parsed = json::parse(value.dump());
    REQUIRE_MESSAGE(parsed.ok(), parsed.status().to_string());
    return parsed.value();
}

std::string read_file(const char* path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

std::vector<std::string> strings(const json::Value* array) {
    std::vector<std::string> out;
    REQUIRE(array != nullptr);
    REQUIRE(array->is_array());
    for (const auto& item : array->as_array()) out.push_back(item.as_string());
    return out;
}

}  // namespace

TEST_SUITE("acceptance.report") {

TEST_CASE("grader self test passes on the embedded suite with real counts") {
    const acc::Suite suite = embedded();
    const acc::SelfTestResult result = acc::run_grader_selftest(suite);
    CHECK_MESSAGE(result.failures.empty(), "first failure: " << (result.failures.empty() ? "" : result.failures[0]));
    CHECK(result.ok());
    // One known-bad case per reason code the library owns, plus the suite-derived ones.
    CHECK(result.known_bad_total >= 20);
    CHECK(result.known_bad_rejected == result.known_bad_total);
    // The nine embedded probes answered from the answer key, plus the built-in good cases.
    CHECK(result.known_good_total >= 9);
    CHECK(result.known_good_accepted == result.known_good_total);
}

TEST_CASE("grader self test fails when the grader accepts everything") {
    const acc::Suite suite = embedded();
    const acc::GradeFn always_pass = [](const acc::Probe& probe, const acc::Transcript&) {
        acc::ProbeGrade grade;
        grade.id = probe.id;
        grade.status = acc::TierStatus::pass;
        grade.protocol_ok = true;
        grade.answer = "x";
        return grade;
    };
    const acc::SelfTestResult result = acc::run_grader_selftest(suite, always_pass);
    CHECK(!result.ok());
    CHECK(result.known_bad_rejected < result.known_bad_total);
    CHECK(!result.failures.empty());
    bool names_reported_case = false;
    for (const std::string& name : result.failures) {
        if (name.find("1,346,210") != std::string::npos) names_reported_case = true;
    }
    CHECK(names_reported_case);
}

TEST_CASE("grader self test fails when the grader rejects everything") {
    const acc::Suite suite = embedded();
    const acc::GradeFn always_fail = [](const acc::Probe& probe, const acc::Transcript&) {
        acc::ProbeGrade grade;
        grade.id = probe.id;
        grade.status = acc::TierStatus::fail;
        grade.reasons.push_back({std::string(acc::reason::exact_mismatch), probe.id, ""});
        return grade;
    };
    const acc::SelfTestResult result = acc::run_grader_selftest(suite, always_fail);
    CHECK(!result.ok());
    CHECK(result.known_good_accepted < result.known_good_total);
}

TEST_CASE("grader self test has a known bad case for every reason code") {
    // The self-test reports names only for cases that went the wrong way. A
    // grader that fails every probe for an unrelated reason makes every
    // grader-driven known-bad case misreport, so those names show which reason
    // codes have a case; the rule-level cases that do not depend on the grader
    // are proven by the counts below.
    const acc::Suite suite = embedded();
    const acc::SelfTestResult real = acc::run_grader_selftest(suite);
    REQUIRE(real.ok());

    // A suite with no probes leaves only the built-in cases.
    acc::Suite none;
    const acc::SelfTestResult builtin = acc::run_grader_selftest(none);
    CHECK(builtin.ok());
    // Each embedded probe adds one known-good and two known-bad cases.
    const auto probes = static_cast<std::int64_t>(suite.probes.size());
    CHECK(real.known_good_total == builtin.known_good_total + probes);
    CHECK(real.known_bad_total == builtin.known_bad_total + 2 * probes);

    // An accept-everything grader: every case whose rejection needs the grader goes wrong, by name.
    const acc::GradeFn always_pass = [](const acc::Probe& probe, const acc::Transcript&) {
        acc::ProbeGrade grade;
        grade.id = probe.id;
        grade.status = acc::TierStatus::pass;
        grade.protocol_ok = true;
        grade.answer = "x";
        return grade;
    };
    const acc::SelfTestResult lax = acc::run_grader_selftest(none, always_pass);
    const auto named = [&](const char* text) {
        for (const std::string& name : lax.failures) {
            if (name.find(text) != std::string::npos) return true;
        }
        return false;
    };
    for (const char* text : {"anchor: empty output on the anchor", "anchor: too few armed probes",
                             "python_code grader is unsupported", "tier 1a: armed probe wrong",
                             "determinism: graded answer changes in the tolerant class"}) {
        CAPTURE(text);
        CHECK(named(text));
    }
    // The rule-level cases reject on their own inputs, so they still reject with a broken grader.
    for (const char* text : {"tier 2: fewer prompts", "tier 3: no prompt pair", "tier 2: KL above", "tier 3: divergence at margin 1.0",
                             "determinism: tolerant class, text differs away from a near-tie"}) {
        CAPTURE(text);
        CHECK(!named(text));
    }
    // 23 probe-level cases (9 digits, tier 0 and finish reason; 7 JSON; 6 tool call; 1 unsupported grader)
    // and 20 rule-level ones (1 tier 1a, 2 anchor, 3 needle, 3 anti-cache, 3 determinism, 4 tier 3, 4 tier 2).
    // Pinned so that a case removed later has to be removed here too.
    CHECK(builtin.known_bad_total == 43);
}

TEST_CASE("grader self test covers logic probes through their reference answers") {
    const std::string text = read_file(SONDER_TEST_QUALITY_PROBES_CORPUS);
    REQUIRE(!text.empty());
    auto loaded = acc::load_suite(text);
    REQUIRE_MESSAGE(loaded.ok(), loaded.status().to_string());
    const acc::Suite& corpus = loaded.value();
    std::int64_t logic = 0;
    std::int64_t keyed = 0;
    for (const acc::Probe& probe : corpus.probes) {
        if (probe.grader.kind == acc::GraderKind::logic) {
            CAPTURE(probe.id);
            CHECK(!probe.reference_answer.empty());
            ++logic;
        } else if (probe.grader.kind != acc::GraderKind::python_code) {
            ++keyed;
        }
    }
    REQUIRE(logic == 3);
    acc::Suite none;
    const acc::SelfTestResult builtin = acc::run_grader_selftest(none);
    const acc::SelfTestResult result = acc::run_grader_selftest(corpus);
    CHECK_MESSAGE(result.failures.empty(), "first failure: " << (result.failures.empty() ? "" : result.failures[0]));
    CHECK(result.ok());
    CHECK(result.known_good_total == builtin.known_good_total + keyed + logic);

    // RED side: a reference answer that breaks the probe's rule stops the self-test, by name.
    acc::Suite broken = corpus;
    for (acc::Probe& probe : broken.probes) {
        if (probe.id == "logic_service_order") probe.reference_answer = "ORDER: Delta, Charlie, Bravo, Alpha";
    }
    const acc::SelfTestResult rejected = acc::run_grader_selftest(broken);
    CHECK(!rejected.ok());
    REQUIRE(rejected.failures.size() == 1u);
    CHECK(rejected.failures[0].find("logic_service_order") != std::string::npos);

    // Without a reference answer a logic probe has nothing to self-test with and is left out.
    acc::Suite unkeyed = corpus;
    for (acc::Probe& probe : unkeyed.probes) probe.reference_answer.clear();
    const acc::SelfTestResult fewer = acc::run_grader_selftest(unkeyed);
    CHECK(fewer.ok());
    CHECK(fewer.known_good_total == builtin.known_good_total + keyed);
}

TEST_CASE("grader self test result with no cases is not ok") {
    acc::SelfTestResult empty;
    CHECK(!empty.ok());
    acc::SelfTestResult only_good;
    only_good.known_good_total = only_good.known_good_accepted = 3;
    CHECK(!only_good.ok());
}

TEST_CASE("run report block has the design fields") {
    const acc::Suite suite = embedded();
    const auto good = oracle_grades(suite);
    acc::RunReport report;
    report.mode = acc::Mode::enforce;
    report.suite_name = suite.name;
    report.suite_version = suite.version;
    report.suite_sha256 = suite.sha256;
    report.selftest = acc::run_grader_selftest(suite);
    report.tolerances = acc::default_tolerances(acc::ReferenceKind::r_kv);
    acc::AnchorReport anchor;
    anchor.mask = acc::build_mask(suite, good, good);
    anchor.aa_differing = 0;
    acc::NeedleResult needle;
    needle.status = acc::TierStatus::pass;
    needle.ctx_tokens = 14336;
    needle.found = 3;
    needle.finish = "stop";
    anchor.needle = needle;
    report.anchor = anchor;

    const json::Value block = reparse(acc::to_json(report));
    CHECK(block.find("schema")->as_string() == "sonder.inference.acceptance/1");
    CHECK(block.find("mode")->as_string() == "enforce");
    const json::Value* suite_block = block.find("suite");
    REQUIRE(suite_block != nullptr);
    CHECK(suite_block->find("name")->as_string() == "acceptance");
    CHECK(suite_block->find("version")->as_string() == "1");
    CHECK(suite_block->find("sha256")->as_string() == suite.sha256);

    const json::Value* selftest = block.find("grader_selftest");
    REQUIRE(selftest != nullptr);
    CHECK(selftest->find("known_bad_rejected")->as_int() == report.selftest.known_bad_rejected);
    CHECK(selftest->find("known_bad_total")->as_int() == report.selftest.known_bad_total);
    CHECK(selftest->find("known_good_accepted")->as_int() == report.selftest.known_good_accepted);
    CHECK(selftest->find("known_good_total")->as_int() == report.selftest.known_good_total);

    const json::Value* a = block.find("anchor");
    REQUIRE(a != nullptr);
    CHECK(a->find("k")->as_string() == "f16");
    CHECK(a->find("v")->as_string() == "f16");
    CHECK(a->find("ctx")->as_int() == 16384);
    CHECK(strings(a->find("armed")).size() == 9u);
    CHECK(strings(a->find("unarmed")).empty());
    CHECK(a->find("low_power")->as_bool(true) == false);
    CHECK(a->find("aa_differing")->as_int(-1) == 0);
    CHECK(a->find("needle")->find("ctx_tokens")->as_int() == 14336);
    CHECK(a->find("needle")->find("found")->as_int() == 3);
    CHECK(a->find("needle")->find("finish")->as_string() == "stop");

    const json::Value* tol = block.find("tolerances");
    REQUIRE(tol != nullptr);
    CHECK(tol->find("tau_tie")->as_double() == doctest::Approx(0.10));
    CHECK(tol->find("top1_min")->as_int() == 28);
    CHECK(tol->find("kl_max")->as_double() == doctest::Approx(0.02));
    REQUIRE(block.find("weight_reference") != nullptr);
    CHECK(block.find("weight_reference")->is_null());

    report.weight_reference = "none";
    report.anchor.reset();
    const json::Value without = reparse(acc::to_json(report));
    CHECK(without.find("weight_reference")->as_string() == "none");
    CHECK(without.find("anchor")->is_null());
}

TEST_CASE("rejected candidate block matches the design example") {
    const acc::Suite suite = embedded();
    const auto good = oracle_grades(suite);
    const acc::AnchorMask mask = acc::build_mask(suite, good, good);
    auto wrong = good;
    acc::Transcript t = acc::oracle_transcript(*suite.find("fib_list"));
    t.content.replace(t.content.find("1346269"), 7, "1,346,210");
    for (auto& grade : wrong) {
        if (grade.id == "fib_list") grade = acc::grade_probe(*suite.find("fib_list"), t);
    }

    acc::CandidateResult candidate;
    candidate.tier0 = acc::TierStatus::pass;
    candidate.tier1a = acc::judge_tier1a(mask, wrong);
    candidate.reasons = candidate.tier1a->reasons;
    acc::AntiCacheSample sample;
    sample.probe = "fib_list";
    sample.prompt_tokens = 60;
    sample.cached_tokens = 0;
    sample.expected_prompt_tokens = 60;
    candidate.anti_cache = acc::judge_anti_cache({sample});
    acc::VerdictInputs in;
    in.tier0 = candidate.tier0;
    in.tier1a = candidate.tier1a->status;
    in.anti_cache = candidate.anti_cache.status;
    candidate.status = acc::decide(in);

    const json::Value block = reparse(acc::to_json(candidate));
    CHECK(block.find("status")->as_string() == "rejected");
    CHECK(strings(block.find("reasons")) == std::vector<std::string>{"exact_mismatch:fib_list:F31"});
    CHECK(block.find("tier0")->as_string() == "pass");
    const json::Value* tier1a = block.find("tier1a");
    REQUIRE(tier1a != nullptr);
    CHECK(tier1a->find("status")->as_string() == "fail");
    CHECK(tier1a->find("armed_passed")->as_int() == 8);
    CHECK(tier1a->find("armed_total")->as_int() == 9);
    const auto& failed = tier1a->find("failed")->as_array();
    REQUIRE(failed.size() == 1u);
    CHECK(failed[0].find("id")->as_string() == "fib_list");
    CHECK(failed[0].find("item")->as_string() == "F31");
    CHECK(failed[0].find("expected")->as_string() == "1346269");
    CHECK(failed[0].find("got")->as_string() == "1346210");
    // F30 to F35 are reported separately, right or wrong, with the value the model gave.
    REQUIRE(tier1a->find("reported") != nullptr);
    const auto& reported = tier1a->find("reported")->as_array();
    REQUIRE(reported.size() == 6u);
    const std::vector<std::pair<std::string, std::string>> expected_items = {
        {"F30", "832040"}, {"F31", "1346269"}, {"F32", "2178309"}, {"F33", "3524578"}, {"F34", "5702887"}, {"F35", "9227465"}};
    for (std::size_t i = 0; i < reported.size(); ++i) {
        CAPTURE(i);
        CHECK(reported[i].find("id")->as_string() == "fib_list");
        CHECK(reported[i].find("item")->as_string() == expected_items[i].first);
        CHECK(reported[i].find("expected")->as_string() == expected_items[i].second);
        CHECK(reported[i].find("got")->as_string() == (i == 1 ? std::string("1346210") : expected_items[i].second));
    }
    for (const char* key : {"tier1b", "tier2", "tier3"}) {
        CAPTURE(key);
        REQUIRE(block.find(key) != nullptr);
        CHECK(block.find(key)->is_null());
    }
    const json::Value* anti = block.find("anti_cache");
    REQUIRE(anti != nullptr);
    CHECK(anti->find("status")->as_string() == "pass");
    CHECK(anti->find("cached_tokens_max")->as_int(-1) == 0);
    CHECK(anti->find("prompt_count_mismatches")->as_int(-1) == 0);
    const json::Value* det = block.find("determinism");
    REQUIRE(det != nullptr);
    CHECK(det->find("class")->as_string() == "strict");
    CHECK(det->find("aa_differing")->is_null());
    CHECK(strings(det->find("declared_sources")).empty());
    CHECK(det->find("status")->as_string() == "unchecked");
    CHECK(det->find("near_tie_differences")->as_int(-1) == 0);
    CHECK(det->find("unverified")->as_int(-1) == 0);
    // No prompt or response text in the block.
    CHECK(block.dump().find("Fibonacci") == std::string::npos);
}

TEST_CASE("accepted finalist block carries tiers 1b 2 and 3 with the flip rate") {
    acc::CandidateResult candidate;
    candidate.status = acc::Verdict::accepted;
    candidate.tier0 = acc::TierStatus::pass;
    candidate.fingerprint = "ab12";
    acc::NeedleResult needle;
    needle.status = acc::TierStatus::pass;
    needle.ctx_tokens = 63000;
    needle.found = 3;
    needle.finish = "stop";
    candidate.tier1b = needle;

    acc::Tier2Result tier2;
    tier2.status = acc::TierStatus::pass;
    tier2.reference = "R-kv";
    tier2.prompts = 30;
    tier2.top1 = 29;
    tier2.top1_exempt = 1;
    tier2.kl_mean_lower_bound = 0.0125;
    tier2.clipped = 2;
    tier2.flips.flips = 1;
    tier2.flips.total = 8;
    candidate.tier2 = tier2;

    acc::Tier3Result tier3;
    tier3.status = acc::TierStatus::pass;
    tier3.sibling_index = 7;
    tier3.identical_prompts = 3;
    tier3.near_tie_divergences = 1;
    tier3.draft_accepted = 212;
    candidate.tier3 = tier3;

    candidate.determinism.status = acc::TierStatus::pass;
    candidate.determinism.cls = acc::DeterminismClass::tolerant;
    candidate.determinism.aa_differing = 1;
    candidate.determinism.near_tie_differences = 1;
    candidate.determinism.declared_sources = {"moe_cache_cpu_share"};

    const json::Value block = reparse(acc::to_json(candidate));
    CHECK(block.find("status")->as_string() == "accepted");
    CHECK(block.find("fingerprint")->as_string() == "ab12");
    CHECK(block.find("tier1b")->find("ctx_tokens")->as_int() == 63000);
    CHECK(block.find("tier1b")->find("status")->as_string() == "pass");

    const json::Value* t2 = block.find("tier2");
    REQUIRE(t2 != nullptr);
    CHECK(t2->find("status")->as_string() == "pass");
    CHECK(t2->find("reference")->as_string() == "R-kv");
    CHECK(t2->find("top1")->as_int() == 29);
    CHECK(t2->find("top1_exempt")->as_int() == 1);
    CHECK(t2->find("kl_mean_lower_bound")->as_double() == doctest::Approx(0.0125));
    CHECK(t2->find("clipped")->as_int() == 2);
    // The flip rate sits next to KL and top-1.
    REQUIRE(t2->find("flip_rate") != nullptr);
    CHECK(t2->find("flip_rate")->as_double() == doctest::Approx(0.125));
    CHECK(t2->find("flips")->as_int() == 1);
    CHECK(t2->find("flip_total")->as_int() == 8);

    const json::Value* t3 = block.find("tier3");
    REQUIRE(t3 != nullptr);
    CHECK(t3->find("sibling_index")->as_int() == 7);
    CHECK(t3->find("identical_prompts")->as_int() == 3);
    CHECK(t3->find("near_tie_divergences")->as_int() == 1);
    CHECK(t3->find("draft_accepted")->as_int() == 212);

    CHECK(block.find("determinism")->find("class")->as_string() == "tolerant");
    CHECK(block.find("determinism")->find("aa_differing")->as_int() == 1);
    CHECK(block.find("determinism")->find("near_tie_differences")->as_int() == 1);
    CHECK(block.find("determinism")->find("unverified")->as_int(-1) == 0);
}

TEST_CASE("tier 1a block reports F30 to F35 for a clean candidate and an empty list when the probe did not grade") {
    const acc::Suite suite = embedded();
    const auto good = oracle_grades(suite);
    const acc::AnchorMask mask = acc::build_mask(suite, good, good);

    const json::Value clean = reparse(acc::to_json(acc::judge_tier1a(mask, good)));
    CHECK(clean.find("status")->as_string() == "pass");
    CHECK(clean.find("failed")->as_array().empty());
    const auto& reported = clean.find("reported")->as_array();
    REQUIRE(reported.size() == 6u);
    CHECK(reported[0].find("item")->as_string() == "F30");
    CHECK(reported[5].find("item")->as_string() == "F35");
    for (const json::Value& item : reported) {
        CHECK(item.find("got")->as_string() == item.find("expected")->as_string());
    }

    // A truncated fib_list was never graded: nothing to report, and the block says so with an empty list.
    auto truncated = good;
    acc::Transcript cut = acc::oracle_transcript(*suite.find("fib_list"));
    cut.finish_reason = "length";
    for (auto& grade : truncated) {
        if (grade.id == "fib_list") grade = acc::grade_probe(*suite.find("fib_list"), cut);
    }
    const json::Value block = reparse(acc::to_json(acc::judge_tier1a(mask, truncated)));
    CHECK(block.find("status")->as_string() == "fail");
    REQUIRE(block.find("reported") != nullptr);
    CHECK(block.find("reported")->as_array().empty());
}

TEST_CASE("tier 2 block writes null for a flip rate or KL that was not measured") {
    acc::Tier2Result tier2;  // no reference, nothing measured
    const json::Value block = reparse(acc::to_json(tier2));
    CHECK(block.find("status")->as_string() == "no_reference");
    REQUIRE(block.find("flip_rate") != nullptr);
    CHECK(block.find("flip_rate")->is_null());
    CHECK(block.find("flips")->as_int(-1) == 0);
    CHECK(block.find("flip_total")->as_int(-1) == 0);
    REQUIRE(block.find("kl_mean_lower_bound") != nullptr);
    CHECK(block.find("kl_mean_lower_bound")->is_null());

    // A non-finite number never reaches the JSON as a number.
    tier2.kl_mean_lower_bound = std::numeric_limits<double>::quiet_NaN();
    CHECK(reparse(acc::to_json(tier2)).find("kl_mean_lower_bound")->is_null());
}

TEST_CASE("an unchecked candidate says unchecked everywhere") {
    const acc::CandidateResult candidate{};  // what mode off writes
    const json::Value block = reparse(acc::to_json(candidate));
    CHECK(block.find("status")->as_string() == "unchecked");
    CHECK(block.find("tier0")->as_string() == "unchecked");
    CHECK(block.find("tier1a")->is_null());
    CHECK(block.find("anti_cache")->find("status")->as_string() == "unchecked");
    CHECK(block.find("determinism")->find("status")->as_string() == "unchecked");
    CHECK(block.dump().find("pass") == std::string::npos);
    CHECK(block.dump().find("accepted") == std::string::npos);
}

TEST_CASE("standalone report wraps the run block and the candidates") {
    const acc::Suite suite = embedded();
    acc::RunReport report;
    report.mode = acc::Mode::record;
    report.suite_name = suite.name;
    report.suite_version = suite.version;
    report.suite_sha256 = suite.sha256;
    std::vector<acc::CandidateResult> candidates(2);
    candidates[1].status = acc::Verdict::unqualified;
    const json::Value doc = reparse(acc::standalone_report(report, candidates));
    CHECK(doc.find("schema")->as_string() == acc::kReportSchema);
    CHECK(doc.find("mode")->as_string() == "record");
    REQUIRE(doc.find("candidates") != nullptr);
    REQUIRE(doc.find("candidates")->as_array().size() == 2u);
    CHECK(doc.find("candidates")->as_array()[0].find("status")->as_string() == "unchecked");
    CHECK(doc.find("candidates")->as_array()[1].find("status")->as_string() == "unqualified");
}

TEST_CASE("mode and verdict text") {
    CHECK(acc::to_string(acc::Mode::off) == "off");
    CHECK(acc::to_string(acc::Mode::record) == "record");
    CHECK(acc::to_string(acc::Mode::enforce) == "enforce");
    CHECK(acc::parse_mode("off") == std::optional<acc::Mode>(acc::Mode::off));
    CHECK(acc::parse_mode("record") == std::optional<acc::Mode>(acc::Mode::record));
    CHECK(acc::parse_mode("enforce") == std::optional<acc::Mode>(acc::Mode::enforce));
    CHECK(!acc::parse_mode("Enforce").has_value());
    CHECK(!acc::parse_mode("").has_value());
    CHECK(acc::to_string(acc::Verdict::accepted) == "accepted");
    CHECK(acc::to_string(acc::Verdict::rejected) == "rejected");
    CHECK(acc::to_string(acc::Verdict::unqualified) == "unqualified");
    CHECK(acc::to_string(acc::Verdict::unchecked) == "unchecked");
    CHECK(acc::to_string(acc::ReferenceKind::r_kv) == "R-kv");
    CHECK(acc::to_string(acc::ReferenceKind::r_w) == "R-w");
}

}  // TEST_SUITE
