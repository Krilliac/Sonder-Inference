#include <doctest/doctest.h>

#include <clocale>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <vector>

#include "sonder/inference/acceptance.hpp"

namespace acc = sonder::inference::acceptance;

namespace {

acc::Suite embedded() {
    auto loaded = acc::load_embedded_suite();
    REQUIRE_MESSAGE(loaded.ok(), loaded.status().to_string());
    return loaded.value();
}

acc::Probe digits_probe(const std::string& expected, bool separators = true) {
    acc::Probe probe;
    probe.id = "fib31";
    probe.prompt = "p";
    probe.max_tokens = 24;
    probe.grader.kind = acc::GraderKind::digits;
    probe.grader.expected = expected;
    probe.grader.thousands_separators = separators;
    return probe;
}

acc::Transcript said(const std::string& content, const std::string& finish = "stop") {
    acc::Transcript t;
    t.content = content;
    t.finish_reason = finish;
    return t;
}

std::string fib_answer(const acc::Probe& probe) { return acc::oracle_transcript(probe).content; }

std::string replace_once(std::string text, const std::string& from, const std::string& to) {
    const auto at = text.find(from);
    REQUIRE(at != std::string::npos);
    text.replace(at, from.size(), to);
    return text;
}

std::string read_file(const char* path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

}  // namespace

TEST_SUITE("acceptance.graders") {

TEST_CASE("digit extraction takes the last maximal run") {
    CHECK(acc::extract_last_digit_run("1,346,210") == "1346210");
    CHECK(acc::extract_last_digit_run("1,346,269") == "1346269");
    CHECK(acc::extract_last_digit_run("The answer is 1346269.") == "1346269");
    CHECK(acc::extract_last_digit_run("1346269.0") == "0");
    CHECK(acc::extract_last_digit_run("84, 85") == "85");
    CHECK(acc::extract_last_digit_run("21 x 4 = 84") == "84");
    CHECK(acc::extract_last_digit_run("12,34") == "34");      // not a thousands group
    CHECK(acc::extract_last_digit_run("1,2345") == "2345");   // four digits after the comma
    CHECK(acc::extract_last_digit_run("no digits here").empty());
    CHECK(acc::extract_last_digit_run("").empty());
    CHECK(acc::extract_last_digit_run("1,346,269", false) == "269");
}

TEST_CASE("digit grader rejects every known-bad form of F31") {
    const acc::Probe probe = digits_probe("1346269");
    const std::vector<std::string> bad = {
        "1,346,210",                         // the reported failure, digit for digit
        "1346210",
        "1346269.0",
        "1346269 and then 1346270",          // a second, different number
        "F(31) = 1,346,269, F(32) = 2,178,309",
        "13462690",
        "346269",
    };
    for (const std::string& content : bad) {
        CAPTURE(content);
        const acc::ProbeGrade grade = acc::grade_probe(probe, said(content));
        CHECK(grade.status == acc::TierStatus::fail);
        CHECK(acc::has_reason(grade.reasons, acc::reason::exact_mismatch));
        CHECK(grade.protocol_ok);  // a wrong answer is an answer fault, not a protocol fault
        REQUIRE(grade.failed.size() == 1u);
        CHECK(grade.failed[0].expected == "1346269");
    }
    const acc::ProbeGrade reported = acc::grade_probe(probe, said("1,346,210"));
    CHECK(reported.failed[0].got == "1346210");
    CHECK(reported.answer == "1346210");
    CHECK(reported.reasons[0].str() == "exact_mismatch:fib31");
}

TEST_CASE("digit grader rejects an empty answer as empty output") {
    const acc::Probe probe = digits_probe("1346269");
    for (const std::string content : {"", "   \n\t"}) {
        const acc::ProbeGrade grade = acc::grade_probe(probe, said(content));
        CHECK(grade.status == acc::TierStatus::fail);
        CHECK(acc::has_reason(grade.reasons, acc::reason::empty_output));
        CHECK(!grade.protocol_ok);
    }
    // Text without any digit is an answer fault.
    const acc::ProbeGrade words = acc::grade_probe(probe, said("I cannot compute that."));
    CHECK(words.status == acc::TierStatus::fail);
    CHECK(acc::has_reason(words.reasons, acc::reason::exact_mismatch));
}

TEST_CASE("digit grader accepts the right number with separators or prose") {
    const acc::Probe probe = digits_probe("1346269");
    for (const std::string content :
         {"1346269", "1,346,269", "The 31st Fibonacci number is 1,346,269.", "F(31) = 1346269\n", "  1346269  "}) {
        CAPTURE(content);
        const acc::ProbeGrade grade = acc::grade_probe(probe, said(content));
        CHECK(grade.status == acc::TierStatus::pass);
        CHECK(grade.reasons.empty());
        CHECK(grade.failed.empty());
        CHECK(grade.protocol_ok);
        CHECK(grade.answer == "1346269");
    }
}

TEST_CASE("finish reason length on a probe is truncated even when the answer is right") {
    const acc::Probe probe = digits_probe("84");
    const acc::ProbeGrade grade = acc::grade_probe(probe, said("84", "length"));
    CHECK(grade.status == acc::TierStatus::fail);
    CHECK(acc::has_reason(grade.reasons, acc::reason::truncated));
    CHECK(!grade.protocol_ok);

    const acc::ProbeGrade odd = acc::grade_probe(probe, said("84", "content_filter"));
    CHECK(odd.status == acc::TierStatus::fail);
    CHECK(acc::has_reason(odd.reasons, acc::reason::bad_finish));
    CHECK(!odd.protocol_ok);
}

TEST_CASE("copy grader does not forgive separators or a changed digit") {
    const acc::Suite suite = embedded();
    const acc::Probe& probe = *suite.find("digit_copy");
    const std::string key = probe.grader.expected;
    CHECK(acc::grade_probe(probe, said(key)).status == acc::TierStatus::pass);
    CHECK(acc::grade_probe(probe, said("`" + key + "`")).status == acc::TierStatus::pass);

    std::string slipped = key;
    slipped[40] = slipped[40] == '7' ? '8' : '7';
    const acc::ProbeGrade slip = acc::grade_probe(probe, said(slipped));
    CHECK(slip.status == acc::TierStatus::fail);
    CHECK(slip.reasons[0].str() == "exact_mismatch:digit_copy");

    std::string grouped = key.substr(0, 61) + "," + key.substr(61);
    CHECK(acc::grade_probe(probe, said(grouped)).status == acc::TierStatus::fail);
    CHECK(acc::grade_probe(probe, said(key.substr(0, 63))).status == acc::TierStatus::fail);
}

TEST_CASE("fib grader names the wrong item and records F30 to F35") {
    const acc::Suite suite = embedded();
    const acc::Probe& probe = *suite.find("fib_list");
    const std::string good = fib_answer(probe);

    const acc::ProbeGrade pass = acc::grade_probe(probe, said(good));
    CHECK(pass.status == acc::TierStatus::pass);
    REQUIRE(pass.reported.size() == 6u);
    CHECK(pass.reported[0].item == "F30");
    CHECK(pass.reported[0].got == "832040");
    CHECK(pass.reported[1].item == "F31");
    CHECK(pass.reported[1].got == "1346269");
    CHECK(pass.reported[5].item == "F35");
    CHECK(pass.reported[5].got == "9227465");

    // The reported failure: F31 = 1,346,210.
    const acc::ProbeGrade bad = acc::grade_probe(probe, said(replace_once(good, "1346269", "1,346,210")));
    CHECK(bad.status == acc::TierStatus::fail);
    CHECK(bad.protocol_ok);
    REQUIRE(bad.reasons.size() == 1u);
    CHECK(bad.reasons[0].str() == "exact_mismatch:fib_list:F31");
    REQUIRE(bad.failed.size() == 1u);
    CHECK(bad.failed[0].id == "fib_list");
    CHECK(bad.failed[0].item == "F31");
    CHECK(bad.failed[0].expected == "1346269");
    CHECK(bad.failed[0].got == "1346210");
    CHECK(bad.reported[1].got == "1346210");
    CHECK(bad.answer != pass.answer);

    // Labelled lines and thousands separators are still read line by line.
    std::string labelled;
    for (std::size_t i = 0; i < probe.grader.expected_lines.size(); ++i) {
        labelled += "F(" + std::to_string(i + 1) + ") = " + probe.grader.expected_lines[i] + "\n";
    }
    CHECK(acc::grade_probe(probe, said(labelled)).status == acc::TierStatus::pass);

    // A missing last line is a count mismatch.
    const auto cut = good.rfind('\n', good.size() - 2);
    const acc::ProbeGrade shorter = acc::grade_probe(probe, said(good.substr(0, cut + 1)));
    CHECK(shorter.status == acc::TierStatus::fail);
    CHECK(shorter.reasons.back().str() == "exact_mismatch:fib_list:count");
}

TEST_CASE("json grader accepts the answer key with or without one code fence") {
    const acc::Suite suite = embedded();
    const acc::Probe& probe = *suite.find("json_object");
    const std::string good = acc::oracle_transcript(probe).content;
    CHECK(acc::grade_probe(probe, said(good)).status == acc::TierStatus::pass);
    CHECK(acc::grade_probe(probe, said("```json\n" + good + "\n```")).status == acc::TierStatus::pass);
    CHECK(acc::grade_probe(probe, said("```\n" + good + "\n```\n")).status == acc::TierStatus::pass);
    CHECK(acc::grade_probe(probe, said("  " + good + "\n")).status == acc::TierStatus::pass);
    // Key order is free.
    CHECK(acc::grade_probe(probe, said(R"({"tags":["alpha","beta"],"enabled":true,"ratio":0.25,"port":11435,"service":"relay-7"})"))
              .status == acc::TierStatus::pass);
}

TEST_CASE("json grader rejects malformed output as a protocol fault") {
    const acc::Suite suite = embedded();
    const acc::Probe& probe = *suite.find("json_object");
    const std::string good = acc::oracle_transcript(probe).content;
    struct Row {
        const char* name;
        std::string content;
    };
    const std::vector<Row> rows = {
        {"trailing text", good + " Hope that helps!"},
        {"leading text", "Here you go: " + good},
        {"truncated object", good.substr(0, good.size() - 9)},
        {"two objects", good + "\n" + good},
        {"duplicated key", R"({"service":"relay-7","service":"relay-7","port":11435,"ratio":0.25,"enabled":true,"tags":["alpha","beta"]})"},
        {"array instead of object", "[" + good + "]"},
        {"two fences", "```json\n```json\n" + good + "\n```\n```"},
        {"unterminated fence", "```json\n" + good},
    };
    for (const Row& row : rows) {
        CAPTURE(row.name);
        const acc::ProbeGrade grade = acc::grade_probe(probe, said(row.content));
        CHECK(grade.status == acc::TierStatus::fail);
        CHECK(acc::has_reason(grade.reasons, acc::reason::json_invalid));
        CHECK(!grade.protocol_ok);
    }
}

TEST_CASE("json grader rejects wrong keys types and values as answer faults") {
    const acc::Suite suite = embedded();
    const acc::Probe& probe = *suite.find("json_object");
    struct Row {
        const char* name;
        const char* content;
        const char* reason;
    };
    const std::vector<Row> rows = {
        {"wrong type", R"({"service":"relay-7","port":"11435","ratio":0.25,"enabled":true,"tags":["alpha","beta"]})",
         "exact_mismatch:json_object:port"},
        {"integer written as float", R"({"service":"relay-7","port":11435.5,"ratio":0.25,"enabled":true,"tags":["alpha","beta"]})",
         "exact_mismatch:json_object:port"},
        {"extra key", R"({"service":"relay-7","port":11435,"ratio":0.25,"enabled":true,"tags":["alpha","beta"],"note":"x"})",
         "exact_mismatch:json_object:key_set"},
        {"missing key", R"({"service":"relay-7","port":11435,"ratio":0.25,"enabled":true})",
         "exact_mismatch:json_object:key_set"},
        {"wrong value", R"({"service":"relay-7","port":11434,"ratio":0.25,"enabled":true,"tags":["alpha","beta"]})",
         "exact_mismatch:json_object:port"},
        {"wrong list element type", R"({"service":"relay-7","port":11435,"ratio":0.25,"enabled":true,"tags":["alpha",2]})",
         "exact_mismatch:json_object:tags"},
        {"wrong list order", R"({"service":"relay-7","port":11435,"ratio":0.25,"enabled":true,"tags":["beta","alpha"]})",
         "exact_mismatch:json_object:tags"},
        {"bool as string", R"({"service":"relay-7","port":11435,"ratio":0.25,"enabled":"true","tags":["alpha","beta"]})",
         "exact_mismatch:json_object:enabled"},
    };
    for (const Row& row : rows) {
        CAPTURE(row.name);
        const acc::ProbeGrade grade = acc::grade_probe(probe, said(row.content));
        CHECK(grade.status == acc::TierStatus::fail);
        CHECK(grade.protocol_ok);
        REQUIRE(!grade.reasons.empty());
        CHECK(grade.reasons[0].str() == row.reason);
        CHECK(!acc::has_reason(grade.reasons, acc::reason::json_invalid));
    }
    // No response text reaches a report: a non-digit value is recorded as a hash.
    const acc::ProbeGrade wrong = acc::grade_probe(
        probe, said(R"({"service":"secret words","port":11435,"ratio":0.25,"enabled":true,"tags":["alpha","beta"]})"));
    REQUIRE(wrong.failed.size() == 1u);
    CHECK(wrong.failed[0].got.rfind("sha256:", 0) == 0);
    CHECK(wrong.failed[0].got.find("secret") == std::string::npos);
}

TEST_CASE("tool call grader accepts one well formed call to any offered tool") {
    const acc::Suite suite = embedded();
    const acc::Probe& probe = *suite.find("tool_call");
    const acc::Transcript good = acc::oracle_transcript(probe);
    CHECK(good.finish_reason == "tool_calls");
    REQUIRE(good.tool_calls.size() == 1u);
    CHECK(good.content.empty());
    const acc::ProbeGrade grade = acc::grade_probe(probe, good);
    CHECK(grade.status == acc::TierStatus::pass);
    CHECK(grade.protocol_ok);

    acc::Transcript other = good;
    other.tool_calls[0].name = "list_directory";
    CHECK(acc::grade_probe(probe, other).status == acc::TierStatus::pass);
}

TEST_CASE("tool call grader rejects each malformed call for its own reason") {
    const acc::Suite suite = embedded();
    const acc::Probe& probe = *suite.find("tool_call");
    const acc::Transcript good = acc::oracle_transcript(probe);

    SUBCASE("arguments that are not JSON") {
        acc::Transcript t = good;
        t.tool_calls[0].arguments = "{path: config/relay-7.toml}";
        const acc::ProbeGrade grade = acc::grade_probe(probe, t);
        CHECK(grade.status == acc::TierStatus::fail);
        CHECK(grade.reasons[0].str() == "tool_call_invalid:tool_call:arguments");
        CHECK(!grade.protocol_ok);
    }
    SUBCASE("arguments that are JSON but not an object") {
        acc::Transcript t = good;
        t.tool_calls[0].arguments = "\"config/relay-7.toml\"";
        CHECK(acc::grade_probe(probe, t).reasons[0].str() == "tool_call_invalid:tool_call:arguments");
    }
    SUBCASE("unknown tool name") {
        acc::Transcript t = good;
        t.tool_calls[0].name = "open_file";
        const acc::ProbeGrade grade = acc::grade_probe(probe, t);
        CHECK(grade.status == acc::TierStatus::fail);
        CHECK(grade.reasons[0].str() == "tool_call_invalid:tool_call:unknown_tool");
        CHECK(!grade.protocol_ok);
    }
    SUBCASE("missing required key") {
        acc::Transcript t = good;
        t.tool_calls[0].arguments = R"({"file":"config/relay-7.toml"})";
        const acc::ProbeGrade grade = acc::grade_probe(probe, t);
        CHECK(grade.status == acc::TierStatus::fail);
        CHECK(grade.reasons[0].str() == "tool_call_invalid:tool_call:missing:path");
        CHECK(!grade.protocol_ok);
    }
    SUBCASE("two calls") {
        acc::Transcript t = good;
        t.tool_calls.push_back(t.tool_calls[0]);
        const acc::ProbeGrade grade = acc::grade_probe(probe, t);
        CHECK(grade.status == acc::TierStatus::fail);
        CHECK(grade.reasons[0].str() == "tool_call_invalid:tool_call:call_count");
    }
    SUBCASE("finish reason stop with a call in the text") {
        acc::Transcript t;
        t.finish_reason = "stop";
        t.content = R"(<tool_call>{"name":"read_file","arguments":{"path":"config/relay-7.toml"}}</tool_call>)";
        const acc::ProbeGrade grade = acc::grade_probe(probe, t);
        CHECK(grade.status == acc::TierStatus::fail);
        CHECK(acc::has_reason(grade.reasons, acc::reason::tool_call_invalid));
        CHECK(grade.reasons[0].str() == "tool_call_invalid:tool_call:finish");
        CHECK(!grade.protocol_ok);
    }
    SUBCASE("finish reason stop even with a structured call") {
        acc::Transcript t = good;
        t.finish_reason = "stop";
        CHECK(acc::grade_probe(probe, t).reasons[0].str() == "tool_call_invalid:tool_call:finish");
    }
    SUBCASE("finish reason length") {
        acc::Transcript t = good;
        t.finish_reason = "length";
        const acc::ProbeGrade grade = acc::grade_probe(probe, t);
        CHECK(acc::has_reason(grade.reasons, acc::reason::truncated));
        CHECK(grade.status == acc::TierStatus::fail);
    }
    SUBCASE("wrong path is an answer fault") {
        acc::Transcript t = good;
        t.tool_calls[0].arguments = R"({"path":"config/relay-8.toml"})";
        const acc::ProbeGrade grade = acc::grade_probe(probe, t);
        CHECK(grade.status == acc::TierStatus::fail);
        CHECK(grade.reasons[0].str() == "exact_mismatch:tool_call:path");
        CHECK(grade.protocol_ok);
    }
    SUBCASE("duplicated argument key") {
        acc::Transcript t = good;
        t.tool_calls[0].arguments = R"({"path":"x","path":"config/relay-7.toml"})";
        CHECK(acc::grade_probe(probe, t).reasons[0].str() == "tool_call_invalid:tool_call:arguments");
    }
}

TEST_CASE("tier 0 flags empty degenerate and non finite responses") {
    SUBCASE("clean") {
        acc::Transcript t = said("A normal answer of ordinary length that does not repeat itself.");
        t.token_ids = {5, 9, 5, 9, 12};
        t.logprobs = {-0.1, -2.5};
        t.timings = {12.5, 30.0};
        CHECK(acc::check_tier0(t).empty());
    }
    SUBCASE("empty and whitespace") {
        CHECK(acc::has_reason(acc::check_tier0(said("")), acc::reason::empty_output));
        CHECK(acc::has_reason(acc::check_tier0(said(" \r\n\t")), acc::reason::empty_output));
        CHECK(acc::check_tier0(said(""), true).empty());
    }
    SUBCASE("token ids: four identical tokens") {
        acc::Transcript t = said("the the the the");
        t.token_ids = {7, 7, 7, 7};
        CHECK(acc::has_reason(acc::check_tier0(t), acc::reason::degenerate_output));
        t.token_ids = {7, 7, 7};
        CHECK(acc::check_tier0(t).empty());  // below the four-token minimum
        t.token_ids = {7, 7, 7, 8};
        CHECK(acc::check_tier0(t).empty());
    }
    SUBCASE("text fallback: one unit repeated over at least 32 bytes") {
        CHECK(acc::has_reason(acc::check_tier0(said(std::string(32, '!'))), acc::reason::degenerate_output));
        CHECK(acc::check_tier0(said(std::string(31, '!'))).empty());
        std::string unit8;
        for (int i = 0; i < 5; ++i) unit8 += "abcdefgh";
        CHECK(acc::has_reason(acc::check_tier0(said(unit8)), acc::reason::degenerate_output));
        std::string unit9;
        for (int i = 0; i < 5; ++i) unit9 += "abcdefghi";
        CHECK(acc::check_tier0(said(unit9)).empty());  // nine-byte unit is outside the rule
        // With token ids present, the ids decide.
        acc::Transcript t = said(std::string(40, '!'));
        t.token_ids = {1, 2, 3, 4};
        CHECK(acc::check_tier0(t).empty());
    }
    SUBCASE("non finite") {
        acc::Transcript null_lp = said("fine text");
        null_lp.null_logprobs = 1;
        CHECK(acc::has_reason(acc::check_tier0(null_lp), acc::reason::non_finite));
        acc::Transcript nan_lp = said("fine text");
        nan_lp.logprobs = {-0.5, std::numeric_limits<double>::quiet_NaN()};
        CHECK(acc::has_reason(acc::check_tier0(nan_lp), acc::reason::non_finite));
        acc::Transcript inf_lp = said("fine text");
        inf_lp.logprobs = {-std::numeric_limits<double>::infinity()};
        CHECK(acc::has_reason(acc::check_tier0(inf_lp), acc::reason::non_finite));
        acc::Transcript inf_timing = said("fine text");
        inf_timing.timings = {std::numeric_limits<double>::infinity()};
        CHECK(acc::has_reason(acc::check_tier0(inf_timing), acc::reason::non_finite));
    }
}

TEST_CASE("oracle transcripts pass every embedded probe") {
    const acc::Suite suite = embedded();
    for (const acc::Probe& probe : suite.probes) {
        CAPTURE(probe.id);
        const acc::ProbeGrade grade = acc::grade_probe(probe, acc::oracle_transcript(probe));
        CHECK(grade.status == acc::TierStatus::pass);
        CHECK(grade.id == probe.id);
        CHECK(grade.reasons.empty());
        CHECK(!grade.answer.empty());
    }
}

TEST_CASE("quality_probes graders run on the corpus reference answers") {
    const std::string text = read_file(SONDER_TEST_QUALITY_PROBES_CORPUS);
    auto loaded = acc::load_suite(text);
    REQUIRE_MESSAGE(loaded.ok(), loaded.status().to_string());
    auto parsed = sonder::inference::json::parse(text);
    REQUIRE(parsed.ok());
    const auto& items = parsed.value().find("quality_probes")->as_array();
    std::size_t graded = 0;
    std::size_t unsupported = 0;
    for (const auto& item : items) {
        const std::string id = item.find("id")->as_string();
        CAPTURE(id);
        const acc::Probe* probe = loaded.value().find(id);
        REQUIRE(probe != nullptr);
        const acc::ProbeGrade grade = acc::grade_probe(*probe, said(item.find("reference_answer")->as_string()));
        if (probe->grader.kind == acc::GraderKind::python_code) {
            // Needs code execution: never a pass here.
            CHECK(grade.status == acc::TierStatus::unsupported);
            CHECK(acc::has_reason(grade.reasons, acc::reason::grader_unsupported));
            ++unsupported;
        } else {
            CHECK(grade.status == acc::TierStatus::pass);
            ++graded;
        }
    }
    CHECK(graded == 9u);
    CHECK(unsupported == 3u);
}

TEST_CASE("quality_probes graders reject wrong answers") {
    auto loaded = acc::load_suite(read_file(SONDER_TEST_QUALITY_PROBES_CORPUS));
    REQUIRE(loaded.ok());
    const acc::Suite& suite = loaded.value();

    const acc::Probe& math = *suite.find("math_linear_comb");
    CHECK(acc::grade_probe(math, said("work\nFINAL_ANSWER: 2900")).status == acc::TierStatus::pass);
    CHECK(acc::grade_probe(math, said("FINAL_ANSWER: 2,900")).status == acc::TierStatus::pass);
    CHECK(acc::grade_probe(math, said("FINAL_ANSWER: 2901")).status == acc::TierStatus::fail);
    CHECK(acc::grade_probe(math, said("The answer is 2900")).status == acc::TierStatus::fail);  // no answer line
    CHECK(acc::grade_probe(math, said("FINAL_ANSWER: 2900\nFINAL_ANSWER: 7")).status == acc::TierStatus::fail);
    CHECK(acc::grade_probe(math, said("FINAL_ANSWER: about 2900")).status == acc::TierStatus::fail);

    const acc::Probe& order = *suite.find("logic_service_order");
    CHECK(acc::grade_probe(order, said("ORDER: Charlie, Delta, Bravo, Alpha")).status == acc::TierStatus::pass);
    CHECK(acc::grade_probe(order, said("ORDER: Delta, Charlie, Bravo, Alpha")).status == acc::TierStatus::fail);

    const acc::Probe& bullets = *suite.find("logic_strict_three_bullets");
    const std::string three = "- The prefill stage reads the prompt.\n- The decode stage emits tokens.\n- The speculation stage drafts ahead.";
    CHECK(acc::grade_probe(bullets, said(three)).status == acc::TierStatus::pass);
    CHECK(acc::grade_probe(bullets, said(three + "\n- A fourth line.")).status == acc::TierStatus::fail);
    CHECK(acc::grade_probe(bullets, said("- The prefill stage reads the prompt.\n- However, the decode stage emits tokens.\n- The speculation stage drafts ahead."))
              .status == acc::TierStatus::fail);
    CHECK(acc::grade_probe(bullets, said("- The prefill stage reads the prompt.\n\n- The decode stage emits tokens.\n- The speculation stage drafts ahead."))
              .status == acc::TierStatus::fail);
    CHECK(acc::grade_probe(bullets, said("- The prefill stage reads the prompt.\n- The decode stage emits tokens.\n- The third stage drafts ahead."))
              .status == acc::TierStatus::fail);

    const acc::Probe& gpu = *suite.find("json_gpu_telemetry");
    CHECK(acc::grade_probe(gpu, said(R"({"vendor":"nvidia","device_name":"NVIDIA GeForce RTX 5070 Ti","vram_mib":16384,"is_uma":true,"backends":["cuda","vulkan"]})"))
              .status == acc::TierStatus::fail);
}

TEST_CASE("math grader reads and writes numbers the same way under a comma decimal locale") {
    acc::Probe probe;
    probe.id = "ratio";
    probe.prompt = "p";
    probe.max_tokens = 32;
    probe.grader.kind = acc::GraderKind::math;
    probe.grader.expected_number = 41.5;
    probe.grader.tolerance = 0.01;

    const auto check = [&] {
        CHECK(acc::grade_probe(probe, said("FINAL_ANSWER: 41.5")).status == acc::TierStatus::pass);
        CHECK(acc::grade_probe(probe, said("FINAL_ANSWER: +41.5")).status == acc::TierStatus::pass);
        CHECK(acc::grade_probe(probe, said("FINAL_ANSWER: 4.15e1")).status == acc::TierStatus::pass);
        CHECK(acc::oracle_transcript(probe).content == "FINAL_ANSWER: 41.5");
        CHECK(acc::grade_probe(probe, acc::oracle_transcript(probe)).status == acc::TierStatus::pass);
        const acc::ProbeGrade wrong = acc::grade_probe(probe, said("FINAL_ANSWER: 42.5"));
        CHECK(wrong.status == acc::TierStatus::fail);
        REQUIRE(wrong.failed.size() == 1u);
        CHECK(wrong.failed[0].expected == "41.5");
        // "41,5" is not 41.5 in any locale: the comma is a thousands separator here, so it reads as 415.
        CHECK(acc::grade_probe(probe, said("FINAL_ANSWER: 41,5")).status == acc::TierStatus::fail);
        // Not decimal numbers.
        for (const char* text : {"FINAL_ANSWER: 0x29.8p0", "FINAL_ANSWER: inf", "FINAL_ANSWER: nan", "FINAL_ANSWER: +-41.5",
                                 "FINAL_ANSWER: -", "FINAL_ANSWER: 41.5 or so"}) {
            CAPTURE(text);
            const acc::ProbeGrade g = acc::grade_probe(probe, said(text));
            CHECK(g.status == acc::TierStatus::fail);
            CHECK(g.reasons.back().item == "no_answer");
        }
        acc::Probe whole = probe;
        whole.grader.expected_number = 2900.0;
        whole.grader.tolerance = 0.0;
        CHECK(acc::oracle_transcript(whole).content == "FINAL_ANSWER: 2900");
        whole.grader.expected_number = -3.0;
        CHECK(acc::oracle_transcript(whole).content == "FINAL_ANSWER: -3");
        CHECK(acc::grade_probe(whole, said("FINAL_ANSWER: -3")).status == acc::TierStatus::pass);
    };

    SUBCASE("C locale") { check(); }
    SUBCASE("a locale whose decimal point is a comma") {
        const std::string previous = std::setlocale(LC_NUMERIC, nullptr);
        const char* found = nullptr;
        for (const char* name : {"de_DE.UTF-8", "de_DE.utf8", "de_DE", "de-DE", "German_Germany.1252", "fr_FR.UTF-8", "fr-FR"}) {
            if (std::setlocale(LC_NUMERIC, name) != nullptr) {
                found = name;
                break;
            }
        }
        if (found == nullptr) {
            // Nothing to switch to on this machine: say so instead of passing as if the locale had been tested.
            std::setlocale(LC_NUMERIC, previous.c_str());
            WARN_MESSAGE(false, "no comma-decimal locale is installed; the locale half of this test did not run");
            return;
        }
        CAPTURE(found);
        // Proof the locale is live: printf now writes a comma.
        char buffer[16];
        std::snprintf(buffer, sizeof(buffer), "%.1f", 1.5);
        const std::string printed = buffer;
        check();
        std::setlocale(LC_NUMERIC, previous.c_str());
        CHECK(printed == "1,5");
    }
}

}  // TEST_SUITE
