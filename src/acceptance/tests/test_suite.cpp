#include <doctest/doctest.h>

#include <cstdint>
#include <fstream>
#include <iterator>
#include <set>
#include <string>
#include <vector>

#include "common/sha256.hpp"
#include "sonder/inference/acceptance.hpp"

namespace acc = sonder::inference::acceptance;
namespace json = sonder::inference::json;

namespace {

std::string read_file(const char* path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

std::string minimal_suite(const std::string& probes) {
    return R"({"schema":"sonder.inference.acceptance-suite/1","name":"t","version":"9","probes":[)" + probes + "]}";
}

}  // namespace

TEST_SUITE("acceptance.suite") {

TEST_CASE("embedded suite is the corpus file byte for byte") {
    const std::string on_disk = read_file(SONDER_TEST_ACCEPTANCE_SUITE);
    REQUIRE(!on_disk.empty());
    const std::string_view embedded = acc::embedded_suite_text();
    CHECK(embedded.size() == on_disk.size());
    CHECK(std::string(embedded) == on_disk);
}

TEST_CASE("embedded suite loads with its identity") {
    auto loaded = acc::load_embedded_suite();
    REQUIRE_MESSAGE(loaded.ok(), loaded.status().to_string());
    const acc::Suite& suite = loaded.value();
    CHECK(suite.schema == acc::kSuiteSchema);
    CHECK(suite.name == "acceptance");
    CHECK(suite.version == "1");
    CHECK(suite.sha256 == sonder::inference::detail::sha256_hex(acc::embedded_suite_text()));
    CHECK(suite.sha256.size() == 64u);
    CHECK(suite.ref() == "acceptance/1@" + suite.sha256.substr(0, 12));
}

TEST_CASE("embedded suite has the nine exact probes with the design caps") {
    auto loaded = acc::load_embedded_suite();
    REQUIRE(loaded.ok());
    const acc::Suite& suite = loaded.value();
    struct Row {
        const char* id;
        acc::GraderKind kind;
        std::int64_t cap;
    };
    const std::vector<Row> rows = {
        {"mul_small", acc::GraderKind::digits, 16},     {"mul_3x3", acc::GraderKind::digits, 24},
        {"mul_4x4", acc::GraderKind::digits, 24},       {"mul_4x4_b", acc::GraderKind::digits, 24},
        {"mul_5x4", acc::GraderKind::digits, 24},       {"fib_list", acc::GraderKind::digit_lines, 320},
        {"digit_copy", acc::GraderKind::digits, 96},    {"json_object", acc::GraderKind::json_schema, 96},
        {"tool_call", acc::GraderKind::tool_call, 96},
    };
    REQUIRE(suite.probes.size() == rows.size());
    for (const Row& row : rows) {
        CAPTURE(row.id);
        const acc::Probe* probe = suite.find(row.id);
        REQUIRE(probe != nullptr);
        CHECK(probe->grader.kind == row.kind);
        CHECK(probe->max_tokens == row.cap);
        CHECK(probe->tier == "1a");
        CHECK(probe->temperature == 0.0);
        CHECK(probe->seed == 42);
        CHECK(!probe->prompt.empty());
    }
    CHECK(suite.find("no_such_probe") == nullptr);
    CHECK(suite.power.min_armed == 5);
    CHECK(suite.power.core ==
          std::vector<std::string>{"fib_list", "mul_3x3", "mul_4x4", "mul_4x4_b", "mul_5x4"});
}

TEST_CASE("embedded answer key matches integer arithmetic done here") {
    auto loaded = acc::load_embedded_suite();
    REQUIRE(loaded.ok());
    const acc::Suite& suite = loaded.value();
    const auto expected = [&](const char* id) { return suite.find(id)->grader.expected; };
    CHECK(expected("mul_small") == std::to_string(std::int64_t{21} * 4));
    CHECK(expected("mul_3x3") == std::to_string(std::int64_t{739} * 286));
    CHECK(expected("mul_4x4") == std::to_string(std::int64_t{4827} * 3916));
    CHECK(expected("mul_4x4_b") == std::to_string(std::int64_t{6007} * 7003));
    CHECK(expected("mul_5x4") == std::to_string(std::int64_t{12345} * 6789));

    const acc::GraderSpec& fib = suite.find("fib_list")->grader;
    REQUIRE(fib.expected_lines.size() == 35u);
    std::uint64_t a = 1;
    std::uint64_t b = 1;
    for (std::size_t i = 0; i < 35; ++i) {
        CAPTURE(i);
        CHECK(fib.expected_lines[i] == std::to_string(a));
        const std::uint64_t next = a + b;
        a = b;
        b = next;
    }
    CHECK(fib.expected_lines[30] == "1346269");  // F31, the value in the motivating report
    CHECK(fib.item_prefix == "F");
    CHECK(fib.first_index == 1);
    CHECK(fib.report_items == std::vector<std::int64_t>{30, 31, 32, 33, 34, 35});

    const acc::GraderSpec& copy = suite.find("digit_copy")->grader;
    CHECK(copy.expected.size() == 64u);
    CHECK(copy.expected.find_first_not_of("0123456789") == std::string::npos);
    CHECK(!copy.thousands_separators);
    // The prompt must contain the string the grader expects.
    CHECK(suite.find("digit_copy")->prompt.find(copy.expected) != std::string::npos);
}

TEST_CASE("embedded tool probe offers three tools and requires a call") {
    auto loaded = acc::load_embedded_suite();
    REQUIRE(loaded.ok());
    const acc::Probe* probe = loaded.value().find("tool_call");
    REQUIRE(probe != nullptr);
    CHECK(probe->tool_choice == "required");
    REQUIRE(probe->tools.is_array());
    CHECK(probe->tools.as_array().size() == 3u);
    REQUIRE(probe->tool_specs.size() == 3u);
    std::set<std::string> names;
    for (const auto& tool : probe->tool_specs) {
        names.insert(tool.name);
        CHECK(tool.required == std::vector<std::string>{"path"});
    }
    CHECK(names.size() == 3u);
    const json::Value* path = probe->grader.expected_values.find("path");
    REQUIRE(path != nullptr);
    CHECK(probe->prompt.find(path->as_string()) != std::string::npos);
}

TEST_CASE("embedded needle parameters follow the design") {
    auto loaded = acc::load_embedded_suite();
    REQUIRE(loaded.ok());
    REQUIRE(loaded.value().needle.has_value());
    const acc::NeedleSpec& needle = *loaded.value().needle;
    CHECK(needle.reserve_tokens == 2048);
    CHECK(needle.max_output_tokens == 64);
    CHECK(needle.fill_min == doctest::Approx(0.90));
    CHECK(needle.fill_max == doctest::Approx(1.00));
    REQUIRE(needle.depths.size() == 3u);
    CHECK(needle.depths[0] == doctest::Approx(0.10));
    CHECK(needle.depths[1] == doctest::Approx(0.50));
    CHECK(needle.depths[2] == doctest::Approx(0.90));
    CHECK(!needle.colours.empty());
    CHECK(!needle.animals.empty());
}

TEST_CASE("loader reads the existing quality_probes shape") {
    const std::string text = read_file(SONDER_TEST_QUALITY_PROBES_CORPUS);
    REQUIRE(!text.empty());
    auto loaded = acc::load_suite(text);
    REQUIRE_MESSAGE(loaded.ok(), loaded.status().to_string());
    const acc::Suite& suite = loaded.value();
    CHECK(suite.probes.size() == 12u);
    CHECK(suite.sha256 == sonder::inference::detail::sha256_hex(text));
    CHECK(!suite.name.empty());
    CHECK(!suite.needle.has_value());

    std::size_t math = 0;
    std::size_t python = 0;
    std::size_t json_schema = 0;
    std::size_t logic = 0;
    for (const acc::Probe& probe : suite.probes) {
        CHECK(probe.max_tokens > 0);
        CHECK(probe.seed == 42);
        switch (probe.grader.kind) {
            case acc::GraderKind::math: ++math; break;
            case acc::GraderKind::python_code: ++python; break;
            case acc::GraderKind::json_schema: ++json_schema; break;
            case acc::GraderKind::logic: ++logic; break;
            default: FAIL("unexpected grader kind for " << probe.id);
        }
    }
    CHECK(math == 3u);
    CHECK(python == 3u);
    CHECK(json_schema == 3u);
    CHECK(logic == 3u);

    const acc::Probe* linear = suite.find("math_linear_comb");
    REQUIRE(linear != nullptr);
    CHECK(linear->grader.expected_number == doctest::Approx(2900.0));
    const acc::Probe* gpu = suite.find("json_gpu_telemetry");
    REQUIRE(gpu != nullptr);
    CHECK(gpu->grader.exact_keys);
    CHECK(gpu->grader.required_keys.size() == 5u);
    CHECK(gpu->response_format.is_object());
    // The corpus's reference answers are carried for the grader self-test.
    CHECK(linear->reference_answer.find("FINAL_ANSWER: 2900") != std::string::npos);
    for (const acc::Probe& probe : suite.probes) {
        CAPTURE(probe.id);
        CHECK(!probe.reference_answer.empty());
    }
    // The corpus is a benchmark file with sections of its own (`prefill`,
    // `decode_regimes`, its own `defaults`): those are not acceptance settings and do not stop the load.
    auto parsed = json::parse(text);
    REQUIRE(parsed.ok());
    CHECK(parsed.value().find("defaults") != nullptr);
    CHECK(parsed.value().find("decode_regimes") != nullptr);
}

TEST_CASE("loader rejects suites that could not grade") {
    struct Row {
        const char* name;
        std::string text;
    };
    const std::string good = R"({"id":"a","category":"c","prompt":"p","max_tokens":8,"grader":{"type":"digits","expected":"84"}})";
    const std::vector<Row> rows = {
        {"not json", "{"},
        {"not an object", "[]"},
        {"neither shape", R"({"schema":"sonder.inference.acceptance-suite/1","name":"t","version":"1"})"},
        {"wrong schema", R"({"schema":"sonder.inference.acceptance-suite/2","name":"t","version":"1","probes":[)" + good + "]}"},
        {"no probes", minimal_suite("")},
        {"duplicate id", minimal_suite(good + "," + good)},
        {"unknown grader", minimal_suite(R"({"id":"a","category":"c","prompt":"p","max_tokens":8,"grader":{"type":"vibes"}})")},
        {"missing grader", minimal_suite(R"({"id":"a","category":"c","prompt":"p","max_tokens":8})")},
        {"empty prompt", minimal_suite(R"({"id":"a","category":"c","prompt":"","max_tokens":8,"grader":{"type":"digits","expected":"84"}})")},
        {"zero cap", minimal_suite(R"({"id":"a","category":"c","prompt":"p","max_tokens":0,"grader":{"type":"digits","expected":"84"}})")},
        {"digits without key", minimal_suite(R"({"id":"a","category":"c","prompt":"p","max_tokens":8,"grader":{"type":"digits"}})")},
        {"digits key not digits", minimal_suite(R"({"id":"a","category":"c","prompt":"p","max_tokens":8,"grader":{"type":"digits","expected":"8x"}})")},
        {"digit_lines empty", minimal_suite(R"({"id":"a","category":"c","prompt":"p","max_tokens":8,"grader":{"type":"digit_lines","expected":[]}})")},
        {"json unknown type", minimal_suite(R"({"id":"a","category":"c","prompt":"p","max_tokens":8,"grader":{"type":"json_schema","required_keys":{"k":"tuple"},"expected_values":{"k":1}}})")},
        {"tool_call without tools", minimal_suite(R"({"id":"a","category":"c","prompt":"p","max_tokens":8,"grader":{"type":"tool_call","expected_values":{"path":"x"}}})")},
        {"power core names unknown probe",
         R"({"schema":"sonder.inference.acceptance-suite/1","name":"t","version":"1","power":{"min_armed":1,"core":["zzz"]},"probes":[)" + good + "]}"},
        {"duplicate key in suite", R"({"schema":"sonder.inference.acceptance-suite/1","name":"t","name":"u","version":"1","probes":[)" + good + "]}"},
    };
    for (const Row& row : rows) {
        CAPTURE(row.name);
        auto loaded = acc::load_suite(row.text);
        CHECK(!loaded.ok());
        if (!loaded.ok()) {
            CHECK(loaded.status().code() == sonder::inference::ErrorCode::invalid_argument);
            CHECK(!loaded.status().message().empty());
        }
    }
    // Control: the same builder with one valid probe loads, so the rejections above are real.
    auto ok = acc::load_suite(minimal_suite(good));
    REQUIRE_MESSAGE(ok.ok(), ok.status().to_string());
    CHECK(ok.value().name == "t");
    CHECK(ok.value().version == "9");
    CHECK(ok.value().probes.size() == 1u);
}

TEST_CASE("loader rejects unknown keys and unsupported defaults in the acceptance suite shape") {
    const std::string head = R"({"schema":"sonder.inference.acceptance-suite/1","name":"t","version":"9",)";
    const std::string good = R"({"id":"a","category":"c","prompt":"p","max_tokens":8,"grader":{"type":"digits","expected":"84"}})";
    const std::string probes = R"("probes":[)" + good + "]}";
    const std::string needle_words =
        R"("depths":[0.5],"colours":["a"],"animals":["b"],"subjects":["c"],"verbs":["d"],"objects":["e"])";
    const auto probe_with = [](const std::string& extra, const std::string& grader) {
        return R"("probes":[{"id":"a","category":"c","prompt":"p","max_tokens":8,)" + extra + R"("grader":)" + grader + "}]}";
    };
    struct Row {
        const char* name;
        std::string text;
        const char* names;  // text the message must contain
    };
    const std::vector<Row> rows = {
        {"unknown document key", head + R"("probs":[],)" + probes, "probs"},
        {"defaults not an object", head + R"("defaults":[],)" + probes, "defaults"},
        {"defaults as a string", head + R"("defaults":"temperature=0",)" + probes, "defaults"},
        {"unknown defaults key", head + R"("defaults":{"temprature":0.7},)" + probes, "temprature"},
        {"defaults turn the prompt cache on", head + R"("defaults":{"cache_prompt":true},)" + probes, "cache_prompt"},
        {"defaults turn thinking on", head + R"("defaults":{"thinking":true},)" + probes, "thinking"},
        {"defaults thinking not a boolean", head + R"("defaults":{"thinking":"off"},)" + probes, "thinking"},
        {"unknown power key", head + R"("power":{"min_armed":1,"cores":["a"]},)" + probes, "cores"},
        {"unknown needle key", head + R"("needle":{"seed":1,"depth":[0.5],)" + needle_words + "}," + probes, "depth"},
        {"unknown probe key", head + probe_with(R"("max_token":4,)", R"({"type":"digits","expected":"84"})"), "max_token"},
        {"misspelt digits grader key",
         head + probe_with("", R"({"type":"digits","expected":"84","thousand_separators":false})"), "thousand_separators"},
        {"digit_lines grader key on a digits grader",
         head + probe_with("", R"({"type":"digits","expected":"84","report_items":[1]})"), "report_items"},
        {"misspelt json grader key",
         head + probe_with("", R"({"type":"json_schema","expected_values":{"k":1},"exact_key":true})"), "exact_key"},
        {"misspelt math grader key", head + probe_with("", R"({"type":"math","expected":2,"tolerence":0.5})"), "tolerence"},
        {"misspelt logic grader key", head + probe_with("", R"({"type":"logic","regex_all":["a"],"regex_nun":["b"]})"), "regex_nun"},
    };
    for (const Row& row : rows) {
        CAPTURE(row.name);
        auto loaded = acc::load_suite(row.text);
        CHECK(!loaded.ok());
        if (!loaded.ok()) {
            CHECK(loaded.status().code() == sonder::inference::ErrorCode::invalid_argument);
            CAPTURE(loaded.status().message());
            CHECK(loaded.status().message().find(row.names) != std::string::npos);
        }
    }

    // Controls: the same builders with every key spelt right load, and the values are read.
    auto full = acc::load_suite(head + R"("description":"d","defaults":{"temperature":0.5,"seed":7,"cache_prompt":false,"thinking":false},)" +
                                R"("power":{"min_armed":1,"core":["a"]},"needle":{"seed":1,)" + needle_words + "}," +
                                probe_with(R"("tier":"1a","reference_answer":"84",)",
                                           R"({"type":"digits","expected":"84","thousands_separators":false})"));
    REQUIRE_MESSAGE(full.ok(), full.status().to_string());
    const acc::Suite& suite = full.value();
    REQUIRE(suite.probes.size() == 1u);
    CHECK(suite.probes[0].temperature == doctest::Approx(0.5));
    CHECK(suite.probes[0].seed == 7);
    CHECK(suite.probes[0].tier == "1a");
    CHECK(suite.probes[0].reference_answer == "84");
    CHECK(!suite.probes[0].grader.thousands_separators);
    CHECK(suite.power.core == std::vector<std::string>{"a"});
    CHECK(suite.needle.has_value());
    for (const std::string& grader : {std::string(R"({"type":"json_schema","expected_values":{"k":1},"exact_keys":true})"),
                                      std::string(R"({"type":"math","expected":2,"tolerance":0.5})"),
                                      std::string(R"({"type":"logic","regex_all":["a"],"regex_none":["b"]})")}) {
        CAPTURE(grader);
        auto ok = acc::load_suite(head + probe_with("", grader));
        CHECK_MESSAGE(ok.ok(), ok.status().to_string());
    }
    // The embedded suite states its request shape in `defaults` and still loads.
    CHECK(acc::load_embedded_suite().ok());
}

TEST_CASE("suite sha256 changes with any byte") {
    const std::string good = R"({"id":"a","category":"c","prompt":"p","max_tokens":8,"grader":{"type":"digits","expected":"84"}})";
    auto a = acc::load_suite(minimal_suite(good));
    auto b = acc::load_suite(minimal_suite(good) + "\n");
    REQUIRE(a.ok());
    REQUIRE(b.ok());
    CHECK(a.value().sha256 != b.value().sha256);
}

}  // TEST_SUITE
