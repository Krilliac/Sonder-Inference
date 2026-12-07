#include "sonder/inference/acceptance.hpp"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <set>

#include "common/sha256.hpp"
#include "internal.hpp"

namespace sonder::inference::acceptance {

namespace {

using sonder::inference::ErrorCode;
using LoadStatus = sonder::inference::Status;

LoadStatus bad(const std::string& message) { return {ErrorCode::invalid_argument, "acceptance suite: " + message}; }

// A key outside `allowed` is an error: a misspelt setting must not be dropped
// silently and leave the suite grading something other than what it says.
LoadStatus only_keys(const json::Value& object, const std::string& where, std::initializer_list<std::string_view> allowed) {
    for (const json::Member& member : object.as_object()) {
        if (std::find(allowed.begin(), allowed.end(), std::string_view(member.first)) == allowed.end()) {
            return bad(where + "unknown key `" + member.first + "`");
        }
    }
    return {};
}

// Reads an optional string member; a member of another type is an error.
LoadStatus opt_string(const json::Value& object, std::string_view key, std::string& out) {
    const json::Value* value = object.find(key);
    if (value == nullptr) return {};
    if (!value->is_string()) return bad("`" + std::string(key) + "` must be a string");
    out = value->as_string();
    return {};
}

LoadStatus opt_bool(const json::Value& object, std::string_view key, bool& out) {
    const json::Value* value = object.find(key);
    if (value == nullptr) return {};
    if (!value->is_bool()) return bad("`" + std::string(key) + "` must be a boolean");
    out = value->as_bool();
    return {};
}

LoadStatus opt_int(const json::Value& object, std::string_view key, std::int64_t& out) {
    const json::Value* value = object.find(key);
    if (value == nullptr) return {};
    const auto exact = value->try_as_int();
    if (!exact) return bad("`" + std::string(key) + "` must be an integer");
    out = *exact;
    return {};
}

LoadStatus opt_number(const json::Value& object, std::string_view key, double& out) {
    const json::Value* value = object.find(key);
    if (value == nullptr) return {};
    if (!value->is_number() || !std::isfinite(value->as_double())) {
        return bad("`" + std::string(key) + "` must be a finite number");
    }
    out = value->as_double();
    return {};
}

LoadStatus string_array(const json::Value& object, std::string_view key, bool required, std::vector<std::string>& out) {
    const json::Value* value = object.find(key);
    if (value == nullptr) {
        if (required) return bad("`" + std::string(key) + "` is required");
        return {};
    }
    if (!value->is_array()) return bad("`" + std::string(key) + "` must be an array of strings");
    for (const json::Value& item : value->as_array()) {
        if (!item.is_string() || item.as_string().empty()) {
            return bad("`" + std::string(key) + "` must hold non-empty strings");
        }
        out.push_back(item.as_string());
    }
    if (required && out.empty()) return bad("`" + std::string(key) + "` must not be empty");
    return {};
}

LoadStatus parse_tools(const json::Value& tools, std::vector<ToolSpec>& out) {
    if (!tools.is_array() || tools.as_array().empty()) return bad("`tools` must be a non-empty array");
    std::set<std::string> names;
    for (const json::Value& tool : tools.as_array()) {
        const json::Value* type = tool.find("type");
        const json::Value* function = tool.find("function");
        if (type == nullptr || type->as_string() != "function" || function == nullptr || !function->is_object()) {
            return bad("each tool must be {\"type\":\"function\",\"function\":{...}}");
        }
        ToolSpec spec;
        const json::Value* name = function->find("name");
        if (name == nullptr || !name->is_string() || name->as_string().empty()) return bad("a tool has no name");
        spec.name = name->as_string();
        if (!names.insert(spec.name).second) return bad("duplicate tool name `" + spec.name + "`");
        if (const json::Value* parameters = function->find("parameters")) {
            if (!parameters->is_object()) return bad("tool `" + spec.name + "`: `parameters` must be an object");
            if (auto st = string_array(*parameters, "required", false, spec.required); !st.ok()) return st;
        }
        out.push_back(std::move(spec));
    }
    return {};
}

// `strict` (the acceptance-suite shape) rejects grader keys the type does not read.
LoadStatus parse_grader(const json::Value& grader, bool strict, Probe& probe) {
    if (!grader.is_object()) return bad("probe `" + probe.id + "`: `grader` must be an object");
    std::string type;
    if (auto st = opt_string(grader, "type", type); !st.ok()) return st;
    GraderSpec& spec = probe.grader;
    const std::string where = "probe `" + probe.id + "` (" + type + "): ";
    const auto allow = [&](std::initializer_list<std::string_view> allowed) {
        return strict ? only_keys(grader, where, allowed) : LoadStatus{};
    };

    if (type == "digits") {
        spec.kind = GraderKind::digits;
        if (auto st = allow({"type", "expected", "thousands_separators"}); !st.ok()) return st;
        if (auto st = opt_string(grader, "expected", spec.expected); !st.ok()) return st;
        if (!detail::all_digits(spec.expected)) return bad(where + "`expected` must be a non-empty string of digits");
        return opt_bool(grader, "thousands_separators", spec.thousands_separators);
    }
    if (type == "digit_lines") {
        spec.kind = GraderKind::digit_lines;
        if (auto st = allow({"type", "expected", "item_prefix", "first_index", "thousands_separators", "report_items"}); !st.ok()) {
            return st;
        }
        if (auto st = string_array(grader, "expected", true, spec.expected_lines); !st.ok()) return st;
        for (const std::string& line : spec.expected_lines) {
            if (!detail::all_digits(line)) return bad(where + "every `expected` item must be a string of digits");
        }
        if (auto st = opt_string(grader, "item_prefix", spec.item_prefix); !st.ok()) return st;
        if (auto st = opt_int(grader, "first_index", spec.first_index); !st.ok()) return st;
        if (auto st = opt_bool(grader, "thousands_separators", spec.thousands_separators); !st.ok()) return st;
        if (const json::Value* items = grader.find("report_items")) {
            if (!items->is_array()) return bad(where + "`report_items` must be an array of integers");
            const auto count = static_cast<std::int64_t>(spec.expected_lines.size());
            for (const json::Value& item : items->as_array()) {
                const auto number = item.try_as_int();
                if (!number || *number < spec.first_index || *number - spec.first_index >= count) {
                    return bad(where + "`report_items` must name items of `expected`");
                }
                spec.report_items.push_back(*number);
            }
        }
        return {};
    }
    if (type == "json_schema" || type == "tool_call") {
        spec.kind = type == "json_schema" ? GraderKind::json_schema : GraderKind::tool_call;
        if (auto st = allow({"type", "exact_keys", "required_keys", "expected_values"}); !st.ok()) return st;
        if (auto st = opt_bool(grader, "exact_keys", spec.exact_keys); !st.ok()) return st;
        if (const json::Value* keys = grader.find("required_keys")) {
            if (!keys->is_object()) return bad(where + "`required_keys` must be an object of key -> type");
            for (const auto& [key, type_name] : keys->as_object()) {
                if (!type_name.is_string() || !detail::known_json_type(type_name.as_string())) {
                    return bad(where + "unknown type for key `" + key + "`");
                }
                spec.required_keys.emplace_back(key, type_name.as_string());
            }
        }
        if (const json::Value* values = grader.find("expected_values")) {
            if (!values->is_object()) return bad(where + "`expected_values` must be an object");
            spec.expected_values = values->as_object();
        }
        if (spec.required_keys.empty() && spec.expected_values.empty()) {
            return bad(where + "needs `required_keys` or `expected_values`");
        }
        if (spec.kind == GraderKind::tool_call) {
            if (probe.tools.is_null()) return bad(where + "a tool_call probe needs `tools`");
            if (auto st = parse_tools(probe.tools, probe.tool_specs); !st.ok()) return st;
        }
        return {};
    }
    if (type == "math") {
        spec.kind = GraderKind::math;
        if (auto st = allow({"type", "expected", "tolerance"}); !st.ok()) return st;
        const json::Value* expected = grader.find("expected");
        if (expected == nullptr || !expected->is_number() || !std::isfinite(expected->as_double())) {
            return bad(where + "`expected` must be a finite number");
        }
        spec.expected_number = expected->as_double();
        if (auto st = opt_number(grader, "tolerance", spec.tolerance); !st.ok()) return st;
        if (spec.tolerance < 0.0) return bad(where + "`tolerance` must not be negative");
        return {};
    }
    if (type == "logic") {
        spec.kind = GraderKind::logic;
        if (auto st = allow({"type", "regex_all", "regex_none", "line_regex", "no_blank_lines", "non_empty_line_count"}); !st.ok()) {
            return st;
        }
        if (auto st = string_array(grader, "regex_all", false, spec.regex_all); !st.ok()) return st;
        if (auto st = string_array(grader, "regex_none", false, spec.regex_none); !st.ok()) return st;
        if (auto st = opt_string(grader, "line_regex", spec.line_regex); !st.ok()) return st;
        if (auto st = opt_bool(grader, "no_blank_lines", spec.no_blank_lines); !st.ok()) return st;
        if (grader.find("non_empty_line_count") != nullptr) {
            std::int64_t count = 0;
            if (auto st = opt_int(grader, "non_empty_line_count", count); !st.ok()) return st;
            if (count < 0) return bad(where + "`non_empty_line_count` must not be negative");
            spec.non_empty_line_count = count;
        }
        if (spec.regex_all.empty() && spec.regex_none.empty() && spec.line_regex.empty() &&
            !spec.non_empty_line_count && !spec.no_blank_lines) {
            return bad(where + "has no rule");
        }
        std::vector<std::string> patterns = spec.regex_all;
        patterns.insert(patterns.end(), spec.regex_none.begin(), spec.regex_none.end());
        if (!spec.line_regex.empty()) patterns.push_back(spec.line_regex);
        for (const std::string& pattern : patterns) {
            if (!detail::compile_pattern(pattern)) return bad(where + "unsupported regular expression");
        }
        return {};
    }
    if (type == "python_code") {
        // Loadable so the existing corpus reads; grading needs code execution,
        // which a pure library does not do. grade_probe reports `unsupported`.
        spec.kind = GraderKind::python_code;
        return {};
    }
    return bad("probe `" + probe.id + "`: unknown grader type `" + type + "`");
}

struct ProbeDefaults {
    double temperature = 0.0;
    std::int64_t seed = 42;
    bool strict = false;  // the acceptance-suite shape: unknown probe and grader keys are errors
};

LoadStatus parse_probe(const json::Value& item, const ProbeDefaults& defaults, Probe& probe) {
    if (!item.is_object()) return bad("every probe must be an object");
    if (auto st = opt_string(item, "id", probe.id); !st.ok()) return st;
    if (probe.id.empty()) return bad("a probe has no `id`");
    const std::string where = "probe `" + probe.id + "`: ";
    if (defaults.strict) {
        if (auto st = only_keys(item, where,
                                {"id", "category", "tier", "prompt", "max_tokens", "temperature", "seed", "response_format",
                                 "tools", "tool_choice", "grader", "reference_answer"});
            !st.ok()) {
            return st;
        }
    }
    if (auto st = opt_string(item, "category", probe.category); !st.ok()) return st;
    if (auto st = opt_string(item, "tier", probe.tier); !st.ok()) return st;
    if (auto st = opt_string(item, "prompt", probe.prompt); !st.ok()) return st;
    if (probe.prompt.empty()) return bad(where + "`prompt` is required");
    if (auto st = opt_int(item, "max_tokens", probe.max_tokens); !st.ok()) return st;
    if (probe.max_tokens <= 0) return bad(where + "`max_tokens` must be positive");
    probe.temperature = defaults.temperature;
    probe.seed = defaults.seed;
    if (auto st = opt_number(item, "temperature", probe.temperature); !st.ok()) return st;
    if (auto st = opt_int(item, "seed", probe.seed); !st.ok()) return st;
    if (const json::Value* format = item.find("response_format")) {
        if (!format->is_object()) return bad(where + "`response_format` must be an object");
        probe.response_format = *format;
    }
    if (const json::Value* tools = item.find("tools")) probe.tools = *tools;
    if (auto st = opt_string(item, "tool_choice", probe.tool_choice); !st.ok()) return st;
    if (auto st = opt_string(item, "reference_answer", probe.reference_answer); !st.ok()) return st;
    const json::Value* grader = item.find("grader");
    if (grader == nullptr) return bad(where + "`grader` is required");
    return parse_grader(*grader, defaults.strict, probe);
}

LoadStatus parse_needle(const json::Value& value, NeedleSpec& spec) {
    if (!value.is_object()) return bad("`needle` must be an object");
    if (auto st = only_keys(value, "needle: ",
                            {"seed", "reserve_tokens", "max_output_tokens", "fill_min", "fill_max", "depths", "colours",
                             "animals", "subjects", "verbs", "objects"});
        !st.ok()) {
        return st;
    }
    const json::Value* seed = value.find("seed");
    if (seed == nullptr || !seed->is_integer() || seed->as_int(-1) < 0) return bad("needle: `seed` must be a non-negative integer");
    spec.seed = seed->as_uint();
    if (auto st = opt_int(value, "reserve_tokens", spec.reserve_tokens); !st.ok()) return st;
    if (auto st = opt_int(value, "max_output_tokens", spec.max_output_tokens); !st.ok()) return st;
    if (auto st = opt_number(value, "fill_min", spec.fill_min); !st.ok()) return st;
    if (auto st = opt_number(value, "fill_max", spec.fill_max); !st.ok()) return st;
    if (spec.reserve_tokens < 0 || spec.max_output_tokens <= 0 || spec.fill_min <= 0.0 || spec.fill_min > spec.fill_max ||
        spec.fill_max > 1.0) {
        return bad("needle: token and fill limits are out of range");
    }
    const json::Value* depths = value.find("depths");
    if (depths == nullptr || !depths->is_array() || depths->as_array().empty()) return bad("needle: `depths` is required");
    double previous = 0.0;
    for (const json::Value& depth : depths->as_array()) {
        if (!depth.is_number()) return bad("needle: `depths` must hold numbers");
        const double d = depth.as_double();
        if (!(d > previous) || !(d < 1.0)) return bad("needle: `depths` must be ascending and inside (0, 1)");
        spec.depths.push_back(d);
        previous = d;
    }
    if (auto st = string_array(value, "colours", true, spec.colours); !st.ok()) return st;
    if (auto st = string_array(value, "animals", true, spec.animals); !st.ok()) return st;
    if (auto st = string_array(value, "subjects", true, spec.subjects); !st.ok()) return st;
    if (auto st = string_array(value, "verbs", true, spec.verbs); !st.ok()) return st;
    return string_array(value, "objects", true, spec.objects);
}

}  // namespace

const Probe* Suite::find(std::string_view id) const noexcept {
    for (const Probe& probe : probes) {
        if (probe.id == id) return &probe;
    }
    return nullptr;
}

std::string Suite::ref() const { return name + "/" + version + "@" + sha256.substr(0, 12); }

Result<Suite> load_suite(std::string_view json_text) {
    json::ParseLimits limits;
    limits.max_depth = 64;
    limits.max_values = 1'000'000;
    limits.reject_duplicate_keys = true;
    auto parsed = json::parse(json_text, limits);
    if (!parsed.ok()) return bad("not valid JSON (" + parsed.status().message() + ")");
    const json::Value& root = parsed.value();
    if (!root.is_object()) return bad("the document must be a JSON object");

    Suite suite;
    suite.sha256 = sonder::inference::detail::sha256_hex(json_text);
    if (auto st = opt_string(root, "schema", suite.schema); !st.ok()) return st;
    if (auto st = opt_string(root, "name", suite.name); !st.ok()) return st;

    const bool native = suite.schema == kSuiteSchema;
    const json::Value* items = nullptr;
    if (native) {
        if (auto st = only_keys(root, "", {"schema", "name", "version", "description", "defaults", "power", "needle", "probes"});
            !st.ok()) {
            return st;
        }
        items = root.find("probes");
        if (auto st = opt_string(root, "version", suite.version); !st.ok()) return st;
        if (suite.name.empty() || suite.version.empty()) return bad("`name` and `version` are required");
    } else if ((items = root.find("quality_probes")) != nullptr) {
        // The corpus shape: identified by the corpus's own name and version when it has them.
        if (suite.name.empty()) suite.name = "quality_probes";
        if (const json::Value* version = root.find("version")) {
            suite.version = version->is_string() ? version->as_string() : version->dump();
        }
        if (suite.version.empty()) suite.version = "0";
    } else {
        return bad("expected schema `" + std::string(kSuiteSchema) + "` or a `quality_probes` array");
    }
    if (items == nullptr || !items->is_array() || items->as_array().empty()) return bad("the probe array is missing or empty");

    // The quality_probes corpus has a `defaults` block of its own (benchmark
    // request settings); only the acceptance-suite shape reads one.
    ProbeDefaults defaults;
    defaults.strict = native;
    if (const json::Value* block = native ? root.find("defaults") : nullptr) {
        if (!block->is_object()) return bad("`defaults` must be an object");
        if (auto st = only_keys(*block, "defaults: ", {"temperature", "seed", "cache_prompt", "thinking"}); !st.ok()) return st;
        if (auto st = opt_number(*block, "temperature", defaults.temperature); !st.ok()) return st;
        if (auto st = opt_int(*block, "seed", defaults.seed); !st.ok()) return st;
        // The probes are defined for one request shape: no prompt cache, thinking
        // off. The keys may state that; any other value is not something this
        // library can honour, so it is refused instead of ignored.
        for (const std::string_view key : {std::string_view("cache_prompt"), std::string_view("thinking")}) {
            bool enabled = false;
            if (auto st = opt_bool(*block, key, enabled); !st.ok()) return st;
            if (enabled) return bad("defaults: `" + std::string(key) + "` must be false");
        }
    }

    std::set<std::string> ids;
    std::int64_t gradable = 0;
    for (const json::Value& item : items->as_array()) {
        Probe probe;
        if (auto st = parse_probe(item, defaults, probe); !st.ok()) return st;
        if (!ids.insert(probe.id).second) return bad("duplicate probe id `" + probe.id + "`");
        if (probe.grader.kind != GraderKind::python_code) ++gradable;
        suite.probes.push_back(std::move(probe));
    }

    // Default power rule: a majority of the gradable probes must be armed.
    suite.power.min_armed = gradable / 2 + 1;
    if (const json::Value* power = native ? root.find("power") : nullptr) {
        if (!power->is_object()) return bad("`power` must be an object");
        if (auto st = only_keys(*power, "power: ", {"min_armed", "core"}); !st.ok()) return st;
        if (auto st = opt_int(*power, "min_armed", suite.power.min_armed); !st.ok()) return st;
        if (suite.power.min_armed < 1) return bad("power: `min_armed` must be at least 1");
        if (auto st = string_array(*power, "core", false, suite.power.core); !st.ok()) return st;
        for (const std::string& id : suite.power.core) {
            if (ids.count(id) == 0) return bad("power: `core` names unknown probe `" + id + "`");
        }
    }

    if (const json::Value* needle = native ? root.find("needle") : nullptr) {
        NeedleSpec spec;
        if (auto st = parse_needle(*needle, spec); !st.ok()) return st;
        suite.needle = std::move(spec);
    }
    return suite;
}

std::string_view embedded_suite_text() noexcept {
    // unsigned char -> char: the one aliasing cast the standard allows.
    return {reinterpret_cast<const char*>(detail::kEmbeddedSuite), detail::kEmbeddedSuiteSize};
}

Result<Suite> load_embedded_suite() { return load_suite(embedded_suite_text()); }

}  // namespace sonder::inference::acceptance
