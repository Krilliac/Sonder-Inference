#include "sonder/inference/acceptance.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <iterator>
#include <system_error>

#include "common/sha256.hpp"
#include "internal.hpp"

namespace sonder::inference::acceptance {

namespace {

using detail::is_digit;
using detail::make_reason;
using detail::trim;

constexpr std::size_t kDegenerateMinBytes = 32;
constexpr std::size_t kDegenerateMaxUnit = 8;
constexpr std::size_t kDegenerateMinTokens = 4;  // the EvaluateSmokeTokens rule
constexpr std::size_t kLogicMaxBytes = 64 * 1024;

std::string short_hash(std::string_view text) {
    return "sha256:" + sonder::inference::detail::sha256_hex(text).substr(0, 12);
}

// What a report may show of a model's answer: digits verbatim, anything else hashed.
std::string safe_got(std::string_view text) {
    if (text.empty()) return {};
    if (detail::all_digits(text)) return std::string(text);
    return short_hash(text);
}

void canonical_dump(const json::Value& value, std::string& out) {
    if (value.is_object()) {
        std::vector<const json::Member*> members;
        for (const json::Member& member : value.as_object()) members.push_back(&member);
        std::sort(members.begin(), members.end(),
                  [](const json::Member* a, const json::Member* b) { return a->first < b->first; });
        out += '{';
        bool first = true;
        for (const json::Member* member : members) {
            if (!first) out += ',';
            first = false;
            json::append_escaped(out, member->first);
            out += ':';
            canonical_dump(member->second, out);
        }
        out += '}';
    } else if (value.is_array()) {
        out += '[';
        bool first = true;
        for (const json::Value& item : value.as_array()) {
            if (!first) out += ',';
            first = false;
            canonical_dump(item, out);
        }
        out += ']';
    } else {
        value.dump_to(out);
    }
}

std::string canonical(const json::Value& value) {
    std::string out;
    canonical_dump(value, out);
    return out;
}

bool json_equal(const json::Value& a, const json::Value& b) {
    if (a.is_number() && b.is_number()) {
        if (a.is_integer() && b.is_integer()) return a.dump() == b.dump();  // exact, including above INT64_MAX
        return a.as_double() == b.as_double();
    }
    if (a.type() != b.type()) return false;
    switch (a.type()) {
        case json::Type::null: return true;
        case json::Type::boolean: return a.as_bool() == b.as_bool();
        case json::Type::string: return a.as_string() == b.as_string();
        case json::Type::array: {
            const json::Array& x = a.as_array();
            const json::Array& y = b.as_array();
            if (x.size() != y.size()) return false;
            for (std::size_t i = 0; i < x.size(); ++i) {
                if (!json_equal(x[i], y[i])) return false;
            }
            return true;
        }
        case json::Type::object: {
            const json::Object& x = a.as_object();
            const json::Object& y = b.as_object();
            if (x.size() != y.size()) return false;
            for (const json::Member& member : x) {
                const json::Value* other = y.find(member.first);
                if (other == nullptr || !json_equal(member.second, *other)) return false;
            }
            return true;
        }
        case json::Type::integer:
        case json::Type::number: break;  // handled above
    }
    return false;
}

bool has_json_type(const json::Value& value, std::string_view type) {
    if (type == "str") return value.is_string();
    if (type == "int") return value.is_integer();
    if (type == "number") return value.is_number();
    if (type == "bool") return value.is_bool();
    if (type == "list") return value.is_array();
    if (type == "object") return value.is_object();
    if (type == "list[str]") {
        if (!value.is_array()) return false;
        const json::Array& items = value.as_array();
        return std::all_of(items.begin(), items.end(), [](const json::Value& v) { return v.is_string(); });
    }
    return false;
}

std::string_view json_type_name(const json::Value& value) {
    switch (value.type()) {
        case json::Type::null: return "null";
        case json::Type::boolean: return "bool";
        case json::Type::integer: return "int";
        case json::Type::number: return "number";
        case json::Type::string: return "str";
        case json::Type::array: return "list";
        case json::Type::object: return "object";
    }
    return "unknown";
}

// What a report may show of a JSON value the model produced.
std::string safe_value(const json::Value& value) {
    if (value.is_string()) return safe_got(value.as_string());
    if (value.is_array() || value.is_object()) return short_hash(canonical(value));
    return value.dump();  // numbers, booleans, null
}

// Removes one optional Markdown code fence around the whole answer. A fence
// that is opened and not closed is left in place, so the JSON parse fails.
std::string_view strip_code_fence(std::string_view text) {
    text = trim(text);
    constexpr std::string_view fence = "```";
    if (text.size() < 2 * fence.size() || text.substr(0, fence.size()) != fence ||
        text.substr(text.size() - fence.size()) != fence) {
        return text;
    }
    const std::size_t line_end = text.find('\n');
    if (line_end == std::string_view::npos) return text;
    const std::string_view info = trim(text.substr(fence.size(), line_end - fence.size()));
    const bool plain_info = std::all_of(info.begin(), info.end(), [](char c) { return detail::is_alpha(c) || is_digit(c); });
    if (!plain_info || line_end + 1 > text.size() - fence.size()) return text;
    return trim(text.substr(line_end + 1, text.size() - fence.size() - line_end - 1));
}

Result<json::Value> parse_strict(std::string_view text) {
    json::ParseLimits limits;
    limits.max_depth = 32;
    limits.max_values = 10'000;
    limits.reject_duplicate_keys = true;
    return json::parse(text, limits);
}

// Number text through <charconv>, which ignores the C and the global locale:
// printf and strtod would write and expect the locale's decimal point.
// Integral values print without a fraction ("2900"); everything else in the
// shortest form that reads back to the same double.
std::string format_number(double value) {
    if (!std::isfinite(value)) return std::isnan(value) ? "nan" : (value < 0.0 ? "-inf" : "inf");
    char buffer[64];
    const bool integral = value == std::floor(value) && std::fabs(value) < 9.0e15;
    const std::to_chars_result written = integral
                                             ? std::to_chars(buffer, std::end(buffer), value, std::chars_format::fixed, 0)
                                             : std::to_chars(buffer, std::end(buffer), value);
    if (written.ec != std::errc{}) return {};  // cannot happen: 64 bytes hold any double in either form
    return {buffer, written.ptr};
}

// A whole-token decimal number: optional sign, then digits with an optional
// fraction and exponent. Rejects empty text, a bare sign, hexadecimal, "inf",
// "nan" and trailing characters.
std::optional<double> parse_number(std::string_view token) {
    if (token.empty()) return std::nullopt;
    std::string_view body = token;
    if (body.front() == '+') body.remove_prefix(1);  // from_chars takes '-' but not '+'
    const std::string_view unsigned_body = !body.empty() && body.front() == '-' && token.front() != '+' ? body.substr(1) : body;
    if (unsigned_body.empty() || !(is_digit(unsigned_body.front()) || unsigned_body.front() == '.')) return std::nullopt;
    double value = 0.0;
    const std::from_chars_result parsed = std::from_chars(body.data(), body.data() + body.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != body.data() + body.size() || !std::isfinite(value)) return std::nullopt;
    return value;
}

struct Grading {
    const Probe& probe;
    ProbeGrade& grade;

    void protocol(std::string_view code, std::string_view item = {}) {
        grade.protocol_ok = false;
        grade.reasons.push_back(make_reason(code, probe.id, item));
    }
    void mismatch(std::string_view item, std::string expected, std::string got) {
        grade.reasons.push_back(make_reason(reason::exact_mismatch, probe.id, item));
        grade.failed.push_back({probe.id, std::string(item), std::move(expected), std::move(got)});
    }
};

std::string item_name(const GraderSpec& spec, std::size_t index) {
    return spec.item_prefix + std::to_string(spec.first_index + static_cast<std::int64_t>(index));
}

void grade_digits(Grading& g, std::string_view content) {
    const GraderSpec& spec = g.probe.grader;
    std::string run = extract_last_digit_run(content, spec.thousands_separators);
    if (run != spec.expected) g.mismatch({}, spec.expected, run);
    g.grade.answer = std::move(run);
}

void grade_digit_lines(Grading& g, std::string_view content) {
    const GraderSpec& spec = g.probe.grader;
    std::vector<std::string> runs;
    for (const std::string_view line : detail::split_lines(content)) {
        std::string run = extract_last_digit_run(line, spec.thousands_separators);
        if (!run.empty()) runs.push_back(std::move(run));  // a line without digits is not an item
    }
    const std::size_t expected_count = spec.expected_lines.size();
    for (std::size_t i = 0; i < std::min(runs.size(), expected_count); ++i) {
        if (runs[i] != spec.expected_lines[i]) g.mismatch(item_name(spec, i), spec.expected_lines[i], runs[i]);
    }
    if (runs.size() != expected_count) g.mismatch("count", std::to_string(expected_count), std::to_string(runs.size()));
    for (const std::int64_t number : spec.report_items) {
        const auto index = static_cast<std::size_t>(number - spec.first_index);
        if (index >= expected_count) continue;  // hand-built spec; the loader rejects this
        g.grade.reported.push_back({g.probe.id, item_name(spec, index), spec.expected_lines[index],
                                    index < runs.size() ? runs[index] : std::string()});
    }
    for (std::size_t i = 0; i < runs.size(); ++i) {
        if (i != 0) g.grade.answer += ',';
        g.grade.answer += runs[i];
    }
}

// Checks one parsed object against required_keys / exact_keys / expected_values.
void check_object(Grading& g, const json::Object& object, bool check_key_set) {
    const GraderSpec& spec = g.probe.grader;
    if (check_key_set) {
        bool key_set_ok = true;
        for (const auto& [key, type] : spec.required_keys) {
            if (!object.contains(key)) key_set_ok = false;
        }
        if (spec.exact_keys) {
            for (const json::Member& member : object) {
                const bool known = std::any_of(spec.required_keys.begin(), spec.required_keys.end(),
                                               [&](const auto& required) { return required.first == member.first; });
                if (!known) key_set_ok = false;
            }
        }
        if (!key_set_ok) {
            std::string expected;
            std::string got;
            for (const auto& [key, type] : spec.required_keys) expected += (expected.empty() ? "" : ",") + key;
            for (const json::Member& member : object) got += (got.empty() ? "" : ",") + member.first;
            g.mismatch("key_set", std::move(expected), short_hash(got));
        }
    }
    std::vector<std::string> wrong_type;
    for (const auto& [key, type] : spec.required_keys) {
        const json::Value* value = object.find(key);
        if (value != nullptr && !has_json_type(*value, type)) {
            g.mismatch(key, type, std::string(json_type_name(*value)));
            wrong_type.push_back(key);
        }
    }
    for (const json::Member& expected : spec.expected_values) {
        if (std::find(wrong_type.begin(), wrong_type.end(), expected.first) != wrong_type.end()) continue;
        const json::Value* value = object.find(expected.first);
        if (value == nullptr) {
            const bool required = std::any_of(spec.required_keys.begin(), spec.required_keys.end(),
                                              [&](const auto& r) { return r.first == expected.first; });
            // A missing required key is already reported (key_set, or `missing:` for tool calls).
            if (!required) g.mismatch(expected.first, expected.second.dump(), {});
            continue;
        }
        if (!json_equal(expected.second, *value)) g.mismatch(expected.first, expected.second.dump(), safe_value(*value));
    }
}

void grade_json(Grading& g, std::string_view content) {
    auto parsed = parse_strict(strip_code_fence(content));
    if (!parsed.ok()) {
        g.protocol(reason::json_invalid, "parse");
        return;
    }
    if (!parsed.value().is_object()) {
        g.protocol(reason::json_invalid, "not_object");
        return;
    }
    check_object(g, parsed.value().as_object(), true);
    g.grade.answer = canonical(parsed.value());
}

void grade_tool_call(Grading& g, const Transcript& transcript) {
    if (transcript.tool_calls.size() != 1) {
        g.protocol(reason::tool_call_invalid, "call_count");
        return;
    }
    const ToolCall& call = transcript.tool_calls.front();
    const auto tool = std::find_if(g.probe.tool_specs.begin(), g.probe.tool_specs.end(),
                                   [&](const ToolSpec& spec) { return spec.name == call.name; });
    if (tool == g.probe.tool_specs.end()) {
        g.protocol(reason::tool_call_invalid, "unknown_tool");
        return;
    }
    auto parsed = parse_strict(trim(call.arguments));
    if (!parsed.ok() || !parsed.value().is_object()) {
        g.protocol(reason::tool_call_invalid, "arguments");
        return;
    }
    const json::Object& arguments = parsed.value().as_object();
    for (const std::string& key : tool->required) {
        if (!arguments.contains(key)) g.protocol(reason::tool_call_invalid, "missing:" + key);
    }
    check_object(g, arguments, false);
    g.grade.answer = canonical(parsed.value());
}

void grade_math(Grading& g, std::string_view content) {
    const GraderSpec& spec = g.probe.grader;
    constexpr std::string_view marker = "FINAL_ANSWER:";
    const std::string expected_text = format_number(spec.expected_number);
    const std::size_t at = content.rfind(marker);
    if (at == std::string_view::npos) {
        g.mismatch("no_answer", expected_text, {});
        return;
    }
    std::string_view rest = content.substr(at + marker.size());
    if (const std::size_t eol = rest.find('\n'); eol != std::string_view::npos) rest = rest.substr(0, eol);
    std::string token;
    for (const char c : trim(rest)) {
        if (c != ',' && c != '*' && c != '`') token += c;  // thousands separators and Markdown emphasis
    }
    token = std::string(trim(token));
    if (!token.empty() && token.back() == '.') token.pop_back();
    const std::optional<double> value = parse_number(token);
    if (!value) {
        g.mismatch("no_answer", expected_text, safe_got(token));
        return;
    }
    if (!(std::fabs(*value - spec.expected_number) <= spec.tolerance)) g.mismatch({}, expected_text, safe_got(token));
    g.grade.answer = std::move(token);
}

// Returns false when a pattern cannot be evaluated here.
bool grade_logic(Grading& g, std::string_view content) {
    const GraderSpec& spec = g.probe.grader;
    if (content.size() > kLogicMaxBytes) return false;
    const std::string_view body = trim(content);
    const std::vector<std::string_view> lines = detail::split_lines(body);
    const auto found = [&](const detail::Pattern& pattern) {
        if (!pattern.per_line) return std::regex_search(body.begin(), body.end(), pattern.regex);
        return std::any_of(lines.begin(), lines.end(), [&](std::string_view line) {
            return std::regex_search(line.begin(), line.end(), pattern.regex);
        });
    };
    std::int64_t non_empty = 0;
    bool blank = false;
    for (const std::string_view line : lines) {
        if (trim(line).empty()) {
            blank = true;
        } else {
            ++non_empty;
        }
    }
    if (spec.non_empty_line_count && non_empty != *spec.non_empty_line_count) {
        g.mismatch("non_empty_line_count", std::to_string(*spec.non_empty_line_count), std::to_string(non_empty));
    }
    if (spec.no_blank_lines && blank) g.mismatch("no_blank_lines", {}, {});
    if (!spec.line_regex.empty()) {
        const auto pattern = detail::compile_pattern(spec.line_regex);
        if (!pattern) return false;
        for (const std::string_view line : lines) {
            if (trim(line).empty()) continue;
            if (!std::regex_search(line.begin(), line.end(), pattern->regex)) {
                g.mismatch("line_regex", {}, {});
                break;
            }
        }
    }
    for (std::size_t i = 0; i < spec.regex_all.size(); ++i) {
        const auto pattern = detail::compile_pattern(spec.regex_all[i]);
        if (!pattern) return false;
        if (!found(*pattern)) g.mismatch("regex_all." + std::to_string(i), {}, {});
    }
    for (std::size_t i = 0; i < spec.regex_none.size(); ++i) {
        const auto pattern = detail::compile_pattern(spec.regex_none[i]);
        if (!pattern) return false;
        if (found(*pattern)) g.mismatch("regex_none." + std::to_string(i), {}, {});
    }
    g.grade.answer = short_hash(body);
    return true;
}

}  // namespace

std::string extract_last_digit_run(std::string_view text, bool thousands_separators) {
    std::size_t end = text.size();
    while (end > 0 && !is_digit(text[end - 1])) --end;
    std::string reversed;
    std::size_t group = 0;  // digits read since the last separator (or the end of the run)
    std::size_t i = end;
    while (i > 0) {
        const char c = text[i - 1];
        if (is_digit(c)) {
            reversed += c;
            ++group;
        } else if (thousands_separators && c == ',' && group == 3 && i >= 2 && is_digit(text[i - 2])) {
            group = 0;
        } else {
            break;
        }
        --i;
    }
    return {reversed.rbegin(), reversed.rend()};
}

std::vector<Reason> check_tier0(const Transcript& transcript, bool allow_empty_content) {
    std::vector<Reason> reasons;
    const std::string_view body = trim(transcript.content);
    if (body.empty() && !allow_empty_content) reasons.push_back(make_reason(reason::empty_output));

    bool degenerate = false;
    if (!transcript.token_ids.empty()) {
        degenerate = transcript.token_ids.size() >= kDegenerateMinTokens &&
                     std::all_of(transcript.token_ids.begin(), transcript.token_ids.end(),
                                 [&](std::int32_t id) { return id == transcript.token_ids.front(); });
    } else if (body.size() >= kDegenerateMinBytes) {
        for (std::size_t unit = 1; unit <= kDegenerateMaxUnit && !degenerate; ++unit) {
            bool periodic = true;
            for (std::size_t i = unit; i < body.size() && periodic; ++i) periodic = body[i] == body[i - unit];
            degenerate = periodic;
        }
    }
    if (degenerate) reasons.push_back(make_reason(reason::degenerate_output));

    const auto finite = [](double v) { return std::isfinite(v); };
    if (transcript.null_logprobs > 0 || !std::all_of(transcript.logprobs.begin(), transcript.logprobs.end(), finite) ||
        !std::all_of(transcript.timings.begin(), transcript.timings.end(), finite)) {
        reasons.push_back(make_reason(reason::non_finite));
    }
    return reasons;
}

ProbeGrade grade_probe(const Probe& probe, const Transcript& transcript) {
    ProbeGrade grade;
    grade.id = probe.id;
    grade.protocol_ok = true;
    Grading g{probe, grade};
    const bool tool = probe.grader.kind == GraderKind::tool_call;

    for (Reason& r : check_tier0(transcript, tool && !transcript.tool_calls.empty())) {
        r.probe = probe.id;
        grade.reasons.push_back(std::move(r));
        grade.protocol_ok = false;
    }
    // Every cap is well above the correct answer, so `length` is a failure.
    if (transcript.finish_reason == "length") {
        g.protocol(reason::truncated);
    } else if (tool) {
        if (transcript.finish_reason != "tool_calls") g.protocol(reason::tool_call_invalid, "finish");
    } else if (transcript.finish_reason != "stop") {
        g.protocol(reason::bad_finish);
    }

    if (grade.protocol_ok) {
        bool supported = true;
        switch (probe.grader.kind) {
            case GraderKind::digits: grade_digits(g, transcript.content); break;
            case GraderKind::digit_lines: grade_digit_lines(g, transcript.content); break;
            case GraderKind::json_schema: grade_json(g, transcript.content); break;
            case GraderKind::tool_call: grade_tool_call(g, transcript); break;
            case GraderKind::math: grade_math(g, transcript.content); break;
            case GraderKind::logic: supported = grade_logic(g, transcript.content); break;
            case GraderKind::python_code: supported = false; break;
        }
        if (!supported) {
            grade.status = TierStatus::unsupported;
            grade.reasons.push_back(make_reason(reason::grader_unsupported, probe.id));
            return grade;
        }
    }
    grade.status = grade.reasons.empty() ? TierStatus::pass : TierStatus::fail;
    return grade;
}

Transcript oracle_transcript(const Probe& probe) {
    Transcript t;
    t.finish_reason = "stop";
    const GraderSpec& spec = probe.grader;
    switch (spec.kind) {
        case GraderKind::digits: t.content = spec.expected; break;
        case GraderKind::digit_lines:
            for (std::size_t i = 0; i < spec.expected_lines.size(); ++i) {
                if (i != 0) t.content += '\n';
                t.content += spec.expected_lines[i];
            }
            break;
        case GraderKind::json_schema: t.content = json::Value(spec.expected_values).dump(); break;
        case GraderKind::tool_call:
            t.finish_reason = "tool_calls";
            if (!probe.tool_specs.empty()) {
                t.tool_calls.push_back({probe.tool_specs.front().name, json::Value(spec.expected_values).dump()});
            }
            break;
        case GraderKind::math: t.content = "FINAL_ANSWER: " + format_number(spec.expected_number); break;
        case GraderKind::logic:
        case GraderKind::python_code: break;  // no answer key
    }
    return t;
}

}  // namespace sonder::inference::acceptance
