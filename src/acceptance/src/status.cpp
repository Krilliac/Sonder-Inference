#include "sonder/inference/acceptance.hpp"

#include <algorithm>

#include "internal.hpp"

namespace sonder::inference::acceptance {

// No default branch on purpose: a new enumerator is a compiler warning here
// (an error under -Werror) until it is named, and the status-algebra test then
// requires it to be classified.
std::string_view to_string(TierStatus status) noexcept {
    switch (status) {
        case TierStatus::pass: return "pass";
        case TierStatus::fail: return "fail";
        case TierStatus::skipped: return "skipped";
        case TierStatus::timed_out: return "timed_out";
        case TierStatus::no_reference: return "no_reference";
        case TierStatus::not_exercised: return "not_exercised";
        case TierStatus::invalid: return "invalid";
        case TierStatus::unchecked: return "unchecked";
        case TierStatus::unsupported: return "unsupported";
    }
    return {};
}

bool is_pass(TierStatus status) noexcept { return status == TierStatus::pass; }
bool is_fail(TierStatus status) noexcept { return status == TierStatus::fail; }

std::string_view to_string(Verdict verdict) noexcept {
    switch (verdict) {
        case Verdict::accepted: return "accepted";
        case Verdict::rejected: return "rejected";
        case Verdict::unqualified: return "unqualified";
        case Verdict::unchecked: return "unchecked";
    }
    return {};
}

std::string_view to_string(Mode mode) noexcept {
    switch (mode) {
        case Mode::off: return "off";
        case Mode::record: return "record";
        case Mode::enforce: return "enforce";
    }
    return {};
}

std::optional<Mode> parse_mode(std::string_view text) noexcept {
    if (text == "off") return Mode::off;
    if (text == "record") return Mode::record;
    if (text == "enforce") return Mode::enforce;
    return std::nullopt;
}

std::string_view to_string(GraderKind kind) noexcept {
    switch (kind) {
        case GraderKind::digits: return "digits";
        case GraderKind::digit_lines: return "digit_lines";
        case GraderKind::json_schema: return "json_schema";
        case GraderKind::tool_call: return "tool_call";
        case GraderKind::math: return "math";
        case GraderKind::logic: return "logic";
        case GraderKind::python_code: return "python_code";
    }
    return {};
}

std::string_view to_string(ReferenceKind kind) noexcept {
    switch (kind) {
        case ReferenceKind::r_kv: return "R-kv";
        case ReferenceKind::r_w: return "R-w";
    }
    return {};
}

std::string_view to_string(DeterminismClass cls) noexcept {
    switch (cls) {
        case DeterminismClass::strict: return "strict";
        case DeterminismClass::tolerant: return "tolerant";
    }
    return {};
}

std::string Reason::str() const {
    std::string out = code;
    if (!probe.empty() || !item.empty()) {
        out += ':';
        out += probe;
    }
    if (!item.empty()) {
        out += ':';
        out += item;
    }
    return out;
}

bool has_reason(const std::vector<Reason>& reasons, std::string_view code) noexcept {
    return std::any_of(reasons.begin(), reasons.end(), [&](const Reason& r) { return r.code == code; });
}

Verdict decide(const VerdictInputs& inputs) noexcept {
    if (inputs.mode == Mode::off) return Verdict::unchecked;
    // A broken anchor says the model, template or executable is broken apart
    // from the candidate axes: nothing measured against it can be trusted.
    if (inputs.anchor_failed) return Verdict::unqualified;

    const bool tier2_required = inputs.tier2_enforced || inputs.low_power;
    bool failed = false;
    bool incomplete = false;
    const auto require = [&](TierStatus status) {
        if (is_fail(status)) {
            failed = true;
        } else if (!is_pass(status)) {
            incomplete = true;
        }
    };
    require(inputs.tier0);
    require(inputs.tier1a);
    require(inputs.anti_cache);
    require(inputs.determinism);
    require(inputs.tier1b);
    if (tier2_required) require(inputs.tier2);
    if (inputs.speculative) require(inputs.tier3);

    if (failed) return Verdict::rejected;
    if (incomplete) return Verdict::unqualified;
    return Verdict::accepted;
}

namespace detail {

std::string_view trim(std::string_view text) noexcept {
    std::size_t begin = 0;
    std::size_t end = text.size();
    while (begin < end && is_space(text[begin])) ++begin;
    while (end > begin && is_space(text[end - 1])) --end;
    return text.substr(begin, end - begin);
}

bool all_digits(std::string_view text) noexcept {
    return !text.empty() && std::all_of(text.begin(), text.end(), [](char c) { return is_digit(c); });
}

std::vector<std::string_view> split_lines(std::string_view text) {
    std::vector<std::string_view> lines;
    std::size_t start = 0;
    while (start <= text.size()) {
        std::size_t end = text.find('\n', start);
        if (end == std::string_view::npos) end = text.size();
        std::string_view line = text.substr(start, end - start);
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        lines.push_back(line);
        start = end + 1;
    }
    return lines;
}

Reason make_reason(std::string_view code, std::string_view probe, std::string_view item) {
    return Reason{std::string(code), std::string(probe), std::string(item)};
}

std::optional<Pattern> compile_pattern(const std::string& pattern) {
    std::string_view body = pattern;
    bool icase = false;
    bool per_line = false;
    if (body.size() >= 4 && body[0] == '(' && body[1] == '?' && is_alpha(body[2])) {
        const std::size_t close = body.find(')');
        if (close == std::string_view::npos) return std::nullopt;
        for (const char flag : body.substr(2, close - 2)) {
            if (flag == 'i') {
                icase = true;
            } else if (flag == 'm') {
                per_line = true;
            } else {
                return std::nullopt;  // (?s), (?x) and the rest have no portable translation here
            }
        }
        body.remove_prefix(close + 1);
    }
    auto flags = std::regex::ECMAScript;
    if (icase) flags |= std::regex::icase;
    try {
        Pattern out;
        out.regex = std::regex(body.begin(), body.end(), flags);
        out.per_line = per_line;
        return out;
    } catch (const std::regex_error&) {
        return std::nullopt;
    }
}

bool known_json_type(std::string_view name) noexcept {
    return name == "str" || name == "int" || name == "number" || name == "bool" || name == "list[str]" ||
           name == "list" || name == "object";
}

}  // namespace detail

}  // namespace sonder::inference::acceptance
