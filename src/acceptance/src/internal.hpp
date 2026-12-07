// Internal helpers shared by the acceptance sources. Not installed.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <regex>
#include <string>
#include <string_view>
#include <vector>

#include "sonder/inference/acceptance.hpp"

namespace sonder::inference::acceptance::detail {

// Locale-independent classification: std::isdigit and friends depend on the
// global locale and have undefined behaviour for negative char values.
[[nodiscard]] constexpr bool is_digit(char c) noexcept { return c >= '0' && c <= '9'; }
[[nodiscard]] constexpr bool is_space(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v';
}
[[nodiscard]] constexpr bool is_alpha(char c) noexcept { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }

[[nodiscard]] std::string_view trim(std::string_view text) noexcept;
[[nodiscard]] bool all_digits(std::string_view text) noexcept;  // non-empty and digits only
// Splits on '\n' and drops one trailing '\r' per line.
[[nodiscard]] std::vector<std::string_view> split_lines(std::string_view text);

[[nodiscard]] Reason make_reason(std::string_view code, std::string_view probe = {}, std::string_view item = {});

// A regular expression of the quality_probes `logic` grader. A leading inline
// flag group "(?i)", "(?m)" or "(?im)" is translated: `i` to case-insensitive
// matching, `m` to per-line evaluation (the pattern is searched in each line
// separately, which gives ^ and $ line meaning on every standard library).
struct Pattern {
    std::regex regex;
    bool per_line = false;
};
// Returns nullopt when the pattern uses an unsupported flag or does not compile.
[[nodiscard]] std::optional<Pattern> compile_pattern(const std::string& pattern);

// The JSON type names accepted in a json_schema grader's `required_keys`.
[[nodiscard]] bool known_json_type(std::string_view name) noexcept;

// Deterministic 64-bit generator (SplitMix64). Used instead of <random>
// distributions, whose output differs between standard libraries.
class SplitMix64 {
public:
    explicit constexpr SplitMix64(std::uint64_t seed) noexcept : state_(seed) {}
    constexpr std::uint64_t next() noexcept {
        std::uint64_t z = (state_ += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    // Uniform enough for picking filler words; `bound` must be non-zero.
    constexpr std::size_t below(std::size_t bound) noexcept { return static_cast<std::size_t>(next() % bound); }

private:
    std::uint64_t state_;
};

extern const unsigned char kEmbeddedSuite[];
extern const std::size_t kEmbeddedSuiteSize;

}  // namespace sonder::inference::acceptance::detail
