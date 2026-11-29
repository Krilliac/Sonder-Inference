// Hermes-style tool format (core): the `<tool_call>{json}</tool_call>` system prompt, the forced-choice
// GBNF, the incremental stream parser and the one-shot extractor. Pure functions, no server dependency.
// Moved from src/server/src/tool_call_parser.hpp, which forwards here; the declarations keep their
// sonder::inference::server::detail names so existing callers and tests are unchanged.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "chat/json_schema_gbnf.hpp"
#include "sonder/inference/backend.hpp"
#include "sonder/inference/error.hpp"
#include "sonder/inference/json.hpp"

namespace sonder::inference::server::detail {

inline constexpr std::size_t kMaxToolCallsPerMessage = 64u;
inline constexpr std::size_t kMaxToolCallPayloadBytes = 256u * 1024u;

// True for 1..128 bytes of [A-Za-z0-9_.-].
[[nodiscard]] bool is_valid_tool_name(std::string_view name) noexcept;

// Formats tool definitions cleanly as a system instruction block for backends
// without native tool-template passthrough.
[[nodiscard]] std::string format_tools_system_prompt(
    const std::vector<ToolDefinition>& tools, const std::optional<ToolChoice>& choice,
    std::optional<bool> parallel_tool_calls = std::nullopt);

// Validates that any active tool marked `strict == true` has a parameters schema
// that compiles cleanly via `engine` (fail-closed before generation).
[[nodiscard]] Status validate_strict_tool_schemas(
    const std::vector<ToolDefinition>& tools, const std::optional<ToolChoice>& choice,
    const StructuredGrammarEngine& engine = default_structured_grammar_engine());

// Builds a GBNF grammar constraining output to `<tool_call>{"name":...,"arguments":...}</tool_call>`
// when tool_choice is `required` or a specific named `function`.
// Fails closed with invalid_argument if a `strict == true` tool schema cannot be compiled.
[[nodiscard]] Result<std::string> build_tool_call_gbnf(const std::vector<ToolDefinition>& tools,
                                                       const ToolChoice& choice);

// Compiled + cached counterpart for `build_tool_call_gbnf`, keyed by normalized
// tool definitions/parameters, choice mode/function, tokenizer identity, and engine.
[[nodiscard]] Result<std::shared_ptr<const CompiledGrammar>> build_tool_call_grammar(
    const std::vector<ToolDefinition>& tools, const ToolChoice& choice,
    CompiledGrammarCache* cache = nullptr, std::string_view tokenizer_identity = "default",
    const StructuredGrammarEngine& engine = default_structured_grammar_engine());

// Incremental streaming parser recognizing `<tool_call>...</tool_call>`
// (Qwen/Bonsai/Hermes) and fenced ```tool_call ... ``` blocks across arbitrary
// chunk boundaries, suppressing raw tool-call markup from visible text.
struct ParsedToolEvent {
    std::uint32_t index = 0;
    std::string id;
    std::string name;
    std::string arguments_json;
};

struct ToolCallStreamOutput {
    std::string visible_text;
    std::vector<ParsedToolEvent> tool_calls;
};

class ToolCallStreamParser {
public:
    explicit ToolCallStreamParser(std::string id_prefix = "call_", bool allow_parallel = true);

    [[nodiscard]] ToolCallStreamOutput feed(std::string_view chunk);
    [[nodiscard]] ToolCallStreamOutput flush();
    [[nodiscard]] bool has_tool_calls() const noexcept { return next_index_ > 0; }
    [[nodiscard]] const std::vector<ToolCall>& completed_calls() const noexcept { return completed_; }

private:
    enum class State { text, in_xml, in_fence };

    void reset_scan_state() noexcept {
        scan_pos_ = 0;
        in_str_ = false;
        esc_ = false;
    }
    void try_emit_payload(std::string_view payload, std::string_view raw_close, ToolCallStreamOutput& out);
    std::string next_call_id();

    std::string id_prefix_;
    bool allow_parallel_ = true;
    State state_ = State::text;
    std::string buf_;
    std::string raw_open_;
    std::size_t scan_pos_ = 0;
    bool in_str_ = false;
    bool esc_ = false;
    std::uint32_t next_index_ = 0;
    std::vector<ToolCall> completed_;
};

struct ExtractedToolOutput {
    std::string visible_text;
    std::vector<ToolCall> tool_calls;
};

[[nodiscard]] ExtractedToolOutput extract_tool_calls(std::string_view full_text, std::string id_prefix = "call_",
                                                     bool allow_parallel = true);

}  // namespace sonder::inference::server::detail
