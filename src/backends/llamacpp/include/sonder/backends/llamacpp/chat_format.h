// Sonder Inference - template-aware chat formatting for the llama.cpp backend.
//
// The seam over llama.cpp's own chat stack (common/chat.h at the pinned tag): it renders a
// conversation, tools included, through the model's Jinja chat template, returns the prompt as
// trusted template text and untrusted input parts, the per-format tool-call grammar and its
// triggers, and parses the model's output stream into content, reasoning and tool-call deltas.
// Design: wf/si-design-chat-templates-2026-11-29.md section 5.2.
//
// chat_format.cpp is the only SI file that includes upstream chat.h. No llama.cpp type appears
// here (same rule as llamacpp_backend.h). Built without SONDER_LLAMACPP_CHAT_TEMPLATES (no
// SONDER_LLAMACPP_HAS_COMMON_CHAT), every entry point returns kUnsupported.
//
// Nothing in the runtime calls this yet (PR1 of the design adds the seam only).
#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "sonder/backends/llamacpp/llamacpp_backend.h"

namespace sonder::backends::llamacpp {

// Upper bounds enforced by PlanChat before anything reaches the template engine.
inline constexpr std::size_t kMaxChatFmtTools = 128;                          // kMaxToolsPerRequest
inline constexpr std::size_t kMaxChatFmtMessages = 4096;
inline constexpr std::size_t kMaxChatTemplateSourceBytes = std::size_t{256} << 10;  // override source

struct ChatFmtToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;  // the arguments object as JSON text
};

struct ChatFmtMessage {
    std::string role;                         // system | developer | user | assistant | tool
    std::string content;                      // text; media sentinels stay inline
    std::string reasoning_content;            // assistant history
    std::vector<ChatFmtToolCall> tool_calls;  // assistant history
    std::string tool_call_id;                 // role == tool
    std::string tool_name;                    // role == tool
};

struct ChatFmtTool {
    std::string name;
    std::string description;
    std::string parameters_json;  // JSON Schema object text; empty means no parameters
};

enum class ChatFmtToolChoice { kAuto, kNone, kRequired };

// What happens to the template-built grammar. The output parser is kept in every mode.
//   kLazy:       as llama-server (lazy grammar armed by the plan's triggers for tool_choice auto).
//   kForcedOnly: grammar, triggers and prefill dropped when tool_choice is auto.
//   kOff:        grammar, triggers and prefill always dropped.
enum class ChatFmtGrammarMode { kLazy, kForcedOnly, kOff };

struct ChatFmtRequest {
    std::vector<ChatFmtMessage> messages;
    std::vector<ChatFmtTool> tools;
    ChatFmtToolChoice tool_choice = ChatFmtToolChoice::kAuto;
    bool parallel_tool_calls = true;
    // Unset renders with enable_thinking=true, llama-server's default: upstream always passes the
    // variable to the template, so "the template's own default" is not reachable.
    std::optional<bool> enable_thinking;
    // "" = unset. "none" sets enable_thinking=false (as llama-server); anything else is passed to
    // the template as the reasoning_effort variable.
    std::string reasoning_effort;
    bool extract_reasoning = false;  // ChatRequest::separate_reasoning
    std::string json_schema;         // response_format schema routed through the template-aware grammar
    ChatFmtGrammarMode grammar_mode = ChatFmtGrammarMode::kLazy;
    // false renders the conversation as history only (no assistant turn opened). The plan's
    // grammar and parser are still built; tests use it to serialise an assistant message in the
    // model's own format.
    bool add_generation_prompt = true;
};

struct ChatFmtPromptPart {
    std::string text;
    bool is_input = false;  // request data: tokenize with parse_special=false
};

struct ChatFmtPlan {
    std::vector<ChatFmtPromptPart> parts;  // non-empty parts, adjacent equal-flag parts merged
    // Template handler that built the plan: a dedicated handler name ("qwen3-coder", "gpt-oss",
    // ...), "specialized" for a dedicated handler this seam does not name, or "autoparser".
    std::string format;
    std::string parser_format;  // upstream common_chat_format name ("peg-native", "Content-only", ...)
    std::string generation_prompt;
    std::string grammar;
    bool grammar_lazy = false;
    std::vector<std::string> trigger_patterns;    // regexes, as common/sampling.cpp builds them
    std::vector<Token> trigger_tokens;
    std::vector<std::string> preserved_tokens;    // texts that round-trip to exactly one id
    std::vector<Token> preserved_token_ids;       // the same set as ids, sorted ascending
    std::vector<Token> grammar_prefill;           // only for a non-lazy template-built grammar
    std::vector<std::string> additional_stops;
    bool supports_thinking = false;               // derived: the plan has a thinking start or end tag
    std::string thinking_start_tag;
    std::vector<std::string> thinking_end_tags;
};

// One streamed tool-call fragment. The first fragment for an index carries id (may be empty: the
// caller assigns one) and the complete name; later fragments carry argument text only.
struct ChatFmtToolDelta {
    std::uint32_t index = 0;
    std::string id;
    std::string name;
    std::string arguments_delta;
};

struct ChatFmtDelta {
    std::string content;
    std::string reasoning;
    std::vector<ChatFmtToolDelta> tool_calls;

    [[nodiscard]] bool empty() const noexcept { return content.empty() && reasoning.empty() && tool_calls.empty(); }
};

// Incremental parser for one generation. Owns a copy of the plan's parser; it does not reference
// the backend, the model or the template set, so it may outlive all three.
// Thread affinity: one thread at a time (not internally synchronised). Move-only.
class ChatFmtStream {
public:
    ~ChatFmtStream();
    ChatFmtStream(const ChatFmtStream&) = delete;
    ChatFmtStream& operator=(const ChatFmtStream&) = delete;
    ChatFmtStream(ChatFmtStream&&) noexcept;
    ChatFmtStream& operator=(ChatFmtStream&&) noexcept;

    // Appends generated text and re-parses everything fed so far as a partial message. `out`
    // receives what became visible since the previous call. A partial parse that fails or goes
    // backwards yields an empty delta and Ok: nothing already delivered is retracted. Fails with
    // kInvalidArgument after Finish.
    Status Feed(std::string_view text, ChatFmtDelta& out) noexcept;
    // Parses the whole output as a complete message and delivers the rest. A second call fails
    // with kInvalidArgument. When the output does not match the format, returns kDecodeFailed;
    // `out` still carries the delta up to the last successful partial parse, and raw_text() keeps
    // every byte fed, so the caller can deliver the unparsed output as content.
    Status Finish(ChatFmtDelta& out) noexcept;

    [[nodiscard]] bool saw_tool_call() const noexcept;
    [[nodiscard]] bool finished() const noexcept;
    [[nodiscard]] const std::string& raw_text() const noexcept;

private:
    friend class ChatTemplateSet;
    struct State;
    explicit ChatFmtStream(std::unique_ptr<State> state) noexcept;
    std::unique_ptr<State> state_;
};

struct ChatTemplateInfo {
    bool available = false;      // templates initialised and the default template parsed
    bool overridden = false;     // an override source replaced the GGUF template
    // false when neither the GGUF nor an override supplied a template (upstream renders ChatML).
    bool has_explicit_template = false;
    std::string source_sha256;   // lowercase hex SHA-256 of the effective default template source
    std::string handler;         // dedicated handler name, "specialized", "autoparser", or ""
    bool supports_tools = false;
    bool supports_tool_calls = false;
    bool supports_enable_thinking = false;
    std::string error;           // bounded, never template text
};

// Parsed templates for one loaded model. Owned by LlamaCppBackend (shared_ptr<const>); callers use
// LlamaCppBackend::InitChatTemplates / GetChatTemplateInfo / PlanChat instead.
// Immutable after Create: Plan is const and safe to call concurrently. Holds the vocab of the
// model it was created from, so it must be released before that model is freed.
class ChatTemplateSet {
public:
    ~ChatTemplateSet();
    ChatTemplateSet(const ChatTemplateSet&) = delete;
    ChatTemplateSet& operator=(const ChatTemplateSet&) = delete;

    // `model_handle` is the loaded llama_model* (opaque here; vocab-only loads work). An empty
    // `template_override_source` uses the GGUF template (ChatML when the GGUF has none). On
    // failure `out` is null and `info.error` says why; `info` is filled on success too.
    [[nodiscard]] static Status Create(const void* model_handle, std::string_view template_override_source,
                                       std::shared_ptr<const ChatTemplateSet>& out,
                                       ChatTemplateInfo& info) noexcept;

    [[nodiscard]] const ChatTemplateInfo& info() const noexcept;

    // Renders `request` and builds its grammar and parser. `stream` receives a fresh parser for
    // this request's output. kInvalidArgument for a malformed request or a template error.
    [[nodiscard]] Status Plan(const ChatFmtRequest& request, ChatFmtPlan& plan,
                              std::unique_ptr<ChatFmtStream>& stream) const noexcept;

private:
    struct Impl;
    explicit ChatTemplateSet(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;
};

// True when this build compiled the llama.cpp chat subset (SONDER_LLAMACPP_CHAT_TEMPLATES=ON).
[[nodiscard]] bool HasChatTemplateBuildSupport() noexcept;

}  // namespace sonder::backends::llamacpp
