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

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "sonder/backends/llamacpp/llamacpp_backend.h"

namespace sonder::backends::llamacpp {

// Upper bounds enforced by PlanChat (ValidateChatFmtRequest) before anything reaches the template
// engine, the JSON-schema converter or upstream's JSON library, several of which recurse once per
// nesting level.
inline constexpr std::size_t kMaxChatFmtTools = 128;                          // kMaxToolsPerRequest
inline constexpr std::size_t kMaxChatFmtMessages = 4096;
inline constexpr std::size_t kMaxChatTemplateSourceBytes = std::size_t{256} << 10;  // override source
// Deepest `[` / `{` nesting allowed in tool `parameters_json`, tool-call `arguments_json` and
// `json_schema`, measured iteratively. 128 is the server's own body limit (every request body is
// parsed with json::ParseLimits max_depth 128, so no HTTP request can carry a deeper field) and
// upstream's own recursion limits (COMMON_RECURSIVE_LIMIT in the schema reader and converter,
// JINJA_RECURSIVE_LIMIT in the template value conversion, both 128). It also keeps the upstream
// walks with no limit of their own (nlohmann copies and dumps of the parsed value) this shallow.
inline constexpr std::size_t kMaxChatFmtJsonDepth = 128;
// One tool's `parameters_json`, one tool's `description`, one tool call's `arguments_json`: the
// server's per-call argument cap (kMaxToolCallPayloadBytes, 256 KiB).
inline constexpr std::size_t kMaxChatFmtFieldBytes = std::size_t{256} << 10;
// All tools together (names, descriptions, parameters): kMaxGrammarBytes (1 MiB), the ceiling the
// grammar compiled from those schemas, and `json_schema`, already have.
inline constexpr std::size_t kMaxChatFmtToolsBytes = std::size_t{1} << 20;
// Every string in the request together (message content, reasoning, ids, names, tool-call
// arguments, tools, json_schema), 64 MiB: kMaxSlotContextTokens (16 Mi tokens) at 4 bytes per
// token. A conversation larger than this cannot fit any context SI allows. Message content has no
// separate per-message cap; this bound covers it.
inline constexpr std::size_t kMaxChatFmtRequestBytes = std::size_t{64} << 20;
// Most tool calls one stream delivers; ChatFmtStream reports any beyond this (ChatFmtStreamLoss).
inline constexpr std::size_t kMaxChatFmtStreamToolCalls = 128;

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
    // Tokenize with parse_special=false: request data, or special-token text the template source
    // does not contain verbatim (ChatFmtMarkerFilter). false: template text, parse_special=true.
    bool is_input = false;
};

struct ChatFmtPlan {
    // Non-empty parts, adjacent equal-flag parts merged, except that two template parts separated by
    // request data that rendered as nothing (an empty input part) stay apart: each part is tokenized
    // on its own (MergeChatFmtPromptParts).
    std::vector<ChatFmtPromptPart> parts;
    // Special-token texts in template text that the template source does not contain verbatim,
    // moved into parse_special=false parts by ChatFmtMarkerFilter (0 for every bundled template).
    std::size_t blocked_special_tokens = 0;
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

// What a stream parsed but could not deliver as deltas (ChatFmtStream::loss()). Set by Finish.
struct ChatFmtStreamLoss {
    // The final parse does not extend what Feed delivered: content or reasoning was retracted or
    // rewritten, a delivered call's name or arguments changed, or a delivered call disappeared.
    // The difference was not delivered (deltas never retract).
    bool diverged = false;
    // The parse held more than kMaxChatFmtStreamToolCalls calls, or the complete parse produced a
    // call with no name: those calls were not delivered.
    bool tool_calls_dropped = false;

    [[nodiscard]] bool any() const noexcept { return diverged || tool_calls_dropped; }
};

// Incremental parser for one generation. Owns a copy of the plan's parser; it does not reference
// the backend, the model or the template set, so it may outlive all three.
// Thread affinity: one thread at a time (not internally synchronised). Move-only.
//
// Cost: upstream parses the whole accumulated text on every parse, so parsing on every Feed would
// be O(N^2) over a response. Feed therefore parses only once the bytes fed since the last parse
// reach 1/kChatFmtStreamParseDivisor of everything fed so far (every Feed while the text is
// shorter than the divisor). Parse sizes then grow geometrically: about
// kChatFmtStreamParseDivisor * (1 + ln(N / kChatFmtStreamParseDivisor)) parses for N bytes, a
// constant ~4 x kChatFmtStreamParseDivisor bytes of parsing per generated token whatever the
// length, and a delta lag of at most N / kChatFmtStreamParseDivisor bytes. Finish always parses
// everything.
inline constexpr std::size_t kChatFmtStreamParseDivisor = 256;

class ChatFmtStream {
public:
    ~ChatFmtStream();
    ChatFmtStream(const ChatFmtStream&) = delete;
    ChatFmtStream& operator=(const ChatFmtStream&) = delete;
    ChatFmtStream(ChatFmtStream&&) noexcept;
    ChatFmtStream& operator=(ChatFmtStream&&) noexcept;

    // Appends generated text and, when a parse is due (see the cost note above), re-parses
    // everything fed so far as a partial message. `out` receives what became visible since the
    // previous delivery; it is empty when no parse ran. A partial parse that fails or goes
    // backwards yields an empty delta and Ok: nothing already delivered is retracted. A tool
    // call's first fragment (id and name) waits until its name cannot change: a later call
    // exists, or the name is one of the request's tools and no other declared tool name extends
    // it. Fails with kInvalidArgument after Finish.
    Status Feed(std::string_view text, ChatFmtDelta& out) noexcept;
    // Parses the whole output as a complete message and delivers the rest. A second call fails
    // with kInvalidArgument. Returns Ok only when every parsed byte was delivered:
    //  - the output does not match the format: kDecodeFailed ("... does not match the template's
    //    format"). `out` carries the rest of the last successful partial parse, under the same
    //    name rule as Feed (no partial name is ever delivered), and raw_text() keeps every byte
    //    fed, so the caller can deliver the unparsed output as content;
    //  - the complete parse succeeded but loss().any(): kDecodeFailed with a message naming the
    //    loss; `out` carries everything that could still be delivered.
    Status Finish(ChatFmtDelta& out) noexcept;

    [[nodiscard]] bool saw_tool_call() const noexcept;
    [[nodiscard]] bool finished() const noexcept;
    [[nodiscard]] const std::string& raw_text() const noexcept;
    [[nodiscard]] ChatFmtStreamLoss loss() const noexcept;
    // Upstream parses run so far, Finish included (diagnostics; bounded per the cost note above).
    [[nodiscard]] std::size_t upstream_parse_count() const noexcept;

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
    // Size of the literal-marker allowlist (ChatFmtMarkerFilter): the control / unknown special
    // tokens whose text the default template (with its BOS / EOS and handler literals) contains
    // verbatim, and the same for the tool_use variant (0 when there is none).
    std::size_t marker_allowlist_size = 0;
    std::size_t marker_allowlist_size_tool_use = 0;
    std::string error;           // bounded, never template text
};

// Parsed templates for one loaded model. Owned by LlamaCppBackend (shared_ptr<const>); callers use
// LlamaCppBackend::InitChatTemplates / GetChatTemplateInfo / PlanChat instead.
// Immutable after Create: Plan is const and safe to call concurrently. Holds a raw pointer to the
// vocabulary of the model it was created from, so that model must outlive every Plan call:
// LlamaCppBackend holds its model-lifetime lock shared for the whole of PlanChat, and Unload takes
// it exclusively (waiting for calls in flight) before it drops the set and frees the model.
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
    // this request's output. kInvalidArgument for a malformed request (ValidateChatFmtRequest),
    // for a tool or json_schema regex `pattern` the grammar converter cannot express, or for a
    // template error.
    [[nodiscard]] Status Plan(const ChatFmtRequest& request, ChatFmtPlan& plan,
                              std::unique_ptr<ChatFmtStream>& stream) const noexcept;

private:
    struct Impl;
    explicit ChatTemplateSet(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;
};

// True when this build compiled the llama.cpp chat subset (SONDER_LLAMACPP_CHAT_TEMPLATES=ON).
[[nodiscard]] bool HasChatTemplateBuildSupport() noexcept;

// The request checks Plan runs first: roles, message / tool / tool-call counts, empty names,
// reasoning_effort, and the byte and nesting limits above. Pure (no upstream call) and the same in
// both builds; the JSON fields are scanned iteratively in O(size), so any nesting depth is
// rejected without recursion. Failures are kInvalidArgument with a fixed message that never
// contains request text.
[[nodiscard]] Status ValidateChatFmtRequest(const ChatFmtRequest& request);

// The plan parts PlanChat builds from the rendered prompt parts: empty parts are dropped and adjacent
// parts with the same flag are merged, but template text is never merged across an input part, even
// an empty one. Request data that renders as nothing (an empty string, a null, a missing key) is
// therefore still a tokenization boundary, so template fragments around it cannot fuse into one
// special-token text. Pure and the same in both builds.
[[nodiscard]] std::vector<ChatFmtPromptPart> MergeChatFmtPromptParts(const std::vector<ChatFmtPromptPart>& rendered);

// One special token of a vocabulary as llama.cpp's tokenizer partitions text before BPE / SPM
// (llama-vocab.cpp tokenizer_st_partition at the pin): every token with the CONTROL, UNKNOWN or
// USER_DEFINED attribute.
struct ChatFmtSpecialToken {
    std::string text;
    Token id = 0;
    // CONTROL or UNKNOWN: matched only with parse_special=true (USER_DEFINED tokens match either way)
    bool needs_parse_special = false;
    bool lstrip = false;  // LLAMA_TOKEN_ATTR_LSTRIP: whitespace before a match is dropped
    bool rstrip = false;  // LLAMA_TOKEN_ATTR_RSTRIP: whitespace after a match is dropped
};

// Layer 1 of the G0028 guarantee (literal-marker allowlist). A control token can enter the prompt
// only from template text, and only when the template source contains that token's text verbatim:
// every other special-token text that template text tokenized with parse_special=true would turn
// into a control token is moved into its own parse_special=false part. Fusion of template fragments
// (request data that renders as nothing between them) can then only produce markers the template
// writes literally anyway, which is the same as the template choosing them by control flow.
//
// Immutable after construction; Allowlist and Apply are const and safe to call concurrently. Cost:
// the constructor builds an Aho-Corasick automaton over the special-token texts once (nodes <= the
// total text bytes); Apply scans each template part once (linear in its length plus the number of
// special-token occurrences) and, only for a part holding a blocked occurrence, replays the
// tokenizer's partition over that part's occurrences (sorted, longest text first). No allocation
// for a part without occurrences beyond the scan state.
class ChatFmtMarkerFilter {
public:
    ChatFmtMarkerFilter() = default;
    explicit ChatFmtMarkerFilter(std::vector<ChatFmtSpecialToken> tokens);

    // Per token (index into tokens()): true when its text occurs verbatim in one of `sources`.
    [[nodiscard]] std::vector<bool> Allowlist(const std::vector<std::string_view>& sources) const;
    // The tokens Allowlist allowed that need parse_special (the size ChatTemplateInfo reports).
    [[nodiscard]] std::size_t CountAllowed(const std::vector<bool>& allowed) const;

    // `parts` with every special-token text that a template part would tokenize to a CONTROL or
    // UNKNOWN token not in `allowed` moved into a parse_special=false part. Template parts are
    // never merged with each other; a moved text next to an input part joins it. `blocked`
    // receives the number of moved texts. Empty `allowed` (no vocabulary) changes nothing.
    [[nodiscard]] std::vector<ChatFmtPromptPart> Apply(const std::vector<ChatFmtPromptPart>& parts,
                                                       const std::vector<bool>& allowed, std::size_t& blocked) const;

    [[nodiscard]] const std::vector<ChatFmtSpecialToken>& tokens() const noexcept { return tokens_; }

private:
    struct Node {
        std::vector<std::pair<unsigned char, std::int32_t>> next;  // sorted by byte
        std::int32_t fail = 0;
        std::int32_t term = -1;  // token index whose text ends here (the lowest id for a shared text)
        std::int32_t out = -1;   // nearest node on the fail chain with a term
    };
    struct Occurrence {
        std::size_t begin;
        std::size_t len;
        std::int32_t token;
    };
    [[nodiscard]] std::int32_t Child(std::int32_t node, unsigned char c) const noexcept;
    void Scan(std::string_view text, std::vector<Occurrence>& out) const;
    void SplitPart(const std::string& text, const std::vector<bool>& allowed, std::vector<ChatFmtPromptPart>& out,
                   std::size_t& blocked, int depth) const;

    std::vector<ChatFmtSpecialToken> tokens_;
    std::vector<Node> nodes_;
};

// Test-only synchronisation points, so tests can order PlanChat against Unload deterministically
// (no sleeps). The observer runs on the thread that reaches the point:
//   kPlanEntered:          ChatTemplateSet::Plan, after validation and before any upstream call;
//                          an exception the observer throws becomes Plan's error status.
//   kUnloadWaitingForPlans LlamaCppBackend's unload found a PlanChat / InitChatTemplates call in
//                          flight and is about to wait for it.
//   kModelFreeing:         LlamaCppBackend is about to free its model (exceptions are swallowed).
// An empty observer uninstalls. Process-global; production code never installs one, and the
// check costs one relaxed atomic load when none is installed.
enum class ChatSeamTestEvent { kPlanEntered, kUnloadWaitingForPlans, kModelFreeing };
using ChatSeamTestObserver = std::function<void(ChatSeamTestEvent)>;
void SetChatSeamTestObserverForTest(ChatSeamTestObserver observer);
// Called by the seam and the backend at the points above; rethrows what the observer throws.
void NotifyChatSeamTestEvent(ChatSeamTestEvent event);

}  // namespace sonder::backends::llamacpp
