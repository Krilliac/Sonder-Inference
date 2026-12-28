// Chat planning for the direct llama.cpp backend: which engine renders a request, which tool-call
// format it uses, how a ChatRequest maps onto the template seam's ChatFmtRequest, and the chunk
// adapters that turn generated text into content / reasoning / tool-call deltas.
// Design: wf/si-design-chat-templates-2026-11-29.md sections 5.3 (engine and format tables,
// request mapping, output), 5.4 (grammar ownership, named-function two-plan rule) and 5.5.
//
// Pure: nothing here loads a model or calls llama.cpp. The template stream adapter drives a
// ChatFmtStream it is given (the seam's parser, which owns a copy of the upstream parser); the
// Hermes adapter drives SI's own ToolCallStreamParser. Internal to the module (not installed).
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "chat/tool_format_hermes.hpp"
#include "chat_token_track.hpp"
#include "reasoning_budget_end_tags.hpp"
#include "sonder/backends/llamacpp/chat_format.h"
#include "sonder/inference/backend.hpp"
#include "sonder/inference/error.hpp"

namespace sonder::inference::llamacpp_detail {

// LlamaCppBackendOptions::chat_template_engine.
enum class ChatTemplateEngine { kAuto, kJinja, kLegacy };
// LlamaCppBackendOptions::tool_call_format.
enum class ToolCallFormat { kAuto, kHermes };
// LlamaCppBackendOptions::tool_grammar.
enum class ToolGrammarMode { kLazy, kForced, kOff };

// Parse the option strings ("auto" | "jinja" | "legacy", "auto" | "hermes", "lazy" | "forced" |
// "off"; exact, lowercase). False for anything else, `out` untouched.
[[nodiscard]] bool ParseChatTemplateEngine(std::string_view text, ChatTemplateEngine& out) noexcept;
[[nodiscard]] bool ParseToolCallFormat(std::string_view text, ToolCallFormat& out) noexcept;
[[nodiscard]] bool ParseToolGrammarMode(std::string_view text, ToolGrammarMode& out) noexcept;
[[nodiscard]] std::string_view ToString(ChatTemplateEngine engine) noexcept;
[[nodiscard]] sonder::backends::llamacpp::ChatFmtGrammarMode ToChatFmtGrammarMode(ToolGrammarMode mode) noexcept;

// Engine per loaded model, decided once at load (5.3 first table):
//   auto   + templates available with a template (GGUF or override) -> jinja
//   auto   + init failed, or no template at all                     -> legacy
//   jinja  + init failed                                             -> load fails (`status`)
//   jinja  + available (a template-less GGUF renders upstream's ChatML) -> jinja
//   legacy                                                           -> legacy (templates unused)
// `info` is null when templates were not initialised (engine legacy, or a build without the chat
// subset, where InitChatTemplates fails and reports why in info.error).
struct ChatEngineDecision {
    bool use_jinja = false;
    Status status = Status::success();  // not ok: the load fails with this bounded error
};
[[nodiscard]] ChatEngineDecision DecideChatEngine(ChatTemplateEngine engine,
                                                  const sonder::backends::llamacpp::ChatTemplateInfo* info);

// Fallback for the default `legacy` engine (Orrery / unknown-template models): llama.cpp's built-in
// matcher (llama_chat_apply_template) knows only a fixed list of template shapes, and a model
// whose GGUF template is none of them used to get the generic "User:" prompt. When the model has a
// template (`has_template`), the legacy matcher cannot render it (`legacy_matches` false) and the
// Jinja engine initialised and parsed that template (`info` available with an explicit template),
// the model uses the Jinja engine instead. Never changes a model the legacy matcher handles, and
// never applies to an explicit `auto` / `jinja` engine (DecideChatEngine already covers those).
[[nodiscard]] bool ShouldFallBackToJinja(ChatTemplateEngine engine, bool has_template, bool legacy_matches,
                                         const sonder::backends::llamacpp::ChatTemplateInfo* info) noexcept;

// How one request is rendered and parsed.
//   kLegacy: llama_chat_apply_template + ThinkingStreamSplitter, exactly the pre-PR3 path (tools,
//            when present, were rendered by the server as Hermes text; the backend only preflights).
//   kJinja:  the model's own template through the seam; its parser splits content, reasoning and
//            template-native tool calls.
//   kHermes: the legacy render with SI's Hermes tool prompt injected by the backend, SI's forced
//            GBNF for required / named, and ToolCallStreamParser on the output ("sonder-hermes").
enum class ChatRoute { kLegacy, kJinja, kHermes };
[[nodiscard]] std::string_view ToString(ChatRoute route) noexcept;

struct ChatRouteInputs {
    bool native_tools = false;              // LlamaCppBackendOptions::native_tools
    bool use_jinja = false;                 // ChatEngineDecision::use_jinja for the loaded model
    ToolCallFormat tool_call_format = ToolCallFormat::kAuto;
    bool template_supports_tools = false;   // ChatTemplateInfo::supports_tools
};

// "Tools active" (5.3): tools non-empty and tool_choice is not none.
[[nodiscard]] bool ToolsActive(const ChatRequest& request) noexcept;
// Any assistant message with tool_calls, or any message with role "tool".
[[nodiscard]] bool HasToolHistory(const std::vector<ChatMessage>& messages) noexcept;

// The 5.3 tool-format table, extended for native_tools off (PR3 keeps that default unchanged):
//   native_tools off: kJinja only for a request with no tools and no tool history on the jinja
//                     engine; everything else kLegacy (the server keeps rendering tools as text).
//   native_tools on, tools active:  kJinja when the engine is jinja, tool_call_format is auto and
//                     the template supports tools; else kHermes. (A PlanChat failure with tools
//                     is retried as kHermes by the caller.)
//   native_tools on, tools not active: kJinja on the jinja engine (tools, if any, rendered with
//                     tool_choice none so the prompt prefix matches earlier turns), else kLegacy.
[[nodiscard]] ChatRoute SelectChatRoute(const ChatRouteInputs& in, const ChatRequest& request) noexcept;

// ChatRequest -> ChatFmtRequest (5.3 step 1, 5.4). Messages keep their structure: assistant
// tool_calls, tool_call_id / name of tool results and reasoning_content pass through, nothing is
// flattened into Hermes text and no role is coerced. `primary` is the plan the prompt comes from;
// `forced` is set only for a named-function tool_choice (see SelectNamedPromptParts).
struct ChatFmtRequestSet {
    sonder::backends::llamacpp::ChatFmtRequest primary;
    std::optional<sonder::backends::llamacpp::ChatFmtRequest> forced;
};
// `contents`, when non-null, replaces each message's text (one entry per message, e.g. with media
// sentinels inlined); otherwise message_text_content() is used. `tools` are the tools to render
// (the request's, possibly with relaxed schemas from preflight); they are passed whenever
// non-empty, with tool_choice none mapped to kNone. Rules:
//   tool_choice none -> kNone; auto (or unset) -> kAuto; required -> kRequired;
//   function NAME    -> primary: every tool, kAuto; forced: only NAME, kRequired.
//   explicit `grammar` on the request -> primary only, kNone (the caller's grammar is used).
//   json_schema: response_format json_schema (its schema) or json_object ({"type":"object"}),
//   only when tools are active (with no active tools SI's own grammar handles response_format).
// Errors: invalid_argument when the named function is not among `tools`, or `contents` has the
// wrong size.
[[nodiscard]] Result<ChatFmtRequestSet> MapChatRequest(const ChatRequest& request,
                                                      const std::vector<std::string>* contents,
                                                      const std::vector<ToolDefinition>& tools,
                                                      ToolGrammarMode grammar_mode);

// Named function (5.4): the prompt comes from the all-tools plan when both plans open the
// assistant turn the same way (so the prefix matches turns rendered with tool_choice auto), else
// from the forced plan. Grammar, prefill, triggers and the parser always come from `forced`.
[[nodiscard]] const std::vector<sonder::backends::llamacpp::ChatFmtPromptPart>& SelectNamedPromptParts(
    const sonder::backends::llamacpp::ChatFmtPlan& full, const sonder::backends::llamacpp::ChatFmtPlan& forced) noexcept;

// Grammar ownership on the template route (5.4):
//   explicit caller `grammar`       -> the caller's grammar, non-lazy, no prefill (plan grammar unused);
//   the plan built a grammar        -> the plan's grammar with its laziness, triggers, preserved
//                                      tokens and prefill; SI's llguidance response_format schema
//                                      is not applied (the template handler got json_schema);
//   no plan grammar, active tools   -> no grammar, and no llguidance schema either (tool_grammar
//                                      forced/off dropped it on purpose);
//   no plan grammar, no active tools -> SI's response_format path as before (llguidance schema kept).
struct ChatGrammarChoice {
    bool use_plan_grammar = false;
    bool clear_llguidance_schema = false;
};
[[nodiscard]] ChatGrammarChoice ChooseChatGrammar(const ChatRequest& request,
                                                  const sonder::backends::llamacpp::ChatFmtPlan& plan) noexcept;

// Plan parts -> tokenizer segments: template text parse_special=true, input parse_special=false.
[[nodiscard]] std::vector<ChatPromptSegment> SegmentsFromPlanParts(
    const std::vector<sonder::backends::llamacpp::ChatFmtPromptPart>& parts);

// The reasoning budget (ResolveReasoningBudget / BudgetTokenGate) opens its block at <think> and
// injects "</think>" as the closer, so it is enforced on a template plan only when that is the
// plan's own syntax (5.3 step 5). Other end tags of such a plan (e.g. "<tool_call>") only end the
// counting (PlanBudgetEndTags).
[[nodiscard]] bool PlanSupportsThinkBudget(const sonder::backends::llamacpp::ChatFmtPlan& plan) noexcept;

// How a reasoning budget runs on a template plan (5.3 step 5).
//   kDrop                  the plan's reasoning syntax is not <think>/</think>, or its forced grammar
//                          rejects the budget closer (the caller counts the drop);
//   kEnforce               no plan grammar, or a lazy one: the closer is prompt text only, as on
//                          the legacy path;
//   kEnforceThroughGrammar a forced (non-lazy) plan grammar runs from the first generated token,
//                          so the closer must also pass through it: a run whose prompt carries the
//                          closer (budget 0, or the resume after a trip) prefills the grammar with
//                          CarryGrammarPrefill(plan prefill, everything generated or injected after
//                          the generation prompt). The grammar then resumes just after </think>,
//                          as upstream common_sampler feeds the reasoning budget's forced end
//                          tokens to the grammar. Without that the resumed run would rebuild the
//                          grammar from its root (it expects the generation prompt again). Such a
//                          grammar can also leave reasoning at the plan's other thinking_end_tags
//                          (qwen3-coder: "<tool_call>"), so the budget gate stops counting at
//                          every one of them (PlanBudgetEndTags), as upstream's end matcher does.
enum class PlanBudgetMode : std::uint8_t { kDrop, kEnforce, kEnforceThroughGrammar };

// `grammar_accepts(tokens)` reports whether the plan grammar, built from its root, accepts
// `tokens` in order (a strict check: no rebuild on rejection). It is called once, only for a
// non-lazy plan grammar, with the plan prefill followed by `closer` (the tokenized
// BuildBudgetCloseSegments). Synchronous; the callable is not retained.
[[nodiscard]] PlanBudgetMode DecidePlanReasoningBudget(
    const sonder::backends::llamacpp::ChatFmtPlan& plan, bool plan_grammar_used,
    const std::vector<sonder::backends::llamacpp::Token>& closer,
    const std::function<bool(const std::vector<sonder::backends::llamacpp::Token>&)>& grammar_accepts);

// `plan_prefill` followed by `continuation`: the grammar prefill of a run whose prompt continues
// past the plan's generation prompt with `continuation` (re-fed reasoning and the budget closer).
[[nodiscard]] std::vector<sonder::backends::llamacpp::Token> CarryGrammarPrefill(
    const std::vector<sonder::backends::llamacpp::Token>& plan_prefill,
    std::span<const sonder::backends::llamacpp::Token> continuation);

// Runtime access SetUpPlanReasoningBudget / PlanBudgetEndTags need. Both callables are synchronous
// and not retained.
//   tokenize(text, parse_special, out): the loaded vocab's tokenizer, add_special=false; fills `out`.
//   grammar_accepts(tokens): strict check that the plan grammar, built from its root, accepts
//                            `tokens` in order (no rebuild on rejection).
struct PlanBudgetHooks {
    std::function<Status(std::string_view text, bool parse_special,
                         std::vector<sonder::backends::llamacpp::Token>& out)>
        tokenize;
    std::function<bool(const std::vector<sonder::backends::llamacpp::Token>&)> grammar_accepts;
};

// How the reasoning budget runs for one template-route request. `closer` (the tokenized
// BuildBudgetCloseSegments) and `end_tags` are set only for kEnforceThroughGrammar; `status` not ok
// means the request fails with it (mode is then kDrop and nothing else is set).
struct PlanBudgetSetup {
    Status status = Status::success();
    PlanBudgetMode mode = PlanBudgetMode::kDrop;
    std::vector<sonder::backends::llamacpp::Token> closer;
    BudgetEndTags end_tags;
};

// The reasoning-budget decision for a template plan, in this order:
//   1. a `message` containing "</think>" -> invalid_argument (no hook is called; the same check the
//      legacy path makes, now made before the plan can drop the budget);
//   2. a forced plan grammar (plan grammar used, non-empty, not lazy, <think> syntax): the closer
//      is tokenized segment by segment with each segment's parse_special; a tokenizer error is
//      returned as `status`;
//   3. mode = DecidePlanReasoningBudget(plan, plan_grammar_used, closer, hooks.grammar_accepts);
//   4. kEnforceThroughGrammar -> end_tags = PlanBudgetEndTags(plan, hooks); any other mode clears
//      the closer.
[[nodiscard]] PlanBudgetSetup SetUpPlanReasoningBudget(const sonder::backends::llamacpp::ChatFmtPlan& plan,
                                                       bool plan_grammar_used, std::string_view message,
                                                       const PlanBudgetHooks& hooks);

// The plan's thinking_end_tags as budget end tags: every non-empty tag that tokenizes
// (parse_special=true) to exactly one token adds that id to token_ids (a tokenizer failure just
// skips the id channel for that tag); every tag that does not contain "</think>" is added to texts.
// Both lists are deduplicated and keep the plan's order.
[[nodiscard]] BudgetEndTags PlanBudgetEndTags(const sonder::backends::llamacpp::ChatFmtPlan& plan,
                                              const PlanBudgetHooks& hooks);

// The grammar prefill of the run that resumes after a budget trip.
//   kCleared  not a through-grammar plan: no prefill (as before; `grammar_accepts` not called);
//   kCarried  CarryGrammarPrefill(phase1_prefill, continuation), strictly accepted by the grammar;
//   kRejected the grammar refuses that sequence (or there is no `grammar_accepts`): the close
//             cannot go through the grammar here, the caller refuses it (StopReason::max_tokens).
// `phase1_prefill` is the grammar prefill phase 1 ran with (the plan prefill, already followed by
// the closer on a budget-0 prompt) and `continuation` the re-fed tokens plus the closer.
enum class BudgetResumeOutcome : std::uint8_t { kCleared, kCarried, kRejected };
struct BudgetResumePrefill {
    BudgetResumeOutcome outcome = BudgetResumeOutcome::kCleared;
    std::vector<sonder::backends::llamacpp::Token> prefill;
};
[[nodiscard]] BudgetResumePrefill PlanBudgetResumePrefill(
    bool close_through_grammar, const std::vector<sonder::backends::llamacpp::Token>& phase1_prefill,
    std::span<const sonder::backends::llamacpp::Token> continuation,
    const std::function<bool(const std::vector<sonder::backends::llamacpp::Token>&)>& grammar_accepts);

// The caller's stop sequences followed by the plan's additional stops not already present.
[[nodiscard]] std::vector<std::string> MergeStopSequences(const std::vector<std::string>& caller,
                                                          const std::vector<std::string>& plan_stops);

// Tool-call id for a delta that arrived without one: call_<request_id>_<index> (call_<index> when
// the request has no id), as the HTTP handlers name calls.
[[nodiscard]] std::string MakeToolCallId(std::string_view request_id, std::uint32_t index);

// Turns the chunks run_tokens delivers (raw generated text, no reasoning split) into template
// deltas: each chunk's text is fed to the plan's ChatFmtStream and the resulting delta goes
// downstream as one TokenChunk (content in `text`, `reasoning`, `tool_call_deltas` with empty ids
// replaced by MakeToolCallId). A chunk's logprobs and sampled-probability pointer ride on the
// downstream chunk only when its content delta is non-empty (the rule for split output). Chunk
// indices are renumbered from 0 in delivery order.
//
// Finish() runs the complete parse and delivers the rest. When the output does not match the
// template's format (Finish fails without stream loss), the delivered rest of the last partial
// parse is followed by the raw text fed after the last Feed that produced a delta, as content, so
// unparsed output is never dropped; when that rest carries tool calls the raw text is not added
// (its markup was parsed). Bytes a successful partial parse held back before that point (a
// possible tag prefix) are not recovered: a documented limit, counted by parse_fallback().
//
// Token ids (SI #235): the adapter owns a ChatTokenTrack. The backend records every sampled token
// in it (token_track()) and OnChunk feeds the stream each chunk's text with the ids the track has
// for exactly those bytes, so parsers that match tags by id see them. When the track has none for
// a chunk (not fed, or desynced), the chunk goes in as plain text, as before; on a plan that needs
// ids, token_id_loss() then reports it, as it does when injected text (the budget closer) went in
// without some of its tokens' ids (ChatTokenTrack::ids_lost()). It holds whether or not Finish ran.
//
// Ownership: owns the stream, the track and a copy of the downstream callback. Thread affinity:
// the generation callback thread only (not synchronised). Move-only by its members; the backend
// holds a raw pointer to token_track(), so the adapter must not move while a generation runs.
class ChatStreamChunkAdapter {
public:
    ChatStreamChunkAdapter(std::unique_ptr<sonder::backends::llamacpp::ChatFmtStream> stream, std::string request_id,
                           TokenCallback downstream);

    // Feeds one upstream chunk. Returns false once the downstream callback returned false (and
    // then forwards nothing more).
    bool OnChunk(const TokenChunk& chunk);
    // The complete parse. Call once, after the last OnChunk. Returns false when the downstream
    // callback stopped.
    bool Finish();

    [[nodiscard]] bool saw_tool_call() const noexcept { return saw_tool_call_; }
    [[nodiscard]] bool parse_fallback() const noexcept { return parse_fallback_; }
    [[nodiscard]] bool stream_loss() const noexcept { return stream_loss_; }
    [[nodiscard]] bool stopped() const noexcept { return stopped_; }
    [[nodiscard]] std::uint64_t chunks() const noexcept { return chunks_; }
    // The id side channel the backend feeds (see the class comment).
    [[nodiscard]] ChatTokenTrack& token_track() noexcept { return track_; }
    // The plan's parser matches tags by id and some text reached it without ids: a chunk without
    // any (the track was not fed or lost sync), or injected bytes whose ids could not be placed.
    [[nodiscard]] bool token_id_loss() const noexcept {
        return stream_ && stream_->needs_token_ids() &&
               (stream_->token_ids_missing() || track_.desynced() || track_.ids_lost());
    }

private:
    bool Deliver(sonder::backends::llamacpp::ChatFmtDelta& delta, const TokenChunk* source);

    std::unique_ptr<sonder::backends::llamacpp::ChatFmtStream> stream_;
    ChatTokenTrack track_;
    std::string request_id_;
    TokenCallback downstream_;
    std::size_t raw_mark_ = 0;  // raw bytes fed when the last non-empty delta was produced
    std::uint64_t chunks_ = 0;
    bool saw_tool_call_ = false;
    bool parse_fallback_ = false;
    bool stream_loss_ = false;
    bool stopped_ = false;
    bool finished_ = false;
};

// The sonder-hermes output side: each chunk's visible text goes through ToolCallStreamParser
// (Hermes <tool_call>{json}</tool_call> and fenced tool_call blocks); visible text, reasoning
// (forwarded untouched) and each completed call (one ToolCallDelta carrying id, name and the
// whole arguments JSON) go downstream. Ids are call_<request_id>_<n>, as the HTTP handlers' own
// parser names them. Logprobs ride on a chunk only when its visible text is non-empty. Indices
// are renumbered from 0. Ownership and thread affinity as ChatStreamChunkAdapter.
class HermesChunkAdapter {
public:
    HermesChunkAdapter(std::string_view request_id, bool allow_parallel, TokenCallback downstream);

    bool OnChunk(const TokenChunk& chunk);
    // Flushes held text and a call still open at the end. Call once. False when downstream stopped.
    bool Flush();

    [[nodiscard]] bool saw_tool_call() const noexcept { return parser_.has_tool_calls(); }
    [[nodiscard]] bool stopped() const noexcept { return stopped_; }
    [[nodiscard]] std::uint64_t chunks() const noexcept { return chunks_; }

private:
    bool Emit(const server::detail::ToolCallStreamOutput& out, std::string_view reasoning, const TokenChunk* source);

    server::detail::ToolCallStreamParser parser_;
    TokenCallback downstream_;
    std::uint64_t chunks_ = 0;
    bool stopped_ = false;
    bool flushed_ = false;
};

// Well-formed UTF-8 (no overlong forms, surrogates or code points above U+10FFFF).
[[nodiscard]] bool IsValidUtf8(std::string_view text) noexcept;

// The system prompt SI's HTTP handlers inject for a backend without native tools, applied the
// same way (appended to a leading system message after a blank line, else inserted as the first
// message), so the sonder-hermes prompt is byte-identical to what the server rendered before.
[[nodiscard]] std::vector<ChatMessage> InjectHermesToolPrompt(const std::vector<ChatMessage>& messages,
                                                             const std::vector<ToolDefinition>& tools,
                                                             const std::optional<ToolChoice>& choice,
                                                             std::optional<bool> parallel_tool_calls);

}  // namespace sonder::inference::llamacpp_detail
