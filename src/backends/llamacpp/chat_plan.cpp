// Chat planning for the direct llama.cpp backend (see chat_plan.hpp).
#include "chat_plan.hpp"

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

#include "reasoning_budget_controller.hpp"

namespace sonder::inference::llamacpp_detail {

namespace lc = sonder::backends::llamacpp;

bool ParseChatTemplateEngine(std::string_view text, ChatTemplateEngine& out) noexcept {
    if (text == "auto") {
        out = ChatTemplateEngine::kAuto;
    } else if (text == "jinja") {
        out = ChatTemplateEngine::kJinja;
    } else if (text == "legacy") {
        out = ChatTemplateEngine::kLegacy;
    } else {
        return false;
    }
    return true;
}

bool ParseToolCallFormat(std::string_view text, ToolCallFormat& out) noexcept {
    if (text == "auto") {
        out = ToolCallFormat::kAuto;
    } else if (text == "hermes") {
        out = ToolCallFormat::kHermes;
    } else {
        return false;
    }
    return true;
}

bool ParseToolGrammarMode(std::string_view text, ToolGrammarMode& out) noexcept {
    if (text == "lazy") {
        out = ToolGrammarMode::kLazy;
    } else if (text == "forced") {
        out = ToolGrammarMode::kForced;
    } else if (text == "off") {
        out = ToolGrammarMode::kOff;
    } else {
        return false;
    }
    return true;
}

std::string_view ToString(ChatTemplateEngine engine) noexcept {
    switch (engine) {
        case ChatTemplateEngine::kAuto: return "auto";
        case ChatTemplateEngine::kJinja: return "jinja";
        case ChatTemplateEngine::kLegacy: return "legacy";
    }
    return "legacy";
}

lc::ChatFmtGrammarMode ToChatFmtGrammarMode(ToolGrammarMode mode) noexcept {
    switch (mode) {
        case ToolGrammarMode::kLazy: return lc::ChatFmtGrammarMode::kLazy;
        case ToolGrammarMode::kForced: return lc::ChatFmtGrammarMode::kForcedOnly;
        case ToolGrammarMode::kOff: return lc::ChatFmtGrammarMode::kOff;
    }
    return lc::ChatFmtGrammarMode::kLazy;
}

ChatEngineDecision DecideChatEngine(ChatTemplateEngine engine, const lc::ChatTemplateInfo* info) {
    ChatEngineDecision d;
    switch (engine) {
        case ChatTemplateEngine::kLegacy: return d;
        case ChatTemplateEngine::kAuto:
            d.use_jinja = info != nullptr && info->available && info->has_explicit_template;
            return d;
        case ChatTemplateEngine::kJinja:
            if (info != nullptr && info->available) {
                d.use_jinja = true;
                return d;
            }
            d.status = Status(ErrorCode::invalid_argument,
                              "chat_template_engine=jinja but the chat template did not initialise: " +
                                  (info != nullptr && !info->error.empty() ? info->error : std::string("not initialised")));
            return d;
    }
    return d;
}

bool ShouldFallBackToJinja(ChatTemplateEngine engine, bool has_template, bool legacy_matches,
                           const lc::ChatTemplateInfo* info) noexcept {
    return engine == ChatTemplateEngine::kLegacy && has_template && !legacy_matches && info != nullptr &&
           info->available && info->has_explicit_template;
}

std::string_view ToString(ChatRoute route) noexcept {
    switch (route) {
        case ChatRoute::kLegacy: return "legacy";
        case ChatRoute::kJinja: return "jinja";
        case ChatRoute::kHermes: return "sonder-hermes";
    }
    return "legacy";
}

bool ToolsActive(const ChatRequest& request) noexcept {
    return !request.tools.empty() &&
           !(request.tool_choice.has_value() && request.tool_choice->mode == ToolChoiceMode::none);
}

bool HasToolHistory(const std::vector<ChatMessage>& messages) noexcept {
    return std::any_of(messages.begin(), messages.end(),
                       [](const ChatMessage& m) { return m.role == "tool" || !m.tool_calls.empty(); });
}

ChatRoute SelectChatRoute(const ChatRouteInputs& in, const ChatRequest& request) noexcept {
    if (!in.native_tools) {
        if (in.use_jinja && request.tools.empty() && !HasToolHistory(request.messages)) return ChatRoute::kJinja;
        return ChatRoute::kLegacy;
    }
    if (ToolsActive(request)) {
        if (in.use_jinja && in.tool_call_format == ToolCallFormat::kAuto && in.template_supports_tools) {
            return ChatRoute::kJinja;
        }
        return ChatRoute::kHermes;
    }
    return in.use_jinja ? ChatRoute::kJinja : ChatRoute::kLegacy;
}

namespace {

lc::ChatFmtTool ToFmtTool(const ToolDefinition& t) { return lc::ChatFmtTool{t.name, t.description, t.parameters_json}; }

}  // namespace

Result<ChatFmtRequestSet> MapChatRequest(const ChatRequest& request, const std::vector<std::string>* contents,
                                         const std::vector<ToolDefinition>& tools, ToolGrammarMode grammar_mode) {
    if (contents != nullptr && contents->size() != request.messages.size()) {
        return Status(ErrorCode::invalid_argument, "chat: message content overrides do not match the messages");
    }
    ChatFmtRequestSet out;
    lc::ChatFmtRequest& p = out.primary;
    p.messages.reserve(request.messages.size());
    for (std::size_t i = 0; i < request.messages.size(); ++i) {
        const ChatMessage& m = request.messages[i];
        lc::ChatFmtMessage fm;
        fm.role = m.role;
        fm.content = contents != nullptr ? (*contents)[i] : message_text_content(m);
        if (m.reasoning_content.has_value()) fm.reasoning_content = *m.reasoning_content;
        fm.tool_calls.reserve(m.tool_calls.size());
        for (const ToolCall& tc : m.tool_calls) {
            fm.tool_calls.push_back(lc::ChatFmtToolCall{tc.id, tc.name, tc.arguments_json});
        }
        if (m.role == "tool") {
            if (m.tool_call_id.has_value()) fm.tool_call_id = *m.tool_call_id;
            if (m.name.has_value()) fm.tool_name = *m.name;
        }
        p.messages.push_back(std::move(fm));
    }
    p.tools.reserve(tools.size());
    for (const ToolDefinition& t : tools) p.tools.push_back(ToFmtTool(t));
    p.parallel_tool_calls = request.parallel_tool_calls.value_or(true);
    p.enable_thinking = request.thinking.enable_thinking;
    if (request.thinking.reasoning_effort.has_value()) p.reasoning_effort = *request.thinking.reasoning_effort;
    p.extract_reasoning = request.separate_reasoning;
    p.grammar_mode = ToChatFmtGrammarMode(grammar_mode);

    const bool tools_active = !tools.empty() && ToolsActive(request);
    if (tools_active && request.response_format_type.has_value()) {
        if (*request.response_format_type == "json_schema" && request.response_format_schema.has_value() &&
            !request.response_format_schema->empty()) {
            p.json_schema = *request.response_format_schema;
        } else if (*request.response_format_type == "json_object") {
            p.json_schema = R"({"type":"object"})";
        }
    }

    const ToolChoiceMode mode = request.tool_choice.has_value() ? request.tool_choice->mode : ToolChoiceMode::auto_choice;
    if (tools.empty()) return out;  // nothing to choose from; the plan builds no tool grammar
    if (!request.grammar.empty()) {
        // An explicit caller grammar owns the output (5.4 row 2): tools are still rendered, but no
        // tool grammar is built.
        p.tool_choice = lc::ChatFmtToolChoice::kNone;
        return out;
    }
    switch (mode) {
        case ToolChoiceMode::none: p.tool_choice = lc::ChatFmtToolChoice::kNone; break;
        case ToolChoiceMode::auto_choice: p.tool_choice = lc::ChatFmtToolChoice::kAuto; break;
        case ToolChoiceMode::required: p.tool_choice = lc::ChatFmtToolChoice::kRequired; break;
        case ToolChoiceMode::function: {
            const std::string& name = request.tool_choice->function_name;
            const auto it = std::find_if(tools.begin(), tools.end(),
                                         [&](const ToolDefinition& t) { return t.name == name; });
            if (it == tools.end()) {
                return Status(ErrorCode::invalid_argument, "tool_choice names a function that is not in tools");
            }
            p.tool_choice = lc::ChatFmtToolChoice::kAuto;
            lc::ChatFmtRequest forced = p;
            forced.tools = {ToFmtTool(*it)};
            forced.tool_choice = lc::ChatFmtToolChoice::kRequired;
            out.forced = std::move(forced);
            break;
        }
    }
    return out;
}

const std::vector<lc::ChatFmtPromptPart>& SelectNamedPromptParts(const lc::ChatFmtPlan& full,
                                                                 const lc::ChatFmtPlan& forced) noexcept {
    return full.generation_prompt == forced.generation_prompt ? full.parts : forced.parts;
}

ChatGrammarChoice ChooseChatGrammar(const ChatRequest& request, const lc::ChatFmtPlan& plan) noexcept {
    ChatGrammarChoice c;
    if (!request.grammar.empty()) return c;
    if (!plan.grammar.empty()) {
        c.use_plan_grammar = true;
        c.clear_llguidance_schema = true;
        return c;
    }
    c.clear_llguidance_schema = ToolsActive(request);
    return c;
}

std::vector<ChatPromptSegment> SegmentsFromPlanParts(const std::vector<lc::ChatFmtPromptPart>& parts) {
    std::vector<ChatPromptSegment> out;
    out.reserve(parts.size());
    for (const lc::ChatFmtPromptPart& p : parts) {
        out.push_back(ChatPromptSegment{p.text, /*parse_special=*/!p.is_input});
    }
    return out;
}

bool PlanSupportsThinkBudget(const lc::ChatFmtPlan& plan) noexcept {
    return plan.thinking_start_tag == "<think>" &&
           std::find(plan.thinking_end_tags.begin(), plan.thinking_end_tags.end(), "</think>") !=
               plan.thinking_end_tags.end();
}

PlanBudgetMode DecidePlanReasoningBudget(const lc::ChatFmtPlan& plan, bool plan_grammar_used,
                                         const std::vector<lc::Token>& closer,
                                         const std::function<bool(const std::vector<lc::Token>&)>& grammar_accepts) {
    if (!PlanSupportsThinkBudget(plan)) return PlanBudgetMode::kDrop;
    if (!plan_grammar_used || plan.grammar.empty() || plan.grammar_lazy) return PlanBudgetMode::kEnforce;
    if (!grammar_accepts) return PlanBudgetMode::kDrop;
    return grammar_accepts(CarryGrammarPrefill(plan.grammar_prefill, closer)) ? PlanBudgetMode::kEnforceThroughGrammar
                                                                             : PlanBudgetMode::kDrop;
}

std::vector<lc::Token> CarryGrammarPrefill(const std::vector<lc::Token>& plan_prefill,
                                           std::span<const lc::Token> continuation) {
    std::vector<lc::Token> out;
    out.reserve(plan_prefill.size() + continuation.size());
    out.insert(out.end(), plan_prefill.begin(), plan_prefill.end());
    out.insert(out.end(), continuation.begin(), continuation.end());
    return out;
}

PlanBudgetSetup SetUpPlanReasoningBudget(const lc::ChatFmtPlan& plan, bool plan_grammar_used, std::string_view message,
                                         const PlanBudgetHooks& hooks) {
    PlanBudgetSetup out;
    if (BudgetMessageContainsCloseTag(message)) {
        out.status = Status(ErrorCode::invalid_argument, "reasoning_budget_message must not contain </think>");
        return out;
    }
    const bool forced = plan_grammar_used && !plan.grammar.empty() && !plan.grammar_lazy && PlanSupportsThinkBudget(plan);
    if (forced) {
        if (!hooks.tokenize) {
            out.status = Status(ErrorCode::internal, "reasoning budget: no tokenizer for the budget closer");
            return out;
        }
        for (const ChatPromptSegment& seg : BuildBudgetCloseSegments(message)) {
            std::vector<lc::Token> piece;
            if (Status s = hooks.tokenize(seg.text, seg.parse_special, piece); !s.ok()) {
                out.status = std::move(s);
                out.closer.clear();
                return out;
            }
            out.closer.insert(out.closer.end(), piece.begin(), piece.end());
        }
    }
    out.mode = DecidePlanReasoningBudget(plan, plan_grammar_used, out.closer, hooks.grammar_accepts);
    if (out.mode == PlanBudgetMode::kEnforceThroughGrammar) {
        out.end_tags = PlanBudgetEndTags(plan, hooks);
    } else {
        out.closer.clear();
    }
    return out;
}

BudgetEndTags PlanBudgetEndTags(const lc::ChatFmtPlan& plan, const PlanBudgetHooks& hooks) {
    BudgetEndTags out;
    for (const std::string& tag : plan.thinking_end_tags) {
        if (tag.empty()) continue;
        if (hooks.tokenize) {
            std::vector<lc::Token> ids;
            if (hooks.tokenize(tag, /*parse_special=*/true, ids).ok() && ids.size() == 1u &&
                std::find(out.token_ids.begin(), out.token_ids.end(), ids[0]) == out.token_ids.end()) {
                out.token_ids.push_back(ids[0]);
            }
        }
        if (tag.find("</think>") == std::string::npos &&
            std::find(out.texts.begin(), out.texts.end(), tag) == out.texts.end()) {
            out.texts.push_back(tag);
        }
    }
    return out;
}

BudgetResumePrefill PlanBudgetResumePrefill(bool close_through_grammar, const std::vector<lc::Token>& phase1_prefill,
                                            std::span<const lc::Token> continuation,
                                            const std::function<bool(const std::vector<lc::Token>&)>& grammar_accepts) {
    BudgetResumePrefill out;
    if (!close_through_grammar) return out;  // kCleared
    std::vector<lc::Token> prefill = CarryGrammarPrefill(phase1_prefill, continuation);
    if (!grammar_accepts || !grammar_accepts(prefill)) {
        out.outcome = BudgetResumeOutcome::kRejected;
        return out;
    }
    out.outcome = BudgetResumeOutcome::kCarried;
    out.prefill = std::move(prefill);
    return out;
}

std::vector<std::string> MergeStopSequences(const std::vector<std::string>& caller,
                                            const std::vector<std::string>& plan_stops) {
    std::vector<std::string> out = caller;
    for (const std::string& s : plan_stops) {
        if (s.empty()) continue;
        if (std::find(out.begin(), out.end(), s) == out.end()) out.push_back(s);
    }
    return out;
}

std::string MakeToolCallId(std::string_view request_id, std::uint32_t index) {
    std::string id = "call_";
    if (!request_id.empty()) {
        id.append(request_id);
        id.push_back('_');
    }
    id += std::to_string(index);
    return id;
}

// ---------------------------------------------------------------------------------------------
// ChatStreamChunkAdapter
// ---------------------------------------------------------------------------------------------

ChatStreamChunkAdapter::ChatStreamChunkAdapter(std::unique_ptr<lc::ChatFmtStream> stream, std::string request_id,
                                               TokenCallback downstream)
    : stream_(std::move(stream)), request_id_(std::move(request_id)), downstream_(std::move(downstream)) {}

bool ChatStreamChunkAdapter::Deliver(lc::ChatFmtDelta& delta, const TokenChunk* source) {
    if (stopped_) return false;
    if (delta.empty()) return true;
    TokenChunk out;
    out.text = delta.content;
    out.reasoning = delta.reasoning;
    out.index = chunks_;
    if (source != nullptr && !delta.content.empty()) {
        out.logprob = source->logprob;
        out.top_logprobs = source->top_logprobs;
        out.sampled_probability = source->sampled_probability;
    }
    out.tool_call_deltas.reserve(delta.tool_calls.size());
    for (lc::ChatFmtToolDelta& td : delta.tool_calls) {
        ToolCallDelta d;
        d.index = td.index;
        d.name = std::move(td.name);
        d.arguments_delta = std::move(td.arguments_delta);
        // The first fragment of a call carries its name; give it an id when the model wrote none.
        d.id = !td.id.empty() ? std::move(td.id) : (!d.name.empty() ? MakeToolCallId(request_id_, td.index) : std::string());
        out.tool_call_deltas.push_back(std::move(d));
    }
    if (!out.tool_call_deltas.empty()) saw_tool_call_ = true;
    ++chunks_;
    if (downstream_ && !downstream_(out)) stopped_ = true;
    return !stopped_;
}

bool ChatStreamChunkAdapter::OnChunk(const TokenChunk& chunk) {
    if (stopped_ || finished_ || !stream_) return !stopped_;
    if (chunk.text.empty()) return true;
    lc::ChatFmtDelta delta;
    // The sampled ids of exactly these bytes, or none when the track was not fed or lost sync (the
    // chunk then goes in as plain text, as before, and token_id_loss() reports it).
    const std::span<const std::int32_t> ids = track_.Take(chunk.text);
    // Feed fails only after Finish (which cannot have happened here), for a moved-from stream, or
    // for ids of the wrong size (Take returns none or exactly one per byte); a failed or backwards
    // partial parse is Ok with an empty delta.
    if (!stream_->Feed(chunk.text, ids, delta).ok()) return true;
    if (!delta.empty()) raw_mark_ = stream_->raw_text().size();
    return Deliver(delta, &chunk);
}

bool ChatStreamChunkAdapter::Finish() {
    if (finished_ || !stream_) return !stopped_;
    finished_ = true;
    if (stopped_) return false;
    lc::ChatFmtDelta delta;
    const lc::Status st = stream_->Finish(delta);
    const bool rest_has_calls = !delta.tool_calls.empty();
    if (!Deliver(delta, nullptr)) return false;
    if (st.ok()) return true;
    if (stream_->loss().any()) {
        // The complete parse succeeded but did not extend what was delivered: everything that
        // could still be delivered was, and raw text would duplicate it.
        stream_loss_ = true;
        return true;
    }
    parse_fallback_ = true;
    if (rest_has_calls) return true;
    const std::string& raw = stream_->raw_text();
    if (raw_mark_ >= raw.size()) return true;
    lc::ChatFmtDelta tail;
    tail.content = raw.substr(raw_mark_);
    return Deliver(tail, nullptr);
}

// ---------------------------------------------------------------------------------------------
// HermesChunkAdapter
// ---------------------------------------------------------------------------------------------

HermesChunkAdapter::HermesChunkAdapter(std::string_view request_id, bool allow_parallel, TokenCallback downstream)
    : parser_("call_" + std::string(request_id) + "_", allow_parallel), downstream_(std::move(downstream)) {}

bool HermesChunkAdapter::Emit(const server::detail::ToolCallStreamOutput& out, std::string_view reasoning,
                              const TokenChunk* source) {
    if (stopped_) return false;
    if (out.visible_text.empty() && reasoning.empty() && out.tool_calls.empty()) return true;
    TokenChunk chunk;
    chunk.text = out.visible_text;
    chunk.reasoning = reasoning;
    chunk.index = chunks_;
    if (source != nullptr && !out.visible_text.empty()) {
        chunk.logprob = source->logprob;
        chunk.top_logprobs = source->top_logprobs;
        chunk.sampled_probability = source->sampled_probability;
    }
    chunk.tool_call_deltas.reserve(out.tool_calls.size());
    for (const server::detail::ParsedToolEvent& ev : out.tool_calls) {
        chunk.tool_call_deltas.push_back(ToolCallDelta{ev.index, ev.id, ev.name, ev.arguments_json});
    }
    ++chunks_;
    if (downstream_ && !downstream_(chunk)) stopped_ = true;
    return !stopped_;
}

bool HermesChunkAdapter::OnChunk(const TokenChunk& chunk) {
    if (stopped_ || flushed_) return !stopped_;
    server::detail::ToolCallStreamOutput parsed;
    if (!chunk.text.empty()) parsed = parser_.feed(chunk.text);
    return Emit(parsed, chunk.reasoning, &chunk);
}

bool HermesChunkAdapter::Flush() {
    if (flushed_) return !stopped_;
    flushed_ = true;
    if (stopped_) return false;
    return Emit(parser_.flush(), std::string_view{}, nullptr);
}

bool IsValidUtf8(std::string_view text) noexcept {
    std::size_t i = 0;
    const std::size_t n = text.size();
    while (i < n) {
        const auto c = static_cast<unsigned char>(text[i]);
        if (c < 0x80) {
            ++i;
            continue;
        }
        std::size_t len = 0;
        std::uint32_t cp = 0;
        std::uint32_t min = 0;
        if ((c & 0xE0) == 0xC0) {
            len = 2;
            cp = c & 0x1Fu;
            min = 0x80;
        } else if ((c & 0xF0) == 0xE0) {
            len = 3;
            cp = c & 0x0Fu;
            min = 0x800;
        } else if ((c & 0xF8) == 0xF0) {
            len = 4;
            cp = c & 0x07u;
            min = 0x10000;
        } else {
            return false;
        }
        if (n - i < len) return false;
        for (std::size_t k = 1; k < len; ++k) {
            const auto cc = static_cast<unsigned char>(text[i + k]);
            if ((cc & 0xC0) != 0x80) return false;
            cp = (cp << 6) | (cc & 0x3Fu);
        }
        if (cp < min || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) return false;
        i += len;
    }
    return true;
}

std::vector<ChatMessage> InjectHermesToolPrompt(const std::vector<ChatMessage>& messages,
                                                const std::vector<ToolDefinition>& tools,
                                                const std::optional<ToolChoice>& choice,
                                                std::optional<bool> parallel_tool_calls) {
    std::vector<ChatMessage> out = messages;
    const std::string tool_prompt = server::detail::format_tools_system_prompt(tools, choice, parallel_tool_calls);
    if (!out.empty() && out.front().role == "system") {
        append_chat_message_text(out.front(), "\n\n" + tool_prompt);
    } else {
        out.insert(out.begin(), ChatMessage{"system", tool_prompt});
    }
    return out;
}

}  // namespace sonder::inference::llamacpp_detail
