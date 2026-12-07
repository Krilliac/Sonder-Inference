// Plan logic of the llama.cpp chat path (design wf/si-design-chat-templates-2026-11-29.md 5.3,
// 5.4, 5.5; tests per section 7 "Plan logic"): the engine and tool-format tables, the
// ChatRequest -> ChatFmtRequest mapping, grammar ownership, the named-function two-plan rule, the
// sonder-hermes prompt, and the chunk adapters that turn generated text into content, reasoning
// and tool-call deltas. No weights: templates and vocab-only GGUFs come from the pinned tree and
// tests/golden/chat_format/templates (chat_format_test_util.hpp).
#include <doctest/doctest.h>

#include <cstdint>
#include <initializer_list>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "chat/tool_format_hermes.hpp"
#include "chat_format_test_util.hpp"
#include "chat_plan.hpp"
#include "llamacpp_internal.hpp"
#include "reasoning_budget_controller.hpp"
#include "reasoning_budget_resume.hpp"
#include "sonder/backends/llamacpp/chat_format.h"
#include "sonder/inference/backend.hpp"
#include "tool_grammar_preflight.hpp"

namespace {

namespace lc = sonder::backends::llamacpp;
namespace si = sonder::inference;
namespace ld = sonder::inference::llamacpp_detail;

si::ChatRequest UserRequest(std::string text = "Hello") {
    si::ChatRequest r;
    r.request_id = "req-7";
    r.messages = {si::ChatMessage{"user", std::move(text)}};
    return r;
}

std::vector<si::ToolDefinition> SiTools() {
    std::vector<si::ToolDefinition> out;
    for (const lc::ChatFmtTool& t : chat_format_test::TwoTools()) {
        si::ToolDefinition d;
        d.name = t.name;
        d.description = t.description;
        d.parameters_json = t.parameters_json;
        out.push_back(std::move(d));
    }
    return out;
}

si::ToolChoice Choice(si::ToolChoiceMode mode, std::string name = {}) {
    si::ToolChoice c;
    c.mode = mode;
    c.function_name = std::move(name);
    return c;
}

const chat_format_test::TemplateCase& TemplateNamed(const char* name) {
    for (const chat_format_test::TemplateCase& tc : chat_format_test::Templates()) {
        if (std::string(tc.name) == name) return tc;
    }
    FAIL("unknown template " << name);
    return chat_format_test::Templates().front();
}

std::string Canonical(const std::string& json_text) {
    auto c = ld::CanonicalizeJsonString(json_text);
    return c.ok() ? c.value() : std::string("<invalid json: ") + json_text + ">";
}

// Everything an adapter delivered downstream.
struct Downstream {
    std::string content;
    std::string reasoning;
    std::map<std::uint32_t, si::ToolCall> calls;
    std::vector<std::uint64_t> indices;
    int chunks_with_logprob_but_no_text = 0;
    int reasoning_only_chunks_with_logprob = 0;
    int content_chunks_with_logprob = 0;
    std::vector<std::string> content_fragments;

    si::TokenCallback Callback() {
        return [this](const si::TokenChunk& c) {
            indices.push_back(c.index);
            content.append(c.text.data(), c.text.size());
            reasoning.append(c.reasoning.data(), c.reasoning.size());
            if (!c.text.empty()) content_fragments.emplace_back(c.text);
            if (c.logprob.has_value()) {
                if (c.text.empty()) ++chunks_with_logprob_but_no_text;
                if (c.text.empty() && !c.reasoning.empty()) ++reasoning_only_chunks_with_logprob;
                if (!c.text.empty()) ++content_chunks_with_logprob;
            }
            for (const si::ToolCallDelta& d : c.tool_call_deltas) {
                si::ToolCall& call = calls[d.index];
                if (!d.id.empty()) call.id = d.id;
                if (!d.name.empty()) call.name = d.name;
                call.arguments_json += d.arguments_delta;
            }
            return true;
        };
    }
};

si::TokenChunk RawChunk(const std::string& text, std::uint64_t index, std::optional<float> logprob = std::nullopt) {
    si::TokenChunk c;
    c.text = text;
    c.index = index;
    c.logprob = logprob;
    return c;
}

// The model-side serialisation of an assistant turn in the template's own format: the history
// render minus the generation-prompt render, end-of-turn markers cut (as test_chat_format_stream).
std::string SerialiseAssistant(lc::LlamaCppBackend& be, const lc::ChatFmtRequest& base_request,
                               const lc::ChatFmtMessage& assistant) {
    lc::ChatFmtPlan base;
    std::unique_ptr<lc::ChatFmtStream> unused;
    REQUIRE(be.PlanChat(base_request, base, unused).ok());
    lc::ChatFmtRequest hist = base_request;
    hist.messages.push_back(assistant);
    hist.add_generation_prompt = false;
    lc::ChatFmtPlan rendered;
    REQUIRE(be.PlanChat(hist, rendered, unused).ok());
    const std::string a = chat_format_test::JoinParts(base);
    std::string b = chat_format_test::JoinParts(rendered);
    REQUIRE_MESSAGE(b.compare(0, a.size(), a) == 0, "history does not extend the generation prompt");
    b = b.substr(a.size());
    for (bool changed = true; changed;) {
        changed = false;
        while (!b.empty() && (b.back() == '\n' || b.back() == ' ')) b.pop_back();
        for (const std::string end : {"<|im_end|>", "</s>", "<|eot_id|>"}) {
            if (b.size() >= end.size() && b.compare(b.size() - end.size(), end.size(), end) == 0) {
                b.resize(b.size() - end.size());
                changed = true;
            }
        }
    }
    return b;
}

}  // namespace

TEST_CASE("chat plan: option strings parse exactly") {
    ld::ChatTemplateEngine e = ld::ChatTemplateEngine::kLegacy;
    CHECK(ld::ParseChatTemplateEngine("auto", e));
    CHECK(e == ld::ChatTemplateEngine::kAuto);
    CHECK(ld::ParseChatTemplateEngine("jinja", e));
    CHECK(e == ld::ChatTemplateEngine::kJinja);
    CHECK(ld::ParseChatTemplateEngine("legacy", e));
    CHECK(e == ld::ChatTemplateEngine::kLegacy);
    CHECK_FALSE(ld::ParseChatTemplateEngine("Jinja", e));
    CHECK_FALSE(ld::ParseChatTemplateEngine("", e));
    CHECK(e == ld::ChatTemplateEngine::kLegacy);  // untouched on failure

    ld::ToolCallFormat f = ld::ToolCallFormat::kAuto;
    CHECK(ld::ParseToolCallFormat("hermes", f));
    CHECK(f == ld::ToolCallFormat::kHermes);
    CHECK(ld::ParseToolCallFormat("auto", f));
    CHECK(f == ld::ToolCallFormat::kAuto);
    CHECK_FALSE(ld::ParseToolCallFormat("json", f));

    ld::ToolGrammarMode g = ld::ToolGrammarMode::kLazy;
    CHECK(ld::ParseToolGrammarMode("forced", g));
    CHECK(ld::ToChatFmtGrammarMode(g) == lc::ChatFmtGrammarMode::kForcedOnly);
    CHECK(ld::ParseToolGrammarMode("off", g));
    CHECK(ld::ToChatFmtGrammarMode(g) == lc::ChatFmtGrammarMode::kOff);
    CHECK(ld::ParseToolGrammarMode("lazy", g));
    CHECK(ld::ToChatFmtGrammarMode(g) == lc::ChatFmtGrammarMode::kLazy);
    CHECK_FALSE(ld::ParseToolGrammarMode("strict", g));
    CHECK(ld::ToString(ld::ChatTemplateEngine::kJinja) == "jinja");
}

TEST_CASE("chat plan: engine decision table (5.3)") {
    lc::ChatTemplateInfo ok;
    ok.available = true;
    ok.has_explicit_template = true;
    lc::ChatTemplateInfo no_template = ok;
    no_template.has_explicit_template = false;
    lc::ChatTemplateInfo failed;
    failed.available = false;
    failed.error = "chat template parse failed (bounded)";

    // auto | ok -> jinja
    CHECK(ld::DecideChatEngine(ld::ChatTemplateEngine::kAuto, &ok).use_jinja);
    CHECK(ld::DecideChatEngine(ld::ChatTemplateEngine::kAuto, &ok).status.ok());
    // auto | failed or no template -> legacy
    CHECK_FALSE(ld::DecideChatEngine(ld::ChatTemplateEngine::kAuto, &failed).use_jinja);
    CHECK(ld::DecideChatEngine(ld::ChatTemplateEngine::kAuto, &failed).status.ok());
    CHECK_FALSE(ld::DecideChatEngine(ld::ChatTemplateEngine::kAuto, &no_template).use_jinja);
    CHECK_FALSE(ld::DecideChatEngine(ld::ChatTemplateEngine::kAuto, nullptr).use_jinja);
    // jinja | failed -> load fails with the bounded error
    const ld::ChatEngineDecision j_failed = ld::DecideChatEngine(ld::ChatTemplateEngine::kJinja, &failed);
    CHECK_FALSE(j_failed.use_jinja);
    CHECK(j_failed.status.code() == si::ErrorCode::invalid_argument);
    CHECK(j_failed.status.message().find("chat template parse failed (bounded)") != std::string::npos);
    CHECK_FALSE(ld::DecideChatEngine(ld::ChatTemplateEngine::kJinja, nullptr).status.ok());
    // jinja | ok (also with no template: upstream renders ChatML) -> jinja
    CHECK(ld::DecideChatEngine(ld::ChatTemplateEngine::kJinja, &ok).use_jinja);
    CHECK(ld::DecideChatEngine(ld::ChatTemplateEngine::kJinja, &no_template).use_jinja);
    // legacy | any -> legacy
    CHECK_FALSE(ld::DecideChatEngine(ld::ChatTemplateEngine::kLegacy, &ok).use_jinja);
    CHECK(ld::DecideChatEngine(ld::ChatTemplateEngine::kLegacy, &failed).status.ok());
}

TEST_CASE("chat plan: legacy-matcher miss falls back to Jinja only for the default engine") {
    lc::ChatTemplateInfo ok;
    ok.available = true;
    ok.has_explicit_template = true;
    lc::ChatTemplateInfo no_template = ok;
    no_template.has_explicit_template = false;
    lc::ChatTemplateInfo failed;
    failed.available = false;

    const auto kLegacy = ld::ChatTemplateEngine::kLegacy;
    // The one case that switches: legacy engine, a template exists, the matcher misses, Jinja parsed it.
    CHECK(ld::ShouldFallBackToJinja(kLegacy, true, false, &ok));
    // The matcher handles the template: behaviour unchanged.
    CHECK_FALSE(ld::ShouldFallBackToJinja(kLegacy, true, true, &ok));
    // No template at all: the generic prompt stays.
    CHECK_FALSE(ld::ShouldFallBackToJinja(kLegacy, false, false, &ok));
    CHECK_FALSE(ld::ShouldFallBackToJinja(kLegacy, true, false, &no_template));
    // The Jinja engine did not initialise (or is not compiled in): no fallback.
    CHECK_FALSE(ld::ShouldFallBackToJinja(kLegacy, true, false, &failed));
    CHECK_FALSE(ld::ShouldFallBackToJinja(kLegacy, true, false, nullptr));
    // auto / jinja decide through DecideChatEngine, never through the fallback.
    CHECK_FALSE(ld::ShouldFallBackToJinja(ld::ChatTemplateEngine::kAuto, true, false, &ok));
    CHECK_FALSE(ld::ShouldFallBackToJinja(ld::ChatTemplateEngine::kJinja, true, false, &ok));
}

TEST_CASE("chat plan: llama.cpp's built-in matcher decides which templates fall back") {
    const std::vector<lc::ChatTurn> turns{lc::ChatTurn{"user", "hi"}};
    std::string out;
    // A built-in name the matcher knows: no fallback needed.
    CHECK(lc::LlamaCppBackend::FormatChat("chatml", turns, true, out).ok());
    // A template shape none of the matcher's heuristics recognise (a new model family).
    const std::string unknown =
        "{% for m in messages %}[[{{ m.role }}]] {{ m.content }}{% endfor %}{% if add_generation_prompt %}[[assistant]]"
        "{% endif %}";
    CHECK_FALSE(lc::LlamaCppBackend::FormatChat(unknown, turns, true, out).ok());

#if defined(SONDER_LLAMACPP_HAS_COMMON_CHAT)
    // With the Jinja engine compiled in, the same unknown template initialises and is selected.
    lc::LlamaCppBackend be;
    lc::LoadOptions opts;
    opts.model_path = std::string(SONDER_LLAMACPP_VOCAB_DIR) + "/ggml-vocab-qwen35.gguf";
    opts.vocab_only = true;
    REQUIRE(be.Load(opts).ok());
    REQUIRE(be.InitChatTemplates(unknown).ok());
    const lc::ChatTemplateInfo info = be.GetChatTemplateInfo();
    CHECK(info.available);
    CHECK(info.has_explicit_template);
    CHECK(ld::ShouldFallBackToJinja(ld::ChatTemplateEngine::kLegacy, true, /*legacy_matches=*/false, &info));
#endif
}

TEST_CASE("chat plan: route table (5.3 tool format, native_tools off keeps the default)") {
    const si::ChatRequest plain = UserRequest();
    si::ChatRequest with_tools = UserRequest();
    with_tools.tools = SiTools();
    si::ChatRequest tools_none = with_tools;
    tools_none.tool_choice = Choice(si::ToolChoiceMode::none);
    si::ChatRequest history = UserRequest();
    si::ChatMessage asst;
    asst.role = "assistant";
    asst.tool_calls = {si::ToolCall{"c1", "get_weather", R"({"location":"Paris"})"}};
    si::ChatMessage tool_res;
    tool_res.role = "tool";
    tool_res.content = "21C";
    history.messages.push_back(asst);
    history.messages.push_back(tool_res);

    CHECK(ld::ToolsActive(with_tools));
    CHECK_FALSE(ld::ToolsActive(tools_none));
    CHECK_FALSE(ld::ToolsActive(plain));
    CHECK(ld::HasToolHistory(history.messages));
    CHECK_FALSE(ld::HasToolHistory(plain.messages));

    ld::ChatRouteInputs in;
    // Defaults (engine legacy, native_tools off): everything legacy, as before PR3.
    for (const si::ChatRequest* r : std::initializer_list<const si::ChatRequest*>{&plain, &with_tools, &tools_none, &history}) {
        CHECK(ld::SelectChatRoute(in, *r) == ld::ChatRoute::kLegacy);
    }
    // native_tools off, jinja engine: only tool-free chats move to the template.
    in.use_jinja = true;
    in.template_supports_tools = true;
    CHECK(ld::SelectChatRoute(in, plain) == ld::ChatRoute::kJinja);
    CHECK(ld::SelectChatRoute(in, with_tools) == ld::ChatRoute::kLegacy);
    CHECK(ld::SelectChatRoute(in, tools_none) == ld::ChatRoute::kLegacy);
    CHECK(ld::SelectChatRoute(in, history) == ld::ChatRoute::kLegacy);

    in.native_tools = true;
    // jinja | tools active | auto + template supports tools -> template-native
    CHECK(ld::SelectChatRoute(in, with_tools) == ld::ChatRoute::kJinja);
    // jinja | tools active | auto + template lacks tools -> sonder-hermes
    in.template_supports_tools = false;
    CHECK(ld::SelectChatRoute(in, with_tools) == ld::ChatRoute::kHermes);
    // any | tools active | hermes -> sonder-hermes
    in.template_supports_tools = true;
    in.tool_call_format = ld::ToolCallFormat::kHermes;
    CHECK(ld::SelectChatRoute(in, with_tools) == ld::ChatRoute::kHermes);
    in.tool_call_format = ld::ToolCallFormat::kAuto;
    // any | no active tools -> no tool format; jinja still parses reasoning
    CHECK(ld::SelectChatRoute(in, plain) == ld::ChatRoute::kJinja);
    CHECK(ld::SelectChatRoute(in, tools_none) == ld::ChatRoute::kJinja);
    CHECK(ld::SelectChatRoute(in, history) == ld::ChatRoute::kJinja);
    // legacy | tools active | any -> sonder-hermes; no active tools -> legacy
    in.use_jinja = false;
    CHECK(ld::SelectChatRoute(in, with_tools) == ld::ChatRoute::kHermes);
    CHECK(ld::SelectChatRoute(in, plain) == ld::ChatRoute::kLegacy);
    CHECK(ld::SelectChatRoute(in, history) == ld::ChatRoute::kLegacy);
    CHECK(ld::ToString(ld::ChatRoute::kHermes) == "sonder-hermes");
}

TEST_CASE("chat plan: request mapping keeps message structure (5.3 step 1)") {
    si::ChatRequest r = UserRequest("Weather?");
    r.messages.insert(r.messages.begin(), si::ChatMessage{"system", "Be brief."});
    si::ChatMessage asst;
    asst.role = "assistant";
    asst.content = "Checking.";
    asst.reasoning_content = "I should call the tool.";
    asst.tool_calls = {si::ToolCall{"call_1", "get_weather", R"({"location":"Paris"})"}};
    si::ChatMessage tool_res;
    tool_res.role = "tool";
    tool_res.content = R"({"temp_c":21})";
    tool_res.tool_call_id = "call_1";
    tool_res.name = "get_weather";
    r.messages.push_back(asst);
    r.messages.push_back(tool_res);
    r.thinking.enable_thinking = false;
    r.thinking.reasoning_effort = "low";
    r.separate_reasoning = true;
    r.parallel_tool_calls = false;

    auto mapped = ld::MapChatRequest(r, nullptr, {}, ld::ToolGrammarMode::kForced);
    REQUIRE(mapped.ok());
    const lc::ChatFmtRequest& p = mapped.value().primary;
    CHECK_FALSE(mapped.value().forced.has_value());
    REQUIRE(p.messages.size() == 4u);
    CHECK(p.messages[0].role == "system");
    CHECK(p.messages[2].role == "assistant");
    // No Hermes flattening: content stays the assistant's text, calls stay structured.
    CHECK(p.messages[2].content == "Checking.");
    CHECK(p.messages[2].content.find("<tool_call>") == std::string::npos);
    CHECK(p.messages[2].reasoning_content == "I should call the tool.");
    REQUIRE(p.messages[2].tool_calls.size() == 1u);
    CHECK(p.messages[2].tool_calls[0].id == "call_1");
    CHECK(p.messages[2].tool_calls[0].name == "get_weather");
    CHECK(p.messages[2].tool_calls[0].arguments_json == R"({"location":"Paris"})");
    // No tool -> user coercion and no <tool_response> wrapping.
    CHECK(p.messages[3].role == "tool");
    CHECK(p.messages[3].content == R"({"temp_c":21})");
    CHECK(p.messages[3].tool_call_id == "call_1");
    CHECK(p.messages[3].tool_name == "get_weather");
    REQUIRE(p.enable_thinking.has_value());
    CHECK_FALSE(*p.enable_thinking);
    CHECK(p.reasoning_effort == "low");
    CHECK(p.extract_reasoning);
    CHECK_FALSE(p.parallel_tool_calls);
    CHECK(p.grammar_mode == lc::ChatFmtGrammarMode::kForcedOnly);
    CHECK(p.tools.empty());
    CHECK(p.json_schema.empty());
    CHECK(lc::ValidateChatFmtRequest(p).ok());

    // Unset thinking options stay unset.
    auto plain = ld::MapChatRequest(UserRequest(), nullptr, {}, ld::ToolGrammarMode::kLazy);
    REQUIRE(plain.ok());
    CHECK_FALSE(plain.value().primary.enable_thinking.has_value());
    CHECK(plain.value().primary.reasoning_effort.empty());
    CHECK_FALSE(plain.value().primary.extract_reasoning);

    // Content overrides (media sentinels) replace the text one per message; a size mismatch fails.
    const std::vector<std::string> contents = {"S", "U", "A", "T"};
    auto overridden = ld::MapChatRequest(r, &contents, {}, ld::ToolGrammarMode::kLazy);
    REQUIRE(overridden.ok());
    CHECK(overridden.value().primary.messages[1].content == "U");
    const std::vector<std::string> short_contents = {"S"};
    CHECK(ld::MapChatRequest(r, &short_contents, {}, ld::ToolGrammarMode::kLazy).status().code() ==
          si::ErrorCode::invalid_argument);
}

TEST_CASE("chat plan: tool_choice mapping, explicit grammar and json_schema (5.3, 5.4)") {
    const std::vector<si::ToolDefinition> tools = SiTools();
    auto map = [&](si::ChatRequest r) {
        auto m = ld::MapChatRequest(r, nullptr, tools, ld::ToolGrammarMode::kLazy);
        REQUIRE_MESSAGE(m.ok(), m.status().message());
        return std::move(m).value();
    };
    si::ChatRequest r = UserRequest();
    r.tools = tools;

    // unset / auto -> kAuto with every tool
    ld::ChatFmtRequestSet s = map(r);
    CHECK(s.primary.tool_choice == lc::ChatFmtToolChoice::kAuto);
    CHECK(s.primary.tools.size() == 2u);
    CHECK(s.primary.tools[0].name == "get_weather");
    CHECK(s.primary.tools[0].parameters_json == tools[0].parameters_json);
    CHECK_FALSE(s.forced.has_value());
    // none -> tools still passed, kNone (prefix stable across turns)
    r.tool_choice = Choice(si::ToolChoiceMode::none);
    s = map(r);
    CHECK(s.primary.tool_choice == lc::ChatFmtToolChoice::kNone);
    CHECK(s.primary.tools.size() == 2u);
    // required -> kRequired
    r.tool_choice = Choice(si::ToolChoiceMode::required);
    s = map(r);
    CHECK(s.primary.tool_choice == lc::ChatFmtToolChoice::kRequired);
    CHECK_FALSE(s.forced.has_value());
    // named function -> P_full (all tools, kAuto) + P_forced (only the named tool, kRequired)
    r.tool_choice = Choice(si::ToolChoiceMode::function, "search_web");
    s = map(r);
    CHECK(s.primary.tool_choice == lc::ChatFmtToolChoice::kAuto);
    CHECK(s.primary.tools.size() == 2u);
    REQUIRE(s.forced.has_value());
    CHECK(s.forced->tool_choice == lc::ChatFmtToolChoice::kRequired);
    REQUIRE(s.forced->tools.size() == 1u);
    CHECK(s.forced->tools[0].name == "search_web");
    CHECK(s.forced->messages.size() == s.primary.messages.size());
    // a named function that is not among the tools is rejected
    r.tool_choice = Choice(si::ToolChoiceMode::function, "not_a_tool");
    CHECK(ld::MapChatRequest(r, nullptr, tools, ld::ToolGrammarMode::kLazy).status().code() ==
          si::ErrorCode::invalid_argument);
    // explicit grammar -> tools rendered with kNone, no forced plan
    r.tool_choice = Choice(si::ToolChoiceMode::required);
    r.grammar = "root ::= \"x\"";
    s = map(r);
    CHECK(s.primary.tool_choice == lc::ChatFmtToolChoice::kNone);
    CHECK(s.primary.tools.size() == 2u);
    CHECK_FALSE(s.forced.has_value());
    r.grammar.clear();

    // json_schema reaches the template only with active tools
    r.tool_choice.reset();
    r.response_format_type = "json_schema";
    r.response_format_schema = R"({"type":"object","properties":{"a":{"type":"string"}}})";
    s = map(r);
    CHECK(s.primary.json_schema == *r.response_format_schema);
    r.response_format_type = "json_object";
    s = map(r);
    CHECK(s.primary.json_schema == R"({"type":"object"})");
    r.tool_choice = Choice(si::ToolChoiceMode::none);
    s = map(r);
    CHECK(s.primary.json_schema.empty());
    si::ChatRequest no_tools = UserRequest();
    no_tools.response_format_type = "json_schema";
    no_tools.response_format_schema = R"({"type":"object"})";
    auto nt = ld::MapChatRequest(no_tools, nullptr, {}, ld::ToolGrammarMode::kLazy);
    REQUIRE(nt.ok());
    CHECK(nt.value().primary.json_schema.empty());
}

TEST_CASE("chat plan: grammar ownership table (5.4)") {
    si::ChatRequest r = UserRequest();
    lc::ChatFmtPlan no_grammar;
    lc::ChatFmtPlan tool_grammar;
    tool_grammar.grammar = "root ::= \"<tool_call>\"";
    tool_grammar.grammar_lazy = true;

    // no active tools, no response_format, no grammar: nobody builds a grammar
    ld::ChatGrammarChoice c = ld::ChooseChatGrammar(r, no_grammar);
    CHECK_FALSE(c.use_plan_grammar);
    CHECK_FALSE(c.clear_llguidance_schema);
    // response_format, no active tools: SI as today (llguidance kept)
    r.response_format_type = "json_schema";
    r.response_format_schema = R"({"type":"object"})";
    c = ld::ChooseChatGrammar(r, no_grammar);
    CHECK_FALSE(c.use_plan_grammar);
    CHECK_FALSE(c.clear_llguidance_schema);
    // active tools (auto / required / named): the template handler's grammar
    r.tools = SiTools();
    c = ld::ChooseChatGrammar(r, tool_grammar);
    CHECK(c.use_plan_grammar);
    CHECK(c.clear_llguidance_schema);  // active tools + response_format: SI's schema not applied
    // active tools with the plan's grammar dropped (tool_grammar forced/off): no grammar at all
    c = ld::ChooseChatGrammar(r, no_grammar);
    CHECK_FALSE(c.use_plan_grammar);
    CHECK(c.clear_llguidance_schema);
    // explicit grammar, with or without tools: the caller's
    r.grammar = "root ::= \"x\"";
    c = ld::ChooseChatGrammar(r, tool_grammar);
    CHECK_FALSE(c.use_plan_grammar);
    CHECK_FALSE(c.clear_llguidance_schema);
    r.tools.clear();
    c = ld::ChooseChatGrammar(r, tool_grammar);
    CHECK_FALSE(c.use_plan_grammar);
}

TEST_CASE("chat plan: named-function prompt parts, think budget syntax, stops and call ids") {
    lc::ChatFmtPlan full;
    full.parts = {{"FULL", false}};
    full.generation_prompt = "<|im_start|>assistant\n<think>\n";
    lc::ChatFmtPlan forced;
    forced.parts = {{"FORCED", false}};
    forced.generation_prompt = full.generation_prompt;
    CHECK(&ld::SelectNamedPromptParts(full, forced) == &full.parts);
    forced.generation_prompt = "<|im_start|>assistant\n";
    CHECK(&ld::SelectNamedPromptParts(full, forced) == &forced.parts);

    const std::vector<lc::ChatFmtPromptPart> parts = {{"<|im_start|>user\n", false}, {"hi", true}};
    const std::vector<si::ChatPromptSegment> segs = ld::SegmentsFromPlanParts(parts);
    REQUIRE(segs.size() == 2u);
    CHECK(segs[0].parse_special);
    CHECK_FALSE(segs[1].parse_special);
    CHECK(segs[1].text == "hi");

    lc::ChatFmtPlan think;
    think.thinking_start_tag = "<think>";
    think.thinking_end_tags = {"\n</think>", "</think>"};
    CHECK(ld::PlanSupportsThinkBudget(think));
    think.thinking_end_tags = {"<|end|>"};
    CHECK_FALSE(ld::PlanSupportsThinkBudget(think));
    lc::ChatFmtPlan harmony;
    harmony.thinking_start_tag = "<|channel|>analysis<|message|>";
    harmony.thinking_end_tags = {"</think>"};
    CHECK_FALSE(ld::PlanSupportsThinkBudget(harmony));
    CHECK_FALSE(ld::PlanSupportsThinkBudget(lc::ChatFmtPlan{}));

    CHECK(ld::MergeStopSequences({"STOP"}, {"<|im_end|>", "STOP", ""}) ==
          std::vector<std::string>{"STOP", "<|im_end|>"});
    CHECK(ld::MergeStopSequences({}, {}).empty());

    CHECK(ld::MakeToolCallId("req-1", 0) == "call_req-1_0");
    CHECK(ld::MakeToolCallId("", 3) == "call_3");

    CHECK(ld::IsValidUtf8("plain ascii"));
    CHECK(ld::IsValidUtf8("\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x80"));
    CHECK_FALSE(ld::IsValidUtf8("\xC3"));              // truncated
    CHECK_FALSE(ld::IsValidUtf8("\xC0\xAF"));          // overlong
    CHECK_FALSE(ld::IsValidUtf8("\xED\xA0\x80"));      // surrogate
    CHECK_FALSE(ld::IsValidUtf8("\xF4\x90\x80\x80"));  // above U+10FFFF
    CHECK_FALSE(ld::IsValidUtf8("\xFF"));
}

// The reasoning budget on a template plan: a forced (non-lazy) plan grammar keeps the budget when it
// accepts the plan prefill followed by the closer (llama.cpp v1.1.1 made the qwen3-coder handler's
// tool_choice=auto plans non-lazy, so dropping it there dropped the budget on every auto-tool
// request). The plan below carries that handler's end tags, "<tool_call>" included: the decision
// itself ignores them, SetUpPlanReasoningBudget (next cases) turns them into the gate's end tags.
// The real grammar is exercised in test_chat_format_golden.cpp.
TEST_CASE("chat plan: reasoning budget mode on lazy, forced and non-think plans") {
    lc::ChatFmtPlan plan;
    plan.thinking_start_tag = "<think>";
    plan.thinking_end_tags = {"\n</think>", "</think>", "<tool_call>"};
    plan.grammar = "root ::= \"x\"";
    plan.grammar_prefill = {1, 2, 3};
    const std::vector<lc::Token> closer = {7, 8};

    std::vector<std::vector<lc::Token>> seen;
    const auto accept = [&seen](const std::vector<lc::Token>& t) {
        seen.push_back(t);
        return true;
    };
    const auto reject = [&seen](const std::vector<lc::Token>& t) {
        seen.push_back(t);
        return false;
    };

    // Forced plan grammar: the grammar is asked once, with prefill + closer.
    CHECK(ld::DecidePlanReasoningBudget(plan, true, closer, accept) == ld::PlanBudgetMode::kEnforceThroughGrammar);
    REQUIRE(seen.size() == 1u);
    CHECK(seen[0] == std::vector<lc::Token>{1, 2, 3, 7, 8});
    // A grammar that rejects the closer cannot carry the budget: dropped (the caller counts it).
    CHECK(ld::DecidePlanReasoningBudget(plan, true, closer, reject) == ld::PlanBudgetMode::kDrop);
    CHECK(ld::DecidePlanReasoningBudget(plan, true, closer, {}) == ld::PlanBudgetMode::kDrop);

    // Plan grammar unused (caller grammar or none) or lazy: prompt-side closer only, grammar not asked.
    seen.clear();
    CHECK(ld::DecidePlanReasoningBudget(plan, false, closer, accept) == ld::PlanBudgetMode::kEnforce);
    lc::ChatFmtPlan lazy = plan;
    lazy.grammar_lazy = true;
    lazy.grammar_prefill.clear();
    CHECK(ld::DecidePlanReasoningBudget(lazy, true, closer, accept) == ld::PlanBudgetMode::kEnforce);
    CHECK(seen.empty());

    // Reasoning syntax other than <think>/</think>: dropped whatever the grammar.
    lc::ChatFmtPlan harmony = plan;
    harmony.thinking_start_tag = "<|channel|>analysis<|message|>";
    CHECK(ld::DecidePlanReasoningBudget(harmony, true, closer, accept) == ld::PlanBudgetMode::kDrop);
    CHECK(ld::DecidePlanReasoningBudget(harmony, false, closer, accept) == ld::PlanBudgetMode::kDrop);
    CHECK(seen.empty());

    const std::vector<lc::Token> tail = {9, 10};
    CHECK(ld::CarryGrammarPrefill({1, 2}, tail) == std::vector<lc::Token>{1, 2, 9, 10});
    CHECK(ld::CarryGrammarPrefill({}, tail) == tail);
    CHECK(ld::CarryGrammarPrefill({1}, {}) == std::vector<lc::Token>{1});
}

namespace {

// Fake tokenizer for the budget setup: with parse_special the known special texts are one id each
// ("</think>" 900, "<tool_call>" 901, "<|im_end|>" 902); every other byte is its own id. Counts
// calls. `fail` makes every call fail.
struct FakeBudgetRuntime {
    int tokenize_calls = 0;
    int accept_calls = 0;
    bool accept = true;
    bool fail = false;
    std::vector<std::vector<lc::Token>> accepted;

    ld::PlanBudgetHooks hooks() {
        ld::PlanBudgetHooks h;
        h.tokenize = [this](std::string_view text, bool parse_special, std::vector<lc::Token>& out) {
            ++tokenize_calls;
            out.clear();
            if (fail) return si::Status(si::ErrorCode::invalid_argument, "tokenize failed");
            static const std::pair<std::string_view, lc::Token> kSpecial[] = {
                {"</think>", 900}, {"<tool_call>", 901}, {"<|im_end|>", 902}};
            std::size_t i = 0;
            while (i < text.size()) {
                bool matched = false;
                if (parse_special) {
                    for (const auto& [tag, id] : kSpecial) {
                        if (text.substr(i, tag.size()) == tag) {
                            out.push_back(id);
                            i += tag.size();
                            matched = true;
                            break;
                        }
                    }
                }
                if (!matched) out.push_back(static_cast<unsigned char>(text[i++]));
            }
            return si::Status::success();
        };
        h.grammar_accepts = [this](const std::vector<lc::Token>& t) {
            ++accept_calls;
            accepted.push_back(t);
            return accept;
        };
        return h;
    }
};

lc::ChatFmtPlan ForcedToolPlan() {
    lc::ChatFmtPlan plan;
    plan.thinking_start_tag = "<think>";
    plan.thinking_end_tags = {"\n</think>", "</think>", "<tool_call>"};
    plan.grammar = "root ::= \"x\"";
    plan.grammar_prefill = {1, 2, 3};
    return plan;
}

}  // namespace

TEST_CASE("chat plan: budget setup rejects a message with </think> before anything else") {
    for (const bool think_plan : {true, false}) {
        CAPTURE(think_plan);
        lc::ChatFmtPlan plan = ForcedToolPlan();
        if (!think_plan) plan.thinking_start_tag = "<|channel|>analysis<|message|>";  // budget would be dropped
        FakeBudgetRuntime rt;
        const ld::PlanBudgetSetup setup = ld::SetUpPlanReasoningBudget(plan, true, "stop </think> now", rt.hooks());
        CHECK(setup.status.code() == si::ErrorCode::invalid_argument);
        CHECK(setup.mode == ld::PlanBudgetMode::kDrop);
        CHECK(setup.closer.empty());
        CHECK(setup.end_tags.texts.empty());
        CHECK(setup.end_tags.token_ids.empty());
        CHECK(rt.tokenize_calls == 0);
        CHECK(rt.accept_calls == 0);
    }
}

TEST_CASE("chat plan: budget setup on a forced grammar that accepts the closer stops at <tool_call>") {
    FakeBudgetRuntime rt;
    const ld::PlanBudgetSetup setup = ld::SetUpPlanReasoningBudget(ForcedToolPlan(), true, "", rt.hooks());
    REQUIRE(setup.status.ok());
    CHECK(setup.mode == ld::PlanBudgetMode::kEnforceThroughGrammar);
    const std::vector<lc::Token> closer{'\n', 900, '\n', '\n'};  // "\n</think>\n\n", parse_special
    CHECK(setup.closer == closer);
    CHECK(setup.end_tags.texts == std::vector<std::string>{"<tool_call>"});
    CHECK(setup.end_tags.token_ids == std::vector<std::int32_t>{900, 901});
    REQUIRE(rt.accept_calls == 1);
    CHECK(rt.accepted[0] == std::vector<lc::Token>{1, 2, 3, '\n', 900, '\n', '\n'});

    // The message segment is untrusted text: tokenized without special parsing.
    FakeBudgetRuntime rt2;
    const ld::PlanBudgetSetup with_msg =
        ld::SetUpPlanReasoningBudget(ForcedToolPlan(), true, "<tool_call>", rt2.hooks());
    REQUIRE(with_msg.status.ok());
    REQUIRE(with_msg.closer.size() == 1u + 11u + 4u);
    CHECK(with_msg.closer[1] == '<');  // not 901
}

TEST_CASE("chat plan: budget setup drops on rejection, keeps lazy plans prompt-only, propagates tokenizer errors") {
    {
        FakeBudgetRuntime rt;
        rt.accept = false;
        const ld::PlanBudgetSetup setup = ld::SetUpPlanReasoningBudget(ForcedToolPlan(), true, "", rt.hooks());
        REQUIRE(setup.status.ok());
        CHECK(setup.mode == ld::PlanBudgetMode::kDrop);
        CHECK(setup.closer.empty());
        CHECK(setup.end_tags.texts.empty());
        CHECK(setup.end_tags.token_ids.empty());
        CHECK(rt.accept_calls == 1);
    }
    {
        lc::ChatFmtPlan lazy = ForcedToolPlan();
        lazy.grammar_lazy = true;
        lazy.grammar_prefill.clear();
        FakeBudgetRuntime rt;
        const ld::PlanBudgetSetup setup = ld::SetUpPlanReasoningBudget(lazy, true, "", rt.hooks());
        REQUIRE(setup.status.ok());
        CHECK(setup.mode == ld::PlanBudgetMode::kEnforce);
        CHECK(setup.closer.empty());
        CHECK(setup.end_tags.texts.empty());  // "</think>" only, as before
        CHECK(setup.end_tags.token_ids.empty());
        CHECK(rt.tokenize_calls == 0);
        CHECK(rt.accept_calls == 0);
        // Plan grammar unused (caller grammar): the same.
        const ld::PlanBudgetSetup unused = ld::SetUpPlanReasoningBudget(ForcedToolPlan(), false, "", rt.hooks());
        CHECK(unused.mode == ld::PlanBudgetMode::kEnforce);
        CHECK(unused.end_tags.texts.empty());
        CHECK(rt.tokenize_calls == 0);
        CHECK(rt.accept_calls == 0);
    }
    {
        FakeBudgetRuntime rt;
        rt.fail = true;
        const ld::PlanBudgetSetup setup = ld::SetUpPlanReasoningBudget(ForcedToolPlan(), true, "", rt.hooks());
        CHECK(setup.status.code() == si::ErrorCode::invalid_argument);
        CHECK(setup.status.message() == "tokenize failed");
        CHECK(setup.closer.empty());
        CHECK(rt.accept_calls == 0);
    }
}

TEST_CASE("chat plan: PlanBudgetEndTags splits text and single-token end tags") {
    lc::ChatFmtPlan plan;
    plan.thinking_end_tags = {"\n</think>", "</think>", "<tool_call>", "", "<tool_call>"};
    FakeBudgetRuntime rt;
    const ld::BudgetEndTags tags = ld::PlanBudgetEndTags(plan, rt.hooks());
    CHECK(tags.texts == std::vector<std::string>{"<tool_call>"});      // "</think>" ones: the splitter's
    CHECK(tags.token_ids == std::vector<std::int32_t>{900, 901});      // "\n</think>" is two tokens
    CHECK(rt.tokenize_calls == 4);                                    // the empty tag is skipped

    // A tokenizer failure only loses the id channel.
    FakeBudgetRuntime failing;
    failing.fail = true;
    const ld::BudgetEndTags text_only = ld::PlanBudgetEndTags(plan, failing.hooks());
    CHECK(text_only.texts == std::vector<std::string>{"<tool_call>"});
    CHECK(text_only.token_ids.empty());

    CHECK(ld::PlanBudgetEndTags(lc::ChatFmtPlan{}, rt.hooks()).texts.empty());
}

TEST_CASE("chat plan: PlanBudgetResumePrefill clears, carries or rejects the resume prefill") {
    const std::vector<lc::Token> continuation{40, 41, 7, 8};  // re-fed reasoning + closer
    int calls = 0;
    std::vector<lc::Token> seen;
    const auto accept = [&](const std::vector<lc::Token>& t) {
        ++calls;
        seen = t;
        return true;
    };
    const auto reject = [&](const std::vector<lc::Token>& t) {
        ++calls;
        seen = t;
        return false;
    };

    // Not through the grammar: no prefill, the grammar is not asked.
    const ld::BudgetResumePrefill cleared = ld::PlanBudgetResumePrefill(false, {1, 2, 3}, continuation, accept);
    CHECK(cleared.outcome == ld::BudgetResumeOutcome::kCleared);
    CHECK(cleared.prefill.empty());
    CHECK(calls == 0);

    const ld::BudgetResumePrefill carried = ld::PlanBudgetResumePrefill(true, {1, 2, 3}, continuation, accept);
    CHECK(carried.outcome == ld::BudgetResumeOutcome::kCarried);
    CHECK(carried.prefill == std::vector<lc::Token>{1, 2, 3, 40, 41, 7, 8});
    CHECK(seen == carried.prefill);
    CHECK(calls == 1);

    // Budget 0 then a re-opened block: the phase-1 prefill already ends with the closer.
    const ld::BudgetResumePrefill after_zero =
        ld::PlanBudgetResumePrefill(true, {1, 2, 3, 7, 8}, continuation, accept);
    CHECK(after_zero.outcome == ld::BudgetResumeOutcome::kCarried);
    CHECK(after_zero.prefill == std::vector<lc::Token>{1, 2, 3, 7, 8, 40, 41, 7, 8});

    const ld::BudgetResumePrefill rejected = ld::PlanBudgetResumePrefill(true, {1, 2, 3}, continuation, reject);
    CHECK(rejected.outcome == ld::BudgetResumeOutcome::kRejected);
    CHECK(rejected.prefill.empty());
    CHECK(seen == std::vector<lc::Token>{1, 2, 3, 40, 41, 7, 8});

    const ld::BudgetResumePrefill no_check = ld::PlanBudgetResumePrefill(true, {1, 2, 3}, continuation, {});
    CHECK(no_check.outcome == ld::BudgetResumeOutcome::kRejected);
    CHECK(no_check.prefill.empty());
}

TEST_CASE("chat plan: the sonder-hermes prompt is byte-identical to the server's injection") {
    const std::vector<si::ToolDefinition> tools = SiTools();
    const std::optional<si::ToolChoice> choice = Choice(si::ToolChoiceMode::required);
    const std::string tool_prompt = si::server::detail::format_tools_system_prompt(tools, choice, false);
    REQUIRE_FALSE(tool_prompt.empty());

    // Leading system message: appended after a blank line (chat_handler.cpp's rule).
    std::vector<si::ChatMessage> with_system = {si::ChatMessage{"system", "Be brief."},
                                                si::ChatMessage{"user", "Weather?"}};
    std::vector<si::ChatMessage> got = ld::InjectHermesToolPrompt(with_system, tools, choice, false);
    REQUIRE(got.size() == 2u);
    CHECK(got[0].role == "system");
    CHECK(got[0].content == "Be brief.\n\n" + tool_prompt);
    CHECK(got[1].content == "Weather?");

    // No system message: a new one goes first.
    std::vector<si::ChatMessage> no_system = {si::ChatMessage{"user", "Weather?"}};
    got = ld::InjectHermesToolPrompt(no_system, tools, choice, false);
    REQUIRE(got.size() == 2u);
    CHECK(got[0].role == "system");
    CHECK(got[0].content == tool_prompt);
    CHECK(got[1].role == "user");

    // A system message with ordered parts gets the prompt in both content and parts, as the
    // handler's append_chat_message_text does.
    si::ChatMessage parts_system{"system", "A"};
    parts_system.parts = {si::TextContentPart{"A"}};
    got = ld::InjectHermesToolPrompt({parts_system, si::ChatMessage{"user", "x"}}, tools, choice, false);
    CHECK(si::message_text_content(got[0]) == "A\n\n" + tool_prompt);
}

TEST_CASE("chat plan: Hermes adapter turns <tool_call> JSON into tool deltas") {
    Downstream down;
    ld::HermesChunkAdapter adapter("r1", /*allow_parallel=*/true, down.Callback());
    si::TokenChunk thinking;
    thinking.reasoning = "plan";
    CHECK(adapter.OnChunk(thinking));
    const std::string out = R"(Sure.<tool_call>{"name":"get_weather","arguments":{"city":"NYC"}}</tool_call>)";
    for (std::size_t i = 0; i < out.size(); i += 5) {
        const std::string piece = out.substr(i, 5);
        CHECK(adapter.OnChunk(RawChunk(piece, i, -0.25f)));
    }
    CHECK(adapter.Flush());
    CHECK(down.reasoning == "plan");
    CHECK(down.content == "Sure.");
    REQUIRE(down.calls.size() == 1u);
    CHECK(down.calls[0].id == "call_r1_0");
    CHECK(down.calls[0].name == "get_weather");
    CHECK(Canonical(down.calls[0].arguments_json) == Canonical(R"({"city":"NYC"})"));
    CHECK(adapter.saw_tool_call());
    CHECK(down.chunks_with_logprob_but_no_text == 0);
    for (std::size_t i = 0; i < down.indices.size(); ++i) CHECK(down.indices[i] == i);
    CHECK(adapter.chunks() == down.indices.size());
}

#if defined(SONDER_LLAMACPP_HAS_COMMON_CHAT)

TEST_CASE("chat plan: template stream adapter splits reasoning from content, logprobs ride on content only") {
    lc::LlamaCppBackend be;
    std::string src;
    const std::string err = chat_format_test::LoadCase(TemplateNamed("sonder-reasoning-standin"), be, src);
    REQUIRE_MESSAGE(err.empty(), err);
    lc::ChatFmtRequest req;
    req.messages = {{"user", "Hello", "", {}, "", ""}};
    req.extract_reasoning = true;
    lc::ChatFmtPlan plan;
    std::unique_ptr<lc::ChatFmtStream> stream;
    REQUIRE(be.PlanChat(req, plan, stream).ok());

    Downstream down;
    ld::ChatStreamChunkAdapter adapter(std::move(stream), "req-7", down.Callback());
    std::uint64_t i = 0;
    for (const std::string piece : {"reasoning ", "text</th", "ink>\n\nans", "wer"}) {
        CHECK(adapter.OnChunk(RawChunk(piece, i++, -0.5f)));
    }
    CHECK(adapter.Finish());
    CHECK(down.reasoning == "reasoning text");
    CHECK(down.content == "answer");
    CHECK(down.calls.empty());
    CHECK_FALSE(adapter.saw_tool_call());
    CHECK_FALSE(adapter.parse_fallback());
    CHECK(down.reasoning_only_chunks_with_logprob == 0);
    CHECK(down.chunks_with_logprob_but_no_text == 0);
    for (std::size_t k = 0; k < down.indices.size(); ++k) CHECK(down.indices[k] == k);
    for (const std::string& frag : down.content_fragments) CHECK(frag.find("think>") == std::string::npos);
    // Finish is final.
    CHECK(adapter.Finish());
}

TEST_CASE("chat plan: template stream adapter delivers a template-native tool call with an assigned id") {
    lc::LlamaCppBackend be;
    std::string src;
    const std::string err = chat_format_test::LoadCase(TemplateNamed("sonder-reasoning-standin"), be, src);
    REQUIRE_MESSAGE(err.empty(), err);
    lc::ChatFmtRequest req;
    req.messages = {{"user", "Weather in Paris?", "", {}, "", ""}};
    req.tools = chat_format_test::TwoTools();
    req.extract_reasoning = true;
    lc::ChatFmtMessage assistant;
    assistant.role = "assistant";
    assistant.tool_calls = {{"", "get_weather", R"({"location":"Paris"})"}};
    const std::string output = SerialiseAssistant(be, req, assistant);
    REQUIRE(output.find("get_weather") != std::string::npos);

    lc::ChatFmtPlan plan;
    std::unique_ptr<lc::ChatFmtStream> stream;
    REQUIRE(be.PlanChat(req, plan, stream).ok());
    Downstream down;
    ld::ChatStreamChunkAdapter adapter(std::move(stream), "req-7", down.Callback());
    for (std::size_t k = 0; k < output.size(); k += 7) CHECK(adapter.OnChunk(RawChunk(output.substr(k, 7), k)));
    CHECK(adapter.Finish());
    CHECK_FALSE(adapter.parse_fallback());
    CHECK(adapter.saw_tool_call());
    REQUIRE(down.calls.size() == 1u);
    CHECK(down.calls[0].name == "get_weather");
    CHECK(down.calls[0].id == "call_req-7_0");
    CHECK(Canonical(down.calls[0].arguments_json) == Canonical(R"({"location":"Paris"})"));
    for (const std::string& frag : down.content_fragments) {
        CHECK(frag.find("<tool_call>") == std::string::npos);
        CHECK(frag.find("<function=") == std::string::npos);
    }
}

TEST_CASE("chat plan: a template parse failure delivers the raw output as content, never drops it") {
    // Mistral-Small-3.2 is the pinned upstream parser defect of section 11.1: the autoparser rejects
    // the template's own call serialisation, so the complete parse fails and no call is parsed.
    lc::LlamaCppBackend be;
    std::string src;
    const std::string err = chat_format_test::LoadCase(TemplateNamed("mistral-small-3.2"), be, src);
    REQUIRE_MESSAGE(err.empty(), err);
    lc::ChatFmtRequest req;
    req.messages = {{"user", "Tell me about Paris.", "", {}, "", ""}};
    req.tools = chat_format_test::TwoTools();
    req.extract_reasoning = true;
    lc::ChatFmtMessage assistant;
    assistant.role = "assistant";
    assistant.tool_calls = {{"abc123def", "get_weather", R"({"location":"Paris","unit":"celsius"})"}};
    const std::string output = SerialiseAssistant(be, req, assistant);

    lc::ChatFmtPlan plan;
    std::unique_ptr<lc::ChatFmtStream> stream;
    REQUIRE(be.PlanChat(req, plan, stream).ok());
    Downstream down;
    ld::ChatStreamChunkAdapter adapter(std::move(stream), "req-7", down.Callback());
    CHECK(adapter.OnChunk(RawChunk(output, 0)));
    CHECK(adapter.Finish());
    CHECK(adapter.parse_fallback());
    CHECK_FALSE(adapter.stream_loss());
    CHECK(down.calls.empty());
    CHECK(down.content == output);
}

TEST_CASE("chat plan: BuildJinjaChatPrompt keeps media sentinels in input parts and the named-function plan") {
    lc::LlamaCppBackend be;
    std::string src;
    const std::string err = chat_format_test::LoadCase(TemplateNamed("qwen3.5-4b"), be, src);
    REQUIRE_MESSAGE(err.empty(), err);
    const ld::PlanChatFn plan_chat = [&be](const lc::ChatFmtRequest& r, lc::ChatFmtPlan& p,
                                           std::unique_ptr<lc::ChatFmtStream>& s) { return be.PlanChat(r, p, s); };

    // Multimodal: one image between two text parts.
    const std::vector<std::uint8_t> img = {0x89, 0x50, 0x4E, 0x47, 0x01};
    si::ChatRequest mm;
    si::ChatMessage msg;
    msg.role = "user";
    msg.parts = {si::TextContentPart{"look "}, si::ImageContentPart{si::MediaContent{"image/png", img}},
                 si::TextContentPart{" here"}};
    mm.messages.push_back(msg);
    ld::JinjaChatPrompt p = ld::BuildJinjaChatPrompt(mm, {}, ld::ToolGrammarMode::kLazy, plan_chat);
    REQUIRE_MESSAGE(p.status.ok(), p.status.message());
    REQUIRE(p.media_blobs.size() == 1u);
    CHECK(p.media_blobs[0] == img);
    int images = 0;
    for (const auto& part : p.media_prompt_parts) {
        if (part.media_index.has_value()) {
            ++images;
            CHECK_FALSE(part.parse_special);
            continue;
        }
        CHECK(part.text.find("SNDRMM") == std::string::npos);
        if (part.text.find("look") != std::string::npos || part.text.find("here") != std::string::npos) {
            CHECK_FALSE(part.parse_special);
        }
    }
    CHECK(images == 1);

    // Named function: the stream and grammar come from the forced plan (one tool, required).
    si::ChatRequest named = UserRequest("Search for Paris news.");
    named.tools = SiTools();
    named.tool_choice = Choice(si::ToolChoiceMode::function, "search_web");
    ld::JinjaChatPrompt np = ld::BuildJinjaChatPrompt(named, named.tools, ld::ToolGrammarMode::kLazy, plan_chat);
    REQUIRE_MESSAGE(np.status.ok(), np.status.message());
    CHECK_FALSE(np.plan.grammar.empty());
    CHECK_FALSE(np.plan.grammar_lazy);
    CHECK_FALSE(np.plan.grammar_prefill.empty());
    CHECK(np.stream != nullptr);
    // The prompt keeps every tool (prefix stable across turns) when the two plans open the turn the
    // same way, which they do for this template (golden result U5).
    std::string prompt;
    for (const auto& s : np.segments) prompt += s.text;
    CHECK(prompt.find("get_weather") != std::string::npos);
    CHECK(prompt.find("search_web") != std::string::npos);

    // A template failure is reported as plan_failed (the caller falls back); a malformed request is not.
    si::ChatRequest bad = UserRequest();
    bad.tools = SiTools();
    bad.tool_choice = Choice(si::ToolChoiceMode::function, "nope");
    ld::JinjaChatPrompt bp = ld::BuildJinjaChatPrompt(bad, bad.tools, ld::ToolGrammarMode::kLazy, plan_chat);
    CHECK(bp.status.code() == si::ErrorCode::invalid_argument);
    CHECK_FALSE(bp.plan_failed);
    const ld::PlanChatFn failing = [](const lc::ChatFmtRequest&, lc::ChatFmtPlan&, std::unique_ptr<lc::ChatFmtStream>&) {
        return lc::Status::Error(lc::ErrorCode::kInvalidArgument, "template raised");
    };
    ld::JinjaChatPrompt fp = ld::BuildJinjaChatPrompt(UserRequest(), {}, ld::ToolGrammarMode::kLazy, failing);
    CHECK(fp.plan_failed);
    CHECK(fp.status.code() == si::ErrorCode::invalid_argument);
}

TEST_CASE("chat plan: BuildJinjaChatPrompt multimodal sentinel avoids tools, reasoning_content, and fixed seed (M08-04)") {
    lc::LlamaCppBackend be;
    std::string src;
    const std::string err = chat_format_test::LoadCase(TemplateNamed("qwen3.5-4b"), be, src);
    REQUIRE_MESSAGE(err.empty(), err);
    const ld::PlanChatFn plan_chat = [&be](const lc::ChatFmtRequest& r, lc::ChatFmtPlan& p,
                                           std::unique_ptr<lc::ChatFmtStream>& s) { return be.PlanChat(r, p, s); };

    const std::string legacy_first_sentinel = "SNDRMM51a7c9e2f03b8d11M_0_END";
    const std::vector<std::uint8_t> img = {0x89, 0x50, 0x4E, 0x47, 0x01};

    // 1. Real Jinja template with legacy deterministic sentinel inside tools description & schema.
    {
        si::ChatRequest mm;
        si::ChatMessage msg;
        msg.role = "user";
        msg.parts = {si::TextContentPart{"describe "}, si::ImageContentPart{si::MediaContent{"image/png", img}}};
        mm.messages.push_back(std::move(msg));

        si::ToolDefinition tool;
        tool.name = "lookup";
        tool.description = "Mentions " + legacy_first_sentinel + " in description";
        tool.parameters_json = R"({"type":"object","properties":{"q":{"type":"string","description":")" +
                               legacy_first_sentinel + R"("}}})";
        mm.tools.push_back(std::move(tool));

        ld::JinjaChatPrompt p = ld::BuildJinjaChatPrompt(mm, mm.tools, ld::ToolGrammarMode::kLazy, plan_chat);
        REQUIRE_MESSAGE(p.status.ok(), p.status.message());
        REQUIRE(p.media_blobs.size() == 1u);
        int images = 0;
        std::string all_text;
        for (const auto& part : p.media_prompt_parts) {
            if (part.media_index.has_value()) {
                ++images;
            } else {
                all_text += part.text;
            }
        }
        CHECK(images == 1);
        CHECK(all_text.find(legacy_first_sentinel) != std::string::npos);
    }

    // 2. Template rendering assistant reasoning_content and tool fields as is_input=true must not collide.
    {
        const ld::PlanChatFn echo_all_inputs = [](const lc::ChatFmtRequest& r, lc::ChatFmtPlan& p,
                                                  std::unique_ptr<lc::ChatFmtStream>&) {
            p.parts.clear();
            for (const auto& t : r.tools) {
                p.parts.push_back(lc::ChatFmtPromptPart{"<tool>", /*is_input=*/false});
                p.parts.push_back(lc::ChatFmtPromptPart{t.name + ":" + t.description + ":" + t.parameters_json,
                                                        /*is_input=*/true});
                p.parts.push_back(lc::ChatFmtPromptPart{"</tool>", /*is_input=*/false});
            }
            for (const auto& m : r.messages) {
                if (!m.reasoning_content.empty()) {
                    p.parts.push_back(lc::ChatFmtPromptPart{"<think>", /*is_input=*/false});
                    p.parts.push_back(lc::ChatFmtPromptPart{m.reasoning_content, /*is_input=*/true});
                    p.parts.push_back(lc::ChatFmtPromptPart{"</think>", /*is_input=*/false});
                }
                p.parts.push_back(lc::ChatFmtPromptPart{m.content, /*is_input=*/true});
            }
            return lc::Status::Ok();
        };

        si::ChatRequest mm;
        si::ChatMessage u0;
        u0.role = "user";
        u0.content = "first";
        si::ChatMessage a0;
        a0.role = "assistant";
        a0.content = "answer";
        a0.reasoning_content = "thought " + legacy_first_sentinel + " end";
        si::ChatMessage u1;
        u1.role = "user";
        u1.parts = {si::TextContentPart{"see "}, si::ImageContentPart{si::MediaContent{"image/png", img}}};
        mm.messages = {std::move(u0), std::move(a0), std::move(u1)};

        si::ToolDefinition tool;
        tool.name = "tool_" + legacy_first_sentinel;
        tool.description = "desc_" + legacy_first_sentinel;
        tool.parameters_json = R"({"type":"object","title":")" + legacy_first_sentinel + R"("})";
        mm.tools.push_back(std::move(tool));

        ld::JinjaChatPrompt p = ld::BuildJinjaChatPrompt(mm, mm.tools, ld::ToolGrammarMode::kLazy, echo_all_inputs);
        REQUIRE_MESSAGE(p.status.ok(), p.status.message());
        int images = 0;
        for (const auto& part : p.media_prompt_parts) {
            if (part.media_index.has_value()) ++images;
        }
        CHECK(images == 1);
    }

    // 3. Sentinel prefix must be unpredictable (not the fixed legacy constant, and distinct across calls).
    {
        std::vector<si::ChatMessage> msgs(1);
        msgs[0].role = "user";
        msgs[0].content = "hello";
        const std::string p1 = ld::ChooseChatMediaSentinelPrefix(msgs);
        const std::string p2 = ld::ChooseChatMediaSentinelPrefix(msgs);
        CHECK(p1 != "SNDRMM51a7c9e2f03b8d11M");
        CHECK(p1 != p2);
    }

    // 4. Forced-seed collision check proves reasoning_content and all tool fields are actively scanned.
    {
        constexpr std::uint64_t kSeedLo = 0x1122334455667788ULL;
        constexpr std::uint64_t kSeedHi = 0x99aabbccddeeff00ULL;
        const std::string first = ld::ChooseChatMediaSentinelPrefixWithSeed({}, {}, kSeedLo, kSeedHi);
        CHECK(first == "SNDRMM99aabbccddeeff001122334455667788M");

        // Collision in reasoning_content forces re-roll.
        std::vector<si::ChatMessage> r_msgs(1);
        r_msgs[0].role = "assistant";
        r_msgs[0].reasoning_content = "prefix " + first + " suffix";
        CHECK(ld::ChooseChatMediaSentinelPrefixWithSeed(r_msgs, {}, kSeedLo, kSeedHi) != first);

        // Collision in each tool field forces re-roll.
        for (int field = 0; field < 3; ++field) {
            si::ToolDefinition t;
            t.name = (field == 0) ? ("fn_" + first) : "fn";
            t.description = (field == 1) ? ("desc " + first) : "desc";
            t.parameters_json = (field == 2) ? (R"({"title":")" + first + R"("})") : "{}";
            CHECK(ld::ChooseChatMediaSentinelPrefixWithSeed({}, {t}, kSeedLo, kSeedHi) != first);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Token ids through the reasoning-budget pipeline (SI #235), composed from the same parts
// run_tokens wires: ChatTokenTrack fed every event before the BudgetTokenGate, the gate, the stop
// filter, the template adapter, and ResumeAfterReasoningBudget with hooks that mirror the core's
// (flush_pending discards the undelivered tail, on_closer records the closer's ids). This does NOT
// execute run_tokens: it covers the parts and their contract, not the core wiring itself.
// ---------------------------------------------------------------------------------------------

namespace {

std::string Trim(const std::string& s) {
    const auto first = s.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return {};
    const auto last = s.find_last_not_of(" \t\r\n");
    return s.substr(first, last - first + 1);
}

struct BudgetComposition {
    Downstream down;
    bool finished = false;
    bool token_id_loss = false;
    bool desynced = false;
    bool tool_call = false;
    std::string phase1_visible;  // what phase 1 and the flush delivered (reasoning text)
    int run_calls = 0;
};

// `fail_first_closer_piece`: on_closer's piece lookup fails for the first token of each closer
// segment, as a TokenToPiece failure would.
BudgetComposition RunBudgetComposition(bool with_on_closer, bool fail_first_closer_piece = false) {
    BudgetComposition out;
    lc::LlamaCppBackend be;
    std::string src;
    const chat_format_test::QwenTagVocab& vocab = chat_format_test::MakeQwenTagVocab();
    REQUIRE_MESSAGE(vocab.error.empty(), vocab.error);
    const std::string err = chat_format_test::LoadVocabAndTemplate(
        vocab.path, chat_format_test::TemplatePath(TemplateNamed("qwen3.5-4b")), be, src);
    REQUIRE_MESSAGE(err.empty(), err);
    lc::ChatFmtRequest req;
    req.messages = {{"user", "Weather in Paris?", "", {}, "", ""}};
    req.tools = chat_format_test::TwoTools();
    req.extract_reasoning = true;
    lc::ChatFmtPlan plan;
    std::unique_ptr<lc::ChatFmtStream> stream;
    REQUIRE(be.PlanChat(req, plan, stream).ok());
    REQUIRE(plan.parser_needs_token_ids);
    REQUIRE(ld::PromptEndsInsideThink(ld::SegmentsFromPlanParts(plan.parts)));

    ld::ChatStreamChunkAdapter adapter(std::move(stream), "req-7", out.down.Callback());
    ld::ChatTokenTrack& track = adapter.token_track();
    std::uint64_t chunk_index = 0;
    const auto to_adapter = [&](std::string_view visible) {
        if (visible.empty()) return std::uint64_t{0};
        si::TokenChunk c;
        c.text = visible;
        c.index = chunk_index++;
        CHECK(adapter.OnChunk(c));
        return std::uint64_t{1};
    };

    // Phase 1: reasoning tokens; budget 3 trips inside them.
    std::vector<lc::Token> reasoning_tokens;
    REQUIRE(be.Tokenize("Let me check the weather in Paris before answering.", false, reasoning_tokens, false).ok());
    ld::BudgetTokenGate gate(3, /*start_in_thinking=*/true, 64, {});
    ld::StopSequenceFilter stop(ld::MergeStopSequences({}, plan.additional_stops));
    lc::Utf8StreamBuffer utf8;
    std::int32_t index = 0;
    for (const lc::Token t : reasoning_tokens) {
        std::string piece;
        REQUIRE(be.TokenToPiece(t, piece, true).ok());
        lc::TokenEvent ev;
        ev.token = t;
        ev.index = index++;
        lc::PushTokenPiece(utf8, piece, ev);
        track.OnEvent(ev.token, ev.text, ev.utf8_pending_bytes);  // first, before the gate
        const ld::BudgetTokenGate::Step step = gate.OnEvent(ev.token, ev.text, ev.utf8_pending_bytes);
        if (step.verdict == ld::BudgetTokenGate::Verdict::kDrop) break;
        const std::string visible = stop.Push(step.text);
        out.phase1_visible += visible;
        to_adapter(visible);
        if (step.verdict == ld::BudgetTokenGate::Verdict::kDeliverThenStop) break;
    }
    REQUIRE(gate.tripped());

    ld::BudgetResumeArgs args;
    args.prompt = {1, 2, 3};
    args.generated = gate.TakeResumeTokens();
    args.dropped_tail_tokens = gate.dropped_tail_tokens();
    args.max_tokens = 256;
    args.separate_reasoning = false;
    args.stats.chunks = chunk_index;
    args.on_chunk = [&](const si::TokenChunk& c) { return adapter.OnChunk(c); };

    ld::BudgetResumeHooks hooks;
    hooks.tokenize = [&be](std::string_view text, bool parse_special, std::vector<std::int32_t>& toks) {
        return be.Tokenize(text, false, toks, parse_special).ok() ? si::Status::success()
                                                                   : si::Status(si::ErrorCode::internal, "tokenize");
    };
    hooks.flush_pending = [&] {
        const std::string tail = stop.Flush();
        out.phase1_visible += tail;
        const std::uint64_t n = to_adapter(tail);
        track.DiscardUndelivered();
        return ld::BudgetDelivery{true, n};
    };
    if (with_on_closer) {
        hooks.on_closer = [&](std::span<const ld::BudgetCloserSegment> segments) {
            for (const ld::BudgetCloserSegment& seg : segments) {
                const std::int32_t failing = fail_first_closer_piece && !seg.tokens.empty() ? seg.tokens.front() : -1;
                track.AppendInjectedTokens(seg.text, seg.tokens, [&be, failing](std::int32_t tok, std::string& piece) {
                    return tok != failing && be.TokenToPiece(tok, piece, true).ok();
                });
            }
        };
    }
    hooks.deliver = [&](std::string_view visible, std::string_view) { return ld::BudgetDelivery{true, to_adapter(visible)}; };
    hooks.run = [&](std::vector<std::int32_t>, std::int32_t, const si::TokenCallback& cb) {
        ++out.run_calls;
        // Phase 2: a fresh Generate (fresh UTF-8 buffer and stop filter), the same track.
        std::vector<lc::Token> answer;
        REQUIRE(be.Tokenize("<tool_call>\n<function=get_weather>\n<parameter=location>\nParis\n</parameter>\n"
                            "</function>\n</tool_call>",
                            false, answer, true)
                    .ok());
        ld::StopSequenceFilter stop2(ld::MergeStopSequences({}, plan.additional_stops));
        lc::Utf8StreamBuffer utf8_2;
        si::GenerateStats st;
        std::uint64_t i = 0;
        const auto emit = [&](std::string_view visible) {
            if (visible.empty()) return;
            si::TokenChunk c;
            c.text = visible;
            c.index = i++;
            cb(c);
            ++st.chunks;
        };
        std::int32_t k = 0;
        for (const lc::Token t : answer) {
            std::string piece;
            REQUIRE(be.TokenToPiece(t, piece, true).ok());
            lc::TokenEvent ev;
            ev.token = t;
            ev.index = k++;
            lc::PushTokenPiece(utf8_2, piece, ev);
            track.OnEvent(ev.token, ev.text, ev.utf8_pending_bytes);
            emit(stop2.Push(ev.text));
            ++st.completion_tokens;
        }
        const lc::TokenCallback on_tail = [&](const lc::TokenEvent& ev) {
            track.OnEvent(ev.token, ev.text, ev.utf8_pending_bytes);
            emit(stop2.Push(ev.text));
            return true;
        };
        lc::FlushUtf8Tail(utf8_2, &on_tail, k);
        emit(stop2.Flush());
        st.stop_reason = si::StopReason::end_of_sequence;
        return si::Result<si::GenerateStats>(st);
    };
    const si::Result<si::GenerateStats> r = ld::ResumeAfterReasoningBudget(std::move(args), hooks);
    REQUIRE(r.ok());
    out.finished = adapter.Finish();
    out.token_id_loss = adapter.token_id_loss();
    out.desynced = track.desynced();
    out.tool_call = adapter.saw_tool_call();
    return out;
}

}  // namespace

TEST_CASE("chat plan: token ids survive a reasoning-budget trip (track, gate, stop, adapter, resume)") {
    const BudgetComposition c = RunBudgetComposition(/*with_on_closer=*/true);
    CHECK(c.run_calls == 1);
    CHECK(c.finished);
    CHECK_FALSE(c.desynced);
    CHECK_FALSE(c.token_id_loss);
    REQUIRE_FALSE(c.phase1_visible.empty());
    CHECK(Trim(c.down.reasoning) == Trim(c.phase1_visible));
    CHECK(c.down.reasoning.find("</think>") == std::string::npos);
    CHECK(Trim(c.down.content).empty());
    CHECK(c.tool_call);
    REQUIRE(c.down.calls.size() == 1u);
    CHECK(c.down.calls.at(0).name == "get_weather");
    CHECK(Canonical(c.down.calls.at(0).arguments_json) == Canonical(R"({"location":"Paris"})"));
    for (const std::string& frag : c.down.content_fragments) {
        CHECK(frag.find("<tool_call>") == std::string::npos);
        CHECK(frag.find("</think>") == std::string::npos);
    }
}

TEST_CASE("chat plan: a closer token without a piece keeps </think>'s id and the loss is reported") {
    // The closer "\n</think>\n\n" with the "\n" token's piece missing: the ids that do line up are
    // still placed (so the parser closes reasoning and parses the call), and the uncovered byte is
    // reported through token_id_loss() instead of passing silently.
    const BudgetComposition c = RunBudgetComposition(/*with_on_closer=*/true, /*fail_first_closer_piece=*/true);
    CHECK(c.run_calls == 1);
    CHECK(c.finished);
    CHECK_FALSE(c.desynced);
    CHECK(c.token_id_loss);
    CHECK(c.down.reasoning.find("</think>") == std::string::npos);
    CHECK(c.tool_call);
    REQUIRE(c.down.calls.size() == 1u);
    CHECK(c.down.calls.at(0).name == "get_weather");
}

TEST_CASE("chat plan: without on_closer the injected closer desyncs the track and the loss is reported") {
    // The closer reaches the adapter as text the track never recorded: from there on the chunks go
    // in without ids, the parser never sees </think> or <tool_call>, and token_id_loss() says so.
    const BudgetComposition c = RunBudgetComposition(/*with_on_closer=*/false);
    CHECK(c.run_calls == 1);
    CHECK(c.desynced);
    CHECK(c.token_id_loss);
    CHECK(c.down.calls.empty());
}

#endif  // SONDER_LLAMACPP_HAS_COMMON_CHAT
