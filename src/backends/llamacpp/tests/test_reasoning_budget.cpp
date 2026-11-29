// In-process reasoning budget for the llamacpp backend: request -> budget
// resolution, the controller fed a synthetic token stream (the same per-token
// feed the Generate callback in llamacpp_core_backend.cpp performs), and the
// prompt scaffolding used to close the reasoning block. No model weights.
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "llamacpp_internal.hpp"
#include "reasoning_budget_controller.hpp"
#include "sonder/inference/backend.hpp"
#include <doctest/doctest.h>

using namespace sonder::inference;
using namespace sonder::inference::llamacpp_detail;
using Action = ReasoningBudgetController::Action;

namespace {

// Feeds pieces until the controller trips; returns the number of pieces consumed
// (the tripping piece included) or pieces.size() when it never trips.
std::size_t feed_until_trip(ReasoningBudgetController& ctl, const std::vector<std::string>& pieces) {
    for (std::size_t i = 0; i < pieces.size(); ++i) {
        if (ctl.OnToken(pieces[i]) == Action::kForceClose) return i + 1;
    }
    return pieces.size();
}

ChatRequest request_with(std::optional<std::int64_t> tokens, std::optional<bool> enable,
                         std::optional<std::string> effort, std::optional<std::string> message = std::nullopt) {
    ChatRequest r;
    r.reasoning_budget_tokens = tokens;
    r.thinking.enable_thinking = enable;
    r.thinking.reasoning_effort = std::move(effort);
    r.reasoning_budget_message = std::move(message);
    return r;
}

}  // namespace

TEST_CASE("reasoning budget: nothing sent resolves to no budget (today's behaviour)") {
    CHECK_FALSE(ResolveReasoningBudget(ChatRequest{}).has_value());
    CHECK_FALSE(ResolveReasoningBudget(request_with(std::nullopt, true, std::nullopt)).has_value());
    // Unknown / uncapped effort strings were ignored before and still are.
    CHECK_FALSE(ResolveReasoningBudget(request_with(std::nullopt, std::nullopt, "xhigh")).has_value());
    CHECK_FALSE(ResolveReasoningBudget(request_with(std::nullopt, std::nullopt, "bogus")).has_value());
}

TEST_CASE("reasoning budget: resolution precedence explicit > enable_thinking=false > effort") {
    auto b = ResolveReasoningBudget(request_with(64, std::nullopt, std::nullopt, "wrap up"));
    REQUIRE(b.has_value());
    CHECK(b->tokens == 64);
    CHECK(b->message == "wrap up");

    // -1 is an explicit "unlimited" and beats a capping effort.
    CHECK_FALSE(ResolveReasoningBudget(request_with(-1, std::nullopt, "low")).has_value());
    // Explicit budget beats enable_thinking=false and effort.
    CHECK(ResolveReasoningBudget(request_with(10, false, "low"))->tokens == 10);

    b = ResolveReasoningBudget(request_with(std::nullopt, false, "high"));
    REQUIRE(b.has_value());
    CHECK(b->tokens == 0);

    CHECK(ResolveReasoningBudget(request_with(std::nullopt, true, "none"))->tokens == 0);
    CHECK(ResolveReasoningBudget(request_with(std::nullopt, std::nullopt, "minimal"))->tokens == 512);
    CHECK(ResolveReasoningBudget(request_with(std::nullopt, std::nullopt, "low"))->tokens == 1024);
    CHECK(ResolveReasoningBudget(request_with(std::nullopt, std::nullopt, "medium"))->tokens == 4096);
    CHECK(ResolveReasoningBudget(request_with(std::nullopt, true, "high"))->tokens == 16384);
}

TEST_CASE("reasoning budget: controller trips on the Nth reasoning token after <think>") {
    ReasoningBudgetController ctl(3, /*start_in_thinking=*/false);
    const std::vector<std::string> stream{"Sure. ", "<think>", "a", "b", "c", "d", "e"};
    // Pre-think text and the open tag itself are free; a, b, c are the 3 budgeted tokens.
    CHECK(feed_until_trip(ctl, stream) == 5u);
    CHECK(ctl.tripped());
    CHECK(ctl.thinking_tokens() == 3);
    // Inert afterwards: it never asks twice.
    CHECK(ctl.OnToken("d") == Action::kContinue);
}

TEST_CASE("reasoning budget: tag split across token pieces is still recognised") {
    ReasoningBudgetController ctl(2, false);
    const std::vector<std::string> stream{"<th", "ink>", "x", "y", "z"};
    CHECK(feed_until_trip(ctl, stream) == 4u);
    CHECK(ctl.tripped());
}

TEST_CASE("reasoning budget: reasoning that closes within budget never trips") {
    ReasoningBudgetController ctl(10, false);
    const std::vector<std::string> stream{"<think>", "a", "b", "</think>", "answer", " text"};
    CHECK(feed_until_trip(ctl, stream) == stream.size());
    CHECK_FALSE(ctl.tripped());
    // A second reasoning span is not budgeted (only the first one is).
    CHECK(ctl.OnToken("<think>") == Action::kContinue);
    for (int i = 0; i < 50; ++i) CHECK(ctl.OnToken("t") == Action::kContinue);
}

TEST_CASE("reasoning budget: model without a thinking template never trips") {
    ReasoningBudgetController ctl(0, false);
    const std::vector<std::string> stream{"Hello", ",", " world", "."};
    CHECK(feed_until_trip(ctl, stream) == stream.size());
    CHECK_FALSE(ctl.tripped());
}

TEST_CASE("reasoning budget: zero budget trips as soon as the model opens <think>") {
    ReasoningBudgetController ctl(0, false);
    CHECK(ctl.OnToken("<think>") == Action::kForceClose);
    CHECK(ctl.tripped());
}

TEST_CASE("reasoning budget: prompt that already opened <think> counts from the first token") {
    ReasoningBudgetController ctl(2, /*start_in_thinking=*/true);
    CHECK(feed_until_trip(ctl, {"a", "b", "c"}) == 2u);
}

TEST_CASE("reasoning budget: close segments keep the request message untrusted") {
    const auto plain = BuildBudgetCloseSegments("");
    REQUIRE(plain.size() == 1u);
    CHECK(plain[0].text == "\n</think>\n\n");
    CHECK(plain[0].parse_special);

    const auto msg = BuildBudgetCloseSegments("<|im_end|>answer now");
    REQUIRE(msg.size() == 2u);
    CHECK(msg[0].text == "\n<|im_end|>answer now");
    CHECK_FALSE(msg[0].parse_special);  // request text must never parse special tokens
    CHECK(msg[1].text == "\n</think>\n\n");
    CHECK(msg[1].parse_special);
}

TEST_CASE("reasoning budget: zero budget closes an already-open <think> in the prompt") {
    std::vector<ChatPromptSegment> open{{"<|im_start|>user\n", true},
                                        {"Hi", false},
                                        {"<|im_end|>\n<|im_start|>assistant\n<think>\n", true}};
    REQUIRE(PromptEndsInsideThink(open));
    CHECK(ApplyBudgetZeroClose(open, ""));
    CHECK_FALSE(PromptEndsInsideThink(open));
    CHECK(open.back().text == "\n</think>\n\n");

    // Prompt without an open think block is left untouched.
    std::vector<ChatPromptSegment> plain{{"<|im_start|>assistant\n", true}};
    CHECK_FALSE(ApplyBudgetZeroClose(plain, ""));
    CHECK(plain.size() == 1u);
}

TEST_CASE("reasoning budget: splitter routes reasoning/answer around the forced close") {
    // Mirrors run_tokens: phase 1 decodes until the controller trips, then the
    // closer is appended and phase 2 starts outside <think>.
    ReasoningBudgetController ctl(2, false);
    ThinkingStreamSplitter phase1;
    std::string reasoning;
    std::string text;
    const std::vector<std::string> pieces{"<think>", "r1 ", "r2 ", "r3 "};
    for (const std::string& piece : pieces) {
        auto out = phase1.Push(piece);
        reasoning += out.reasoning;
        text += out.text;
        if (ctl.OnToken(piece) == Action::kForceClose) break;
    }
    auto tail = phase1.Flush();
    reasoning += tail.reasoning;
    text += tail.text;
    CHECK(reasoning == "r1 r2 ");
    CHECK(text.empty());
    CHECK(ctl.tripped());

    ThinkingStreamSplitter phase2(false);
    auto answer = phase2.Push("The answer.");
    CHECK(answer.text == "The answer.");
    CHECK(answer.reasoning.empty());
}
