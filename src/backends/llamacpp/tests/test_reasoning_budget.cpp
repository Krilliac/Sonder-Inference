// In-process reasoning budget for the llamacpp backend: request -> budget
// resolution, the controller fed a synthetic token stream, the BudgetTokenGate
// driven through the runtime's own PushTokenPiece / FlushUtf8Tail helpers (the
// same per-token feed the Generate callback in llamacpp_core_backend.cpp
// performs), and the prompt scaffolding used to close the reasoning block.
// No model weights.
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "llamacpp_internal.hpp"
#include "reasoning_budget_controller.hpp"
#include "reasoning_budget_resume.hpp"
#include "sonder/inference/backend.hpp"
#include <doctest/doctest.h>

using namespace sonder::inference;
using namespace sonder::inference::llamacpp_detail;
using Action = ReasoningBudgetController::Action;
using Verdict = BudgetTokenGate::Verdict;
namespace lc = sonder::backends::llamacpp;

namespace {

// Feeds pieces until the controller trips; returns the number of pieces consumed
// (the tripping piece included) or pieces.size() when it never trips.
std::size_t feed_until_trip(ReasoningBudgetController& ctl, const std::vector<std::string>& pieces) {
    for (std::size_t i = 0; i < pieces.size(); ++i) {
        if (ctl.OnToken(pieces[i], 0) == Action::kForceClose) return i + 1;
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

// Drives a gate the way run_tokens does: each piece goes through the runtime's
// PushTokenPiece, the callback hands the event to the gate and appends the text
// it releases, a stop verdict ends the loop, and the runtime's FlushUtf8Tail and
// run_tokens' end-of-generation TakeHeld() follow. Token ids are 100, 101, ...
struct FakeResumeForGate {
    std::vector<std::string> delivered_visible;
    std::vector<std::int32_t> resumed_prompt;
    std::int32_t resumed_max_tokens = -1;

    BudgetResumeHooks hooks() {
        BudgetResumeHooks h;
        h.tokenize = [](std::string_view text, bool, std::vector<std::int32_t>& out) {
            for (const char c : text) out.push_back(static_cast<unsigned char>(c));
            return Status::success();
        };
        h.flush_pending = [] { return BudgetDelivery{true, 0}; };
        h.deliver = [this](std::string_view visible, std::string_view) {
            delivered_visible.emplace_back(visible);
            return BudgetDelivery{true, visible.empty() ? 0u : 1u};
        };
        h.run = [this](std::vector<std::int32_t> prompt, std::int32_t max_tokens, const TokenCallback&) {
            resumed_prompt = std::move(prompt);
            resumed_max_tokens = max_tokens;
            GenerateStats st;
            st.stop_reason = StopReason::end_of_sequence;
            return Result<GenerateStats>(st);
        };
        return h;
    }
};

struct Driven {
    std::string stream;
    std::size_t consumed = 0;
};

Driven drive(BudgetTokenGate& gate, const std::vector<std::string>& pieces) {
    Driven d;
    lc::Utf8StreamBuffer utf8;
    const lc::TokenCallback on_token = [&](const lc::TokenEvent& ev) {
        const BudgetTokenGate::Step step = gate.OnEvent(ev.token, ev.text, ev.utf8_pending_bytes);
        if (step.verdict == Verdict::kDrop) return false;
        d.stream.append(step.text);
        return step.verdict != Verdict::kDeliverThenStop;
    };
    for (const auto& piece : pieces) {
        lc::TokenEvent ev;
        ev.token = static_cast<lc::Token>(100 + d.consumed);
        ev.index = static_cast<std::int32_t>(d.consumed);
        lc::PushTokenPiece(utf8, piece, ev);
        ++d.consumed;
        if (!on_token(ev)) break;
    }
    lc::FlushUtf8Tail(utf8, &on_token, static_cast<std::int32_t>(d.consumed));
    if (!gate.tripped()) d.stream += gate.TakeHeld();
    return d;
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
    const std::vector<std::string> stream{" ", "<think>", "a", "b", "c", "d", "e"};
    // Leading whitespace and the open tag itself are free; a, b, c are the 3 budgeted tokens.
    CHECK(feed_until_trip(ctl, stream) == 5u);
    CHECK(ctl.tripped());
    CHECK(ctl.thinking_tokens() == 3);
    // Inert afterwards: it never asks twice.
    CHECK(ctl.OnToken("d", 0) == Action::kContinue);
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
    CHECK(ctl.OnToken("<think>", 0) == Action::kContinue);
    for (int i = 0; i < 50; ++i) CHECK(ctl.OnToken("t", 0) == Action::kContinue);
}

TEST_CASE("reasoning budget: model without a thinking template never trips") {
    ReasoningBudgetController ctl(0, false);
    const std::vector<std::string> stream{"Hello", ",", " world", "."};
    CHECK(feed_until_trip(ctl, stream) == stream.size());
    CHECK_FALSE(ctl.tripped());
}

TEST_CASE("reasoning budget: zero budget trips as soon as the model opens <think>") {
    ReasoningBudgetController ctl(0, false);
    CHECK(ctl.OnToken("<think>", 0) == Action::kForceClose);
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
    // parse_special=false keeps control tokens out of request text, but llama.cpp can still
    // match user-defined added tokens such as <think>; the backend therefore also rejects a
    // budget message containing the close tag (BudgetMessageContainsCloseTag).
    CHECK_FALSE(msg[0].parse_special);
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
        if (ctl.OnToken(piece, 0) == Action::kForceClose) break;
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

TEST_CASE("reasoning budget: a think block after visible text is not budgeted") {
    ReasoningBudgetController ctl(0, false);
    const std::vector<std::string> stream{"Sure. ", "<think>", "a", "b"};
    CHECK(feed_until_trip(ctl, stream) == stream.size());
    CHECK_FALSE(ctl.tripped());
}

TEST_CASE("reasoning budget: trip waits for the token that completes a UTF-8 character") {
    // The runtime reports the bytes it still holds back; the released text is always complete.
    ReasoningBudgetController ctl(2, true);
    CHECK(ctl.OnToken("a", 0) == Action::kContinue);
    CHECK(ctl.OnToken("", 2) == Action::kContinue);                // budget reached, mid-character
    CHECK(ctl.OnToken("\xE2\x82\xAC", 0) == Action::kForceClose);  // completes U+20AC
    CHECK(ctl.tripped());
    CHECK_FALSE(ctl.tripped_mid_character());

    ReasoningBudgetController ctl2(1, true);
    CHECK(ctl2.OnToken("", 1) == Action::kContinue);
    CHECK(ctl2.OnToken("\xC3\xA9", 0) == Action::kForceClose);
    CHECK_FALSE(ctl2.tripped_mid_character());
}

TEST_CASE("reasoning budget: UTF-8 wait is bounded at kBudgetUtf8WaitTokens") {
    static_assert(kBudgetUtf8WaitTokens == 3);
    ReasoningBudgetController ctl(1, true);
    CHECK(ctl.OnToken("", 1) == Action::kContinue);  // budget reached, wait 1
    CHECK(ctl.OnToken("", 1) == Action::kContinue);  // wait 2
    CHECK(ctl.OnToken("", 1) == Action::kContinue);  // wait 3
    CHECK(ctl.OnToken("", 1) == Action::kForceClose);
    CHECK(ctl.tripped());
    CHECK(ctl.tripped_mid_character());
}

TEST_CASE("reasoning budget: controller reports a held partial close tag") {
    ReasoningBudgetController ctl(10, true);
    CHECK(ctl.OnToken("a</th", 0) == Action::kContinue);
    CHECK(ctl.held_close_tag_bytes() == 4u);
    CHECK(ctl.OnToken("x", 0) == Action::kContinue);  // "</thx" is not a tag
    CHECK(ctl.held_close_tag_bytes() == 0u);
    CHECK(ctl.OnToken("</", 0) == Action::kContinue);
    CHECK(ctl.held_close_tag_bytes() == 2u);
    CHECK(ctl.OnToken("think>", 0) == Action::kContinue);  // the model closed its block
    CHECK(ctl.finished());
    CHECK_FALSE(ctl.tripped());
    CHECK(ctl.held_close_tag_bytes() == 0u);
}

TEST_CASE("reasoning budget: message containing the close tag is detected") {
    CHECK(BudgetMessageContainsCloseTag("ok </think> now"));
    CHECK_FALSE(BudgetMessageContainsCloseTag("wrap up"));
}

TEST_CASE("reasoning budget gate: utf8 split character is delivered whole before the trip") {
    // Blocker regression: the budget is reached on the lead byte of U+20AC.
    BudgetTokenGate gate(2, /*start_in_thinking=*/true, 64, {});
    const Driven d = drive(gate, {"a", "\xE2", "\x82", "\xAC", "z"});
    CHECK(d.consumed == 4u);
    CHECK(d.stream == "a\xE2\x82\xAC");
    REQUIRE(gate.tripped());
    CHECK(gate.TakeResumeTokens() == std::vector<std::int32_t>{100, 101, 102, 103});
    CHECK(gate.dropped_tail_tokens() == 0u);
}

TEST_CASE("reasoning budget gate: utf8 four-byte character one byte per token fits the wait bound") {
    BudgetTokenGate gate(1, true, 64, {});
    const Driven d = drive(gate, {"\xF0", "\x9F", "\x98", "\x80", "z"});
    CHECK(d.consumed == 4u);
    CHECK(d.stream == "\xF0\x9F\x98\x80");
    REQUIRE(gate.tripped());
    CHECK_FALSE(gate.controller().tripped_mid_character());
    CHECK(gate.TakeResumeTokens() == std::vector<std::int32_t>{100, 101, 102, 103});
    CHECK(gate.dropped_tail_tokens() == 0u);
}

TEST_CASE("reasoning budget gate: utf8 bounded fallback drops the open character") {
    // Empty-piece tokens interleaved in a character exhaust the wait bound.
    BudgetTokenGate gate(1, true, 64, {});
    const Driven d = drive(gate, {"\xE2", "", "", "", "", "z"});
    CHECK(d.consumed == 4u);
    CHECK(d.stream.empty());  // the runtime's -1 flush of "\xE2" is dropped after the trip
    REQUIRE(gate.tripped());
    CHECK(gate.controller().tripped_mid_character());
    CHECK(gate.TakeResumeTokens().empty());
    CHECK(gate.dropped_tail_tokens() == 4u);
}

TEST_CASE("reasoning budget gate: utf8 tail flush is unchanged without a trip") {
    BudgetTokenGate gate(100, true, 64, {});
    const Driven d = drive(gate, {"a", "\xE2"});
    CHECK(d.stream == "a\xE2");
    CHECK_FALSE(gate.tripped());
}

TEST_CASE("reasoning budget gate: only sampled tokens are re-fed and nothing passes after the trip") {
    BudgetTokenGate gate(2, true, 64, {});
    // A -1 event (the runtime's UTF-8 flush) before any trip is delivered and never collected.
    const BudgetTokenGate::Step flush = gate.OnEvent(-1, "\xE2", 0);
    CHECK(flush.verdict == Verdict::kDeliver);
    CHECK(std::string(flush.text) == "\xE2");
    CHECK(gate.OnEvent(10, "a", 0).verdict == Verdict::kDeliver);
    CHECK(gate.OnEvent(11, "b", 0).verdict == Verdict::kDeliverThenStop);
    REQUIRE(gate.tripped());
    CHECK(gate.OnEvent(-1, "\xC3", 0).verdict == Verdict::kDrop);
    CHECK(gate.OnEvent(7, "c", 0).verdict == Verdict::kDrop);
    CHECK(gate.TakeResumeTokens() == std::vector<std::int32_t>{10, 11});
    CHECK(gate.dropped_tail_tokens() == 0u);
}

TEST_CASE("reasoning budget gate: model that closes its own block is not tripped or re-fed") {
    BudgetTokenGate gate(10, /*start_in_thinking=*/false, 64, {});
    const Driven d = drive(gate, {"<think>", "a", "</think>", "x"});
    CHECK(d.consumed == 4u);
    CHECK(d.stream == "<think>a</think>x");
    CHECK_FALSE(gate.tripped());
    CHECK(gate.TakeResumeTokens().empty());
}

TEST_CASE("reasoning budget gate: close tag completed during the wait is not a trip") {
    // The budget is reached while the model is part-way through "</think>"; it
    // finishes the tag within the wait bound, so it closed its own block.
    BudgetTokenGate gate(2, true, 64, {});
    const Driven d = drive(gate, {"a", "b</", "thi", "nk>", "Answer"});
    CHECK(d.consumed == 5u);
    CHECK(d.stream == "ab</think>Answer");
    CHECK_FALSE(gate.tripped());
    CHECK(gate.TakeResumeTokens().empty());
}

TEST_CASE("reasoning budget gate: partial close tag at the wait bound is dropped, not doubled") {
    BudgetTokenGate gate(2, true, 64, {});
    const Driven d = drive(gate, {"a", "<", "/", "th", "in", "k>", "z"});
    CHECK(d.consumed == 5u);
    CHECK(d.stream == "a");  // "</thin" is never delivered: the closer replaces it
    REQUIRE(gate.tripped());
    CHECK_FALSE(gate.controller().tripped_mid_character());
    CHECK(gate.controller().held_close_tag_bytes() == 6u);
    std::vector<std::int32_t> resume_tokens = gate.TakeResumeTokens();
    CHECK(resume_tokens == std::vector<std::int32_t>{100});  // the partial tag's tokens are not re-fed
    CHECK(gate.dropped_tail_tokens() == 4u);

    // The resumed prompt carries exactly one closer after the kept tokens.
    FakeResumeForGate fake;
    BudgetResumeArgs a;
    a.prompt = {1, 2, 3};
    a.generated = std::move(resume_tokens);
    a.dropped_tail_tokens = gate.dropped_tail_tokens();
    a.max_tokens = 64;
    a.on_chunk = [](const TokenChunk&) { return true; };
    REQUIRE(ResumeAfterReasoningBudget(std::move(a), fake.hooks()).ok());
    std::vector<std::int32_t> expected{1, 2, 3, 100};
    for (const char c : std::string("\n</think>\n\n")) expected.push_back(static_cast<unsigned char>(c));
    CHECK(fake.resumed_prompt == expected);
    CHECK(fake.resumed_max_tokens == 64 - 1 - 4 - 11);
    REQUIRE(fake.delivered_visible.size() == 1u);
    CHECK(fake.delivered_visible[0] == "\n</think>\n\n");
}

TEST_CASE("reasoning budget gate: tokens released before the trip are re-fed") {
    // Budget reached on "</"; "x<" releases "</x" and starts a new hold "<"; the wait bound
    // trips on "t" with "</t" held. The client saw "</x", so the "</" token is re-fed; the
    // three tokens holding the unreleased "</t" are not (the "x" in "x<" is the known wart).
    BudgetTokenGate gate(1, true, 64, {});
    const Driven d = drive(gate, {"</", "x<", "/", "t", "z"});
    CHECK(d.consumed == 4u);
    CHECK(d.stream == "</x");
    REQUIRE(gate.tripped());
    CHECK(gate.controller().held_close_tag_bytes() == 3u);
    CHECK(gate.TakeResumeTokens() == std::vector<std::int32_t>{100});
    CHECK(gate.dropped_tail_tokens() == 3u);
}

TEST_CASE("reasoning budget gate: partial close tag at end of generation is delivered in order") {
    BudgetTokenGate gate(100, true, 64, {});
    // max_tokens ends the run mid-tag: the withheld bytes go out at the end, before the UTF-8 tail.
    const Driven d = drive(gate, {"a", "</th\xE2"});
    CHECK(d.stream == "a</th\xE2");
    CHECK_FALSE(gate.tripped());

    BudgetTokenGate gate2(100, true, 64, {});
    const Driven d2 = drive(gate2, {"a", "</th"});
    CHECK(d2.stream == "a</th");
}

namespace {

// Phase 1 of run_tokens with a stop filter: gate -> stop.Push -> stream, then the
// end-of-generation ReleaseHeldThroughStop (no trip in these cases).
struct StoppedRun {
    std::string stream;
    bool matched_mid_stream = false;
    HeldRelease held;
};

StoppedRun run_with_stop(BudgetTokenGate& gate, StopSequenceFilter& stop, const std::vector<std::string>& pieces) {
    StoppedRun out;
    lc::Utf8StreamBuffer utf8;
    std::int32_t id = 100;
    for (const auto& piece : pieces) {
        lc::TokenEvent ev;
        ev.token = id++;
        lc::PushTokenPiece(utf8, piece, ev);
        const BudgetTokenGate::Step step = gate.OnEvent(ev.token, ev.text, ev.utf8_pending_bytes);
        REQUIRE(step.verdict == Verdict::kDeliver);
        out.stream += stop.Push(step.text);
        if (stop.matched()) break;
    }
    out.matched_mid_stream = stop.matched();
    out.held = ReleaseHeldThroughStop(gate, stop);
    out.stream += out.held.text;
    out.stream += stop.Flush();
    return out;
}

}  // namespace

TEST_CASE("reasoning budget gate: held bytes that complete a stop sequence at end of generation") {
    {
        // max_tokens ends the run on "</th": the hold kept it from the stop filter until the
        // end, where it completes the stop "</th" (run_tokens then reports stop_sequence).
        BudgetTokenGate gate(100, true, 64, {});
        StopSequenceFilter stop({"</th"});
        const StoppedRun run = run_with_stop(gate, stop, {"a", "</th"});
        CHECK_FALSE(run.matched_mid_stream);
        CHECK(run.held.completed_stop);
        REQUIRE(stop.matched_stop().has_value());
        CHECK(*stop.matched_stop() == "</th");
        CHECK(run.stream == "a");  // stop text itself is never emitted, as mid-stream
    }
    {
        // Held bytes that do not complete a stop are delivered as text.
        BudgetTokenGate gate(100, true, 64, {});
        StopSequenceFilter stop({"zz"});
        const StoppedRun run = run_with_stop(gate, stop, {"a", "</th"});
        CHECK_FALSE(run.held.completed_stop);
        CHECK_FALSE(stop.matched());
        CHECK(run.stream == "a</th");
    }
    {
        // A stop that already matched mid-stream is not reported again by the release.
        BudgetTokenGate gate(100, true, 64, {});
        StopSequenceFilter stop({"b"});
        const StoppedRun run = run_with_stop(gate, stop, {"a", "b", "</th"});
        CHECK(run.matched_mid_stream);
        CHECK_FALSE(run.held.completed_stop);
        CHECK(run.stream == "a");
    }
}

namespace {

// Fake runtime for ResumeAfterReasoningBudget: one token per byte of text, so
// closer lengths are predictable.
struct FakeResume {
    std::vector<std::string> delivered_visible;
    std::vector<std::string> delivered_reasoning;
    std::vector<std::int32_t> resumed_prompt;
    std::int32_t resumed_max_tokens = -1;
    int run_calls = 0;
    bool stop_on_deliver = false;
    bool stop_on_flush = false;
    std::vector<std::string> answer_pieces{"The", " answer"};
    GenerateStats run_stats;
    // Mirrors run_tokens: the flush and closer hooks deliver straight to the consumer and each
    // delivered chunk takes the next index of the phase-1 counter (make_args: 4 chunks so far).
    TokenCallback sink;
    std::uint64_t next_index = 4;
    std::string flush_text;  // held-back phase-1 text the flush hook delivers ("" = none)

    std::uint64_t emit(std::string_view visible, std::string_view reasoning) {
        std::uint64_t n = 0;
        if (!reasoning.empty()) {
            if (sink) sink(TokenChunk{std::string_view{}, next_index, reasoning});
            ++next_index;
            ++n;
        }
        if (!visible.empty()) {
            if (sink) sink(TokenChunk{visible, next_index});
            ++next_index;
            ++n;
        }
        return n;
    }

    BudgetResumeHooks hooks() {
        BudgetResumeHooks h;
        h.tokenize = [](std::string_view text, bool, std::vector<std::int32_t>& out) {
            for (const char c : text) out.push_back(static_cast<unsigned char>(c));
            return Status::success();
        };
        h.flush_pending = [this] {
            const std::uint64_t n = emit(flush_text, std::string_view{});
            return BudgetDelivery{!stop_on_flush, n};
        };
        h.deliver = [this](std::string_view visible, std::string_view reasoning) {
            delivered_visible.emplace_back(visible);
            delivered_reasoning.emplace_back(reasoning);
            const std::uint64_t n = emit(visible, reasoning);
            return BudgetDelivery{!stop_on_deliver, n};
        };
        h.run = [this](std::vector<std::int32_t> prompt, std::int32_t max_tokens, const TokenCallback& cb) {
            ++run_calls;
            resumed_prompt = std::move(prompt);
            resumed_max_tokens = max_tokens;
            GenerateStats st = run_stats;
            std::uint64_t i = 0;
            for (const auto& piece : answer_pieces) {
                TokenChunk chunk{piece, i++};
                if (!cb(chunk)) {
                    st.stop_reason = StopReason::callback;
                    break;
                }
                ++st.chunks;
                ++st.completion_tokens;
            }
            if (st.stop_reason == StopReason::none) st.stop_reason = StopReason::end_of_sequence;
            return Result<GenerateStats>(st);
        };
        return h;
    }
};

BudgetResumeArgs make_args(std::vector<std::string>* seen_chunks, std::vector<std::uint64_t>* seen_index) {
    BudgetResumeArgs a;
    a.prompt = {1, 2, 3};
    a.generated = {10, 11, 12, 13};
    a.max_tokens = 32;
    a.context_limit = 0;
    a.stats.prompt_tokens = 3;
    a.stats.completion_tokens = 4;
    a.stats.chunks = 4;
    a.stats.prompt_eval_ns = 5;
    a.stats.eval_ns = 7;
    a.on_chunk = [seen_chunks, seen_index](const TokenChunk& c) {
        seen_chunks->emplace_back(c.text);
        seen_index->push_back(c.index);
        return true;
    };
    return a;
}

const std::string kCloser = "\n</think>\n\n";

}  // namespace

TEST_CASE("reasoning budget resume: closer injected, indices contiguous, usage within max_tokens") {
    FakeResume fake;
    fake.run_stats.prompt_eval_ns = 2;
    fake.run_stats.eval_ns = 3;
    std::vector<std::string> chunks;
    std::vector<std::uint64_t> index;
    BudgetResumeArgs a = make_args(&chunks, &index);
    fake.sink = a.on_chunk;
    auto r = ResumeAfterReasoningBudget(std::move(a), fake.hooks());
    REQUIRE(r.ok());
    const GenerateStats& st = r.value();

    // Resumed prompt = prompt + generated + closer; the model answers after </think>.
    REQUIRE(fake.resumed_prompt.size() == 3u + 4u + kCloser.size());
    CHECK(fake.resumed_prompt[3] == 10);
    CHECK(fake.resumed_prompt[6] == 13);
    CHECK(fake.resumed_prompt[7] == '\n');
    CHECK(fake.resumed_prompt.back() == '\n');
    // The 11-token closer is charged against max_tokens: 32 - 4 sampled - 11 closer.
    CHECK(fake.resumed_max_tokens == 17);

    // The closer reaches the visible stream (separate_reasoning off), once.
    REQUIRE(fake.delivered_visible.size() == 1u);
    CHECK(fake.delivered_visible[0] == kCloser);

    // The closer takes index 4 (after the 4 phase-1 chunks); the answer continues at 5.
    CHECK(chunks == std::vector<std::string>{kCloser, "The", " answer"});
    CHECK(index == std::vector<std::uint64_t>{4u, 5u, 6u});

    CHECK(st.prompt_tokens == 3u);
    CHECK(st.completion_tokens == 6u);
    CHECK(st.completion_tokens <= 32u);
    CHECK(st.chunks == 7u);  // 4 phase-1 + closer + 2 answer chunks
    CHECK(st.chunks == 4u + chunks.size());
    CHECK(st.prompt_eval_ns == 7u);
    CHECK(st.eval_ns == 10u);
    CHECK(st.stop_reason == StopReason::end_of_sequence);
}

TEST_CASE("reasoning budget resume: flushed tail and closer take indices before the answer") {
    std::vector<std::string> chunks;
    std::vector<std::uint64_t> index;
    {
        FakeResume fake;
        fake.flush_text = "tail";
        BudgetResumeArgs a = make_args(&chunks, &index);
        fake.sink = a.on_chunk;
        auto r = ResumeAfterReasoningBudget(std::move(a), fake.hooks());
        REQUIRE(r.ok());
        CHECK(chunks == std::vector<std::string>{"tail", kCloser, "The", " answer"});
        CHECK(index == std::vector<std::uint64_t>{4u, 5u, 6u, 7u});
        CHECK(r.value().chunks == 8u);
    }
    {
        // separate_reasoning: the message goes out as one reasoning chunk.
        chunks.clear();
        index.clear();
        FakeResume fake;
        BudgetResumeArgs a = make_args(&chunks, &index);
        a.separate_reasoning = true;
        a.message = "wrap up";
        fake.sink = a.on_chunk;
        auto r = ResumeAfterReasoningBudget(std::move(a), fake.hooks());
        REQUIRE(r.ok());
        CHECK(index == std::vector<std::uint64_t>{4u, 5u, 6u});
        CHECK(r.value().chunks == 7u);
    }
    {
        // A consumer that stops on the closer: the closer chunk is still counted.
        chunks.clear();
        index.clear();
        FakeResume fake;
        fake.flush_text = "tail";
        fake.stop_on_deliver = true;
        BudgetResumeArgs a = make_args(&chunks, &index);
        fake.sink = a.on_chunk;
        auto r = ResumeAfterReasoningBudget(std::move(a), fake.hooks());
        REQUIRE(r.ok());
        CHECK(r.value().stop_reason == StopReason::callback);
        CHECK(r.value().chunks == 6u);
    }
    {
        // A consumer that stops during the flush.
        chunks.clear();
        index.clear();
        FakeResume fake;
        fake.flush_text = "tail";
        fake.stop_on_flush = true;
        BudgetResumeArgs a = make_args(&chunks, &index);
        fake.sink = a.on_chunk;
        auto r = ResumeAfterReasoningBudget(std::move(a), fake.hooks());
        REQUIRE(r.ok());
        CHECK(r.value().stop_reason == StopReason::callback);
        CHECK(r.value().chunks == 5u);
    }
}

TEST_CASE("reasoning budget resume: separate_reasoning routes only the message to reasoning") {
    FakeResume fake;
    std::vector<std::string> chunks;
    std::vector<std::uint64_t> index;
    BudgetResumeArgs a = make_args(&chunks, &index);
    a.separate_reasoning = true;
    a.message = "wrap up";
    REQUIRE(ResumeAfterReasoningBudget(std::move(a), fake.hooks()).ok());
    REQUIRE(fake.delivered_reasoning.size() == 1u);
    CHECK(fake.delivered_reasoning[0] == "\nwrap up");
    CHECK(fake.delivered_visible[0].empty());

    FakeResume fake2;
    BudgetResumeArgs b = make_args(&chunks, &index);
    b.separate_reasoning = true;  // no message: nothing to deliver
    REQUIRE(ResumeAfterReasoningBudget(std::move(b), fake2.hooks()).ok());
    CHECK(fake2.delivered_visible.empty());
}

TEST_CASE("reasoning budget resume: exhausted max_tokens ends without resuming") {
    FakeResume fake;
    std::vector<std::string> chunks;
    std::vector<std::uint64_t> index;
    BudgetResumeArgs a = make_args(&chunks, &index);
    a.max_tokens = 4;  // all spent on reasoning
    auto r = ResumeAfterReasoningBudget(std::move(a), fake.hooks());
    REQUIRE(r.ok());
    CHECK(fake.run_calls == 0);
    CHECK(r.value().stop_reason == StopReason::max_tokens);
    CHECK(r.value().completion_tokens == 4u);
    // The checks run before delivery: no closer reaches the stream.
    CHECK(fake.delivered_visible.empty());
    CHECK(fake.delivered_reasoning.empty());
}

TEST_CASE("reasoning budget resume: context overflow ends as max_tokens, not an error") {
    const std::uint64_t needed = 3u + 4u + kCloser.size() + 1u;
    std::vector<std::string> chunks;
    std::vector<std::uint64_t> index;
    {
        FakeResume fake;
        BudgetResumeArgs a = make_args(&chunks, &index);
        a.context_limit = needed - 1;
        auto r = ResumeAfterReasoningBudget(std::move(a), fake.hooks());
        REQUIRE(r.ok());
        CHECK(fake.run_calls == 0);
        CHECK(r.value().stop_reason == StopReason::max_tokens);
        CHECK(fake.delivered_visible.empty());
        CHECK(fake.delivered_reasoning.empty());
    }
    {
        FakeResume fake;
        BudgetResumeArgs a = make_args(&chunks, &index);
        a.context_limit = needed;  // exactly fits one more token
        auto r = ResumeAfterReasoningBudget(std::move(a), fake.hooks());
        REQUIRE(r.ok());
        CHECK(fake.run_calls == 1);
        CHECK(fake.resumed_max_tokens == 1);
    }
}

TEST_CASE("reasoning budget resume: closer is charged against max_tokens") {
    std::vector<std::string> chunks;
    std::vector<std::uint64_t> index;
    {
        FakeResume fake;
        BudgetResumeArgs a = make_args(&chunks, &index);
        a.max_tokens = 15;  // 4 sampled + 11 closer: nothing left
        auto r = ResumeAfterReasoningBudget(std::move(a), fake.hooks());
        REQUIRE(r.ok());
        CHECK(fake.run_calls == 0);
        CHECK(r.value().stop_reason == StopReason::max_tokens);
        CHECK(fake.delivered_visible.empty());
    }
    {
        FakeResume fake;
        BudgetResumeArgs a = make_args(&chunks, &index);
        a.max_tokens = 16;
        REQUIRE(ResumeAfterReasoningBudget(std::move(a), fake.hooks()).ok());
        CHECK(fake.run_calls == 1);
        CHECK(fake.resumed_max_tokens == 1);
    }
}

TEST_CASE("reasoning budget resume: context limit clamp and dropped tail tokens") {
    const std::uint64_t prefix = 3u + 4u + kCloser.size();
    std::vector<std::string> chunks;
    std::vector<std::uint64_t> index;
    {
        FakeResume fake;
        BudgetResumeArgs a = make_args(&chunks, &index);
        a.max_tokens = 100000;
        a.context_limit = prefix + 3u;
        REQUIRE(ResumeAfterReasoningBudget(std::move(a), fake.hooks()).ok());
        CHECK(fake.run_calls == 1);
        CHECK(fake.resumed_max_tokens == 3);
    }
    {
        FakeResume fake;
        BudgetResumeArgs a = make_args(&chunks, &index);
        a.dropped_tail_tokens = 2;  // sampled, not re-fed, still counted
        REQUIRE(ResumeAfterReasoningBudget(std::move(a), fake.hooks()).ok());
        CHECK(fake.run_calls == 1);
        CHECK(fake.resumed_max_tokens == 17 - 2);
        CHECK(fake.resumed_prompt.size() == 3u + 4u + kCloser.size());
    }
}

TEST_CASE("reasoning budget resume: consumer stop during flush or closer delivery ends as callback") {
    std::vector<std::string> chunks;
    std::vector<std::uint64_t> index;
    {
        FakeResume fake;
        fake.stop_on_flush = true;
        auto r = ResumeAfterReasoningBudget(make_args(&chunks, &index), fake.hooks());
        REQUIRE(r.ok());
        CHECK(fake.run_calls == 0);
        CHECK(r.value().stop_reason == StopReason::callback);
    }
    {
        FakeResume fake;
        fake.stop_on_deliver = true;
        auto r = ResumeAfterReasoningBudget(make_args(&chunks, &index), fake.hooks());
        REQUIRE(r.ok());
        CHECK(fake.run_calls == 0);
        CHECK(r.value().stop_reason == StopReason::callback);
    }
}

TEST_CASE("reasoning budget resume: tokenize failure and resumed-run failure propagate") {
    std::vector<std::string> chunks;
    std::vector<std::uint64_t> index;
    {
        FakeResume fake;
        BudgetResumeHooks h = fake.hooks();
        h.tokenize = [](std::string_view, bool, std::vector<std::int32_t>&) {
            return Status(ErrorCode::invalid_argument, "tokenize failed");
        };
        auto r = ResumeAfterReasoningBudget(make_args(&chunks, &index), h);
        CHECK_FALSE(r.ok());
    }
    {
        FakeResume fake;
        BudgetResumeHooks h = fake.hooks();
        h.run = [](std::vector<std::int32_t>, std::int32_t, const TokenCallback&) {
            return Result<GenerateStats>(Status(ErrorCode::internal, "decode failed"));
        };
        auto r = ResumeAfterReasoningBudget(make_args(&chunks, &index), h);
        CHECK_FALSE(r.ok());
    }
}

// ---------------------------------------------------------------------------------------------
// Extra end-of-reasoning tags (BudgetEndTags). A forced template grammar (llama.cpp v1.1.1
// qwen3-coder handler) also leaves the reasoning block at "<tool_call>", so a budget that only
// knew "</think>" kept counting inside a tool call and tripped there; the resume then injected
// "</think>" where the grammar no longer allows it.
// ---------------------------------------------------------------------------------------------

TEST_CASE("reasoning budget end tags: an extra end tag finishes the span before it is counted") {
    ReasoningBudgetController ctl(3, /*start_in_thinking=*/true, {"<tool_call>"});
    CHECK(ctl.OnToken("a", 0) == Action::kContinue);
    CHECK(ctl.OnToken("b", 0) == Action::kContinue);
    CHECK_FALSE(ctl.finished());
    CHECK(ctl.OnToken("<tool_call>", 0) == Action::kContinue);  // the 3rd token: would have tripped
    CHECK(ctl.finished());
    CHECK_FALSE(ctl.tripped());
    CHECK(ctl.thinking_tokens() == 2);  // the end tag itself is not counted (upstream parity)
    CHECK(ctl.OnToken("x", 0) == Action::kContinue);
    CHECK_FALSE(ctl.tripped());
}

TEST_CASE("reasoning budget end tags: without the extra tag the same stream trips inside the call") {
    // The other half of the case above: "</think>"-only tracking counts "<tool_call>" as reasoning.
    ReasoningBudgetController ctl(3, /*start_in_thinking=*/true);
    CHECK(feed_until_trip(ctl, {"a", "b", "<tool_call>", "x"}) == 3u);
    CHECK(ctl.tripped());
}

TEST_CASE("reasoning budget end tags: a tag split across tokens is withheld, then delivered whole") {
    const BudgetEndTags tags{{"<tool_call>"}, {}};
    {
        // Budget reached on "<tool": the partial tag is withheld (and delays the trip); "_call>"
        // completes it, so the model closed its reasoning: no trip, nothing lost or reordered.
        BudgetTokenGate gate(2, /*start_in_thinking=*/true, 64, tags);
        const Driven d = drive(gate, {"a", "<tool", "_call>", "x"});
        CHECK(d.consumed == 4u);
        CHECK(d.stream == "a<tool_call>x");
        CHECK_FALSE(gate.tripped());
        CHECK(gate.controller().finished());
        CHECK(gate.TakeResumeTokens().empty());
    }
    {
        BudgetTokenGate gate(2, true, 64, tags);
        CHECK(std::string(gate.OnEvent(1, "a", 0).text) == "a");
        const BudgetTokenGate::Step held = gate.OnEvent(2, "<tool", 0);
        CHECK(held.verdict == Verdict::kDeliver);
        CHECK(held.text.empty());
        CHECK(gate.controller().held_close_tag_bytes() == 5u);
        const BudgetTokenGate::Step done = gate.OnEvent(3, "_call>", 0);
        CHECK(done.verdict == Verdict::kDeliver);
        CHECK(std::string(done.text) == "<tool_call>");
    }
    {
        // Same stream, "</think>" only: "<tool" is no prefix of "</think>", so it trips there.
        BudgetTokenGate gate(2, true, 64, {});
        const Driven d = drive(gate, {"a", "<tool", "_call>", "x"});
        CHECK(d.consumed == 2u);
        CHECK(gate.tripped());
        CHECK(d.stream == "a<tool");
    }
}

TEST_CASE("reasoning budget end tags: a partial tag that turns out not to be one is released") {
    BudgetTokenGate gate(10, /*start_in_thinking=*/true, 64, BudgetEndTags{{"<tool_call>"}, {}});
    CHECK(std::string(gate.OnEvent(1, "a", 0).text) == "a");
    CHECK(gate.OnEvent(2, "<to", 0).text.empty());
    CHECK(gate.controller().held_close_tag_bytes() == 3u);
    const BudgetTokenGate::Step released = gate.OnEvent(3, "x", 0);
    CHECK(std::string(released.text) == "<tox");
    CHECK(gate.controller().held_close_tag_bytes() == 0u);
    CHECK_FALSE(gate.controller().finished());
    CHECK(gate.controller().thinking_tokens() == 3);  // every token counted
}

TEST_CASE("reasoning budget end tags: a single-token end tag matches by id, also with empty text") {
    // drive() numbers tokens 100, 101, ...: the third token is id 102.
    for (const char* third : {"c", ""}) {
        const std::string piece(third);
        CAPTURE(piece);
        BudgetTokenGate gate(3, /*start_in_thinking=*/true, 64, BudgetEndTags{{}, {102}});
        const Driven d = drive(gate, {"a", "b", piece, "d"});
        CHECK(d.consumed == 4u);
        CHECK(d.stream == "ab" + piece + "d");
        CHECK_FALSE(gate.tripped());
        CHECK(gate.controller().finished());
        CHECK(gate.controller().thinking_tokens() == 2);
    }
    BudgetTokenGate no_ids(3, true, 64, {});
    const Driven d = drive(no_ids, {"a", "b", "c", "d"});
    CHECK(d.consumed == 3u);
    CHECK(no_ids.tripped());
}

TEST_CASE("reasoning budget end tags: partial extra tag at the wait bound is dropped, not re-fed") {
    // Mirrors the "</think>" case above for "<tool_call>": the budget is reached on "<", the wait
    // bound expires with "<tool_" held, which is neither delivered nor re-fed.
    BudgetTokenGate gate(2, true, 64, BudgetEndTags{{"<tool_call>"}, {}});
    const Driven d = drive(gate, {"a", "<", "t", "oo", "l_", "call>", "z"});
    CHECK(d.consumed == 5u);
    CHECK(d.stream == "a");
    REQUIRE(gate.tripped());
    CHECK_FALSE(gate.controller().tripped_mid_character());
    CHECK(gate.controller().held_close_tag_bytes() == 6u);
    std::vector<std::int32_t> resume_tokens = gate.TakeResumeTokens();
    CHECK(resume_tokens == std::vector<std::int32_t>{100});
    CHECK(gate.dropped_tail_tokens() == 4u);

    FakeResumeForGate fake;
    BudgetResumeArgs a;
    a.prompt = {1, 2, 3};
    a.generated = std::move(resume_tokens);
    a.dropped_tail_tokens = gate.dropped_tail_tokens();
    a.max_tokens = 64;
    a.on_chunk = [](const TokenChunk&) { return true; };
    REQUIRE(ResumeAfterReasoningBudget(std::move(a), fake.hooks()).ok());
    std::vector<std::int32_t> expected{1, 2, 3, 100};
    for (const char c : std::string("\n</think>\n\n")) expected.push_back(static_cast<unsigned char>(c));
    CHECK(fake.resumed_prompt == expected);
    REQUIRE(fake.delivered_visible.size() == 1u);
    CHECK(fake.delivered_visible[0] == "\n</think>\n\n");
}

TEST_CASE("reasoning budget resume: a refused close ends as max_tokens with nothing delivered or run") {
    FakeResume fake;
    std::vector<std::string> chunks;
    std::vector<std::uint64_t> index;
    BudgetResumeArgs a = make_args(&chunks, &index);
    fake.sink = a.on_chunk;
    BudgetResumeHooks h = fake.hooks();
    int admit_calls = 0;
    h.admit_close = [&admit_calls](std::span<const std::int32_t>) {
        ++admit_calls;
        return false;
    };
    auto r = ResumeAfterReasoningBudget(std::move(a), h);
    REQUIRE(r.ok());  // not an error: the stream already started, the cap is honoured
    CHECK(admit_calls == 1);
    CHECK(r.value().stop_reason == StopReason::max_tokens);
    CHECK(fake.run_calls == 0);
    CHECK(fake.delivered_visible.empty());
    CHECK(fake.delivered_reasoning.empty());
    CHECK(chunks.empty());
    CHECK(r.value().chunks == 4u);             // phase-1 chunks only
    CHECK(r.value().completion_tokens == 4u);  // phase-1 usage unchanged
}

TEST_CASE("reasoning budget resume: admit_close sees exactly the re-fed tokens plus the closer") {
    FakeResume fake;
    std::vector<std::string> chunks;
    std::vector<std::uint64_t> index;
    BudgetResumeArgs a = make_args(&chunks, &index);
    a.message = "wrap up";
    fake.sink = a.on_chunk;
    BudgetResumeHooks h = fake.hooks();
    std::vector<std::int32_t> seen;
    int admit_calls = 0;
    h.admit_close = [&](std::span<const std::int32_t> continuation) {
        ++admit_calls;
        seen.assign(continuation.begin(), continuation.end());
        return true;
    };
    REQUIRE(ResumeAfterReasoningBudget(std::move(a), h).ok());
    CHECK(admit_calls == 1);
    std::vector<std::int32_t> expected{10, 11, 12, 13};
    for (const char c : std::string("\nwrap up") + kCloser) expected.push_back(static_cast<unsigned char>(c));
    CHECK(seen == expected);
    std::vector<std::int32_t> prompt_then_continuation{1, 2, 3};
    prompt_then_continuation.insert(prompt_then_continuation.end(), expected.begin(), expected.end());
    CHECK(fake.resumed_prompt == prompt_then_continuation);
    CHECK(fake.run_calls == 1);

    // Not consulted when max_tokens is already spent (that check comes first).
    FakeResume spent;
    BudgetResumeArgs b = make_args(&chunks, &index);
    b.max_tokens = 4;
    BudgetResumeHooks hs = spent.hooks();
    int spent_calls = 0;
    hs.admit_close = [&spent_calls](std::span<const std::int32_t>) {
        ++spent_calls;
        return true;
    };
    auto rs = ResumeAfterReasoningBudget(std::move(b), hs);
    REQUIRE(rs.ok());
    CHECK(spent_calls == 0);
    CHECK(rs.value().stop_reason == StopReason::max_tokens);
}

TEST_CASE("reasoning budget resume: an unset admit_close resumes exactly as before") {
    std::vector<std::string> chunks;
    std::vector<std::uint64_t> index;
    FakeResume with_admit;
    BudgetResumeArgs a = make_args(&chunks, &index);
    BudgetResumeHooks ha = with_admit.hooks();
    ha.admit_close = [](std::span<const std::int32_t>) { return true; };
    auto ra = ResumeAfterReasoningBudget(std::move(a), ha);

    FakeResume without;
    BudgetResumeArgs b = make_args(&chunks, &index);
    BudgetResumeHooks hb = without.hooks();
    REQUIRE_FALSE(static_cast<bool>(hb.admit_close));
    auto rb = ResumeAfterReasoningBudget(std::move(b), hb);

    REQUIRE(ra.ok());
    REQUIRE(rb.ok());
    CHECK(without.run_calls == 1);
    CHECK(without.resumed_prompt == with_admit.resumed_prompt);
    CHECK(without.resumed_max_tokens == with_admit.resumed_max_tokens);
    CHECK(without.delivered_visible == with_admit.delivered_visible);
    CHECK(rb.value().stop_reason == ra.value().stop_reason);
    CHECK(rb.value().completion_tokens == ra.value().completion_tokens);
}

TEST_CASE("reasoning budget resume: on_closer gets the closer segments once, just before the closer is delivered") {
    FakeResume fake;
    std::vector<std::string> chunks;
    std::vector<std::uint64_t> index;
    BudgetResumeArgs a = make_args(&chunks, &index);
    a.message = "wrap up";
    fake.sink = a.on_chunk;
    BudgetResumeHooks h = fake.hooks();
    std::vector<std::string> order;
    const auto inner_deliver = h.deliver;
    h.deliver = [&](std::string_view visible, std::string_view reasoning) {
        order.emplace_back("deliver");
        return inner_deliver(visible, reasoning);
    };
    std::vector<std::string> seg_texts;
    std::vector<std::vector<std::int32_t>> seg_tokens;
    h.on_closer = [&](std::span<const BudgetCloserSegment> segments) {
        order.emplace_back("on_closer");
        for (const BudgetCloserSegment& s : segments) {
            seg_texts.emplace_back(s.text);
            seg_tokens.emplace_back(s.tokens.begin(), s.tokens.end());
        }
    };
    REQUIRE(ResumeAfterReasoningBudget(std::move(a), h).ok());
    CHECK(order == std::vector<std::string>{"on_closer", "deliver"});
    // The segments are BuildBudgetCloseSegments' texts with the tokens hooks.tokenize gave each.
    REQUIRE(seg_texts.size() == 2u);
    CHECK(seg_texts[0] == "\nwrap up");
    CHECK(seg_texts[1] == kCloser);
    REQUIRE(seg_tokens.size() == 2u);
    for (std::size_t i = 0; i < 2u; ++i) {
        std::vector<std::int32_t> want;
        for (const char c : seg_texts[i]) want.push_back(static_cast<unsigned char>(c));
        CHECK(seg_tokens[i] == want);
    }
    REQUIRE(fake.delivered_visible.size() == 1u);
    CHECK(fake.delivered_visible[0] == "\nwrap up" + kCloser);
}

TEST_CASE("reasoning budget resume: on_closer is not called when no closer is delivered") {
    std::vector<std::string> chunks;
    std::vector<std::uint64_t> index;
    {
        // A refused close: neither the closer hook nor deliver runs.
        FakeResume fake;
        BudgetResumeArgs a = make_args(&chunks, &index);
        fake.sink = a.on_chunk;
        BudgetResumeHooks h = fake.hooks();
        int closer_calls = 0;
        h.on_closer = [&closer_calls](std::span<const BudgetCloserSegment>) { ++closer_calls; };
        h.admit_close = [](std::span<const std::int32_t>) { return false; };
        auto r = ResumeAfterReasoningBudget(std::move(a), h);
        REQUIRE(r.ok());
        CHECK(r.value().stop_reason == StopReason::max_tokens);
        CHECK(closer_calls == 0);
        CHECK(fake.delivered_visible.empty());
        CHECK(fake.run_calls == 0);
    }
    {
        // max_tokens already spent.
        FakeResume fake;
        BudgetResumeArgs a = make_args(&chunks, &index);
        a.max_tokens = 4;
        BudgetResumeHooks h = fake.hooks();
        int closer_calls = 0;
        h.on_closer = [&closer_calls](std::span<const BudgetCloserSegment>) { ++closer_calls; };
        REQUIRE(ResumeAfterReasoningBudget(std::move(a), h).ok());
        CHECK(closer_calls == 0);
    }
    {
        // separate_reasoning delivers only the message as reasoning, never the closer text.
        FakeResume fake;
        BudgetResumeArgs a = make_args(&chunks, &index);
        a.message = "wrap up";
        a.separate_reasoning = true;
        BudgetResumeHooks h = fake.hooks();
        int closer_calls = 0;
        h.on_closer = [&closer_calls](std::span<const BudgetCloserSegment>) { ++closer_calls; };
        REQUIRE(ResumeAfterReasoningBudget(std::move(a), h).ok());
        CHECK(closer_calls == 0);
        CHECK(fake.run_calls == 1);
    }
}

TEST_CASE("reasoning budget resume: an unset on_closer resumes exactly as before") {
    std::vector<std::string> chunks;
    std::vector<std::uint64_t> index;
    FakeResume with_hook;
    BudgetResumeArgs a = make_args(&chunks, &index);
    BudgetResumeHooks ha = with_hook.hooks();
    int closer_calls = 0;
    ha.on_closer = [&closer_calls](std::span<const BudgetCloserSegment>) { ++closer_calls; };
    auto ra = ResumeAfterReasoningBudget(std::move(a), ha);

    FakeResume without;
    BudgetResumeArgs b = make_args(&chunks, &index);
    BudgetResumeHooks hb = without.hooks();
    REQUIRE_FALSE(static_cast<bool>(hb.on_closer));
    auto rb = ResumeAfterReasoningBudget(std::move(b), hb);

    REQUIRE(ra.ok());
    REQUIRE(rb.ok());
    CHECK(closer_calls == 1);
    CHECK(without.run_calls == 1);
    CHECK(without.resumed_prompt == with_hook.resumed_prompt);
    CHECK(without.resumed_max_tokens == with_hook.resumed_max_tokens);
    CHECK(without.delivered_visible == with_hook.delivered_visible);
    CHECK(rb.value().stop_reason == ra.value().stop_reason);
    CHECK(rb.value().chunks == ra.value().chunks);
    CHECK(rb.value().completion_tokens == ra.value().completion_tokens);
}
