// Internal: in-process reasoning budget for the llamacpp backend.
//
// llamaserver forwards `reasoning_budget_tokens` to an upstream llama-server
// that enforces it. The in-process llama.cpp backend has no such server, so the
// adapter enforces the budget itself:
//
//   * ResolveReasoningBudget() turns the request into a token cap
//     (explicit budget > enable_thinking=false > reasoning_effort mapping).
//   * ReasoningBudgetController watches the generated text pieces, tracks the
//     first <think>...</think> span and reports when the cap is reached.
//   * The adapter then stops decoding, appends BuildBudgetCloseSegments() (the
//     optional budget message plus "</think>") to prompt + generated tokens and
//     resumes decoding so the model writes its visible answer.
//
// Pure logic, no model weights, no I/O. One controller per request, used from
// the single thread that runs the generation callback.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "llamacpp_internal.hpp"
#include "sonder/inference/backend.hpp"

namespace sonder::inference::llamacpp_detail {

struct ResolvedReasoningBudget {
    std::int64_t tokens = 0;  // >= 0; the maximum number of reasoning tokens
    std::string message;      // optional text placed before the closing tag
};

// reasoning_effort -> reasoning token cap. Sonder-chosen defaults (llama.cpp has
// no effort scale of its own). Unknown strings and "xhigh" mean no cap, which is
// what an unrecognised effort did before this mapping existed.
inline std::optional<std::int64_t> ReasoningEffortToBudget(std::string_view effort) noexcept {
    if (effort == "none") return 0;
    if (effort == "minimal") return 512;
    if (effort == "low") return 1024;
    if (effort == "medium") return 4096;
    if (effort == "high") return 16384;
    return std::nullopt;
}

// nullopt = leave generation exactly as it is today (no cap, no controller).
inline std::optional<ResolvedReasoningBudget> ResolveReasoningBudget(const ChatRequest& request) {
    std::optional<std::int64_t> tokens;
    if (request.reasoning_budget_tokens.has_value()) {
        // Explicit budget wins; -1 means unlimited.
        if (*request.reasoning_budget_tokens < 0) return std::nullopt;
        tokens = *request.reasoning_budget_tokens;
    } else if (request.thinking.enable_thinking.has_value() && !*request.thinking.enable_thinking) {
        tokens = 0;
    } else if (request.thinking.reasoning_effort.has_value()) {
        tokens = ReasoningEffortToBudget(*request.thinking.reasoning_effort);
    }
    if (!tokens) return std::nullopt;
    ResolvedReasoningBudget out;
    out.tokens = *tokens;
    if (request.reasoning_budget_message) out.message = *request.reasoning_budget_message;
    return out;
}

// Segments that close an open reasoning block. The message is request-supplied
// text, so it is tokenized with parse_special=false; only the template-like
// closing tag is trusted.
inline std::vector<ChatPromptSegment> BuildBudgetCloseSegments(std::string_view message) {
    std::vector<ChatPromptSegment> out;
    if (!message.empty()) {
        std::string text = "\n";
        text.append(message);
        out.push_back(ChatPromptSegment{std::move(text), /*parse_special=*/false});
    }
    out.push_back(ChatPromptSegment{"\n</think>\n\n", /*parse_special=*/true});
    return out;
}

// A budget of zero on a prompt whose generation prompt already opened <think>
// is applied before decoding: the block is closed in the prompt. Returns true
// when segments were appended (the splitter must then not start in thinking).
inline bool ApplyBudgetZeroClose(std::vector<ChatPromptSegment>& segments, std::string_view message) {
    if (!PromptEndsInsideThink(segments)) return false;
    for (auto& seg : BuildBudgetCloseSegments(message)) segments.push_back(std::move(seg));
    return true;
}

// Number of trailing bytes of `s` that form an incomplete UTF-8 sequence (0 when
// `s` ends on a character boundary or in bytes that cannot start a sequence).
inline std::size_t Utf8IncompleteTail(std::string_view s) noexcept {
    const std::size_t n = s.size();
    const std::size_t max_back = n < 3 ? n : 3;
    for (std::size_t back = 1; back <= max_back; ++back) {
        const auto c = static_cast<unsigned char>(s[n - back]);
        if ((c & 0xC0u) == 0x80u) continue;  // continuation byte, look further back
        const std::size_t need = c >= 0xF0u ? 4u : c >= 0xE0u ? 3u : c >= 0xC0u ? 2u : 1u;
        return need > back ? back : 0u;
    }
    return 0;
}

inline bool HasNonWhitespace(std::string_view s) noexcept {
    for (const char c : s) {
        if (c != ' ' && c != '\t' && c != '\r' && c != '\n') return true;
    }
    return false;
}

inline bool BudgetMessageContainsCloseTag(std::string_view message) noexcept {
    return message.find("</think>") != std::string_view::npos;
}

class ReasoningBudgetController {
public:
    enum class Action { kContinue, kForceClose };

    ReasoningBudgetController(std::int64_t budget_tokens, bool start_in_thinking)
        : budget_(budget_tokens < 0 ? 0 : budget_tokens), tracker_(start_in_thinking) {}

    // Feed the text piece of each generated token, in order. kForceClose is
    // returned once, on the token that exhausts the budget while the first
    // reasoning span is still open and the text so far ends on a UTF-8
    // character boundary (a budget that is exhausted mid-character waits for
    // the token that completes it); afterwards the controller is inert.
    // When the prompt did not open <think>, only a block that opens at the
    // start of the completion (leading whitespace allowed) is budgeted.
    Action OnToken(std::string_view piece) {
        if (finished_) return Action::kContinue;
        const bool was_thinking = tracker_.in_thinking();
        const ThinkingSplitResult split = tracker_.Push(piece);
        const bool is_thinking = tracker_.in_thinking();
        if (!was_thinking && HasNonWhitespace(split.text)) {
            finished_ = true;  // visible text before any <think>: not a leading reasoning block
            return Action::kContinue;
        }
        if (was_thinking && !is_thinking) {
            finished_ = true;  // the model closed its own reasoning
            return Action::kContinue;
        }
        if (was_thinking) ++thinking_tokens_;
        if (is_thinking) {
            utf8_tail_.append(piece);
            const std::size_t keep = Utf8IncompleteTail(utf8_tail_);
            if (keep < utf8_tail_.size()) utf8_tail_.erase(0, utf8_tail_.size() - keep);
            if (thinking_tokens_ >= budget_ && utf8_tail_.empty()) {
                finished_ = true;
                tripped_ = true;
                return Action::kForceClose;
            }
        }
        return Action::kContinue;
    }

    [[nodiscard]] bool tripped() const noexcept { return tripped_; }
    [[nodiscard]] std::int64_t thinking_tokens() const noexcept { return thinking_tokens_; }

private:
    std::int64_t budget_;
    ThinkingStreamSplitter tracker_;
    std::int64_t thinking_tokens_ = 0;
    std::string utf8_tail_;
    bool finished_ = false;
    bool tripped_ = false;
};

}  // namespace sonder::inference::llamacpp_detail
