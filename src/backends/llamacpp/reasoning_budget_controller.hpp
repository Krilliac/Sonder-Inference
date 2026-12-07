// Internal: in-process reasoning budget for the llamacpp backend.
//
// llamaserver forwards `reasoning_budget_tokens` to an upstream llama-server
// that enforces it. The in-process llama.cpp backend has no such server, so the
// adapter enforces the budget itself:
//
//   * ResolveReasoningBudget() turns the request into a token cap
//     (explicit budget > enable_thinking=false > reasoning_effort mapping).
//   * ReasoningBudgetController watches the generated text pieces, tracks the
//     first <think>...</think> span and reports when the cap is reached, on a
//     UTF-8 character boundary and outside a partial end tag. A forced template
//     grammar may also end reasoning at other markers (BudgetEndTags, e.g. the
//     qwen3-coder handler's "<tool_call>"); those end the budgeted span too.
//   * BudgetTokenGate wraps it for the Generate callback: it decides per token
//     event what is delivered, collects the sampled ids to re-feed and drops
//     what must not follow a trip.
//   * The adapter then stops decoding, appends BuildBudgetCloseSegments() (the
//     optional budget message plus "</think>") to prompt + generated tokens and
//     resumes decoding so the model writes its visible answer.
//
// Pure logic, no model weights, no I/O. One controller per request, used from
// the single thread that runs the generation callback.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "llamacpp_internal.hpp"
#include "reasoning_budget_end_tags.hpp"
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

inline bool HasNonWhitespace(std::string_view s) noexcept {
    for (const char c : s) {
        if (c != ' ' && c != '\t' && c != '\r' && c != '\n') return true;
    }
    return false;
}

inline bool BudgetMessageContainsCloseTag(std::string_view message) noexcept {
    return message.find("</think>") != std::string_view::npos;
}

// Tokens the budget trip may be delayed past the budget so it lands on a clean
// boundary: the end of a UTF-8 character and not inside a partial end tag.
// A valid 4-byte character sent one byte per token completes on exactly the
// third extra token, so valid text never reaches the bound.
inline constexpr int kBudgetUtf8WaitTokens = 3;

class ReasoningBudgetController {
public:
    enum class Action { kContinue, kForceClose };

    // `end_tags`: extra end-of-reasoning texts (BudgetEndTags::texts). Empty entries and entries
    // containing "</think>" are ignored (the splitter owns that tag). With no extra tags the
    // controller behaves exactly as with "</think>" alone and does no extra work per token.
    ReasoningBudgetController(std::int64_t budget_tokens, bool start_in_thinking,
                              std::vector<std::string> end_tags = {})
        : budget_(budget_tokens < 0 ? 0 : budget_tokens), tracker_(start_in_thinking) {
        for (std::string& tag : end_tags) {
            if (tag.empty() || tag.find("</think>") != std::string::npos) continue;
            if (std::find(end_tags_.begin(), end_tags_.end(), tag) != end_tags_.end()) continue;
            max_end_tag_len_ = std::max(max_end_tag_len_, tag.size());
            end_tags_.push_back(std::move(tag));
        }
    }

    // Feed each generated token in order. `text` is the UTF-8-complete text the
    // token released (TokenEvent::text) and `utf8_pending_bytes` the bytes of an
    // incomplete character the runtime still holds back after it
    // (TokenEvent::utf8_pending_bytes).
    //
    // kForceClose is returned once, while the first reasoning span is still
    // open, on the first token at or past the budget that leaves no pending
    // UTF-8 bytes and no partial end tag held. The trip is at
    // most kBudgetUtf8WaitTokens tokens late; when the bound expires it trips
    // anyway (tripped_mid_character() / held_close_tag_bytes() report it). If
    // the model completes "</think>" during the wait it closed its own block and
    // there is no trip. Afterwards the controller is inert.
    // When the prompt did not open <think>, only a block that opens at the
    // start of the completion (leading whitespace allowed) is budgeted.
    //
    // Extra end tags: a token whose text completes one of them (possibly across
    // tokens), or that the caller marks with `end_token` (a single-token end tag
    // sampled by id), ends the span like "</think>": finished, no trip, and the
    // token is not counted (upstream common/reasoning-budget.cpp advances its end
    // matcher before counting). Only tokens that arrive while the span is already
    // open are scanned: text after a <think> opened in the same token is not.
    // A proper prefix of an extra tag at the end of the text is held like a
    // partial "</think>" (held_close_tag_bytes()), so the trip waits past it.
    Action OnToken(std::string_view text, std::size_t utf8_pending_bytes, bool end_token = false) {
        if (finished_) return Action::kContinue;
        const bool was_thinking = tracker_.in_thinking();
        const ThinkingSplitResult split = tracker_.Push(text);
        const bool is_thinking = tracker_.in_thinking();
        held_close_tag_bytes_ = 0;
        end_held_ = 0;
        if (!was_thinking && HasNonWhitespace(split.text)) {
            finished_ = true;  // visible text before any <think>: not a leading reasoning block
            return Action::kContinue;
        }
        if (was_thinking && !is_thinking) {
            finished_ = true;  // the model closed its own reasoning
            return Action::kContinue;
        }
        if (was_thinking && (end_token || MatchEndTag(text))) {
            finished_ = true;  // an extra end tag (e.g. "<tool_call>") closed the reasoning
            end_held_ = 0;
            return Action::kContinue;
        }
        if (was_thinking) ++thinking_tokens_;
        if (!is_thinking) return Action::kContinue;
        // Inside the block the splitter holds back nothing but a proper prefix of "</think>", and the
        // extra-tag matcher a proper prefix of an extra tag. Both are suffixes of the same released
        // text, so the longer one covers the other.
        held_close_tag_bytes_ = std::max(tracker_.pending(), end_held_);
        if (thinking_tokens_ >= budget_) {
            const bool clean = utf8_pending_bytes == 0 && held_close_tag_bytes_ == 0;
            if (clean || boundary_wait_ >= kBudgetUtf8WaitTokens) {
                finished_ = true;
                tripped_ = true;
                tripped_mid_character_ = utf8_pending_bytes != 0;
                return Action::kForceClose;
            }
            ++boundary_wait_;
        }
        return Action::kContinue;
    }

    [[nodiscard]] bool tripped() const noexcept { return tripped_; }
    [[nodiscard]] bool finished() const noexcept { return finished_; }
    // The trip came from the wait bound with UTF-8 bytes still pending.
    [[nodiscard]] bool tripped_mid_character() const noexcept { return tripped_mid_character_; }
    // Bytes of a partial end tag ("</think>" or an extra end tag) held after the
    // last budgeted token (0 outside the budgeted block and once the block is no
    // longer budgeted). After a trip: the partial tag held at the trip, which the
    // closer replaces.
    [[nodiscard]] std::size_t held_close_tag_bytes() const noexcept { return held_close_tag_bytes_; }
    [[nodiscard]] std::int64_t thinking_tokens() const noexcept { return thinking_tokens_; }

private:
    // Advances the extra-tag matcher over `text` (released after the previous token). True when an
    // extra tag completed; otherwise end_held_ = the longest proper tag prefix ending the window.
    // The window is the last max_end_tag_len_-1 bytes seen plus `text`, so a tag split across any
    // number of tokens is found. No allocation once window_ has grown to its working size.
    bool MatchEndTag(std::string_view text) {
        if (end_tags_.empty()) return false;
        window_.assign(end_tail_);
        window_.append(text.data(), text.size());
        const std::string_view w(window_);
        for (const std::string& tag : end_tags_) {
            if (w.find(tag) != std::string_view::npos) return true;
        }
        std::size_t held = 0;
        for (const std::string& tag : end_tags_) {
            held = std::max(held, TrailingTagPrefixLength(w, tag));
        }
        end_held_ = held;
        const std::size_t keep = std::min(w.size(), max_end_tag_len_ - 1);
        end_tail_.assign(w.substr(w.size() - keep));
        return false;
    }

    // Longest proper prefix of `tag` that is a suffix of `s` (ThinkingStreamSplitter's rule).
    static std::size_t TrailingTagPrefixLength(std::string_view s, std::string_view tag) noexcept {
        const std::size_t limit = std::min(s.size(), tag.size() - 1);
        for (std::size_t k = limit; k > 0; --k) {
            if (s.substr(s.size() - k) == tag.substr(0, k)) return k;
        }
        return 0;
    }

    std::int64_t budget_;
    ThinkingStreamSplitter tracker_;
    std::vector<std::string> end_tags_;  // extra end tags, non-empty, deduplicated
    std::size_t max_end_tag_len_ = 0;
    std::string end_tail_;               // last max_end_tag_len_-1 bytes scanned inside the span
    std::string window_;                 // scratch: end_tail_ + the current text
    std::size_t end_held_ = 0;           // partial extra tag ending the text scanned so far
    std::int64_t thinking_tokens_ = 0;
    std::size_t held_close_tag_bytes_ = 0;
    int boundary_wait_ = 0;
    bool finished_ = false;
    bool tripped_ = false;
    bool tripped_mid_character_ = false;
};

// Per-event budget glue for the Generate callback in llamacpp_core_backend.cpp.
// Call OnEvent first for every lc::TokenEvent and deliver Step::text (not
// ev.text) downstream.
//
// While the budgeted block is open, the bytes of a partial end tag ("</think>"
// or one of the BudgetEndTags texts) are withheld from delivery until the
// controller resolves them: they are delivered once the tag completes or turns
// out not to be a tag, and discarded on a budget trip (the injected closer
// replaces them, so the tag is never doubled). TakeHeld() returns withheld bytes
// at the end of a generation that did not trip.
//
// Ownership: owns the controller, the end tags, the sampled-token list and the
// withheld bytes. One gate per request, used only from the thread that runs the
// Generate callback. Movable, not meant to be shared.
class BudgetTokenGate {
public:
    enum class Verdict { kDeliver, kDeliverThenStop, kDrop };
    struct Step {
        Verdict verdict = Verdict::kDeliver;
        // Text to deliver for this event. Views either the `text` argument or a
        // gate-owned buffer: valid until the next OnEvent/TakeHeld call and only
        // while the `text` argument is alive.
        std::string_view text;
    };

    // `end_tags` has no default on purpose: every caller must say which extra end-of-reasoning
    // markers its plan has (BudgetEndTags{} = "</think>" only, the legacy / lazy / caller-grammar
    // case; PlanBudgetEndTags() for a forced template grammar), so a new construction site cannot
    // silently miss them.
    BudgetTokenGate(std::int64_t budget_tokens, bool start_in_thinking, std::size_t max_tokens_hint,
                    BudgetEndTags end_tags)
        : ctl_(budget_tokens, start_in_thinking, std::move(end_tags.texts)),
          end_token_ids_(std::move(end_tags.token_ids)) {
        const auto want = static_cast<std::size_t>(std::clamp<std::int64_t>(budget_tokens, 0, 4096)) + 16u;
        sampled_.reserve(std::min(want, max_tokens_hint));
    }

    Step OnEvent(std::int32_t token, std::string_view text, std::size_t utf8_pending_bytes) {
        // After a trip nothing more reaches the consumer. token < 0 is the runtime's
        // end-of-generation flush of undecoded UTF-8 bytes, which can never be
        // completed (the closer follows); token >= 0 is defensive, nothing is
        // sampled after the stop.
        if (ctl_.tripped()) return {Verdict::kDrop, {}};
        // Not tripped: the flush is delivered as before, after any withheld bytes.
        if (token < 0) return {Verdict::kDeliver, Release(text, 0)};
        if (ctl_.finished()) return {Verdict::kDeliver, Release(text, 0)};  // not budgeted any more
        sampled_.push_back(token);
        // Raw bytes this token added: what it released plus the change in pending UTF-8 bytes.
        raw_bytes_ = raw_bytes_ + text.size() + utf8_pending_bytes - prev_pending_;
        prev_pending_ = utf8_pending_bytes;
        // A handful of ids at most (one per single-token end tag): a linear scan.
        const bool end_token = !end_token_ids_.empty() &&
                               std::find(end_token_ids_.begin(), end_token_ids_.end(), token) != end_token_ids_.end();
        const auto action = ctl_.OnToken(text, utf8_pending_bytes, end_token);
        const std::size_t held_tag = ctl_.held_close_tag_bytes();
        // Unreleased bytes (held tag + pending UTF-8) are always a suffix of the raw stream.
        const std::uint64_t unreleased = static_cast<std::uint64_t>(held_tag) + utf8_pending_bytes;
        if (unreleased == 0) {
            open_token_ends_.clear();  // everything so far reached the consumer
        } else {
            open_token_ends_.push_back(raw_bytes_);
        }
        if (action == ReasoningBudgetController::Action::kForceClose) {
            unreleased_at_trip_ = unreleased;
            const Step step{Verdict::kDeliverThenStop, Release(text, held_tag)};
            hold_.clear();  // a partial end tag at the trip is never delivered
            return step;
        }
        if (ctl_.finished()) {
            // The model closed its own block (or wrote visible text first): nothing to re-feed.
            sampled_.clear();
            sampled_.shrink_to_fit();
            open_token_ends_.clear();
            open_token_ends_.shrink_to_fit();
            return {Verdict::kDeliver, Release(text, 0)};
        }
        return {Verdict::kDeliver, Release(text, held_tag)};
    }

    [[nodiscard]] bool tripped() const noexcept { return ctl_.tripped(); }
    [[nodiscard]] const ReasoningBudgetController& controller() const noexcept { return ctl_; }

    // Withheld partial-tag bytes, for delivery at the end of a generation that
    // did not trip (always empty after a trip).
    std::string TakeHeld() { return std::exchange(hold_, std::string{}); }

    // Sampled ids to re-feed after a trip. The trailing tokens that still had bytes
    // unreleased at the trip (an open character or a partial end tag) are left
    // out, so neither the open bytes nor a doubled tag reach the resumed prompt.
    // Tokens whose bytes all reached the consumer are kept, even when a hold that
    // started at them was released later. A token that released some text and also
    // started the final hold is left out whole. Call once.
    std::vector<std::int32_t> TakeResumeTokens() {
        const std::uint64_t first_unreleased = raw_bytes_ - unreleased_at_trip_;
        std::size_t open_tokens = 0;
        for (auto it = open_token_ends_.rbegin(); it != open_token_ends_.rend() && *it > first_unreleased; ++it) {
            ++open_tokens;
        }
        dropped_tail_tokens_ = std::min(open_tokens, sampled_.size());
        sampled_.resize(sampled_.size() - dropped_tail_tokens_);
        return std::move(sampled_);
    }
    // Sampled tokens TakeResumeTokens() left out (they still count toward max_tokens).
    [[nodiscard]] std::size_t dropped_tail_tokens() const noexcept { return dropped_tail_tokens_; }

private:
    // Returns hold_ + text minus its last `keep` bytes and makes those bytes the
    // new hold_. No copy in the common case (nothing withheld before or after).
    std::string_view Release(std::string_view text, std::size_t keep) {
        if (hold_.empty() && keep == 0) return text;
        buf_.assign(hold_);
        buf_.append(text.data(), text.size());
        keep = std::min(keep, buf_.size());
        hold_.assign(buf_, buf_.size() - keep, keep);
        buf_.resize(buf_.size() - keep);
        return buf_;
    }

    ReasoningBudgetController ctl_;
    std::vector<std::int32_t> end_token_ids_;  // BudgetEndTags::token_ids
    std::vector<std::int32_t> sampled_;
    std::string hold_;  // partial end-tag bytes withheld from delivery
    std::string buf_;   // backing store for Step::text when hold_ is involved
    // Raw-stream end offset of each trailing token since the last moment nothing
    // was unreleased; cleared at every clean token. Usually a few entries, but a
    // stream that keeps one byte unreleased on every token (e.g. "<<<<") grows it
    // by one per token, bounded like sampled_ by the budget plus the UTF-8 wait.
    std::vector<std::uint64_t> open_token_ends_;
    std::uint64_t raw_bytes_ = 0;          // raw bytes of all budgeted tokens so far
    std::size_t prev_pending_ = 0;         // utf8_pending_bytes after the previous token
    std::uint64_t unreleased_at_trip_ = 0; // held tag + pending UTF-8 bytes at the trip
    std::size_t dropped_tail_tokens_ = 0;
};

// End of a generation that did not trip: the gate's withheld partial-tag bytes
// are ordinary text again. They go through `stop` exactly as they would have at
// their own token without a budget. Returns the text now safe to deliver;
// `completed_stop` is true when these bytes completed a stop sequence (the
// caller then ends as stop_sequence, like a mid-stream match).
struct HeldRelease {
    std::string text;
    bool completed_stop = false;
};

inline HeldRelease ReleaseHeldThroughStop(BudgetTokenGate& gate, StopSequenceFilter& stop) {
    HeldRelease out;
    const bool was_matched = stop.matched();
    out.text = stop.Push(gate.TakeHeld());
    out.completed_stop = !was_matched && stop.matched();
    return out;
}

}  // namespace sonder::inference::llamacpp_detail
