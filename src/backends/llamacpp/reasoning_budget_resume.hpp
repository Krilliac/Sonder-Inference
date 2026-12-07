// Internal: the "resume after the reasoning budget tripped" step of the
// llamacpp backend, factored out of run_tokens() so it can be tested with a
// fake runtime (no model weights).
//
// Accounting rules (kept in one place):
//   * The budget closer ("\n<message>\n</think>\n\n") is injected prompt-side
//     text. Its tokens are not completion_tokens, but they use part of the
//     max_tokens reservation: the engine sized prompt + max_tokens to fit the
//     context and the KV pool, and the closer has to stay inside that footprint.
//   * `generated` holds the sampled tokens of the first phase that are re-fed
//     (valid ids only); `dropped_tail_tokens` counts sampled tokens that are not
//     (a character or partial "</think>" still open at the trip). Both count
//     toward max_tokens. Resumed max_tokens is
//     max_tokens - generated - dropped_tail_tokens - closer, further limited so
//     prompt + generated + closer + resumed fits `context_limit`. The merged
//     completion_tokens never exceeds the caller's max_tokens.
//   * These checks run before the closer is delivered. When nothing is left
//     (max_tokens spent, or prompt + generated + closer + 1 does not fit
//     `context_limit`) the request ends as StopReason::max_tokens (what it
//     would have done without a budget) instead of an error, and the closer is
//     neither injected nor delivered.
//   * Then the optional admit_close hook sees the continuation the resumed run
//     would carry past the phase-1 prompt (generated + closer). A forced
//     template grammar that cannot take the closer there (the trip landed
//     where the grammar no longer allows "</think>") refuses it: the request
//     also ends as StopReason::max_tokens, the reasoning cap honoured, with
//     nothing injected, delivered or run.
//   * When the closer is delivered as text (separate_reasoning off), the optional
//     on_closer hook sees its segments and their tokens just before: a consumer
//     that tracks the sampled ids (ChatTokenTrack) records the closer's ids, so a
//     parser that matches "</think>" by id sees it.
//   * The flush and closer hooks deliver chunks themselves and report how many
//     (each took the next chunk index). Those count in `chunks`, and the
//     resumed phase's indices start after them, so the stream stays contiguous
//     across the injected closer.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "reasoning_budget_controller.hpp"
#include "sonder/inference/backend.hpp"
#include "sonder/inference/error.hpp"

namespace sonder::inference::llamacpp_detail {

// One segment of the budget closer as BudgetResumeHooks::on_closer sees it: its text and the
// tokens hooks.tokenize produced for it. Views, valid only during the on_closer call.
struct BudgetCloserSegment {
    std::string_view text;
    std::span<const std::int32_t> tokens;
};

// What a delivery hook did: whether the consumer wants more, and how many
// chunks it delivered (each one used the next chunk index).
struct BudgetDelivery {
    bool keep_going = true;
    std::uint64_t chunks = 0;
};

struct BudgetResumeHooks {
    // Tokenize request-independent text; parse_special per segment.
    std::function<Status(std::string_view text, bool parse_special, std::vector<std::int32_t>& out)> tokenize;
    // Flush any held-back stop/splitter bytes of phase 1.
    std::function<BudgetDelivery()> flush_pending;
    // Deliver injected closer text (visible and/or reasoning).
    std::function<BudgetDelivery(std::string_view visible, std::string_view reasoning)> deliver;
    // Optional (empty = admit). Called once, after the max_tokens / context checks and before any
    // closer delivery, with `continuation` = the re-fed tokens followed by the closer (exactly what
    // the resumed prompt appends to the phase-1 prompt; valid only during the call). False refuses
    // the close: the request ends as StopReason::max_tokens without delivering or running anything.
    std::function<bool(std::span<const std::int32_t> continuation)> admit_close;
    // Optional. Called once with the closer's segments, immediately before `deliver` gets the
    // closer text (separate_reasoning off only: that is the only branch that delivers the closer
    // as text), so a consumer that tracks token ids can record the closer's ids first. Not called
    // when the close is refused or nothing is left (no closer is delivered then).
    std::function<void(std::span<const BudgetCloserSegment> segments)> on_closer;
    // Decode the resumed prompt with the given max_tokens, forwarding chunks to `on_chunk`.
    std::function<Result<GenerateStats>(std::vector<std::int32_t> prompt, std::int32_t max_tokens,
                                        const TokenCallback& on_chunk)>
        run;
};

struct BudgetResumeArgs {
    std::vector<std::int32_t> prompt;     // phase-1 prompt, consumed
    std::vector<std::int32_t> generated;  // phase-1 sampled tokens to re-feed (ids >= 0 only)
    std::size_t dropped_tail_tokens = 0;  // sampled in phase 1, not re-fed
    std::int32_t max_tokens = 0;          // caller's total cap
    std::uint64_t context_limit = 0;      // min(loaded per-sequence context, request num_ctx); 0 = unknown
    std::string_view message;             // budget message ("" = none)
    bool separate_reasoning = false;
    GenerateStats stats;                  // phase-1 stats, returned/merged
    TokenCallback on_chunk;               // the caller's chunk callback (may be empty)
};

inline Result<GenerateStats> ResumeAfterReasoningBudget(BudgetResumeArgs args, const BudgetResumeHooks& hooks) {
    GenerateStats stats = std::move(args.stats);
    const BudgetDelivery flushed = hooks.flush_pending();
    stats.chunks += flushed.chunks;
    if (!flushed.keep_going) {
        stats.stop_reason = StopReason::callback;
        return stats;
    }
    std::vector<std::int32_t> closer;
    std::string closer_text;
    // Each segment's own tokens are kept for on_closer (at most two segments).
    const std::vector<ChatPromptSegment> segments = BuildBudgetCloseSegments(args.message);
    std::vector<std::vector<std::int32_t>> segment_tokens(segments.size());
    for (std::size_t i = 0; i < segments.size(); ++i) {
        const ChatPromptSegment& seg = segments[i];
        if (Status s = hooks.tokenize(seg.text, seg.parse_special, segment_tokens[i]); !s.ok()) return s;
        closer.insert(closer.end(), segment_tokens[i].begin(), segment_tokens[i].end());
        closer_text += seg.text;
    }
    const std::uint64_t prefix =
        static_cast<std::uint64_t>(args.prompt.size()) + args.generated.size() + closer.size();
    std::int64_t remaining = static_cast<std::int64_t>(args.max_tokens) -
                             static_cast<std::int64_t>(args.generated.size() + args.dropped_tail_tokens) -
                             static_cast<std::int64_t>(closer.size());
    if (args.context_limit > 0) {
        if (prefix + 1u > args.context_limit) {
            remaining = 0;
        } else {
            remaining = std::min<std::int64_t>(remaining, static_cast<std::int64_t>(args.context_limit - prefix));
        }
    }
    if (remaining <= 0) {
        stats.stop_reason = StopReason::max_tokens;  // closer neither injected nor delivered
        return stats;
    }
    if (hooks.admit_close) {
        std::vector<std::int32_t> continuation;
        continuation.reserve(args.generated.size() + closer.size());
        continuation.insert(continuation.end(), args.generated.begin(), args.generated.end());
        continuation.insert(continuation.end(), closer.begin(), closer.end());
        if (!hooks.admit_close(std::span<const std::int32_t>(continuation))) {
            stats.stop_reason = StopReason::max_tokens;  // the close was refused: the cap is honoured
            return stats;
        }
    }
    BudgetDelivery closer_delivery;
    if (args.separate_reasoning) {
        if (!args.message.empty()) {
            closer_delivery = hooks.deliver(std::string_view{}, "\n" + std::string(args.message));
        }
    } else {
        if (hooks.on_closer) {
            std::vector<BudgetCloserSegment> views;
            views.reserve(segments.size());
            for (std::size_t i = 0; i < segments.size(); ++i) {
                views.push_back(BudgetCloserSegment{segments[i].text, segment_tokens[i]});
            }
            hooks.on_closer(std::span<const BudgetCloserSegment>(views));
        }
        closer_delivery = hooks.deliver(closer_text, std::string_view{});
    }
    stats.chunks += closer_delivery.chunks;
    if (!closer_delivery.keep_going) {
        stats.stop_reason = StopReason::callback;
        return stats;
    }
    std::vector<std::int32_t> next_prompt = std::move(args.prompt);
    next_prompt.reserve(next_prompt.size() + args.generated.size() + closer.size());
    next_prompt.insert(next_prompt.end(), args.generated.begin(), args.generated.end());
    next_prompt.insert(next_prompt.end(), closer.begin(), closer.end());

    const std::uint64_t chunk_base = stats.chunks;  // phase-1 + flushed + closer chunks
    const TokenCallback caller = std::move(args.on_chunk);
    const TokenCallback shifted = [&caller, chunk_base](const TokenChunk& chunk) {
        if (!caller) return true;
        TokenChunk copy = chunk;
        copy.index += chunk_base;
        return caller(copy);
    };
    auto resumed = hooks.run(std::move(next_prompt), static_cast<std::int32_t>(remaining), shifted);
    if (!resumed.ok()) return resumed;
    GenerateStats merged = std::move(resumed.value());
    merged.prompt_tokens = stats.prompt_tokens;
    merged.completion_tokens += stats.completion_tokens;
    merged.chunks += stats.chunks;
    merged.load_ns = stats.load_ns;
    merged.prompt_eval_ns += stats.prompt_eval_ns;
    merged.eval_ns += stats.eval_ns;
    merged.cached_tokens = stats.cached_tokens;
    merged.backend_timings = stats.backend_timings;
    merged.stage_timings = stats.stage_timings;
    merged.effective_execution = stats.effective_execution;
    return merged;
}

}  // namespace sonder::inference::llamacpp_detail
