// Internal: the "resume after the reasoning budget tripped" step of the
// llamacpp backend, factored out of run_tokens() so it can be tested with a
// fake runtime (no model weights).
//
// Accounting rules (kept in one place):
//   * The budget closer ("\n<message>\n</think>\n\n") is injected prompt-side
//     text. Its tokens count toward neither completion_tokens nor max_tokens;
//     they only occupy context.
//   * `generated` holds the sampled tokens of the first phase (valid ids only),
//     all of which count toward max_tokens. Resumed max_tokens is
//     max_tokens - generated.size(), so the merged completion_tokens never
//     exceeds the caller's max_tokens.
//   * Resuming needs prompt + generated + closer + 1 positions. When that does
//     not fit the context window the request ends as StopReason::max_tokens
//     (what it would have done without a budget) instead of an error.
//   * Chunk indices of the resumed phase are shifted so the stream stays
//     contiguous across the injected closer.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "reasoning_budget_controller.hpp"
#include "sonder/inference/backend.hpp"
#include "sonder/inference/error.hpp"

namespace sonder::inference::llamacpp_detail {

struct BudgetResumeHooks {
    // Tokenize request-independent text; parse_special per segment.
    std::function<Status(std::string_view text, bool parse_special, std::vector<std::int32_t>& out)> tokenize;
    // Flush any held-back stop/splitter bytes of phase 1. false = consumer stopped.
    std::function<bool()> flush_pending;
    // Deliver injected closer text (visible and/or reasoning). false = consumer stopped.
    std::function<bool(std::string_view visible, std::string_view reasoning)> deliver;
    // Decode the resumed prompt with the given max_tokens, forwarding chunks to `on_chunk`.
    std::function<Result<GenerateStats>(std::vector<std::int32_t> prompt, std::int32_t max_tokens,
                                        const TokenCallback& on_chunk)>
        run;
};

struct BudgetResumeArgs {
    std::vector<std::int32_t> prompt;     // phase-1 prompt, consumed
    std::vector<std::int32_t> generated;  // phase-1 sampled tokens (ids >= 0 only)
    std::int32_t max_tokens = 0;          // caller's total cap
    std::uint64_t n_ctx = 0;              // 0 = unknown, skip the fit check
    std::string_view message;             // budget message ("" = none)
    bool separate_reasoning = false;
    GenerateStats stats;                  // phase-1 stats, returned/merged
    TokenCallback on_chunk;               // the caller's chunk callback (may be empty)
};

inline Result<GenerateStats> ResumeAfterReasoningBudget(BudgetResumeArgs args, const BudgetResumeHooks& hooks) {
    GenerateStats stats = std::move(args.stats);
    if (!hooks.flush_pending()) {
        stats.stop_reason = StopReason::callback;
        return stats;
    }
    std::vector<std::int32_t> closer;
    std::string closer_text;
    for (const auto& seg : BuildBudgetCloseSegments(args.message)) {
        std::vector<std::int32_t> piece_tokens;
        if (Status s = hooks.tokenize(seg.text, seg.parse_special, piece_tokens); !s.ok()) return s;
        closer.insert(closer.end(), piece_tokens.begin(), piece_tokens.end());
        closer_text += seg.text;
    }
    bool keep_going = true;
    if (args.separate_reasoning) {
        if (!args.message.empty()) {
            keep_going = hooks.deliver(std::string_view{}, "\n" + std::string(args.message));
        }
    } else {
        keep_going = hooks.deliver(closer_text, std::string_view{});
    }
    if (!keep_going) {
        stats.stop_reason = StopReason::callback;
        return stats;
    }
    const std::int64_t remaining =
        static_cast<std::int64_t>(args.max_tokens) - static_cast<std::int64_t>(args.generated.size());
    if (remaining <= 0) {
        stats.stop_reason = StopReason::max_tokens;
        return stats;
    }
    const std::uint64_t needed = static_cast<std::uint64_t>(args.prompt.size()) + args.generated.size() +
                                 closer.size() + 1u;
    if (args.n_ctx > 0 && needed > args.n_ctx) {
        stats.stop_reason = StopReason::max_tokens;
        return stats;
    }
    std::vector<std::int32_t> next_prompt = std::move(args.prompt);
    next_prompt.reserve(next_prompt.size() + args.generated.size() + closer.size());
    next_prompt.insert(next_prompt.end(), args.generated.begin(), args.generated.end());
    next_prompt.insert(next_prompt.end(), closer.begin(), closer.end());

    const std::uint64_t chunk_base = stats.chunks;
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
