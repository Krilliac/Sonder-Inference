// Penalty-history seeding for the direct llama.cpp backend (stdlib-only, no llama.cpp headers, so
// the window arithmetic is unit-testable without model weights).
//
// llama.cpp's penalties sampler scores only the tokens it has accepted. llama-server accepts every
// prompt token (grammar excluded) before the first sample, so a prompt-only token is penalized from
// the start. The backend must do the same after BuildSampler(): feed the trailing repeat_last_n
// prompt tokens (all of the context window when repeat_last_n < 0) through llama_sampler_accept on
// the sampler chain, never on the grammar sampler.
//
// Thread affinity: stateless; runs on the caller's (decode) thread.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>

namespace sonder::backends::llamacpp {

// Same predicate BuildSampler() uses to decide whether to add the penalties stage.
[[nodiscard]] inline bool PenaltiesActive(float repeat_penalty, float presence_penalty, float frequency_penalty,
                                          std::int32_t repeat_last_n, std::int32_t n_ctx) noexcept {
    const std::int32_t last_n = repeat_last_n < 0 ? n_ctx : repeat_last_n;
    return (repeat_penalty != 1.0F || presence_penalty != 0.0F || frequency_penalty != 0.0F) && last_n > 0;
}

// Calls accept(token) on the last min(prompt.size(), window) prompt tokens, oldest first, where
// window is repeat_last_n (n_ctx when negative). Stops and returns false on the first accept that
// returns false; returns true otherwise (including an empty window).
template <class Accept>
[[nodiscard]] bool SeedPenaltyHistory(std::span<const std::int32_t> prompt, std::int32_t repeat_last_n,
                                      std::int32_t n_ctx, Accept&& accept) {
    const std::int32_t last_n = repeat_last_n < 0 ? n_ctx : repeat_last_n;
    if (last_n <= 0 || prompt.empty()) return true;
    const std::size_t window = std::min(prompt.size(), static_cast<std::size_t>(last_n));
    for (const std::int32_t t : prompt.last(window)) {
        if (!accept(t)) return false;
    }
    return true;
}

}  // namespace sonder::backends::llamacpp
