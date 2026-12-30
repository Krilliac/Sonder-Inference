#pragma once

#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>

namespace sonder::backends::llamacpp::adaptive_moe {

// Routed experts only; the always-active shared expert is accounted for by the caller.
inline constexpr int kMaxCandidates = 16;
inline constexpr int kMaxSelected = 4;

struct Policy {
    float p = 0.75F;
    int min_k = 1;
    int max_k = 4;
};

[[nodiscard]] inline bool Valid(const Policy& policy, int experts) noexcept {
    return std::isfinite(policy.p) && policy.p > 0.0F && policy.p <= 1.0F &&
           experts >= 1 && experts <= kMaxCandidates && policy.min_k >= 1 &&
           policy.min_k <= policy.max_k && policy.max_k <= kMaxSelected &&
           policy.max_k <= experts;
}

struct Selection {
    std::array<int, kMaxSelected> ids{-1, -1, -1, -1};
    std::array<float, kMaxSelected> weights{};
    int count = 0;
    float selected_mass = 0.0F;  // Probability before selected-weight renormalization.
    bool threshold_met = false;
};

// `probabilities` is a nonnegative, finite vector with positive total mass.
// Normalize it, rank descending with lower expert ID winning ties, then take
// the smallest prefix whose cumulative mass reaches p, clamped to [min_k,max_k].
// The cap may leave threshold_met false. No heap allocation or I/O occurs.
[[nodiscard]] inline bool SelectProbabilities(std::span<const float> probabilities,
                                               const Policy& policy,
                                               Selection& out) noexcept {
    out = {};
    if (probabilities.empty() || probabilities.size() > kMaxCandidates) return false;
    const int experts = static_cast<int>(probabilities.size());
    if (!Valid(policy, experts)) return false;
    double total = 0.0;
    for (float value : probabilities) {
        if (!std::isfinite(value) || value < 0.0F) return false;
        total += value;
    }
    if (!(total > 0.0) || !std::isfinite(total)) return false;

    std::array<float, kMaxCandidates> probs{};
    std::array<int, kMaxCandidates> order{};
    for (int i = 0; i < experts; ++i) {
        probs[i] = static_cast<float>(probabilities[i] / total);
        // Insertion sort preserves ascending ID order for equal probabilities.
        int j = i;
        while (j > 0 && probs[i] > probs[order[j - 1]]) {
            order[j] = order[j - 1];
            --j;
        }
        order[j] = i;
    }

    float mass = 0.0F;
    int count = 0;
    while (count < policy.max_k) {
        mass += probs[order[count]];
        ++count;
        if (count >= policy.min_k && mass >= policy.p) break;
    }
    out.count = count;
    out.selected_mass = count == experts ? 1.0F : mass;
    out.threshold_met = out.selected_mass >= policy.p;
    for (int i = 0; i < count; ++i) {
        out.ids[i] = order[i];
        out.weights[i] = count == 1 ? probs[order[i]] : probs[order[i]] / mass;
    }
    return true;
}

// Stable softmax of all routed logits. This deliberately includes unselected
// experts in the denominator, matching the Wave-31 reference policy.
[[nodiscard]] inline bool SelectLogits(std::span<const float> logits,
                                       const Policy& policy,
                                       Selection& out) noexcept {
    out = {};
    if (logits.empty() || logits.size() > kMaxCandidates) return false;
    const int experts = static_cast<int>(logits.size());
    if (!Valid(policy, experts)) return false;
    float peak = logits[0];
    for (float logit : logits) {
        if (!std::isfinite(logit)) return false;
        if (logit > peak) peak = logit;
    }
    std::array<float, kMaxCandidates> exp_scores{};
    for (int i = 0; i < experts; ++i)
        exp_scores[i] = std::exp(logits[i] - peak);
    return SelectProbabilities(std::span<const float>(exp_scores.data(),
                                                     static_cast<std::size_t>(experts)), policy, out);
}

struct Snapshot {
    std::uint64_t tokens = 0;
    std::uint64_t active_experts = 0;
    std::uint64_t one_expert_fast_path_hits = 0;
    std::uint64_t deep_blend_hits = 0;  // Realized k of 3 or 4.
    std::uint64_t threshold_shortfall_hits = 0;

    [[nodiscard]] double MeanActiveExpertsPerToken() const noexcept {
        return tokens ? static_cast<double>(active_experts) / static_cast<double>(tokens) : 0.0;
    }
};

// Five relaxed atomic writes per successful batch; no locks or decode-path I/O.
// Snapshot is an approximate concurrent view, not a transactional sample.
class Counters {
public:
    void ObserveBatch(std::span<const Selection> routes) noexcept {
        std::uint64_t active = 0, one = 0, deep = 0, shortfall = 0;
        for (const Selection& route : routes) {
            if (route.count < 1 || route.count > kMaxSelected) return;
            active += static_cast<std::uint64_t>(route.count);
            one += route.count == 1;
            deep += route.count >= 3;
            shortfall += !route.threshold_met;
        }
        active_experts_.fetch_add(active, std::memory_order_relaxed);
        one_expert_fast_path_hits_.fetch_add(one, std::memory_order_relaxed);
        deep_blend_hits_.fetch_add(deep, std::memory_order_relaxed);
        threshold_shortfall_hits_.fetch_add(shortfall, std::memory_order_relaxed);
        tokens_.fetch_add(routes.size(), std::memory_order_relaxed);
    }

    [[nodiscard]] Snapshot Read() const noexcept {
        return {tokens_.load(std::memory_order_relaxed),
                active_experts_.load(std::memory_order_relaxed),
                one_expert_fast_path_hits_.load(std::memory_order_relaxed),
                deep_blend_hits_.load(std::memory_order_relaxed),
                threshold_shortfall_hits_.load(std::memory_order_relaxed)};
    }

private:
    std::atomic<std::uint64_t> tokens_{0};
    std::atomic<std::uint64_t> active_experts_{0};
    std::atomic<std::uint64_t> one_expert_fast_path_hits_{0};
    std::atomic<std::uint64_t> deep_blend_hits_{0};
    std::atomic<std::uint64_t> threshold_shortfall_hits_{0};
};

}  // namespace sonder::backends::llamacpp::adaptive_moe
