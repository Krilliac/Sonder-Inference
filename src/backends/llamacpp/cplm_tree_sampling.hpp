#pragma once
#include <cmath>
#include "cplm_tree_spec_engine.hpp"

namespace sonder::backends::llamacpp::tree_spec {

// q is the distribution of the first attempt on the materialized support,
// NOT a claim that the tree was sampled from the full language model.
// SI's sampler applies nucleus filtering before temperature. Retain the
// crossing item. Keep the mapping to row indices even for filtered tokens.
[[nodiscard]] inline bool FilterSiblings(std::span<const Proposal> raw, double temperature,
                                         double top_p, std::array<Proposal, 2>& q) noexcept {
    q = {};
    if (raw.size() > q.size() || !std::isfinite(temperature) || temperature < 0 ||
        !(top_p > 0 && top_p <= 1)) return false;
    if (raw.empty()) return true;
    std::size_t best = 0;
    for (std::size_t i = 0; i < raw.size(); ++i) {
        const auto x = raw[i];
        if (x.token < 0 || !std::isfinite(x.weight) || x.weight < 0 ||
            (i && x.token == raw[0].token)) return false;
        q[i].token = x.token;
        if (x.weight > raw[best].weight ||
            (x.weight == raw[best].weight && x.token < raw[best].token)) best = i;
    }
    const double high = raw[best].weight;
    if (!(high > 0)) return false;
    q[best].weight = 1;
    if (raw.size() == 1 || temperature == 0) return true;
    const auto other = 1u - best;
    const double low = raw[other].weight;
    if (low == 0 || (top_p < 1 && 1.0 / (1.0 + low / high) >= top_p)) return true;
    const double ratio = std::exp((std::log(low) - std::log(high)) / temperature);
    q[best].weight = 1.0 / (1.0 + ratio);
    q[other].weight = ratio / (1.0 + ratio);
    return true;
}

template<class Rng>
Draw DrawSibling(std::span<double> target, std::span<const Proposal> q, bool greedy, Rng& rng) {
    if (target.empty() || q.size() > 2) return {};
    if (greedy) {
        const auto tok = static_cast<Id>(std::max_element(target.begin(), target.end()) - target.begin());
        return {tok, std::any_of(q.begin(), q.end(), [tok](const auto& x) { return x.token == tok; }), 0};
    }
    // SequentialResidual samples the first sibling, then conditions q on
    // removing the rejected token. It never treats fixed leaf order as RNG.
    std::array<double, 5> u{};
    for (std::size_t i = 0; i < 2 * q.size() + 1; ++i)
        u[i] = static_cast<double>(rng() >> 11) * 0x1p-53; // mt19937_64
    return SequentialResidual(target, q, u);
}

}  // namespace sonder::backends::llamacpp::tree_spec
