// Baseline x64 glue, prepared router layout, and K0 comparison path.
#include "routed_predispatch.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace sonder::backends::llamacpp::predispatch {

const detail::Constants detail::constants = {
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
    -std::numeric_limits<float>::infinity(), std::numeric_limits<float>::max(),
    std::numeric_limits<float>::lowest(),
    0x1p-118F, 1.0 / width, 1.0, 1.0 / 127.0, 0x1p-100, 0x1p100, 0x1p50F, {}
};

bool Prepare(Router& router, const float* rows, int experts,
             const RoutedMoePair* const* first) noexcept {
    router.experts = 0;
    router.extreme_weights = false;
    if (!rows || experts < 3 || experts > 16) return false;
    for (int i = 0; i < experts; ++i) {
        if (first && !first[i]) return false;
        router.first[i] = first ? first[i] : nullptr;
    }
    const int stride = (experts + 3) & ~3;
    for (int i = 0; i < width; i += 2) {
        for (int e = 0; e < stride; ++e) {
            for (int j = 0; j < 2; ++j) {
                const float v = e < experts ? rows[e * width + i + j] : 0.0F;
                if (std::isfinite(v) && std::abs(v) > detail::constants.limit)
                    router.extreme_weights = true;
                router.packed[i * stride + 2 * e + j] = std::isfinite(v) ? v : 0.0F;
            }
        }
    }
    router.experts = experts;
    return true;
}

bool HasRoutedPredispatchAvx2() noexcept {
    return detail::HasCompiledAvx2Leaves() && HasRoutedMoeAvx2Support();
}

static bool Valid(int e, int k, float eps, const float* x, const float* gamma,
                  const RoutedMoeQ8* dst, const RoutedMoeTeam* team) noexcept {
    const int n = team ? team->num_threads() : 1;
    return x && gamma && dst && (n == 1 || n == 2 || n == 4) &&
           e >= 3 && e <= 16 && (k == 1 || k == 2) &&
           std::isfinite(eps) && eps >= 0.0F && HasRoutedPredispatchAvx2();
}

// Exceptional magnitudes can overflow an unnormalized dot even when its
// normalized result fits. Recompute in normalized space, using the same
// packed weights. No allocation or second read on the ordinary path.
static void Wide(const Router& router, const float* x, const float* gamma,
                 float eps, int k, RoutedMoeQ8* dst, Route& route, Hint mode) {
    float y[width]{};
    route = {};
    route.inv_rms = detail::Normalize(x, gamma, eps, y);
    detail::QuantizeRowQ8_0(y, dst);
    const int stride = (router.experts + 3) & ~3;
    for (int e = 0; e < router.experts; ++e) {
        double v = 0.0;
        for (int i = 0; i < width; ++i) {
            const int j = (i & ~1) * stride + e * 2 + (i & 1);
            v += static_cast<double>(router.packed[j]) * y[i];
        }
        route.logits[e] = std::abs(v) <= detail::constants.max_float ? static_cast<float>(v) : 0.0F;
    }
    detail::Rank(router, k, route, mode);
}

bool Fused(const Router& router, const float* x, const float* gamma,
           float eps, int k, RoutedMoeQ8* dst, Route& route, RoutedMoeTeam* team, Hint mode) {
    if (!Valid(router.experts, k, eps, x, gamma, dst, team)) return false;
    detail::Partial part[shards];
    const auto shards_job = [&](int tid, int nt) {
        // Exactly 16 blocks per shard at all team sizes, one writer per block.
        for (int s = tid; s < shards; s += nt) {
            detail::Accumulate(router, s, x, gamma, dst, part[s]);
        }
    };
    if (team && team->num_threads() > 1) {
        // One reference in the callback to fit the MSVC small-function buffer.
        team->Run(team->num_threads(), [&shards_job](int t, int n) { shards_job(t, n); });
    } else {
        shards_job(0, 1);
    }
    if (!detail::Finish(router, part, eps, k, dst, route, mode))
        Wide(router, x, gamma, eps, k, dst, route, mode);
    return true;
}

void detail::QuantizeRowQ8_0(const float* y, RoutedMoeQ8* dst) noexcept {
    // Same production 36-byte Q8 format as the fused path. CPU already checked.
    for (int b = 0; b < blocks; ++b)
        sonder_routed_moe_quantize_avx2(y + 32 * b, dst + b);
}

bool Separate(const float* rows, int experts, const float* x, const float* gamma,
              float eps, int k, RoutedMoeQ8* dst, Route& route, RoutedMoeTeam* team) {
    if (!rows || !Valid(experts, k, eps, x, gamma, dst, team)) return false;
    std::vector<float> y(width);
    route = {};
    route.inv_rms = detail::Normalize(x, gamma, eps, y.data());
    const auto gemv = [&](int tid, int nt) {
        for (int e = tid; e < experts; e += nt)
            route.logits[e] = detail::Dot(rows + e * width, y.data());
    };
    if (team && team->num_threads() > 1)
        team->Run(team->num_threads(), [&gemv](int t, int n) { gemv(t, n); });
    else
        gemv(0, 1);

    detail::Select(experts, k, route);
    detail::QuantizeRowQ8_0(y.data(), dst);
    return true;
}

void detail::Select(int experts, int k, Route& route) {
    std::vector<int> order(static_cast<std::size_t>(experts));
    for (int e = 0; e < experts; ++e) order[static_cast<std::size_t>(e)] = e;
    std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](int a, int b) {
        const float u = route.logits[a], v = route.logits[b];
        return u > v || (u == v && a < b);
    });
    route.ids[0] = order[0];
    route.ids[1] = k == 2 ? order[1] : -1;
    const float p = k == 2 ? std::exp(route.logits[order[1]] - route.logits[order[0]]) : 0.0F;
    route.weights[0] = 1.0F / (1.0F + p);
    route.weights[1] = p * route.weights[0];
}

}  // namespace sonder::backends::llamacpp::predispatch
