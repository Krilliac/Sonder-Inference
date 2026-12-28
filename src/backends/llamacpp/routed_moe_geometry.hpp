#pragma once
#include "routed_moe_swiglu.hpp"
#include <limits>

namespace sonder::backends::llamacpp::moe_detail {
inline bool Product(std::size_t a, std::size_t b, std::size_t& result) noexcept {
    if (a && b > (std::numeric_limits<std::size_t>::max)() / a) return false;
    result = a * b;
    return true;
}

struct Geometry {
    std::size_t pairs, panels;
};

// Check the largest addressable source row-major matrix as well as both packed arrays.
inline bool Shape(int d, int h, Geometry& g) noexcept {
    if (d <= 0 || h <= 0 || d % 32 || h % 32) return false;
    const auto D = static_cast<std::size_t>(d);
    const auto H = static_cast<std::size_t>(h);
    constexpr auto limit = (std::numeric_limits<std::ptrdiff_t>::max)();
    std::size_t elements;
    return Product(D, H, elements) && elements <= limit / sizeof(float) &&
           Product(H / 8, D / 32, g.pairs) && g.pairs <= limit / sizeof(RoutedMoePair) &&
           Product(D / 8, H / 32, g.panels) && g.panels <= limit / sizeof(RoutedMoePanel);
}

inline bool Packed(const RoutedMoeLayerPacked& layer, bool require_down = true) noexcept {
    Geometry g{};
    if (!Shape(layer.dim, layer.ffn_dim, g) || layer.num_experts <= 0 ||
        layer.experts.size() != static_cast<std::size_t>(layer.num_experts)) return false;
    for (const auto& ex : layer.experts) {
        if (ex.gate_up.size() != g.pairs || (require_down && ex.down.size() != g.panels))
            return false;
    }
    return true;
}
} // namespace sonder::backends::llamacpp::moe_detail
