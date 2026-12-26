#pragma once
#include "routed_moe_swiglu.hpp"
#include "routed_predispatch_internal.hpp"

namespace sonder::backends::llamacpp::predispatch {

// Prepare once per layer from [E,2048] row-major FP32. E counts only routed
// candidates. ID i corresponds to first[i], usually layer.experts[i+1].
// If supplied, each first[i] points at the first 4*64 contiguous gate_up
// pairs of that expert, and must outlive all calls. nullptr disables hints.
// Treat the resulting Router as immutable. A failed prepare invalidates it.
[[nodiscard]] bool Prepare(Router& router, const float* rows, int experts,
                           const RoutedMoePair* const* first = nullptr) noexcept;

// True iff working x86 AVX2 predispatch leaves were compiled into this binary
// AND the host CPU/OS supports AVX2+FMA+F16C with default rounding.
[[nodiscard]] bool HasRoutedPredispatchAvx2() noexcept;

// Single token. Non-overlapping buffers: 2048 floats each for x/gamma,
// 64 RoutedMoeQ8 for dst. k=1 or 2. IDs are zero based, smallest wins
// exact ties. Unused ID = -1, unused logit/weight = 0. Epsilon finite >= 0.
// Use a dedicated team (1/2/4 threads), or nullptr to run on the caller.
// Returns false on bad arguments or unavailable AVX2/FMA/F16C support.
// Default `mode = Hint::None` (unhinted K1, fastest end-to-end per Wave-17 lane03).
[[nodiscard]] bool Fused(const Router& router, const float* x, const float* gamma,
                         float eps, int k, RoutedMoeQ8* dst, Route& route,
                         RoutedMoeTeam* team = nullptr, Hint mode = Hint::None);

// Reference pipeline K0. Rows use the original row-major layout.
[[nodiscard]] bool Separate(const float* rows, int experts, const float* x,
                            const float* gamma, float eps, int k, RoutedMoeQ8* dst,
                            Route& route, RoutedMoeTeam* team = nullptr);

// K0 phase boundaries are exposed only for the separate profiling pass.
namespace detail {
void Select(int experts, int k, Route& route);
void QuantizeRowQ8_0(const float* y, RoutedMoeQ8* dst) noexcept;
}  // namespace detail
}  // namespace sonder::backends::llamacpp::predispatch
