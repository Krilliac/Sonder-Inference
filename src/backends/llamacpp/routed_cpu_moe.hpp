#pragma once
#include "adaptive_moe_routing.hpp"
#include "routed_predispatch.hpp"
#include <array>
#include <span>

namespace sonder::backends::llamacpp::cpu_moe {
enum class Path { Separate, Fused, T1, T0 };

// Borrowed weights, router rows and gamma must stay alive, stable and immutable.
// Prepare after the final move of the backing layer. E excludes shared expert 0.
struct Layer {
    predispatch::Router router{};
    const RoutedMoeLayerPacked* bank = nullptr;
    const float* rows = nullptr;
    const float* gamma = nullptr;
    float epsilon = 0;
    float shared_weight = 1;
    int layer_id = -1;
    // Opt-in per prepared layer. Keep disabled for existing fixed top-2 behavior.
    bool adaptive_enabled = false;
    adaptive_moe::Policy adaptive_policy{};
    adaptive_moe::Counters* adaptive_counters = nullptr;  // Borrowed; outlives Evaluate.
    void (*route_observer)(void* ctx, int layer_id, const int* expert_ids, int count) = nullptr;
    void* route_observer_ctx = nullptr;
    // Optional Wave-15N Seam 5 hook for opt-in bound PQ2_0 routed CPU MoE dispatch.
    // Returns false when no PQ2 bank is bound or ineligible so Evaluate falls back to Q4_0.
    bool (*pq2_routed_dispatch)(void* ctx, int layer_id, int expected_experts, int expected_ffn,
                                int batch, int slots,
                                const int (&ids)[4][3], const float (&weights)[4][3],
                                const RoutedMoeQ8* x, std::size_t nx,
                                RoutedMoeQ8* hidden, std::size_t nh,
                                float* y, std::size_t ny) noexcept = nullptr;
    void* pq2_routed_ctx = nullptr;
};
bool Prepare(Layer& dst, const RoutedMoeLayerPacked& bank, std::span<const float> rows,
             std::span<const float> gamma, float eps = 1e-5F, float shared_weight = 1.f);

struct Scratch {
    RoutedMoeWorkspace q;
    predispatch::Route routes[8]{};
    std::array<adaptive_moe::Selection, 8> adaptive_routes{};
    std::vector<float> delta;
};
struct Phase {
    double dispatch_us, pair_us, down_us;
    int dispatch_threads;
};

// One workspace and one dedicated 1/2/4-thread team per concurrent caller.
// Input and output are disjoint M x 2048 floats, 1 <= M <= 8. Returns the MoE
// delta only. K0 and all K1 paths feed the very same B3/B5 consumers.
// Default Path::Fused uses unhinted K1 (Hint::None); Path::T1 and Path::T0 are opt-in.
bool Evaluate(const Layer& layer, int m, const float* x, float* y, Scratch& scratch,
              RoutedMoeTeam& team, Path path = Path::Fused, Phase* profile = nullptr);

// Execute the first n_cpu_moe layers. A zero prefix is a no-op. Each step adds
// the delta to state in place. State must not overlap scratch.delta or any
// layer storage. On runtime failure discard the partial state.
bool Run(std::span<const Layer> layers, int n_cpu_moe, int m, std::span<float> state,
         Scratch& scratch, RoutedMoeTeam& team, Path path = Path::Fused,
         std::span<Phase> profiles = {});

// Opt-in Wave-15L PQ2_0 x Q8_0 V-Cache capacity tier (dispatches `sonder_pq2_routed_l`).
// Q4_0 remains the default path whenever Q4_0 weights are loaded/fit.
struct Pq2Layer {
    const std::uint8_t* bank = nullptr;
    std::size_t bank_bytes = 0;
    int experts = 0;
    int width = 0;
    int ffn = 0;
    int mode = 0;
    bool down_had32 = false;
};

[[nodiscard]] bool EvaluatePq2Routed(const Pq2Layer& layer,
                                     int batch,
                                     int slots,
                                     const int (&ids)[4][3],
                                     const float (&weights)[4][3],
                                     const RoutedMoeQ8* x,
                                     std::size_t nx,
                                     RoutedMoeQ8* hidden,
                                     std::size_t nh,
                                     float* y,
                                     std::size_t ny) noexcept;

#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
} // namespace sonder::backends::llamacpp::cpu_moe
#include "sonder_hybrid_routed_group.h"
namespace sonder::backends::llamacpp::cpu_moe {
[[nodiscard]] bool EvaluateHybridRouted(const HybridRoutes& routes,
                                        const HybridExpert* bank,
                                        std::size_t nbank,
                                        const RoutedMoeQ8* x,
                                        std::size_t nx,
                                        RoutedMoeQ8* hidden,
                                        std::size_t nh,
                                        float* y,
                                        std::size_t ny) noexcept;
#endif
} // namespace sonder::backends::llamacpp::cpu_moe
