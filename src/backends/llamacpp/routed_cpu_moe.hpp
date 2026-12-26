#pragma once
#include "routed_predispatch.hpp"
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
    void (*route_observer)(void* ctx, int layer_id, const int* expert_ids, int count) = nullptr;
    void* route_observer_ctx = nullptr;
};
bool Prepare(Layer& dst, const RoutedMoeLayerPacked& bank, std::span<const float> rows,
             std::span<const float> gamma, float eps = 1e-5F, float shared_weight = 1.f);

struct Scratch {
    RoutedMoeWorkspace q;
    predispatch::Route routes[8]{};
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
} // namespace sonder::backends::llamacpp::cpu_moe
