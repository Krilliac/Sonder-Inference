#pragma once
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

#include "adaptive_moe_routing.hpp"
#include "sonder/backends/llamacpp/llamacpp_backend.h"

struct llama_context;

namespace sonder::backends::llamacpp {
struct LiveCpuMoe;
struct RoutedMoeQ8;

struct LiveCpuMoeAdaptiveOptions {
    bool enabled = false;
    adaptive_moe::Policy policy{};
};

struct LiveCpuMoeInstallResult {
    bool down_had32 = false;
    std::string down_encoding = "native";
    std::uint64_t resident_bytes = 0;
    bool adaptive_enabled = false;
    float adaptive_top_p = 0.0F;
    int adaptive_max_k = 0;
};

using LiveCpuMoeRouteObserver = std::function<void(std::uint32_t layer_id, std::uint32_t expert_id)>;
using LiveCpuMoePq2DispatchFn = bool (*)(void* ctx, int layer_id, int expected_experts, int expected_ffn,
                                         int batch, int slots,
                                         const int (&ids)[4][3], const float (&weights)[4][3],
                                         const RoutedMoeQ8* x, std::size_t nx,
                                         RoutedMoeQ8* hidden, std::size_t nh,
                                         float* y, std::size_t ny) noexcept;

// The owner must keep the result and counter alive through llama_free(ctx).
// Install only on a serialized CPU generation context with immutable weights.
std::shared_ptr<LiveCpuMoe> InstallCpuMoe(llama_context* ctx, int threads,
                                          std::atomic<std::uint64_t>& counter, std::string& reason,
                                          CpuMoeDownEncoding requested_encoding = CpuMoeDownEncoding::kAuto,
                                          LiveCpuMoeInstallResult* out_info = nullptr,
                                          LiveCpuMoeRouteObserver route_observer = {},
                                          LiveCpuMoePq2DispatchFn pq2_dispatch = nullptr,
                                          void* pq2_ctx = nullptr,
                                          LiveCpuMoeAdaptiveOptions adaptive = {});

// Updates the optional MoE expert routing observer on an installed LiveCpuMoe instance.
void SetLiveCpuMoeRouteObserver(LiveCpuMoe* state, LiveCpuMoeRouteObserver route_observer);

// Returns approximate resident heap bytes owned by the packed MoE banks.
[[nodiscard]] std::uint64_t GetLiveCpuMoeResidentBytes(const LiveCpuMoe* state) noexcept;

// Returns an approximate relaxed-atomic snapshot of adaptive Top-P routing counters.
[[nodiscard]] adaptive_moe::Snapshot GetLiveCpuMoeAdaptiveSnapshot(const LiveCpuMoe* state) noexcept;
}  // namespace sonder::backends::llamacpp
