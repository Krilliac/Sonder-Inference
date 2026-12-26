#pragma once
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

#include "sonder/backends/llamacpp/llamacpp_backend.h"

struct llama_context;

namespace sonder::backends::llamacpp {
struct LiveCpuMoe;

struct LiveCpuMoeInstallResult {
    bool down_had32 = false;
    std::string down_encoding = "native";
    std::uint64_t resident_bytes = 0;
};

using LiveCpuMoeRouteObserver = std::function<void(std::uint32_t layer_id, std::uint32_t expert_id)>;

// The owner must keep the result and counter alive through llama_free(ctx).
// Install only on a serialized CPU generation context with immutable weights.
std::shared_ptr<LiveCpuMoe> InstallCpuMoe(llama_context* ctx, int threads,
                                          std::atomic<std::uint64_t>& counter, std::string& reason,
                                          CpuMoeDownEncoding requested_encoding = CpuMoeDownEncoding::kAuto,
                                          LiveCpuMoeInstallResult* out_info = nullptr,
                                          LiveCpuMoeRouteObserver route_observer = {});

// Updates the optional MoE expert routing observer on an installed LiveCpuMoe instance.
void SetLiveCpuMoeRouteObserver(LiveCpuMoe* state, LiveCpuMoeRouteObserver route_observer);

// Returns approximate resident heap bytes owned by the packed MoE banks.
[[nodiscard]] std::uint64_t GetLiveCpuMoeResidentBytes(const LiveCpuMoe* state) noexcept;
}  // namespace sonder::backends::llamacpp
