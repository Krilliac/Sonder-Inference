// Sonder Inference: pure, deterministic per-model hardware placement planner
// (docs/PLACEMENT.md step 2).
//
// Given a parsed GGUF header (GgufModelInfo), discovered GPU inventory
// (GpuDeviceInfo), host memory snapshot (HostMemory), and caller preferences
// (PlacementPlanRequest), computes a validated LaunchProfile and exact
// VramEstimate covering NVIDIA RTX, AMD Radeon RX XT discrete, AMD Ryzen APU
// UMA, multi-GPU layer split, MoE selective CPU expert offload (--n-cpu-moe),
// ternary / PrismML Bonsai runtime requirements, speculative decoding, and
// CPU-only fallback.
//
// Pure function: performs no filesystem I/O, no GPU probes, and no process
// launches; emits no fabricated throughput numbers.
// Part of the server module (SONDER_HAS_SERVER).
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "sonder/inference/device.hpp"
#include "sonder/inference/json.hpp"
#include "sonder/inference/launch_profile.hpp"

namespace sonder::inference {

struct PlacementPlanRequest {
    std::string profile_name = "planned";
    std::string model_path;
    std::string mmproj_path;
    std::uint64_t mmproj_bytes = 0;
    std::uint32_t target_ctx_size = 32768;  // clamped to model training context if smaller and known
    std::uint32_t min_ctx_size = 8192;
    std::uint32_t parallel = 1;
    std::uint64_t vram_headroom_mib = 1536;  // desktop/OS reserve per discrete GPU; smaller/proportional on UMA
    bool prefer_free_vram = true;
    bool allow_quantized_kv = true;
    bool allow_speculative = true;
    bool allow_moe_cpu_offload = true;
    // Allow automatic hybrid discrete + integrated UMA Vulkan spread
    // (e.g. Vulkan0,Vulkan1) when a model exceeds discrete VRAM alone but fits
    // inside discrete + iGPU UMA with zero CPU spill.
    bool allow_hybrid_gpu_spread = true;
    std::string device_hint;  // optional e.g. "CUDA0", "ROCm0", "Vulkan0", "multi", "cpu"
    // Opt-in policy restricting eligible GPU classes (e.g. kIntegratedGpuOnly filters
    // out all discrete adapters so sidecar/background workloads allocate 0.0 MiB dGPU VRAM).
    DeviceSelectionPolicy device_policy = DeviceSelectionPolicy::kAuto;
    // Opt-in OCP FP8 (f8_e4m3, 1.0 byte/elem) initial KV cache on supported GPUs (Ada/Blackwell).
    bool prefer_fp8_kv = false;
    // Optional CPU topology hints for physical-core thread recommendations on CPU-offloaded MoE
    // decode (0 = unknown; when both are 0, falls back to std::thread::hardware_concurrency()).
    std::uint32_t cpu_logical_cores = 0;
    std::uint32_t cpu_physical_cores = 0;
};

// Estimated VRAM/UMA allocation for one GPU in a multi-GPU or hybrid
// discrete+iGPU placement plan.
struct DeviceAllocationEstimate {
    std::string device;               // ggml device name, e.g. "Vulkan0", "Vulkan1", "CUDA0"
    std::string gpu_id;               // inventory id, e.g. "gpu:0", "gpu:1"
    std::string name;                 // human-readable adapter name
    bool is_integrated_uma = false;   // true for integrated APU/iGPU UMA device
    std::uint64_t budget_mib = 0;     // usable per-device budget after reserve/host cap
    std::uint64_t estimated_mib = 0;  // estimated weights+KV+recurrent+compute MiB on this device
    double tensor_split_weight = 0.0; // normalized weight in [0, 1]
};

// Structured multi-GPU spread recommendation produced when placement spans
// multiple GPUs (including hybrid discrete + integrated UMA Vulkan spread,
// e.g. LLAMA_ARG_DEVICE=Vulkan0,Vulkan1 on discrete RX 9060 XT + Radeon 780M).
struct MultiGpuSpreadRecommendation {
    bool active = false;
    bool hybrid_discrete_igpu = false;
    bool zero_cpu_spill = false;
    std::string backend;                     // e.g. "vulkan", "cuda", "rocm"
    std::string llama_arg_device;            // comma-separated device list, e.g. "Vulkan0,Vulkan1"
    std::uint64_t combined_gpu_vram_mib = 0; // combined usable VRAM budget of spread devices (MiB)
    std::uint64_t total_estimated_mib = 0;   // sum of per-device estimated MiB
    std::vector<std::string> recommended_devices;            // e.g. ["Vulkan0", "Vulkan1"]
    std::vector<DeviceAllocationEstimate> per_device_split;  // estimated per-device MiB split
};

struct PlacementPlan {
    LaunchProfile profile;  // ready-to-validate LaunchProfile (passes validate_launch_profile)
    VramEstimate estimate;  // exact estimate_vram() output for profile
    std::uint64_t budget_mib = 0;  // selected per-GPU, aggregate multi-GPU, UMA, or CPU host budget
    // Host combined effective GPU VRAM pool in MiB (discrete + integrated UMA,
    // honoring prefer_free_vram and host physical RAM cap for UMA).
    std::uint64_t combined_gpu_vram_mib = 0;
    bool fits_in_vram = false;
    bool fits_in_host_ram = true;
    bool uma_mode = false;
    DeviceSelectionPolicy device_policy = DeviceSelectionPolicy::kAuto;
    // True when every model layer and MoE expert fits on GPU(s) with zero CPU
    // layer/expert/KV spill (excludes token_embd which llama.cpp keeps on host).
    bool zero_cpu_spill = false;
    bool requires_prism_runtime = false;
    GpuVendor selected_vendor = GpuVendor::unknown;
    std::string recommended_backend_hint;  // "cuda", "rocm", "vulkan", "metal", "sycl", "cpu"
    // Ordered recommended ggml devices for this plan (e.g. ["Vulkan0"],
    // ["Vulkan0", "Vulkan1"], ["CUDA0", "CUDA1"], or empty for CPU-only).
    std::vector<std::string> recommended_devices;
    // Structured multi-GPU spread recommendation (active for hybrid discrete+iGPU
    // Vulkan spread and multi-GPU layer splits; inactive for single-GPU or CPU).
    MultiGpuSpreadRecommendation multi_gpu_spread;
    // Dynamic ClassLRU MoE expert VRAM cache planned for CPU-offloaded MoE models
    // (mirrors profile.moe_cache_mib / profile.moe_cache_cpu_share; the size is unset
    // when the MoE model fits 100% in VRAM or spare VRAM cannot cover the working set).
    // The planner never sets the CPU share: the native llamacpp loader refuses it.
    std::optional<std::uint32_t> moe_cache_mib;
    std::optional<double> moe_cache_cpu_share;
    // Recommended CPU decode thread count (physical cores when MoE experts are CPU-offloaded,
    // avoiding hyperthread oversubscription on memory-bandwidth-bound DDR5 decode).
    std::optional<std::uint32_t> recommended_threads;
    // Selective tensor repacking policy: "none", "cpu_only_selective", or "disabled_no_repack".
    // Global repacking (--repack) is never recommended while GPU layers remain active.
    std::string repack_policy;
    // Strictly env vars permitted by server/src/env_policy.hpp.
    std::vector<std::pair<std::string, std::string>> recommended_env;
    std::vector<std::string> reasons;   // concrete measured/arithmetic rationale for every decision
    std::vector<std::string> warnings;  // runtime, headroom, UMA bandwidth, or partial-offload cautions
    // Owned copy of validated header metadata (0 < active <= total), not observed
    // routing or a resident-weight estimate. Absent for unavailable/invalid counts.
    std::optional<RoutedExpertCounts> routed_experts;
};

PlacementPlan plan_model_placement(const GgufModelInfo& model, const std::vector<GpuDeviceInfo>& gpus,
                                   const HostMemory& host, const PlacementPlanRequest& request = {});

json::Object placement_plan_to_json(const PlacementPlan& plan);

// Serializes a host GpuPoolSummary (discrete, integrated UMA, combined pool,
// and hybrid Vulkan spread devices) for `/v1/sonder/node` JSON.
json::Object gpu_pool_summary_to_json(const GpuPoolSummary& pool);

}  // namespace sonder::inference
