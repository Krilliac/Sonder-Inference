// Zero-admin, zero-GPU asymmetric 3D V-Cache L3 CCD topology discovery
// and opt-in worker affinity pinning helper (Wave-15H Track B / Wave-15I).
//
// Default policy: `enable_vcache_pinning == false` so global process affinity
// is never mutated unexpectedly.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace sonder::backends::llamacpp {

inline constexpr std::uint64_t kVcacheThresholdBytes = 64ull * 1024ull * 1024ull;  // 64 MiB

struct GroupCpu {
    std::uint16_t group = 0;
    std::uint16_t logical_cpu = 0;

    bool operator==(const GroupCpu&) const noexcept = default;
    bool operator<(const GroupCpu& other) const noexcept {
        return (group != other.group) ? (group < other.group) : (logical_cpu < other.logical_cpu);
    }
};

struct L3DomainInfo {
    std::uint16_t group = 0;
    std::uint32_t associativity = 0;
    std::uint64_t mask = 0;
    std::uint64_t cache_bytes = 0;
    std::uint32_t line_size = 0;
    std::vector<std::uint16_t> physical_core_cpus;      // group-0 backwards-compatible projection
    std::vector<GroupCpu> physical_core_group_cpus;     // 1 (group, logical_cpu) per distinct physical core across all groups
};

struct VcacheTopologySummary {
    std::vector<L3DomainInfo> l3_domains;
    bool asymmetric_vcache = false;        // max_l3_bytes > 64 MiB && max_l3_bytes > min_l3_bytes
    std::size_t vcache_domain_index = 0;   // index into l3_domains with largest cache_bytes
    std::uint64_t max_l3_bytes = 0;
    std::uint64_t min_l3_bytes = 0;
    std::vector<std::uint16_t> vcache_physical_core_cpus;
    std::vector<GroupCpu> vcache_physical_core_group_cpus;
};

struct VcachePinConfig {
    bool enable_vcache_pinning = false;  // Strictly opt-in; never mutates process affinity by default.
};

// Pure parser for Win32 `GetLogicalProcessorInformationEx` raw buffers (`RelationCache` and
// `RelationProcessorCore`). Usable in unit tests on synthetic buffers across all platforms.
[[nodiscard]] VcacheTopologySummary ParseL3TopologyBuffers(
    const std::uint8_t* cache_buf, std::size_t cache_len,
    const std::uint8_t* core_buf, std::size_t core_len);

// Read-only live host query via Win32 `GetLogicalProcessorInformationEx(RelationCache)`.
// Returns an empty summary on non-Windows platforms.
[[nodiscard]] VcacheTopologySummary QueryVcacheTopology();

// RAII opt-in thread pinning guard. When `enabled == true` and a valid logical CPU is given,
// binds the calling thread via `SetThreadGroupAffinity` and restores its previous affinity
// on destruction. Strictly a no-op when `enabled == false` or on non-Windows platforms.
class ScopedVcacheThreadPin {
public:
    ScopedVcacheThreadPin(bool enabled, std::uint16_t group, std::uint16_t logical_cpu) noexcept;
    ~ScopedVcacheThreadPin() noexcept;
    ScopedVcacheThreadPin(const ScopedVcacheThreadPin&) = delete;
    ScopedVcacheThreadPin& operator=(const ScopedVcacheThreadPin&) = delete;

    [[nodiscard]] bool active() const noexcept { return active_; }

private:
    bool active_ = false;
    std::uint16_t prev_group_ = 0;
    std::uint64_t prev_mask_ = 0;
};

// Group-aware opt-in team pinning helper: returns `(group, logical_cpu)` reps across one or
// more processor groups covering the largest asymmetric L3 V-Cache domain.
[[nodiscard]] std::vector<GroupCpu> SelectVcacheWorkerGroupCpus(
    const VcacheTopologySummary& topo,
    const VcachePinConfig& cfg,
    std::size_t num_threads);

// Opt-in background selection for a uniquely resolved two-domain asymmetric
// host. Returns distinct physical-core representatives from the smaller L3.
// Disabled, single-domain, ambiguous, overlapping or incomplete topology yields
// an empty result and leaves the caller under the OS scheduler's affinity.
// Reads topo/cfg, owns the returned vector, and never changes affinity.
[[nodiscard]] std::vector<GroupCpu> SelectBackgroundNonVcacheGroupCpus(
    const VcacheTopologySummary& topo,
    const VcachePinConfig& cfg,
    std::size_t num_threads);

// Opt-in team pinning helper: returns the physical core logical CPU reps to pin `num_threads`
// workers onto the largest asymmetric L3 V-Cache domain (`CCD0`), or empty if disabled /
// not asymmetric / insufficient distinct physical cores.
[[nodiscard]] std::vector<std::uint16_t> SelectVcacheWorkerCpus(
    const VcacheTopologySummary& topo,
    const VcachePinConfig& cfg,
    std::size_t num_threads,
    std::uint16_t* out_group = nullptr);

}  // namespace sonder::backends::llamacpp
