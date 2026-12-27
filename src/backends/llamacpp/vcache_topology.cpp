#include "vcache_topology.hpp"

#include <algorithm>
#include <cstring>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <intrin.h>
#include <windows.h>
#endif

namespace sonder::backends::llamacpp {

namespace {

#ifdef _WIN32
std::uint16_t LowestSetBit(std::uint64_t mask) noexcept {
    unsigned long bit = 0;
    if (_BitScanForward64(&bit, mask) != 0) {
        return static_cast<std::uint16_t>(bit);
    }
    return 0;
}
#else
std::uint16_t LowestSetBit(std::uint64_t mask) noexcept {
    for (std::uint16_t bit = 0; bit < 64u; ++bit) {
        if ((mask & (std::uint64_t{1} << bit)) != 0u) {
            return bit;
        }
    }
    return 0;
}
#endif

void FinalizeSummary(VcacheTopologySummary& summary) {
    if (summary.l3_domains.empty()) {
        return;
    }
    std::size_t max_idx = 0u;
    std::uint64_t max_bytes = summary.l3_domains[0].cache_bytes;
    std::uint64_t min_bytes = summary.l3_domains[0].cache_bytes;
    for (std::size_t i = 1u; i < summary.l3_domains.size(); ++i) {
        const std::uint64_t cb = summary.l3_domains[i].cache_bytes;
        if (cb > max_bytes) {
            max_bytes = cb;
            max_idx = i;
        }
        if (cb < min_bytes) {
            min_bytes = cb;
        }
    }
    summary.vcache_domain_index = max_idx;
    summary.max_l3_bytes = max_bytes;
    summary.min_l3_bytes = min_bytes;
    summary.asymmetric_vcache =
        (max_bytes > kVcacheThresholdBytes) && (max_bytes > min_bytes);
    if (summary.asymmetric_vcache) {
        summary.vcache_physical_core_cpus = summary.l3_domains[max_idx].physical_core_cpus;
    }
}

}  // namespace

VcacheTopologySummary ParseL3TopologyBuffers(
    const std::uint8_t* cache_buf, std::size_t cache_len,
    const std::uint8_t* core_buf, std::size_t core_len) {
    VcacheTopologySummary summary{};
#ifdef _WIN32
    struct CoreRep {
        std::uint16_t group = 0;
        std::uint64_t mask = 0;
        std::uint16_t rep_cpu = 0;
    };
    std::vector<CoreRep> cores;
    constexpr std::size_t kProcOff = offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Processor);
    constexpr std::size_t kMinCoreRec = kProcOff + sizeof(PROCESSOR_RELATIONSHIP);
    if (core_buf != nullptr && core_len >= kMinCoreRec) {
        std::size_t off = 0u;
        while (off + kProcOff <= core_len) {
            LOGICAL_PROCESSOR_RELATIONSHIP rel{};
            DWORD rec_size = 0u;
            std::memcpy(&rel, core_buf + off, sizeof(rel));
            std::memcpy(&rec_size, core_buf + off + offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Size), sizeof(rec_size));
            if (rec_size == 0u || rec_size > core_len - off) {
                break;
            }
            if (rel == RelationProcessorCore && rec_size >= kMinCoreRec) {
                PROCESSOR_RELATIONSHIP proc{};
                std::memcpy(&proc, core_buf + off + kProcOff, sizeof(proc));
                if (proc.GroupCount >= 1u) {
                    const GROUP_AFFINITY& ga = proc.GroupMask[0];
                    const std::uint64_t m = static_cast<std::uint64_t>(ga.Mask);
                    if (m != 0u) {
                        cores.push_back(CoreRep{ga.Group, m, LowestSetBit(m)});
                    }
                }
            }
            off += rec_size;
        }
    }

    constexpr std::size_t kCacheOff = offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Cache);
    constexpr std::size_t kMinCacheRec = kCacheOff + sizeof(CACHE_RELATIONSHIP);
    if (cache_buf != nullptr && cache_len >= kMinCacheRec) {
        std::size_t off = 0u;
        while (off + kCacheOff <= cache_len) {
            LOGICAL_PROCESSOR_RELATIONSHIP rel{};
            DWORD rec_size = 0u;
            std::memcpy(&rel, cache_buf + off, sizeof(rel));
            std::memcpy(&rec_size, cache_buf + off + offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Size), sizeof(rec_size));
            if (rec_size == 0u || rec_size > cache_len - off) {
                break;
            }
            if (rel == RelationCache && rec_size >= kMinCacheRec) {
                CACHE_RELATIONSHIP cache{};
                std::memcpy(&cache, cache_buf + off + kCacheOff, sizeof(cache));
                if (cache.Level == 3u) {
                    L3DomainInfo d{};
                    d.group = cache.GroupMask.Group;
                    d.associativity = cache.Associativity;
                    d.mask = static_cast<std::uint64_t>(cache.GroupMask.Mask);
                    d.cache_bytes = static_cast<std::uint64_t>(cache.CacheSize);
                    d.line_size = cache.LineSize;
                    for (const auto& c : cores) {
                        if (c.group == d.group && (c.mask & d.mask) != 0u) {
                            d.physical_core_cpus.push_back(c.rep_cpu);
                        }
                    }
                    std::sort(d.physical_core_cpus.begin(), d.physical_core_cpus.end());
                    d.physical_core_cpus.erase(
                        std::unique(d.physical_core_cpus.begin(), d.physical_core_cpus.end()),
                        d.physical_core_cpus.end());
                    summary.l3_domains.push_back(std::move(d));
                }
            }
            off += rec_size;
        }
    }
#else
    (void)cache_buf;
    (void)cache_len;
    (void)core_buf;
    (void)core_len;
#endif
    FinalizeSummary(summary);
    return summary;
}

VcacheTopologySummary QueryVcacheTopology() {
#ifdef _WIN32
    DWORD cache_len = 0;
    GetLogicalProcessorInformationEx(RelationCache, nullptr, &cache_len);
    std::vector<std::uint8_t> cache_buf(cache_len);
    if (cache_len > 0) {
        if (!GetLogicalProcessorInformationEx(
                RelationCache,
                reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(cache_buf.data()),
                &cache_len)) {
            return {};
        }
    }
    DWORD core_len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &core_len);
    std::vector<std::uint8_t> core_buf(core_len);
    if (core_len > 0) {
        if (!GetLogicalProcessorInformationEx(
                RelationProcessorCore,
                reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(core_buf.data()),
                &core_len)) {
            core_buf.clear();
            core_len = 0;
        }
    }
    return ParseL3TopologyBuffers(cache_buf.data(), cache_len, core_buf.data(), core_len);
#else
    return {};
#endif
}

ScopedVcacheThreadPin::ScopedVcacheThreadPin(bool enabled, std::uint16_t group, std::uint16_t logical_cpu) noexcept {
#ifdef _WIN32
    if (!enabled || logical_cpu >= 64u) {
        return;
    }
    GROUP_AFFINITY ga{};
    ga.Group = group;
    ga.Mask = static_cast<KAFFINITY>(std::uint64_t{1} << logical_cpu);
    GROUP_AFFINITY prev{};
    if (SetThreadGroupAffinity(GetCurrentThread(), &ga, &prev) != 0) {
        active_ = true;
        prev_group_ = prev.Group;
        prev_mask_ = static_cast<std::uint64_t>(prev.Mask);
    }
#else
    (void)enabled;
    (void)group;
    (void)logical_cpu;
#endif
}

ScopedVcacheThreadPin::~ScopedVcacheThreadPin() noexcept {
#ifdef _WIN32
    if (active_) {
        GROUP_AFFINITY prev{};
        prev.Group = prev_group_;
        prev.Mask = static_cast<KAFFINITY>(prev_mask_);
        (void)SetThreadGroupAffinity(GetCurrentThread(), &prev, nullptr);
    }
#endif
}

std::vector<std::uint16_t> SelectVcacheWorkerCpus(
    const VcacheTopologySummary& topo,
    const VcachePinConfig& cfg,
    std::size_t num_threads,
    std::uint16_t* out_group) {
    if (!cfg.enable_vcache_pinning || !topo.asymmetric_vcache || num_threads == 0u ||
        topo.vcache_domain_index >= topo.l3_domains.size() ||
        topo.vcache_physical_core_cpus.size() < num_threads) {
        return {};
    }
    if (out_group != nullptr) {
        *out_group = topo.l3_domains[topo.vcache_domain_index].group;
    }
    return std::vector<std::uint16_t>(
        topo.vcache_physical_core_cpus.begin(),
        topo.vcache_physical_core_cpus.begin() + static_cast<std::ptrdiff_t>(num_threads));
}

}  // namespace sonder::backends::llamacpp
