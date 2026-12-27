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
        summary.vcache_physical_core_group_cpus = summary.l3_domains[max_idx].physical_core_group_cpus;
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
    constexpr std::size_t kProcMasksOff = offsetof(PROCESSOR_RELATIONSHIP, GroupMask);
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
                const std::size_t payload_bytes = rec_size - kProcOff;
                WORD group_count = 0u;
                std::memcpy(&group_count, core_buf + off + kProcOff + offsetof(PROCESSOR_RELATIONSHIP, GroupCount), sizeof(group_count));
                if (group_count >= 1u) {
                    const std::size_t max_groups = (payload_bytes >= kProcMasksOff)
                        ? (payload_bytes - kProcMasksOff) / sizeof(GROUP_AFFINITY)
                        : 0u;
                    if (static_cast<std::size_t>(group_count) <= max_groups) {
                        for (WORD gi = 0u; gi < group_count; ++gi) {
                            GROUP_AFFINITY ga{};
                            std::memcpy(&ga, core_buf + off + kProcOff + kProcMasksOff + static_cast<std::size_t>(gi) * sizeof(GROUP_AFFINITY), sizeof(ga));
                            const std::uint64_t m = static_cast<std::uint64_t>(ga.Mask);
                            if (m != 0u) {
                                cores.push_back(CoreRep{ga.Group, m, LowestSetBit(m)});
                            }
                        }
                    }
                }
            }
            off += rec_size;
        }
    }

    constexpr std::size_t kCacheOff = offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Cache);
    constexpr std::size_t kCacheMasksOff = offsetof(CACHE_RELATIONSHIP, GroupMask);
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
                const std::size_t payload_bytes = rec_size - kCacheOff;
                CACHE_RELATIONSHIP cache{};
                std::memcpy(&cache, cache_buf + off + kCacheOff, sizeof(cache));
                if (cache.Level == 3u) {
                    const WORD declared_groups = (cache.GroupCount == 0u) ? 1u : cache.GroupCount;
                    const std::size_t max_groups = (payload_bytes >= kCacheMasksOff)
                        ? (payload_bytes - kCacheMasksOff) / sizeof(GROUP_AFFINITY)
                        : 0u;
                    if (static_cast<std::size_t>(declared_groups) <= max_groups) {
                        std::vector<GROUP_AFFINITY> masks(declared_groups);
                        for (WORD gi = 0u; gi < declared_groups; ++gi) {
                            std::memcpy(&masks[gi],
                                        cache_buf + off + kCacheOff + kCacheMasksOff + static_cast<std::size_t>(gi) * sizeof(GROUP_AFFINITY),
                                        sizeof(GROUP_AFFINITY));
                        }
                        L3DomainInfo d{};
                        d.group = masks[0].Group;
                        d.associativity = cache.Associativity;
                        d.mask = static_cast<std::uint64_t>(masks[0].Mask);
                        d.cache_bytes = static_cast<std::uint64_t>(cache.CacheSize);
                        d.line_size = cache.LineSize;
                        for (const auto& ga : masks) {
                            const std::uint64_t gm = static_cast<std::uint64_t>(ga.Mask);
                            if (gm == 0u) continue;
                            for (const auto& c : cores) {
                                if (c.group == ga.Group && (c.mask & gm) != 0u) {
                                    d.physical_core_group_cpus.push_back(GroupCpu{c.group, c.rep_cpu});
                                }
                            }
                        }
                        std::sort(d.physical_core_group_cpus.begin(), d.physical_core_group_cpus.end());
                        d.physical_core_group_cpus.erase(
                            std::unique(d.physical_core_group_cpus.begin(), d.physical_core_group_cpus.end()),
                            d.physical_core_group_cpus.end());
                        for (const auto& gc : d.physical_core_group_cpus) {
                            if (gc.group == d.group) {
                                d.physical_core_cpus.push_back(gc.logical_cpu);
                            }
                        }
                        summary.l3_domains.push_back(std::move(d));
                    }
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

std::vector<GroupCpu> SelectVcacheWorkerGroupCpus(
    const VcacheTopologySummary& topo,
    const VcachePinConfig& cfg,
    std::size_t num_threads) {
    if (!cfg.enable_vcache_pinning || !topo.asymmetric_vcache || num_threads == 0u ||
        topo.vcache_domain_index >= topo.l3_domains.size() ||
        topo.vcache_physical_core_group_cpus.size() < num_threads) {
        return {};
    }
    return std::vector<GroupCpu>(
        topo.vcache_physical_core_group_cpus.begin(),
        topo.vcache_physical_core_group_cpus.begin() + static_cast<std::ptrdiff_t>(num_threads));
}

std::vector<GroupCpu> SelectBackgroundNonVcacheGroupCpus(
    const VcacheTopologySummary& topo,
    const VcachePinConfig& cfg,
    std::size_t num_threads) {
    if (!cfg.enable_vcache_pinning || !topo.asymmetric_vcache || num_threads == 0u ||
        topo.l3_domains.size() != 2u || topo.vcache_domain_index >= 2u) {
        return {};
    }
    const auto& vcache = topo.l3_domains[topo.vcache_domain_index];
    const auto& background = topo.l3_domains[1u - topo.vcache_domain_index];
    if (vcache.cache_bytes <= kVcacheThresholdBytes ||
        background.cache_bytes == 0u || background.cache_bytes >= vcache.cache_bytes ||
        topo.max_l3_bytes != vcache.cache_bytes || topo.min_l3_bytes != background.cache_bytes ||
        topo.vcache_physical_core_group_cpus != vcache.physical_core_group_cpus ||
        background.physical_core_group_cpus.size() < num_threads ||
        vcache.physical_core_group_cpus.size() < num_threads ||
        (vcache.group == background.group && (vcache.mask & background.mask) != 0u)) {
        return {};
    }
    const auto valid_domain = [](const L3DomainInfo& domain) {
        const auto& cpus = domain.physical_core_group_cpus;
        if (domain.mask == 0u || cpus.empty()) {
            return false;
        }
        for (std::size_t i = 0; i < cpus.size(); ++i) {
            const auto& cpu = cpus[i];
            if (cpu.logical_cpu >= 64u ||
                (cpu.group == domain.group &&
                 (domain.mask & (std::uint64_t{1} << cpu.logical_cpu)) == 0u) ||
                std::find(cpus.begin(), cpus.begin() + static_cast<std::ptrdiff_t>(i), cpu)
                    != cpus.begin() + static_cast<std::ptrdiff_t>(i)) {
                return false;
            }
        }
        return true;
    };
    if (!valid_domain(vcache) || !valid_domain(background)) {
        return {};
    }
    for (const auto& cpu : background.physical_core_group_cpus) {
        if (std::find(vcache.physical_core_group_cpus.begin(),
                      vcache.physical_core_group_cpus.end(), cpu)
            != vcache.physical_core_group_cpus.end()) {
            return {};
        }
    }
    return std::vector<GroupCpu>(
        background.physical_core_group_cpus.begin(),
        background.physical_core_group_cpus.begin() + static_cast<std::ptrdiff_t>(num_threads));
}

std::vector<std::uint16_t> SelectVcacheWorkerCpus(
    const VcacheTopologySummary& topo,
    const VcachePinConfig& cfg,
    std::size_t num_threads,
    std::uint16_t* out_group) {
    const auto group_cpus = SelectVcacheWorkerGroupCpus(topo, cfg, num_threads);
    if (!group_cpus.empty()) {
        const std::uint16_t primary_group = group_cpus.front().group;
        bool single_group = true;
        for (const auto& gc : group_cpus) {
            if (gc.group != primary_group) {
                single_group = false;
                break;
            }
        }
        if (single_group) {
            if (out_group != nullptr) {
                *out_group = primary_group;
            }
            std::vector<std::uint16_t> out;
            out.reserve(group_cpus.size());
            for (const auto& gc : group_cpus) {
                out.push_back(gc.logical_cpu);
            }
            return out;
        }
    }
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
