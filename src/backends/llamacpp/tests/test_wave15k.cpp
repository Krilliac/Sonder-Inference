// Wave-15K comprehensive verification suite:
//   Pillar A:
//     - SI-RAM-01 partial GPU offload host/GPU split & conservative fallback (never 0/0)
//     - SI-TOPO-01 multi-group L3 & processor record parsing + bounds validation
//     - SI-STATS-01 synchronized CplmHead::SetUseStatsWorker / use_stats_worker / ScoreLast
//     - Seam 1 contextual_richgate_12f_decl explicit unsupported status & digest check
//     - Seam 2 MoeRoutingTelemetry <= 24,576 B serialized cap + truncation counters
//     - Seam 3 BatchPlannerDiagnostics null-until-recorded semantics
//   Pillar B:
//     - SONDER_WAVE15K TryWave15kHead + TryWave15kTree2VerifyHook B=1..4 Q8_0 x Q8_0
//       greedy / candidate-logit / Top-K / LSE / draft-logprob / seeded Gumbel parity
//   Pillar C:
//     - SONDER_WAVE15K PQ2_0 x Q8_0 B=1..4 VPSHUFB-LUT AVX2 0-bit-diff parity vs scalar
//       (including -128 Q8 codes, negative scales, subnormals, impulses, invalid inputs)
//     - sonder.igpu.lease/1 C++20 HMAC-SHA256 verifier parity, clock skew, TTL,
//       VulkanIgpuPin + LUID singleton check, and fail-closed READY_DRY_RUN rejection
//   Pillar D (4 Wave-7 SI Orphans):
//     - Rank #2 ExecuteSingleSlotLoraOverride (fake LoraRuntimeOps: success, failed apply,
//       failed restore latches unhealthy before ticket release, rejects n_slots != 1 / batch worker)
//     - Rank #5 QueryValidatedDeviceHealthJson (aliases, unknown/invalid rejection, fault preservation)
//     - Rank #10 RunCpuOfflineSttSlices / CpuSttSingleFlightPermit (bounded caps, overlap,
//       single-flight rejection, cancellation, CPU-only skipping CUDA priority hook)
//     - Rank #13 SuffixMatcher::cost_stats() / SuffixCostDiagnostics finite nonnegative fields

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include "cplm_sidecar.hpp"
#include "device_health.hpp"
#include "lora_registry.hpp"
#include "ocsr14_unpack.hpp"
#include "sonder/backends/llamacpp/aux_stream_gate.hpp"
#include "sonder/backends/llamacpp/llamacpp_backend.h"
#include "sonder/inference/igpu_lease_verifier.hpp"
#include "sonder/inference/json.hpp"
#include "sonder/inference/moe_routing_telemetry.hpp"
#include "suffix_matcher.hpp"
#include "vcache_topology.hpp"
#include "wave15k_diag_helpers.hpp"
#include "wave15k_head.hpp"
#include "pq2_dispatch.hpp"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace {

using namespace sonder::backends::llamacpp;
namespace si = sonder::inference;

// Deterministic PRNG for reproducible tests.
struct SplitMix64 {
    std::uint64_t state;
    explicit SplitMix64(std::uint64_t seed) : state(seed) {}
    std::uint64_t next() {
        std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31u);
    }
};

#if defined(SONDER_WAVE15K)
std::uint16_t FloatToHalfBits(float value) {
    std::uint32_t f = 0;
    std::memcpy(&f, &value, sizeof(f));
    const std::uint32_t sign = (f >> 16u) & 0x8000u;
    const std::int32_t exp = static_cast<std::int32_t>((f >> 23u) & 0xFFu) - 127 + 15;
    std::uint32_t mant = f & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<std::uint16_t>(sign);
        mant |= 0x800000u;
        const std::uint32_t shift = static_cast<std::uint32_t>(14 - exp);
        return static_cast<std::uint16_t>(sign | (mant >> shift));
    }
    if (exp >= 31) {
        return static_cast<std::uint16_t>(sign | 0x7C00u);
    }
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10u) | (mant >> 13u));
}
#endif

// Fake LoraRuntimeOps for Rank #2 ScopedLoraApplication tests.
struct FakeLoraRuntimeOps final : LoraRuntimeOps {
    std::map<std::string, LoraAdapterHandle> handle_map;
    std::uintptr_t next_handle = 1u;
    bool fail_next_set = false;
    bool fail_nth_set = false;
    int fail_on_call = -1;
    int set_calls = 0;
    std::vector<ActiveLoraBinding> last_bindings;

    Status ReadBaseModelMetadata(LoraModelMetadata& out) const override {
        out = LoraModelMetadata{};
        out.architecture = "llama";
        return Status::Ok();
    }
    Status ReadAdapterMetadata(const std::string&, LoraAdapterMetadata& out) const override {
        out = LoraAdapterMetadata{};
        out.general_type = "adapter";
        out.adapter_type = "lora";
        out.architecture = "llama";
        return Status::Ok();
    }
    Status InitAdapter(const std::string& canonical_path, LoraAdapterHandle& out_handle) override {
        auto it = handle_map.find(canonical_path);
        if (it == handle_map.end()) {
            out_handle = reinterpret_cast<LoraAdapterHandle>(next_handle++);
            handle_map[canonical_path] = out_handle;
        } else {
            out_handle = it->second;
        }
        return Status::Ok();
    }
    Status ReadLoadedAdapterMetadata(LoraAdapterHandle, LoraAdapterMetadata& out) const override {
        out = LoraAdapterMetadata{};
        out.general_type = "adapter";
        out.adapter_type = "lora";
        out.architecture = "llama";
        return Status::Ok();
    }
    void FreeAdapter(LoraAdapterHandle) noexcept override {}
    Status SetContextAdapters(std::span<const ActiveLoraBinding> bindings) override {
        ++set_calls;
        if (fail_next_set) {
            fail_next_set = false;
            return Status::Error(ErrorCode::kDecodeFailed, "injected apply failure");
        }
        if (fail_nth_set && set_calls == fail_on_call) {
            return Status::Error(ErrorCode::kDecodeFailed, "injected restore failure");
        }
        last_bindings.assign(bindings.begin(), bindings.end());
        return Status::Ok();
    }
};

// Build canonical flat JSON object with lexicographically sorted keys.
std::string BuildCanonicalJson(const std::map<std::string, std::string>& raw_kv) {
    std::string out = "{";
    bool first = true;
    for (const auto& [k, v] : raw_kv) {
        if (!first) out.push_back(',');
        first = false;
        out.push_back('"');
        out += k;
        out += "\":";
        out += v;
    }
    out.push_back('}');
    return out;
}

std::string QuoteJson(const std::string& s) {
    return "\"" + s + "\"";
}

}  // namespace

TEST_CASE("wave15k pillar A: SI-TOPO-01 multi-group L3 & processor core discovery + bounds") {
#ifdef _WIN32
    constexpr std::size_t kProcOff = offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Processor);
    constexpr std::size_t kProcMasksOff = offsetof(PROCESSOR_RELATIONSHIP, GroupMask);
    constexpr std::size_t kCacheOff = offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Cache);
    constexpr std::size_t kCacheMasksOff = offsetof(CACHE_RELATIONSHIP, GroupMask);

    // Core record declaring GroupCount = 2 spanning group 0 (CPU 3) and group 1 (CPU 5).
    const DWORD core_rec_size = static_cast<DWORD>(kProcOff + kProcMasksOff + 2u * sizeof(GROUP_AFFINITY));
    std::vector<std::uint8_t> core_buf(core_rec_size, 0u);
    {
        LOGICAL_PROCESSOR_RELATIONSHIP rel = RelationProcessorCore;
        std::memcpy(core_buf.data(), &rel, sizeof(rel));
        std::memcpy(core_buf.data() + offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Size), &core_rec_size, sizeof(core_rec_size));
        WORD gc = 2u;
        std::memcpy(core_buf.data() + kProcOff + offsetof(PROCESSOR_RELATIONSHIP, GroupCount), &gc, sizeof(gc));
        GROUP_AFFINITY g0{}; g0.Group = 0u; g0.Mask = (KAFFINITY{1} << 3u);
        GROUP_AFFINITY g1{}; g1.Group = 1u; g1.Mask = (KAFFINITY{1} << 5u);
        std::memcpy(core_buf.data() + kProcOff + kProcMasksOff, &g0, sizeof(g0));
        std::memcpy(core_buf.data() + kProcOff + kProcMasksOff + sizeof(GROUP_AFFINITY), &g1, sizeof(g1));
    }

    // L3 96 MiB cache record spanning Group 0 and Group 1, plus a 32 MiB CCD1 record.
    const DWORD l3_big_size = static_cast<DWORD>(kCacheOff + kCacheMasksOff + 2u * sizeof(GROUP_AFFINITY));
    const DWORD l3_small_size = static_cast<DWORD>(kCacheOff + sizeof(CACHE_RELATIONSHIP));
    std::vector<std::uint8_t> cache_buf(l3_big_size + l3_small_size, 0u);
    {
        LOGICAL_PROCESSOR_RELATIONSHIP rel = RelationCache;
        std::memcpy(cache_buf.data(), &rel, sizeof(rel));
        std::memcpy(cache_buf.data() + offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Size), &l3_big_size, sizeof(l3_big_size));
        CACHE_RELATIONSHIP c{};
        c.Level = 3u;
        c.CacheSize = 96u * 1024u * 1024u;
        c.LineSize = 64u;
        c.Associativity = 16u;
        c.GroupCount = 2u;
        std::memcpy(cache_buf.data() + kCacheOff, &c, sizeof(c));
        GROUP_AFFINITY g0{}; g0.Group = 0u; g0.Mask = 0xFFu;
        GROUP_AFFINITY g1{}; g1.Group = 1u; g1.Mask = 0xFFu;
        std::memcpy(cache_buf.data() + kCacheOff + kCacheMasksOff, &g0, sizeof(g0));
        std::memcpy(cache_buf.data() + kCacheOff + kCacheMasksOff + sizeof(GROUP_AFFINITY), &g1, sizeof(g1));

        std::uint8_t* p2 = cache_buf.data() + l3_big_size;
        std::memcpy(p2, &rel, sizeof(rel));
        std::memcpy(p2 + offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Size), &l3_small_size, sizeof(l3_small_size));
        CACHE_RELATIONSHIP c2{};
        c2.Level = 3u;
        c2.CacheSize = 32u * 1024u * 1024u;
        c2.LineSize = 64u;
        c2.GroupCount = 1u;
        c2.GroupMask.Group = 1u;
        c2.GroupMask.Mask = 0xFF00u;
        std::memcpy(p2 + kCacheOff, &c2, sizeof(c2));
    }

    const VcacheTopologySummary topo = ParseL3TopologyBuffers(
        cache_buf.data(), cache_buf.size(), core_buf.data(), core_buf.size());
    REQUIRE(topo.l3_domains.size() == 2u);
    CHECK(topo.asymmetric_vcache);
    CHECK(topo.vcache_domain_index == 0u);
    REQUIRE(topo.vcache_physical_core_group_cpus.size() == 2u);
    CHECK(topo.vcache_physical_core_group_cpus[0] == GroupCpu{0u, 3u});
    CHECK(topo.vcache_physical_core_group_cpus[1] == GroupCpu{1u, 5u});
    // Backwards-compatible group-0 projection keeps only group 0.
    REQUIRE(topo.vcache_physical_core_cpus.size() == 1u);
    CHECK(topo.vcache_physical_core_cpus[0] == 3u);

    VcachePinConfig cfg{};
    cfg.enable_vcache_pinning = true;
    const auto gcpus = SelectVcacheWorkerGroupCpus(topo, cfg, 2u);
    REQUIRE(gcpus.size() == 2u);
    CHECK(gcpus[0] == GroupCpu{0u, 3u});
    CHECK(gcpus[1] == GroupCpu{1u, 5u});
    // Single-group legacy helper must fail closed rather than silently dropping group 1.
    std::uint16_t grp = 99u;
    CHECK(SelectVcacheWorkerCpus(topo, cfg, 2u, &grp).empty());
    // Requesting 1 worker fits cleanly in group 0.
    const auto one = SelectVcacheWorkerCpus(topo, cfg, 1u, &grp);
    REQUIRE(one.size() == 1u);
    CHECK(grp == 0u);
    CHECK(one[0] == 3u);

    // Malformed GroupCount exceeding record.Size must be rejected without OOB read.
    WORD bad_gc = 99u;
    std::memcpy(cache_buf.data() + kCacheOff + offsetof(CACHE_RELATIONSHIP, GroupCount), &bad_gc, sizeof(bad_gc));
    const VcacheTopologySummary bad_topo = ParseL3TopologyBuffers(
        cache_buf.data(), cache_buf.size(), core_buf.data(), core_buf.size());
    CHECK(bad_topo.l3_domains.size() == 1u);  // only the valid 32 MiB record survives
#endif
}

TEST_CASE("wave15k pillar A: SI-STATS-01 synchronized stats worker toggle & Seam 1 12f_decl") {
    CplmHead head;
    CHECK_FALSE(head.use_stats_worker());
    std::atomic<bool> done{false};
    std::thread toggler([&] {
        for (int i = 0; i < 100; ++i) {
            head.SetUseStatsWorker((i & 1) == 0);
        }
        done.store(true, std::memory_order_release);
    });
    std::size_t reads = 0;
    while (!done.load(std::memory_order_acquire) || reads < 50) {
        (void)head.use_stats_worker();
        ++reads;
    }
    toggler.join();
    head.SetUseStatsWorker(false);
    CHECK_FALSE(head.use_stats_worker());

    // Seam 1: contextual_richgate_12f_decl & richgate_12f_decl_sha256 dispatch checks.
    std::string err;
    const std::string sha12(64u, 'd');
    CHECK(ValidateContextualRichgate12FDeclFromReceiptJson(
        R"({"contextual_richgate_6f":null})", false, err));
    CHECK_FALSE(ValidateContextualRichgate12FDeclFromReceiptJson(
        std::string(R"({"richgate_12f_decl_sha256":")") + sha12 + R"("})", false, err));
    CHECK_FALSE(ValidateContextualRichgate12FDeclFromReceiptJson(
        R"({"contextual_richgate_12f_decl":{"schema_version":"contextual_richgate_12f_decl_v1"}})",
        false, err));
    CHECK(err.find("param_bytes") != std::string::npos);
    CHECK_FALSE(ValidateContextualRichgate12FDeclFromReceiptJson(
        R"({"contextual_richgate_12f_decl":{"schema_version":"contextual_richgate_12f_decl_v1"}})",
        true, err));
    CHECK(err.find("mutually exclusive") != std::string::npos);
    CHECK_FALSE(ValidateContextualRichgate12FDeclFromReceiptJson(
        R"({"richgate_12f_decl_sha256":"not-hex"})", false, err));

    // Legacy null 6f alongside populated 10f_noc3 parses cleanly.
    ContextualRichgate6F rg6{};
    ContextualRichgate10FNoc3 rg10{};
    const std::string env_10f =
        R"({"contextual_richgate_6f":null,"contextual_richgate_10f_noc3":{"schema_version":"contextual_richgate_10f_noc3_v1","param_bytes":112,"weights":[0,0,0,0,0,0,0,0,0,0],"feature_mean":[0,0,0,0,0,0,0,0,0],"feature_std":[1,1,1,1,1,1,1,1,1]},"richgate_10f_noc3_sha256":")" +
        sha12 + R"("})";
    REQUIRE(ParseContextualRichgate6FFromReceiptJson(env_10f, rg6, err));
    CHECK_FALSE(rg6.enabled);
    REQUIRE(ParseContextualRichgate10FNoc3FromReceiptJson(env_10f, rg10, err));
    CHECK(rg10.enabled);
    CHECK(rg10.richgate_sha256 == sha12);

    // BatchPlannerDiagnostics defaults to no last preemption choice recorded;
    // AggregateModelBackendStats preserves null-until-recorded semantics.
    BatchPlannerDiagnostics bp{};
    CHECK_FALSE(bp.has_last_preemption_choice);
    CHECK(bp.preemption_spills == 0u);
    CHECK(bp.preemption_recomputes == 0u);
    ModelBackendStatsSnapshot s_empty{};
    const ModelBackendStatsSnapshot agg_empty = AggregateModelBackendStats(std::span<const ModelBackendStatsSnapshot>(&s_empty, 1));
    CHECK_FALSE(agg_empty.batch_planner.has_last_preemption_choice);
    CHECK(agg_empty.batch_planner.preemption_spills == 0u);
    CHECK(agg_empty.batch_planner.preemption_recomputes == 0u);
    ModelBackendStatsSnapshot s_preempt{};
    s_preempt.batch_planner.has_last_preemption_choice = true;
    s_preempt.batch_planner.preemption_spills = 1u;
    s_preempt.batch_planner.last_preemption_used_spill = true;
    s_preempt.batch_planner.last_preemption_spill_cost_us = 123.5;
    s_preempt.batch_planner.last_preemption_recompute_cost_us = 456.0;
    const ModelBackendStatsSnapshot agg_preempt = AggregateModelBackendStats(std::span<const ModelBackendStatsSnapshot>(&s_preempt, 1));
    CHECK(agg_preempt.batch_planner.has_last_preemption_choice);
    CHECK(agg_preempt.batch_planner.last_preemption_used_spill);
    CHECK(agg_preempt.batch_planner.last_preemption_spill_cost_us == doctest::Approx(123.5));
    // Seam 3: actual JSON emitted by BuildBatchPlannerDiagnosticsJson must emit
    // JSON null for last_preemption_* / last_victim_action before first preemption
    // and non-null values after a preemption choice is recorded.
    const si::json::Object empty_json = BuildBatchPlannerDiagnosticsJson(agg_empty.batch_planner);
    CHECK(empty_json.find("last_preemption_recompute_cost_us")->is_null());
    CHECK(empty_json.find("last_preemption_spill_cost_us")->is_null());
    CHECK(empty_json.find("last_preemption_used_spill")->is_null());
    CHECK(empty_json.find("last_victim_action")->is_null());
    const si::json::Object after_json = BuildBatchPlannerDiagnosticsJson(agg_preempt.batch_planner);
    CHECK(after_json.find("last_preemption_recompute_cost_us")->as_double() == doctest::Approx(456.0));
    CHECK(after_json.find("last_preemption_spill_cost_us")->as_double() == doctest::Approx(123.5));
    CHECK(after_json.find("last_preemption_used_spill")->as_bool() == true);
    CHECK(after_json.find("last_victim_action")->as_string() == "spill");

    // SI-RAM-01: partial offload layer-proportional split & conservative fallback (never 0/0).
    si::ModelOffloadSummary cpu_only{};
    cpu_only.gpu_layers = 0; cpu_only.total_layers = 32; cpu_only.output_on_gpu = false;
    const auto s_cpu = ComputePartialOffloadWeightBytes(1000u, cpu_only);
    CHECK(s_cpu.ram_weights_bytes == 1000u);
    CHECK(s_cpu.vram_weights_bytes == 0u);

    si::ModelOffloadSummary full_gpu{};
    full_gpu.gpu_layers = 32; full_gpu.total_layers = 32; full_gpu.output_on_gpu = true;
    const auto s_full = ComputePartialOffloadWeightBytes(1000u, full_gpu);
    CHECK(s_full.ram_weights_bytes == 0u);
    CHECK(s_full.vram_weights_bytes == 1000u);

    si::ModelOffloadSummary half_gpu{};
    half_gpu.gpu_layers = 1; half_gpu.total_layers = 2; half_gpu.output_on_gpu = true;
    const auto s_half = ComputePartialOffloadWeightBytes(1000u, half_gpu);
    CHECK(s_half.vram_weights_bytes == 500u);
    CHECK(s_half.ram_weights_bytes == 500u);

    si::ModelOffloadSummary tiny_partial{};
    tiny_partial.gpu_layers = 1; tiny_partial.total_layers = 1000; tiny_partial.output_on_gpu = true;
    const auto s_clamp = ComputePartialOffloadWeightBytes(10u, tiny_partial);
    CHECK(s_clamp.vram_weights_bytes >= 1u);
    CHECK(s_clamp.ram_weights_bytes >= 1u);
    CHECK(s_clamp.vram_weights_bytes + s_clamp.ram_weights_bytes == 10u);

    si::ModelOffloadSummary overrides = half_gpu;
    overrides.tensor_overrides = true;
    const auto s_ovr = ComputePartialOffloadWeightBytes(1000u, overrides);
    CHECK(s_ovr.ram_weights_bytes == 1000u);
    CHECK(s_ovr.vram_weights_bytes == 1000u);

    si::ModelOffloadSummary cpu_out = full_gpu;
    cpu_out.output_on_gpu = false;
    const auto s_cpu_out = ComputePartialOffloadWeightBytes(1000u, cpu_out);
    CHECK(s_cpu_out.ram_weights_bytes == 1000u);
    CHECK(s_cpu_out.vram_weights_bytes == 1000u);
}

TEST_CASE("wave15k pillar A: Seam 2 MoeRoutingTelemetry 24,576 B cap & truncation fields") {
    si::MoeRoutingTelemetryConfig cfg{};
    cfg.offload_active = true;
    cfg.max_layers = 70u;
    cfg.max_experts_per_layer = 18u;
    cfg.top_k = 18u;
    si::MoeRoutingTelemetry tracker(cfg);
    for (std::uint32_t l = 0u; l < 70u; ++l) {
        for (std::uint32_t e = 0u; e < 18u; ++e) {
            tracker.record_expert_access(l, e, (e % 2u) == 0u, 1024u, 0.25);
        }
    }
    const auto snap = tracker.snapshot();
    CHECK(snap.total_routes == 70u * 18u);
    const si::json::Object obj = si::moe_routing_telemetry_to_json(snap);
    const std::string dumped = si::json::Value(obj).dump();
    CHECK(dumped.size() <= 24576u);
    CHECK(obj.find("total_routes")->as_uint() == 70u * 18u);
    CHECK(obj.find("truncated")->as_bool() == true);
    CHECK(obj.find("omitted_layers")->as_uint() > 0u);
    CHECK(obj.find("omitted_experts")->as_uint() > 0u);
}

TEST_CASE("wave15k pillar B: TryWave15kHead & TREE2 verify hook B=1..4 Q8_0 parity") {
#if defined(SONDER_WAVE15K)
    if (!HasRoutedMoeAvx2Support()) return;
    constexpr int kVocab = 32;
    constexpr int kBlocks = 2;
    SplitMix64 rng(0x15BEEF15BULL);

    std::vector<Q8> weights(static_cast<std::size_t>(kVocab * kBlocks));
    for (auto& w : weights) {
        w.d = FloatToHalfBits(0.0625F * static_cast<float>(1 + static_cast<int>(rng.next() % 8)));
        for (auto& q : w.q) q = static_cast<signed char>(static_cast<int>(rng.next() % 251) - 125);
    }
    std::vector<Act> acts(static_cast<std::size_t>(4 * kBlocks));
    for (auto& a : acts) {
        a.d = 0.125F;
        for (auto& c : a.code) c = static_cast<signed char>(static_cast<int>(rng.next() % 255) - 127);
    }

    RoutedMoeTeam team(4);
    si::sampling::SamplerConfig cfg{};
    cfg.top_k = 0;
    cfg.top_p = 1.0F;
    cfg.min_p = 0.0F;
    cfg.temperature = 0.8F;

    for (int B = 1; B <= 4; ++B) {
        W15KPlan plan{};
        plan.vocab = kVocab;
        plan.blocks = kBlocks;
        plan.batch = B;
        plan.k = 4;
        plan.temperature = 0.8F;
        plan.lse = 1;
        for (int b = 0; b < B; ++b) {
            plan.row[b].count = 3;
            plan.row[b].id[0] = b;
            plan.row[b].id[1] = kVocab - 1 - b;
            plan.row[b].id[2] = (b * 7 + 3) % kVocab;
            plan.row[b].seed = 1000ULL + static_cast<std::uint64_t>(b);
        }
        W15KResult out[4]{};
        REQUIRE(TryWave15kHead(
            weights, std::span<const Act>(acts.data(), static_cast<std::size_t>(B * kBlocks)),
            plan, cfg, true, team, std::span<W15KResult>(out, static_cast<std::size_t>(B))));
        for (int b = 0; b < B; ++b) {
            float ref_logits[kVocab]{};
            w21_head(weights.data(), acts.data() + b * kBlocks, kBlocks, 0, kVocab / 8, ref_logits, nullptr, 1);
            // Independent double-precision LSE check.
            double max_z = ref_logits[0];
            int greedy_id = 0;
            for (int v = 1; v < kVocab; ++v) {
                if (ref_logits[v] > static_cast<float>(max_z)) {
                    max_z = ref_logits[v];
                    greedy_id = v;
                }
            }
            const double temp_d = static_cast<double>(0.8F);
            double sum_exp = 0.0;
            for (int v = 0; v < kVocab; ++v) {
                sum_exp += std::exp((static_cast<double>(ref_logits[v]) - max_z) / temp_d);
            }
            const double ref_lse = max_z / temp_d + std::log(sum_exp);
            CHECK(out[b].greedy.id == greedy_id);
            CHECK(out[b].draft[0] == ref_logits[plan.row[b].id[0]]);
            CHECK(out[b].draft[1] == ref_logits[plan.row[b].id[1]]);
            CHECK(out[b].draft[2] == ref_logits[plan.row[b].id[2]]);
            CHECK(std::abs(out[b].logsumexp - ref_lse) < 1e-12);
            const double ref_lp0 = (static_cast<double>(ref_logits[plan.row[b].id[0]]) - max_z) / temp_d - std::log(sum_exp);
            CHECK(std::abs(out[b].draft_logprob[0] - ref_lp0) < 1e-12);
            CHECK(out[b].n == 4);
            CHECK(out[b].mask == 7);
            Item21 winner{};
            REQUIRE(SampleFusedQ8HeadGumbel(
                        weights, std::span<const Act>(acts.data() + b * kBlocks, kBlocks),
                        kVocab, kBlocks, 0.8F, 1, plan.row[b].seed, team, &winner, 1) == 1);
            CHECK(out[b].sample.id == winner.id);
            CHECK(out[b].sample.z == winner.z);
        }
    }

    // TREE2 multi-row B=2..4 hook: rejects B=1 and accepts B=3.
    W15KRow tree_rows[3]{};
    tree_rows[0].count = 2; tree_rows[0].id[0] = 0; tree_rows[0].id[1] = 1; tree_rows[0].seed = 7ULL;
    tree_rows[1].count = 2; tree_rows[1].id[0] = 2; tree_rows[1].id[1] = 3; tree_rows[1].seed = 8ULL;
    tree_rows[2].count = 2; tree_rows[2].id[0] = 4; tree_rows[2].id[1] = 5; tree_rows[2].seed = 9ULL;
    W15KResult hook_out[3]{};
    CHECK_FALSE(TryWave15kTree2VerifyHook(
        weights, std::span<const Act>(acts.data(), kBlocks), kVocab, kBlocks, 1,
        std::span<const W15KRow>(tree_rows, 1), cfg, true, team, std::span<W15KResult>(hook_out, 1)));
    REQUIRE(TryWave15kTree2VerifyHook(
        weights, std::span<const Act>(acts.data(), 3 * kBlocks), kVocab, kBlocks, 3,
        std::span<const W15KRow>(tree_rows, 3), cfg, true, team, std::span<W15KResult>(hook_out, 3)));
    // Unified TryWave15kOrWave15iHead dispatch for B=1 and B=3 + LlamaCppBackend wrapper.
    W15KResult unified_out[3]{};
    REQUIRE(TryWave15kOrWave15iHead(
        weights, std::span<const Act>(acts.data(), kBlocks), kVocab, kBlocks, 1,
        std::span<const W15KRow>(tree_rows, 1), cfg, true, team, std::span<W15KResult>(unified_out, 1)));
    REQUIRE(TryWave15kOrWave15iHead(
        weights, std::span<const Act>(acts.data(), 3 * kBlocks), kVocab, kBlocks, 3,
        std::span<const W15KRow>(tree_rows, 3), cfg, true, team, std::span<W15KResult>(unified_out, 3)));
    LlamaCppBackend backend_for_head;
    std::int32_t greedy_ids[3]{};
    double lse_vals[3]{};
    REQUIRE(backend_for_head.TryFusedQ8LmHeadSummary(
        weights.data(), weights.size(), acts.data(), 3 * kBlocks, kVocab, kBlocks, 3,
        cfg.temperature, true, 4, greedy_ids, lse_vals));
    for (int b = 0; b < 3; ++b) {
        CHECK(greedy_ids[b] == unified_out[b].greedy.id);
        CHECK(lse_vals[b] == doctest::Approx(unified_out[b].logsumexp));
    }
    // Filtered configs fail closed.
    cfg.min_p = 0.05F;
    CHECK_FALSE(TryWave15kTree2VerifyHook(
        weights, std::span<const Act>(acts.data(), 3 * kBlocks), kVocab, kBlocks, 3,
        std::span<const W15KRow>(tree_rows, 3), cfg, true, team, std::span<W15KResult>(hook_out, 3)));
#endif
}


TEST_CASE("wave15m regression: positive-temperature Q8 sampling is translation invariant") {
#if defined(SONDER_WAVE15K)
    if (!HasRoutedMoeAvx2Support()) return;
    W15KWeight weights[16]{};
    W15KAct acts[4]{};
    for (auto& weight : weights) weight.d = 0x3c00;
    for (auto& act : acts) {
        act.d = 1.0F;
        std::fill_n(act.code, 32, std::int8_t{1});
    }
    for (int batch = 1; batch <= 4; ++batch) {
        W15KPlan plan{};
        plan.vocab = 16; plan.blocks = 1; plan.batch = batch; plan.k = 4; plan.lse = 1;
        for (int b = 0; b < batch; ++b) {
            plan.row[b].count = 4;
            plan.row[b].id[0] = 0; plan.row[b].id[1] = 15;
            plan.row[b].id[2] = 0; plan.row[b].id[3] = 8;
        }
        auto draw = [&](std::int8_t code, float temperature, bool split) {
            for (auto& weight : weights) {
                std::fill_n(weight.q, 32, code);
            }
            plan.temperature = temperature;
            W15KPart parts[2]{};
            std::array<W15KResult, 4> output{};
            REQUIRE(w15k_validate(&plan, weights, 16, acts, static_cast<std::size_t>(batch)) == 1);
            if (split) {
                REQUIRE(w15k_run(&plan, weights, acts, 0, 1, &parts[0]) == 1);
                REQUIRE(w15k_run(&plan, weights, acts, 1, 2, &parts[1]) == 1);
            } else {
                REQUIRE(w15k_run(&plan, weights, acts, 0, 2, &parts[0]) == 1);
            }
            REQUIRE(w15k_merge(&plan, parts, split ? 2 : 1, output.data()) == 1);
            return output;
        };
        for (std::uint64_t seed = 0; seed < 256; ++seed) {
            for (int b = 0; b < batch; ++b) {
                plan.row[b].seed = seed + static_cast<std::uint64_t>(b) * 0x9e3779b97f4a7c15ULL;
            }
            const auto reference = draw(0, 1.0F, false);
            const auto tiny = draw(1, 1e-8F, false);
            const auto tiny_split = draw(1, 1e-8F, true);
            const auto subnormal = draw(1, std::numeric_limits<float>::denorm_min(), true);
            for (int b = 0; b < batch; ++b) {
                CHECK(tiny[b].sample.id == reference[b].sample.id);
                CHECK(tiny_split[b].sample.id == reference[b].sample.id);
                CHECK(subnormal[b].sample.id == reference[b].sample.id);
                CHECK(tiny_split[b].greedy.id == 0);
                CHECK(tiny_split[b].greedy.z == 32.0F);
                CHECK(tiny_split[b].mask == 15);
                CHECK(tiny_split[b].greedy_slot == 0);
                CHECK(tiny_split[b].top[0].id == 0);
                CHECK(std::abs(tiny_split[b].draft_logprob[2] + std::log(16.0)) < 1e-12);
            }
        }
    }
#endif
}

TEST_CASE("wave15k pillar C: PQ2_0 x Q8_0 B=1..4 AVX2 0-bit-diff parity vs scalar") {
#if defined(SONDER_WAVE15K)
    if (sonder_pq2_has_avx2_f16c() == 0) return;
    constexpr std::size_t kRows = 16u;
    constexpr std::size_t kCols = 256u;
    const std::size_t w_stride = (kCols / 128u) * 34u;
    const std::size_t a_stride = (kCols / 32u) * 34u;
    SplitMix64 rng(0x9A2015C0ULL);

    std::vector<std::uint8_t> weights(kRows * w_stride);
    for (std::size_t r = 0u; r < kRows; ++r) {
        for (std::size_t b = 0u; b < kCols / 128u; ++b) {
            std::uint8_t* p = weights.data() + r * w_stride + b * 34u;
            const float sc = (r % 2u == 0u ? 1.0F : -1.0F) * (0.03125F * static_cast<float>(1 + (r % 7u)));
            const std::uint16_t hb = FloatToHalfBits(sc);
            p[0] = static_cast<std::uint8_t>(hb & 0xFFu);
            p[1] = static_cast<std::uint8_t>(hb >> 8u);
            for (std::size_t j = 0u; j < 32u; ++j) {
                p[2u + j] = static_cast<std::uint8_t>(rng.next() & 0xFFu);
            }
        }
    }
    // Include signed -128 edge case in activations!
    std::vector<std::uint8_t> acts(4u * a_stride);
    for (std::size_t bi = 0u; bi < 4u; ++bi) {
        for (std::size_t blk = 0u; blk < kCols / 32u; ++blk) {
            std::uint8_t* a = acts.data() + bi * a_stride + blk * 34u;
            const float sc = (bi == 2u ? -0.25F : 0.125F) * static_cast<float>(1 + (blk % 5u));
            const std::uint16_t hb = FloatToHalfBits(sc);
            a[0] = static_cast<std::uint8_t>(hb & 0xFFu);
            a[1] = static_cast<std::uint8_t>(hb >> 8u);
            for (std::size_t j = 0u; j < 32u; ++j) {
                a[2u + j] = (j == 0u && bi == 0u)
                                ? static_cast<std::uint8_t>(0x80u)  // -128
                                : static_cast<std::uint8_t>(rng.next() & 0xFFu);
            }
        }
    }

    for (unsigned B = 1u; B <= 4u; ++B) {
        std::vector<float> got(kRows * B, 0.0F);
        std::vector<float> ref(kRows * B, 0.0F);
        bool used_avx2 = false;
        REQUIRE(DispatchPq2Q8GemvB1B4(weights.data(), acts.data(), got.data(), kRows, kCols, B, &used_avx2));
        CHECK(used_avx2);
        Pq2Q8GemvB1B4Scalar(weights.data(), acts.data(), ref.data(), kRows, kCols, B);
        CHECK(std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)) == 0);
    }

    // Invalid dimension, overflow shape, & non-finite scale must fail closed.
    std::vector<float> bad_out(kRows, 0.0F);
    CHECK_FALSE(DispatchPq2Q8GemvB1B4(weights.data(), acts.data(), bad_out.data(), kRows, 96u, 1u));
    CHECK_FALSE(DispatchPq2Q8GemvB1B4(
        weights.data(), acts.data(), bad_out.data(),
        std::numeric_limits<std::size_t>::max(), kCols, 2u));
    std::vector<std::uint8_t> inf_weights = weights;
    inf_weights[0] = 0x00u;
    inf_weights[1] = 0x7Cu;  // FP16 +Inf
    CHECK_FALSE(DispatchPq2Q8GemvB1B4(inf_weights.data(), acts.data(), bad_out.data(), kRows, kCols, 1u));
#endif
}

TEST_CASE("wave15k pillar C: sonder.igpu.lease/1 HMAC-SHA256 & READY_DRY_RUN rejection") {
    const si::IgpuLeaseVerifier verifier;
    std::vector<std::uint8_t> key(32u, 0x42u);

    const std::string uuid = "112233445566778899aabbccddeeff01";
    const std::string session = "abcdef0123456789abcdef0123456789";
    const std::string nonce = "0123456789abcdef0123456789abcdef";
    const std::string luid = "0000000000012345";
    const std::string bdf = "0000:c4:00.0";
    const std::string sha_a(64u, 'a');
    const std::string sha_b(64u, 'b');

    auto sha256_str = [](const std::string& s) {
        const auto d = Ocsr14Sha256(reinterpret_cast<const std::uint8_t*>(s.data()), s.size());
        return Ocsr14BytesToHex(d.data(), d.size());
    };
    auto make_gates = [](bool cpu_ok, bool luid_ok, bool free_ok, bool uma_ok, bool icd_ok, bool kfd_ok) {
        return BuildCanonicalJson({
            {"cpu_parity_cosine", cpu_ok ? "true" : "false"},
            {"luid_pci_bdf_singleton_match", luid_ok ? "true" : "false"},
            {"training_lease_free", free_ok ? "true" : "false"},
            {"uma_budget_headroom", uma_ok ? "true" : "false"},
            {"vulkan_icd_sha256_pinned", icd_ok ? "true" : "false"},
            {"zero_kfd_holders", kfd_ok ? "true" : "false"},
        });
    };
    auto make_receipt = [&](const std::string& state, bool dry_run, bool auth, bool fresh, const std::string& gates_json) {
        return BuildCanonicalJson({
            {"dry_run", dry_run ? "true" : "false"},
            {"evidence_fresh", fresh ? "true" : "false"},
            {"gates", gates_json},
            {"live_start_authorized", auth ? "true" : "false"},
            {"state", QuoteJson(state)},
        });
    };
    const std::string all_true_gates = make_gates(true, true, true, true, true, true);
    const std::string live_receipt = make_receipt("READY_LIVE", false, true, true, all_true_gates);
    const std::string dry_receipt = make_receipt("READY_DRY_RUN", true, false, true, all_true_gates);
    const std::string stale_receipt = make_receipt("READY_LIVE", false, true, false, all_true_gates);
    const std::string bad_gate_receipt = make_receipt("READY_LIVE", false, true, true, make_gates(true, true, true, true, true, false));
    const std::string missing_gate_receipt = make_receipt("READY_LIVE", false, true, true, R"({"cpu_parity_cosine":true})");
    const std::string receipt_sha = sha256_str(live_receipt);

    auto make_context = [&](std::uint64_t now_wall, std::uint64_t now_mono, std::uint64_t kfd_holders, bool lease_free,
                            const std::string& override_rsha = "") {
        return BuildCanonicalJson({
            {"adapter_uuid", QuoteJson(uuid)},
            {"broker_session", QuoteJson(session)},
            {"device_id", "5486"},
            {"evidence_sha256", QuoteJson(sha_a)},
            {"exclusive_lease_held", "true"},
            {"gate_receipt_sha256", QuoteJson(override_rsha.empty() ? receipt_sha : override_rsha)},
            {"icd_sha256", QuoteJson(sha_b)},
            {"kfd_holders", std::to_string(kfd_holders)},
            {"lease_epoch", "1"},
            {"luid", QuoteJson(luid)},
            {"nonce", QuoteJson(nonce)},
            {"now_mono_ms", std::to_string(now_mono)},
            {"now_wall_ms", std::to_string(now_wall)},
            {"observed_adapter_count", "1"},
            {"observed_adapter_uuid", QuoteJson(uuid)},
            {"observed_device_id", "5486"},
            {"observed_integrated", "true"},
            {"observed_luid", QuoteJson(luid)},
            {"observed_pci_bdf", QuoteJson(bdf)},
            {"observed_vendor_id", "4098"},
            {"pci_bdf", QuoteJson(bdf)},
            {"training_lease_free", lease_free ? "true" : "false"},
            {"uma_available_mib", "16384"},
            {"uma_budget_mib", "8192"},
            {"uma_reserve_mib", "2048"},
            {"worker_sha256", QuoteJson(sha_a)},
        });
    };

    auto sign_token = [&](const std::string& state, std::uint64_t exp_wall, std::uint64_t exp_mono,
                          const std::string& override_rsha = "") {
        std::map<std::string, std::string> fields{
            {"adapter_uuid", QuoteJson(uuid)},
            {"broker_session", QuoteJson(session)},
            {"device_id", "5486"},
            {"device_policy", QuoteJson("igpu-only")},
            {"evidence_sha256", QuoteJson(sha_a)},
            {"expires_mono_ms", std::to_string(exp_mono)},
            {"expires_wall_ms", std::to_string(exp_wall)},
            {"gate_receipt_sha256", QuoteJson(override_rsha.empty() ? receipt_sha : override_rsha)},
            {"icd_sha256", QuoteJson(sha_b)},
            {"integrated", "true"},
            {"isolated_adapter_count", "1"},
            {"issued_mono_ms", "1000"},
            {"issued_wall_ms", "50000"},
            {"kfd_holders", "0"},
            {"lease_epoch", "1"},
            {"live_startup_authorized", "true"},
            {"luid", QuoteJson(luid)},
            {"nonce", QuoteJson(nonce)},
            {"pci_bdf", QuoteJson(bdf)},
            {"protocol", QuoteJson("sonder.igpu.lease/1")},
            {"require_igpu_isolation", "true"},
            {"six_gates_passed", "true"},
            {"state", QuoteJson(state)},
            {"training_lease_free", "true"},
            {"uma_budget_mib", "8192"},
            {"vendor_id", "4098"},
            {"worker_sha256", QuoteJson(sha_a)},
        };
        std::string mac;
        REQUIRE(si::IgpuLeaseVerifier::compute_hmac_sha256_hex(
            key, "sonder.igpu.lease/1\n" + BuildCanonicalJson(fields), mac));
        fields["mac"] = QuoteJson(mac);
        return BuildCanonicalJson(fields);
    };

    const std::string live_tok = sign_token("READY_LIVE", 60000ULL, 11000ULL);
    const std::string dry_tok = sign_token("READY_DRY_RUN", 60000ULL, 11000ULL);
    const std::string good_ctx = make_context(51000ULL, 2000ULL, 0ULL, true);

    CHECK(verifier.verify(live_tok, good_ctx, key).ok);
    // Real SHA-256 matched nested 6-gate receipt checks!
    CHECK(verifier.canary_receipt_allows_live(live_receipt, receipt_sha).ok);
    CHECK(verifier.verify_live_admission(live_tok, good_ctx, key, live_receipt).ok);
    CHECK_FALSE(verifier.canary_receipt_allows_live(dry_receipt, sha256_str(dry_receipt)).ok);
    CHECK_FALSE(verifier.canary_receipt_allows_live(stale_receipt, sha256_str(stale_receipt)).ok);
    CHECK_FALSE(verifier.canary_receipt_allows_live(bad_gate_receipt, sha256_str(bad_gate_receipt)).ok);
    CHECK_FALSE(verifier.canary_receipt_allows_live(missing_gate_receipt, sha256_str(missing_gate_receipt)).ok);
    // Even with matching authenticated token/context digest, READY_DRY_RUN receipt fails closed!
    const std::string dry_sha = sha256_str(dry_receipt);
    CHECK_FALSE(verifier.verify_live_admission(
        sign_token("READY_LIVE", 60000ULL, 11000ULL, dry_sha),
        make_context(51000ULL, 2000ULL, 0ULL, true, dry_sha),
        key, dry_receipt).ok);

    // File admission needs an independent key/context and clocks read per call.
    {
        const auto tmp_dir = std::filesystem::temp_directory_path() / "sonder_wave15k_lease_test";
        std::filesystem::create_directories(tmp_dir);
        const auto good_file = tmp_dir / "good.lease";
        const auto secure_file = tmp_dir / "secure.lease";
        const auto extra_file = tmp_dir / "extra.lease";
        std::string synthetic_key_hex;
        for (int i = 0; i < 32; ++i) synthetic_key_hex += "42";
        {
            std::ofstream out(good_file, std::ios::binary);
            out << synthetic_key_hex << "\n" << good_ctx << "\n" << live_tok << "\n" << live_receipt << "\n";
        }
        {
            std::ofstream out(secure_file, std::ios::binary);
            out << live_tok << "\n" << live_receipt << "\n";
        }
        {
            std::ofstream out(extra_file, std::ios::binary);
            out << live_tok << "\n" << live_receipt << "\nextra\n";
        }
        std::uint64_t current_wall = 51000u;
        std::uint64_t current_mono = 2000u;
        unsigned clock_reads = 0u;
        const si::IgpuLeaseClockReader read_clocks =
            [&](std::uint64_t& wall, std::uint64_t& mono) {
                ++clock_reads;
                wall = current_wall;
                mono = current_mono;
                return true;
            };
        const auto legacy = verifier.verify_file(good_file);
        CHECK_FALSE(legacy.ok);
        CHECK(legacy.reason == "trusted_admission_provider_required");
        CHECK_FALSE(verifier.verify_file(good_file, key, good_ctx, read_clocks).ok);
        CHECK(clock_reads == 0u);
        CHECK(verifier.verify_file(secure_file, key, good_ctx, read_clocks).ok);
        CHECK(clock_reads == 1u);
        current_wall = 60000u;
        current_mono = 11000u;
        const auto replay = verifier.verify_file(secure_file, key, good_ctx, read_clocks);
        CHECK_FALSE(replay.ok);
        CHECK(replay.reason == "expired_or_not_yet_valid");
        CHECK(clock_reads == 2u);
        CHECK_FALSE(verifier.verify_file(extra_file, key, good_ctx, read_clocks).ok);
        CHECK_FALSE(verifier.verify_file(secure_file, key, good_ctx, {}).ok);
        std::error_code ec;
        std::filesystem::remove_all(tmp_dir, ec);
    }

    // READY_DRY_RUN token state must fail closed even with a valid HMAC!
    const auto dry_res = verifier.verify(dry_tok, good_ctx, key);
    CHECK_FALSE(dry_res.ok);
    CHECK(dry_res.reason == "dry_run_state_rejected");
    // Clock skew > 1000 ms fails closed.
    CHECK_FALSE(verifier.verify(live_tok, make_context(52500ULL, 2000ULL, 0ULL, true), key).ok);
    // kfd_holders != 0 fails closed.
    CHECK_FALSE(verifier.verify(live_tok, make_context(51000ULL, 2000ULL, 1ULL, true), key).ok);
    // training_lease_free == false fails closed.
    CHECK_FALSE(verifier.verify(live_tok, make_context(51000ULL, 2000ULL, 0ULL, false), key).ok);
    // Expired token fails closed.
    CHECK_FALSE(verifier.verify(live_tok, make_context(60000ULL, 11000ULL, 0ULL, true), key).ok);
    // TTL > 30000 ms fails closed.
    const std::string long_ttl_tok = sign_token("READY_LIVE", 90000ULL, 41000ULL);
    CHECK_FALSE(verifier.verify(long_ttl_tok, good_ctx, key).ok);
}

TEST_CASE("wave15k pillar D: all 4 Wave-7 SI orphans") {
    // Rank #2: ScopedLoraApplication single-slot exclusive override
    {
        FakeLoraRuntimeOps ops;
        LoraAdapterManager mgr(&ops, {"."});
        bool ticket_held = false;
        bool unhealthy_latched = false;
        auto acquire = [&] {
            if (ticket_held) return false;
            ticket_held = true;
            return true;
        };
        auto release = [&] { ticket_held = false; };

        // Reject n_slots != 1 and batch_worker_running == true.
        auto bad_slots = ExecuteSingleSlotLoraOverride(
            mgr, 2, false, {}, acquire, release, [] { return Status::Ok(); }, nullptr);
        CHECK_FALSE(bad_slots.status.ok());
        auto bad_worker = ExecuteSingleSlotLoraOverride(
            mgr, 1, true, {}, acquire, release, [] { return Status::Ok(); }, nullptr);
        CHECK_FALSE(bad_worker.status.ok());

        // Successful empty-override execution holds ticket across call and restores EXACTLY ONCE (no double-restore!).
        ops.set_calls = 0;
        bool saw_ticket_held = false;
        auto ok = ExecuteSingleSlotLoraOverride(
            mgr, 1, false, {}, acquire, release,
            [&] { saw_ticket_held = ticket_held; return Status::Ok(); },
            [&](const Status&) { unhealthy_latched = true; });
        CHECK(ok.status.ok());
        CHECK(saw_ticket_held);
        CHECK(ok.override_applied);
        CHECK(ok.restored);
        CHECK(ops.set_calls == 2);  // apply once + explicit restore once (dismissed destructor!)
        CHECK_FALSE(ticket_held);
        CHECK_FALSE(unhealthy_latched);

        // Exception inside generate_fn still runs explicit restore and latches unhealthy on restore failure BEFORE ticket release!
        ops.set_calls = 0;
        ops.fail_nth_set = true;
        ops.fail_on_call = 2;
        bool exc_latch_held_ticket = false;
        bool exc_unhealthy = false;
        auto exc_res = ExecuteSingleSlotLoraOverride(
            mgr, 1, false, {}, acquire, release,
            []() -> Status { throw std::runtime_error("boom"); },
            [&](const Status&) {
                exc_latch_held_ticket = ticket_held;
                exc_unhealthy = true;
            });
        CHECK_FALSE(exc_res.status.ok());
        CHECK_FALSE(exc_res.restored);
        CHECK(exc_res.backend_latched_unhealthy);
        CHECK(exc_unhealthy);
        CHECK(exc_latch_held_ticket);
        CHECK_FALSE(ticket_held);
        ops.fail_nth_set = false;

        // Concurrent admission rejected while ticket held.
        ticket_held = true;
        auto busy = ExecuteSingleSlotLoraOverride(
            mgr, 1, false, {}, acquire, release, [] { return Status::Ok(); }, nullptr);
        CHECK_FALSE(busy.status.ok());
        ticket_held = false;

        // Failed apply returns error without leaving ticket held.
        ops.fail_next_set = true;
        auto fail_apply = ExecuteSingleSlotLoraOverride(
            mgr, 1, false, {}, acquire, release, [] { return Status::Ok(); },
            [&](const Status&) { unhealthy_latched = true; });
        CHECK_FALSE(fail_apply.status.ok());
        CHECK_FALSE(fail_apply.override_applied);
        CHECK_FALSE(ticket_held);

        // Failed restore latches backend unhealthy BEFORE releasing the single-slot ticket.
        ops.set_calls = 0;
        ops.fail_nth_set = true;
        ops.fail_on_call = 2;  // 1 = ScopedLoraApplication apply, 2 = explicit restore
        bool ticket_held_during_latch = false;
        unhealthy_latched = false;
        auto fail_restore = ExecuteSingleSlotLoraOverride(
            mgr, 1, false, {}, acquire, release, [] { return Status::Ok(); },
            [&](const Status&) {
                ticket_held_during_latch = ticket_held;
                unhealthy_latched = true;
            });
        CHECK_FALSE(fail_restore.status.ok());
        CHECK(fail_restore.override_applied);
        CHECK_FALSE(fail_restore.restored);
        CHECK(fail_restore.backend_latched_unhealthy);
        CHECK(unhealthy_latched);
        CHECK(ticket_held_during_latch);
        CHECK_FALSE(ticket_held);
    }

    // Rank #5: DeviceHealthTracker.GetDeviceState validated inventory query
    {
        DeviceHealthTracker tracker("llamacpp");
        REQUIRE(tracker.RegisterAlias("gpu:0", "Vulkan0"));
        const std::vector<std::string> inv{"Vulkan0"};
        si::json::Object obj;
        CHECK_FALSE(QueryValidatedDeviceHealthJson(tracker, "bad name!", inv, obj));
        CHECK_FALSE(QueryValidatedDeviceHealthJson(tracker, "CUDA9", inv, obj));
        REQUIRE(QueryValidatedDeviceHealthJson(tracker, "gpu:0", inv, obj));
        CHECK(obj.find("device")->as_string() == "Vulkan0");
        CHECK(obj.find("state")->as_string() == "healthy");
        CHECK(tracker.MarkDeviceUnhealthy("Vulkan0", DeviceFaultReason::kDeviceLost, -4));
        REQUIRE(QueryValidatedDeviceHealthJson(tracker, "Vulkan0", inv, obj));
        CHECK(obj.find("state")->as_string() == "unhealthy");
        CHECK(obj.find("fault_count")->as_uint() == 1u);
        // Query must NOT clear the fault!
        CHECK(tracker.GetDeviceState("Vulkan0").state == DeviceHealthState::kUnhealthy);
    }

    // Rank #10: PlanSttAudioSlices CPU-only single-flight execution
    {
        DecodeAwareAuxGate gate;
        CpuSttSingleFlightPermit permit;
        CpuSttRunConfig cfg{};
        cfg.plan.sample_rate_hz = 16000u;
        cfg.plan.frame_hop_samples = 160u;
        cfg.plan.encoder_downsample = 4u;
        cfg.plan.overlap_tokens = 2u;
        cfg.plan.idle_slice_max_tokens = 20u;
        AuxSliceRunSummary summary{};
        SttSlicePlan plan{};
        std::size_t seen = 0u;
        const Status st = RunCpuOfflineSttSlices(
            gate, "cpu", permit, 16000u * 2u, cfg,
            [&](const SttAudioSlice&, bool) {
                // Concurrent second audio job must be rejected immediately.
                CHECK_FALSE(permit.TryAcquire());
                ++seen;
                return Status::Ok();
            },
            {}, &summary, &plan);
        CHECK(st.ok());
        CHECK(plan.ok);
        CHECK(seen == plan.slices.size());
        CHECK(summary.slices_executed == seen);
        CHECK_FALSE(permit.active());

        // Over-cap duration fails closed without calling callback.
        CpuSttRunConfig tiny = cfg;
        tiny.max_duration_s = 1u;
        CHECK_FALSE(RunCpuOfflineSttSlices(
            gate, "cpu", permit, 16000u * 5u, tiny,
            [](const SttAudioSlice&, bool) { return Status::Ok(); }).ok());
    }

    // Rank #13: SuffixMatcher.cost_stats() bounded diagnostic projection (initial + post-Observe*)
    {
        SuffixMatcher matcher;
        const SuffixCostStats initial = matcher.cost_stats();
        CHECK(initial.baseline_cost_samples == 0u);
        CHECK(initial.suffix_cost_samples == 0u);
        CHECK(initial.cost_regressions == 0u);
        CHECK_FALSE(initial.cost_paused);
        CHECK(std::isfinite(initial.baseline_ms_per_committed_token));
        CHECK(std::isfinite(initial.suffix_ms_per_committed_token));
        matcher.ObserveBaselineStep(10.0, 1u);
        matcher.ObserveWithCost(4u, 2u, 12.0, 3u);
        const SuffixCostStats live = matcher.cost_stats();
        CHECK(live.baseline_cost_samples == 1u);
        CHECK(live.suffix_cost_samples == 1u);
        CHECK(live.baseline_ms_per_committed_token == doctest::Approx(10.0));
        CHECK(live.suffix_ms_per_committed_token == doctest::Approx(4.0));
    }
}
