// Unit tests for the per-model hardware placement planner
// (sonder/inference/placement_planner.hpp).
#include <doctest/doctest.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "server/src/env_policy.hpp"
#include "sonder/inference/device.hpp"
#include "sonder/inference/json.hpp"
#include "sonder/inference/launch_profile.hpp"
#include "sonder/inference/placement_planner.hpp"

namespace si = sonder::inference;
namespace json = sonder::inference::json;

namespace {

constexpr std::uint64_t kMiB = 1ull << 20;
constexpr std::uint64_t kGiB = 1024ull * kMiB;

bool contains(const std::string& text, const std::string& needle) { return text.find(needle) != std::string::npos; }

bool any_contains(const std::vector<std::string>& list, const std::string& needle) {
    return std::any_of(list.begin(), list.end(), [&](const std::string& s) { return contains(s, needle); });
}

std::optional<std::string> find_env(const std::vector<std::pair<std::string, std::string>>& env,
                                    const std::string& key) {
    for (const auto& [k, v] : env) {
        if (k == key) return v;
    }
    return std::nullopt;
}

void verify_plan_contracts(const si::PlacementPlan& plan) {
    const si::Status valid = si::validate_launch_profile(plan.profile);
    CHECK_MESSAGE(valid.ok(), valid.message());
    const auto argv = si::llamaserver_arguments(plan.profile);
    CHECK_MESSAGE(argv.ok(), argv.status().message());

    // Every recommended_env entry must satisfy env_policy.hpp.
    for (const auto& [k, v] : plan.recommended_env) {
        (void)v;
        CHECK_MESSAGE(si::llamaserver::is_allowed_profile_env_override(k), "disallowed env var: " << k);
    }
    const si::Status env_st = si::llamaserver::check_child_environment_overrides(plan.recommended_env);
    CHECK_MESSAGE(env_st.ok(), env_st.message());

    // placement_plan_to_json().profile must round-trip through parse_launch_profiles().
    const json::Object doc = si::placement_plan_to_json(plan);
    const json::Value* prof_val = doc.find("profile");
    REQUIRE(prof_val != nullptr);
    json::Object wrapper;
    json::Array list;
    list.push_back(*prof_val);
    wrapper.set("profiles", std::move(list));
    const auto reparsed = si::parse_launch_profiles(json::Value(std::move(wrapper)));
    CHECK_MESSAGE(reparsed.ok(), reparsed.status().message());
}

si::HostMemory host_ram(std::uint64_t total_gib, std::uint64_t avail_gib) {
    si::HostMemory h;
    h.total_physical = si::MemoryReading::known(total_gib * kGiB);
    h.available_physical = si::MemoryReading::known(avail_gib * kGiB);
    h.source = "test";
    return h;
}

si::GpuDeviceInfo make_rtx_5070_ti(std::string id = "gpu:0", std::uint64_t free_mib = 15360) {
    si::GpuDeviceInfo g;
    g.id = std::move(id);
    g.name = "NVIDIA GeForce RTX 5070 Ti";
    g.vendor = si::GpuVendor::nvidia;
    g.vendor_id = 0x10DEu;
    g.device_id = 0x2C05u;
    g.dedicated_total = si::MemoryReading::known(16 * kGiB);
    g.dedicated_free = si::MemoryReading::known(free_mib * kMiB);
    g.shared_total = si::MemoryReading::known(16 * kGiB);
    g.is_integrated_uma = false;
    g.backend_hint = "cuda";
    g.source = "dxgi";
    return g;
}

si::GpuDeviceInfo make_amd_discrete(std::string id, std::string name, std::uint64_t total_gib,
                                    std::uint64_t free_mib, std::string backend_hint) {
    si::GpuDeviceInfo g;
    g.id = std::move(id);
    g.name = std::move(name);
    g.vendor = si::GpuVendor::amd;
    g.vendor_id = 0x1002u;
    g.dedicated_total = si::MemoryReading::known(total_gib * kGiB);
    g.dedicated_free = si::MemoryReading::known(free_mib * kMiB);
    g.shared_total = si::MemoryReading::known(16 * kGiB);
    g.is_integrated_uma = false;
    g.backend_hint = std::move(backend_hint);
    g.source = "amdgpu-sysfs";
    return g;
}

si::GpuDeviceInfo make_ryzen_780m_apu(std::string id = "gpu:0", std::string backend_hint = "vulkan") {
    si::GpuDeviceInfo g;
    g.id = std::move(id);
    g.name = "AMD Radeon 780M Graphics";
    g.vendor = si::GpuVendor::amd;
    g.vendor_id = 0x1002u;
    g.device_id = 0x15BFu;
    g.dedicated_total = si::MemoryReading::known(512 * kMiB);
    g.shared_total = si::MemoryReading::known(24 * kGiB);
    g.is_integrated_uma = true;
    g.backend_hint = std::move(backend_hint);
    g.source = "dxgi";
    return g;
}

// Ternary Bonsai-2-27B: PQ2_0 + prism_hadamard + hybrid qwen35 DeltaNet (~7.2 GiB weights).
si::GgufModelInfo bonsai_2_27b_model() {
    si::GgufModelInfo m;
    m.architecture = "qwen35";
    m.kind = si::ModelArchitecture::hybrid;
    m.block_count = 64;
    m.nextn_layers = 0;
    m.embedding_length = 5120;
    m.vocab_size = 152064;
    m.key_length = 128;
    m.value_length = 128;
    m.kv_heads.assign(64, 0);
    for (std::uint32_t i = 3; i < 64; i += 4) m.kv_heads[i] = 4;  // 16 full-attention blocks, 48 DeltaNet
    m.block_bytes.assign(64, 112 * kMiB);
    m.output_bytes = 256 * kMiB;
    m.embedding_bytes = 256 * kMiB;
    m.recurrent_state_values = 512ull * 128ull;  // 256 KiB per recurrent block per sequence/snapshot
    m.metadata = {{"general.architecture", "qwen35"}, {"qwen35.context_length", "131072"}};
    m.prism_hadamard = true;
    m.prism_hadamard_transform = "fwht";
    m.prism_hadamard_block_size = 4096;
    m.has_ternary_tensors = true;
    m.has_prism_private_tensors = true;
    return m;
}

// Ternary Bonsai-2-9B-MTP: PQ2_0 + nextn_layers=1 + hybrid qwen35 DeltaNet (~2.5 GiB weights).
si::GgufModelInfo bonsai_2_9b_mtp_model() {
    si::GgufModelInfo m;
    m.architecture = "qwen35";
    m.kind = si::ModelArchitecture::hybrid;
    m.block_count = 33;  // 32 base + 1 trailing MTP block
    m.nextn_layers = 1;
    m.embedding_length = 4096;
    m.vocab_size = 152064;
    m.key_length = 128;
    m.value_length = 128;
    m.kv_heads.assign(33, 0);
    for (std::uint32_t i = 3; i < 32; i += 4) m.kv_heads[i] = 4;  // 8 attention, 24 recurrent
    m.kv_heads[32] = 4;  // MTP trailing block
    m.block_bytes.assign(33, 76 * kMiB);
    m.output_bytes = 128 * kMiB;
    m.embedding_bytes = 128 * kMiB;
    m.recurrent_state_values = 1024ull * 128ull;  // 512 KiB per recurrent block per sequence/snapshot
    m.metadata = {{"general.architecture", "qwen35"}, {"qwen35.context_length", "131072"}};
    m.prism_hadamard = true;
    m.prism_hadamard_transform = "fwht";
    m.prism_hadamard_block_size = 4096;
    m.has_ternary_tensors = true;
    m.has_prism_private_tensors = true;
    return m;
}

si::GgufModelInfo dense_model(std::uint32_t blocks, std::uint64_t block_mib, std::uint32_t kv_heads,
                              std::uint32_t train_ctx = 65536) {
    si::GgufModelInfo m;
    m.architecture = "llama";
    m.kind = si::ModelArchitecture::attention_only;
    m.block_count = blocks;
    m.embedding_length = 4096;
    m.vocab_size = 32000;
    m.key_length = 128;
    m.value_length = 128;
    m.kv_heads.assign(blocks, kv_heads);
    m.block_bytes.assign(blocks, block_mib * kMiB);
    m.output_bytes = 256 * kMiB;
    m.embedding_bytes = 256 * kMiB;
    m.metadata = {{"general.architecture", "llama"}, {"llama.context_length", std::to_string(train_ctx)}};
    return m;
}

// 12-block MoE (~18.75 GiB total: 100 MiB attention + 1500 MiB routed experts per block).
si::GgufModelInfo large_moe_model() {
    si::GgufModelInfo m;
    m.architecture = "qwen3moe";
    m.kind = si::ModelArchitecture::attention_only;
    m.block_count = 12;
    m.embedding_length = 2048;
    m.vocab_size = 32000;
    m.key_length = 128;
    m.value_length = 128;
    m.kv_heads.assign(12, 4);
    m.metadata = {{"general.architecture", "qwen3moe"}, {"qwen3moe.context_length", "65536"}};
    m.routed_experts = si::RoutedExpertCounts{8, 2};
    m.block_bytes.assign(12, 0);
    const auto add = [&](const std::string& name, std::uint64_t mib, std::uint32_t blk, bool expert,
                         std::uint32_t type) {
        si::GgufTensorInfo t;
        t.name = name;
        t.bytes = mib * kMiB;
        t.block = blk;
        t.expert = expert;
        t.type = type;
        m.block_bytes[blk] += t.bytes;
        m.tensors.push_back(std::move(t));
    };
    for (std::uint32_t b = 0; b < 12; ++b) {
        const std::string p = "blk." + std::to_string(b) + ".";
        add(p + "attn_q.weight", 100, b, false, 12);
        add(p + "ffn_up_exps.weight", 750, b, true, 12);
        add(p + "ffn_down_exps.weight", 750, b, true, 12);
    }
    m.output_bytes = 200 * kMiB;
    m.embedding_bytes = 200 * kMiB;
    return m;
}

}  // namespace

TEST_CASE("placement planner: Ternary Bonsai-2-27B on RTX 5070 Ti fits on GPU with PrismML and ngram-mod") {
    const si::GgufModelInfo model = bonsai_2_27b_model();
    // Put Ryzen iGPU first to prove discrete RTX 5070 Ti is still preferred by default.
    const std::vector<si::GpuDeviceInfo> gpus{make_ryzen_780m_apu("gpu:0"), make_rtx_5070_ti("gpu:1")};
    si::PlacementPlanRequest req;
    req.profile_name = "bonsai-2-27b";
    req.model_path = "D:/models/Bonsai-2-27B-PQ2_0.gguf";
    req.target_ctx_size = 32768;

    const si::PlacementPlan plan = si::plan_model_placement(model, gpus, host_ram(32, 24), req);
    verify_plan_contracts(plan);

    CHECK(plan.fits_in_vram);
    CHECK(plan.fits_in_host_ram);
    CHECK_FALSE(plan.uma_mode);
    CHECK(plan.requires_prism_runtime);
    CHECK(plan.selected_vendor == si::GpuVendor::nvidia);
    CHECK(plan.recommended_backend_hint == "cuda");
    CHECK(plan.budget_mib == 15360u - 1536u);
    CHECK(plan.profile.n_gpu_layers == -1);
    CHECK(plan.profile.ctx_size == 32768u);
    CHECK(plan.profile.flash_attn == std::string("on"));
    CHECK(plan.profile.cache_type_k == std::string("q8_0"));
    CHECK(plan.profile.cache_type_v == std::string("q8_0"));
    CHECK(plan.profile.load_mode == std::string("none"));
    CHECK(plan.profile.kv_unified == true);
    CHECK(plan.profile.device == std::string("CUDA0"));
    REQUIRE(plan.profile.speculative.has_value());
    CHECK(plan.profile.speculative->types == std::vector<std::string>{"ngram-mod"});
    CHECK(plan.estimate.total_mib() <= plan.budget_mib);
    CHECK(plan.estimate.requires_prism_runtime);
    CHECK(any_contains(plan.warnings, "PQ2_0/PTQ1_0"));
    CHECK(any_contains(plan.warnings, "Q2_0"));
    CHECK(any_contains(plan.warnings, "sonder-infer reblock-pq2"));
    CHECK_FALSE(any_contains(plan.warnings, "stock llama-server"));
    CHECK_FALSE(plan.reasons.empty());

    // Re-blocked stock Q2_0 (has_prism_private_tensors=false, prism_hadamard=true) runs
    // natively on SI's pinned llama.cpp v1.0.0 engine with requires_prism_runtime=false.
    si::GgufModelInfo q2_bonsai = model;
    q2_bonsai.has_prism_private_tensors = false;
    si::PlacementPlanRequest q2_req = req;
    q2_req.model_path = "D:/models/Bonsai-2-27B-Q2_0_g64.gguf";
    const si::PlacementPlan q2_plan = si::plan_model_placement(q2_bonsai, gpus, host_ram(32, 24), q2_req);
    verify_plan_contracts(q2_plan);
    CHECK_FALSE(q2_plan.requires_prism_runtime);
    CHECK_FALSE(q2_plan.estimate.requires_prism_runtime);
    CHECK(q2_plan.estimate.prism_hadamard);
    CHECK_FALSE(any_contains(q2_plan.warnings, "PQ2_0/PTQ1_0"));
    CHECK(any_contains(q2_plan.reasons, "prism.hadamard"));
}

TEST_CASE("placement planner: Ternary Bonsai-2-9B-MTP on RTX 5070 Ti enables draft-mtp and rollback snapshots") {
    const si::GgufModelInfo model = bonsai_2_9b_mtp_model();
    const std::vector<si::GpuDeviceInfo> gpus{make_rtx_5070_ti("gpu:0")};
    si::PlacementPlanRequest req;
    req.profile_name = "bonsai-2-9b-mtp";
    req.model_path = "D:/models/Bonsai-2-9B-MTP-PQ2_0.gguf";
    req.target_ctx_size = 32768;

    const si::PlacementPlan plan = si::plan_model_placement(model, gpus, host_ram(32, 24), req);
    verify_plan_contracts(plan);

    CHECK(plan.fits_in_vram);
    CHECK(plan.fits_in_host_ram);
    CHECK(plan.requires_prism_runtime);
    CHECK(plan.profile.n_gpu_layers == -1);
    REQUIRE(plan.profile.speculative.has_value());
    CHECK(plan.profile.speculative->types == std::vector<std::string>{"draft-mtp"});
    CHECK(plan.profile.speculative->draft_n_max == 3u);
    CHECK(plan.estimate.recurrent_snapshots == 4u);
    CHECK(plan.estimate.gpu_layers == 33u);

    // Compare directly against allow_speculative=false to prove MTP snapshots and block are accounted for.
    si::PlacementPlanRequest no_spec_req = req;
    no_spec_req.allow_speculative = false;
    const si::PlacementPlan no_spec = si::plan_model_placement(model, gpus, host_ram(32, 24), no_spec_req);
    verify_plan_contracts(no_spec);
    CHECK_FALSE(no_spec.profile.speculative.has_value());
    CHECK(no_spec.estimate.recurrent_snapshots == 1u);
    CHECK(no_spec.estimate.gpu_layers == 32u);
    CHECK(plan.estimate.recurrent_bytes == 4u * no_spec.estimate.recurrent_bytes);
    CHECK(plan.estimate.weights_bytes > no_spec.estimate.weights_bytes);
}

TEST_CASE("placement planner: AMD RX 7900 XT and RX 9070 XT discrete defaults and GPU_MAX_ALLOC_PERCENT") {
    const si::GgufModelInfo model = dense_model(32, 220, 4);  // ~7 GiB weights
    si::PlacementPlanRequest req;
    req.profile_name = "amd-xt";
    req.model_path = "/models/model-q4.gguf";

    // RX 7900 XT (20 GiB, ROCm)
    {
        const std::vector<si::GpuDeviceInfo> gpus{
            make_amd_discrete("gpu:0", "AMD Radeon RX 7900 XT", 20, 19456, "rocm")};
        const si::PlacementPlan plan = si::plan_model_placement(model, gpus, host_ram(64, 48), req);
        verify_plan_contracts(plan);

        CHECK(plan.fits_in_vram);
        CHECK(plan.fits_in_host_ram);
        CHECK_FALSE(plan.uma_mode);
        CHECK(plan.selected_vendor == si::GpuVendor::amd);
        CHECK(plan.recommended_backend_hint == "rocm");
        CHECK(plan.profile.flash_attn == std::string("auto"));
        CHECK(plan.profile.device == std::string("ROCm0"));
        CHECK(plan.profile.cache_type_k == std::string("q8_0"));
        CHECK(plan.profile.cache_type_v == std::string("q8_0"));
        CHECK(find_env(plan.recommended_env, "GPU_MAX_ALLOC_PERCENT") == std::string("100"));
    }

    // RX 9070 XT (16 GiB, Vulkan)
    {
        const std::vector<si::GpuDeviceInfo> gpus{
            make_amd_discrete("gpu:0", "AMD Radeon RX 9070 XT", 16, 15360, "vulkan")};
        const si::PlacementPlan plan = si::plan_model_placement(model, gpus, host_ram(32, 24), req);
        verify_plan_contracts(plan);

        CHECK(plan.fits_in_vram);
        CHECK_FALSE(plan.uma_mode);
        CHECK(plan.selected_vendor == si::GpuVendor::amd);
        CHECK(plan.recommended_backend_hint == "vulkan");
        CHECK(plan.profile.flash_attn == std::string("auto"));
        CHECK(plan.profile.device == std::string("Vulkan0"));
        CHECK_FALSE(find_env(plan.recommended_env, "GPU_MAX_ALLOC_PERCENT").has_value());
    }

    // Reordered ROCm runtime ordinal (e.g. ROCR_VISIBLE_DEVICES=1,0) must emit the mapped ROCmN name.
    {
        si::GpuDeviceInfo card0 = make_amd_discrete("gpu:0", "AMD Radeon RX 7900 XT", 20, 19456, "rocm");
        card0.rocm_runtime_ordinal = 1;
        si::GpuDeviceInfo card1 = make_amd_discrete("gpu:1", "AMD Radeon RX 7900 XT", 20, 19456, "rocm");
        card1.rocm_runtime_ordinal = 0;
        si::PlacementPlanRequest pinned = req;
        pinned.device_hint = "gpu:0";
        const si::PlacementPlan plan = si::plan_model_placement(model, {card0, card1}, host_ram(64, 48), pinned);
        verify_plan_contracts(plan);
        CHECK(plan.profile.device == std::string("ROCm1"));
    }
}

TEST_CASE("placement planner: AMD Ryzen 780M APU uses UMA pool and respects available host RAM") {
    const si::GgufModelInfo model = dense_model(32, 280, 4);  // ~9 GiB weights (far above 512 MiB carveout)
    const std::vector<si::GpuDeviceInfo> gpus{make_ryzen_780m_apu("gpu:0", "vulkan")};
    si::PlacementPlanRequest req;
    req.profile_name = "ryzen-780m";
    req.model_path = "D:/models/llama-14b.gguf";
    req.target_ctx_size = 32768;

    const si::PlacementPlan plan = si::plan_model_placement(model, gpus, host_ram(32, 26), req);
    verify_plan_contracts(plan);

    CHECK(plan.uma_mode);
    CHECK(plan.fits_in_vram);
    CHECK(plan.fits_in_host_ram);
    CHECK(plan.selected_vendor == si::GpuVendor::amd);
    CHECK(plan.recommended_backend_hint == "vulkan");
    CHECK(plan.profile.flash_attn == std::string("auto"));
    CHECK(plan.profile.load_mode == std::string("auto"));
    CHECK(plan.profile.n_gpu_layers == -1);
    CHECK(plan.budget_mib > 20000u);  // Uses 512 MiB + 24 GiB UMA pool, NOT 512 MiB carveout
    CHECK(plan.estimate.total_mib() > 8000u);
    CHECK(plan.estimate.total_mib() <= plan.budget_mib);
    CHECK(any_contains(plan.warnings, "bandwidth"));

    // UMA budget must never exceed available physical host RAM.
    const si::PlacementPlan capped = si::plan_model_placement(model, gpus, host_ram(32, 12), req);
    verify_plan_contracts(capped);
    CHECK(capped.uma_mode);
    CHECK(capped.budget_mib <= 12u * 1024u);
    CHECK(any_contains(capped.reasons, "capped by available host RAM"));

    // Explicit device_hint can select the iGPU even when a discrete RTX is present.
    const std::vector<si::GpuDeviceInfo> mixed{make_rtx_5070_ti("gpu:0"), make_ryzen_780m_apu("gpu:1", "vulkan")};
    si::PlacementPlanRequest igpu_req = req;
    igpu_req.device_hint = "Vulkan1";
    const si::PlacementPlan targeted = si::plan_model_placement(model, mixed, host_ram(32, 26), igpu_req);
    verify_plan_contracts(targeted);
    CHECK(targeted.uma_mode);
    CHECK(targeted.selected_vendor == si::GpuVendor::amd);
    CHECK(targeted.profile.device == std::string("Vulkan1"));
}

TEST_CASE("placement planner: Dual RTX splits 22 GB model with split_mode layer and proportional tensor_split") {
    const si::GgufModelInfo model = dense_model(44, 512, 4);  // 22 GiB weights
    const std::vector<si::GpuDeviceInfo> gpus{make_rtx_5070_ti("gpu:0", 15872), make_rtx_5070_ti("gpu:1", 15872)};
    si::PlacementPlanRequest req;
    req.profile_name = "dual-rtx-22g";
    req.model_path = "D:/models/model-22g.gguf";
    req.target_ctx_size = 32768;

    const si::PlacementPlan plan = si::plan_model_placement(model, gpus, host_ram(64, 48), req);
    verify_plan_contracts(plan);

    CHECK(plan.fits_in_vram);
    CHECK(plan.fits_in_host_ram);
    CHECK(plan.selected_vendor == si::GpuVendor::nvidia);
    CHECK(plan.profile.n_gpu_layers == -1);
    CHECK(plan.profile.device == std::string("CUDA0,CUDA1"));
    CHECK(plan.profile.split_mode == std::string("layer"));
    REQUIRE(plan.profile.tensor_split.size() == 2u);
    CHECK(plan.profile.tensor_split[0] == doctest::Approx(0.5));
    CHECK(plan.profile.tensor_split[1] == doctest::Approx(0.5));
    CHECK(plan.estimate.max_gpu_bytes > 0u);
    REQUIRE(plan.profile.vram_budget_mib.has_value());
    CHECK(plan.estimate.max_gpu_mib() <= *plan.profile.vram_budget_mib);
    CHECK(plan.budget_mib == 2u * (15872u - 1536u));

    // Heterogeneous Dual RTX (24 GiB + 12 GiB) produces proportional tensor_split.
    si::GpuDeviceInfo rtx_24 = make_rtx_5070_ti("gpu:0", 24576);
    rtx_24.name = "NVIDIA GeForce RTX 4090";
    rtx_24.dedicated_total = si::MemoryReading::known(24 * kGiB);
    si::GpuDeviceInfo rtx_12 = make_rtx_5070_ti("gpu:1", 12288);
    rtx_12.name = "NVIDIA GeForce RTX 3060";
    rtx_12.dedicated_total = si::MemoryReading::known(12 * kGiB);
    si::PlacementPlanRequest multi_req = req;
    multi_req.device_hint = "multi";
    const si::PlacementPlan hetero =
        si::plan_model_placement(model, std::vector<si::GpuDeviceInfo>{rtx_24, rtx_12}, host_ram(64, 48), multi_req);
    verify_plan_contracts(hetero);
    CHECK(hetero.fits_in_vram);
    CHECK(hetero.profile.split_mode == std::string("layer"));
    REQUIRE(hetero.profile.tensor_split.size() == 2u);
    const double u0 = static_cast<double>(24576u - 1536u);
    const double u1 = static_cast<double>(12288u - 1536u);
    CHECK(hetero.profile.tensor_split[0] == doctest::Approx(u0 / (u0 + u1)));
    CHECK(hetero.profile.tensor_split[1] == doctest::Approx(u1 / (u0 + u1)));

    // A small model on Dual RTX without device_hint="multi" stays single-GPU.
    const si::GgufModelInfo small_m = dense_model(16, 256, 4);  // 4 GiB
    const si::PlacementPlan single = si::plan_model_placement(small_m, gpus, host_ram(64, 48), req);
    verify_plan_contracts(single);
    CHECK(single.fits_in_vram);
    CHECK(single.profile.device == std::string("CUDA0"));
    CHECK_FALSE(single.profile.split_mode.has_value());
    CHECK(single.profile.tensor_split.empty());
}

TEST_CASE("placement planner: MoE overflowing 16 GB VRAM picks --n-cpu-moe to fit VRAM and host RAM") {
    const si::GgufModelInfo model = large_moe_model();
    const std::vector<si::GpuDeviceInfo> gpus{make_rtx_5070_ti("gpu:0", 15872)};
    si::PlacementPlanRequest req;
    req.profile_name = "qwen3-moe";
    req.model_path = "D:/models/qwen3-moe.gguf";
    req.target_ctx_size = 32768;

    const si::PlacementPlan plan = si::plan_model_placement(model, gpus, host_ram(32, 28), req);
    verify_plan_contracts(plan);

    CHECK(plan.fits_in_vram);
    CHECK(plan.fits_in_host_ram);
    CHECK(plan.profile.n_gpu_layers == -1);
    CHECK(plan.profile.ctx_size == 32768u);
    CHECK(plan.profile.load_mode == std::string("auto"));
    CHECK(plan.estimate.total_mib() <= plan.budget_mib);
    CHECK(plan.estimate.host_expert_bytes > 0u);

    const auto parsed = si::parse_moe_placement(plan.profile.extra_args);
    REQUIRE_MESSAGE(parsed.ok(), parsed.status().message());
    REQUIRE(parsed->rules.size() == 1u);
    CHECK(parsed->rules[0].kind == si::TensorPlacementRule::Kind::first_n_experts);
    CHECK(parsed->rules[0].count >= 1u);
    CHECK(parsed->rules[0].count < model.block_count);
    CHECK(any_contains(plan.reasons, "--n-cpu-moe"));
}

TEST_CASE("placement planner: solver steps KV q8_0/q8_0 -> q8_0/q4_0 -> q4_0/q4_0, aligns ctx_size, and falls back to partial layers") {
    const std::vector<si::GpuDeviceInfo> rtx{make_rtx_5070_ti("gpu:0", 15360)};  // usable = 13824 MiB

    // 1a. Fits at target_ctx via intermediate asymmetric KV step (q8_0 K / q4_0 V) before dropping K to q4_0.
    {
        const si::GgufModelInfo m = dense_model(32, 350, 8);
        si::PlacementPlanRequest req;
        req.profile_name = "kv-q8-q4-fit";
        req.model_path = "m.gguf";
        req.target_ctx_size = 32768;
        const si::PlacementPlan plan = si::plan_model_placement(m, rtx, host_ram(32, 24), req);
        verify_plan_contracts(plan);

        CHECK(plan.fits_in_vram);
        CHECK(plan.profile.n_gpu_layers == -1);
        CHECK(plan.profile.ctx_size == 32768u);
        CHECK(plan.profile.cache_type_k == std::string("q8_0"));
        CHECK(plan.profile.cache_type_v == std::string("q4_0"));
        CHECK(plan.estimate.total_mib() <= plan.budget_mib);
        CHECK(any_contains(plan.reasons, "asymmetric q8_0/q4_0"));
        CHECK(any_contains(plan.warnings, "q4_0"));
    }

    // 1b. Tighter model overflows asymmetric q8_0/q4_0 and steps both K and V to q4_0/q4_0.
    {
        const si::GgufModelInfo m = dense_model(32, 365, 8);
        si::PlacementPlanRequest req;
        req.profile_name = "kv-q4-fit";
        req.model_path = "m.gguf";
        req.target_ctx_size = 32768;
        const si::PlacementPlan plan = si::plan_model_placement(m, rtx, host_ram(32, 24), req);
        verify_plan_contracts(plan);

        CHECK(plan.fits_in_vram);
        CHECK(plan.profile.n_gpu_layers == -1);
        CHECK(plan.profile.ctx_size == 32768u);
        CHECK(plan.profile.cache_type_k == std::string("q4_0"));
        CHECK(plan.profile.cache_type_v == std::string("q4_0"));
        CHECK(plan.estimate.total_mib() <= plan.budget_mib);
        CHECK(any_contains(plan.warnings, "q4_0"));
    }

    // 2. Steps ctx_size down on 4096 boundary when q4_0 at target_ctx still overflows.
    {
        const si::GgufModelInfo m = dense_model(32, 380, 8);
        si::PlacementPlanRequest req;
        req.profile_name = "ctx-stepdown";
        req.model_path = "m.gguf";
        req.target_ctx_size = 32768;
        req.min_ctx_size = 8192;
        const si::PlacementPlan plan = si::plan_model_placement(m, rtx, host_ram(32, 24), req);
        verify_plan_contracts(plan);

        CHECK(plan.fits_in_vram);
        CHECK(plan.profile.n_gpu_layers == -1);
        REQUIRE(plan.profile.ctx_size.has_value());
        CHECK(*plan.profile.ctx_size < 32768u);
        CHECK(*plan.profile.ctx_size >= 8192u);
        CHECK((*plan.profile.ctx_size % 4096u) == 0u);
        CHECK(plan.estimate.total_mib() <= plan.budget_mib);
    }

    // 3. Training context clamp: target_ctx_size > training context clamps cleanly.
    {
        const si::GgufModelInfo m = dense_model(16, 200, 4, 16384);
        si::PlacementPlanRequest req;
        req.profile_name = "train-clamp";
        req.model_path = "m.gguf";
        req.target_ctx_size = 65536;
        const si::PlacementPlan plan = si::plan_model_placement(m, rtx, host_ram(32, 24), req);
        verify_plan_contracts(plan);
        CHECK(plan.profile.ctx_size == 16384u);
        CHECK(any_contains(plan.reasons, "training context"));
    }

    // 4. Last resort: oversized dense model reduces n_gpu_layers to max fitting count.
    {
        si::GpuDeviceInfo gpu_8g = make_rtx_5070_ti("gpu:0", 8192);
        gpu_8g.dedicated_total = si::MemoryReading::known(8 * kGiB);
        const si::GgufModelInfo m = dense_model(20, 500, 4);  // 10 GiB weights on 6.5 GiB budget
        si::PlacementPlanRequest req;
        req.profile_name = "partial-ngl";
        req.model_path = "m.gguf";
        req.target_ctx_size = 32768;
        req.min_ctx_size = 8192;
        const si::PlacementPlan plan =
            si::plan_model_placement(m, std::vector<si::GpuDeviceInfo>{gpu_8g}, host_ram(32, 24), req);
        verify_plan_contracts(plan);

        CHECK(plan.fits_in_vram);
        REQUIRE(plan.profile.n_gpu_layers.has_value());
        CHECK(*plan.profile.n_gpu_layers > 0);
        CHECK(*plan.profile.n_gpu_layers < 20);
        CHECK(plan.profile.ctx_size == 8192u);
        CHECK(plan.profile.load_mode == std::string("auto"));
        CHECK(plan.estimate.total_mib() <= plan.budget_mib);
        CHECK(any_contains(plan.warnings, "partial GPU offload"));

        // One more GPU layer must strictly exceed the budget (proves optimality).
        si::LaunchProfile plus_one = plan.profile;
        plus_one.n_gpu_layers = *plan.profile.n_gpu_layers + 1;
        CHECK(si::estimate_vram(m, plus_one).total_mib() > plan.budget_mib);
    }
}

TEST_CASE("placement planner: full offload is block_count + 1 and a request of k is k - 1 blocks plus the output") {
    // Full offload: the planner writes -1, never block_count (which would leave block 0 on the CPU).
    {
        si::GgufModelInfo m = dense_model(16, 256, 4);
        m.output_bytes = 100 * kMiB;  // differs from a block so the weight checks tell the two rules apart
        si::PlacementPlanRequest req;
        req.profile_name = "full";
        req.model_path = "m.gguf";
        req.target_ctx_size = 8192;
        const si::PlacementPlan plan =
            si::plan_model_placement(m, std::vector<si::GpuDeviceInfo>{make_rtx_5070_ti()}, host_ram(32, 24), req);
        CHECK(plan.fits_in_vram);
        CHECK(plan.profile.n_gpu_layers == -1);

        si::LaunchProfile p = plan.profile;
        p.n_gpu_layers = static_cast<std::int32_t>(m.block_count) + 1;
        const si::VramEstimate full = si::estimate_vram(m, p);
        CHECK(full.gpu_layers == m.block_count);
        CHECK(full.weights_bytes == plan.estimate.weights_bytes);
        p.n_gpu_layers = static_cast<std::int32_t>(m.block_count);
        const si::VramEstimate last = si::estimate_vram(m, p);
        CHECK(last.gpu_layers == m.block_count - 1);  // block 0 stays on the CPU
        CHECK(full.weights_bytes == (16 * 256 + 100) * kMiB);
        CHECK(last.weights_bytes == (15 * 256 + 100) * kMiB);  // the output stays on the GPU
    }
    // Smallest partial result: sweep the free VRAM down; the last non-zero request before the CPU-only
    // fallback is 1, the output layer alone, with no block on the GPU.
    {
        const si::GgufModelInfo m = dense_model(20, 500, 4);
        std::int32_t smallest = 0;
        si::PlacementPlan smallest_plan;
        si::PlacementPlan two_plan;
        for (std::uint64_t free_mib = 8192; free_mib >= 512; free_mib -= 32) {
            si::GpuDeviceInfo gpu = make_rtx_5070_ti("gpu:0", free_mib);
            gpu.dedicated_total = si::MemoryReading::known(free_mib * kMiB);
            si::PlacementPlanRequest req;
            req.profile_name = "smallest-partial";
            req.model_path = "m.gguf";
            req.target_ctx_size = 8192;
            req.min_ctx_size = 8192;
            si::PlacementPlan plan =
                si::plan_model_placement(m, std::vector<si::GpuDeviceInfo>{gpu}, host_ram(32, 24), req);
            const std::int32_t k = plan.profile.n_gpu_layers.value_or(-1);
            if (k == 2) two_plan = plan;
            if (k > 0) {
                smallest = k;
                smallest_plan = std::move(plan);
            }
        }
        REQUIRE(smallest > 0);
        // The checks on gpu_layers, weights and the warning below are the ones that tell the old rule from the
        // new one; `smallest == 1` alone also holds under the old rule.
        CHECK(smallest == 1);
        CHECK(smallest_plan.estimate.gpu_layers == 0u);
        CHECK(smallest_plan.estimate.weights_bytes == m.output_bytes);
        CHECK(any_contains(smallest_plan.warnings, "0/20 blocks and the output layer"));
        // The GPU is in use at k = 1 (output layer), so the repack handling matches k = 2.
        REQUIRE(two_plan.profile.n_gpu_layers == std::optional<std::int32_t>(2));
        CHECK(smallest_plan.estimate.gpu_in_use);
        {
            // k = 1 serialises gpu_layers 0 with gpu_in_use true.
            const json::Object doc = si::placement_plan_to_json(smallest_plan);
            const auto* est_json = doc.find("estimate");
            REQUIRE(est_json != nullptr);
            REQUIRE(est_json->find("gpu_layers") != nullptr);
            CHECK(est_json->find("gpu_layers")->as_uint() == 0u);
            REQUIRE(est_json->find("gpu_in_use") != nullptr);
            CHECK(est_json->find("gpu_in_use")->as_bool());
        }
        CHECK(smallest_plan.repack_policy == two_plan.repack_policy);
        CHECK(any_contains(smallest_plan.reasons, "omitted global --repack") ==
              any_contains(two_plan.reasons, "omitted global --repack"));
        CHECK(any_contains(smallest_plan.reasons, "omitted global --repack"));
    }
}

TEST_CASE("placement planner: CPU-only fallback and placement_plan_to_json serialization") {
    const si::GgufModelInfo model = dense_model(16, 256, 4);  // ~4 GiB weights
    si::PlacementPlanRequest req;
    req.profile_name = "cpu-fallback";
    req.model_path = "/models/small.gguf";
    req.target_ctx_size = 16384;

    const si::PlacementPlan plan = si::plan_model_placement(model, {}, host_ram(32, 16), req);
    verify_plan_contracts(plan);

    CHECK_FALSE(plan.fits_in_vram);
    CHECK(plan.fits_in_host_ram);
    CHECK_FALSE(plan.uma_mode);
    CHECK(plan.selected_vendor == si::GpuVendor::unknown);
    CHECK(plan.recommended_backend_hint == "cpu");
    CHECK(plan.profile.n_gpu_layers == 0);
    CHECK_FALSE(plan.profile.device.has_value());
    CHECK_FALSE(plan.profile.vram_budget_mib.has_value());
    CHECK(plan.budget_mib == 16u * 1024u);
    CHECK(plan.estimate.total_bytes == 0u);
    CHECK(plan.estimate.host_resident_bytes > 0u);

    // Tight host RAM flags fits_in_host_ram = false cleanly.
    const si::PlacementPlan oom_host = si::plan_model_placement(model, {}, host_ram(4, 2), req);
    verify_plan_contracts(oom_host);
    CHECK_FALSE(oom_host.fits_in_vram);
    CHECK_FALSE(oom_host.fits_in_host_ram);
    CHECK(any_contains(oom_host.warnings, "host RAM"));

    // Default PlacementPlanRequest{} (empty model_path) still produces a valid LaunchProfile.
    const si::PlacementPlan default_req_plan = si::plan_model_placement(model, {}, host_ram(32, 16));
    verify_plan_contracts(default_req_plan);
    CHECK(default_req_plan.profile.name == "planned");

    // Full JSON schema and round-trip parse verification.
    const json::Object obj = si::placement_plan_to_json(plan);
    const std::string dumped = json::Value(obj).dump();
    const auto reparsed = json::parse(dumped);
    REQUIRE_MESSAGE(reparsed.ok(), reparsed.status().message());
    const json::Object& root = reparsed->as_object();
    REQUIRE(root.find("budget_mib") != nullptr);
    CHECK(root.find("budget_mib")->as_uint() == plan.budget_mib);
    REQUIRE(root.find("fits_in_vram") != nullptr);
    CHECK_FALSE(root.find("fits_in_vram")->as_bool());
    REQUIRE(root.find("fits_in_host_ram") != nullptr);
    CHECK(root.find("fits_in_host_ram")->as_bool());
    REQUIRE(root.find("uma_mode") != nullptr);
    CHECK_FALSE(root.find("uma_mode")->as_bool());
    REQUIRE(root.find("requires_prism_runtime") != nullptr);
    CHECK_FALSE(root.find("requires_prism_runtime")->as_bool());
    REQUIRE(root.find("selected_vendor") != nullptr);
    CHECK(root.find("selected_vendor")->as_string() == "unknown");
    REQUIRE(root.find("recommended_backend_hint") != nullptr);
    CHECK(root.find("recommended_backend_hint")->as_string() == "cpu");
    REQUIRE(root.find("profile") != nullptr);
    CHECK(root.find("profile")->is_object());
    REQUIRE(root.find("estimate") != nullptr);
    CHECK(root.find("estimate")->is_object());
    REQUIRE(root.find("estimate")->find("host_resident_mib") != nullptr);
    CHECK(root.find("estimate")->find("host_resident_mib")->as_uint() == plan.estimate.host_resident_mib());
    REQUIRE(root.find("estimate")->find("gpu_in_use") != nullptr);
    CHECK_FALSE(root.find("estimate")->find("gpu_in_use")->as_bool());  // CPU-only plan
    REQUIRE(root.find("recommended_env") != nullptr);
    CHECK(root.find("recommended_env")->is_object());
    REQUIRE(root.find("reasons") != nullptr);
    CHECK_FALSE(root.find("reasons")->as_array().empty());
    REQUIRE(root.find("warnings") != nullptr);
    CHECK(root.find("warnings")->is_array());
}

TEST_CASE("placement planner: CPU-only ctx_size steps down to the largest context that fits available host RAM") {
    const si::GgufModelInfo model = dense_model(16, 256, 4);  // ~4 GiB weights
    si::PlacementPlanRequest req;
    req.profile_name = "cpu-ctx-stepdown";
    req.model_path = "/models/small.gguf";
    req.device_hint = "cpu";
    req.target_ctx_size = 32768;
    req.min_ctx_size = 8192;
    req.allow_quantized_kv = false;  // leaves no_repack and ctx_size as the only levers

    // Ample host RAM: no step-down.
    const si::PlacementPlan ample = si::plan_model_placement(model, {make_rtx_5070_ti()}, host_ram(64, 48), req);
    verify_plan_contracts(ample);
    CHECK(ample.recommended_backend_hint == "cpu");
    CHECK(ample.profile.ctx_size == 32768u);
    CHECK(ample.fits_in_host_ram);
    CHECK_FALSE(any_contains(ample.reasons, "stepped CPU ctx_size"));

    // Available RAM halfway between the footprint at min_ctx_size and at
    // target_ctx_size: the context must step down, but not to the floor. The
    // planner turns on no_repack first when that shrinks the footprint, so
    // measure with it on (identical bytes when the model has nothing to repack).
    si::LaunchProfile at_min = ample.profile;
    at_min.no_repack = true;
    at_min.ctx_size = 8192u;
    si::LaunchProfile at_target = at_min;
    at_target.ctx_size = 32768u;
    const std::uint64_t min_bytes = si::estimate_vram(model, at_min).host_resident_bytes;
    const std::uint64_t target_bytes = si::estimate_vram(model, at_target).host_resident_bytes;
    REQUIRE(min_bytes < target_bytes);
    const std::uint64_t avail = min_bytes + (target_bytes - min_bytes) / 2;

    si::HostMemory tight;
    tight.total_physical = si::MemoryReading::known(64 * kGiB);
    tight.available_physical = si::MemoryReading::known(avail);
    tight.source = "test";
    const si::PlacementPlan plan = si::plan_model_placement(model, {make_rtx_5070_ti()}, tight, req);
    verify_plan_contracts(plan);
    CHECK(plan.recommended_backend_hint == "cpu");
    CHECK(plan.budget_mib == avail / kMiB);
    CHECK(plan.fits_in_host_ram);
    CHECK(plan.profile.cache_type_k == std::string("f16"));
    CHECK(plan.profile.cache_type_v == std::string("f16"));
    REQUIRE(plan.profile.ctx_size.has_value());
    const std::uint32_t ctx = *plan.profile.ctx_size;
    CHECK(ctx > 8192u);
    CHECK(ctx < 32768u);
    CHECK((ctx % 4096u) == 0u);
    CHECK(plan.estimate.host_resident_bytes <= avail);
    CHECK(any_contains(plan.reasons, "stepped CPU ctx_size from 32768 to " + std::to_string(ctx)));

    // Largest fitting context: one more 4096 step would exceed available RAM.
    si::LaunchProfile one_more = plan.profile;
    one_more.ctx_size = ctx + 4096u;
    CHECK(si::estimate_vram(model, one_more).host_resident_bytes > avail);

    // Too little RAM even at min_ctx_size: floor at min_ctx_size and report the overflow.
    si::HostMemory starved = tight;
    starved.available_physical = si::MemoryReading::known(min_bytes / 2);
    const si::PlacementPlan floor_plan = si::plan_model_placement(model, {}, starved, req);
    verify_plan_contracts(floor_plan);
    CHECK(floor_plan.profile.ctx_size == 8192u);
    CHECK_FALSE(floor_plan.fits_in_host_ram);
    CHECK(any_contains(floor_plan.reasons, "stepped CPU ctx_size down to min_ctx_size (8192)"));
    CHECK(any_contains(floor_plan.warnings, "exceeds available physical RAM"));
}

TEST_CASE("placement planner disables mmproj offload on CPU fallback and uses Vulkan for mixed-vendor hints") {
    const si::GgufModelInfo model = bonsai_2_9b_mtp_model();

    // CPU-only plan with mmproj must disable mmproj_offload so GPU VRAM stays 0.
    si::PlacementPlanRequest cpu_req;
    cpu_req.model_path = "/models/vl.gguf";
    cpu_req.mmproj_path = "/models/mmproj.gguf";
    cpu_req.mmproj_bytes = 512 * kMiB;
    cpu_req.device_hint = "cpu";
    const si::PlacementPlan cpu_plan = si::plan_model_placement(model, {make_rtx_5070_ti()}, host_ram(32, 24), cpu_req);
    verify_plan_contracts(cpu_plan);
    CHECK(cpu_plan.profile.n_gpu_layers == std::optional<std::int32_t>(0));
    CHECK(cpu_plan.profile.mmproj_offload == std::optional<bool>(false));
    CHECK(cpu_plan.estimate.total_bytes == 0u);

    // Mixed-vendor explicit multi-GPU hint switches to Vulkan so device names stay distinct.
    si::PlacementPlanRequest mixed_req;
    mixed_req.model_path = "/models/model.gguf";
    mixed_req.device_hint = "gpu:1,gpu:0";
    const std::vector<si::GpuDeviceInfo> mixed_gpus{
        make_ryzen_780m_apu("gpu:0", "vulkan"),
        make_rtx_5070_ti("gpu:1", 15360),
    };
    const si::PlacementPlan mixed_plan = si::plan_model_placement(model, mixed_gpus, host_ram(32, 24), mixed_req);
    verify_plan_contracts(mixed_plan);
    CHECK(mixed_plan.recommended_backend_hint == "vulkan");
    CHECK(mixed_plan.profile.device == std::optional<std::string>("Vulkan1,Vulkan0"));
    CHECK(any_contains(mixed_plan.warnings, "multiple vendors"));

    // Control characters in unmatched device_hint are sanitized in warnings.
    si::PlacementPlanRequest ctrl_req;
    ctrl_req.model_path = "/models/model.gguf";
    ctrl_req.device_hint = "bad\nhint\r\t";
    const si::PlacementPlan ctrl_plan = si::plan_model_placement(model, {make_rtx_5070_ti()}, host_ram(32, 24), ctrl_req);
    verify_plan_contracts(ctrl_plan);
    REQUIRE(any_contains(ctrl_plan.warnings, "device_hint"));
    for (const auto& w : ctrl_plan.warnings) {
        CHECK(w.find('\n') == std::string::npos);
        CHECK(w.find('\r') == std::string::npos);
    }
}

TEST_CASE("placement planner: cross-platform Linux/WSL Blackwell, hybrid AMD iGPU+RX XT ROCm0, and no-KFD APU") {
    // 1. Linux / WSL2 NVIDIA RTX 5070 Ti (Blackwell sm_120, NVML source) + Bonsai-2-9B-MTP.
    {
        si::GpuDeviceInfo linux_blackwell = make_rtx_5070_ti("gpu:0", 14848);
        linux_blackwell.source = "nvml";
        linux_blackwell.shared_total = si::MemoryReading::unknown();

        si::PlacementPlanRequest req;
        req.profile_name = "linux-blackwell-bonsai";
        req.model_path = "/models/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf";
        req.target_ctx_size = 32768;

        const si::PlacementPlan plan =
            si::plan_model_placement(bonsai_2_9b_mtp_model(), {linux_blackwell}, host_ram(32, 22), req);
        verify_plan_contracts(plan);
        CHECK(plan.fits_in_vram);
        CHECK(plan.requires_prism_runtime);
        CHECK(plan.selected_vendor == si::GpuVendor::nvidia);
        CHECK(plan.recommended_backend_hint == "cuda");
        CHECK(plan.profile.device == std::optional<std::string>("CUDA0"));
        CHECK(plan.profile.flash_attn == std::optional<std::string>("on"));
        CHECK(plan.profile.load_mode == std::optional<std::string>("none"));
        REQUIRE(plan.profile.speculative.has_value());
        CHECK(plan.profile.speculative->types == std::vector<std::string>{"draft-mtp"});
    }

    // 2. Hybrid AMD workstation: gpu:0 = Ryzen 9 9900X3D iGPU (UMA, backend_hint="vulkan") +
    //    gpu:1 = Radeon RX 9070 XT discrete (backend_hint="rocm").
    //    Default AND explicit "ROCm0" must select gpu:1 and emit --device ROCm0 (never ROCm1!).
    {
        si::GpuDeviceInfo ryzen_igpu = make_ryzen_780m_apu("gpu:0", "vulkan");
        ryzen_igpu.name = "AMD Radeon(TM) Graphics";
        ryzen_igpu.device_id = 0x13C0u;
        const si::GpuDeviceInfo rx9070xt = make_amd_discrete("gpu:1", "AMD Radeon RX 9070 XT", 16, 15360, "rocm");
        const std::vector<si::GpuDeviceInfo> hybrid_amd{ryzen_igpu, rx9070xt};

        si::PlacementPlanRequest req;
        req.profile_name = "hybrid-amd-bonsai";
        req.model_path = "D:/models/Ternary-Bonsai-2-27B-PQ2_0.gguf";
        req.target_ctx_size = 32768;

        const si::PlacementPlan auto_plan =
            si::plan_model_placement(bonsai_2_27b_model(), hybrid_amd, host_ram(32, 24), req);
        verify_plan_contracts(auto_plan);
        CHECK(auto_plan.fits_in_vram);
        CHECK_FALSE(auto_plan.uma_mode);
        CHECK(auto_plan.selected_vendor == si::GpuVendor::amd);
        CHECK(auto_plan.recommended_backend_hint == "rocm");
        CHECK(auto_plan.profile.device == std::optional<std::string>("ROCm0"));
        CHECK(find_env(auto_plan.recommended_env, "GPU_MAX_ALLOC_PERCENT") == std::optional<std::string>("100"));

        si::PlacementPlanRequest rocm0_req = req;
        rocm0_req.device_hint = "ROCm0";
        const si::PlacementPlan rocm0_plan =
            si::plan_model_placement(bonsai_2_27b_model(), hybrid_amd, host_ram(32, 24), rocm0_req);
        verify_plan_contracts(rocm0_plan);
        CHECK_FALSE(rocm0_plan.uma_mode);
        CHECK(rocm0_plan.profile.device == std::optional<std::string>("ROCm0"));
        CHECK(rocm0_plan.budget_mib == 15360u - 1536u);

        si::PlacementPlanRequest uma_req = req;
        uma_req.device_hint = "apu";
        const si::PlacementPlan uma_plan =
            si::plan_model_placement(bonsai_2_27b_model(), hybrid_amd, host_ram(32, 24), uma_req);
        verify_plan_contracts(uma_plan);
        CHECK(uma_plan.uma_mode);
        CHECK(uma_plan.recommended_backend_hint == "vulkan");
        CHECK(uma_plan.profile.device == std::optional<std::string>("Vulkan0"));
    }

    // 3. Linux AMD Ryzen 780M APU without /dev/kfd (amdgpu-sysfs with backend_hint="vulkan")
    //    uses Vulkan0 UMA rather than emitting broken ROCm0.
    {
        si::GpuDeviceInfo linux_apu_no_kfd = make_ryzen_780m_apu("gpu:0", "vulkan");
        linux_apu_no_kfd.source = "amdgpu-sysfs";

        si::PlacementPlanRequest req;
        req.profile_name = "linux-apu-vulkan";
        req.model_path = "/models/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf";
        const si::PlacementPlan plan =
            si::plan_model_placement(bonsai_2_9b_mtp_model(), {linux_apu_no_kfd}, host_ram(32, 24), req);
        verify_plan_contracts(plan);
        CHECK(plan.uma_mode);
        CHECK(plan.fits_in_vram);
        CHECK(plan.recommended_backend_hint == "vulkan");
        CHECK(plan.profile.device == std::optional<std::string>("Vulkan0"));
        CHECK_FALSE(find_env(plan.recommended_env, "GPU_MAX_ALLOC_PERCENT").has_value());
    }

    // 4. Dual discrete AMD cards where card1 is hidden from ROCm (gpu:0="rocm", gpu:1="vulkan"):
    //    ROCm auto-expansion must NOT split across the Vulkan-only peer.
    {
        const std::vector<si::GpuDeviceInfo> masked_amd{
            make_amd_discrete("gpu:0", "AMD Radeon RX 7900 XT", 20, 18432, "rocm"),
            make_amd_discrete("gpu:1", "AMD Radeon RX 7900 XT", 20, 18432, "vulkan"),
        };
        const si::GgufModelInfo big = dense_model(44, 512, 4);  // 22 GiB > single 18 GiB budget
        si::PlacementPlanRequest req;
        req.profile_name = "masked-rocm";
        req.model_path = "/models/model-22g.gguf";
        const si::PlacementPlan plan = si::plan_model_placement(big, masked_amd, host_ram(64, 48), req);
        verify_plan_contracts(plan);
        CHECK(plan.recommended_backend_hint == "rocm");
        CHECK(plan.profile.device == std::optional<std::string>("ROCm0"));
        CHECK_FALSE(plan.profile.split_mode.has_value());
    }
}

namespace {

// 80B-class sparse MoE (~40 GiB Q4_K weights: 48 blocks, 128 routed experts / 8 active,
// 40 MiB attention+shared + 800 MiB routed experts per block, 256 MiB embd + 256 MiB output).
si::GgufModelInfo moe_80b_model(std::uint32_t expert_type = 12) {
    si::GgufModelInfo m;
    m.architecture = "qwen3moe";
    m.kind = si::ModelArchitecture::attention_only;
    m.block_count = 48;
    m.embedding_length = 4096;
    m.vocab_size = 152064;
    m.key_length = 128;
    m.value_length = 128;
    m.kv_heads.assign(48, 4);
    m.metadata = {{"general.architecture", "qwen3moe"}, {"qwen3moe.context_length", "131072"}};
    m.routed_experts = si::RoutedExpertCounts{128, 8};
    m.block_bytes.assign(48, 0);
    const auto add = [&](const std::string& name, std::uint64_t mib, std::uint32_t blk, bool expert,
                         std::uint32_t type) {
        si::GgufTensorInfo t;
        t.name = name;
        t.bytes = mib * kMiB;
        t.block = blk;
        t.expert = expert;
        t.type = type;
        m.block_bytes[blk] += t.bytes;
        m.tensors.push_back(std::move(t));
    };
    for (std::uint32_t b = 0; b < 48; ++b) {
        const std::string p = "blk." + std::to_string(b) + ".";
        add(p + "attn_q.weight", 40, b, false, 12);
        add(p + "ffn_up_exps.weight", 400, b, true, expert_type);
        add(p + "ffn_down_exps.weight", 400, b, true, expert_type);
    }
    m.output_bytes = 256 * kMiB;
    m.embedding_bytes = 256 * kMiB;
    return m;
}

// Compact 8B-class MoE (~4.7 GiB total) that fits 100% inside a 16 GB discrete GPU.
si::GgufModelInfo compact_moe_model() {
    si::GgufModelInfo m;
    m.architecture = "qwen3moe";
    m.kind = si::ModelArchitecture::attention_only;
    m.block_count = 16;
    m.embedding_length = 2048;
    m.vocab_size = 32000;
    m.key_length = 128;
    m.value_length = 128;
    m.kv_heads.assign(16, 4);
    m.metadata = {{"general.architecture", "qwen3moe"}, {"qwen3moe.context_length", "65536"}};
    m.routed_experts = si::RoutedExpertCounts{32, 4};
    m.block_bytes.assign(16, 0);
    const auto add = [&](const std::string& name, std::uint64_t mib, std::uint32_t blk, bool expert) {
        si::GgufTensorInfo t;
        t.name = name;
        t.bytes = mib * kMiB;
        t.block = blk;
        t.expert = expert;
        t.type = 12;
        m.block_bytes[blk] += t.bytes;
        m.tensors.push_back(std::move(t));
    };
    for (std::uint32_t b = 0; b < 16; ++b) {
        const std::string p = "blk." + std::to_string(b) + ".";
        add(p + "attn_q.weight", 40, b, false);
        add(p + "ffn_up_exps.weight", 120, b, true);
        add(p + "ffn_down_exps.weight", 120, b, true);
    }
    m.output_bytes = 128 * kMiB;
    m.embedding_bytes = 128 * kMiB;
    return m;
}

}  // namespace

TEST_CASE("placement planner: 80B MoE on Node1 16 GB RX 9060 + 48 GB RAM enables ClassLRU cache, RDNA 4 advisory, and physical-core threads") {
    const si::GgufModelInfo model = moe_80b_model();

    for (const char* backend : {"vulkan", "rocm"}) {
        CAPTURE(backend);
        si::GpuDeviceInfo rx9060 = make_amd_discrete("gpu:0", "AMD Radeon RX 9060", 16, 15360, backend);
        rx9060.device_id = 0x7590u;  // Navi 44 (gfx1200)

        si::PlacementPlanRequest req;
        req.profile_name = "node1-qwen3-80b-moe";
        req.model_path = "D:/models/Qwen3-Next-80B-A3B-Q4_K_S.gguf";
        req.target_ctx_size = 32768;
        req.cpu_logical_cores = 24;

        const si::PlacementPlan plan = si::plan_model_placement(model, {rx9060}, host_ram(48, 44), req);
        verify_plan_contracts(plan);

        CHECK(plan.fits_in_vram);
        CHECK(plan.fits_in_host_ram);
        CHECK_FALSE(plan.uma_mode);
        CHECK(plan.selected_vendor == si::GpuVendor::amd);
        CHECK(plan.recommended_backend_hint == backend);
        CHECK(plan.profile.n_gpu_layers == -1);
        CHECK(plan.estimate.host_expert_bytes > 0u);
        CHECK(plan.estimate.total_mib() <= plan.budget_mib);

        // Dynamic ClassLRU expert cache triggers cleanly from remaining spare VRAM headroom.
        REQUIRE(plan.moe_cache_mib.has_value());
        CHECK(*plan.moe_cache_mib >= 512u);
        CHECK(plan.profile.moe_cache_mib == plan.moe_cache_mib);
        // The planner sizes the cache only. It does not emit a CPU share: the native llamacpp
        // loader refuses one, so every miss is uploaded (the engine default, share 0).
        CHECK_FALSE(plan.moe_cache_cpu_share.has_value());
        CHECK_FALSE(plan.profile.moe_cache_cpu_share.has_value());
        CHECK(plan.estimate.moe_cache_bytes == static_cast<std::uint64_t>(*plan.moe_cache_mib) * kMiB);
        CHECK(any_contains(plan.reasons, "enabled dynamic ClassLRU MoE expert cache (--moe-cache-mib"));
        CHECK_FALSE(any_contains(plan.reasons, "--moe-cache-cpu-share"));
        CHECK_FALSE(any_contains(plan.reasons, "SLRU"));

        // Emitted llama-server argv carries the cache size, no CPU share and never global --repack.
        const auto argv = si::llamaserver_arguments(plan.profile);
        REQUIRE_MESSAGE(argv.ok(), argv.status().message());
        CHECK(std::find(argv->begin(), argv->end(), "--moe-cache-mib") != argv->end());
        CHECK(std::find(argv->begin(), argv->end(), "--moe-cache-cpu-share") == argv->end());
        CHECK(std::find(argv->begin(), argv->end(), "--repack") == argv->end());

        // The planned cache size is one the native profile loader accepts.
        {
            si::LaunchProfile native;
            native.name = "native-moe-cache";
            native.backend = "llamacpp";
            native.model = "m.gguf";
            native.moe_cache_mib = plan.profile.moe_cache_mib;
            native.moe_cache_cpu_share = plan.profile.moe_cache_cpu_share;
            si::BackendSetup setup;
            std::string device;
            const si::Status st = si::apply_llamacpp_profile(native, setup, device);
            REQUIRE_MESSAGE(st.ok(), st.message());
            CHECK(setup.llamacpp_moe_cache_mib == plan.moe_cache_mib);
        }

        // Selective CPU repacking guard + physical-core thread recommendation (24 logical -> 12 physical).
        CHECK(plan.repack_policy == "cpu_only_selective");
        CHECK(plan.recommended_threads == std::optional<std::uint32_t>(12u));
        CHECK(plan.profile.threads == std::optional<std::int32_t>(12));
        CHECK(any_contains(plan.reasons, "selective CPU-only repacking"));
        CHECK(any_contains(plan.reasons, "physical-core thread count"));

        // RDNA 4 (gfx1200/gfx1201) Vulkan CoopMat vs ROCm WMMA FlashAttention advisory.
        CHECK(any_contains(plan.reasons, "RDNA 4"));
        CHECK(any_contains(plan.reasons, "VK_KHR_cooperative_matrix"));
        if (std::string(backend) == "rocm") {
            CHECK(any_contains(plan.reasons, "GGML_HIP_ROCWMMA_FATTN=ON"));
        }

        // JSON serialization carries the new top-level, profile, and estimate fields.
        const json::Object doc = si::placement_plan_to_json(plan);
        REQUIRE(doc.find("moe_cache_mib") != nullptr);
        CHECK(doc.find("moe_cache_mib")->as_uint() == *plan.moe_cache_mib);
        CHECK(doc.find("moe_cache_cpu_share") == nullptr);
        REQUIRE(doc.find("profile") != nullptr);
        CHECK(doc.find("profile")->find("moe_cache_cpu_share") == nullptr);
        REQUIRE(doc.find("recommended_threads") != nullptr);
        CHECK(doc.find("recommended_threads")->as_uint() == 12u);
        REQUIRE(doc.find("repack_policy") != nullptr);
        CHECK(doc.find("repack_policy")->as_string() == "cpu_only_selective");
        REQUIRE(doc.find("estimate")->find("moe_cache_bytes") != nullptr);
        CHECK(doc.find("estimate")->find("moe_cache_bytes")->as_uint() == plan.estimate.moe_cache_bytes);
    }
}

TEST_CASE("placement planner: ClassLRU MoE cache anti-regression guards (100% VRAM fit, <75% thrash risk, and UMA)") {
    // Rule (a): NEVER set moe_cache_mib when a MoE model fits 100% in VRAM.
    {
        const si::GgufModelInfo small_moe = compact_moe_model();
        si::GpuDeviceInfo rx9060 = make_amd_discrete("gpu:0", "AMD Radeon RX 9060", 16, 15360, "vulkan");
        rx9060.device_id = 0x7590u;

        si::PlacementPlanRequest req;
        req.profile_name = "compact-moe-vram";
        req.model_path = "D:/models/compact-moe.gguf";
        req.target_ctx_size = 32768;

        const si::PlacementPlan plan = si::plan_model_placement(small_moe, {rx9060}, host_ram(48, 44), req);
        verify_plan_contracts(plan);

        CHECK(plan.fits_in_vram);
        CHECK(plan.estimate.host_expert_bytes == 0u);
        CHECK_FALSE(plan.moe_cache_mib.has_value());
        CHECK_FALSE(plan.moe_cache_cpu_share.has_value());
        CHECK_FALSE(plan.profile.moe_cache_mib.has_value());
        CHECK_FALSE(plan.profile.moe_cache_cpu_share.has_value());
        CHECK(plan.estimate.moe_cache_bytes == 0u);
        CHECK(any_contains(plan.reasons, "graph-splitting overhead"));
        CHECK(plan.repack_policy == "none");
        CHECK_FALSE(plan.recommended_threads.has_value());

        const auto argv = si::llamaserver_arguments(plan.profile);
        REQUIRE(argv.ok());
        CHECK(std::find(argv->begin(), argv->end(), "--moe-cache-mib") == argv->end());
        CHECK(std::find(argv->begin(), argv->end(), "--moe-cache-cpu-share") == argv->end());
    }

    // Rule (b1): When spare VRAM after pinned layers + KV + compute is below the 512 MiB floor,
    // keep moe_cache_mib OFF.
    {
        const si::GgufModelInfo big_moe = moe_80b_model();
        si::GpuDeviceInfo rx_8g = make_amd_discrete("gpu:0", "AMD Radeon RX 9060 8GB", 8, 7680, "vulkan");
        rx_8g.device_id = 0x7590u;

        si::PlacementPlanRequest req;
        req.profile_name = "moe-80b-8g-floor-guard";
        req.model_path = "D:/models/Qwen3-80B-MoE.gguf";
        req.target_ctx_size = 32768;

        const si::PlacementPlan plan = si::plan_model_placement(big_moe, {rx_8g}, host_ram(48, 44), req);
        verify_plan_contracts(plan);

        CHECK(plan.fits_in_vram);
        CHECK(plan.estimate.host_expert_bytes > 0u);
        CHECK_FALSE(plan.moe_cache_mib.has_value());
        CHECK_FALSE(plan.moe_cache_cpu_share.has_value());
        CHECK(plan.estimate.moe_cache_bytes == 0u);
        CHECK(any_contains(plan.reasons, "skipped dynamic ClassLRU MoE cache"));
        CHECK(any_contains(plan.reasons, "< 512 MiB floor"));
    }

    // Rule (b2): When spare VRAM >= 512 MiB but still cannot cover the active CPU-offloaded expert
    // working set (e.g. 3200 MiB/block experts on 8 GB GPU -> 0 expert blocks fit on GPU, ~1.5 GiB spare
    // vs ~9.6 GiB active working set), keep moe_cache_mib OFF to avoid <75% hit-rate PCIe thrash.
    {
        si::GgufModelInfo wide_moe = moe_80b_model();
        for (auto& t : wide_moe.tensors) {
            if (t.expert) {
                wide_moe.block_bytes[t.block] += t.bytes * 3u;  // 4x expert tensors: 800 -> 3200 MiB/block
                t.bytes *= 4u;
            }
        }
        si::GpuDeviceInfo rx_8g = make_amd_discrete("gpu:0", "AMD Radeon RX 9060 8GB", 8, 7680, "vulkan");
        rx_8g.device_id = 0x7590u;

        si::PlacementPlanRequest req;
        req.profile_name = "moe-80b-8g-thrash-guard";
        req.model_path = "D:/models/Qwen3-320B-MoE.gguf";
        req.target_ctx_size = 32768;

        const si::PlacementPlan plan = si::plan_model_placement(wide_moe, {rx_8g}, host_ram(256, 224), req);
        verify_plan_contracts(plan);

        CHECK(plan.fits_in_vram);
        CHECK(plan.estimate.host_expert_bytes > 0u);
        CHECK_FALSE(plan.moe_cache_mib.has_value());
        CHECK_FALSE(plan.moe_cache_cpu_share.has_value());
        CHECK(plan.estimate.moe_cache_bytes == 0u);
        CHECK(any_contains(plan.reasons, "skipped dynamic ClassLRU MoE cache"));
        CHECK(any_contains(plan.reasons, "PCIe thrash"));
    }

    // Integrated UMA: VRAM and host RAM share physical memory, so the ClassLRU cache stays OFF.
    {
        const si::GgufModelInfo big_moe = moe_80b_model();
        si::GpuDeviceInfo apu = make_ryzen_780m_apu("gpu:0", "vulkan");
        apu.shared_total = si::MemoryReading::known(20 * kGiB);

        si::PlacementPlanRequest req;
        req.profile_name = "moe-uma-no-cache";
        req.model_path = "D:/models/Qwen3-80B-MoE.gguf";
        req.target_ctx_size = 8192;

        const si::PlacementPlan plan = si::plan_model_placement(big_moe, {apu}, host_ram(64, 56), req);
        verify_plan_contracts(plan);

        CHECK(plan.uma_mode);
        CHECK_FALSE(plan.moe_cache_mib.has_value());
        CHECK_FALSE(plan.moe_cache_cpu_share.has_value());
        CHECK(plan.estimate.moe_cache_bytes == 0u);
    }
}

TEST_CASE("placement planner: Blackwell NVFP4/MXFP4/FP8 sizing, prefer_fp8_kv, and physical-core thread clamping") {
    // 1. Blackwell RTX 5070 Ti (sm_120) with NVFP4 weights and prefer_fp8_kv=true.
    {
        si::GgufModelInfo m = dense_model(32, 220, 8);
        m.has_nvfp4_tensors = true;
        m.has_mxfp4_tensors = true;
        m.has_fp8_tensors = true;
        m.has_fp4_or_fp8_tensors = true;

        si::PlacementPlanRequest req;
        req.profile_name = "blackwell-fp4-fp8kv";
        req.model_path = "D:/models/model-nvfp4.gguf";
        req.target_ctx_size = 32768;
        req.prefer_fp8_kv = true;

        const si::PlacementPlan plan = si::plan_model_placement(m, {make_rtx_5070_ti()}, host_ram(32, 24), req);
        verify_plan_contracts(plan);

        CHECK(plan.fits_in_vram);
        CHECK(plan.profile.cache_type_k == std::optional<std::string>("f8_e4m3"));
        CHECK(plan.profile.cache_type_v == std::optional<std::string>("f8_e4m3"));
        CHECK(any_contains(plan.reasons, "MXFP4"));
        CHECK(any_contains(plan.reasons, "NVFP4"));
        CHECK(any_contains(plan.reasons, "F8_E4M3"));
        CHECK(any_contains(plan.reasons, "Blackwell (sm_120)"));
        CHECK_FALSE(any_contains(plan.warnings, "non-Blackwell"));
    }

    // 2. Non-Blackwell AMD GPU with NVFP4 weights and prefer_fp8_kv=true warns and falls back to q8_0/q8_0.
    {
        si::GgufModelInfo m = dense_model(32, 220, 8);
        m.has_nvfp4_tensors = true;
        m.has_fp4_or_fp8_tensors = true;

        si::GpuDeviceInfo rx9070 = make_amd_discrete("gpu:0", "AMD Radeon RX 9070 XT", 16, 15360, "rocm");
        rx9070.device_id = 0x7550u;

        si::PlacementPlanRequest req;
        req.profile_name = "amd-fp8kv-fallback";
        req.model_path = "D:/models/model-nvfp4.gguf";
        req.target_ctx_size = 32768;
        req.prefer_fp8_kv = true;

        const si::PlacementPlan plan = si::plan_model_placement(m, {rx9070}, host_ram(32, 24), req);
        verify_plan_contracts(plan);

        CHECK(plan.profile.cache_type_k == std::optional<std::string>("q8_0"));
        CHECK(plan.profile.cache_type_v == std::optional<std::string>("q8_0"));
        CHECK(any_contains(plan.warnings, "non-Blackwell"));
        CHECK(any_contains(plan.warnings, "prefer_fp8_kv"));
    }

    // 3. Physical-core thread recommendation clamping for CPU-offloaded MoE decode.
    {
        const si::GgufModelInfo model = large_moe_model();
        const std::vector<si::GpuDeviceInfo> gpus{make_rtx_5070_ti("gpu:0", 15872)};
        struct ThreadCase {
            std::uint32_t logical;
            std::uint32_t physical;
            std::uint32_t expected;
        };
        for (const ThreadCase c : {ThreadCase{24, 0, 12}, ThreadCase{8, 0, 4}, ThreadCase{6, 0, 4},
                                   ThreadCase{2, 0, 2}, ThreadCase{24, 10, 10}}) {
            CAPTURE(c.logical);
            CAPTURE(c.physical);
            si::PlacementPlanRequest req;
            req.profile_name = "moe-threads";
            req.model_path = "D:/models/qwen3-moe.gguf";
            req.target_ctx_size = 32768;
            req.cpu_logical_cores = c.logical;
            req.cpu_physical_cores = c.physical;

            const si::PlacementPlan plan = si::plan_model_placement(model, gpus, host_ram(32, 28), req);
            verify_plan_contracts(plan);
            CHECK(plan.recommended_threads == std::optional<std::uint32_t>(c.expected));
            CHECK(plan.profile.threads == std::optional<std::int32_t>(static_cast<std::int32_t>(c.expected)));
            CHECK(plan.repack_policy == "cpu_only_selective");
        }
    }
}

namespace {

// Node1 hardware: discrete AMD Radeon RX 9060 XT (Vulkan0, 15.9 GiB) +
// integrated AMD Radeon 780M (Vulkan1, 31.8 GiB UMA).
std::vector<si::GpuDeviceInfo> make_node1_hybrid_gpus(std::string discrete_hint = "vulkan") {
    si::GpuDeviceInfo rx9060xt = make_amd_discrete("gpu:0", "AMD Radeon RX 9060 XT", 16, 15900, std::move(discrete_hint));
    rx9060xt.device_id = 0x7590u;
    rx9060xt.dedicated_total = si::MemoryReading::known(16288ull * kMiB);  // ~15.9 GiB
    rx9060xt.source = "dxgi";

    si::GpuDeviceInfo radeon780m = make_ryzen_780m_apu("gpu:1", "vulkan");
    radeon780m.dedicated_total = si::MemoryReading::known(512ull * kMiB);
    radeon780m.shared_total = si::MemoryReading::known(32051ull * kMiB);   // total 32563 MiB (~31.8 GiB)
    radeon780m.dedicated_free = si::MemoryReading::known(31800ull * kMiB);
    return {rx9060xt, radeon780m};
}

}  // namespace

TEST_CASE("placement planner: hybrid Node1 host keeps fitting models discrete-only without unnecessary spread") {
    const std::vector<si::GpuDeviceInfo> node1 = make_node1_hybrid_gpus("vulkan");
    const si::HostMemory host48 = host_ram(48, 44);

    // 1. Compact MoE (~4.7 GiB) fits easily on discrete RX 9060 XT alone.
    {
        si::PlacementPlanRequest req;
        req.profile_name = "node1-compact-discrete";
        req.model_path = "D:/models/compact-moe.gguf";
        req.target_ctx_size = 32768;

        const si::PlacementPlan plan = si::plan_model_placement(compact_moe_model(), node1, host48, req);
        verify_plan_contracts(plan);

        CHECK(plan.fits_in_vram);
        CHECK(plan.fits_in_host_ram);
        CHECK(plan.zero_cpu_spill);
        CHECK_FALSE(plan.uma_mode);
        CHECK(plan.combined_gpu_vram_mib == 15900u + 31800u);
        CHECK(plan.recommended_backend_hint == "vulkan");
        CHECK(plan.profile.device == std::optional<std::string>("Vulkan0"));
        CHECK_FALSE(plan.profile.split_mode.has_value());
        CHECK(plan.profile.tensor_split.empty());
        CHECK(plan.recommended_devices == std::vector<std::string>{"Vulkan0"});
        CHECK_FALSE(plan.multi_gpu_spread.active);
        CHECK_FALSE(plan.multi_gpu_spread.hybrid_discrete_igpu);
        CHECK(plan.multi_gpu_spread.per_device_split.empty());
    }

    // 2. Tight dense model fitting discrete alone via asymmetric q8_0/q4_0 KV stays discrete-only.
    {
        const si::GgufModelInfo tight_dense = dense_model(32, 360, 8);
        si::PlacementPlanRequest req;
        req.profile_name = "node1-tight-discrete";
        req.model_path = "D:/models/tight-dense.gguf";
        req.target_ctx_size = 32768;

        const si::PlacementPlan plan = si::plan_model_placement(tight_dense, node1, host48, req);
        verify_plan_contracts(plan);

        CHECK(plan.fits_in_vram);
        CHECK(plan.zero_cpu_spill);
        CHECK(plan.profile.device == std::optional<std::string>("Vulkan0"));
        CHECK(plan.recommended_devices == std::vector<std::string>{"Vulkan0"});
        CHECK_FALSE(plan.multi_gpu_spread.active);
    }
}

TEST_CASE("placement planner: Node1 80B MoE and 24 GiB dense trigger discrete+iGPU Vulkan spread with zero CPU spill") {
    const std::vector<si::GpuDeviceInfo> node1 = make_node1_hybrid_gpus("vulkan");
    const si::HostMemory host48 = host_ram(48, 44);

    // 1. 80B MoE (~40 GiB) exceeds RX 9060 XT (15.9 GiB) alone but fits inside RX 9060 XT + 780M UMA (47.7 GiB).
    {
        si::PlacementPlanRequest req;
        req.profile_name = "node1-80b-hybrid-spread";
        req.model_path = "D:/models/Qwen3-Next-80B-A3B-Q4_K_S.gguf";
        req.target_ctx_size = 32768;
        req.cpu_logical_cores = 24;

        const si::PlacementPlan plan = si::plan_model_placement(moe_80b_model(), node1, host48, req);
        verify_plan_contracts(plan);

        CHECK(plan.fits_in_vram);
        CHECK(plan.fits_in_host_ram);
        CHECK(plan.zero_cpu_spill);
        CHECK_FALSE(plan.uma_mode);
        CHECK(plan.combined_gpu_vram_mib == 15900u + 31800u);
        CHECK(plan.recommended_backend_hint == "vulkan");
        CHECK(plan.profile.n_gpu_layers == std::optional<std::int32_t>(-1));
        CHECK(plan.profile.device == std::optional<std::string>("Vulkan0,Vulkan1"));
        CHECK(plan.profile.split_mode == std::optional<std::string>("layer"));
        CHECK_FALSE(plan.profile.main_gpu.has_value());  // discrete Vulkan0 stays main GPU (index 0)
        CHECK(plan.profile.load_mode == std::optional<std::string>("auto"));
        CHECK(plan.profile.flash_attn == std::optional<std::string>("auto"));
        CHECK(plan.profile.cache_type_k == std::optional<std::string>("q8_0"));
        CHECK(plan.profile.cache_type_v == std::optional<std::string>("q8_0"));
        CHECK(plan.estimate.host_expert_bytes == 0u);
        CHECK_FALSE(plan.moe_cache_mib.has_value());
        CHECK(plan.repack_policy == "none");
        CHECK(plan.recommended_devices == std::vector<std::string>{"Vulkan0", "Vulkan1"});

        // Structured multi_gpu_spread recommendation.
        CHECK(plan.multi_gpu_spread.active);
        CHECK(plan.multi_gpu_spread.hybrid_discrete_igpu);
        CHECK(plan.multi_gpu_spread.zero_cpu_spill);
        CHECK(plan.multi_gpu_spread.backend == "vulkan");
        CHECK(plan.multi_gpu_spread.llama_arg_device == "Vulkan0,Vulkan1");
        CHECK(plan.multi_gpu_spread.combined_gpu_vram_mib == plan.budget_mib);
        CHECK(plan.multi_gpu_spread.recommended_devices == std::vector<std::string>{"Vulkan0", "Vulkan1"});
        REQUIRE(plan.multi_gpu_spread.per_device_split.size() == 2u);

        const auto& dev0 = plan.multi_gpu_spread.per_device_split[0];
        const auto& dev1 = plan.multi_gpu_spread.per_device_split[1];
        CHECK(dev0.device == "Vulkan0");
        CHECK(dev0.gpu_id == "gpu:0");
        CHECK_FALSE(dev0.is_integrated_uma);
        CHECK(dev0.budget_mib == 15900u - 1536u);
        CHECK(dev0.estimated_mib > 0u);
        CHECK(dev0.estimated_mib <= dev0.budget_mib);

        CHECK(dev1.device == "Vulkan1");
        CHECK(dev1.gpu_id == "gpu:1");
        CHECK(dev1.is_integrated_uma);
        CHECK(dev1.budget_mib == 31800u - 1536u);
        CHECK(dev1.estimated_mib > 0u);
        CHECK(dev1.estimated_mib <= dev1.budget_mib);

        CHECK(dev0.tensor_split_weight + dev1.tensor_split_weight == doctest::Approx(1.0));
        CHECK(plan.multi_gpu_spread.total_estimated_mib == dev0.estimated_mib + dev1.estimated_mib);
        CHECK(any_contains(plan.reasons, "hybrid discrete+iGPU Vulkan spread"));
        CHECK(any_contains(plan.reasons, "zero CPU spill"));

        // Verify llama-server argv emits --device Vulkan0,Vulkan1 --split-mode layer --tensor-split ...
        const auto argv = si::llamaserver_arguments(plan.profile);
        REQUIRE_MESSAGE(argv.ok(), argv.status().message());
        CHECK(std::find(argv->begin(), argv->end(), "--device") != argv->end());
        CHECK(std::find(argv->begin(), argv->end(), "Vulkan0,Vulkan1") != argv->end());
        CHECK(std::find(argv->begin(), argv->end(), "--split-mode") != argv->end());
        CHECK(std::find(argv->begin(), argv->end(), "--tensor-split") != argv->end());
        CHECK(std::find(argv->begin(), argv->end(), "--n-cpu-moe") == argv->end());

        // Full JSON schema serialization & round-trip verification.
        const json::Object doc = si::placement_plan_to_json(plan);
        const auto reparsed = json::parse(json::Value(doc).dump());
        REQUIRE_MESSAGE(reparsed.ok(), reparsed.status().message());
        const json::Object& root = reparsed->as_object();
        CHECK(root.find("combined_gpu_vram_mib")->as_uint() == plan.combined_gpu_vram_mib);
        CHECK(root.find("zero_cpu_spill")->as_bool());
        REQUIRE(root.find("recommended_devices") != nullptr);
        REQUIRE(root.find("recommended_devices")->as_array().size() == 2u);
        CHECK(root.find("recommended_devices")->as_array()[0].as_string() == "Vulkan0");
        CHECK(root.find("recommended_devices")->as_array()[1].as_string() == "Vulkan1");

        const json::Value* spread_val = root.find("multi_gpu_spread");
        REQUIRE(spread_val != nullptr);
        REQUIRE(spread_val->is_object());
        CHECK(spread_val->find("active")->as_bool());
        CHECK(spread_val->find("hybrid_discrete_igpu")->as_bool());
        CHECK(spread_val->find("zero_cpu_spill")->as_bool());
        CHECK(spread_val->find("backend")->as_string() == "vulkan");
        CHECK(spread_val->find("llama_arg_device")->as_string() == "Vulkan0,Vulkan1");
        CHECK(spread_val->find("combined_gpu_vram_mib")->as_uint() == plan.multi_gpu_spread.combined_gpu_vram_mib);
        CHECK(spread_val->find("total_estimated_mib")->as_uint() == plan.multi_gpu_spread.total_estimated_mib);
        REQUIRE(spread_val->find("per_device_split")->as_array().size() == 2u);
        CHECK(spread_val->find("per_device_split")->as_array()[0].find("device")->as_string() == "Vulkan0");
        CHECK(spread_val->find("per_device_split")->as_array()[1].find("device")->as_string() == "Vulkan1");
    }

    // 2. 22 GiB dense model fills fast discrete Vulkan0 first (>50% share) and puts only overflow on Vulkan1.
    {
        const si::GgufModelInfo dense_22g = dense_model(44, 512, 4);
        si::PlacementPlanRequest req;
        req.profile_name = "node1-dense-22g";
        req.model_path = "D:/models/dense-22g.gguf";
        req.target_ctx_size = 16384;

        const si::PlacementPlan plan = si::plan_model_placement(dense_22g, node1, host48, req);
        verify_plan_contracts(plan);

        CHECK(plan.fits_in_vram);
        CHECK(plan.fits_in_host_ram);
        CHECK(plan.zero_cpu_spill);
        CHECK(plan.multi_gpu_spread.active);
        CHECK(plan.multi_gpu_spread.hybrid_discrete_igpu);
        REQUIRE(plan.multi_gpu_spread.per_device_split.size() == 2u);
        // Discrete-first split puts more weight on fast discrete Vulkan0 than slower iGPU Vulkan1.
        CHECK(plan.multi_gpu_spread.per_device_split[0].tensor_split_weight >
              plan.multi_gpu_spread.per_device_split[1].tensor_split_weight);
        CHECK(plan.multi_gpu_spread.per_device_split[0].estimated_mib <=
              plan.multi_gpu_spread.per_device_split[0].budget_mib);
        CHECK(plan.multi_gpu_spread.per_device_split[1].estimated_mib <=
              plan.multi_gpu_spread.per_device_split[1].budget_mib);
    }

    // 3. Reversed adapter order (iGPU at gpu:0, discrete RX 9060 XT ROCm at gpu:1) places discrete first
    //    (Vulkan1,Vulkan0), keeps main_gpu on index 0 (discrete), and clears ROCm-only GPU_MAX_ALLOC_PERCENT.
    {
        const auto raw = make_node1_hybrid_gpus("rocm");
        si::GpuDeviceInfo igpu0 = raw[1];
        igpu0.id = "gpu:0";
        si::GpuDeviceInfo dgpu1 = raw[0];
        dgpu1.id = "gpu:1";

        si::PlacementPlanRequest req;
        req.profile_name = "node1-reversed-rocm-to-vulkan";
        req.model_path = "D:/models/Qwen3-Next-80B-A3B-Q4_K_S.gguf";
        req.target_ctx_size = 32768;

        const si::PlacementPlan plan = si::plan_model_placement(moe_80b_model(), {igpu0, dgpu1}, host48, req);
        verify_plan_contracts(plan);

        CHECK(plan.fits_in_vram);
        CHECK(plan.zero_cpu_spill);
        CHECK(plan.recommended_backend_hint == "vulkan");
        CHECK(plan.profile.device == std::optional<std::string>("Vulkan1,Vulkan0"));
        CHECK(plan.recommended_devices == std::vector<std::string>{"Vulkan1", "Vulkan0"});
        CHECK_FALSE(plan.profile.main_gpu.has_value());
        CHECK_FALSE(find_env(plan.recommended_env, "GPU_MAX_ALLOC_PERCENT").has_value());
        REQUIRE(plan.multi_gpu_spread.per_device_split.size() == 2u);
        CHECK_FALSE(plan.multi_gpu_spread.per_device_split[0].is_integrated_uma);
        CHECK(plan.multi_gpu_spread.per_device_split[1].is_integrated_uma);
    }

    // 4. Opt-out via allow_hybrid_gpu_spread=false and pinned single device_hint keep discrete + --n-cpu-moe.
    {
        si::PlacementPlanRequest no_spread;
        no_spread.profile_name = "node1-no-spread";
        no_spread.model_path = "D:/models/Qwen3-Next-80B-A3B-Q4_K_S.gguf";
        no_spread.target_ctx_size = 32768;
        no_spread.allow_hybrid_gpu_spread = false;

        const si::PlacementPlan plan = si::plan_model_placement(moe_80b_model(), node1, host48, no_spread);
        verify_plan_contracts(plan);
        CHECK_FALSE(plan.multi_gpu_spread.active);
        CHECK_FALSE(plan.zero_cpu_spill);
        CHECK(plan.profile.device == std::optional<std::string>("Vulkan0"));
        CHECK(plan.estimate.host_expert_bytes > 0u);

        si::PlacementPlanRequest pinned = no_spread;
        pinned.allow_hybrid_gpu_spread = true;
        pinned.device_hint = "Vulkan0";
        const si::PlacementPlan pinned_plan = si::plan_model_placement(moe_80b_model(), node1, host48, pinned);
        verify_plan_contracts(pinned_plan);
        CHECK_FALSE(pinned_plan.multi_gpu_spread.active);
        CHECK(pinned_plan.profile.device == std::optional<std::string>("Vulkan0"));
    }

    // 5. Explicit device_hint="multi" on hybrid Node1 selects Vulkan0,Vulkan1.
    {
        si::PlacementPlanRequest multi_req;
        multi_req.profile_name = "node1-explicit-multi";
        multi_req.model_path = "D:/models/Qwen3-Next-80B-A3B-Q4_K_S.gguf";
        multi_req.device_hint = "multi";
        const si::PlacementPlan plan = si::plan_model_placement(moe_80b_model(), node1, host48, multi_req);
        verify_plan_contracts(plan);
        CHECK(plan.fits_in_vram);
        CHECK(plan.zero_cpu_spill);
        CHECK(plan.recommended_backend_hint == "vulkan");
        CHECK(plan.profile.device == std::optional<std::string>("Vulkan0,Vulkan1"));
        CHECK(plan.multi_gpu_spread.active);
        CHECK(plan.multi_gpu_spread.hybrid_discrete_igpu);
    }

    // 6. gpu_pool_summary_to_json round-trips cleanly for hybrid Node1 and discrete-only hosts.
    {
        const si::GpuPoolSummary pool = si::summarize_gpu_pools(node1, host48);
        const json::Object obj = si::gpu_pool_summary_to_json(pool);
        const auto parsed = json::parse(json::Value(obj).dump());
        REQUIRE_MESSAGE(parsed.ok(), parsed.status().message());
        CHECK(parsed->find("discrete_vram_mib")->as_uint() == 16288u);
        CHECK(parsed->find("integrated_uma_vram_mib")->as_uint() == 32563u);
        CHECK(parsed->find("combined_gpu_vram_mib")->as_uint() == 16288u + 32563u);
        CHECK(parsed->find("hybrid_vulkan_pool_available")->as_bool());
        CHECK(parsed->find("llama_arg_device")->as_string() == "Vulkan0,Vulkan1");
        REQUIRE(parsed->find("recommended_devices")->as_array().size() == 2u);
        CHECK(parsed->find("recommended_devices")->as_array()[0].as_string() == "Vulkan0");
        CHECK(parsed->find("recommended_devices")->as_array()[1].as_string() == "Vulkan1");

        const si::GpuPoolSummary disc_only = si::summarize_gpu_pools({node1[0]}, host48);
        const json::Object disc_obj = si::gpu_pool_summary_to_json(disc_only);
        CHECK_FALSE(disc_obj.find("hybrid_vulkan_pool_available")->as_bool());
        CHECK(disc_obj.find("llama_arg_device")->is_null());
        CHECK(disc_obj.find("recommended_devices")->as_array().empty());
    }
}

TEST_CASE("placement planner: insufficient combined discrete+UMA VRAM or host RAM falls back cleanly") {
    const std::vector<si::GpuDeviceInfo> node1 = make_node1_hybrid_gpus("vulkan");

    // 1. Oversized 65 GiB MoE exceeds combined discrete (15.9 GiB) + UMA (31.8 GiB) pool (~45 GiB usable):
    //    must NOT falsely claim zero-CPU-spill hybrid spread; falls back to discrete + --n-cpu-moe + ClassLRU cache.
    {
        si::GgufModelInfo huge_moe = moe_80b_model();
        for (auto& t : huge_moe.tensors) {
            if (t.expert) {
                const std::uint64_t extra = t.bytes / 2u + t.bytes / 4u;  // 1.75x expert size (~68 GiB total)
                huge_moe.block_bytes[t.block] += extra;
                t.bytes += extra;
            }
        }
        si::PlacementPlanRequest req;
        req.profile_name = "node1-huge-moe-fallback";
        req.model_path = "D:/models/Qwen3-140B-MoE.gguf";
        req.target_ctx_size = 32768;
        req.cpu_logical_cores = 24;

        const si::PlacementPlan plan = si::plan_model_placement(huge_moe, node1, host_ram(96, 84), req);
        verify_plan_contracts(plan);

        CHECK(plan.fits_in_vram);
        CHECK(plan.fits_in_host_ram);
        CHECK_FALSE(plan.zero_cpu_spill);
        CHECK_FALSE(plan.multi_gpu_spread.active);
        CHECK(plan.profile.device == std::optional<std::string>("Vulkan0"));
        CHECK(plan.recommended_devices == std::vector<std::string>{"Vulkan0"});
        CHECK(plan.estimate.host_expert_bytes > 0u);
        CHECK(any_contains(plan.reasons, "could not fit model with zero CPU spill"));
        CHECK(any_contains(plan.reasons, "--n-cpu-moe"));
    }

    // 2. Oversized 60 GiB dense model exceeds combined pool -> falls back to partial n_gpu_layers on discrete GPU.
    {
        const si::GgufModelInfo huge_dense = dense_model(60, 1024, 4);  // 60 GiB weights
        si::PlacementPlanRequest req;
        req.profile_name = "node1-huge-dense-fallback";
        req.model_path = "D:/models/dense-60g.gguf";
        req.target_ctx_size = 16384;
        req.min_ctx_size = 8192;

        const si::PlacementPlan plan = si::plan_model_placement(huge_dense, node1, host_ram(96, 80), req);
        verify_plan_contracts(plan);

        CHECK(plan.fits_in_vram);
        CHECK_FALSE(plan.zero_cpu_spill);
        CHECK_FALSE(plan.multi_gpu_spread.active);
        CHECK(plan.profile.device == std::optional<std::string>("Vulkan0"));
        REQUIRE(plan.profile.n_gpu_layers.has_value());
        CHECK(*plan.profile.n_gpu_layers > 0);
        CHECK(*plan.profile.n_gpu_layers < 60);
        CHECK(any_contains(plan.warnings, "partial GPU offload"));
    }

    // 3. Host-RAM-capped UMA fallback: 40 GiB MoE on Node1 GPUs with only 16 GiB available host RAM
    //    cannot back the ~28 GiB UMA shard in physical RAM, so hybrid spread refuses and falls back.
    {
        si::PlacementPlanRequest req;
        req.profile_name = "node1-tight-host-ram-fallback";
        req.model_path = "D:/models/Qwen3-Next-80B-A3B-Q4_K_S.gguf";
        req.target_ctx_size = 16384;

        const si::PlacementPlan plan = si::plan_model_placement(moe_80b_model(), node1, host_ram(24, 16), req);
        verify_plan_contracts(plan);

        CHECK_FALSE(plan.multi_gpu_spread.active);
        CHECK_FALSE(plan.zero_cpu_spill);
        CHECK(plan.profile.device == std::optional<std::string>("Vulkan0"));
        CHECK(plan.combined_gpu_vram_mib == 15900u + 16u * 1024u);
        CHECK(any_contains(plan.reasons, "could not fit model with zero CPU spill"));
    }
}

TEST_CASE("wave15h: DeviceSelectionPolicy kIntegratedGpuOnly strictly filters discrete GPUs (0.0 MiB dGPU VRAM)") {
    // Parse / to_string round-trip and invalid rejection.
    CHECK(si::to_string(si::DeviceSelectionPolicy::kAuto) == "auto");
    CHECK(si::to_string(si::DeviceSelectionPolicy::kDiscreteGpuPreferred) == "dgpu-preferred");
    CHECK(si::to_string(si::DeviceSelectionPolicy::kIntegratedGpuOnly) == "igpu-only");
    CHECK(si::to_string(si::DeviceSelectionPolicy::kCpuOnly) == "cpu-only");
    CHECK(si::parse_device_selection_policy("auto") == si::DeviceSelectionPolicy::kAuto);
    CHECK(si::parse_device_selection_policy("IGPU-ONLY") == si::DeviceSelectionPolicy::kIntegratedGpuOnly);
    CHECK(si::parse_device_selection_policy("dgpu-preferred") == si::DeviceSelectionPolicy::kDiscreteGpuPreferred);
    CHECK(si::parse_device_selection_policy("cpu-only") == si::DeviceSelectionPolicy::kCpuOnly);
    CHECK_FALSE(si::parse_device_selection_policy("bogus-policy").has_value());

    // Synthetic Main workstation inventory: RTX 5070 Ti discrete + Ryzen 9900X3D RDNA 2 UMA iGPU.
    si::GpuDeviceInfo rtx;
    rtx.id = "gpu:0";
    rtx.name = "NVIDIA GeForce RTX 5070 Ti";
    rtx.vendor = si::GpuVendor::nvidia;
    rtx.vendor_id = 0x10DE;
    rtx.device_id = 0x2C05;
    rtx.backend_hint = "cuda";
    rtx.is_integrated_uma = false;
    rtx.dedicated_total = si::MemoryReading::known(16u * kGiB);
    rtx.dedicated_free = si::MemoryReading::known(15u * kGiB);

    si::GpuDeviceInfo radeon_9900x3d;
    radeon_9900x3d.id = "gpu:1";
    radeon_9900x3d.name = "AMD Radeon(TM) Graphics";
    radeon_9900x3d.vendor = si::GpuVendor::amd;
    radeon_9900x3d.vendor_id = 0x1002;
    radeon_9900x3d.device_id = 0x13C0;
    radeon_9900x3d.backend_hint = "vulkan";
    radeon_9900x3d.is_integrated_uma = true;
    radeon_9900x3d.dedicated_total = si::MemoryReading::known(512u * kMiB);
    radeon_9900x3d.shared_total = si::MemoryReading::known(15u * kGiB);

    const std::vector<si::GpuDeviceInfo> main_gpus{rtx, radeon_9900x3d};
    const auto filtered_main = si::filter_devices_by_policy(main_gpus, si::DeviceSelectionPolicy::kIntegratedGpuOnly);
    REQUIRE(filtered_main.size() == 1u);
    CHECK(filtered_main[0].is_integrated_uma);
    CHECK(filtered_main[0].device_id == 0x13C0u);
    CHECK(si::filter_devices_by_policy(main_gpus, si::DeviceSelectionPolicy::kCpuOnly).empty());

    // Synthetic Node1 inventory: RX 9060 XT discrete + Radeon 780M gfx1103 UMA iGPU.
    si::GpuDeviceInfo rx9060;
    rx9060.id = "gpu:0";
    rx9060.name = "AMD Radeon RX 9060 XT";
    rx9060.vendor = si::GpuVendor::amd;
    rx9060.vendor_id = 0x1002;
    rx9060.device_id = 0x7590;
    rx9060.backend_hint = "rocm";
    rx9060.is_integrated_uma = false;
    rx9060.dedicated_total = si::MemoryReading::known(16u * kGiB);
    rx9060.dedicated_free = si::MemoryReading::known(15u * kGiB);

    si::GpuDeviceInfo r780m;
    r780m.id = "gpu:1";
    r780m.name = "AMD Radeon 780M Graphics (gfx1103)";
    r780m.vendor = si::GpuVendor::amd;
    r780m.vendor_id = 0x1002;
    r780m.device_id = 0x15BF;
    r780m.backend_hint = "vulkan";
    r780m.is_integrated_uma = true;
    r780m.dedicated_total = si::MemoryReading::known(1024u * kMiB);
    r780m.shared_total = si::MemoryReading::known(24u * kGiB);

    const std::vector<si::GpuDeviceInfo> node1_gpus{rx9060, r780m};
    const auto filtered_node1 = si::filter_devices_by_policy(node1_gpus, si::DeviceSelectionPolicy::kIntegratedGpuOnly);
    REQUIRE(filtered_node1.size() == 1u);
    CHECK(filtered_node1[0].device_id == 0x15BFu);

    si::GgufModelInfo small_model;
    small_model.architecture = "llama";
    small_model.kind = si::ModelArchitecture::attention_only;
    small_model.block_count = 16;
    small_model.embedding_length = 2048;
    small_model.vocab_size = 32000;
    small_model.key_length = 128;
    small_model.value_length = 128;
    small_model.kv_heads.assign(16, 4);
    small_model.block_bytes.assign(16, 128u * kMiB);
    small_model.output_bytes = 64u * kMiB;
    small_model.embedding_bytes = 64u * kMiB;
    small_model.metadata = {{"general.architecture", "llama"}, {"llama.context_length", "16384"}};

    // 1a. Under kIntegratedGpuOnly on Main with empty hint, binds ONLY to the UMA iGPU at its ORIGINAL ordinal (Vulkan1, NEVER shifted Vulkan0!).
    {
        si::PlacementPlanRequest req;
        req.profile_name = "sidecar-igpu-main";
        req.model_path = "embed.gguf";
        req.device_policy = si::DeviceSelectionPolicy::kIntegratedGpuOnly;
        req.target_ctx_size = 8192;
        const auto plan = si::plan_model_placement(small_model, main_gpus, host_ram(32, 20), req);
        verify_plan_contracts(plan);
        CHECK(plan.device_policy == si::DeviceSelectionPolicy::kIntegratedGpuOnly);
        CHECK(plan.uma_mode);
        CHECK(plan.selected_vendor == si::GpuVendor::amd);
        CHECK(plan.recommended_backend_hint == "vulkan");
        CHECK(plan.profile.device == std::optional<std::string>("Vulkan1"));
        CHECK(plan.recommended_devices == std::vector<std::string>{"Vulkan1"});
        CHECK_FALSE(plan.multi_gpu_spread.active);
        CHECK(plan.combined_gpu_vram_mib < 16u * 1024u);  // RTX 5070 Ti 16 GiB NOT counted
        CHECK(any_contains(plan.reasons, "igpu-only"));
        const json::Object doc = si::placement_plan_to_json(plan);
        CHECK(doc.find("device_policy")->as_string() == "igpu-only");
    }

    // 1b. Under kIntegratedGpuOnly on Main with discrete device_hint ("CUDA0", "Vulkan0", "gpu:0"), fails closed to CPU-only.
    for (const char* disc_hint : {"CUDA0", "Vulkan0", "gpu:0"}) {
        si::PlacementPlanRequest req;
        req.profile_name = "sidecar-igpu-refuse-disc";
        req.model_path = "embed.gguf";
        req.device_policy = si::DeviceSelectionPolicy::kIntegratedGpuOnly;
        req.device_hint = disc_hint;
        req.target_ctx_size = 8192;
        const auto plan = si::plan_model_placement(small_model, main_gpus, host_ram(32, 20), req);
        verify_plan_contracts(plan);
        CHECK(plan.device_policy == si::DeviceSelectionPolicy::kIntegratedGpuOnly);
        CHECK(plan.recommended_backend_hint == "cpu");
        CHECK_FALSE(plan.uma_mode);
        REQUIRE(plan.profile.n_gpu_layers.has_value());
        CHECK(*plan.profile.n_gpu_layers == 0);
        CHECK(any_contains(plan.warnings, "igpu-only"));
    }

    // 1c. Explicit integrated hint "Vulkan1" succeeds and preserves original ordinal "Vulkan1".
    {
        si::PlacementPlanRequest req;
        req.profile_name = "sidecar-igpu-explicit-v1";
        req.model_path = "embed.gguf";
        req.device_policy = si::DeviceSelectionPolicy::kIntegratedGpuOnly;
        req.device_hint = "Vulkan1";
        req.target_ctx_size = 8192;
        const auto plan = si::plan_model_placement(small_model, main_gpus, host_ram(32, 20), req);
        verify_plan_contracts(plan);
        CHECK(plan.uma_mode);
        CHECK(plan.recommended_backend_hint == "vulkan");
        CHECK(plan.profile.device == std::optional<std::string>("Vulkan1"));
    }

    // 2. Under kIntegratedGpuOnly on Node1 with empty hint, binds ONLY to Radeon 780M UMA iGPU at original ordinal Vulkan1.
    {
        si::PlacementPlanRequest req;
        req.profile_name = "sidecar-igpu-node1";
        req.model_path = "embed.gguf";
        req.device_policy = si::DeviceSelectionPolicy::kIntegratedGpuOnly;
        req.target_ctx_size = 8192;
        const auto plan = si::plan_model_placement(small_model, node1_gpus, host_ram(48, 32), req);
        verify_plan_contracts(plan);
        CHECK(plan.uma_mode);
        CHECK(plan.recommended_backend_hint == "vulkan");
        CHECK(plan.profile.device == std::optional<std::string>("Vulkan1"));
        CHECK(plan.recommended_devices == std::vector<std::string>{"Vulkan1"});
        CHECK_FALSE(plan.multi_gpu_spread.active);
        CHECK(any_contains(plan.reasons, "driver isolation unverified"));
    }

    // 2b. Under kDiscreteGpuPreferred, picks discrete RTX 5070 Ti over UMA iGPU.
    {
        si::PlacementPlanRequest req;
        req.profile_name = "dgpu-pref-main";
        req.model_path = "embed.gguf";
        req.device_policy = si::DeviceSelectionPolicy::kDiscreteGpuPreferred;
        req.target_ctx_size = 8192;
        const auto plan = si::plan_model_placement(small_model, main_gpus, host_ram(32, 20), req);
        verify_plan_contracts(plan);
        CHECK_FALSE(plan.uma_mode);
        CHECK(plan.selected_vendor == si::GpuVendor::nvidia);
        CHECK(plan.recommended_backend_hint == "cuda");
    }

    // 3. Discrete-only host under kIntegratedGpuOnly falls back cleanly to CPU (0.0 MiB discrete GPU VRAM).
    {
        si::PlacementPlanRequest req;
        req.profile_name = "sidecar-igpu-fallback-cpu";
        req.model_path = "embed.gguf";
        req.device_policy = si::DeviceSelectionPolicy::kIntegratedGpuOnly;
        req.target_ctx_size = 8192;
        const auto plan = si::plan_model_placement(small_model, {rtx}, host_ram(32, 20), req);
        verify_plan_contracts(plan);
        CHECK(plan.recommended_backend_hint == "cpu");
        CHECK_FALSE(plan.uma_mode);
        REQUIRE(plan.profile.n_gpu_layers.has_value());
        CHECK(*plan.profile.n_gpu_layers == 0);
        CHECK(plan.combined_gpu_vram_mib == 0u);
        CHECK(any_contains(plan.warnings, "no integrated UMA GPU"));
    }

    // 4. kCpuOnly forces CPU even when discrete + iGPU exist.
    {
        si::PlacementPlanRequest req;
        req.profile_name = "sidecar-cpu-only";
        req.model_path = "embed.gguf";
        req.device_policy = si::DeviceSelectionPolicy::kCpuOnly;
        req.target_ctx_size = 8192;
        const auto plan = si::plan_model_placement(small_model, main_gpus, host_ram(32, 20), req);
        verify_plan_contracts(plan);
        CHECK(plan.recommended_backend_hint == "cpu");
        CHECK(plan.combined_gpu_vram_mib == 0u);
        CHECK(*plan.profile.n_gpu_layers == 0);
    }
}
