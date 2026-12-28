// Wave-15G integration tests (backend / llama.cpp seams):
//   Seam 1: BackendModel::save_slot / restore_slot round-trip & traversal rejection
//   Seam 2: MoeRoutingTelemetry wired via SetMoeRoutingObserver on live CPU MoE execution
//   Seam 3: AlreadyHad32Rotated (explicit + GGUF metadata kAuto) and B5Had32
//           (PackRoutedMoeLayerB5Had32) load-time wiring + diagnostics reporting
//   Seam 6: All 4 KvEvent emissions (kv.pool.configured, kv.usage, kv.evicted, kv.shifted)
//           through live LlamaCppBackend context load, prefill/decode, reset, and ShiftSlot

#include <doctest/doctest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

#include "ggml.h"
#include "kv_telemetry.hpp"
#include "sonder/backends/llamacpp/llamacpp_backend.h"
#include "sonder/inference/backends/llamacpp.hpp"
#include "sonder/inference/moe_routing_telemetry.hpp"

namespace {

using namespace sonder::backends::llamacpp;
namespace si = sonder::inference;

std::string PathToUtf8(const std::filesystem::path& p) {
    const std::u8string u = p.u8string();
    return std::string(u.begin(), u.end());
}

class TempDir {
public:
    TempDir() {
        static std::atomic<std::uint64_t> seq{0};
#ifdef _WIN32
        const auto pid = static_cast<std::uint64_t>(_getpid());
#else
        const auto pid = static_cast<std::uint64_t>(getpid());
#endif
        const auto base = std::filesystem::temp_directory_path();
        for (int attempt = 0; attempt < 1024; ++attempt) {
            const auto ticks = static_cast<std::uint64_t>(
                std::chrono::steady_clock::now().time_since_epoch().count());
            const auto candidate =
                base / ("sonder-test-wave15g-" + std::to_string(pid) + "-" +
                        std::to_string(ticks) + "-" +
                        std::to_string(seq.fetch_add(1u, std::memory_order_relaxed)));
            std::error_code ec;
            if (std::filesystem::create_directory(candidate, ec)) {
                dir_ = candidate;
                return;
            }
            if (ec && ec != std::errc::file_exists) {
                FAIL("TempDir create_directory failed: " << ec.message());
            }
        }
        FAIL("TempDir failed to allocate a unique directory");
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(dir_, ec);
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
    [[nodiscard]] std::filesystem::path path() const { return dir_; }
    [[nodiscard]] std::filesystem::path file(const std::string& name) const { return dir_ / name; }

private:
    std::filesystem::path dir_;
};

void PushU32(std::vector<std::uint8_t>& b, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFu));
}
void PushI32(std::vector<std::uint8_t>& b, std::int32_t v) { PushU32(b, static_cast<std::uint32_t>(v)); }
void PushU64(std::vector<std::uint8_t>& b, std::uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFu));
}
void PushF32(std::vector<std::uint8_t>& b, float v) {
    std::uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    PushU32(b, u);
}
void PushStr(std::vector<std::uint8_t>& b, std::string_view s) {
    PushU64(b, static_cast<std::uint64_t>(s.size()));
    b.insert(b.end(), s.begin(), s.end());
}
void KvU32(std::vector<std::uint8_t>& b, std::string_view k, std::uint32_t v) {
    PushStr(b, k);
    PushU32(b, 4u);
    PushU32(b, v);
}
void KvF32(std::vector<std::uint8_t>& b, std::string_view k, float v) {
    PushStr(b, k);
    PushU32(b, 6u);
    PushF32(b, v);
}
void KvBool(std::vector<std::uint8_t>& b, std::string_view k, bool v) {
    PushStr(b, k);
    PushU32(b, 7u);
    b.push_back(v ? 1u : 0u);
}
void KvStr(std::vector<std::uint8_t>& b, std::string_view k, std::string_view v) {
    PushStr(b, k);
    PushU32(b, 8u);
    PushStr(b, v);
}
void KvStrArr(std::vector<std::uint8_t>& b, std::string_view k, const std::vector<std::string>& vals) {
    PushStr(b, k);
    PushU32(b, 9u);
    PushU32(b, 8u);
    PushU64(b, static_cast<std::uint64_t>(vals.size()));
    for (const auto& s : vals) PushStr(b, s);
}
void KvF32Arr(std::vector<std::uint8_t>& b, std::string_view k, const std::vector<float>& vals) {
    PushStr(b, k);
    PushU32(b, 9u);
    PushU32(b, 6u);
    PushU64(b, static_cast<std::uint64_t>(vals.size()));
    for (float v : vals) PushF32(b, v);
}
void KvI32Arr(std::vector<std::uint8_t>& b, std::string_view k, const std::vector<std::int32_t>& vals) {
    PushStr(b, k);
    PushU32(b, 9u);
    PushU32(b, 5u);
    PushU64(b, static_cast<std::uint64_t>(vals.size()));
    for (std::int32_t v : vals) PushI32(b, v);
}

struct TensorSpec {
    std::string name;
    std::vector<std::uint64_t> shape;
    std::uint32_t ggml_type;  // 0 = F32, 2 = Q4_0
};

std::filesystem::path WriteSyntheticGlm4MoeGguf(const TempDir& dir, const std::string& filename,
                                                bool mark_had32_metadata, std::uint64_t hidden = 128u,
                                                std::uint32_t seed = 1507u) {
    constexpr std::uint64_t kAlign = 32u;
    constexpr std::uint64_t kDim = 2048u;
    constexpr std::uint64_t kVocab = 320u;
    constexpr std::uint64_t kExperts = 4u;

    std::vector<std::string> tokens;
    std::vector<std::int32_t> types;
    tokens.reserve(kVocab);
    types.reserve(kVocab);
    tokens.emplace_back("<unk>"); types.push_back(2);
    tokens.emplace_back("<s>");   types.push_back(3);
    tokens.emplace_back("</s>");  types.push_back(3);
    for (int i = 0; i < 256; ++i) {
        char buf[16];
        std::snprintf(buf, sizeof(buf), "<0x%02X>", i);
        tokens.emplace_back(buf);
        types.push_back(6);
    }
    for (int i = 32; i < 93; ++i) {
        tokens.emplace_back(1, static_cast<char>(i));
        types.push_back(1);
    }
    std::vector<float> scores(kVocab, 0.0F);

    std::vector<TensorSpec> tensors = {
        {"token_embd.weight", {kDim, kVocab}, 2u},
        {"output_norm.weight", {kDim}, 0u},
        {"output.weight", {kDim, kVocab}, 2u},
        {"blk.0.attn_norm.weight", {kDim}, 0u},
        {"blk.0.attn_q.weight", {kDim, kDim}, 2u},
        {"blk.0.attn_k.weight", {kDim, 512u}, 2u},
        {"blk.0.attn_v.weight", {kDim, 512u}, 2u},
        {"blk.0.attn_output.weight", {kDim, kDim}, 2u},
        {"blk.0.post_attention_norm.weight", {kDim}, 0u},
        {"blk.0.ffn_gate_inp.weight", {kDim, kExperts}, 0u},
        {"blk.0.exp_probs_b.bias", {kExperts}, 0u},
        {"blk.0.ffn_gate_exps.weight", {kDim, hidden, kExperts}, 2u},
        {"blk.0.ffn_down_exps.weight", {hidden, kDim, kExperts}, 2u},
        {"blk.0.ffn_up_exps.weight", {kDim, hidden, kExperts}, 2u},
        {"blk.0.ffn_gate_shexp.weight", {kDim, hidden}, 2u},
        {"blk.0.ffn_down_shexp.weight", {hidden, kDim}, 2u},
        {"blk.0.ffn_up_shexp.weight", {kDim, hidden}, 2u},
    };

    const std::uint64_t kv_count = mark_had32_metadata ? 35u : 34u;
    std::vector<std::uint8_t> hdr;
    hdr.reserve(16384);
    hdr.push_back('G'); hdr.push_back('G'); hdr.push_back('U'); hdr.push_back('F');
    PushU32(hdr, 3u);
    PushU64(hdr, static_cast<std::uint64_t>(tensors.size()));
    PushU64(hdr, kv_count);

    KvStr(hdr, "general.architecture", "glm4moe");
    KvStr(hdr, "general.name", "wave15g synthetic glm4moe");
    KvU32(hdr, "general.alignment", static_cast<std::uint32_t>(kAlign));
    KvU32(hdr, "general.file_type", 2u);
    KvU32(hdr, "general.quantization_version", 2u);
    KvU32(hdr, "glm4moe.context_length", 256u);
    KvU32(hdr, "glm4moe.embedding_length", static_cast<std::uint32_t>(kDim));
    KvU32(hdr, "glm4moe.block_count", 1u);
    KvU32(hdr, "glm4moe.feed_forward_length", static_cast<std::uint32_t>(hidden * 2u));
    KvU32(hdr, "glm4moe.expert_feed_forward_length", static_cast<std::uint32_t>(hidden));
    KvU32(hdr, "glm4moe.attention.head_count", 16u);
    KvU32(hdr, "glm4moe.attention.head_count_kv", 4u);
    KvU32(hdr, "glm4moe.attention.key_length", 128u);
    KvU32(hdr, "glm4moe.attention.value_length", 128u);
    KvF32(hdr, "glm4moe.attention.layer_norm_rms_epsilon", 1.0e-5F);
    KvU32(hdr, "glm4moe.rope.dimension_count", 128u);
    KvF32(hdr, "glm4moe.rope.freq_base", 10000.0F);
    KvU32(hdr, "glm4moe.expert_count", static_cast<std::uint32_t>(kExperts));
    KvU32(hdr, "glm4moe.expert_used_count", 2u);
    KvU32(hdr, "glm4moe.expert_shared_count", 1u);
    KvU32(hdr, "glm4moe.leading_dense_block_count", 0u);
    KvBool(hdr, "glm4moe.expert_weights_norm", true);
    KvF32(hdr, "glm4moe.expert_weights_scale", 1.0F);
    KvU32(hdr, "glm4moe.expert_gating_func", 1u);
    if (mark_had32_metadata) {
        KvBool(hdr, "sonder.moe.down_had32", true);
    }
    KvStr(hdr, "tokenizer.ggml.model", "llama");
    KvStrArr(hdr, "tokenizer.ggml.tokens", tokens);
    KvF32Arr(hdr, "tokenizer.ggml.scores", scores);
    KvI32Arr(hdr, "tokenizer.ggml.token_type", types);
    KvU32(hdr, "tokenizer.ggml.unknown_token_id", 0u);
    KvU32(hdr, "tokenizer.ggml.bos_token_id", 1u);
    KvU32(hdr, "tokenizer.ggml.eos_token_id", 2u);
    KvBool(hdr, "tokenizer.ggml.add_bos_token", false);
    KvBool(hdr, "tokenizer.ggml.add_eos_token", false);
    KvBool(hdr, "tokenizer.ggml.add_space_prefix", false);

    auto align_up = [](std::uint64_t x) -> std::uint64_t {
        return (x + kAlign - 1u) / kAlign * kAlign;
    };

    std::uint64_t offset = 0u;
    for (const auto& t : tensors) {
        PushStr(hdr, t.name);
        PushU32(hdr, static_cast<std::uint32_t>(t.shape.size()));
        for (std::uint64_t d : t.shape) PushU64(hdr, d);
        PushU32(hdr, t.ggml_type);
        PushU64(hdr, offset);
        std::uint64_t elems = 1u;
        for (std::uint64_t d : t.shape) elems *= d;
        const std::uint64_t nbytes = (t.ggml_type == 0u) ? elems * 4u : (elems / 32u) * 18u;
        offset = align_up(offset + nbytes);
    }
    while (hdr.size() % kAlign != 0u) hdr.push_back(0u);

    const std::filesystem::path path = dir.file(filename);
    std::ofstream out(path, std::ios::binary);
    REQUIRE(out.good());
    out.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));

    std::uint32_t rng = seed;
    auto next_u32 = [&]() -> std::uint32_t {
        rng = rng * 1664525u + 1013904223u;
        return rng;
    };
    auto next_f32 = [&](float scale) -> float {
        const float u = static_cast<float>(next_u32() & 0xFFFFu) / 32768.0F - 1.0F;
        return u * scale;
    };

    std::vector<std::uint8_t> buf;
    for (const auto& t : tensors) {
        std::uint64_t elems = 1u;
        for (std::uint64_t d : t.shape) elems *= d;
        const std::uint64_t nbytes = (t.ggml_type == 0u) ? elems * 4u : (elems / 32u) * 18u;
        const std::uint64_t padded = align_up(nbytes);
        buf.assign(static_cast<std::size_t>(padded), 0u);
        if (t.name.find("norm") != std::string::npos) {
            for (std::uint64_t i = 0; i < elems; ++i) {
                const float v = 1.0F;
                std::memcpy(buf.data() + i * 4u, &v, 4u);
            }
        } else if (t.name.find("bias") != std::string::npos) {
            // Keep zero bias for CPU MoE eligibility.
        } else if (t.ggml_type == 0u) {
            for (std::uint64_t i = 0; i < elems; ++i) {
                const float v = next_f32(0.05F);
                std::memcpy(buf.data() + i * 4u, &v, 4u);
            }
        } else {
            const std::uint64_t nblk = elems / 32u;
            for (std::uint64_t b = 0; b < nblk; ++b) {
                const std::uint16_t d16 = ggml_fp32_to_fp16(0.015F + 0.005F * static_cast<float>(next_u32() & 7u));
                std::memcpy(buf.data() + b * 18u, &d16, 2u);
                for (std::uint64_t j = 0; j < 16u; ++j) {
                    const auto lo = static_cast<std::uint8_t>((next_u32() % 13u) + 1u);
                    const auto hi = static_cast<std::uint8_t>((next_u32() % 13u) + 1u);
                    buf[b * 18u + 2u + j] = static_cast<std::uint8_t>(lo | (hi << 4u));
                }
            }
        }
        out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    }
    REQUIRE(out.good());
    return path;
}

bool HasEventType(const std::vector<KvEvent>& events, std::string_view type) {
    return std::any_of(events.begin(), events.end(),
                       [type](const KvEvent& ev) { return ev.type == type; });
}

}  // namespace

TEST_CASE("wave15g (2,3): MoeRoutingTelemetry observer, AlreadyHad32Rotated, and B5Had32 load wiring") {
    TempDir tmp;
    const auto gguf_native = WriteSyntheticGlm4MoeGguf(tmp, "glm4moe_native.gguf", /*mark_had32_metadata=*/false);
    const auto gguf_had32 = WriteSyntheticGlm4MoeGguf(tmp, "glm4moe_had32.gguf", /*mark_had32_metadata=*/true);

    // (A) kAuto detects sonder.moe.down_had32 metadata -> AlreadyHad32Rotated.
    {
        LlamaCppBackend be;
        si::MoeRoutingTelemetryConfig tcfg;
        tcfg.offload_active = true;
        tcfg.max_layers = 16;
        tcfg.max_experts_per_layer = 16;
        tcfg.top_k = 4;
        si::MoeRoutingTelemetry tracker(tcfg);
        be.SetMoeRoutingObserver([&tracker](std::uint32_t layer_id, std::uint32_t expert_id) {
            tracker.record_expert_access(layer_id, expert_id, /*cache_hit=*/true);
        });

        LoadOptions opts;
        opts.model_path = PathToUtf8(gguf_had32);
        opts.n_ctx = 64;
        opts.n_batch = 16;
        opts.n_ubatch = 16;
        opts.n_threads = 2;
        opts.n_gpu_layers = 0;
        opts.use_mmap = false;
        opts.enable_fused_q4_cpu_moe_swiglu = true;
        opts.cpu_moe_down_encoding = CpuMoeDownEncoding::kAuto;
        REQUIRE(be.Load(opts).ok());

        const auto diag_before = be.GetFusedQ4CpuMoeDiagnostics();
        CHECK(diag_before.effective);
        CHECK(diag_before.down_had32);
        CHECK(diag_before.down_encoding == "already_had32_rotated");
        CHECK(diag_before.resident_bytes > 0u);

        GenerateRequest req;
        req.prompt = {1, 5, 6, 7};
        req.max_new_tokens = 2;
        req.sampling.temperature = 0.0F;
        const GenerateResult res = be.Generate(req, {});
        REQUIRE(res.status.ok());

        const auto diag_after = be.GetFusedQ4CpuMoeDiagnostics();
        CHECK(diag_after.executed > 0u);
        const auto snap = tracker.snapshot();
        CHECK(snap.offload_active);
        CHECK(snap.total_routes >= 2u);
        REQUIRE_FALSE(snap.layers.empty());
        CHECK(snap.layers[0].layer_id == 0u);
        CHECK_FALSE(snap.layers[0].top_experts.empty());
        CHECK(snap.layers[0].top_experts[0].activations > 0u);
    }

    // (B) Opt-in B5Had32 invokes PackRoutedMoeLayerB5Had32 cleanly on native GGUF.
    {
        LlamaCppBackend be;
        LoadOptions opts;
        opts.model_path = PathToUtf8(gguf_native);
        opts.n_ctx = 64;
        opts.n_batch = 16;
        opts.n_ubatch = 16;
        opts.n_threads = 2;
        opts.n_gpu_layers = 0;
        opts.use_mmap = false;
        opts.enable_fused_q4_cpu_moe_swiglu = true;
        opts.cpu_moe_down_encoding = CpuMoeDownEncoding::kB5Had32;
        REQUIRE(be.Load(opts).ok());

        const auto diag = be.GetFusedQ4CpuMoeDiagnostics();
        CHECK(diag.effective);
        CHECK(diag.down_had32);
        CHECK(diag.down_encoding == "b5_had32");
        CHECK(diag.resident_bytes > 0u);

        GenerateRequest req;
        req.prompt = {1, 5, 6, 7};
        req.max_new_tokens = 2;
        req.sampling.temperature = 0.0F;
        const GenerateResult res = be.Generate(req, {});
        REQUIRE(res.status.ok());
        CHECK(be.GetFusedQ4CpuMoeDiagnostics().executed > 0u);
    }

    // (C) Disabled MoeRoutingTelemetry stays a lock-free no-op with zero recorded routes.
    {
        LlamaCppBackend be;
        si::MoeRoutingTelemetryConfig tcfg;
        tcfg.offload_active = false;
        si::MoeRoutingTelemetry tracker(tcfg);
        be.SetMoeRoutingObserver([&tracker](std::uint32_t layer_id, std::uint32_t expert_id) {
            tracker.record_expert_access(layer_id, expert_id, /*cache_hit=*/true);
        });
        LoadOptions opts;
        opts.model_path = PathToUtf8(gguf_native);
        opts.n_ctx = 64;
        opts.n_batch = 16;
        opts.n_ubatch = 16;
        opts.n_threads = 2;
        opts.n_gpu_layers = 0;
        opts.use_mmap = false;
        opts.enable_fused_q4_cpu_moe_swiglu = true;
        REQUIRE(be.Load(opts).ok());
        GenerateRequest req;
        req.prompt = {1, 5, 6, 7};
        req.max_new_tokens = 1;
        req.sampling.temperature = 0.0F;
        const GenerateResult res = be.Generate(req, {});
        REQUIRE(res.status.ok());
        CHECK(res.generated_tokens > 0);
        CHECK(be.GetFusedQ4CpuMoeDiagnostics().executed > 0u);
        CHECK(tracker.snapshot().total_routes == 0u);
        CHECK(tracker.snapshot().tracked_layers == 0u);
    }
}

TEST_CASE("wave15g (6): All 4 KvEvent emissions via LlamaCppBackend (configured, usage, shifted, evicted)") {
    TempDir tmp;
    const auto gguf = WriteSyntheticGlm4MoeGguf(tmp, "glm4moe_kv.gguf", /*mark_had32_metadata=*/false);

    auto kv_tel = std::make_shared<KvTelemetry>(KvTelemetryOptions{/*min_tokens=*/1, /*min_interval_ms=*/0, 64});
    LlamaCppBackend be;
    be.SetKvTelemetry(kv_tel);

    LoadOptions opts;
    opts.model_path = PathToUtf8(gguf);
    opts.n_ctx = 64;
    opts.n_batch = 16;
    opts.n_ubatch = 16;
    opts.n_threads = 2;
    opts.n_gpu_layers = 0;
    opts.n_slots = 2;
    opts.use_mmap = false;
    opts.prefix_cache = true;
    REQUIRE(be.Load(opts).ok());

    GenerateRequest req;
    req.prompt = {1, 5, 6, 7, 8, 9};
    req.max_new_tokens = 2;
    req.sampling.temperature = 0.0F;
    const GenerateResult res = be.Generate(req, {});
    REQUIRE(res.status.ok());

    // Trigger real context shift on slot 0 (keeps [0, 1), discards [1, 3), shifts rest left by -2).
    REQUIRE(be.ShiftSlot(0, /*n_keep=*/1, /*n_discard=*/2).ok());

    // Trigger context reset eviction.
    GenerateRequest reset_req;
    reset_req.prompt = {1, 2};
    reset_req.max_new_tokens = 1;
    reset_req.reset_context = true;
    reset_req.sampling.temperature = 0.0F;
    const GenerateResult res2 = be.Generate(reset_req, {});
    REQUIRE(res2.status.ok());

    const auto events = kv_tel->Drain();
    CHECK(HasEventType(events, "kv.pool.configured"));
    CHECK(HasEventType(events, "kv.usage"));
    CHECK(HasEventType(events, "kv.shifted"));
    CHECK(HasEventType(events, "kv.evicted"));
    bool saw_shift_attrs = false;
    for (const auto& ev : events) {
        if (ev.type != "kv.shifted") continue;
        const auto* p0 = ev.Find("p0");
        const auto* p1 = ev.Find("p1");
        const auto* delta = ev.Find("delta");
        const auto* disc = ev.Find("tokens_discarded");
        REQUIRE(p0 != nullptr);
        REQUIRE(p1 != nullptr);
        REQUIRE(delta != nullptr);
        REQUIRE(disc != nullptr);
        CHECK(std::get<std::int64_t>(*p0) == 1);
        CHECK(std::get<std::int64_t>(*p1) == 3);
        CHECK(std::get<std::int64_t>(*delta) == -2);
        CHECK(std::get<std::int64_t>(*disc) == 2);
        saw_shift_attrs = true;
    }
    CHECK(saw_shift_attrs);

    // Explicitly exercise the `else if (request.reset_context)` NoteEvicted("context_reset") branch
    // with prefix_cache=false so it does not short-circuit into prefix_trim.
    {
        auto kv_tel_reset =
            std::make_shared<KvTelemetry>(KvTelemetryOptions{/*min_tokens=*/1, /*min_interval_ms=*/0, 64});
        LlamaCppBackend be_reset;
        be_reset.SetKvTelemetry(kv_tel_reset);

        LoadOptions ropts;
        ropts.model_path = PathToUtf8(gguf);
        ropts.n_ctx = 64;
        ropts.n_batch = 16;
        ropts.n_ubatch = 16;
        ropts.n_threads = 2;
        ropts.n_gpu_layers = 0;
        ropts.n_slots = 1;
        ropts.use_mmap = false;
        ropts.prefix_cache = false;
        REQUIRE(be_reset.Load(ropts).ok());

        GenerateRequest r1;
        r1.prompt = {1, 5, 6, 7};
        r1.max_new_tokens = 2;
        r1.sampling.temperature = 0.0F;
        REQUIRE(be_reset.Generate(r1, {}).status.ok());

        GenerateRequest r2;
        r2.prompt = {1, 2};
        r2.max_new_tokens = 1;
        r2.reset_context = true;
        r2.sampling.temperature = 0.0F;
        REQUIRE(be_reset.Generate(r2, {}).status.ok());

        const auto rev = kv_tel_reset->Drain();
        bool saw_context_reset = false;
        for (const auto& ev : rev) {
            if (ev.type != "kv.evicted") continue;
            const auto* reason = ev.Find("reason");
            if (reason != nullptr && std::get<std::string>(*reason) == "context_reset") {
                saw_context_reset = true;
            }
        }
        CHECK(saw_context_reset);
    }
}

TEST_CASE("wave15g (1): BackendModel observed_footprint and save_slot/restore_slot invalid-arg checks") {
    TempDir tmp;
    const auto gguf = WriteSyntheticGlm4MoeGguf(tmp, "glm4moe_adapter.gguf", /*mark_had32_metadata=*/false);

    si::LlamaCppBackendOptions bopts;
    bopts.model_dirs = {PathToUtf8(tmp.path())};
    bopts.context_length = 64;
    bopts.batch_size = 16;
    bopts.ubatch_size = 16;
    bopts.threads = 2;
    bopts.slots = 2;
    bopts.use_mmap = false;
    bopts.enable_fused_q4_cpu_moe_swiglu = true;
    bopts.cpu_moe_down_encoding = "already_had32_rotated";

    auto backend = si::make_llamacpp_backend(bopts);
    REQUIRE(backend != nullptr);
    si::ModelLoadOptions mlo;
    mlo.model = "glm4moe_adapter.gguf";
    auto loaded = backend->load_model(mlo);
    REQUIRE(loaded.ok());
    auto model = loaded.value();

    const auto fp = model->observed_footprint();
    REQUIRE(fp.has_value());
    CHECK(fp->ram_weights_bytes > 0u);
    CHECK(fp->ram_kv_cache_bytes > 0u);
    CHECK(fp->ram_workspace_bytes > 0u);

    const std::string root = PathToUtf8(tmp.path());
    CHECK_FALSE(model->save_slot(0, root, "../escape.slot").ok());
    const auto missing = model->restore_slot(0, root, "does_not_exist.slot");
    CHECK_FALSE(missing.ok());
    CHECK(missing.code() == si::ErrorCode::not_found);
    REQUIRE(model->save_slot(0, root, "s0.slot").ok());
    REQUIRE(model->restore_slot(0, root, "s0.slot").ok());

    const auto rt = backend->runtime_status();
    REQUIRE(rt.has_value());
    REQUIRE(rt->diagnostics.has_value());
    const auto* moe_diag = rt->diagnostics->find("fused_q4_cpu_moe_swiglu");
    REQUIRE(moe_diag != nullptr);
    REQUIRE(moe_diag->is_object());
    const auto* had32_v = moe_diag->as_object().find("down_had32");
    const auto* enc_v = moe_diag->as_object().find("down_encoding");
    const auto* bytes_v = moe_diag->as_object().find("resident_bytes");
    REQUIRE(had32_v != nullptr);
    REQUIRE(enc_v != nullptr);
    REQUIRE(bytes_v != nullptr);
    CHECK(had32_v->as_bool() == true);
    CHECK(enc_v->as_string() == "already_had32_rotated");
    CHECK(bytes_v->as_int() > 0);
}

TEST_CASE("wave15i SI-04: SaveSlot/RestoreSlot/ShiftSlot enforce max_pending_requests in single-slot queue") {
    TempDir tmp;
    const auto gguf = WriteSyntheticGlm4MoeGguf(tmp, "glm4moe_si04.gguf", /*mark_had32_metadata=*/false);

    LlamaCppBackend be;
    LoadOptions lo;
    lo.model_path = PathToUtf8(gguf);
    lo.n_ctx = 64;
    lo.n_batch = 16;
    lo.n_ubatch = 16;
    lo.n_threads = 2;
    lo.n_slots = 1;  // !batch_worker_running single-slot branch!
    lo.use_mmap = false;
    lo.max_pending_requests = 1;
    REQUIRE(be.Load(lo).ok());

    std::mutex mu;
    std::condition_variable cv;
    bool in_cb = false;
    bool release_cb = false;

    std::thread holder([&] {
        GenerateRequest req;
        req.prompt = {1, 2};
        req.max_new_tokens = 2;
        req.sampling.temperature = 0.0F;
        (void)be.Generate(req, [&](const TokenEvent&) {
            std::unique_lock<std::mutex> lk(mu);
            in_cb = true;
            cv.notify_all();
            cv.wait(lk, [&] { return release_cb; });
            return true;
        });
    });

    {
        std::unique_lock<std::mutex> lk(mu);
        REQUIRE(cv.wait_for(lk, std::chrono::seconds(5), [&] { return in_cb; }));
    }

    std::thread waiter([&] {
        GenerateRequest req;
        req.prompt = {1, 3};
        req.max_new_tokens = 1;
        req.sampling.temperature = 0.0F;
        (void)be.Generate(req, {});
    });

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (be.GetQueueStats().pending_requests < 1u && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::yield();
    }
    REQUIRE(be.GetQueueStats().pending_requests >= 1u);

    const std::string root = PathToUtf8(tmp.path());
    CHECK(be.SaveSlot(0, root, "s.slot").code == ErrorCode::kOverloaded);
    CHECK(be.RestoreSlot(0, root, "s.slot").code == ErrorCode::kOverloaded);
    CHECK(be.ShiftSlot(0, 0, 1).code == ErrorCode::kOverloaded);

    {
        std::lock_guard<std::mutex> lk(mu);
        release_cb = true;
    }
    cv.notify_all();
    holder.join();
    waiter.join();
}

namespace {

std::filesystem::path WriteSyntheticDenseLlamaGguf(const TempDir& dir, const std::string& filename) {
    constexpr std::uint64_t kAlign = 32u;
    constexpr std::uint64_t kDim = 64u;
    constexpr std::uint64_t kFfn = 128u;
    constexpr std::uint64_t kVocab = 320u;

    std::vector<std::string> tokens;
    std::vector<std::int32_t> types;
    tokens.reserve(kVocab);
    types.reserve(kVocab);
    tokens.emplace_back("<unk>"); types.push_back(2);
    tokens.emplace_back("<s>");   types.push_back(3);
    tokens.emplace_back("</s>");  types.push_back(3);
    for (int i = 0; i < 256; ++i) {
        char buf[16];
        std::snprintf(buf, sizeof(buf), "<0x%02X>", i);
        tokens.emplace_back(buf);
        types.push_back(6);
    }
    for (int i = 32; i < 93; ++i) {
        tokens.emplace_back(1, static_cast<char>(i));
        types.push_back(1);
    }
    std::vector<float> scores(kVocab, 0.0F);

    std::vector<TensorSpec> tensors = {
        {"token_embd.weight", {kDim, kVocab}, 0u},
        {"output_norm.weight", {kDim}, 0u},
        {"output.weight", {kDim, kVocab}, 0u},
        {"blk.0.attn_norm.weight", {kDim}, 0u},
        {"blk.0.attn_q.weight", {kDim, kDim}, 0u},
        {"blk.0.attn_k.weight", {kDim, kDim}, 0u},
        {"blk.0.attn_v.weight", {kDim, kDim}, 0u},
        {"blk.0.attn_output.weight", {kDim, kDim}, 0u},
        {"blk.0.ffn_norm.weight", {kDim}, 0u},
        {"blk.0.ffn_gate.weight", {kDim, kFfn}, 0u},
        {"blk.0.ffn_down.weight", {kFfn, kDim}, 0u},
        {"blk.0.ffn_up.weight", {kDim, kFfn}, 0u},
    };

    std::vector<std::uint8_t> hdr;
    hdr.reserve(16384);
    hdr.push_back('G'); hdr.push_back('G'); hdr.push_back('U'); hdr.push_back('F');
    PushU32(hdr, 3u);
    PushU64(hdr, static_cast<std::uint64_t>(tensors.size()));
    PushU64(hdr, 20u);

    KvStr(hdr, "general.architecture", "llama");
    KvStr(hdr, "general.name", "si05 dense llama");
    KvU32(hdr, "general.alignment", static_cast<std::uint32_t>(kAlign));
    KvU32(hdr, "general.file_type", 0u);
    KvU32(hdr, "llama.context_length", 128u);
    KvU32(hdr, "llama.embedding_length", static_cast<std::uint32_t>(kDim));
    KvU32(hdr, "llama.block_count", 1u);
    KvU32(hdr, "llama.feed_forward_length", static_cast<std::uint32_t>(kFfn));
    KvU32(hdr, "llama.attention.head_count", 4u);
    KvU32(hdr, "llama.attention.head_count_kv", 4u);
    KvF32(hdr, "llama.attention.layer_norm_rms_epsilon", 1.0e-5F);
    KvF32(hdr, "llama.rope.freq_base", 10000.0F);
    KvU32(hdr, "llama.rope.dimension_count", 16u);
    KvStr(hdr, "tokenizer.ggml.model", "llama");
    KvStrArr(hdr, "tokenizer.ggml.tokens", tokens);
    KvF32Arr(hdr, "tokenizer.ggml.scores", scores);
    KvI32Arr(hdr, "tokenizer.ggml.token_type", types);
    KvU32(hdr, "tokenizer.ggml.bos_token_id", 1u);
    KvU32(hdr, "tokenizer.ggml.eos_token_id", 2u);
    KvU32(hdr, "tokenizer.ggml.unknown_token_id", 0u);

    std::uint64_t offset = 0u;
    std::vector<std::uint64_t> sizes;
    for (const auto& t : tensors) {
        std::uint64_t elems = 1u;
        for (std::uint64_t d : t.shape) elems *= d;
        const std::uint64_t bytes = elems * sizeof(float);
        sizes.push_back(bytes);
        PushStr(hdr, t.name);
        PushU32(hdr, static_cast<std::uint32_t>(t.shape.size()));
        for (std::uint64_t d : t.shape) PushU64(hdr, d);
        PushU32(hdr, t.ggml_type);
        PushU64(hdr, offset);
        offset = (offset + bytes + kAlign - 1u) & ~(kAlign - 1u);
    }
    while ((hdr.size() % kAlign) != 0u) hdr.push_back(0u);

    const auto out_path = dir.file(filename);
    std::ofstream ofs(out_path, std::ios::binary);
    REQUIRE(ofs.is_open());
    ofs.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
    std::vector<float> buf;
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        const std::size_t elems = static_cast<std::size_t>(sizes[i] / sizeof(float));
        const bool is_norm = tensors[i].name.find("norm") != std::string::npos;
        buf.assign(elems, is_norm ? 1.0F : 0.01F);
        ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(sizes[i]));
        const std::uint64_t pad = ((sizes[i] + kAlign - 1u) & ~(kAlign - 1u)) - sizes[i];
        if (pad > 0u) {
            const std::vector<char> z(static_cast<std::size_t>(pad), 0);
            ofs.write(z.data(), static_cast<std::streamsize>(pad));
        }
    }
    ofs.close();
    return out_path;
}

}  // namespace

TEST_CASE("wave15i SI-05: failed MoE load and mixed MoE/non-MoE unload reset moe_routing_telemetry") {
    TempDir tmp;
    const auto gguf_moe = WriteSyntheticGlm4MoeGguf(tmp, "si05_moe.gguf", /*mark_had32_metadata=*/false);
    const auto gguf_dense = WriteSyntheticDenseLlamaGguf(tmp, "si05_dense.gguf");
    const auto gguf_corrupt = tmp.file("si05_corrupt.gguf");
    {
        std::ofstream bad(gguf_corrupt, std::ios::binary);
        const std::string garbage(64u, 'X');
        bad.write(garbage.data(), static_cast<std::streamsize>(garbage.size()));
    }

    // 1. Failed MoE load followed by valid non-MoE model on the same backend:
    //    diagnostics MUST be present and moe_routing_telemetry MUST be absent.
    {
        si::LlamaCppBackendOptions bopts;
        bopts.model_dirs = {PathToUtf8(tmp.path())};
        bopts.context_length = 64;
        bopts.batch_size = 16;
        bopts.ubatch_size = 16;
        bopts.threads = 2;
        bopts.slots = 1;
        bopts.use_mmap = false;
        bopts.enable_fused_q4_cpu_moe_swiglu = true;
        auto backend = si::make_llamacpp_backend(bopts);
        REQUIRE(backend != nullptr);

        si::ModelLoadOptions bad;
        bad.model = "si05_corrupt.gguf";
        CHECK_FALSE(backend->load_model(bad).ok());

        si::ModelLoadOptions dense_opt;
        dense_opt.model = "si05_dense.gguf";
        auto dense_res = backend->load_model(dense_opt);
        REQUIRE_MESSAGE(dense_res.ok(), dense_res.status().message());
        auto dense_model = std::move(dense_res.value());
        (void)dense_model;

        const auto rt = backend->runtime_status();
        REQUIRE(rt.has_value());
        REQUIRE(rt->diagnostics.has_value());
        CHECK(rt->diagnostics->find("moe_routing_telemetry") == nullptr);
    }

    // 2. True mixed residency: load MoE + non-MoE simultaneously, verify active,
    //    then unload ONLY MoE while non-MoE remains loaded; diagnostics MUST stay
    //    present and moe_routing_telemetry MUST be cleared.
    {
        si::LlamaCppBackendOptions bopts;
        bopts.model_dirs = {PathToUtf8(tmp.path())};
        bopts.context_length = 64;
        bopts.batch_size = 16;
        bopts.ubatch_size = 16;
        bopts.threads = 2;
        bopts.slots = 1;
        bopts.use_mmap = false;
        bopts.enable_fused_q4_cpu_moe_swiglu = true;
        bopts.cpu_moe_down_encoding = "already_had32_rotated";
        auto backend = si::make_llamacpp_backend(bopts);
        REQUIRE(backend != nullptr);

        si::ModelLoadOptions dense_opt;
        dense_opt.model = "si05_dense.gguf";
        auto dense_res = backend->load_model(dense_opt);
        REQUIRE_MESSAGE(dense_res.ok(), dense_res.status().message());
        auto dense_model = std::move(dense_res.value());
        (void)dense_model;
        {
            const auto rt0 = backend->runtime_status();
            REQUIRE(rt0.has_value());
            REQUIRE(rt0->diagnostics.has_value());
            CHECK(rt0->diagnostics->find("moe_routing_telemetry") == nullptr);
        }

        {
            si::ModelLoadOptions m1;
            m1.model = "si05_moe.gguf";
            auto loaded1 = backend->load_model(m1);
            REQUIRE_MESSAGE(loaded1.ok(), loaded1.status().message());
            auto moe_model = std::move(loaded1.value());
            const auto rt1 = backend->runtime_status();
            REQUIRE(rt1.has_value());
            REQUIRE(rt1->diagnostics.has_value());
            const auto* tel = rt1->diagnostics->find("moe_routing_telemetry");
            REQUIRE(tel != nullptr);
            CHECK(tel->as_object().find("offload_active")->as_bool() == true);
        }
        // Only moe_model left scope; dense_model is STILL loaded.
        const auto rt2 = backend->runtime_status();
        REQUIRE(rt2.has_value());
        REQUIRE(rt2->diagnostics.has_value());
        CHECK(rt2->diagnostics->find("moe_routing_telemetry") == nullptr);
    }
}
