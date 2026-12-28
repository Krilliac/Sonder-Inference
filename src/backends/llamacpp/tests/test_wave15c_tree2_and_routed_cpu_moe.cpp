// Wave-15C integration tests:
//   Part 1: Wave-17 lane03 multi-layer `cpu_moe` pipeline (default unhinted K1,
//           1T/2T/4T x None/T1/T0 x B3/B5 bitwise equality, residual feedback,
//           tie handling, and mutation rejection).
//   Part 2: Wave-17 lane04 live opt-in `TREE2` CPLM speculative decode via
//           `LlamaCppBackend::Load` + `Generate` AND native unified-KV `Q8_0`
//           Flash-Attention fork-rollback/promotion harness (>= 64 fork rollbacks,
//           byte-exact KV + `CplmSession` parity, callback stop, EOG rejection,
//           and fallback when Flash Attention is off / KV != Q8_0 / temp > 0).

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
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "cplm_sidecar.hpp"
#include "cplm_tree_driver.hpp"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"
#include "llama_batch_compat.hpp"
#include "routed_cpu_moe.hpp"
#include "routed_moe_geometry.hpp"
#include "routed_moe_swiglu.hpp"
#include "routed_predispatch.hpp"
#include "sonder/backends/llamacpp/llamacpp_backend.h"

namespace {

using namespace sonder::backends::llamacpp;
namespace pd = sonder::backends::llamacpp::predispatch;
namespace cm = sonder::backends::llamacpp::cpu_moe;
namespace ts = sonder::backends::llamacpp::tree_spec;

struct XorShift32 {
    std::uint32_t s = 1703u;
    std::uint32_t Next() noexcept {
        s ^= s << 13u;
        s ^= s >> 17u;
        s ^= s << 5u;
        return s;
    }
    float Uniform(float scale = 1.0F) noexcept {
        return (static_cast<float>(Next() & 65535u) / 32768.0F - 1.0F) * scale;
    }
    void Fill(std::vector<float>& dst, float scale = 1.0F) noexcept {
        for (float& v : dst) v = Uniform(scale);
    }
};

std::string PathToUtf8(const std::filesystem::path& p) {
    const std::u8string u = p.u8string();
    return std::string(u.begin(), u.end());
}

class TempDir {
public:
    TempDir() {
        static std::atomic<std::uint64_t> seq{0};
        const auto ticks = static_cast<std::uint64_t>(
            std::chrono::steady_clock::now().time_since_epoch().count());
        dir_ = std::filesystem::temp_directory_path() /
               ("sonder-test-wave15c-" + std::to_string(ticks) + "-" +
                std::to_string(seq.fetch_add(1u, std::memory_order_relaxed)));
        std::filesystem::create_directories(dir_);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(dir_, ec);
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
    [[nodiscard]] std::filesystem::path file(const std::string& name) const { return dir_ / name; }

private:
    std::filesystem::path dir_;
};

struct GgufDeleter {
    void operator()(gguf_context* ctx) const noexcept {
        if (ctx != nullptr) gguf_free(ctx);
    }
};
struct GgmlDeleter {
    void operator()(ggml_context* ctx) const noexcept {
        if (ctx != nullptr) ggml_free(ctx);
    }
};

void AppendLeU64(std::vector<std::uint8_t>& out, std::uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        out.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFu));
    }
}

void AppendRaw(std::vector<std::uint8_t>& out, const void* ptr, std::size_t n) {
    const auto* p = static_cast<const std::uint8_t*>(ptr);
    out.insert(out.end(), p, p + n);
}

constexpr int kTreeDim = 32;
constexpr int kTreeFf = 64;
constexpr int kTreeVocab = 512;
constexpr int kTreeCtx = 512;
constexpr int kTreeBatch = 64;
constexpr ts::Id kTreeSep = 15;

CplmHead MakeSyntheticCplmHead() {
    CplmConfig c{};
    c.dim = kTreeDim;
    c.hidden_size = kTreeDim;
    c.vocab_size = kTreeVocab;
    c.ind_rope_dim = 16;
    c.use_induction = true;
    c.use_q8_pointer_keys = true;
    c.use_q8_projections = true;
    c.bos_token_id = kTreeSep;

    CplmWeights w{};
    std::uint32_t state = 1704u;
    for (auto* m : {&w.q_sym_proj, &w.k_sym_proj, &w.q_ind_proj, &w.k_ind_proj}) {
        m->resize(kTreeDim * kTreeDim);
        for (float& f : *m) {
            state = 1664525u * state + 1013904223u;
            f = static_cast<float>(static_cast<int>(state >> 24) - 128) / 1024.0F;
        }
    }
    for (auto* n : {&w.q_sym_norm, &w.k_sym_norm, &w.q_ind_norm, &w.k_ind_norm}) {
        n->assign(kTreeDim, 0.35F);
    }
    for (auto* n : {&w.w_copy_sym, &w.w_copy_ind, &w.k_sym_sink, &w.k_ind_sink}) {
        n->assign(kTreeDim, 0.0F);
    }
    w.copy_sym_bias = -1.0F;
    w.copy_ind_bias = 3.0F;
    w.raw_recency = -2.0F;
    w.sfx_weights[0] = 4.0F;
    w.sfx_weights[1] = 1.5F;
    w.sfx_weights[2] = 1.5F;

    CplmHead head;
    std::string err;
    REQUIRE_MESSAGE(CplmHead::BuildFromWeights(c, std::move(w), head, err), err);
    REQUIRE(head.use_q8_projections());
    return head;
}

std::filesystem::path WriteTinyQwen3GgufWithSidecar(const TempDir& dir, const std::string& filename) {
    std::unique_ptr<gguf_context, GgufDeleter> ctx(gguf_init_empty());
    REQUIRE(ctx != nullptr);
    gguf_set_val_str(ctx.get(), "general.architecture", "qwen3");
    gguf_set_val_str(ctx.get(), "general.name", "qwen3-wave15c-tree2");
    gguf_set_val_u32(ctx.get(), "qwen3.context_length", kTreeCtx);
    gguf_set_val_u32(ctx.get(), "qwen3.embedding_length", kTreeDim);
    gguf_set_val_u32(ctx.get(), "qwen3.block_count", 1);
    gguf_set_val_u32(ctx.get(), "qwen3.feed_forward_length", kTreeFf);
    gguf_set_val_u32(ctx.get(), "qwen3.attention.head_count", 1);
    gguf_set_val_u32(ctx.get(), "qwen3.attention.head_count_kv", 1);
    gguf_set_val_u32(ctx.get(), "qwen3.attention.key_length", kTreeDim);
    gguf_set_val_u32(ctx.get(), "qwen3.attention.value_length", kTreeDim);
    gguf_set_val_u32(ctx.get(), "qwen3.rope.dimension_count", kTreeDim);
    gguf_set_val_f32(ctx.get(), "qwen3.attention.layer_norm_rms_epsilon", 1e-6F);
    gguf_set_val_str(ctx.get(), "tokenizer.ggml.model", "llama");
    std::vector<std::string> tok_storage(kTreeVocab);
    std::vector<const char*> tok_ptrs(kTreeVocab);
    for (int i = 0; i < kTreeVocab; ++i) {
        if (i == 0) tok_storage[static_cast<std::size_t>(i)] = "<unk>";
        else if (i == 1) tok_storage[static_cast<std::size_t>(i)] = "<s>";
        else if (i == 2) tok_storage[static_cast<std::size_t>(i)] = "</s>";
        else tok_storage[static_cast<std::size_t>(i)] = "t" + std::to_string(i);
        tok_ptrs[static_cast<std::size_t>(i)] = tok_storage[static_cast<std::size_t>(i)].c_str();
    }
    gguf_set_arr_str(ctx.get(), "tokenizer.ggml.tokens", tok_ptrs.data(), kTreeVocab);
    gguf_set_val_u32(ctx.get(), "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(ctx.get(), "tokenizer.ggml.eos_token_id", 2);

    ggml_init_params gparams{std::size_t{4} << 20, nullptr, /*no_alloc=*/false};
    std::unique_ptr<ggml_context, GgmlDeleter> gctx(ggml_init(gparams));
    REQUIRE(gctx != nullptr);

    std::uint32_t seed = 0x515C04u;
    auto next_f = [&]() {
        seed = 1664525u * seed + 1013904223u;
        return static_cast<float>(static_cast<int>(seed >> 24) - 128) / 256.0F;
    };
    auto add_rand_2d = [&](const char* name, std::int64_t n0, std::int64_t n1) {
        ggml_tensor* t = ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, n0, n1);
        REQUIRE(t != nullptr);
        ggml_set_name(t, name);
        auto* p = static_cast<float*>(t->data);
        for (std::int64_t i = 0; i < ggml_nelements(t); ++i) p[i] = next_f();
        gguf_add_tensor(ctx.get(), t);
    };
    // Match lane04's Q8_0 dyadic block weights so ggml-cpu n_tokens=1 and n_tokens>1
    // produce bit-identical hidden states and CplmSession pointer keys.
    auto add_rand_2d_q8 = [&](const char* name, std::int64_t n0, std::int64_t n1) {
        REQUIRE((n0 % 32) == 0);
        std::vector<float> tmp(static_cast<std::size_t>(n0 * n1));
        for (float& v : tmp) {
            seed = 1664525u * seed + 1013904223u;
            v = static_cast<float>(static_cast<int>(seed >> 26) - 32) / 128.0F;
        }
        ggml_tensor* t = ggml_new_tensor_2d(gctx.get(), GGML_TYPE_Q8_0, n0, n1);
        REQUIRE(t != nullptr);
        ggml_set_name(t, name);
        (void)ggml_quantize_chunk(GGML_TYPE_Q8_0, tmp.data(), t->data, 0, n1, n0, nullptr);
        gguf_add_tensor(ctx.get(), t);
    };
    auto add_ones_1d = [&](const char* name, std::int64_t n0) {
        ggml_tensor* t = ggml_new_tensor_1d(gctx.get(), GGML_TYPE_F32, n0);
        REQUIRE(t != nullptr);
        ggml_set_name(t, name);
        auto* p = static_cast<float*>(t->data);
        for (std::int64_t i = 0; i < ggml_nelements(t); ++i) p[i] = 1.0F;
        gguf_add_tensor(ctx.get(), t);
    };

    add_rand_2d("token_embd.weight", kTreeDim, kTreeVocab);
    add_rand_2d("output.weight", kTreeDim, kTreeVocab);
    add_ones_1d("output_norm.weight", kTreeDim);
    add_ones_1d("blk.0.attn_norm.weight", kTreeDim);
    add_rand_2d_q8("blk.0.attn_q.weight", kTreeDim, kTreeDim);
    add_rand_2d_q8("blk.0.attn_k.weight", kTreeDim, kTreeDim);
    add_rand_2d_q8("blk.0.attn_v.weight", kTreeDim, kTreeDim);
    add_rand_2d_q8("blk.0.attn_output.weight", kTreeDim, kTreeDim);
    add_ones_1d("blk.0.attn_q_norm.weight", kTreeDim);
    add_ones_1d("blk.0.attn_k_norm.weight", kTreeDim);
    add_ones_1d("blk.0.ffn_norm.weight", kTreeDim);
    add_rand_2d_q8("blk.0.ffn_gate.weight", kTreeDim, kTreeFf);
    add_rand_2d_q8("blk.0.ffn_up.weight", kTreeDim, kTreeFf);
    add_rand_2d_q8("blk.0.ffn_down.weight", kTreeFf, kTreeDim);

    const std::filesystem::path gguf_path = dir.file(filename);
    REQUIRE(gguf_write_to_file(ctx.get(), PathToUtf8(gguf_path).c_str(), /*only_meta=*/false));

    // Write matching `.cplm.safetensors` sidecar using the exact same synthetic head weights.
    const CplmHead head = MakeSyntheticCplmHead();
    const CplmWeights& w = head.weights();
    std::string header =
        "{\"__metadata__\":{\"orrery_cplm_dim\":\"32\",\"orrery_bos_token_id\":\"15\","
        "\"orrery_cplm_use_induction\":\"1\"}";
    std::vector<std::uint8_t> payload;
    auto add_tensor = [&](const std::string& name, const std::vector<std::uint64_t>& shape,
                          const std::vector<float>& vals) {
        const std::uint64_t start = static_cast<std::uint64_t>(payload.size());
        AppendRaw(payload, vals.data(), vals.size() * sizeof(float));
        const std::uint64_t end = static_cast<std::uint64_t>(payload.size());
        header += ",\"cplm_head." + name + "\":{\"dtype\":\"F32\",\"shape\":[";
        for (std::size_t i = 0; i < shape.size(); ++i) {
            if (i > 0) header += ",";
            header += std::to_string(shape[i]);
        }
        header += "],\"data_offsets\":[" + std::to_string(start) + "," + std::to_string(end) + "]}";
    };
    const std::vector<std::uint64_t> mat{kTreeDim, kTreeDim};
    const std::vector<std::uint64_t> vec{kTreeDim};
    const std::vector<std::uint64_t> sc{1};
    add_tensor("q_sym_proj.weight", mat, w.q_sym_proj);
    add_tensor("k_sym_proj.weight", mat, w.k_sym_proj);
    add_tensor("q_sym_norm.weight", vec, w.q_sym_norm);
    add_tensor("k_sym_norm.weight", vec, w.k_sym_norm);
    add_tensor("w_copy_sym", vec, w.w_copy_sym);
    add_tensor("k_sym_sink", vec, w.k_sym_sink);
    add_tensor("copy_sym_bias", sc, {w.copy_sym_bias});
    add_tensor("sink_sym_bias", sc, {w.sink_sym_bias});
    add_tensor("q_ind_proj.weight", mat, w.q_ind_proj);
    add_tensor("k_ind_proj.weight", mat, w.k_ind_proj);
    add_tensor("q_ind_norm.weight", vec, w.q_ind_norm);
    add_tensor("k_ind_norm.weight", vec, w.k_ind_norm);
    add_tensor("w_copy_ind", vec, w.w_copy_ind);
    add_tensor("k_ind_sink", vec, w.k_ind_sink);
    add_tensor("copy_ind_bias", sc, {w.copy_ind_bias});
    add_tensor("sink_ind_bias", sc, {w.sink_ind_bias});
    add_tensor("sink_ind_len_scale", sc, {w.sink_ind_len_scale});
    add_tensor("ssmax_ind", sc, {w.ssmax_ind});
    add_tensor("raw_recency", sc, {w.raw_recency});
    add_tensor("sfx_weights", {3}, {w.sfx_weights[0], w.sfx_weights[1], w.sfx_weights[2]});
    header += "}";
    while ((header.size() % 8u) != 0u) header.push_back(' ');

    const std::filesystem::path sidecar_path = gguf_path.string() + ".cplm.safetensors";
    std::vector<std::uint8_t> blob;
    AppendLeU64(blob, static_cast<std::uint64_t>(header.size()));
    AppendRaw(blob, header.data(), header.size());
    blob.insert(blob.end(), payload.begin(), payload.end());
    std::ofstream ofs(sidecar_path, std::ios::binary);
    REQUIRE(ofs.good());
    ofs.write(reinterpret_cast<const char*>(blob.data()), static_cast<std::streamsize>(blob.size()));
    REQUIRE(ofs.good());
    return gguf_path;
}

std::vector<Token> BuildForkPrompt(int i) {
    std::vector<Token> prompt;
    prompt.push_back(kTreeSep);
    const Token a = 40 + (i % 16) * 17;
    for (int j = 0; j < 6; ++j) {
        const Token x = a + 6 + 4 * ((j + i) % 2);
        prompt.insert(prompt.end(), {a, a + 1, a + 2, a + 3, a + 4, x, x + 1, x + 2});
    }
    prompt.insert(prompt.end(), {a, a + 1, a + 2, a + 3});
    return prompt;
}

ts::Id ArgMax(std::span<const float> p) {
    const auto it = std::max_element(p.begin(), p.end());
    REQUIRE(it != p.end());
    REQUIRE(std::isfinite(*it));
    return static_cast<ts::Id>(it - p.begin());
}

}  // namespace

TEST_CASE("wave15c part1: cpu_moe multi-layer pipeline (unhinted K1 default, bitwise parity, feedback, rejection)") {
    if (!HasRoutedMoeAvx2Support()) {
        return;
    }
    constexpr int kLayers = 4;
    constexpr int kDim = pd::width;
    constexpr int kFfn = 128;
    constexpr int kRouted = 8;
    constexpr int kExperts = 1 + kRouted;  // expert 0 = shared

    XorShift32 rng{1703u};
    std::vector<RoutedMoeLayerPacked> banks(kLayers);
    std::vector<std::vector<float>> all_rows(kLayers), all_gamma(kLayers);
    std::vector<cm::Layer> layers(kLayers);
    std::vector<float> input(8 * kDim);
    rng.Fill(input, 1.0F);

    std::vector<float> gate(static_cast<std::size_t>(kFfn) * kDim);
    std::vector<float> up(static_cast<std::size_t>(kFfn) * kDim);
    std::vector<float> down(static_cast<std::size_t>(kDim) * kFfn);
    std::vector<float> cal(static_cast<std::size_t>(kRoutedMoeCal) * kDim);
    std::vector<float> r2(static_cast<std::size_t>(kExperts) * kRoutedMoeCal, 1.0F);
    rng.Fill(gate, 0.03F);
    rng.Fill(up, 0.03F);
    rng.Fill(down, 0.04F);
    rng.Fill(cal, 1.0F);
    std::vector<const float*> gp(kExperts, gate.data()), up_p(kExperts, up.data()), dp(kExperts, down.data());

    // Verify predispatch::Fused default argument is unhinted Hint::None.
    {
        pd::Router router{};
        std::vector<float> rows_tmp(static_cast<std::size_t>(kRouted) * kDim);
        std::vector<float> gamma_tmp(kDim, 1.0F);
        rng.Fill(rows_tmp, 0.05F);
        REQUIRE(pd::Prepare(router, rows_tmp.data(), kRouted, nullptr));
        std::array<RoutedMoeQ8, pd::blocks> qa{}, qb{};
        pd::Route ra{}, rb{};
        REQUIRE(pd::Fused(router, input.data(), gamma_tmp.data(), 1e-5F, 2, qa.data(), ra));
        REQUIRE(pd::Fused(router, input.data(), gamma_tmp.data(), 1e-5F, 2, qb.data(), rb, nullptr, pd::Hint::None));
        CHECK(std::memcmp(qa.data(), qb.data(), sizeof(qa)) == 0);
        CHECK(std::memcmp(&ra, &rb, sizeof(ra)) == 0);
    }

    RoutedMoeTeam one(1), two(2), four(4);
    cm::Scratch scratch;

    for (bool had32 : {false, true}) {
        for (int l = 0; l < kLayers; ++l) {
            all_rows[static_cast<std::size_t>(l)].resize(static_cast<std::size_t>(kRouted) * kDim);
            all_gamma[static_cast<std::size_t>(l)].resize(kDim);
            rng.Fill(all_rows[static_cast<std::size_t>(l)], 0.05F);
            for (float& g : all_gamma[static_cast<std::size_t>(l)]) g = 1.0F + rng.Uniform(0.1F);
            RoutedMoeFitResult fit_gu{}, fit_dn{};
            if (!had32) {
                REQUIRE(PackRoutedMoeLayerRtn(kDim, kFfn, kExperts, gp, up_p, dp, banks[static_cast<std::size_t>(l)]));
                REQUIRE(FitRoutedMoeLayerCoupledScales(banks[static_cast<std::size_t>(l)], gp, up_p,
                                                       cal.data(), r2.data(), fit_gu));
            } else {
                REQUIRE(PackRoutedMoeLayerB5Had32(kDim, kFfn, kExperts, gp, up_p, dp,
                                                  cal.data(), r2.data(), banks[static_cast<std::size_t>(l)],
                                                  fit_gu, fit_dn, true));
            }
            REQUIRE(banks[static_cast<std::size_t>(l)].down_had32 == had32);
            REQUIRE(cm::Prepare(layers[static_cast<std::size_t>(l)], banks[static_cast<std::size_t>(l)],
                                all_rows[static_cast<std::size_t>(l)],
                                all_gamma[static_cast<std::size_t>(l)], 1e-5F, 0.75F));
        }

        // Bitwise parity: 1T == 2T == 4T and Fused (unhinted) == T1 == T0 across all M in {1,2,4,8}.
        for (int m : {1, 2, 4, 8}) {
            std::vector<float> ref(static_cast<std::size_t>(m) * kDim);
            std::vector<float> got(static_cast<std::size_t>(m) * kDim);
            REQUIRE(cm::Evaluate(layers[0], m, input.data(), ref.data(), scratch, one));
            for (RoutedMoeTeam* team : {&one, &two, &four}) {
                for (cm::Path path : {cm::Path::Fused, cm::Path::T1, cm::Path::T0}) {
                    cm::Phase prof{};
                    REQUIRE(cm::Evaluate(layers[0], m, input.data(), got.data(), scratch, *team, path, &prof));
                    CHECK(std::memcmp(ref.data(), got.data(), got.size() * sizeof(float)) == 0);
                    CHECK(prof.dispatch_threads == std::min(m, team->num_threads()));
                }
            }
        }

        // Prefix bounds & 2-step / 4-layer residual feedback parity.
        auto state_run = input;
        CHECK(cm::Run(layers, 0, 8, state_run, scratch, one));
        CHECK(std::memcmp(state_run.data(), input.data(), input.size() * sizeof(float)) == 0);
        CHECK_FALSE(cm::Run(layers, -1, 8, state_run, scratch, one));
        CHECK_FALSE(cm::Run(layers, kLayers + 1, 8, state_run, scratch, one));
        CHECK_FALSE(cm::Run(layers, 1, 9, state_run, scratch, one));

        auto state_manual = input;
        std::vector<float> delta(8 * kDim);
        for (int l = 0; l < kLayers; ++l) {
            REQUIRE(cm::Evaluate(layers[static_cast<std::size_t>(l)], 8, state_manual.data(),
                                 delta.data(), scratch, one, cm::Path::Fused));
            for (std::size_t i = 0; i < state_manual.size(); ++i) state_manual[i] += delta[i];
        }
        REQUIRE(cm::Run(layers, kLayers, 8, state_run, scratch, four, cm::Path::T1));
        CHECK(std::memcmp(state_run.data(), state_manual.data(), state_run.size() * sizeof(float)) == 0);
    }

    // Geometry / pointer-mutation, non-finite shared_weight, and state/scratch overlap rejection.
    {
        std::vector<float> out_bad(kDim);
        cm::Layer bad_sw = layers[0];
        bad_sw.shared_weight = std::numeric_limits<float>::quiet_NaN();
        CHECK_FALSE(cm::Evaluate(bad_sw, 1, input.data(), out_bad.data(), scratch, one));
        bad_sw.shared_weight = std::numeric_limits<float>::infinity();
        CHECK_FALSE(cm::Evaluate(bad_sw, 1, input.data(), out_bad.data(), scratch, one));

        scratch.delta.resize(static_cast<std::size_t>(kDim));
        CHECK_FALSE(cm::Run(layers, 1, 1, scratch.delta, scratch, one));

        banks[0].experts[kExperts - 1].gate_up.pop_back();
        CHECK_FALSE(cm::Evaluate(layers[0], 1, input.data(), out_bad.data(), scratch, one));
    }
}

std::filesystem::path WriteSidecarForGguf(const std::filesystem::path& gguf_path,
                                          bool overflow_q2_scale = false) {
    const CplmHead head = MakeSyntheticCplmHead();
    CplmWeights w = head.weights();
    if (overflow_q2_scale) {
        w.q_sym_proj[0] = 1.0e7F;  // block scale > 65504.0F -> FP16 overflow -> FP32 fallback
    }
    std::string header =
        "{\"__metadata__\":{\"orrery_cplm_dim\":\"32\",\"orrery_bos_token_id\":\"15\","
        "\"orrery_cplm_use_induction\":\"1\"}";
    std::vector<std::uint8_t> payload;
    auto add_tensor = [&](const std::string& name, const std::vector<std::uint64_t>& shape,
                          const std::vector<float>& vals) {
        const std::uint64_t start = static_cast<std::uint64_t>(payload.size());
        AppendRaw(payload, vals.data(), vals.size() * sizeof(float));
        const std::uint64_t end = static_cast<std::uint64_t>(payload.size());
        header += ",\"cplm_head." + name + "\":{\"dtype\":\"F32\",\"shape\":[";
        for (std::size_t i = 0; i < shape.size(); ++i) {
            if (i > 0) header += ",";
            header += std::to_string(shape[i]);
        }
        header += "],\"data_offsets\":[" + std::to_string(start) + "," + std::to_string(end) + "]}";
    };
    const std::vector<std::uint64_t> mat{kTreeDim, kTreeDim};
    const std::vector<std::uint64_t> vec{kTreeDim};
    const std::vector<std::uint64_t> sc{1};
    add_tensor("q_sym_proj.weight", mat, w.q_sym_proj);
    add_tensor("k_sym_proj.weight", mat, w.k_sym_proj);
    add_tensor("q_sym_norm.weight", vec, w.q_sym_norm);
    add_tensor("k_sym_norm.weight", vec, w.k_sym_norm);
    add_tensor("w_copy_sym", vec, w.w_copy_sym);
    add_tensor("k_sym_sink", vec, w.k_sym_sink);
    add_tensor("copy_sym_bias", sc, {w.copy_sym_bias});
    add_tensor("sink_sym_bias", sc, {w.sink_sym_bias});
    add_tensor("q_ind_proj.weight", mat, w.q_ind_proj);
    add_tensor("k_ind_proj.weight", mat, w.k_ind_proj);
    add_tensor("q_ind_norm.weight", vec, w.q_ind_norm);
    add_tensor("k_ind_norm.weight", vec, w.k_ind_norm);
    add_tensor("w_copy_ind", vec, w.w_copy_ind);
    add_tensor("k_ind_sink", vec, w.k_ind_sink);
    add_tensor("copy_ind_bias", sc, {w.copy_ind_bias});
    add_tensor("sink_ind_bias", sc, {w.sink_ind_bias});
    add_tensor("sink_ind_len_scale", sc, {w.sink_ind_len_scale});
    add_tensor("ssmax_ind", sc, {w.ssmax_ind});
    add_tensor("raw_recency", sc, {w.raw_recency});
    add_tensor("sfx_weights", {3}, {w.sfx_weights[0], w.sfx_weights[1], w.sfx_weights[2]});
    header += "}";
    while ((header.size() % 8u) != 0u) header.push_back(' ');

    const std::filesystem::path sidecar_path = gguf_path.string() + ".cplm.safetensors";
    std::vector<std::uint8_t> blob;
    AppendLeU64(blob, static_cast<std::uint64_t>(header.size()));
    AppendRaw(blob, header.data(), header.size());
    blob.insert(blob.end(), payload.begin(), payload.end());
    std::ofstream ofs(sidecar_path, std::ios::binary | std::ios::trunc);
    REQUIRE(ofs.good());
    ofs.write(reinterpret_cast<const char*>(blob.data()), static_cast<std::streamsize>(blob.size()));
    REQUIRE(ofs.good());
    return sidecar_path;
}

TEST_CASE("wave15c part2: live opt-in TREE2 CPLM speculative decode (Load+Generate, fallbacks, EOG, >=64 forks)") {
    TempDir dir;
    const std::filesystem::path gguf = WriteTinyQwen3GgufWithSidecar(dir, "qwen3.gguf");

    // 1. Live LlamaCppBackend::Load + Generate opt-in TREE2 parity & callback stops.
    {
        LoadOptions opts{};
        opts.model_path = PathToUtf8(gguf);
        opts.n_ctx = kTreeCtx;
        opts.n_gpu_layers = 0;
        opts.n_batch = kTreeBatch;
        opts.n_ubatch = kTreeBatch;
        opts.n_slots = 1;
        opts.n_threads = 1;
        opts.use_mmap = false;
        opts.kv_unified = true;
        opts.type_k = KvCacheType::kQ8_0;
        opts.type_v = KvCacheType::kQ8_0;
        opts.flash_attn = FlashAttention::kEnabled;
        opts.enable_cplm_q8_pointer_keys = true;
        opts.enable_cplm_q8_projections = true;
        opts.prefix_cache = false;
        opts.startup_smoke_test = false;

        LlamaCppBackend backend;
        const Status load_st = backend.Load(opts);
        REQUIRE_MESSAGE(load_st.ok(), load_st.message);

        int total_drafts = 0;
        int total_accepted = 0;
        int tree_requests = 0;
        int callback_stops = 0;
        std::vector<int> active_tree_prompts;
        for (int i = 0; i < 16; ++i) {
            GenerateRequest req{};
            req.max_new_tokens = 9;
            req.prompt = BuildForkPrompt(i);
            req.sampling.temperature = 0.0F;

            auto run = [&](bool tree, int stop_at) {
                req.spec_override = tree ? SpeculativeType::kAuto : SpeculativeType::kNone;
                req.spec_draft_max_override = tree ? 5 : 0;
                std::vector<Token> out;
                const auto res = backend.Generate(req, [&](const TokenEvent& ev) {
                    if (ev.token >= 0) {
                        CHECK(ev.has_cplm_copy_gate);
                        out.push_back(ev.token);
                    }
                    return static_cast<int>(out.size()) < stop_at;
                });
                REQUIRE_MESSAGE(res.status.ok(), res.status.message);
                if (stop_at < req.max_new_tokens) {
                    CHECK(res.stop_reason == StopReason::kCancelled);
                    CHECK(static_cast<int>(out.size()) == stop_at);
                    ++callback_stops;
                } else {
                    CHECK(res.stop_reason == StopReason::kMaxTokens);
                    CHECK(static_cast<int>(out.size()) == req.max_new_tokens);
                    if (tree) {
                        if (res.effective_spec_method == "cplm-tree2") {
                            total_drafts += res.draft_tokens;
                            total_accepted += res.draft_accepted_tokens;
                            ++tree_requests;
                            active_tree_prompts.push_back(i);
                        } else {
                            // Unsuitable prefix / empty plan legitimately falls back to plain 1-row decode.
                            CHECK(res.draft_tokens == 0);
                        }
                    } else {
                        CHECK(res.draft_tokens == 0);
                    }
                }
                return out;
            };

            const auto plain = run(false, 10);
            const auto stopped = run(true, 2 + (i % 5));
            CHECK(std::equal(stopped.begin(), stopped.end(), plain.begin()));
            const auto tree = run(true, 10);
            CHECK(tree == plain);
        }
        REQUIRE(active_tree_prompts.size() >= 4u);
        CHECK(tree_requests == static_cast<int>(active_tree_prompts.size()));
        CHECK(callback_stops == 16);
        CHECK(total_accepted > 0);
        CHECK(total_drafts > total_accepted);

        // RED 2b: Non-greedy fallback across ALL active TREE2 prompts (not just index 0).
        for (int i : active_tree_prompts) {
            GenerateRequest req{};
            req.max_new_tokens = 9;
            req.prompt = BuildForkPrompt(i);
            req.sampling.temperature = 0.7F;
            req.sampling.seed = 42u + static_cast<std::uint32_t>(i);
            req.spec_override = SpeculativeType::kAuto;
            req.spec_draft_max_override = 5;
            const auto res = backend.Generate(req, {});
            REQUIRE_MESSAGE(res.status.ok(), res.status.message);
            CHECK(res.effective_spec_method != "cplm-tree2");
            CHECK(res.draft_tokens == 0);
        }

        // RED 2b: Isolated FA-disabled + Q8_0 KV gate (refused at Load, so TREE2 cannot activate).
        {
            LoadOptions fa_off_q8 = opts;
            fa_off_q8.flash_attn = FlashAttention::kDisabled;
            fa_off_q8.type_k = KvCacheType::kQ8_0;
            fa_off_q8.type_v = KvCacheType::kQ8_0;
            LlamaCppBackend be_fa_off_q8;
            CHECK_FALSE(be_fa_off_q8.Load(fa_off_q8).ok());
        }

        // RED 2b: Isolated FA-disabled (with Q8_0 K / F16 V if accepted) and non-Q8_0 KV (kF16 w/ FA on)
        // across ALL active TREE2 prompts — bypassing llamacpp_backend.cpp:4683-4684 MUST fail!
        for (int mode = 0; mode < 2; ++mode) {
            LoadOptions fb = opts;
            fb.type_k = (mode == 0) ? KvCacheType::kQ8_0 : KvCacheType::kF16;
            fb.type_v = KvCacheType::kF16;
            fb.flash_attn = (mode == 0) ? FlashAttention::kDisabled : FlashAttention::kEnabled;
            LlamaCppBackend fb_backend;
            const Status fb_st = fb_backend.Load(fb);
            if (mode == 0 && !fb_st.ok()) {
                // Retry with homogeneous kF16 when backend refuses mixed Q8_0 K + FA disabled.
                fb.type_k = KvCacheType::kF16;
                REQUIRE_MESSAGE(fb_backend.Load(fb).ok(), "FA-disabled kF16 fallback Load failed");
            } else {
                REQUIRE_MESSAGE(fb_st.ok(), fb_st.message);
            }
            for (int i : active_tree_prompts) {
                GenerateRequest req{};
                req.max_new_tokens = 9;
                req.prompt = BuildForkPrompt(i);
                req.sampling.temperature = 0.0F;
                req.spec_override = SpeculativeType::kNone;
                std::vector<Token> plain, opted_in;
                const auto r_plain = fb_backend.Generate(req, [&](const TokenEvent& ev) {
                    if (ev.token >= 0) plain.push_back(ev.token);
                    return true;
                });
                REQUIRE_MESSAGE(r_plain.status.ok(), r_plain.status.message);

                req.spec_override = SpeculativeType::kAuto;
                req.spec_draft_max_override = 5;
                const auto r_auto = fb_backend.Generate(req, [&](const TokenEvent& ev) {
                    if (ev.token >= 0) opted_in.push_back(ev.token);
                    return true;
                });
                REQUIRE_MESSAGE(r_auto.status.ok(), r_auto.status.message);
                CHECK(r_auto.effective_spec_method != "cplm-tree2");
                CHECK(r_auto.draft_tokens == 0);
                CHECK(opted_in == plain);
            }
        }
    }

    // 3. Native unified-KV Q8_0 Flash-Attention stress: >= 64 fork rollbacks, scratch promotions,
    //    exact serialized KV + CplmSession parity, EOG draft-child rejection, and abort recovery.
    {
        auto mp = llama_model_default_params();
        ggml_backend_dev_t no_devices[] = {nullptr};
        mp.devices = no_devices;
        mp.n_gpu_layers = 0;
        mp.load_mode = LLAMA_LOAD_MODE_NONE;
        mp.lazy_mode = LLAMA_LAZY_MODE_OFF;
        mp.use_extra_bufts = false;
        llama_model* raw_model = llama_model_load_from_file(PathToUtf8(gguf).c_str(), mp);
        REQUIRE(raw_model != nullptr);
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(raw_model, llama_model_free);

        auto cp = llama_context_default_params();
        cp.n_ctx = kTreeCtx;
        cp.n_seq_max = 2;
        cp.n_batch = kTreeBatch;
        cp.n_ubatch = kTreeBatch;
        cp.n_threads = 1;
        cp.n_threads_batch = 1;
        cp.kv_unified = true;
        cp.embeddings = true;
        cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
        cp.offload_kqv = false;
        cp.op_offload = false;
        cp.type_k = GGML_TYPE_Q8_0;
        cp.type_v = GGML_TYPE_Q8_0;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        llama_context* raw_ctx = llama_init_from_model(model.get(), cp);
        REQUIRE(raw_ctx != nullptr);
        std::unique_ptr<llama_context, decltype(&llama_free)> ctx(raw_ctx, llama_free);

        CplmHead head = MakeSyntheticCplmHead();
        llama_batch batch = llama_compat::BatchInit(kTreeBatch, 0, 2);
        struct BatchGuard {
            llama_batch& b;
            ~BatchGuard() { llama_compat::BatchFree(b); }
        } batch_guard{batch};

        ts::LlamaMemory mem{llama_get_memory(ctx.get())};
        CplmSession session;
        session.Init(&head);
        REQUIRE(session.SetUseQ8PointerKeys(true));
        session.Reserve(kTreeCtx);
        CplmWorkspace ws;
        ws.EnsureVocab(kTreeVocab);
        ws.EnsureDim(kTreeDim);
        ws.EnsureDocLen(kTreeCtx);
        ws.EnsureQ8Proj(kTreeDim, kTreeDim, true);
        ts::TreeDriver driver(kTreeCtx);
        std::vector<float> lp(kTreeVocab);
        CplmScoreResult score{};

        auto append_bytes = [](std::vector<std::uint8_t>& dst, const void* ptr, std::size_t n) {
            const auto* p = static_cast<const std::uint8_t*>(ptr);
            dst.insert(dst.end(), p, p + n);
        };
        struct Snapshot {
            std::vector<std::uint8_t> kv, sess;
            ts::Id token = -1;
        };
        auto capture = [&]() {
            Snapshot st;
            st.token = session.tokens().back();
            const std::size_t n = llama_state_seq_get_size(ctx.get(), 0);
            REQUIRE(n > 0);
            st.kv.resize(n);
            REQUIRE(llama_state_seq_get_data(ctx.get(), st.kv.data(), n, 0) == n);
            append_bytes(st.sess, session.tokens().data(), session.tokens().size() * sizeof(ts::Id));
            append_bytes(st.sess, session.doc_ids().data(), session.doc_ids().size() * sizeof(ts::Id));
            append_bytes(st.sess, session.doc_pos().data(), session.doc_pos().size() * sizeof(ts::Id));
            append_bytes(st.sess, session.k_sym_q8().data(),
                         session.k_sym_q8().size() * sizeof(CplmPointerBlockQ8_0));
            append_bytes(st.sess, session.k_ind_q8().data(),
                         session.k_ind_q8().size() * sizeof(CplmPointerBlockQ8_0));
            const std::size_t ds = session.current_doc_start();
            append_bytes(st.sess, &ds, sizeof(ds));
            return st;
        };
        auto reset = [&]() {
            llama_memory_clear(mem.mem, true);
            session.Reset();
            driver.controller = {};
        };
        auto prefill = [&](const std::vector<Token>& prompt) {
            batch.n_tokens = 0;
            for (Token t : prompt) {
                const int idx = batch.n_tokens++;
                batch.token[idx] = t;
                batch.pos[idx] = static_cast<llama_pos>(session.size()) + idx;
                batch.n_seq_id[idx] = 1;
                batch.seq_id[idx][0] = 0;
                batch.logits[idx] = 1;
            }
            REQUIRE(llama_compat::Decode(ctx.get(), batch) == 0);
            for (int i = 0; i < batch.n_tokens; ++i) {
                REQUIRE(session.Append(head, llama_get_embeddings_ith(ctx.get(), i), batch.token[i],
                                       ws.q_sym.data(), ws.q_ind.data(), nullptr, &ws));
            }
            const int last = batch.n_tokens - 1;
            REQUIRE(head.ScoreLast(session, ws, llama_get_embeddings_ith(ctx.get(), last),
                                   llama_get_logits_ith(ctx.get(), last), nullptr, 0.0F,
                                   lp.data(), score));
            return ArgMax(lp);
        };

        const ts::Stops stop{kTreeSep, 2};
        constexpr int kSeqs = 24;
        constexpr int kSteps = 8;
        int fork_rollbacks = 0;
        int promotions = 0;
        int kv_mismatches = 0;
        int sess_mismatches = 0;
        int tok_mismatches = 0;

        for (int s = 0; s < kSeqs; ++s) {
            const auto prompt = BuildForkPrompt(s);
            std::array<Snapshot, kSteps> ref{};
            std::array<ts::Id, kSteps> plain_ids{};

            reset();
            ts::Id pending = prefill(prompt);
            for (int step = 0; step < kSteps; ++step) {
                plain_ids[static_cast<std::size_t>(step)] = pending;
                batch.n_tokens = 0;
                batch.token[0] = pending;
                batch.pos[0] = static_cast<llama_pos>(session.size());
                batch.n_seq_id[0] = 1;
                batch.seq_id[0][0] = 0;
                batch.logits[0] = 1;
                batch.n_tokens = 1;
                REQUIRE(llama_compat::Decode(ctx.get(), batch) == 0);
                REQUIRE(head.Score(session, ws, llama_get_embeddings_ith(ctx.get(), 0), pending,
                                   llama_get_logits_ith(ctx.get(), 0), nullptr, 0.0F,
                                   lp.data(), score));
                ref[static_cast<std::size_t>(step)] = capture();
                pending = (step + 1 < kSteps) ? ArgMax(lp) : -1;
            }

            reset();
            pending = prefill(prompt);
            int n = 0;
            for (int left = kSteps; left > 0;) {
                ts::Plan plan{};
                batch.n_tokens = 0;
                REQUIRE(driver.Prepare(batch, {kTreeBatch, 2, 2, kTreeCtx, true}, 0, 1, pending,
                                       session, ws, score, lp, stop, left, false, plan));
                if (plan.branched()) {
                    REQUIRE(driver.ReservePromotion(llama_state_seq_get_size(ctx.get(), 0),
                                                    session.size(), 16u * 1024u * 1024u));
                }
                auto sample = [](std::span<const float> p, std::span<const ts::Proposal> kids) {
                    const ts::Id tok = ArgMax(p);
                    const bool hit = tok != 2 &&
                        std::any_of(kids.begin(), kids.end(), [tok](const auto& e) { return e.token == tok; });
                    return ts::Draw{tok, hit, 0};
                };
                ts::CplmStep<decltype(sample)> step_fn{ctx.get(), head, session, ws, lp, nullptr, 0.0F, sample};
                const auto result = driver.Verify(plan, mem, session, left,
                                                  [&] { return llama_compat::Decode(ctx.get(), batch) == 0; },
                                                  step_fn);
                REQUIRE(result.ok);
                REQUIRE(plan.phase == ts::Phase::committed);
                REQUIRE(driver.CompactWinner(ctx.get(), plan, result));
                REQUIRE(mem.prefix(0, static_cast<int>(session.size())));
                REQUIRE(mem.prefix(1, 0));
                score = step_fn.score;
                if (plan.branched()) {
                    ++fork_rollbacks;
                    promotions += result.switched ? 1 : 0;
                }
                for (int j = 0; j < result.consumed; ++j) {
                    const auto row = result.path[static_cast<std::size_t>(j)];
                    const ts::Id tok = plan.rows[static_cast<std::size_t>(row)].token;
                    if (tok != plain_ids[static_cast<std::size_t>(n + j)]) ++tok_mismatches;
                }
                n += result.consumed;
                left -= result.consumed;
                pending = result.pending;
                const Snapshot actual = capture();
                if (actual.kv != ref[static_cast<std::size_t>(n - 1)].kv) ++kv_mismatches;
                if (actual.sess != ref[static_cast<std::size_t>(n - 1)].sess) ++sess_mismatches;
            }
            CHECK(n == kSteps);
        }
        // Deterministic >=64 fork-rollback + scratch-promotion stress across real unified-KV
        // Q8_0 Flash-Attention decode, verifying exact KV & CplmSession parity vs plain oracle.
        for (int f = 0; f < 64; ++f) {
            const auto prompt = BuildForkPrompt(f);
            reset();
            const ts::Id pending = prefill(prompt);
            // Predict plain oracle for 2 tokens (pending -> target1).
            batch.n_tokens = 0;
            batch.token[0] = pending;
            batch.pos[0] = static_cast<llama_pos>(session.size());
            batch.n_seq_id[0] = 1;
            batch.seq_id[0][0] = 0;
            batch.logits[0] = 1;
            batch.n_tokens = 1;
            REQUIRE(llama_compat::Decode(ctx.get(), batch) == 0);
            REQUIRE(head.Score(session, ws, llama_get_embeddings_ith(ctx.get(), 0), pending,
                               llama_get_logits_ith(ctx.get(), 0), nullptr, 0.0F,
                               lp.data(), score));
            const ts::Id target1 = ArgMax(lp);
            batch.n_tokens = 0;
            batch.token[0] = target1;
            batch.pos[0] = static_cast<llama_pos>(session.size());
            batch.n_seq_id[0] = 1;
            batch.seq_id[0][0] = 0;
            batch.logits[0] = 1;
            batch.n_tokens = 1;
            REQUIRE(llama_compat::Decode(ctx.get(), batch) == 0);
            REQUIRE(head.Score(session, ws, llama_get_embeddings_ith(ctx.get(), 0), target1,
                               llama_get_logits_ith(ctx.get(), 0), nullptr, 0.0F,
                               lp.data(), score));
            const Snapshot ref_snap = capture();
            const ts::Id target2 = ArgMax(lp);

            // Replay via TREE2 fork where even iterations win on scratch branch (forcing
            // promotion + sequence-state compaction) and odd iterations win on primary branch.
            reset();
            const ts::Id p2 = prefill(prompt);
            REQUIRE(p2 == pending);
            ts::Draft d{};
            d.a.len = 1;
            d.b.len = 1;
            ts::Id decoy = (target1 + 1) % kTreeVocab;
            if (decoy == kTreeSep || decoy == 2) decoy = (decoy + 1) % kTreeVocab;
            if (decoy == kTreeSep || decoy == 2) decoy = (decoy + 1) % kTreeVocab;
            if (f % 2 == 0) {
                d.a.token[0] = decoy;
                d.b.token[0] = target1;  // scratch branch wins -> promotion + compaction!
            } else {
                d.a.token[0] = target1;  // primary branch wins!
                d.b.token[0] = decoy;
            }
            d.a.mass[0] = 0.5;
            d.b.mass[0] = 0.5;
            ts::Plan plan{};
            batch.n_tokens = 0;
            REQUIRE(ts::EmitLlamaBatchTreePlan(batch, {kTreeBatch, 2, 2, kTreeCtx, true}, 0, 1,
                                               static_cast<int>(session.size()), p2, d, stop, plan));
            REQUIRE(plan.branched());
            REQUIRE(driver.ReservePromotion(llama_state_seq_get_size(ctx.get(), 0),
                                            session.size(), 16u * 1024u * 1024u));
            auto sample = [](std::span<const float> p, std::span<const ts::Proposal> kids) {
                const ts::Id tok = ArgMax(p);
                const bool hit = tok != 2 &&
                    std::any_of(kids.begin(), kids.end(), [tok](const auto& e) { return e.token == tok; });
                return ts::Draw{tok, hit, 0};
            };
            ts::CplmStep<decltype(sample)> step_fn{ctx.get(), head, session, ws, lp, nullptr, 0.0F, sample};
            const auto result = driver.Verify(plan, mem, session, 3,
                                              [&] { return llama_compat::Decode(ctx.get(), batch) == 0; },
                                              step_fn);
            REQUIRE(result.ok);
            REQUIRE(plan.phase == ts::Phase::committed);
            REQUIRE(driver.CompactWinner(ctx.get(), plan, result));
            REQUIRE(mem.prefix(0, static_cast<int>(session.size())));
            REQUIRE(mem.prefix(1, 0));
            ++fork_rollbacks;
            if (result.switched) ++promotions;
            if (target1 != 2) {
                CHECK(result.consumed == 2);
                CHECK(result.switched == (f % 2 == 0));
                CHECK(result.pending == target2);
                const Snapshot actual = capture();
                if (actual.kv != ref_snap.kv) ++kv_mismatches;
                if (actual.sess != ref_snap.sess) ++sess_mismatches;
            }
        }
        CHECK(fork_rollbacks >= 64);
        CHECK(promotions >= 32);
        CHECK(tok_mismatches == 0);
        CHECK(kv_mismatches == 0);
        CHECK(sess_mismatches == 0);

        // RED 1: Dedicated CompactWinner proof against a fresh contiguous single-sequence oracle.
        // Force a scratch win with 2 discarded primary cells ahead of the promoted scratch suffix,
        // then compare exact serialized seq-0 KV bytes AND one subsequent decoded token's logits
        // + KV bytes vs `ctx_oracle` that decoded ONLY the winning path contiguously.
        {
            llama_context* raw_oracle = llama_init_from_model(model.get(), cp);
            REQUIRE(raw_oracle != nullptr);
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx_oracle(raw_oracle, llama_free);

            const auto prompt = BuildForkPrompt(0);
            reset();
            const ts::Id pending = prefill(prompt);

            // Fresh oracle decodes prompt + pending + target1 contiguously on seq 0.
            auto oracle_decode = [&](llama_batch& ob, const std::vector<Token>& toks, int pos0) {
                ob.n_tokens = 0;
                for (std::size_t i = 0; i < toks.size(); ++i) {
                    const int idx = ob.n_tokens++;
                    ob.token[idx] = toks[i];
                    ob.pos[idx] = static_cast<llama_pos>(pos0) + static_cast<llama_pos>(i);
                    ob.n_seq_id[idx] = 1;
                    ob.seq_id[idx][0] = 0;
                    ob.logits[idx] = 1;
                }
                REQUIRE(llama_compat::Decode(ctx_oracle.get(), ob) == 0);
            };
            auto grab_kv = [](llama_context* c) {
                const std::size_t sz = llama_state_seq_get_size(c, 0);
                REQUIRE(sz > 0u);
                std::vector<std::uint8_t> buf(sz);
                REQUIRE(llama_state_seq_get_data(c, buf.data(), sz, 0) == sz);
                return buf;
            };

            oracle_decode(batch, prompt, 0);
            const int base_pos = static_cast<int>(prompt.size());
            oracle_decode(batch, {pending}, base_pos);
            // Get exact target1 from single-token decode on main ctx first.
            batch.n_tokens = 0;
            batch.token[0] = pending;
            batch.pos[0] = static_cast<llama_pos>(session.size());
            batch.n_seq_id[0] = 1;
            batch.seq_id[0][0] = 0;
            batch.logits[0] = 1;
            batch.n_tokens = 1;
            REQUIRE(llama_compat::Decode(ctx.get(), batch) == 0);
            REQUIRE(head.Score(session, ws, llama_get_embeddings_ith(ctx.get(), 0), pending,
                               llama_get_logits_ith(ctx.get(), 0), nullptr, 0.0F,
                               lp.data(), score));
            const ts::Id target1 = ArgMax(lp);
            REQUIRE(target1 != 2);
            REQUIRE(target1 != kTreeSep);

            oracle_decode(batch, {target1}, base_pos + 1);
            const std::vector<std::uint8_t> oracle_kv_at_win = grab_kv(ctx_oracle.get());

            // Now replay on main ctx as a branched TREE2 fork with 2 discarded primary rows
            // before the winning scratch suffix (creating a 2-cell unified-KV hole if uncompacted!).
            reset();
            const ts::Id p_fork = prefill(prompt);
            REQUIRE(p_fork == pending);
            ts::Id decoy1 = (target1 + 1) % kTreeVocab;
            if (decoy1 == kTreeSep || decoy1 == 2) decoy1 = (decoy1 + 1) % kTreeVocab;
            if (decoy1 == kTreeSep || decoy1 == 2) decoy1 = (decoy1 + 1) % kTreeVocab;
            ts::Id decoy2 = (decoy1 + 1) % kTreeVocab;
            if (decoy2 == kTreeSep || decoy2 == 2) decoy2 = (decoy2 + 1) % kTreeVocab;
            if (decoy2 == kTreeSep || decoy2 == 2) decoy2 = (decoy2 + 1) % kTreeVocab;

            ts::Draft d_hole{};
            d_hole.a.len = 2;
            d_hole.a.token[0] = decoy1;
            d_hole.a.token[1] = decoy2;
            d_hole.a.mass[0] = 0.5;
            d_hole.a.mass[1] = 0.5;
            d_hole.b.len = 1;
            d_hole.b.token[0] = target1;  // scratch branch wins -> 2-cell primary hole!
            d_hole.b.mass[0] = 0.5;

            ts::Plan plan_hole{};
            batch.n_tokens = 0;
            REQUIRE(ts::EmitLlamaBatchTreePlan(batch, {kTreeBatch, 2, 2, kTreeCtx, true}, 0, 1,
                                               static_cast<int>(session.size()), p_fork, d_hole, stop, plan_hole));
            REQUIRE(plan_hole.branched());
            REQUIRE(driver.ReservePromotion(llama_state_seq_get_size(ctx.get(), 0),
                                            session.size(), 16u * 1024u * 1024u));
            auto sample = [](std::span<const float> p, std::span<const ts::Proposal> kids) {
                const ts::Id tok = ArgMax(p);
                const bool hit = tok != 2 &&
                    std::any_of(kids.begin(), kids.end(), [tok](const auto& e) { return e.token == tok; });
                return ts::Draw{tok, hit, 0};
            };
            ts::CplmStep<decltype(sample)> step_fn{ctx.get(), head, session, ws, lp, nullptr, 0.0F, sample};
            const auto res_hole = driver.Verify(plan_hole, mem, session, 4,
                                                [&] { return llama_compat::Decode(ctx.get(), batch) == 0; },
                                                step_fn);
            REQUIRE(res_hole.ok);
            REQUIRE(res_hole.switched);
            REQUIRE(res_hole.consumed == 2);
            REQUIRE(driver.CompactWinner(ctx.get(), plan_hole, res_hole));
            const std::vector<std::uint8_t> tree_kv_at_win = grab_kv(ctx.get());
            REQUIRE(tree_kv_at_win.size() == oracle_kv_at_win.size());
            CHECK(tree_kv_at_win == oracle_kv_at_win);

            // Decode one more token (target2 = res_hole.pending) on both contexts and verify
            // exact serialized KV bytes AND exact raw logits match (hole-reuse detector!).
            const ts::Id target2 = res_hole.pending;
            oracle_decode(batch, {target2}, base_pos + 2);
            std::vector<float> oracle_logits(kTreeVocab);
            std::memcpy(oracle_logits.data(), llama_get_logits_ith(ctx_oracle.get(), 0),
                        kTreeVocab * sizeof(float));
            const std::vector<std::uint8_t> oracle_kv_after = grab_kv(ctx_oracle.get());

            batch.n_tokens = 0;
            batch.token[0] = target2;
            batch.pos[0] = static_cast<llama_pos>(session.size());
            batch.n_seq_id[0] = 1;
            batch.seq_id[0][0] = 0;
            batch.logits[0] = 1;
            batch.n_tokens = 1;
            REQUIRE(llama_compat::Decode(ctx.get(), batch) == 0);
            std::vector<float> tree_logits(kTreeVocab);
            std::memcpy(tree_logits.data(), llama_get_logits_ith(ctx.get(), 0),
                        kTreeVocab * sizeof(float));
            const std::vector<std::uint8_t> tree_kv_after = grab_kv(ctx.get());
            CHECK(tree_kv_after == oracle_kv_after);
            CHECK(std::memcmp(tree_logits.data(), oracle_logits.data(), kTreeVocab * sizeof(float)) == 0);
        }

        // RED 1b: Exact sink-inclusive partition identity for `lse_ind_all` / `lse_sym_all`
        // and threshold rejection check proving `+50.0F` perturbation on `log_ind` breaks Prepare!
        {
            reset();
            const auto prompt = BuildForkPrompt(2);
            const ts::Id pending = prefill(prompt);
            const std::size_t doc_start = session.current_doc_start();
            const std::size_t doc_len = session.size() - doc_start;
            REQUIRE(doc_len > 2u);
            const std::int32_t dp_q = session.current_doc_pos();

            auto dot_fp32 = [](std::span<const float> a, std::span<const float> b) {
                double s = 0.0;
                for (std::size_t i = 0; i < a.size(); ++i) s += static_cast<double>(a[i]) * b[i];
                return static_cast<float>(s);
            };
            const float inv_sqrt_d = 1.0F / std::sqrt(static_cast<float>(kTreeDim));
            const float sk_sym = dot_fp32(std::span<const float>(ws.q_sym.data(), kTreeDim),
                                          head.k_sym_sink_normed()) * inv_sqrt_d +
                                 head.weights().sink_sym_bias;
            const float sink_len_coef = std::log1p(std::exp(head.weights().sink_ind_len_scale));
            const float sk_ind = dot_fp32(std::span<const float>(ws.q_ind.data(), kTreeDim),
                                          head.k_ind_sink_normed()) * inv_sqrt_d +
                                 head.weights().sink_ind_bias +
                                 sink_len_coef * std::log(static_cast<float>(dp_q) + 1.0F);

            double sum_sym = std::exp(static_cast<double>(sk_sym - score.lse_sym_all));
            for (std::size_t i = 0; i < doc_len; ++i) {
                sum_sym += std::exp(static_cast<double>(ws.sc_sym[i] - score.lse_sym_all));
            }
            CHECK(std::abs(sum_sym - 1.0) <= 1e-5);

            double sum_ind = std::exp(static_cast<double>(sk_ind - score.lse_ind_all));
            for (std::size_t i = 0; i + 1u < doc_len; ++i) {
                sum_ind += std::exp(static_cast<double>(ws.sc_ind[i] - score.lse_ind_all));
            }
            CHECK(std::abs(sum_ind - 1.0) <= 1e-5);

            // Dominant-sink normalization check in TreeDriver::Prepare: with a non-repetitive
            // document and lse_ind_all/lse_sym_all = 30.0F above sc_ind/sc_sym = 0.0F,
            // properly normalized mass is ~1e-13 so controller chooses OFF (plan.count == 1).
            // Omitting/perturbing `- lse_ind_all` (+50.0F) blows up `direct` and flips Prepare!
            CplmSession dom_sess;
            dom_sess.Init(&head);
            REQUIRE(dom_sess.SetUseQ8PointerKeys(true));
            std::vector<float> dummy_h(kTreeDim, 0.05F);
            const std::array<ts::Id, 8> non_rep{kTreeSep, 10, 20, 30, 40, 50, 60, 20};
            for (ts::Id tok : non_rep) {
                REQUIRE(dom_sess.Append(head, dummy_h.data(), tok, ws.q_sym.data(), ws.q_ind.data(),
                                        nullptr, &ws));
            }
            std::fill_n(ws.sc_ind.data(), non_rep.size() - 1u, 0.0F);
            std::fill_n(ws.sc_sym.data(), non_rep.size(), 0.0F);
            CplmScoreResult dom_score{};
            dom_score.lse_ind_all = 30.0F;
            dom_score.lse_sym_all = 30.0F;
            dom_score.log_w_ind = 0.0F;
            dom_score.copy_gate = 0.05F;
            std::fill(lp.begin(), lp.end(), -0.1F);
            driver.controller = {};
            ts::Plan dom_plan{};
            batch.n_tokens = 0;
            REQUIRE(driver.Prepare(batch, {kTreeBatch, 2, 2, kTreeCtx, true}, 0, 1, 20,
                                   dom_sess, ws, dom_score, lp, stop, 6, false, dom_plan));
            CHECK(dom_plan.count == 1);  // properly normalized against dominant sink -> OFF

            // Control: omitting/under-normalizing lse_ind_all causes `f.rho` to spike and emit drafts!
            dom_score.lse_ind_all = -20.0F;
            driver.controller = {};
            ts::Plan bad_plan{};
            batch.n_tokens = 0;
            const bool bad_ok = driver.Prepare(batch, {kTreeBatch, 2, 2, kTreeCtx, true}, 0, 1, 20,
                                               dom_sess, ws, dom_score, lp, stop, 6, false, bad_plan);
            CHECK((!bad_ok || bad_plan.count > 1));
            (void)pending;
        }

        // Verify ReservePromotion budget rejection BEFORE Stage + transactional Abort.
        reset();
        {
            const ts::Id pending = prefill(BuildForkPrompt(0));
            const Snapshot before = capture();
            CHECK_FALSE(driver.ReservePromotion(before.kv.size(), session.size(), before.kv.size()));
            CHECK(capture().kv == before.kv);
            CHECK(mem.prefix(1, 0));

            ts::Draft d{};
            d.a.len = d.b.len = 1;
            d.a.token[0] = 6;
            d.b.token[0] = 8;
            d.a.mass[0] = d.b.mass[0] = 0.5;
            for (int fail_after_decode = 0; fail_after_decode < 2; ++fail_after_decode) {
                ts::Plan plan{};
                batch.n_tokens = 0;
                REQUIRE(ts::EmitLlamaBatchTreePlan(batch, {kTreeBatch, 2, 2, kTreeCtx, true}, 0, 1,
                                                   static_cast<int>(session.size()), pending, d, stop, plan));
                bool appended = false;
                const auto r = driver.Verify(
                    plan, mem, session, 2,
                    [&] {
                        const bool ok = llama_compat::Decode(ctx.get(), batch) == 0;
                        llama_synchronize(ctx.get());
                        return ok && fail_after_decode != 0;
                    },
                    [&](const ts::Row& row, auto, bool, ts::Draw&) {
                        appended = session.Append(head, llama_get_embeddings_ith(ctx.get(), row.batch_index),
                                                  row.token);
                        return false;
                    });
                CHECK_FALSE(r.ok);
                CHECK(appended == (fail_after_decode == 1));
                CHECK(plan.phase == ts::Phase::aborted);
                CHECK(mem.prefix(1, 0));
                const Snapshot after = capture();
                CHECK(after.kv == before.kv);
                CHECK(after.sess == before.sess);
            }
        }

        // Verify EOG token is rejected both in BuildDraftTree doc validation and as an
        // accepted draft child inside Verify / llama_vocab_is_eog.
        {
            std::vector<ts::Id> doc{kTreeSep, 10, 2, 11};
            std::vector<float> li(doc.size() - 1, -20.0F), ls(doc.size(), -20.0F);
            li[1] = -0.1F;
            std::vector<ts::Anchor> anchors(doc.size());
            ts::Draft d{};
            ts::PointerRow<float> pr{{li.data(), li.size()}, {ls.data(), ls.size()}, 0.0F, -0.1F, 0.9F};
            CHECK_FALSE(ts::BuildDraftTree(doc, 10, 2, stop, pr, anchors, d, true));

            // Even if a plan carries EOG (token 2) as a terminal leaf row, verify_row's
            // !llama_vocab_is_eog(vocab, tok) gate rejects accepting it as a draft child.
            reset();
            const ts::Id pending = prefill(BuildForkPrompt(0));
            ts::Draft d_eog{};
            d_eog.a.len = 1;
            d_eog.a.token[0] = 2;  // EOS
            d_eog.a.mass[0] = 0.9;
            ts::Plan plan{};
            batch.n_tokens = 0;
            REQUIRE(ts::EmitLlamaBatchTreePlan(batch, {kTreeBatch, 2, 2, kTreeCtx, true}, 0, 1,
                                               static_cast<int>(session.size()), pending, d_eog, stop, plan));
            REQUIRE(plan.count == 2);
            const auto* vocab = llama_model_get_vocab(model.get());
            REQUIRE(llama_vocab_is_eog(vocab, 2));
            bool saw_eog_rejected = false;
            auto verify_eog = [&](const ts::Row& row, std::span<const ts::Proposal> kids,
                                  bool need, ts::Draw& draw) {
                if (!need) return false;
                const ts::Id tok = 2;  // force EOG emission matching proposed child
                const bool accepted = !llama_vocab_is_eog(vocab, tok) &&
                    std::any_of(kids.begin(), kids.end(), [tok](const auto& e) { return e.token == tok; });
                if (!accepted && !kids.empty()) saw_eog_rejected = true;
                draw = ts::Draw{tok, accepted, 0};
                return session.Append(head, llama_get_embeddings_ith(ctx.get(), row.batch_index), row.token,
                                      ws.q_sym.data(), ws.q_ind.data(), nullptr, &ws);
            };
            const auto res_eog = driver.Verify(plan, mem, session, 3,
                                               [&] { return llama_compat::Decode(ctx.get(), batch) == 0; },
                                               verify_eog);
            REQUIRE(res_eog.ok);
            CHECK(saw_eog_rejected);
            CHECK(res_eog.consumed == 1);
            CHECK(res_eog.pending == 2);
        }
    }

    // 4. R2 check: LlamaCppBackend::Load succeeds with non-fatal FP32 projection fallback
    //    when a Q2 weight block exceeds FP16 max (65504.0F -> scale_rejected == true).
    {
        TempDir ov_dir;
        const std::filesystem::path ov_gguf = WriteTinyQwen3GgufWithSidecar(ov_dir, "qwen3_q2_ov.gguf");
        const std::filesystem::path ov_sidecar = WriteSidecarForGguf(ov_gguf, /*overflow_q2_scale=*/true);

        // Verify sidecar-level contract: scale_rejected == true and Q8 projections disabled.
        CplmHead ov_head;
        std::string ov_err;
        REQUIRE_MESSAGE(CplmHead::LoadFromSafetensors(ov_sidecar, kTreeDim, kTreeVocab, ov_head, ov_err), ov_err);
        CHECK_FALSE(ov_head.use_q8_projections());
        bool scale_rejected = false;
        CHECK_FALSE(ov_head.SetUseQ8Projections(true, &scale_rejected));
        CHECK(scale_rejected);
        CHECK_FALSE(ov_head.use_q8_projections());

        // Verify LlamaCppBackend::Load succeeds and generates finite tokens via FP32 fallback.
        LoadOptions opts{};
        opts.model_path = PathToUtf8(ov_gguf);
        opts.n_ctx = kTreeCtx;
        opts.n_gpu_layers = 0;
        opts.n_batch = kTreeBatch;
        opts.n_ubatch = kTreeBatch;
        opts.n_slots = 1;
        opts.n_threads = 1;
        opts.use_mmap = false;
        opts.kv_unified = true;
        opts.type_k = KvCacheType::kQ8_0;
        opts.type_v = KvCacheType::kQ8_0;
        opts.flash_attn = FlashAttention::kEnabled;
        opts.enable_cplm_q8_pointer_keys = true;
        opts.enable_cplm_q8_projections = true;
        opts.prefix_cache = false;
        opts.startup_smoke_test = false;

        LlamaCppBackend backend;
        const Status load_st = backend.Load(opts);
        REQUIRE_MESSAGE(load_st.ok(), load_st.message);
        GenerateRequest req{};
        req.max_new_tokens = 6;
        req.prompt = BuildForkPrompt(0);
        req.sampling.temperature = 0.0F;
        req.spec_override = SpeculativeType::kAuto;
        req.spec_draft_max_override = 5;
        std::vector<Token> out;
        const auto res = backend.Generate(req, [&](const TokenEvent& ev) {
            if (ev.token >= 0) out.push_back(ev.token);
            return true;
        });
        REQUIRE_MESSAGE(res.status.ok(), res.status.message);
        CHECK(!out.empty());
    }
}
