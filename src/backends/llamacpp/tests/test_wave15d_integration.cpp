// Wave-15D integration tests:
//   (a) Daybreak SI-01: predispatch compiled-leaf availability + Wide/scalar fallback invariant.
//   (b) Wave-18 lane03: live Q4_0 shared-prefix GQA callback parity + guard cases, and
//       gguf_q4_moe_load B3/K1 (cos >= 0.99999, 1T==4T) + B5 option + 13 malformed-input rejections.
//   (c) Wave-18 lane04: multi-slot (2..4 public slots) TREE2 scratch lease isolation/rollback/abort,
//       FilterSiblings & exact discrete SequentialResidual TV == 0, and seeded concurrent replay parity.
//   (d) Wave-18 lane08: NoteConcurrencyDisruption high-low-high-low interrupted cooldown non-early-resume.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <span>
#include <string>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

#include "cplm_sidecar.hpp"
#include "cplm_tree_driver.hpp"
#include "ggml-cpu.h"
#include "ggml.h"
#include "gguf.h"
#include "gguf_q4_moe_load.hpp"
#include "llama.h"
#include "routed_moe_swiglu.hpp"
#include "routed_predispatch.hpp"
#include "shared_prefix_gqa_decode.hpp"
#include "shared_prefix_gqa_decode_avx2_internal.hpp"
#include "sonder/backends/llamacpp/llamacpp_backend.h"
#include "speculation_transition.hpp"

namespace {

using namespace sonder::backends::llamacpp;
namespace pd = sonder::backends::llamacpp::predispatch;
namespace gm = sonder::backends::llamacpp::gguf_moe;
namespace ts = sonder::backends::llamacpp::tree_spec;

struct Lcg32 {
    std::uint32_t s = 0x515D01u;
    float NextSigned() noexcept {
        s = s * 1664525u + 1013904223u;
        return static_cast<float>(s >> 8) * 0x1p-23f - 1.0F;
    }
    std::uint32_t NextU32() noexcept {
        s = s * 1664525u + 1013904223u;
        return s;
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
                base / ("sonder-test-wave15d-" + std::to_string(pid) + "-" +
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
    [[nodiscard]] std::filesystem::path file(const std::string& name) const { return dir_ / name; }

private:
    std::filesystem::path dir_;
};

struct GgufDeleter {
    void operator()(gguf_context* c) const noexcept {
        if (c != nullptr) gguf_free(c);
    }
};
struct GgmlDeleter {
    void operator()(ggml_context* c) const noexcept {
        if (c != nullptr) ggml_free(c);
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

double Cosine(std::span<const float> a, std::span<const float> b) {
    REQUIRE(a.size() == b.size());
    double aa = 0.0, bb = 0.0, ab = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        aa += static_cast<double>(a[i]) * a[i];
        bb += static_cast<double>(b[i]) * b[i];
        ab += static_cast<double>(a[i]) * b[i];
    }
    const double c = ab / std::sqrt(aa * bb);
    REQUIRE(std::isfinite(c));
    return c;
}

float MaxAbsDiff(std::span<const float> a, std::span<const float> b) {
    REQUIRE(a.size() == b.size());
    float d = 0.0F;
    for (std::size_t i = 0; i < a.size(); ++i) {
        REQUIRE(std::isfinite(a[i]));
        REQUIRE(std::isfinite(b[i]));
        d = std::max(d, std::fabs(a[i] - b[i]));
    }
    return d;
}

// ---- Tiny Qwen3 + induction CPLM sidecar writer for multi-slot TREE2 ----
constexpr int kTreeDim = 32;
constexpr int kTreeFf = 64;
constexpr int kTreeVocab = 512;
constexpr int kTreeCtx = 512;
constexpr int kTreeBatch = 128;
constexpr ts::Id kTreeSep = 15;

CplmHead MakeCplmHead() {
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
    return head;
}

std::filesystem::path WriteQwen3WithSidecar(const TempDir& dir, const std::string& filename) {
    std::unique_ptr<gguf_context, GgufDeleter> ctx(gguf_init_empty());
    REQUIRE(ctx != nullptr);
    gguf_set_val_str(ctx.get(), "general.architecture", "qwen3");
    gguf_set_val_str(ctx.get(), "general.name", "qwen3-wave15d-tree2");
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

    std::unique_ptr<ggml_context, GgmlDeleter> gctx(ggml_init({std::size_t{4} << 20, nullptr, false}));
    REQUIRE(gctx != nullptr);
    std::uint32_t seed = 0x515D04u;
    auto next_f = [&]() {
        seed = 1664525u * seed + 1013904223u;
        return static_cast<float>(static_cast<int>(seed >> 24) - 128) / 256.0F;
    };
    auto add_f32 = [&](const char* name, std::int64_t n0, std::int64_t n1) {
        ggml_tensor* t = ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, n0, n1);
        ggml_set_name(t, name);
        auto* p = static_cast<float*>(t->data);
        for (std::int64_t i = 0; i < ggml_nelements(t); ++i) p[i] = next_f();
        gguf_add_tensor(ctx.get(), t);
    };
    auto add_q8 = [&](const char* name, std::int64_t n0, std::int64_t n1) {
        std::vector<float> tmp(static_cast<std::size_t>(n0 * n1));
        for (float& v : tmp) {
            seed = 1664525u * seed + 1013904223u;
            v = static_cast<float>(static_cast<int>(seed >> 26) - 32) / 128.0F;
        }
        ggml_tensor* t = ggml_new_tensor_2d(gctx.get(), GGML_TYPE_Q8_0, n0, n1);
        ggml_set_name(t, name);
        (void)ggml_quantize_chunk(GGML_TYPE_Q8_0, tmp.data(), t->data, 0, n1, n0, nullptr);
        gguf_add_tensor(ctx.get(), t);
    };
    auto add_ones = [&](const char* name, std::int64_t n0) {
        ggml_tensor* t = ggml_new_tensor_1d(gctx.get(), GGML_TYPE_F32, n0);
        ggml_set_name(t, name);
        auto* p = static_cast<float*>(t->data);
        for (std::int64_t i = 0; i < ggml_nelements(t); ++i) p[i] = 1.0F;
        gguf_add_tensor(ctx.get(), t);
    };

    add_f32("token_embd.weight", kTreeDim, kTreeVocab);
    add_f32("output.weight", kTreeDim, kTreeVocab);
    add_ones("output_norm.weight", kTreeDim);
    add_ones("blk.0.attn_norm.weight", kTreeDim);
    add_q8("blk.0.attn_q.weight", kTreeDim, kTreeDim);
    add_q8("blk.0.attn_k.weight", kTreeDim, kTreeDim);
    add_q8("blk.0.attn_v.weight", kTreeDim, kTreeDim);
    add_q8("blk.0.attn_output.weight", kTreeDim, kTreeDim);
    add_ones("blk.0.attn_q_norm.weight", kTreeDim);
    add_ones("blk.0.attn_k_norm.weight", kTreeDim);
    add_ones("blk.0.ffn_norm.weight", kTreeDim);
    add_q8("blk.0.ffn_gate.weight", kTreeDim, kTreeFf);
    add_q8("blk.0.ffn_up.weight", kTreeDim, kTreeFf);
    add_q8("blk.0.ffn_down.weight", kTreeFf, kTreeDim);

    const std::filesystem::path gguf_path = dir.file(filename);
    REQUIRE(gguf_write_to_file(ctx.get(), PathToUtf8(gguf_path).c_str(), false));

    const CplmHead head = MakeCplmHead();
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

    std::vector<std::uint8_t> blob;
    AppendLeU64(blob, static_cast<std::uint64_t>(header.size()));
    AppendRaw(blob, header.data(), header.size());
    blob.insert(blob.end(), payload.begin(), payload.end());
    std::ofstream ofs(gguf_path.string() + ".cplm.safetensors", std::ios::binary);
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

// Reference native-ggml Q4_0 MoE oracle matching lane03/probe_moe.cpp.
std::vector<float> RunGgmlQ4MoeOracle(const std::vector<unsigned char>& g,
                                      const std::vector<unsigned char>& u,
                                      const std::vector<unsigned char>& d,
                                      const std::vector<float>& router,
                                      const std::vector<float>& gamma,
                                      const float* x, int dim, int ffn, int experts,
                                      int top_k, float eps, float shared_weight) {
    const std::size_t expert_bytes = static_cast<std::size_t>(dim) * static_cast<std::size_t>(ffn) / 32u * 18u;
    const auto q8_from = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
    const auto q4_dot = ggml_get_type_traits_cpu(GGML_TYPE_Q4_0)->vec_dot;
    double sq = 0.0;
    for (int i = 0; i < dim; ++i) sq += static_cast<double>(x[i]) * x[i];
    const float inv = static_cast<float>(1.0 / std::sqrt(sq / dim + eps));
    std::vector<float> xn(static_cast<std::size_t>(dim));
    for (int i = 0; i < dim; ++i) xn[static_cast<std::size_t>(i)] = x[i] * inv * gamma[static_cast<std::size_t>(i)];

    const int routed = experts - 1;
    std::vector<float> logits(static_cast<std::size_t>(routed));
    for (int e = 0; e < routed; ++e) {
        double acc = 0.0;
        for (int i = 0; i < dim; ++i) {
            acc += static_cast<double>(router[static_cast<std::size_t>(e) * dim + i]) * xn[static_cast<std::size_t>(i)];
        }
        logits[static_cast<std::size_t>(e)] = static_cast<float>(acc);
    }
    std::vector<int> order(static_cast<std::size_t>(routed));
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + top_k, order.end(), [&](int a, int b) {
        return logits[a] > logits[b] || (logits[a] == logits[b] && a < b);
    });
    std::vector<std::pair<int, float>> jobs{{0, shared_weight}};
    if (top_k == 1) {
        jobs.push_back({order[0] + 1, 1.0F});
    } else {
        const float p = std::exp(logits[order[1]] - logits[order[0]]);
        const float w0 = 1.0F / (1.0F + p);
        jobs.push_back({order[0] + 1, w0});
        jobs.push_back({order[1] + 1, p * w0});
    }

    const std::size_t q8_d_bytes = static_cast<std::size_t>(dim) / 32u * 34u;
    const std::size_t q8_h_bytes = static_cast<std::size_t>(ffn) / 32u * 34u;
    std::vector<unsigned char> xq(q8_d_bytes), hq(q8_h_bytes);
    q8_from(xn.data(), xq.data(), dim);
    std::vector<float> hid(static_cast<std::size_t>(ffn)), out(static_cast<std::size_t>(dim), 0.0F);
    const std::size_t row_d = static_cast<std::size_t>(dim) / 32u * 18u;
    const std::size_t row_h = static_cast<std::size_t>(ffn) / 32u * 18u;
    for (const auto& [e, w] : jobs) {
        for (int r = 0; r < ffn; ++r) {
            float gv = 0.0F, uv = 0.0F;
            q4_dot(dim, &gv, 0, g.data() + e * expert_bytes + r * row_d, 0, xq.data(), 0, 1);
            q4_dot(dim, &uv, 0, u.data() + e * expert_bytes + r * row_d, 0, xq.data(), 0, 1);
            hid[static_cast<std::size_t>(r)] = (gv / (1.0F + std::exp(-gv))) * uv;
        }
        q8_from(hid.data(), hq.data(), ffn);
        for (int r = 0; r < dim; ++r) {
            float dv = 0.0F;
            q4_dot(ffn, &dv, 0, d.data() + e * expert_bytes + r * row_h, 0, hq.data(), 0, 1);
            out[static_cast<std::size_t>(r)] += w * dv;
        }
    }
    return out;
}

}  // namespace

// ---- (a) SI-01 predispatch leaf availability / fallback invariant ----
TEST_CASE("wave15d (a): SI-01 predispatch compiled-leaf gating and Wide/scalar fallback parity") {
    const bool compiled = pd::detail::HasCompiledAvx2Leaves();
    const bool host = HasRoutedMoeAvx2Support();
    CHECK(pd::HasRoutedPredispatchAvx2() == (compiled && host));

    constexpr int kDim = pd::width;
    constexpr int kRouted = 8;
    Lcg32 rng{0x1801u};
    std::vector<float> rows(static_cast<std::size_t>(kRouted) * kDim);
    std::vector<float> x(kDim), gamma(kDim);
    for (float& v : rows) v = 0.03F * rng.NextSigned();
    for (float& v : x) v = rng.NextSigned();
    for (float& v : gamma) v = 1.0F + 0.1F * rng.NextSigned();

    pd::Router router{};
    REQUIRE(pd::Prepare(router, rows.data(), kRouted, nullptr));
    std::array<RoutedMoeQ8, pd::blocks> q_fused{}, q_sep{};
    pd::Route r_fused{}, r_sep{};
    if (pd::HasRoutedPredispatchAvx2()) {
        REQUIRE(pd::Fused(router, x.data(), gamma.data(), 1e-5F, 2, q_fused.data(), r_fused));
        REQUIRE(pd::Separate(rows.data(), kRouted, x.data(), gamma.data(), 1e-5F, 2, q_sep.data(), r_sep));
        CHECK(r_fused.ids[0] == r_sep.ids[0]);
        CHECK(r_fused.ids[1] == r_sep.ids[1]);
        CHECK(std::fabs(r_fused.inv_rms - r_sep.inv_rms) < 1e-5F);
        // Exercise Wide fallback path (huge magnitude forcing energy > high_energy).
        std::vector<float> x_wide = x;
        for (float& v : x_wide) v *= 1.0e28F;
        std::array<RoutedMoeQ8, pd::blocks> q_wide{};
        pd::Route r_wide{};
        REQUIRE(pd::Fused(router, x_wide.data(), gamma.data(), 1e-5F, 2, q_wide.data(), r_wide));
        CHECK(std::isfinite(r_wide.inv_rms));
        CHECK(r_wide.ids[0] >= 0);
        CHECK(r_wide.ids[0] < kRouted);
        CHECK(r_wide.ids[1] >= 0);
        CHECK(r_wide.ids[1] < kRouted);
        CHECK(r_wide.ids[0] != r_wide.ids[1]);
    } else {
        CHECK_FALSE(pd::Fused(router, x.data(), gamma.data(), 1e-5F, 2, q_fused.data(), r_fused));
        CHECK_FALSE(pd::Separate(rows.data(), kRouted, x.data(), gamma.data(), 1e-5F, 2, q_sep.data(), r_sep));
    }
}

// ---- (b1) lane03 live Q4_0 shared-prefix GQA callback parity + guard cases ----
TEST_CASE("wave15d (b1): live Q4_0 shared-prefix GQA AVX2/scalar parity and callback guards") {
    ggml_cpu_init();
    constexpr int kShared = 520;  // >= 512 so 8T triggers Split-K
    constexpr int kExtra = 4;
    constexpr int kAgentsMax = 16;
    constexpr int kTotalCells = kShared + kAgentsMax * kExtra + 8;
    constexpr std::uint64_t kRowBytes = 4u * 18u;
    constexpr std::uint64_t kKvStride1 = static_cast<std::uint64_t>(kGgmlQ8NumHkv) * kRowBytes;
    constexpr std::uint64_t kKvStride2 = kRowBytes;

    std::vector<std::uint8_t> k_buf(static_cast<std::size_t>(kTotalCells) * kKvStride1);
    std::vector<std::uint8_t> v_buf(static_cast<std::size_t>(kTotalCells) * kKvStride1);
    std::vector<float> q_buf(static_cast<std::size_t>(kAgentsMax * kGgmlQ8NumHq * kGgmlQ8HeadDim));
    Lcg32 rng{0x1803u};
    const auto q4_from = ggml_get_type_traits(GGML_TYPE_Q4_0)->from_float_ref;
    std::vector<float> tile(kGgmlQ8HeadDim);
    for (int c = 0; c < kTotalCells; ++c) {
        for (int h = 0; h < kGgmlQ8NumHkv; ++h) {
            for (int j = 0; j < kGgmlQ8HeadDim; ++j) tile[j] = 0.25F * rng.NextSigned();
            q4_from(tile.data(), k_buf.data() + c * kKvStride1 + h * kKvStride2, kGgmlQ8HeadDim);
            for (int j = 0; j < kGgmlQ8HeadDim; ++j) tile[j] = 0.25F * rng.NextSigned();
            q4_from(tile.data(), v_buf.data() + c * kKvStride1 + h * kKvStride2, kGgmlQ8HeadDim);
        }
    }
    for (float& qv : q_buf) qv = 0.5F * rng.NextSigned();

    std::vector<std::int32_t> prefix_ids(kShared);
    std::iota(prefix_ids.begin(), prefix_ids.end(), 0);
    std::vector<std::vector<std::int32_t>> suffix_ids(kAgentsMax);
    for (int a = 0; a < kAgentsMax; ++a) {
        suffix_ids[a].resize(1 + (a % kExtra));
        for (std::size_t j = 0; j < suffix_ids[a].size(); ++j) {
            suffix_ids[a][j] = kShared + a * kExtra + static_cast<int>(j);
        }
    }

    auto ws = std::make_unique<GgmlQ4SharedPrefixWorkspace>();
    GqaDecodeThreadPool pool(8);
    for (int agents : {1, 4, 8, 16}) {
        std::vector<float> out_ref(static_cast<std::size_t>(agents * kGgmlQ8NumHq * kGgmlQ8HeadDim));
        std::vector<float> out_avx(out_ref.size());
        GgmlQ4SharedPrefixBatch batch{};
        batch.n_agents = agents;
        batch.query = q_buf.data();
        batch.scale = 1.0F / std::sqrt(static_cast<float>(kGgmlQ8HeadDim));
        batch.k = {k_buf.data(), k_buf.size(), kKvStride1, kKvStride2, k_buf.size(), kTotalCells, 1};
        batch.v = {v_buf.data(), v_buf.size(), kKvStride1, kKvStride2, v_buf.size(), kTotalCells, 1};
        batch.prefix = {prefix_ids.data(), static_cast<int>(prefix_ids.size())};
        for (int a = 0; a < agents; ++a) {
            batch.suffix[a] = {suffix_ids[a].data(), static_cast<int>(suffix_ids[a].size())};
        }
        batch.output = out_ref.data();
        REQUIRE(ExecuteSharedPrefixGqaDecodeGgmlQ4_0(batch, *ws, &pool, 1, /*allow_avx2=*/false));
        batch.output = out_avx.data();
        REQUIRE(ExecuteSharedPrefixGqaDecodeGgmlQ4_0(batch, *ws, &pool, 8, /*allow_avx2=*/true));
        CHECK(MaxAbsDiff(out_ref, out_avx) < 3.0e-5F);

        // Guard rejections: bad scale, bad slice, overlapping stride, out-of-range cell ID.
        GgmlQ4SharedPrefixBatch bad = batch;
        bad.scale = std::numeric_limits<float>::quiet_NaN();
        CHECK_FALSE(ExecuteSharedPrefixGqaDecodeGgmlQ4_0(bad, *ws, nullptr, 1, true));
        bad = batch;
        bad.slice = 1;
        CHECK_FALSE(ExecuteSharedPrefixGqaDecodeGgmlQ4_0(bad, *ws, nullptr, 1, true));
        bad = batch;
        bad.k.nb2 = 18;
        CHECK_FALSE(ExecuteSharedPrefixGqaDecodeGgmlQ4_0(bad, *ws, nullptr, 1, true));
        bad = batch;
        std::int32_t oor = kTotalCells;
        bad.prefix = {&oor, 1};
        CHECK_FALSE(ExecuteSharedPrefixGqaDecodeGgmlQ4_0(bad, *ws, nullptr, 1, true));
    }

    // Live callback graph node builder guards + execution + duplicate-ID zero-savings check.
    std::unique_ptr<ggml_context, GgmlDeleter> gctx(ggml_init({std::size_t{8} << 20, nullptr, false}));
    REQUIRE(gctx != nullptr);
    constexpr int kN = 4;
    constexpr int kKv = kShared + kN;
    ggml_tensor* q = ggml_new_tensor_4d(gctx.get(), GGML_TYPE_F32, kGgmlQ8HeadDim, 1, kGgmlQ8NumHq, kN);
    ggml_tensor* k = ggml_new_tensor_4d(gctx.get(), GGML_TYPE_Q4_0, kGgmlQ8HeadDim, kKv, kGgmlQ8NumHkv, 1);
    ggml_tensor* v = ggml_new_tensor_4d(gctx.get(), GGML_TYPE_Q4_0, kGgmlQ8HeadDim, kKv, kGgmlQ8NumHkv, 1);
    ggml_tensor* mask = ggml_new_tensor_4d(gctx.get(), GGML_TYPE_F32, kKv, 1, 1, kN);
    ggml_tensor* kv_rows = ggml_new_tensor_2d(gctx.get(), GGML_TYPE_I32, kKv, kN);
    ggml_tensor* v_q8 = ggml_new_tensor_4d(gctx.get(), GGML_TYPE_Q8_0, kGgmlQ8HeadDim, kKv, kGgmlQ8NumHkv, 1);
    REQUIRE((q && k && v && mask && kv_rows && v_q8));

    std::memcpy(q->data, q_buf.data(), static_cast<std::size_t>(kN * kGgmlQ8NumHq * kGgmlQ8HeadDim) * sizeof(float));
    std::memcpy(k->data, k_buf.data(), static_cast<std::size_t>(kKv) * kKvStride1);
    std::memcpy(v->data, v_buf.data(), static_cast<std::size_t>(kKv) * kKvStride1);
    auto* mask_p = static_cast<float*>(mask->data);
    auto* rows_p = static_cast<std::int32_t*>(kv_rows->data);
    for (int a = 0; a < kN; ++a) {
        for (int c = 0; c < kKv; ++c) {
            const bool visible = (c < kShared) || (c == kShared + a);
            mask_p[a * kKv + c] = visible ? 0.0F : -std::numeric_limits<float>::infinity();
            rows_p[a * kKv + c] = visible ? c : -1;
        }
    }

    LiveSharedPrefixFaHookState st{};
    st.batch_n_tokens = kN;
    st.groups.push_back({0, kN, kShared});
    st.allow_avx2 = true;
    st.pool = &pool;
    const float kq_scale = 1.0F / std::sqrt(static_cast<float>(kGgmlQ8HeadDim));

    // Disabled by default -> nullptr (preserves upstream fallback).
    CHECK(BuildLiveSharedPrefixFaCustom4dNode(gctx.get(), q, k, v, mask, kv_rows, kq_scale, 0, &st) == nullptr);
    st.enable_q4_native = true;
    // Mismatched K/V types -> nullptr.
    CHECK(BuildLiveSharedPrefixFaCustom4dNode(gctx.get(), q, k, v_q8, mask, kv_rows, kq_scale, 0, &st) == nullptr);
    // Non-finite scale -> nullptr.
    CHECK(BuildLiveSharedPrefixFaCustom4dNode(gctx.get(), q, k, v, mask, kv_rows,
                                              std::numeric_limits<float>::infinity(), 0, &st) == nullptr);

    ggml_tensor* node = BuildLiveSharedPrefixFaCustom4dNode(gctx.get(), q, k, v, mask, kv_rows, kq_scale, 0, &st);
    REQUIRE(node != nullptr);
    ggml_cgraph* gf = ggml_new_graph(gctx.get());
    ggml_build_forward_expand(gf, node);
    REQUIRE(ggml_graph_compute_with_ctx(gctx.get(), gf, 1) == GGML_STATUS_SUCCESS);
    const std::uint64_t expected_saved_reads = static_cast<std::uint64_t>(kN - 1) * kShared;
    const std::uint64_t expected_saved_bytes = expected_saved_reads * 576u;
    CHECK(st.executed_saved_kv_reads.load() == expected_saved_reads);
    CHECK(st.executed_saved_kv_bytes.load() == expected_saved_bytes);

    // Duplicate cell ID falls back to exact single-row path with zero counted savings.
    rows_p[1] = rows_p[0];
    LiveSharedPrefixFaHookState st_dup{};
    st_dup.batch_n_tokens = kN;
    st_dup.groups.push_back({0, kN, kShared});
    st_dup.enable_q4_native = true;
    st_dup.allow_avx2 = true;
    ggml_tensor* dup_node = BuildLiveSharedPrefixFaCustom4dNode(gctx.get(), q, k, v, mask, kv_rows, kq_scale, 0, &st_dup);
    REQUIRE(dup_node != nullptr);
    ggml_cgraph* gf_dup = ggml_new_graph(gctx.get());
    ggml_build_forward_expand(gf_dup, dup_node);
    REQUIRE(ggml_graph_compute_with_ctx(gctx.get(), gf_dup, 1) == GGML_STATUS_SUCCESS);
    CHECK(st_dup.executed_saved_kv_reads.load() == 0u);
    CHECK(st_dup.executed_saved_kv_bytes.load() == 0u);

    // Direct regression check for all-(-inf) tile followed by a finite tile in Avx2GgmlQ4SharedPrefixScan:
    // tile 0 must zero z[0..n-1] instead of passing raw -inf into GgmlQ4AccumValue (which would poison row.u).
    if (HasGgmlQ8Avx2FmaF16cSupport()) {
        constexpr int kInfCells = 33;  // tile 0 = 32 cells (-inf scores), tile 1 = 1 cell (finite score)
        std::vector<std::uint8_t> k_inf(kInfCells * 72u, 0x99u);  // nibble code 9 -> 9 - 8 = +1
        std::vector<std::uint8_t> v_inf(kInfCells * 72u, 0x99u);
        for (int c = 0; c < kInfCells; ++c) {
            const std::uint16_t k_scale = (c < 32) ? 0xFC00u : 0x3C00u;  // -inf for tile 0, +1.0 for tile 1
            const std::uint16_t v_scale = 0x3C00u;                        // +1.0 (finite nonzero)
            for (int b = 0; b < 4; ++b) {
                std::memcpy(k_inf.data() + c * 72u + b * 18u, &k_scale, 2u);
                std::memcpy(v_inf.data() + c * 72u + b * 18u, &v_scale, 2u);
            }
        }
        GgmlQ8WorkingQuery wq{};
        for (int b = 0; b < 4; ++b) {
            wq.d[b] = 1.0F;
            wq.s[b] = 32;
            for (int j = 0; j < 32; ++j) wq.qs[b * 32 + j] = 1;
        }
        GgmlQ8ScanRow row{};
        row.m = -std::numeric_limits<float>::infinity();
        row.l = 0.0F;
        GgmlQ8ScanDesc desc{};
        desc.kh = k_inf.data();
        desc.vh = v_inf.data();
        desc.ks = 72u;
        desc.vs = 72u;
        desc.ids = nullptr;
        desc.first = 0;
        desc.count = kInfCells;
        desc.trace_offset = 0;
        desc.scale = 1.0F;
        desc.q = &wq;
        desc.rows = &row;
        desc.nr = 1;
        detail::Avx2GgmlQ4SharedPrefixScan(desc);
        CHECK(std::isfinite(row.m));
        CHECK(row.l == doctest::Approx(1.0F));
        for (int i = 0; i < kGgmlQ8HeadDim; ++i) {
            REQUIRE(std::isfinite(row.u[i]));
            CHECK(row.u[i] == doctest::Approx(1.0F));
        }
    }
}

// ---- (b2) lane03 streamed native-ggml GGUF Q4_0 MoE packer + 13 rejections ----
TEST_CASE("wave15d (b2): gguf_q4_moe_load B3/K1 parity (cos >= 0.99999), B5, and 13 rejections") {
    ggml_cpu_init();
    constexpr int kD = 2048;
    constexpr int kH = 512;
    constexpr int kE = 5;  // 1 shared + 4 routed
    constexpr std::size_t kExpBytes = static_cast<std::size_t>(kD) * static_cast<std::size_t>(kH) / 32u * 18u;
    constexpr std::size_t kBudget = 64u << 20;
    constexpr float kEps = 1e-5F;
    constexpr float kSharedW = 0.75F;

    std::vector<unsigned char> g(kE * kExpBytes), u(kE * kExpBytes), d(kE * kExpBytes);
    std::vector<float> router_w((kE - 1) * kD), gamma(kD, 1.0F);
    Lcg32 rng{293217u};
    const auto q4_from = ggml_get_type_traits(GGML_TYPE_Q4_0)->from_float_ref;
    std::vector<float> tile(kD);
    for (auto* buf : {&g, &u, &d}) {
        const int cols = (buf == &d) ? kH : kD;
        const float factor = 1.45F / std::sqrt(static_cast<float>(cols));
        for (std::size_t off = 0; off < buf->size(); off += static_cast<std::size_t>(cols) / 32u * 18u) {
            for (int i = 0; i < cols; ++i) tile[i] = rng.NextSigned() * factor;
            q4_from(tile.data(), buf->data() + off, cols);
        }
    }
    for (float& v : router_w) v = 0.02F * rng.NextSigned();

    std::vector<unsigned char> q8_pad((static_cast<std::size_t>(kE) * static_cast<std::size_t>(kD) *
                                       static_cast<std::size_t>(kH) / 32u) * 34u, 0u);
    TempDir dir;
    auto write_gguf = [&](const std::string& name, int blk, ggml_type wtype, int routed_e,
                          int gate_cols, int rank_shexp = 2, bool omit_down = false) {
        const unsigned char* gp_src = (wtype == GGML_TYPE_Q8_0) ? q8_pad.data() : g.data();
        const unsigned char* up_src = (wtype == GGML_TYPE_Q8_0) ? q8_pad.data() : u.data();
        const unsigned char* dp_src = (wtype == GGML_TYPE_Q8_0) ? q8_pad.data() : d.data();
        const std::size_t stride_e = (wtype == GGML_TYPE_Q8_0)
                                         ? (static_cast<std::size_t>(gate_cols) * kH / 32u * 34u)
                                         : kExpBytes;
        std::unique_ptr<ggml_context, GgmlDeleter> gg(ggml_init({std::size_t{1} << 20, nullptr, true}));
        std::unique_ptr<gguf_context, GgufDeleter> uf(gguf_init_empty());
        REQUIRE((gg && uf));
        auto add = [&](const std::string& tn, ggml_type ty, int c, int r, int e, void* ptr) {
            ggml_tensor* t = ggml_new_tensor_3d(gg.get(), ty, c, r, e);
            ggml_set_name(t, tn.c_str());
            t->data = ptr;
            gguf_add_tensor(uf.get(), t);
        };
        const std::string pfx = "blk." + std::to_string(blk) + ".ffn_";
        float dummy[3]{1.0F, 2.0F, 3.0F};
        add("padding.weight", GGML_TYPE_F32, 3, 1, 1, dummy);
        add(pfx + "up_exps.weight", wtype, gate_cols, kH, routed_e, const_cast<unsigned char*>(up_src + stride_e));
        add(pfx + "gate_inp.weight", GGML_TYPE_F32, gate_cols, routed_e, 1, router_w.data());
        if (rank_shexp == 2) {
            add(pfx + "down_shexp.weight", wtype, kH, gate_cols, 1, const_cast<unsigned char*>(dp_src));
        } else {
            ggml_tensor* t = ggml_new_tensor_3d(gg.get(), wtype, kH, gate_cols, 2);
            ggml_set_name(t, (pfx + "down_shexp.weight").c_str());
            t->data = const_cast<unsigned char*>(dp_src);
            gguf_add_tensor(uf.get(), t);
        }
        add(pfx + "gate_exps.weight", wtype, gate_cols, kH, routed_e, const_cast<unsigned char*>(gp_src + stride_e));
        add(pfx + "gate_shexp.weight", wtype, gate_cols, kH, 1, const_cast<unsigned char*>(gp_src));
        if (!omit_down) {
            add(pfx + "down_exps.weight", wtype, kH, gate_cols, routed_e, const_cast<unsigned char*>(dp_src + stride_e));
        }
        add(pfx + "up_shexp.weight", wtype, gate_cols, kH, 1, const_cast<unsigned char*>(up_src));
        const auto p = dir.file(name);
        REQUIRE(gguf_write_to_file(uf.get(), PathToUtf8(p).c_str(), false));
        return p;
    };

    const auto good_path = write_gguf("good_moe.gguf", 2, GGML_TYPE_Q4_0, kE - 1, kD);
    RoutedMoeLayerPacked layer;
    pd::Router router{};
    std::string err;
    REQUIRE_MESSAGE(gm::LoadLayer(good_path, 2, kBudget, layer, router, err), err);
    CHECK(layer.dim == kD);
    CHECK(layer.ffn_dim == kH);
    CHECK(layer.num_experts == kE);
    CHECK_FALSE(layer.down_had32);
    for (int i = 0; i < kE - 1; ++i) CHECK(router.first[i] == nullptr);

    // Byte-exact source-to-B3 payload check.
    for (int e = 0; e < kE; ++e) {
        const auto& packed = layer.experts[static_cast<std::size_t>(e)];
        for (int r = 0; r < kH; ++r) {
            for (int b = 0; b < kD / 32; ++b) {
                const auto& p = packed.gate_up[static_cast<std::size_t>((r / 8) * (kD / 32) + b)];
                const auto off = e * kExpBytes + (r * (kD / 32) + b) * 18;
                const int lane = r % 8;
                REQUIRE(std::memcmp(&p.gd[lane], &g[off], 2) == 0);
                REQUIRE(std::memcmp(&p.ud[lane], &u[off], 2) == 0);
                for (int z = 0; z < 4; ++z) {
                    REQUIRE(std::memcmp(p.stripe[z].g[lane], &g[off + 2 + z * 4], 4) == 0);
                    REQUIRE(std::memcmp(p.stripe[z].u[lane], &u[off + 2 + z * 4], 4) == 0);
                }
            }
        }
        for (int r = 0; r < kD; ++r) {
            for (int b = 0; b < kH / 32; ++b) {
                const auto& p = packed.down[static_cast<std::size_t>((r / 8) * (kH / 32) + b)];
                const auto off = e * kExpBytes + (r * (kH / 32) + b) * 18;
                REQUIRE(std::memcmp(&p.d[r % 8], &d[off], 2) == 0);
                REQUIRE(std::memcmp(p.row[r % 8].byte, &d[off + 2], 16) == 0);
            }
        }
    }

    // 8 tokens alternating top-1 and top-2: B3/K1 vs native ggml oracle + 1T==4T bit-exact.
    RoutedMoeWorkspace ws;
    RoutedMoeTeam team1(1), team4(4);
    std::vector<float> x_tok(kD), out1(kD), out4(kD);
    double min_cos = 1.0;
    for (int t = 0; t < 8; ++t) {
        const int top_k = (t % 2 == 0) ? 1 : 2;
        for (float& v : x_tok) v = rng.NextSigned();
        const auto oracle = RunGgmlQ4MoeOracle(g, u, d, router_w, gamma, x_tok.data(),
                                               kD, kH, kE, top_k, kEps, kSharedW);
        REQUIRE(EvaluateRoutedMoeLayerWithPredispatch(layer, router, x_tok.data(), gamma.data(),
                                                      kEps, top_k, kSharedW, ws, out1.data(),
                                                      nullptr, &team1, /*num_threads=*/1, nullptr, /*allow_avx2=*/true));
        REQUIRE(EvaluateRoutedMoeLayerWithPredispatch(layer, router, x_tok.data(), gamma.data(),
                                                      kEps, top_k, kSharedW, ws, out4.data(),
                                                      nullptr, &team4, /*num_threads=*/4, nullptr, /*allow_avx2=*/true));
        CHECK(std::memcmp(out1.data(), out4.data(), out1.size() * sizeof(float)) == 0);
        min_cos = std::min(min_cos, Cosine(out1, oracle));
    }
    CHECK(min_cos >= 0.99999);

    // Optional B5 Had32 packer mode: sets down_had32 and matches 1T == 4T bitwise.
    {
        auto view_of = [&](const std::vector<unsigned char>& buf, std::uint64_t rows, std::uint64_t cols) {
            return gm::Q4TensorView{{std::as_bytes(std::span(buf))}, 0, kE, rows, cols, 18,
                                    cols / 32 * 18, kExpBytes, GGML_TYPE_Q4_0};
        };
        gm::TensorTriplet all{view_of(g, kH, kD), view_of(u, kH, kD), view_of(d, kD, kH)};
        RoutedMoeLayerPacked b5;
        REQUIRE_MESSAGE(gm::PackLayer(all, nullptr, gm::DownEncoding::RotateAndRequantizeHad32,
                                      kBudget, b5, &err), err);
        CHECK(b5.down_had32);
        REQUIRE(EvaluateRoutedMoeLayerWithPredispatch(b5, router, x_tok.data(), gamma.data(),
                                                      kEps, 2, kSharedW, ws, out1.data(), nullptr, &team1, 1, nullptr, true));
        REQUIRE(EvaluateRoutedMoeLayerWithPredispatch(b5, router, x_tok.data(), gamma.data(),
                                                      kEps, 2, kSharedW, ws, out4.data(), nullptr, &team4, 4, nullptr, true));
        CHECK(std::memcmp(out1.data(), out4.data(), out1.size() * sizeof(float)) == 0);
    }

    // 13 malformed-input rejections (outputs must stay unchanged on failure).
    auto make_view = [&](const std::vector<unsigned char>& buf, std::uint64_t e,
                         std::uint64_t rows, std::uint64_t cols) {
        return gm::Q4TensorView{{std::as_bytes(std::span(buf))}, 0, e, rows, cols, 18,
                                cols / 32 * 18, rows * (cols / 32 * 18), GGML_TYPE_Q4_0};
    };
    const gm::TensorTriplet valid_all{make_view(g, kE, kH, kD), make_view(u, kE, kH, kD), make_view(d, kE, kD, kH)};
    RoutedMoeLayerPacked fresh;
    pd::Router r_fresh{};
    // 1. Negative block index.
    CHECK_FALSE(gm::LoadLayer(good_path, -1, kBudget, fresh, r_fresh, err));
    // 2. Non-fresh destination.
    CHECK_FALSE(gm::LoadLayer(good_path, 2, kBudget, layer, r_fresh, err));
    // 3. Missing file.
    CHECK_FALSE(gm::LoadLayer(dir.file("does_not_exist.gguf"), 2, kBudget, fresh, r_fresh, err));
    // 4. Insufficient budget.
    CHECK_FALSE(gm::LoadLayer(good_path, 2, 1024u, fresh, r_fresh, err));
    // 5. Missing tensor.
    const auto miss_p = write_gguf("miss.gguf", 2, GGML_TYPE_Q4_0, kE - 1, kD, 2, true);
    CHECK_FALSE(gm::LoadLayer(miss_p, 2, kBudget, fresh, r_fresh, err));
    // 6. Wrong tensor type (Q8_0 instead of Q4_0).
    const auto bad_type_p = write_gguf("badtype.gguf", 2, GGML_TYPE_Q8_0, kE - 1, kD);
    CHECK_FALSE(gm::LoadLayer(bad_type_p, 2, kBudget, fresh, r_fresh, err));
    // 7. Wrong rank (3D/4D instead of 2D shared).
    const auto bad_rank_p = write_gguf("badrank.gguf", 2, GGML_TYPE_Q4_0, kE - 1, kD, 4);
    CHECK_FALSE(gm::LoadLayer(bad_rank_p, 2, kBudget, fresh, r_fresh, err));
    // 8. Wrong width D != 2048.
    const auto bad_d_p = write_gguf("badd.gguf", 2, GGML_TYPE_Q4_0, kE - 1, 1024);
    CHECK_FALSE(gm::LoadLayer(bad_d_p, 2, kBudget, fresh, r_fresh, err));
    // 9. Bad routed expert count E = 2 (< 3).
    const auto bad_e_p = write_gguf("bade.gguf", 2, GGML_TYPE_Q4_0, 2, kD);
    CHECK_FALSE(gm::LoadLayer(bad_e_p, 2, kBudget, fresh, r_fresh, err));
    // 10. Truncated file / short read.
    const auto trunc_p = dir.file("trunc.gguf");
    {
        std::ifstream in(good_path, std::ios::binary);
        std::vector<char> bytes_all((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        REQUIRE(bytes_all.size() > 128u);
        std::ofstream out(trunc_p, std::ios::binary);
        out.write(bytes_all.data(), static_cast<std::streamsize>(bytes_all.size() - 64u));
    }
    CHECK_FALSE(gm::LoadLayer(trunc_p, 2, kBudget, fresh, r_fresh, err));
    // 11. Non-finite binary16 scale (NaN/Inf).
    auto g_nan = g;
    g_nan[0] = 0x00u;
    g_nan[1] = 0x7Cu;  // +Inf in binary16
    gm::TensorTriplet nan_all = valid_all;
    nan_all.gate.source.memory = std::as_bytes(std::span(g_nan));
    CHECK_FALSE(gm::PackLayer(nan_all, nullptr, gm::DownEncoding::Native, kBudget, fresh, &err));
    // 12. Overlapping row stride.
    gm::TensorTriplet overlap = valid_all;
    overlap.gate.row_stride = 18u;
    CHECK_FALSE(gm::PackLayer(overlap, nullptr, gm::DownEncoding::Native, kBudget, fresh, &err));
    // 13. Non-finite router weight.
    auto bad_router = router_w;
    bad_router[0] = std::numeric_limits<float>::quiet_NaN();
    CHECK_FALSE(gm::PrepareRouter(bad_router, kE - 1, kBudget, r_fresh, &err));
    CHECK(fresh.experts.empty());
    CHECK(r_fresh.experts == 0);
}

// ---- (c) lane04 multi-slot TREE2 scratch leases + exact discrete TV == 0 + concurrent replay ----
TEST_CASE("wave15d (c): multi-slot TREE2 ScratchId, FilterSiblings, exact discrete TV==0, and 2..4 slot replay") {
    // ScratchId mapping & rejections.
    for (int n = 1; n <= 4; ++n) {
        for (int s = 0; s < n; ++s) {
            CHECK(ts::ScratchId(n, s) == n + s);
        }
        CHECK(ts::ScratchId(n, -1) == -1);
        CHECK(ts::ScratchId(n, n) == -1);
    }
    CHECK(ts::ScratchId(0, 0) == -1);
    CHECK(ts::ScratchId(5, 0) == -1);

    // FilterSiblings valid & invalid cases (nucleus before temperature, tie-break to lower token ID).
    std::array<ts::Proposal, 2> q{};
    const ts::Proposal tie_raw[2]{{20, 0.5}, {10, 0.5}};
    REQUIRE(ts::FilterSiblings(tie_raw, 0.0, 1.0, q));
    CHECK(q[0].token == 20);
    CHECK(q[0].weight == 0.0);
    CHECK(q[1].token == 10);
    CHECK(q[1].weight == 1.0);
    // Nucleus removes lower sibling when high/(high+low) >= top_p.
    const ts::Proposal nuc_raw[2]{{5, 0.92}, {6, 0.08}};
    REQUIRE(ts::FilterSiblings(nuc_raw, 0.7, 0.9, q));
    CHECK(q[0].weight == 1.0);
    CHECK(q[1].weight == 0.0);
    // Invalid inputs rejected.
    const ts::Proposal dup_raw[2]{{7, 0.5}, {7, 0.5}};
    CHECK_FALSE(ts::FilterSiblings(dup_raw, 0.7, 1.0, q));
    CHECK_FALSE(ts::FilterSiblings(tie_raw, -0.1, 1.0, q));
    CHECK_FALSE(ts::FilterSiblings(tie_raw, 0.7, 0.0, q));
    CHECK_FALSE(ts::FilterSiblings(tie_raw, 0.7, 1.1, q));

    // Exact discrete probability law (TV == 0) verified by invoking the REAL
    // ts::SequentialResidual AND ts::DrawSibling over every interior uniform draw cell.
    struct FixedUniformRng {
        std::array<double, 5> vals{};
        std::size_t idx = 0;
        std::uint64_t operator()() noexcept {
            const double u = std::clamp(vals[idx++ % vals.size()], 0.0, std::nextafter(1.0, 0.0));
            const auto mant = static_cast<std::uint64_t>(u * 9007199254740992.0);  // 2^53
            return mant << 11;
        }
    };
    struct Interval {
        double lo;
        double hi;
        double w() const noexcept { return hi - lo; }
        double mid() const noexcept { return 0.5 * (lo + hi); }
    };
    auto push_if = [](std::vector<Interval>& out, double lo, double hi) {
        if (hi > lo + 1.0e-15) out.push_back({lo, hi});
    };
    for (double temp : {0.2, 0.7, 1.0}) {
        for (double top_p : {0.9, 1.0}) {
            const ts::Proposal raw[2]{{0, 0.65}, {1, 0.35}};
            std::array<ts::Proposal, 2> qq{};
            REQUIRE(ts::FilterSiblings(raw, temp, top_p, qq));
            const std::array<double, 4> p_true{0.45, 0.40, 0.10, 0.05};
            std::array<double, 4> p_seq{0.0, 0.0, 0.0, 0.0};
            std::array<double, 4> p_draw{0.0, 0.0, 0.0, 0.0};
            int saw_acc1 = 0, saw_acc2 = 0, saw_rej = 0;

            std::vector<Interval> u0_cells;
            push_if(u0_cells, 0.0, qq[0].weight);
            push_if(u0_cells, qq[0].weight, 1.0);
            for (const Interval& c0 : u0_cells) {
                const int first_i = (c0.mid() < qq[0].weight) ? 0 : 1;
                const int second_i = 1 - first_i;
                const int tok_a = qq[first_i].token;
                const int tok_b = qq[second_i].token;
                const double q_a = qq[first_i].weight;
                const double q_b = qq[second_i].weight;
                const double acc_a = std::min(1.0, p_true[tok_a] / q_a);
                std::vector<Interval> u1_cells;
                push_if(u1_cells, 0.0, acc_a);
                push_if(u1_cells, acc_a, 1.0);

                // Conditional residual after rejecting attempt 1.
                std::array<double, 4> r1 = p_true;
                r1[tok_a] = std::max(0.0, r1[tok_a] - q_a);
                r1[tok_b] = std::max(0.0, r1[tok_b] - q_b);
                const double s1 = r1[0] + r1[1] + r1[2] + r1[3];
                for (double& v : r1) v /= s1;
                const double acc_b = (q_b > 0.0) ? std::min(1.0, r1[tok_b]) : 0.0;
                std::vector<Interval> u3_cells;
                if (q_b > 0.0) {
                    push_if(u3_cells, 0.0, acc_b);
                    push_if(u3_cells, acc_b, 1.0);
                } else {
                    u3_cells.push_back({0.0, 1.0});
                }

                // Conditional residual after rejecting attempt 2 (or attempt 1 if q_b == 0).
                std::array<double, 4> r2 = r1;
                if (q_b > 0.0) r2[tok_b] = 0.0;
                const double s2 = r2[0] + r2[1] + r2[2] + r2[3];
                std::vector<Interval> u4_cells;
                double cdf = 0.0;
                for (int v = 0; v < 4; ++v) {
                    const double pv = r2[v] / s2;
                    push_if(u4_cells, cdf, cdf + pv);
                    cdf += pv;
                }

                for (const Interval& c1 : u1_cells) {
                    if (c1.mid() < acc_a) {
                        const std::array<double, 5> u{c0.mid(), c1.mid(), 0.5, 0.5, 0.5};
                        auto p_a = p_true;
                        const ts::Draw d_seq = ts::SequentialResidual(p_a, qq, u);
                        auto p_b = p_true;
                        FixedUniformRng rng{u};
                        const ts::Draw d_drv = ts::DrawSibling(p_b, qq, false, rng);
                        REQUIRE(d_seq.token >= 0);
                        REQUIRE(d_seq.token < 4);
                        REQUIRE(d_seq.token == d_drv.token);
                        REQUIRE(d_seq.accepted == d_drv.accepted);
                        CHECK(d_seq.accepted);
                        CHECK(d_seq.attempts == 1);
                        const double w = c0.w() * c1.w();
                        p_seq[static_cast<std::size_t>(d_seq.token)] += w;
                        p_draw[static_cast<std::size_t>(d_drv.token)] += w;
                        ++saw_acc1;
                        continue;
                    }
                    for (const Interval& c3 : u3_cells) {
                        if (q_b > 0.0 && c3.mid() < acc_b) {
                            const std::array<double, 5> u{c0.mid(), c1.mid(), 0.5, c3.mid(), 0.5};
                            auto p_a = p_true;
                            const ts::Draw d_seq = ts::SequentialResidual(p_a, qq, u);
                            auto p_b = p_true;
                            FixedUniformRng rng{u};
                            const ts::Draw d_drv = ts::DrawSibling(p_b, qq, false, rng);
                            REQUIRE(d_seq.token >= 0);
                            REQUIRE(d_seq.token < 4);
                            REQUIRE(d_seq.token == d_drv.token);
                            REQUIRE(d_seq.accepted == d_drv.accepted);
                            CHECK(d_seq.accepted);
                            CHECK(d_seq.attempts == 2);
                            const double w = c0.w() * c1.w() * c3.w();
                            p_seq[static_cast<std::size_t>(d_seq.token)] += w;
                            p_draw[static_cast<std::size_t>(d_drv.token)] += w;
                            ++saw_acc2;
                            continue;
                        }
                        for (const Interval& c4 : u4_cells) {
                            const std::array<double, 5> u{c0.mid(), c1.mid(), 0.5, c3.mid(), c4.mid()};
                            auto p_a = p_true;
                            const ts::Draw d_seq = ts::SequentialResidual(p_a, qq, u);
                            auto p_b = p_true;
                            FixedUniformRng rng{u};
                            const ts::Draw d_drv = ts::DrawSibling(p_b, qq, false, rng);
                            REQUIRE(d_seq.token >= 0);
                            REQUIRE(d_seq.token < 4);
                            REQUIRE(d_seq.token == d_drv.token);
                            REQUIRE(d_seq.accepted == d_drv.accepted);
                            CHECK_FALSE(d_seq.accepted);
                            const double w = c0.w() * c1.w() * c3.w() * c4.w();
                            p_seq[static_cast<std::size_t>(d_seq.token)] += w;
                            p_draw[static_cast<std::size_t>(d_drv.token)] += w;
                            ++saw_rej;
                        }
                    }
                }
            }
            CHECK(saw_acc1 > 0);
            CHECK(saw_acc2 > 0);
            CHECK(saw_rej > 0);
            double tv_seq = 0.0, tv_draw = 0.0;
            for (int v = 0; v < 4; ++v) {
                tv_seq += std::fabs(p_seq[static_cast<std::size_t>(v)] - p_true[static_cast<std::size_t>(v)]);
                tv_draw += std::fabs(p_draw[static_cast<std::size_t>(v)] - p_true[static_cast<std::size_t>(v)]);
            }
            CHECK(0.5 * tv_seq < 1.0e-12);
            CHECK(0.5 * tv_draw < 1.0e-12);
        }
    }

    // Also verify DrawSibling matches exact greedy argmax & seeded determinism.
    std::mt19937_64 r1(123456ULL), r2(123456ULL);
    std::array<double, 4> t1{0.1, 0.5, 0.3, 0.1}, t2 = t1;
    const ts::Proposal sibs[2]{{1, 0.6}, {2, 0.4}};
    const auto dg = ts::DrawSibling(t1, sibs, true, r1);
    CHECK(dg.token == 1);
    CHECK(dg.accepted);
    const auto ds1 = ts::DrawSibling(t1, sibs, false, r1);
    const auto ds2 = ts::DrawSibling(t2, sibs, false, r2);
    CHECK(ds1.token == ds2.token);
    CHECK(ds1.accepted == ds2.accepted);

    // Live multi-slot (2..4 public slots) TREE2 concurrent worker parity & stochastic replay.
    TempDir dir;
    const auto gguf = WriteQwen3WithSidecar(dir, "qwen3_ms.gguf");
    for (int n_slots : {2, 3, 4}) {
        LoadOptions opts{};
        opts.model_path = PathToUtf8(gguf);
        opts.n_ctx = kTreeCtx;
        opts.n_gpu_layers = 0;
        opts.n_batch = kTreeBatch;
        opts.n_ubatch = kTreeBatch;
        opts.n_slots = static_cast<std::uint32_t>(n_slots);
        opts.n_threads = 1;
        opts.use_mmap = false;
        opts.kv_unified = true;
        opts.type_k = KvCacheType::kQ8_0;
        opts.type_v = KvCacheType::kQ8_0;
        opts.flash_attn = FlashAttention::kEnabled;
        opts.spec_batch_enabled = true;
        opts.spec_batch_max_slots = static_cast<std::uint32_t>(n_slots);
        opts.spec_batch_max_aggregate_draft_tokens = 32;
        opts.spec_verification_mode = SpeculativeVerificationMode::StochasticRejection;
        opts.enable_cplm_q8_pointer_keys = true;
        opts.enable_cplm_q8_projections = true;
        opts.prefix_cache = false;
        opts.startup_smoke_test = false;

        LlamaCppBackend multi;
        REQUIRE_MESSAGE(multi.Load(opts).ok(), "multi Load failed");

        LoadOptions single_opts = opts;
        single_opts.n_slots = 1;
        single_opts.spec_batch_enabled = false;
        LlamaCppBackend single;
        REQUIRE_MESSAGE(single.Load(single_opts).ok(), "single Load failed");

        // Find prompts that actually trigger CPLM TREE2 on the single-slot reference model.
        std::vector<int> good_prompts;
        for (int i = 0; i < 24 && static_cast<int>(good_prompts.size()) < n_slots; ++i) {
            GenerateRequest probe{};
            probe.prompt = BuildForkPrompt(i);
            probe.max_new_tokens = 8;
            probe.sampling.temperature = 0.0F;
            probe.spec_override = SpeculativeType::kAuto;
            probe.spec_draft_max_override = 5;
            const auto pr = single.Generate(probe, {});
            if (pr.status.ok() && pr.effective_spec_method == "cplm-tree2" && pr.draft_tokens > 0) {
                good_prompts.push_back(i);
            }
        }
        REQUIRE(static_cast<int>(good_prompts.size()) == n_slots);

        std::vector<GenerateRequest> reqs(static_cast<std::size_t>(n_slots));
        for (int s = 0; s < n_slots; ++s) {
            reqs[s].prompt = BuildForkPrompt(good_prompts[s]);
            reqs[s].max_new_tokens = 8;
            reqs[s].sampling.top_k = 4;
            reqs[s].sampling.top_p = (s % 2 == 0) ? 0.9F : 1.0F;
            reqs[s].sampling.temperature = (s == 0) ? 0.0F : 0.7F;
            reqs[s].sampling.seed = 1704000u + static_cast<std::uint32_t>(s * 17);
            // Mix one ordinary 1-row peer when n_slots >= 3.
            const bool opt_out_peer = (n_slots >= 3 && s == n_slots - 1);
            reqs[s].spec_override = opt_out_peer ? SpeculativeType::kNone : SpeculativeType::kAuto;
            reqs[s].spec_draft_max_override = opt_out_peer ? 0 : 5;
        }

        // Run isolated single-slot reference per request.
        std::vector<std::vector<Token>> ref_toks(static_cast<std::size_t>(n_slots));
        std::vector<GenerateResult> ref_res(static_cast<std::size_t>(n_slots));
        for (int s = 0; s < n_slots; ++s) {
            ref_res[s] = single.Generate(reqs[s], [&](const TokenEvent& ev) {
                if (ev.token >= 0) ref_toks[s].push_back(ev.token);
                return true;
            });
            REQUIRE_MESSAGE(ref_res[s].status.ok(), ref_res[s].status.message);
        }

        // Run concurrently across all public slots on `multi`.
        std::vector<std::vector<Token>> got_toks(static_cast<std::size_t>(n_slots));
        std::vector<std::future<GenerateResult>> futs;
        futs.reserve(static_cast<std::size_t>(n_slots));
        for (int s = 0; s < n_slots; ++s) {
            futs.push_back(std::async(std::launch::async, [&, s] {
                return multi.Generate(reqs[s], [&, s](const TokenEvent& ev) {
                    if (ev.token >= 0) got_toks[s].push_back(ev.token);
                    return true;
                });
            }));
        }
        int saw_tree_drafts = 0;
        for (int s = 0; s < n_slots; ++s) {
            const GenerateResult res = futs[s].get();
            CAPTURE(n_slots);
            CAPTURE(s);
            CAPTURE(res.effective_spec_method);
            CAPTURE(res.draft_tokens);
            CAPTURE(res.draft_accepted_tokens);
            CAPTURE(static_cast<int>(res.spec_verifier_mode));
            REQUIRE_MESSAGE(res.status.ok(), res.status.message);
            CHECK(got_toks[s] == ref_toks[s]);
            if (reqs[s].spec_override == SpeculativeType::kNone) {
                CHECK(res.draft_tokens == 0);
            } else if (res.effective_spec_method == "cplm-tree2") {
                saw_tree_drafts += res.draft_tokens;
                if (reqs[s].sampling.temperature > 0.0F) {
                    CHECK(res.spec_verifier_mode == SpeculativeVerificationMode::StochasticRejection);
                } else {
                    CHECK(res.spec_verifier_mode == SpeculativeVerificationMode::TargetMatch);
                }
            }
        }
        CAPTURE(n_slots);
        CHECK(saw_tree_drafts > 0);
    }
}

// ---- (d) NoteConcurrencyDisruption high-low-high-low interrupted cooldown ----
TEST_CASE("wave15d (d): NoteConcurrencyDisruption resets cooldown and prevents early resume") {
    constexpr std::array<SpecSuspendReason, 4> kReasons{
        SpecSuspendReason::kMultiRequestBatch,
        SpecSuspendReason::kPendingRequest,
        SpecSuspendReason::kExclusivePending,
        SpecSuspendReason::kCancelled,
    };

    for (SpecSuspendReason reason : kReasons) {
        SpeculationTransitionState st;
        SlotSpecCapability cap{};
        cap.architecture = sonder::inference::ModelArchitecture::attention_only;
        cap.configured_mode = SlotSpecMode::kSuffix;
        cap.configured_draft_max = 4;
        st.Configure(cap);
        REQUIRE(st.active_mode() == SlotSpecMode::kSuffix);

        SpeculationReactivationPolicy policy{};
        policy.cooldown_steps = 4;

        SpeculationReactivationInput low_in{};
        low_in.active_count = 1;
        low_in.pending_count = 0;
        low_in.pending_exclusive = false;
        low_in.cancelled = false;
        low_in.in_decode_phase = true;
        low_in.slot_valid = true;
        low_in.remaining_max_tokens = 32;
        low_in.remaining_ctx_tokens = 64;
        low_in.target_pos = 16;
        low_in.committed_history_len = 16;
        low_in.history_matches_target_pos = true;

        // High -> suspend.
        st.SuspendForBatch(SpecSuspendReason::kMultiRequestBatch);
        CHECK(st.suspended_for_batch());
        CHECK(st.suspend_count() == 1u);

        // Low for cooldown - 1 steps: must NOT resume.
        for (std::uint32_t i = 0; i < policy.cooldown_steps - 1u; ++i) {
            const auto dec = st.EvaluateSingleRequestStep(low_in, policy);
            CHECK_FALSE(dec.should_reactivate);
            CHECK(dec.block_reason == SpecSuspendReason::kCooldownActive);
        }
        CHECK(st.low_concurrency_steps() == policy.cooldown_steps - 1u);

        // High / disruption interrupts recovery -> resets cooldown and updates reason.
        st.NoteConcurrencyDisruption(reason);
        CHECK(st.low_concurrency_steps() == 0u);
        CHECK(st.last_suspend_reason() == reason);

        // Low again for cooldown - 1 steps: must STILL NOT resume early!
        for (std::uint32_t i = 0; i < policy.cooldown_steps - 1u; ++i) {
            const auto dec = st.EvaluateSingleRequestStep(low_in, policy);
            CHECK_FALSE(dec.should_reactivate);
            CHECK(dec.block_reason == SpecSuspendReason::kCooldownActive);
        }

        // Exact cooldown boundary: step #cooldown_steps resumes cleanly.
        const auto final_dec = st.EvaluateSingleRequestStep(low_in, policy);
        CHECK(final_dec.should_reactivate);
        CHECK(final_dec.target_mode == SlotSpecMode::kSuffix);
        st.CommitReactivation(final_dec);
        CHECK_FALSE(st.suspended_for_batch());
        CHECK(st.reactivation_count() == 1u);
        // When not suspended, NoteConcurrencyDisruption resets steps without overwriting reason.
        const auto saved_reason = st.last_suspend_reason();
        st.NoteConcurrencyDisruption(SpecSuspendReason::kPendingRequest);
        CHECK(st.low_concurrency_steps() == 0u);
        CHECK(st.last_suspend_reason() == saved_reason);
    }

    // Live 2-slot worker concurrency + cancellation disruption integration check:
    // overlapping CPLM TREE2 requests where peer cancels mid-decode leave survivor exact.
    TempDir dir;
    const auto gguf = WriteQwen3WithSidecar(dir, "qwen3_disrupt.gguf");
    LoadOptions opts{};
    opts.model_path = PathToUtf8(gguf);
    opts.n_ctx = kTreeCtx;
    opts.n_gpu_layers = 0;
    opts.n_batch = kTreeBatch;
    opts.n_ubatch = kTreeBatch;
    opts.n_slots = 2;
    opts.n_threads = 1;
    opts.use_mmap = false;
    opts.kv_unified = true;
    opts.type_k = KvCacheType::kQ8_0;
    opts.type_v = KvCacheType::kQ8_0;
    opts.flash_attn = FlashAttention::kEnabled;
    opts.spec_batch_enabled = true;
    opts.spec_batch_max_slots = 2;
    opts.spec_batch_max_aggregate_draft_tokens = 24;
    opts.spec_verification_mode = SpeculativeVerificationMode::StochasticRejection;
    opts.enable_cplm_q8_pointer_keys = true;
    opts.enable_cplm_q8_projections = true;
    opts.prefix_cache = false;
    opts.startup_smoke_test = false;

    LlamaCppBackend multi;
    REQUIRE_MESSAGE(multi.Load(opts).ok(), "multi Load failed");
    LoadOptions single_opts = opts;
    single_opts.n_slots = 1;
    single_opts.spec_batch_enabled = false;
    LlamaCppBackend single;
    REQUIRE_MESSAGE(single.Load(single_opts).ok(), "single Load failed");

    GenerateRequest req0{};
    req0.prompt = BuildForkPrompt(0);
    req0.max_new_tokens = 12;
    req0.sampling.temperature = 0.0F;
    req0.spec_override = SpeculativeType::kAuto;
    req0.spec_draft_max_override = 5;
    std::vector<Token> ref0;
    const auto rr0 = single.Generate(req0, [&](const TokenEvent& ev) {
        if (ev.token >= 0) ref0.push_back(ev.token);
        return true;
    });
    REQUIRE_MESSAGE(rr0.status.ok(), rr0.status.message);

    GenerateRequest req1 = req0;
    req1.prompt = BuildForkPrompt(1);
    std::vector<Token> got0, got1;
    auto f0 = std::async(std::launch::async, [&] {
        return multi.Generate(req0, [&](const TokenEvent& ev) {
            if (ev.token >= 0) got0.push_back(ev.token);
            return true;
        });
    });
    auto f1 = std::async(std::launch::async, [&] {
        return multi.Generate(req1, [&](const TokenEvent& ev) {
            if (ev.token >= 0) got1.push_back(ev.token);
            return got1.size() < 2u;  // mid-decode cancellation while req0 continues
        });
    });
    const GenerateResult res0 = f0.get();
    const GenerateResult res1 = f1.get();
    REQUIRE_MESSAGE(res0.status.ok(), res0.status.message);
    CHECK(res0.stop_reason == StopReason::kMaxTokens);
    CHECK(got0 == ref0);
    CHECK(res1.stop_reason == StopReason::kCancelled);
    CHECK(got1.size() == 2u);

    // Live worker cooldown-reset RED/GREEN proof (matching wave19/lane04):
    // Plain 2-slot Qwen3 (no CPLM sidecar) with spec_type="ngram", cooldown=4, min_remaining_history=16.
    // Control (21 tokens): peer forces initial batch suspension, finishes; on quiet step 4 (remaining=17>=16)
    //   ngram reactivates (`effective_spec_method == "ngram"`, `spec_transitioned_during_request == true`).
    // Disrupted (21 tokens): identical initial suspension, then a self-cancelling pending peer arrives at
    //   token 3 (`low_concurrency_steps` reset to 0 by `note_pending_disruption`); by the 4th fresh quiet
    //   step `remaining < 16`, so ngram MUST stay off (`effective_spec_method == "none"`).
    {
        const auto plain_gguf = dir.file("qwen3_plain_ngram.gguf");
        std::filesystem::copy_file(gguf, plain_gguf, std::filesystem::copy_options::overwrite_existing);

        LoadOptions ng_opts{};
        ng_opts.model_path = PathToUtf8(plain_gguf);
        ng_opts.n_ctx = kTreeCtx;
        ng_opts.n_gpu_layers = 0;
        ng_opts.n_batch = kTreeBatch;
        ng_opts.n_ubatch = kTreeBatch;
        ng_opts.n_slots = 2;
        ng_opts.n_threads = 1;
        ng_opts.use_mmap = false;
        ng_opts.spec_type = "ngram";
        ng_opts.spec_draft_max = 4;
        ng_opts.spec_reactivation_cooldown_steps = 4;
        ng_opts.prefix_cache = false;
        ng_opts.startup_smoke_test = false;

        auto run_scenario = [&](bool inject_disruption) -> GenerateResult {
            LlamaCppBackend be;
            REQUIRE_MESSAGE(be.Load(ng_opts).ok(), "ngram backend Load failed");

            GenerateRequest peer{};
            peer.prompt = {15, 20, 21, 22, 23, 24};
            peer.max_new_tokens = 2;
            peer.sampling.temperature = 0.0F;
            peer.spec_override = SpeculativeType::kNone;

            GenerateRequest target{};
            target.prompt = BuildForkPrompt(0);
            target.max_new_tokens = 21;
            target.sampling.temperature = 0.0F;
            target.spec_override = SpeculativeType::kNgram;

            GenerateRequest dp = peer;
            dp.max_new_tokens = 1;
            std::future<GenerateResult> target_fut;
            std::atomic<bool> target_started{false};
            std::atomic<int> peer_toks{0};
            std::future<GenerateResult> disrupt_fut;
            std::atomic<bool> disrupt_started{false};
            std::atomic<bool> disrupt_done{false};
            std::atomic<int> target_toks{0};

            auto peer_res = be.Generate(peer, [&](const TokenEvent& ev) {
                if (ev.token < 0) return true;
                if (peer_toks.fetch_add(1) == 0 && !target_started.exchange(true)) {
                    // Enqueue target while peer is still active so both hit Case B and suspend target.
                    target_fut = std::async(std::launch::async, [&] {
                        return be.Generate(target, [&](const TokenEvent& tev) {
                            if (tev.token < 0) return true;
                            const int n = target_toks.fetch_add(1) + 1;
                            if (inject_disruption && n == 3 && !disrupt_started.exchange(true)) {
                                // Enqueue a self-cancelling pending peer after 2 quiet steps to reset cooldown.
                                const auto before_qc = be.GetQueueStats().cancelled_pending_requests;
                                auto cancel_armed = std::make_shared<std::atomic<bool>>(false);
                                disrupt_fut = std::async(std::launch::async, [&, cancel_armed] {
                                    auto dr = be.Generate(dp, {}, [cancel_armed] {
                                        // Allow initial pre-enqueue check to pass, then self-cancel inside the queue.
                                        return cancel_armed->exchange(true, std::memory_order_acq_rel);
                                    });
                                    disrupt_done.store(true, std::memory_order_release);
                                    return dr;
                                });
                                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                                while (std::chrono::steady_clock::now() < deadline) {
                                    const auto qs = be.GetQueueStats();
                                    if (qs.pending_requests > 0u ||
                                        qs.cancelled_pending_requests > before_qc ||
                                        cancel_armed->load(std::memory_order_acquire) ||
                                        disrupt_done.load(std::memory_order_acquire)) {
                                        break;
                                    }
                                    std::this_thread::yield();
                                }
                            }
                            return true;
                        });
                    });
                    const auto target_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                    while (std::chrono::steady_clock::now() < target_deadline) {
                        if (be.GetQueueStats().pending_requests > 0u) break;
                        std::this_thread::yield();
                    }
                }
                return true;
            });
            REQUIRE_MESSAGE(peer_res.status.ok(), peer_res.status.message);
            REQUIRE(target_fut.valid());
            const GenerateResult res = target_fut.get();
            if (disrupt_fut.valid()) {
                const auto dr = disrupt_fut.get();
                CHECK(dr.stop_reason == StopReason::kCancelled);
            }
            return res;
        };

        const GenerateResult control = run_scenario(/*inject_disruption=*/false);
        const GenerateResult disrupted = run_scenario(/*inject_disruption=*/true);
        CAPTURE(static_cast<int>(control.stop_reason));
        CAPTURE(control.generated_tokens);
        CAPTURE(control.effective_spec_method);
        CAPTURE(control.spec_fallback_reason);
        CAPTURE(control.spec_transitioned_during_request);
        CAPTURE(static_cast<int>(disrupted.stop_reason));
        CAPTURE(disrupted.generated_tokens);
        CAPTURE(disrupted.effective_spec_method);
        CAPTURE(disrupted.spec_fallback_reason);
        CAPTURE(disrupted.spec_transitioned_during_request);
        REQUIRE_MESSAGE(control.status.ok(), control.status.message);
        REQUIRE_MESSAGE(disrupted.status.ok(), disrupted.status.message);
        CHECK(control.spec_transitioned_during_request);
        CHECK(control.effective_spec_method == "ngram");
        CHECK(disrupted.effective_spec_method == "none");
    }
}
