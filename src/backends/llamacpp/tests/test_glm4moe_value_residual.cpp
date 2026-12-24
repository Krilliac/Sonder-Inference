// Tests for SI patch 0008 (third_party/ggml-patches/0008-glm4moe-value-residual.patch): the optional
// ResFormer value residual of the glm4moe architecture, v = lam*v + (1-lam)*v_first, where v_first
// is layer 0's V. No model weights are needed: every case writes a tiny glm4moe GGUF (3 experts,
// top-2 routing, 1 shared expert, matching Orrery 3x1 layout) with deterministic pseudo-random F32
// tensors, then loads it through SI's LlamaCppBackend::Load or llama.cpp's C API.

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "ggml.h"
#include "gguf.h"
#include "llama.h"
#include "llama_batch_compat.hpp"
#include "sonder/backends/llamacpp/llamacpp_backend.h"
#include <doctest/doctest.h>

using namespace sonder::backends::llamacpp;

namespace {

std::string PathToUtf8(const std::filesystem::path& p) {
    const std::u8string u = p.u8string();
    return std::string(u.begin(), u.end());
}

struct GgufDeleter {
    void operator()(gguf_context* ctx) const noexcept {
        if (ctx != nullptr) gguf_free(ctx);
    }
};
using GgufPtr = std::unique_ptr<gguf_context, GgufDeleter>;

struct GgmlDeleter {
    void operator()(ggml_context* g) const noexcept {
        if (g != nullptr) ggml_free(g);
    }
};

class TempDir {
public:
    TempDir() {
        static std::atomic<std::uint64_t> seq{0};
        const auto ticks = static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
        dir_ = std::filesystem::temp_directory_path() /
               ("sonder-test-glm4moe-vr-" + std::to_string(ticks) + "-" +
                std::to_string(seq.fetch_add(1, std::memory_order_relaxed)));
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

constexpr std::int64_t kEmbd = 32;
constexpr std::int64_t kHead = 2;
constexpr std::int64_t kHeadKv = 2;
constexpr std::int64_t kHeadDim = 16;
constexpr std::int64_t kFf = 32;
constexpr std::int64_t kVocab = 8;
constexpr std::int64_t kLayers = 3;
constexpr std::int64_t kExperts = 3;
constexpr std::int64_t kExpertsUsed = 2;

struct Coefficient {
    float value = 1.0F;
    bool omit = false;
    bool two_elems = false;
    bool as_f16 = false;
};

struct FixtureSpec {
    std::optional<bool> value_residual_flag;
    std::vector<Coefficient> coefficients;
    std::int64_t layers = kLayers;
    bool v_bias = false;
    std::optional<std::uint32_t> nextn_predict_layers;
};

class Lcg {
public:
    float next() {
        state_ = state_ * 6364136223846793005ULL + 1442695040888963407ULL;
        const auto hi = static_cast<std::uint32_t>(state_ >> 40);
        return (static_cast<float>(hi) / 16777216.0F) - 0.5F;
    }

private:
    std::uint64_t state_ = 0x9e3779b97f4a7c15ULL;
};

std::filesystem::path WriteGlm4MoeGguf(const TempDir& dir, const std::string& filename, const FixtureSpec& spec) {
    GgufPtr ctx(gguf_init_empty());
    REQUIRE(ctx != nullptr);
    const std::string arch = "glm4moe";
    gguf_set_val_str(ctx.get(), "general.architecture", arch.c_str());
    gguf_set_val_str(ctx.get(), "general.name", "glm4moe-value-residual-tiny");

    auto set_u32 = [&](const char* suffix, std::uint32_t v) {
        gguf_set_val_u32(ctx.get(), (arch + "." + suffix).c_str(), v);
    };
    set_u32("context_length", 128);
    set_u32("embedding_length", static_cast<std::uint32_t>(kEmbd));
    set_u32("block_count", static_cast<std::uint32_t>(spec.layers));
    set_u32("feed_forward_length", static_cast<std::uint32_t>(kFf));
    set_u32("expert_feed_forward_length", static_cast<std::uint32_t>(kFf));
    set_u32("expert_count", static_cast<std::uint32_t>(kExperts));
    set_u32("expert_used_count", static_cast<std::uint32_t>(kExpertsUsed));
    set_u32("expert_shared_count", 1);
    set_u32("leading_dense_block_count", 0);
    set_u32("expert_gating_func", 1);  // SOFTMAX
    gguf_set_val_bool(ctx.get(), (arch + ".expert_weights_norm").c_str(), true);
    gguf_set_val_f32(ctx.get(), (arch + ".expert_weights_scale").c_str(), 1.0F);
    set_u32("attention.head_count", static_cast<std::uint32_t>(kHead));
    set_u32("attention.head_count_kv", static_cast<std::uint32_t>(kHeadKv));
    set_u32("attention.key_length", static_cast<std::uint32_t>(kHeadDim));
    set_u32("attention.value_length", static_cast<std::uint32_t>(kHeadDim));
    set_u32("rope.dimension_count", static_cast<std::uint32_t>(kHeadDim));
    gguf_set_val_f32(ctx.get(), (arch + ".attention.layer_norm_rms_epsilon").c_str(), 1e-6F);
    if (spec.nextn_predict_layers.has_value()) set_u32("nextn_predict_layers", *spec.nextn_predict_layers);
    if (spec.value_residual_flag.has_value()) {
        gguf_set_val_bool(ctx.get(), (arch + ".attention.value_residual").c_str(), *spec.value_residual_flag);
    }

    gguf_set_val_str(ctx.get(), "tokenizer.ggml.model", "gpt2");
    const char* tokens[kVocab] = {"<|endoftext|>", "a", "b", "ab", "c", "d", "e", "f"};
    gguf_set_arr_str(ctx.get(), "tokenizer.ggml.tokens", tokens, kVocab);
    const std::int32_t token_types[kVocab] = {3, 1, 1, 1, 1, 1, 1, 1};
    gguf_set_arr_data(ctx.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, token_types, kVocab);
    const char* merges[1] = {"a b"};
    gguf_set_arr_str(ctx.get(), "tokenizer.ggml.merges", merges, 1);
    gguf_set_val_u32(ctx.get(), "tokenizer.ggml.eos_token_id", 0);

    ggml_init_params gparams{std::size_t{8} << 20, nullptr, /*no_alloc=*/false};
    std::unique_ptr<ggml_context, GgmlDeleter> gctx(ggml_init(gparams));
    REQUIRE(gctx != nullptr);

    Lcg rng;
    auto add_random = [&](ggml_tensor* t, const std::string& name, float scale) {
        REQUIRE(t != nullptr);
        ggml_set_name(t, name.c_str());
        auto* data = static_cast<float*>(t->data);
        const std::int64_t n = ggml_nelements(t);
        for (std::int64_t i = 0; i < n; ++i) data[i] = rng.next() * scale;
        gguf_add_tensor(ctx.get(), t);
    };
    auto add_const = [&](ggml_tensor* t, const std::string& name, float val) {
        REQUIRE(t != nullptr);
        ggml_set_name(t, name.c_str());
        auto* data = static_cast<float*>(t->data);
        const std::int64_t n = ggml_nelements(t);
        for (std::int64_t i = 0; i < n; ++i) data[i] = val;
        gguf_add_tensor(ctx.get(), t);
    };

    add_random(ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, kEmbd, kVocab), "token_embd.weight", 2.0F);
    add_const(ggml_new_tensor_1d(gctx.get(), GGML_TYPE_F32, kEmbd), "output_norm.weight", 1.0F);

    for (std::int64_t i = 0; i < spec.layers; ++i) {
        const std::string b = "blk." + std::to_string(i) + ".";
        add_const(ggml_new_tensor_1d(gctx.get(), GGML_TYPE_F32, kEmbd), b + "attn_norm.weight", 1.0F);
        add_random(ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, kEmbd, kHeadDim * kHead), b + "attn_q.weight", 1.0F);
        add_random(ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, kEmbd, kHeadDim * kHeadKv), b + "attn_k.weight", 1.0F);
        add_random(ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, kEmbd, kHeadDim * kHeadKv), b + "attn_v.weight", 1.0F);
        add_random(ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, kHeadDim * kHead, kEmbd), b + "attn_output.weight", 1.0F);
        add_const(ggml_new_tensor_1d(gctx.get(), GGML_TYPE_F32, kHeadDim), b + "attn_q_norm.weight", 1.0F);
        add_const(ggml_new_tensor_1d(gctx.get(), GGML_TYPE_F32, kHeadDim), b + "attn_k_norm.weight", 1.0F);
        add_const(ggml_new_tensor_1d(gctx.get(), GGML_TYPE_F32, kEmbd), b + "post_attention_norm.weight", 1.0F);

        add_random(ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, kEmbd, kExperts), b + "ffn_gate_inp.weight", 0.5F);
        add_const(ggml_new_tensor_1d(gctx.get(), GGML_TYPE_F32, kExperts), b + "exp_probs_b.bias", 0.0F);
        add_random(ggml_new_tensor_3d(gctx.get(), GGML_TYPE_F32, kEmbd, kFf, kExperts), b + "ffn_gate_exps.weight", 0.5F);
        add_random(ggml_new_tensor_3d(gctx.get(), GGML_TYPE_F32, kFf, kEmbd, kExperts), b + "ffn_down_exps.weight", 0.5F);
        add_random(ggml_new_tensor_3d(gctx.get(), GGML_TYPE_F32, kEmbd, kFf, kExperts), b + "ffn_up_exps.weight", 0.5F);
        add_random(ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, kEmbd, kFf), b + "ffn_gate_shexp.weight", 0.5F);
        add_random(ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, kFf, kEmbd), b + "ffn_down_shexp.weight", 0.5F);
        add_random(ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, kEmbd, kFf), b + "ffn_up_shexp.weight", 0.5F);
    }

    if (spec.v_bias) {
        add_random(ggml_new_tensor_1d(gctx.get(), GGML_TYPE_F32, kHeadDim * kHeadKv), "blk.1.attn_v.bias", 0.5F);
    }

    for (std::size_t k = 0; k < spec.coefficients.size(); ++k) {
        const Coefficient& c = spec.coefficients[k];
        if (c.omit) continue;
        const std::string name = "blk." + std::to_string(k + 1) + ".attn_v_residual.weight";
        ggml_tensor* t = nullptr;
        if (c.two_elems) {
            t = ggml_new_tensor_1d(gctx.get(), GGML_TYPE_F32, 2);
            static_cast<float*>(t->data)[1] = c.value;
        } else if (c.as_f16) {
            t = ggml_new_tensor_1d(gctx.get(), GGML_TYPE_F16, 1);
        } else {
            t = ggml_new_tensor_1d(gctx.get(), GGML_TYPE_F32, 1);
        }
        REQUIRE(t != nullptr);
        ggml_set_name(t, name.c_str());
        if (c.as_f16) {
            *static_cast<ggml_fp16_t*>(t->data) = ggml_fp32_to_fp16(c.value);
        } else {
            *static_cast<float*>(t->data) = c.value;
        }
        gguf_add_tensor(ctx.get(), t);
    }

    const std::filesystem::path out = dir.file(filename);
    REQUIRE(gguf_write_to_file(ctx.get(), PathToUtf8(out).c_str(), /*only_meta=*/false));
    return out;
}

FixtureSpec ResidualSpec(const std::vector<float>& lambdas) {
    FixtureSpec s;
    s.value_residual_flag = true;
    for (const float v : lambdas) {
        Coefficient c;
        c.value = v;
        s.coefficients.push_back(c);
    }
    return s;
}

LoadOptions TinyLoadOptions(const std::filesystem::path& path) {
    LoadOptions o;
    o.model_path = path.string();
    o.n_ctx = 64;
    o.n_gpu_layers = 0;
    o.n_threads = 2;
    return o;
}

std::vector<float> RunLogits(const std::filesystem::path& path, const std::vector<llama_token>& tokens) {
    static std::once_flag init_once;
    std::call_once(init_once, [] { llama_backend_init(); });

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model* model = llama_model_load_from_file(PathToUtf8(path).c_str(), mp);
    REQUIRE(model != nullptr);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 64;
    cp.n_batch = 64;
    cp.n_threads = 2;
    cp.n_threads_batch = 2;
    llama_context* ctx = llama_init_from_model(model, cp);
    REQUIRE(ctx != nullptr);

    std::vector<llama_token> mut_tokens = tokens;
    llama_batch batch = llama_batch_get_one(mut_tokens.data(), static_cast<std::int32_t>(mut_tokens.size()));
    const int rc = llama_decode(ctx, batch);
    REQUIRE(rc == 0);
    const float* logits = llama_get_logits_ith(ctx, static_cast<std::int32_t>(tokens.size()) - 1);
    REQUIRE(logits != nullptr);
    std::vector<float> out(logits, logits + kVocab);
    llama_free(ctx);
    llama_model_free(model);
    return out;
}

float MaxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
    REQUIRE(a.size() == b.size());
    float m = 0.0F;
    for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

std::uint32_t QuantizeGlm(const std::filesystem::path& in, const std::filesystem::path& out,
                          const std::vector<llama_model_kv_override>& overrides,
                          const std::vector<std::int32_t>& prune_layers) {
    llama_model_quantize_params qp = llama_model_quantize_default_params();
    qp.ftype = LLAMA_FTYPE_MOSTLY_Q8_0;
    qp.nthread = 2;
    qp.allow_requantize = true;
    std::vector<llama_model_kv_override> kvs = overrides;
    if (!kvs.empty()) {
        kvs.push_back({});
        qp.kv_overrides = kvs.data();
    }
    std::vector<std::int32_t> pr = prune_layers;
    if (!pr.empty()) {
        pr.push_back(-1);
        qp.prune_layers = pr.data();
    }
    return llama_model_quantize(PathToUtf8(in).c_str(), PathToUtf8(out).c_str(), &qp);
}

llama_model_kv_override BoolOvr(const char* key, bool val) {
    llama_model_kv_override o{};
    std::snprintf(o.key, sizeof(o.key), "%s", key);
    o.tag = LLAMA_KV_OVERRIDE_TYPE_BOOL;
    o.val_bool = val;
    return o;
}

llama_model_kv_override IntOvr(const char* key, std::int64_t val) {
    llama_model_kv_override o{};
    std::snprintf(o.key, sizeof(o.key), "%s", key);
    o.tag = LLAMA_KV_OVERRIDE_TYPE_INT;
    o.val_i64 = val;
    return o;
}

}  // namespace

TEST_CASE("glm4moe value residual: lam=1 matches no-flag baseline and lam!=1 diverges") {
    TempDir dir;
    FixtureSpec base_spec;
    const auto base = WriteGlm4MoeGguf(dir, "base.gguf", base_spec);
    const auto lam1 = WriteGlm4MoeGguf(dir, "lam1.gguf", ResidualSpec({1.0F, 1.0F}));
    const auto lam_mix = WriteGlm4MoeGguf(dir, "lam_mix.gguf", ResidualSpec({0.35F, -1.25F}));

    const std::vector<llama_token> prompt = {1, 2, 4, 5};
    const auto y_base = RunLogits(base, prompt);
    const auto y_lam1 = RunLogits(lam1, prompt);
    const auto y_mix = RunLogits(lam_mix, prompt);

    CHECK(MaxAbsDiff(y_base, y_lam1) < 1e-5F);
    CHECK(MaxAbsDiff(y_base, y_mix) > 1e-3F);
}

TEST_CASE("glm4moe value residual: loader refuses invalid specs") {
    TempDir dir;
    auto expect_fail = [&](const std::string& name, const FixtureSpec& spec) {
        const auto p = WriteGlm4MoeGguf(dir, name, spec);
        LlamaCppBackend be;
        CHECK_FALSE(be.Load(TinyLoadOptions(p)).ok());
    };

    SUBCASE("missing coefficient") {
        auto s = ResidualSpec({0.5F, 0.5F});
        s.coefficients[1].omit = true;
        expect_fail("missing.gguf", s);
    }
    SUBCASE("wrong shape [2]") {
        auto s = ResidualSpec({0.5F, 0.5F});
        s.coefficients[0].two_elems = true;
        expect_fail("shape2.gguf", s);
    }
    SUBCASE("wrong type F16") {
        auto s = ResidualSpec({0.5F, 0.5F});
        s.coefficients[0].as_f16 = true;
        expect_fail("f16.gguf", s);
    }
    SUBCASE("non-finite NaN") {
        expect_fail("nan.gguf", ResidualSpec({std::numeric_limits<float>::quiet_NaN(), 0.5F}));
    }
    SUBCASE("v bias refused") {
        auto s = ResidualSpec({0.5F, 0.5F});
        s.v_bias = true;
        expect_fail("vbias.gguf", s);
    }
    SUBCASE("single layer refused") {
        FixtureSpec s;
        s.value_residual_flag = true;
        s.layers = 1;
        expect_fail("onelayer.gguf", s);
    }
    SUBCASE("nextn refused") {
        auto s = ResidualSpec({0.5F, 0.5F});
        s.nextn_predict_layers = 1;
        expect_fail("nextn.gguf", s);
    }
}

TEST_CASE("glm4moe value residual quantizer: Q8_0 preserves F32 scalars and refuses prune/overrides") {
    TempDir dir;
    const auto in = WriteGlm4MoeGguf(dir, "q-in.gguf", ResidualSpec({0.25F, -1.5F}));
    const auto out = dir.file("q-out.gguf");
    REQUIRE(QuantizeGlm(in, out, {}, {}) == 0u);

    LlamaCppBackend be;
    REQUIRE(be.Load(TinyLoadOptions(out)).ok());
    CHECK(QuantizeGlm(in, dir.file("q-prune.gguf"), {}, {1}) != 0u);
    CHECK(QuantizeGlm(in, dir.file("q-ovr-vr.gguf"), {BoolOvr("glm4moe.attention.value_residual", false)}, {}) != 0u);
    CHECK(QuantizeGlm(in, dir.file("q-ovr-bc.gguf"), {IntOvr("glm4moe.block_count", 2)}, {}) != 0u);
}
