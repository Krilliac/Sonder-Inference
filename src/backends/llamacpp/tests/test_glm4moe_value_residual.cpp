// Tests for SI patch 0008 (third_party/ggml-patches/0008-glm4moe-value-residual.patch): the optional
// ResFormer value residual of the glm4moe architecture, v = lam*v + (1-lam)*v_first, where v_first
// is layer 0's V. No model weights are needed: every case writes a tiny glm4moe GGUF (3 experts,
// top-2 routing, 1 shared expert, matching Orrery 3x1 layout, plus a hybrid leading-dense layout)
// with deterministic pseudo-random F32 tensors, then loads it through SI's LlamaCppBackend::Load
// (load path and refusals) or through llama.cpp's C API (logits).
//
// Every positive case below needs the patch: stock llama.cpp v1.1.1 ignores the flag, counts the
// blk.<i>.attn_v_residual.weight tensors as unexpected and refuses the load, so it cannot satisfy
// the load checks, the numeric identity or the lam != 1 divergence.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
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

// How a coefficient tensor is written for layer i (1..layers-1).
struct Coefficient {
    float value = 1.0F;
    bool omit = false;       // leave the tensor out of the file
    bool two_elems = false;  // write shape [2] instead of [1]
    bool as_f16 = false;     // write F16 instead of F32
};

struct FixtureSpec {
    // nullopt: the key is not written at all; otherwise the bool written.
    std::optional<bool> value_residual_flag;
    // One entry per layer 1..layers-1 when the coefficient tensors are written at all.
    std::vector<Coefficient> coefficients;
    std::int64_t layers = kLayers;
    std::int64_t leading_dense_blocks = 0;
    bool extra_layer0_coeff = false;  // adds unexpected blk.0.attn_v_residual.weight
    bool v_bias = false;              // adds blk.1.attn_v.bias
    bool qkv_bias = false;            // adds blk.1.attn_qkv.bias
    std::optional<std::uint32_t> nextn_predict_layers;
};

// Deterministic generator for the base weights. It is advanced only by base tensors, in a fixed
// order, so two fixtures that differ in flag and coefficients carry bit-identical base weights.
class Lcg {
public:
    float next() {
        state_ = state_ * 6364136223846793005ULL + 1442695040888963407ULL;
        const auto hi = static_cast<std::uint32_t>(state_ >> 40);  // 24 bits
        return (static_cast<float>(hi) / 16777216.0F) - 0.5F;      // [-0.5, 0.5)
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
    set_u32("leading_dense_block_count", static_cast<std::uint32_t>(spec.leading_dense_blocks));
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

        if (i < spec.leading_dense_blocks) {
            add_random(ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, kEmbd, kFf), b + "ffn_gate.weight", 0.5F);
            add_random(ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, kFf, kEmbd), b + "ffn_down.weight", 0.5F);
            add_random(ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, kEmbd, kFf), b + "ffn_up.weight", 0.5F);
        } else {
            add_random(ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, kEmbd, kExperts), b + "ffn_gate_inp.weight", 0.5F);
            add_const(ggml_new_tensor_1d(gctx.get(), GGML_TYPE_F32, kExperts), b + "exp_probs_b.bias", 0.0F);
            add_random(ggml_new_tensor_3d(gctx.get(), GGML_TYPE_F32, kEmbd, kFf, kExperts), b + "ffn_gate_exps.weight", 0.5F);
            add_random(ggml_new_tensor_3d(gctx.get(), GGML_TYPE_F32, kFf, kEmbd, kExperts), b + "ffn_down_exps.weight", 0.5F);
            add_random(ggml_new_tensor_3d(gctx.get(), GGML_TYPE_F32, kEmbd, kFf, kExperts), b + "ffn_up_exps.weight", 0.5F);
            add_random(ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, kEmbd, kFf), b + "ffn_gate_shexp.weight", 0.5F);
            add_random(ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, kFf, kEmbd), b + "ffn_down_shexp.weight", 0.5F);
            add_random(ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, kEmbd, kFf), b + "ffn_up_shexp.weight", 0.5F);
        }
    }

    // Biases the value residual refuses; their values are irrelevant, only the names matter.
    if (spec.v_bias) {
        add_random(ggml_new_tensor_1d(gctx.get(), GGML_TYPE_F32, kHeadDim * kHeadKv), "blk.1.attn_v.bias", 0.5F);
    }
    if (spec.qkv_bias) {
        add_random(ggml_new_tensor_1d(gctx.get(), GGML_TYPE_F32, kHeadDim * (kHead + 2 * kHeadKv)),
                   "blk.1.attn_qkv.bias", 0.5F);
    }

    if (spec.extra_layer0_coeff) {
        add_const(ggml_new_tensor_1d(gctx.get(), GGML_TYPE_F32, 1), "blk.0.attn_v_residual.weight", 1.0F);
    }

    // Coefficients are written last and never advance the generator.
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

FixtureSpec ResidualSpec(const std::vector<float>& lambdas, std::int64_t leading_dense_blocks = 0) {
    FixtureSpec s;
    s.value_residual_flag = true;
    s.leading_dense_blocks = leading_dense_blocks;
    for (const float v : lambdas) {
        Coefficient c;
        c.value = v;
        s.coefficients.push_back(c);
    }
    return s;
}

std::vector<std::uint8_t> ReadFileBytes(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    REQUIRE(in.good());
    return std::vector<std::uint8_t>(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>{});
}

void AppendLe(std::vector<std::uint8_t>& out, std::uint64_t v, int bytes) {
    for (int i = 0; i < bytes; ++i) out.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xffU));
}

// Rewrites the GGUF header in-place so the named [1] tensor is stored with n_dims = 2, ne = [1, 1]
// (gguf_add_tensor/gguf_write_to_file strip trailing size-1 dims via ggml_n_dims()).
void PatchCoefficientToRank2(const std::filesystem::path& path, const std::string& tensor_name) {
    const std::vector<std::uint8_t> old = ReadFileBytes(path);
    std::size_t old_data_offset = 0;
    {
        GgufPtr g(gguf_init_from_file(PathToUtf8(path).c_str(), gguf_init_params{/*no_alloc=*/true, nullptr}));
        REQUIRE(g != nullptr);
        const std::int64_t id = gguf_find_tensor(g.get(), tensor_name.c_str());
        REQUIRE(id >= 0);
        REQUIRE(gguf_get_tensor_ne(g.get(), id)[0] == 1);
        old_data_offset = gguf_get_data_offset(g.get());
    }
    std::vector<std::uint8_t> needle;
    AppendLe(needle, tensor_name.size(), 8);
    needle.insert(needle.end(), tensor_name.begin(), tensor_name.end());
    const auto hit = std::search(old.begin(), old.end(), needle.begin(), needle.end());
    REQUIRE(hit != old.end());
    const std::size_t dims_pos = static_cast<std::size_t>(hit - old.begin()) + needle.size();
    REQUIRE(old[dims_pos] == 1);
    const std::size_t ne0_end = dims_pos + 4 + 8;
    std::vector<std::uint8_t> head(old.begin(), old.begin() + static_cast<std::ptrdiff_t>(dims_pos));
    AppendLe(head, 2, 4);
    head.insert(head.end(), old.begin() + static_cast<std::ptrdiff_t>(dims_pos + 4),
                old.begin() + static_cast<std::ptrdiff_t>(ne0_end));
    AppendLe(head, 1, 8);
    head.insert(head.end(), old.begin() + static_cast<std::ptrdiff_t>(ne0_end),
                old.begin() + static_cast<std::ptrdiff_t>(old_data_offset));
    const std::vector<std::uint8_t> data(old.begin() + static_cast<std::ptrdiff_t>(old_data_offset), old.end());
    bool written = false;
    for (const std::size_t candidate : {old_data_offset, old_data_offset + 32}) {
        std::vector<std::uint8_t> file = head;
        if (candidate < file.size() &&
            !std::all_of(file.begin() + static_cast<std::ptrdiff_t>(candidate), file.end(),
                         [](std::uint8_t v) { return v == 0; })) {
            continue;
        }
        file.resize(candidate, 0);
        file.insert(file.end(), data.begin(), data.end());
        {
            std::ofstream out(path, std::ios::binary | std::ios::trunc);
            REQUIRE(out.good());
            out.write(reinterpret_cast<const char*>(file.data()), static_cast<std::streamsize>(file.size()));
        }
        GgufPtr g(gguf_init_from_file(PathToUtf8(path).c_str(), gguf_init_params{/*no_alloc=*/true, nullptr}));
        if (g != nullptr && gguf_get_data_offset(g.get()) == candidate) {
            const std::int64_t id = gguf_find_tensor(g.get(), tensor_name.c_str());
            REQUIRE(id >= 0);
            REQUIRE(ReadFileBytes(path)[dims_pos] == 2);
            written = true;
            break;
        }
    }
    REQUIRE_MESSAGE(written, "could not rewrite the GGUF header with a rank-2 coefficient");
}

std::mutex g_glm_log_mutex;
std::string g_glm_log_text;

void CaptureGlmLog(const char* text) {
    if (text == nullptr) return;
    std::lock_guard<std::mutex> lock(g_glm_log_mutex);
    g_glm_log_text += text;
}

class GlmLogCapture {
public:
    GlmLogCapture() {
        {
            std::lock_guard<std::mutex> lock(g_glm_log_mutex);
            g_glm_log_text.clear();
        }
        SetLogSink(&CaptureGlmLog);
    }
    ~GlmLogCapture() { SetLogSink(nullptr); }
    GlmLogCapture(const GlmLogCapture&) = delete;
    GlmLogCapture& operator=(const GlmLogCapture&) = delete;

    [[nodiscard]] static std::string text() {
        std::lock_guard<std::mutex> lock(g_glm_log_mutex);
        return g_glm_log_text;
    }
};

LoadOptions TinyLoadOptions(const std::filesystem::path& path) {
    LoadOptions opts;
    opts.model_path = PathToUtf8(path);
    opts.vocab_only = false;
    opts.n_ctx = 32;
    opts.n_batch = 8;
    opts.n_gpu_layers = 0;
    opts.n_slots = 1;
    return opts;
}

std::string ExpectSiRefusal(const std::filesystem::path& path) {
    GlmLogCapture capture;
    LlamaCppBackend be;
    const Status st = be.Load(TinyLoadOptions(path));
    INFO("SI status: " << st.message);
    CHECK_FALSE(st.ok());
    CHECK_FALSE(be.IsLoaded());
    CHECK(st.message.find("failed to load") != std::string::npos);
    return GlmLogCapture::text();
}

struct RawModel {
    llama_model* model = nullptr;
    llama_context* ctx = nullptr;
    RawModel() = default;
    RawModel(const RawModel&) = delete;
    RawModel& operator=(const RawModel&) = delete;
    ~RawModel() {
        if (ctx != nullptr) llama_free(ctx);
        if (model != nullptr) llama_model_free(model);
    }
};

// Last-position logits of a fixed prompt on CPU with one thread (deterministic).
std::vector<float> RawLogits(const std::filesystem::path& path) {
    RawModel m;
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    m.model = llama_model_load_from_file(PathToUtf8(path).c_str(), mp);
    REQUIRE_MESSAGE(m.model != nullptr, "raw llama load failed: " << PathToUtf8(path));

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 32;
    cp.n_batch = 8;
    cp.n_ubatch = 8;
    cp.n_threads = 1;
    cp.n_threads_batch = 1;
    m.ctx = llama_init_from_model(m.model, cp);
    REQUIRE(m.ctx != nullptr);

    std::array<llama_token, 5> prompt = {1, 2, 3, 4, 5};
    namespace compat = sonder::backends::llamacpp::llama_compat;
    const int32_t rc = compat::Decode(m.ctx, compat::BatchGetOne(prompt.data(), static_cast<int32_t>(prompt.size())));
    REQUIRE(rc == 0);
    const float* logits = llama_get_logits_ith(m.ctx, -1);
    REQUIRE(logits != nullptr);
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(m.model));
    REQUIRE(n_vocab == kVocab);
    return std::vector<float>(logits, logits + n_vocab);
}

float MaxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
    REQUIRE(a.size() == b.size());
    float m = 0.0F;
    for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

float MaxAbs(const std::vector<float>& a) {
    float m = 0.0F;
    for (const float v : a) m = std::max(m, std::fabs(v));
    return m;
}

bool AllFinite(const std::vector<float>& a) {
    return std::all_of(a.begin(), a.end(), [](float v) { return std::isfinite(v); });
}

}  // namespace

TEST_CASE("glm4moe value residual: flag with valid [1] F32 coefficients loads and generates through SI") {
    TempDir dir;
    const auto path = WriteGlm4MoeGguf(dir, "vr-load.gguf", ResidualSpec({0.25F, -1.25F}));

    LlamaCppBackend be;
    const Status st = be.Load(TinyLoadOptions(path));
    INFO("load error: " << st.message);
    REQUIRE(st.ok());
    CHECK(be.IsLoaded());
    CHECK(be.GetModelInfo().n_vocab == kVocab);

    GenerateRequest req;
    req.prompt = {1, 2, 3};
    req.max_new_tokens = 2;
    req.sampling.temperature = 0.0F;
    const GenerateResult r = be.Generate(req, {});
    INFO("generate error: " << r.status.message);
    REQUIRE(r.status.ok());
    CHECK(r.generated_tokens == 2);
}

TEST_CASE("glm4moe value residual: every coefficient 1.0 gives the logits of the same weights without the flag") {
    TempDir dir;
    const auto plain_path = WriteGlm4MoeGguf(dir, "vr-plain.gguf", FixtureSpec{});
    const auto ones_path = WriteGlm4MoeGguf(dir, "vr-ones.gguf", ResidualSpec({1.0F, 1.0F}));

    const std::vector<float> plain_logits = RawLogits(plain_path);
    const std::vector<float> ones_logits = RawLogits(ones_path);

    REQUIRE(AllFinite(plain_logits));
    REQUIRE(AllFinite(ones_logits));
    CHECK(MaxAbs(plain_logits) > 1e-2F);
    CHECK(MaxAbsDiff(plain_logits, ones_logits) <= 1e-5F);
}

TEST_CASE("glm4moe value residual: a coefficient other than 1.0 changes the logits") {
    TempDir dir;
    const auto plain_path = WriteGlm4MoeGguf(dir, "vr-plain.gguf", FixtureSpec{});
    const auto quarter_path = WriteGlm4MoeGguf(dir, "vr-quarter.gguf", ResidualSpec({0.25F, 0.25F}));
    const auto zero_path = WriteGlm4MoeGguf(dir, "vr-zero.gguf", ResidualSpec({0.0F, 0.0F}));
    const auto last_only_path = WriteGlm4MoeGguf(dir, "vr-last-only.gguf", ResidualSpec({1.0F, 0.25F}));
    const auto neg_path = WriteGlm4MoeGguf(dir, "vr-neg.gguf", ResidualSpec({0.35F, -1.25F}));

    const std::vector<float> plain = RawLogits(plain_path);
    const std::vector<float> quarter = RawLogits(quarter_path);
    const std::vector<float> zero = RawLogits(zero_path);
    const std::vector<float> last_only = RawLogits(last_only_path);
    const std::vector<float> neg = RawLogits(neg_path);
    REQUIRE(AllFinite(plain));
    REQUIRE(AllFinite(quarter));
    REQUIRE(AllFinite(zero));
    REQUIRE(AllFinite(last_only));
    REQUIRE(AllFinite(neg));
    CHECK(MaxAbs(plain) > 1e-2F);

    CHECK(MaxAbsDiff(plain, quarter) > 1e-3F);
    CHECK(MaxAbsDiff(plain, zero) > 1e-3F);
    CHECK(MaxAbsDiff(plain, last_only) > 1e-3F);
    CHECK(MaxAbsDiff(plain, neg) > 1e-3F);
    CHECK(MaxAbsDiff(quarter, zero) > 1e-3F);

    CHECK(MaxAbsDiff(quarter, RawLogits(quarter_path)) <= 1e-6F);
}

TEST_CASE("glm4moe value residual: hybrid leading_dense_block_count=1 identity, divergence, and SI generate") {
    TempDir dir;
    FixtureSpec plain_hybrid;
    plain_hybrid.leading_dense_blocks = 1;
    const auto plain_path = WriteGlm4MoeGguf(dir, "vr-hybrid-plain.gguf", plain_hybrid);
    const auto ones_path = WriteGlm4MoeGguf(dir, "vr-hybrid-ones.gguf", ResidualSpec({1.0F, 1.0F}, 1));
    const auto last_only_path = WriteGlm4MoeGguf(dir, "vr-hybrid-last.gguf", ResidualSpec({1.0F, 0.25F}, 1));
    const auto mix_path = WriteGlm4MoeGguf(dir, "vr-hybrid-mix.gguf", ResidualSpec({0.35F, -1.25F}, 1));

    const std::vector<float> plain = RawLogits(plain_path);
    const std::vector<float> ones = RawLogits(ones_path);
    const std::vector<float> last_only = RawLogits(last_only_path);
    const std::vector<float> mix = RawLogits(mix_path);

    REQUIRE(AllFinite(plain));
    REQUIRE(AllFinite(ones));
    REQUIRE(AllFinite(last_only));
    REQUIRE(AllFinite(mix));
    CHECK(MaxAbs(plain) > 1e-2F);
    CHECK(MaxAbsDiff(plain, ones) <= 1e-5F);
    CHECK(MaxAbsDiff(plain, last_only) > 1e-3F);
    CHECK(MaxAbsDiff(plain, mix) > 1e-3F);

    LlamaCppBackend be;
    const Status st = be.Load(TinyLoadOptions(mix_path));
    INFO("load error: " << st.message);
    REQUIRE(st.ok());
    GenerateRequest req;
    req.prompt = {1, 2, 3};
    req.max_new_tokens = 2;
    req.sampling.temperature = 0.0F;
    const GenerateResult r = be.Generate(req, {});
    INFO("generate error: " << r.status.message);
    REQUIRE(r.status.ok());
    CHECK(r.generated_tokens == 2);
}

TEST_CASE("glm4moe value residual: loader refusals through SI") {
    TempDir dir;

    SUBCASE("missing coefficient tensor") {
        FixtureSpec s = ResidualSpec({0.5F, 0.5F});
        s.coefficients[1].omit = true;
        const std::string log = ExpectSiRefusal(WriteGlm4MoeGguf(dir, "vr-missing.gguf", s));
        CHECK(log.find("attn_v_residual") != std::string::npos);
    }

    SUBCASE("NaN coefficient") {
        const std::string log = ExpectSiRefusal(WriteGlm4MoeGguf(
            dir, "vr-nan.gguf", ResidualSpec({0.5F, std::numeric_limits<float>::quiet_NaN()})));
        CHECK(log.find("must be finite") != std::string::npos);
    }

    SUBCASE("+Inf coefficient") {
        const std::string log = ExpectSiRefusal(WriteGlm4MoeGguf(
            dir, "vr-posinf.gguf", ResidualSpec({std::numeric_limits<float>::infinity(), 0.5F})));
        CHECK(log.find("must be finite") != std::string::npos);
    }

    SUBCASE("-Inf coefficient") {
        const std::string log = ExpectSiRefusal(WriteGlm4MoeGguf(
            dir, "vr-neginf.gguf", ResidualSpec({0.5F, -std::numeric_limits<float>::infinity()})));
        CHECK(log.find("must be finite") != std::string::npos);
    }

    SUBCASE("F16 coefficient") {
        FixtureSpec s = ResidualSpec({0.5F, 0.5F});
        s.coefficients[0].as_f16 = true;
        const std::string log = ExpectSiRefusal(WriteGlm4MoeGguf(dir, "vr-f16.gguf", s));
        CHECK(log.find("must be F32") != std::string::npos);
    }

    SUBCASE("wrong-shape [2] coefficient") {
        FixtureSpec s = ResidualSpec({0.5F, 0.5F});
        s.coefficients[0].two_elems = true;
        const std::string log = ExpectSiRefusal(WriteGlm4MoeGguf(dir, "vr-shape2.gguf", s));
        CHECK(log.find("has wrong shape") != std::string::npos);
    }

    SUBCASE("[1,1] coefficient (rank 2, stored rank kept by gguf)") {
        const auto path = WriteGlm4MoeGguf(dir, "vr-rank2.gguf", ResidualSpec({0.5F, 0.5F}));
        PatchCoefficientToRank2(path, "blk.1.attn_v_residual.weight");
        const std::string log = ExpectSiRefusal(path);
        CHECK(log.find("must have rank 1") != std::string::npos);
    }

    SUBCASE("coefficient tensors without the flag") {
        FixtureSpec s = ResidualSpec({0.5F, 0.5F});
        s.value_residual_flag.reset();
        const std::string log = ExpectSiRefusal(WriteGlm4MoeGguf(dir, "vr-extra-noflag.gguf", s));
        CHECK(log.find("wrong number of tensors") != std::string::npos);
    }

    SUBCASE("coefficient tensors with flag=false") {
        FixtureSpec s = ResidualSpec({0.5F, 0.5F});
        s.value_residual_flag = false;
        const std::string log = ExpectSiRefusal(WriteGlm4MoeGguf(dir, "vr-extra-false.gguf", s));
        CHECK(log.find("wrong number of tensors") != std::string::npos);
    }

    SUBCASE("extra blk.0 coefficient tensor with flag=true") {
        FixtureSpec s = ResidualSpec({0.5F, 0.5F});
        s.extra_layer0_coeff = true;
        const std::string log = ExpectSiRefusal(WriteGlm4MoeGguf(dir, "vr-extra-blk0.gguf", s));
        CHECK(log.find("wrong number of tensors") != std::string::npos);
    }

    SUBCASE("V bias with the flag") {
        FixtureSpec s = ResidualSpec({0.5F, 0.5F});
        s.v_bias = true;
        const std::string log = ExpectSiRefusal(WriteGlm4MoeGguf(dir, "vr-vbias.gguf", s));
        CHECK(log.find("blk.1.attn_v.bias' is unsupported with value residual attention") != std::string::npos);
    }

    SUBCASE("QKV bias with the flag") {
        FixtureSpec s = ResidualSpec({0.5F, 0.5F});
        s.qkv_bias = true;
        const std::string log = ExpectSiRefusal(WriteGlm4MoeGguf(dir, "vr-qkvbias.gguf", s));
        CHECK(log.find("blk.1.attn_qkv.bias' is unsupported with value residual attention") != std::string::npos);
    }

    SUBCASE("nextn_predict_layers > 0 with the flag") {
        FixtureSpec s = ResidualSpec({0.5F, 0.5F});
        s.nextn_predict_layers = 1;
        const std::string log = ExpectSiRefusal(WriteGlm4MoeGguf(dir, "vr-nextn.gguf", s));
        CHECK(log.find("glm4moe.attention.value_residual is unsupported with glm4moe.nextn_predict_layers > 0") !=
              std::string::npos);
    }

    SUBCASE("flag with a single layer") {
        FixtureSpec s;
        s.value_residual_flag = true;
        s.layers = 1;
        const std::string log = ExpectSiRefusal(WriteGlm4MoeGguf(dir, "vr-one-layer.gguf", s));
        CHECK(log.find("at least 2 layers") != std::string::npos);
    }
}

// ---------------------------------------------------------------------------------------------
// Quantizer (llama_model_quantize, the public API tools/quantize and SI's quantize path call).
// ---------------------------------------------------------------------------------------------
namespace {

std::mutex g_glm_qlog_mutex;
std::string g_glm_qlog_text;

void GlmQuantLogCallback(ggml_log_level, const char* text, void*) {
    if (text == nullptr) return;
    std::lock_guard<std::mutex> lock(g_glm_qlog_mutex);
    g_glm_qlog_text += text;
}

class GlmQuantLogCapture {
public:
    GlmQuantLogCapture() {
        {
            std::lock_guard<std::mutex> lock(g_glm_qlog_mutex);
            g_glm_qlog_text.clear();
        }
        llama_log_get(&prev_cb_, &prev_ud_);
        llama_log_set(&GlmQuantLogCallback, nullptr);
    }
    ~GlmQuantLogCapture() { llama_log_set(prev_cb_, prev_ud_); }
    GlmQuantLogCapture(const GlmQuantLogCapture&) = delete;
    GlmQuantLogCapture& operator=(const GlmQuantLogCapture&) = delete;

    [[nodiscard]] static std::string text() {
        std::lock_guard<std::mutex> lock(g_glm_qlog_mutex);
        return g_glm_qlog_text;
    }

private:
    ggml_log_callback prev_cb_ = nullptr;
    void* prev_ud_ = nullptr;
};

llama_model_kv_override MakeOverride(const char* key, llama_model_kv_override_type tag) {
    llama_model_kv_override o{};
    o.tag = tag;
    std::snprintf(o.key, sizeof(o.key), "%s", key);
    return o;
}

llama_model_kv_override BoolOverride(const char* key, bool v) {
    llama_model_kv_override o = MakeOverride(key, LLAMA_KV_OVERRIDE_TYPE_BOOL);
    o.val_bool = v;
    return o;
}

llama_model_kv_override IntOverride(const char* key, std::int64_t v) {
    llama_model_kv_override o = MakeOverride(key, LLAMA_KV_OVERRIDE_TYPE_INT);
    o.val_i64 = v;
    return o;
}

llama_model_kv_override StrOverride(const char* key, const char* v) {
    llama_model_kv_override o = MakeOverride(key, LLAMA_KV_OVERRIDE_TYPE_STR);
    std::snprintf(o.val_str, sizeof(o.val_str), "%s", v);
    return o;
}

std::uint32_t QuantizeGlm(const std::filesystem::path& in, const std::filesystem::path& out,
                          const std::vector<llama_model_kv_override>& overrides,
                          const std::vector<std::int32_t>& prune_layers) {
    llama_model_quantize_params qp = llama_model_quantize_default_params();
    qp.nthread = 1;
    qp.ftype = LLAMA_FTYPE_MOSTLY_Q8_0;
    std::vector<llama_model_kv_override> kv = overrides;
    if (!kv.empty()) {
        kv.push_back(llama_model_kv_override{});
        qp.kv_overrides = kv.data();
    }
    std::vector<std::int32_t> prune = prune_layers;
    if (!prune.empty()) {
        prune.push_back(-1);
        qp.prune_layers = prune.data();
    }
    return llama_model_quantize(PathToUtf8(in).c_str(), PathToUtf8(out).c_str(), &qp);
}

bool LoadsAsModel(const std::filesystem::path& path) {
    if (!std::filesystem::exists(path)) return false;
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    llama_model* m = llama_model_load_from_file(PathToUtf8(path).c_str(), mp);
    if (m == nullptr) return false;
    llama_model_free(m);
    return true;
}

struct ReadBack {
    bool flag = false;
    std::vector<std::pair<std::string, float>> coefficients;
    std::vector<std::string> non_f32_coefficients;
    std::int64_t n_coefficient_tensors = 0;
    std::uint32_t block_count = 0;
    std::string name;
    ggml_type attn_q_type = GGML_TYPE_F32;
};

ReadBack ReadBackGguf(const std::filesystem::path& path) {
    ReadBack r;
    ggml_context* data_ctx = nullptr;
    gguf_init_params ip{/*no_alloc=*/false, &data_ctx};
    GgufPtr g(gguf_init_from_file(PathToUtf8(path).c_str(), ip));
    REQUIRE(g != nullptr);
    std::unique_ptr<ggml_context, GgmlDeleter> keep(data_ctx);
    const std::int64_t flag_id = gguf_find_key(g.get(), "glm4moe.attention.value_residual");
    r.flag = flag_id >= 0 && gguf_get_kv_type(g.get(), flag_id) == GGUF_TYPE_BOOL && gguf_get_val_bool(g.get(), flag_id);
    const std::int64_t bc = gguf_find_key(g.get(), "glm4moe.block_count");
    if (bc >= 0) r.block_count = gguf_get_val_u32(g.get(), bc);
    const std::int64_t nm = gguf_find_key(g.get(), "general.name");
    if (nm >= 0) r.name = gguf_get_val_str(g.get(), nm);
    const std::int64_t n = gguf_get_n_tensors(g.get());
    for (std::int64_t i = 0; i < n; ++i) {
        const std::string tname = gguf_get_tensor_name(g.get(), i);
        if (tname == "blk.0.attn_q.weight") r.attn_q_type = gguf_get_tensor_type(g.get(), i);
        if (tname.find("attn_v_residual") == std::string::npos) continue;
        ++r.n_coefficient_tensors;
        if (gguf_get_tensor_type(g.get(), i) != GGML_TYPE_F32) {
            r.non_f32_coefficients.push_back(tname);
            continue;
        }
        const ggml_tensor* t = ggml_get_tensor(data_ctx, tname.c_str());
        REQUIRE(t != nullptr);
        r.coefficients.emplace_back(tname, *static_cast<const float*>(t->data));
    }
    return r;
}

}  // namespace

TEST_CASE("glm4moe value residual quantizer: Q8_0 keeps the flag and the F32 coefficients, and the result loads") {
    TempDir dir;
    const auto in = WriteGlm4MoeGguf(dir, "q-in.gguf", ResidualSpec({0.25F, -1.5F}));
    const auto out = dir.file("q-out.gguf");
    {
        GlmQuantLogCapture capture;
        REQUIRE_MESSAGE(QuantizeGlm(in, out, {}, {}) == 0u, GlmQuantLogCapture::text());
    }

    const ReadBack rb = ReadBackGguf(out);
    CHECK(rb.flag);
    CHECK(rb.block_count == static_cast<std::uint32_t>(kLayers));
    CHECK(rb.attn_q_type == GGML_TYPE_Q8_0);
    REQUIRE(rb.n_coefficient_tensors == 2);
    CHECK(rb.non_f32_coefficients.empty());
    REQUIRE(rb.coefficients.size() == 2u);
    for (const auto& [name, value] : rb.coefficients) {
        INFO("tensor " << name);
        if (name == "blk.1.attn_v_residual.weight") {
            CHECK(value == 0.25F);
        } else {
            CHECK(name == "blk.2.attn_v_residual.weight");
            CHECK(value == -1.5F);
        }
    }

    LlamaCppBackend be;
    const Status st = be.Load(TinyLoadOptions(out));
    INFO("load error: " << st.message);
    REQUIRE(st.ok());
    CHECK(be.IsLoaded());
    GenerateRequest req;
    req.prompt = {1, 2, 3};
    req.max_new_tokens = 2;
    req.sampling.temperature = 0.0F;
    const GenerateResult r = be.Generate(req, {});
    INFO("generate error: " << r.status.message);
    CHECK(r.status.ok());
    CHECK(r.generated_tokens == 2);
}

TEST_CASE("glm4moe value residual quantizer: pruning any layer of a residual model is refused") {
    TempDir dir;
    const auto in = WriteGlm4MoeGguf(dir, "q-prune-in.gguf", ResidualSpec({0.25F, -1.5F}));
    for (const std::int32_t layer : {0, 1, 2}) {
        CAPTURE(layer);
        const auto out = dir.file("q-prune-out-" + std::to_string(layer) + ".gguf");
        GlmQuantLogCapture capture;
        CHECK(QuantizeGlm(in, out, {}, {layer}) != 0u);
        CHECK(GlmQuantLogCapture::text().find("cannot prune layers of a value_residual model") != std::string::npos);
        CHECK_FALSE(LoadsAsModel(out));
    }
}

TEST_CASE("glm4moe value residual quantizer: value_residual and block_count overrides on a residual input are refused") {
    TempDir dir;
    const auto in = WriteGlm4MoeGguf(dir, "q-ovr-in.gguf", ResidualSpec({0.25F, -1.5F}));

    SUBCASE("value_residual override") {
        const auto out = dir.file("q-ovr-vr.gguf");
        GlmQuantLogCapture capture;
        CHECK(QuantizeGlm(in, out, {BoolOverride("glm4moe.attention.value_residual", false)}, {}) != 0u);
        CHECK(GlmQuantLogCapture::text().find("cannot override glm4moe.attention.value_residual") != std::string::npos);
        CHECK_FALSE(LoadsAsModel(out));
    }
    SUBCASE("block_count override") {
        const auto out = dir.file("q-ovr-bc.gguf");
        GlmQuantLogCapture capture;
        CHECK(QuantizeGlm(in, out, {IntOverride("glm4moe.block_count", 2)}, {}) != 0u);
        CHECK(GlmQuantLogCapture::text().find("cannot override glm4moe.block_count") != std::string::npos);
        CHECK_FALSE(LoadsAsModel(out));
    }
}

TEST_CASE("glm4moe value residual quantizer: identical duplicate KV overrides collapse, conflicting ones are refused") {
    TempDir dir;
    const auto in = WriteGlm4MoeGguf(dir, "q-dup-in.gguf", ResidualSpec({0.25F, -1.5F}));

    SUBCASE("identical duplicates") {
        const auto out = dir.file("q-dup-same.gguf");
        GlmQuantLogCapture capture;
        REQUIRE_MESSAGE(
            QuantizeGlm(in, out, {StrOverride("general.name", "renamed"), StrOverride("general.name", "renamed")}, {}) == 0u,
            GlmQuantLogCapture::text());
        const ReadBack rb = ReadBackGguf(out);
        CHECK(rb.name == "renamed");
        CHECK(rb.flag);
        CHECK(rb.n_coefficient_tensors == 2);
    }
    SUBCASE("conflicting duplicates") {
        const auto out = dir.file("q-dup-conflict.gguf");
        GlmQuantLogCapture capture;
        CHECK(QuantizeGlm(in, out, {StrOverride("general.name", "one"), StrOverride("general.name", "two")}, {}) != 0u);
        CHECK(GlmQuantLogCapture::text().find("conflicting duplicate metadata override: general.name") !=
              std::string::npos);
        CHECK_FALSE(LoadsAsModel(out));
    }
}
