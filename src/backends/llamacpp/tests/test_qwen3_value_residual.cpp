// Tests for SI patch 0004 (third_party/ggml-patches/0004-qwen3-value-residual.patch): the optional
// ResFormer value residual of the qwen3 architecture, v = lam*v + (1-lam)*v_first, where v_first
// is layer 0's V. No model weights are needed: every case writes a tiny qwen3 GGUF with
// deterministic pseudo-random F32 tensors, then loads it through SI's LlamaCppBackend::Load (load
// path and refusals) or through llama.cpp's C API (logits).
//
// Every positive case below needs the patch: stock llama.cpp v1.0.0 ignores the flag, counts the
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
               ("sonder-test-qwen3-vr-" + std::to_string(ticks) + "-" +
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

// How a coefficient tensor is written for layer i (1..kLayers-1).
struct Coefficient {
    float value = 1.0F;
    bool omit = false;      // leave the tensor out of the file
    bool two_elems = false; // write shape [2] instead of [1]
    bool as_f16 = false;    // write F16 instead of F32
};

struct FixtureSpec {
    std::string arch = "qwen3";
    // nullopt: the key is not written at all; otherwise the bool written.
    std::optional<bool> value_residual_flag;
    // One entry per layer 1..kLayers-1 when the coefficient tensors are written at all.
    std::vector<Coefficient> coefficients;
    std::int64_t layers = kLayers;
    bool v_bias = false;             // adds blk.1.attn_v.bias
    bool qkv_bias = false;           // adds blk.1.attn_qkv.bias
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

std::filesystem::path WriteQwen3Gguf(const TempDir& dir, const std::string& filename, const FixtureSpec& spec) {
    GgufPtr ctx(gguf_init_empty());
    REQUIRE(ctx != nullptr);
    const std::string& arch = spec.arch;
    gguf_set_val_str(ctx.get(), "general.architecture", arch.c_str());
    gguf_set_val_str(ctx.get(), "general.name", "qwen3-value-residual-tiny");

    auto set_u32 = [&](const char* suffix, std::uint32_t v) {
        gguf_set_val_u32(ctx.get(), (arch + "." + suffix).c_str(), v);
    };
    set_u32("context_length", 128);
    set_u32("embedding_length", static_cast<std::uint32_t>(kEmbd));
    set_u32("block_count", static_cast<std::uint32_t>(spec.layers));
    set_u32("feed_forward_length", static_cast<std::uint32_t>(kFf));
    set_u32("attention.head_count", static_cast<std::uint32_t>(kHead));
    set_u32("attention.head_count_kv", static_cast<std::uint32_t>(kHeadKv));
    set_u32("attention.key_length", static_cast<std::uint32_t>(kHeadDim));
    set_u32("attention.value_length", static_cast<std::uint32_t>(kHeadDim));
    set_u32("rope.dimension_count", static_cast<std::uint32_t>(kHeadDim));
    gguf_set_val_f32(ctx.get(), (arch + ".attention.layer_norm_rms_epsilon").c_str(), 1e-6F);
    // vllm-decision2 reads the LayerNorm epsilon right after qwen3's hparams; without it the load
    // would stop on the missing key before reaching the tensor checks.
    gguf_set_val_f32(ctx.get(), (arch + ".attention.layer_norm_epsilon").c_str(), 1e-5F);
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

    ggml_init_params gparams{std::size_t{4} << 20, nullptr, /*no_alloc=*/false};
    std::unique_ptr<ggml_context, GgmlDeleter> gctx(ggml_init(gparams));
    REQUIRE(gctx != nullptr);

    Lcg rng;
    auto add_random = [&](ggml_tensor* t, const char* name, float scale) {
        REQUIRE(t != nullptr);
        ggml_set_name(t, name);
        auto* data = static_cast<float*>(t->data);
        const std::int64_t n = ggml_nelements(t);
        for (std::int64_t i = 0; i < n; ++i) data[i] = rng.next() * scale;
        gguf_add_tensor(ctx.get(), t);
    };
    auto add_ones = [&](ggml_tensor* t, const char* name) {
        REQUIRE(t != nullptr);
        ggml_set_name(t, name);
        auto* data = static_cast<float*>(t->data);
        const std::int64_t n = ggml_nelements(t);
        for (std::int64_t i = 0; i < n; ++i) data[i] = 1.0F;
        gguf_add_tensor(ctx.get(), t);
    };
    auto rand_2d = [&](const std::string& name, std::int64_t n0, std::int64_t n1, float scale) {
        add_random(ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, n0, n1), name.c_str(), scale);
    };
    auto rand_1d_named = [&](const std::string& name, std::int64_t n0) {
        add_random(ggml_new_tensor_1d(gctx.get(), GGML_TYPE_F32, n0), name.c_str(), 1.0F);
    };
    auto ones_1d = [&](const std::string& name, std::int64_t n0) {
        add_ones(ggml_new_tensor_1d(gctx.get(), GGML_TYPE_F32, n0), name.c_str());
    };

    rand_2d("token_embd.weight", kEmbd, kVocab, 2.0F);
    ones_1d("output_norm.weight", kEmbd);
    for (std::int64_t i = 0; i < spec.layers; ++i) {
        const std::string b = "blk." + std::to_string(i) + ".";
        ones_1d(b + "attn_norm.weight", kEmbd);
        rand_2d(b + "attn_q.weight", kEmbd, kHeadDim * kHead, 1.0F);
        rand_2d(b + "attn_k.weight", kEmbd, kHeadDim * kHeadKv, 1.0F);
        rand_2d(b + "attn_v.weight", kEmbd, kHeadDim * kHeadKv, 1.0F);
        rand_2d(b + "attn_output.weight", kHeadDim * kHead, kEmbd, 1.0F);
        ones_1d(b + "attn_q_norm.weight", kHeadDim);
        ones_1d(b + "attn_k_norm.weight", kHeadDim);
        ones_1d(b + "ffn_norm.weight", kEmbd);
        rand_2d(b + "ffn_gate.weight", kEmbd, kFf, 1.0F);
        rand_2d(b + "ffn_down.weight", kFf, kEmbd, 1.0F);
        rand_2d(b + "ffn_up.weight", kEmbd, kFf, 1.0F);
    }

    // Biases the value residual refuses; their values are irrelevant, only the names matter.
    if (spec.v_bias) rand_1d_named("blk.1.attn_v.bias", kHeadDim * kHeadKv);
    if (spec.qkv_bias) rand_1d_named("blk.1.attn_qkv.bias", kHeadDim * (kHead + 2 * kHeadKv));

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

std::vector<std::uint8_t> ReadFileBytes(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    REQUIRE(in.good());
    return std::vector<std::uint8_t>(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>{});
}

void AppendLe(std::vector<std::uint8_t>& out, std::uint64_t v, int bytes) {
    for (int i = 0; i < bytes; ++i) out.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xffU));
}

// gguf_add_tensor/gguf_write_to_file store ggml_n_dims(), which drops trailing size-1 dimensions, so
// a [1,1] tensor cannot be written through the API. This rewrites the file with the named 1-D [1]
// tensor's info changed to n_dims = 2, ne = [1, 1]. Layout of a tensor info (GGUF v3, little endian):
// u64 name length, name bytes, u32 n_dims, i64 ne[n_dims], u32 type, u64 offset. The info is located
// by its length-prefixed name (unique in the file); the 8 extra bytes may push the aligned data
// section start, so the new data offset is whichever of the two candidates the gguf reader itself
// reports for the rewritten header.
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
    // old: u32 n_dims(=1), i64 ne0(=1); new: u32 n_dims(=2), i64 ne0(=1), i64 ne1(=1)
    REQUIRE(old[dims_pos] == 1);
    const std::size_t ne0_end = dims_pos + 4 + 8;
    std::vector<std::uint8_t> head(old.begin(), old.begin() + static_cast<std::ptrdiff_t>(dims_pos));
    AppendLe(head, 2, 4);
    head.insert(head.end(), old.begin() + static_cast<std::ptrdiff_t>(dims_pos + 4),
                old.begin() + static_cast<std::ptrdiff_t>(ne0_end));
    AppendLe(head, 1, 8);
    head.insert(head.end(), old.begin() + static_cast<std::ptrdiff_t>(ne0_end),
                old.begin() + static_cast<std::ptrdiff_t>(old_data_offset));
    // `head` now holds the new header followed by the old padding (old_data_offset + 8 bytes in all).
    const std::vector<std::uint8_t> data(old.begin() + static_cast<std::ptrdiff_t>(old_data_offset), old.end());
    bool written = false;
    for (const std::size_t candidate : {old_data_offset, old_data_offset + 32}) {
        std::vector<std::uint8_t> file = head;
        // Shrinking to the old offset drops 8 bytes that must be old zero padding; growing adds zeros.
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
            REQUIRE(ReadFileBytes(path)[dims_pos] == 2);  // stored rank, via the raw header
            written = true;
            break;
        }
    }
    REQUIRE_MESSAGE(written, "could not rewrite the GGUF header with a rank-2 coefficient");
}

// Captures the warning/error lines llama.cpp logs while a model loads, so refusals can be matched
// against the loader's own reason (SI's Status only names the file).
std::mutex g_log_mutex;
std::string g_log_text;

void CaptureLog(const char* text) {
    if (text == nullptr) return;
    std::lock_guard<std::mutex> lock(g_log_mutex);
    g_log_text += text;
}

class LogCapture {
public:
    LogCapture() {
        {
            std::lock_guard<std::mutex> lock(g_log_mutex);
            g_log_text.clear();
        }
        SetLogSink(&CaptureLog);
    }
    ~LogCapture() { SetLogSink(nullptr); }
    LogCapture(const LogCapture&) = delete;
    LogCapture& operator=(const LogCapture&) = delete;

    [[nodiscard]] static std::string text() {
        std::lock_guard<std::mutex> lock(g_log_mutex);
        return g_log_text;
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

// Loads through SI and expects a refusal; returns the captured llama.cpp log for the reason checks.
std::string ExpectSiRefusal(const std::filesystem::path& path) {
    LogCapture capture;
    LlamaCppBackend be;
    const Status st = be.Load(TinyLoadOptions(path));
    INFO("SI status: " << st.message);
    CHECK_FALSE(st.ok());
    CHECK_FALSE(be.IsLoaded());
    CHECK(st.message.find("failed to load") != std::string::npos);
    return LogCapture::text();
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
    REQUIRE_MESSAGE(m.model != nullptr, "raw llama load failed: " << path.string());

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

TEST_CASE("qwen3 value residual: flag with valid [1] F32 coefficients loads and generates through SI") {
    TempDir dir;
    const auto path = WriteQwen3Gguf(dir, "vr-load.gguf", ResidualSpec({0.25F, 0.75F}));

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

TEST_CASE("qwen3 value residual: every coefficient 1.0 gives the logits of the same weights without the flag") {
    TempDir dir;
    FixtureSpec plain;  // no flag, no coefficient tensors
    const auto plain_path = WriteQwen3Gguf(dir, "vr-plain.gguf", plain);
    const auto ones_path = WriteQwen3Gguf(dir, "vr-ones.gguf", ResidualSpec({1.0F, 1.0F}));

    const std::vector<float> plain_logits = RawLogits(plain_path);
    const std::vector<float> ones_logits = RawLogits(ones_path);

    REQUIRE(AllFinite(plain_logits));
    REQUIRE(AllFinite(ones_logits));
    // The fixture must produce real signal, or the identity would hold for any graph.
    CHECK(MaxAbs(plain_logits) > 1e-2F);
    // lam = 1 gives v = 1*v + 0*v_first = v: the same arithmetic up to float rounding.
    CHECK(MaxAbsDiff(plain_logits, ones_logits) <= 1e-5F);
}

TEST_CASE("qwen3 value residual: a coefficient other than 1.0 changes the logits") {
    TempDir dir;
    const auto plain_path = WriteQwen3Gguf(dir, "vr-plain.gguf", FixtureSpec{});
    const auto quarter_path = WriteQwen3Gguf(dir, "vr-quarter.gguf", ResidualSpec({0.25F, 0.25F}));
    const auto zero_path = WriteQwen3Gguf(dir, "vr-zero.gguf", ResidualSpec({0.0F, 0.0F}));
    const auto last_only_path = WriteQwen3Gguf(dir, "vr-last-only.gguf", ResidualSpec({1.0F, 0.25F}));

    const std::vector<float> plain = RawLogits(plain_path);
    const std::vector<float> quarter = RawLogits(quarter_path);
    const std::vector<float> zero = RawLogits(zero_path);
    const std::vector<float> last_only = RawLogits(last_only_path);
    REQUIRE(AllFinite(quarter));
    REQUIRE(AllFinite(zero));
    REQUIRE(AllFinite(last_only));

    // The residual is really in the graph: lam = 0.25 and lam = 0 move the logits well above the
    // 1e-5 identity tolerance, and each coefficient layer matters on its own (layer 2 alone).
    CHECK(MaxAbsDiff(plain, quarter) > 1e-3F);
    CHECK(MaxAbsDiff(plain, zero) > 1e-3F);
    CHECK(MaxAbsDiff(plain, last_only) > 1e-3F);
    CHECK(MaxAbsDiff(quarter, zero) > 1e-3F);

    // And the result is deterministic: the same file gives the same logits again.
    CHECK(MaxAbsDiff(quarter, RawLogits(quarter_path)) <= 1e-6F);
}

TEST_CASE("qwen3 value residual: loader refusals through SI") {
    TempDir dir;

    SUBCASE("missing coefficient tensor") {
        FixtureSpec s = ResidualSpec({0.5F, 0.5F});
        s.coefficients[1].omit = true;  // blk.2.attn_v_residual.weight absent
        const std::string log = ExpectSiRefusal(WriteQwen3Gguf(dir, "vr-missing.gguf", s));
        CHECK(log.find("attn_v_residual") != std::string::npos);
    }

    SUBCASE("NaN coefficient") {
        const std::string log = ExpectSiRefusal(WriteQwen3Gguf(
            dir, "vr-nan.gguf", ResidualSpec({0.5F, std::numeric_limits<float>::quiet_NaN()})));
        CHECK(log.find("must be finite") != std::string::npos);
    }

    SUBCASE("infinite coefficient") {
        const std::string log = ExpectSiRefusal(WriteQwen3Gguf(
            dir, "vr-inf.gguf", ResidualSpec({std::numeric_limits<float>::infinity(), 0.5F})));
        CHECK(log.find("must be finite") != std::string::npos);
    }

    SUBCASE("F16 coefficient") {
        FixtureSpec s = ResidualSpec({0.5F, 0.5F});
        s.coefficients[0].as_f16 = true;
        const std::string log = ExpectSiRefusal(WriteQwen3Gguf(dir, "vr-f16.gguf", s));
        CHECK(log.find("must be F32") != std::string::npos);
    }

    SUBCASE("wrong-shape [2] coefficient") {
        FixtureSpec s = ResidualSpec({0.5F, 0.5F});
        s.coefficients[0].two_elems = true;
        const std::string log = ExpectSiRefusal(WriteQwen3Gguf(dir, "vr-shape2.gguf", s));
        CHECK(log.find("has wrong shape") != std::string::npos);
    }

    SUBCASE("coefficient tensors without the flag (stock llama.cpp tensor counting, not 0004)") {
        FixtureSpec s = ResidualSpec({0.5F, 0.5F});
        s.value_residual_flag.reset();
        const std::string log = ExpectSiRefusal(WriteQwen3Gguf(dir, "vr-extra.gguf", s));
        CHECK(log.find("wrong number of tensors") != std::string::npos);
    }

    SUBCASE("[1,1] coefficient (rank 2, stored rank kept by gguf)") {
        const auto path = WriteQwen3Gguf(dir, "vr-rank2.gguf", ResidualSpec({0.5F, 0.5F}));
        PatchCoefficientToRank2(path, "blk.1.attn_v_residual.weight");
        const std::string log = ExpectSiRefusal(path);
        CHECK(log.find("must have rank 1") != std::string::npos);
    }

    SUBCASE("V bias with the flag") {
        FixtureSpec s = ResidualSpec({0.5F, 0.5F});
        s.v_bias = true;
        const std::string log = ExpectSiRefusal(WriteQwen3Gguf(dir, "vr-vbias.gguf", s));
        CHECK(log.find("blk.1.attn_v.bias' is unsupported with value residual attention") != std::string::npos);
    }

    SUBCASE("QKV bias with the flag") {
        FixtureSpec s = ResidualSpec({0.5F, 0.5F});
        s.qkv_bias = true;
        const std::string log = ExpectSiRefusal(WriteQwen3Gguf(dir, "vr-qkvbias.gguf", s));
        CHECK(log.find("blk.1.attn_qkv.bias' is unsupported with value residual attention") != std::string::npos);
    }

    SUBCASE("nextn_predict_layers > 0 with the flag") {
        FixtureSpec s = ResidualSpec({0.5F, 0.5F});
        s.nextn_predict_layers = 1;
        const std::string log = ExpectSiRefusal(WriteQwen3Gguf(dir, "vr-nextn.gguf", s));
        CHECK(log.find("unsupported with qwen3.nextn_predict_layers > 0") != std::string::npos);
    }

    SUBCASE("coefficient tensors without the flag on vllm-decision2 (tensor-only refusal)") {
        FixtureSpec s = ResidualSpec({0.5F, 0.5F});
        s.arch = "vllm-decision2";
        s.value_residual_flag.reset();
        const std::string log = ExpectSiRefusal(WriteQwen3Gguf(dir, "vr-decision2-tensors.gguf", s));
        CHECK(log.find("blk.1.attn_v_residual.weight' is only supported by qwen3") != std::string::npos);
    }

    SUBCASE("flag with a single layer") {
        FixtureSpec s;
        s.value_residual_flag = true;
        s.layers = 1;
        const std::string log = ExpectSiRefusal(WriteQwen3Gguf(dir, "vr-one-layer.gguf", s));
        CHECK(log.find("at least 2 layers") != std::string::npos);
    }

    SUBCASE("flag on a non-qwen3 architecture (vllm-decision2, a qwen3 subclass)") {
        FixtureSpec s = ResidualSpec({0.5F, 0.5F});
        s.arch = "vllm-decision2";
        const std::string log = ExpectSiRefusal(WriteQwen3Gguf(dir, "vr-decision2.gguf", s));
        CHECK(log.find("only supported by qwen3") != std::string::npos);
    }
}

// ---------------------------------------------------------------------------------------------
// Quantizer (llama_model_quantize, the public API tools/quantize and SI's quantize path call).
// ---------------------------------------------------------------------------------------------
namespace {

std::mutex g_qlog_mutex;
std::string g_qlog_text;

void QuantLogCallback(ggml_log_level, const char* text, void*) {
    if (text == nullptr) return;
    std::lock_guard<std::mutex> lock(g_qlog_mutex);
    g_qlog_text += text;
}

// Captures llama.cpp's own log while alive (the quantizer reports its refusals there) and puts the
// previous callback back, so SI's log routing keeps working for later tests. Not thread safe, like
// llama_log_set; the doctest runner is single-threaded.
class QuantLogCapture {
public:
    QuantLogCapture() {
        {
            std::lock_guard<std::mutex> lock(g_qlog_mutex);
            g_qlog_text.clear();
        }
        llama_log_get(&prev_cb_, &prev_ud_);
        llama_log_set(&QuantLogCallback, nullptr);
    }
    ~QuantLogCapture() { llama_log_set(prev_cb_, prev_ud_); }
    QuantLogCapture(const QuantLogCapture&) = delete;
    QuantLogCapture& operator=(const QuantLogCapture&) = delete;

    [[nodiscard]] static std::string text() {
        std::lock_guard<std::mutex> lock(g_qlog_mutex);
        return g_qlog_text;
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

// Q8_0 needs every quantized tensor's row length to be a multiple of 32. The fixture's 2-D
// weights all have ne[0] = 32 (n_embd, ffn width and n_head * head_dim are 32), and its 1-D norm
// and coefficient tensors stay F32, so Q8_0 is the type the fixture allows.
// `overrides` must end with an all-zero element (key[0] == 0); pass an empty vector for none.
std::uint32_t Quantize(const std::filesystem::path& in, const std::filesystem::path& out,
                       const std::vector<llama_model_kv_override>& overrides,
                       const std::vector<std::int32_t>& prune_layers) {
    llama_model_quantize_params qp = llama_model_quantize_default_params();
    qp.nthread = 1;
    qp.ftype = LLAMA_FTYPE_MOSTLY_Q8_0;
    std::vector<llama_model_kv_override> kv = overrides;
    if (!kv.empty()) {
        kv.push_back(llama_model_kv_override{});  // terminator
        qp.kv_overrides = kv.data();
    }
    std::vector<std::int32_t> prune = prune_layers;
    if (!prune.empty()) {
        prune.push_back(-1);
        qp.prune_layers = prune.data();
    }
    return llama_model_quantize(PathToUtf8(in).c_str(), PathToUtf8(out).c_str(), &qp);
}

// A refused quantization must not leave a loadable model behind.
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
    std::vector<std::pair<std::string, float>> coefficients;  // name, value (F32 only)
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
    const std::int64_t flag_id = gguf_find_key(g.get(), "qwen3.attention.value_residual");
    r.flag = flag_id >= 0 && gguf_get_kv_type(g.get(), flag_id) == GGUF_TYPE_BOOL && gguf_get_val_bool(g.get(), flag_id);
    const std::int64_t bc = gguf_find_key(g.get(), "qwen3.block_count");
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

TEST_CASE("qwen3 value residual quantizer: Q8_0 keeps the flag and the F32 coefficients, and the result loads") {
    TempDir dir;
    const auto in = WriteQwen3Gguf(dir, "q-in.gguf", ResidualSpec({0.25F, 0.75F}));
    const auto out = dir.file("q-out.gguf");
    {
        QuantLogCapture capture;
        REQUIRE_MESSAGE(Quantize(in, out, {}, {}) == 0u, QuantLogCapture::text());
    }

    const ReadBack rb = ReadBackGguf(out);
    CHECK(rb.flag);
    // The weights were really quantized (so the F32 coefficients are kept on purpose, not copied
    // along with an unquantized file).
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
            CHECK(value == 0.75F);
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
}

TEST_CASE("qwen3 value residual quantizer: pruning any layer of a residual model is refused") {
    TempDir dir;
    const auto in = WriteQwen3Gguf(dir, "q-prune-in.gguf", ResidualSpec({0.25F, 0.75F}));
    for (const std::int32_t layer : {0, 1, 2}) {
        CAPTURE(layer);
        const auto out = dir.file("q-prune-out-" + std::to_string(layer) + ".gguf");
        QuantLogCapture capture;
        CHECK(Quantize(in, out, {}, {layer}) != 0u);
        CHECK(QuantLogCapture::text().find("cannot prune layers of a value_residual model") != std::string::npos);
        CHECK_FALSE(LoadsAsModel(out));
    }
}

TEST_CASE("qwen3 value residual quantizer: value_residual and block_count overrides on a residual input are refused") {
    TempDir dir;
    const auto in = WriteQwen3Gguf(dir, "q-ovr-in.gguf", ResidualSpec({0.25F, 0.75F}));

    SUBCASE("value_residual override") {
        const auto out = dir.file("q-ovr-vr.gguf");
        QuantLogCapture capture;
        CHECK(Quantize(in, out, {BoolOverride("qwen3.attention.value_residual", false)}, {}) != 0u);
        CHECK(QuantLogCapture::text().find("cannot override qwen3.attention.value_residual") != std::string::npos);
        CHECK_FALSE(LoadsAsModel(out));
    }
    SUBCASE("block_count override") {
        const auto out = dir.file("q-ovr-bc.gguf");
        QuantLogCapture capture;
        CHECK(Quantize(in, out, {IntOverride("qwen3.block_count", 2)}, {}) != 0u);
        CHECK(QuantLogCapture::text().find("cannot override qwen3.block_count") != std::string::npos);
        CHECK_FALSE(LoadsAsModel(out));
    }
}

TEST_CASE("qwen3 value residual quantizer: identical duplicate KV overrides collapse, conflicting ones are refused") {
    TempDir dir;
    const auto in = WriteQwen3Gguf(dir, "q-dup-in.gguf", ResidualSpec({0.25F, 0.75F}));

    SUBCASE("identical duplicates") {
        const auto out = dir.file("q-dup-same.gguf");
        QuantLogCapture capture;
        REQUIRE_MESSAGE(Quantize(in, out, {StrOverride("general.name", "renamed"), StrOverride("general.name", "renamed")}, {}) == 0u,
                        QuantLogCapture::text());
        const ReadBack rb = ReadBackGguf(out);
        CHECK(rb.name == "renamed");
        CHECK(rb.flag);
        CHECK(rb.n_coefficient_tensors == 2);
    }
    SUBCASE("conflicting duplicates") {
        const auto out = dir.file("q-dup-conflict.gguf");
        QuantLogCapture capture;
        CHECK(Quantize(in, out, {StrOverride("general.name", "one"), StrOverride("general.name", "two")}, {}) != 0u);
        CHECK(QuantLogCapture::text().find("conflicting duplicate metadata override: general.name") != std::string::npos);
        CHECK_FALSE(LoadsAsModel(out));
    }
}
