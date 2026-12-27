// Unit tests for LlamaCppBackend mid-smoke-decode fault injection, pending-queue
// admission bounds, and pre-admission cancellation pruning.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include "device_health.hpp"
#include "llamacpp_internal.hpp"
#include "lora_registry.hpp"
#include "ggml.h"
#include "gguf.h"
#include "sonder/backends/llamacpp/llamacpp_backend.h"
#include <doctest/doctest.h>

namespace {

using namespace sonder::backends::llamacpp;

std::string MakeTempTinyGgufPath(const std::string& suffix) {
    static std::atomic<unsigned> seq{0};
    const std::string fname = "sonder_l16_" +
                              std::to_string(static_cast<unsigned long long>(
                                  std::chrono::steady_clock::now().time_since_epoch().count())) +
                              "_" + std::to_string(seq.fetch_add(1)) + "_" + suffix;
    const std::u8string u8 = (std::filesystem::temp_directory_path() / fname).u8string();
    return std::string(u8.begin(), u8.end());
}

// Writes a tiny 1-layer F32 Llama GGUF (~30 KiB) whose GPT-2 vocabulary covers
// every byte of "The capital of France is" and produces a non-degenerate cycle
// of non-EOS tokens under greedy decoding.
std::string WriteTinyVariedLlamaGguf(const std::string& suffix) {
    struct GgufDeleter {
        void operator()(gguf_context* p) const noexcept {
            if (p != nullptr) gguf_free(p);
        }
    };
    struct GgmlDeleter {
        void operator()(ggml_context* p) const noexcept {
            if (p != nullptr) ggml_free(p);
        }
    };

    constexpr std::int64_t kEmbd = 32;
    constexpr std::int64_t kHead = 1;
    constexpr std::int64_t kHeadKv = 1;
    constexpr std::int64_t kFf = 32;
    constexpr std::int64_t kVocab = 18;

    std::unique_ptr<gguf_context, GgufDeleter> ctx(gguf_init_empty());
    REQUIRE(ctx != nullptr);
    gguf_set_val_str(ctx.get(), "general.architecture", "llama");
    gguf_set_val_str(ctx.get(), "general.name", "l16-tiny-llama");
    gguf_set_val_u32(ctx.get(), "llama.context_length", 128u);
    gguf_set_val_u32(ctx.get(), "llama.embedding_length", static_cast<std::uint32_t>(kEmbd));
    gguf_set_val_u32(ctx.get(), "llama.block_count", 1u);
    gguf_set_val_u32(ctx.get(), "llama.feed_forward_length", static_cast<std::uint32_t>(kFf));
    gguf_set_val_u32(ctx.get(), "llama.attention.head_count", static_cast<std::uint32_t>(kHead));
    gguf_set_val_u32(ctx.get(), "llama.attention.head_count_kv", static_cast<std::uint32_t>(kHeadKv));
    gguf_set_val_f32(ctx.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5f);

    gguf_set_val_str(ctx.get(), "tokenizer.ggml.model", "gpt2");
    const char* tokens[kVocab] = {
        "<|endoftext|>", "T", "h", "e", "\xC4\xA0", "c", "a", "p", "i",
        "t",             "l", "o", "f", "F",        "r", "n", "s", "Th",
    };
    gguf_set_arr_str(ctx.get(), "tokenizer.ggml.tokens", tokens, kVocab);
    std::int32_t token_types[kVocab];
    token_types[0] = 3;  // control / EOG
    for (std::int64_t i = 1; i < kVocab; ++i) token_types[i] = 1;
    gguf_set_arr_data(ctx.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, token_types, kVocab);
    const char* merges[1] = {"T h"};
    gguf_set_arr_str(ctx.get(), "tokenizer.ggml.merges", merges, 1);
    gguf_set_val_u32(ctx.get(), "tokenizer.ggml.eos_token_id", 0u);

    ggml_init_params gparams{std::size_t{4} << 20, nullptr, /*no_alloc=*/false};
    std::unique_ptr<ggml_context, GgmlDeleter> gctx(ggml_init(gparams));
    REQUIRE(gctx != nullptr);

    auto add_1d = [&](const char* tname, std::int64_t n0) -> ggml_tensor* {
        ggml_tensor* t = ggml_new_tensor_1d(gctx.get(), GGML_TYPE_F32, n0);
        REQUIRE(t != nullptr);
        ggml_set_name(t, tname);
        ggml_set_zero(t);
        gguf_add_tensor(ctx.get(), t);
        return t;
    };
    auto add_2d = [&](const char* tname, std::int64_t n0, std::int64_t n1) -> ggml_tensor* {
        ggml_tensor* t = ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, n0, n1);
        REQUIRE(t != nullptr);
        ggml_set_name(t, tname);
        ggml_set_zero(t);
        gguf_add_tensor(ctx.get(), t);
        return t;
    };

    ggml_tensor* tok_embd = add_2d("token_embd.weight", kEmbd, kVocab);
    ggml_tensor* out_norm = add_1d("output_norm.weight", kEmbd);
    ggml_tensor* out_w = add_2d("output.weight", kEmbd, kVocab);

    add_1d("blk.0.attn_norm.weight", kEmbd);
    add_2d("blk.0.attn_q.weight", kEmbd, kEmbd);
    add_2d("blk.0.attn_k.weight", kEmbd, kEmbd);
    add_2d("blk.0.attn_v.weight", kEmbd, kEmbd);
    add_2d("blk.0.attn_output.weight", kEmbd, kEmbd);
    add_1d("blk.0.ffn_norm.weight", kEmbd);
    add_2d("blk.0.ffn_gate.weight", kEmbd, kFf);
    add_2d("blk.0.ffn_down.weight", kFf, kEmbd);
    add_2d("blk.0.ffn_up.weight", kEmbd, kFf);

    auto* emb_f = static_cast<float*>(tok_embd->data);
    auto* norm_f = static_cast<float*>(out_norm->data);
    auto* out_f = static_cast<float*>(out_w->data);
    for (std::int64_t i = 0; i < kEmbd; ++i) norm_f[i] = 1.0f;
    for (std::int64_t t = 0; t < kVocab; ++t) {
        emb_f[t * kEmbd + t] = 1.0f;
        const std::int64_t next_tok = (t % (kVocab - 1)) + 1;
        out_f[next_tok * kEmbd + t] = 1.0f;
    }

    const std::string path = MakeTempTinyGgufPath(suffix);
    REQUIRE(gguf_write_to_file(ctx.get(), path.c_str(), /*only_meta=*/false));
    return path;
}

struct ScopedFileRemove {
    std::string path;
    ~ScopedFileRemove() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

struct ScopedTempDir {
    std::filesystem::path root;
    ScopedTempDir() {
        static std::atomic<unsigned> seq{0};
        const std::string name =
            "sonder_f09_" +
            std::to_string(
                static_cast<unsigned long long>(std::chrono::steady_clock::now().time_since_epoch().count())) +
            "_" + std::to_string(seq.fetch_add(1));
        root = std::filesystem::temp_directory_path() / name;
        std::filesystem::create_directories(root);
    }
    ~ScopedTempDir() {
        std::error_code ec;
        std::filesystem::remove_all(root, ec);
    }
    [[nodiscard]] std::string utf8() const {
        const std::u8string u = root.u8string();
        return std::string(u.begin(), u.end());
    }
    [[nodiscard]] std::string file_utf8(const std::string& filename) const {
        const std::u8string u = (root / filename).u8string();
        return std::string(u.begin(), u.end());
    }
};

// Writes a tiny 2-layer hybrid Qwen3.5 GGUF (layer 0 = Gated DeltaNet recurrent,
// layer 1 = full attention) with context_length=1024 and deterministic non-EOS
// greedy outputs so partial recurrent prefix checkpoints capture and spill to
// CheckpointHostTier on CPU.
std::string WriteTinyHybridQwen35Gguf(const ScopedTempDir& dir, const std::string& filename) {
    struct GgufDeleter {
        void operator()(gguf_context* p) const noexcept {
            if (p != nullptr) gguf_free(p);
        }
    };
    struct GgmlDeleter {
        void operator()(ggml_context* p) const noexcept {
            if (p != nullptr) ggml_free(p);
        }
    };

    constexpr std::int64_t kEmbd = 64;
    constexpr std::int64_t kHead = 1;
    constexpr std::int64_t kHeadKv = 1;
    constexpr std::int64_t kHeadDim = 64;
    constexpr std::int64_t kFf = 64;
    constexpr std::int64_t kVocab = 4;
    constexpr std::int64_t kSsmConv = 4;
    constexpr std::int64_t kSsmState = 16;
    constexpr std::int64_t kSsmGroup = 4;
    constexpr std::int64_t kSsmDtRank = 4;
    constexpr std::int64_t kKeyDim = kSsmState * kSsmGroup;     // 64
    constexpr std::int64_t kValueDim = kSsmState * kSsmDtRank;  // 64
    constexpr std::int64_t kConvDim = kKeyDim * 2 + kValueDim;  // 192

    std::unique_ptr<gguf_context, GgufDeleter> ctx(gguf_init_empty());
    REQUIRE(ctx != nullptr);
    const std::string arch = "qwen35";
    gguf_set_val_str(ctx.get(), "general.architecture", arch.c_str());
    gguf_set_val_str(ctx.get(), "general.name", "qwen35-ckpt-tiny");

    auto set_u32 = [&](const char* suffix, std::uint32_t v) {
        gguf_set_val_u32(ctx.get(), (arch + "." + suffix).c_str(), v);
    };
    auto set_f32 = [&](const char* suffix, float v) {
        gguf_set_val_f32(ctx.get(), (arch + "." + suffix).c_str(), v);
    };

    set_u32("context_length", 2048);
    set_u32("embedding_length", static_cast<std::uint32_t>(kEmbd));
    set_u32("block_count", 2);
    set_u32("feed_forward_length", static_cast<std::uint32_t>(kFf));
    set_u32("attention.head_count", static_cast<std::uint32_t>(kHead));
    set_u32("attention.head_count_kv", static_cast<std::uint32_t>(kHeadKv));
    set_u32("attention.key_length", static_cast<std::uint32_t>(kHeadDim));
    set_u32("attention.value_length", static_cast<std::uint32_t>(kHeadDim));
    set_u32("rope.dimension_count", static_cast<std::uint32_t>(kHeadDim));
    set_f32("attention.layer_norm_rms_epsilon", 1e-6f);
    set_u32("full_attention_interval", 2);
    set_u32("ssm.conv_kernel", static_cast<std::uint32_t>(kSsmConv));
    set_u32("ssm.inner_size", static_cast<std::uint32_t>(kValueDim));
    set_u32("ssm.state_size", static_cast<std::uint32_t>(kSsmState));
    set_u32("ssm.time_step_rank", static_cast<std::uint32_t>(kSsmDtRank));
    set_u32("ssm.group_count", static_cast<std::uint32_t>(kSsmGroup));

    const std::int32_t rope_sections[4] = {11, 11, 10, 0};
    gguf_set_arr_data(ctx.get(), "qwen35.rope.dimension_sections", GGUF_TYPE_INT32, rope_sections, 4);

    gguf_set_val_str(ctx.get(), "tokenizer.ggml.model", "gpt2");
    const char* tokens[kVocab] = {"<|endoftext|>", "a", "b", "ab"};
    gguf_set_arr_str(ctx.get(), "tokenizer.ggml.tokens", tokens, kVocab);
    const std::int32_t token_types[kVocab] = {3, 1, 1, 1};
    gguf_set_arr_data(ctx.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, token_types, kVocab);
    const char* merges[1] = {"a b"};
    gguf_set_arr_str(ctx.get(), "tokenizer.ggml.merges", merges, 1);
    gguf_set_val_u32(ctx.get(), "tokenizer.ggml.eos_token_id", 0);

    ggml_init_params gparams{std::size_t{4} << 20, nullptr, /*no_alloc=*/false};
    std::unique_ptr<ggml_context, GgmlDeleter> gctx(ggml_init(gparams));
    REQUIRE(gctx != nullptr);

    auto add_1d = [&](const char* name, std::int64_t n0, float fill = 0.0f) -> ggml_tensor* {
        ggml_tensor* t = ggml_new_tensor_1d(gctx.get(), GGML_TYPE_F32, n0);
        REQUIRE(t != nullptr);
        ggml_set_name(t, name);
        auto* f = static_cast<float*>(t->data);
        for (std::int64_t i = 0; i < n0; ++i) f[i] = fill;
        gguf_add_tensor(ctx.get(), t);
        return t;
    };
    auto add_2d = [&](const char* name, std::int64_t n0, std::int64_t n1, float fill = 0.0f) -> ggml_tensor* {
        ggml_tensor* t = ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, n0, n1);
        REQUIRE(t != nullptr);
        ggml_set_name(t, name);
        auto* f = static_cast<float*>(t->data);
        const std::int64_t total = n0 * n1;
        for (std::int64_t i = 0; i < total; ++i) f[i] = fill;
        gguf_add_tensor(ctx.get(), t);
        return t;
    };

    ggml_tensor* tok_embd = add_2d("token_embd.weight", kEmbd, kVocab);
    (void)add_1d("output_norm.weight", kEmbd, 1.0f);
    ggml_tensor* out_w = add_2d("output.weight", kEmbd, kVocab);

    auto* emb_f = static_cast<float*>(tok_embd->data);
    auto* out_f = static_cast<float*>(out_w->data);
    for (std::int64_t i = 0; i < kEmbd; ++i) out_f[i] = -10.0f;  // suppress EOS token 0
    for (std::int64_t t = 1; t < kVocab; ++t) {
        emb_f[t * kEmbd + t] = 1.0f;
        const std::int64_t next_tok = (t % (kVocab - 1)) + 1;
        out_f[next_tok * kEmbd + t] = 1.0f;
    }

    // Layer 0: Gated DeltaNet recurrent block.
    (void)add_1d("blk.0.attn_norm.weight", kEmbd, 1.0f);
    (void)add_1d("blk.0.post_attention_norm.weight", kEmbd, 1.0f);
    (void)add_2d("blk.0.attn_qkv.weight", kEmbd, kConvDim, 0.05f);
    (void)add_2d("blk.0.attn_gate.weight", kEmbd, kValueDim, 0.05f);
    (void)add_2d("blk.0.ssm_conv1d.weight", kSsmConv, kConvDim, 0.05f);
    (void)add_1d("blk.0.ssm_dt.bias", kSsmDtRank, 0.0f);
    (void)add_1d("blk.0.ssm_a", kSsmDtRank, -0.1f);
    (void)add_2d("blk.0.ssm_beta.weight", kEmbd, kSsmDtRank, 0.05f);
    (void)add_2d("blk.0.ssm_alpha.weight", kEmbd, kSsmDtRank, 0.05f);
    (void)add_1d("blk.0.ssm_norm.weight", kSsmState, 1.0f);
    (void)add_2d("blk.0.ssm_out.weight", kValueDim, kEmbd, 0.01f);
    (void)add_2d("blk.0.ffn_gate.weight", kEmbd, kFf);
    (void)add_2d("blk.0.ffn_down.weight", kFf, kEmbd);
    (void)add_2d("blk.0.ffn_up.weight", kEmbd, kFf);

    // Layer 1: Full attention block with M-RoPE.
    (void)add_1d("blk.1.attn_norm.weight", kEmbd, 1.0f);
    (void)add_1d("blk.1.post_attention_norm.weight", kEmbd, 1.0f);
    (void)add_2d("blk.1.attn_q.weight", kEmbd, kHeadDim * kHead * 2);
    (void)add_2d("blk.1.attn_k.weight", kEmbd, kHeadDim * kHeadKv);
    (void)add_2d("blk.1.attn_v.weight", kEmbd, kHeadDim * kHeadKv);
    (void)add_2d("blk.1.attn_output.weight", kHeadDim * kHead, kEmbd);
    (void)add_1d("blk.1.attn_q_norm.weight", kHeadDim, 1.0f);
    (void)add_1d("blk.1.attn_k_norm.weight", kHeadDim, 1.0f);
    (void)add_2d("blk.1.ffn_gate.weight", kEmbd, kFf);
    (void)add_2d("blk.1.ffn_down.weight", kFf, kEmbd);
    (void)add_2d("blk.1.ffn_up.weight", kEmbd, kFf);

    const std::string out_path = dir.file_utf8(filename);
    REQUIRE(gguf_write_to_file(ctx.get(), out_path.c_str(), /*only_meta=*/false));
    return out_path;
}

// Writes a tiny rank-2 LoRA adapter GGUF targeting layer 0's recurrent
// `blk.0.attn_qkv.weight` projection of WriteTinyHybridQwen35Gguf.
std::string WriteTinyQwen35LoraGguf(const ScopedTempDir& dir, const std::string& filename, float fill) {
    struct GgufDeleter {
        void operator()(gguf_context* p) const noexcept {
            if (p != nullptr) gguf_free(p);
        }
    };
    struct GgmlDeleter {
        void operator()(ggml_context* p) const noexcept {
            if (p != nullptr) ggml_free(p);
        }
    };

    constexpr std::int64_t kEmbd = 64;
    constexpr std::int64_t kConvDim = 192;
    constexpr std::int64_t kRank = 2;

    std::unique_ptr<gguf_context, GgufDeleter> ctx(gguf_init_empty());
    REQUIRE(ctx != nullptr);
    gguf_set_val_str(ctx.get(), "general.type", "adapter");
    gguf_set_val_str(ctx.get(), "adapter.type", "lora");
    gguf_set_val_str(ctx.get(), "general.architecture", "qwen35");
    gguf_set_val_str(ctx.get(), "general.base_model.0.name", "qwen35-ckpt-tiny");
    gguf_set_val_f32(ctx.get(), "adapter.lora.alpha", 2.0f);

    ggml_init_params gparams{std::size_t{2} << 20, nullptr, /*no_alloc=*/false};
    std::unique_ptr<ggml_context, GgmlDeleter> gctx(ggml_init(gparams));
    REQUIRE(gctx != nullptr);

    auto add_2d = [&](const char* name, std::int64_t n0, std::int64_t n1, float v) {
        ggml_tensor* t = ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, n0, n1);
        REQUIRE(t != nullptr);
        ggml_set_name(t, name);
        auto* f = static_cast<float*>(t->data);
        const std::int64_t total = n0 * n1;
        for (std::int64_t i = 0; i < total; ++i) f[i] = v;
        gguf_add_tensor(ctx.get(), t);
    };

    add_2d("blk.0.attn_qkv.weight.lora_a", kEmbd, kRank, fill);
    add_2d("blk.0.attn_qkv.weight.lora_b", kRank, kConvDim, fill);

    const std::string out_path = dir.file_utf8(filename);
    REQUIRE(gguf_write_to_file(ctx.get(), out_path.c_str(), /*only_meta=*/false));
    return out_path;
}

std::vector<Token> MakePatternPrompt(std::size_t len, Token first_tok, std::size_t offset = 0) {
    std::vector<Token> out;
    out.reserve(len);
    if (len == 0) return out;
    out.push_back(first_tok);
    for (std::size_t i = 1; i < len; ++i) {
        out.push_back(static_cast<Token>(((i + offset) % 3u) + 1u));
    }
    return out;
}

}  // namespace

TEST_CASE("llamacpp backend: fault injected mid smoke-decode fails Load and marks bound device unhealthy") {
    const std::string gguf_path = WriteTinyVariedLlamaGguf("mid_smoke_fault.gguf");
    const ScopedFileRemove cleanup{gguf_path};

    auto tracker = std::make_shared<DeviceHealthTracker>("llamacpp");
    LlamaCppBackend be;
    BindBackendDeviceHealth(&be, tracker, {"CUDA0"});

    LoadOptions opts;
    opts.model_path = gguf_path;
    opts.n_ctx = 64;
    opts.n_batch = 16;  // splits prompt prefill across 2 chunks, then greedy decode steps
    opts.startup_smoke_test = true;

    // Inject a compute failure (-3 = GGML_STATUS_FAILED) on the 4th decode call
    // inside RunStartupSmokeTest (after prefill chunks 1-2 and greedy step 1 succeed).
    {
        detail::ScopedSmokeDecodeFaultInjectorForTest inject(/*fail_on_call=*/4u, /*fault_rc=*/-3);
        const Status st = be.Load(opts);
        INFO("mid-smoke fault error: " << st.message);
        CHECK_FALSE(st.ok());
        CHECK(st.code == ErrorCode::kLoadFailed);
        CHECK(st.message.find("rc=-3") != std::string::npos);
        CHECK(detail::ScopedSmokeDecodeFaultInjectorForTest::CallsObserved() == 4u);
        CHECK_FALSE(be.IsLoaded());
    }

    // Bound device must have transitioned to unhealthy with kDecodeComputeFailed.
    const DeviceHealthEntry entry = tracker->GetDeviceState("CUDA0");
    CHECK(entry.state == DeviceHealthState::kUnhealthy);
    CHECK(entry.reason == DeviceFaultReason::kDecodeComputeFailed);
    CHECK(entry.fault_count == 1u);

    // Subsequent Load() without fault injection fails fast at the pre-decode guard (-1000)
    // until explicit device recovery is performed.
    const Status fast_fail = be.Load(opts);
    CHECK_FALSE(fast_fail.ok());
    CHECK(fast_fail.code == ErrorCode::kLoadFailed);
    CHECK(fast_fail.message.find("rc=" + std::to_string(kDeviceUnhealthyDecodeSentinel)) != std::string::npos);
    CHECK_FALSE(be.IsLoaded());

    REQUIRE(tracker->RecoverDevice("CUDA0").ok());
    const Status recovered = be.Load(opts);
    INFO("recovered load error: " << recovered.message);
    REQUIRE(recovered.ok());
    CHECK(be.IsLoaded());

    be.Unload();
    UnbindBackendDeviceHealth(&be);
}

TEST_CASE("llamacpp backend: pending request queue enforces count and prompt byte bounds") {
    const std::string gguf_path = WriteTinyVariedLlamaGguf("pending_queue_bounds.gguf");
    const ScopedFileRemove cleanup{gguf_path};

    // 1. Out-of-range queue limits fail fast in Load() with kInvalidArgument.
    {
        LlamaCppBackend bad_be;
        LoadOptions bad_opts;
        bad_opts.model_path = gguf_path;
        bad_opts.max_pending_requests = kMaxPendingRequests + 1u;
        CHECK(bad_be.Load(bad_opts).code == ErrorCode::kInvalidArgument);

        bad_opts.max_pending_requests = 0;
        bad_opts.max_pending_prompt_bytes = kMaxPendingPromptBytes + 1u;
        CHECK(bad_be.Load(bad_opts).code == ErrorCode::kInvalidArgument);
    }

    // 2. Multi-slot (n_slots=2) count limit rejects excess submitters immediately without enqueueing.
    {
        LlamaCppBackend be;
        LoadOptions opts;
        opts.model_path = gguf_path;
        opts.n_ctx = 256;
        opts.n_batch = 32;
        opts.n_slots = 2;
        opts.prefix_coalesce = false;
        opts.max_pending_requests = 2;
        REQUIRE(be.Load(opts).ok());

        const QueueStats init_stats = be.GetQueueStats();
        CHECK(init_stats.max_pending_requests == 2u);
        CHECK(init_stats.max_pending_prompt_bytes == kDefaultMaxPendingPromptBytes);
        CHECK(init_stats.pending_requests == 0u);
        CHECK(init_stats.rejected_requests == 0u);

        std::vector<Token> prompt;
        REQUIRE(be.Tokenize("The", /*add_special=*/true, prompt).ok());

        std::mutex mu;
        std::condition_variable cv;
        bool holder_blocked = false;
        bool release_holder = false;
        std::atomic<bool> cancel_all{false};

        auto holder = std::async(std::launch::async, [&] {
            GenerateRequest req;
            req.prompt = prompt;
            req.max_new_tokens = 4;
            req.sampling.temperature = 0.0f;
            return be.Generate(
                req,
                [&](const TokenEvent& ev) {
                    if (ev.index == 0) {
                        std::unique_lock<std::mutex> lk(mu);
                        holder_blocked = true;
                        cv.notify_all();
                        cv.wait_for(lk, std::chrono::seconds(2), [&] { return release_holder; });
                    }
                    return !cancel_all.load(std::memory_order_acquire);
                },
                [&] { return cancel_all.load(std::memory_order_acquire); });
        });

        {
            std::unique_lock<std::mutex> lk(mu);
            REQUIRE(cv.wait_for(lk, std::chrono::seconds(2), [&] { return holder_blocked; }));
        }

        // Enqueue 2 waiters (filling max_pending_requests == 2 while worker is held inside on_token).
        auto submit_waiter = [&] {
            return std::async(std::launch::async, [&] {
                GenerateRequest req;
                req.prompt = prompt;
                req.max_new_tokens = 2;
                req.sampling.temperature = 0.0f;
                return be.Generate(
                    req, [](const TokenEvent&) { return true; },
                    [&] { return cancel_all.load(std::memory_order_acquire); });
            });
        };
        auto w1 = submit_waiter();
        auto w2 = submit_waiter();
        for (int spin = 0; spin < 100 && be.GetQueueStats().pending_requests < 2u; ++spin) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        REQUIRE(be.GetQueueStats().pending_requests == 2u);

        // Excess submitters fail synchronously without blocking or growing pending_queue.
        GenerateRequest over_req;
        over_req.prompt = prompt;
        over_req.max_new_tokens = 2;
        over_req.sampling.temperature = 0.0f;
        const GenerateResult over1 = be.Generate(over_req, {});
        const GenerateResult over2 = be.Generate(over_req, {});

        CHECK_FALSE(over1.status.ok());
        CHECK(over1.status.code == ErrorCode::kOverloaded);
        CHECK(over1.stop_reason == StopReason::kError);
        CHECK(over1.queue_overloaded);
        CHECK_FALSE(over2.status.ok());
        CHECK(over2.queue_overloaded);

        const QueueStats mid_stats = be.GetQueueStats();
        CHECK(mid_stats.pending_requests == 2u);
        CHECK(mid_stats.rejected_requests == 2u);

        cancel_all.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu);
            release_holder = true;
        }
        cv.notify_all();

        (void)w1.get();
        (void)w2.get();
        (void)holder.get();
        CHECK(be.GetQueueStats().pending_requests == 0u);
        CHECK(be.GetQueueStats().pending_prompt_bytes == 0u);
        CHECK(be.GetQueueStats().rejected_requests == 2u);
        be.Unload();
    }

    // 3. Single-slot (n_slots=1) prompt-byte budget rejects oversized queued payloads immediately.
    {
        LlamaCppBackend be;
        LoadOptions opts;
        opts.model_path = gguf_path;
        opts.n_ctx = 128;
        opts.n_batch = 32;
        opts.n_slots = 1;
        opts.max_pending_requests = 4;
        opts.max_pending_prompt_bytes = 32;  // room for 8 int32_t tokens total across queued waiters
        REQUIRE(be.Load(opts).ok());

        std::mutex mu;
        std::condition_variable cv;
        bool holder_blocked = false;
        bool release_holder = false;

        auto holder = std::async(std::launch::async, [&] {
            GenerateRequest req;
            req.prompt = {1, 2, 3, 4};
            req.max_new_tokens = 2;
            req.sampling.temperature = 0.0f;
            return be.Generate(req, [&](const TokenEvent& ev) {
                if (ev.index == 0) {
                    std::unique_lock<std::mutex> lk(mu);
                    holder_blocked = true;
                    cv.notify_all();
                    cv.wait_for(lk, std::chrono::seconds(2), [&] { return release_holder; });
                }
                return true;
            });
        });

        {
            std::unique_lock<std::mutex> lk(mu);
            REQUIRE(cv.wait_for(lk, std::chrono::seconds(2), [&] { return holder_blocked; }));
        }

        // First queued request holds 4 tokens = 16 bytes (<= 32).
        auto w1 = std::async(std::launch::async, [&] {
            GenerateRequest req;
            req.prompt = {1, 2, 3, 4};
            req.max_new_tokens = 2;
            req.sampling.temperature = 0.0f;
            return be.Generate(req, {});
        });
        for (int spin = 0; spin < 100 && be.GetQueueStats().pending_requests < 1u; ++spin) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        REQUIRE(be.GetQueueStats().pending_requests == 1u);
        CHECK(be.GetQueueStats().pending_prompt_bytes == 4u * sizeof(Token));

        // Second queued request wants 6 tokens = 24 bytes (16 + 24 = 40 > 32) -> rejected immediately.
        GenerateRequest over_bytes_req;
        over_bytes_req.prompt = {1, 2, 3, 4, 5, 6};
        over_bytes_req.max_new_tokens = 2;
        over_bytes_req.sampling.temperature = 0.0f;
        const GenerateResult over_bytes = be.Generate(over_bytes_req, {});
        CHECK_FALSE(over_bytes.status.ok());
        CHECK(over_bytes.status.code == ErrorCode::kOverloaded);
        CHECK(over_bytes.stop_reason == StopReason::kError);
        CHECK(over_bytes.queue_overloaded);
        CHECK(be.GetQueueStats().pending_requests == 1u);
        CHECK(be.GetQueueStats().pending_prompt_bytes == 4u * sizeof(Token));
        CHECK(be.GetQueueStats().rejected_requests == 1u);

        {
            std::lock_guard<std::mutex> lk(mu);
            release_holder = true;
        }
        cv.notify_all();

        const GenerateResult w1_res = w1.get();
        const GenerateResult h_res = holder.get();
        CHECK(h_res.status.ok());
        CHECK(w1_res.status.ok());
        CHECK(be.GetQueueStats().pending_requests == 0u);
        CHECK(be.GetQueueStats().pending_prompt_bytes == 0u);
        be.Unload();
    }
}

TEST_CASE("llamacpp backend: cancelled queued request completes immediately without waiting for a free slot") {
    const std::string gguf_path = WriteTinyVariedLlamaGguf("cancel_pending_prune.gguf");
    const ScopedFileRemove cleanup{gguf_path};

    // 1. Single-slot (n_slots=1): second queued request cancelled while first is running.
    {
        LlamaCppBackend be;
        LoadOptions opts;
        opts.model_path = gguf_path;
        opts.n_ctx = 128;
        opts.n_batch = 32;
        opts.n_slots = 1;
        opts.max_pending_requests = 1;
        REQUIRE(be.Load(opts).ok());

        std::mutex mu;
        std::condition_variable cv;
        bool first_in_token = false;
        bool release_first = false;

        auto first = std::async(std::launch::async, [&] {
            GenerateRequest req;
            req.prompt = {1, 2, 3};
            req.max_new_tokens = 2;
            req.sampling.temperature = 0.0f;
            return be.Generate(req, [&](const TokenEvent& ev) {
                if (ev.index == 0) {
                    std::unique_lock<std::mutex> lk(mu);
                    first_in_token = true;
                    cv.notify_all();
                    cv.wait_for(lk, std::chrono::seconds(2), [&] { return release_first; });
                }
                return true;
            });
        });

        {
            std::unique_lock<std::mutex> lk(mu);
            REQUIRE(cv.wait_for(lk, std::chrono::seconds(2), [&] { return first_in_token; }));
        }

        std::atomic<bool> cancel_second{false};
        auto second = std::async(std::launch::async, [&] {
            GenerateRequest req;
            req.prompt = {1, 2, 3, 4};
            req.max_new_tokens = 2;
            req.sampling.temperature = 0.0f;
            return be.Generate(
                req, [](const TokenEvent&) { return true; },
                [&] { return cancel_second.load(std::memory_order_acquire); });
        });

        for (int spin = 0; spin < 100 && be.GetQueueStats().pending_requests < 1u; ++spin) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        REQUIRE(be.GetQueueStats().pending_requests == 1u);

        // Cancel the queued second request while the first request still holds the sole slot.
        cancel_second.store(true, std::memory_order_release);
        const bool completed_while_first_running =
            (second.wait_for(std::chrono::milliseconds(250)) == std::future_status::ready);
        REQUIRE(completed_while_first_running);

        const GenerateResult r2 = second.get();
        CHECK(r2.status.ok());
        CHECK(r2.stop_reason == StopReason::kCancelled);
        CHECK(r2.generated_tokens == 0);
        CHECK_FALSE(r2.queue_overloaded);

        const QueueStats after_cancel = be.GetQueueStats();
        CHECK(after_cancel.pending_requests == 0u);
        CHECK(after_cancel.pending_prompt_bytes == 0u);
        CHECK(after_cancel.cancelled_pending_requests == 1u);

        // Because the cancelled request freed its queue slot (max_pending_requests == 1),
        // a third request can enqueue cleanly before the first slot finishes.
        auto third = std::async(std::launch::async, [&] {
            GenerateRequest req;
            req.prompt = {1, 2, 3};
            req.max_new_tokens = 2;
            req.sampling.temperature = 0.0f;
            return be.Generate(req, {});
        });
        for (int spin = 0; spin < 100 && be.GetQueueStats().pending_requests < 1u; ++spin) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        CHECK(be.GetQueueStats().pending_requests == 1u);

        {
            std::lock_guard<std::mutex> lk(mu);
            release_first = true;
        }
        cv.notify_all();

        const GenerateResult r1 = first.get();
        const GenerateResult r3 = third.get();
        CHECK(r1.status.ok());
        CHECK(r3.status.ok());
        CHECK(r3.generated_tokens == 2);
        be.Unload();
    }

    // 2. Multi-slot (n_slots=2): queued regular and exclusive requests are pruned before slot admission.
    {
        LlamaCppBackend be;
        LoadOptions opts;
        opts.model_path = gguf_path;
        opts.n_ctx = 256;
        opts.n_batch = 32;
        opts.n_slots = 2;
        opts.prefix_coalesce = false;
        opts.max_pending_requests = 2;
        REQUIRE(be.Load(opts).ok());

        std::mutex mu;
        std::condition_variable cv;
        bool holder_in_token = false;
        bool release_holder = false;

        auto holder = std::async(std::launch::async, [&] {
            GenerateRequest req;
            req.prompt = {1, 2, 3};
            req.max_new_tokens = 3;
            req.sampling.temperature = 0.0f;
            return be.Generate(req, [&](const TokenEvent& ev) {
                if (ev.index == 0) {
                    std::unique_lock<std::mutex> lk(mu);
                    holder_in_token = true;
                    cv.notify_all();
                    cv.wait_for(lk, std::chrono::seconds(2), [&] { return release_holder; });
                }
                return true;
            });
        });

        {
            std::unique_lock<std::mutex> lk(mu);
            REQUIRE(cv.wait_for(lk, std::chrono::seconds(2), [&] { return holder_in_token; }));
        }

        std::atomic<bool> cancel_queued{false};
        auto q_regular = std::async(std::launch::async, [&] {
            GenerateRequest req;
            req.prompt = {1, 2, 3, 4};
            req.max_new_tokens = 2;
            req.sampling.temperature = 0.0f;
            return be.Generate(
                req, [](const TokenEvent&) { return true; },
                [&] { return cancel_queued.load(std::memory_order_acquire); });
        });
        auto q_exclusive = std::async(std::launch::async, [&] {
            GenerateRequest req;
            req.prompt = {1, 2, 3, 4};
            req.max_new_tokens = 2;
            req.reset_context = false;  // marks PendingRequest::exclusive = true
            req.sampling.temperature = 0.0f;
            return be.Generate(
                req, [](const TokenEvent&) { return true; },
                [&] { return cancel_queued.load(std::memory_order_acquire); });
        });

        for (int spin = 0; spin < 100 && be.GetQueueStats().pending_requests < 2u; ++spin) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        REQUIRE(be.GetQueueStats().pending_requests == 2u);

        cancel_queued.store(true, std::memory_order_release);
        REQUIRE(q_regular.wait_for(std::chrono::milliseconds(250)) == std::future_status::ready);
        REQUIRE(q_exclusive.wait_for(std::chrono::milliseconds(250)) == std::future_status::ready);

        const GenerateResult res_reg = q_regular.get();
        const GenerateResult res_exc = q_exclusive.get();
        CHECK(res_reg.status.ok());
        CHECK(res_reg.stop_reason == StopReason::kCancelled);
        CHECK(res_exc.status.ok());
        CHECK(res_exc.stop_reason == StopReason::kCancelled);

        const QueueStats st = be.GetQueueStats();
        CHECK(st.pending_requests == 0u);
        CHECK(st.pending_prompt_bytes == 0u);
        CHECK(st.cancelled_pending_requests == 2u);

        {
            std::lock_guard<std::mutex> lk(mu);
            release_holder = true;
        }
        cv.notify_all();

        const GenerateResult h_res = holder.get();
        CHECK(h_res.status.ok());

        // Subsequent request runs normally (verifies pending_exclusive_count returned to 0).
        GenerateRequest follow_req;
        follow_req.prompt = {1, 2, 3};
        follow_req.max_new_tokens = 2;
        follow_req.sampling.temperature = 0.0f;
        const GenerateResult follow_res = be.Generate(follow_req, {});
        CHECK(follow_res.status.ok());
        CHECK(follow_res.generated_tokens == 2);
        be.Unload();
    }
}

TEST_CASE("llamacpp backend: queue overload maps to retryable unavailable, decode failure stays backend_error") {
    namespace core = sonder::inference;
    CHECK(core::llamacpp_detail::MapLlamaCppErrorCode(sonder::backends::llamacpp::ErrorCode::kOverloaded) ==
          core::ErrorCode::unavailable);
    CHECK(core::llamacpp_detail::MapLlamaCppErrorCode(sonder::backends::llamacpp::ErrorCode::kDecodeFailed) ==
          core::ErrorCode::backend_error);
    CHECK(ToString(sonder::backends::llamacpp::ErrorCode::kOverloaded) == "overloaded");
}

TEST_CASE("llamacpp backend: LoRA switch invalidates checkpoint_host_tier recurrent KV state") {
    const ScopedTempDir dir;
    const std::string model_path = WriteTinyHybridQwen35Gguf(dir, "qwen35-ckpt-tiny.gguf");
    const std::string lora_a = WriteTinyQwen35LoraGguf(dir, "lora_a.gguf", 0.05f);
    const std::string lora_b = WriteTinyQwen35LoraGguf(dir, "lora_b.gguf", -0.05f);
    const std::vector<std::string> roots{dir.utf8()};

    LlamaCppBackend be;
    LoadOptions opts;
    opts.model_path = model_path;
    opts.n_ctx = 1024;
    opts.n_batch = 512;
    opts.n_slots = 1;
    opts.prefix_cache = true;
    opts.cache_ram_mib = 16;  // enables CheckpointHostTier (4 MiB) + RadixPrefixCache (12 MiB)
    REQUIRE(be.Load(opts).ok());

    // Build shared 504-token prefix and diverging continuations:
    //   prompt_a        : [0..504) + 16 tokens = 520 tokens -> tail checkpoint at 504
    //   prompt_b_long   : [0..504) + 56 tokens = 560 tokens -> tail checkpoint at 544 only
    //   prompt_b_diverge: [0..504) + 6 shared + 10 diverged = 520 tokens (lcp=510 with prompt_b_long)
    //   unrelated       : 16 tokens starting with token 2 (lcp=0 with prefix_504 starting with token 1)
    const std::vector<Token> prefix_504 = MakePatternPrompt(504, /*first_tok=*/1, /*offset=*/0);
    std::vector<Token> prompt_a = prefix_504;
    prompt_a.insert(prompt_a.end(), 16, Token{1});

    std::vector<Token> prompt_b_long = prefix_504;
    prompt_b_long.insert(prompt_b_long.end(), 56, Token{2});

    std::vector<Token> prompt_b_diverge = prefix_504;
    prompt_b_diverge.insert(prompt_b_diverge.end(), 6, Token{2});
    prompt_b_diverge.insert(prompt_b_diverge.end(), 10, Token{3});

    const std::vector<Token> unrelated = MakePatternPrompt(16, /*first_tok=*/2, /*offset=*/1);

    auto run_once = [&](const std::vector<Token>& prompt) -> GenerateResult {
        GenerateRequest req;
        req.prompt = prompt;
        req.max_new_tokens = 1;
        req.sampling.temperature = 0.0f;
        return be.Generate(req, {});
    };

    // 1. Under LoRA A: capture checkpoint at 504 and spill it to checkpoint_host_tier.
    REQUIRE(ApplyLoraAdapters(be, {{lora_a, 1.0f}}, roots).ok());
    REQUIRE(run_once(prompt_a).status.ok());
    REQUIRE(run_once(unrelated).status.ok());
    const PrefixCheckpointCounters spilled_a = be.GetPrefixCheckpointStats();
    REQUIRE(spilled_a.host_entries >= 1u);
    REQUIRE(spilled_a.host_bytes > 0u);

    // 2. Switch LoRA A -> LoRA B: host checkpoint tier MUST be cleared immediately.
    REQUIRE(ApplyLoraAdapters(be, {{lora_b, 1.0f}}, roots).ok());
    const PrefixCheckpointCounters after_switch = be.GetPrefixCheckpointStats();
    CHECK(after_switch.host_entries == 0u);
    CHECK(after_switch.host_bytes == 0u);

    // 3. Under LoRA B: prompt_b_long populates slot 0 with a slot checkpoint only at 544.
    //    prompt_b_diverge diverges at lcp=510 (< 544), so RestorePartialCheckpoint queries
    //    checkpoint_host_tier.Lookup(prompt_b_diverge, 510). It MUST NOT restore LoRA A's
    //    stale 504-token recurrent checkpoint.
    REQUIRE(run_once(prompt_b_long).status.ok());
    const PrefixCheckpointCounters before_diverge_b = be.GetPrefixCheckpointStats();
    const GenerateResult res_diverge_b = run_once(prompt_b_diverge);
    REQUIRE(res_diverge_b.status.ok());
    const PrefixCheckpointCounters after_diverge_b = be.GetPrefixCheckpointStats();
    CHECK(after_diverge_b.host_hits == before_diverge_b.host_hits);
    CHECK(res_diverge_b.cached_tokens == 0);

    // 4. Control check: checkpoint_host_tier remains enabled after clearing and restores
    //    valid checkpoints captured under the SAME LoRA B.
    REQUIRE(run_once(unrelated).status.ok());
    REQUIRE(be.GetPrefixCheckpointStats().host_entries >= 1u);
    REQUIRE(be.GetPrefixCheckpointStats().host_bytes > 0u);
    REQUIRE(run_once(prompt_b_long).status.ok());
    const PrefixCheckpointCounters before_same_lora_hit = be.GetPrefixCheckpointStats();
    const GenerateResult res_same_lora = run_once(prompt_b_diverge);
    REQUIRE(res_same_lora.status.ok());
    CHECK(be.GetPrefixCheckpointStats().host_hits == before_same_lora_hit.host_hits + 1u);
    CHECK(res_same_lora.cached_tokens == 504);

    // 5. ClearLoraAdapters (LoRA B -> base weights) also clears checkpoint_host_tier.
    REQUIRE(run_once(unrelated).status.ok());
    REQUIRE(be.GetPrefixCheckpointStats().host_entries >= 1u);
    REQUIRE(ClearLoraAdapters(be).ok());
    CHECK(be.GetPrefixCheckpointStats().host_entries == 0u);
    CHECK(be.GetPrefixCheckpointStats().host_bytes == 0u);

    REQUIRE(run_once(prompt_b_long).status.ok());
    const PrefixCheckpointCounters before_base_diverge = be.GetPrefixCheckpointStats();
    const GenerateResult res_base_diverge = run_once(prompt_b_diverge);
    REQUIRE(res_base_diverge.status.ok());
    CHECK(be.GetPrefixCheckpointStats().host_hits == before_base_diverge.host_hits);
    CHECK(res_base_diverge.cached_tokens == 0);

    // 6. Scale change on the same adapter also clears checkpoint_host_tier.
    REQUIRE(ApplyLoraAdapters(be, {{lora_a, 1.0f}}, roots).ok());
    REQUIRE(run_once(prompt_a).status.ok());
    REQUIRE(run_once(unrelated).status.ok());
    REQUIRE(be.GetPrefixCheckpointStats().host_entries >= 1u);
    REQUIRE(ApplyLoraAdapters(be, {{lora_a, 0.5f}}, roots).ok());
    CHECK(be.GetPrefixCheckpointStats().host_entries == 0u);
    CHECK(be.GetPrefixCheckpointStats().host_bytes == 0u);

    be.Unload();
}

TEST_CASE("llamacpp backend: fatal decode device faults clear checkpoint_host_tier on single-slot and batch paths") {
    const ScopedTempDir dir;
    const std::string model_path = WriteTinyHybridQwen35Gguf(dir, "qwen35-fault-tiny.gguf");

    const std::vector<Token> prefix_504 = MakePatternPrompt(504, /*first_tok=*/1, /*offset=*/0);
    std::vector<Token> prompt_a = prefix_504;
    prompt_a.insert(prompt_a.end(), 16, Token{1});

    std::vector<Token> prompt_b_long = prefix_504;
    prompt_b_long.insert(prompt_b_long.end(), 56, Token{2});

    std::vector<Token> prompt_b_diverge = prefix_504;
    prompt_b_diverge.insert(prompt_b_diverge.end(), 6, Token{2});
    prompt_b_diverge.insert(prompt_b_diverge.end(), 10, Token{3});

    const std::vector<Token> unrelated = MakePatternPrompt(16, /*first_tok=*/2, /*offset=*/1);
    const std::vector<Token> short_prompt = {1, 2, 3, 1};

    // 1. Single-slot (n_slots=1): prefill fault and decode-step fault.
    {
        auto tracker = std::make_shared<DeviceHealthTracker>("llamacpp");
        LlamaCppBackend be;
        BindBackendDeviceHealth(&be, tracker, {"CUDA0"});

        LoadOptions opts;
        opts.model_path = model_path;
        opts.n_ctx = 1024;
        opts.n_batch = 512;
        opts.n_slots = 1;
        opts.prefix_cache = true;
        opts.cache_ram_mib = 16;
        REQUIRE(be.Load(opts).ok());

        auto seed_single_host_ckpt = [&] {
            GenerateRequest r1;
            r1.prompt = prompt_a;
            r1.max_new_tokens = 1;
            r1.sampling.temperature = 0.0f;
            REQUIRE(be.Generate(r1, {}).status.ok());

            GenerateRequest r2;
            r2.prompt = unrelated;
            r2.max_new_tokens = 1;
            r2.sampling.temperature = 0.0f;
            REQUIRE(be.Generate(r2, {}).status.ok());

            REQUIRE(be.GetPrefixCheckpointStats().host_entries >= 1u);
            REQUIRE(be.GetPrefixCheckpointStats().host_bytes > 0u);
        };

        // 1a. Prefill fatal device fault (GenerateSingleLocked prefill path).
        seed_single_host_ckpt();
        bool faulted_prefill = false;
        GenerateRequest pf_req;
        pf_req.prompt = short_prompt;
        pf_req.max_new_tokens = 2;
        pf_req.sampling.temperature = 0.0f;
        const GenerateResult pf_res = be.Generate(
            pf_req, {}, [&] {
                if (!faulted_prefill) {
                    faulted_prefill = true;
                    (void)tracker->MarkDeviceUnhealthy("CUDA0", DeviceFaultReason::kDeviceLost, kVkErrorDeviceLost);
                }
                return false;
            });
        CHECK_FALSE(pf_res.status.ok());
        CHECK(pf_res.stop_reason == StopReason::kError);
        CHECK(be.GetPrefixCheckpointStats().host_entries == 0u);
        CHECK(be.GetPrefixCheckpointStats().host_bytes == 0u);

        // After device recovery, stale pre-fault checkpoint is absent and must not hit.
        REQUIRE(tracker->RecoverDevice("CUDA0").ok());
        GenerateRequest long_req;
        long_req.prompt = prompt_b_long;
        long_req.max_new_tokens = 1;
        long_req.sampling.temperature = 0.0f;
        REQUIRE(be.Generate(long_req, {}).status.ok());
        const PrefixCheckpointCounters before_div = be.GetPrefixCheckpointStats();
        GenerateRequest div_req;
        div_req.prompt = prompt_b_diverge;
        div_req.max_new_tokens = 1;
        div_req.sampling.temperature = 0.0f;
        const GenerateResult div_res = be.Generate(div_req, {});
        REQUIRE(div_res.status.ok());
        CHECK(be.GetPrefixCheckpointStats().host_hits == before_div.host_hits);
        CHECK(div_res.cached_tokens == 0);

        // 1b. Decode-step fatal device fault (GenerateSingleLocked decode path).
        seed_single_host_ckpt();
        GenerateRequest dec_req;
        dec_req.prompt = short_prompt;
        dec_req.max_new_tokens = 3;
        dec_req.sampling.temperature = 0.0f;
        bool saw_token0 = false;
        const GenerateResult dec_res = be.Generate(dec_req, [&](const TokenEvent& ev) {
            if (ev.index == 0) {
                saw_token0 = true;
                (void)tracker->MarkDeviceUnhealthy("CUDA0", DeviceFaultReason::kDeviceLost, kVkErrorDeviceLost);
            }
            return true;
        });
        REQUIRE(saw_token0);
        CHECK_FALSE(dec_res.status.ok());
        CHECK(dec_res.stop_reason == StopReason::kError);
        CHECK(be.GetPrefixCheckpointStats().host_entries == 0u);
        CHECK(be.GetPrefixCheckpointStats().host_bytes == 0u);

        be.Unload();
        UnbindBackendDeviceHealth(&be);
    }

    // 2. Multi-slot batch worker (n_slots=2): fast-path prefill, fast-path decode, and multi-active batch faults.
    {
        auto tracker = std::make_shared<DeviceHealthTracker>("llamacpp");
        LlamaCppBackend be;
        BindBackendDeviceHealth(&be, tracker, {"CUDA0"});

        LoadOptions opts;
        opts.model_path = model_path;
        opts.n_ctx = 2048;
        opts.n_batch = 512;
        opts.n_slots = 2;
        opts.prefix_cache = true;
        opts.prefix_coalesce = false;
        opts.cache_ram_mib = 16;
        REQUIRE(be.Load(opts).ok());

        auto seed_batch_host_ckpt = [&] {
            GenerateRequest r1;
            r1.prompt = prompt_a;
            r1.session_key = "seed-s0";
            r1.max_new_tokens = 1;
            r1.sampling.temperature = 0.0f;
            REQUIRE(be.Generate(r1, {}).status.ok());

            // Same session_key selects slot 0 with lcp=0 and spills prompt_a's 504 checkpoint to host.
            GenerateRequest r2;
            r2.prompt = unrelated;
            r2.session_key = "seed-s0";
            r2.max_new_tokens = 1;
            r2.sampling.temperature = 0.0f;
            REQUIRE(be.Generate(r2, {}).status.ok());

            REQUIRE(be.GetPrefixCheckpointStats().host_entries >= 1u);
            REQUIRE(be.GetPrefixCheckpointStats().host_bytes > 0u);
        };

        // 2a. Batch worker fast-path prefill fault.
        seed_batch_host_ckpt();
        std::atomic<bool> faulted_batch_prefill{false};
        GenerateRequest bpf_req;
        bpf_req.prompt = short_prompt;
        bpf_req.max_new_tokens = 2;
        bpf_req.sampling.temperature = 0.0f;
        const GenerateResult bpf_res = be.Generate(
            bpf_req, {}, [&] {
                if (!faulted_batch_prefill.exchange(true, std::memory_order_acq_rel)) {
                    (void)tracker->MarkDeviceUnhealthy("CUDA0", DeviceFaultReason::kDeviceLost, kVkErrorDeviceLost);
                }
                return false;
            });
        CHECK_FALSE(bpf_res.status.ok());
        CHECK(bpf_res.stop_reason == StopReason::kError);
        CHECK(be.GetPrefixCheckpointStats().host_entries == 0u);
        CHECK(be.GetPrefixCheckpointStats().host_bytes == 0u);

        // 2b. Batch worker fast-path decode fault.
        REQUIRE(tracker->RecoverDevice("CUDA0").ok());
        seed_batch_host_ckpt();
        GenerateRequest bdec_req;
        bdec_req.prompt = short_prompt;
        bdec_req.max_new_tokens = 3;
        bdec_req.sampling.temperature = 0.0f;
        bool saw_batch_tok0 = false;
        const GenerateResult bdec_res = be.Generate(bdec_req, [&](const TokenEvent& ev) {
            if (ev.index == 0) {
                saw_batch_tok0 = true;
                (void)tracker->MarkDeviceUnhealthy("CUDA0", DeviceFaultReason::kDeviceLost, kVkErrorDeviceLost);
            }
            return true;
        });
        REQUIRE(saw_batch_tok0);
        CHECK_FALSE(bdec_res.status.ok());
        CHECK(bdec_res.stop_reason == StopReason::kError);
        CHECK(be.GetPrefixCheckpointStats().host_entries == 0u);
        CHECK(be.GetPrefixCheckpointStats().host_bytes == 0u);

        // 2c. Multi-active batch step fault (active.size() == 2).
        REQUIRE(tracker->RecoverDevice("CUDA0").ok());
        seed_batch_host_ckpt();

        std::mutex mu;
        std::condition_variable cv;
        bool holder_in_token = false;
        bool release_holder = false;

        auto first = std::async(std::launch::async, [&] {
            GenerateRequest req;
            req.prompt = short_prompt;
            req.session_key = "multi-1";
            req.max_new_tokens = 4;
            req.sampling.temperature = 0.0f;
            return be.Generate(req, [&](const TokenEvent& ev) {
                if (ev.index == 0) {
                    std::unique_lock<std::mutex> lk(mu);
                    holder_in_token = true;
                    cv.notify_all();
                    cv.wait_for(lk, std::chrono::seconds(2), [&] { return release_holder; });
                }
                return true;
            });
        });

        {
            std::unique_lock<std::mutex> lk(mu);
            REQUIRE(cv.wait_for(lk, std::chrono::seconds(2), [&] { return holder_in_token; }));
        }

        auto second = std::async(std::launch::async, [&] {
            GenerateRequest req;
            req.prompt = {2, 3, 1, 2};
            req.session_key = "multi-2";
            req.max_new_tokens = 2;
            req.sampling.temperature = 0.0f;
            return be.Generate(req, {});
        });
        for (int spin = 0; spin < 100 && be.GetQueueStats().pending_requests < 1u; ++spin) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        REQUIRE(be.GetQueueStats().pending_requests == 1u);

        // Trip CUDA0 right before releasing first's token-0 callback so the next loop
        // iteration admits second (active.size() == 2) and hits the multi-slot batch fault path.
        (void)tracker->MarkDeviceUnhealthy("CUDA0", DeviceFaultReason::kDeviceLost, kVkErrorDeviceLost);
        {
            std::lock_guard<std::mutex> lk(mu);
            release_holder = true;
        }
        cv.notify_all();

        const GenerateResult res1 = first.get();
        const GenerateResult res2 = second.get();
        CHECK_FALSE(res1.status.ok());
        CHECK_FALSE(res2.status.ok());
        CHECK(be.GetPrefixCheckpointStats().host_entries == 0u);
        CHECK(be.GetPrefixCheckpointStats().host_bytes == 0u);

        be.Unload();
        UnbindBackendDeviceHealth(&be);
    }
}

TEST_CASE("llamacpp exclusive single-slot task clears stale seq_cp shared-prefix decode lineage") {
    const std::string gguf_path = WriteTinyVariedLlamaGguf("exclusive_lineage_reset.gguf");
    ScopedFileRemove cleanup{gguf_path};

    LoadOptions opts;
    opts.model_path = gguf_path;
    opts.n_gpu_layers = 0;
    opts.n_ctx = 128;
    opts.n_batch = 64;
    opts.n_threads = 1;
    opts.n_slots = 2;
    opts.kv_unified = true;
    opts.prefix_cache = true;
    opts.prefix_coalesce = true;
    opts.min_coalesce_prefix_tokens = 8;
    opts.max_coalesce_wait_ms = 200;

    LlamaCppBackend be;
    REQUIRE(be.Load(opts).ok());

    // 1. Two concurrent agents sharing a 12-token prefix coalesce via `llama_memory_seq_cp`
    //    and establish physical KV sharing lineage across slot 0 and slot 1.
    const std::vector<Token> shared_p = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    std::vector<Token> p_a = shared_p;
    p_a.push_back(13);
    p_a.push_back(14);
    std::vector<Token> p_b = shared_p;
    p_b.push_back(15);
    p_b.push_back(16);

    {
        // Deterministic admission barrier: holds the batch worker until BOTH requests are in
        // `pending_queue` so OS thread scheduling under `ctest -j8` cannot let `fa` finish
        // prefilling before `fb` arrives (fixes flake #570).
        detail::ScopedWaitForPendingBeforeFirstAdmitForTest admit_barrier(2u, 5000u);

        auto fa = std::async(std::launch::async, [&] {
            GenerateRequest req;
            req.prompt = p_a;
            req.session_key = "lin-a";
            req.max_new_tokens = 4;
            req.sampling.temperature = 0.0f;
            return be.Generate(req, {});
        });
        auto fb = std::async(std::launch::async, [&] {
            GenerateRequest req;
            req.prompt = p_b;
            req.session_key = "lin-b";
            req.max_new_tokens = 4;
            req.sampling.temperature = 0.0f;
            return be.Generate(req, {});
        });
        REQUIRE(fa.get().status.ok());
        REQUIRE(fb.get().status.ok());
    }
    REQUIRE(be.GetPrefixCoalescerStats().coalesced_followers >= 1u);
    REQUIRE(be.GetSharedPrefixDecodeStats().fused_decode_steps >= 1u);

    // 2. Evict ONLY slot 0 via an exclusive single-slot `no_cache_retain` + `!reset_context` request,
    //    then repopulate slot 0 with `shared_p` into FRESH disjoint KV cells via a `capture_at_tokens`
    //    + `!reset_context` exclusive task (leaving slot 1 untouched in unified KV memory!).
    {
        GenerateRequest wipe_slot0;
        wipe_slot0.prompt = {1, 2};
        wipe_slot0.max_new_tokens = 1;
        wipe_slot0.reset_context = false;
        wipe_slot0.no_cache_retain = true;
        wipe_slot0.sampling.temperature = 0.0f;
        REQUIRE(be.Generate(wipe_slot0, {}).status.ok());

        GenerateRequest refill_slot0;
        refill_slot0.prompt = shared_p;
        refill_slot0.prompt.push_back(13);
        refill_slot0.max_new_tokens = 1;
        refill_slot0.reset_context = false;
        refill_slot0.capture_at_tokens = 4;
        refill_slot0.sampling.temperature = 0.0f;
        const auto cap_res = be.Generate(refill_slot0, {});
        REQUIRE(cap_res.status.ok());
        CHECK(cap_res.state_captured);
    }

    // 3. Now slot 0 and slot 1 both hold cached `shared_p` tokens (`>= 12`), but on DISJOINT physical KV cells!
    //    Concurrent decode on slot 0 + slot 1 (< 32 prompt tokens so cross-slot re-clone does not fire)
    //    MUST NOT report false `fused_decode_steps` from stale pre-exclusive `seq_cp` lineage.
    const std::uint64_t fused_before = be.GetSharedPrefixDecodeStats().fused_decode_steps;
    const std::uint64_t followers_before = be.GetPrefixCoalescerStats().coalesced_followers;
    {
        std::vector<Token> p_c = shared_p;
        p_c.push_back(13);
        p_c.push_back(17);
        std::vector<Token> p_d = shared_p;
        p_d.push_back(15);
        p_d.push_back(17);

        std::mutex mu;
        std::condition_variable cv;
        int at_tok0 = 0;
        auto sync_tok0 = [&](const TokenEvent& ev) {
            if (ev.index == 0) {
                std::unique_lock<std::mutex> lk(mu);
                ++at_tok0;
                cv.notify_all();
                cv.wait_for(lk, std::chrono::seconds(2), [&] { return at_tok0 >= 2; });
            }
            return true;
        };

        auto fc = std::async(std::launch::async, [&] {
            GenerateRequest req;
            req.prompt = p_c;
            req.session_key = "lin-c";
            req.max_new_tokens = 4;
            req.sampling.temperature = 0.0f;
            return be.Generate(req, sync_tok0);
        });
        auto fd = std::async(std::launch::async, [&] {
            GenerateRequest req;
            req.prompt = p_d;
            req.session_key = "lin-d";
            req.max_new_tokens = 4;
            req.sampling.temperature = 0.0f;
            return be.Generate(req, sync_tok0);
        });
        const auto rc = fc.get();
        const auto rd = fd.get();
        REQUIRE(rc.status.ok());
        REQUIRE(rd.status.ok());
        CHECK(rc.cached_tokens >= 12);
        CHECK(rd.cached_tokens >= 12);
    }
    CHECK(be.GetPrefixCoalescerStats().coalesced_followers == followers_before);
    CHECK(be.GetSharedPrefixDecodeStats().fused_decode_steps == fused_before);

    be.Unload();
}

TEST_CASE("S3: spilled execution state is preserved on first-token and partial-prefill resume") {
    const std::string path = WriteTinyVariedLlamaGguf("s3_resume.gguf");
    struct FileCleanup {
        std::string p;
        ~FileCleanup() {
            std::error_code ec;
            std::filesystem::remove(p, ec);
        }
    } cleanup{path};

    LoadOptions opts;
    opts.model_path = path;
    opts.n_ctx = 64;
    opts.n_batch = 4;
    opts.n_ubatch = 4;
    opts.n_gpu_layers = 0;
    opts.n_slots = 1;
    opts.prefix_cache = false;

    LlamaCppBackend be;
    REQUIRE_MESSAGE(be.Load(opts).ok(), "S3 fixture load failed");

    const std::vector<Token> prompt = {1, 2, 3, 4, 5, 6, 1, 2, 3, 4};

    // Un-suspended reference continuation (4 generated tokens).
    std::vector<Token> ref_toks;
    {
        GenerateRequest req;
        req.prompt = prompt;
        req.max_new_tokens = 4;
        req.sampling.temperature = 0.0F;
        const GenerateResult r = be.Generate(req, [&](const TokenEvent& ev) {
            ref_toks.push_back(ev.token);
            return true;
        });
        REQUIRE_MESSAGE(r.status.ok(), r.status.message);
        REQUIRE(ref_toks.size() == 4u);
    }

    // Case A: suspend immediately after the first sampled token (pending_tok not yet in KV).
    {
        std::vector<Token> out_toks;
        GenerateRequest req1;
        req1.prompt = prompt;
        req1.max_new_tokens = 4;
        req1.sampling.temperature = 0.0F;
        bool did_suspend = false;
        req1.on_safe_point = [&](const SafePointInfo& info) -> SafePointDecision {
            if (!did_suspend && !info.in_prefill && info.generated_tokens == 1) {
                did_suspend = true;
                return SafePointDecision{SuspendAction::kYieldSpill, 16u << 20};
            }
            return SafePointDecision{SuspendAction::kContinue, 0u};
        };
        const GenerateResult r1 = be.Generate(req1, [&](const TokenEvent& ev) {
            out_toks.push_back(ev.token);
            return true;
        });
        REQUIRE(r1.status.ok());
        REQUIRE(r1.stop_reason == StopReason::kSuspended);
        REQUIRE(!r1.suspended_state_blob.empty());
        // S3 invariant: suspended_tokens includes pending tok (P+1), while suspended_token_position is KV rows (P).
        CHECK(r1.suspended_tokens.size() == prompt.size() + 1u);
        CHECK(r1.suspended_token_position == prompt.size());
        CHECK(r1.suspended_token_position < r1.suspended_tokens.size());

        GenerateRequest req2;
        req2.prompt = r1.suspended_tokens;
        req2.restore_state = r1.suspended_state_blob;
        req2.restore_tokens = r1.suspended_token_position;
        req2.max_new_tokens = 3;
        req2.sampling.temperature = 0.0F;
        const GenerateResult r2 = be.Generate(req2, [&](const TokenEvent& ev) {
            out_toks.push_back(ev.token);
            return true;
        });
        REQUIRE_MESSAGE(r2.status.ok(), r2.status.message);
        CHECK(r2.state_restored);
        CHECK(out_toks == ref_toks);
    }

    // Case B: suspend mid-prefill (`in_prefill == true`) and resume with no generated tokens yet.
    {
        std::vector<Token> out_toks;
        GenerateRequest req1;
        req1.prompt = prompt;
        req1.max_new_tokens = 4;
        req1.sampling.temperature = 0.0F;
        bool did_suspend = false;
        req1.on_safe_point = [&](const SafePointInfo& info) -> SafePointDecision {
            if (!did_suspend && info.in_prefill && info.prefill_completed_tokens >= 4u) {
                did_suspend = true;
                return SafePointDecision{SuspendAction::kYieldSpill, 16u << 20};
            }
            return SafePointDecision{SuspendAction::kContinue, 0u};
        };
        const GenerateResult r1 = be.Generate(req1, [&](const TokenEvent& ev) {
            out_toks.push_back(ev.token);
            return true;
        });
        REQUIRE(r1.status.ok());
        REQUIRE(r1.stop_reason == StopReason::kSuspended);
        REQUIRE(!r1.suspended_state_blob.empty());
        CHECK(out_toks.empty());
        CHECK(r1.suspended_token_position == 4u);
        CHECK(r1.suspended_token_position < prompt.size());

        GenerateRequest req2;
        req2.prompt = prompt;
        req2.restore_state = r1.suspended_state_blob;
        req2.restore_tokens = r1.suspended_token_position;
        req2.max_new_tokens = 4;
        req2.sampling.temperature = 0.0F;
        const GenerateResult r2 = be.Generate(req2, [&](const TokenEvent& ev) {
            out_toks.push_back(ev.token);
            return true;
        });
        REQUIRE_MESSAGE(r2.status.ok(), r2.status.message);
        CHECK(r2.state_restored);
        CHECK(out_toks == ref_toks);
    }

    be.Unload();
}

namespace {

std::string WriteTinyGqaLlamaGguf(const std::string& suffix,
                                  std::int64_t n_layers,
                                  std::int64_t n_head,
                                  std::int64_t n_head_kv,
                                  std::int64_t head_dim,
                                  std::uint32_t n_ctx) {
    struct GgufDeleter {
        void operator()(gguf_context* p) const noexcept {
            if (p != nullptr) gguf_free(p);
        }
    };
    struct GgmlDeleter {
        void operator()(ggml_context* p) const noexcept {
            if (p != nullptr) ggml_free(p);
        }
    };

    const std::int64_t n_embd = n_head * head_dim;
    const std::int64_t n_embd_kv = n_head_kv * head_dim;
    const std::int64_t n_ff = n_embd;
    constexpr std::int64_t kVocab = 32;

    std::unique_ptr<gguf_context, GgufDeleter> ctx(gguf_init_empty());
    REQUIRE(ctx != nullptr);
    gguf_set_val_str(ctx.get(), "general.architecture", "llama");
    gguf_set_val_str(ctx.get(), "general.name", "live-gqa-bf16-bench");
    gguf_set_val_u32(ctx.get(), "llama.context_length", n_ctx);
    gguf_set_val_u32(ctx.get(), "llama.embedding_length", static_cast<std::uint32_t>(n_embd));
    gguf_set_val_u32(ctx.get(), "llama.block_count", static_cast<std::uint32_t>(n_layers));
    gguf_set_val_u32(ctx.get(), "llama.feed_forward_length", static_cast<std::uint32_t>(n_ff));
    gguf_set_val_u32(ctx.get(), "llama.attention.head_count", static_cast<std::uint32_t>(n_head));
    gguf_set_val_u32(ctx.get(), "llama.attention.head_count_kv", static_cast<std::uint32_t>(n_head_kv));
    gguf_set_val_f32(ctx.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5f);

    gguf_set_val_str(ctx.get(), "tokenizer.ggml.model", "gpt2");
    std::vector<const char*> tokens = {
        "<|endoftext|>", "a", "b", "c", "d", "e", "f", "g",
        "h", "i", "j", "k", "l", "m", "n", "o",
        "p", "q", "r", "s", "t", "u", "v", "w",
        "x", "y", "z", "0", "1", "2", "3", "4",
    };
    gguf_set_arr_str(ctx.get(), "tokenizer.ggml.tokens", tokens.data(), static_cast<std::size_t>(kVocab));
    std::int32_t token_types[kVocab];
    token_types[0] = 3;
    for (std::int64_t i = 1; i < kVocab; ++i) token_types[i] = 1;
    gguf_set_arr_data(ctx.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, token_types, kVocab);
    const char* merges[1] = {"a b"};
    gguf_set_arr_str(ctx.get(), "tokenizer.ggml.merges", merges, 1);
    gguf_set_val_u32(ctx.get(), "tokenizer.ggml.eos_token_id", 0u);

    const std::size_t w_elems =
        static_cast<std::size_t>(n_embd) * static_cast<std::size_t>(kVocab) * 2u +
        static_cast<std::size_t>(n_embd) +
        static_cast<std::size_t>(n_layers) *
            (static_cast<std::size_t>(n_embd) * 2u +
             static_cast<std::size_t>(n_embd) * static_cast<std::size_t>(n_embd) * 2u +
             static_cast<std::size_t>(n_embd) * static_cast<std::size_t>(n_embd_kv) * 2u +
             static_cast<std::size_t>(n_embd) * static_cast<std::size_t>(n_ff) * 3u);
    const std::size_t arena_bytes = std::max<std::size_t>(static_cast<std::size_t>(64) << 20,
                                                          w_elems * sizeof(float) + (static_cast<std::size_t>(8) << 20));
    ggml_init_params gparams{arena_bytes, nullptr, /*no_alloc=*/false};
    std::unique_ptr<ggml_context, GgmlDeleter> gctx(ggml_init(gparams));
    REQUIRE(gctx != nullptr);

    std::uint32_t rng_state = 20261226u;
    auto next_f = [&](float scale) -> float {
        rng_state = rng_state * 1664525u + 1013904223u;
        const float u = static_cast<float>(rng_state & 0x00FFFFFFu) / static_cast<float>(0x00800000u) - 1.0F;
        return u * scale;
    };
    auto fill_rand = [&](ggml_tensor* t, float scale) {
        auto* p = static_cast<float*>(t->data);
        const std::int64_t n = ggml_nelements(t);
        for (std::int64_t i = 0; i < n; ++i) p[i] = next_f(scale);
    };
    auto add_1d = [&](const char* tname, std::int64_t n0, float val) -> ggml_tensor* {
        ggml_tensor* t = ggml_new_tensor_1d(gctx.get(), GGML_TYPE_F32, n0);
        REQUIRE(t != nullptr);
        ggml_set_name(t, tname);
        auto* p = static_cast<float*>(t->data);
        for (std::int64_t i = 0; i < n0; ++i) p[i] = val;
        gguf_add_tensor(ctx.get(), t);
        return t;
    };
    auto add_2d = [&](const char* tname, std::int64_t n0, std::int64_t n1, float scale) -> ggml_tensor* {
        ggml_tensor* t = ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, n0, n1);
        REQUIRE(t != nullptr);
        ggml_set_name(t, tname);
        fill_rand(t, scale);
        gguf_add_tensor(ctx.get(), t);
        return t;
    };

    const float wscale = 0.08F;
    add_2d("token_embd.weight", n_embd, kVocab, 0.25F);
    add_1d("output_norm.weight", n_embd, 1.0F);
    add_2d("output.weight", n_embd, kVocab, 0.25F);

    std::vector<std::string> names;
    names.reserve(static_cast<std::size_t>(n_layers) * 9u);
    auto keep_name = [&](const std::string& s) -> const char* {
        names.push_back(s);
        return names.back().c_str();
    };
    for (std::int64_t il = 0; il < n_layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        add_1d(keep_name(p + "attn_norm.weight"), n_embd, 1.0F);
        add_2d(keep_name(p + "attn_q.weight"), n_embd, n_embd, wscale);
        add_2d(keep_name(p + "attn_k.weight"), n_embd, n_embd_kv, wscale);
        add_2d(keep_name(p + "attn_v.weight"), n_embd, n_embd_kv, wscale);
        add_2d(keep_name(p + "attn_output.weight"), n_embd, n_embd, wscale);
        add_1d(keep_name(p + "ffn_norm.weight"), n_embd, 1.0F);
        add_2d(keep_name(p + "ffn_gate.weight"), n_embd, n_ff, wscale);
        add_2d(keep_name(p + "ffn_down.weight"), n_ff, n_embd, wscale);
        add_2d(keep_name(p + "ffn_up.weight"), n_embd, n_ff, wscale);
    }

    const std::string path = MakeTempTinyGgufPath(suffix);
    REQUIRE(gguf_write_to_file(ctx.get(), path.c_str(), /*only_meta=*/false));
    return path;
}

double LogprobCosineSimilarity(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) return 0.0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

}  // namespace

TEST_CASE("llamacpp patch 0009: live llama_decode BF16 shared-prefix GQA hook executed_saved_kv_bytes parity and fallback") {
    constexpr std::int64_t kLayers = 2;
    constexpr std::int64_t kHead = 8;
    constexpr std::int64_t kHeadKv = 2;
    constexpr std::int64_t kHeadDim = 64;
    constexpr std::size_t kAgents = 4;
    constexpr std::size_t kSharedPrefix = 192;
    constexpr std::int32_t kGenTokens = 8;

    const std::string gguf_path = WriteTinyGqaLlamaGguf("live_gqa_bf16_hook.gguf", kLayers, kHead, kHeadKv, kHeadDim, 1024u);
    const ScopedFileRemove cleanup{gguf_path};

    std::vector<Token> shared_p(kSharedPrefix);
    for (std::size_t i = 0; i < kSharedPrefix; ++i) {
        shared_p[i] = static_cast<Token>((i % 30u) + 1u);
    }
    std::vector<std::vector<Token>> prompts(kAgents);
    for (std::size_t a = 0; a < kAgents; ++a) {
        prompts[a] = shared_p;
        for (std::size_t j = 0; j < 4u; ++j) {
            prompts[a].push_back(static_cast<Token>(((a * 7u + j * 3u) % 30u) + 1u));
        }
    }

    struct RunResult {
        std::vector<std::vector<Token>> tokens;
        std::vector<std::vector<float>> step0_lps;
        std::vector<std::vector<std::vector<float>>> all_lps;
        SharedPrefixDecodeStats stats{};
        PrefixCoalescerStats coal_stats{};
        double decode_ms = 0.0;
    };

    auto run_config = [&](KvCacheType kv_type, bool coalesce, bool enable_cpu_hook,
                          std::int32_t n_threads = 1) -> RunResult {
        LoadOptions opts;
        opts.model_path = gguf_path;
        opts.n_gpu_layers = 0;
        opts.n_ctx = 1024;
        opts.n_batch = 512;
        opts.n_ubatch = 512;
        opts.n_threads = n_threads;
        opts.n_slots = static_cast<std::int32_t>(kAgents);
        opts.kv_unified = true;
        opts.type_k = kv_type;
        opts.type_v = kv_type;
        opts.flash_attn = FlashAttention::kEnabled;
        opts.prefix_cache = true;
        opts.prefix_coalesce = coalesce;
        opts.enable_shared_prefix_gqa_cpu_hook = enable_cpu_hook;
        opts.min_coalesce_prefix_tokens = 32;
        opts.max_coalesce_wait_ms = 1000;

        LlamaCppBackend be;
        const Status ls = be.Load(opts);
        REQUIRE_MESSAGE(ls.ok(), ls.message);

        RunResult out;
        out.tokens.resize(kAgents);
        out.step0_lps.resize(kAgents);
        out.all_lps.resize(kAgents, std::vector<std::vector<float>>(kGenTokens));

        detail::ScopedWaitForPendingBeforeFirstAdmitForTest admit_barrier(kAgents, 5000u);

        const auto t0 = std::chrono::steady_clock::now();
        std::vector<std::future<GenerateResult>> futs;
        futs.reserve(kAgents);
        for (std::size_t a = 0; a < kAgents; ++a) {
            futs.push_back(std::async(std::launch::async, [&, a] {
                GenerateRequest req;
                req.prompt = prompts[a];
                req.session_key = "gqa-agent-" + std::to_string(a);
                req.max_new_tokens = kGenTokens;
                req.sampling.temperature = 0.0F;
                req.sampling.compute_logprobs = true;
                req.sampling.top_logprobs = 20;
                return be.Generate(req, [&, a](const TokenEvent& ev) {
                    out.tokens[a].push_back(ev.token);
                    if (!ev.top_logprobs.empty()) {
                        std::vector<float> lp(32, -30.0F);
                        for (const auto& c : ev.top_logprobs) {
                            if (c.first >= 0 && c.first < 32) {
                                lp[static_cast<std::size_t>(c.first)] = c.second;
                            }
                        }
                        if (ev.index == 0) {
                            out.step0_lps[a] = lp;
                        }
                        if (ev.index >= 0 && static_cast<std::size_t>(ev.index) < static_cast<std::size_t>(kGenTokens)) {
                            out.all_lps[a][static_cast<std::size_t>(ev.index)] = std::move(lp);
                        }
                    }
                    return true;
                });
            }));
        }
        for (std::size_t a = 0; a < kAgents; ++a) {
            const auto gr = futs[a].get();
            REQUIRE_MESSAGE(gr.status.ok(), gr.status.message);
        }
        const auto t1 = std::chrono::steady_clock::now();
        out.decode_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        out.stats = be.GetSharedPrefixDecodeStats();
        out.coal_stats = be.GetPrefixCoalescerStats();
        be.Unload();
        return out;
    };

    const RunResult upstream_bf16 = run_config(KvCacheType::kBF16, /*coalesce=*/false, /*enable_cpu_hook=*/false);
    const RunResult optout_bf16 = run_config(KvCacheType::kBF16, /*coalesce=*/true, /*enable_cpu_hook=*/false);
    const RunResult hooked_bf16 = run_config(KvCacheType::kBF16, /*coalesce=*/true, /*enable_cpu_hook=*/true);
    const RunResult hooked_bf16_t2 = run_config(KvCacheType::kBF16, /*coalesce=*/true, /*enable_cpu_hook=*/true, 2);
    const RunResult fallback_f16 = run_config(KvCacheType::kF16, /*coalesce=*/true, /*enable_cpu_hook=*/true);

    // 1. Default opt-out (`enable_shared_prefix_gqa_cpu_hook=false`) MUST NOT install Patch 0009 hook.
    CHECK(optout_bf16.coal_stats.coalesced_followers >= kAgents - 1u);
    CHECK(optout_bf16.stats.planned_saved_kv_bytes > 0u);
    CHECK(optout_bf16.stats.executed_saved_kv_bytes == 0u);
    CHECK(optout_bf16.stats.executed_kv_token_reads_saved == 0u);

    // 2. Opt-in live `llama_decode` hook MUST actually execute and match planned unit on reads!
    CHECK(hooked_bf16.coal_stats.coalesced_followers >= kAgents - 1u);
    CHECK(hooked_bf16.stats.fused_decode_steps >= 1u);
    CHECK(hooked_bf16.stats.executed_kv_token_reads_saved > 0u);
    CHECK(hooked_bf16.stats.executed_kv_token_reads_saved <= hooked_bf16.stats.kv_token_reads_saved);
    CHECK(hooked_bf16.stats.executed_saved_kv_bytes > 0u);
    CHECK(hooked_bf16.stats.executed_saved_kv_bytes <= hooked_bf16.stats.planned_saved_kv_bytes);

    // 2b. Persistent `GqaDecodeThreadPool` (`n_threads=2`) executes cleanly with identical tokens.
    CHECK(hooked_bf16_t2.stats.executed_saved_kv_bytes > 0u);
    CHECK(hooked_bf16_t2.stats.executed_kv_token_reads_saved <= hooked_bf16_t2.stats.kv_token_reads_saved);
    CHECK(hooked_bf16_t2.tokens == hooked_bf16.tokens);

    // 3. Unhooked upstream BF16 MUST report zero executed savings.
    CHECK(upstream_bf16.stats.executed_saved_kv_bytes == 0u);
    CHECK(upstream_bf16.stats.executed_kv_token_reads_saved == 0u);

    // 4. Non-BF16 (F16) MUST fall back cleanly to upstream `ggml_flash_attn_ext` (`executed == 0`).
    CHECK(fallback_f16.coal_stats.coalesced_followers >= kAgents - 1u);
    CHECK(fallback_f16.stats.planned_saved_kv_bytes > 0u);
    CHECK(fallback_f16.stats.executed_saved_kv_bytes == 0u);
    CHECK(fallback_f16.stats.executed_kv_token_reads_saved == 0u);

    // 4. Numerical parity: exact greedy tokens and `cos_sim >= 0.99999` vs upstream `ggml_flash_attn_ext`.
    double min_cos = 1.0;
    for (std::size_t a = 0; a < kAgents; ++a) {
        CHECK(hooked_bf16.tokens[a] == upstream_bf16.tokens[a]);
        if (!hooked_bf16.step0_lps[a].empty() && !upstream_bf16.step0_lps[a].empty()) {
            const double cos = LogprobCosineSimilarity(hooked_bf16.step0_lps[a], upstream_bf16.step0_lps[a]);
            min_cos = std::min(min_cos, cos);
            CHECK(cos >= 0.99999);
        }
    }

    const double total_gen = static_cast<double>(kAgents) * static_cast<double>(kGenTokens);
    const double up_ms_tok = upstream_bf16.decode_ms / total_gen;
    const double hk_ms_tok = hooked_bf16.decode_ms / total_gen;
    const double speedup = (hk_ms_tok > 0.0) ? (up_ms_tok / hk_ms_tok) : 0.0;
    std::printf(
        "[LIVE-LLAMA-DECODE-BENCH] layers=%lld Hq=%lld Hkv=%lld D=%lld N=%zu S=%zu gen=%d | "
        "executed_saved_kv_bytes=%llu executed_saved_reads=%llu | "
        "upstream_ms=%.2f (%.3f ms/tok) hooked_ms=%.2f (%.3f ms/tok) speedup=%.2fx min_cos=%.7f\n",
        static_cast<long long>(kLayers), static_cast<long long>(kHead), static_cast<long long>(kHeadKv),
        static_cast<long long>(kHeadDim), kAgents, kSharedPrefix, kGenTokens,
        static_cast<unsigned long long>(hooked_bf16.stats.executed_saved_kv_bytes),
        static_cast<unsigned long long>(hooked_bf16.stats.executed_kv_token_reads_saved),
        upstream_bf16.decode_ms, up_ms_tok, hooked_bf16.decode_ms, hk_ms_tok, speedup, min_cos);
}

TEST_CASE("llamacpp patch 0009: live llama_decode Q8_0 shared-prefix GQA hook executed_saved_kv_bytes parity and fallback") {
    constexpr std::int64_t kLayers = 2;
    constexpr std::int64_t kHead = 16;
    constexpr std::int64_t kHeadKv = 4;
    constexpr std::int64_t kHeadDim = 128;
    constexpr std::size_t kAgents = 4;
    constexpr std::size_t kSharedPrefix = 192;
    constexpr std::int32_t kGenTokens = 8;

    const std::string gguf_path = WriteTinyGqaLlamaGguf("live_gqa_q8_hook.gguf", kLayers, kHead, kHeadKv, kHeadDim, 1024u);
    const ScopedFileRemove cleanup{gguf_path};

    std::vector<Token> shared_p(kSharedPrefix);
    for (std::size_t i = 0; i < kSharedPrefix; ++i) {
        shared_p[i] = static_cast<Token>((i % 30u) + 1u);
    }
    std::vector<std::vector<Token>> prompts(kAgents);
    for (std::size_t a = 0; a < kAgents; ++a) {
        prompts[a] = shared_p;
        for (std::size_t j = 0; j < 4u; ++j) {
            prompts[a].push_back(static_cast<Token>(((a * 7u + j * 3u) % 30u) + 1u));
        }
    }

    struct RunResult {
        std::vector<std::vector<Token>> tokens;
        std::vector<std::vector<float>> step0_lps;
        std::vector<std::vector<std::vector<float>>> all_lps;
        SharedPrefixDecodeStats stats{};
        PrefixCoalescerStats coal_stats{};
        double decode_ms = 0.0;
    };

    auto run_config = [&](KvCacheType type_k, KvCacheType type_v, bool coalesce, bool enable_cpu_hook,
                          std::int32_t n_threads = 1) -> RunResult {
        LoadOptions opts;
        opts.model_path = gguf_path;
        opts.n_gpu_layers = 0;
        opts.n_ctx = 1024;
        opts.n_batch = 512;
        opts.n_ubatch = 512;
        opts.n_threads = n_threads;
        opts.n_slots = static_cast<std::int32_t>(kAgents);
        opts.kv_unified = true;
        opts.type_k = type_k;
        opts.type_v = type_v;
        opts.flash_attn = FlashAttention::kEnabled;
        opts.prefix_cache = true;
        opts.prefix_coalesce = coalesce;
        opts.enable_shared_prefix_gqa_cpu_hook = enable_cpu_hook;
        opts.min_coalesce_prefix_tokens = 32;
        opts.max_coalesce_wait_ms = 1000;

        LlamaCppBackend be;
        const Status ls = be.Load(opts);
        REQUIRE_MESSAGE(ls.ok(), ls.message);

        RunResult out;
        out.tokens.resize(kAgents);
        out.step0_lps.resize(kAgents);
        out.all_lps.resize(kAgents, std::vector<std::vector<float>>(kGenTokens));

        detail::ScopedWaitForPendingBeforeFirstAdmitForTest admit_barrier(kAgents, 5000u);

        const auto t0 = std::chrono::steady_clock::now();
        std::vector<std::future<GenerateResult>> futs;
        futs.reserve(kAgents);
        for (std::size_t a = 0; a < kAgents; ++a) {
            futs.push_back(std::async(std::launch::async, [&, a] {
                GenerateRequest req;
                req.prompt = prompts[a];
                req.session_key = "gqa-q8-agent-" + std::to_string(a);
                req.max_new_tokens = kGenTokens;
                req.sampling.temperature = 0.0F;
                req.sampling.compute_logprobs = true;
                req.sampling.top_logprobs = 20;
                return be.Generate(req, [&, a](const TokenEvent& ev) {
                    out.tokens[a].push_back(ev.token);
                    if (!ev.top_logprobs.empty()) {
                        std::vector<float> lp(32, -30.0F);
                        for (const auto& c : ev.top_logprobs) {
                            if (c.first >= 0 && c.first < 32) {
                                lp[static_cast<std::size_t>(c.first)] = c.second;
                            }
                        }
                        if (ev.index == 0) {
                            out.step0_lps[a] = lp;
                        }
                        if (ev.index >= 0 && static_cast<std::size_t>(ev.index) < static_cast<std::size_t>(kGenTokens)) {
                            out.all_lps[a][static_cast<std::size_t>(ev.index)] = std::move(lp);
                        }
                    }
                    return true;
                });
            }));
        }
        for (std::size_t a = 0; a < kAgents; ++a) {
            const auto gr = futs[a].get();
            REQUIRE_MESSAGE(gr.status.ok(), gr.status.message);
        }
        const auto t1 = std::chrono::steady_clock::now();
        out.decode_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        out.stats = be.GetSharedPrefixDecodeStats();
        out.coal_stats = be.GetPrefixCoalescerStats();
        be.Unload();
        return out;
    };

    const RunResult upstream_q8 = run_config(KvCacheType::kQ8_0, KvCacheType::kQ8_0, false, false);
    const RunResult optout_q8 = run_config(KvCacheType::kQ8_0, KvCacheType::kQ8_0, true, false);
    const RunResult hooked_q8 = run_config(KvCacheType::kQ8_0, KvCacheType::kQ8_0, true, true);
    const RunResult hooked_q8_t2 = run_config(KvCacheType::kQ8_0, KvCacheType::kQ8_0, true, true, 2);
    const RunResult fallback_mixed = run_config(KvCacheType::kQ8_0, KvCacheType::kF16, true, true);
    const RunResult fallback_q8_bf16 = run_config(KvCacheType::kQ8_0, KvCacheType::kBF16, true, true);

    CHECK(optout_q8.coal_stats.coalesced_followers >= kAgents - 1u);
    CHECK(optout_q8.stats.executed_saved_kv_bytes == 0u);
    CHECK(optout_q8.stats.executed_kv_token_reads_saved == 0u);

    CHECK(hooked_q8.coal_stats.coalesced_followers >= kAgents - 1u);
    CHECK(hooked_q8.stats.fused_decode_steps >= 1u);
    CHECK(hooked_q8.stats.executed_kv_token_reads_saved > 0u);
    CHECK(hooked_q8.stats.executed_kv_token_reads_saved <= hooked_q8.stats.kv_token_reads_saved);
    CHECK(hooked_q8.stats.executed_saved_kv_bytes > 0u);
    CHECK(hooked_q8.stats.executed_saved_kv_bytes <= hooked_q8.stats.planned_saved_kv_bytes);

    CHECK(hooked_q8_t2.stats.executed_saved_kv_bytes > 0u);
    CHECK(hooked_q8_t2.tokens == hooked_q8.tokens);

    CHECK(upstream_q8.stats.executed_saved_kv_bytes == 0u);
    CHECK(fallback_mixed.coal_stats.coalesced_followers >= kAgents - 1u);
    CHECK(fallback_mixed.stats.executed_saved_kv_bytes == 0u);
    CHECK(fallback_mixed.stats.executed_kv_token_reads_saved == 0u);
    CHECK(fallback_q8_bf16.coal_stats.coalesced_followers >= kAgents - 1u);
    CHECK(fallback_q8_bf16.stats.executed_saved_kv_bytes == 0u);
    CHECK(fallback_q8_bf16.stats.executed_kv_token_reads_saved == 0u);

    double min_cos = 1.0;
    for (std::size_t a = 0; a < kAgents; ++a) {
        REQUIRE_FALSE(hooked_q8.step0_lps[a].empty());
        REQUIRE_FALSE(upstream_q8.step0_lps[a].empty());
        const double cos = LogprobCosineSimilarity(hooked_q8.step0_lps[a], upstream_q8.step0_lps[a]);
        min_cos = std::min(min_cos, cos);
        CHECK(cos >= 0.99998);
        const std::size_t n_tok = std::min(hooked_q8.tokens[a].size(), upstream_q8.tokens[a].size());
        CHECK(hooked_q8.tokens[a].size() == upstream_q8.tokens[a].size());
        for (std::size_t t = 0; t < n_tok; ++t) {
            if (hooked_q8.tokens[a][t] != upstream_q8.tokens[a][t]) {
                const auto& u_lp = upstream_q8.all_lps[a][t];
                const auto& h_lp = hooked_q8.all_lps[a][t];
                const Token ut = upstream_q8.tokens[a][t];
                const Token ht = hooked_q8.tokens[a][t];
                REQUIRE(u_lp.size() == 32u);
                REQUIRE(h_lp.size() == 32u);
                REQUIRE(ut >= 0);
                REQUIRE(ut < 32);
                REQUIRE(ht >= 0);
                REQUIRE(ht < 32);
                float u_gap = std::numeric_limits<float>::infinity();
                float h_gap = std::numeric_limits<float>::infinity();
                u_gap = u_lp[static_cast<std::size_t>(ut)] - u_lp[static_cast<std::size_t>(ht)];
                h_gap = h_lp[static_cast<std::size_t>(ht)] - h_lp[static_cast<std::size_t>(ut)];
                const double t_cos = LogprobCosineSimilarity(h_lp, u_lp);
                std::printf(
                    "[Q8-DIAG] agent=%zu step=%zu upstream_tok=%d hooked_tok=%d cos=%.7f u_gap=%.6f h_gap=%.6f\n",
                    a, t, ut, ht, t_cos, static_cast<double>(u_gap), static_cast<double>(h_gap));
                CHECK(t_cos >= 0.99998);
                CHECK(u_gap >= 0.0F);
                CHECK(u_gap < 0.02F);
                CHECK(h_gap >= 0.0F);
                CHECK(h_gap < 0.02F);
                break;
            }
        }
    }

    const double total_gen = static_cast<double>(kAgents) * static_cast<double>(kGenTokens);
    const double up_ms_tok = upstream_q8.decode_ms / total_gen;
    const double hk_ms_tok = hooked_q8.decode_ms / total_gen;
    const double speedup = (hk_ms_tok > 0.0) ? (up_ms_tok / hk_ms_tok) : 0.0;
    std::printf(
        "[LIVE-LLAMA-DECODE-Q8-BENCH] layers=%lld Hq=%lld Hkv=%lld D=%lld N=%zu S=%zu gen=%d | "
        "executed_saved_kv_bytes=%llu executed_saved_reads=%llu | "
        "upstream_ms=%.2f (%.3f ms/tok) hooked_ms=%.2f (%.3f ms/tok) speedup=%.2fx min_cos=%.7f\n",
        static_cast<long long>(kLayers), static_cast<long long>(kHead), static_cast<long long>(kHeadKv),
        static_cast<long long>(kHeadDim), kAgents, kSharedPrefix, kGenTokens,
        static_cast<unsigned long long>(hooked_q8.stats.executed_saved_kv_bytes),
        static_cast<unsigned long long>(hooked_q8.stats.executed_kv_token_reads_saved),
        upstream_q8.decode_ms, up_ms_tok, hooked_q8.decode_ms, hk_ms_tok, speedup, min_cos);
}

namespace {

std::string WriteOrrery3x1Q4Gguf(const std::string& suffix,
                                 std::int64_t n_layers,
                                 std::int64_t n_head,
                                 std::int64_t n_head_kv,
                                 std::int64_t head_dim,
                                 std::int64_t n_ff,
                                 std::uint32_t n_ctx) {
    struct GgufDeleter {
        void operator()(gguf_context* p) const noexcept {
            if (p != nullptr) gguf_free(p);
        }
    };
    struct GgmlDeleter {
        void operator()(ggml_context* p) const noexcept {
            if (p != nullptr) ggml_free(p);
        }
    };
    struct Q4_0Block {
        ggml_fp16_t d;
        std::uint8_t qs[16];
    };
    static_assert(sizeof(Q4_0Block) == 18u);
    REQUIRE(ggml_type_size(GGML_TYPE_Q4_0) == 18u);
    REQUIRE(ggml_blck_size(GGML_TYPE_Q4_0) == 32);

    const std::int64_t n_embd = n_head * head_dim;
    const std::int64_t n_embd_kv = n_head_kv * head_dim;
    constexpr std::int64_t kVocab = 32;
    REQUIRE((n_embd % 32) == 0);
    REQUIRE((n_embd_kv % 32) == 0);
    REQUIRE((n_ff % 32) == 0);

    std::unique_ptr<gguf_context, GgufDeleter> ctx(gguf_init_empty());
    REQUIRE(ctx != nullptr);
    gguf_set_val_str(ctx.get(), "general.architecture", "llama");
    gguf_set_val_str(ctx.get(), "general.name", "orrery-3x1-gqa-mt-bench");
    gguf_set_val_u32(ctx.get(), "llama.context_length", n_ctx);
    gguf_set_val_u32(ctx.get(), "llama.embedding_length", static_cast<std::uint32_t>(n_embd));
    gguf_set_val_u32(ctx.get(), "llama.block_count", static_cast<std::uint32_t>(n_layers));
    gguf_set_val_u32(ctx.get(), "llama.feed_forward_length", static_cast<std::uint32_t>(n_ff));
    gguf_set_val_u32(ctx.get(), "llama.attention.head_count", static_cast<std::uint32_t>(n_head));
    gguf_set_val_u32(ctx.get(), "llama.attention.head_count_kv", static_cast<std::uint32_t>(n_head_kv));
    gguf_set_val_f32(ctx.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5f);

    gguf_set_val_str(ctx.get(), "tokenizer.ggml.model", "gpt2");
    std::vector<const char*> tokens = {
        "<|endoftext|>", "a", "b", "c", "d", "e", "f", "g",
        "h", "i", "j", "k", "l", "m", "n", "o",
        "p", "q", "r", "s", "t", "u", "v", "w",
        "x", "y", "z", "0", "1", "2", "3", "4",
    };
    gguf_set_arr_str(ctx.get(), "tokenizer.ggml.tokens", tokens.data(), static_cast<std::size_t>(kVocab));
    std::int32_t token_types[kVocab];
    token_types[0] = 3;
    for (std::int64_t i = 1; i < kVocab; ++i) token_types[i] = 1;
    gguf_set_arr_data(ctx.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, token_types, kVocab);
    const char* merges[1] = {"a b"};
    gguf_set_arr_str(ctx.get(), "tokenizer.ggml.merges", merges, 1);
    gguf_set_val_u32(ctx.get(), "tokenizer.ggml.eos_token_id", 0u);

    const std::size_t arena_bytes = static_cast<std::size_t>(160) << 20;
    ggml_init_params gparams{arena_bytes, nullptr, /*no_alloc=*/false};
    std::unique_ptr<ggml_context, GgmlDeleter> gctx(ggml_init(gparams));
    REQUIRE(gctx != nullptr);

    std::uint32_t rng_state = 20261227u;
    auto next_u32 = [&]() -> std::uint32_t {
        rng_state = rng_state * 1664525u + 1013904223u;
        return rng_state;
    };
    auto add_1d = [&](const char* tname, std::int64_t n0, float val) {
        ggml_tensor* t = ggml_new_tensor_1d(gctx.get(), GGML_TYPE_F32, n0);
        REQUIRE(t != nullptr);
        ggml_set_name(t, tname);
        auto* p = static_cast<float*>(t->data);
        for (std::int64_t i = 0; i < n0; ++i) p[i] = val;
        gguf_add_tensor(ctx.get(), t);
    };
    auto add_2d_q4 = [&](const char* tname, std::int64_t n0, std::int64_t n1, float scale) {
        ggml_tensor* t = ggml_new_tensor_2d(gctx.get(), GGML_TYPE_Q4_0, n0, n1);
        REQUIRE(t != nullptr);
        ggml_set_name(t, tname);
        const std::size_t n_blocks = static_cast<std::size_t>((n0 * n1) / 32);
        const ggml_fp16_t d_val = ggml_fp32_to_fp16(scale);
        auto* blk = static_cast<Q4_0Block*>(t->data);
        for (std::size_t b = 0; b < n_blocks; ++b) {
            blk[b].d = d_val;
            for (int k = 0; k < 16; k += 4) {
                const std::uint32_t r = next_u32();
                std::memcpy(&blk[b].qs[k], &r, 4u);
            }
        }
        gguf_add_tensor(ctx.get(), t);
    };

    add_2d_q4("token_embd.weight", n_embd, kVocab, 0.03F);
    add_1d("output_norm.weight", n_embd, 1.0F);
    add_2d_q4("output.weight", n_embd, kVocab, 0.03F);

    std::vector<std::string> names;
    names.reserve(static_cast<std::size_t>(n_layers) * 9u);
    auto keep_name = [&](const std::string& s) -> const char* {
        names.push_back(s);
        return names.back().c_str();
    };
    constexpr float kWScale = 0.004F;
    for (std::int64_t il = 0; il < n_layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        add_1d(keep_name(p + "attn_norm.weight"), n_embd, 1.0F);
        add_2d_q4(keep_name(p + "attn_q.weight"), n_embd, n_embd, kWScale);
        add_2d_q4(keep_name(p + "attn_k.weight"), n_embd, n_embd_kv, kWScale);
        add_2d_q4(keep_name(p + "attn_v.weight"), n_embd, n_embd_kv, kWScale);
        add_2d_q4(keep_name(p + "attn_output.weight"), n_embd, n_embd, kWScale);
        add_1d(keep_name(p + "ffn_norm.weight"), n_embd, 1.0F);
        add_2d_q4(keep_name(p + "ffn_gate.weight"), n_embd, n_ff, kWScale);
        add_2d_q4(keep_name(p + "ffn_down.weight"), n_ff, n_embd, kWScale);
        add_2d_q4(keep_name(p + "ffn_up.weight"), n_embd, n_ff, kWScale);
    }

    const std::string path = MakeTempTinyGgufPath(suffix);
    REQUIRE(gguf_write_to_file(ctx.get(), path.c_str(), /*only_meta=*/false));
    return path;
}

double MedianOf(std::vector<double> vals) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    const std::size_t n = vals.size();
    if ((n & 1u) == 1u) return vals[n / 2u];
    return 0.5 * (vals[n / 2u - 1u] + vals[n / 2u]);
}

}  // namespace

TEST_CASE("llamacpp patch 0009: 20-layer Orrery 3x1 multi-thread scaling benchmark") {
    const char* out_path_env = std::getenv("SONDER_PATCH0009_MT_BENCH_OUT");
    if (out_path_env == nullptr || out_path_env[0] == '\0') {
        return;
    }

    constexpr std::int64_t kLayers = 20;
    constexpr std::int64_t kHead = 16;
    constexpr std::int64_t kHeadKv = 4;
    constexpr std::int64_t kHeadDim = 128;
    constexpr std::int64_t kFf = 64;
    constexpr std::uint32_t kNCtx = 2560;
    constexpr std::size_t kSharedPrefix = 2048;
    constexpr std::size_t kSuffixTokens = 4;
    constexpr std::int32_t kGenTokens = 9;  // 8 pure concurrent decode steps after step 0
    constexpr std::size_t kWarmupIters = 1;
    constexpr std::size_t kMeasureIters = 7;

    const std::string gguf_path =
        WriteOrrery3x1Q4Gguf("orrery_3x1_20l_mt.gguf", kLayers, kHead, kHeadKv, kHeadDim, kFf, kNCtx);
    const ScopedFileRemove cleanup{gguf_path};
    const std::uint64_t model_file_bytes = static_cast<std::uint64_t>(std::filesystem::file_size(gguf_path));

    std::vector<Token> shared_p(kSharedPrefix);
    for (std::size_t i = 0; i < kSharedPrefix; ++i) {
        shared_p[i] = static_cast<Token>((i % 30u) + 1u);
    }

    struct ModeStats {
        double median_decode_ms = 0.0;
        double median_e2e_ms = 0.0;
        std::vector<double> decode_ms_samples;
        std::vector<double> e2e_ms_samples;
        std::uint64_t saved_kv_bytes_per_iter = 0;
        std::uint64_t saved_kv_reads_per_iter = 0;
        std::uint64_t fused_steps_per_iter = 0;
        std::vector<std::vector<Token>> tokens;
        std::vector<std::vector<float>> step0_lps;
    };

    auto run_mode = [&](std::size_t n_agents, std::int32_t n_threads, bool coalesce, bool hook_on) -> ModeStats {
        std::vector<std::vector<Token>> prompts(n_agents);
        for (std::size_t a = 0; a < n_agents; ++a) {
            prompts[a] = shared_p;
            for (std::size_t j = 0; j < kSuffixTokens; ++j) {
                prompts[a].push_back(static_cast<Token>(((a * 7u + j * 3u) % 30u) + 1u));
            }
        }

        LoadOptions opts;
        opts.model_path = gguf_path;
        opts.n_gpu_layers = 0;
        opts.n_ctx = static_cast<std::int32_t>(kNCtx);
        opts.n_batch = 512;
        opts.n_ubatch = 512;
        opts.n_threads = n_threads;
        opts.n_slots = static_cast<std::int32_t>(n_agents);
        opts.kv_unified = true;
        opts.type_k = KvCacheType::kBF16;
        opts.type_v = KvCacheType::kBF16;
        opts.flash_attn = FlashAttention::kEnabled;
        opts.prefix_cache = true;
        opts.prefix_coalesce = coalesce;
        opts.enable_shared_prefix_gqa_cpu_hook = hook_on;
        opts.min_coalesce_prefix_tokens = 32;
        opts.max_coalesce_wait_ms = 60000;

        LlamaCppBackend be;
        const Status ls = be.Load(opts);
        REQUIRE_MESSAGE(ls.ok(), ls.message);

        ModeStats out;
        for (std::size_t iter = 0; iter < kWarmupIters + kMeasureIters; ++iter) {
            const auto stats_before = be.GetSharedPrefixDecodeStats();
            std::vector<std::vector<Token>> iter_tokens(n_agents);
            std::vector<std::vector<float>> iter_lps(n_agents);
            std::vector<std::chrono::steady_clock::time_point> t_first(n_agents);
            std::vector<std::chrono::steady_clock::time_point> t_last(n_agents);

            detail::ScopedWaitForPendingBeforeFirstAdmitForTest admit_barrier(n_agents, 60000u);
            const auto t0 = std::chrono::steady_clock::now();
            std::vector<std::future<GenerateResult>> futs;
            futs.reserve(n_agents);
            for (std::size_t a = 0; a < n_agents; ++a) {
                futs.push_back(std::async(std::launch::async, [&, a, iter] {
                    GenerateRequest req;
                    req.prompt = prompts[a];
                    req.session_key = "mt-i" + std::to_string(iter) + "-a" + std::to_string(a);
                    req.reset_context = true;
                    req.max_new_tokens = kGenTokens;
                    req.sampling.temperature = 0.0F;
                    req.sampling.compute_logprobs = true;
                    req.sampling.top_logprobs = 20;
                    return be.Generate(req, [&, a](const TokenEvent& ev) {
                        const auto now = std::chrono::steady_clock::now();
                        if (ev.index == 0) {
                            t_first[a] = now;
                            if (!ev.top_logprobs.empty()) {
                                std::vector<float> lp(32, -30.0F);
                                for (const auto& c : ev.top_logprobs) {
                                    if (c.first >= 0 && c.first < 32) {
                                        lp[static_cast<std::size_t>(c.first)] = c.second;
                                    }
                                }
                                iter_lps[a] = std::move(lp);
                            }
                        }
                        if (ev.index == kGenTokens - 1) {
                            t_last[a] = now;
                        }
                        iter_tokens[a].push_back(ev.token);
                        return true;
                    });
                }));
            }
            for (std::size_t a = 0; a < n_agents; ++a) {
                const auto gr = futs[a].get();
                REQUIRE_MESSAGE(gr.status.ok(), gr.status.message);
                REQUIRE_MESSAGE(iter_tokens[a].size() == static_cast<std::size_t>(kGenTokens),
                                "iter=" << iter << " agent=" << a << " stop=" << ToString(gr.stop_reason)
                                        << " got=" << iter_tokens[a].size());
            }
            const auto t1 = std::chrono::steady_clock::now();
            const auto stats_after = be.GetSharedPrefixDecodeStats();
            const std::uint64_t saved_bytes =
                stats_after.executed_saved_kv_bytes - stats_before.executed_saved_kv_bytes;
            const std::uint64_t saved_reads =
                stats_after.executed_kv_token_reads_saved - stats_before.executed_kv_token_reads_saved;
            const std::uint64_t fused_steps =
                stats_after.fused_decode_steps - stats_before.fused_decode_steps;

            if (hook_on) {
                REQUIRE(saved_bytes > 0u);
            } else {
                REQUIRE(saved_bytes == 0u);
            }

            if (iter >= kWarmupIters) {
                auto first_min = t_first[0];
                auto last_max = t_last[0];
                for (std::size_t a = 1; a < n_agents; ++a) {
                    if (t_first[a] < first_min) first_min = t_first[a];
                    if (t_last[a] > last_max) last_max = t_last[a];
                }
                const double decode_total_ms =
                    std::chrono::duration<double, std::milli>(last_max - first_min).count();
                const double ms_per_decode =
                    decode_total_ms / static_cast<double>(kGenTokens - 1);
                const double e2e_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                out.decode_ms_samples.push_back(ms_per_decode);
                out.e2e_ms_samples.push_back(e2e_ms);
                out.saved_kv_bytes_per_iter = saved_bytes;
                out.saved_kv_reads_per_iter = saved_reads;
                out.fused_steps_per_iter = fused_steps;
                if (out.tokens.empty()) {
                    out.tokens = std::move(iter_tokens);
                    out.step0_lps = std::move(iter_lps);
                }
            }
        }
        out.median_decode_ms = MedianOf(out.decode_ms_samples);
        out.median_e2e_ms = MedianOf(out.e2e_ms_samples);
        be.Unload();
        return out;
    };

    const std::vector<std::size_t> agent_counts{4u, 8u};
    const std::vector<std::int32_t> thread_counts{1, 2, 4, 8, 12};

    std::ostringstream js;
    js << "{\n";
    js << "  \"model\": {\n";
    js << "    \"layers\": " << kLayers << ", \"n_head\": " << kHead << ", \"n_head_kv\": " << kHeadKv
       << ", \"head_dim\": " << kHeadDim << ", \"n_ff\": " << kFf << ", \"quant\": \"Q4_0\""
       << ", \"file_bytes\": " << model_file_bytes << ", \"n_ctx\": " << kNCtx
       << ", \"shared_prefix\": " << kSharedPrefix << ", \"suffix_tokens\": " << kSuffixTokens
       << ", \"gen_tokens\": " << kGenTokens << ", \"decode_steps_measured\": " << (kGenTokens - 1)
       << ", \"warmup_iters\": " << kWarmupIters << ", \"measure_iters\": " << kMeasureIters
       << ", \"n_gpu_layers\": 0\n";
    js << "  },\n";
    js << "  \"results\": [\n";

    bool first_row = true;
    for (std::size_t n_agents : agent_counts) {
        double base_off_1t = 0.0;
        double base_on_1t = 0.0;
        for (std::int32_t n_threads : thread_counts) {
            // Both modes use identical shared KV cells (`coalesce=true`) to isolate
            // upstream `ggml_flash_attn_ext` (hook OFF) vs Patch 0009 `shared_prefix_gqa` (hook ON).
            const ModeStats off = run_mode(n_agents, n_threads, /*coalesce=*/true, /*hook_on=*/false);
            const ModeStats on = run_mode(n_agents, n_threads, /*coalesce=*/true, /*hook_on=*/true);
            if (n_threads == 1) {
                base_off_1t = off.median_decode_ms;
                base_on_1t = on.median_decode_ms;
            }
            const double speedup = (on.median_decode_ms > 0.0) ? (off.median_decode_ms / on.median_decode_ms) : 0.0;
            const double off_scale = (off.median_decode_ms > 0.0) ? (base_off_1t / off.median_decode_ms) : 0.0;
            const double on_scale = (on.median_decode_ms > 0.0) ? (base_on_1t / on.median_decode_ms) : 0.0;

            double min_cos = 1.0;
            std::size_t tok_match = 0u;
            std::size_t tok_total = 0u;
            for (std::size_t a = 0; a < n_agents; ++a) {
                for (std::size_t k = 0; k < off.tokens[a].size() && k < on.tokens[a].size(); ++k) {
                    ++tok_total;
                    if (off.tokens[a][k] == on.tokens[a][k]) ++tok_match;
                }
                CHECK(!off.step0_lps[a].empty());
                CHECK(!on.step0_lps[a].empty());
                if (!off.step0_lps[a].empty() && !on.step0_lps[a].empty()) {
                    const double c = LogprobCosineSimilarity(off.step0_lps[a], on.step0_lps[a]);
                    min_cos = std::min(min_cos, c);
                }
            }
            CHECK(tok_match == tok_total);
            CHECK(min_cos >= 0.999999);

            std::printf(
                "[PATCH0009-MT] N=%zu T=%d | off=%.3f ms/dec (%.2fx vs 1T) | on=%.3f ms/dec (%.2fx vs 1T) | "
                "speedup=%.2fx | saved_bytes=%llu saved_reads=%llu | min_cos=%.7f tok=%zu/%zu\n",
                n_agents, n_threads, off.median_decode_ms, off_scale, on.median_decode_ms, on_scale,
                speedup, static_cast<unsigned long long>(on.saved_kv_bytes_per_iter),
                static_cast<unsigned long long>(on.saved_kv_reads_per_iter),
                min_cos, tok_match, tok_total);
            std::fflush(stdout);

            if (!first_row) js << ",\n";
            first_row = false;
            js << "    {\"N\": " << n_agents << ", \"n_threads\": " << n_threads
               << ", \"off_median_ms_decode\": " << off.median_decode_ms
               << ", \"on_median_ms_decode\": " << on.median_decode_ms
               << ", \"off_median_e2e_ms\": " << off.median_e2e_ms
               << ", \"on_median_e2e_ms\": " << on.median_e2e_ms
               << ", \"speedup_off_over_on\": " << speedup
               << ", \"off_scaling_vs_1t\": " << off_scale
               << ", \"on_scaling_vs_1t\": " << on_scale
               << ", \"executed_saved_kv_bytes\": " << on.saved_kv_bytes_per_iter
               << ", \"executed_saved_kv_reads\": " << on.saved_kv_reads_per_iter
               << ", \"fused_decode_steps\": " << on.fused_steps_per_iter
               << ", \"min_cos\": " << min_cos
               << ", \"token_match\": \"" << tok_match << "/" << tok_total << "\"}";
        }
    }
    js << "\n  ]\n}\n";

    std::ofstream ofs(out_path_env, std::ios::binary | std::ios::trunc);
    REQUIRE(ofs.is_open());
    ofs << js.str();
}
