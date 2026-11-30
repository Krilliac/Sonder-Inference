// Unit tests for LlamaCppBackend mid-smoke-decode fault injection, pending-queue
// admission bounds, and pre-admission cancellation pruning.
#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <system_error>
#include <vector>

#include "device_health.hpp"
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
