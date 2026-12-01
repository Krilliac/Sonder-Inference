// Unit tests for LlamaCppBackend mid-smoke-decode fault injection, pending-queue
// admission bounds, and pre-admission cancellation pruning.
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include "device_health.hpp"
#include "llamacpp_internal.hpp"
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
