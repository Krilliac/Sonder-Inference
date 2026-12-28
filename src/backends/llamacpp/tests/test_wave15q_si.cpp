// Wave-15Q CTest verification suite covering Groups A, B, and C:
//   - Group A:
//       1) Sticky queue-saturated ResetSuffixMatcher() on multi-slot (n_slots >= 2) backend
//          with batch_worker_running == true and pending_queue.size() >= max_pending_requests,
//          plus DrainPendingSuffixReset() before next lookup, plus live EraseCachedPrefix() /
//          si::invalidate_llamacpp_prefix() privacy reset hook.
//       2) PublishVerifiedForegroundPrefix preserving non-empty dft_state_blob & mtp_pending_h
//          (and rejecting NaN / +Inf / -Inf in mtp_pending_h) via direct backend & CoreBackend.
//       3) TreeDriver::CompactWinner failing closed cleanly on ctx == nullptr and null memory.
//       4) Multi-threaded tear-free EvaluateWave15nLazyTree2 + GetTree2LazyDiagnostics() stress
//          test enforcing calls == ordinary_b1 + root_b2 + preview_evals + greedy_fixed_b3_plus +
//          fallback_uncalibrated on 100% of concurrent snapshots, plus fail-closed rejection of
//          invalid schema / non-hex64 sha256 without overwriting stored metadata.
//   - Group B:
//       Deterministic SelectW2RepackExecutionTier & SelectW2RepackExecutionTierWithPin across
//       <2048 floor, >=2048 isolated RDNA2 iGPU win, training_active_zero_vram, discrete GPU /
//       multi-GPU isolation failures, and invalid non-finite/negative cost inputs.
//   - Group C:
//       All 4 Wave-13 SI AST orphans exercised through real production callers:
//       1) KvPrefixHintReceiver::Inspect via LlamaCppBackend::InspectKvPrefixHint &
//          si::inspect_llamacpp_kv_prefix_hint (owner mismatch fail-closed).
//       2) VulkanIgpuPin::matches_isolated_set via SelectW2RepackExecutionTierWithPin &
//          LlamaCppBackend::PlanW2RepackTier.
//       3) PrefixCoalescer::ActiveGroupCount via PrefixCoalescerStats::active_groups /
//          LlamaCppBackend::GetPrefixCoalescerStats & CoreBackend JSON.
//       4) RadixPrefixCache::pinned_entries via GetRadixSoftLeaseDiagnostics &
//          FormatCachedPrefixExplanationJson / explain_llamacpp_prefix_json.

#include <doctest/doctest.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "cplm_tree_driver.hpp"
#include "ggml.h"
#include "gguf.h"
#include "ocsr14_unpack.hpp"
#include "prefix_coalescer.hpp"
#include "radix_cache.hpp"
#include "si_kv_prefix_receiver.hpp"
#include "sonder/backends/llamacpp/llamacpp_backend.h"
#include "sonder/inference/backend.hpp"
#include "sonder/inference/backends/llamacpp.hpp"
#include "sonder/inference/vulkan_igpu_pin.hpp"

namespace {

using namespace sonder::backends::llamacpp;
namespace si = sonder::inference;

std::string Sha256Hex(std::string_view s) {
    const auto d = Ocsr14Sha256(reinterpret_cast<const std::uint8_t*>(s.data()), s.size());
    return Ocsr14BytesToHex(d.data(), d.size());
}

std::string MakeCanonicalHintJson(
    const std::string& p_hex, const std::string& s_hex,
    const std::string& cal_sha, const std::string& pfx_sha,
    std::uint64_t bytes, std::uint64_t gen, std::uint64_t rev, std::uint64_t ttl_ms) {
    const std::uint64_t est_tokens = (bytes + 3u) / 4u;
    const std::string slot_hex = Sha256Hex("[\"" + s_hex + "\",\"" + pfx_sha + "\"]");
    std::uint64_t seed = 0u;
    for (std::size_t i = 0u; i < 8u; ++i) {
        const char c = slot_hex[i];
        seed = seed * 16u + static_cast<std::uint64_t>(c <= '9' ? c - '0' : c - 'a' + 10);
    }
    const std::uint64_t slot_hint = seed % 8u;
    const std::string hint_id = Sha256Hex(
        "[\"sonder.runtime.kv_prefix_hint/1\",\"" + p_hex + "\",\"" + s_hex + "\",\"" +
        pfx_sha + "\"," + std::to_string(bytes) + "," + std::to_string(est_tokens) +
        ",1,1," + std::to_string(rev) + ",\"" + cal_sha + "\"," +
        std::to_string(ttl_ms) + "," + std::to_string(slot_hint) + "," +
        std::to_string(gen) + "]");
    return "{\"calibration_sha256\":\"" + cal_sha +
           "\",\"estimated_shared_tokens\":" + std::to_string(est_tokens) +
           ",\"generation\":" + std::to_string(gen) +
           ",\"hint_id\":\"" + hint_id +
           "\",\"mode\":\"pin_existing_only\",\"policy_epoch\":1"
           ",\"prefix_sha256\":\"" + pfx_sha +
           "\",\"principal_sha256\":\"" + p_hex +
           "\",\"revision\":" + std::to_string(rev) +
           ",\"schema\":\"sonder.runtime.kv_prefix_hint/1\""
           ",\"scope_sha256\":\"" + s_hex +
           "\",\"selection_epoch\":1,\"shared_byte_len\":" + std::to_string(bytes) +
           ",\"slot_hint\":" + std::to_string(slot_hint) +
           ",\"ttl_ms\":" + std::to_string(ttl_ms) + "}";
}

struct ScopedFileRemove {
    std::string path;
    ~ScopedFileRemove() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

std::string MakeTempTinyGgufPath(const std::string& suffix) {
    static std::atomic<unsigned> seq{0};
    const std::string fname = "sonder_w15q_" +
                              std::to_string(static_cast<unsigned long long>(
                                  std::chrono::steady_clock::now().time_since_epoch().count())) +
                              "_" + std::to_string(seq.fetch_add(1u)) + "_" + suffix;
    const std::u8string u8 = (std::filesystem::temp_directory_path() / fname).u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

std::string WriteTinyLlamaGguf(const std::string& suffix) {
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
    gguf_set_val_str(ctx.get(), "general.name", "w15q-tiny-llama");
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
    token_types[0] = 3;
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

class DummyNonLlamaBackend final : public si::Backend {
public:
    std::string name() const override { return "dummy"; }
    std::string description() const override { return "dummy"; }
    si::BackendCapabilities capabilities() const override { return {}; }
    si::Result<std::string> probe() override { return std::string("0"); }
    si::Result<std::vector<si::ModelDescriptor>> list_models() override {
        return std::vector<si::ModelDescriptor>{};
    }
    si::Result<std::shared_ptr<si::BackendModel>> load_model(const si::ModelLoadOptions&) override {
        return si::Status(si::ErrorCode::unsupported, "dummy");
    }
};

}  // namespace

TEST_CASE("wave15q Group A1: sticky queue-saturated ResetSuffixMatcher & live purge hook") {
    const std::string gguf_path = WriteTinyLlamaGguf("sticky_suffix_reset.gguf");
    const ScopedFileRemove cleanup{gguf_path};

    LlamaCppBackend be;
    LoadOptions opts;
    opts.model_path = gguf_path;
    opts.n_ctx = 64;
    opts.n_batch = 16;
    opts.n_slots = 2;
    opts.max_pending_requests = 4;
    opts.n_gpu_layers = 0;
    opts.use_mmap = false;
    opts.spec_type = "suffix";
    REQUIRE_MESSAGE(be.Load(opts).ok(), "failed to load 2-slot suffix backend");
    CHECK_FALSE(be.IsSuffixResetPending());

    // Seed suffix history via a real multi-slot generation with a distinctive token sequence.
    GenerateRequest seed_req;
    seed_req.prompt = {9, 10, 11, 12, 13, 14};
    seed_req.max_new_tokens = 2;
    seed_req.sampling.temperature = 0.0F;
    REQUIRE(be.Generate(seed_req, [](const TokenEvent&) { return true; }).status.ok());
    const std::array<Token, 4> seed_query{9, 10, 11, 12};
    CHECK(be.SuffixSessionRingSizeForTest() > 0u);
    CHECK(be.HasSuffixDraftForTest(seed_query));

    // Hold BatchWorkerLoop inside slot 0's token callback while filling pending_queue to max_pending_requests (4).
    std::mutex gate_mu;
    std::condition_variable gate_cv;
    bool gate_open = false;
    std::atomic<bool> holder_entered{false};

    std::thread holder([&] {
        GenerateRequest req;
        req.prompt = {1, 2, 3, 4};
        req.max_new_tokens = 4;
        req.no_cache_retain = true;
        req.sampling.temperature = 0.0F;
        (void)be.Generate(req, [&](const TokenEvent&) {
            if (!holder_entered.exchange(true, std::memory_order_acq_rel)) {
                std::unique_lock<std::mutex> lk(gate_mu);
                gate_cv.wait(lk, [&] { return gate_open; });
            }
            return true;
        });
    });

    const auto wait_holder_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!holder_entered.load(std::memory_order_acquire) &&
           std::chrono::steady_clock::now() < wait_holder_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    REQUIRE(holder_entered.load(std::memory_order_acquire));

    std::vector<std::thread> waiters;
    waiters.reserve(4);
    for (int i = 0; i < 4; ++i) {
        waiters.emplace_back([&] {
            GenerateRequest req;
            req.prompt = {2, 3, 4, 5};
            req.max_new_tokens = 2;
            req.no_cache_retain = true;
            req.sampling.temperature = 0.0F;
            (void)be.Generate(req, [](const TokenEvent&) { return true; });
        });
    }

    const auto wait_queue_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (be.GetQueueStats().pending_requests < 4u &&
           std::chrono::steady_clock::now() < wait_queue_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    REQUIRE(be.GetQueueStats().pending_requests >= 4u);

    // Queue is saturated: ResetSuffixMatcher() must NOT drop the privacy purge; it must arm sticky reset.
    be.ResetSuffixMatcher();
    CHECK(be.IsSuffixResetPending());

    // Release gate and wait for holder + all queued requests to drain.
    {
        std::lock_guard<std::mutex> lk(gate_mu);
        gate_open = true;
    }
    gate_cv.notify_all();
    holder.join();
    for (auto& t : waiters) t.join();

    // Worker must have drained sticky reset AND genuinely purged prior session_ring_ contents.
    const auto drain_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (be.IsSuffixResetPending() && std::chrono::steady_clock::now() < drain_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    CHECK_FALSE(be.IsSuffixResetPending());
    CHECK(be.SuffixSessionRingSizeForTest() == 0u);
    CHECK_FALSE(be.HasSuffixDraftForTest(seed_query));

    // Repeated idle-worker RequestSuffixResetAsync() wake loop: verifies queue_mu prevents lost wakeups
    // and suffix_reset_completed_epochs advances only after ResetAll() finishes on the worker thread.
    for (int iter = 0; iter < 20; ++iter) {
        REQUIRE(be.Generate(seed_req, [](const TokenEvent&) { return true; }).status.ok());
        REQUIRE(be.SuffixSessionRingSizeForTest() > 0u);
        const std::uint64_t ep0 = be.SuffixResetCompletedEpochsForTest();
        be.RequestSuffixResetAsync();
        const auto wake_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while ((be.IsSuffixResetPending() || be.SuffixResetCompletedEpochsForTest() <= ep0) &&
               std::chrono::steady_clock::now() < wake_deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        REQUIRE_FALSE(be.IsSuffixResetPending());
        REQUIRE(be.SuffixResetCompletedEpochsForTest() > ep0);
        REQUIRE(be.SuffixSessionRingSizeForTest() == 0u);
        REQUIRE_FALSE(be.HasSuffixDraftForTest(seed_query));
    }

    // EraseCachedPrefix must trigger RequestSuffixResetAsync() and genuinely purge session_ring_.
    REQUIRE(be.Generate(seed_req, [](const TokenEvent&) { return true; }).status.ok());
    REQUIRE(be.SuffixSessionRingSizeForTest() > 0u);
    const std::uint64_t erase_ep0 = be.SuffixResetCompletedEpochsForTest();
    const std::array<Token, 4> erase_pfx{1, 2, 3, 4};
    (void)be.EraseCachedPrefix("scope-a", erase_pfx);
    const auto erase_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while ((be.IsSuffixResetPending() || be.SuffixResetCompletedEpochsForTest() <= erase_ep0) &&
           std::chrono::steady_clock::now() < erase_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    CHECK_FALSE(be.IsSuffixResetPending());
    CHECK(be.SuffixResetCompletedEpochsForTest() > erase_ep0);
    CHECK(be.SuffixSessionRingSizeForTest() == 0u);
    CHECK_FALSE(be.HasSuffixDraftForTest(seed_query));

    // Subsequent generate remains healthy.
    REQUIRE(be.Generate(seed_req, [](const TokenEvent&) { return true; }).status.ok());
    be.Unload();
}

TEST_CASE("wave15q Group A2 & C1: dft_state_blob/mtp_pending_h preservation and InspectKvPrefixHint") {
    const std::string p_hex(64u, 'a');
    const std::string s_hex(64u, 'b');
    const std::string cal_sha(64u, 'c');
    const std::string pfx_sha(64u, 'd');
    const std::vector<Token> toks{10, 20, 30, 40};
    const std::vector<std::uint8_t> state_blob(100u, 0x11u);
    const std::vector<std::uint8_t> dft_blob(48u, 0x22u);
    const std::vector<float> mtp_h{1.0f, -2.5f, 3.25f, 0.0f};
    const std::size_t expected_payload =
        state_blob.size() + dft_blob.size() + mtp_h.size() * sizeof(float);

    LlamaCppBackend be;
    const KvPrefixHintIdentity auth{p_hex, s_hex, "m1", "t1", "c1"};
    const KvPrefixHintBinding binding{auth, cal_sha, pfx_sha, 256u, 1u, 1u, 1u, 1u, toks};
    const std::vector<float> bad_nan{1.0f, std::numeric_limits<float>::quiet_NaN()};
    const std::vector<float> bad_inf{std::numeric_limits<float>::infinity()};
    const std::vector<float> bad_ninf{-std::numeric_limits<float>::infinity()};
#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
    REQUIRE(be.AuthorizeKvPrefixHintScope(auth, cal_sha, pfx_sha, 256u, 1u, 1u, 1u, 1u, toks));

    // Non-finite mtp_pending_h rejected fail-closed.
    CHECK_FALSE(be.PublishVerifiedForegroundPrefix(binding, state_blob, 1.0, dft_blob, bad_nan));
    CHECK_FALSE(be.PublishVerifiedForegroundPrefix(binding, state_blob, 1.0, dft_blob, bad_inf));
    CHECK_FALSE(be.PublishVerifiedForegroundPrefix(binding, state_blob, 1.0, dft_blob, bad_ninf));

    // Valid publication preserves state_blob + dft_state_blob + mtp_pending_h.
    REQUIRE(be.PublishVerifiedForegroundPrefix(binding, state_blob, 3.5, dft_blob, mtp_h));

    // Owner mismatch fails closed on InspectKvPrefixHint.
    KvPrefixHintIdentity wrong_owner = auth;
    wrong_owner.principal = std::string(64u, 'f');
    CHECK_FALSE(be.InspectKvPrefixHint(wrong_owner).has_value());
    wrong_owner = auth;
    wrong_owner.tokenizer = "other-tok";
    CHECK_FALSE(be.InspectKvPrefixHint(wrong_owner).has_value());

    const auto insp = be.InspectKvPrefixHint(auth);
    REQUIRE(insp.has_value());
    CHECK(insp->payload_bytes == expected_payload);
    CHECK(insp->token_count == toks.size());
    CHECK_FALSE(insp->soft_lease_active);
    CHECK(insp->recompute_ms == doctest::Approx(3.5));
#else
    (void)expected_payload;
    CHECK_FALSE(be.AuthorizeKvPrefixHintScope(auth, cal_sha, pfx_sha, 256u, 1u, 1u, 1u, 1u, toks));
    CHECK_FALSE(be.PublishVerifiedForegroundPrefix(binding, state_blob, 1.0, dft_blob, bad_nan));
    CHECK_FALSE(be.PublishVerifiedForegroundPrefix(binding, state_blob, 1.0, dft_blob, bad_inf));
    CHECK_FALSE(be.PublishVerifiedForegroundPrefix(binding, state_blob, 1.0, dft_blob, bad_ninf));
    CHECK_FALSE(be.PublishVerifiedForegroundPrefix(binding, state_blob, 3.5, dft_blob, mtp_h));
    CHECK_FALSE(be.InspectKvPrefixHint(auth).has_value());
#endif

    // CoreBackend bridge: publish with dft_state_blob + mtp_pending_h and inspect via si::inspect_llamacpp_kv_prefix_hint.
    DummyNonLlamaBackend dummy;
    const si::LlamaCppKvPrefixHintIdentity core_owner{p_hex, s_hex, "m1", "t1", "c1"};
    CHECK_FALSE(si::inspect_llamacpp_kv_prefix_hint(dummy, "m1", core_owner).has_value());

    const std::string gguf_path = WriteTinyLlamaGguf("core_inspect_hint.gguf");
    const ScopedFileRemove cleanup{gguf_path};
    si::LlamaCppBackendOptions bopts;
    bopts.use_mmap = false;
    auto core = si::make_llamacpp_backend(bopts);
    REQUIRE(core != nullptr);
    si::ModelLoadOptions mopts;
    mopts.model = gguf_path;
    mopts.device_id = "cpu:0";
    auto loaded = core->load_model(mopts);
    REQUIRE_MESSAGE(loaded.ok(), loaded.status().message());
    const std::string model_id = loaded.value()->descriptor().name;

    si::LlamaCppVerifiedPrefixBinding cb{};
    cb.principal = p_hex;
    cb.scope = s_hex;
    cb.model = model_id;
    cb.tokenizer = "t1";
    cb.chat_template = "c1";
    cb.calibration_sha256 = cal_sha;
    cb.prefix_sha256 = pfx_sha;
    cb.shared_bytes = 256u;
    cb.selection_epoch = 1u;
    cb.policy_epoch = 1u;
    cb.revision = 1u;
    cb.generation = 1u;
    cb.tokens = {1, 2, 3, 4};
    cb.dft_state_blob = dft_blob;
    cb.mtp_pending_h = mtp_h;

    si::LlamaCppVerifiedPrefixBinding bad_cb = cb;
    bad_cb.mtp_pending_h = bad_nan;
    si::LlamaCppKvPrefixHintIdentity live_owner{p_hex, s_hex, model_id, "t1", "c1"};
    CHECK_FALSE(si::inspect_llamacpp_kv_prefix_hint(*core, "wrong-model", live_owner).has_value());
    si::LlamaCppKvPrefixHintIdentity bad_owner = live_owner;
    bad_owner.chat_template = "wrong-template";
    CHECK_FALSE(si::inspect_llamacpp_kv_prefix_hint(*core, model_id, bad_owner).has_value());
#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
    REQUIRE(si::authorize_llamacpp_kv_prefix_hint(*core, model_id, cb));
    // Reject non-finite mtp_pending_h through CoreBackend too.
    CHECK_FALSE(si::publish_llamacpp_verified_foreground_prefix(*core, model_id, bad_cb, state_blob, 2.0));
    REQUIRE(si::publish_llamacpp_verified_foreground_prefix(*core, model_id, cb, state_blob, 2.0));

    const auto core_insp = si::inspect_llamacpp_kv_prefix_hint(*core, model_id, live_owner);
    REQUIRE(core_insp.has_value());
    CHECK(core_insp->payload_bytes == expected_payload);
    CHECK(core_insp->token_count == cb.tokens.size());
#else
    CHECK_FALSE(si::authorize_llamacpp_kv_prefix_hint(*core, model_id, cb));
    CHECK_FALSE(si::publish_llamacpp_verified_foreground_prefix(*core, model_id, bad_cb, state_blob, 2.0));
    CHECK_FALSE(si::publish_llamacpp_verified_foreground_prefix(*core, model_id, cb, state_blob, 2.0));
    CHECK_FALSE(si::inspect_llamacpp_kv_prefix_hint(*core, model_id, live_owner).has_value());
#endif

    // Live CoreBackend invalidate_llamacpp_prefix exercises EraseCachedPrefix -> RequestSuffixResetAsync().
    const std::array<si::TokenId, 4> inv_pfx{1, 2, 3, 4};
    const auto inv_res = si::invalidate_llamacpp_prefix(*core, s_hex, inv_pfx);
    CHECK(inv_res.invalidated_entries == 0u);
    CHECK(inv_res.retained_bytes == 0u);
    // Invalid empty prefix does not crash or erase entries.
    const auto empty_res = si::invalidate_llamacpp_prefix(*core, s_hex, {});
    CHECK(empty_res.invalidated_entries == 0u);
}

TEST_CASE("wave15q Group A3: TreeDriver::CompactWinner null ctx guard") {
    tree_spec::TreeDriver drv(16u);
    tree_spec::Plan plan{};
    tree_spec::Result res{};
    plan.phase = tree_spec::Phase::committed;
    res.ok = true;
    res.switched = false;
    CHECK_FALSE(drv.CompactWinner(nullptr, plan, res));
    res.switched = true;
    CHECK_FALSE(drv.CompactWinner(nullptr, plan, res));
    CHECK_FALSE(drv.FinalizeCollapsedWinner(nullptr, plan, res));
}

TEST_CASE("wave15q Group A4: tear-free EvaluateWave15nLazyTree2 & fail-closed schema/sha256 validation") {
#if !defined(SONDER_WAVE15K)
    MESSAGE("SONDER_WAVE15K not enabled; skipping");
#else
    LlamaCppBackend be;
    be.SetWave15nLazyTree2Enabled(true);

    const std::string valid_sha(64u, 'a');
    std::array<std::int32_t, 8> hist{1, 2, 3, 4, 5, 6, 7, 8};

    // Valid greedy-fixed request seeds schema & sha256.
    Wave15nLazyEvalRequest seed{};
    seed.history = hist;
    seed.has_greedy_fixed_budget = true;
    seed.greedy_dynamic_opt_in = false;
    seed.temperature = 0.0F;
    seed.greedy_fixed_budget = 2;
    seed.schema = "cplm_tree2_lazy_pregate_v1";
    seed.sha256 = valid_sha;
    const auto seed_res = be.EvaluateWave15nLazyTree2(seed, {}, {});
    CHECK_FALSE(seed_res.fallback_uncalibrated);
    CHECK(seed_res.selected_budget == 2);

    // Invalid schema and invalid sha256 (wrong length, uppercase hex, non-hex) MUST fail closed
    // WITHOUT overwriting stored tree2_lazy_schema / tree2_lazy_sha256.
    std::string upper_sha(64u, 'A');
    std::string short_sha(63u, 'a');
    std::string nonhex_sha = std::string(63u, 'a') + "g";
    const std::array<std::string_view, 4> bad_sha_views{"abcd", upper_sha, short_sha, nonhex_sha};

    Wave15nLazyEvalRequest bad_schema = seed;
    bad_schema.schema = "wrong_schema_v99";
    const auto bs_res = be.EvaluateWave15nLazyTree2(bad_schema, {}, {});
    CHECK(bs_res.fallback_uncalibrated);
    CHECK(bs_res.selected_budget == 1);
    CHECK(bs_res.action == 0u);

    for (const auto bad_sha : bad_sha_views) {
        Wave15nLazyEvalRequest br = seed;
        br.sha256 = bad_sha;
        const auto res = be.EvaluateWave15nLazyTree2(br, {}, {});
        CHECK(res.fallback_uncalibrated);
        CHECK(res.selected_budget == 1);
        CHECK(res.action == 0u);
    }

    const auto after_bad = be.GetTree2LazyDiagnostics();
    CHECK(after_bad.schema == "cplm_tree2_lazy_pregate_v1");
    CHECK(after_bad.sha256 == valid_sha);
    CHECK(after_bad.fallback_uncalibrated == 5u);
    CHECK(after_bad.root_b2 == 1u);
    CHECK(after_bad.calls == after_bad.ordinary_b1 + after_bad.root_b2 +
                                 after_bad.preview_evals + after_bad.greedy_fixed_b3_plus +
                                 after_bad.fallback_uncalibrated);

    // Multi-threaded tear-free conservation stress test.
    std::atomic<bool> stop{false};
    std::atomic<std::uint64_t> snapshots_checked{0u};
    std::atomic<std::uint64_t> torn_snapshots{0u};

    std::vector<std::thread> writers;
    for (int t = 0; t < 4; ++t) {
        writers.emplace_back([&, t] {
            for (int i = 0; i < 400; ++i) {
                Wave15nLazyEvalRequest req = seed;
                if (((i + t) % 4) == 0) {
                    req.greedy_fixed_budget = 1;
                } else if (((i + t) % 4) == 1) {
                    req.greedy_fixed_budget = 2;
                } else if (((i + t) % 4) == 2) {
                    req.greedy_fixed_budget = 3;
                } else {
                    req.schema = "bad_schema";
                }
                (void)be.EvaluateWave15nLazyTree2(req, {}, {});
            }
        });
    }

    std::thread reader([&] {
        while (!stop.load(std::memory_order_acquire)) {
            const auto d = be.GetTree2LazyDiagnostics();
            const std::uint64_t sum = d.ordinary_b1 + d.root_b2 + d.preview_evals +
                                      d.greedy_fixed_b3_plus + d.fallback_uncalibrated;
            if (d.calls != sum || d.schema != "cplm_tree2_lazy_pregate_v1" || d.sha256 != valid_sha) {
                torn_snapshots.fetch_add(1u, std::memory_order_relaxed);
            }
            snapshots_checked.fetch_add(1u, std::memory_order_relaxed);
        }
    });

    for (auto& w : writers) w.join();
    stop.store(true, std::memory_order_release);
    reader.join();

    CHECK(snapshots_checked.load() > 0u);
    CHECK(torn_snapshots.load() == 0u);
    const auto final_diag = be.GetTree2LazyDiagnostics();
    CHECK(final_diag.calls == 6u + 1600u);
    CHECK(final_diag.calls == final_diag.ordinary_b1 + final_diag.root_b2 +
                                  final_diag.preview_evals + final_diag.greedy_fixed_b3_plus +
                                  final_diag.fallback_uncalibrated);
#endif
}

TEST_CASE("wave15q Group B & C2: SelectW2RepackExecutionTier & VulkanIgpuPin::matches_isolated_set") {
    // Pure arithmetic crossover checks.
    const auto below_floor = SelectW2RepackExecutionTier(2047u, true);
    CHECK(below_floor.tier == W2RepackExecutionTier::kCpuCcd1Avx2);
    CHECK_FALSE(below_floor.meets_2048_floor);
    CHECK(std::string_view(below_floor.reason) == "below_2048_group_floor");

    const auto win = SelectW2RepackExecutionTier(2048u, true);
    CHECK(win.tier == W2RepackExecutionTier::kIgpuRdna2Background);
    CHECK(win.meets_2048_floor);
    CHECK(win.igpu_isolated_verified);
    CHECK(std::string_view(win.reason) == "igpu_crossover_win");

    const auto training = SelectW2RepackExecutionTier(8192u, true, 0.15071, true);
    CHECK(training.tier == W2RepackExecutionTier::kCpuCcd1Avx2);
    CHECK(std::string_view(training.reason) == "training_active_zero_vram");

    const auto unavail = SelectW2RepackExecutionTier(8192u, false);
    CHECK(unavail.tier == W2RepackExecutionTier::kCpuCcd1Avx2);
    CHECK(std::string_view(unavail.reason) == "igpu_unavailable_or_unisolated");

    const auto nan_cost = SelectW2RepackExecutionTier(
        4096u, true, std::numeric_limits<double>::quiet_NaN());
    CHECK(nan_cost.tier == W2RepackExecutionTier::kCpuCcd1Avx2);
    CHECK(std::string_view(nan_cost.reason) == "invalid_cost_model");

    const auto neg_overhead = SelectW2RepackExecutionTier(4096u, true, 0.15071, false, 0.02533, -1.0);
    CHECK(neg_overhead.tier == W2RepackExecutionTier::kCpuCcd1Avx2);
    CHECK(std::string_view(neg_overhead.reason) == "invalid_cost_model");

    // Product overflow guard: group_count * ccd1_us_per_group -> +inf must fail closed.
    const auto overflow = SelectW2RepackExecutionTier(
        std::numeric_limits<std::size_t>::max(), true, 1e308, false, 0.02533, 40.0);
    CHECK(overflow.tier == W2RepackExecutionTier::kCpuCcd1Avx2);
    CHECK(std::string_view(overflow.reason) == "invalid_cost_model");
    CHECK(std::isfinite(overflow.estimated_ccd1_us));
    CHECK(std::isfinite(overflow.estimated_igpu_us));
    CHECK(overflow.estimated_ccd1_us == 0.0);
    CHECK(overflow.estimated_igpu_us == 0.0);

    // Pin-verified path exercising VulkanIgpuPin::matches_isolated_set (Wave-13 Orphan #2).
    si::VulkanIgpuPin pin{};
    pin.device_id = 0x13C0u;
    pin.uuid = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    pin.bdf = si::VulkanIgpuPin::PciBdf{0u, 0x0Du, 0u, 0u};

    si::VulkanIgpuPin::Observed igpu{};
    igpu.vendor_id = 0x1002u;
    igpu.device_id = 0x13C0u;
    igpu.integrated = true;
    igpu.uuid = pin.uuid;
    igpu.bdf = pin.bdf;

    si::VulkanIgpuPin::Observed dgpu = igpu;
    dgpu.vendor_id = 0x10DEu;
    dgpu.integrated = false;

    const std::array<si::VulkanIgpuPin::Observed, 1> only_igpu{igpu};
    const std::array<si::VulkanIgpuPin::Observed, 1> only_dgpu{dgpu};
    const std::array<si::VulkanIgpuPin::Observed, 2> both_gpus{igpu, dgpu};

    LlamaCppBackend be;
    const auto pin_win = be.PlanW2RepackTier(4096u, pin, only_igpu);
    CHECK(pin_win.tier == W2RepackExecutionTier::kIgpuRdna2Background);
    CHECK(pin_win.igpu_isolated_verified);

    const auto pin_dgpu = be.PlanW2RepackTier(4096u, pin, only_dgpu);
    CHECK(pin_dgpu.tier == W2RepackExecutionTier::kCpuCcd1Avx2);
    CHECK_FALSE(pin_dgpu.igpu_isolated_verified);

    const auto pin_multi = be.PlanW2RepackTier(4096u, pin, both_gpus);
    CHECK(pin_multi.tier == W2RepackExecutionTier::kCpuCcd1Avx2);
    CHECK_FALSE(pin_multi.igpu_isolated_verified);

    const auto pin_training = be.PlanW2RepackTier(4096u, pin, only_igpu, 0.15071, true);
    CHECK(pin_training.tier == W2RepackExecutionTier::kCpuCcd1Avx2);
    CHECK(pin_training.igpu_isolated_verified);
}

TEST_CASE("wave15q Group C3 & C4: ActiveGroupCount & pinned_entries production diagnostics") {
    // Orphan #3: PrefixCoalescer::ActiveGroupCount + PrefixCoalescerStats::active_groups.
    LlamaCppBackend be;
    const auto cst = be.GetPrefixCoalescerStats();
    CHECK(cst.active_groups == 0u);
    {
        PrefixCoalescerConfig cfg{};
        cfg.enabled = true;
        cfg.architecture = si::ModelArchitecture::attention_only;
        cfg.min_coalesce_prefix_tokens = 4u;
        cfg.max_followers_per_producer = 4u;
        cfg.max_coalesce_wait_ms = 5000u;
        PrefixCoalescer c(cfg);
        const std::vector<Token> p{1, 2, 3, 4, 5, 6, 7, 8};
        CHECK(c.ActiveGroupCount() == 0u);
        const auto r0 = c.OnAdmit(0u, p, 0u, 0u, "scope-a");
        CHECK(r0.role == CoalesceRole::kIndependent);
        CHECK(c.ActiveGroupCount() == 0u);
        const auto r1 = c.OnAdmit(1u, p, 0u, 1u, "scope-a");
        CHECK(r1.role == CoalesceRole::kHeldFollower);
        CHECK(c.ActiveGroupCount() == 1u);
        (void)c.OnSlotRemoved(1u);
        CHECK(c.ActiveGroupCount() == 0u);
    }

    // Orphan #4: RadixPrefixCache::pinned_entries projected through diagnostics & JSON explanation.
    const auto rsl = be.GetRadixSoftLeaseDiagnostics();
    CHECK(rsl.pinned_entries == 0u);
    CHECK(rsl.hint_pinned_entries == 0u);

    // Authorize + publish + accept a short hint: soft leases set soft_lease_active=true
    // WITHOUT acquiring a hard RAII pin (`pinned_entries()` counts LookupAndPin hard pins only).
    const std::string p_hex(64u, '1');
    const std::string s_hex(64u, '2');
    const std::string cal_sha(64u, '3');
    const std::string pfx_sha(64u, '4');
    const std::vector<Token> toks{5, 6, 7, 8};
    const KvPrefixHintIdentity auth{p_hex, s_hex, "m1", "t1", "c1"};
    const KvPrefixHintBinding binding{auth, cal_sha, pfx_sha, 128u, 1u, 1u, 1u, 1u, toks};
    const std::vector<std::uint8_t> blob(64u, 0x44u);
    const std::string hint = MakeCanonicalHintJson(p_hex, s_hex, cal_sha, pfx_sha, 128u, 1u, 1u, 5000u);
#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
    REQUIRE(be.AuthorizeKvPrefixHintScope(auth, cal_sha, pfx_sha, 128u, 1u, 1u, 1u, 1u, toks));
    REQUIRE(be.PublishVerifiedForegroundPrefix(binding, blob, 1.0));
    REQUIRE(be.ApplyKvPrefixHintJson(auth, hint) == KvPrefixHintOutcome::kAccepted);
    const auto hint_insp = be.InspectKvPrefixHint(auth);
    REQUIRE(hint_insp.has_value());
    CHECK(hint_insp->soft_lease_active);
    CHECK(be.GetRadixSoftLeaseDiagnostics().hint_pinned_entries == 0u);
#else
    CHECK_FALSE(be.AuthorizeKvPrefixHintScope(auth, cal_sha, pfx_sha, 128u, 1u, 1u, 1u, 1u, toks));
    CHECK_FALSE(be.PublishVerifiedForegroundPrefix(binding, blob, 1.0));
    CHECK(be.ApplyKvPrefixHintJson(auth, hint) == KvPrefixHintOutcome::kDenied);
    CHECK_FALSE(be.InspectKvPrefixHint(auth).has_value());
#endif

    // Real RAII hard-pinned entry in radix_cache projects pinned_entries==1 across
    // GetRadixSoftLeaseDiagnostics(), InspectCachedPrefix(), and FormatCachedPrefixExplanationJson().
    const std::vector<Token> pin_toks{11, 12, 13, 14};
    bool ran_pin_check = false;
    be.WithPinnedRadixEntryForTest("pin-scope", pin_toks, 128u, [&] {
        ran_pin_check = true;
        CHECK(be.GetRadixSoftLeaseDiagnostics().pinned_entries == 1u);
        const auto pin_exp = be.InspectCachedPrefix("pin-scope", pin_toks);
        CHECK(pin_exp.present);
        CHECK(pin_exp.pinned);
        CHECK(pin_exp.pinned_entries == 1u);
        const std::string pin_json = FormatCachedPrefixExplanationJson(pin_exp);
        CHECK(pin_json.find("\"pinned\":true") != std::string::npos);
        CHECK(pin_json.find("\"pinned_entries\":1") != std::string::npos);
    });
    REQUIRE(ran_pin_check);
    CHECK(be.GetRadixSoftLeaseDiagnostics().pinned_entries == 0u);

    DummyNonLlamaBackend dummy;
    const std::string dummy_json = si::explain_llamacpp_prefix_json(dummy, "s", toks);
    CHECK(dummy_json.find("\"pinned_entries\":0") != std::string::npos);
}
