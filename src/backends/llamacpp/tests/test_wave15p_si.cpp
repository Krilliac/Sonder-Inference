// Wave-15P CTest verification suite covering Groups A, B, and C:
//   - Group A:
//       1) Live foreground prefix binding match -> PublishVerifiedForegroundPrefix (StoreResident,
//          request_soft_lease=false) + si::publish_llamacpp_verified_foreground_prefix CoreBackend
//          bridge (wrong backend/model/scope/empty/NaN rejections + single-consumption semantics).
//       2) Multi-slot (n_slots >= 2) speculative distribution observation windows: ShiftSlot(0, ...)
//          clears ONLY slot 0's observations while preserving slot 1's window; then
//          ResetSpeculativeDistributionWindow() clears all slots.
//   - Group B:
//       1) Greedy fixed-budget B >= 3 increments greedy_fixed_b3_plus with preview_evals == 0,
//          dynamic Action::preview increments preview_evals with greedy_fixed_b3_plus == 0, exact
//          conservation identity calls == ordinary_b1 + root_b2 + preview_evals +
//          greedy_fixed_b3_plus + fallback_uncalibrated, and JSON serialization.
//       2) Second Load() without lazy pregate clears tree2_lazy_schema / tree2_lazy_sha256 and
//          sets tree2_lazy_active == false.
//   - Group C:
//       1) KvPrefixHintReceiver::Tick (TTL expiry + L2 revoke drain via TickKvPrefixHints)
//       2) SuffixMatcher::ResetAll (session_ring_ purge + LlamaCppBackend::ResetSuffixMatcher)
//       3) TreeDriver::ReservePromotion (overflow/limit refusal & pre-stage resize)
//       4) TreeDriver::CompactWinner (dense post-switch compaction & fail-closed guards)

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "cplm_tree_driver.hpp"
#include "ggml.h"
#include "gguf.h"
#include "ocsr14_unpack.hpp"
#include "si_kv_prefix_receiver.hpp"
#include "sonder/backends/llamacpp/llamacpp_backend.h"
#include "sonder/inference/backend.hpp"
#include "sonder/inference/backends/llamacpp.hpp"
#include "sonder/inference/json.hpp"
#include "sonder/inference/speculative_verifier.hpp"
#include "suffix_matcher.hpp"

#if defined(SONDER_WAVE15K)
#include "wave15n_lazy_tree2.hpp"
#endif

namespace {

using namespace sonder::backends::llamacpp;
namespace si = sonder::inference;
namespace ld = sonder::inference::llamacpp_detail;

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
    const std::string fname = "sonder_w15p_" +
                              std::to_string(static_cast<unsigned long long>(
                                  std::chrono::steady_clock::now().time_since_epoch().count())) +
                              "_" + std::to_string(seq.fetch_add(1u)) + "_" + suffix;
    const std::u8string u8 = (std::filesystem::temp_directory_path() / fname).u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

// Writes a tiny 1-layer F32 Llama GGUF (~30 KiB) for CPU-only non-mmap load/shift tests.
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
    gguf_set_val_str(ctx.get(), "general.name", "w15p-tiny-llama");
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

TEST_CASE("wave15p Group A: foreground binding match, PublishVerifiedForegroundPrefix & CoreBackend bridge") {
    const std::string p_hex(64u, 'a');
    const std::string s_hex(64u, 'b');
    const std::string other_scope(64u, 'c');
    const std::string cal_sha(64u, 'd');
    const std::string pfx_sha(64u, 'e');
    const std::vector<Token> tokens{1, 2, 3, 4, 5, 6};

    // 1) KvPrefixHintReceiver::TryFindUnconsumedForegroundBinding matches exact unconsumed scope+tokens
    //    and hides consumed/mismatched rows without holding mu_ past return.
    {
        kv_hint::KvPrefixHintReceiver rx(1024u * 1024u);
        kv_hint::Binding b;
        b.owner = {p_hex, s_hex, "m1", "t1", "c1"};
        b.calibration = cal_sha;
        b.prefix = pfx_sha;
        b.bytes = 256u;
        b.selection = 1u;
        b.policy = 1u;
        b.revision = 1u;
        b.generation = 1u;
        b.tokens = tokens;
        REQUIRE(rx.Authorize(b));

        kv_hint::Binding found;
        CHECK_FALSE(rx.TryFindUnconsumedForegroundBinding(other_scope, tokens, found));
        const std::vector<Token> wrong_tokens{1, 2, 3, 99};
        CHECK_FALSE(rx.TryFindUnconsumedForegroundBinding(s_hex, wrong_tokens, found));
        REQUIRE(rx.TryFindUnconsumedForegroundBinding(s_hex, tokens, found));
        CHECK(found == b);

        // Publish via StoreResident with request_soft_lease=false.
        RadixCacheEntry entry;
        entry.state_blob.assign(128u, 0x42u);
        entry.request_soft_lease = true;  // StoreResident must force false.
        REQUIRE(rx.StoreResident(found, std::move(entry)));
        const auto m = rx.Inspect(b.owner);
        REQUIRE(m.has_value());
        CHECK_FALSE(m->soft_lease_active);

        // Apply hint consumes the binding; unconsumed lookup & second StoreResident must refuse.
        const std::string hint = MakeCanonicalHintJson(p_hex, s_hex, cal_sha, pfx_sha, 256u, 1u, 1u, 5000u);
        CHECK(rx.ApplyKvPrefixHintJson(b.owner, hint) == kv_hint::Result::accepted);
        CHECK_FALSE(rx.TryFindUnconsumedForegroundBinding(s_hex, tokens, found));
        RadixCacheEntry retry;
        retry.state_blob.assign(64u, 0x11u);
        CHECK_FALSE(rx.StoreResident(b, std::move(retry)));
    }

    // 2) LlamaCppBackend::PublishVerifiedForegroundPrefix validation (wrong model/scope, empty, NaN).
    {
        LlamaCppBackend be;
        const KvPrefixHintIdentity auth{p_hex, s_hex, "m1", "t1", "c1"};
        KvPrefixHintBinding binding{auth, cal_sha, pfx_sha, 256u, 1u, 1u, 1u, 1u, tokens};
        const std::vector<std::uint8_t> blob(64u, 0x7Au);
        const std::string hint = MakeCanonicalHintJson(p_hex, s_hex, cal_sha, pfx_sha, 256u, 1u, 1u, 5000u);
#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
        REQUIRE(be.AuthorizeKvPrefixHintScope(auth, cal_sha, pfx_sha, 256u, 1u, 1u, 1u, 1u, tokens));

        CHECK_FALSE(be.PublishVerifiedForegroundPrefix(binding, {}));
        CHECK_FALSE(be.PublishVerifiedForegroundPrefix(binding, blob, -1.0));
        CHECK_FALSE(be.PublishVerifiedForegroundPrefix(binding, blob, std::numeric_limits<double>::quiet_NaN()));
        auto wrong_model = binding;
        wrong_model.owner.model = "other_model";
        CHECK_FALSE(be.PublishVerifiedForegroundPrefix(wrong_model, blob));
        auto wrong_scope = binding;
        wrong_scope.owner.scope = other_scope;
        CHECK_FALSE(be.PublishVerifiedForegroundPrefix(wrong_scope, blob));
        REQUIRE(be.PublishVerifiedForegroundPrefix(binding, blob, 2.5));

        CHECK(be.ApplyKvPrefixHintJson(auth, hint) == KvPrefixHintOutcome::kAccepted);
        CHECK_FALSE(be.PublishVerifiedForegroundPrefix(binding, blob, 2.5));
#else
        (void)other_scope;
        CHECK_FALSE(be.AuthorizeKvPrefixHintScope(auth, cal_sha, pfx_sha, 256u, 1u, 1u, 1u, 1u, tokens));
        CHECK_FALSE(be.PublishVerifiedForegroundPrefix(binding, blob, 2.5));
        CHECK(be.ApplyKvPrefixHintJson(auth, hint) == KvPrefixHintOutcome::kDenied);
#endif
    }

    // 3) CoreBackend bridge `si::publish_llamacpp_verified_foreground_prefix` rejects non-LlamaCpp
    //    backend, missing model, and empty blobs cleanly.
    {
        const std::vector<std::uint8_t> blob(32u, 0x55u);
        si::LlamaCppVerifiedPrefixBinding cb{};
        cb.principal = p_hex;
        cb.scope = s_hex;
        cb.model = "m1";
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

        DummyNonLlamaBackend dummy;
        CHECK_FALSE(si::publish_llamacpp_verified_foreground_prefix(dummy, "m1", cb, blob));

        auto core = si::make_llamacpp_backend();
        REQUIRE(core != nullptr);
        CHECK_FALSE(si::publish_llamacpp_verified_foreground_prefix(*core, "", cb, blob));
        CHECK_FALSE(si::publish_llamacpp_verified_foreground_prefix(*core, "unloaded-model", cb, blob));
        CHECK_FALSE(si::publish_llamacpp_verified_foreground_prefix(*core, "unloaded-model", cb, {}));

        // Real loaded model inside LlamaCppCoreBackend: test model_id mismatch, positive authorize ->
        // publish == true, single-consumption semantics, and canonical revoke via CoreBackend virtual.
        const std::string gguf_path = WriteTinyLlamaGguf("core_fg_pub.gguf");
        const ScopedFileRemove cleanup{gguf_path};
        si::ModelLoadOptions mopts;
        mopts.model = gguf_path;
        mopts.device_id = "cpu:0";
        auto loaded = core->load_model(mopts);
        REQUIRE_MESSAGE(loaded.ok(), loaded.status().message());
        const std::string model_id = loaded.value()->descriptor().name;
        CHECK_FALSE(si::publish_llamacpp_verified_foreground_prefix(*core, "wrong-model-id", cb, blob));
        CHECK_FALSE(si::publish_llamacpp_verified_foreground_prefix(*core, model_id, cb, blob));

        cb.model = model_id;
        CHECK_FALSE(si::authorize_llamacpp_kv_prefix_hint(*core, "wrong-model-id", cb));
#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
        REQUIRE(si::authorize_llamacpp_kv_prefix_hint(*core, model_id, cb));
        REQUIRE(si::publish_llamacpp_verified_foreground_prefix(*core, model_id, cb, blob, 1.5));

        // Canonical revoke via CoreBackend virtual disarms/advances floor and rejects malformed JSON.
        const std::string bad_revoke = "{\"minimum_generation\": 2}";
        const auto bad_rev_res = core->revoke_kv_prefix_hint_json(bad_revoke);
        CHECK_FALSE(bad_rev_res.ok());
        CHECK(bad_rev_res.status().code() == si::ErrorCode::invalid_argument);
        const std::string ok_revoke =
            "{\"minimum_generation\":2,\"principal_sha256\":\"" + p_hex +
            "\",\"schema\":\"sonder.runtime.kv_prefix_revoke/1\",\"scope_sha256\":\"" + s_hex + "\"}";
        const auto ok_rev_res = core->revoke_kv_prefix_hint_json(ok_revoke);
        REQUIRE(ok_rev_res.ok());
        CHECK(ok_rev_res.value());
        // Replay with stale generation 1 fails closed after floor advanced to 2.
        CHECK_FALSE(si::publish_llamacpp_verified_foreground_prefix(*core, model_id, cb, blob, 1.5));
        const std::string stale_revoke =
            "{\"minimum_generation\":1,\"principal_sha256\":\"" + p_hex +
            "\",\"schema\":\"sonder.runtime.kv_prefix_revoke/1\",\"scope_sha256\":\"" + s_hex + "\"}";
        const auto stale_rev_res = core->revoke_kv_prefix_hint_json(stale_revoke);
        REQUIRE(stale_rev_res.ok());
        CHECK_FALSE(stale_rev_res.value());
#else
        CHECK_FALSE(si::authorize_llamacpp_kv_prefix_hint(*core, model_id, cb));
        CHECK_FALSE(si::publish_llamacpp_verified_foreground_prefix(*core, model_id, cb, blob, 1.5));
#endif
        loaded.value().reset();
    }
}

TEST_CASE("wave15p Group A: per-slot speculative observation windows isolated across ShiftSlot") {
    // Pure SpeculativeVerifier multi-slot isolation check.
    {
        si::SpeculativeVerifier sv;
        sv.configure_slot_windows(2u);
        const std::array<double, 2> p0{1.0, 0.0};
        const std::array<double, 2> q0{0.0, 1.0};  // TV=1.0, exp_acc=0.0
        const std::array<double, 2> p1{0.7, 0.3};
        const std::array<double, 2> q1{0.7, 0.3};  // TV=0.0, exp_acc=1.0

        CHECK_FALSE(sv.observe_slot_proposal_distribution(2u, p0, q0, 0));  // out-of-range
        REQUIRE(sv.observe_slot_proposal_distribution(0u, p0, q0, 0));
        REQUIRE(sv.observe_slot_proposal_distribution(1u, p1, q1, 1));
        const auto both = sv.distribution_diagnostics();
        CHECK(both.sample_count == 2u);
        CHECK(both.mean_tv_distance == doctest::Approx(0.5).epsilon(1e-9));
        CHECK(both.mean_expected_acceptance == doctest::Approx(0.5).epsilon(1e-9));
        CHECK(both.observed_accept_rate == doctest::Approx(0.5).epsilon(1e-9));
        CHECK(both.finite);

        sv.reset_slot_distribution_observations(0u);
        const auto only1 = sv.distribution_diagnostics();
        CHECK(only1.sample_count == 1u);
        CHECK(only1.mean_tv_distance == doctest::Approx(0.0).epsilon(1e-9));
        CHECK(only1.mean_expected_acceptance == doctest::Approx(1.0).epsilon(1e-9));
        CHECK(only1.observed_accept_rate == doctest::Approx(1.0).epsilon(1e-9));
        CHECK(only1.finite);

        sv.reset_distribution_observations();
        const auto none = sv.distribution_diagnostics();
        CHECK(none.sample_count == 0u);
        CHECK(none.finite);
    }

    // Live 2-slot LlamaCppBackend ShiftSlot(0, ...) preserves slot 1 window.
    {
        const std::string gguf_path = WriteTinyLlamaGguf("shift_slot_iso.gguf");
        const ScopedFileRemove cleanup{gguf_path};

        LlamaCppBackend be;
        LoadOptions opts;
        opts.model_path = gguf_path;
        opts.n_ctx = 64;
        opts.n_batch = 16;
        opts.n_slots = 2;
        opts.n_gpu_layers = 0;
        opts.use_mmap = false;
        opts.kv_unified = true;
        opts.prefix_cache = true;
        REQUIRE_MESSAGE(be.Load(opts).ok(), "failed to load tiny 2-slot llama");

        // Populate slot 0 KV cache with a short generation so ShiftSlot(0, 1, 1) succeeds.
        GenerateRequest req;
        req.prompt = {1, 2, 3, 4, 5};
        req.max_new_tokens = 2;
        req.sampling.temperature = 0.0F;
        req.session_key = "slot0-iso";
        const auto gr = be.Generate(req, [](const TokenEvent&) { return true; });
        REQUIRE_MESSAGE(gr.status.ok(), gr.status.message);

        const std::array<double, 2> p0{0.9, 0.1};
        const std::array<double, 2> q0{0.1, 0.9};  // TV=0.8, exp_acc=0.2
        const std::array<double, 2> p1{0.6, 0.4};
        const std::array<double, 2> q1{0.4, 0.6};  // TV=0.2, exp_acc=0.8
        REQUIRE(be.ObserveSlotSpeculativeDistribution(0, p0, q0, 0));
        REQUIRE(be.ObserveSlotSpeculativeDistribution(1, p1, q1, 1));
        CHECK_FALSE(be.ObserveSlotSpeculativeDistribution(-1, p0, q0, 0));
        CHECK_FALSE(be.ObserveSlotSpeculativeDistribution(2, p0, q0, 0));

        const auto before_shift = be.GetSpeculativeDistributionDiagnostics();
        CHECK(before_shift.sample_count == 2u);
        CHECK(before_shift.mean_tv_distance == doctest::Approx(0.5).epsilon(1e-9));
        CHECK(before_shift.mean_expected_acceptance == doctest::Approx(0.5).epsilon(1e-9));
        CHECK(before_shift.observed_accept_rate == doctest::Approx(0.5).epsilon(1e-9));

        const Status shift_st = be.ShiftSlot(0, 1, 1);
        REQUIRE_MESSAGE(shift_st.ok(), shift_st.message);

        const auto after_shift = be.GetSpeculativeDistributionDiagnostics();
        CHECK(after_shift.sample_count == 1u);
        CHECK(after_shift.mean_tv_distance == doctest::Approx(0.2).epsilon(1e-9));
        CHECK(after_shift.mean_expected_acceptance == doctest::Approx(0.8).epsilon(1e-9));
        CHECK(after_shift.observed_accept_rate == doctest::Approx(1.0).epsilon(1e-9));
        CHECK(after_shift.finite);

        be.ResetSpeculativeDistributionWindow();
        const auto after_reset = be.GetSpeculativeDistributionDiagnostics();
        CHECK(after_reset.sample_count == 0u);
        CHECK(after_reset.finite);

        be.Unload();
    }
}

TEST_CASE("wave15p Group B: greedy_fixed_b3_plus separation, conservation identity & Load() metadata reset") {
#if defined(SONDER_WAVE15K)
    const std::string gguf_path = WriteTinyLlamaGguf("lazy_meta_reset.gguf");
    const ScopedFileRemove cleanup{gguf_path};

    LlamaCppBackend be;
    be.SetWave15nLazyTree2Enabled(true);

    // 1) Greedy fixed-budget B=3 and B=4 increment greedy_fixed_b3_plus, NOT preview_evals.
    Wave15nLazyEvalRequest req{};
    const std::int32_t hist[] = {10, 20};
    req.history = hist;
    req.uni_decile = 5;
    req.bi_decile = 0;  // bucket(hist, 5, 0) = 5 + 22 = 27
    req.temperature = 0.0F;
    req.head_batch_costs = {100.0, 110.0, 115.0, 120.0};
    req.preview_cost = 5.0;
    req.root_cut = 0.2;
    req.child_cut = 0.5;
    req.survival_pairs.fill(0.0F);
    req.schema = "cplm_tree2_lazy_pregate_v1";
    req.sha256 = std::string(64u, 'a');
    req.has_greedy_fixed_budget = true;
    req.greedy_dynamic_opt_in = false;
    req.greedy_fixed_budget = 3;

    bool preview_called = false;
    const auto r_b3 = be.EvaluateWave15nLazyTree2(
        req, nullptr, [&](Wave15nLazyDraft&) { preview_called = true; });
    CHECK(r_b3.used_lazy_policy);
    CHECK(r_b3.selected_budget == 3);
    CHECK_FALSE(preview_called);
    auto d1 = be.GetTree2LazyDiagnostics();
    CHECK(d1.calls == 1u);
    CHECK(d1.greedy_fixed_b3_plus == 1u);
    CHECK(d1.preview_evals == 0u);
    CHECK(d1.schema == "cplm_tree2_lazy_pregate_v1");
    CHECK(d1.sha256 == std::string(64u, 'a'));

    // Also test B=4 greedy fixed.
    req.greedy_fixed_budget = 4;
    const auto r_b4 = be.EvaluateWave15nLazyTree2(
        req, nullptr, [&](Wave15nLazyDraft&) { preview_called = true; });
    CHECK(r_b4.selected_budget == 4);
    CHECK_FALSE(preview_called);

    // 2) Dynamic Action::preview increments preview_evals, NOT greedy_fixed_b3_plus.
    req.has_greedy_fixed_budget = false;
    req.greedy_dynamic_opt_in = true;
    req.survival_pairs[27u * 2u + 0u] = 0.9F;
    req.survival_pairs[27u * 2u + 1u] = 0.8F;
    const auto r_dyn = be.EvaluateWave15nLazyTree2(
        req,
        [](Wave15nLazyDraft& d) {
            d.primary = 3;
            d.sibling = 7;
            d.first_weight = 0.7;
            d.second_weight = 0.2;
        },
        [&](Wave15nLazyDraft& d) {
            preview_called = true;
            d.child = 9;
            d.prob_primary = 0.8;
            d.prob_sibling = 0.15;
            d.prob_child_given_primary = 0.9;
        });
    CHECK(preview_called);
    CHECK(r_dyn.selected_budget >= 2);

    // Exact conservation identity across ordinary/root/preview/greedy_fixed_b3_plus/fallback.
    const auto d = be.GetTree2LazyDiagnostics();
    CHECK(d.calls == 3u);
    CHECK(d.ordinary_b1 == 0u);
    CHECK(d.root_b2 == 0u);
    CHECK(d.preview_evals == 1u);
    CHECK(d.greedy_fixed_b3_plus == 2u);
    CHECK(d.fallback_uncalibrated == 0u);
    CHECK(d.calls == d.ordinary_b1 + d.root_b2 + d.preview_evals + d.greedy_fixed_b3_plus + d.fallback_uncalibrated);

    // JSON serializer emits greedy_fixed_b3_plus.
    const std::string j = ld::BuildCplmTree2LazyDiagnosticsJsonForTest(
        true, true, d.schema, d.sha256,
        d.calls, d.ordinary_b1, d.root_b2, d.preview_evals, d.fallback_uncalibrated, d.greedy_fixed_b3_plus);
    auto parsed = si::json::parse(j);
    REQUIRE(parsed.ok());
    const auto* lz = parsed.value().as_object().find("lazy_tree2");
    REQUIRE(lz != nullptr);
    const auto* gf = lz->as_object().find("greedy_fixed_b3_plus");
    REQUIRE(gf != nullptr);
    CHECK(gf->as_int() == 2);

    // 3) Second Load() without lazy pregate clears tree2_lazy_schema / tree2_lazy_sha256 & active=false.
    LoadOptions opts;
    opts.model_path = gguf_path;
    opts.n_ctx = 64;
    opts.n_batch = 16;
    opts.n_gpu_layers = 0;
    opts.use_mmap = false;
    opts.enable_wave15n_lazy_tree2 = true;
    REQUIRE_MESSAGE(be.Load(opts).ok(), "failed to reload tiny llama without lazy pregate");
    const auto after_load = be.GetTree2LazyDiagnostics();
    CHECK_FALSE(after_load.active);
    CHECK(after_load.calls == 0u);
    CHECK(after_load.greedy_fixed_b3_plus == 0u);
    CHECK(after_load.schema.empty());
    CHECK(after_load.sha256.empty());
    const auto info = be.GetModelInfo();
    CHECK_FALSE(info.cplm_tree2_lazy_active);
    CHECK(info.cplm_tree2_lazy_schema.empty());
    CHECK(info.cplm_tree2_lazy_sha256.empty());
    be.Unload();
#endif
}

TEST_CASE("wave15p Group C: all 4 Wave-12 SI AST orphans via real production callers") {
    // Orphan #1: KvPrefixHintReceiver::Tick expires TTL hints and flags linked L2 revokes.
    {
        std::uint64_t fake_now = 100u;
        kv_hint::KvPrefixHintReceiver rx(
            1024u * 1024u, [&fake_now]() noexcept { return fake_now; });
        const std::string p_hex(64u, '1');
        const std::string s_hex(64u, '2');
        const std::string cal_sha(64u, '3');
        const std::string pfx_sha(64u, '4');
        const kv_hint::Identity auth{p_hex, s_hex, "m1", "t1", "c1"};
        const std::vector<Token> toks{10, 11, 12, 13};
        kv_hint::Binding b{auth, cal_sha, pfx_sha, 128u, 1u, 1u, 1u, 1u, toks};
        REQUIRE(rx.Authorize(b));
        REQUIRE(rx.RegisterResidentFromL2(toks, "sess-1", s_hex, 128u));
        const std::string hint = MakeCanonicalHintJson(p_hex, s_hex, cal_sha, pfx_sha, 128u, 1u, 1u, 50u);
        kv_hint::LinkedHintTarget linked;
        CHECK(rx.ApplyKvPrefixHintJson(auth, hint, &linked) == kv_hint::Result::accepted);
        CHECK(linked.session_key == "sess-1");

        // Advance clock past TTL and invoke Tick(); must expire L1 lease and queue L2 revoke.
        fake_now = 200u;
        REQUIRE(rx.Tick());
        const auto insp = rx.Inspect(auth);
        REQUIRE(insp.has_value());
        CHECK_FALSE(insp->soft_lease_active);
        kv_hint::LinkedHintTarget rev;
        REQUIRE(rx.PopPendingL2Revoke(rev));
        CHECK(rev.session_key == "sess-1");
        CHECK(rev.cache_scope == s_hex);
        CHECK(rev.ttl_ms == 0u);

        // Also exercise the real LlamaCppBackend::TickKvPrefixHints() caller with a short real TTL.
        LlamaCppBackend be;
        const KvPrefixHintIdentity be_auth{p_hex, s_hex, "m1", "t1", "c1"};
        const KvPrefixHintBinding be_b{be_auth, cal_sha, pfx_sha, 128u, 1u, 1u, 1u, 1u, toks};
        const std::vector<std::uint8_t> blob(64u, 0x33u);
        const std::string short_hint = MakeCanonicalHintJson(p_hex, s_hex, cal_sha, pfx_sha, 128u, 1u, 1u, 10u);
#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
        REQUIRE(be.AuthorizeKvPrefixHintScope(be_auth, cal_sha, pfx_sha, 128u, 1u, 1u, 1u, 1u, toks));
        REQUIRE(be.PublishVerifiedForegroundPrefix(be_b, blob, 1.0));
        CHECK(be.ApplyKvPrefixHintJson(be_auth, short_hint) == KvPrefixHintOutcome::kAccepted);
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
        CHECK(be.TickKvPrefixHints());
#else
        CHECK_FALSE(be.AuthorizeKvPrefixHintScope(be_auth, cal_sha, pfx_sha, 128u, 1u, 1u, 1u, 1u, toks));
        CHECK_FALSE(be.PublishVerifiedForegroundPrefix(be_b, blob, 1.0));
        CHECK(be.ApplyKvPrefixHintJson(be_auth, short_hint) == KvPrefixHintOutcome::kDenied);
        CHECK_FALSE(be.TickKvPrefixHints());
#endif
    }

    // Orphan #2: SuffixMatcher::ResetAll clears cross-request session_ring_ + ResetSuffixMatcher caller.
    {
        SuffixMatcher sm(256u, 256u);
        const std::vector<Token> seq{1, 2, 3, 4, 5, 6, 7};
        sm.BeginRequest(seq);
        sm.EndRequest();
        CHECK(sm.session_ring_size() > 0u);
        const std::vector<Token> query{1, 2, 3, 4};
        CHECK_FALSE(sm.Draft(query, 4u).draft.empty());
        sm.ResetAll();
        CHECK(sm.session_ring_size() == 0u);
        CHECK(sm.active_size() == 0u);
        CHECK(sm.Draft(query, 4u).draft.empty());

        // Real production caller on LlamaCppBackend: unloaded no-op + single-slot loaded ResetSuffixMatcher()
        // verifying zero pending_exclusive_count underflow so subsequent non-exclusive Generate() succeeds.
        LlamaCppBackend be;
        be.ResetSuffixMatcher();
        const std::string gguf_path = WriteTinyLlamaGguf("reset_suffix_single.gguf");
        const ScopedFileRemove cleanup{gguf_path};
        LoadOptions opts;
        opts.model_path = gguf_path;
        opts.n_ctx = 64;
        opts.n_batch = 16;
        opts.n_slots = 1;
        opts.n_gpu_layers = 0;
        opts.use_mmap = false;
        opts.spec_type = "suffix";
        REQUIRE_MESSAGE(be.Load(opts).ok(), "failed to load single-slot suffix backend");
        GenerateRequest req;
        req.prompt = {1, 2, 3, 4, 5};
        req.max_new_tokens = 2;
        req.sampling.temperature = 0.0F;
        REQUIRE_MESSAGE(be.Generate(req, [](const TokenEvent&) { return true; }).status.ok(), "first generate failed");
        be.ResetSuffixMatcher();
        REQUIRE_MESSAGE(be.Generate(req, [](const TokenEvent&) { return true; }).status.ok(), "post-reset generate failed");
        be.Unload();
    }

    // Orphan #3: TreeDriver::ReservePromotion overflow/limit refusal & valid pre-stage resize.
    {
        tree_spec::TreeDriver drv(16u);
        CHECK_FALSE(drv.PrepareWithPromotionReserve(0u, 10u, 1024u));
        CHECK_FALSE(drv.PrepareWithPromotionReserve(100u, 0u, 1024u));
        CHECK_FALSE(drv.PrepareWithPromotionReserve(2000u, 10u, 1024u));
        // Overflow/limit check: current=1000, base=1, limit=1024 => per_row=1000, (K+1)*per_row > 24.
        CHECK_FALSE(drv.PrepareWithPromotionReserve(1000u, 1u, 1024u));
        // Valid resize.
        REQUIRE(drv.PrepareWithPromotionReserve(100u, 10u, 4096u));
        CHECK(drv.promotion.size() >= 100u + (tree_spec::K + 1u) * 10u);
    }

    // Orphan #4: TreeDriver::CompactWinner fail-closed guards & no-op pass-through on non-switched plan.
    {
        tree_spec::TreeDriver drv(16u);
        tree_spec::Plan plan{};
        tree_spec::Result res{};
        CHECK_FALSE(drv.FinalizeCollapsedWinner(nullptr, plan, res));

        // Create a real tiny CPU llama_context to exercise CompactWinner with non-null ctx.
        const std::string gguf_path = WriteTinyLlamaGguf("tree_compact_winner.gguf");
        const ScopedFileRemove cleanup{gguf_path};
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        mp.load_mode = LLAMA_LOAD_MODE_NONE;
        llama_model* model = llama_model_load_from_file(gguf_path.c_str(), mp);
        REQUIRE(model != nullptr);
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 64u;
        cp.n_batch = 16u;
        cp.n_seq_max = 2u;
        llama_context* ctx = llama_init_from_model(model, cp);
        REQUIRE(ctx != nullptr);

        // Uncommitted / !ok refused fail-closed.
        CHECK_FALSE(drv.FinalizeCollapsedWinner(ctx, plan, res));
        plan.phase = tree_spec::Phase::committed;
        res.ok = true;
        res.switched = false;
        CHECK(drv.FinalizeCollapsedWinner(ctx, plan, res));

        // Switched with empty promotion buffer fails closed (does not read past buffer).
        res.switched = true;
        plan.main_id = 0;
        plan.base = 0;
        res.consumed = 1;
        CHECK_FALSE(drv.FinalizeCollapsedWinner(ctx, plan, res));

        // Decode 2 tokens via non-deprecated llama_batch_ext API, reserve promotion buffer, then compact.
        llama_batch_ext* batch = llama_batch_ext_init(ctx);
        REQUIRE(batch != nullptr);
        const std::int32_t i0 = llama_batch_ext_add_token(batch, 0, 1);
        const std::int32_t i1 = llama_batch_ext_add_token(batch, 0, 2);
        REQUIRE(i0 >= 0);
        REQUIRE(i1 >= 0);
        const llama_pos p0 = 0;
        const llama_pos p1 = 1;
        REQUIRE(llama_batch_ext_set_pos(batch, i0, &p0));
        REQUIRE(llama_batch_ext_set_pos(batch, i1, &p1));
        REQUIRE(llama_batch_ext_set_output_logits(batch, i1, true));
        REQUIRE(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0);
        llama_batch_ext_free(batch);

        const std::size_t sz = llama_state_seq_get_size(ctx, 0);
        REQUIRE(sz > 0u);
        REQUIRE(drv.PrepareWithPromotionReserve(sz, 2u, 16u * 1024u * 1024u));
        plan.base = 1;
        res.consumed = 1;
        CHECK(drv.FinalizeCollapsedWinner(ctx, plan, res));

        llama_free(ctx);
        llama_model_free(model);
    }
}
