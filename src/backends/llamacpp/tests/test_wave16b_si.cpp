// Wave-16B CTest verification suite covering:
//   1) Defensive BatchPlannerDiagnostics reset inside LlamaCppBackend::Load()
//      (reloading clears stale estimator & speculation counters just like Unload()).
//   2) All 4 newly wired Wave-24 zero-caller C++ AST orphans in src/:
//        - SpeculationTransitionState::permanently_disabled()
//        - SpeculationTransitionState::low_concurrency_steps()
//        - SpeculationTransitionState::reactivation_count()
//        - SpeculationTransitionState::last_suspend_reason()
//      including state transitions, saturating uint64 aggregation in
//      AggregateModelBackendStats, max watermark semantics for
//      spec_max_low_concurrency_steps, and non-zero preservation of
//      spec_last_suspend_reason.

#include <doctest/doctest.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <limits>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

#include "sonder/backends/llamacpp/llamacpp_backend.h"
#include "speculation_transition.hpp"

namespace {

using namespace sonder::backends::llamacpp;
namespace si = sonder::inference;

std::string PathToUtf8(const std::filesystem::path& p) {
    const std::u8string u = p.u8string();
    return std::string(reinterpret_cast<const char*>(u.data()), u.size());
}

class TempDir {
public:
    TempDir() {
        static std::atomic<std::uint64_t> seq{0};
#if defined(_WIN32)
        const auto pid = static_cast<std::uint64_t>(_getpid());
#else
        const auto pid = static_cast<std::uint64_t>(getpid());
#endif
        const auto base = std::filesystem::temp_directory_path();
        for (int attempt = 0; attempt < 1024; ++attempt) {
            const auto ticks = static_cast<std::uint64_t>(
                std::chrono::steady_clock::now().time_since_epoch().count());
            const auto candidate =
                base / ("sonder-w16b-" + std::to_string(pid) + "-" +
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

void PushU32(std::vector<std::uint8_t>& b, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFu));
}
void PushI32(std::vector<std::uint8_t>& b, std::int32_t v) { PushU32(b, static_cast<std::uint32_t>(v)); }
void PushU64(std::vector<std::uint8_t>& b, std::uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFu));
}
void PushF32(std::vector<std::uint8_t>& b, float v) {
    std::uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    PushU32(b, u);
}
void PushStr(std::vector<std::uint8_t>& b, std::string_view s) {
    PushU64(b, static_cast<std::uint64_t>(s.size()));
    b.insert(b.end(), s.begin(), s.end());
}
void KvU32(std::vector<std::uint8_t>& b, std::string_view k, std::uint32_t v) {
    PushStr(b, k);
    PushU32(b, 4u);
    PushU32(b, v);
}
void KvF32(std::vector<std::uint8_t>& b, std::string_view k, float v) {
    PushStr(b, k);
    PushU32(b, 6u);
    PushF32(b, v);
}
void KvStr(std::vector<std::uint8_t>& b, std::string_view k, std::string_view v) {
    PushStr(b, k);
    PushU32(b, 8u);
    PushStr(b, v);
}
void KvStrArr(std::vector<std::uint8_t>& b, std::string_view k, const std::vector<std::string>& vals) {
    PushStr(b, k);
    PushU32(b, 9u);
    PushU32(b, 8u);
    PushU64(b, static_cast<std::uint64_t>(vals.size()));
    for (const auto& s : vals) PushStr(b, s);
}
void KvF32Arr(std::vector<std::uint8_t>& b, std::string_view k, const std::vector<float>& vals) {
    PushStr(b, k);
    PushU32(b, 9u);
    PushU32(b, 6u);
    PushU64(b, static_cast<std::uint64_t>(vals.size()));
    for (float v : vals) PushF32(b, v);
}
void KvI32Arr(std::vector<std::uint8_t>& b, std::string_view k, const std::vector<std::int32_t>& vals) {
    PushStr(b, k);
    PushU32(b, 9u);
    PushU32(b, 5u);
    PushU64(b, static_cast<std::uint64_t>(vals.size()));
    for (std::int32_t v : vals) PushI32(b, v);
}

struct TensorSpec {
    std::string name;
    std::vector<std::uint64_t> shape;
};

std::filesystem::path WriteSyntheticLlamaGguf(const TempDir& dir, const std::string& filename) {
    constexpr std::uint64_t kAlign = 32u;
    constexpr std::uint64_t kDim = 64u;
    constexpr std::uint64_t kFf = 128u;
    constexpr std::uint64_t kVocab = 320u;

    std::vector<std::string> tokens;
    std::vector<std::int32_t> types;
    tokens.reserve(kVocab);
    types.reserve(kVocab);
    std::vector<float> scores(kVocab, 0.0f);
    tokens.push_back("<unk>");
    types.push_back(2);
    tokens.push_back("<s>");
    types.push_back(3);
    tokens.push_back("</s>");
    types.push_back(3);
    for (std::uint64_t i = 3; i < kVocab; ++i) {
        tokens.push_back("tok" + std::to_string(i));
        types.push_back(1);
    }

    const std::vector<TensorSpec> tensors = {
        {"token_embd.weight", {kDim, kVocab}},
        {"blk.0.attn_norm.weight", {kDim}},
        {"blk.0.attn_q.weight", {kDim, kDim}},
        {"blk.0.attn_k.weight", {kDim, kDim}},
        {"blk.0.attn_v.weight", {kDim, kDim}},
        {"blk.0.attn_output.weight", {kDim, kDim}},
        {"blk.0.ffn_norm.weight", {kDim}},
        {"blk.0.ffn_gate.weight", {kDim, kFf}},
        {"blk.0.ffn_up.weight", {kDim, kFf}},
        {"blk.0.ffn_down.weight", {kFf, kDim}},
        {"output_norm.weight", {kDim}},
        {"output.weight", {kDim, kVocab}},
    };

    std::vector<std::uint8_t> buf;
    buf.reserve(512u * 1024u);
    buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
    PushU32(buf, 3u);
    PushU64(buf, static_cast<std::uint64_t>(tensors.size()));
    PushU64(buf, 17u);

    KvStr(buf, "general.architecture", "llama");
    KvStr(buf, "general.name", "wave16b-tiny-llama");
    KvU32(buf, "llama.context_length", 128u);
    KvU32(buf, "llama.embedding_length", static_cast<std::uint32_t>(kDim));
    KvU32(buf, "llama.block_count", 1u);
    KvU32(buf, "llama.feed_forward_length", static_cast<std::uint32_t>(kFf));
    KvU32(buf, "llama.attention.head_count", 4u);
    KvU32(buf, "llama.attention.head_count_kv", 4u);
    KvF32(buf, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    KvF32(buf, "llama.rope.freq_base", 10000.0f);
    KvU32(buf, "general.file_type", 0u);
    KvStr(buf, "tokenizer.ggml.model", "llama");
    KvStrArr(buf, "tokenizer.ggml.tokens", tokens);
    KvF32Arr(buf, "tokenizer.ggml.scores", scores);
    KvI32Arr(buf, "tokenizer.ggml.token_type", types);
    KvU32(buf, "tokenizer.ggml.bos_token_id", 1u);
    KvU32(buf, "tokenizer.ggml.eos_token_id", 2u);

    std::uint64_t offset = 0u;
    std::vector<std::uint64_t> counts;
    counts.reserve(tensors.size());
    for (const auto& t : tensors) {
        std::uint64_t n = 1u;
        for (const std::uint64_t d : t.shape) n *= d;
        counts.push_back(n);
        PushStr(buf, t.name);
        PushU32(buf, static_cast<std::uint32_t>(t.shape.size()));
        for (const std::uint64_t d : t.shape) PushU64(buf, d);
        PushU32(buf, 0u);
        PushU64(buf, offset);
        const std::uint64_t bytes = n * sizeof(float);
        offset += (bytes + kAlign - 1u) & ~(kAlign - 1u);
    }

    while ((buf.size() % kAlign) != 0u) buf.push_back(0u);

    for (std::size_t ti = 0; ti < tensors.size(); ++ti) {
        const std::uint64_t n = counts[ti];
        const bool is_norm = tensors[ti].name.find("norm") != std::string::npos;
        for (std::uint64_t i = 0; i < n; ++i) {
            const float val = is_norm ? 1.0f : (static_cast<float>(static_cast<int>((i + ti * 7u) % 13u) - 6) * 0.01f);
            PushF32(buf, val);
        }
        while ((buf.size() % kAlign) != 0u) buf.push_back(0u);
    }

    const std::filesystem::path out = dir.file(filename);
    std::ofstream ofs(out, std::ios::binary | std::ios::trunc);
    REQUIRE(ofs.is_open());
    ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    REQUIRE(ofs.good());
    return out;
}

}  // namespace

TEST_CASE("wave16b: wired Wave-24 SlotSpecState orphans and saturating BatchPlannerDiagnostics aggregation") {
    // 1. Unsupported architecture sets permanently_disabled() and last_suspend_reason().
    {
        SpeculationTransitionState tr;
        SlotSpecCapability cap{};
        cap.architecture = si::ModelArchitecture::recurrent;
        cap.configured_mode = SlotSpecMode::kSuffix;
        cap.configured_draft_max = 4;
        tr.Configure(cap);
        CHECK(tr.permanently_disabled());
        CHECK(tr.last_suspend_reason() == SpecSuspendReason::kArchitectureUnsupported);
        CHECK(tr.low_concurrency_steps() == 0u);
        CHECK(tr.reactivation_count() == 0u);
    }

    // 2. Suspend -> low_concurrency_steps cooldown -> disruption reset -> reactivation_count & reason clear.
    {
        SpeculationTransitionState tr;
        SlotSpecCapability cap{};
        cap.architecture = si::ModelArchitecture::attention_only;
        cap.configured_mode = SlotSpecMode::kSuffix;
        cap.configured_draft_max = 4;
        tr.Configure(cap);
        CHECK_FALSE(tr.permanently_disabled());
        CHECK(tr.last_suspend_reason() == SpecSuspendReason::kNone);
        CHECK(tr.reactivation_count() == 0u);

        tr.SuspendForBatch(SpecSuspendReason::kMultiRequestBatch);
        CHECK(tr.last_suspend_reason() == SpecSuspendReason::kMultiRequestBatch);
        CHECK(tr.low_concurrency_steps() == 0u);

        SpeculationReactivationPolicy policy{};
        policy.cooldown_steps = 2u;
        SpeculationReactivationInput in{};
        in.active_count = 1u;
        in.pending_count = 0u;
        in.in_decode_phase = true;
        in.slot_valid = true;
        in.remaining_max_tokens = 32;
        in.remaining_ctx_tokens = 64;
        in.target_pos = 8;
        in.committed_history_len = 8u;
        in.history_matches_target_pos = true;

        const auto step1 = tr.EvaluateSingleRequestStep(in, policy);
        CHECK_FALSE(step1.should_reactivate);
        CHECK(tr.low_concurrency_steps() == 1u);

        tr.NoteConcurrencyDisruption(SpecSuspendReason::kPendingRequest);
        CHECK(tr.low_concurrency_steps() == 0u);
        CHECK(tr.last_suspend_reason() == SpecSuspendReason::kPendingRequest);

        const auto step2 = tr.EvaluateSingleRequestStep(in, policy);
        CHECK_FALSE(step2.should_reactivate);
        CHECK(tr.low_concurrency_steps() == 1u);

        const auto step3 = tr.EvaluateSingleRequestStep(in, policy);
        REQUIRE(step3.should_reactivate);
        tr.CommitReactivation(step3);
        CHECK(tr.reactivation_count() == 1u);
        CHECK(tr.low_concurrency_steps() == 0u);
        CHECK(tr.last_suspend_reason() == SpecSuspendReason::kNone);

        tr.MarkSlotInvalidated();
        CHECK(tr.permanently_disabled());
        CHECK(tr.last_suspend_reason() == SpecSuspendReason::kSlotInvalidated);
    }

    // 3. Saturating uint64 accumulation + max watermark + non-zero reason preservation.
    {
        ModelBackendStatsSnapshot s1{};
        s1.batch_planner.spec_batch_suspends = std::numeric_limits<std::uint64_t>::max() - 1u;
        s1.batch_planner.spec_permanently_disabled_slots = std::numeric_limits<std::uint64_t>::max() - 2u;
        s1.batch_planner.spec_reactivations = std::numeric_limits<std::uint64_t>::max() - 3u;
        s1.batch_planner.spec_max_low_concurrency_steps = 7u;
        s1.batch_planner.spec_last_suspend_reason = static_cast<std::uint8_t>(SpecSuspendReason::kMultiRequestBatch);

        ModelBackendStatsSnapshot s2{};
        s2.batch_planner.spec_batch_suspends = 10u;
        s2.batch_planner.spec_permanently_disabled_slots = 10u;
        s2.batch_planner.spec_reactivations = 10u;
        s2.batch_planner.spec_max_low_concurrency_steps = 3u;
        s2.batch_planner.spec_last_suspend_reason = static_cast<std::uint8_t>(SpecSuspendReason::kNone);

        const std::array<ModelBackendStatsSnapshot, 2> snaps{s1, s2};
        const ModelBackendStatsSnapshot agg = AggregateModelBackendStats(snaps);
        CHECK(agg.batch_planner.spec_batch_suspends == std::numeric_limits<std::uint64_t>::max());
        CHECK(agg.batch_planner.spec_permanently_disabled_slots == std::numeric_limits<std::uint64_t>::max());
        CHECK(agg.batch_planner.spec_reactivations == std::numeric_limits<std::uint64_t>::max());
        CHECK(agg.batch_planner.spec_max_low_concurrency_steps == 7u);
        CHECK(agg.batch_planner.spec_last_suspend_reason ==
              static_cast<std::uint8_t>(SpecSuspendReason::kMultiRequestBatch));

        ModelBackendStatsSnapshot s3{};
        s3.batch_planner.spec_max_low_concurrency_steps = 12u;
        s3.batch_planner.spec_last_suspend_reason = static_cast<std::uint8_t>(SpecSuspendReason::kSlotInvalidated);
        const std::array<ModelBackendStatsSnapshot, 2> snaps2{agg, s3};
        const ModelBackendStatsSnapshot agg2 = AggregateModelBackendStats(snaps2);
        CHECK(agg2.batch_planner.spec_max_low_concurrency_steps == 12u);
        CHECK(agg2.batch_planner.spec_last_suspend_reason ==
              static_cast<std::uint8_t>(SpecSuspendReason::kSlotInvalidated));
    }
}

TEST_CASE("wave16b: LlamaCppBackend::Load resets stale BatchPlannerDiagnostics on reload and Unload") {
    TempDir tmp;
    const std::string gguf_path = PathToUtf8(WriteSyntheticLlamaGguf(tmp, "wave16b-reload.gguf"));

    LlamaCppBackend be;
    LoadOptions opts{};
    opts.model_path = gguf_path;
    opts.vocab_only = false;
    opts.use_mmap = false;
    opts.n_ctx = 128;
    opts.n_batch = 32;
    opts.n_slots = 2;
    opts.n_gpu_layers = 0;
    opts.n_threads = 2;
    REQUIRE_MESSAGE(be.Load(opts).ok(), "Initial Load failed");

    GenerateRequest req{};
    req.prompt = {1, 3, 4, 5};
    req.max_new_tokens = 4;
    req.sampling.temperature = 0.0F;
    const GenerateResult res = be.Generate(req, [](const TokenEvent&) { return true; });
    REQUIRE_MESSAGE(res.status.ok(), res.status.message);

    const BatchPlannerDiagnostics before_reload = be.GetBatchPlannerDiagnostics();
    CHECK(before_reload.estimator_total_samples >= 2u);
    // Plain non-speculative request (kNone) MUST NOT falsely count as permanently disabled.
    CHECK(before_reload.spec_permanently_disabled_slots == 0u);

    // Reloading directly (without an intervening caller Unload()) must reset batch_planner_diag cleanly.
    REQUIRE_MESSAGE(be.Load(opts).ok(), "Reload failed");
    const BatchPlannerDiagnostics after_reload = be.GetBatchPlannerDiagnostics();
    CHECK(after_reload.planned_steps == 0u);
    CHECK(after_reload.observed_steps == 0u);
    CHECK(after_reload.estimator_total_samples == 0u);
    CHECK(after_reload.estimator_base_ms == 0.0);
    CHECK(after_reload.estimator_ms_per_decode_token == 0.0);
    CHECK(after_reload.estimator_ms_per_kv_ktoken == 0.0);
    CHECK(after_reload.spec_batch_suspends == 0u);
    CHECK(after_reload.spec_permanently_disabled_slots == 0u);
    CHECK(after_reload.spec_max_low_concurrency_steps == 0u);
    CHECK(after_reload.spec_reactivations == 0u);
    CHECK(after_reload.spec_last_suspend_reason == 0u);

    be.Unload();
    const BatchPlannerDiagnostics after_unload = be.GetBatchPlannerDiagnostics();
    CHECK(after_unload.estimator_total_samples == 0u);
    CHECK(after_unload.spec_batch_suspends == 0u);
    CHECK(after_unload.spec_permanently_disabled_slots == 0u);
    CHECK(after_unload.spec_max_low_concurrency_steps == 0u);
    CHECK(after_unload.spec_reactivations == 0u);
    CHECK(after_unload.spec_last_suspend_reason == 0u);
}

TEST_CASE("wave16b: BatchWorkerLoop multi-slot ngram populates Wave-24 diagnostics and Load resets them") {
    TempDir tmp;
    const std::string gguf_path = PathToUtf8(WriteSyntheticLlamaGguf(tmp, "wave16b-ngram.gguf"));

    LoadOptions opts{};
    opts.model_path = gguf_path;
    opts.vocab_only = false;
    opts.use_mmap = false;
    opts.n_ctx = 128;
    opts.n_batch = 32;
    opts.n_ubatch = 32;
    opts.n_slots = 2;
    opts.n_gpu_layers = 0;
    opts.n_threads = 2;
    opts.spec_type = "ngram";
    opts.spec_draft_max = 4;
    opts.spec_reactivation_cooldown_steps = 2;
    opts.prefix_cache = false;
    opts.startup_smoke_test = false;

    LlamaCppBackend be;
    REQUIRE_MESSAGE(be.Load(opts).ok(), "ngram Load failed");

    GenerateRequest peer{};
    peer.prompt = {1, 3, 4, 5};
    peer.max_new_tokens = 3;
    peer.sampling.temperature = 0.0F;
    peer.spec_override = SpeculativeType::kNone;

    GenerateRequest target{};
    target.prompt = {1, 6, 7, 8, 9, 10};
    target.max_new_tokens = 24;
    target.sampling.temperature = 0.0F;
    target.spec_override = SpeculativeType::kNgram;

    std::future<GenerateResult> target_fut;
    std::atomic<bool> target_started{false};
    std::atomic<int> peer_toks{0};

    const GenerateResult peer_res = be.Generate(peer, [&](const TokenEvent& ev) {
        if (ev.token < 0) return true;
        if (peer_toks.fetch_add(1) == 0 && !target_started.exchange(true)) {
            target_fut = std::async(std::launch::async, [&] {
                return be.Generate(target, [](const TokenEvent&) { return true; });
            });
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (std::chrono::steady_clock::now() < deadline) {
                if (be.GetQueueStats().pending_requests > 0u) break;
                std::this_thread::yield();
            }
        }
        return true;
    });
    REQUIRE_MESSAGE(peer_res.status.ok(), peer_res.status.message);
    REQUIRE(target_fut.valid());
    const GenerateResult target_res = target_fut.get();
    REQUIRE_MESSAGE(target_res.status.ok(), target_res.status.message);

    const BatchPlannerDiagnostics after_batch = be.GetBatchPlannerDiagnostics();
    CHECK(after_batch.spec_batch_suspends > 0u);
    CHECK(after_batch.spec_max_low_concurrency_steps >= 2u);
    CHECK(after_batch.spec_reactivations > 0u);
    CHECK(after_batch.spec_last_suspend_reason != 0u);
    CHECK(after_batch.spec_permanently_disabled_slots == 0u);
    const std::uint8_t saved_reason = after_batch.spec_last_suspend_reason;

    // A subsequent plain non-speculative request must neither increment permanently_disabled
    // nor wipe the backend's last observed non-zero suspend reason.
    GenerateRequest plain{};
    plain.prompt = {1, 3, 4};
    plain.max_new_tokens = 2;
    plain.sampling.temperature = 0.0F;
    plain.spec_override = SpeculativeType::kNone;
    const GenerateResult plain_res = be.Generate(plain, [](const TokenEvent&) { return true; });
    REQUIRE_MESSAGE(plain_res.status.ok(), plain_res.status.message);

    const BatchPlannerDiagnostics after_plain = be.GetBatchPlannerDiagnostics();
    CHECK(after_plain.spec_permanently_disabled_slots == 0u);
    CHECK(after_plain.spec_last_suspend_reason == saved_reason);

    // Reloading via Load() must reset all populated Wave-24 diagnostics back to 0.
    REQUIRE_MESSAGE(be.Load(opts).ok(), "ngram Reload failed");
    const BatchPlannerDiagnostics after_reload = be.GetBatchPlannerDiagnostics();
    CHECK(after_reload.spec_batch_suspends == 0u);
    CHECK(after_reload.spec_max_low_concurrency_steps == 0u);
    CHECK(after_reload.spec_reactivations == 0u);
    CHECK(after_reload.spec_last_suspend_reason == 0u);
    CHECK(after_reload.spec_permanently_disabled_slots == 0u);
    be.Unload();
}
