// Tests for Wave-13A `cplm_tree_spec_engine.hpp` (Wave-12 Lane 01 integration):
//   - Adaptive controller `E` (recent-24 trigram repetition `R`, EWMA bandit feedback `A, B`,
//     hysteresis, forced probe after 7 skips, `OFF / CHAIN / TREE2`).
//   - Exact sequential sibling residual rejection (`TV = 0`), including the `(0, 1/2, 1/2)` vs
//     `(1/2, 1/2, 0)` RED witness.
//   - `<|file_sep|>` / EOS boundary safety & malformed capacity/lease rejection.
//   - Live CPU `llama.cpp` (tiny deterministic Qwen3 GGUF, `LLAMA_LOAD_MODE_NONE`, zero mmap) +
//     `CplmSession` (both FP32 and `use_q8_pointer_keys=true`) multi-hundred-step tree verification
//     and rollback with `0` KV or pointer-key divergences vs linear serial replay.
#define CPLM_TREE_SPEC_NATIVE 1
#include "cplm_tree_spec_engine.hpp"
#include "llama_batch_compat.hpp"

#include "ggml.h"
#include "gguf.h"
#include "llama.h"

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
#include <random>
#include <span>
#include <string>
#include <vector>

#include <doctest/doctest.h>

namespace sonder::backends::llamacpp {
namespace {

namespace ts = tree_spec;
namespace compat = llama_compat;
using ts::Id;

struct GgufDeleter {
    void operator()(gguf_context* ctx) const noexcept {
        if (ctx != nullptr) gguf_free(ctx);
    }
};

struct GgmlDeleter {
    void operator()(ggml_context* ctx) const noexcept {
        if (ctx != nullptr) ggml_free(ctx);
    }
};

class TempDir {
public:
    TempDir() {
        static std::atomic<std::uint64_t> seq{0};
        const auto ticks = static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
        dir_ = std::filesystem::temp_directory_path() /
               ("sonder-test-cplm-tree-spec-" + std::to_string(ticks) + "-" +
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

std::string PathToUtf8(const std::filesystem::path& p) {
    const std::u8string u = p.u8string();
    return std::string(u.begin(), u.end());
}

constexpr std::int64_t kEmbd = 32;
constexpr std::int64_t kHead = 2;
constexpr std::int64_t kHeadKv = 2;
constexpr std::int64_t kHeadDim = 16;
constexpr std::int64_t kFf = 32;
constexpr std::int64_t kVocab = 64;
constexpr std::int64_t kLayers = 2;
constexpr Id kSep = 15;
constexpr Id kEos = 2;
constexpr ts::Stops kStops{kSep, kEos};

std::filesystem::path WriteTinyQwen3Gguf(const TempDir& dir) {
    std::unique_ptr<gguf_context, GgufDeleter> ctx(gguf_init_empty());
    REQUIRE(ctx != nullptr);
    gguf_set_val_str(ctx.get(), "general.architecture", "qwen3");
    gguf_set_val_u32(ctx.get(), "qwen3.block_count", static_cast<std::uint32_t>(kLayers));
    gguf_set_val_u32(ctx.get(), "qwen3.context_length", 512u);
    gguf_set_val_u32(ctx.get(), "qwen3.embedding_length", static_cast<std::uint32_t>(kEmbd));
    gguf_set_val_u32(ctx.get(), "qwen3.feed_forward_length", static_cast<std::uint32_t>(kFf));
    gguf_set_val_u32(ctx.get(), "qwen3.attention.head_count", static_cast<std::uint32_t>(kHead));
    gguf_set_val_u32(ctx.get(), "qwen3.attention.head_count_kv", static_cast<std::uint32_t>(kHeadKv));
    gguf_set_val_u32(ctx.get(), "qwen3.attention.key_length", static_cast<std::uint32_t>(kHeadDim));
    gguf_set_val_u32(ctx.get(), "qwen3.attention.value_length", static_cast<std::uint32_t>(kHeadDim));
    gguf_set_val_f32(ctx.get(), "qwen3.attention.layer_norm_rms_epsilon", 1e-6F);
    gguf_set_val_f32(ctx.get(), "qwen3.rope.freq_base", 10000.0F);
    gguf_set_val_u32(ctx.get(), "qwen3.vocab_size", static_cast<std::uint32_t>(kVocab));

    gguf_set_val_str(ctx.get(), "tokenizer.ggml.model", "gpt2");
    std::vector<std::string> tok_storage;
    std::vector<const char*> tok_ptrs;
    std::vector<std::int32_t> tok_types(static_cast<std::size_t>(kVocab), 1);
    tok_storage.reserve(static_cast<std::size_t>(kVocab));
    for (std::int64_t i = 0; i < kVocab; ++i) {
        tok_storage.push_back(i == kEos ? "<|eos|>" : (i == kSep ? "<|file_sep|>" : ("t" + std::to_string(i))));
        tok_ptrs.push_back(tok_storage.back().c_str());
    }
    tok_types[static_cast<std::size_t>(kEos)] = 3;
    tok_types[static_cast<std::size_t>(kSep)] = 3;
    gguf_set_arr_str(ctx.get(), "tokenizer.ggml.tokens", tok_ptrs.data(), static_cast<std::size_t>(kVocab));
    gguf_set_arr_data(ctx.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, tok_types.data(),
                      static_cast<std::size_t>(kVocab));
    const char* merges[1] = {"t0 t1"};
    gguf_set_arr_str(ctx.get(), "tokenizer.ggml.merges", merges, 1u);
    gguf_set_val_u32(ctx.get(), "tokenizer.ggml.eos_token_id", static_cast<std::uint32_t>(kEos));

    ggml_init_params gparams{std::size_t{4} << 20, nullptr, /*no_alloc=*/false};
    std::unique_ptr<ggml_context, GgmlDeleter> gctx(ggml_init(gparams));
    REQUIRE(gctx != nullptr);

    std::uint64_t state = 0x9e3779b97f4a7c15ULL;
    auto next_f = [&]() {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        const auto hi = static_cast<std::uint32_t>(state >> 40u);
        return (static_cast<float>(hi) / 16777216.0F) - 0.5F;
    };
    auto rand_2d = [&](const std::string& name, std::int64_t n0, std::int64_t n1, float scale) {
        ggml_tensor* t = ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, n0, n1);
        ggml_set_name(t, name.c_str());
        auto* data = static_cast<float*>(t->data);
        const std::int64_t n = ggml_nelements(t);
        for (std::int64_t i = 0; i < n; ++i) data[i] = next_f() * scale;
        gguf_add_tensor(ctx.get(), t);
    };
    auto ones_1d = [&](const std::string& name, std::int64_t n0) {
        ggml_tensor* t = ggml_new_tensor_1d(gctx.get(), GGML_TYPE_F32, n0);
        ggml_set_name(t, name.c_str());
        auto* data = static_cast<float*>(t->data);
        for (std::int64_t i = 0; i < n0; ++i) data[i] = 1.0F;
        gguf_add_tensor(ctx.get(), t);
    };

    rand_2d("token_embd.weight", kEmbd, kVocab, 0.5F);
    ones_1d("output_norm.weight", kEmbd);
    for (std::int64_t i = 0; i < kLayers; ++i) {
        const std::string b = "blk." + std::to_string(i) + ".";
        ones_1d(b + "attn_norm.weight", kEmbd);
        rand_2d(b + "attn_q.weight", kEmbd, kHeadDim * kHead, 0.4F);
        rand_2d(b + "attn_k.weight", kEmbd, kHeadDim * kHeadKv, 0.4F);
        rand_2d(b + "attn_v.weight", kEmbd, kHeadDim * kHeadKv, 0.4F);
        rand_2d(b + "attn_output.weight", kHeadDim * kHead, kEmbd, 0.4F);
        ones_1d(b + "attn_q_norm.weight", kHeadDim);
        ones_1d(b + "attn_k_norm.weight", kHeadDim);
        ones_1d(b + "ffn_norm.weight", kEmbd);
        rand_2d(b + "ffn_gate.weight", kEmbd, kFf, 0.4F);
        rand_2d(b + "ffn_down.weight", kFf, kEmbd, 0.4F);
        rand_2d(b + "ffn_up.weight", kEmbd, kFf, 0.4F);
    }
    const std::filesystem::path out = dir.file("tree_spec_tiny.gguf");
    REQUIRE(gguf_write_to_file(ctx.get(), PathToUtf8(out).c_str(), /*only_meta=*/false));
    return out;
}

CplmHead MakeTreeTestHead(std::size_t dim, bool use_q8_keys) {
    CplmConfig cfg{};
    cfg.hidden_size = static_cast<std::size_t>(kEmbd);
    cfg.vocab_size = static_cast<std::size_t>(kVocab);
    cfg.dim = dim;
    cfg.ind_rope_dim = dim / 2u;
    cfg.use_induction = true;
    cfg.use_q8_pointer_keys = use_q8_keys;
    cfg.bos_token_id = kSep;

    CplmWeights w{};
    int seed = 0;
    for (auto* p : {&w.q_sym_proj, &w.k_sym_proj, &w.q_ind_proj, &w.k_ind_proj}) {
        p->resize(static_cast<std::size_t>(kEmbd) * dim);
        for (float& x : *p) {
            x = static_cast<float>(std::sin(++seed * 1.715) * 0.125);
        }
    }
    for (auto* p : {&w.q_sym_norm, &w.k_sym_norm, &w.q_ind_norm, &w.k_ind_norm,
                    &w.k_sym_sink, &w.k_ind_sink}) {
        p->assign(dim, 1.0F);
    }
    w.w_copy_sym.assign(static_cast<std::size_t>(kEmbd), 0.01F);
    w.w_copy_ind.assign(static_cast<std::size_t>(kEmbd), -0.01F);
    CplmHead head;
    std::string err;
    REQUIRE_MESSAGE(CplmHead::BuildFromWeights(cfg, std::move(w), head, err), err);
    return head;
}

template <typename T>
bool EqualSpan(std::span<const T> a, std::span<const T> b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin());
}

bool ExactSessionKeys(const CplmSession& a, const CplmSession& b) {
    if (!EqualSpan(a.tokens(), b.tokens()) || !EqualSpan(a.doc_ids(), b.doc_ids()) ||
        !EqualSpan(a.doc_pos(), b.doc_pos()) || a.current_doc_start() != b.current_doc_start() ||
        a.use_q8_pointer_keys() != b.use_q8_pointer_keys()) {
        return false;
    }
    if (a.use_q8_pointer_keys()) {
        const auto as = a.k_sym_q8();
        const auto bs = b.k_sym_q8();
        const auto ai = a.k_ind_q8();
        const auto bi = b.k_ind_q8();
        if (as.size() != bs.size() || ai.size() != bi.size()) return false;
        for (std::size_t i = 0; i < as.size(); ++i) {
            if (as[i].d != bs[i].d || std::memcmp(as[i].qs, bs[i].qs, 32u) != 0) return false;
        }
        for (std::size_t i = 0; i < ai.size(); ++i) {
            if (ai[i].d != bi[i].d || std::memcmp(ai[i].qs, bi[i].qs, 32u) != 0) return false;
        }
        return true;
    }
    return EqualSpan(a.k_sym(), b.k_sym()) && EqualSpan(a.k_ind(), b.k_ind());
}

}  // namespace

TEST_CASE("cplm_tree_spec: SequentialResidual exact TV=0 & (0,1/2,1/2) vs (1/2,1/2,0) RED witness") {
    // 1. Exact analytical probability law on the RED witness:
    //    p = (0, 1/2, 1/2), q = (1/2, 1/2, 0).
    //    With SequentialResidual, exact law MUST be (0, 1/2, 1/2) -> TV = 0!
    //    (Naive fixed-order check gives (0, 3/4, 1/4) -> TV = 1/4.)
    {
        constexpr int kGrid = 40;
        std::array<double, 3> exact_law{};
        const std::array<ts::Proposal, 2> kids{{{0, 0.5}, {1, 0.5}}};
        // Integrate exact probability over a fine 5D grid (or enumerate exact rejection tree!).
        // Exact analytical enumeration of all discrete branches:
        auto exact_branch = [&](std::array<double, 3> p_init) {
            std::array<double, 3> law{};
            // First pick i in {0, 1} with prob q[i] = 0.5.
            for (int i = 0; i < 2; ++i) {
                const double qi = 0.5;
                const double acc1 = std::min(1.0, p_init[static_cast<std::size_t>(i)] / qi);
                law[static_cast<std::size_t>(i)] += qi * acc1;
                const double rej1 = qi * (1.0 - acc1);
                if (rej1 > 0.0) {
                    // Residual after subtracting FULL proposal law (0.5, 0.5, 0):
                    std::array<double, 3> r{
                        std::max(0.0, p_init[0] - 0.5),
                        std::max(0.0, p_init[1] - 0.5),
                        std::max(0.0, p_init[2] - 0.0),
                    };
                    const double z = r[0] + r[1] + r[2];
                    for (double& x : r) x /= z;
                    const int other = 1 - i;
                    const double acc2 = std::min(1.0, r[static_cast<std::size_t>(other)] / 1.0);
                    law[static_cast<std::size_t>(other)] += rej1 * acc2;
                    const double rej2 = rej1 * (1.0 - acc2);
                    if (rej2 > 0.0) {
                        std::array<double, 3> r2 = r;
                        r2[static_cast<std::size_t>(other)] = 0.0;
                        const double z2 = r2[0] + r2[1] + r2[2];
                        for (int k = 0; k < 3; ++k) law[static_cast<std::size_t>(k)] += rej2 * (r2[static_cast<std::size_t>(k)] / z2);
                    }
                }
            }
            return law;
        };
        const std::array<double, 3> p0{0.0, 0.5, 0.5};
        exact_law = exact_branch(p0);
        CHECK(exact_law[0] == doctest::Approx(0.0).epsilon(1e-12));
        CHECK(exact_law[1] == doctest::Approx(0.5).epsilon(1e-12));
        CHECK(exact_law[2] == doctest::Approx(0.5).epsilon(1e-12));

        // Verify the C++ SequentialResidual implementation matches on exact grid + MC!
        std::array<int, 3> grid_hits{};
        int total_grid = 0;
        for (int u0 = 0; u0 < 2; ++u0) {  // picks sibling 0 (<0.5) or 1 (>=0.5)
            for (int u1 = 0; u1 < kGrid; ++u1) {
                for (int u3 = 0; u3 < 2; ++u3) {
                    const std::array<double, 5> u{
                        u0 == 0 ? 0.25 : 0.75,
                        (static_cast<double>(u1) + 0.5) / static_cast<double>(kGrid),
                        0.25,
                        u3 == 0 ? 0.25 : 0.75,
                        0.5,
                    };
                    std::array<double, 3> p = p0;
                    const auto d = ts::SequentialResidual(p, kids, u);
                    REQUIRE(d.token >= 0);
                    REQUIRE(d.token < 3);
                    ++grid_hits[static_cast<std::size_t>(d.token)];
                    ++total_grid;
                }
            }
        }
        const double tv = 0.5 * (std::fabs(static_cast<double>(grid_hits[0]) / total_grid - 0.0) +
                                 std::fabs(static_cast<double>(grid_hits[1]) / total_grid - 0.5) +
                                 std::fabs(static_cast<double>(grid_hits[2]) / total_grid - 0.5));
        CHECK(tv < 1e-12);
    }

    // 2. Monte Carlo 3-sibling residual TV check across skewed distribution.
    {
        std::mt19937_64 rng(13701u);
        std::uniform_real_distribution<double> ud(0.0, 1.0);
        const std::array<double, 5> target{0.05, 0.35, 0.20, 0.15, 0.25};
        const std::array<ts::Proposal, 3> kids{{{0, 0.5}, {1, 0.3}, {2, 0.2}}};
        std::array<int, 5> counts{};
        constexpr int kDraws = 40000;
        for (int i = 0; i < kDraws; ++i) {
            auto p = target;
            std::array<double, 7> u{};
            for (double& x : u) x = std::min(ud(rng), 0.999999999999);
            const auto d = ts::SequentialResidual(p, kids, u);
            REQUIRE(d.token >= 0);
            REQUIRE(d.token < 5);
            ++counts[static_cast<std::size_t>(d.token)];
        }
        double tv = 0.0;
        for (std::size_t k = 0; k < 5u; ++k) {
            tv += 0.5 * std::fabs(static_cast<double>(counts[k]) / kDraws - target[k]);
        }
        CHECK(tv < 0.015);
    }
}

TEST_CASE("cplm_tree_spec: adaptive controller E & boundary safety") {
    // 1. Trigram repetition ratio R.
    const std::vector<Id> cold_doc = {15, 1, 2, 3, 4, 5, 6, 7, 8};
    CHECK(ts::Repetition(cold_doc) == doctest::Approx(0.0));
    const std::vector<Id> rep_doc = {15, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4};
    CHECK(ts::Repetition(rep_doc) > 0.5);

    // 2. Controller hysteresis, forced probe after 7 skips, and TREE2 selection.
    ts::Controller ctl;
    ts::Features low{};
    low.nodes = 2;
    low.depth = 2;
    low.leaves = 2;
    low.entropy = 1.0;
    ctl.alpha = 0.0;
    ctl.margin = -0.5;
    for (int i = 0; i < 7; ++i) {
        CHECK(ctl.Select(low).mode == ts::Mode::OFF);
    }
    // 8th consecutive skip forces a probe!
    CHECK(ctl.Select(low).mode != ts::Mode::OFF);

    ts::Features high{};
    high.nodes = 6;
    high.depth = 4;
    high.leaves = 2;
    high.gate = 0.9;
    high.entropy = 0.1;
    high.repetition = 0.85;
    ctl = {};
    const auto choice = ctl.Select(high);
    CHECK(choice.mode == ts::Mode::TREE2);
    CHECK(choice.k >= 3);
    ctl.Observe(choice.k, 5, 1.1);
    CHECK(ctl.alpha > 0.35);

    // 3. Stop / boundary validation in BuildDraftTree & EmitLlamaBatchTreePlan.
    ts::Draft d{};
    std::array<ts::Anchor, 16> scratch{};
    const std::vector<Id> doc = {kSep, 20, 21, 22};
    const std::vector<float> ind = {0.0F, 0.0F, 0.0F};
    const std::vector<float> sym = {0.0F, 0.0F, 0.0F, 0.0F};
    CHECK(ts::BuildDraftTree<float>(doc, kSep, 4, kStops, {ind, sym, -0.5, -1.0, 0.5}, scratch, d, true));
    CHECK(d.a.len == 0);
    CHECK(d.b.len == 0);
    CHECK(ts::BuildDraftTree<float>(doc, 20, 4, kStops, {ind, sym, -0.5, -1.0, 0.5}, scratch, d, true));
    // Reject internal separator in doc.
    const std::vector<Id> bad_doc = {kSep, 20, kSep, 22};
    CHECK_FALSE(ts::BuildDraftTree<float>(bad_doc, 20, 4, kStops, {ind, sym, -0.5, -1.0, 0.5}, scratch, d, true));
}

TEST_CASE("cplm_tree_spec: live CPU llama.cpp + CplmSession 220-round (440-step) rollback parity") {
    TempDir dir;
    const std::filesystem::path gguf = WriteTinyQwen3Gguf(dir);
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.load_mode = LLAMA_LOAD_MODE_NONE;  // zero mmap!
    mp.n_gpu_layers = 0;
    llama_model* model = llama_model_load_from_file(PathToUtf8(gguf).c_str(), mp);
    REQUIRE(model != nullptr);

    auto cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_seq_max = 4;
    cp.n_batch = 128;
    cp.n_ubatch = 128;
    cp.n_threads = 2;
    cp.n_threads_batch = 2;
    cp.kv_unified = true;
    cp.offload_kqv = false;
    cp.op_offload = false;
    cp.embeddings = true;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
    cp.type_k = GGML_TYPE_F32;
    cp.type_v = GGML_TYPE_F32;

    llama_context* ctx = llama_init_from_model(model, cp);
    llama_context* serial = llama_init_from_model(model, cp);
    REQUIRE(ctx != nullptr);
    REQUIRE(serial != nullptr);

    // Run slot 0 with FP32 keys and slot 1 with Q8_0 pointer keys!
    const CplmHead head_fp = MakeTreeTestHead(16u, /*use_q8_keys=*/false);
    const CplmHead head_q8 = MakeTreeTestHead(32u, /*use_q8_keys=*/true);
    const CplmHead* heads[2] = {&head_fp, &head_q8};

    ts::LlamaMemory mem{llama_get_memory(ctx)};
    ts::LlamaMemory ref_mem{llama_get_memory(serial)};
    auto batch = compat::BatchInit(32, 0, 2);
    auto one = compat::BatchInit(8, 0, 1);
    constexpr ts::Capacity kCap{32, 2, 4, 512, true};

    CplmSession active[2], linear[2], replay;
    active[0].Init(&head_fp);
    linear[0].Init(&head_fp);
    active[1].Init(&head_q8);
    linear[1].Init(&head_q8);
    for (int i = 0; i < 2; ++i) {
        active[i].Reserve(128u);
        linear[i].Reserve(128u);
    }

    CplmWorkspace ws;
    ws.EnsureDim(32u);
    ws.EnsureVocab(static_cast<std::size_t>(kVocab));
    ws.EnsureDocLen(128u);
    ws.touched_ids.reserve(static_cast<std::size_t>(kVocab));
    float qs[32]{}, qi[32]{};

    auto append = [&](CplmSession& s, const CplmHead& h, llama_context* c, Id idx, Id tok) {
        const float* emb = llama_get_embeddings_ith(c, idx);
        REQUIRE(emb != nullptr);
        REQUIRE(s.Append(h, emb, tok, qs, qi));
    };
    auto score = [&](CplmSession& s, const CplmHead& h, llama_context* c, Id idx, float* lp) {
        CplmScoreResult info{};
        REQUIRE(h.ScoreLast(s, ws, llama_get_embeddings_ith(c, idx),
                            llama_get_logits_ith(c, idx), nullptr, 0.0F, lp, info));
    };

    // Negative capacity / ownership / terminal-crossing checks.
    {
        ts::Draft bad_d{};
        bad_d.a.len = bad_d.b.len = 1;
        bad_d.a.token[0] = 20;
        bad_d.b.token[0] = 21;
        bad_d.a.mass[0] = bad_d.b.mass[0] = 0.5;
        ts::Plan p{};
        batch.n_tokens = 0;
        CHECK_FALSE(ts::EmitLlamaBatchTreePlan(batch, {32, 1, 4, 512, true}, 0, 1, 0, 16, bad_d, kStops, p));
        CHECK_FALSE(ts::EmitLlamaBatchTreePlan(batch, kCap, 0, 0, 0, 16, bad_d, kStops, p));
        CHECK_FALSE(ts::EmitLlamaBatchTreePlan(batch, kCap, 0, 1, 0, kSep, bad_d, kStops, p));
        CHECK_FALSE(ts::EmitLlamaBatchTreePlan(batch, {32, 2, 4, 512, false}, 0, 1, 0, 16, bad_d, kStops, p));
        CHECK(batch.n_tokens == 0);
        CHECK(p.phase == ts::Phase::empty);
    }

    // 220 paired batches = 440 randomized tree verification & rollback steps!
    std::mt19937 rng(13801u);
    int forks = 0;
    int switches = 0;
    int eos_hits = 0;
    int sep_hits = 0;
    int total_compared = 0;
    double max_hidden_err = 0.0;
    double max_logit_err = 0.0;
    double max_lp_err_fp = 0.0;
    double max_lp_err_q8 = 0.0;

    for (int round = 0; round < 220; ++round) {
        batch.n_tokens = 0;
        ts::Draft drafts[2]{};
        ts::Plan plans[2]{};
        std::array<Id, 6> forced[2]{};
        Id pending[2]{};

        for (int i = 0; i < 2; ++i) {
            const bool do_reset = (round == 0) || (active[i].size() > 40u);
            if (do_reset) {
                REQUIRE(mem.rm(2 * i, 0, -1));
                REQUIRE(ref_mem.rm(2 * i, 0, -1));
                active[i].Reset();
                linear[i].Reset();
            }
            const bool pend_stop = (rng() % 20u == 0u);
            pending[i] = pend_stop ? ((rng() % 2u == 0u) ? kSep : kEos)
                                   : static_cast<Id>(20u + (rng() % 40u));
            if (pending[i] == kSep) ++sep_hits;
            if (!pend_stop) {
                const int common = static_cast<int>(rng() % 3u);
                const int la = common + 1 + static_cast<int>(rng() % 3u);
                const bool branch = (rng() % 4u != 0u);
                drafts[i].a.len = std::min(la, ts::K);
                for (int d = 0; d < drafts[i].a.len; ++d) {
                    drafts[i].a.token[static_cast<std::size_t>(d)] = static_cast<Id>(20u + (rng() % 40u));
                    drafts[i].a.mass[static_cast<std::size_t>(d)] = 0.6;
                }
                if (branch && common < ts::K) {
                    const int lb = common + 1 + static_cast<int>(rng() % 2u);
                    drafts[i].b.len = std::min(lb, ts::K);
                    for (int d = 0; d < common; ++d) {
                        drafts[i].b.token[static_cast<std::size_t>(d)] = drafts[i].a.token[static_cast<std::size_t>(d)];
                        drafts[i].b.mass[static_cast<std::size_t>(d)] = 0.4;
                    }
                    // Ensure distinct fork token.
                    Id fork_tok = static_cast<Id>(20u + (rng() % 40u));
                    if (fork_tok == drafts[i].a.token[static_cast<std::size_t>(common)]) {
                        fork_tok = static_cast<Id>((fork_tok + 1) % 40 + 20);
                    }
                    drafts[i].b.token[static_cast<std::size_t>(common)] = fork_tok;
                    drafts[i].b.mass[static_cast<std::size_t>(common)] = 0.4;
                    for (int d = common + 1; d < drafts[i].b.len; ++d) {
                        drafts[i].b.token[static_cast<std::size_t>(d)] = static_cast<Id>(20u + (rng() % 40u));
                        drafts[i].b.mass[static_cast<std::size_t>(d)] = 0.4;
                    }
                    ++forks;
                }
                // Occasionally force EOS on a leaf.
                if (rng() % 12u == 0u) {
                    drafts[i].a.token[static_cast<std::size_t>(drafts[i].a.len - 1)] = kEos;
                    ++eos_hits;
                }
            }
            // Choose forced target path (primary, secondary, or rejection).
            for (int d = 0; d < 6; ++d) {
                const unsigned mode = rng() % 4u;
                if (mode == 0u && d < drafts[i].a.len) {
                    forced[i][static_cast<std::size_t>(d)] = drafts[i].a.token[static_cast<std::size_t>(d)];
                } else if (mode == 1u && d < drafts[i].b.len) {
                    forced[i][static_cast<std::size_t>(d)] = drafts[i].b.token[static_cast<std::size_t>(d)];
                } else {
                    forced[i][static_cast<std::size_t>(d)] = static_cast<Id>(20u + (rng() % 40u));
                }
            }
            REQUIRE(ts::EmitLlamaBatchTreePlan(batch, kCap, 2 * i, 2 * i + 1,
                                               static_cast<Id>(active[i].size()),
                                               pending[i], drafts[i], kStops, plans[i]));
            REQUIRE(ts::Stage(plans[i], mem));
        }

        REQUIRE(compat::Decode(ctx, batch) == 0);

        for (int i = 0; i < 2; ++i) {
            auto& s = active[i];
            auto& ref = linear[i];
            const auto& h = *heads[i];
            REQUIRE(replay.CloneFrom(s, s.size()));

            // Stage losing primary into s to verify Truncate rollback restores keys bitwise.
            for (int j = 0; j <= drafts[i].a.len; ++j) {
                append(s, h, ctx, plans[i].rows[static_cast<std::size_t>(j)].batch_index,
                       plans[i].rows[static_cast<std::size_t>(j)].token);
            }

            float fused[ts::K + 1][static_cast<std::size_t>(kVocab)]{};
            const auto res = ts::ResolveVerificationAndRollback(
                plans[i], mem, s,
                [&](const ts::Row& row, std::span<const ts::Proposal> kids, bool need, ts::Draw& y) {
                    const int d = row.pos - plans[i].base;
                    append(s, h, ctx, row.batch_index, row.token);
                    score(s, h, ctx, row.batch_index, fused[d]);
                    if (need) {
                        const Id target = forced[i][static_cast<std::size_t>(d)];
                        std::array<double, static_cast<std::size_t>(kVocab)> point{};
                        point[static_cast<std::size_t>(target)] = 1.0;
                        const double u[7]{0.21, 0.6, 0.83, 0.75, 0.32, 0.4, 0.5};
                        y = ts::SequentialResidual(point, kids, u);
                        REQUIRE(y.token == target);
                    }
                    return true;
                });
            REQUIRE(res.ok);
            if (res.switched) ++switches;
            REQUIRE(mem.prefix(2 * i, plans[i].base + res.consumed));
            REQUIRE(mem.prefix(2 * i + 1, 0));

            // Replay exact selected path in separate linear context.
            one.n_tokens = res.consumed;
            for (int j = 0; j < res.consumed; ++j) {
                const auto& r = plans[i].rows[static_cast<std::size_t>(res.path[static_cast<std::size_t>(j)])];
                append(replay, h, ctx, r.batch_index, r.token);
                one.token[j] = r.token;
                one.pos[j] = plans[i].base + j;
                one.n_seq_id[j] = 1;
                one.seq_id[j][0] = 2 * i;
                one.logits[j] = 1;
            }
            CHECK(ExactSessionKeys(s, replay));
            REQUIRE(compat::Decode(serial, one) == 0);
            for (int j = 0; j < res.consumed; ++j) {
                const auto& r = plans[i].rows[static_cast<std::size_t>(res.path[static_cast<std::size_t>(j)])];
                append(ref, h, serial, j, r.token);
                float expected[static_cast<std::size_t>(kVocab)]{};
                score(ref, h, serial, j, expected);
                const float* ha = llama_get_embeddings_ith(ctx, r.batch_index);
                const float* hb = llama_get_embeddings_ith(serial, j);
                for (std::int64_t k = 0; k < kEmbd; ++k) {
                    max_hidden_err = std::max(max_hidden_err, std::fabs(static_cast<double>(ha[k]) - hb[k]));
                }
                const float* za = llama_get_logits_ith(ctx, r.batch_index);
                const float* zb = llama_get_logits_ith(serial, j);
                for (std::int64_t v = 0; v < kVocab; ++v) {
                    max_logit_err = std::max(max_logit_err, std::fabs(static_cast<double>(za[v]) - zb[v]));
                    const double lp_err = std::fabs(static_cast<double>(fused[j][v]) - expected[v]);
                    if (i == 0) {
                        max_lp_err_fp = std::max(max_lp_err_fp, lp_err);
                    } else {
                        max_lp_err_q8 = std::max(max_lp_err_q8, lp_err);
                    }
                }
                ++total_compared;
            }
            CHECK(EqualSpan(s.tokens(), ref.tokens()));
            CHECK(EqualSpan(s.doc_ids(), ref.doc_ids()));
            CHECK(EqualSpan(s.doc_pos(), ref.doc_pos()));
        }
    }

    compat::BatchFree(one);
    compat::BatchFree(batch);
    llama_free(serial);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();

    MESSAGE("tree_spec live: forks=" << forks << " switches=" << switches << " eos=" << eos_hits
            << " sep=" << sep_hits << " compared=" << total_compared
            << " max_h=" << max_hidden_err << " max_z=" << max_logit_err
            << " max_lp_fp=" << max_lp_err_fp << " max_lp_q8=" << max_lp_err_q8);
    CHECK(forks > 100);
    CHECK(switches > 10);
    CHECK(max_hidden_err < 1e-4);
    CHECK(max_logit_err < 1e-4);
    CHECK(max_lp_err_fp < 1e-4);
    // Single-LSB int8 Q8_0 pointer-key boundary flip under ~1e-6 batch-vs-serial ggml GEMM drift.
    CHECK(max_lp_err_q8 < 1e-3);
}

}  // namespace sonder::backends::llamacpp
