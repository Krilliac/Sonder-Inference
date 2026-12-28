#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "cplm_sidecar.hpp"
#include "cplm_tree_spec_engine.hpp"

namespace lc = sonder::backends::llamacpp;
namespace ts = sonder::backends::llamacpp::tree_spec;

namespace {

struct FakeMem {
    std::vector<std::vector<int>> seqs;
    bool fail_cp = false;
    bool fail_rm_main = false;
    bool fail_rm_fork = false;
    int cp_calls = 0;

    explicit FakeMem(int n_seqs) : seqs(static_cast<std::size_t>(n_seqs)) {}

    [[nodiscard]] bool prefix(ts::Id id, ts::Id n) const noexcept {
        if (id < 0 || static_cast<std::size_t>(id) >= seqs.size()) return false;
        const auto& s = seqs[static_cast<std::size_t>(id)];
        if (static_cast<ts::Id>(s.size()) != n) return false;
        for (ts::Id i = 0; i < n; ++i) {
            if (s[static_cast<std::size_t>(i)] != i) return false;
        }
        return true;
    }

    bool rm(ts::Id id, ts::Id lo, ts::Id hi) noexcept {
        if (id < 0 || static_cast<std::size_t>(id) >= seqs.size()) return false;
        if (id == 0 && fail_rm_main) return false;
        if (id == 1 && fail_rm_fork) return false;
        auto& s = seqs[static_cast<std::size_t>(id)];
        const ts::Id end = (hi < 0) ? static_cast<ts::Id>(s.size()) : hi;
        s.erase(std::remove_if(s.begin(), s.end(), [&](int p) { return p >= lo && p < end; }), s.end());
        return true;
    }

    void cp(ts::Id src, ts::Id dst, ts::Id lo, ts::Id hi) noexcept {
        ++cp_calls;
        if (fail_cp) return;
        const auto& a = seqs[static_cast<std::size_t>(src)];
        auto& b = seqs[static_cast<std::size_t>(dst)];
        for (int p : a) {
            if (p >= lo && (hi < 0 || p < hi)) {
                b.push_back(p);
            }
        }
        std::sort(b.begin(), b.end());
        b.erase(std::unique(b.begin(), b.end()), b.end());
    }
};

struct FakeSession {
    std::vector<ts::Id> toks;
    [[nodiscard]] std::size_t size() const noexcept { return toks.size(); }
    void Truncate(std::size_t n) noexcept {
        if (n < toks.size()) toks.resize(n);
    }
};

struct FakeBatch {
    std::int32_t n_tokens = 0;
    std::vector<ts::Id> token_buf;
    std::vector<ts::Id> pos_buf;
    std::vector<std::int8_t> logits_buf;
    std::vector<std::int32_t> n_seq_id_buf;
    std::vector<std::array<ts::Id, 2>> seq_storage;
    std::vector<ts::Id*> seq_id_buf;

    ts::Id* token = nullptr;
    ts::Id* pos = nullptr;
    std::int8_t* logits = nullptr;
    std::int32_t* n_seq_id = nullptr;
    ts::Id** seq_id = nullptr;

    explicit FakeBatch(int cap)
        : token_buf(static_cast<std::size_t>(cap)),
          pos_buf(static_cast<std::size_t>(cap)),
          logits_buf(static_cast<std::size_t>(cap)),
          n_seq_id_buf(static_cast<std::size_t>(cap)),
          seq_storage(static_cast<std::size_t>(cap)),
          seq_id_buf(static_cast<std::size_t>(cap)) {
        for (int i = 0; i < cap; ++i) {
            seq_id_buf[static_cast<std::size_t>(i)] = seq_storage[static_cast<std::size_t>(i)].data();
        }
        token = token_buf.data();
        pos = pos_buf.data();
        logits = logits_buf.data();
        n_seq_id = n_seq_id_buf.data();
        seq_id = seq_id_buf.data();
    }
};

}  // namespace

TEST_CASE("tree2_laminar_kv: occupied lease precheck, single-copy promotion, and abort poison flag") {
    ts::Stops stops{.sep = 15, .eos = 2};
    ts::Draft d{};
    d.a.token = {10, 20, 30, 0, 0};
    d.a.mass = {0.7, 0.5, 0.3, 0.0, 0.0};
    d.a.len = 3;
    d.b.token = {10, 40, 50, 0, 0};
    d.b.mass = {0.7, 0.4, 0.2, 0.0, 0.0};
    d.b.len = 3;

    const ts::Capacity cap{.rows = 16, .ids_per_row = 2, .sequences = 4, .context = 64, .unified = true};

    // 1. Occupied scratch lease MUST fail Stage without touching the occupied lease.
    {
        FakeBatch batch(16);
        ts::Plan plan{};
        REQUIRE(ts::EmitLlamaBatchTreePlan(batch, cap, 0, 1, 4, 7, d, stops, plan));
        FakeMem mem(4);
        mem.seqs[0] = {0, 1, 2, 3};
        mem.seqs[1] = {0, 1};  // occupied!
        CHECK_FALSE(ts::Stage(plan, mem));
        CHECK(mem.seqs[1].size() == 2u);
        CHECK(mem.cp_calls == 0);
        CHECK(plan.phase == ts::Phase::emitted);
        CHECK_FALSE(plan.is_poisoned());
    }

    // 2. Switched branch commits with EXACTLY ONE promotion cp (plus 1 staging cp).
    {
        FakeBatch batch(16);
        ts::Plan plan{};
        REQUIRE(ts::EmitLlamaBatchTreePlan(batch, cap, 0, 1, 4, 7, d, stops, plan));
        CHECK(plan.rows[0].mask == 3);
        CHECK(plan.rows[1].mask == 3);  // shared token 10
        CHECK(plan.rows[2].mask == 1);  // main branch 20
        CHECK(plan.rows[3].mask == 1);  // main branch 30
        CHECK(plan.rows[4].mask == 2);  // fork branch 40
        CHECK(plan.rows[5].mask == 2);  // fork branch 50

        FakeMem mem(4);
        mem.seqs[0] = {0, 1, 2, 3};
        REQUIRE(ts::Stage(plan, mem));
        REQUIRE(mem.cp_calls == 1);
        // Simulate decode populating all rows into their sequence IDs.
        for (int i = 0; i < plan.count; ++i) {
            const auto& r = plan.rows[static_cast<std::size_t>(i)];
            if (r.mask & 1) mem.seqs[0].push_back(r.pos);
            if (r.mask & 2) mem.seqs[1].push_back(r.pos);
        }
        std::sort(mem.seqs[0].begin(), mem.seqs[0].end());
        std::sort(mem.seqs[1].begin(), mem.seqs[1].end());

        FakeSession sess;
        sess.toks = {1, 2, 3, 4};
        auto res = ts::ResolveVerificationAndRollback(
            plan, mem, sess,
            [&](const ts::Row& row, std::span<const ts::Proposal> kids, bool need, ts::Draw& out) {
                sess.toks.push_back(row.token);
                if (!need) return true;
                if (row.pos == 4) {
                    REQUIRE(kids.size() == 1u);
                    out = {10, true, 1};
                } else if (row.pos == 5) {
                    REQUIRE(kids.size() == 2u);
                    out = {40, true, 1};  // switch to fork branch!
                } else if (row.pos == 6) {
                    out = {50, true, 1};
                } else {
                    out = {99, false, 1};
                }
                return true;
            });
        CHECK(res.ok);
        CHECK(res.switched);
        CHECK(res.consumed == 4);
        CHECK(mem.cp_calls == 2);  // 1 stage + EXACTLY 1 promotion copy [6, 8)
        CHECK(mem.prefix(0, 8));
        CHECK(mem.prefix(1, 0));
        CHECK(plan.phase == ts::Phase::committed);
    }

    // 3. Failed Abort cleanup sets Phase::poisoned.
    {
        FakeBatch batch(16);
        ts::Plan plan{};
        REQUIRE(ts::EmitLlamaBatchTreePlan(batch, cap, 0, 1, 4, 7, d, stops, plan));
        FakeMem mem(4);
        mem.seqs[0] = {0, 1, 2, 3};
        REQUIRE(ts::Stage(plan, mem));
        mem.fail_rm_fork = true;
        FakeSession sess;
        sess.toks = {1, 2, 3, 4, 7};
        CHECK_FALSE(ts::Abort(plan, mem, sess));
        CHECK(plan.is_poisoned());
    }
}

TEST_CASE("cplm_sidecar_2t_helper: Q8_0 1T==2T bit-exact parity and 8192-token timing") {
    lc::CplmConfig cfg;
    cfg.dim = 64;
    cfg.hidden_size = 32;
    cfg.vocab_size = 32768;
    cfg.ind_rope_dim = 32;
    cfg.use_induction = true;
    cfg.use_uncertainty_gate = true;
    cfg.use_pmi_prior = false;
    cfg.use_support_tilt = false;
    cfg.use_novel_lexical_mem = false;
    cfg.use_q8_pointer_keys = true;
    cfg.bos_token_id = 15;

    lc::CplmWeights w;
    w.q_sym_proj.assign(cfg.dim * cfg.hidden_size, 0.01F);
    w.k_sym_proj.assign(cfg.dim * cfg.hidden_size, -0.01F);
    w.q_sym_norm.assign(cfg.dim, 1.0F);
    w.k_sym_norm.assign(cfg.dim, 1.0F);
    w.w_copy_sym.assign(cfg.hidden_size, 0.02F);
    w.k_sym_sink.assign(cfg.dim, 0.05F);
    w.q_ind_proj.assign(cfg.dim * cfg.hidden_size, 0.015F);
    w.k_ind_proj.assign(cfg.dim * cfg.hidden_size, 0.012F);
    w.q_ind_norm.assign(cfg.dim, 1.0F);
    w.k_ind_norm.assign(cfg.dim, 1.0F);
    w.w_copy_ind.assign(cfg.hidden_size, 0.02F);
    w.k_ind_sink.assign(cfg.dim, -0.05F);
    w.router_gate_prior.assign(lc::kCplmNumGateFeatures * 2u, 0.01F);
    w.router_gate_fc1_w.assign(lc::kCplmGateHiddenDim * lc::kCplmNumGateFeatures, 0.01F);
    w.router_gate_fc1_b.assign(lc::kCplmGateHiddenDim, 0.0F);
    w.router_gate_fc2_w.assign(2u * lc::kCplmGateHiddenDim, 0.01F);

    lc::CplmHead head;
    std::string err;
    REQUIRE(lc::CplmHead::BuildFromWeights(cfg, std::move(w), head, err));

    lc::CplmSession sess;
    sess.Init(&head);
    REQUIRE(sess.SetUseQ8PointerKeys(true));
    sess.Reserve(8192);

    std::vector<float> h(cfg.hidden_size, 0.1F);
    for (std::size_t j = 0; j < cfg.hidden_size; ++j) {
        h[j] = std::sin(static_cast<float>(j) * 0.37F);
    }
    for (int t = 0; t < 8192; ++t) {
        for (std::size_t j = 0; j < cfg.hidden_size; ++j) {
            h[j] = std::sin(static_cast<float>(t * 13 + static_cast<int>(j)) * 0.031F);
        }
        REQUIRE(sess.Append(head, h.data(), static_cast<std::int32_t>(20 + (t % 1000)), nullptr, nullptr, &err));
    }

    std::vector<float> logits(cfg.vocab_size);
    for (std::size_t v = 0; v < cfg.vocab_size; ++v) {
        logits[v] = std::sin(static_cast<float>(v) * 0.017F) * 2.0F;
    }

    lc::CplmWorkspace ws1;
    lc::CplmWorkspace ws2;
    std::vector<float> lp1(cfg.vocab_size);
    std::vector<float> lp2(cfg.vocab_size);
    lc::CplmScoreResult res1{};
    lc::CplmScoreResult res2{};
    lc::CplmStatsWorker worker;

    REQUIRE(head.ScoreLast(sess, ws1, h.data(), logits.data(), nullptr, 0.0F, lp1.data(), res1, &err));
    REQUIRE(head.ScoreLastWithHelper(sess, ws2, h.data(), logits.data(), nullptr, 0.0F, lp2.data(), res2, &worker, &err));

    CHECK(std::memcmp(lp1.data(), lp2.data(), lp1.size() * sizeof(float)) == 0);
    CHECK(res1.copy_gate == res2.copy_gate);
    CHECK(res1.log_z == res2.log_z);
    CHECK(res1.lse_base == res2.lse_base);

    // Direct ScoreWithHelper parity: commit_to_session=false AND commit_to_session=true (R2 blocker #1).
    {
        std::vector<float> lp_s1(cfg.vocab_size);
        std::vector<float> lp_s2(cfg.vocab_size);
        lc::CplmScoreResult rs1{};
        lc::CplmScoreResult rs2{};
        REQUIRE(head.Score(sess, ws1, h.data(), 42, logits.data(), nullptr, 0.0F, lp_s1.data(), rs1, false, &err));
        REQUIRE(head.ScoreWithHelper(sess, ws2, h.data(), 42, logits.data(), nullptr, 0.0F, lp_s2.data(), rs2, &worker, false, &err));
        CHECK(std::memcmp(lp_s1.data(), lp_s2.data(), lp_s1.size() * sizeof(float)) == 0);
        CHECK(rs1.lse_base == rs2.lse_base);
        CHECK(rs1.copy_gate == rs2.copy_gate);

        const std::size_t before = sess.size();
        REQUIRE(head.Score(sess, ws1, h.data(), 42, logits.data(), nullptr, 0.0F, lp_s1.data(), rs1, true, &err));
        sess.Truncate(before);
        REQUIRE(head.ScoreWithHelper(sess, ws2, h.data(), 42, logits.data(), nullptr, 0.0F, lp_s2.data(), rs2, &worker, true, &err));
        CHECK(sess.size() == before + 1u);
        CHECK(std::memcmp(lp_s1.data(), lp_s2.data(), lp_s1.size() * sizeof(float)) == 0);
        CHECK(rs1.lse_base == rs2.lse_base);
        CHECK(rs1.copy_gate == rs2.copy_gate);
        sess.Truncate(before);
    }

    // Quick warmup + p50 measurement at 8,192 tokens (informational).
    for (int i = 0; i < 5; ++i) {
        REQUIRE(head.ScoreLastWithHelper(sess, ws2, h.data(), logits.data(), nullptr, 0.0F, lp2.data(), res2, &worker, &err));
    }
    std::vector<double> us;
    us.reserve(25);
    for (int i = 0; i < 25; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        REQUIRE(head.ScoreLastWithHelper(sess, ws2, h.data(), logits.data(), nullptr, 0.0F, lp2.data(), res2, &worker, &err));
        const auto t1 = std::chrono::steady_clock::now();
        us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    std::sort(us.begin(), us.end());
    MESSAGE("CplmSidecar Q8_0 2T 8192-tok p50=" << us[us.size() / 2] << " us");
}

TEST_CASE("cplm_sidecar_dirichlet_rich: cross-repo gate width parity (18 without skip, 21 with skip)") {
    auto make_cfg = [](bool use_skip) {
        lc::CplmConfig c;
        c.dim = 16;
        c.hidden_size = 8;
        c.vocab_size = 64;
        c.ind_rope_dim = 8;
        c.use_induction = true;
        c.use_uncertainty_gate = true;
        c.use_novel_lexical_mem = true;
        c.use_dirichlet_backoff = true;
        c.use_rich_lex_gate = true;
        c.use_skip_bigram = use_skip;
        c.lex_score_encoding = "raw_counts_v1";
        return c;
    };
    auto make_weights = [](const lc::CplmConfig& c, std::size_t gate_w) {
        lc::CplmWeights w;
        w.q_sym_proj.assign(c.dim * c.hidden_size, 0.0F);
        w.k_sym_proj.assign(c.dim * c.hidden_size, 0.0F);
        w.q_sym_norm.assign(c.dim, 1.0F);
        w.k_sym_norm.assign(c.dim, 1.0F);
        w.w_copy_sym.assign(c.hidden_size, 0.0F);
        w.k_sym_sink.assign(c.dim, 0.0F);
        w.q_ind_proj.assign(c.dim * c.hidden_size, 0.0F);
        w.k_ind_proj.assign(c.dim * c.hidden_size, 0.0F);
        w.q_ind_norm.assign(c.dim, 1.0F);
        w.k_ind_norm.assign(c.dim, 1.0F);
        w.w_copy_ind.assign(c.hidden_size, 0.0F);
        w.k_ind_sink.assign(c.dim, 0.0F);
        w.router_gate_prior.assign(lc::kCplmNumGateFeatures * 2u, 0.0F);
        w.router_gate_fc1_w.assign(lc::kCplmGateHiddenDim * lc::kCplmNumGateFeatures, 0.0F);
        w.router_gate_fc1_b.assign(lc::kCplmGateHiddenDim, 0.0F);
        w.router_gate_fc2_w.assign(2u * lc::kCplmGateHiddenDim, 0.0F);
        w.novel_lex_gate_w.assign(gate_w, 0.01F);
        w.lex_uni_csr.rows = 1u;
        w.lex_uni_csr.nnz = 1u;
        w.lex_uni_csr.compact_u16_vocab = true;
        w.lex_uni_csr.keys_uni_u16 = {5u};
        w.lex_uni_csr.indptr = {0u, 1u};
        w.lex_uni_csr.ids_u16 = {10u};
        w.lex_uni_csr.cnts_f32 = {1.0F};
        if (c.use_skip_bigram) {
            w.lex_skip_csr.rows = 1u;
            w.lex_skip_csr.nnz = 1u;
            w.lex_skip_csr.is_bigram = true;
            w.lex_skip_csr.compact_u16_vocab = true;
            w.lex_skip_csr.keys_bi_u32 = {(4u << 16) | 5u};
            w.lex_skip_csr.indptr = {0u, 1u};
            w.lex_skip_csr.ids_u16 = {11u};
            w.lex_skip_csr.cnts_f32 = {1.0F};
        }
        return w;
    };

    lc::CplmHead h18, h21, bad;
    std::string err;
    const lc::CplmConfig c18 = make_cfg(false);
    const lc::CplmConfig c21 = make_cfg(true);
    CHECK_FALSE(lc::CplmHead::BuildFromWeights(c18, make_weights(c18, 17u), bad, err));
    CHECK_FALSE(lc::CplmHead::BuildFromWeights(c21, make_weights(c21, 19u), bad, err));
    const bool ok18 = lc::CplmHead::BuildFromWeights(c18, make_weights(c18, 18u), h18, err);
    INFO("h18_err=" << err);
    REQUIRE(ok18);
    const bool ok21 = lc::CplmHead::BuildFromWeights(c21, make_weights(c21, 21u), h21, err);
    INFO("h21_err=" << err);
    REQUIRE(ok21);
}
