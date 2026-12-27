// Single-owner, dense, append-only KV. Include this before cplm_tree_spec_engine.hpp.
// The caller owns the context lock, the scratch id lease, the sampler transaction,
// and publication. Never publish a path before Verify returns a committed plan.
#pragma once
#ifndef CPLM_TREE_SPEC_NATIVE
#define CPLM_TREE_SPEC_NATIVE
#endif
#include "cplm_tree_spec_engine.hpp"
#include "cplm_tree_sampling.hpp"
#include <vector>

namespace sonder::backends::llamacpp::tree_spec {

// Private scratch sequence ID for public slot `slot` when reserving `1..4` public slots
// (`n_seq_max = 2 * public_count`). Public IDs stay `0 .. public_count - 1`.
[[nodiscard]] constexpr Id ScratchId(int public_count, Id slot) noexcept {
    return public_count >= 1 && public_count <= 4 && slot >= 0 && slot < public_count
               ? public_count + slot
               : -1;
}

// Single owner. Persist only the active slices of a successful score. Do not
// point into the worker's recycled workspace or another slot's vocabulary.
struct PriorRow {
    std::vector<float> ind, sym, lp;
    bool enabled{};
    std::size_t length{};
    CplmScoreResult score{};

    void Save(const CplmSession& session, const CplmWorkspace& ws,
              const CplmScoreResult& res, std::span<const float> log_probs) noexcept {
        length = 0;
        const auto n = session.size() - session.current_doc_start();
        if (!n || n > 65536 || ws.sc_sym.size() < n || ws.sc_ind.size() < n - 1) return;
        try {
            lp.assign(log_probs.begin(), log_probs.end());
            ind.resize(n - 1);
            sym.resize(n);
        } catch (...) { return; }  // Losing a snapshot disables drafting for this step.
        for (std::size_t i = 0; i < n; ++i) sym[i] = ws.sc_sym[i] - res.lse_sym_all;
        for (std::size_t i = 0; i + 1 < n; ++i) ind[i] = ws.sc_ind[i] - res.lse_ind_all;
        score = res;
        length = session.size();
    }

    [[nodiscard]] Draft Propose(const CplmSession& session, Id pending, Stops stop, int depth,
                                int max_nodes, Controller& policy, std::vector<Anchor>& anchors) const {
        Draft d{};
        if (depth <= 0 || max_nodes <= 0 || !length || session.size() != length ||
            pending < 0 || static_cast<std::size_t>(pending) >= lp.size() || stop.end(pending)) return {};
        const auto doc = session.tokens().subspan(session.current_doc_start());
        if (doc.size() != sym.size()) return {};
        try { anchors.resize(doc.size()); } catch (...) { return {}; }
        const PointerRow<float> ptr{ind, sym, score.log_w_ind,
                                    lp[static_cast<std::size_t>(pending)], score.copy_gate};
        if (!BuildDraftTree(doc, pending, depth, stop, ptr, anchors, d, true)) return {};
        d.Limit(policy.Select(d.f));
        if (d.Nodes() > max_nodes) d.Limit({Mode::CHAIN, std::min(depth, max_nodes)});
        return d;
    }
};

// Allocation-free, immutable-snapshot Wave-22 lane04 D2_routed TREE2 drafter.
// Strictly greedy-only by default (temperature == 0.0F): stochastic T > 0 stays disabled
// per lane04 cost-ratio findings. Builds a (2, 1) tree for max_nodes >= 3 (B=4) or
// (1, 1) for max_nodes == 2 (B=3), falling back to empty Draft (ordinary decode) on
// empty support, EOG/separator, disabled gate, or T > 0. Never mutates `session`.
[[nodiscard]] inline bool ProposeTree2Routed(const CplmHead& head,
                                             const CplmSession& session,
                                             Id pending,
                                             Stops stop,
                                             int depth,
                                             int max_nodes,
                                             float temperature,
                                             Draft& out_draft) noexcept {
    out_draft = Draft{};
    if (!head.tree2_draft_active() || temperature != 0.0F || depth <= 0 || max_nodes < 2 ||
        pending < 0 || stop.end(pending)) {
        return false;
    }
    const auto doc_start = session.current_doc_start();
    const auto tokens = session.tokens();
    const auto doc = (doc_start <= tokens.size()) ? tokens.subspan(doc_start) : std::span<const Id>{};

    // Assemble an immutable up-to-32-token sliding window ending with `pending` on the stack.
    std::int32_t win[32];
    const std::size_t hist_take = std::min<std::size_t>(doc.size(), 31u);
    const std::size_t hist_off = doc.size() - hist_take;
    for (std::size_t i = 0u; i < hist_take; ++i) {
        win[i] = doc[hist_off + i];
    }
    win[hist_take] = pending;
    const std::span<const std::int32_t> window(win, hist_take + 1u);

    Tree2DraftProposal prop{};
    const int max_children = (max_nodes >= 3) ? 1 : 0;
    if (!head.ProposeTree2RoutedDraft(window, max_children, stop.eos, stop.sep, prop)) {
        return false;
    }
    if (prop.root_id[0] < 0) {
        return false;  // Clean abstention on empty support.
    }
    auto safe_weight = [](double w) noexcept -> double {
        return (std::isfinite(w) && w > 0.0) ? w : 1.0e-6;
    };
    const double w0 = safe_weight(prop.root_weight[0]);
    out_draft.a.token[0] = prop.root_id[0];
    out_draft.a.mass[0] = w0;
    out_draft.a.len = 1;
    if (max_nodes >= 3 && prop.child_id[0] >= 0 && !stop.end(prop.root_id[0])) {
        out_draft.a.token[1] = prop.child_id[0];
        out_draft.a.mass[1] = w0;
        out_draft.a.len = 2;
    }
    if (max_nodes >= 2 && prop.root_id[1] >= 0 && prop.root_id[1] != prop.root_id[0]) {
        out_draft.b.token[0] = prop.root_id[1];
        out_draft.b.mass[0] = safe_weight(prop.root_weight[1]);
        out_draft.b.len = 1;
    }
    out_draft.f.nodes = out_draft.Nodes();
    out_draft.f.depth = std::max(out_draft.a.len, out_draft.b.len);
    out_draft.f.leaves = (out_draft.b.len > 0) ? 2 : 1;
    return out_draft.a.len > 0;
}

#if defined(SONDER_TREE2_PROBE)
// Observation only. Conformance tests may install these before loading.
inline void (*observe_row)(Id, const Row&, std::span<const float>, std::span<const double>,
                           std::span<const Proposal>, std::span<const Proposal>) = nullptr;
inline void (*observe_plan)(int, int, const Plan&, const Result&, const CplmSession&, LlamaMemory) = nullptr;
#endif

struct TreeDriver {
    Controller controller{};
    std::vector<Anchor> anchors;
    std::vector<float> log_ind, log_sym;
    std::vector<std::uint8_t> promotion;

    explicit TreeDriver(std::size_t capacity)
        : anchors(capacity), log_ind(capacity), log_sym(capacity) {}

    // For a single dense attention sequence, size(L) = header + L * bytes_per_row.
    // The current average rounds upward and bounds the next path's growth.
    // If the buffer cannot fit, fall back BEFORE Stage, without touching KV.
    bool ReservePromotion(std::size_t current, std::size_t base, std::size_t limit) noexcept {
        if (current == 0 || base == 0 || current > limit) return false;
        const auto per_row = 1u + (current - 1u) / base;
        if (per_row > (limit - current) / (K + 1u)) return false;
        const auto bound = current + (K + 1u) * per_row;
        try {
            if (promotion.size() < bound) promotion.resize(bound);
            return true;
        } catch (...) {
            return false;
        }
    }

    // Unified seq_cp aliases cells. After a scratch win llama.cpp can put FUTURE
    // rows into the vacated primary hole, changing even the order of reductions.
    // On the sole-public-slot path keep serialized positions dense, in order.
    // Call only after successful Collapse. Invalidate the slot on failure.
    bool CompactWinner(llama_context* ctx, const Plan& plan, const Result& result) {
        if (!ctx || !result.ok || plan.phase != Phase::committed) return false;
        if (!result.switched) return true;
        const auto n = llama_state_seq_get_size(ctx, plan.main_id);
        if (!n || n > promotion.size()) return false;
        return llama_state_seq_get_data(ctx, promotion.data(), n, plan.main_id) == n &&
               llama_state_seq_set_data(ctx, promotion.data(), n, plan.main_id) == n &&
               LlamaMemory{llama_get_memory(ctx)}.prefix(plan.main_id, plan.base + result.consumed);
    }

    // Consume the LAST committed target's pointer scores, before ws is recycled.
    // 'remaining' counts the pending input itself. The packed row limit is
    // independent of the longest path and of the number of free KV cells.
    bool Prepare(llama_batch& batch, Capacity cap, Id main, Id fork, Id pending,
                 const CplmSession& session, const CplmWorkspace& ws,
                 const CplmScoreResult& score, std::span<const float> log_p,
                 Stops stop, int remaining, bool linear, Plan& plan) {
        if (session.empty() || session.size() >= static_cast<std::size_t>(INT_MAX) ||
            pending < 0 || static_cast<std::size_t>(pending) >= log_p.size() ||
            batch.n_tokens != 0 || remaining < 1 || cap.rows < 1) return false;
        const auto doc = session.tokens().subspan(session.current_doc_start());
        const auto n = doc.size();
        const auto base = static_cast<Id>(session.size());
        if (n == 0 || n > anchors.size() || cap.context <= base ||
            ws.sc_ind.size() < n - 1 || ws.sc_sym.size() < n) return false;
        const int k = std::min({linear ? 1 : K, remaining - 1, cap.context - base - 1, cap.rows - 1});
        Draft draft{};
        if (k && !stop.end(pending)) {
            for (std::size_t i = 0; i + 1 < n; ++i) log_ind[i] = ws.sc_ind[i] - score.lse_ind_all;
            for (std::size_t i = 0; i < n; ++i) log_sym[i] = ws.sc_sym[i] - score.lse_sym_all;
            PointerRow<float> ptr{{log_ind.data(), n - 1}, {log_sym.data(), n}, score.log_w_ind,
                                  log_p[static_cast<std::size_t>(pending)], score.copy_gate};
            if (!BuildDraftTree(doc, pending, k, stop, ptr, anchors, draft, true)) return false;
            Choice choice = linear ? Choice{Mode::CHAIN, 1} : controller.Select(draft.f);
            if (choice.mode == Mode::TREE2 &&
                (!cap.unified || cap.ids_per_row < 2 || fork < 0 || fork == main || fork >= cap.sequences))
                choice.mode = Mode::CHAIN;
            draft.Limit(choice);
            if (draft.Nodes() >= cap.rows) draft.Limit({Mode::CHAIN, k});
        }
        return EmitLlamaBatchTreePlan(batch, cap, main, fork, base, pending, draft, stop, plan);
    }

    // Decode must include any synchronization needed before reading outputs or
    // rolling back. On failure the caller discards scores and sampler scratch.
    // A poisoned plan requires retiring the context, never a speculative retry.
    template<class Decode, class Step>
    Result Verify(Plan& plan, LlamaMemory mem, CplmSession& session, int budget,
                  Decode&& decode, Step&& step) {
        if (budget <= 0 || session.size() != static_cast<std::size_t>(plan.base) ||
            !mem.mem || !Stage(plan, mem)) return {};
        try {
            if (!decode()) {
                Abort(plan, mem, session);
                return {};
            }
            auto result = ResolveVerificationAndRollback(plan, mem, session, step, budget);
            if (result.ok && plan.count > 1) {
                // The production controller's prior is used for policy only.
                // Benchmark time is independently measured around the whole loop.
                controller.Observe(result.consumed - 1, plan.count - 1,
                                   Cost{}(plan.count - 1, plan.branched()) / Cost::baseline());
            }
            return result;
        } catch (...) {
            if (plan.phase == Phase::staged) Abort(plan, mem, session);
            throw;
        }
    }
};

} // namespace sonder::backends::llamacpp::tree_spec
