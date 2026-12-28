// Single-owner, dense, append-only KV. Include this before cplm_tree_spec_engine.hpp.
// The caller owns the context lock, the scratch id lease, the sampler transaction,
// and publication. Never publish a path before Verify returns a committed plan.
#pragma once
#ifndef CPLM_TREE_SPEC_NATIVE
#define CPLM_TREE_SPEC_NATIVE
#endif
#include "cplm_tree_spec_engine.hpp"
#include "cplm_tree_sampling.hpp"
#include <cmath>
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

// Allocation-free, immutable-snapshot Wave-22/24 lane04 D2_routed TREE2 drafter.
// - When `budget_controller_active == false`, preserves Wave-15J greedy-only behavior:
//   temperature == 0.0F, max_nodes >= 2.
// - When `budget_controller_active == true`, honors `selected_budget_b` in {1, 2, 3, 4}
//   and allows stochastic T > 0 SequentialResidual routed drafting:
//     B == 1 -> deliberate abstention (`*out_deliberate_abstention = true`, returns false)
//     B == 2 -> 1 primary root node
//     B == 3 -> 2 sibling root nodes
//     B == 4 -> 2 sibling root nodes + 1 primary child node
// Never mutates `session`.
// Builds a Draft directly from an already-computed `Tree2DraftProposal` so callers
// like `TryTreeBatch` invoke `ProposeTree2RoutedDraft` exactly once per prefix.
[[nodiscard]] inline bool BuildTree2DraftFromProposal(const Tree2DraftProposal& prop,
                                                      Id pending,
                                                      Stops stop,
                                                      int depth,
                                                      int max_nodes,
                                                      float temperature,
                                                      bool budget_controller_active,
                                                      int selected_budget_b,
                                                      Draft& out_draft,
                                                      bool* out_deliberate_abstention = nullptr) noexcept {
    out_draft = Draft{};
    if (out_deliberate_abstention != nullptr) {
        *out_deliberate_abstention = false;
    }
    if (pending < 0 || stop.end(pending)) {
        return false;
    }
    int effective_nodes = max_nodes;
    int max_children = 0;
    bool allow_sibling = false;
    if (budget_controller_active) {
        if (IsTree2BudgetAbstention(true, selected_budget_b)) {
            if (out_deliberate_abstention != nullptr) {
                *out_deliberate_abstention = true;
            }
            return false;
        }
        if (depth <= 0 || max_nodes < 1 || !std::isfinite(temperature) || temperature < 0.0F) {
            return false;
        }
        const int budget_nodes = Tree2DraftNodesForBudget(selected_budget_b);
        effective_nodes = std::min(max_nodes, budget_nodes);
        if (effective_nodes < 1) {
            return false;
        }
        allow_sibling = (selected_budget_b >= 3 && effective_nodes >= 2);
        max_children = (selected_budget_b >= 4 && effective_nodes >= 3 && depth >= 2) ? 1 : 0;
    } else {
        if (temperature != 0.0F || depth <= 0 || max_nodes < 2) {
            return false;
        }
        allow_sibling = (max_nodes >= 2);
        max_children = (max_nodes >= 3) ? 1 : 0;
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
    if (max_children > 0 && prop.child_id[0] >= 0 && !stop.end(prop.root_id[0])) {
        out_draft.a.token[1] = prop.child_id[0];
        out_draft.a.mass[1] = w0;
        out_draft.a.len = 2;
    }
    if (allow_sibling && prop.root_id[1] >= 0 && prop.root_id[1] != prop.root_id[0]) {
        out_draft.b.token[0] = prop.root_id[1];
        out_draft.b.mass[0] = safe_weight(prop.root_weight[1]);
        out_draft.b.len = 1;
    }
    out_draft.f.nodes = out_draft.Nodes();
    out_draft.f.depth = std::max(out_draft.a.len, out_draft.b.len);
    out_draft.f.leaves = (out_draft.b.len > 0) ? 2 : 1;
    return out_draft.a.len > 0;
}

// Wave-25 lane04 two-stage Lazy TREE2 pre-gate (`cplm_tree2_lazy_pregate_v1` 1,056 B 2x66x2).
// Stage 1 uses the mode-specific (greedy vs T>0) 66x2 survival lookup table to return
// ABSTAIN_B1 / ROOT_ONLY_B2 / FULL_PREVIEW_B4 without constructing child nodes unless triggered.
[[nodiscard]] inline LazyTree2Action EvaluateLazyTree2PreGate(
    const Tree2LazyPreGate& pregate,
    std::size_t slot,
    float temperature = 0.0F) noexcept {
    return pregate.SelectAction(slot, temperature);
}

[[nodiscard]] inline bool ProposeTree2LazyRouted(
    const Tree2LazyPreGate& pregate,
    std::size_t slot,
    const Tree2DraftProposal& prop,
    Id pending,
    Stops stop,
    int depth,
    int max_nodes,
    float temperature,
    Draft& out_draft,
    LazyTree2Action* out_action = nullptr,
    bool* out_deliberate_abstention = nullptr) noexcept {
    const LazyTree2Action action = EvaluateLazyTree2PreGate(pregate, slot, temperature);
    if (out_action != nullptr) {
        *out_action = action;
    }
    int budget_b = 2;
    switch (action) {
        case LazyTree2Action::kAbstainB1:
            budget_b = 1;
            break;
        case LazyTree2Action::kRootOnlyB2:
            budget_b = 2;
            break;
        case LazyTree2Action::kThreeWayB3:
            budget_b = 3;
            break;
        case LazyTree2Action::kFullPreviewB4:
            budget_b = 4;
            break;
    }
    return BuildTree2DraftFromProposal(
        prop, pending, stop, depth, max_nodes, temperature,
        /*budget_controller_active=*/true, budget_b, out_draft, out_deliberate_abstention);
}

[[nodiscard]] inline bool ProposeTree2Routed(const CplmHead& head,
                                             const CplmSession& session,
                                             Id pending,
                                             Stops stop,
                                             int depth,
                                             int max_nodes,
                                             float temperature,
                                             bool budget_controller_active,
                                             int selected_budget_b,
                                             Draft& out_draft,
                                             bool* out_deliberate_abstention = nullptr) noexcept {
    out_draft = Draft{};
    if (out_deliberate_abstention != nullptr) {
        *out_deliberate_abstention = false;
    }
    if (!head.tree2_draft_active() || pending < 0 || stop.end(pending)) {
        return false;
    }
    if (budget_controller_active && IsTree2BudgetAbstention(true, selected_budget_b)) {
        if (out_deliberate_abstention != nullptr) {
            *out_deliberate_abstention = true;
        }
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
    const int max_children = (budget_controller_active ? (selected_budget_b >= 4 && max_nodes >= 3 && depth >= 2)
                                                       : (max_nodes >= 3))
                                 ? 1
                                 : 0;
    if (!head.ProposeTree2RoutedDraft(window, max_children, stop.eos, stop.sep, prop)) {
        return false;
    }
    return BuildTree2DraftFromProposal(prop, pending, stop, depth, max_nodes, temperature,
                                       budget_controller_active, selected_budget_b,
                                       out_draft, out_deliberate_abstention);
}

// Backward-compatible Wave-15J overload (budget controller disabled; greedy-only).
[[nodiscard]] inline bool ProposeTree2Routed(const CplmHead& head,
                                             const CplmSession& session,
                                             Id pending,
                                             Stops stop,
                                             int depth,
                                             int max_nodes,
                                             float temperature,
                                             Draft& out_draft) noexcept {
    return ProposeTree2Routed(head, session, pending, stop, depth, max_nodes, temperature,
                              /*budget_controller_active=*/false, /*selected_budget_b=*/4, out_draft, nullptr);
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
        const llama_memory_t mem = llama_get_memory(ctx);
        if (!mem) return false;
        if (!result.switched) return true;
        if (plan.base < 0 || result.consumed < 0 || plan.base > INT_MAX - result.consumed) return false;
        const auto n = llama_state_seq_get_size(ctx, plan.main_id);
        if (!n || n > promotion.size()) return false;
        return llama_state_seq_get_data(ctx, promotion.data(), n, plan.main_id) == n &&
               llama_state_seq_set_data(ctx, promotion.data(), n, plan.main_id) == n &&
               LlamaMemory{mem}.prefix(plan.main_id, plan.base + result.consumed);
    }

    // Production promotion-guarded pre-stage reserve helper (delegates overflow-safe
    // sizing to ReservePromotion before any KV mutation).
    [[nodiscard]] bool PrepareWithPromotionReserve(std::size_t current,
                                                   std::size_t base,
                                                   std::size_t limit) noexcept {
        return ReservePromotion(current, base, limit);
    }

    // Production post-collapse compaction helper wrapping CompactWinner with noexcept
    // fail-closed semantics on backend state-transfer exceptions.
    [[nodiscard]] bool FinalizeCollapsedWinner(llama_context* ctx,
                                               const Plan& plan,
                                               const Result& result) noexcept {
        try {
            return CompactWinner(ctx, plan, result);
        } catch (...) {
            return false;
        }
    }

    // Production single-row speculative verification wrapper around VerifyRow()
    // with finite-input validation on logits, temperature, top_p, and proposals.
    template <class UniformSource>
    [[nodiscard]] Draw VerifySpeculativeRow(std::span<double> logits,
                                            std::span<Id> order,
                                            double temperature,
                                            double top_p,
                                            std::span<const Proposal> kids,
                                            UniformSource&& next) const noexcept {
        if (logits.empty() || order.size() < logits.size() || kids.size() > 3u ||
            !std::isfinite(temperature) || temperature < 0.0 ||
            !std::isfinite(top_p) || top_p <= 0.0 || top_p > 1.0) {
            return {};
        }
        for (const double v : logits) {
            if (!std::isfinite(v)) {
                return {};
            }
        }
        for (const auto& kid : kids) {
            if (kid.token < 0 || static_cast<std::size_t>(kid.token) >= logits.size() ||
                !std::isfinite(kid.weight) || kid.weight < 0.0) {
                return {};
            }
        }
        try {
            return VerifyRow(logits, order, temperature, top_p, kids, std::forward<UniformSource>(next));
        } catch (...) {
            return {};
        }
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
