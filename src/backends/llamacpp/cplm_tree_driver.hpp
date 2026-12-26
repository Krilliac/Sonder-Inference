// Single-owner, dense, append-only KV. Include this before cplm_tree_spec_engine.hpp.
// The caller owns the context lock, the scratch id lease, the sampler transaction,
// and publication. Never publish a path before Verify returns a committed plan.
#pragma once
#ifndef CPLM_TREE_SPEC_NATIVE
#define CPLM_TREE_SPEC_NATIVE
#endif
#include "cplm_tree_spec_engine.hpp"
#include <vector>

namespace sonder::backends::llamacpp::tree_spec {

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
