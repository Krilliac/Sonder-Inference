// Opt-in verifier summary. The consumer must not require a full target
// distribution (e.g. residual resampling), grammar, or chain RNG replay.
#pragma once
#include "wave15i_head.hpp"
#include "wave15k_head.h"
#include <cmath>
#include <cstddef>

namespace sonder::backends::llamacpp {

inline bool TryWave15kHead(std::span<const Q8> weights, std::span<const Act> acts,
        const W15KPlan& plan, const sonder::inference::sampling::SamplerConfig& cfg,
        bool unconstrained_summary_only, RoutedMoeTeam& team,
        std::span<W15KResult> output) {
    static_assert(sizeof(Q8)==sizeof(W15KWeight) && offsetof(Q8,q)==2);
    static_assert(sizeof(Act)==sizeof(W15KAct) && offsetof(Act,code)==4);
    using S = sonder::inference::sampling::StageKind;
    const auto& order = cfg.stage_order;
    const int n = team.num_threads();
    if (!unconstrained_summary_only || !HasRoutedMoeAvx2Support() ||
        (n!=1 && n!=2 && n!=4 && n!=8) || cfg.seed.has_value() ||
        cfg.top_k!=0 || cfg.min_p!=0 || cfg.top_p!=1 || cfg.typical_p!=1 ||
        cfg.repeat_penalty!=1 || cfg.frequency_penalty!=0 || cfg.presence_penalty!=0 ||
        !cfg.logit_bias.empty() || cfg.min_keep<0 ||
        !std::isfinite(cfg.temperature) || cfg.temperature<0 ||
        plan.temperature!=(cfg.greedy ? 0.f : cfg.temperature) ||
        order.size()!=6 || order[0]!=S::Penalties || order[1]!=S::TopK ||
        order[2]!=S::TypicalP || order[3]!=S::TopP ||
        !((order[4]==S::MinP && order[5]==S::Temperature) ||
          (order[4]==S::Temperature && order[5]==S::MinP)) ||
        !w15k_validate(&plan,weights.data(),weights.size(),acts.data(),acts.size()) ||
        output.size()<static_cast<std::size_t>(plan.batch)) return false;
    W15KPart parts[8]{};
    int ok[8]{};
    team.Run(n,[&](int id,int workers) {
        const std::int64_t tiles = static_cast<std::int64_t>(plan.vocab / 8);
        const int first_tile = static_cast<int>((tiles * static_cast<std::int64_t>(id)) / workers);
        const int end_tile = static_cast<int>((tiles * static_cast<std::int64_t>(id + 1)) / workers);
        ok[id] = w15k_run(&plan, weights.data(), acts.data(), first_tile, end_tile, &parts[id]);
    });
    for(int i=0;i<n;++i) if (!ok[i]) return false;
    return w15k_merge(&plan,parts,n,output.data())!=0;
}

// Opt-in multi-row B=2..4 TREE2 head verification hook for Q8_0 lm_head weights.
// Returns false if batch is outside [2,4], candidate rows exceed 4, or sampling
// constraints prevent unfiltered fused summary evaluation.
inline bool TryWave15kTree2VerifyHook(
    std::span<const Q8> lm_head_weights,
    std::span<const Act> hidden_acts,
    int vocab,
    int blocks,
    int batch,
    std::span<const W15KRow> tree_rows,
    const sonder::inference::sampling::SamplerConfig& cfg,
    bool compute_lse,
    RoutedMoeTeam& team,
    std::span<W15KResult> output) {
    if (batch < 2 || batch > 4 || tree_rows.size() != static_cast<std::size_t>(batch)) {
        return false;
    }
    W15KPlan plan{};
    plan.vocab = vocab;
    plan.blocks = blocks;
    plan.batch = batch;
    plan.k = 4;
    plan.temperature = cfg.greedy ? 0.0F : cfg.temperature;
    plan.lse = compute_lse ? 1 : 0;
    for (int b = 0; b < batch; ++b) {
        plan.row[b] = tree_rows[b];
    }
    return TryWave15kHead(lm_head_weights, hidden_acts, plan, cfg,
                          /*unconstrained_summary_only=*/true, team, output);
}

// Unified opt-in CPU Q8 head dispatch routing B=2..4 TREE2 summaries through
// TryWave15kTree2VerifyHook and B=1 unfiltered heads through TryWave15kHead.
inline bool TryWave15kOrWave15iHead(
    std::span<const Q8> weights,
    std::span<const Act> acts,
    int vocab,
    int blocks,
    int batch,
    std::span<const W15KRow> rows,
    const sonder::inference::sampling::SamplerConfig& cfg,
    bool compute_lse,
    RoutedMoeTeam& team,
    std::span<W15KResult> output) {
    if (batch < 1 || batch > 4 || rows.size() != static_cast<std::size_t>(batch)) {
        return false;
    }
    if (batch >= 2) {
        return TryWave15kTree2VerifyHook(
            weights, acts, vocab, blocks, batch, rows, cfg, compute_lse, team, output);
    }
    W15KPlan plan{};
    plan.vocab = vocab;
    plan.blocks = blocks;
    plan.batch = 1;
    plan.k = 4;
    plan.temperature = cfg.greedy ? 0.0F : cfg.temperature;
    plan.lse = compute_lse ? 1 : 0;
    plan.row[0] = rows[0];
    return TryWave15kHead(weights, acts, plan, cfg, /*unconstrained_summary_only=*/true, team, output);
}

} // namespace sonder::backends::llamacpp
