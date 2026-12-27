// Opt-in CPU-only, token-only API. Preserve the ordinary chain for constraints,
// logprobs, seeded replay compatibility, and speculative target distributions.
#pragma once
#include "wave21.hpp"
#include "routed_moe_swiglu.hpp"
#include "sonder/sampling/config.hpp"
#include <cmath>
#include <cstdint>
#include <span>

namespace sonder::backends::llamacpp {

// Zero-logit-buffer unfiltered / TREE2 online Top-k (1 <= k <= 8) fused Q8_0 x Q8_0
// lm_head + A1_atanh Gumbel-Max. When temperature == 0.0f, returns exact greedy top-k.
inline int SampleFusedQ8HeadGumbel(std::span<const Q8> weights, std::span<const Act> x,
                                   int vocab, int blocks, float temperature,
                                   int k, std::uint64_t seed,
                                   RoutedMoeTeam& team,
                                   Item21* out_sorted, int max_out) {
    if (!out_sorted || max_out < k || k < 1 || k > 8 || !HasRoutedMoeAvx2Support() ||
        blocks <= 0 || vocab < 8 || (vocab % 8) != 0 ||
        x.size() != static_cast<std::size_t>(blocks) ||
        weights.size() != static_cast<std::size_t>(vocab) * static_cast<std::size_t>(blocks) ||
        !(temperature >= 0.0F) || !std::isfinite(temperature)) {
        return -1;
    }
    const int nt = team.num_threads();
    if (nt != 1 && nt != 2 && nt != 4 && nt != 8) {
        return -1;
    }
    for (const auto& block : x) {
        if (!std::isfinite(block.d)) return -1;
        for (auto v : block.code) {
            if (v == -128) return -1;
        }
    }
    Top8_21 parts[8]{};
    const int tiles = vocab / 8;
    team.Run(nt, [&](int id, int n) {
        const int first_tile = (tiles * id) / n;
        const int end_tile = (tiles * (id + 1)) / n;
        if (temperature > 0.0F) {
            for (int tile = first_tile; tile < end_tile; ++tile) {
                State21 tile_rng{};
                const U64 stream_seed =
                    static_cast<U64>(seed) ^ (static_cast<U64>(tile + 1) * 0xD2B74407B1CE6E93ULL);
                w21_seed(&tile_rng, stream_seed);
                w21_head_gumbel(weights.data(), x.data(), blocks, tile, tile + 1,
                                temperature, &tile_rng, parts + id, k);
                if (parts[id].invalid) break;
            }
        } else {
            w21_head_gumbel(weights.data(), x.data(), blocks, first_tile, end_tile,
                            0.0F, nullptr, parts + id, k);
        }
    });
    return w21_merge_top8(parts, nt, k, out_sorted);
}

inline bool TryWave15iHead(std::span<const Q8> weights, std::span<const Act> x, int vocab,
        const sonder::inference::sampling::SamplerConfig& cfg, bool token_only_unconstrained,
        RoutedMoeTeam& team, State21& rng, int& chosen) {
    using S = sonder::inference::sampling::StageKind;
    const auto& order = cfg.stage_order;
    const int nt = team.num_threads(), k = cfg.top_k;
    if (!token_only_unconstrained || !HasRoutedMoeAvx2Support() ||
        (nt!=1 && nt!=2 && nt!=4) || vocab<8 || vocab%8 || x.size()!=64 ||
        weights.size()!=static_cast<std::size_t>(vocab)*64 || k<1 || k>64 ||
        cfg.greedy || !(cfg.temperature>0 && std::isfinite(cfg.temperature)) ||
        !(cfg.min_p>=0 && cfg.min_p<=1) || cfg.min_keep<0 || cfg.min_keep>1 ||
        cfg.typical_p!=1 || cfg.top_p!=1 || !cfg.logit_bias.empty() ||
        cfg.repeat_penalty!=1 || cfg.frequency_penalty!=0 || cfg.presence_penalty!=0 ||
        order.size()!=6 || order[0]!=S::Penalties || order[1]!=S::TopK ||
        order[2]!=S::TypicalP || order[3]!=S::TopP ||
        !((order[4]==S::Temperature && order[5]==S::MinP) ||
          (order[4]==S::MinP && order[5]==S::Temperature))) return false;
    for (const auto& block : x) {
        if (!std::isfinite(block.d)) return false;
        for (auto v : block.code) if (v==-128) return false;
    }
    Top21 parts[4]{};
    team.Run(nt,[&](int id,int n) {
        w21_head(weights.data(),x.data(),64,(vocab/8)*id/n,(vocab/8)*(id+1)/n,
                 nullptr,parts+id,k);
    });
    Item21 kept[64];
    const bool after = order[4]==S::Temperature;
    const double cutoff = cfg.min_p>0 ? std::log(double(cfg.min_p))*
        (after ? double(cfg.temperature) : 1.) : -HUGE_VAL;
    // Merge writes all top-k entries, then returns the retained prefix length.
    const int count = w21_merge(parts,nt,k,cutoff,kept);
    if (count<1) return false;
    const int total = vocab<k ? vocab : k;
    // SI's FP32 normalization can move a boundary by one token. Reproduce it
    // on just k entries. Fall back before consuming entropy on disagreement.
    float transformed[64], mass[64];
    double sum=0;
    for (int i=0;i<total;++i) {
        transformed[i]=kept[i].z/cfg.temperature;
        if (!std::isfinite(transformed[i])) return false;
        const double delta = after ? double(transformed[i])-transformed[0]
                                   : double(kept[i].z)-kept[0].z;
        const double e=std::exp(delta);
        mass[i]=float(e);
        sum+=e;
    }
    const float threshold=cfg.min_p*float(mass[0]/sum);
    for (int i=0;i<total;++i) {
        if ((float(mass[i]/sum)>=threshold)!=(i<count)) return false;
        kept[i].z=transformed[i];
    }
    chosen=w21_draw(kept,count,1.,&rng);
    return chosen>=0;
}

} // namespace sonder::backends::llamacpp
