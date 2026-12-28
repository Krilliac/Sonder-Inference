// Opt-in CPU summary route for unfiltered top-p=1 sampling. The caller owns
// capability checks, independent row seeds, model state and publication.
// Include cplm_tree_driver.hpp first if using the native llama.cpp driver.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <span>
#include "cplm_tree_sampling.hpp"
#include "wave15k_head.h"

namespace sonder::backends::llamacpp::wave15n {
namespace ts = tree_spec;

struct Survival { float primary, joint; };
using Table = std::array<Survival, 66>;
static_assert(sizeof(Table) == 528);
enum class Action { ordinary, root, preview };

// Codes are 0 for absent or 1 + min(9, floor(10 * top_weight / total)).
// The caller supplies the unmasked last-token and last-bigram codes.
inline int bucket(std::span<const int> h, int uni, int bi) noexcept {
    if (h.empty() || unsigned(uni)>10 || unsigned(bi)>10) return -1;
    if (h.size()==1) return uni;
    const bool repeated=std::find(h.begin(),h.end()-1,h.back())!=h.end()-1;
    return (bi ? 11+bi : uni) + (repeated ? 44 : 22);
}

struct Gate {
    Table table{};
    double root_cut{}, child_cut{};
    bool calibration_valid() const noexcept {
        return std::isfinite(root_cut) && std::isfinite(child_cut) &&
               root_cut>=0.0 && root_cut<=1.0 &&
               child_cut>=0.0 && child_cut<=1.0;
    }
    Action choose(int slot) const noexcept {
        if (unsigned(slot)>=table.size() || !calibration_valid()) return Action::ordinary;
        const auto [p,j]=table[slot];
        if (!(0<=j && j<=p && p<=1 && p>root_cut)) return Action::ordinary;
        return j>child_cut ? Action::preview : Action::root;
    }
};

struct Draft {
    int primary=-1, sibling=-1, child=-1;
    double first_weight{}, second_weight{};
};
struct Policy {
    Gate gate;
    std::array<double,4> cost{}; // positive monotonically non-decreasing time per batch, in a common unit
    double preview_cost{};
    bool calibrated_stable() const noexcept {
        if (!gate.calibration_valid() || !std::isfinite(preview_cost) || preview_cost<0.0) {
            return false;
        }
        for (int i=0;i<4;++i) {
            if (!(cost[i]>0.0 && std::isfinite(cost[i]))) return false;
            if (i>0 && cost[i]<cost[i-1]) return false;
        }
        return true;
    }
    int preview(double primary, double sibling, double child_given_primary) const noexcept {
        if (!calibrated_stable() ||
            !(primary>=0 && sibling>=0 && primary+sibling<=1 &&
              child_given_primary>=0 && child_given_primary<=1)) return 1;
        const double two=1+primary+sibling;
        const double yield[]={1,1+primary,two,two+primary*child_given_primary};
        int best=0;
        for (int i=0;i<4;++i) {
            if (yield[i]*(cost[best]+preview_cost)>yield[best]*(cost[i]+preview_cost)) best=i;
        }
        return best+1;
    }
};

// Rows are pending, after primary, after sibling, after primary then child.
// A root-only action must not query the child. A preview can reconsider B1..4.
template<class Root,class Preview>
inline int dispatch(Action action, Draft& d, Root root, Preview preview) {
    d={};
    if (action==Action::ordinary) return 1;
    root(d);
    if (action==Action::root) return 2;
    return preview(d);
}

inline bool configure(W15KPlan& p,const Draft& d) noexcept {
    if (p.batch<1 || p.batch>4 || p.vocab<8 || !(p.temperature>=0) ||
        !std::isfinite(p.temperature)) return false;
    for (int i=0;i<p.batch;++i) p.row[i].count=0;
    p.lse=p.temperature>0;
    if (p.batch==1) return true;
    auto valid=[&](int id){return unsigned(id)<unsigned(p.vocab);};
    if (!valid(d.primary) || !(d.first_weight>0) || !std::isfinite(d.first_weight)) return false;
    p.row[0].id[p.row[0].count++]=d.primary;
    if (p.batch>=3) {
        if (!valid(d.sibling) || d.sibling==d.primary ||
            !(d.second_weight>0) || !std::isfinite(d.second_weight)) return false;
        p.row[0].id[p.row[0].count++]=d.sibling;
    }
    if (p.batch==4) {
        if (!valid(d.child)) return false;
        p.row[1].id[p.row[1].count++]=d.child;
    }
    return true;
}

// Each rejection subtracts q only on the proposed IDs and rescales all
// remaining masses equally. Collapse their complement to one bucket, then
// expand it with the masked Gumbel winner. Never reuse the unrestricted
// winner after a rejection. The acceptance RNG must be separate from the
// Gumbel seeds. Only positive proposal weights are supported here.
inline ts::Draw draw(const W15KResult& h,const W15KRow& row,float t,
                     double first,double second,std::span<const double> u) noexcept {
    const int n=row.count;
    if (n<0 || n>2 || !(t>=0) || !std::isfinite(t) || h.mask!=(1<<n)-1) return {};
    if (t==0) return {h.greedy.id,h.greedy_slot>=0,0};
    if (!n) return {h.sample.id,false,0};
    if (h.outside.id<0 || !(h.mass>0) || !std::isfinite(h.mass) ||
        !(h.outside_mass>=0 && h.outside_mass<=h.mass)) return {};
    std::array<ts::Proposal,2> raw{}, q{};
    std::array<double,3> p{};
    for (int i=0;i<n;++i) {
        raw[i]={row.id[i],i ? second : first};
        p[i]=std::exp(h.draft_logprob[i]);
    }
    p[n]=h.outside_mass/h.mass;
    if (!ts::FilterSiblings(std::span(raw).first(n),t,1,q)) return {};
    for (int i=0;i<n;++i) q[i].token=i;
    auto result=ts::SequentialResidual(std::span(p).first(n+1),std::span(q).first(n),u);
    if (result.token<0 || result.token>n) return {};
    result.token=result.token==n ? h.outside.id : row.id[result.token];
    return result;
}

struct Emission {
    int tokens[3]{}, count{}, attempts{}, accepted{}, retries{};
};

// Return an empty result on error, publish only this path. No state or KV
// mutation occurs here. Callers must discard unvisited speculative rows.
template<class Uniform>
inline Emission resolve(const W15KPlan& p,const Draft& d,std::span<const W15KResult> h,
                        int remaining,ts::Stops stops,Uniform uniform) {
    if (p.batch<1 || p.batch>4 || h.size()<unsigned(p.batch) || remaining<1) return {};
    Emission out{};
    int i=0;
    while (i>=0 && i<p.batch && out.count<3 && out.count<remaining) {
        const auto& r=p.row[i];
        if (r.count<0 || r.count>2) return {};
        std::array<double,5> u{};
        if (p.temperature>0 && r.count)
            for (int j=0;j<=2*r.count;++j) u[j]=uniform(i,j);
        const auto v=draw(h[i],r,p.temperature,i ? 1 : d.first_weight,d.second_weight,u);
        if (v.token<0 || v.token>=p.vocab) return {};
        out.tokens[out.count++]=v.token;
        out.attempts+=v.attempts;
        out.retries+=v.attempts>1;
        out.accepted+=v.accepted;
        if (!v.accepted || stops.end(v.token)) break;
        if (!i && v.token==d.primary) i=1;
        else if (!i && v.token==d.sibling) i=2;
        else if (i==1 && v.token==d.child) i=3;
        else return {};
        if (i>=p.batch) return {};
    }
    return out;
}
} // namespace sonder::backends::llamacpp::wave15n
