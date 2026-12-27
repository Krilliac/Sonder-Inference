// CPU-only two-branch CPLM tree speculative decode engine (Wave-12 Lane 01 integration).
// No ownership of llama.cpp or CPLM state: caller preallocates vocabulary and document scratch
// once per worker; only `Plan` and its fixed row arrays live per slot.
//
// Features:
//   - Adaptive controller `E`: recent-24 trigram repeat ratio `R`, longest suffix match `m`,
//     per-slot EWMA bandit feedback `(A, B)`, hysteresis + forced probe, `OFF / CHAIN / TREE2`.
//   - Single-batch `[u, shared_trunk, branch_a(main), branch_c(scratch)]` packing with
//     strict bounds/prefix-free/stop/capacity validation before mutating `llama_batch`.
//   - Exact sequential sibling residual rejection (`TV = 0` in real arithmetic).
//   - Transactional `Stage / ResolveVerificationAndRollback / Abort` over
//     `llama_memory_seq_cp` / `llama_memory_seq_rm` + `CplmSession::Truncate` (never `seq_keep`).
#pragma once

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>

#if defined(CPLM_TREE_SPEC_NATIVE)
#include "cplm_sidecar.hpp"
#include "llama.h"
#endif

namespace sonder::backends::llamacpp::tree_spec {

using Id = std::int32_t;
inline constexpr int K = 5;
inline constexpr int MaxRows = 1 + 2 * K;
static_assert(MaxRows <= 16);

struct Stops {
    Id sep = 15;
    Id eos = -1;
    [[nodiscard]] bool end(Id t) const noexcept { return t == sep || t == eos; }
};

struct Path {
    std::array<Id, K> token{};
    std::array<double, K> mass{};  // total pointer weight below each edge
    int len = 0;
};

[[nodiscard]] inline int Common(const Path& a, const Path& b) noexcept {
    int n = 0;
    while (n < a.len && n < b.len && a.token[static_cast<std::size_t>(n)] == b.token[static_cast<std::size_t>(n)]) {
        ++n;
    }
    return n;
}

enum class Mode : int { OFF, CHAIN, TREE2 };

struct Choice {
    Mode mode{};
    int k{};
};

struct Features {
    double gate{};
    double entropy{};
    int nodes{};
    int depth{};
    double gain{};
    int leaves{};
    double rho{};
    int suffix{};
    double repetition{};
};

// Fraction of the last 24 completed trigrams seen earlier in this document.
// Fixed lookback for queries; history can be arbitrarily long.
[[nodiscard]] inline double Repetition(std::span<const Id> doc) noexcept {
    if (doc.size() < 4u) {
        return 0.0;
    }
    const auto window = std::min<std::size_t>(24u, doc.size() - 2u);
    int hits = 0;
    for (auto end = doc.size() - window; end < doc.size(); ++end) {
        for (std::size_t j = 2u; j < end; ++j) {
            if (doc[j] == doc[end] && doc[j - 1u] == doc[end - 1u] && doc[j - 2u] == doc[end - 2u]) {
                ++hits;
                break;
            }
        }
    }
    return static_cast<double>(hits) / static_cast<double>(window);
}

struct Draft {
    Path a{};
    Path b{};
    Features f{};  // input to the controller, before Limit
    [[nodiscard]] int Nodes() const noexcept { return a.len + b.len - Common(a, b); }
    void Limit(Choice c) noexcept {
        const int k = (c.mode == Mode::OFF) ? 0 : std::clamp(c.k, 0, K);
        a.len = std::min(a.len, k);
        b.len = (c.mode == Mode::TREE2) ? std::min(b.len, k) : 0;
        if (Common(a, b) == std::min(a.len, b.len)) {
            if (a.len < b.len) {
                a = b;
            }
            b.len = 0;
        }
    }
};

struct Controller {
    // Feedback is per slot, never pooled across unrelated users or documents.
    double alpha = 0.35;
    double margin = 0.0;
    Mode last = Mode::OFF;
    int skipped = 0;

    Choice Select(const Features& f) noexcept {
        if (f.nodes < 1 || f.depth < 1 || f.depth > K || f.leaves < 1 ||
            !std::isfinite(f.gate + f.entropy + f.rho + f.gain + f.repetition)) {
            return {};
        }
        const double signal = 0.50 * f.repetition + 0.30 * alpha + 0.10 * f.gate +
                              0.10 * (1.0 - f.entropy) + 0.10 * margin;
        const double hurdle = (last == Mode::OFF) ? 0.14 : 0.10;
        if (skipped < 7 && signal < hurdle) {
            ++skipped;
            last = Mode::OFF;
            return {};
        }
        skipped = 0;
        const int cap = (signal >= 0.44) ? K : (signal >= 0.36) ? 3 : (signal >= 0.30) ? 2 : 1;
        const int k = std::min(cap, f.depth);
        const bool fork = (f.leaves == 2) && (signal >= ((last == Mode::TREE2) ? 0.31 : 0.36));
        last = fork ? Mode::TREE2 : Mode::CHAIN;
        return {last, k};
    }

    void Observe(int accepted, int nodes, double cost_ratio) noexcept {
        if (nodes <= 0 || accepted < 0 || accepted > nodes || !std::isfinite(cost_ratio)) {
            return;
        }
        alpha += 0.25 * (static_cast<double>(accepted) / static_cast<double>(nodes) - alpha);
        const double return_per_row = (1.0 + static_cast<double>(accepted) - cost_ratio) / static_cast<double>(nodes);
        margin += 0.25 * (std::clamp(return_per_row, -1.0, 1.0) - margin);
    }
};

// Default cost in ms reproduces the Wave 11 3.05B component scenario.
struct Cost {
    static constexpr double baseline() noexcept { return 28.8886; }
    [[nodiscard]] double operator()(int n, bool fork) const noexcept {
        const double rows = 1.0 + static_cast<double>(n);
        const double attn = (rows <= 4.0) ? (7.943 + (rows - 1.0) * (17.395 - 7.943) / 3.0)
                            : (rows <= 8.0) ? (17.395 + (rows - 4.0) * (24.136 - 17.395) / 4.0)
                                            : (24.136 + (rows - 8.0) * (40.787 - 24.136) / 8.0);
        return 20.0 + attn + 0.9456 * rows + 1.5 * static_cast<double>(n) + (fork ? 0.20 : 0.0) + 0.025;
    }
};

struct Anchor {
    Path span{};
    double weight{};
    int match{};
};

template <class Real>
struct PointerRow {
    std::span<const Real> ind;
    std::span<const Real> sym;  // active slices only, no stale workspace tail
    double log_w_ind{};
    double lp_pending{};
    double gate{};
};

// Exact span aggregation with caller-owned document scratch. The candidate table is not a
// verification tree. Never keep pointers to a recycled score workspace.
template <class Real, class Price = Cost>
bool BuildDraftTree(std::span<const Id> doc, Id pending, int k, Stops stop,
                    PointerRow<Real> row, std::span<Anchor> scratch, Draft& out,
                    bool refine = false, Price cost = {}) {
    out = {};
    if (pending < 0 || stop.sep < 0 || k < 0 || k > K) {
        return false;
    }
    if (k == 0 || doc.empty() || stop.end(pending)) {
        return true;
    }
    if (row.ind.size() != doc.size() - 1u || row.sym.size() != doc.size() ||
        scratch.size() < doc.size() - 1u || !(row.gate >= 0.0 && row.gate <= 1.0) ||
        !std::isfinite(row.lp_pending)) {
        return false;
    }
    std::size_t n = 0u;
    double total = 0.0;
    double direct = 0.0;
    int longest_live = 0;
    auto& f = out.f;
    f.gate = row.gate;
    if (refine) {
        f.repetition = Repetition(doc);
    }
    for (std::size_t i = 0u; i < doc.size(); ++i) {
        if (doc[i] < 0 || (i > 0u && stop.end(doc[i])) || doc[i] == stop.eos) {
            return false;
        }
        if (i == 0u || doc[i] != pending) {
            continue;
        }
        int match = 1;
        while (match < K && i >= static_cast<std::size_t>(match) &&
               doc[i - static_cast<std::size_t>(match)] == doc[doc.size() - static_cast<std::size_t>(match)]) {
            ++match;
        }
        const double raw = std::exp(row.log_w_ind + static_cast<double>(row.ind[i - 1u]));
        const double w = raw + ((doc[i - 1u] == doc.back())
                                    ? 1e-4 * (1.0 + std::exp(static_cast<double>(row.sym[i])))
                                    : 0.0);
        if (!std::isfinite(w)) {
            return false;
        }
        if (w == 0.0) {
            continue;
        }
        f.suffix = std::max(f.suffix, match);
        direct += raw;
        total += w;
        Anchor& item = scratch[n++];
        item = {};
        item.weight = w;
        item.match = match;
        for (auto j = i + 1u; j < doc.size() && item.span.len < k; ++j) {
            item.span.token[static_cast<std::size_t>(item.span.len++)] = doc[j];
        }
        if (item.span.len > 0) {
            longest_live = std::max(longest_live, match);
        }
    }
    if (n == 0u) {
        return true;
    }
    if (!std::isfinite(total)) {
        return false;
    }
    f.rho = std::min(0.99, 0.06 + 0.67 * std::min(1.0, direct / std::max(std::exp(row.lp_pending), 1e-30)) +
                               0.27 * row.gate);
    // A long literal match can justify a proposal even if D predicted none.
    // This changes only the proposal, never the target or the residual rule.
    if (refine && longest_live >= 3) {
        std::size_t kept = 0u;
        total = 0.0;
        for (std::size_t i = 0u; i < n; ++i) {
            if (scratch[i].match != longest_live || scratch[i].span.len == 0) {
                continue;
            }
            total += scratch[i].weight;
            scratch[kept++] = scratch[i];
        }
        n = kept;
        f.rho = std::max(f.rho, 1.0 - 1.0 / static_cast<double>(longest_live));
    }
    if (refine) {
        f.rho = std::max(f.rho, 0.8 * f.repetition);
    }
    auto less = [](const Anchor& x, const Anchor& y) noexcept {
        if (x.span.len != y.span.len) {
            return x.span.len > y.span.len;
        }
        return x.span.token < y.span.token;
    };
    auto data = scratch.first(n);
    std::sort(data.begin(), data.end(), less);
    std::size_t unique = 0u;
    for (std::size_t i = 0u; i < n; ++i) {
        if (unique > 0u && !less(data[unique - 1u], data[i])) {
            data[unique - 1u].weight += data[i].weight;
        } else {
            data[unique] = data[i];
            ++unique;
        }
    }
    data = data.first(unique);
    std::size_t live = 0u;
    double z = 0.0;
    for (auto& x : data) {
        x.weight /= total;
        if (x.span.len > 0 && x.weight > 0.0) {
            z += x.weight;
            ++live;
        }
    }
    if (live == 0u) {
        f.entropy = 1.0;
    }
    if (live > 1u) {
        for (const auto& x : data) {
            if (x.span.len > 0 && x.weight > 0.0) {
                const auto prob = x.weight / z;
                f.entropy -= prob * std::log(prob);
            }
        }
        f.entropy /= std::log(static_cast<double>(live));
    }
    Path a{};
    Path b{};
    for (Path* p : {&a, &b}) {
        double best = 0.0;
        for (const auto& x : data) {
            const auto& s = x.span;
            if (s.len == 0 || (p == &b && Common(s, a) == std::min(s.len, a.len))) {
                continue;
            }
            if (x.weight > best) {
                *p = s;
                best = x.weight;
            }
        }
        for (const auto& x : data) {
            for (int j = 0, m = Common(*p, x.span); j < m; ++j) {
                p->mass[static_cast<std::size_t>(j)] += x.weight;
            }
        }
    }
    const double base = cost.baseline();
    f.gain = base / cost(0, false);
    const int shared = Common(a, b);
    for (int i = 0; i <= a.len; ++i) {
        for (int j = 0; j <= b.len; ++j) {
            const int both = std::min({shared, i, j});
            const bool fork = (i > both) && (j > both);
            const int nodes = i + j - both;
            double expected = 1.0;
            for (int d = 0; d < i; ++d) {
                expected += f.rho * a.mass[static_cast<std::size_t>(d)] * std::pow(0.83, d);
            }
            for (int d = both; d < j; ++d) {
                expected += f.rho * b.mass[static_cast<std::size_t>(d)] * std::pow(0.83, d);
            }
            const double gain = expected * base / cost(nodes, fork);
            if (gain <= f.gain) {
                continue;
            }
            f.nodes = nodes;
            f.depth = std::max(i, j);
            f.leaves = fork ? 2 : 1;
            f.gain = gain;
            out.a = a;
            out.a.len = i;
            out.b = b;
            out.b.len = j;
            if (!fork) {
                if (i < j) {
                    out.a = out.b;
                }
                out.b.len = 0;
            }
        }
    }
    return true;
}

[[nodiscard]] inline bool Normalize(std::span<double> p) noexcept {
    double z = 0.0;
    for (double w : p) {
        if (!(w >= 0.0)) {
            return false;
        }
        z += w;
    }
    if (!(z > 0.0) || !std::isfinite(z)) {
        return false;
    }
    for (double& w : p) {
        w /= z;
    }
    return true;
}

// In-place logits -> probabilities, after all application-specific filters.
// Sorting scratch is caller-owned. Ties use ascending token id.
[[nodiscard]] inline bool Target(std::span<double> p, std::span<Id> order, double t, double top_p) {
    if (p.empty() || p.size() > static_cast<std::size_t>(INT32_MAX) ||
        !(top_p > 0.0 && top_p <= 1.0) || !std::isfinite(t) || t < 0.0) {
        return false;
    }
    Id best = 0;
    const Id v = static_cast<Id>(p.size());
    for (Id i = 0; i < v; ++i) {
        const auto idx = static_cast<std::size_t>(i);
        if (std::isnan(p[idx])) {
            return false;
        }
        if (p[idx] > p[static_cast<std::size_t>(best)]) {
            best = i;
        }
    }
    if (!std::isfinite(p[static_cast<std::size_t>(best)])) {
        return false;
    }
    if (t == 0.0) {
        std::fill(p.begin(), p.end(), 0.0);
        p[static_cast<std::size_t>(best)] = 1.0;
        return true;
    }
    const double high = p[static_cast<std::size_t>(best)];
    for (double& x : p) {
        x = std::exp((x - high) / t);
    }
    if (!Normalize(p)) {
        return false;
    }
    if (top_p == 1.0) {
        return true;
    }
    if (order.size() < p.size()) {
        return false;
    }
    order = order.first(p.size());
    for (Id i = 0; i < v; ++i) {
        order[static_cast<std::size_t>(i)] = i;
    }
    std::sort(order.begin(), order.end(), [&](Id x, Id y) noexcept {
        const double px = p[static_cast<std::size_t>(x)];
        const double py = p[static_cast<std::size_t>(y)];
        return (px == py) ? (x < y) : (px > py);
    });
    double mass = 0.0;
    for (Id i : order) {
        const auto idx = static_cast<std::size_t>(i);
        if (mass >= top_p) {
            p[idx] = 0.0;
        } else {
            mass += p[idx];
        }
    }
    return Normalize(p);
}

struct Proposal {
    Id token{};
    double weight{};
};

struct Draw {
    Id token = -1;
    bool accepted{};
    int attempts{};
};

[[nodiscard]] inline bool Uniform(double x) noexcept { return x >= 0.0 && x < 1.0; }

[[nodiscard]] inline Id Sample(std::span<const double> p, double u) noexcept {
    if (!Uniform(u)) {
        return -1;
    }
    double s = 0.0;
    Id last = -1;
    for (std::size_t i = 0u; i < p.size(); ++i) {
        if (p[i] > 0.0) {
            last = static_cast<Id>(i);
        }
        s += p[i];
        if (s > u) {
            return last;
        }
    }
    return last;
}

// `p` is disposable normalized residual storage. Random order is essential:
// masses describe a draw, not a deterministic ordering of the leaves (`TV = 0`).
[[nodiscard]] inline Draw SequentialResidual(std::span<double> p, std::span<const Proposal> siblings,
                                             std::span<const double> u) noexcept {
    const auto n = siblings.size();
    if (n > 3u || p.size() > static_cast<std::size_t>(INT32_MAX) ||
        u.size() < 2u * n + 1u || !Normalize(p)) {
        return {};
    }
    std::array<double, 3> w{};
    for (std::size_t i = 0u; i < n; ++i) {
        const auto [token, weight] = siblings[i];
        if (token < 0 || static_cast<std::size_t>(token) >= p.size() ||
            !std::isfinite(weight) || weight < 0.0) {
            return {};
        }
        for (std::size_t j = 0u; j < i; ++j) {
            if (siblings[j].token == token) {
                return {};
            }
        }
        w[i] = weight;
    }
    int attempts = 0;
    while (attempts < static_cast<int>(n)) {
        auto q = w;
        if (!Normalize(q)) {
            if (attempts == 0 || w[0] != 0.0 || w[1] != 0.0 || w[2] != 0.0) {
                return {};
            }
            break;
        }
        const auto k = static_cast<std::size_t>(2 * attempts);
        const Id pick = Sample(q, u[k]);
        if (pick < 0 || !Uniform(u[k + 1u])) {
            return {};
        }
        const auto pick_idx = static_cast<std::size_t>(pick);
        const Id y = siblings[pick_idx].token;
        const auto y_idx = static_cast<std::size_t>(y);
        ++attempts;
        if (p[y_idx] >= q[pick_idx] || u[k + 1u] < p[y_idx] / q[pick_idx]) {
            return {y, true, attempts};
        }
        for (std::size_t i = 0u; i < n; ++i) {
            double& r = p[static_cast<std::size_t>(siblings[i].token)];
            r = std::max(0.0, r - q[i]);
        }
        if (!Normalize(p)) {
            return {};
        }
        w[pick_idx] = 0.0;
    }
    return {Sample(p, u[2u * n]), false, attempts};
}

// Each row identifies an output by its ORIGINAL `llama_batch` index. Scratch
// sequence IDs must be leased exclusively from the same unified context.
struct Row {
    Id token{};
    Id pos{};
    Id batch_index{};
    int parent = -1;
    int mask = 0;  // laminar descendant leaf bitmask (bit 0 = main_id, bit 1 = fork_id)
    double weight{};
    bool shared{};
    bool secondary{};
};

enum class Phase { empty, emitted, staged, committed, aborted, poisoned };

struct Plan {
    std::array<Row, MaxRows> rows{};
    int count{};
    Id main_id{};
    Id fork_id = -1;
    Id base{};
    Id split{};
    Stops stop{};
    Phase phase{};
    [[nodiscard]] bool branched() const noexcept { return fork_id >= 0; }
    [[nodiscard]] bool is_poisoned() const noexcept { return phase == Phase::poisoned; }
};

struct Capacity {
    int rows{};
    int ids_per_row{};
    int sequences{};
    int context{};
    bool unified{};
};

// Maps a selected TREE2 budget B in {1, 2, 3, 4} to total draft nodes (B - 1).
// B == 1 is deliberate abstention (0 draft nodes; execute ordinary single-token decode).
[[nodiscard]] constexpr int Tree2DraftNodesForBudget(int budget_b) noexcept {
    if (budget_b <= 1) return 0;
    if (budget_b == 2) return 1;
    if (budget_b == 3) return 2;
    return 3;
}

[[nodiscard]] constexpr bool IsTree2BudgetAbstention(bool budget_active, int budget_b) noexcept {
    return budget_active && budget_b <= 1;
}

// `Batch` has `llama_batch`'s ABI fields. No batch or plan changes on error.
// Caller supplies actual allocation limits, including width (not `n_seq_max`).
template <class Batch>
bool EmitLlamaBatchTreePlan(Batch& b, Capacity cap, Id main_id, Id fork_id,
                            Id base, Id pending, const Draft& d, Stops stop, Plan& plan) noexcept {
    const auto& a = d.a;
    const auto& c = d.b;
    if (plan.phase != Phase::empty || main_id < 0 || main_id >= cap.sequences ||
        base < 0 || pending < 0 || stop.sep < 0 || stop.eos == stop.sep ||
        b.n_tokens < 0 || b.n_tokens > cap.rows || !b.pos || !b.token || !b.logits ||
        !b.seq_id || !b.n_seq_id || cap.ids_per_row < 1 ||
        a.len < 0 || a.len > K || c.len < 0 || c.len > K ||
        (a.len == 0 && c.len > 0) || (stop.end(pending) && a.len > 0)) {
        return false;
    }
    const int common = Common(a, c);
    const bool branch = c.len > 0;
    if (branch && (!cap.unified || cap.ids_per_row < 2 || fork_id < 0 ||
                   fork_id >= cap.sequences || main_id == fork_id ||
                   common == std::min(a.len, c.len))) {
        return false;
    }
    const int n = 1 + a.len + c.len - common;
    if (n > cap.rows - b.n_tokens || cap.context <= base ||
        std::max(a.len, c.len) >= cap.context - base) {
        return false;
    }
    for (int i = 0; i < b.n_tokens; ++i) {
        if (!b.seq_id[i] || b.n_seq_id[i] < 1 || b.n_seq_id[i] > cap.ids_per_row) {
            return false;
        }
        for (int j = 0; j < b.n_seq_id[i]; ++j) {
            const auto id = b.seq_id[i][j];
            if (id == main_id || (branch && id == fork_id)) {
                return false;
            }
        }
    }
    for (int i = 0; i < n; ++i) {
        if (!b.seq_id[b.n_tokens + i]) {
            return false;
        }
    }
    Plan tmp{};
    tmp.base = base;
    tmp.main_id = main_id;
    tmp.fork_id = branch ? fork_id : -1;
    tmp.split = base + 1 + common;
    tmp.stop = stop;
    tmp.phase = Phase::emitted;
    tmp.rows[0] = {pending, base, b.n_tokens, -1, branch ? 3 : 1, 1.0, branch, false};
    tmp.count = 1;
    std::array<int, 2> tips{0, 0};
    for (const auto* path : {&a, &c}) {
        const bool second = (path == &c);
        const int leaf_bit = second ? 2 : 1;
        int parent = second ? common : 0;
        for (int i = second ? common : 0; i < path->len; ++i) {
            const auto pi = static_cast<std::size_t>(i);
            const Id t = path->token[pi];
            const double w = path->mass[pi];
            if (t < 0 || !(w > 0.0) || !std::isfinite(w) || (stop.end(t) && i + 1 < path->len)) {
                return false;
            }
            const int r = tmp.count++;
            const bool is_shared = (i < common) && branch;
            tmp.rows[static_cast<std::size_t>(r)] = {
                t, base + i + 1, b.n_tokens + r, parent,
                is_shared ? 3 : leaf_bit, w, is_shared, second};
            parent = r;
        }
        if (second) {
            tips[1] = parent;
        } else {
            tips[0] = parent;
        }
    }
    // Wave-14 lane07 laminar invariant: every leaf tip must carry ONLY its own descendant bit
    // (rejects duplicate or proper-prefix leaves even for degenerate caller-built Drafts).
    if (tmp.rows[static_cast<std::size_t>(tips[0])].mask != 1) {
        return false;
    }
    if (branch && tmp.rows[static_cast<std::size_t>(tips[1])].mask != 2) {
        return false;
    }
    for (int i = 0; i < tmp.count; ++i) {
        const auto& r = tmp.rows[static_cast<std::size_t>(i)];
        const auto j = r.batch_index;
        b.token[j] = r.token;
        b.pos[j] = r.pos;
        b.logits[j] = 1;
        b.n_seq_id[j] = r.shared ? 2 : 1;
        b.seq_id[j][0] = r.secondary ? fork_id : main_id;
        if (r.shared) {
            b.seq_id[j][1] = fork_id;
        }
    }
    b.n_tokens += tmp.count;
    plan = tmp;
    return true;
}

// Releases all scratch leases unconditionally so one failed rm never leaks remaining leases.
template <class Mem>
bool ReleaseScratch(const Plan& p, Mem& m) noexcept {
    if (!p.branched()) {
        return true;
    }
    return m.rm(p.fork_id, 0, -1) && m.prefix(p.fork_id, 0);
}

// `Mem` contract: `prefix(id, len)` checks bounds of a known dense sequence;
// `rm(id, lo, hi)` and `cp(src, dst, lo, hi)` use half-open ranges (`-1` means end).
// `cp` may be `void` in `llama.cpp`, hence mandatory postconditions below.
// Occupied-lease precheck runs before any copy so a busy lease is left completely untouched.
template <class Mem>
bool Stage(Plan& p, Mem& m) noexcept {
    if (p.phase != Phase::emitted || !m.prefix(p.main_id, p.base) ||
        (p.branched() && !m.prefix(p.fork_id, 0))) {
        return false;
    }
    p.phase = Phase::staged;
    if (p.branched() && p.base > 0) {
        m.cp(p.main_id, p.fork_id, 0, p.base);
        if (!m.prefix(p.fork_id, p.base)) {
            p.phase = ReleaseScratch(p, m) ? Phase::aborted : Phase::poisoned;
            return false;
        }
    }
    return true;
}

template <class Mem, class Session>
bool Abort(Plan& p, Mem& m, Session& s) noexcept {
    if (p.phase != Phase::staged) {
        return false;
    }
    const auto base = static_cast<std::size_t>(p.base);
    if (s.size() >= base) {
        s.Truncate(base);
    }
    const bool a = m.rm(p.main_id, p.base, -1);
    const bool b = ReleaseScratch(p, m);
    const bool ok = a && b && m.prefix(p.main_id, p.base) && s.size() == base;
    p.phase = ok ? Phase::aborted : Phase::poisoned;
    return ok;
}

struct Result {
    bool ok{};
    bool switched{};
    bool eos{};
    int consumed{};
    Id pending = -1;            // correction or bonus, NOT YET represented by KV or keys
    std::array<int, K + 1> path{};  // selected row indices, including pending input
};

// Wave-14 lane07 laminar single-copy [S, H) scratch-winner promotion.
// Verifies the selected path chain and removes the primary suffix at S before copying
// [S, H) from the winning scratch lease in exactly one `cp`. Releases all scratch leases.
template <class Mem>
bool Collapse(Plan& p, Mem& m, const Result& r) noexcept {
    if (p.phase != Phase::staged || r.consumed < 1 || r.consumed > p.count ||
        r.consumed > static_cast<int>(r.path.size())) {
        return false;
    }
    int prev = -1;
    const Id keep = p.base + r.consumed;
    Id split = keep;
    for (int d = 0; d < r.consumed; ++d) {
        const int idx = r.path[static_cast<std::size_t>(d)];
        if (idx < 0 || idx >= p.count) {
            return false;
        }
        const Row& row = p.rows[static_cast<std::size_t>(idx)];
        if (row.parent != prev) {
            return false;
        }
        if ((row.mask & 1) == 0 && row.pos < split) {
            split = row.pos;
        }
        prev = idx;
    }
    if (!m.rm(p.main_id, split, -1) || !m.prefix(p.main_id, split)) {
        return false;
    }
    if (split < keep) {
        const unsigned last_mask = static_cast<unsigned>(p.rows[static_cast<std::size_t>(prev)].mask);
        if ((last_mask & 2u) == 0u || !p.branched()) {
            return false;
        }
        if (!m.rm(p.fork_id, keep, -1) || !m.prefix(p.fork_id, keep)) {
            return false;
        }
        m.cp(p.fork_id, p.main_id, split, keep);
    }
    if (!m.prefix(p.main_id, keep) || !ReleaseScratch(p, m)) {
        return false;
    }
    p.phase = Phase::committed;
    return true;
}

// Call only after successful decode. `step(row, children, need_sample, draw)`
// appends exactly this row to `s`, then scores/samples it if requested.
template <class Mem, class Session, class Step>
Result ResolveVerificationAndRollback(Plan& p, Mem& m, Session& s, Step&& step,
                                      int budget = K + 2) {
    if (p.phase != Phase::staged) {
        return {};
    }
    auto fail = [&]() noexcept {
        Abort(p, m, s);
        return Result{};
    };
    if (budget <= 0 || s.size() < static_cast<std::size_t>(p.base)) {
        return fail();
    }
    s.Truncate(static_cast<std::size_t>(p.base));
    Result result{};
    int node = 0;
    try {
        while (true) {
            const Row& r = p.rows[static_cast<std::size_t>(node)];
            result.path[static_cast<std::size_t>(result.consumed++)] = node;
            result.switched = r.secondary;
            result.eos = (r.token == p.stop.eos);
            const bool need = !result.eos && result.consumed < budget;
            std::array<Proposal, 2> children{};
            std::size_t n = 0u;
            for (int j = node + 1; j < p.count; ++j) {
                const auto& cand = p.rows[static_cast<std::size_t>(j)];
                if (cand.parent == node) {
                    children[n++] = {cand.token, cand.weight};
                }
            }
            Draw y{};
            if (!step(r, std::span<const Proposal>(children.data(), n), need, y) ||
                s.size() != static_cast<std::size_t>(r.pos) + 1u) {
                return fail();
            }
            if (!need) {
                break;
            }
            if (y.token < 0) {
                return fail();
            }
            if (!y.accepted) {
                result.pending = y.token;
                break;
            }
            int next = -1;
            for (int j = node + 1; j < p.count; ++j) {
                const auto& cand = p.rows[static_cast<std::size_t>(j)];
                if (cand.parent == node && cand.token == y.token) {
                    next = j;
                }
            }
            if (next < 0) {
                return fail();
            }
            node = next;
        }
    } catch (...) {
        Abort(p, m, s);
        throw;
    }
    if (!Collapse(p, m, result)) {
        return fail();
    }
    result.ok = true;
    return result;
}

// Pass a slot-local source of fresh U[0,1) values. Sampling processors that
// alter the target must already have been applied to `logits`.
template <class UniformSource>
Draw VerifyRow(std::span<double> logits, std::span<Id> order, double temperature,
               double top_p, std::span<const Proposal> kids, UniformSource&& next) {
    if (kids.size() > 3u || !Target(logits, order, temperature, top_p)) {
        return {};
    }
    if (temperature == 0.0) {
        const auto best = static_cast<Id>(std::max_element(logits.begin(), logits.end()) - logits.begin());
        for (const auto& x : kids) {
            if (x.token == best) {
                return {best, true, 0};
            }
        }
        return {best, false, 0};
    }
    std::array<double, 7> u{};
    for (std::size_t i = 0u; i < 2u * kids.size() + 1u; ++i) {
        u[i] = next();
    }
    return SequentialResidual(logits, kids, u);
}

#if defined(CPLM_TREE_SPEC_NATIVE)
struct LlamaMemory {
    llama_memory_t mem{};
    [[nodiscard]] bool prefix(Id id, Id n) const noexcept {
        return llama_memory_seq_pos_min(mem, id) == (n > 0 ? 0 : -1) &&
               llama_memory_seq_pos_max(mem, id) == n - 1;
    }
    [[nodiscard]] bool rm(Id id, Id lo, Id hi) const noexcept {
        return llama_memory_seq_rm(mem, id, lo, hi);
    }
    void cp(Id a, Id b, Id lo, Id hi) const noexcept {
        llama_memory_seq_cp(mem, a, b, lo, hi);
    }
};

template <class Sampler>
struct CplmStep {
    llama_context* ctx{};
    const CplmHead& head;
    CplmSession& session;
    CplmWorkspace& ws;
    std::span<float> output{};
    const float* lm_mean{};
    float softcap{};
    Sampler& sample;
    CplmScoreResult score{};

    bool operator()(const Row& row, std::span<const Proposal> children, bool need, Draw& y) {
        if (!ctx || output.size() != head.config().vocab_size ||
            session.size() != static_cast<std::size_t>(row.pos)) {
            return false;
        }
        const auto* h = llama_get_embeddings_ith(ctx, row.batch_index);
        const auto* z = llama_get_logits_ith(ctx, row.batch_index);
        if (!h || !z || !head.Score(session, ws, h, row.token, z, lm_mean, softcap,
                                    output.data(), score, true, nullptr)) {
            return false;
        }
        if (need) {
            y = sample(std::span<const float>(output), children);
        }
        return !need || y.token >= 0;
    }
};
#endif

}  // namespace sonder::backends::llamacpp::tree_spec
