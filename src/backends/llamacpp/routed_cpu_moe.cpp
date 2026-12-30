#include "routed_cpu_moe.hpp"
#include "routed_moe_geometry.hpp"
#if defined(SONDER_WAVE15I)
#include "wave21.hpp"
#endif
#if defined(SONDER_WAVE15J)
#include "routed_moe_batch.h"
#endif
#if defined(SONDER_WAVE15L)
#include "sonder_pq2_routed_group.h"
#endif
#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
#include "pq2_dispatch.hpp"
#include "sonder_hybrid_routed_group.h"
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>

namespace sonder::backends::llamacpp::cpu_moe {
using namespace predispatch;
using Clock = std::chrono::steady_clock;

bool Prepare(Layer& dst, const RoutedMoeLayerPacked& bank, std::span<const float> rows,
             std::span<const float> gamma, float eps, float shared_weight) {
    dst.bank = nullptr;
    if (bank.dim != width || bank.num_experts < 4 || bank.num_experts > 17 ||
        !moe_detail::Packed(bank) || !std::isfinite(eps) || eps < 0 ||
        !std::isfinite(shared_weight) || gamma.size() != width ||
        rows.size() != static_cast<std::size_t>(bank.num_experts - 1) * width) return false;
    const RoutedMoePair* first[16]{};
    for (int e = 1; e < bank.num_experts; ++e)
        first[e - 1] = bank.experts[e].gate_up.data();
    if (!predispatch::Prepare(dst.router, rows.data(), bank.num_experts - 1, first)) return false;
    dst.bank = &bank;
    dst.rows = rows.data();
    dst.gamma = gamma.data();
    dst.epsilon = eps;
    dst.shared_weight = shared_weight;
    return true;
}

template<class F>
static void Parallel(RoutedMoeTeam& team, int threads, const F& fn) {
    if (threads == 1) fn(0, 1);
    else team.Run(threads, [&fn](int t, int n) { fn(t, n); });
}

#if defined(SONDER_WAVE15J)
#include "routed_moe_batch.inl"
#endif

// Adaptive routes use the existing Q4 pair/down kernels with up to four routed
// experts plus shared expert 0. Keep the fixed top-2 grouped/PQ2 paths intact.
static void EvaluateAdaptive(const Layer& l, int m, float* y, Scratch& s,
                             RoutedMoeTeam& team, Phase* profile,
                             Clock::time_point start, Clock::time_point routed,
                             std::size_t pair_count, std::size_t down_count) {
    constexpr int slots = 1 + adaptive_moe::kMaxSelected;
    const auto& bank = *l.bank;
    const int nt = team.num_threads();
    const int h_blocks = bank.ffn_dim / 32;
    const auto pair = bank.down_had32 ? sonder_routed_moe_pair_had32_avx2 : sonder_routed_moe_pair_avx2;
    Parallel(team, nt, [&](int tid, int n) {
        for (std::size_t j = tid; j < pair_count; j += n) {
            const auto job = j / h_blocks;
            const auto tile = j % h_blocks;
            const auto tok = job / slots;
            const auto slot = job % slots;
            const auto& route = s.adaptive_routes[tok];
            if (slot > static_cast<std::size_t>(route.count)) continue;
            const int id = slot ? 1 + route.ids[slot - 1] : 0;
            pair(bank.experts[id].gate_up.data() + tile * 4 * blocks,
                 s.q.x_q8.data() + tok * blocks, blocks,
                 s.q.h_q8.data() + (tok * slots + slot) * h_blocks + tile);
        }
    });
    const auto packed = profile ? Clock::now() : Clock::time_point{};
    Parallel(team, nt, [&](int tid, int n) {
        for (std::size_t j = tid; j < down_count; j += n) {
            const auto tok = j / (width / 8);
            const auto panel = j % (width / 8);
            const auto& route = s.adaptive_routes[tok];
            for (int slot = 0; slot <= route.count; ++slot) {
                const int id = slot ? 1 + route.ids[slot - 1] : 0;
                const float weight = slot ? route.weights[slot - 1] : l.shared_weight;
                sonder_routed_moe_down_avx2(bank.experts[id].down.data() + panel * h_blocks,
                    s.q.h_q8.data() + (tok * slots + slot) * h_blocks,
                    h_blocks, y + j * 8, weight, slot != 0);
            }
        }
    });
    if (profile) {
        using Us = std::chrono::duration<double, std::micro>;
        *profile = {Us(routed - start).count(), Us(packed - routed).count(),
                    Us(Clock::now() - packed).count(), std::min(m, nt)};
    }
}

bool Evaluate(const Layer& l, int m, const float* x, float* y, Scratch& s,
              RoutedMoeTeam& team, Path path, Phase* profile) {
    const int nt = team.num_threads();
    if (!x || !y || !l.bank || !l.rows || !l.gamma || !std::isfinite(l.shared_weight) ||
        m < 1 || m > 8 ||
        (nt != 1 && nt != 2 && nt != 4 && nt != 8) || !HasRoutedMoeAvx2Support() ||
        l.bank->dim != width || l.router.experts < 3 || l.router.experts > 16 ||
        l.bank->num_experts != l.router.experts + 1 || !moe_detail::Packed(*l.bank)) return false;
    const auto& bank = *l.bank;
    const bool adaptive = l.adaptive_enabled;
    if (adaptive && !adaptive_moe::Valid(l.adaptive_policy, l.router.experts)) return false;
    for (int e = 0; e < l.router.experts; ++e)
        if (l.router.first[e] != bank.experts[e + 1].gate_up.data()) return false;
    const int h_blocks = bank.ffn_dim / 32;
    const auto tokens = static_cast<std::size_t>(m);
    std::size_t pair_count, down_count;
    if (!moe_detail::Product((adaptive ? 5 : 3) * tokens, h_blocks, pair_count) ||
        !moe_detail::Product(tokens, width / 8, down_count)) return false;
    s.q.Ensure(tokens, adaptive ? 5 : 3, width, bank.ffn_dim);
    const Hint hint = path == Path::T1 ? Hint::T1 : path == Path::T0 ? Hint::T0 : Hint::None;
    const int active = std::min(m, nt);
    bool ok[8]{};
    const auto start = profile ? Clock::now() : Clock::time_point{};
    // Whole tokens per lane, no nested team.Run. M=1 never enters the barrier.
    Parallel(team, active, [&](int t, int n) {
        for (int i = t; i < m; i += n) {
            auto* dst = s.q.x_q8.data() + i * blocks;
            const auto* row = x + i * width;
            ok[i] = path == Path::Separate
                ? Separate(l.rows, l.router.experts, row, l.gamma, l.epsilon, 2, dst, s.routes[i])
                : Fused(l.router, row, l.gamma, l.epsilon, 2, dst, s.routes[i], nullptr, hint);
        }
    });
    for (int i = 0; i < m; ++i) if (!ok[i]) return false;
    if (adaptive) {
        for (int i = 0; i < m; ++i) {
            if (!adaptive_moe::SelectLogits(
                    std::span<const float>(s.routes[i].logits, static_cast<std::size_t>(l.router.experts)),
                    l.adaptive_policy, s.adaptive_routes[i])) return false;
        }
    }
    if (l.route_observer != nullptr && l.layer_id >= 0) {
        int expert_ids[32]{};
        int count = 0;
        for (int i = 0; i < m; ++i) {
            if (adaptive) {
                for (int k = 0; k < s.adaptive_routes[i].count; ++k)
                    expert_ids[count++] = 1 + s.adaptive_routes[i].ids[k];
            } else {
                expert_ids[count++] = 1 + s.routes[i].ids[0];
                expert_ids[count++] = 1 + s.routes[i].ids[1];
            }
        }
        l.route_observer(l.route_observer_ctx, l.layer_id, expert_ids, count);
    }
    const auto routed = profile ? Clock::now() : Clock::time_point{};
    if (adaptive) {
        EvaluateAdaptive(l, m, y, s, team, profile, start, routed, pair_count, down_count);
        if (l.adaptive_counters)
            l.adaptive_counters->ObserveBatch(
                std::span<const adaptive_moe::Selection>(s.adaptive_routes.data(), tokens));
        return true;
    }
    if (m >= 1 && m <= 4 && l.pq2_routed_dispatch != nullptr) {
        int pq2_ids[4][3]{};
        float pq2_w[4][3]{};
        for (int i = 0; i < m; ++i) {
            pq2_ids[i][0] = 0;
            pq2_w[i][0] = l.shared_weight;
            pq2_ids[i][1] = 1 + s.routes[i].ids[0];
            pq2_w[i][1] = s.routes[i].weights[0];
            pq2_ids[i][2] = 1 + s.routes[i].ids[1];
            pq2_w[i][2] = s.routes[i].weights[1];
        }
        if (l.pq2_routed_dispatch(l.pq2_routed_ctx, l.layer_id, bank.num_experts, bank.ffn_dim,
                                  m, 3, pq2_ids, pq2_w,
                                  s.q.x_q8.data(), s.q.x_q8.size(),
                                  s.q.h_q8.data(), s.q.h_q8.size(),
                                  y, tokens * static_cast<std::size_t>(width))) {
            if (profile) {
                using Us = std::chrono::duration<double, std::micro>;
                const auto done = Clock::now();
                *profile = {Us(routed - start).count(), 0.0, Us(done - routed).count(), active};
            }
            return true;
        }
    }
#if defined(SONDER_WAVE15J)
    if (m >= 2 && m <= 4 && HasRoutedMoeAvx2Support()) {
        if (profile) {
            profile->dispatch_us = std::chrono::duration<double, std::micro>(routed - start).count();
            profile->dispatch_threads = active;
        }
        EvaluateGrouped(l, m, y, s, team, profile, routed);
        return true;
    }
#endif
    // Run winning experts before shared in the pair phase. Slots remain
    // [shared, winner 0, winner 1] for deterministic down accumulation.
    const auto pair = bank.down_had32 ? sonder_routed_moe_pair_had32_avx2 : sonder_routed_moe_pair_avx2;
    Parallel(team, nt, [&](int tid, int n) {
        for (std::size_t j = tid; j < pair_count; j += n) {
            const auto job = j / h_blocks;
            const auto tile = j % h_blocks;
            const auto tok = job / 3;
            const auto slot = (job + 1) % 3;
            const auto id = slot == 0 ? 0 : s.routes[tok].ids[slot - 1] + 1;
            pair(bank.experts[id].gate_up.data() + tile * 4 * blocks,
                 s.q.x_q8.data() + tok * blocks, blocks,
                 s.q.h_q8.data() + (tok * 3 + slot) * h_blocks + tile);
        }
    });
    const auto packed = profile ? Clock::now() : Clock::time_point{};
    Parallel(team, nt, [&](int tid, int n) {
#if defined(SONDER_WAVE15I)
        // Assign disjoint output panels. Group matching experts within each slot,
        // preserving the shared then first then second routed accumulation order.
        if (bank.down_had32 && m >= 2 && m <= 4 && HasRoutedMoeAvx2Support()) {
            const int begin = (width / 8) * tid / n;
            const int end = (width / 8) * (tid + 1) / n;
            for (int slot = 0; slot < 3; ++slot) {
                bool used[4]{};
                for (int first = 0; first < m; ++first) {
                    if (used[first]) continue;
                    const int id = slot ? 1 + s.routes[first].ids[slot - 1] : 0;
                    const RoutedMoeQ8* inputs[4];
                    float* outputs[4];
                    float weights[4];
                    int batch = 0;
                    for (int a = first; a < m; ++a) {
                        if (used[a] || (slot && 1 + s.routes[a].ids[slot - 1] != id)) continue;
                        used[a] = true;
                        inputs[batch] = s.q.h_q8.data() + static_cast<std::size_t>(a * 3 + slot) * h_blocks;
                        outputs[batch] = y + a * width + begin * 8;
                        weights[batch++] = slot ? s.routes[a].weights[slot - 1] : l.shared_weight;
                    }
                    const auto* w = bank.experts[id].down.data() + static_cast<std::size_t>(begin) * h_blocks;
                    w21_b5(batch, w, inputs, outputs, h_blocks, end - begin, weights, slot != 0);
                }
            }
            return;
        }
#endif
        for (std::size_t j = tid; j < down_count; j += n) {
            const auto tok = j / (width / 8);
            const auto panel = j % (width / 8);
            const auto& r = s.routes[tok];
            for (int k = 0; k < 3; ++k) {
                const int id = k ? 1 + r.ids[k - 1] : 0;
                const float weight = k ? r.weights[k - 1] : l.shared_weight;
                sonder_routed_moe_down_avx2(bank.experts[id].down.data() + panel * h_blocks,
                    s.q.h_q8.data() + (tok * 3 + k) * h_blocks, h_blocks, y + j * 8, weight, k != 0);
            }
        }
    });
    if (profile) {
        using Us = std::chrono::duration<double, std::micro>;
        *profile = {Us(routed - start).count(), Us(packed - routed).count(),
                    Us(Clock::now() - packed).count(), active};
    }
    return true;
}

bool Run(std::span<const Layer> layers, int n_cpu_moe, int m, std::span<float> state,
         Scratch& s, RoutedMoeTeam& team, Path path, std::span<Phase> profiles) {
    if (m < 1 || m > 8 || n_cpu_moe < 0 ||
        static_cast<std::size_t>(n_cpu_moe) > layers.size() ||
        (!profiles.empty() && profiles.size() < static_cast<std::size_t>(n_cpu_moe)) ||
        state.size() != static_cast<std::size_t>(m * width)) return false;
    if (!n_cpu_moe) return true;
    auto ranges_overlap = [](const float* a, std::size_t na, const float* b, std::size_t nb) noexcept {
        if (!a || !b || na == 0u || nb == 0u) return false;
        const auto ab = reinterpret_cast<std::uintptr_t>(a);
        const auto ae = ab + na * sizeof(float);
        const auto bb = reinterpret_cast<std::uintptr_t>(b);
        const auto be = bb + nb * sizeof(float);
        return ab < be && bb < ae;
    };
    if (ranges_overlap(state.data(), state.size(), s.delta.data(), s.delta.size())) return false;
    s.delta.resize(state.size());
    if (ranges_overlap(state.data(), state.size(), s.delta.data(), s.delta.size())) return false;
    for (int i = 0; i < n_cpu_moe; ++i) {
        if (!Evaluate(layers[i], m, state.data(), s.delta.data(), s, team, path,
                      profiles.empty() ? nullptr : &profiles[i])) return false;
        for (std::size_t j = 0; j < state.size(); ++j) state[j] += s.delta[j];
    }
    return true;
}

bool EvaluatePq2Routed(const Pq2Layer& layer,
                       int batch,
                       int slots,
                       const int (&ids)[4][3],
                       const float (&weights)[4][3],
                       const RoutedMoeQ8* x,
                       std::size_t nx,
                       RoutedMoeQ8* hidden,
                       std::size_t nh,
                       float* y,
                       std::size_t ny) noexcept {
#if defined(SONDER_WAVE15L)
    if (!layer.bank || layer.bank_bytes == 0u || !x || !hidden || !y ||
        !HasRoutedMoeAvx2Support() || batch < 1 || batch > 4 || slots < 1 || slots > 3) {
        return false;
    }
    SonderPQ2Routes plan{};
    plan.batch = batch;
    plan.slots = slots;
    plan.experts = layer.experts;
    plan.width = layer.width;
    plan.ffn = layer.ffn;
    plan.mode = layer.mode | (layer.down_had32 ? static_cast<int>(SONDER_PQ2_HAD32) : 0);
    for (int t = 0; t < batch; ++t) {
        for (int s = 0; s < slots; ++s) {
            plan.id[t][s] = ids[t][s];
            plan.weight[t][s] = weights[t][s];
        }
    }
    return sonder_pq2_routed_l(&plan, layer.bank, layer.bank_bytes, x, nx, hidden, nh, y, ny) == 1;
#else
    (void)layer; (void)batch; (void)slots; (void)ids; (void)weights;
    (void)x; (void)nx; (void)hidden; (void)nh; (void)y; (void)ny;
    return false;
#endif
}

#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
// Production hybrid Q4_0+PQ2_0 MoE placement & post-router execution hook (`SONDER_WAVE15M`).
bool EvaluateHybridRouted(const HybridRoutes& routes,
                          const HybridExpert* bank,
                          std::size_t nbank,
                          const RoutedMoeQ8* x,
                          std::size_t nx,
                          RoutedMoeQ8* hidden,
                          std::size_t nh,
                          float* y,
                          std::size_t ny) noexcept {
    if (!bank || !x || !hidden || !y || !HasRoutedMoeAvx2Support()) {
        return false;
    }
    return sonder_hybrid_moe_vcache(&routes, bank, nbank, x, nx, hidden, nh, y, ny, nullptr, nullptr) == 1;
}
#endif
} // namespace sonder::backends::llamacpp::cpu_moe
