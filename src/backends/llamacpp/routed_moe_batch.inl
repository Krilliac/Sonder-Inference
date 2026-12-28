// Included in cpu_moe after Parallel. The caller has validated K1 geometry,
// checked the ISA, completed routing and notified the route observer.
static void EvaluateGrouped(const Layer& l, int m, float* y, Scratch& s,
                            RoutedMoeTeam& team, Phase* profile, Clock::time_point routed) {
    static_assert(blocks == 64 && width == 2048);
    const auto& bank = *l.bank;
    const int nt = team.num_threads();
    const int h = bank.ffn_dim / 32;
    struct Group {
        int id, size;
        int token[4], slot[4];
        float weight[4];
        const JInput* input[4];
        JQ8* hidden[4];
    };
    // At most eight distinct routed IDs plus shared. A top-2 route has
    // distinct IDs, so one group contains at most one slot per token.
    Group group[9]{};
    JInput prepared[4];
    int count = 0;
    for (int t = 0; t < m; ++t) {
        sonder_moe_prepare_j(&prepared[t], s.q.x_q8.data() + t * blocks, blocks);
        for (int k = 0; k < 3; ++k) {
            const int id = k ? 1 + s.routes[t].ids[k - 1] : 0;
            int i = 0;
            while (i < count && group[i].id != id) ++i;
            if (i == count) group[count++].id = id;
            auto& g = group[i];
            const int b = g.size++;
            g.token[b] = t;
            g.slot[b] = k;
            g.weight[b] = k ? s.routes[t].weights[k - 1] : l.shared_weight;
            g.input[b] = &prepared[t];
            g.hidden[b] = s.q.h_q8.data() + static_cast<std::size_t>(t * 3 + k) * h;
        }
    }
    Parallel(team, nt, [&](int tid, int n) {
        // Rotate remainder ownership for small/non-divisible hidden widths.
        for (int i = 0; i < count; ++i) {
            const auto& g = group[i];
            const auto* w = bank.experts[g.id].gate_up.data();
            const auto owner = static_cast<std::size_t>((tid + i) % n);
            const auto begin = owner * h / n, end = (owner + 1) * h / n;
            for (auto tile = begin; tile < end; ++tile) {
                JQ8* dest[4];
                for (int b = 0; b < g.size; ++b) dest[b] = g.hidden[b] + tile;
                sonder_moe_pair_j(g.size, w + tile * 4 * blocks, g.input,
                                  blocks, dest, bank.down_had32);
            }
        }
    });
    const auto packed = profile ? Clock::now() : Clock::time_point{};
    Parallel(team, nt, [&](int tid, int n) {
        // Each worker owns whole output panels. Buffer only two small strips
        // so an ID can span winner ranks without changing the addition order.
        constexpr int strip = 16;
        static_assert((width / 8) % (8 * strip) == 0);
        alignas(32) float part[2][4][strip * 8];
        const int begin = tid * (width / 8) / n, end = (tid + 1) * (width / 8) / n;
        for (int p = begin; p < end; p += strip) {
            for (int i = 0; i < count; ++i) {
                const auto& g = group[i];
                const JQ8* in[4];
                float* dest[4];
                for (int b = 0; b < g.size; ++b) {
                    const int t = g.token[b], k = g.slot[b];
                    in[b] = g.hidden[b];
                    dest[b] = k ? part[k - 1][t] : y + t * width + p * 8;
                }
                const auto* w = bank.experts[g.id].down.data() + static_cast<std::size_t>(p) * h;
                sonder_moe_down_j(g.size, w, in, h, strip, g.weight, dest);
            }
            for (int t = 0; t < m; ++t) {
                auto* dst = y + t * width + p * 8;
                for (int j = 0; j < strip * 8; ++j)
                    dst[j] = (dst[j] + part[0][t][j]) + part[1][t][j];
            }
        }
    });
    if (profile) {
        using Us = std::chrono::duration<double, std::micro>;
        profile->pair_us = Us(packed - routed).count();
        profile->down_us = Us(Clock::now() - packed).count();
    }
}
