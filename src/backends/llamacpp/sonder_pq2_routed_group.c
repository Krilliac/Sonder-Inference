// Serial, allocation-free reference scheduler. A parallel caller can partition
// the same pair tiles and output strips with a barrier between the two loops.
#include "sonder_pq2_routed_group.h"
#include <math.h>
_Static_assert(sizeof(size_t) >= 8, "64-bit size_t required");
typedef struct {
    int id, count, token[4], slot[4];
    const JQ8* in[4];
    JQ8* h[4];
    float route[4];
} GroupL;

int sonder_pq2_routed_l(const SonderPQ2Routes* p, const uint8_t* bank, size_t bytes,
                        const JQ8* x, size_t nx, JQ8* hidden, size_t nh, float* y, size_t ny) {
    if (!p || !bank || !x || !hidden || !y || p->batch < 1 || p->batch > 4 ||
        p->slots < 1 || p->slots > 3 || p->experts < p->slots ||
        p->width <= 0 || p->width % 128 || p->ffn <= 0 || p->ffn % 128 ||
        (unsigned)p->mode > 3) return 0;
    const size_t d = (size_t)p->width, h = (size_t)p->ffn;
    const size_t matrix = d / 128 * h * 34;
    if ((size_t)p->experts > bytes / 3 / matrix || nx < d / 32 * p->batch ||
        nh < h / 32 * p->slots * p->batch || ny < d * p->batch) return 0;
    GroupL group[12];
    int n = 0;
    for (int t = 0; t < p->batch; ++t) {
        for (int r = 0; r < p->slots; ++r) {
            const int id = p->id[t][r];
            if (id < 0 || id >= p->experts || !isfinite(p->weight[t][r])) return 0;
            for (int s = 0; s < r; ++s) if (id == p->id[t][s]) return 0;
            int i = 0;
            while (i < n && group[i].id != id) ++i;
            GroupL* g = &group[i];
            if (i == n) {
                ++n;
                g->id = id;
                g->count = 0;
            }
            const int b = g->count++;
            g->token[b] = t;
            g->slot[b] = r;
            g->route[b] = p->weight[t][r];
            g->in[b] = x + t * (d / 32);
            g->h[b] = hidden + (t * p->slots + r) * (h / 32);
        }
    }
    for (int i = 0; i < n; ++i) {
        const GroupL* g = &group[i];
        for (size_t j = 0; j < h / 32; ++j) {
            const uint8_t* a = bank + (size_t)g->id * (3 * matrix) + j * 32 * (d / 128 * 34);
            JQ8* dst[4];
            for (int b = 0; b < g->count; ++b) dst[b] = g->h[b] + j;
            if (!sonder_pq2_pair_l(g->count, a, a + matrix, g->in, p->width, dst, p->mode))
                return 0;
        }
    }
    // A repeated ID can occupy different ranks. Reduce by rank, never by ID.
    for (size_t j = 0; j < d; j += 16) {
        float strip[4][3][16];
        for (int i = 0; i < n; ++i) {
            const GroupL* g = &group[i];
            const uint8_t* w = bank + (3 * (size_t)g->id + 2) * matrix + j * (h / 128 * 34);
            const JQ8* in[4];
            float* dst[4];
            for (int b = 0; b < g->count; ++b) {
                in[b] = g->h[b];
                dst[b] = strip[g->token[b]][g->slot[b]];
            }
            if (!sonder_pq2_down_l(g->count, w, in, p->ffn, 16, g->route, dst, 0))
                return 0;
        }
        for (int t = 0; t < p->batch; ++t)
            for (int k = 0; k < 16; ++k) {
                float z = strip[t][0][k];
                for (int s = 1; s < p->slots; ++s) z += strip[t][s][k];
                y[t * d + j + k] = z;
            }
    }
    return 1;
}
