#include "sonder_hybrid_routed_group.h"
#include "sonder_pq2_routed_moe.h"

/* Groups borrow all model/input storage. The call owns prepared inputs and
 * route metadata. Workers only read metadata and write their tiles. */
typedef struct {
    int expert;
    int count;
    const HybridExpert *model;
    size_t matrix_bytes;
    const JQ8 *x[4];
    const JInput *prepared[4];
    JQ8 *hidden[4];
    const JQ8 *down_input[4];
    float weight[4];
    int rank[4];
} HybridGroup;

typedef struct {
    int groups;
    int width;
    int ffn;
    int had32;
    int pair_tiles;
    int down_strips, batch, slots;
    float *y;
    HybridGroup group[12];
} HybridWork;

/* Pure checked arithmetic; leaves the destination untouched on failure. */
static int hybrid_mul(size_t a, size_t b, size_t *result)
{
    if (b != 0 && a > (size_t)-1 / b)
        return 0;
    *result = a * b;
    return 1;
}

/* IEEE binary32 inspection avoids any math-library dependency or FP constant. */
static int hybrid_finite(float value)
{
    union {
        float f;
        uint32_t u;
    } bits;
    bits.f = value;
    return (bits.u & UINT32_C(0x7f800000)) != UINT32_C(0x7f800000);
}

int ComputeOptimalHybridTierPlan(const uint64_t *expert_freq, int num_experts,
                                size_t q4_expert_bytes,
                                size_t pq2_expert_bytes,
                                size_t vcache_budget_bytes, uint8_t *tier)
{
    size_t baseline;
    size_t hot;
    size_t chosen;
    int i;
    if (expert_freq == 0 || tier == 0 || num_experts <= 0 ||
        !pq2_expert_bytes || q4_expert_bytes <= pq2_expert_bytes)
        return 0;
    if (!hybrid_mul((size_t)num_experts, pq2_expert_bytes, &baseline) ||
        baseline > vcache_budget_bytes)
        return 0;
    hot = (vcache_budget_bytes - baseline) /
          (q4_expert_bytes - pq2_expert_bytes);
    if (hot > (size_t)num_experts)
        hot = (size_t)num_experts;
    for (i = 0; i < num_experts; ++i)
        tier[i] = TIER_PQ2_COLD;
    /* Allocation-free O(experts * hot) selection, stable on equal frequency. */
    for (chosen = 0; chosen < hot; ++chosen) {
        int best = -1;
        uint64_t frequency = 0;
        for (i = 0; i < num_experts; ++i) {
            if (tier[i] == TIER_PQ2_COLD &&
                (best < 0 || expert_freq[i] > frequency)) {
                best = i;
                frequency = expert_freq[i];
            }
        }
        tier[best] = TIER_Q4_HOT;
    }
    return 1;
}

/* Synchronous worker, borrowing immutable work. Every task writes a unique
 * 32-row hidden tile. Stack pointer arrays allocate no heap memory. */
static int hybrid_pair_range(const void *opaque, int first, int end)
{
    const HybridWork *work = (const HybridWork *)opaque;
    int task;
    if (first < 0 || end < first || end > work->groups * work->pair_tiles)
        return 0;
    for (task = first; task < end; ++task) {
        const int group_id = task / work->pair_tiles;
        const int tile = task % work->pair_tiles;
        const HybridGroup *group = &work->group[group_id];
        JQ8 *output[4];
        int member;
        for (member = 0; member < group->count; ++member)
            output[member] = group->hidden[member] + tile;
        if (group->model->tier == TIER_Q4_HOT) {
            const int blocks = work->width / 32;
            const JPair *weights = (const JPair *)group->model->data;
            weights += (size_t)tile * 4 * (size_t)blocks;
            sonder_moe_pair_j(group->count, weights, group->prepared,
                              blocks, output, work->had32);
        } else {
            const size_t row_bytes = (size_t)(work->width / 128) * 34;
            const size_t offset = (size_t)tile * 32 * row_bytes;
            const uint8_t *gate = group->model->data + offset;
            const uint8_t *up = gate + group->matrix_bytes;
            if (!sonder_pq2_pair_l(group->count, gate, up, group->x,
                                   work->width, output, SONDER_PQ2_WAVE15J | work->had32))
                return 0;
        }
    }
    return 1;
}

/* Each worker keeps at most four 16-row strips per route. Group traversal
 * can permute ranks, so scatter by (token,slot) before summing in slot order. */
static int hybrid_down_range(const void *opaque, int first, int end)
{
    const HybridWork *work = (const HybridWork *)opaque;
    if (first < 0 || end < first || end > work->down_strips)
        return 0;
    for (int task = first; task < end; task += 4) {
        const int row = task * 16;
        const int rows = end - task < 4 ? (end - task) * 16 : 64;
        float strip[12][64];
        for (int i = 0; i < work->groups; ++i) {
            const HybridGroup *group = &work->group[i];
            const uint8_t *down = group->model->data + 2 * group->matrix_bytes;
            float *output[4];
            for (int m = 0; m < group->count; ++m)
                output[m] = strip[group->rank[m]];
            if (group->model->tier == TIER_Q4_HOT) {
                const int blocks = work->ffn / 32;
                const JPanel *weights = (const JPanel *)down + (size_t)(row / 8) * blocks;
                sonder_moe_down_j(group->count, weights, group->down_input,
                                  blocks, rows / 8, group->weight, output);
            } else {
                down += (size_t)row * (work->ffn / 128) * 34;
                if (!sonder_pq2_down_l(group->count, down, group->down_input,
                                       work->ffn, rows, group->weight, output, 0))
                    return 0;
            }
        }
        for (int t = 0; t < work->batch; ++t) {
            const int start = t * work->slots;
            for (int j = 0; j < rows; ++j) {
                float value = strip[start][j];
                for (int r = 1; r < work->slots; ++r)
                    value += strip[start + r][j];
                work->y[t * work->width + row + j] = value;
            }
        }
    }
    return 1;
}

int sonder_hybrid_moe_vcache(const HybridRoutes *p, const HybridExpert *bank,
                            size_t nbank, const JQ8 *x, size_t nx,
                            JQ8 *hidden, size_t nh, float *y, size_t ny,
                            HybridSchedule schedule, void *user)
{
    HybridWork work;
    JInput prepared[4];
    int needs_prepared[4];
    size_t x_count;
    size_t hidden_count;
    size_t y_count;
    size_t span_bytes;
    int token;
    int slot;
    if (p == 0 || bank == 0 || x == 0 || hidden == 0 || y == 0)
        return 0;
    if (p->batch < 1 || p->batch > 4 || p->slots < 1 || p->slots > 3 ||
        p->experts < p->slots || (size_t)p->experts > nbank || p->width <= 0 || p->width > 2048 ||
        p->ffn <= 0 || p->ffn > 65536 || (p->ffn % 32) != 0 ||
        p->width % 128 != 0 || p->ffn % 128 != 0 ||
        (p->had32 != 0 && p->had32 != 1))
        return 0;
    if (!hybrid_mul((size_t)p->batch, (size_t)(p->width / 32), &x_count) ||
        !hybrid_mul((size_t)(p->batch * p->slots),
                    (size_t)(p->ffn / 32), &hidden_count) ||
        !hybrid_mul((size_t)p->batch, (size_t)p->width, &y_count) ||
        nx < x_count || nh < hidden_count || ny < y_count ||
        !hybrid_mul(x_count, sizeof(*x), &span_bytes) ||
        !hybrid_mul(hidden_count, sizeof(*hidden), &span_bytes) ||
        !hybrid_mul(y_count, sizeof(*y), &span_bytes))
        return 0;
    work.groups = 0;
    work.y = y;
    work.batch = p->batch;
    work.slots = p->slots;
    work.width = p->width;
    work.ffn = p->ffn;
    work.had32 = p->had32;
    work.pair_tiles = p->ffn / 32;
    work.down_strips = p->width / 16;
    for (token = 0; token < p->batch; ++token) {
        needs_prepared[token] = 0;
        for (slot = 0; slot < p->slots; ++slot) {
            const int expert = p->id[token][slot];
            const HybridExpert *model;
            size_t matrix_bytes;
            size_t total_bytes;
            int previous;
            int group_id;
            int member;
            HybridGroup *group;
            if (expert < 0 || expert >= p->experts ||
                !hybrid_finite(p->weight[token][slot]))
                return 0;
            for (previous = 0; previous < slot; ++previous) {
                if (p->id[token][previous] == expert)
                    return 0;
            }
            model = &bank[expert];
            if (model->data == 0 ||
                (model->tier != TIER_PQ2_COLD && model->tier != TIER_Q4_HOT))
                return 0;
            if (model->tier == TIER_Q4_HOT &&
                ((uintptr_t)model->data & (uintptr_t)1) != 0)
                return 0;
            if (!hybrid_mul((size_t)p->ffn, (size_t)(p->width / 128),
                            &matrix_bytes) ||
                !hybrid_mul(matrix_bytes,
                            model->tier == TIER_Q4_HOT ? 72u : 34u,
                            &matrix_bytes) ||
                !hybrid_mul(matrix_bytes, 3, &total_bytes) ||
                model->bytes < total_bytes)
                return 0;
            for (group_id = 0; group_id < work.groups; ++group_id) {
                if (work.group[group_id].expert == expert)
                    break;
            }
            if (group_id == work.groups) {
                group = &work.group[group_id];
                group->expert = expert;
                group->count = 0;
                group->model = model;
                group->matrix_bytes = matrix_bytes;
                ++work.groups;
            }
            group = &work.group[group_id];
            member = group->count;
            group->x[member] = x + (size_t)token * (size_t)(p->width / 32);
            group->prepared[member] = &prepared[token];
            group->hidden[member] = hidden +
                (size_t)(token * p->slots + slot) * (size_t)(p->ffn / 32);
            group->down_input[member] = group->hidden[member];
            group->weight[member] = p->weight[token][slot];
            group->rank[member] = token * p->slots + slot;
            ++group->count;
            if (model->tier == TIER_Q4_HOT)
                needs_prepared[token] = 1;
        }
    }
    for (token = 0; token < p->batch; ++token) {
        if (needs_prepared[token])
            sonder_moe_prepare_j(&prepared[token],
                                x + (size_t)token * (size_t)(p->width / 32),
                                p->width / 32);
    }
    if (schedule != 0) {
        if (!schedule(user, 0, work.groups * work.pair_tiles,
                      hybrid_pair_range, &work))
            return 0;
        if (!schedule(user, 1, work.down_strips,
                      hybrid_down_range, &work))
            return 0;
    } else {
        if (!hybrid_pair_range(&work, 0, work.groups * work.pair_tiles) ||
            !hybrid_down_range(&work, 0, work.down_strips))
            return 0;
    }
    return 1;
}
