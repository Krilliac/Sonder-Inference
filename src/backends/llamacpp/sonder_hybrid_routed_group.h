#ifndef SONDER_HYBRID_ROUTED_GROUP_H
#define SONDER_HYBRID_ROUTED_GROUP_H

#include "routed_moe_batch.h"

#ifdef __cplusplus
extern "C" {
#endif

enum { TIER_PQ2_COLD = 0, TIER_Q4_HOT = 1 };

/* Borrowed immutable expert storage; Q4 data requires two-byte alignment. */
typedef struct {
    const uint8_t *data;
    size_t bytes;
    int tier;
} HybridExpert;

/* Borrowed immutable routing description; each token has distinct expert IDs. */
typedef struct {
    int batch, slots, experts, width, ffn, had32;
    int id[4][3];
    float weight[4][3];
} HybridRoutes;

/* Writes caller-owned tier[0..num_experts) only on success. Uniform expert
 * sizes make the largest-frequency-first greedy choice optimal. Equal
 * frequencies prefer the smaller expert ID. No frequency sum can overflow.
 * The input and output arrays must not overlap. No allocation or shared state;
 * independent calls may run on any thread. Returns one on success, zero on
 * invalid inputs, arithmetic overflow, or an infeasible cold baseline. */
int ComputeOptimalHybridTierPlan(const uint64_t *expert_freq, int num_experts,
                                size_t q4_expert_bytes,
                                size_t pq2_expert_bytes,
                                size_t vcache_budget_bytes, uint8_t *tier);

typedef int (*HybridRange)(const void *ctx, int first, int end);
/* A schedule call is synchronous: cover [0,count) exactly once, with disjoint
 * ranges, and join all callbacks before returning. Phase zero uses 32-row
 * gate/up tiles flattened across groups. Phase one uses 16-row down strips
 * across all groups.
 * Return zero on failure. Contexts and callbacks must not escape the call. */
typedef int (*HybridSchedule)(void *user, int phase, int count,
                              HybridRange run, const void *ctx);

/* All lengths count elements. Shapes: x[batch][width/32],
 * hidden[batch][slots][ffn/32], y[batch][width]. The required spans and routing
 * values are checked before invoking kernels. Unselected bank entries are not
 * accessed. All supplied objects must be valid for their advertised lengths;
 * writable spans must not overlap inputs, each other, or scheduler storage.
 *
 * Expert storage is contiguous gate/up/down: PQ2 uses 34 bytes per 128 weights
 * per matrix; Q4 uses 72, with gate/up JPair stripes and down JPanel panels.
 * Caller checks AVX2, F16C, FMA and OS YMM state. Finite inputs and FP32
 * intermediates, nearest-even with FTZ/DAZ off, precise FP, no reassociation.
 * B=1..4, slots=1..3, nbank>=experts, width and ffn positive multiples
 * of 128, width<=2048. had32=1 requires down packed in Had32 basis (0 native).
 * Both tiers use the Wave 15J polynomial SwiGLU and 36-byte JQ8 blocks.
 *
 * All storage is borrowed; bounded call-local scratch owns temporary results.
 * No heap allocation, persistent writable state, or thread affinity. Scheduler
 * callbacks may run concurrently because each writes disjoint output tiles.
 * Route contributions are combined in original slot order, starting with the
 * first contribution. NULL schedule executes serially. Returns one on success,
 * zero on validation, scheduler, or kernel failure. On validation failure the
 * outputs are untouched; a later failure may leave outputs partially written.
 */
int sonder_hybrid_moe_vcache(const HybridRoutes *p, const HybridExpert *bank,
                            size_t nbank, const JQ8 *x, size_t nx,
                            JQ8 *hidden, size_t nh, float *y, size_t ny,
                            HybridSchedule schedule, void *user);

#ifdef __cplusplus
}
#endif

#endif
