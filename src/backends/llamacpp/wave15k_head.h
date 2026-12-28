// Internal x64 AVX2/FMA/F16C API. No allocation, thread dispatch or global state.
#pragma once
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct { uint16_t d; int8_t q[32]; } W15KWeight;
typedef struct { float d; int8_t code[32]; } W15KAct;
typedef struct { float z; int id; } W15KItem;
typedef struct {
    uint64_t seed;                 // Supply an independent seed per speculative row.
    int count, id[4];              // Ordered slots; duplicate candidate IDs are legal.
} W15KRow;
typedef struct {
    int vocab, blocks, batch;      // vocab % 8 == 0, blocks = K / 32
    int k;                         // 0..64 raw top logits, never truncates the draw
    float temperature;             // 0 for greedy, otherwise unfiltered
    int lse;                       // log sum exp(z / T), T := 1 if greedy
    W15KRow row[4];
} W15KPlan;
typedef struct {
    W15KItem greedy, sample;       // sample.z is shifted Gumbel score or greedy.z
    W15KItem top[64];              // heap during accumulation, sorted after merge
    int n, mask;
    float draft[4];                // raw logits in requested slot order
    double mass, logsumexp;        // mass relative to greedy.z; valid when lse != 0
    double draft_logprob[4];       // stable conditional log p at the LSE temperature
    int greedy_slot;               // first matching draft slot, -1 on miss (after merge)
    // Internal draw comparison terms, retained across tiles and partition merges.
    // sample.z remains the FP32 shifted score; it must not decide the winner.
    float sample_logit, sample_log2; // raw logit and log2(-log2(u))
    // Conditional draw outside all draft IDs, valid for count>0 and T>0.
    // The mass uses greedy.z as origin, just like mass (lse required).
    W15KItem outside;
    float outside_logit, outside_log2;
    double outside_mass;
} W15KResult;
typedef struct {
    W15KResult row[4];
    int begin, end;                // half-open tile interval
} W15KPart;

// Read-only SI object representations accepted: [vocab][blocks] 34-byte Q8,
// [batch][blocks] 36-byte Act, symmetric activation codes (-127..127).
// Extents in blocks, not bytes. Validate once before launching workers.
// For packed 34-byte activation blocks use w15k_expand first.
int w15k_expand(const W15KWeight *packed, W15KAct *out, size_t count);
int w15k_validate(const W15KPlan *p, const void *weights, size_t nw,
                   const void *acts, size_t nx);
// Internal leaves require validated, immutable inputs, disjoint caller-owned outputs.
// Zero each part first. Append consecutive ranges in ascending order, or call
// once for a whole partition. Return 0 on failure and discard all partials.
int w15k_run(const W15KPlan *p, const void *weights, const void *acts,
             int first_tile, int end_tile, W15KPart *part);
// Supply ordered parts covering the entire vocabulary exactly once, out[batch].
int w15k_merge(const W15KPlan *p, const W15KPart *parts, int nt, W15KResult *out);

#ifdef __cplusplus
}
#endif
