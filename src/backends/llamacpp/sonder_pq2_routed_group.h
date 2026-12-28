// Optional post-router entry point. This does not reinterpret any Q4 bank.
#pragma once
#include "sonder_pq2_routed_moe.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
    int batch, slots, experts, width, ffn, mode;
    int id[4][3];
    float weight[4][3];
} SonderPQ2Routes;

// Precondition: caller checked ISA support as for the leaf ABI.
// Flat bank [expert][gate,up,down], each matrix width*ffn/128 blocks.
// width and ffn are multiples of 128. x is [batch][width/32], hidden
// [batch][slots][ffn/32], y [batch][width]. Sizes are in bytes for bank,
// Q8 blocks for x and hidden, and floats for y. All spans are disjoint.
// Use one to three distinct IDs per token in accumulation order (e.g.
// shared, first winner, second winner). Return zero on invalid geometry.
int sonder_pq2_routed_l(const SonderPQ2Routes* plan, const uint8_t* bank, size_t bytes,
                        const JQ8* x, size_t nx, JQ8* hidden, size_t nh, float* y, size_t ny);
#ifdef __cplusplus
}
#endif
