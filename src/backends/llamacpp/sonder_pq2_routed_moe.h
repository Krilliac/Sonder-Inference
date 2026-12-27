// Private CPU ABI. Include only in callers that guard AVX2 + FMA + F16C + OS YMM.
#pragma once
#include "routed_moe_batch.h"

#ifdef __cplusplus
extern "C" {
#endif

// Type 142, row major. Each 128 columns store one little-endian binary16
// followed by 32 bytes. Column j selects bits 2*(j%4) of byte j/4, minus 1.
// JQ8 is SI's 36-byte routed Q8_0 (FP32 d, int8[32]), NOT disk Q8_0.
// Buffers must be valid, disjoint for writes, and cover their declared sizes.
// Finite inputs, representable FP32 intermediates, nearest-even, FTZ/DAZ off.
// Mode bit 0 requires down weights packed in the corresponding Had32 basis.
// Bit 1 explicitly selects the older Wave 15J polynomial sigmoid.
enum { SONDER_PQ2_HAD32 = 1, SONDER_PQ2_WAVE15J = 2 };

// One group of distinct tokens assigned to one expert, B=1..4. Each input
// has columns/32 blocks. Gate and up each point at 32 rows of columns
// weights. Write one hidden JQ8 per token. Columns must be a multiple of 128.
int sonder_pq2_pair_l(int batch, const uint8_t* gate, const uint8_t* up,
                      const JQ8* const* x, int columns, JQ8* const* hidden, int mode);

// Down points at rows of columns weights. Each hidden input has columns/32
// blocks. Output spans rows FP32s per token. Use add=0 for the first slot,
// add=1 for later slots in rank order, or accumulate distinct strips by rank.
int sonder_pq2_down_l(int batch, const uint8_t* down, const JQ8* const* hidden,
                      int columns, int rows, const float* route, float* const* out, int add);

#ifdef __cplusplus
}
#endif
