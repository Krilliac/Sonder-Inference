#ifndef SONDER_W2_REPACK_AVX2_H
#define SONDER_W2_REPACK_AVX2_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Lane-local C17 AVX2/FMA/F16C calibration ABI.
 * All storage belongs to the caller. Functions allocate no heap memory, create
 * no threads, and use the calling thread's current affinity. Inputs are finite
 * binary32 values with absolute value <= 4096. CPU/OS AVX2, FMA and F16C support
 * must be checked by the caller. Use nearest-even MXCSR with FTZ and DAZ off.
 * Input/output buffers must be valid for their documented sizes and disjoint,
 * except that w2_had32 permits exact in-place operation.
 *
 * Had32 follows committed SI e4efe692 routed_moe_epilogue.h, with butterfly
 * strides 8,16,1,2,4 and binary32 normalization 1/sqrt(32). No sign preconditioner
 * is applied. Each quantizer exhaustively evaluates d = c/16, c = 1..32, matching
 * Wave25's fixed candidate grid. These d values are exactly representable as
 * FP16. Quantization uses correctly rounded FP64 division of transformed binary32 values,
 * nearest-even integer rounding, and clipping. The objective is FP64 sum of
 * squared reconstruction error. Equal objectives select the smallest c.
 * This optimizes over these 32 candidates, with no global-scale claim.
 */

enum {
    W2_HAD32_ELEMENTS = 32,
    W2_SCALE_CANDIDATES = 32,
    W2_PQ2_ELEMENTS = 128,
    W2_PQ2_BYTES = 34,
    W2_Q4_ELEMENTS = 32,
    W2_Q4_BYTES = 18
};

/* Read and write 32 floats. */
void w2_had32(const float *input, float *output);

/* blocks counts actual 128-value PQ2_0 wire blocks, each with four Had32s.
 * Read blocks*128 floats, write blocks*34 bytes. Codes are consecutive 2-bit
 * little-endian fields and reconstruct as (code-1)*d, levels [-1,0,1,2].
 * The first two output bytes hold little-endian IEEE binary16 d.
 * The layout matches committed SI e4efe692 src/common/pq2_reblock.cpp.
 */
void w2_repack_pq2(const float *input, uint8_t *output, size_t blocks);

/* blocks counts 32-value Q4_0 wire blocks, each with one Had32.
 * Read blocks*32 floats, write blocks*18 bytes. Codes reconstruct as (code-8)*d,
 * levels [-8,7], with out[2+j] = code[j] | (code[j+16]<<4), j=0..15.
 * The layout matches committed SI e4efe692
 * src/backends/llamacpp/shared_prefix_gqa_decode_avx2_internal.hpp.
 */
void w2_repack_q4(const float *input, uint8_t *output, size_t blocks);

#ifdef __cplusplus
}
#endif
#endif
