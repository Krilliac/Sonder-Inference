#ifndef SONDER_PQ2_AVX2_H
#define SONDER_PQ2_AVX2_H

#include <stddef.h>
#include <stdint.h>

#ifdef SONDER_PQ2_SHARED
#if defined(_MSC_VER)
#define SONDER_PQ2_EXPORT __declspec(dllexport)
#else
#define SONDER_PQ2_EXPORT __attribute__((visibility("default")))
#endif
#else
#define SONDER_PQ2_EXPORT
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* CPU dispatch must establish AVX2, F16C and OS YMM support before calling.
 * Inputs and output must be disjoint, valid for the full declared shape.
 * columns is a positive multiple of 128 and batch is in [1, 4].
 * Weight rows are contiguous. PQ2 stores one little-endian FP16 scale followed
 * by 32 bytes, each holding four consecutive 2-bit codes, per 128 columns.
 * Q2 stores a scale and 16 code bytes per 64 columns. Its levels are q - 1.
 * Q4 stores a scale and 16 bytes per 32 columns, low nibbles before high
 * nibbles, and its levels are q - 8. All scales must be finite.
 * Q8 activations are batch-major. Each 32-column block has a little-endian
 * FP16 scale followed by 32 signed bytes, including the supported -128 value.
 * Output is row-major [rows][batch]. Each Q8 block contributes an exact
 * integer dot multiplied by (weight_scale * activation_scale), with float32
 * rounding after each operation and block contributions added in column
 * order. Compile with strict floating point and no FMA contraction.
 * The routines allocate no memory and write only stack locals and output.
 */
SONDER_PQ2_EXPORT void sonder_pq2_q8_gemv_b1_b4_avx2(
    const uint8_t *weights, const uint8_t *activations, float *output,
    size_t rows, size_t columns, unsigned batch);

SONDER_PQ2_EXPORT void sonder_q4_q8_gemv_b1_b4_avx2(
    const uint8_t *weights, const uint8_t *activations, float *output,
    size_t rows, size_t columns, unsigned batch);

SONDER_PQ2_EXPORT void sonder_q2_q8_gemv_b1_b4_avx2(
    const uint8_t *weights, const uint8_t *activations, float *output,
    size_t rows, size_t columns, unsigned batch);

/* Runtime check verifying CPU AVX2 + F16C + OSXSAVE XGETBV YMM state. */
int sonder_pq2_has_avx2_f16c(void);

#ifdef __cplusplus
}
#endif
#endif
