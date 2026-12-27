/* Pure C17 leaf kernels. Compile for AVX2/FMA/F16C, with /Gy- /GF- /Zl /GS-
 * under MSVC. The caller owns feature detection, affinity and burst limits.
 */
#include "sonder_w2_repack_avx2.h"
#include <immintrin.h>

#if defined(_MSC_VER)
#define W2_INLINE static __forceinline
#pragma section(".rdata$w2", read)
#define W2_CONSTANT_STORAGE __declspec(allocate(".rdata$w2"))
#else
#define W2_INLINE static inline __attribute__((always_inline))
#define W2_CONSTANT_STORAGE
#endif

/* Volatile const reads keep MSVC SIMD literals out of weak COMDAT pools.
 * The explicitly read-only MSVC section contains no mutable process state.
 */
struct W2Constants {
    float inv_root32;
    double scale_step;
    double pq2_low;
    double pq2_high;
    double q4_low;
    double q4_high;
    int32_t swap_halves[8];
};
W2_CONSTANT_STORAGE static const volatile struct W2Constants w2_constants = {
    0.1767766952966369f, 0.0625, -1.0, 2.0, -8.0, 7.0,
    {4, 5, 6, 7, 0, 1, 2, 3}
};

W2_INLINE __m256 fwht8(__m256 value, __m256i swap_halves) {
    __m256 partner = _mm256_permute_ps(value, 0xb1);
    value = _mm256_blend_ps(_mm256_add_ps(value, partner),
                            _mm256_sub_ps(partner, value), 0xaa);
    partner = _mm256_permute_ps(value, 0x4e);
    value = _mm256_blend_ps(_mm256_add_ps(value, partner),
                            _mm256_sub_ps(partner, value), 0xcc);
    partner = _mm256_permutevar8x32_ps(value, swap_halves);
    return _mm256_blend_ps(_mm256_add_ps(value, partner),
                           _mm256_sub_ps(partner, value), 0xf0);
}

W2_INLINE void had32(const float *input, float *output) {
    const __m256 a = _mm256_loadu_ps(input);
    const __m256 b = _mm256_loadu_ps(input + 8);
    const __m256 c = _mm256_loadu_ps(input + 16);
    const __m256 d = _mm256_loadu_ps(input + 24);
    const __m256 p = _mm256_add_ps(a, b);
    const __m256 q = _mm256_sub_ps(a, b);
    const __m256 r = _mm256_add_ps(c, d);
    const __m256 s = _mm256_sub_ps(c, d);
    const __m256 norm = _mm256_set1_ps(w2_constants.inv_root32);
    const __m256i swap_halves = _mm256_setr_epi32(
        w2_constants.swap_halves[0], w2_constants.swap_halves[1],
        w2_constants.swap_halves[2], w2_constants.swap_halves[3],
        w2_constants.swap_halves[4], w2_constants.swap_halves[5],
        w2_constants.swap_halves[6], w2_constants.swap_halves[7]);
    _mm256_storeu_ps(output, _mm256_mul_ps(fwht8(_mm256_add_ps(p, r), swap_halves), norm));
    _mm256_storeu_ps(output + 8, _mm256_mul_ps(fwht8(_mm256_add_ps(q, s), swap_halves), norm));
    _mm256_storeu_ps(output + 16, _mm256_mul_ps(fwht8(_mm256_sub_ps(p, r), swap_halves), norm));
    _mm256_storeu_ps(output + 24, _mm256_mul_ps(fwht8(_mm256_sub_ps(q, s), swap_halves), norm));
}

void w2_had32(const float *input, float *output) {
    had32(input, output);
}

/* Four nearest reconstruction levels. Double precision avoids float-division
 * double rounding around half-integer quantizer boundaries. Clamping precedes
 * rounding and conversion, so all converted values lie inside [-8,7].
 */
W2_INLINE __m256d quantize4(__m256d values, __m256d scale,
                            __m256d low, __m256d high) {
    const __m256d ratio = _mm256_div_pd(values, scale);
    const __m256d bounded = _mm256_min_pd(_mm256_max_pd(ratio, low), high);
    return _mm256_round_pd(bounded, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}

W2_INLINE double error_for_scale(const float *values, size_t count,
                                 double scale_value, __m256d low, __m256d high) {
    const __m256d scale = _mm256_set1_pd(scale_value);
    __m256d sum = _mm256_setzero_pd();
    double partial[4];
    for (size_t i = 0; i < count; i += 4) {
        const __m256d x = _mm256_cvtps_pd(_mm_loadu_ps(values + i));
        const __m256d q = quantize4(x, scale, low, high);
        const __m256d error = _mm256_fnmadd_pd(q, scale, x);
        sum = _mm256_add_pd(sum, _mm256_mul_pd(error, error));
    }
    _mm256_storeu_pd(partial, sum);
    return (partial[0] + partial[2]) + (partial[1] + partial[3]);
}

W2_INLINE uint16_t choose_scale(const float *values, size_t count,
                                __m256d low, __m256d high, double *chosen_scale) {
    const double step = w2_constants.scale_step;
    double best_scale = step;
    double best_error = error_for_scale(values, count, best_scale, low, high);
    for (int candidate = 2; candidate <= W2_SCALE_CANDIDATES; ++candidate) {
        const double scale = (double)candidate * step;
        const double error = error_for_scale(values, count, scale, low, high);
        if (error < best_error) {
            best_error = error;
            best_scale = scale;
        }
    }
    *chosen_scale = best_scale;
    return (uint16_t)_mm_extract_epi16(
        _mm_cvtps_ph(_mm_set_ss((float)best_scale),
                     _MM_FROUND_TO_NEAREST_INT), 0);
}

W2_INLINE void emit_levels4(const float *values, __m256d scale,
                            __m256d low, __m256d high, int32_t *levels) {
    const __m256d x = _mm256_cvtps_pd(_mm_loadu_ps(values));
    const __m128i q = _mm256_cvttpd_epi32(quantize4(x, scale, low, high));
    _mm_storeu_si128((__m128i *)(void *)levels, q);
}

void w2_repack_pq2(const float *input, uint8_t *output, size_t blocks) {
    const __m256d low = _mm256_set1_pd(w2_constants.pq2_low);
    const __m256d high = _mm256_set1_pd(w2_constants.pq2_high);
    for (size_t block = 0; block < blocks; ++block) {
        float transformed[W2_PQ2_ELEMENTS];
        double scale_value;
        for (size_t group = 0; group < 4; ++group) {
            had32(input + group * W2_HAD32_ELEMENTS,
                  transformed + group * W2_HAD32_ELEMENTS);
        }
        const uint16_t scale_bits = choose_scale(transformed, W2_PQ2_ELEMENTS,
                                                 low, high, &scale_value);
        const __m256d scale = _mm256_set1_pd(scale_value);
        output[0] = (uint8_t)scale_bits;
        output[1] = (uint8_t)(scale_bits >> 8);
        for (size_t i = 0; i < W2_PQ2_ELEMENTS; i += 4) {
            int32_t q[4];
            emit_levels4(transformed + i, scale, low, high, q);
            output[2 + i / 4] = (uint8_t)((q[0] + 1) | ((q[1] + 1) << 2) |
                                          ((q[2] + 1) << 4) | ((q[3] + 1) << 6));
        }
        input += W2_PQ2_ELEMENTS;
        output += W2_PQ2_BYTES;
    }
}

void w2_repack_q4(const float *input, uint8_t *output, size_t blocks) {
    const __m256d low = _mm256_set1_pd(w2_constants.q4_low);
    const __m256d high = _mm256_set1_pd(w2_constants.q4_high);
    for (size_t block = 0; block < blocks; ++block) {
        float transformed[W2_Q4_ELEMENTS];
        double scale_value;
        had32(input, transformed);
        const uint16_t scale_bits = choose_scale(transformed, W2_Q4_ELEMENTS,
                                                 low, high, &scale_value);
        const __m256d scale = _mm256_set1_pd(scale_value);
        output[0] = (uint8_t)scale_bits;
        output[1] = (uint8_t)(scale_bits >> 8);
        for (size_t i = 0; i < 16; i += 4) {
            int32_t first[4];
            int32_t second[4];
            emit_levels4(transformed + i, scale, low, high, first);
            emit_levels4(transformed + i + 16, scale, low, high, second);
            for (size_t j = 0; j < 4; ++j) {
                output[2 + i + j] = (uint8_t)((first[j] + 8) | ((second[j] + 8) << 4));
            }
        }
        input += W2_Q4_ELEMENTS;
        output += W2_Q4_BYTES;
    }
}

#undef W2_CONSTANT_STORAGE
#undef W2_INLINE
