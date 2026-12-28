#include "pq2_avx2.h"
#include <immintrin.h>

#if defined(_MSC_VER)
#define SONDER_INLINE static __forceinline
#ifdef SONDER_PQ2_NO_CRT
/* The no-CRT DLL linker needs the conventional floating-point marker.
 * Keep it in a readonly section so the object has no writable section. */
#pragma section(".rdata$flt", read)
__declspec(allocate(".rdata$flt")) const int _fltused = 0;
#endif
/* MSVC pools immediate vectors into COMDATs. Load the named readonly
 * vectors once per GEMV rather than materializing per-function constants. */
#pragma section(".rdata$lut", read)
__declspec(allocate(".rdata$lut")) static const volatile __m128i packed_nibble_mask = {
    .m128i_i8 = {15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15}
};
__declspec(allocate(".rdata$lut")) static const volatile __m256i pq2_components = {
    .m256i_i8 = {
        -1, 0, 1, 2, -1, 0, 1, 2, -1, 0, 1, 2, -1, 0, 1, 2,
        -1, -1, -1, -1, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2
    }
};
__declspec(allocate(".rdata$lut")) static const volatile __m256i q4_bias = {
    .m256i_i8 = {
        8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8,
        8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8
    }
};
#define NIBBLE_MASK packed_nibble_mask
#define PQ2_LUT pq2_components
#define Q4_BIAS q4_bias
#else
#define SONDER_INLINE static inline
#define NIBBLE_MASK _mm_set1_epi8(15)
#define PQ2_LUT _mm256_setr_epi8( \
    -1, 0, 1, 2, -1, 0, 1, 2, -1, 0, 1, 2, -1, 0, 1, 2, \
    -1, -1, -1, -1, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2)
#define Q4_BIAS _mm256_set1_epi8(8)
#endif

SONDER_INLINE float half_scale(const uint8_t *p) {
    const unsigned bits = (unsigned)p[0] | ((unsigned)p[1] << 8);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)bits)));
}

/* Eight packed bytes become 16 nibble indices. Each 128-bit lane of the
 * VPSHUFB table selects one component of a nibble's two independent codes.
 * Interleaving the two results restores the 32 original column positions.
 * Only eight input bytes are read, including at the end of the last block. */
SONDER_INLINE __m256i decode_pq2_32(const uint8_t *p, __m128i mask, __m256i lut) {
    const __m128i packed = _mm_loadl_epi64((const __m128i *)(const void *)p);
    const __m128i low = _mm_and_si128(packed, mask);
    const __m128i high = _mm_and_si128(_mm_srli_epi16(packed, 4), mask);
    const __m128i nibbles = _mm_unpacklo_epi8(low, high);
    /* VBROADCASTI128 has a memory source on AVX2. Use a register insert
     * so MSVC does not spill the nibble indices to feed that instruction. */
    const __m256i indices = _mm256_inserti128_si256(_mm256_castsi128_si256(nibbles), nibbles, 1);
    const __m256i values = _mm256_shuffle_epi8(lut, indices);
    const __m128i first = _mm256_castsi256_si128(values);
    const __m128i second = _mm256_extracti128_si256(values, 1);
    const __m128i first_half = _mm_unpacklo_epi8(first, second);
    const __m128i second_half = _mm_unpackhi_epi8(first, second);
    return _mm256_inserti128_si256(
        _mm256_castsi128_si256(first_half), second_half, 1);
}

SONDER_INLINE __m256i decode_q4_32(const uint8_t *p, __m128i mask, __m256i bias) {
    const __m128i packed = _mm_loadu_si128((const __m128i *)(const void *)p);
    const __m128i low = _mm_and_si128(packed, mask);
    const __m128i high = _mm_and_si128(_mm_srli_epi16(packed, 4), mask);
    const __m256i codes = _mm256_inserti128_si256(
        _mm256_castsi128_si256(low), high, 1);
    return _mm256_sub_epi8(codes, bias);
}

/* Signed widening avoids both VPMADDUBSW saturation and the signed-byte
 * absolute-value corner case at -128. The largest Q4 dot magnitude is 32768. */
SONDER_INLINE int dot32(__m256i coefficients, const uint8_t *q8) {
    const __m256i values = _mm256_loadu_si256((const __m256i *)(const void *)q8);
    const __m256i w0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(coefficients));
    const __m256i w1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(coefficients, 1));
    const __m256i a0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(values));
    const __m256i a1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(values, 1));
    const __m256i sums = _mm256_add_epi32(
        _mm256_madd_epi16(w0, a0), _mm256_madd_epi16(w1, a1));
    __m128i reduced = _mm_add_epi32(
        _mm256_castsi256_si128(sums), _mm256_extracti128_si256(sums, 1));
    reduced = _mm_hadd_epi32(reduced, reduced);
    reduced = _mm_hadd_epi32(reduced, reduced);
    return _mm_cvtsi128_si32(reduced);
}

SONDER_PQ2_EXPORT void sonder_pq2_q8_gemv_b1_b4_avx2(
    const uint8_t *weights, const uint8_t *activations, float *output,
    size_t rows, size_t columns, unsigned batch) {
    const size_t weight_stride = (columns / 128) * 34;
    const size_t activation_stride = (columns / 32) * 34;
    size_t row;
    if (batch < 1 || batch > 4 || columns == 0 || columns % 128 != 0) return;
    const __m128i mask = NIBBLE_MASK;
    const __m256i lut = PQ2_LUT;
    for (row = 0; row < rows; ++row) {
        const uint8_t *weight_row = weights + row * weight_stride;
        float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        size_t block;
        for (block = 0; block < columns / 128; ++block) {
            const uint8_t *w = weight_row + block * 34;
            const float wd = half_scale(w);
            unsigned quarter;
            for (quarter = 0; quarter < 4; ++quarter) {
                const __m256i coefficients = decode_pq2_32(w + 2 + quarter * 8, mask, lut);
                const size_t activation_offset = (block * 4 + quarter) * 34;
                unsigned b;
                for (b = 0; b < batch; ++b) {
                    const uint8_t *a = activations + b * activation_stride + activation_offset;
                    const float scale = wd * half_scale(a);
                    const float contribution = (float)dot32(coefficients, a + 2) * scale;
                    sums[b] = sums[b] + contribution;
                }
            }
        }
        output[row * batch] = sums[0];
        if (batch > 1) output[row * batch + 1] = sums[1];
        if (batch > 2) output[row * batch + 2] = sums[2];
        if (batch > 3) output[row * batch + 3] = sums[3];
    }
}

SONDER_PQ2_EXPORT void sonder_q4_q8_gemv_b1_b4_avx2(
    const uint8_t *weights, const uint8_t *activations, float *output,
    size_t rows, size_t columns, unsigned batch) {
    const size_t weight_stride = (columns / 32) * 18;
    const size_t activation_stride = (columns / 32) * 34;
    size_t row;
    if (batch < 1 || batch > 4 || columns == 0 || columns % 128 != 0) return;
    const __m128i mask = NIBBLE_MASK;
    const __m256i bias = Q4_BIAS;
    for (row = 0; row < rows; ++row) {
        const uint8_t *weight_row = weights + row * weight_stride;
        float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        size_t block;
        for (block = 0; block < columns / 32; ++block) {
            const uint8_t *w = weight_row + block * 18;
            const __m256i coefficients = decode_q4_32(w + 2, mask, bias);
            const float wd = half_scale(w);
            unsigned b;
            for (b = 0; b < batch; ++b) {
                const uint8_t *a = activations + b * activation_stride + block * 34;
                const float scale = wd * half_scale(a);
                const float contribution = (float)dot32(coefficients, a + 2) * scale;
                sums[b] = sums[b] + contribution;
            }
        }
        output[row * batch] = sums[0];
        if (batch > 1) output[row * batch + 1] = sums[1];
        if (batch > 2) output[row * batch + 2] = sums[2];
        if (batch > 3) output[row * batch + 3] = sums[3];
    }
}

SONDER_PQ2_EXPORT void sonder_q2_q8_gemv_b1_b4_avx2(
    const uint8_t *weights, const uint8_t *activations, float *output,
    size_t rows, size_t columns, unsigned batch) {
    const size_t weight_stride = (columns / 64) * 18;
    const size_t activation_stride = (columns / 32) * 34;
    size_t row;
    if (batch < 1 || batch > 4 || columns == 0 || columns % 128 != 0) return;
    for (row = 0; row < rows; ++row) {
        const uint8_t *weight_row = weights + row * weight_stride;
        float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        size_t block;
        for (block = 0; block < columns / 32; ++block) {
            const uint8_t *w = weight_row + (block / 2) * 18;
            const uint8_t *codes = w + 2 + (block % 2) * 8;
            const float wd = half_scale(w);
            unsigned b;
            for (b = 0; b < batch; ++b) {
                const uint8_t *a = activations + b * activation_stride + block * 34;
                int integer_dot = 0;
                unsigned j;
                for (j = 0; j < 32; ++j) {
                    const int coefficient = (int)((codes[j / 4] >> ((j % 4) * 2)) & 3) - 1;
                    const int activation = (int)(int8_t)a[2 + j];
                    integer_dot += coefficient * activation;
                }
                {
                    const float scale = wd * half_scale(a);
                    const float contribution = (float)integer_dot * scale;
                    sums[b] = sums[b] + contribution;
                }
            }
        }
        output[row * batch] = sums[0];
        if (batch > 1) output[row * batch + 1] = sums[1];
        if (batch > 2) output[row * batch + 2] = sums[2];
        if (batch > 3) output[row * batch + 3] = sums[3];
    }
}

#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
int sonder_pq2_has_avx2_f16c(void) {
    int info[4] = {0, 0, 0, 0};
    __cpuid(info, 0);
    if (info[0] < 7) return 0;
    __cpuid(info, 1);
    const int xsave = (info[2] & (1 << 26)) != 0;
    const int osxsave = (info[2] & (1 << 27)) != 0;
    const int avx = (info[2] & (1 << 28)) != 0;
    const int f16c = (info[2] & (1 << 29)) != 0;
    if (!xsave || !osxsave || !avx || !f16c) return 0;
    const unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 0x6ULL) != 0x6ULL) return 0;  /* XMM + YMM enabled by OS */
    if ((_mm_getcsr() & 0x8040u) != 0u) return 0;  /* require FTZ and DAZ clear */
    __cpuidex(info, 7, 0);
    return (info[1] & (1 << 5)) != 0;  /* AVX2 */
}
#else
int sonder_pq2_has_avx2_f16c(void) {
    return 0;
}
#endif
