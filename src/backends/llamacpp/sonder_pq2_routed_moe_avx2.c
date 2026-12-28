// Wave 15L. MSVC x64 C17, /arch:AVX2 /fp:precise /Gy- /GF-.
// This translation unit owns neither a worker pool nor mutable state.
#include "sonder_pq2_routed_moe.h"
#include <immintrin.h>
#define LEAF static __forceinline
#include "routed_moe_epilogue.h"
#include "sonder_pq2_fp32.h"

// A nibble holds two independent signed levels. Each lane of the YMM
// table decodes one component. Keep the table out of MSVC's COMDAT pool
// while using standard C17 array initialization (portable to MSVC, clang-cl, Clang, GCC).
#if defined(_MSC_VER)
#pragma section(".rdata$pq", read)
__declspec(allocate(".rdata$pq"))
#endif
static const _Alignas(32) int8_t k_pq2_levels[32] = {
    -1,0,1,2, -1,0,1,2, -1,0,1,2, -1,0,1,2,
    -1,-1,-1,-1, 0,0,0,0, 1,1,1,1, 2,2,2,2
};

LEAF void decode32(const uint8_t* w, __m128i mask, __m256i table,
                   __m256i* first, __m256i* second) {
    // Read exactly eight bytes, including on the last row.
    const __m128i x = _mm_loadl_epi64((const __m128i*)(const void*)w);
    const __m128i ix = _mm_and_si128(_mm_unpacklo_epi8(x, _mm_srli_epi16(x, 4)), mask);
    const __m256i codes = _mm256_inserti128_si256(_mm256_castsi128_si256(ix), ix, 1);
    const __m256i c = _mm256_shuffle_epi8(table, codes);
    const __m128i a = _mm256_castsi256_si128(c), b = _mm256_extracti128_si256(c, 1);
    *first = _mm256_cvtepi8_epi16(_mm_unpacklo_epi8(a, b));
    *second = _mm256_cvtepi8_epi16(_mm_unpackhi_epi8(a, b));
}

LEAF float dot32(__m256i lo, __m256i hi, const JQ8* x, float wd) {
    const __m256i a = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)x->code));
    const __m256i b = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(x->code + 16)));
    // Widen both operands before multiplying, so -128 is also exact.
    const __m256i z = _mm256_add_epi32(_mm256_madd_epi16(lo, a), _mm256_madd_epi16(hi, b));
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(z), _mm256_extracti128_si256(z, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4e));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xb1));
    return (float)_mm_cvtsi128_si32(s) * (wd * x->d);
}

// Reuse each scale across four Q8 blocks and each decoded stripe across
// tokens. Keep the order of FP32 block contributions independent of B.
#define FOR_GROUP(F) do { F(0); if (batch > 1) { F(1); } \
    if (batch > 2) { F(2); } if (batch > 3) { F(3); } } while (0)
#define STEP(I) s##I += dot32(lo, hi, x[I] + k * 4 + q, wd)
#define EMIT(I) result[I] = s##I
LEAF void row_dot(int batch, const uint8_t* w, const JQ8* const* x, int blocks,
                  float* result, __m128i mask, __m256i table) {
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (int k = 0; k < blocks; ++k, w += 34) {
        const float wd = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(w[0] | (w[1] << 8))));
        for (int q = 0; q < 4; ++q) {
            __m256i lo, hi;
            decode32(w + 2 + q * 8, mask, table, &lo, &hi);
            FOR_GROUP(STEP);
        }
    }
    FOR_GROUP(EMIT);
}
#undef STEP
#undef EMIT

LEAF void pair(int batch, const uint8_t* gate, const uint8_t* up, const JQ8* const* x,
               int blocks, JQ8* const* hidden, int mode) {
    const __m256i table = _mm256_load_si256((const __m256i*)k_pq2_levels);
    const __m128i mask = _mm_set1_epi32(g_routed_moe_constants.mask);
    const size_t stride = (size_t)blocks * 34;
    __m256 v[4][4];
    for (int p = 0; p < 4; ++p) {
        float g[4][8], u[4][8];
        for (int j = 0; j < 8; ++j) {
            float a[4], b[4];
            row_dot(batch, gate, x, blocks, a, mask, table);
            row_dot(batch, up, x, blocks, b, mask, table);
            gate += stride;
            up += stride;
            for (int i = 0; i < batch; ++i) {
                g[i][j] = a[i];
                u[i][j] = b[i];
            }
        }
        for (int i = 0; i < batch; ++i) {
            const __m256 gg = _mm256_loadu_ps(g[i]), uu = _mm256_loadu_ps(u[i]);
            v[i][p] = (mode & SONDER_PQ2_WAVE15J) ? rmoe_product(gg, uu) : rmoe_product_fp32(gg, uu);
        }
    }
    for (int i = 0; i < batch; ++i) {
        if (mode & SONDER_PQ2_HAD32) rmoe_fwht32_regs(v[i]);
        rmoe_quant(v[i][0], v[i][1], v[i][2], v[i][3], hidden[i]);
    }
}

LEAF void project(int batch, const uint8_t* down, const JQ8* const* x,
                  int blocks, int rows, const float* route, float* const* out, int add) {
    const __m256i table = _mm256_load_si256((const __m256i*)k_pq2_levels);
    const __m128i mask = _mm_set1_epi32(g_routed_moe_constants.mask);
    for (int r = 0; r < rows; ++r, down += (size_t)blocks * 34) {
        float y[4];
        row_dot(batch, down, x, blocks, y, mask, table);
        for (int i = 0; i < batch; ++i) {
            const float z = y[i] * route[i];
            out[i][r] = add ? out[i][r] + z : z;
        }
    }
}
#undef FOR_GROUP

#define SPECIALIZE(F) switch (batch) { case 1: F(1); break; case 2: F(2); break; \
    case 3: F(3); break; case 4: F(4); break; default: return 0; }
int sonder_pq2_pair_l(int batch, const uint8_t* gate, const uint8_t* up,
                      const JQ8* const* x, int columns, JQ8* const* hidden, int mode) {
    if (!gate || !up || !x || !hidden || batch < 1 || batch > 4 ||
        columns <= 0 || columns % 128 || (unsigned)mode > 3) return 0;
    for (int i = 0; i < batch; ++i) if (!x[i] || !hidden[i]) return 0;
#define RUN(B) pair(B, gate, up, x, columns / 128, hidden, mode)
    SPECIALIZE(RUN)
#undef RUN
    return 1;
}

int sonder_pq2_down_l(int batch, const uint8_t* down, const JQ8* const* hidden,
                      int columns, int rows, const float* route, float* const* out, int add) {
    if (!down || !hidden || !route || !out || batch < 1 || batch > 4 ||
        columns <= 0 || columns % 128 || rows <= 0 || (unsigned)add > 1) return 0;
    for (int i = 0; i < batch; ++i) if (!hidden[i] || !out[i]) return 0;
#define RUN(B) project(B, down, hidden, columns / 128, rows, route, out, add)
    SPECIALIZE(RUN)
#undef RUN
    return 1;
}
#undef SPECIALIZE
#undef LEAF
