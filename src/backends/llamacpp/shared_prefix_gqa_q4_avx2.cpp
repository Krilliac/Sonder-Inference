// Strictly isolated AVX2 + FMA translation unit for shared-prefix multi-agent GQA decode.
// Includes ONLY `shared_prefix_gqa_decode_avx2_internal.hpp`, `<cstring>`, and `<immintrin.h>`
// so MSVC `/arch:AVX2` never emits `_Avx2WmemEnabledWeakValue = 1` or VEX-encoded stdlib COMDATs.
#include "shared_prefix_gqa_decode_avx2_internal.hpp"

#include <cstring>

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
#include <immintrin.h>
#define SONDER_HAS_X86_AVX2_INTRINSICS 1
#define SONDER_AVX2_F16C_TARGET __attribute__((target("avx2,fma,f16c")))
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86)) && !defined(_M_ARM64) && !defined(_M_ARM64EC)
#include <immintrin.h>
#include <intrin.h>
#define SONDER_HAS_X86_AVX2_INTRINSICS 1
#define SONDER_AVX2_F16C_TARGET
#else
#define SONDER_HAS_X86_AVX2_INTRINSICS 0
#define SONDER_AVX2_F16C_TARGET
#endif

namespace sonder::backends::llamacpp::detail {

#if SONDER_HAS_X86_AVX2_INTRINSICS

namespace {

#if defined(_MSC_VER)
#define SONDER_GQA_FORCEINLINE static __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#define SONDER_GQA_FORCEINLINE static inline __attribute__((always_inline))
#else
#define SONDER_GQA_FORCEINLINE static inline
#endif

SONDER_GQA_FORCEINLINE SONDER_AVX2_F16C_TARGET __m128 GgmlQ4Exp4(__m128 x, double factor) noexcept {
    const GgmlQ8SharedPrefixMath& m = g_ggml_q8_shared_prefix_math;
    const __m128 unordered = _mm_cmpunord_ps(x, x);
    __m256d z = _mm256_mul_pd(_mm256_cvtps_pd(x), _mm256_set1_pd(factor));
    z = _mm256_max_pd(z, _mm256_set1_pd(m.lo));
    z = _mm256_min_pd(z, _mm256_set1_pd(m.hi));
    const __m256d n = _mm256_round_pd(z, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256d r = _mm256_sub_pd(z, n);
    const __m128i ex = _mm256_cvttpd_epi32(_mm256_add_pd(n, _mm256_set1_pd(m.bias)));
    const __m256d scale = _mm256_castsi256_pd(_mm256_slli_epi64(_mm256_cvtepi32_epi64(ex), 52));
    __m256d p = _mm256_set1_pd(m.poly[8]);
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(m.poly[7]));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(m.poly[6]));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(m.poly[5]));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(m.poly[4]));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(m.poly[3]));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(m.poly[2]));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(m.poly[1]));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(m.poly[0]));
    const __m128 y = _mm256_cvtpd_ps(_mm256_mul_pd(p, scale));
    const __m128 quiet = _mm_or_ps(x, _mm_castsi128_ps(_mm_set1_epi32(m.quiet)));
    return _mm_blendv_ps(y, quiet, unordered);
}

SONDER_GQA_FORCEINLINE SONDER_AVX2_F16C_TARGET int GgmlQ4LoadHalf(const std::uint8_t* p) noexcept {
    std::uint16_t d = 0;
    std::memcpy(&d, p, 2);
    return static_cast<int>(d);
}

SONDER_GQA_FORCEINLINE SONDER_AVX2_F16C_TARGET __m128 GgmlQ4Scales4(const std::uint8_t* p, int stride) noexcept {
    __m128i h = _mm_cvtsi32_si128(GgmlQ4LoadHalf(p));
    h = _mm_insert_epi16(h, GgmlQ4LoadHalf(p + stride), 1);
    h = _mm_insert_epi16(h, GgmlQ4LoadHalf(p + 2 * stride), 2);
    h = _mm_insert_epi16(h, GgmlQ4LoadHalf(p + 3 * stride), 3);
    return _mm_cvtph_ps(h);
}

SONDER_GQA_FORCEINLINE SONDER_AVX2_F16C_TARGET __m256i GgmlQ4Dot8(
    __m256i codes, const std::int8_t* q, __m256i ones) noexcept {
    // 2 * 15 * 128 < INT16_MAX. Bias correction follows horizontal reduction.
    const __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(q));
    return _mm256_madd_epi16(_mm256_maddubs_epi16(codes, v), ones);
}

SONDER_GQA_FORCEINLINE SONDER_AVX2_F16C_TARGET float GgmlQ4HSum128(__m128 x) noexcept {
    x = _mm_add_ps(x, _mm_movehl_ps(x, x));
    return _mm_cvtss_f32(_mm_add_ss(x, _mm_shuffle_ps(x, x, 0x55)));
}

SONDER_GQA_FORCEINLINE SONDER_AVX2_F16C_TARGET __m256 GgmlQ4Bytes8(const std::uint8_t* p, __m256 scale) noexcept {
    const __m128i v = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
    return _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v)), scale);
}

// Borrowed native block bytes: exactly 16 payload bytes, including the final block.
// Returns unsigned codes in channel order; no FIR/Hadamard transform and no KV repack.
SONDER_GQA_FORCEINLINE SONDER_AVX2_F16C_TARGET __m256i GgmlQ4Biased(const std::uint8_t* p) noexcept {
    const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    const __m128i mask = _mm_set1_epi32(g_ggml_q8_shared_prefix_math.nibble_mask);
    const __m128i low = _mm_and_si128(packed, mask);
    const __m128i high = _mm_and_si128(_mm_srli_epi16(packed, 4), mask);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(low), high, 1);
}

SONDER_GQA_FORCEINLINE SONDER_AVX2_F16C_TARGET void GgmlQ4ScoreRow(const GgmlQ8ScanDesc& s, const std::uint8_t* k,
                                                                   float* logits) noexcept {
    const GgmlQ8SharedPrefixMath& m = g_ggml_q8_shared_prefix_math;
    const int stride = 18;
    const __m128 kd = GgmlQ4Scales4(k, stride);
    const __m256i ones = _mm256_set1_epi32(m.ones);
    __m256i raw[4];
    for (int b = 0; b < 4; ++b) raw[b] = GgmlQ4Biased(k + b * stride + 2);
    for (int r = 0; r < s.nr; ++r) {
        const GgmlQ8WorkingQuery& q = s.q[r];
        const __m256i a = GgmlQ4Dot8(raw[0], q.qs, ones);
        const __m256i b = GgmlQ4Dot8(raw[1], q.qs + 32, ones);
        const __m256i c = GgmlQ4Dot8(raw[2], q.qs + 64, ones);
        const __m256i d = GgmlQ4Dot8(raw[3], q.qs + 96, ones);
        const __m256i pairs = _mm256_hadd_epi32(_mm256_hadd_epi32(a, b), _mm256_hadd_epi32(c, d));
        const __m128i all = _mm_add_epi32(_mm256_castsi256_si128(pairs), _mm256_extracti128_si256(pairs, 1));
        const __m128i sum = _mm_load_si128(reinterpret_cast<const __m128i*>(q.s));
        const __m128i dot = _mm_sub_epi32(all, _mm_slli_epi32(sum, 3));
        const __m128 ds = _mm_mul_ps(kd, _mm_load_ps(q.d));
        const float score = GgmlQ4HSum128(_mm_mul_ps(ds, _mm_cvtepi32_ps(dot))) * s.scale;
        logits[r * kGgmlQ8Tile] = (q.nan != q.nan) ? q.nan : score;
    }
}

SONDER_GQA_FORCEINLINE SONDER_AVX2_F16C_TARGET void GgmlQ4UpdateRow(GgmlQ8ScanRow& row, float* z, int n, int offset) noexcept {
    const GgmlQ8SharedPrefixMath& math = g_ggml_q8_shared_prefix_math;
    float m = row.m;
    for (int i = 0; i < n; ++i) {
        if (row.logits != nullptr) row.logits[offset + i] = z[i];
        if (m == m && (z[i] > m || z[i] != z[i])) m = z[i];
    }
    if (m != row.m) {
        const float alpha = _mm_cvtss_f32(GgmlQ4Exp4(_mm_set1_ps(row.m - m), math.log2e));
        row.l *= alpha;
        const __m256 va = _mm256_set1_ps(alpha);
        for (int j = 0; j < kGgmlQ8HeadDim; j += 8) {
            _mm256_store_ps(row.u + j, _mm256_mul_ps(_mm256_load_ps(row.u + j), va));
        }
        row.m = m;
    }
    // Pure bit check (no std:: calls / COMDATs): zero weights and skip exp when row max is -inf
    // so GgmlQ4AccumValue never multiplies raw -inf logits into row.u (which poisons later finite tiles).
    std::uint32_t m_bits = 0u;
    std::memcpy(&m_bits, &m, sizeof(m_bits));
    if (m_bits == 0xFF800000u) {
        for (int i = 0; i < n; ++i) z[i] = 0.0F;
        return;
    }
    for (int i = n; (i & 3) != 0; ++i) z[i] = m;
    const __m128 vm = _mm_set1_ps(m);
    __m128 l = _mm_setzero_ps();
    for (int i = 0; i < n; i += 4) {
        const __m128 w = GgmlQ4Exp4(_mm_sub_ps(_mm_load_ps(z + i), vm), math.log2e);
        _mm_store_ps(z + i, w);
        if (i + 4 <= n) l = _mm_add_ps(l, w);
    }
    row.l += GgmlQ4HSum128(l);
    for (int i = n & ~3; i < n; ++i) row.l += z[i];
}

SONDER_GQA_FORCEINLINE SONDER_AVX2_F16C_TARGET void GgmlQ4AccumValue(const GgmlQ8ScanDesc& s, const std::uint8_t* v,
                                                                     const float* weights) noexcept {
    float scales_v[4];
    const int stride = 18;
    _mm_storeu_ps(scales_v, GgmlQ4Scales4(v, stride));
    for (int b = 0; b < 4; ++b) {
        const std::uint8_t* p = v + b * stride + 2;
        alignas(32) std::uint8_t decoded[32];
        const __m256i bias = _mm256_set1_epi32(g_ggml_q8_shared_prefix_math.nibble_bias);
        _mm256_store_si256(reinterpret_cast<__m256i*>(decoded), _mm256_sub_epi8(GgmlQ4Biased(p), bias));
        p = decoded;
        const __m256 f = _mm256_set1_ps(scales_v[b]);
        const __m256 a = GgmlQ4Bytes8(p, f);
        const __m256 c = GgmlQ4Bytes8(p + 8, f);
        const __m256 d = GgmlQ4Bytes8(p + 16, f);
        const __m256 e = GgmlQ4Bytes8(p + 24, f);
        for (int r = 0; r < s.nr; ++r) {
            const __m256 w = _mm256_set1_ps(weights[r * kGgmlQ8Tile]);
            float* u = s.rows[r].u + 32 * b;
            _mm256_store_ps(u, _mm256_fmadd_ps(w, a, _mm256_load_ps(u)));
            _mm256_store_ps(u + 8, _mm256_fmadd_ps(w, c, _mm256_load_ps(u + 8)));
            _mm256_store_ps(u + 16, _mm256_fmadd_ps(w, d, _mm256_load_ps(u + 16)));
            _mm256_store_ps(u + 24, _mm256_fmadd_ps(w, e, _mm256_load_ps(u + 24)));
        }
    }
}

}  // namespace

SONDER_AVX2_F16C_TARGET void Avx2GgmlQ4SharedPrefixScan(const GgmlQ8ScanDesc& s) noexcept {
    alignas(32) float tile[kGgmlQ8MaxRows * kGgmlQ8Tile];
    for (int t = 0; t < s.count;) {
        const int n = (s.count - t < kGgmlQ8Tile) ? (s.count - t) : kGgmlQ8Tile;
        for (int i = 0; i < n; ++i) {
            const int idx = s.first + t + i;
            const int cell = s.ids ? s.ids[idx] : idx;
            const std::uint8_t* k = s.kh + s.ks * static_cast<std::uint64_t>(cell);
            if (s.ids != nullptr) {
                const char* future = reinterpret_cast<const char*>(s.vh + s.vs * static_cast<std::uint64_t>(cell));
                _mm_prefetch(future, _MM_HINT_T0);
                _mm_prefetch(future + 64, _MM_HINT_T0);
            }
            GgmlQ4ScoreRow(s, k, tile + i);
        }
        for (int r = 0; r < s.nr; ++r) {
            GgmlQ4UpdateRow(s.rows[r], tile + r * kGgmlQ8Tile, n, s.trace_offset + t);
        }
        for (int i = 0; i < n; ++i) {
            const int idx = s.first + t + i;
            const int cell = s.ids ? s.ids[idx] : idx;
            GgmlQ4AccumValue(s, s.vh + s.vs * static_cast<std::uint64_t>(cell), tile + i);
        }
        t += n;
    }
}

#else

void Avx2GgmlQ4SharedPrefixScan(const GgmlQ8ScanDesc&) noexcept {}
#endif
}  // namespace sonder::backends::llamacpp::detail
