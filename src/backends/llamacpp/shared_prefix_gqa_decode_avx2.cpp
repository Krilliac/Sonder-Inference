// Strictly isolated AVX2 + FMA translation unit for shared-prefix multi-agent GQA decode.
// Includes ONLY `shared_prefix_gqa_decode_avx2_internal.hpp`, `<cstring>`, and `<immintrin.h>`
// so MSVC `/arch:AVX2` never emits `_Avx2WmemEnabledWeakValue = 1` or VEX-encoded stdlib COMDATs.
#include "shared_prefix_gqa_decode_avx2_internal.hpp"

#include <cstring>

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
#include <immintrin.h>
#define SONDER_HAS_X86_AVX2_INTRINSICS 1
#define SONDER_AVX2_TARGET __attribute__((target("avx2,fma")))
#define SONDER_AVX2_F16C_TARGET __attribute__((target("avx2,fma,f16c")))
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86)) && !defined(_M_ARM64) && !defined(_M_ARM64EC)
#include <immintrin.h>
#include <intrin.h>
#define SONDER_HAS_X86_AVX2_INTRINSICS 1
#define SONDER_AVX2_TARGET
#define SONDER_AVX2_F16C_TARGET
#else
#define SONDER_HAS_X86_AVX2_INTRINSICS 0
#define SONDER_AVX2_TARGET
#define SONDER_AVX2_F16C_TARGET
#endif

namespace sonder::backends::llamacpp::detail {

#if SONDER_HAS_X86_AVX2_INTRINSICS

namespace {

[[nodiscard]] inline std::uint32_t FloatToBitsLocal(float f) noexcept {
    std::uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

[[nodiscard]] inline float BitsToFloatLocal(std::uint32_t u) noexcept {
    float f = 0.0F;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

[[nodiscard]] inline float Bf16ToFp32Local(std::uint16_t b) noexcept {
    return BitsToFloatLocal(static_cast<std::uint32_t>(b) << 16u);
}

[[nodiscard]] inline std::uint16_t Fp32ToBf16RneLocal(float f) noexcept {
    std::uint32_t u = FloatToBitsLocal(f);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<std::uint16_t>((u >> 16u) | 0x0040u);
    }
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return static_cast<std::uint16_t>(u >> 16u);
}

[[nodiscard]] inline bool IsNanBits(std::uint32_t u) noexcept {
    return ((u & 0x7F800000u) == 0x7F800000u) && ((u & 0x007FFFFFu) != 0u);
}

[[nodiscard]] inline bool IsFiniteBits(std::uint32_t u) noexcept {
    return (u & 0x7F800000u) != 0x7F800000u;
}

[[nodiscard]] inline bool IsNegInfBits(std::uint32_t u) noexcept {
    return u == 0xFF800000u;
}

[[nodiscard]] inline float QuietNanLocal() noexcept {
    return BitsToFloatLocal(g_shared_prefix_avx2_constants.quiet_nan);
}

[[nodiscard]] inline float MaxPreservingNanLocal(float a, float b) noexcept {
    const std::uint32_t ua = FloatToBitsLocal(a);
    const std::uint32_t ub = FloatToBitsLocal(b);
    if (IsNanBits(ua)) return a;
    if (IsNanBits(ub)) return b;
    return (a > b) ? a : b;
}

SONDER_AVX2_TARGET inline float HorizontalSum256(__m256 v) noexcept {
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    const __m128 lo = _mm256_castps256_ps128(v);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 0x55));
    return _mm_cvtss_f32(s);
}

SONDER_AVX2_TARGET inline __m256 LoadBf16x8AsFp32(const std::uint16_t* p) noexcept {
    const __m128i b16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    const __m256i u32 = _mm256_cvtepu16_epi32(b16);
    return _mm256_castsi256_ps(_mm256_slli_epi32(u32, 16));
}

SONDER_AVX2_TARGET inline __m256 LoadInt8x8AsFp32(const std::int8_t* p) noexcept {
    const __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
    const __m256i q32 = _mm256_cvtepi8_epi32(q8);
    return _mm256_cvtepi32_ps(q32);
}

// Bit-exact 4-YMM in-register normalized 32-point Fast Walsh-Hadamard Transform.
// Executes butterfly stages `len = 1, 2, 4, 8, 16` in identical IEEE-754 evaluation order
// to scalar `ApplyNormalizedFwht32InPlace` with zero L1 stack spills.
SONDER_AVX2_TARGET inline void Avx2Fwht32Regs(__m256& v0, __m256& v1, __m256& v2, __m256& v3) noexcept {
    // Stage len = 1 (adjacent even/odd pairs within each YMM)
    {
        const __m256 s0 = _mm256_permute_ps(v0, 0xB1);
        const __m256 s1 = _mm256_permute_ps(v1, 0xB1);
        const __m256 s2 = _mm256_permute_ps(v2, 0xB1);
        const __m256 s3 = _mm256_permute_ps(v3, 0xB1);
        v0 = _mm256_blend_ps(_mm256_add_ps(v0, s0), _mm256_sub_ps(s0, v0), 0xAA);
        v1 = _mm256_blend_ps(_mm256_add_ps(v1, s1), _mm256_sub_ps(s1, v1), 0xAA);
        v2 = _mm256_blend_ps(_mm256_add_ps(v2, s2), _mm256_sub_ps(s2, v2), 0xAA);
        v3 = _mm256_blend_ps(_mm256_add_ps(v3, s3), _mm256_sub_ps(s3, v3), 0xAA);
    }
    // Stage len = 2 (64-bit pair swaps within each 128-bit lane)
    {
        const __m256 s0 = _mm256_permute_ps(v0, 0x4E);
        const __m256 s1 = _mm256_permute_ps(v1, 0x4E);
        const __m256 s2 = _mm256_permute_ps(v2, 0x4E);
        const __m256 s3 = _mm256_permute_ps(v3, 0x4E);
        v0 = _mm256_blend_ps(_mm256_add_ps(v0, s0), _mm256_sub_ps(s0, v0), 0xCC);
        v1 = _mm256_blend_ps(_mm256_add_ps(v1, s1), _mm256_sub_ps(s1, v1), 0xCC);
        v2 = _mm256_blend_ps(_mm256_add_ps(v2, s2), _mm256_sub_ps(s2, v2), 0xCC);
        v3 = _mm256_blend_ps(_mm256_add_ps(v3, s3), _mm256_sub_ps(s3, v3), 0xCC);
    }
    // Stage len = 4 (128-bit lane swaps within each YMM)
    {
        const __m256 s0 = _mm256_permute2f128_ps(v0, v0, 0x01);
        const __m256 s1 = _mm256_permute2f128_ps(v1, v1, 0x01);
        const __m256 s2 = _mm256_permute2f128_ps(v2, v2, 0x01);
        const __m256 s3 = _mm256_permute2f128_ps(v3, v3, 0x01);
        v0 = _mm256_blend_ps(_mm256_add_ps(v0, s0), _mm256_sub_ps(s0, v0), 0xF0);
        v1 = _mm256_blend_ps(_mm256_add_ps(v1, s1), _mm256_sub_ps(s1, v1), 0xF0);
        v2 = _mm256_blend_ps(_mm256_add_ps(v2, s2), _mm256_sub_ps(s2, v2), 0xF0);
        v3 = _mm256_blend_ps(_mm256_add_ps(v3, s3), _mm256_sub_ps(s3, v3), 0xF0);
    }
    // Stages len = 8 and len = 16 + orthogonal `1 / sqrt(32)` normalization (zero shuffles!)
    const __m256 t0 = _mm256_add_ps(v0, v1);
    const __m256 t1 = _mm256_sub_ps(v0, v1);
    const __m256 t2 = _mm256_add_ps(v2, v3);
    const __m256 t3 = _mm256_sub_ps(v2, v3);
    const __m256 vnorm = _mm256_set1_ps(g_shared_prefix_avx2_constants.fp32[0]);
    v0 = _mm256_mul_ps(_mm256_add_ps(t0, t2), vnorm);
    v1 = _mm256_mul_ps(_mm256_add_ps(t1, t3), vnorm);
    v2 = _mm256_mul_ps(_mm256_sub_ps(t0, t2), vnorm);
    v3 = _mm256_mul_ps(_mm256_sub_ps(t1, t3), vnorm);
}

// In-register 8x8 FP32 transpose (`r0..r7` replaced by their 8 transposed columns).
SONDER_AVX2_TARGET inline void Transpose8x8Regs(__m256& r0, __m256& r1, __m256& r2, __m256& r3, __m256& r4,
                                                __m256& r5, __m256& r6, __m256& r7) noexcept {
    const __m256 t0 = _mm256_unpacklo_ps(r0, r1);
    const __m256 t1 = _mm256_unpackhi_ps(r0, r1);
    const __m256 t2 = _mm256_unpacklo_ps(r2, r3);
    const __m256 t3 = _mm256_unpackhi_ps(r2, r3);
    const __m256 t4 = _mm256_unpacklo_ps(r4, r5);
    const __m256 t5 = _mm256_unpackhi_ps(r4, r5);
    const __m256 t6 = _mm256_unpacklo_ps(r6, r7);
    const __m256 t7 = _mm256_unpackhi_ps(r6, r7);

    const __m256 s0 = _mm256_shuffle_ps(t0, t2, 0x44);
    const __m256 s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
    const __m256 s2 = _mm256_shuffle_ps(t1, t3, 0x44);
    const __m256 s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
    const __m256 s4 = _mm256_shuffle_ps(t4, t6, 0x44);
    const __m256 s5 = _mm256_shuffle_ps(t4, t6, 0xEE);
    const __m256 s6 = _mm256_shuffle_ps(t5, t7, 0x44);
    const __m256 s7 = _mm256_shuffle_ps(t5, t7, 0xEE);

    r0 = _mm256_permute2f128_ps(s0, s4, 0x20);
    r1 = _mm256_permute2f128_ps(s1, s5, 0x20);
    r2 = _mm256_permute2f128_ps(s2, s6, 0x20);
    r3 = _mm256_permute2f128_ps(s3, s7, 0x20);
    r4 = _mm256_permute2f128_ps(s0, s4, 0x31);
    r5 = _mm256_permute2f128_ps(s1, s5, 0x31);
    r6 = _mm256_permute2f128_ps(s2, s6, 0x31);
    r7 = _mm256_permute2f128_ps(s3, s7, 0x31);
}

// 1-ULP (~1.2e-7 rel err) vectorized Cody-Waite + degree-6 Horner `expf` on `[-inf, +88.72]`,
// supporting full IEEE-754 gradual-underflow subnormals down to `-103.972F` and preserving
// quiet NaNs on unordered lanes.
SONDER_AVX2_TARGET inline __m256 Avx2ExpPs(__m256 x_in) noexcept {
    const __m256 nan_mask = _mm256_cmp_ps(x_in, x_in, _CMP_UNORD_Q);
    const __m256 v_min = _mm256_set1_ps(g_shared_prefix_avx2_constants.fp32[1]);
    const __m256 v_max = _mm256_set1_ps(g_shared_prefix_avx2_constants.fp32[2]);
    const __m256 valid_mask = _mm256_cmp_ps(x_in, v_min, _CMP_GT_OQ);
    __m256 x = _mm256_min_ps(_mm256_max_ps(x_in, v_min), v_max);

    const __m256 inv_ln2 = _mm256_set1_ps(g_shared_prefix_avx2_constants.fp32[3]);
    const __m256 ln2_hi = _mm256_set1_ps(g_shared_prefix_avx2_constants.fp32[4]);
    const __m256 ln2_lo = _mm256_set1_ps(g_shared_prefix_avx2_constants.fp32[5]);

    const __m256 vn = _mm256_round_ps(_mm256_mul_ps(x, inv_ln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(vn, ln2_hi, x);
    r = _mm256_fnmadd_ps(vn, ln2_lo, r);

    __m256 p = _mm256_set1_ps(g_shared_prefix_avx2_constants.fp32[6]);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(g_shared_prefix_avx2_constants.fp32[7]));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(g_shared_prefix_avx2_constants.fp32[8]));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(g_shared_prefix_avx2_constants.fp32[9]));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(g_shared_prefix_avx2_constants.fp32[10]));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(g_shared_prefix_avx2_constants.fp32[11]));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(g_shared_prefix_avx2_constants.fp32[11]));

    const __m256i ni = _mm256_cvtps_epi32(vn);
    const __m256i bias = _mm256_set1_epi32(g_shared_prefix_avx2_constants.i32[0]);
    // Split `ni in [-150, 128]` into two normal IEEE-754 exponents `n1, n2 in [-75, 64]`
    // so hardware `vmulps` produces exact RNE gradual-underflow subnormals on `[-103.97F, -87.33F]`.
    const __m256i n1 = _mm256_srai_epi32(ni, 1);
    const __m256i n2 = _mm256_sub_epi32(ni, n1);
    const __m256 pow2n1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(n1, bias), 23));
    const __m256 pow2n2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(n2, bias), 23));
    const __m256 scaled = _mm256_mul_ps(_mm256_mul_ps(p, pow2n1), pow2n2);
    const __m256 finite_or_zero = _mm256_and_ps(scaled, valid_mask);
    return _mm256_or_ps(finite_or_zero, nan_mask);
}

SONDER_AVX2_TARGET inline float ExpScalarLocal(float x) noexcept {
    return _mm_cvtss_f32(_mm256_castps256_ps128(Avx2ExpPs(_mm256_set1_ps(x))));
}

#if defined(_MSC_VER)
#define SONDER_GQA_AVX2_FORCEINLINE static __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#define SONDER_GQA_AVX2_FORCEINLINE static inline __attribute__((always_inline))
#else
#define SONDER_GQA_AVX2_FORCEINLINE static inline
#endif

// Vectorized online-softmax rescale operating directly on transposed `[dim, 8]` `o_t8` layout:
// handles first-tile `-inf` initialization, FP32 underflow (`a_old == 0.0F` bit-clear), and sticky NaNs
// without any `[dim, 8] <-> [8, dim]` transpose!
SONDER_GQA_AVX2_FORCEINLINE SONDER_AVX2_TARGET void RescaleTransposedOutput8(const float* m_prev8, const float* tile_max8, float* m_new8,
                                                        float* a_old8, float* o_t8, std::size_t dim) noexcept {
    alignas(32) std::uint32_t zero_mask[8];
    alignas(32) std::uint32_t nan_fill_mask[8];
    alignas(32) float scale_lane[8];
    bool need_touch_o = false;

    for (std::size_t r = 0; r < 8u; ++r) {
        const float m_prev = m_prev8[r];
        const std::uint32_t u_prev = FloatToBitsLocal(m_prev);
        const bool had_prior = !IsNegInfBits(u_prev);
        const float mn = MaxPreservingNanLocal(m_prev, tile_max8[r]);
        m_new8[r] = mn;
        const std::uint32_t u_mn = FloatToBitsLocal(mn);

        if (!had_prior) {
            a_old8[r] = 0.0F;
            if (IsNanBits(u_mn)) {
                zero_mask[r] = 0xFFFFFFFFu;
                nan_fill_mask[r] = 0x7FC00000u;
                scale_lane[r] = 0.0F;
                need_touch_o = true;
            } else {
                // `o_t8` lane is already zero-initialized prior to the first non-empty tile.
                zero_mask[r] = 0u;
                nan_fill_mask[r] = 0u;
                scale_lane[r] = g_shared_prefix_avx2_constants.fp32[11];
            }
        } else if (IsNanBits(u_prev) || IsNanBits(u_mn)) {
            a_old8[r] = QuietNanLocal();
            zero_mask[r] = 0xFFFFFFFFu;
            nan_fill_mask[r] = 0x7FC00000u;
            scale_lane[r] = 0.0F;
            need_touch_o = true;
        } else if (!IsFiniteBits(u_prev)) {
            const float diff = m_prev - mn;
            if (IsNanBits(FloatToBitsLocal(diff))) {
                a_old8[r] = QuietNanLocal();
                zero_mask[r] = 0xFFFFFFFFu;
                nan_fill_mask[r] = 0x7FC00000u;
                scale_lane[r] = 0.0F;
                need_touch_o = true;
            } else {
                a_old8[r] = g_shared_prefix_avx2_constants.fp32[11];
                zero_mask[r] = 0u;
                nan_fill_mask[r] = 0u;
                scale_lane[r] = g_shared_prefix_avx2_constants.fp32[11];
            }
        } else {
            const float a = ExpScalarLocal(m_prev - mn);
            a_old8[r] = a;
            if (a == g_shared_prefix_avx2_constants.fp32[17]) {
                // FP32 underflow (`m_prev - mn < -103.972F` with gradual-underflow subnormals): bit-clear `o_t8` lane before multiplying!
                zero_mask[r] = 0xFFFFFFFFu;
                nan_fill_mask[r] = 0u;
                scale_lane[r] = g_shared_prefix_avx2_constants.fp32[17];
                need_touch_o = true;
            } else if (a == g_shared_prefix_avx2_constants.fp32[11]) {
                zero_mask[r] = 0u;
                nan_fill_mask[r] = 0u;
                scale_lane[r] = g_shared_prefix_avx2_constants.fp32[11];
            } else {
                zero_mask[r] = 0u;
                nan_fill_mask[r] = 0u;
                scale_lane[r] = a;
                need_touch_o = true;
            }
        }
    }

    if (!need_touch_o) {
        return;
    }

    const __m256 v_zero_m =
        _mm256_castsi256_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(zero_mask)));
    const __m256 v_nan_m =
        _mm256_castsi256_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(nan_fill_mask)));
    const __m256 v_scale = _mm256_load_ps(scale_lane);

    for (std::size_t d = 0; d < dim; ++d) {
        __m256 vo = _mm256_loadu_ps(o_t8 + d * 8u);
        vo = _mm256_andnot_ps(v_zero_m, vo);
        vo = _mm256_mul_ps(vo, v_scale);
        vo = _mm256_or_ps(vo, v_nan_m);
        _mm256_storeu_ps(o_t8 + d * 8u, vo);
    }
}
}  // namespace

SONDER_AVX2_TARGET void Avx2Fwht32InPlace(float* data, std::size_t num_blocks32) noexcept {
    for (std::size_t b = 0; b < num_blocks32; ++b) {
        float* x = data + b * 32u;
        __m256 v0 = _mm256_loadu_ps(x + 0u);
        __m256 v1 = _mm256_loadu_ps(x + 8u);
        __m256 v2 = _mm256_loadu_ps(x + 16u);
        __m256 v3 = _mm256_loadu_ps(x + 24u);
        Avx2Fwht32Regs(v0, v1, v2, v3);
        _mm256_storeu_ps(x + 0u, v0);
        _mm256_storeu_ps(x + 8u, v1);
        _mm256_storeu_ps(x + 16u, v2);
        _mm256_storeu_ps(x + 24u, v3);
    }
}

SONDER_AVX2_TARGET void Avx2Fwht32Copy(const float* src, float* dst, std::size_t num_blocks32) noexcept {
    for (std::size_t b = 0; b < num_blocks32; ++b) {
        const float* x = src + b * 32u;
        float* y = dst + b * 32u;
        __m256 v0 = _mm256_loadu_ps(x + 0u);
        __m256 v1 = _mm256_loadu_ps(x + 8u);
        __m256 v2 = _mm256_loadu_ps(x + 16u);
        __m256 v3 = _mm256_loadu_ps(x + 24u);
        Avx2Fwht32Regs(v0, v1, v2, v3);
        _mm256_storeu_ps(y + 0u, v0);
        _mm256_storeu_ps(y + 8u, v1);
        _mm256_storeu_ps(y + 16u, v2);
        _mm256_storeu_ps(y + 24u, v3);
    }
}

SONDER_AVX2_TARGET void Avx2QuantizeRowBf16ToQ8_0(const std::uint16_t* src_bf16, std::size_t num_blocks32,
                                                  SharedKvBlockQ8_0* dst_blocks, bool apply_hadamard32) noexcept {
    const __m256i abs_mask = _mm256_set1_epi32(g_shared_prefix_avx2_constants.i32[1]);
    const __m256i exp_mask = _mm256_set1_epi32(g_shared_prefix_avx2_constants.i32[2]);
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_neg127 = _mm256_set1_ps(g_shared_prefix_avx2_constants.fp32[12]);
    const __m256 v_pos127 = _mm256_set1_ps(g_shared_prefix_avx2_constants.fp32[13]);
    const std::uint16_t qnan_bf16 = Fp32ToBf16RneLocal(QuietNanLocal());

    for (std::size_t b = 0; b < num_blocks32; ++b) {
        const std::uint16_t* src = src_bf16 + b * 32u;
        __m256 v0 = LoadBf16x8AsFp32(src + 0u);
        __m256 v1 = LoadBf16x8AsFp32(src + 8u);
        __m256 v2 = LoadBf16x8AsFp32(src + 16u);
        __m256 v3 = LoadBf16x8AsFp32(src + 24u);

        if (apply_hadamard32) {
            Avx2Fwht32Regs(v0, v1, v2, v3);
        }

        // Sign-stripped IEEE-754 bits `[0, 0x7FFFFFFF]` are strictly monotonic as signed `int32_t`:
        // finite `<= 0x7F7FFFFF`, `+/-Inf == 0x7F800000`, `NaN >= 0x7F800001`.
        const __m256i a01 = _mm256_max_epi32(_mm256_and_si256(_mm256_castps_si256(v0), abs_mask),
                                             _mm256_and_si256(_mm256_castps_si256(v1), abs_mask));
        const __m256i a23 = _mm256_max_epi32(_mm256_and_si256(_mm256_castps_si256(v2), abs_mask),
                                             _mm256_and_si256(_mm256_castps_si256(v3), abs_mask));
        const __m256i a0123 = _mm256_max_epi32(a01, a23);
        const __m128i m128 = _mm_max_epi32(_mm256_castsi256_si128(a0123), _mm256_extracti128_si256(a0123, 1));
        const __m128i m64 = _mm_max_epi32(m128, _mm_shuffle_epi32(m128, 0x4E));
        const __m128i m32 = _mm_max_epi32(m64, _mm_shuffle_epi32(m64, 0xB1));
        const std::uint32_t max_bits = static_cast<std::uint32_t>(_mm_cvtsi128_si32(m32));

        if (max_bits >= 0x7F800000u) {
            dst_blocks[b].d_bf16 = qnan_bf16;
            std::memset(dst_blocks[b].qs, 0, sizeof(dst_blocks[b].qs));
            continue;
        }

        const float amax = BitsToFloatLocal(max_bits);
        const std::uint16_t scale_bf16 = Fp32ToBf16RneLocal(amax / g_shared_prefix_avx2_constants.fp32[13]);
        const float scale_eff = Bf16ToFp32Local(scale_bf16);
        const float inv_scale =
            (scale_eff > 0.0F && IsFiniteBits(FloatToBitsLocal(scale_eff))) ? (g_shared_prefix_avx2_constants.fp32[11] / scale_eff) : 0.0F;
        dst_blocks[b].d_bf16 = scale_bf16;

        const __m256 v_inv = _mm256_set1_ps(inv_scale);
        auto quant8 = [&](__m256 v) noexcept -> __m256i {
            const __m256 prod = _mm256_mul_ps(v, v_inv);
            const __m256i p_exp = _mm256_and_si256(_mm256_castps_si256(prod), exp_mask);
            const __m256 nonfinite_m = _mm256_castsi256_ps(_mm256_cmpeq_epi32(p_exp, exp_mask));
            const __m256 ge_zero = _mm256_cmp_ps(v, v_zero, _CMP_GE_OQ);
            const __m256 sat_fallback = _mm256_blendv_ps(v_neg127, v_pos127, ge_zero);
            const __m256 clamped = _mm256_min_ps(_mm256_max_ps(prod, v_neg127), v_pos127);
            const __m256 safe = _mm256_blendv_ps(clamped, sat_fallback, nonfinite_m);
            const __m256 rne = _mm256_round_ps(safe, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            return _mm256_cvtps_epi32(rne);
        };

        const __m256i q0 = quant8(v0);
        const __m256i q1 = quant8(v1);
        const __m256i q2 = quant8(v2);
        const __m256i q3 = quant8(v3);

        const __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8);
        const __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q2, q3), 0xD8);
        const __m256i b32 = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_blocks[b].qs), b32);
    }
}

SONDER_AVX2_TARGET void Avx2PackQueries8(const float* q_row8, std::size_t dim, float* q_t8) noexcept {
    std::size_t d0 = 0;
    for (; d0 + 8u <= dim; d0 += 8u) {
        __m256 r0 = _mm256_loadu_ps(q_row8 + 0u * dim + d0);
        __m256 r1 = _mm256_loadu_ps(q_row8 + 1u * dim + d0);
        __m256 r2 = _mm256_loadu_ps(q_row8 + 2u * dim + d0);
        __m256 r3 = _mm256_loadu_ps(q_row8 + 3u * dim + d0);
        __m256 r4 = _mm256_loadu_ps(q_row8 + 4u * dim + d0);
        __m256 r5 = _mm256_loadu_ps(q_row8 + 5u * dim + d0);
        __m256 r6 = _mm256_loadu_ps(q_row8 + 6u * dim + d0);
        __m256 r7 = _mm256_loadu_ps(q_row8 + 7u * dim + d0);
        Transpose8x8Regs(r0, r1, r2, r3, r4, r5, r6, r7);
        _mm256_storeu_ps(q_t8 + (d0 + 0u) * 8u, r0);
        _mm256_storeu_ps(q_t8 + (d0 + 1u) * 8u, r1);
        _mm256_storeu_ps(q_t8 + (d0 + 2u) * 8u, r2);
        _mm256_storeu_ps(q_t8 + (d0 + 3u) * 8u, r3);
        _mm256_storeu_ps(q_t8 + (d0 + 4u) * 8u, r4);
        _mm256_storeu_ps(q_t8 + (d0 + 5u) * 8u, r5);
        _mm256_storeu_ps(q_t8 + (d0 + 6u) * 8u, r6);
        _mm256_storeu_ps(q_t8 + (d0 + 7u) * 8u, r7);
    }
    for (; d0 < dim; ++d0) {
        float* dst = q_t8 + d0 * 8u;
        for (std::size_t r = 0; r < 8u; ++r) {
            dst[r] = q_row8[r * dim + d0];
        }
    }
}

SONDER_AVX2_TARGET void Avx2UnpackOutputs8(const float* o_t8, std::size_t dim, float* o_row8) noexcept {
    std::size_t d0 = 0;
    for (; d0 + 8u <= dim; d0 += 8u) {
        __m256 r0 = _mm256_loadu_ps(o_t8 + (d0 + 0u) * 8u);
        __m256 r1 = _mm256_loadu_ps(o_t8 + (d0 + 1u) * 8u);
        __m256 r2 = _mm256_loadu_ps(o_t8 + (d0 + 2u) * 8u);
        __m256 r3 = _mm256_loadu_ps(o_t8 + (d0 + 3u) * 8u);
        __m256 r4 = _mm256_loadu_ps(o_t8 + (d0 + 4u) * 8u);
        __m256 r5 = _mm256_loadu_ps(o_t8 + (d0 + 5u) * 8u);
        __m256 r6 = _mm256_loadu_ps(o_t8 + (d0 + 6u) * 8u);
        __m256 r7 = _mm256_loadu_ps(o_t8 + (d0 + 7u) * 8u);
        Transpose8x8Regs(r0, r1, r2, r3, r4, r5, r6, r7);
        _mm256_storeu_ps(o_row8 + 0u * dim + d0, r0);
        _mm256_storeu_ps(o_row8 + 1u * dim + d0, r1);
        _mm256_storeu_ps(o_row8 + 2u * dim + d0, r2);
        _mm256_storeu_ps(o_row8 + 3u * dim + d0, r3);
        _mm256_storeu_ps(o_row8 + 4u * dim + d0, r4);
        _mm256_storeu_ps(o_row8 + 5u * dim + d0, r5);
        _mm256_storeu_ps(o_row8 + 6u * dim + d0, r6);
        _mm256_storeu_ps(o_row8 + 7u * dim + d0, r7);
    }
    for (; d0 < dim; ++d0) {
        const float* src = o_t8 + d0 * 8u;
        for (std::size_t r = 0; r < 8u; ++r) {
            o_row8[r * dim + d0] = src[r];
        }
    }
}

SONDER_AVX2_TARGET void Avx2ScaleAndPackBf16(const float* src_fp32, float scale, std::size_t count,
                                             std::uint16_t* dst_bf16, float* dst_fp32) noexcept {
    const __m256 vscale = _mm256_set1_ps(scale);
    const __m256i v_bias = _mm256_set1_epi32(g_shared_prefix_avx2_constants.i32[3]);
    const __m256i v_one = _mm256_set1_epi32(g_shared_prefix_avx2_constants.i32[4]);
    const __m256i v_qnan_bit = _mm256_set1_epi32(g_shared_prefix_avx2_constants.i32[5]);

    std::size_t i = 0;
    for (; i + 8u <= count; i += 8u) {
        const __m256 vf = _mm256_mul_ps(_mm256_loadu_ps(src_fp32 + i), vscale);
        if (dst_fp32 != nullptr) {
            _mm256_storeu_ps(dst_fp32 + i, vf);
        }
        if (dst_bf16 != nullptr) {
            const __m256i u = _mm256_castps_si256(vf);
            const __m256i nan_m = _mm256_castps_si256(_mm256_cmp_ps(vf, vf, _CMP_UNORD_Q));
            const __m256i hi16 = _mm256_srli_epi32(u, 16);
            const __m256i lsb = _mm256_and_si256(hi16, v_one);
            const __m256i rnd = _mm256_srli_epi32(_mm256_add_epi32(u, _mm256_add_epi32(v_bias, lsb)), 16);
            const __m256i qnan = _mm256_or_si256(hi16, v_qnan_bit);
            const __m256i res32 = _mm256_blendv_epi8(rnd, qnan, nan_m);
            const __m128i lo = _mm256_castsi256_si128(res32);
            const __m128i hi = _mm256_extracti128_si256(res32, 1);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_bf16 + i), _mm_packus_epi32(lo, hi));
        }
    }
    for (; i < count; ++i) {
        const float f = src_fp32[i] * scale;
        if (dst_fp32 != nullptr) {
            dst_fp32[i] = f;
        }
        if (dst_bf16 != nullptr) {
            dst_bf16[i] = Fp32ToBf16RneLocal(f);
        }
    }
}

SONDER_AVX2_TARGET void Avx2SweepFp32TileQuery16Prepacked(const float* q_t_lo, const float* q_t_hi,
                                                          const float* k_tile_fp32, const float* v_tile_fp32,
                                                          std::size_t tlen, std::size_t dim, float scale,
                                                          float* m_acc16, float* l_acc16, float* o_t_lo,
                                                          float* o_t_hi, float* scratch_sc_w16) noexcept {
    // 1. 16-Query x 4-Token AVX2 FMA Score GEMM (`8` independent YMM accumulators saturate dual FMA pipes!).
    const __m256 vscale = _mm256_set1_ps(scale);
    __m256 vmax_lo = _mm256_castsi256_ps(_mm256_set1_epi32(g_shared_prefix_avx2_constants.i32[6]));
    __m256 vmax_hi = vmax_lo;
    __m256 vnan_lo = _mm256_setzero_ps();
    __m256 vnan_hi = _mm256_setzero_ps();

    std::size_t t = 0;
    for (; t + 4u <= tlen; t += 4u) {
        const float* k0 = k_tile_fp32 + (t + 0u) * dim;
        const float* k1 = k_tile_fp32 + (t + 1u) * dim;
        const float* k2 = k_tile_fp32 + (t + 2u) * dim;
        const float* k3 = k_tile_fp32 + (t + 3u) * dim;

        __m256 a0_lo = _mm256_setzero_ps(), a0_hi = _mm256_setzero_ps();
        __m256 a1_lo = _mm256_setzero_ps(), a1_hi = _mm256_setzero_ps();
        __m256 a2_lo = _mm256_setzero_ps(), a2_hi = _mm256_setzero_ps();
        __m256 a3_lo = _mm256_setzero_ps(), a3_hi = _mm256_setzero_ps();

        for (std::size_t d = 0; d < dim; ++d) {
            const __m256 vq_lo = _mm256_loadu_ps(q_t_lo + d * 8u);
            const __m256 vq_hi = _mm256_loadu_ps(q_t_hi + d * 8u);

            const __m256 vk0 = _mm256_broadcast_ss(k0 + d);
            a0_lo = _mm256_fmadd_ps(vq_lo, vk0, a0_lo);
            a0_hi = _mm256_fmadd_ps(vq_hi, vk0, a0_hi);

            const __m256 vk1 = _mm256_broadcast_ss(k1 + d);
            a1_lo = _mm256_fmadd_ps(vq_lo, vk1, a1_lo);
            a1_hi = _mm256_fmadd_ps(vq_hi, vk1, a1_hi);

            const __m256 vk2 = _mm256_broadcast_ss(k2 + d);
            a2_lo = _mm256_fmadd_ps(vq_lo, vk2, a2_lo);
            a2_hi = _mm256_fmadd_ps(vq_hi, vk2, a2_hi);

            const __m256 vk3 = _mm256_broadcast_ss(k3 + d);
            a3_lo = _mm256_fmadd_ps(vq_lo, vk3, a3_lo);
            a3_hi = _mm256_fmadd_ps(vq_hi, vk3, a3_hi);
        }

        a0_lo = _mm256_mul_ps(a0_lo, vscale);
        a0_hi = _mm256_mul_ps(a0_hi, vscale);
        a1_lo = _mm256_mul_ps(a1_lo, vscale);
        a1_hi = _mm256_mul_ps(a1_hi, vscale);
        a2_lo = _mm256_mul_ps(a2_lo, vscale);
        a2_hi = _mm256_mul_ps(a2_hi, vscale);
        a3_lo = _mm256_mul_ps(a3_lo, vscale);
        a3_hi = _mm256_mul_ps(a3_hi, vscale);

        // Test each score lane independently via pairwise `_CMP_UNORD_Q` (true iff either operand is NaN)
        // without summing across tokens (`+2^127 + 2^127 -> +Inf` plus `-2^127 + -2^127 -> -Inf` would
        // otherwise fabricate `+Inf + (-Inf) = NaN` on valid extreme finite or infinite scores!).
        const __m256 nan01_lo = _mm256_cmp_ps(a0_lo, a1_lo, _CMP_UNORD_Q);
        const __m256 nan23_lo = _mm256_cmp_ps(a2_lo, a3_lo, _CMP_UNORD_Q);
        const __m256 nan01_hi = _mm256_cmp_ps(a0_hi, a1_hi, _CMP_UNORD_Q);
        const __m256 nan23_hi = _mm256_cmp_ps(a2_hi, a3_hi, _CMP_UNORD_Q);
        vnan_lo = _mm256_or_ps(vnan_lo, _mm256_or_ps(nan01_lo, nan23_lo));
        vnan_hi = _mm256_or_ps(vnan_hi, _mm256_or_ps(nan01_hi, nan23_hi));
        vmax_lo = _mm256_max_ps(vmax_lo, _mm256_max_ps(_mm256_max_ps(a0_lo, a1_lo), _mm256_max_ps(a2_lo, a3_lo)));
        vmax_hi = _mm256_max_ps(vmax_hi, _mm256_max_ps(_mm256_max_ps(a0_hi, a1_hi), _mm256_max_ps(a2_hi, a3_hi)));

        _mm256_storeu_ps(scratch_sc_w16 + (t + 0u) * 16u + 0u, a0_lo);
        _mm256_storeu_ps(scratch_sc_w16 + (t + 0u) * 16u + 8u, a0_hi);
        _mm256_storeu_ps(scratch_sc_w16 + (t + 1u) * 16u + 0u, a1_lo);
        _mm256_storeu_ps(scratch_sc_w16 + (t + 1u) * 16u + 8u, a1_hi);
        _mm256_storeu_ps(scratch_sc_w16 + (t + 2u) * 16u + 0u, a2_lo);
        _mm256_storeu_ps(scratch_sc_w16 + (t + 2u) * 16u + 8u, a2_hi);
        _mm256_storeu_ps(scratch_sc_w16 + (t + 3u) * 16u + 0u, a3_lo);
        _mm256_storeu_ps(scratch_sc_w16 + (t + 3u) * 16u + 8u, a3_hi);
    }
    for (; t < tlen; ++t) {
        const float* kt = k_tile_fp32 + t * dim;
        __m256 a_lo = _mm256_setzero_ps();
        __m256 a_hi = _mm256_setzero_ps();
        for (std::size_t d = 0; d < dim; ++d) {
            const __m256 vk = _mm256_broadcast_ss(kt + d);
            a_lo = _mm256_fmadd_ps(_mm256_loadu_ps(q_t_lo + d * 8u), vk, a_lo);
            a_hi = _mm256_fmadd_ps(_mm256_loadu_ps(q_t_hi + d * 8u), vk, a_hi);
        }
        a_lo = _mm256_mul_ps(a_lo, vscale);
        a_hi = _mm256_mul_ps(a_hi, vscale);
        vnan_lo = _mm256_or_ps(vnan_lo, _mm256_cmp_ps(a_lo, a_lo, _CMP_UNORD_Q));
        vnan_hi = _mm256_or_ps(vnan_hi, _mm256_cmp_ps(a_hi, a_hi, _CMP_UNORD_Q));
        vmax_lo = _mm256_max_ps(vmax_lo, a_lo);
        vmax_hi = _mm256_max_ps(vmax_hi, a_hi);
        _mm256_storeu_ps(scratch_sc_w16 + t * 16u + 0u, a_lo);
        _mm256_storeu_ps(scratch_sc_w16 + t * 16u + 8u, a_hi);
    }
    vmax_lo = _mm256_or_ps(vmax_lo, vnan_lo);
    vmax_hi = _mm256_or_ps(vmax_hi, vnan_hi);

    // 2. Vectorized 16-Query Online-Softmax Rescale directly on `[dim, 8]` `o_t_lo` and `o_t_hi`.
    alignas(32) float tile_max[16];
    alignas(32) float m_new[16];
    alignas(32) float a_old[16];
    _mm256_store_ps(tile_max + 0u, vmax_lo);
    _mm256_store_ps(tile_max + 8u, vmax_hi);
    RescaleTransposedOutput8(m_acc16 + 0u, tile_max + 0u, m_new + 0u, a_old + 0u, o_t_lo, dim);
    RescaleTransposedOutput8(m_acc16 + 8u, tile_max + 8u, m_new + 8u, a_old + 8u, o_t_hi, dim);

    const __m256 vm_new_lo = _mm256_load_ps(m_new + 0u);
    const __m256 vm_new_hi = _mm256_load_ps(m_new + 8u);
    __m256 vlsum_lo = _mm256_setzero_ps();
    __m256 vlsum_hi = _mm256_setzero_ps();
    for (std::size_t ti = 0; ti < tlen; ++ti) {
        float* sw = scratch_sc_w16 + ti * 16u;
        const __m256 w_lo = Avx2ExpPs(_mm256_sub_ps(_mm256_loadu_ps(sw + 0u), vm_new_lo));
        const __m256 w_hi = Avx2ExpPs(_mm256_sub_ps(_mm256_loadu_ps(sw + 8u), vm_new_hi));
        _mm256_storeu_ps(sw + 0u, w_lo);
        _mm256_storeu_ps(sw + 8u, w_hi);
        vlsum_lo = _mm256_add_ps(vlsum_lo, w_lo);
        vlsum_hi = _mm256_add_ps(vlsum_hi, w_hi);
    }
    alignas(32) float lsum[16];
    _mm256_store_ps(lsum + 0u, vlsum_lo);
    _mm256_store_ps(lsum + 8u, vlsum_hi);
    for (std::size_t r = 0; r < 16u; ++r) {
        l_acc16[r] = a_old[r] * l_acc16[r] + lsum[r];
        m_acc16[r] = m_new[r];
    }

    // 3. Register-Resident 16-Query x 4-Dim (`8` YMM accumulators, ZERO 8x8 transposes!) Weighted V GEMM.
    std::size_t d0 = 0;
    for (; d0 + 4u <= dim; d0 += 4u) {
        __m256 o0_lo = _mm256_loadu_ps(o_t_lo + (d0 + 0u) * 8u);
        __m256 o0_hi = _mm256_loadu_ps(o_t_hi + (d0 + 0u) * 8u);
        __m256 o1_lo = _mm256_loadu_ps(o_t_lo + (d0 + 1u) * 8u);
        __m256 o1_hi = _mm256_loadu_ps(o_t_hi + (d0 + 1u) * 8u);
        __m256 o2_lo = _mm256_loadu_ps(o_t_lo + (d0 + 2u) * 8u);
        __m256 o2_hi = _mm256_loadu_ps(o_t_hi + (d0 + 2u) * 8u);
        __m256 o3_lo = _mm256_loadu_ps(o_t_lo + (d0 + 3u) * 8u);
        __m256 o3_hi = _mm256_loadu_ps(o_t_hi + (d0 + 3u) * 8u);

        for (std::size_t ti = 0; ti < tlen; ++ti) {
            const float* sw = scratch_sc_w16 + ti * 16u;
            const __m256 vw_lo = _mm256_loadu_ps(sw + 0u);
            const __m256 vw_hi = _mm256_loadu_ps(sw + 8u);
            const float* vt = v_tile_fp32 + ti * dim + d0;

            const __m256 vv0 = _mm256_broadcast_ss(vt + 0u);
            o0_lo = _mm256_fmadd_ps(vw_lo, vv0, o0_lo);
            o0_hi = _mm256_fmadd_ps(vw_hi, vv0, o0_hi);

            const __m256 vv1 = _mm256_broadcast_ss(vt + 1u);
            o1_lo = _mm256_fmadd_ps(vw_lo, vv1, o1_lo);
            o1_hi = _mm256_fmadd_ps(vw_hi, vv1, o1_hi);

            const __m256 vv2 = _mm256_broadcast_ss(vt + 2u);
            o2_lo = _mm256_fmadd_ps(vw_lo, vv2, o2_lo);
            o2_hi = _mm256_fmadd_ps(vw_hi, vv2, o2_hi);

            const __m256 vv3 = _mm256_broadcast_ss(vt + 3u);
            o3_lo = _mm256_fmadd_ps(vw_lo, vv3, o3_lo);
            o3_hi = _mm256_fmadd_ps(vw_hi, vv3, o3_hi);
        }

        _mm256_storeu_ps(o_t_lo + (d0 + 0u) * 8u, o0_lo);
        _mm256_storeu_ps(o_t_hi + (d0 + 0u) * 8u, o0_hi);
        _mm256_storeu_ps(o_t_lo + (d0 + 1u) * 8u, o1_lo);
        _mm256_storeu_ps(o_t_hi + (d0 + 1u) * 8u, o1_hi);
        _mm256_storeu_ps(o_t_lo + (d0 + 2u) * 8u, o2_lo);
        _mm256_storeu_ps(o_t_hi + (d0 + 2u) * 8u, o2_hi);
        _mm256_storeu_ps(o_t_lo + (d0 + 3u) * 8u, o3_lo);
        _mm256_storeu_ps(o_t_hi + (d0 + 3u) * 8u, o3_hi);
    }
    for (; d0 < dim; ++d0) {
        __m256 o_lo = _mm256_loadu_ps(o_t_lo + d0 * 8u);
        __m256 o_hi = _mm256_loadu_ps(o_t_hi + d0 * 8u);
        for (std::size_t ti = 0; ti < tlen; ++ti) {
            const float* sw = scratch_sc_w16 + ti * 16u;
            const __m256 vv = _mm256_broadcast_ss(v_tile_fp32 + ti * dim + d0);
            o_lo = _mm256_fmadd_ps(_mm256_loadu_ps(sw + 0u), vv, o_lo);
            o_hi = _mm256_fmadd_ps(_mm256_loadu_ps(sw + 8u), vv, o_hi);
        }
        _mm256_storeu_ps(o_t_lo + d0 * 8u, o_lo);
        _mm256_storeu_ps(o_t_hi + d0 * 8u, o_hi);
    }
}

SONDER_AVX2_TARGET void Avx2SweepFp32TileQuery8Prepacked(const float* q_t, const float* k_tile_fp32,
                                                         const float* v_tile_fp32, std::size_t tlen, std::size_t dim,
                                                         float scale, float* m_acc8, float* l_acc8, float* o_t,
                                                         float* scratch_sc_w8) noexcept {
    // 1. 8-Query x 8-Token (2-way unrolled = `8` YMM accumulators) AVX2 FMA Score GEMM.
    const __m256 vscale = _mm256_set1_ps(scale);
    __m256 vmax = _mm256_castsi256_ps(_mm256_set1_epi32(g_shared_prefix_avx2_constants.i32[6]));
    __m256 vnan = _mm256_setzero_ps();

    std::size_t t = 0;
    for (; t + 8u <= tlen; t += 8u) {
        const float* k0 = k_tile_fp32 + (t + 0u) * dim;
        const float* k1 = k_tile_fp32 + (t + 1u) * dim;
        const float* k2 = k_tile_fp32 + (t + 2u) * dim;
        const float* k3 = k_tile_fp32 + (t + 3u) * dim;
        const float* k4 = k_tile_fp32 + (t + 4u) * dim;
        const float* k5 = k_tile_fp32 + (t + 5u) * dim;
        const float* k6 = k_tile_fp32 + (t + 6u) * dim;
        const float* k7 = k_tile_fp32 + (t + 7u) * dim;

        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps();
        __m256 a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();

        for (std::size_t d = 0; d < dim; ++d) {
            const __m256 vq = _mm256_loadu_ps(q_t + d * 8u);
            a0 = _mm256_fmadd_ps(vq, _mm256_broadcast_ss(k0 + d), a0);
            a1 = _mm256_fmadd_ps(vq, _mm256_broadcast_ss(k1 + d), a1);
            a2 = _mm256_fmadd_ps(vq, _mm256_broadcast_ss(k2 + d), a2);
            a3 = _mm256_fmadd_ps(vq, _mm256_broadcast_ss(k3 + d), a3);
            a4 = _mm256_fmadd_ps(vq, _mm256_broadcast_ss(k4 + d), a4);
            a5 = _mm256_fmadd_ps(vq, _mm256_broadcast_ss(k5 + d), a5);
            a6 = _mm256_fmadd_ps(vq, _mm256_broadcast_ss(k6 + d), a6);
            a7 = _mm256_fmadd_ps(vq, _mm256_broadcast_ss(k7 + d), a7);
        }

        a0 = _mm256_mul_ps(a0, vscale);
        a1 = _mm256_mul_ps(a1, vscale);
        a2 = _mm256_mul_ps(a2, vscale);
        a3 = _mm256_mul_ps(a3, vscale);
        a4 = _mm256_mul_ps(a4, vscale);
        a5 = _mm256_mul_ps(a5, vscale);
        a6 = _mm256_mul_ps(a6, vscale);
        a7 = _mm256_mul_ps(a7, vscale);

        const __m256 nan03 = _mm256_or_ps(_mm256_cmp_ps(a0, a1, _CMP_UNORD_Q), _mm256_cmp_ps(a2, a3, _CMP_UNORD_Q));
        const __m256 nan47 = _mm256_or_ps(_mm256_cmp_ps(a4, a5, _CMP_UNORD_Q), _mm256_cmp_ps(a6, a7, _CMP_UNORD_Q));
        vnan = _mm256_or_ps(vnan, _mm256_or_ps(nan03, nan47));

        const __m256 m03 = _mm256_max_ps(_mm256_max_ps(a0, a1), _mm256_max_ps(a2, a3));
        const __m256 m47 = _mm256_max_ps(_mm256_max_ps(a4, a5), _mm256_max_ps(a6, a7));
        vmax = _mm256_max_ps(vmax, _mm256_max_ps(m03, m47));

        _mm256_storeu_ps(scratch_sc_w8 + (t + 0u) * 8u, a0);
        _mm256_storeu_ps(scratch_sc_w8 + (t + 1u) * 8u, a1);
        _mm256_storeu_ps(scratch_sc_w8 + (t + 2u) * 8u, a2);
        _mm256_storeu_ps(scratch_sc_w8 + (t + 3u) * 8u, a3);
        _mm256_storeu_ps(scratch_sc_w8 + (t + 4u) * 8u, a4);
        _mm256_storeu_ps(scratch_sc_w8 + (t + 5u) * 8u, a5);
        _mm256_storeu_ps(scratch_sc_w8 + (t + 6u) * 8u, a6);
        _mm256_storeu_ps(scratch_sc_w8 + (t + 7u) * 8u, a7);
    }
    for (; t + 4u <= tlen; t += 4u) {
        const float* k0 = k_tile_fp32 + (t + 0u) * dim;
        const float* k1 = k_tile_fp32 + (t + 1u) * dim;
        const float* k2 = k_tile_fp32 + (t + 2u) * dim;
        const float* k3 = k_tile_fp32 + (t + 3u) * dim;

        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        for (std::size_t d = 0; d < dim; ++d) {
            const __m256 vq = _mm256_loadu_ps(q_t + d * 8u);
            a0 = _mm256_fmadd_ps(vq, _mm256_broadcast_ss(k0 + d), a0);
            a1 = _mm256_fmadd_ps(vq, _mm256_broadcast_ss(k1 + d), a1);
            a2 = _mm256_fmadd_ps(vq, _mm256_broadcast_ss(k2 + d), a2);
            a3 = _mm256_fmadd_ps(vq, _mm256_broadcast_ss(k3 + d), a3);
        }
        a0 = _mm256_mul_ps(a0, vscale);
        a1 = _mm256_mul_ps(a1, vscale);
        a2 = _mm256_mul_ps(a2, vscale);
        a3 = _mm256_mul_ps(a3, vscale);

        const __m256 nan03 = _mm256_or_ps(_mm256_cmp_ps(a0, a1, _CMP_UNORD_Q), _mm256_cmp_ps(a2, a3, _CMP_UNORD_Q));
        vnan = _mm256_or_ps(vnan, nan03);
        vmax = _mm256_max_ps(vmax, _mm256_max_ps(_mm256_max_ps(a0, a1), _mm256_max_ps(a2, a3)));

        _mm256_storeu_ps(scratch_sc_w8 + (t + 0u) * 8u, a0);
        _mm256_storeu_ps(scratch_sc_w8 + (t + 1u) * 8u, a1);
        _mm256_storeu_ps(scratch_sc_w8 + (t + 2u) * 8u, a2);
        _mm256_storeu_ps(scratch_sc_w8 + (t + 3u) * 8u, a3);
    }
    for (; t < tlen; ++t) {
        const float* kt = k_tile_fp32 + t * dim;
        __m256 a0 = _mm256_setzero_ps();
        for (std::size_t d = 0; d < dim; ++d) {
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q_t + d * 8u), _mm256_broadcast_ss(kt + d), a0);
        }
        a0 = _mm256_mul_ps(a0, vscale);
        vnan = _mm256_or_ps(vnan, _mm256_cmp_ps(a0, a0, _CMP_UNORD_Q));
        vmax = _mm256_max_ps(vmax, a0);
        _mm256_storeu_ps(scratch_sc_w8 + t * 8u, a0);
    }
    vmax = _mm256_or_ps(vmax, vnan);

    // 2. Vectorized 8-Query Online-Softmax Rescale directly on `[dim, 8]` `o_t`.
    alignas(32) float tile_max[8];
    alignas(32) float m_new[8];
    alignas(32) float a_old[8];
    _mm256_store_ps(tile_max, vmax);
    RescaleTransposedOutput8(m_acc8, tile_max, m_new, a_old, o_t, dim);

    const __m256 vm_new = _mm256_load_ps(m_new);
    __m256 vlsum = _mm256_setzero_ps();
    for (std::size_t ti = 0; ti < tlen; ++ti) {
        const __m256 w = Avx2ExpPs(_mm256_sub_ps(_mm256_loadu_ps(scratch_sc_w8 + ti * 8u), vm_new));
        _mm256_storeu_ps(scratch_sc_w8 + ti * 8u, w);
        vlsum = _mm256_add_ps(vlsum, w);
    }
    alignas(32) float lsum[8];
    _mm256_store_ps(lsum, vlsum);
    for (std::size_t r = 0; r < 8u; ++r) {
        l_acc8[r] = a_old[r] * l_acc8[r] + lsum[r];
        m_acc8[r] = m_new[r];
    }

    // 3. Register-Resident 8-Dim x 8-Query (`8` YMM accumulators, ZERO 8x8 transposes!) Weighted V GEMM.
    std::size_t d0 = 0;
    for (; d0 + 8u <= dim; d0 += 8u) {
        __m256 o0 = _mm256_loadu_ps(o_t + (d0 + 0u) * 8u);
        __m256 o1 = _mm256_loadu_ps(o_t + (d0 + 1u) * 8u);
        __m256 o2 = _mm256_loadu_ps(o_t + (d0 + 2u) * 8u);
        __m256 o3 = _mm256_loadu_ps(o_t + (d0 + 3u) * 8u);
        __m256 o4 = _mm256_loadu_ps(o_t + (d0 + 4u) * 8u);
        __m256 o5 = _mm256_loadu_ps(o_t + (d0 + 5u) * 8u);
        __m256 o6 = _mm256_loadu_ps(o_t + (d0 + 6u) * 8u);
        __m256 o7 = _mm256_loadu_ps(o_t + (d0 + 7u) * 8u);

        for (std::size_t ti = 0; ti < tlen; ++ti) {
            const __m256 vw = _mm256_loadu_ps(scratch_sc_w8 + ti * 8u);
            const float* vt = v_tile_fp32 + ti * dim + d0;
            o0 = _mm256_fmadd_ps(vw, _mm256_broadcast_ss(vt + 0u), o0);
            o1 = _mm256_fmadd_ps(vw, _mm256_broadcast_ss(vt + 1u), o1);
            o2 = _mm256_fmadd_ps(vw, _mm256_broadcast_ss(vt + 2u), o2);
            o3 = _mm256_fmadd_ps(vw, _mm256_broadcast_ss(vt + 3u), o3);
            o4 = _mm256_fmadd_ps(vw, _mm256_broadcast_ss(vt + 4u), o4);
            o5 = _mm256_fmadd_ps(vw, _mm256_broadcast_ss(vt + 5u), o5);
            o6 = _mm256_fmadd_ps(vw, _mm256_broadcast_ss(vt + 6u), o6);
            o7 = _mm256_fmadd_ps(vw, _mm256_broadcast_ss(vt + 7u), o7);
        }

        _mm256_storeu_ps(o_t + (d0 + 0u) * 8u, o0);
        _mm256_storeu_ps(o_t + (d0 + 1u) * 8u, o1);
        _mm256_storeu_ps(o_t + (d0 + 2u) * 8u, o2);
        _mm256_storeu_ps(o_t + (d0 + 3u) * 8u, o3);
        _mm256_storeu_ps(o_t + (d0 + 4u) * 8u, o4);
        _mm256_storeu_ps(o_t + (d0 + 5u) * 8u, o5);
        _mm256_storeu_ps(o_t + (d0 + 6u) * 8u, o6);
        _mm256_storeu_ps(o_t + (d0 + 7u) * 8u, o7);
    }
    for (; d0 < dim; ++d0) {
        __m256 od = _mm256_loadu_ps(o_t + d0 * 8u);
        for (std::size_t ti = 0; ti < tlen; ++ti) {
            od = _mm256_fmadd_ps(_mm256_loadu_ps(scratch_sc_w8 + ti * 8u),
                                 _mm256_broadcast_ss(v_tile_fp32 + ti * dim + d0), od);
        }
        _mm256_storeu_ps(o_t + d0 * 8u, od);
    }
}

SONDER_AVX2_TARGET void Avx2SweepFp32TileQuery8(const float* q_base8, const float* k_tile_fp32,
                                                const float* v_tile_fp32, std::size_t tlen, std::size_t dim,
                                                float scale, float* m_acc8, float* l_acc8, float* o_base8,
                                                float* scratch_q_t, float* scratch_sc_w) noexcept {
    Avx2PackQueries8(q_base8, dim, scratch_q_t);
    // Use `scratch_q_t` for `q_t`; pack `o_base8` in-place via `o_t` at `scratch_q_t`? No: `scratch_q_t` only had `8*dim`,
    // so keep row-major `o_base8` wrapper via stack/L1 buffer when `dim <= 256` or pack/unpack cleanly.
    alignas(32) float stack_o_t[8u * 256u];
    if (dim <= 256u) {
        bool all_neginf = true;
        for (std::size_t r = 0; r < 8u; ++r) {
            if (!IsNegInfBits(FloatToBitsLocal(m_acc8[r]))) {
                all_neginf = false;
                break;
            }
        }
        if (all_neginf) {
            std::memset(stack_o_t, 0, dim * 8u * sizeof(float));
        } else {
            Avx2PackQueries8(o_base8, dim, stack_o_t);
        }
        Avx2SweepFp32TileQuery8Prepacked(scratch_q_t, k_tile_fp32, v_tile_fp32, tlen, dim, scale, m_acc8, l_acc8,
                                         stack_o_t, scratch_sc_w);
        Avx2UnpackOutputs8(stack_o_t, dim, o_base8);
        return;
    }

    // Fallback for unusually wide `dim > 256`
    const __m256 vscale = _mm256_set1_ps(scale);
    __m256 vmax = _mm256_castsi256_ps(_mm256_set1_epi32(g_shared_prefix_avx2_constants.i32[6]));
    __m256 vnan = _mm256_setzero_ps();
    for (std::size_t t = 0; t < tlen; ++t) {
        const float* kt = k_tile_fp32 + t * dim;
        __m256 a0 = _mm256_setzero_ps();
        for (std::size_t d = 0; d < dim; ++d) {
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(scratch_q_t + d * 8u), _mm256_broadcast_ss(kt + d), a0);
        }
        a0 = _mm256_mul_ps(a0, vscale);
        vnan = _mm256_or_ps(vnan, _mm256_cmp_ps(a0, a0, _CMP_UNORD_Q));
        vmax = _mm256_max_ps(vmax, a0);
        _mm256_storeu_ps(scratch_sc_w + t * 8u, a0);
    }
    vmax = _mm256_or_ps(vmax, vnan);

    alignas(32) float tile_max[8];
    _mm256_storeu_ps(tile_max, vmax);
    alignas(32) float m_new[8];
    alignas(32) float a_old[8];
    for (std::size_t r = 0; r < 8u; ++r) {
        const float m_prev = m_acc8[r];
        const std::uint32_t u_prev = FloatToBitsLocal(m_prev);
        const bool had_prior = !IsNegInfBits(u_prev);
        const float mn = MaxPreservingNanLocal(m_prev, tile_max[r]);
        m_new[r] = mn;
        const std::uint32_t u_mn = FloatToBitsLocal(mn);
        float* out_r = o_base8 + r * dim;
        if (!had_prior) {
            a_old[r] = 0.0F;
        } else if (IsNanBits(u_prev) || IsNanBits(u_mn)) {
            const float qnan = QuietNanLocal();
            a_old[r] = qnan;
            for (std::size_t d = 0; d < dim; ++d) out_r[d] = qnan;
        } else if (!IsFiniteBits(u_prev)) {
            const float diff = m_prev - mn;
            a_old[r] = IsNanBits(FloatToBitsLocal(diff)) ? QuietNanLocal() : g_shared_prefix_avx2_constants.fp32[11];
            if (IsNanBits(FloatToBitsLocal(a_old[r]))) {
                for (std::size_t d = 0; d < dim; ++d) out_r[d] = a_old[r];
            }
        } else {
            const float a = ExpScalarLocal(m_prev - mn);
            a_old[r] = a;
            if (a == 0.0F) {
                std::memset(out_r, 0, dim * sizeof(float));
            } else if (a != g_shared_prefix_avx2_constants.fp32[11]) {
                for (std::size_t d = 0; d < dim; ++d) out_r[d] *= a;
            }
        }
    }
    const __m256 vm_new = _mm256_loadu_ps(m_new);
    __m256 vlsum = _mm256_setzero_ps();
    for (std::size_t ti = 0; ti < tlen; ++ti) {
        const __m256 w = Avx2ExpPs(_mm256_sub_ps(_mm256_loadu_ps(scratch_sc_w + ti * 8u), vm_new));
        _mm256_storeu_ps(scratch_sc_w + ti * 8u, w);
        vlsum = _mm256_add_ps(vlsum, w);
    }
    alignas(32) float lsum[8];
    _mm256_storeu_ps(lsum, vlsum);
    for (std::size_t r = 0; r < 8u; ++r) {
        l_acc8[r] = a_old[r] * l_acc8[r] + lsum[r];
        m_acc8[r] = m_new[r];
    }
    for (std::size_t d0 = 0; d0 < dim; ++d0) {
        for (std::size_t ti = 0; ti < tlen; ++ti) {
            const float vv = v_tile_fp32[ti * dim + d0];
            const float* wr = scratch_sc_w + ti * 8u;
            for (std::size_t r = 0; r < 8u; ++r) {
                o_base8[r * dim + d0] += wr[r] * vv;
            }
        }
    }
}

SONDER_AVX2_TARGET void Avx2UnpackBf16ToFp32(const std::uint16_t* src_bf16, float* dst_fp32,
                                             std::size_t count) noexcept {
    std::size_t i = 0;
    for (; i + 32u <= count; i += 32u) {
        _mm256_storeu_ps(dst_fp32 + i + 0u, LoadBf16x8AsFp32(src_bf16 + i + 0u));
        _mm256_storeu_ps(dst_fp32 + i + 8u, LoadBf16x8AsFp32(src_bf16 + i + 8u));
        _mm256_storeu_ps(dst_fp32 + i + 16u, LoadBf16x8AsFp32(src_bf16 + i + 16u));
        _mm256_storeu_ps(dst_fp32 + i + 24u, LoadBf16x8AsFp32(src_bf16 + i + 24u));
    }
    for (; i + 8u <= count; i += 8u) {
        _mm256_storeu_ps(dst_fp32 + i, LoadBf16x8AsFp32(src_bf16 + i));
    }
    for (; i < count; ++i) {
        dst_fp32[i] = Bf16ToFp32Local(src_bf16[i]);
    }
}

SONDER_AVX2_TARGET void Avx2UnpackQ8_0ToFp32(const SharedKvBlockQ8_0* src_blocks, float* dst_fp32,
                                             std::size_t num_blocks) noexcept {
    std::size_t b = 0;
    for (; b + 2u <= num_blocks; b += 2u) {
        const __m256 vd0 = _mm256_set1_ps(Bf16ToFp32Local(src_blocks[b + 0u].d_bf16));
        const __m256 vd1 = _mm256_set1_ps(Bf16ToFp32Local(src_blocks[b + 1u].d_bf16));
        const std::int8_t* qs0 = src_blocks[b + 0u].qs;
        const std::int8_t* qs1 = src_blocks[b + 1u].qs;
        float* out0 = dst_fp32 + (b + 0u) * 32u;
        float* out1 = dst_fp32 + (b + 1u) * 32u;

        const __m128i q0_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs0 + 0u));
        const __m128i q0_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs0 + 16u));
        const __m128i q1_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs1 + 0u));
        const __m128i q1_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs1 + 16u));

        _mm256_storeu_ps(out0 + 0u, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0_lo)), vd0));
        _mm256_storeu_ps(out0 + 8u,
                         _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128(q0_lo, 8))), vd0));
        _mm256_storeu_ps(out0 + 16u, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0_hi)), vd0));
        _mm256_storeu_ps(out0 + 24u,
                         _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128(q0_hi, 8))), vd0));

        _mm256_storeu_ps(out1 + 0u, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1_lo)), vd1));
        _mm256_storeu_ps(out1 + 8u,
                         _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128(q1_lo, 8))), vd1));
        _mm256_storeu_ps(out1 + 16u, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1_hi)), vd1));
        _mm256_storeu_ps(out1 + 24u,
                         _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128(q1_hi, 8))), vd1));
    }
    for (; b < num_blocks; ++b) {
        const __m256 vd = _mm256_set1_ps(Bf16ToFp32Local(src_blocks[b].d_bf16));
        const std::int8_t* qs = src_blocks[b].qs;
        float* out = dst_fp32 + b * 32u;
        const __m128i q_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + 0u));
        const __m128i q_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + 16u));
        _mm256_storeu_ps(out + 0u, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_lo)), vd));
        _mm256_storeu_ps(out + 8u,
                         _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128(q_lo, 8))), vd));
        _mm256_storeu_ps(out + 16u, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_hi)), vd));
        _mm256_storeu_ps(out + 24u,
                         _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128(q_hi, 8))), vd));
    }
}

SONDER_AVX2_TARGET void Avx2ExpSubMaxAndSum(const float* scores, float max_val, std::size_t len, float* weights_out,
                                            float* sum_out) noexcept {
    const __m256 vmax = _mm256_set1_ps(max_val);
    __m256 vsum = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 8u <= len; i += 8u) {
        const __m256 w = Avx2ExpPs(_mm256_sub_ps(_mm256_loadu_ps(scores + i), vmax));
        _mm256_storeu_ps(weights_out + i, w);
        vsum = _mm256_add_ps(vsum, w);
    }
    float s = HorizontalSum256(vsum);
    for (; i < len; ++i) {
        const float w = ExpScalarLocal(scores[i] - max_val);
        weights_out[i] = w;
        s += w;
    }
    *sum_out = s;
}

SONDER_AVX2_TARGET void Avx2DotFp32Batch4x2(const float* q0, const float* q1, const float* q2, const float* q3,
                                            const float* k0_fp32, const float* k1_fp32, std::size_t dim, float scale,
                                            float* out_t0_4, float* out_t1_4) noexcept {
    __m256 a00 = _mm256_setzero_ps();
    __m256 a10 = _mm256_setzero_ps();
    __m256 a20 = _mm256_setzero_ps();
    __m256 a30 = _mm256_setzero_ps();
    __m256 a01 = _mm256_setzero_ps();
    __m256 a11 = _mm256_setzero_ps();
    __m256 a21 = _mm256_setzero_ps();
    __m256 a31 = _mm256_setzero_ps();

    std::size_t d = 0;
    for (; d + 8u <= dim; d += 8u) {
        const __m256 k0 = _mm256_loadu_ps(k0_fp32 + d);
        const __m256 k1 = _mm256_loadu_ps(k1_fp32 + d);

        const __m256 vq0 = _mm256_loadu_ps(q0 + d);
        a00 = _mm256_fmadd_ps(vq0, k0, a00);
        a01 = _mm256_fmadd_ps(vq0, k1, a01);

        const __m256 vq1 = _mm256_loadu_ps(q1 + d);
        a10 = _mm256_fmadd_ps(vq1, k0, a10);
        a11 = _mm256_fmadd_ps(vq1, k1, a11);

        const __m256 vq2 = _mm256_loadu_ps(q2 + d);
        a20 = _mm256_fmadd_ps(vq2, k0, a20);
        a21 = _mm256_fmadd_ps(vq2, k1, a21);

        const __m256 vq3 = _mm256_loadu_ps(q3 + d);
        a30 = _mm256_fmadd_ps(vq3, k0, a30);
        a31 = _mm256_fmadd_ps(vq3, k1, a31);
    }

    float s00 = HorizontalSum256(a00), s10 = HorizontalSum256(a10), s20 = HorizontalSum256(a20), s30 = HorizontalSum256(a30);
    float s01 = HorizontalSum256(a01), s11 = HorizontalSum256(a11), s21 = HorizontalSum256(a21), s31 = HorizontalSum256(a31);
    for (; d < dim; ++d) {
        const float k0 = k0_fp32[d];
        const float k1 = k1_fp32[d];
        s00 += q0[d] * k0; s01 += q0[d] * k1;
        s10 += q1[d] * k0; s11 += q1[d] * k1;
        s20 += q2[d] * k0; s21 += q2[d] * k1;
        s30 += q3[d] * k0; s31 += q3[d] * k1;
    }
    out_t0_4[0] = s00 * scale; out_t0_4[1] = s10 * scale; out_t0_4[2] = s20 * scale; out_t0_4[3] = s30 * scale;
    out_t1_4[0] = s01 * scale; out_t1_4[1] = s11 * scale; out_t1_4[2] = s21 * scale; out_t1_4[3] = s31 * scale;
}

SONDER_AVX2_TARGET void Avx2DotFp32Batch4(const float* q0, const float* q1, const float* q2, const float* q3,
                                          const float* k_fp32, std::size_t dim, float scale, float* out4) noexcept {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    std::size_t d = 0;
    for (; d + 8u <= dim; d += 8u) {
        const __m256 kv = _mm256_loadu_ps(k_fp32 + d);
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d), kv, acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + d), kv, acc1);
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + d), kv, acc2);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + d), kv, acc3);
    }
    float s0 = HorizontalSum256(acc0), s1 = HorizontalSum256(acc1), s2 = HorizontalSum256(acc2), s3 = HorizontalSum256(acc3);
    for (; d < dim; ++d) {
        const float kv = k_fp32[d];
        s0 += q0[d] * kv; s1 += q1[d] * kv; s2 += q2[d] * kv; s3 += q3[d] * kv;
    }
    out4[0] = s0 * scale; out4[1] = s1 * scale; out4[2] = s2 * scale; out4[3] = s3 * scale;
}

SONDER_AVX2_TARGET void Avx2AxpyFp32Batch4x2(const float* w_t0_4, const float* w_t1_4, const float* v0_fp32,
                                             const float* v1_fp32, std::size_t dim, float* o0, float* o1, float* o2,
                                             float* o3) noexcept {
    const __m256 w00 = _mm256_set1_ps(w_t0_4[0]), w10 = _mm256_set1_ps(w_t0_4[1]);
    const __m256 w20 = _mm256_set1_ps(w_t0_4[2]), w30 = _mm256_set1_ps(w_t0_4[3]);
    const __m256 w01 = _mm256_set1_ps(w_t1_4[0]), w11 = _mm256_set1_ps(w_t1_4[1]);
    const __m256 w21 = _mm256_set1_ps(w_t1_4[2]), w31 = _mm256_set1_ps(w_t1_4[3]);

    std::size_t d = 0;
    for (; d + 8u <= dim; d += 8u) {
        const __m256 v0 = _mm256_loadu_ps(v0_fp32 + d);
        const __m256 v1 = _mm256_loadu_ps(v1_fp32 + d);

        _mm256_storeu_ps(o0 + d, _mm256_fmadd_ps(w01, v1, _mm256_fmadd_ps(w00, v0, _mm256_loadu_ps(o0 + d))));
        _mm256_storeu_ps(o1 + d, _mm256_fmadd_ps(w11, v1, _mm256_fmadd_ps(w10, v0, _mm256_loadu_ps(o1 + d))));
        _mm256_storeu_ps(o2 + d, _mm256_fmadd_ps(w21, v1, _mm256_fmadd_ps(w20, v0, _mm256_loadu_ps(o2 + d))));
        _mm256_storeu_ps(o3 + d, _mm256_fmadd_ps(w31, v1, _mm256_fmadd_ps(w30, v0, _mm256_loadu_ps(o3 + d))));
    }
    for (; d < dim; ++d) {
        const float v0 = v0_fp32[d], v1 = v1_fp32[d];
        o0[d] += w_t0_4[0] * v0 + w_t1_4[0] * v1;
        o1[d] += w_t0_4[1] * v0 + w_t1_4[1] * v1;
        o2[d] += w_t0_4[2] * v0 + w_t1_4[2] * v1;
        o3[d] += w_t0_4[3] * v0 + w_t1_4[3] * v1;
    }
}

SONDER_AVX2_TARGET void Avx2AxpyFp32Batch4(float w0, float w1, float w2, float w3, const float* v_fp32, std::size_t dim,
                                           float* o0, float* o1, float* o2, float* o3) noexcept {
    const __m256 vw0 = _mm256_set1_ps(w0), vw1 = _mm256_set1_ps(w1), vw2 = _mm256_set1_ps(w2), vw3 = _mm256_set1_ps(w3);
    std::size_t d = 0;
    for (; d + 8u <= dim; d += 8u) {
        const __m256 vv = _mm256_loadu_ps(v_fp32 + d);
        _mm256_storeu_ps(o0 + d, _mm256_fmadd_ps(vw0, vv, _mm256_loadu_ps(o0 + d)));
        _mm256_storeu_ps(o1 + d, _mm256_fmadd_ps(vw1, vv, _mm256_loadu_ps(o1 + d)));
        _mm256_storeu_ps(o2 + d, _mm256_fmadd_ps(vw2, vv, _mm256_loadu_ps(o2 + d)));
        _mm256_storeu_ps(o3 + d, _mm256_fmadd_ps(vw3, vv, _mm256_loadu_ps(o3 + d)));
    }
    for (; d < dim; ++d) {
        const float vv = v_fp32[d];
        o0[d] += w0 * vv; o1[d] += w1 * vv; o2[d] += w2 * vv; o3[d] += w3 * vv;
    }
}

SONDER_AVX2_TARGET void Avx2DotBf16Batch4(const float* q0, const float* q1, const float* q2, const float* q3,
                                          const std::uint16_t* k_bf16, std::size_t dim, float scale,
                                          float* out4) noexcept {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();

    std::size_t d = 0;
    for (; d + 8u <= dim; d += 8u) {
        const __m256 kv = LoadBf16x8AsFp32(k_bf16 + d);
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d), kv, acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + d), kv, acc1);
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + d), kv, acc2);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + d), kv, acc3);
    }

    float s0 = HorizontalSum256(acc0);
    float s1 = HorizontalSum256(acc1);
    float s2 = HorizontalSum256(acc2);
    float s3 = HorizontalSum256(acc3);
    for (; d < dim; ++d) {
        const float kv = Bf16ToFp32Local(k_bf16[d]);
        s0 += q0[d] * kv;
        s1 += q1[d] * kv;
        s2 += q2[d] * kv;
        s3 += q3[d] * kv;
    }
    out4[0] = s0 * scale;
    out4[1] = s1 * scale;
    out4[2] = s2 * scale;
    out4[3] = s3 * scale;
}

SONDER_AVX2_TARGET float Avx2DotBf16Single(const float* q, const std::uint16_t* k_bf16, std::size_t dim,
                                           float scale) noexcept {
    __m256 acc = _mm256_setzero_ps();
    std::size_t d = 0;
    for (; d + 8u <= dim; d += 8u) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(q + d), LoadBf16x8AsFp32(k_bf16 + d), acc);
    }
    float s = HorizontalSum256(acc);
    for (; d < dim; ++d) {
        s += q[d] * Bf16ToFp32Local(k_bf16[d]);
    }
    return s * scale;
}

SONDER_AVX2_TARGET void Avx2AxpyBf16Batch4(float w0, float w1, float w2, float w3, const std::uint16_t* v_bf16,
                                           std::size_t dim, float* o0, float* o1, float* o2, float* o3) noexcept {
    const __m256 vw0 = _mm256_set1_ps(w0);
    const __m256 vw1 = _mm256_set1_ps(w1);
    const __m256 vw2 = _mm256_set1_ps(w2);
    const __m256 vw3 = _mm256_set1_ps(w3);

    std::size_t d = 0;
    for (; d + 8u <= dim; d += 8u) {
        const __m256 vv = LoadBf16x8AsFp32(v_bf16 + d);
        _mm256_storeu_ps(o0 + d, _mm256_fmadd_ps(vw0, vv, _mm256_loadu_ps(o0 + d)));
        _mm256_storeu_ps(o1 + d, _mm256_fmadd_ps(vw1, vv, _mm256_loadu_ps(o1 + d)));
        _mm256_storeu_ps(o2 + d, _mm256_fmadd_ps(vw2, vv, _mm256_loadu_ps(o2 + d)));
        _mm256_storeu_ps(o3 + d, _mm256_fmadd_ps(vw3, vv, _mm256_loadu_ps(o3 + d)));
    }
    for (; d < dim; ++d) {
        const float vv = Bf16ToFp32Local(v_bf16[d]);
        o0[d] += w0 * vv;
        o1[d] += w1 * vv;
        o2[d] += w2 * vv;
        o3[d] += w3 * vv;
    }
}

SONDER_AVX2_TARGET void Avx2AxpyBf16Single(float w, const std::uint16_t* v_bf16, std::size_t dim, float* o) noexcept {
    const __m256 vw = _mm256_set1_ps(w);
    std::size_t d = 0;
    for (; d + 8u <= dim; d += 8u) {
        _mm256_storeu_ps(o + d, _mm256_fmadd_ps(vw, LoadBf16x8AsFp32(v_bf16 + d), _mm256_loadu_ps(o + d)));
    }
    for (; d < dim; ++d) {
        o[d] += w * Bf16ToFp32Local(v_bf16[d]);
    }
}

SONDER_AVX2_TARGET void Avx2DotQ8_0Batch4(const float* q0, const float* q1, const float* q2, const float* q3,
                                          const SharedKvBlockQ8_0* k_blocks, std::size_t num_blocks, float scale,
                                          float* out4) noexcept {
    __m256 tot0 = _mm256_setzero_ps();
    __m256 tot1 = _mm256_setzero_ps();
    __m256 tot2 = _mm256_setzero_ps();
    __m256 tot3 = _mm256_setzero_ps();

    for (std::size_t b = 0; b < num_blocks; ++b) {
        const __m256 vd = _mm256_set1_ps(Bf16ToFp32Local(k_blocks[b].d_bf16));
        const std::int8_t* qs = k_blocks[b].qs;
        const std::size_t base = b * 32u;

        __m256 b0 = _mm256_setzero_ps();
        __m256 b1 = _mm256_setzero_ps();
        __m256 b2 = _mm256_setzero_ps();
        __m256 b3 = _mm256_setzero_ps();

        for (std::size_t c = 0; c < 32u; c += 8u) {
            const __m256 kv = LoadInt8x8AsFp32(qs + c);
            b0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + base + c), kv, b0);
            b1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + base + c), kv, b1);
            b2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + base + c), kv, b2);
            b3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + base + c), kv, b3);
        }

        tot0 = _mm256_fmadd_ps(vd, b0, tot0);
        tot1 = _mm256_fmadd_ps(vd, b1, tot1);
        tot2 = _mm256_fmadd_ps(vd, b2, tot2);
        tot3 = _mm256_fmadd_ps(vd, b3, tot3);
    }

    out4[0] = HorizontalSum256(tot0) * scale;
    out4[1] = HorizontalSum256(tot1) * scale;
    out4[2] = HorizontalSum256(tot2) * scale;
    out4[3] = HorizontalSum256(tot3) * scale;
}

SONDER_AVX2_TARGET float Avx2DotQ8_0Single(const float* q, const SharedKvBlockQ8_0* k_blocks, std::size_t num_blocks,
                                           float scale) noexcept {
    __m256 tot = _mm256_setzero_ps();
    for (std::size_t b = 0; b < num_blocks; ++b) {
        const __m256 vd = _mm256_set1_ps(Bf16ToFp32Local(k_blocks[b].d_bf16));
        const std::int8_t* qs = k_blocks[b].qs;
        const std::size_t base = b * 32u;
        __m256 bsum = _mm256_setzero_ps();
        for (std::size_t c = 0; c < 32u; c += 8u) {
            bsum = _mm256_fmadd_ps(_mm256_loadu_ps(q + base + c), LoadInt8x8AsFp32(qs + c), bsum);
        }
        tot = _mm256_fmadd_ps(vd, bsum, tot);
    }
    return HorizontalSum256(tot) * scale;
}

SONDER_AVX2_TARGET void Avx2AxpyQ8_0Batch4(float w0, float w1, float w2, float w3,
                                           const SharedKvBlockQ8_0* v_blocks, std::size_t num_blocks,
                                           float* o0, float* o1, float* o2, float* o3) noexcept {
    for (std::size_t b = 0; b < num_blocks; ++b) {
        const float d = Bf16ToFp32Local(v_blocks[b].d_bf16);
        const __m256 vwd0 = _mm256_set1_ps(w0 * d);
        const __m256 vwd1 = _mm256_set1_ps(w1 * d);
        const __m256 vwd2 = _mm256_set1_ps(w2 * d);
        const __m256 vwd3 = _mm256_set1_ps(w3 * d);
        const std::int8_t* qs = v_blocks[b].qs;
        const std::size_t base = b * 32u;

        for (std::size_t c = 0; c < 32u; c += 8u) {
            const __m256 vv = LoadInt8x8AsFp32(qs + c);
            _mm256_storeu_ps(o0 + base + c, _mm256_fmadd_ps(vwd0, vv, _mm256_loadu_ps(o0 + base + c)));
            _mm256_storeu_ps(o1 + base + c, _mm256_fmadd_ps(vwd1, vv, _mm256_loadu_ps(o1 + base + c)));
            _mm256_storeu_ps(o2 + base + c, _mm256_fmadd_ps(vwd2, vv, _mm256_loadu_ps(o2 + base + c)));
            _mm256_storeu_ps(o3 + base + c, _mm256_fmadd_ps(vwd3, vv, _mm256_loadu_ps(o3 + base + c)));
        }
    }
}

SONDER_AVX2_TARGET void Avx2AxpyQ8_0Single(float w, const SharedKvBlockQ8_0* v_blocks, std::size_t num_blocks,
                                           float* o) noexcept {
    for (std::size_t b = 0; b < num_blocks; ++b) {
        const __m256 vwd = _mm256_set1_ps(w * Bf16ToFp32Local(v_blocks[b].d_bf16));
        const std::int8_t* qs = v_blocks[b].qs;
        const std::size_t base = b * 32u;
        for (std::size_t c = 0; c < 32u; c += 8u) {
            _mm256_storeu_ps(o + base + c, _mm256_fmadd_ps(vwd, LoadInt8x8AsFp32(qs + c), _mm256_loadu_ps(o + base + c)));
        }
    }
}

namespace {

SONDER_AVX2_TARGET inline __m256 FirFlipSigns(__m256 v, std::uint32_t bits) noexcept {
    const __m256i shift = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(g_shared_prefix_avx2_constants.lanes[0]));
    const __m256i mask = _mm256_sllv_epi32(_mm256_set1_epi32(static_cast<int>(bits)), shift);
    return _mm256_xor_ps(v, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_srli_epi32(mask, 31), 31)));
}

SONDER_AVX2_TARGET inline void FirPanel8x4(const float* x, float* y, bool inverse) noexcept {
    if (!inverse) {
        const __m256 a = _mm256_loadu_ps(x + 0);
        const __m256 b = _mm256_loadu_ps(x + 8);
        const __m256 c = _mm256_loadu_ps(x + 16);
        const __m256 d = _mm256_loadu_ps(x + 24);
        const __m256 u = _mm256_unpacklo_ps(a, b);
        const __m256 v = _mm256_unpackhi_ps(a, b);
        const __m256 w = _mm256_unpacklo_ps(c, d);
        const __m256 z = _mm256_unpackhi_ps(c, d);
        const __m256i order = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(g_shared_prefix_avx2_constants.lanes[1]));
        _mm256_storeu_ps(y + 0, _mm256_permutevar8x32_ps(_mm256_shuffle_ps(u, w, 0x44), order));
        _mm256_storeu_ps(y + 32, _mm256_permutevar8x32_ps(_mm256_shuffle_ps(u, w, 0xEE), order));
        _mm256_storeu_ps(y + 64, _mm256_permutevar8x32_ps(_mm256_shuffle_ps(v, z, 0x44), order));
        _mm256_storeu_ps(y + 96, _mm256_permutevar8x32_ps(_mm256_shuffle_ps(v, z, 0xEE), order));
    } else {
        const __m256 a = _mm256_loadu_ps(x + 0);
        const __m256 b = _mm256_loadu_ps(x + 32);
        const __m256 c = _mm256_loadu_ps(x + 64);
        const __m256 d = _mm256_loadu_ps(x + 96);
        const __m256 u = _mm256_unpacklo_ps(a, b);
        const __m256 v = _mm256_unpackhi_ps(a, b);
        const __m256 w = _mm256_unpacklo_ps(c, d);
        const __m256 z = _mm256_unpackhi_ps(c, d);
        const __m256 h0 = _mm256_shuffle_ps(u, w, 0x44);
        const __m256 h1 = _mm256_shuffle_ps(u, w, 0xEE);
        const __m256 h2 = _mm256_shuffle_ps(v, z, 0x44);
        const __m256 h3 = _mm256_shuffle_ps(v, z, 0xEE);
        _mm256_storeu_ps(y + 0, _mm256_permute2f128_ps(h0, h1, 0x20));
        _mm256_storeu_ps(y + 8, _mm256_permute2f128_ps(h2, h3, 0x20));
        _mm256_storeu_ps(y + 16, _mm256_permute2f128_ps(h0, h1, 0x31));
        _mm256_storeu_ps(y + 24, _mm256_permute2f128_ps(h2, h3, 0x31));
    }
}

SONDER_AVX2_F16C_TARGET inline std::uint16_t Fp32ToFp16RneAvx(float x) noexcept {
    return static_cast<std::uint16_t>(_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(x), _MM_FROUND_TO_NEAREST_INT)));
}

SONDER_AVX2_F16C_TARGET inline float Fp16ToFp32Avx(std::uint16_t h) noexcept {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h)));
}

SONDER_AVX2_TARGET inline __m128i NarrowQ4Nibbles(__m256i a, __m256i b, __m256i c, __m256i d) noexcept {
    const __m256i ab = _mm256_packs_epi32(a, b);
    const __m256i cd = _mm256_packs_epi32(c, d);
    const __m256i order = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(g_shared_prefix_avx2_constants.lanes[1]));
    const __m256i bytes = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(ab, cd), order);
    return _mm_or_si128(_mm256_castsi256_si128(bytes),
                        _mm_slli_epi16(_mm256_extracti128_si256(bytes, 1), 4));
}

SONDER_AVX2_TARGET inline __m256 SafeReciprocalQ4(float d) noexcept {
    const __m256 scale = _mm256_set1_ps(d);
    const __m256 abs_scale = _mm256_andnot_ps(_mm256_set1_ps(g_shared_prefix_avx2_constants.fp32[14]), scale);
    const __m256 zero = _mm256_cmp_ps(abs_scale, _mm256_set1_ps(g_shared_prefix_avx2_constants.fp32[15]), _CMP_LT_OQ);
    return _mm256_andnot_ps(zero, _mm256_div_ps(_mm256_set1_ps(g_shared_prefix_avx2_constants.fp32[11]),
                                                _mm256_blendv_ps(scale, _mm256_set1_ps(g_shared_prefix_avx2_constants.fp32[11]), zero)));
}

SONDER_AVX2_TARGET inline __m256i CodeQ4(__m256 x, __m256 inv) noexcept {
    const __m256 u = _mm256_add_ps(_mm256_mul_ps(x, inv), _mm256_set1_ps(g_shared_prefix_avx2_constants.fp32[16]));
    return _mm256_cvttps_epi32(_mm256_max_ps(_mm256_set1_ps(g_shared_prefix_avx2_constants.fp32[17]), _mm256_min_ps(_mm256_set1_ps(g_shared_prefix_avx2_constants.fp32[18]), u)));
}

SONDER_AVX2_TARGET inline __m256 ResidualQ4(__m256 x, __m256i u, __m256 d) noexcept {
    return _mm256_fmsub_ps(_mm256_sub_ps(_mm256_cvtepi32_ps(u), _mm256_set1_ps(g_shared_prefix_avx2_constants.fp32[19])), d, x);
}

struct Q4Trial {
    __m128i bytes;
    std::uint16_t d;
    float sse;
};

SONDER_AVX2_TARGET inline Q4Trial ChooseQ4Trial(Q4Trial a, Q4Trial b) noexcept {
    // Reject non-finite a.sse whenever b.sse is finite; preserve a on ties.
    const bool a_fin = IsFiniteBits(FloatToBitsLocal(a.sse));
    const bool b_fin = IsFiniteBits(FloatToBitsLocal(b.sse));
    if (!a_fin && b_fin) {
        return b;
    }
    if (a_fin && !b_fin) {
        return a;
    }
    const __m128 sel = _mm_cmplt_ps(_mm_set1_ps(b.sse), _mm_set1_ps(a.sse));
    const __m128i m = _mm_castps_si128(sel);
    const __m128i code = _mm_blendv_epi8(a.bytes, b.bytes, m);
    const __m128i sc = _mm_blendv_epi8(_mm_cvtsi32_si128(a.d), _mm_cvtsi32_si128(b.d), m);
    return {code, static_cast<std::uint16_t>(_mm_cvtsi128_si32(sc)),
            _mm_cvtss_f32(_mm_blendv_ps(_mm_set_ss(a.sse), _mm_set_ss(b.sse), sel))};
}

SONDER_AVX2_F16C_TARGET inline Q4Trial EvalQ4Trial(__m256 a, __m256 b, __m256 c, __m256 e, float scale) noexcept {
    std::uint16_t h = Fp32ToFp16RneAvx(scale);
    const bool overflowed = ((h & 0x7C00u) == 0x7C00u);
    if (overflowed) {
        // Clamp non-finite FP16 scale to signed max finite binary16 (+/-65504.0F) so
        // 0 * Inf = NaN can never poison trial selection or unpacked outputs.
        h = static_cast<std::uint16_t>((h & 0x8000u) | 0x7BFFu);
        scale = Fp16ToFp32Avx(h);
    }
    const __m256 inv = SafeReciprocalQ4(scale);
    const __m256i ia = CodeQ4(a, inv);
    const __m256i ib = CodeQ4(b, inv);
    const __m256i ic = CodeQ4(c, inv);
    const __m256i ie = CodeQ4(e, inv);
    if (overflowed) {
        return {NarrowQ4Nibbles(ia, ib, ic, ie), h, BitsToFloatLocal(static_cast<std::uint32_t>(g_shared_prefix_avx2_constants.i32[2]))};
    }
    const __m256 d = _mm256_set1_ps(Fp16ToFp32Avx(h));
    a = ResidualQ4(a, ia, d);
    b = ResidualQ4(b, ib, d);
    c = ResidualQ4(c, ic, d);
    e = ResidualQ4(e, ie, d);
    __m256 err = _mm256_fmadd_ps(a, a, _mm256_mul_ps(b, b));
    err = _mm256_fmadd_ps(c, c, _mm256_fmadd_ps(e, e, err));
    return {NarrowQ4Nibbles(ia, ib, ic, ie), h, HorizontalSum256(err)};
}

SONDER_GQA_AVX2_FORCEINLINE SONDER_AVX2_F16C_TARGET void PackQ4Block32(const float* x, SharedKvBlockQ4_0* out, float alpha) noexcept {
    const __m256 a = _mm256_loadu_ps(x + 0);
    const __m256 b = _mm256_loadu_ps(x + 8);
    const __m256 c = _mm256_loadu_ps(x + 16);
    const __m256 e = _mm256_loadu_ps(x + 24);
    const __m256 neg0 = _mm256_set1_ps(g_shared_prefix_avx2_constants.fp32[14]);
    const __m256 ma = _mm256_andnot_ps(neg0, a);
    const __m256 mb = _mm256_andnot_ps(neg0, b);
    const __m256 mc = _mm256_andnot_ps(neg0, c);
    const __m256 me = _mm256_andnot_ps(neg0, e);

    // Check non-finite via sign-stripped int32 max.
    const __m256i i_max = _mm256_max_epi32(
        _mm256_max_epi32(_mm256_castps_si256(ma), _mm256_castps_si256(mb)),
        _mm256_max_epi32(_mm256_castps_si256(mc), _mm256_castps_si256(me)));
    const __m128i m128 = _mm_max_epi32(_mm256_castsi256_si128(i_max), _mm256_extracti128_si256(i_max, 1));
    const __m128i m64 = _mm_max_epi32(m128, _mm_shuffle_epi32(m128, 0x4E));
    const __m128i m32 = _mm_max_epi32(m64, _mm_shuffle_epi32(m64, 0xB1));
    const std::uint32_t max_bits = static_cast<std::uint32_t>(_mm_cvtsi128_si32(m32));
    if (max_bits >= 0x7F800000u) {
        out->d_f16 = 0x7E00u;  // quiet NaN in binary16
        std::memset(out->qs, 0, sizeof(out->qs));
        return;
    }

    const __m256 peak_v = _mm256_set1_ps(BitsToFloatLocal(max_bits));
    const unsigned mask =
        static_cast<unsigned>(_mm256_movemask_ps(_mm256_cmp_ps(ma, peak_v, _CMP_EQ_OQ))) |
        (static_cast<unsigned>(_mm256_movemask_ps(_mm256_cmp_ps(mb, peak_v, _CMP_EQ_OQ))) << 8u) |
        (static_cast<unsigned>(_mm256_movemask_ps(_mm256_cmp_ps(mc, peak_v, _CMP_EQ_OQ))) << 16u) |
        (static_cast<unsigned>(_mm256_movemask_ps(_mm256_cmp_ps(me, peak_v, _CMP_EQ_OQ))) << 24u);
    unsigned first = 0u;
    if (mask != 0u) {
#if defined(_MSC_VER)
        unsigned long idx = 0ul;
        (void)_BitScanForward(&idx, static_cast<unsigned long>(mask));
        first = static_cast<unsigned>(idx);
#elif defined(__GNUC__) || defined(__clang__)
        first = static_cast<unsigned>(__builtin_ctz(mask));
#else
        while (((mask >> first) & 1u) == 0u) ++first;
#endif
    }
    const float d = x[first] * (g_shared_prefix_avx2_constants.fp32[20]);
    Q4Trial best = EvalQ4Trial(a, b, c, e, d * (alpha == g_shared_prefix_avx2_constants.fp32[17] ? g_shared_prefix_avx2_constants.fp32[11] : alpha));
    if (alpha == g_shared_prefix_avx2_constants.fp32[17]) {
        const Q4Trial second = EvalQ4Trial(a, b, c, e, d * g_shared_prefix_avx2_constants.fp32[21]);
        const Q4Trial third = EvalQ4Trial(a, b, c, e, d * g_shared_prefix_avx2_constants.fp32[22]);
        best = ChooseQ4Trial(ChooseQ4Trial(best, second), third);
    }
    out->d_f16 = best.d;
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out->qs), best.bytes);
}

SONDER_AVX2_TARGET inline void WidenInt8x16ToFp32(__m128i q, __m256 d, float* dst) noexcept {
    _mm256_storeu_ps(dst + 0, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q)), d));
    _mm256_storeu_ps(dst + 8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q, 8))), d));
}

}  // namespace

SONDER_AVX2_TARGET void Avx2FirHad32Transform128(const float* src128, float* dst128, bool inverse,
                                                 bool use_fir_interleave) noexcept {
    alignas(32) float tmp[128];
    const float* in = src128;
    if (use_fir_interleave && !inverse) {
        for (int i = 0; i < 4; ++i) {
            FirPanel8x4(src128 + 32 * i, tmp + 8 * i, false);
        }
        in = tmp;
    }
    float* out = (use_fir_interleave && inverse) ? tmp : dst128;
    for (int i = 0; i < 4; ++i) {
        const std::uint32_t m = use_fir_interleave ? g_shared_prefix_avx2_constants.fir_sign_masks[i] : 0u;
        __m256 a = _mm256_loadu_ps(in + 32 * i + 0);
        __m256 b = _mm256_loadu_ps(in + 32 * i + 8);
        __m256 c = _mm256_loadu_ps(in + 32 * i + 16);
        __m256 d = _mm256_loadu_ps(in + 32 * i + 24);
        if (inverse) {
            Avx2Fwht32Regs(a, b, c, d);
        }
        if (use_fir_interleave) {
            a = FirFlipSigns(a, m);
            b = FirFlipSigns(b, m >> 8u);
            c = FirFlipSigns(c, m >> 16u);
            d = FirFlipSigns(d, m >> 24u);
        }
        if (!inverse) {
            Avx2Fwht32Regs(a, b, c, d);
        }
        _mm256_storeu_ps(out + 32 * i + 0, a);
        _mm256_storeu_ps(out + 32 * i + 8, b);
        _mm256_storeu_ps(out + 32 * i + 16, c);
        _mm256_storeu_ps(out + 32 * i + 24, d);
    }
    if (use_fir_interleave && inverse) {
        for (int i = 0; i < 4; ++i) {
            FirPanel8x4(tmp + 8 * i, dst128 + 32 * i, true);
        }
    }
}

SONDER_AVX2_F16C_TARGET void Avx2QuantizeRowBf16ToQ4_0(const std::uint16_t* src_bf16, std::size_t num_rows,
                                                  std::size_t head_dim, SharedKvBlockQ4_0* dst_blocks,
                                                  bool apply_hadamard32, bool use_fir_interleave,
                                                  float alpha) noexcept {
    if (src_bf16 == nullptr || dst_blocks == nullptr || head_dim == 0u || (head_dim % 32u) != 0u) {
        return;
    }
    const std::size_t blocks_per_row = head_dim / 32u;
    if (use_fir_interleave && apply_hadamard32 && head_dim == 128u) {
        alignas(32) float in[128];
        alignas(32) float x[128];
        for (std::size_t r = 0; r < num_rows; ++r) {
            const std::uint16_t* src = src_bf16 + r * 128u;
            for (std::size_t d = 0; d < 128u; d += 8u) {
                _mm256_store_ps(in + d, LoadBf16x8AsFp32(src + d));
            }
            Avx2FirHad32Transform128(in, x, /*inverse=*/false, /*use_fir_interleave=*/true);
            for (std::size_t b = 0; b < 4u; ++b) {
                PackQ4Block32(x + b * 32u, dst_blocks + r * 4u + b, alpha);
            }
        }
        return;
    }
    for (std::size_t r = 0; r < num_rows; ++r) {
        const std::uint16_t* row = src_bf16 + r * head_dim;
        SharedKvBlockQ4_0* out_row = dst_blocks + r * blocks_per_row;
        for (std::size_t b = 0; b < blocks_per_row; ++b) {
            alignas(32) float blk[32];
            const std::uint16_t* src = row + b * 32u;
            __m256 v0 = LoadBf16x8AsFp32(src + 0);
            __m256 v1 = LoadBf16x8AsFp32(src + 8);
            __m256 v2 = LoadBf16x8AsFp32(src + 16);
            __m256 v3 = LoadBf16x8AsFp32(src + 24);
            if (apply_hadamard32) {
                Avx2Fwht32Regs(v0, v1, v2, v3);
            }
            _mm256_store_ps(blk + 0, v0);
            _mm256_store_ps(blk + 8, v1);
            _mm256_store_ps(blk + 16, v2);
            _mm256_store_ps(blk + 24, v3);
            PackQ4Block32(blk, out_row + b, alpha);
        }
    }
}

SONDER_AVX2_F16C_TARGET void Avx2UnpackQ4_0ToFp32(const SharedKvBlockQ4_0* src_blocks, float* dst_fp32,
                                             std::size_t num_blocks) noexcept {
    const __m256i nibble_mask = _mm256_set1_epi8(static_cast<char>(g_shared_prefix_avx2_constants.i32[7]));
    const __m256i zero_point = _mm256_set1_epi8(static_cast<char>(g_shared_prefix_avx2_constants.i32[8]));
    for (std::size_t b = 0; b < num_blocks; ++b) {
        const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_blocks[b].qs));
        const __m256i both = _mm256_inserti128_si256(_mm256_castsi128_si256(bytes), _mm_srli_epi16(bytes, 4), 1);
        const __m256i signedq = _mm256_sub_epi8(_mm256_and_si256(both, nibble_mask), zero_point);
        const __m256 d = _mm256_set1_ps(Fp16ToFp32Avx(src_blocks[b].d_f16));
        float* dst = dst_fp32 + b * 32u;
        WidenInt8x16ToFp32(_mm256_castsi256_si128(signedq), d, dst);
        WidenInt8x16ToFp32(_mm256_extracti128_si256(signedq, 1), d, dst + 16);
    }
}

namespace {

#if defined(_MSC_VER)
#define SONDER_GQA_FORCEINLINE static __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#define SONDER_GQA_FORCEINLINE static inline __attribute__((always_inline))
#else
#define SONDER_GQA_FORCEINLINE static inline
#endif

SONDER_GQA_FORCEINLINE SONDER_AVX2_F16C_TARGET __m128 GgmlQ8Exp4(__m128 x, double factor) noexcept {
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

SONDER_GQA_FORCEINLINE SONDER_AVX2_F16C_TARGET int GgmlQ8LoadHalf(const std::uint8_t* p) noexcept {
    std::uint16_t d = 0;
    std::memcpy(&d, p, 2);
    return static_cast<int>(d);
}

SONDER_GQA_FORCEINLINE SONDER_AVX2_F16C_TARGET __m128 GgmlQ8Scales4(const std::uint8_t* p) noexcept {
    __m128i h = _mm_cvtsi32_si128(GgmlQ8LoadHalf(p));
    h = _mm_insert_epi16(h, GgmlQ8LoadHalf(p + 34), 1);
    h = _mm_insert_epi16(h, GgmlQ8LoadHalf(p + 68), 2);
    h = _mm_insert_epi16(h, GgmlQ8LoadHalf(p + 102), 3);
    return _mm_cvtph_ps(h);
}

SONDER_GQA_FORCEINLINE SONDER_AVX2_F16C_TARGET __m256i GgmlQ8Dot8(__m256i low, __m256i high,
                                                                   const std::int8_t* q, __m256i ones) noexcept {
    const __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(q));
    // Split unsigned (k + 128) into low/high halves so VPMADDUBSW never saturates before widening.
    const __m256i a = _mm256_madd_epi16(_mm256_maddubs_epi16(low, v), ones);
    const __m256i b = _mm256_madd_epi16(_mm256_maddubs_epi16(high, v), ones);
    return _mm256_add_epi32(a, b);
}

SONDER_GQA_FORCEINLINE SONDER_AVX2_F16C_TARGET float GgmlQ8HSum128(__m128 x) noexcept {
    x = _mm_add_ps(x, _mm_movehl_ps(x, x));
    return _mm_cvtss_f32(_mm_add_ss(x, _mm_shuffle_ps(x, x, 0x55)));
}

SONDER_GQA_FORCEINLINE SONDER_AVX2_F16C_TARGET __m256 GgmlQ8Bytes8(const std::uint8_t* p, __m256 scale) noexcept {
    const __m128i v = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
    return _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v)), scale);
}

SONDER_GQA_FORCEINLINE SONDER_AVX2_F16C_TARGET void GgmlQ8ScoreRow(const GgmlQ8ScanDesc& s, const std::uint8_t* k,
                                                                   float* logits) noexcept {
    const GgmlQ8SharedPrefixMath& m = g_ggml_q8_shared_prefix_math;
    const __m128 kd = GgmlQ8Scales4(k);
    const __m256i sign = _mm256_set1_epi32(m.sign);
    const __m256i ones = _mm256_set1_epi32(m.ones);
    __m256i low[4];
    __m256i high[4];
    for (int b = 0; b < 4; ++b) {
        const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(k + (b + 1) * 34 - 32));
        low[b] = _mm256_andnot_si256(sign, raw);
        high[b] = _mm256_andnot_si256(raw, sign);
    }
    for (int r = 0; r < s.nr; ++r) {
        const GgmlQ8WorkingQuery& q = s.q[r];
        const __m256i a = GgmlQ8Dot8(low[0], high[0], q.qs, ones);
        const __m256i b = GgmlQ8Dot8(low[1], high[1], q.qs + 32, ones);
        const __m256i c = GgmlQ8Dot8(low[2], high[2], q.qs + 64, ones);
        const __m256i d = GgmlQ8Dot8(low[3], high[3], q.qs + 96, ones);
        const __m256i pairs = _mm256_hadd_epi32(_mm256_hadd_epi32(a, b), _mm256_hadd_epi32(c, d));
        const __m128i all = _mm_add_epi32(_mm256_castsi256_si128(pairs), _mm256_extracti128_si256(pairs, 1));
        const __m128i sum = _mm_load_si128(reinterpret_cast<const __m128i*>(q.s));
        const __m128i dot = _mm_sub_epi32(all, _mm_slli_epi32(sum, 7));
        const __m128 ds = _mm_mul_ps(kd, _mm_load_ps(q.d));
        const float score = GgmlQ8HSum128(_mm_mul_ps(ds, _mm_cvtepi32_ps(dot))) * s.scale;
        logits[r * kGgmlQ8Tile] = (q.nan != q.nan) ? q.nan : score;
    }
}

SONDER_GQA_FORCEINLINE SONDER_AVX2_F16C_TARGET void GgmlQ8UpdateRow(GgmlQ8ScanRow& row, float* z, int n, int offset) noexcept {
    const GgmlQ8SharedPrefixMath& math = g_ggml_q8_shared_prefix_math;
    float m = row.m;
    for (int i = 0; i < n; ++i) {
        if (row.logits != nullptr) row.logits[offset + i] = z[i];
        if (m == m && (z[i] > m || z[i] != z[i])) m = z[i];
    }
    if (m != row.m) {
        const float alpha = _mm_cvtss_f32(GgmlQ8Exp4(_mm_set1_ps(row.m - m), math.log2e));
        row.l *= alpha;
        const __m256 va = _mm256_set1_ps(alpha);
        for (int j = 0; j < kGgmlQ8HeadDim; j += 8) {
            _mm256_store_ps(row.u + j, _mm256_mul_ps(_mm256_load_ps(row.u + j), va));
        }
        row.m = m;
    }
    for (int i = n; (i & 3) != 0; ++i) z[i] = m;
    const __m128 vm = _mm_set1_ps(m);
    __m128 l = _mm_setzero_ps();
    for (int i = 0; i < n; i += 4) {
        const __m128 w = GgmlQ8Exp4(_mm_sub_ps(_mm_load_ps(z + i), vm), math.log2e);
        _mm_store_ps(z + i, w);
        if (i + 4 <= n) l = _mm_add_ps(l, w);
    }
    row.l += GgmlQ8HSum128(l);
    for (int i = n & ~3; i < n; ++i) row.l += z[i];
}

SONDER_GQA_FORCEINLINE SONDER_AVX2_F16C_TARGET void GgmlQ8AccumValue(const GgmlQ8ScanDesc& s, const std::uint8_t* v,
                                                                     const float* weights) noexcept {
    float scales_v[4];
    _mm_storeu_ps(scales_v, GgmlQ8Scales4(v));
    for (int b = 0; b < 4; ++b) {
        const std::uint8_t* p = v + (b + 1) * 34 - 32;
        const __m256 f = _mm256_set1_ps(scales_v[b]);
        const __m256 a = GgmlQ8Bytes8(p, f);
        const __m256 c = GgmlQ8Bytes8(p + 8, f);
        const __m256 d = GgmlQ8Bytes8(p + 16, f);
        const __m256 e = GgmlQ8Bytes8(p + 24, f);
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

SONDER_AVX2_F16C_TARGET void Avx2GgmlQ8SharedPrefixScan(const GgmlQ8ScanDesc& s) noexcept {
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
                _mm_prefetch(future + 128, _MM_HINT_T0);
            }
            GgmlQ8ScoreRow(s, k, tile + i);
        }
        for (int r = 0; r < s.nr; ++r) {
            GgmlQ8UpdateRow(s.rows[r], tile + r * kGgmlQ8Tile, n, s.trace_offset + t);
        }
        for (int i = 0; i < n; ++i) {
            const int idx = s.first + t + i;
            const int cell = s.ids ? s.ids[idx] : idx;
            GgmlQ8AccumValue(s, s.vh + s.vs * static_cast<std::uint64_t>(cell), tile + i);
        }
        t += n;
    }
}

#else

void Avx2GgmlQ8SharedPrefixScan(const GgmlQ8ScanDesc&) noexcept {}

void Avx2Fwht32InPlace(float*, std::size_t) noexcept {}
void Avx2Fwht32Copy(const float*, float*, std::size_t) noexcept {}
void Avx2QuantizeRowBf16ToQ8_0(const std::uint16_t*, std::size_t, SharedKvBlockQ8_0*, bool) noexcept {}
void Avx2PackQueries8(const float*, std::size_t, float*) noexcept {}
void Avx2UnpackOutputs8(const float*, std::size_t, float*) noexcept {}
void Avx2ScaleAndPackBf16(const float*, float, std::size_t, std::uint16_t*, float*) noexcept {}
void Avx2SweepFp32TileQuery16Prepacked(const float*, const float*, const float*, const float*, std::size_t, std::size_t,
                                       float, float*, float*, float*, float*, float*) noexcept {}
void Avx2SweepFp32TileQuery8Prepacked(const float*, const float*, const float*, std::size_t, std::size_t, float, float*,
                                      float*, float*, float*) noexcept {}
void Avx2SweepFp32TileQuery8(const float*, const float*, const float*, std::size_t, std::size_t, float, float*, float*,
                             float*, float*, float*) noexcept {}
void Avx2UnpackBf16ToFp32(const std::uint16_t*, float*, std::size_t) noexcept {}
void Avx2UnpackQ8_0ToFp32(const SharedKvBlockQ8_0*, float*, std::size_t) noexcept {}
void Avx2ExpSubMaxAndSum(const float*, float, std::size_t, float*, float* sum_out) noexcept { *sum_out = 0.0F; }
void Avx2DotFp32Batch4x2(const float*, const float*, const float*, const float*, const float*, const float*,
                         std::size_t, float, float* o0, float* o1) noexcept {
    o0[0] = o0[1] = o0[2] = o0[3] = 0.0F;
    o1[0] = o1[1] = o1[2] = o1[3] = 0.0F;
}
void Avx2DotFp32Batch4(const float*, const float*, const float*, const float*, const float*, std::size_t, float,
                       float* out4) noexcept {
    out4[0] = out4[1] = out4[2] = out4[3] = 0.0F;
}
void Avx2AxpyFp32Batch4x2(const float*, const float*, const float*, const float*, std::size_t, float*, float*, float*,
                          float*) noexcept {}
void Avx2AxpyFp32Batch4(float, float, float, float, const float*, std::size_t, float*, float*, float*, float*) noexcept {}
void Avx2DotBf16Batch4(const float*, const float*, const float*, const float*, const std::uint16_t*, std::size_t,
                       float, float* out4) noexcept {
    out4[0] = out4[1] = out4[2] = out4[3] = 0.0F;
}
float Avx2DotBf16Single(const float*, const std::uint16_t*, std::size_t, float) noexcept { return 0.0F; }
void Avx2AxpyBf16Batch4(float, float, float, float, const std::uint16_t*, std::size_t, float*, float*, float*,
                        float*) noexcept {}
void Avx2AxpyBf16Single(float, const std::uint16_t*, std::size_t, float*) noexcept {}
void Avx2DotQ8_0Batch4(const float*, const float*, const float*, const float*, const SharedKvBlockQ8_0*, std::size_t,
                       float, float* out4) noexcept {
    out4[0] = out4[1] = out4[2] = out4[3] = 0.0F;
}
float Avx2DotQ8_0Single(const float*, const SharedKvBlockQ8_0*, std::size_t, float) noexcept { return 0.0F; }
void Avx2AxpyQ8_0Batch4(float, float, float, float, const SharedKvBlockQ8_0*, std::size_t, float*, float*, float*,
                        float*) noexcept {}
void Avx2AxpyQ8_0Single(float, const SharedKvBlockQ8_0*, std::size_t, float*) noexcept {}
void Avx2FirHad32Transform128(const float*, float*, bool, bool) noexcept {}
void Avx2QuantizeRowBf16ToQ4_0(const std::uint16_t*, std::size_t, std::size_t, SharedKvBlockQ4_0*, bool, bool,
                                float) noexcept {}
void Avx2UnpackQ4_0ToFp32(const SharedKvBlockQ4_0*, float*, std::size_t) noexcept {}

#endif

}  // namespace sonder::backends::llamacpp::detail
