// Strictly isolated AVX2 + FMA + F16C leaf translation unit for Wave-14 lane04
// B3 Coupled-Scale INT4 Fused Routed SwiGLU CPU microkernel.
//
// Includes ONLY `routed_moe_swiglu_avx2_internal.hpp` and `<immintrin.h>`.
// Compile with `/arch:AVX2 /Gy- /GF- /Zc:inline` on MSVC x64 to guarantee
// 0 COMDAT sections, 0 `_Avx2WmemEnabledWeakValue`, and 0 `std::` symbols.
#include "routed_moe_swiglu_avx2_internal.hpp"

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
#include <immintrin.h>
#define SONDER_RMOE_HAS_AVX2 1
#define SONDER_RMOE_INLINE static inline __attribute__((always_inline))
#define SONDER_RMOE_TARGET __attribute__((target("avx2,fma,f16c")))
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86)) && !defined(_M_ARM64) && !defined(_M_ARM64EC)
#include <immintrin.h>
#define SONDER_RMOE_HAS_AVX2 1
#define SONDER_RMOE_INLINE static __forceinline
#define SONDER_RMOE_TARGET
#else
#define SONDER_RMOE_HAS_AVX2 0
#define SONDER_RMOE_INLINE static inline
#define SONDER_RMOE_TARGET
#endif

#if SONDER_RMOE_HAS_AVX2

using sonder::backends::llamacpp::kRoutedMoeCal;
using sonder::backends::llamacpp::RoutedMoeCodes;
using sonder::backends::llamacpp::RoutedMoeConstants;
using sonder::backends::llamacpp::RoutedMoeFitResult;
using sonder::backends::llamacpp::RoutedMoePair;
using sonder::backends::llamacpp::RoutedMoePanel;
using sonder::backends::llamacpp::RoutedMoeQ8;

SONDER_RMOE_INLINE SONDER_RMOE_TARGET __m256 rmoe_splat(float a) noexcept {
    return _mm256_set1_ps(a);
}

SONDER_RMOE_INLINE SONDER_RMOE_TARGET __m256 rmoe_mag(__m256 a) noexcept {
    return _mm256_andnot_ps(rmoe_splat(g_routed_moe_constants.sign), a);
}

// Wave-13 lane07 Remez quotient fit on [-0.5, 0.5] (`< 1.06 ULP` across [-150, 0]).
// Preserves gradual underflow below -126 and propagates NaNs.
SONDER_RMOE_INLINE SONDER_RMOE_TARGET __m256 rmoe_exp2neg(__m256 x) noexcept {
    const RoutedMoeConstants& lut = g_routed_moe_constants;
    const __m256 low = _mm256_cmp_ps(x, rmoe_splat(lut.low), _CMP_LT_OQ);
    const __m256 a = _mm256_add_ps(x, _mm256_and_ps(low, rmoe_splat(lut.shift)));
    const __m256 n = _mm256_round_ps(a, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 f = _mm256_sub_ps(a, n);
    const __m256 f2 = _mm256_mul_ps(f, f);
    const __m256 p0 = _mm256_fmadd_ps(f, rmoe_splat(lut.c[1]), rmoe_splat(lut.c[0]));
    const __m256 p1 = _mm256_fmadd_ps(f, rmoe_splat(lut.c[3]), rmoe_splat(lut.c[2]));
    const __m256 p2 = _mm256_fmadd_ps(f, rmoe_splat(lut.c[5]), rmoe_splat(lut.c[4]));
    const __m256 poly = _mm256_fmadd_ps(f2, _mm256_fmadd_ps(f2, p2, p1), p0);
    const __m256 p = _mm256_fmadd_ps(f, poly, rmoe_splat(lut.one));
    const __m256i e = _mm256_slli_epi32(
        _mm256_add_epi32(_mm256_cvttps_epi32(n), _mm256_set1_epi32(lut.bias)), 23);
    const __m256 r = _mm256_mul_ps(p, _mm256_castsi256_ps(e));
    return _mm256_mul_ps(r, _mm256_blendv_ps(rmoe_splat(lut.one), rmoe_splat(lut.tiny), low));
}

// Numerically stable SwiGLU: z = max(-150, -|g|*log2(e)), sigmoid(g) = (g>=0 ? 1 : e) / (1 + e).
// NaN in either g or u propagates cleanly.
SONDER_RMOE_INLINE SONDER_RMOE_TARGET __m256 rmoe_product(__m256 g, __m256 u) noexcept {
    const RoutedMoeConstants& lut = g_routed_moe_constants;
    const __m256 z = _mm256_max_ps(rmoe_splat(lut.floor_val), _mm256_mul_ps(rmoe_mag(g), rmoe_splat(lut.neg_log2e)));
    const __m256 e = rmoe_exp2neg(z);
    const __m256 s = _mm256_div_ps(
        _mm256_blendv_ps(rmoe_splat(lut.one), e, g),
        _mm256_add_ps(rmoe_splat(lut.one), e));
    return _mm256_mul_ps(_mm256_mul_ps(g, s), u);
}

SONDER_RMOE_INLINE SONDER_RMOE_TARGET __m256 rmoe_fwht8(__m256 v) noexcept {
    __m256 s = _mm256_permute_ps(v, 0xB1);
    v = _mm256_blend_ps(_mm256_add_ps(v, s), _mm256_sub_ps(s, v), 0xAA);
    s = _mm256_permute_ps(v, 0x4E);
    v = _mm256_blend_ps(_mm256_add_ps(v, s), _mm256_sub_ps(s, v), 0xCC);
    s = _mm256_permute2f128_ps(v, v, 0x01);
    return _mm256_blend_ps(_mm256_add_ps(v, s), _mm256_sub_ps(s, v), 0xF0);
}

// In-register 4-YMM normalized Walsh-Hadamard transform (Wave-15B lane07 B5).
// Exact natural Sylvester order matching scalar FWHT-32 (`strides 8, 16, 1, 2, 4`).
SONDER_RMOE_INLINE SONDER_RMOE_TARGET void rmoe_fwht32_regs(__m256& a, __m256& b,
                                                            __m256& c, __m256& d) noexcept {
    const __m256 p = _mm256_add_ps(a, b);
    const __m256 q = _mm256_sub_ps(a, b);
    const __m256 r = _mm256_add_ps(c, d);
    const __m256 s = _mm256_sub_ps(c, d);
    const __m256 norm = rmoe_splat(g_routed_moe_constants.invroot);
    a = _mm256_mul_ps(rmoe_fwht8(_mm256_add_ps(p, r)), norm);
    b = _mm256_mul_ps(rmoe_fwht8(_mm256_add_ps(q, s)), norm);
    c = _mm256_mul_ps(rmoe_fwht8(_mm256_sub_ps(p, r)), norm);
    d = _mm256_mul_ps(rmoe_fwht8(_mm256_sub_ps(q, s)), norm);
}

SONDER_RMOE_INLINE SONDER_RMOE_TARGET float rmoe_absmax_bits(__m256 a, __m256 b,
                                                             __m256 c, __m256 d) noexcept {
    // Derive 0x7FFFFFFF from lut.sign (0x80000000) via andnot to avoid pooled __ymm@ COMDATs.
    const __m256i sign_i = _mm256_castps_si256(rmoe_splat(g_routed_moe_constants.sign));
    const __m256i ab = _mm256_max_epi32(_mm256_andnot_si256(sign_i, _mm256_castps_si256(a)),
                                        _mm256_andnot_si256(sign_i, _mm256_castps_si256(b)));
    const __m256i cd = _mm256_max_epi32(_mm256_andnot_si256(sign_i, _mm256_castps_si256(c)),
                                        _mm256_andnot_si256(sign_i, _mm256_castps_si256(d)));
    const __m256i abcd = _mm256_max_epi32(ab, cd);
    __m128i m = _mm_max_epi32(_mm256_castsi256_si128(abcd), _mm256_extracti128_si256(abcd, 1));
    m = _mm_max_epi32(m, _mm_shuffle_epi32(m, 0x4E));
    m = _mm_max_epi32(m, _mm_shuffle_epi32(m, 0xB1));
    return _mm_cvtss_f32(_mm_castsi128_ps(m));
}

SONDER_RMOE_INLINE SONDER_RMOE_TARGET __m256i rmoe_quant_finite8(__m256 v, __m256 inv,
                                                                 __m256i exp_mask,
                                                                 __m256 v_neg127,
                                                                 __m256 v_pos127) noexcept {
    const __m256 scaled = _mm256_mul_ps(v, inv);
    const __m256i fin = _mm256_cmpgt_epi32(exp_mask, _mm256_and_si256(_mm256_castps_si256(scaled), exp_mask));
    const __m256 clamped = _mm256_min_ps(_mm256_max_ps(scaled, v_neg127), v_pos127);
    const __m256 safe = _mm256_and_ps(clamped, _mm256_castsi256_ps(fin));
    return _mm256_cvtps_epi32(safe);
}

SONDER_RMOE_INLINE SONDER_RMOE_TARGET void rmoe_quant(__m256 a, __m256 b, __m256 c, __m256 d,
                                                      RoutedMoeQ8* y) noexcept {
    const RoutedMoeConstants& lut = g_routed_moe_constants;
    const float scale = rmoe_absmax_bits(a, b, c, d) / lut.qmax;
    y->d = scale;
    // Preserve DAZ/FTZ-off inputs even when 1/scale would overflow.
    if (scale > 0.0F && scale < lut.tiny) {
        const __m256 den = rmoe_splat(scale);
        a = _mm256_div_ps(a, den);
        b = _mm256_div_ps(b, den);
        c = _mm256_div_ps(c, den);
        d = _mm256_div_ps(d, den);
    }
    const __m256 inv = rmoe_splat(scale == 0.0F ? 0.0F : (scale < lut.tiny ? lut.one : (lut.one / scale)));
    const __m256i exp_mask = _mm256_set1_epi32(lut.exp_mask);
    const __m256 v_pos127 = rmoe_splat(lut.qmax);
    const __m256 v_neg127 = _mm256_xor_ps(v_pos127, rmoe_splat(lut.sign));
    const __m256i ab = _mm256_packs_epi32(rmoe_quant_finite8(a, inv, exp_mask, v_neg127, v_pos127),
                                          rmoe_quant_finite8(b, inv, exp_mask, v_neg127, v_pos127));
    const __m256i cd = _mm256_packs_epi32(rmoe_quant_finite8(c, inv, exp_mask, v_neg127, v_pos127),
                                          rmoe_quant_finite8(d, inv, exp_mask, v_neg127, v_pos127));
    const __m256i q = _mm256_max_epi8(_mm256_packs_epi16(ab, cd), _mm256_set1_epi32(lut.lower));
    const __m256i order = _mm256_load_si256(reinterpret_cast<const __m256i*>(lut.order));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(y->code), _mm256_permutevar8x32_epi32(q, order));
}

SONDER_RMOE_INLINE SONDER_RMOE_TARGET __m256i rmoe_unpack(const RoutedMoeCodes& c) noexcept {
    const RoutedMoeConstants& lut = g_routed_moe_constants;
    const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c.byte));
    const __m256i both = _mm256_set_m128i(_mm_srli_epi16(bytes, 4), bytes);
    return _mm256_sub_epi8(_mm256_and_si256(both, _mm256_set1_epi32(lut.mask)),
                           _mm256_set1_epi32(lut.offset));
}

SONDER_RMOE_INLINE SONDER_RMOE_TARGET __m256i rmoe_dot4(const RoutedMoeCodes& c, __m256i sign,
                                                         __m256i magnitude) noexcept {
    const __m256i signed_w = _mm256_sign_epi8(rmoe_unpack(c), sign);
    const __m256i pairs = _mm256_maddubs_epi16(magnitude, signed_w);
    return _mm256_madd_epi16(pairs, _mm256_set1_epi32(g_routed_moe_constants.ones));
}

SONDER_RMOE_INLINE SONDER_RMOE_TARGET __m256i rmoe_partial(__m256i a, __m256i b,
                                                            __m256i c, __m256i d) noexcept {
    return _mm256_hadd_epi32(_mm256_hadd_epi32(a, b), _mm256_hadd_epi32(c, d));
}

SONDER_RMOE_INLINE SONDER_RMOE_TARGET __m256 rmoe_finish(__m256i abcd, __m256i efgh) noexcept {
    const __m256i lo = _mm256_permute2x128_si256(abcd, efgh, 0x20);
    const __m256i hi = _mm256_permute2x128_si256(abcd, efgh, 0x31);
    return _mm256_cvtepi32_ps(_mm256_add_epi32(lo, hi));
}

SONDER_RMOE_INLINE SONDER_RMOE_TARGET __m256 rmoe_scales(const std::uint16_t* p, __m256 x) noexcept {
    return _mm256_mul_ps(x, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))));
}

SONDER_RMOE_INLINE SONDER_RMOE_TARGET __m256 rmoe_dots(const RoutedMoeCodes* w,
                                                        __m256i x, __m256i ax) noexcept {
    const __m256i a = rmoe_partial(rmoe_dot4(w[0], x, ax), rmoe_dot4(w[1], x, ax),
                                   rmoe_dot4(w[2], x, ax), rmoe_dot4(w[3], x, ax));
    const __m256i b = rmoe_partial(rmoe_dot4(w[4], x, ax), rmoe_dot4(w[5], x, ax),
                                   rmoe_dot4(w[6], x, ax), rmoe_dot4(w[7], x, ax));
    return rmoe_finish(a, b);
}

SONDER_RMOE_INLINE SONDER_RMOE_TARGET __m256 rmoe_project(const RoutedMoePanel* w,
                                                           const RoutedMoeQ8* x,
                                                           int blocks) noexcept {
    __m256 a = _mm256_setzero_ps();
    for (int k = 0; k < blocks; ++k) {
        const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[k].code));
        const __m256 s = rmoe_scales(w[k].d, rmoe_splat(x[k].d));
        a = _mm256_add_ps(a, _mm256_mul_ps(s, rmoe_dots(w[k].row, q, _mm256_abs_epi8(q))));
    }
    return a;
}

SONDER_RMOE_INLINE SONDER_RMOE_TARGET __m256i rmoe_stripe_dot(__m256i bytes, __m256i l, __m256i h,
                                                               __m256i al, __m256i ah) noexcept {
    const RoutedMoeConstants& lut = g_routed_moe_constants;
    const __m256i mask = _mm256_set1_epi32(lut.mask);
    const __m256i offset = _mm256_set1_epi32(lut.offset);
    const __m256i lo = _mm256_sub_epi8(_mm256_and_si256(bytes, mask), offset);
    const __m256i hi = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(bytes, 4), mask), offset);
    return _mm256_add_epi16(_mm256_maddubs_epi16(al, _mm256_sign_epi8(lo, l)),
                            _mm256_maddubs_epi16(ah, _mm256_sign_epi8(hi, h)));
}

SONDER_RMOE_INLINE SONDER_RMOE_TARGET void rmoe_stripe(const RoutedMoePair& p, const RoutedMoeQ8& x,
                                                       int j, __m256i& g, __m256i& u) noexcept {
    const __m256i l = _mm256_broadcastd_epi32(_mm_loadu_si32(x.code + 4 * j));
    const __m256i h = _mm256_broadcastd_epi32(_mm_loadu_si32(x.code + 4 * j + 16));
    const __m256i al = _mm256_abs_epi8(l);
    const __m256i ah = _mm256_abs_epi8(h);
    const __m256i wg = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p.stripe[j].g));
    const __m256i wu = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p.stripe[j].u));
    g = _mm256_add_epi16(g, rmoe_stripe_dot(wg, l, h, al, ah));
    u = _mm256_add_epi16(u, rmoe_stripe_dot(wu, l, h, al, ah));
}

SONDER_RMOE_INLINE SONDER_RMOE_TARGET __m256 rmoe_coupled(const RoutedMoePair* w,
                                                           const RoutedMoeQ8* x,
                                                           int blocks) noexcept {
    const __m256i ones = _mm256_set1_epi32(g_routed_moe_constants.ones);
    __m256 g = _mm256_setzero_ps();
    __m256 u = _mm256_setzero_ps();
    for (int k = 0; k < blocks; ++k) {
        const __m256 dx = rmoe_splat(x[k].d);
        const RoutedMoePair& p = w[k];
        __m256i a = _mm256_setzero_si256();
        __m256i b = a;
        rmoe_stripe(p, x[k], 0, a, b);
        rmoe_stripe(p, x[k], 1, a, b);
        rmoe_stripe(p, x[k], 2, a, b);
        rmoe_stripe(p, x[k], 3, a, b);
        const __m256 dg = _mm256_cvtepi32_ps(_mm256_madd_epi16(a, ones));
        const __m256 du = _mm256_cvtepi32_ps(_mm256_madd_epi16(b, ones));
        g = _mm256_add_ps(g, _mm256_mul_ps(rmoe_scales(p.gd, dx), dg));
        u = _mm256_add_ps(u, _mm256_mul_ps(rmoe_scales(p.ud, dx), du));
    }
    return rmoe_product(g, u);
}

SONDER_RMOE_INLINE SONDER_RMOE_TARGET void rmoe_write_mix(__m256 v, float* y,
                                                          float route, bool add) noexcept {
    const __m256 a = _mm256_mul_ps(rmoe_splat(route), v);
    _mm256_storeu_ps(y, add ? _mm256_add_ps(_mm256_loadu_ps(y), a) : a);
}

SONDER_RMOE_INLINE SONDER_RMOE_TARGET float rmoe_hsum(__m256 v) noexcept {
    __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    a = _mm_add_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_add_ss(a, _mm_shuffle_ps(a, a, 1)));
}

SONDER_RMOE_INLINE SONDER_RMOE_TARGET float rmoe_f16_decode(std::uint16_t s) noexcept {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(s))));
}

SONDER_RMOE_INLINE SONDER_RMOE_TARGET std::uint16_t rmoe_f16_encode(float x) noexcept {
    return static_cast<std::uint16_t>(_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(x), 0)));
}

#endif  // SONDER_RMOE_HAS_AVX2

extern "C" {

SONDER_RMOE_TARGET void sonder_routed_moe_fwht32_avx2(float* x) noexcept {
#if SONDER_RMOE_HAS_AVX2
    __m256 a = _mm256_loadu_ps(x);
    __m256 b = _mm256_loadu_ps(x + 8);
    __m256 c = _mm256_loadu_ps(x + 16);
    __m256 d = _mm256_loadu_ps(x + 24);
    rmoe_fwht32_regs(a, b, c, d);
    _mm256_storeu_ps(x, a);
    _mm256_storeu_ps(x + 8, b);
    _mm256_storeu_ps(x + 16, c);
    _mm256_storeu_ps(x + 24, d);
#else
    (void)x;
#endif
}

SONDER_RMOE_TARGET void sonder_routed_moe_exp2_avx2(const float* x, float* y) noexcept {
#if SONDER_RMOE_HAS_AVX2
    _mm256_storeu_ps(y, rmoe_exp2neg(_mm256_loadu_ps(x)));
#else
    (void)x;
    (void)y;
#endif
}

SONDER_RMOE_TARGET void sonder_routed_moe_quantize_avx2(
    const float* x, sonder::backends::llamacpp::RoutedMoeQ8* y) noexcept {
#if SONDER_RMOE_HAS_AVX2
    rmoe_quant(_mm256_loadu_ps(x), _mm256_loadu_ps(x + 8),
               _mm256_loadu_ps(x + 16), _mm256_loadu_ps(x + 24), y);
#else
    (void)x;
    (void)y;
#endif
}

SONDER_RMOE_TARGET void sonder_routed_moe_project_avx2(
    const sonder::backends::llamacpp::RoutedMoePanel* w,
    const sonder::backends::llamacpp::RoutedMoeQ8* x,
    int blocks, float* y) noexcept {
#if SONDER_RMOE_HAS_AVX2
    _mm256_storeu_ps(y, rmoe_project(w, x, blocks));
#else
    (void)w;
    (void)x;
    (void)blocks;
    (void)y;
#endif
}

SONDER_RMOE_TARGET void sonder_routed_moe_product_avx2(
    const float* g, const float* u, float* h) noexcept {
#if SONDER_RMOE_HAS_AVX2
    _mm256_storeu_ps(h, rmoe_product(_mm256_loadu_ps(g), _mm256_loadu_ps(u)));
#else
    (void)g;
    (void)u;
    (void)h;
#endif
}

SONDER_RMOE_TARGET void sonder_routed_moe_pair_avx2(
    const sonder::backends::llamacpp::RoutedMoePair* w,
    const sonder::backends::llamacpp::RoutedMoeQ8* x,
    int blocks, sonder::backends::llamacpp::RoutedMoeQ8* h) noexcept {
#if SONDER_RMOE_HAS_AVX2
    const __m256 a = rmoe_coupled(w, x, blocks);
    const __m256 b = rmoe_coupled(w + blocks, x, blocks);
    const __m256 c = rmoe_coupled(w + 2 * blocks, x, blocks);
    const __m256 d = rmoe_coupled(w + 3 * blocks, x, blocks);
    rmoe_quant(a, b, c, d, h);
#else
    (void)w;
    (void)x;
    (void)blocks;
    (void)h;
#endif
}

SONDER_RMOE_TARGET void sonder_routed_moe_pair_had32_avx2(
    const sonder::backends::llamacpp::RoutedMoePair* w,
    const sonder::backends::llamacpp::RoutedMoeQ8* x,
    int blocks, sonder::backends::llamacpp::RoutedMoeQ8* h) noexcept {
#if SONDER_RMOE_HAS_AVX2
    __m256 a = rmoe_coupled(w, x, blocks);
    __m256 b = rmoe_coupled(w + blocks, x, blocks);
    __m256 c = rmoe_coupled(w + 2 * blocks, x, blocks);
    __m256 d = rmoe_coupled(w + 3 * blocks, x, blocks);
    rmoe_fwht32_regs(a, b, c, d);
    rmoe_quant(a, b, c, d, h);
#else
    (void)w;
    (void)x;
    (void)blocks;
    (void)h;
#endif
}

SONDER_RMOE_TARGET void sonder_routed_moe_probe_avx2(
    const sonder::backends::llamacpp::RoutedMoePair* w,
    const sonder::backends::llamacpp::RoutedMoeQ8* x,
    int blocks, float* h) noexcept {
#if SONDER_RMOE_HAS_AVX2
    for (int r = 0; r < 4; ++r) {
        _mm256_storeu_ps(h + 8 * r, rmoe_coupled(w + r * blocks, x, blocks));
    }
#else
    (void)w;
    (void)x;
    (void)blocks;
    (void)h;
#endif
}

SONDER_RMOE_TARGET void sonder_routed_moe_down_avx2(
    const sonder::backends::llamacpp::RoutedMoePanel* w,
    const sonder::backends::llamacpp::RoutedMoeQ8* x,
    int blocks, float* y, float route, bool add) noexcept {
#if SONDER_RMOE_HAS_AVX2
    rmoe_write_mix(rmoe_project(w, x, blocks), y, route, add);
#else
    (void)w;
    (void)x;
    (void)blocks;
    (void)y;
    (void)route;
    (void)add;
#endif
}

SONDER_RMOE_TARGET void sonder_routed_moe_dense_avx2(
    const float* w, const float* x, int k, float* y, float route, bool add) noexcept {
#if SONDER_RMOE_HAS_AVX2
    if (!w || !x || !y || k < 0) {
        return;
    }
    if (k == 0) {
        const __m256 z = _mm256_setzero_ps();
        _mm256_storeu_ps(y, add ? _mm256_loadu_ps(y) : z);
        return;
    }
    float out[8];
    for (int r = 0; r < 8; ++r) {
        const float* row = w + static_cast<std::size_t>(r) * static_cast<std::size_t>(k);
        __m256 a = _mm256_setzero_ps();
        __m256 b = a;
        __m256 c = a;
        __m256 d = a;
        int j = 0;
        for (; j <= k - 32; j += 32) {
            a = _mm256_fmadd_ps(_mm256_loadu_ps(row + j), _mm256_loadu_ps(x + j), a);
            b = _mm256_fmadd_ps(_mm256_loadu_ps(row + j + 8), _mm256_loadu_ps(x + j + 8), b);
            c = _mm256_fmadd_ps(_mm256_loadu_ps(row + j + 16), _mm256_loadu_ps(x + j + 16), c);
            d = _mm256_fmadd_ps(_mm256_loadu_ps(row + j + 24), _mm256_loadu_ps(x + j + 24), d);
        }
        for (; j <= k - 8; j += 8) {
            a = _mm256_fmadd_ps(_mm256_loadu_ps(row + j), _mm256_loadu_ps(x + j), a);
        }
        float acc = rmoe_hsum(_mm256_add_ps(_mm256_add_ps(a, b), _mm256_add_ps(c, d)));
        for (; j < k; ++j) {
            acc = _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(row[j]), _mm_set_ss(x[j]), _mm_set_ss(acc)));
        }
        out[r] = acc;
    }
    rmoe_write_mix(_mm256_loadu_ps(out), y, route, add);
#else
    (void)w;
    (void)x;
    (void)k;
    (void)y;
    (void)route;
    (void)add;
#endif
}

SONDER_RMOE_TARGET void sonder_routed_moe_pack_avx2(
    const float* w, int k, sonder::backends::llamacpp::RoutedMoePanel* out) noexcept {
#if SONDER_RMOE_HAS_AVX2
    const RoutedMoeConstants& lut = g_routed_moe_constants;
    const __m128 sign = _mm_set_ss(lut.sign);
    for (int b = 0; b < k / 32; ++b) {
        for (int r = 0; r < 8; ++r) {
            const float* v = w + r * k + b * 32;
            float m = 0.0F;
            float largest = 0.0F;
            for (int j = 0; j < 32; ++j) {
                const float a = _mm_cvtss_f32(_mm_andnot_ps(sign, _mm_set_ss(v[j])));
                if (a > largest) {
                    largest = a;
                    m = v[j];
                }
            }
            const float d = m * lut.q4scale;
            const float inv = (d == 0.0F) ? 0.0F : (lut.one / d);
            out[b].d[r] = rmoe_f16_encode(d);
            for (int j = 0; j < 16; ++j) {
                const float fl = v[j] * inv + lut.round_bias;
                const float fh = v[j + 16] * inv + lut.round_bias;
                const float fifteen = lut.round_bias + lut.round_bias - lut.one - lut.one;
                const int cl = (!(fl == fl) || fl <= _mm_cvtss_f32(_mm_setzero_ps())) ? 0 : ((fl >= fifteen) ? 15 : static_cast<int>(fl));
                const int ch = (!(fh == fh) || fh <= _mm_cvtss_f32(_mm_setzero_ps())) ? 0 : ((fh >= fifteen) ? 15 : static_cast<int>(fh));
                out[b].row[r].byte[j] = static_cast<std::uint8_t>(cl | (ch << 4));
            }
        }
    }
#else
    (void)w;
    (void)k;
    (void)out;
#endif
}

SONDER_RMOE_TARGET sonder::backends::llamacpp::RoutedMoeFitResult sonder_routed_moe_fit_avx2(
    const float* gate, const float* up, int k,
    sonder::backends::llamacpp::RoutedMoePair* w, int row,
    const float* design, const float* route2, float* scratch) noexcept {
    sonder::backends::llamacpp::RoutedMoeFitResult result{};
#if SONDER_RMOE_HAS_AVX2
    const RoutedMoeConstants& lut = g_routed_moe_constants;
    const int nb = k / 32;
    float* const g = scratch;
    float* const u = g + kRoutedMoeCal;
    float* const target = u + kRoutedMoeCal;
    float* const exact_g = target + kRoutedMoeCal;
    float* const exact_u = exact_g + kRoutedMoeCal;
    float* const basis = exact_u + kRoutedMoeCal;
    for (int t = 0; t < kRoutedMoeCal; ++t) {
        g[t] = 0.0F;
        u[t] = 0.0F;
        exact_g[t] = 0.0F;
        exact_u[t] = 0.0F;
    }
    for (int b = 0; b < nb; ++b) {
        const RoutedMoePair& p = w[b];
        float* const gc = basis + 2 * b * kRoutedMoeCal;
        float* const uc = gc + kRoutedMoeCal;
        const __m256 gs = rmoe_splat(rmoe_f16_decode(p.gd[row]));
        const __m256 us = rmoe_splat(rmoe_f16_decode(p.ud[row]));
        for (int t = 0; t < kRoutedMoeCal; t += 8) {
            __m256 ga = _mm256_setzero_ps();
            __m256 ua = ga;
            __m256 ge = _mm256_loadu_ps(exact_g + t);
            __m256 ue = _mm256_loadu_ps(exact_u + t);
            for (int j = 0; j < 32; ++j) {
                const int i = b * 32 + j;
                const int shift = (j < 16) ? 0 : 4;
                const __m256 x = _mm256_loadu_ps(design + i * kRoutedMoeCal + t);
                const auto& s = p.stripe[(j % 16) / 4];
                const int qg = ((s.g[row][j % 4] >> shift) & 15) - 8;
                const int qu = ((s.u[row][j % 4] >> shift) & 15) - 8;
                ga = _mm256_fmadd_ps(x, rmoe_splat(static_cast<float>(qg)), ga);
                ua = _mm256_fmadd_ps(x, rmoe_splat(static_cast<float>(qu)), ua);
                ge = _mm256_fmadd_ps(x, rmoe_splat(gate[i]), ge);
                ue = _mm256_fmadd_ps(x, rmoe_splat(up[i]), ue);
            }
            _mm256_storeu_ps(gc + t, ga);
            _mm256_storeu_ps(uc + t, ua);
            _mm256_storeu_ps(exact_g + t, ge);
            _mm256_storeu_ps(exact_u + t, ue);
            _mm256_storeu_ps(g + t, _mm256_fmadd_ps(ga, gs, _mm256_loadu_ps(g + t)));
            _mm256_storeu_ps(u + t, _mm256_fmadd_ps(ua, us, _mm256_loadu_ps(u + t)));
        }
    }
    for (int t = 0; t < kRoutedMoeCal; t += 8) {
        _mm256_storeu_ps(target + t, rmoe_product(_mm256_loadu_ps(exact_g + t), _mm256_loadu_ps(exact_u + t)));
    }
    const float* alpha = lut.alpha;
    for (int b = 0; b < nb; ++b) {
        const float* const gc = basis + 2 * b * kRoutedMoeCal;
        const float* const uc = gc + kRoutedMoeCal;
        const float gd = rmoe_f16_decode(w[b].gd[row]);
        const float ud = rmoe_f16_decode(w[b].ud[row]);
        std::uint16_t bestg = w[b].gd[row];
        std::uint16_t bestu = w[b].ud[row];
        float best = 0.0F;
        for (int i = 0; i < 3; ++i) {
            const std::uint16_t sg = rmoe_f16_encode(gd * alpha[i]);
            const __m256 dg = rmoe_splat(rmoe_f16_decode(sg) - gd);
            __m256 phi[kRoutedMoeCal / 8];
            for (int t = 0; t < kRoutedMoeCal; t += 8) {
                const __m256 z = _mm256_fmadd_ps(dg, _mm256_loadu_ps(gc + t), _mm256_loadu_ps(g + t));
                phi[t / 8] = rmoe_product(z, rmoe_splat(lut.one));
            }
            for (int j = 0; j < 3; ++j) {
                const std::uint16_t su = rmoe_f16_encode(ud * alpha[j]);
                const __m256 du = rmoe_splat(rmoe_f16_decode(su) - ud);
                __m256 loss = _mm256_setzero_ps();
                for (int t = 0; t < kRoutedMoeCal; t += 8) {
                    const __m256 v = _mm256_fmadd_ps(du, _mm256_loadu_ps(uc + t), _mm256_loadu_ps(u + t));
                    const __m256 err = _mm256_sub_ps(_mm256_mul_ps(phi[t / 8], v), _mm256_loadu_ps(target + t));
                    loss = _mm256_fmadd_ps(_mm256_mul_ps(err, err), _mm256_loadu_ps(route2 + t), loss);
                }
                const float score = rmoe_hsum(loss);
                if ((i == 0 && j == 0) || score < best) {
                    best = score;
                    bestg = sg;
                    bestu = su;
                }
                if (b == 0 && i == 0 && j == 0) {
                    result.before = static_cast<double>(score);
                }
            }
        }
        result.after = static_cast<double>(best);
        if (bestg != w[b].gd[row] || bestu != w[b].ud[row]) {
            ++result.changed;
            w[b].gd[row] = bestg;
            w[b].ud[row] = bestu;
            const __m256 dg = rmoe_splat(rmoe_f16_decode(bestg) - gd);
            const __m256 du = rmoe_splat(rmoe_f16_decode(bestu) - ud);
            for (int t = 0; t < kRoutedMoeCal; t += 8) {
                _mm256_storeu_ps(g + t, _mm256_fmadd_ps(dg, _mm256_loadu_ps(gc + t), _mm256_loadu_ps(g + t)));
                _mm256_storeu_ps(u + t, _mm256_fmadd_ps(du, _mm256_loadu_ps(uc + t), _mm256_loadu_ps(u + t)));
            }
        }
    }
#else
    (void)gate;
    (void)up;
    (void)k;
    (void)w;
    (void)row;
    (void)design;
    (void)route2;
    (void)scratch;
#endif
    return result;
}

SONDER_RMOE_TARGET sonder::backends::llamacpp::RoutedMoeFitResult sonder_routed_moe_down_fit_avx2(
    const float* rot, sonder::backends::llamacpp::RoutedMoePanel* panel, int row,
    const float* design) noexcept {
    sonder::backends::llamacpp::RoutedMoeFitResult result{};
#if SONDER_RMOE_HAS_AVX2
    __m256 target[kRoutedMoeCal / 8];
    __m256 basis[kRoutedMoeCal / 8];
    __m256 xx = _mm256_setzero_ps();
    __m256 xy = xx;
    for (int t = 0; t < kRoutedMoeCal; t += 8) {
        __m256 y = _mm256_setzero_ps();
        __m256 x = y;
        for (int j = 0; j < 32; ++j) {
            const __m256 h = _mm256_loadu_ps(design + j * kRoutedMoeCal + t);
            const int code = ((panel->row[row].byte[j % 16] >> (j < 16 ? 0 : 4)) & 15) - 8;
            x = _mm256_fmadd_ps(rmoe_splat(static_cast<float>(code)), h, x);
            y = _mm256_fmadd_ps(rmoe_splat(rot[j]), h, y);
        }
        target[t / 8] = y;
        basis[t / 8] = x;
        xx = _mm256_fmadd_ps(x, x, xx);
        xy = _mm256_fmadd_ps(x, y, xy);
    }
    const float den = rmoe_hsum(xx);
    const std::uint16_t old_s = panel->d[row];
    const std::uint16_t opt_s = (den > 0.0F) ? rmoe_f16_encode(rmoe_hsum(xy) / den) : old_s;
    const __m256 d0 = rmoe_splat(rmoe_f16_decode(old_s));
    const __m256 d1 = rmoe_splat(rmoe_f16_decode(opt_s));
    __m256 a = _mm256_setzero_ps();
    __m256 b = a;
    for (int t = 0; t < kRoutedMoeCal / 8; ++t) {
        const __m256 u = _mm256_fmsub_ps(basis[t], d0, target[t]);
        const __m256 v = _mm256_fmsub_ps(basis[t], d1, target[t]);
        a = _mm256_fmadd_ps(u, u, a);
        b = _mm256_fmadd_ps(v, v, b);
    }
    const float before = rmoe_hsum(a);
    const float after = rmoe_hsum(b);
    if ((opt_s & 0x7C00u) != 0x7C00u && after < before) {
        panel->d[row] = opt_s;
        result.before = static_cast<double>(before);
        result.after = static_cast<double>(after);
        result.changed = 1;
        return result;
    }
    result.before = static_cast<double>(before);
    result.after = static_cast<double>(before);
    result.changed = 0;
#else
    (void)rot;
    (void)panel;
    (void)row;
    (void)design;
#endif
    return result;
}

}  // extern "C"
