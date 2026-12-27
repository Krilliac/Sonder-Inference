// Wave 15J. Compile this file as C, without fast math or implicit contraction.
// No dispatch, constants, heap or team ownership in the AVX2 object.
#include "routed_moe_batch.h"
#include <immintrin.h>
#define LEAF static __forceinline

// Same operations, constants and rounding as the original pair epilogue.
LEAF __m256 rmoe_splat(float a) {
    return _mm256_set1_ps(a);
}

LEAF __m256 rmoe_mag(__m256 a) {
    return _mm256_andnot_ps(rmoe_splat(g_routed_moe_constants.sign), a);
}

// Wave-13 lane07 Remez quotient fit on [-0.5, 0.5] (`< 1.06 ULP` across [-150, 0]).
// Preserves gradual underflow below -126 and propagates NaNs.
LEAF __m256 rmoe_exp2neg(__m256 x) {
    const JLut* lut = &g_routed_moe_constants;
    const __m256 low = _mm256_cmp_ps(x, rmoe_splat(lut->low), _CMP_LT_OQ);
    const __m256 a = _mm256_add_ps(x, _mm256_and_ps(low, rmoe_splat(lut->shift)));
    const __m256 n = _mm256_round_ps(a, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 f = _mm256_sub_ps(a, n);
    const __m256 f2 = _mm256_mul_ps(f, f);
    const __m256 p0 = _mm256_fmadd_ps(f, rmoe_splat(lut->c[1]), rmoe_splat(lut->c[0]));
    const __m256 p1 = _mm256_fmadd_ps(f, rmoe_splat(lut->c[3]), rmoe_splat(lut->c[2]));
    const __m256 p2 = _mm256_fmadd_ps(f, rmoe_splat(lut->c[5]), rmoe_splat(lut->c[4]));
    const __m256 poly = _mm256_fmadd_ps(f2, _mm256_fmadd_ps(f2, p2, p1), p0);
    const __m256 p = _mm256_fmadd_ps(f, poly, rmoe_splat(lut->one));
    const __m256i e = _mm256_slli_epi32(
        _mm256_add_epi32(_mm256_cvttps_epi32(n), _mm256_set1_epi32(lut->bias)), 23);
    const __m256 r = _mm256_mul_ps(p, _mm256_castsi256_ps(e));
    return _mm256_mul_ps(r, _mm256_blendv_ps(rmoe_splat(lut->one), rmoe_splat(lut->tiny), low));
}

// Numerically stable SwiGLU: z = max(-150, -|g|*log2(e)), sigmoid(g) = (g>=0 ? 1 : e) / (1 + e).
// NaN in either g or u propagates cleanly.
LEAF __m256 rmoe_product(__m256 g, __m256 u) {
    const JLut* lut = &g_routed_moe_constants;
    const __m256 z = _mm256_max_ps(rmoe_splat(lut->floor_val), _mm256_mul_ps(rmoe_mag(g), rmoe_splat(lut->neg_log2e)));
    const __m256 e = rmoe_exp2neg(z);
    const __m256 s = _mm256_div_ps(
        _mm256_blendv_ps(rmoe_splat(lut->one), e, g),
        _mm256_add_ps(rmoe_splat(lut->one), e));
    return _mm256_mul_ps(_mm256_mul_ps(g, s), u);
}

LEAF __m256 rmoe_fwht8(__m256 v) {
    __m256 s = _mm256_permute_ps(v, 0xB1);
    v = _mm256_blend_ps(_mm256_add_ps(v, s), _mm256_sub_ps(s, v), 0xAA);
    s = _mm256_permute_ps(v, 0x4E);
    v = _mm256_blend_ps(_mm256_add_ps(v, s), _mm256_sub_ps(s, v), 0xCC);
    s = _mm256_permute2f128_ps(v, v, 0x01);
    return _mm256_blend_ps(_mm256_add_ps(v, s), _mm256_sub_ps(s, v), 0xF0);
}

// In-register 4-YMM normalized Walsh-Hadamard transform (Wave-15B lane07 B5).
// Exact natural Sylvester order matching scalar FWHT-32 (`strides 8, 16, 1, 2, 4`).
LEAF void rmoe_fwht32_regs(__m256* v) {
    const __m256 a = v[0], b = v[1], c = v[2], d = v[3];
    const __m256 p = _mm256_add_ps(a, b);
    const __m256 q = _mm256_sub_ps(a, b);
    const __m256 r = _mm256_add_ps(c, d);
    const __m256 s = _mm256_sub_ps(c, d);
    const __m256 norm = rmoe_splat(g_routed_moe_constants.invroot);
    v[0] = _mm256_mul_ps(rmoe_fwht8(_mm256_add_ps(p, r)), norm);
    v[1] = _mm256_mul_ps(rmoe_fwht8(_mm256_add_ps(q, s)), norm);
    v[2] = _mm256_mul_ps(rmoe_fwht8(_mm256_sub_ps(p, r)), norm);
    v[3] = _mm256_mul_ps(rmoe_fwht8(_mm256_sub_ps(q, s)), norm);
}

LEAF float rmoe_absmax_bits(__m256 a, __m256 b,
            __m256 c, __m256 d) {
    // Derive 0x7FFFFFFF from lut->sign (0x80000000) via andnot to avoid pooled __ymm@ COMDATs.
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

LEAF __m256i rmoe_quant_finite8(__m256 v, __m256 inv,
            __m256i exp_mask,
            __m256 v_neg127,
            __m256 v_pos127) {
    const __m256 scaled = _mm256_mul_ps(v, inv);
    const __m256i fin = _mm256_cmpgt_epi32(exp_mask, _mm256_and_si256(_mm256_castps_si256(scaled), exp_mask));
    const __m256 clamped = _mm256_min_ps(_mm256_max_ps(scaled, v_neg127), v_pos127);
    const __m256 safe = _mm256_and_ps(clamped, _mm256_castsi256_ps(fin));
    return _mm256_cvtps_epi32(safe);
}

LEAF void rmoe_quant(__m256 a, __m256 b, __m256 c, __m256 d,
            JQ8* y) {
    const JLut* lut = &g_routed_moe_constants;
    const float scale = rmoe_absmax_bits(a, b, c, d) / lut->qmax;
    y->d = scale;
    // Preserve DAZ/FTZ-off inputs even when 1/scale would overflow.
    if (scale > 0.0F && scale < lut->tiny) {
        const __m256 den = rmoe_splat(scale);
        a = _mm256_div_ps(a, den);
        b = _mm256_div_ps(b, den);
        c = _mm256_div_ps(c, den);
        d = _mm256_div_ps(d, den);
    }
    const __m256 inv = rmoe_splat(scale == 0.0F ? 0.0F : (scale < lut->tiny ? lut->one : (lut->one / scale)));
    const __m256i exp_mask = _mm256_set1_epi32(lut->exp_mask);
    const __m256 v_pos127 = rmoe_splat(lut->qmax);
    const __m256 v_neg127 = _mm256_xor_ps(v_pos127, rmoe_splat(lut->sign));
    const __m256i ab = _mm256_packs_epi32(rmoe_quant_finite8(a, inv, exp_mask, v_neg127, v_pos127),
            rmoe_quant_finite8(b, inv, exp_mask, v_neg127, v_pos127));
    const __m256i cd = _mm256_packs_epi32(rmoe_quant_finite8(c, inv, exp_mask, v_neg127, v_pos127),
            rmoe_quant_finite8(d, inv, exp_mask, v_neg127, v_pos127));
    const __m256i q = _mm256_max_epi8(_mm256_packs_epi16(ab, cd), _mm256_set1_epi32(lut->lower));
    const __m256i order = _mm256_load_si256((const __m256i*)lut->order);
    _mm256_storeu_si256((__m256i*)y->code, _mm256_permutevar8x32_epi32(q, order));
}


// For each nibble dot, sum((w - 8) * x) = sum(w * x) - 8 * sum(x).
// Subtract at int32 precision BEFORE conversion. Even for x=-128 the
// largest unsigned-nibble int16 partial is 16*15*128=30720. No saturation.
void sonder_moe_prepare_j(JInput* dst, const JQ8* x, int blocks) {
    if (!dst || !x || blocks < 1 || blocks > 64) return;
    const __m256i off = _mm256_set1_epi32(g_routed_moe_constants.offset);
    const __m256i ones = _mm256_set1_epi32(g_routed_moe_constants.ones);
    dst->x = x;
    for (int k = 0; k < blocks; ++k) {
        const __m256i q = _mm256_loadu_si256((const __m256i*)x[k].code);
        const __m256i v = _mm256_madd_epi16(_mm256_maddubs_epi16(off, q), ones);
        __m128i z = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        z = _mm_add_epi32(z, _mm_shuffle_epi32(z, 0x4e));
        z = _mm_add_epi32(z, _mm_shuffle_epi32(z, 0xb1));
        dst->correction[k] = _mm_cvtsi128_si32(z);
    }
}

LEAF __m256i dot_stripe(__m256i lo, __m256i hi, const int8_t* x) {
    const __m256i l = _mm256_broadcastd_epi32(_mm_loadu_si32(x));
    const __m256i h = _mm256_broadcastd_epi32(_mm_loadu_si32(x + 16));
    return _mm256_add_epi16(_mm256_maddubs_epi16(lo, l), _mm256_maddubs_epi16(hi, h));
}

LEAF __m256 advance(__m256 acc, __m256i partial, __m256 ds, const JInput* in, int k) {
    const __m256i dots = _mm256_madd_epi16(partial, _mm256_set1_epi32(g_routed_moe_constants.ones));
    const __m256i exact = _mm256_sub_epi32(dots, _mm256_set1_epi32(in->correction[k]));
    const __m256 scales = _mm256_mul_ps(_mm256_set1_ps(in->x[k].d), ds);
    return _mm256_add_ps(acc, _mm256_mul_ps(scales, _mm256_cvtepi32_ps(exact)));
}

// Specialize B at each call site. Consume four gate stripes and then four
// up stripes in the same K step. This bounds live integer sums to B YMMs.
#define MEMBERS(OP) do { OP(0); if (b >= 2) { OP(1); } \
    if (b >= 3) { OP(2); } if (b >= 4) { OP(3); } } while (0)
#define UPDATE(I) s##I = _mm256_add_epi16(s##I, dot_stripe(lo, hi, in[I]->x[k].code + j * 4))
#define STRIPE(F, J) do { \
    const int j = (J); \
    const __m256i raw = _mm256_loadu_si256((const __m256i*)p->stripe[J].F); \
    const __m256i lo = _mm256_and_si256(raw, mask); \
    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask); \
    MEMBERS(UPDATE); \
} while (0)
#define PROJECT(F, STEP) do { \
    __m256i s0 = _mm256_setzero_si256(), s1 = s0, s2 = s0, s3 = s0; \
    STRIPE(F, 0); STRIPE(F, 1); STRIPE(F, 2); STRIPE(F, 3); \
    const __m256 ds = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)p->F##d)); \
    MEMBERS(STEP); \
} while (0)
#define GATE(I) g##I = advance(g##I, s##I, ds, in[I], k)
#define UP(I) u##I = advance(u##I, s##I, ds, in[I], k)
#define PRODUCT(I) values[I][r] = rmoe_product(g##I, u##I)
LEAF void pair_tile(int b, const JPair* w, const JInput* const* in, int blocks,
                    JQ8* const* out, int had32) {
    __m256 values[4][4];
    const __m256i mask = _mm256_set1_epi32(g_routed_moe_constants.mask);
    for (int r = 0; r < 4; ++r) {
        __m256 g0 = _mm256_setzero_ps(), g1 = g0, g2 = g0, g3 = g0;
        __m256 u0 = g0, u1 = g0, u2 = g0, u3 = g0;
        for (int k = 0; k < blocks; ++k) {
            const JPair* p = w + r * blocks + k;
            PROJECT(g, GATE);
            PROJECT(u, UP);
        }
        MEMBERS(PRODUCT);
    }
    for (int i = 0; i < b; ++i) {
        __m256* v = values[i];
        if (had32) rmoe_fwht32_regs(v);
        rmoe_quant(v[0], v[1], v[2], v[3], out[i]);
    }
}
#undef UPDATE
#undef STRIPE
#undef PROJECT
#undef GATE
#undef UP
#undef PRODUCT

void sonder_moe_pair_j(int batch, const JPair* w, const JInput* const* in,
                       int blocks, JQ8* const* out, int had32) {
    if (!w || !in || !out || blocks < 1 || blocks > 64) return;
    switch (batch) {
    case 1: pair_tile(1, w, in, blocks, out, had32); break;
    case 2: pair_tile(2, w, in, blocks, out, had32); break;
    case 3: pair_tile(3, w, in, blocks, out, had32); break;
    case 4: pair_tile(4, w, in, blocks, out, had32); break;
    default: break;
    }
}

// C version of the Wave 21 panel consumer. Both bases use the same
// panel layout. Only the pair epilogue needs to know about Had32.
LEAF __m256i unpack_row(const uint8_t* q) {
    const __m128i packed = _mm_loadu_si128((const __m128i*)q);
    const __m256i bytes = _mm256_set_m128i(_mm_srli_epi16(packed, 4), packed);
    return _mm256_sub_epi8(_mm256_and_si256(bytes, _mm256_set1_epi32(g_routed_moe_constants.mask)),
                           _mm256_set1_epi32(g_routed_moe_constants.offset));
}
LEAF __m256i dot_row(__m256i w, __m256i q, __m256i a) {
    return _mm256_madd_epi16(_mm256_maddubs_epi16(a, _mm256_sign_epi8(w, q)),
                             _mm256_set1_epi32(g_routed_moe_constants.ones));
}
LEAF __m256i four(__m256i a, __m256i b, __m256i c, __m256i d) {
    return _mm256_hadd_epi32(_mm256_hadd_epi32(a, b), _mm256_hadd_epi32(c, d));
}
#define ROW(I) dot_row(w##I, q, a)
#define DOWN(I) do { \
    const __m256i q = _mm256_loadu_si256((const __m256i*)in[I][k].code); \
    const __m256i a = _mm256_abs_epi8(q); \
    const __m256i f = four(ROW(0), ROW(1), ROW(2), ROW(3)); \
    const __m256i h = four(ROW(4), ROW(5), ROW(6), ROW(7)); \
    const __m256i lo = _mm256_permute2x128_si256(f, h, 0x20); \
    const __m256i hi = _mm256_permute2x128_si256(f, h, 0x31); \
    const __m256 dot = _mm256_cvtepi32_ps(_mm256_add_epi32(lo, hi)); \
    const __m256 scale = _mm256_mul_ps(_mm256_set1_ps(in[I][k].d), ds); \
    acc##I = _mm256_add_ps(acc##I, _mm256_mul_ps(scale, dot)); \
} while (0)
#define STORE(I) _mm256_storeu_ps(out[I] + (size_t)r * 8, _mm256_mul_ps(_mm256_set1_ps(route[I]), acc##I))
LEAF void down_panels(int b, const JPanel* w, const JQ8* const* in, int blocks,
                      int panels, const float* route, float* const* out) {
    for (int r = 0; r < panels; ++r) {
        __m256 acc0 = _mm256_setzero_ps(), acc1 = acc0, acc2 = acc0, acc3 = acc0;
        for (int k = 0; k < blocks; ++k) {
            const JPanel* p = w + (size_t)r * blocks + k;
            const __m256 ds = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)p->d));
            const __m256i w0 = unpack_row(p->row[0].byte), w1 = unpack_row(p->row[1].byte);
            const __m256i w2 = unpack_row(p->row[2].byte), w3 = unpack_row(p->row[3].byte);
            const __m256i w4 = unpack_row(p->row[4].byte), w5 = unpack_row(p->row[5].byte);
            const __m256i w6 = unpack_row(p->row[6].byte), w7 = unpack_row(p->row[7].byte);
            MEMBERS(DOWN);
        }
        MEMBERS(STORE);
    }
}
#undef ROW
#undef DOWN
#undef STORE
#undef MEMBERS

void sonder_moe_down_j(int batch, const JPanel* w, const JQ8* const* in,
                       int blocks, int panels, const float* route, float* const* out) {
    if (!w || !in || !out || !route || blocks <= 0 || panels <= 0) return;
    switch (batch) {
    case 1: down_panels(1, w, in, blocks, panels, route, out); break;
    case 2: down_panels(2, w, in, blocks, panels, route, out); break;
    case 3: down_panels(3, w, in, blocks, panels, route, out); break;
    case 4: down_panels(4, w, in, blocks, panels, route, out); break;
    default: break;
    }
}
#undef LEAF
