// Shared C17 tile epilogue. Include after routed_moe_batch.h and immintrin.h.
#pragma once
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
