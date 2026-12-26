// Strictly isolated AVX2 + FMA translation unit for native C++ `CplmSidecar`.
// Includes ONLY `cplm_sidecar_avx2_internal.hpp`, `<cstring>`, and `<immintrin.h>`
// so MSVC `/arch:AVX2` never emits `_Avx2WmemEnabledWeakValue = 1` or VEX-encoded stdlib COMDATs.
#include "cplm_sidecar_avx2_internal.hpp"

#include <cstring>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86)) && !defined(_M_ARM64) && !defined(_M_ARM64EC)
#include <immintrin.h>
#include <intrin.h>
#define SONDER_CPLM_HAS_AVX2 1
#define SONDER_CPLM_AVX2_TARGET
#define SONDER_CPLM_AVX2_F16C_TARGET
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
#include <immintrin.h>
#define SONDER_CPLM_HAS_AVX2 1
#define SONDER_CPLM_AVX2_TARGET __attribute__((target("avx2,fma")))
#define SONDER_CPLM_AVX2_F16C_TARGET __attribute__((target("avx2,fma,f16c")))
#else
#define SONDER_CPLM_HAS_AVX2 0
#define SONDER_CPLM_AVX2_TARGET
#define SONDER_CPLM_AVX2_F16C_TARGET
#endif

namespace sonder::backends::llamacpp::detail {

namespace {

[[nodiscard]] inline float BitsToFloatCplm(std::uint32_t u) noexcept {
    float f = 0.0F;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

[[nodiscard]] inline std::uint32_t FloatToBitsCplm(float f) noexcept {
    std::uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

[[nodiscard]] inline bool IsFiniteCplm(float f) noexcept {
    return (FloatToBitsCplm(f) & 0x7F800000u) != 0x7F800000u;
}

[[nodiscard]] inline float NegInfCplm() noexcept {
    return g_cplm_exp.neg_inf;
}

#if SONDER_CPLM_HAS_AVX2

SONDER_CPLM_AVX2_TARGET inline float HSum256(__m256 v) noexcept {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, sh);
    sh = _mm_movehl_ps(s, s);
    s = _mm_add_ss(s, sh);
    return _mm_cvtss_f32(s);
}

// Fast 8-lane Remez `exp2(f)` (`< 1.06 ULP`, Wave-13 Lane 07 `math07.hpp`, degree-5 quotient fit on [-0.5, 0.5]).
SONDER_CPLM_AVX2_TARGET inline __m256 Avx2CplmExp2Normal8(__m256 x) noexcept {
    const __m256 one = _mm256_set1_ps(g_cplm_q8_proj_constants.q_one);
    const __m256 n = _mm256_round_ps(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 f = _mm256_sub_ps(x, n);
    const __m256 f2 = _mm256_mul_ps(f, f);
    const __m256 p0 = _mm256_fmadd_ps(f, _mm256_set1_ps(g_cplm_exp.poly[0]), _mm256_set1_ps(g_cplm_exp.poly[1]));
    const __m256 p1 = _mm256_fmadd_ps(f, _mm256_set1_ps(g_cplm_exp.poly[2]), _mm256_set1_ps(g_cplm_exp.poly[3]));
    const __m256 p2 = _mm256_fmadd_ps(f, _mm256_set1_ps(g_cplm_exp.poly[4]), _mm256_set1_ps(g_cplm_exp.poly[5]));
    const __m256 poly = _mm256_fmadd_ps(f2, _mm256_fmadd_ps(f2, p2, p1), p0);
    const __m256 p = _mm256_fmadd_ps(f, poly, one);
    const __m256i scale = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvttps_epi32(n), _mm256_set1_epi32(g_cplm_exp.bias)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(scale));
}

// Fast 8-lane Remez exp(x) for non-positive softmax deltas (`d <= 0`, clamped at `-126/log2(e)`).
// Matches Wave-13 Lane 07 `ex(d)` with gradual underflow support for extreme negative deltas.
SONDER_CPLM_AVX2_TARGET inline __m256 Avx2CplmExpPs(__m256 x) noexcept {
    const __m256 v_log2e = _mm256_set1_ps(g_cplm_exp.log2e);
    const __m256 lx = _mm256_mul_ps(x, v_log2e);
    const __m256 in = _mm256_and_ps(_mm256_cmp_ps(lx, _mm256_set1_ps(g_cplm_exp.min_log2), _CMP_GE_OQ),
                                    _mm256_cmp_ps(lx, _mm256_set1_ps(g_cplm_q8_proj_constants.q_max), _CMP_LE_OQ));
    if (_mm256_movemask_ps(in) == 255) {
        return Avx2CplmExp2Normal8(lx);
    }
    const __m256 clamped = _mm256_max_ps(_mm256_set1_ps(g_cplm_exp.denorm_floor), _mm256_min_ps(lx, _mm256_set1_ps(g_cplm_q8_proj_constants.q_max)));
    const __m256 low = _mm256_cmp_ps(clamped, _mm256_set1_ps(g_cplm_exp.min_log2), _CMP_LT_OQ);
    const __m256 a = _mm256_blendv_ps(clamped, _mm256_add_ps(clamped, _mm256_set1_ps(g_cplm_exp.max_log2)), low);
    __m256 y = Avx2CplmExp2Normal8(a);
    y = _mm256_blendv_ps(y, _mm256_mul_ps(y, _mm256_set1_ps(g_cplm_q8_proj_constants.q_min)), low);
    y = _mm256_blendv_ps(y, _mm256_setzero_ps(), _mm256_cmp_ps(lx, _mm256_set1_ps(g_cplm_exp.denorm_floor), _CMP_LE_OQ));
    return y;
}

SONDER_CPLM_AVX2_TARGET inline float HMax256(__m256 v) noexcept {
    __m128 a = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    a = _mm_max_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_max_ss(a, _mm_shuffle_ps(a, a, 0x55)));
}

#endif  // SONDER_CPLM_HAS_AVX2

}  // namespace

SONDER_CPLM_AVX2_TARGET float Avx2CplmDot(const float* a, const float* b, std::size_t dim) noexcept {
#if SONDER_CPLM_HAS_AVX2
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 16 <= dim; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    for (; i + 8 <= dim; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    float sum = HSum256(_mm256_add_ps(acc0, acc1));
    for (; i < dim; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
#else
    float sum = 0.0F;
    for (std::size_t i = 0; i < dim; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
#endif
}

SONDER_CPLM_AVX2_TARGET void Avx2CplmMatVec(const float* w, const float* x, std::size_t rows, std::size_t cols,
                                            float* out) noexcept {
#if SONDER_CPLM_HAS_AVX2
    std::size_t r = 0;
    for (; r + 4 <= rows; r += 4) {
        const float* w0 = w + (r + 0) * cols;
        const float* w1 = w + (r + 1) * cols;
        const float* w2 = w + (r + 2) * cols;
        const float* w3 = w + (r + 3) * cols;
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        std::size_t c = 0;
        for (; c + 8 <= cols; c += 8) {
            const __m256 xv = _mm256_loadu_ps(x + c);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + c), xv, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + c), xv, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + c), xv, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + c), xv, a3);
        }
        float s0 = HSum256(a0);
        float s1 = HSum256(a1);
        float s2 = HSum256(a2);
        float s3 = HSum256(a3);
        for (; c < cols; ++c) {
            const float xv = x[c];
            s0 += w0[c] * xv;
            s1 += w1[c] * xv;
            s2 += w2[c] * xv;
            s3 += w3[c] * xv;
        }
        out[r + 0] = s0;
        out[r + 1] = s1;
        out[r + 2] = s2;
        out[r + 3] = s3;
    }
    for (; r < rows; ++r) {
        out[r] = Avx2CplmDot(w + r * cols, x, cols);
    }
#else
    for (std::size_t r = 0; r < rows; ++r) {
        out[r] = Avx2CplmDot(w + r * cols, x, cols);
    }
#endif
}

SONDER_CPLM_AVX2_TARGET void Avx2CplmPointerDots(const float* q, const float* keys, std::size_t n_keys,
                                                 std::size_t dim, float scale, float* out_scores) noexcept {
#if SONDER_CPLM_HAS_AVX2
    std::size_t j = 0;
    for (; j + 4 <= n_keys; j += 4) {
        const float* k0 = keys + (j + 0) * dim;
        const float* k1 = keys + (j + 1) * dim;
        const float* k2 = keys + (j + 2) * dim;
        const float* k3 = keys + (j + 3) * dim;
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        std::size_t d = 0;
        for (; d + 8 <= dim; d += 8) {
            const __m256 qv = _mm256_loadu_ps(q + d);
            a0 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k0 + d), a0);
            a1 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k1 + d), a1);
            a2 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k2 + d), a2);
            a3 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k3 + d), a3);
        }
        float s0 = HSum256(a0);
        float s1 = HSum256(a1);
        float s2 = HSum256(a2);
        float s3 = HSum256(a3);
        for (; d < dim; ++d) {
            const float qv = q[d];
            s0 += qv * k0[d];
            s1 += qv * k1[d];
            s2 += qv * k2[d];
            s3 += qv * k3[d];
        }
        out_scores[j + 0] = s0 * scale;
        out_scores[j + 1] = s1 * scale;
        out_scores[j + 2] = s2 * scale;
        out_scores[j + 3] = s3 * scale;
    }
    for (; j < n_keys; ++j) {
        out_scores[j] = Avx2CplmDot(q, keys + j * dim, dim) * scale;
    }
#else
    for (std::size_t j = 0; j < n_keys; ++j) {
        out_scores[j] = Avx2CplmDot(q, keys + j * dim, dim) * scale;
    }
#endif
}

SONDER_CPLM_AVX2_TARGET CplmVocabStatsRaw Avx2CplmVocabStats(const float* logits, std::size_t vocab_size,
                                                             const std::uint32_t* seen_gen,
                                                             std::uint32_t cur_gen) noexcept {
    CplmVocabStatsRaw out{};
    const float neg_inf = NegInfCplm();
    out.top1 = neg_inf;
    out.top2 = neg_inf;
    out.top1_idx = 0;
    out.unseen_max = neg_inf;

    if (vocab_size == 0) {
        return out;
    }

    // Pass 1: exact top1, top2, top1_idx, and (if requested) unseen_max.
    float top1 = neg_inf;
    float top2 = neg_inf;
    std::int32_t top1_idx = 0;
    float unseen_max = neg_inf;
    int has_finite = 0;
    int has_unseen = 0;

    for (std::size_t v = 0; v < vocab_size; ++v) {
        const float z = logits[v];
        if (!IsFiniteCplm(z)) {
            continue;
        }
        has_finite = 1;
        if (z > top1) {
            top2 = top1;
            top1 = z;
            top1_idx = static_cast<std::int32_t>(v);
        } else if (z > top2) {
            top2 = z;
        }
        if (seen_gen != nullptr && seen_gen[v] != cur_gen) {
            if (!has_unseen || z > unseen_max) {
                unseen_max = z;
                has_unseen = 1;
            }
        }
    }

    out.top1 = top1;
    out.top2 = (vocab_size >= 2) ? top2 : top1;
    out.top1_idx = top1_idx;
    out.unseen_max = unseen_max;
    out.has_finite = has_finite;
    out.has_unseen = has_unseen;

    if (!has_finite) {
        return out;
    }

#if SONDER_CPLM_HAS_AVX2
    const __m256 v_top1 = _mm256_set1_ps(top1);
    const __m256 v_clamp = _mm256_set1_ps(g_cplm_exp.clamp);
    const __m256 v_zero = _mm256_setzero_ps();
    __m256 v_s = _mm256_setzero_ps();
    __m256 v_t = _mm256_setzero_ps();

    std::size_t v = 0;
    for (; v + 8 <= vocab_size; v += 8) {
        const __m256 z = _mm256_loadu_ps(logits + v);
        // Check finiteness per lane: (z - z) == 0 is true iff finite.
        const __m256 fin_mask = _mm256_cmp_ps(_mm256_sub_ps(z, z), v_zero, _CMP_EQ_OQ);
        const __m256 d_raw = _mm256_sub_ps(z, v_top1);
        const __m256 d = _mm256_max_ps(d_raw, v_clamp);
        const __m256 e_raw = Avx2CplmExpPs(d);
        const __m256 e = _mm256_and_ps(e_raw, fin_mask);
        v_s = _mm256_add_ps(v_s, e);
        v_t = _mm256_fnmadd_ps(_mm256_and_ps(d, fin_mask), e, v_t);
    }
    float s = HSum256(v_s);
    float t = HSum256(v_t);
    for (; v < vocab_size; ++v) {
        const float z = logits[v];
        if (!IsFiniteCplm(z)) continue;
        float d = z - top1;
        if (d < g_cplm_exp.clamp) d = g_cplm_exp.clamp;
        __m256 ev = Avx2CplmExpPs(_mm256_set1_ps(d));
        const float e = _mm_cvtss_f32(_mm256_castps256_ps128(ev));
        s += e;
        t -= d * e;
    }

    float s_unseen = 0.0F;
    if (seen_gen != nullptr && has_unseen) {
        const __m256 v_umax = _mm256_set1_ps(unseen_max);
        const __m256i v_cur_gen = _mm256_set1_epi32(static_cast<int>(cur_gen));
        __m256 v_su = _mm256_setzero_ps();
        std::size_t vu = 0;
        for (; vu + 8 <= vocab_size; vu += 8) {
            const __m256 z = _mm256_loadu_ps(logits + vu);
            const __m256 fin_mask = _mm256_cmp_ps(_mm256_sub_ps(z, z), v_zero, _CMP_EQ_OQ);
            const __m256i g = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(seen_gen + vu));
            const __m256 is_seen = _mm256_castsi256_ps(_mm256_cmpeq_epi32(g, v_cur_gen));
            const __m256 keep = _mm256_andnot_ps(is_seen, fin_mask);
            const __m256 d = _mm256_max_ps(_mm256_sub_ps(z, v_umax), v_clamp);
            const __m256 e = _mm256_and_ps(Avx2CplmExpPs(d), keep);
            v_su = _mm256_add_ps(v_su, e);
        }
        s_unseen = HSum256(v_su);
        for (; vu < vocab_size; ++vu) {
            if (seen_gen[vu] == cur_gen) continue;
            const float z = logits[vu];
            if (!IsFiniteCplm(z)) continue;
            float d = z - unseen_max;
            if (d < g_cplm_exp.clamp) d = g_cplm_exp.clamp;
            __m256 ev = Avx2CplmExpPs(_mm256_set1_ps(d));
            s_unseen += _mm_cvtss_f32(_mm256_castps256_ps128(ev));
        }
    }
    out.sum_exp = s;
    out.sum_neg_d_exp = t;
    out.unseen_sum_exp = s_unseen;
#else
    // Pure scalar fallback (exact bit formula; uses no stdlib <cmath> headers by doing a simple Cody-Waite exp).
    auto scalar_exp = [](float x) noexcept -> float {
        if (x < -103.972084F) return 0.0F;
        if (x > 88.3762626647949F) return BitsToFloatCplm(0x7F800000u);
        const float log2e = 1.4426950408889634F;
        float k_f = static_cast<float>(static_cast<int>(x * log2e + (x >= 0.0F ? 0.5F : -0.5F)));
        float r = x - k_f * 0.693359375F - k_f * (-2.12194440e-4F);
        float y = 1.9875691500e-4F;
        y = y * r + 1.3981999507e-3F;
        y = y * r + 8.3334519073e-3F;
        y = y * r + 4.1665795894e-2F;
        y = y * r + 1.6666665459e-1F;
        y = y * r + 5.0000001201e-1F;
        y = y * r * r + r + 1.0F;
        int ki = static_cast<int>(k_f);
        int k1 = ki >> 1;
        int k2 = ki - k1;
        float p1 = BitsToFloatCplm(static_cast<std::uint32_t>((k1 + 127) << 23));
        float p2 = BitsToFloatCplm(static_cast<std::uint32_t>((k2 + 127) << 23));
        return y * p1 * p2;
    };
    float s = 0.0F;
    float t = 0.0F;
    float s_unseen = 0.0F;
    for (std::size_t v = 0; v < vocab_size; ++v) {
        const float z = logits[v];
        if (!IsFiniteCplm(z)) continue;
        float d = z - top1;
        if (d < g_cplm_exp.clamp) d = g_cplm_exp.clamp;
        float e = scalar_exp(d);
        s += e;
        t -= d * e;
        if (seen_gen != nullptr && has_unseen && seen_gen[v] != cur_gen) {
            float du = z - unseen_max;
            if (du < -120.0F) du = -120.0F;
            s_unseen += scalar_exp(du);
        }
    }
    out.sum_exp = s;
    out.sum_neg_d_exp = t;
    out.unseen_sum_exp = s_unseen;
#endif
    return out;
}

SONDER_CPLM_AVX2_TARGET void Avx2CplmFillBaseLogProbs(const float* logits, std::size_t vocab_size,
                                                      float base_offset, float* out_lp) noexcept {
#if SONDER_CPLM_HAS_AVX2
    const __m256 v_off = _mm256_set1_ps(base_offset);
    std::size_t v = 0;
    for (; v + 8 <= vocab_size; v += 8) {
        _mm256_storeu_ps(out_lp + v, _mm256_add_ps(_mm256_loadu_ps(logits + v), v_off));
    }
    for (; v < vocab_size; ++v) {
        out_lp[v] = logits[v] + base_offset;
    }
#else
    for (std::size_t v = 0; v < vocab_size; ++v) {
        out_lp[v] = logits[v] + base_offset;
    }
#endif
}

SONDER_CPLM_AVX2_TARGET void Avx2CplmAddCenteredPrior(const float* src_logits, std::size_t vocab_size,
                                                      float centering_bias, float prior_scale,
                                                      const float* unigram_prior, const float* lm_delta_bias,
                                                      float* dst_logits) noexcept {
#if SONDER_CPLM_HAS_AVX2
    const __m256 v_cb = _mm256_set1_ps(centering_bias);
    const __m256 v_ps = _mm256_set1_ps(prior_scale);
    std::size_t v = 0;
    for (; v + 8 <= vocab_size; v += 8) {
        __m256 z = _mm256_add_ps(_mm256_loadu_ps(src_logits + v), v_cb);
        z = _mm256_fmadd_ps(v_ps, _mm256_loadu_ps(unigram_prior + v), z);
        z = _mm256_add_ps(z, _mm256_loadu_ps(lm_delta_bias + v));
        _mm256_storeu_ps(dst_logits + v, z);
    }
    for (; v < vocab_size; ++v) {
        dst_logits[v] = src_logits[v] + centering_bias + prior_scale * unigram_prior[v] + lm_delta_bias[v];
    }
#else
    for (std::size_t v = 0; v < vocab_size; ++v) {
        dst_logits[v] = src_logits[v] + centering_bias + prior_scale * unigram_prior[v] + lm_delta_bias[v];
    }
#endif
}

SONDER_CPLM_AVX2_TARGET void Avx2CplmApplySupportTilt(float* lp, std::size_t vocab_size,
                                                      const std::uint32_t* seen_gen, std::uint32_t cur_gen,
                                                      float delta, float log_z) noexcept {
#if SONDER_CPLM_HAS_AVX2
    const __m256 v_delta = _mm256_set1_ps(delta);
    const __m256 v_lz = _mm256_set1_ps(log_z);
    const __m256i v_cur = _mm256_set1_epi32(static_cast<int>(cur_gen));
    std::size_t v = 0;
    for (; v + 8 <= vocab_size; v += 8) {
        const __m256 cur = _mm256_loadu_ps(lp + v);
        const __m256i g = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(seen_gen + v));
        const __m256 is_seen = _mm256_castsi256_ps(_mm256_cmpeq_epi32(g, v_cur));
        const __m256 add_d = _mm256_andnot_ps(is_seen, v_delta);
        _mm256_storeu_ps(lp + v, _mm256_sub_ps(_mm256_add_ps(cur, add_d), v_lz));
    }
    for (; v < vocab_size; ++v) {
        const float add_d = (seen_gen[v] == cur_gen) ? 0.0F : delta;
        lp[v] = (lp[v] + add_d) - log_z;
    }
#else
    for (std::size_t v = 0; v < vocab_size; ++v) {
        const float add_d = (seen_gen[v] == cur_gen) ? 0.0F : delta;
        lp[v] = (lp[v] + add_d) - log_z;
    }
#endif
}

SONDER_CPLM_AVX2_TARGET void Avx2CplmAddToUnseen(float* lp, std::size_t vocab_size,
                                                  const std::uint32_t* seen_gen, std::uint32_t cur_gen,
                                                  float add_unseen) noexcept {
#if SONDER_CPLM_HAS_AVX2
    const __m256 v_add = _mm256_set1_ps(add_unseen);
    const __m256i v_cur = _mm256_set1_epi32(static_cast<int>(cur_gen));
    std::size_t v = 0;
    for (; v + 8 <= vocab_size; v += 8) {
        const __m256 cur = _mm256_loadu_ps(lp + v);
        const __m256i g = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(seen_gen + v));
        const __m256 is_seen = _mm256_castsi256_ps(_mm256_cmpeq_epi32(g, v_cur));
        const __m256 add_m = _mm256_andnot_ps(is_seen, v_add);
        _mm256_storeu_ps(lp + v, _mm256_add_ps(cur, add_m));
    }
    for (; v < vocab_size; ++v) {
        if (seen_gen[v] != cur_gen) {
            lp[v] += add_unseen;
        }
    }
#else
    for (std::size_t v = 0; v < vocab_size; ++v) {
        if (seen_gen[v] != cur_gen) {
            lp[v] += add_unseen;
        }
    }
#endif
}

SONDER_CPLM_AVX2_TARGET bool Avx2CplmCsrFindU16(const std::uint16_t* keys, std::size_t rows,
                                                 std::size_t lo, std::size_t hi, std::uint16_t query,
                                                 std::size_t* out_row) noexcept {
    if (keys == nullptr || out_row == nullptr || lo >= hi || hi > rows || (hi - lo) > 32u) {
        return false;
    }
    if (rows < 16u) {
        for (std::size_t i = lo; i < hi; ++i) {
            if (keys[i] == query) {
                *out_row = i;
                return true;
            }
        }
        return false;
    }
#if SONDER_CPLM_HAS_AVX2
    const __m256i q = _mm256_set1_epi16(static_cast<short>(query));
    for (std::size_t start = lo; start < hi;) {
        const std::size_t count = ((hi - start) < 16u) ? (hi - start) : 16u;
        // Anchor the 32-byte load inside [0, rows) so short leading/trailing buckets never read OOB.
        const std::size_t anchor = (start < rows - 16u) ? start : (rows - 16u);
        const std::size_t skip = start - anchor;
        const __m256i data = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(keys + anchor));
        const std::uint32_t equal = static_cast<std::uint32_t>(
            _mm256_movemask_epi8(_mm256_cmpeq_epi16(data, q)));
        const std::uint32_t valid = static_cast<std::uint32_t>(
            ((std::uint64_t{1} << (count * 2u)) - 1u) << (skip * 2u));
        const std::uint32_t mask = equal & valid;
        if (mask != 0u) {
#if defined(_MSC_VER)
            unsigned long bit = 0ul;
            (void)_BitScanForward(&bit, static_cast<unsigned long>(mask));
            *out_row = anchor + static_cast<std::size_t>(bit / 2ul);
#elif defined(__GNUC__) || defined(__clang__)
            *out_row = anchor + static_cast<std::size_t>(static_cast<unsigned int>(__builtin_ctz(mask)) / 2u);
#else
            std::uint32_t bits = mask;
            std::size_t bit = 0u;
            while ((bits & 1u) == 0u) {
                bits >>= 1u;
                ++bit;
            }
            *out_row = anchor + bit / 2u;
#endif
            return true;
        }
        start += count;
    }
    return false;
#else
    for (std::size_t i = lo; i < hi; ++i) {
        if (keys[i] == query) {
            *out_row = i;
            return true;
        }
    }
    return false;
#endif
}

#if SONDER_CPLM_HAS_AVX2

namespace {

SONDER_CPLM_AVX2_TARGET inline __m256 CplmSafeReciprocal(float d) noexcept {
    const __m256 scale = _mm256_set1_ps(d);
    const __m256 abs_scale = _mm256_andnot_ps(_mm256_set1_ps(g_cplm_exp.neg_zero), scale);
    const __m256 tiny = _mm256_cmp_ps(abs_scale, _mm256_set1_ps(g_cplm_q8_proj_constants.q_min), _CMP_LT_OQ);
    const __m256 denom = _mm256_blendv_ps(scale, _mm256_set1_ps(g_cplm_q8_proj_constants.q_one), tiny);
    return _mm256_andnot_ps(tiny, _mm256_div_ps(_mm256_set1_ps(g_cplm_q8_proj_constants.q_one), denom));
}

SONDER_CPLM_AVX2_TARGET inline __m256i CplmQuant8Codes(__m256 x, __m256 inv) noexcept {
    const __m256 r = _mm256_min_ps(_mm256_set1_ps(g_cplm_q8_proj_constants.q_max),
                                   _mm256_max_ps(_mm256_set1_ps(g_cplm_q8_proj_constants.q_neg_max), _mm256_mul_ps(x, inv)));
    return _mm256_cvttps_epi32(_mm256_round_ps(r, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
}

SONDER_CPLM_AVX2_TARGET inline int CplmInt8Dot32(__m256i a, __m256i b) noexcept {
    // VPSIGNB computes |a| (unsigned uint8 in [0, 127]) and sign(a) * b (signed int8 in [-127, 127]).
    // Max pair sum magnitude is 2 * 127^2 = 32258 < 32767 (strictly overflow-free in int16/int32).
    const __m256i pairs = _mm256_maddubs_epi16(_mm256_sign_epi8(a, a), _mm256_sign_epi8(b, a));
    const __m256i quads = _mm256_madd_epi16(pairs, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(g_cplm_q8_proj_constants.q_ones)));
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(quads), _mm256_extracti128_si256(quads, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    return _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1)));
}

}  // namespace

#endif  // SONDER_CPLM_HAS_AVX2

SONDER_CPLM_AVX2_TARGET void Avx2CplmPackQ8_0(const float* src, std::size_t num_blocks32,
                                              CplmPointerBlockQ8_0* dst) noexcept {
    if (src == nullptr || dst == nullptr) {
        return;
    }
#if SONDER_CPLM_HAS_AVX2
    const __m256i abs_mask = _mm256_set1_epi32(g_cplm_q8_proj_constants.abs_mask);
    const __m256i order = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(g_cplm_q8_proj_constants.q_perm));
    for (std::size_t b = 0; b < num_blocks32; ++b) {
        const float* x = src + b * 32u;
        const __m256 v0 = _mm256_loadu_ps(x + 0u);
        const __m256 v1 = _mm256_loadu_ps(x + 8u);
        const __m256 v2 = _mm256_loadu_ps(x + 16u);
        const __m256 v3 = _mm256_loadu_ps(x + 24u);

        // Sign-stripped IEEE-754 bits are strictly monotonic as signed int32:
        // finite <= 0x7F7FFFFF, +/-Inf == 0x7F800000, NaN >= 0x7F800001.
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
            dst[b].d = BitsToFloatCplm(g_cplm_exp.qnan_bits);
            std::memset(dst[b].qs, 0, sizeof(dst[b].qs));
            continue;
        }
        const float d = BitsToFloatCplm(max_bits) / g_cplm_q8_proj_constants.q_max;
        const __m256 inv = CplmSafeReciprocal(d);
        const __m256i ab = _mm256_packs_epi32(CplmQuant8Codes(v0, inv), CplmQuant8Codes(v1, inv));
        const __m256i ce = _mm256_packs_epi32(CplmQuant8Codes(v2, inv), CplmQuant8Codes(v3, inv));
        const __m256i packed = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(ab, ce), order);
        dst[b].d = d;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst[b].qs), packed);
    }
#else
    for (std::size_t b = 0; b < num_blocks32; ++b) {
        const float* x = src + b * 32u;
        float amax = 0.0F;
        bool nonfinite = false;
        for (std::size_t i = 0; i < 32u; ++i) {
            if (!IsFiniteCplm(x[i])) {
                nonfinite = true;
                break;
            }
            const float ax = x[i] < 0.0F ? -x[i] : x[i];
            if (ax > amax) amax = ax;
        }
        if (nonfinite) {
            dst[b].d = BitsToFloatCplm(0x7FC00000u);
            std::memset(dst[b].qs, 0, sizeof(dst[b].qs));
            continue;
        }
        const float d = amax / 127.0F;
        const float inv = (d >= 1.17549435e-38F) ? (1.0F / d) : 0.0F;
        dst[b].d = d;
        for (std::size_t i = 0; i < 32u; ++i) {
            float r = x[i] * inv;
            if (r > 127.0F) r = 127.0F;
            if (r < -127.0F) r = -127.0F;
            // Round to nearest even (matching _MM_FROUND_TO_NEAREST_INT).
            const float floor_v = static_cast<float>(static_cast<int>(r));
            const float diff = r - floor_v;
            int q = static_cast<int>(floor_v);
            if (diff > 0.5F) {
                ++q;
            } else if (diff == 0.5F && (q & 1) != 0) {
                ++q;
            } else if (diff < -0.5F) {
                --q;
            } else if (diff == -0.5F && (q & 1) != 0) {
                --q;
            }
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            dst[b].qs[i] = static_cast<std::int8_t>(q);
        }
    }
#endif
}

SONDER_CPLM_AVX2_TARGET float Avx2CplmDotQ8_0(const CplmPointerBlockQ8_0* a, const CplmPointerBlockQ8_0* b,
                                              std::size_t num_blocks32) noexcept {
    if (a == nullptr || b == nullptr) {
        return 0.0F;
    }
#if SONDER_CPLM_HAS_AVX2
    float sum = 0.0F;
    for (std::size_t i = 0; i < num_blocks32; ++i) {
        const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[i].qs));
        const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b[i].qs));
        sum += static_cast<float>(CplmInt8Dot32(va, vb)) * (a[i].d * b[i].d);
    }
    return sum;
#else
    float sum = 0.0F;
    for (std::size_t i = 0; i < num_blocks32; ++i) {
        int acc = 0;
        for (std::size_t j = 0; j < 32u; ++j) {
            acc += static_cast<int>(a[i].qs[j]) * static_cast<int>(b[i].qs[j]);
        }
        sum += static_cast<float>(acc) * (a[i].d * b[i].d);
    }
    return sum;
#endif
}

SONDER_CPLM_AVX2_TARGET void Avx2CplmPointerDotsQ8_0(const CplmPointerBlockQ8_0* q_blocks,
                                                     const CplmPointerBlockQ8_0* keys, std::size_t n_keys,
                                                     std::size_t num_blocks32, float scale,
                                                     float* out_scores) noexcept {
    if (q_blocks == nullptr || keys == nullptr || out_scores == nullptr || n_keys == 0u) {
        return;
    }
#if SONDER_CPLM_HAS_AVX2
    if (num_blocks32 == 2u) {
        // 4-key unrolled AVX2 VPSIGNB + VPMADDUBSW + VPMADDWD sweep for canonical 64-D keys (72 B/key/stream).
        // Accumulates 4 independent keys per loop iteration using a single fused horizontal reduction.
        const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_blocks[0].qs));
        const __m256i q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_blocks[1].qs));
        const __m256i q0_abs = _mm256_sign_epi8(q0, q0);
        const __m256i q1_abs = _mm256_sign_epi8(q1, q1);
        const __m256i ones = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(g_cplm_q8_proj_constants.q_ones));
        const float qd0 = q_blocks[0].d * scale;
        const float qd1 = q_blocks[1].d * scale;
        const __m128 v_qd0 = _mm_set1_ps(qd0);
        const __m128 v_qd1 = _mm_set1_ps(qd1);

        auto hsum4_i32 = [](__m256i a, __m256i b, __m256i c, __m256i d) noexcept -> __m128i {
            // Pairwise horizontal reduce 4 YMM int32 vectors -> 1 XMM containing [sum(a), sum(b), sum(c), sum(d)].
            const __m128i sa = _mm_add_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
            const __m128i sb = _mm_add_epi32(_mm256_castsi256_si128(b), _mm256_extracti128_si256(b, 1));
            const __m128i sc = _mm_add_epi32(_mm256_castsi256_si128(c), _mm256_extracti128_si256(c, 1));
            const __m128i sd = _mm_add_epi32(_mm256_castsi256_si128(d), _mm256_extracti128_si256(d, 1));
            const __m128i ab = _mm_hadd_epi32(sa, sb);
            const __m128i cd = _mm_hadd_epi32(sc, sd);
            return _mm_hadd_epi32(ab, cd);
        };

        std::size_t j = 0u;
        for (; j + 4u <= n_keys; j += 4u) {
            const CplmPointerBlockQ8_0* k0 = keys + (j + 0u) * 2u;
            const CplmPointerBlockQ8_0* k1 = keys + (j + 1u) * 2u;
            const CplmPointerBlockQ8_0* k2 = keys + (j + 2u) * 2u;
            const CplmPointerBlockQ8_0* k3 = keys + (j + 3u) * 2u;

            const __m256i p0a = _mm256_madd_epi16(
                _mm256_maddubs_epi16(q0_abs, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(k0[0].qs)), q0)), ones);
            const __m256i p0b = _mm256_madd_epi16(
                _mm256_maddubs_epi16(q0_abs, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(k1[0].qs)), q0)), ones);
            const __m256i p0c = _mm256_madd_epi16(
                _mm256_maddubs_epi16(q0_abs, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(k2[0].qs)), q0)), ones);
            const __m256i p0d = _mm256_madd_epi16(
                _mm256_maddubs_epi16(q0_abs, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(k3[0].qs)), q0)), ones);

            const __m256i p1a = _mm256_madd_epi16(
                _mm256_maddubs_epi16(q1_abs, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(k0[1].qs)), q1)), ones);
            const __m256i p1b = _mm256_madd_epi16(
                _mm256_maddubs_epi16(q1_abs, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(k1[1].qs)), q1)), ones);
            const __m256i p1c = _mm256_madd_epi16(
                _mm256_maddubs_epi16(q1_abs, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(k2[1].qs)), q1)), ones);
            const __m256i p1d = _mm256_madd_epi16(
                _mm256_maddubs_epi16(q1_abs, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(k3[1].qs)), q1)), ones);

            const __m128 f0 = _mm_cvtepi32_ps(hsum4_i32(p0a, p0b, p0c, p0d));
            const __m128 f1 = _mm_cvtepi32_ps(hsum4_i32(p1a, p1b, p1c, p1d));
            const __m128 kd0 = _mm_setr_ps(k0[0].d, k1[0].d, k2[0].d, k3[0].d);
            const __m128 kd1 = _mm_setr_ps(k0[1].d, k1[1].d, k2[1].d, k3[1].d);
            const __m128 res = _mm_fmadd_ps(f1, _mm_mul_ps(v_qd1, kd1), _mm_mul_ps(f0, _mm_mul_ps(v_qd0, kd0)));
            _mm_storeu_ps(out_scores + j, res);
        }
        for (; j < n_keys; ++j) {
            const CplmPointerBlockQ8_0* k = keys + j * 2u;
            const __m256i p0 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(q0_abs, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(k[0].qs)), q0)), ones);
            const __m256i p1 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(q1_abs, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(k[1].qs)), q1)), ones);
            __m128i s0 = _mm_add_epi32(_mm256_castsi256_si128(p0), _mm256_extracti128_si256(p0, 1));
            s0 = _mm_add_epi32(s0, _mm_shuffle_epi32(s0, 0x4E));
            const int d0 = _mm_cvtsi128_si32(_mm_add_epi32(s0, _mm_shuffle_epi32(s0, 0xB1)));
            __m128i s1 = _mm_add_epi32(_mm256_castsi256_si128(p1), _mm256_extracti128_si256(p1, 1));
            s1 = _mm_add_epi32(s1, _mm_shuffle_epi32(s1, 0x4E));
            const int d1 = _mm_cvtsi128_si32(_mm_add_epi32(s1, _mm_shuffle_epi32(s1, 0xB1)));
            out_scores[j] = static_cast<float>(d0) * (qd0 * k[0].d) + static_cast<float>(d1) * (qd1 * k[1].d);
        }
        return;
    }
#endif
    for (std::size_t j = 0; j < n_keys; ++j) {
        out_scores[j] = scale * Avx2CplmDotQ8_0(q_blocks, keys + j * num_blocks32, num_blocks32);
    }
}

SONDER_CPLM_AVX2_TARGET void Avx2CplmExpSubMaxSum(const float* scores, std::size_t n, float max_val,
                                                  double* sum_out) noexcept {
    if (scores == nullptr || sum_out == nullptr || n == 0u) {
        if (sum_out != nullptr) *sum_out = 0.0;
        return;
    }
    if (max_val != max_val) {
        float qnan = 0.0F;
        const std::uint32_t qnan_bits = g_cplm_exp.qnan_bits;
        std::memcpy(&qnan, &qnan_bits, sizeof(qnan));
        *sum_out = static_cast<double>(qnan);
        return;
    }
#if SONDER_CPLM_HAS_AVX2
    const __m256 vmax = _mm256_set1_ps(max_val);
    const __m256 v_log2e = _mm256_set1_ps(g_cplm_exp.log2e);
    const __m256 v_floor = _mm256_set1_ps(g_cplm_exp.min_log2);
    const __m256 v_ceil = _mm256_set1_ps(g_cplm_exp.max_log2);
    __m256 nan_acc = _mm256_setzero_ps();
    double total = 0.0;
    std::size_t i = 0u;
    for (; i < n; i += 512u) {
        const std::size_t end = (i + 512u < n) ? (i + 512u) : n;
        __m256 s0 = _mm256_setzero_ps();
        __m256 s1 = _mm256_setzero_ps();
        std::size_t j = i;
        for (; j + 16u <= end; j += 16u) {
            const __m256 x0 = _mm256_loadu_ps(scores + j);
            const __m256 x1 = _mm256_loadu_ps(scores + j + 8u);
            nan_acc = _mm256_or_ps(nan_acc, _mm256_cmp_ps(x0, x0, _CMP_UNORD_Q));
            nan_acc = _mm256_or_ps(nan_acc, _mm256_cmp_ps(x1, x1, _CMP_UNORD_Q));
            const __m256 d0 = _mm256_mul_ps(_mm256_sub_ps(x0, vmax), v_log2e);
            const __m256 d1 = _mm256_mul_ps(_mm256_sub_ps(x1, vmax), v_log2e);
            const __m256 ge0 = _mm256_cmp_ps(d0, v_floor, _CMP_GE_OQ);
            const __m256 ge1 = _mm256_cmp_ps(d1, v_floor, _CMP_GE_OQ);
            const __m256 c0 = _mm256_min_ps(_mm256_max_ps(d0, v_floor), v_ceil);
            const __m256 c1 = _mm256_min_ps(_mm256_max_ps(d1, v_floor), v_ceil);
            s0 = _mm256_add_ps(s0, _mm256_and_ps(Avx2CplmExp2Normal8(c0), ge0));
            s1 = _mm256_add_ps(s1, _mm256_and_ps(Avx2CplmExp2Normal8(c1), ge1));
        }
        for (; j + 8u <= end; j += 8u) {
            const __m256 x0 = _mm256_loadu_ps(scores + j);
            nan_acc = _mm256_or_ps(nan_acc, _mm256_cmp_ps(x0, x0, _CMP_UNORD_Q));
            const __m256 d0 = _mm256_mul_ps(_mm256_sub_ps(x0, vmax), v_log2e);
            const __m256 ge0 = _mm256_cmp_ps(d0, v_floor, _CMP_GE_OQ);
            const __m256 c0 = _mm256_min_ps(_mm256_max_ps(d0, v_floor), v_ceil);
            s0 = _mm256_add_ps(s0, _mm256_and_ps(Avx2CplmExp2Normal8(c0), ge0));
        }
        double chunk = static_cast<double>(HSum256(_mm256_add_ps(s0, s1)));
        for (; j < end; ++j) {
            const float x = scores[j];
            if (x != x) {
                float qnan = 0.0F;
                const std::uint32_t qnan_bits = g_cplm_exp.qnan_bits;
                std::memcpy(&qnan, &qnan_bits, sizeof(qnan));
                *sum_out = static_cast<double>(qnan);
                return;
            }
            float d = (x - max_val) * g_cplm_exp.log2e;
            if (d >= g_cplm_exp.min_log2) {
                if (d > g_cplm_exp.max_log2) d = g_cplm_exp.max_log2;
                chunk += static_cast<double>(_mm_cvtss_f32(_mm256_castps256_ps128(Avx2CplmExp2Normal8(_mm256_set1_ps(d)))));
            }
        }
        total += chunk;
    }
    if (_mm256_movemask_ps(nan_acc) != 0) {
        float qnan = 0.0F;
        const std::uint32_t qnan_bits = g_cplm_exp.qnan_bits;
        std::memcpy(&qnan, &qnan_bits, sizeof(qnan));
        *sum_out = static_cast<double>(qnan);
        return;
    }
    *sum_out = total;
#else
    *sum_out = 0.0;
#endif
}

SONDER_CPLM_AVX2_TARGET double Avx2CplmPointerLseAndSub(const float* scores, std::size_t n,
                                                        float* exp_out, float* max_out) noexcept {
    if (scores == nullptr || max_out == nullptr || n == 0u) {
        if (max_out != nullptr) *max_out = NegInfCplm();
        return 0.0;
    }
#if SONDER_CPLM_HAS_AVX2
    __m256 vm0 = _mm256_set1_ps(NegInfCplm());
    __m256 vm1 = vm0;
    __m256 nan_acc = _mm256_setzero_ps();
    std::size_t j = 0u;
    for (; j + 16u <= n; j += 16u) {
        const __m256 x0 = _mm256_loadu_ps(scores + j);
        const __m256 x1 = _mm256_loadu_ps(scores + j + 8u);
        nan_acc = _mm256_or_ps(nan_acc, _mm256_cmp_ps(x0, x0, _CMP_UNORD_Q));
        nan_acc = _mm256_or_ps(nan_acc, _mm256_cmp_ps(x1, x1, _CMP_UNORD_Q));
        vm0 = _mm256_max_ps(vm0, x0);
        vm1 = _mm256_max_ps(vm1, x1);
    }
    bool saw_nan = (_mm256_movemask_ps(nan_acc) != 0);
    float mx = HMax256(_mm256_max_ps(vm0, vm1));
    for (; j < n; ++j) {
        const float x = scores[j];
        if (x != x) {
            saw_nan = true;
        } else if (x > mx) {
            mx = x;
        }
    }
    if (saw_nan || mx != mx) {
        float qnan = 0.0F;
        const std::uint32_t qnan_bits = g_cplm_exp.qnan_bits;
        std::memcpy(&qnan, &qnan_bits, sizeof(qnan));
        *max_out = qnan;
        if (exp_out != nullptr) {
            for (std::size_t k = 0u; k < n; ++k) exp_out[k] = qnan;
        }
        return static_cast<double>(qnan);
    }
    *max_out = mx;
    if (!IsFiniteCplm(mx)) {
        if (exp_out != nullptr) {
            for (std::size_t k = 0u; k < n; ++k) exp_out[k] = 0.0F;
        }
        return 0.0;
    }
    if (exp_out == nullptr) {
        double sum = 0.0;
        Avx2CplmExpSubMaxSum(scores, n, mx, &sum);
        return sum;
    }
    const __m256 vmax = _mm256_set1_ps(mx);
    const __m256 v_log2e = _mm256_set1_ps(g_cplm_exp.log2e);
    const __m256 v_floor = _mm256_set1_ps(g_cplm_exp.min_log2);
    const __m256 v_ceil = _mm256_set1_ps(g_cplm_exp.max_log2);
    double total = 0.0;
    std::size_t i = 0u;
    for (; i < n; i += 512u) {
        const std::size_t end = (i + 512u < n) ? (i + 512u) : n;
        __m256 s0 = _mm256_setzero_ps();
        __m256 s1 = _mm256_setzero_ps();
        std::size_t k = i;
        for (; k + 16u <= end; k += 16u) {
            const __m256 d0 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(scores + k), vmax), v_log2e);
            const __m256 d1 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(scores + k + 8u), vmax), v_log2e);
            const __m256 ge0 = _mm256_cmp_ps(d0, v_floor, _CMP_GE_OQ);
            const __m256 ge1 = _mm256_cmp_ps(d1, v_floor, _CMP_GE_OQ);
            const __m256 c0 = _mm256_min_ps(_mm256_max_ps(d0, v_floor), v_ceil);
            const __m256 c1 = _mm256_min_ps(_mm256_max_ps(d1, v_floor), v_ceil);
            const __m256 e0 = _mm256_and_ps(Avx2CplmExp2Normal8(c0), ge0);
            const __m256 e1 = _mm256_and_ps(Avx2CplmExp2Normal8(c1), ge1);
            _mm256_storeu_ps(exp_out + k, e0);
            _mm256_storeu_ps(exp_out + k + 8u, e1);
            s0 = _mm256_add_ps(s0, e0);
            s1 = _mm256_add_ps(s1, e1);
        }
        for (; k + 8u <= end; k += 8u) {
            const __m256 d0 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(scores + k), vmax), v_log2e);
            const __m256 ge0 = _mm256_cmp_ps(d0, v_floor, _CMP_GE_OQ);
            const __m256 c0 = _mm256_min_ps(_mm256_max_ps(d0, v_floor), v_ceil);
            const __m256 e0 = _mm256_and_ps(Avx2CplmExp2Normal8(c0), ge0);
            _mm256_storeu_ps(exp_out + k, e0);
            s0 = _mm256_add_ps(s0, e0);
        }
        double chunk = static_cast<double>(HSum256(_mm256_add_ps(s0, s1)));
        for (; k < end; ++k) {
            float d = (scores[k] - mx) * g_cplm_exp.log2e;
            float e = 0.0F;
            if (d >= g_cplm_exp.min_log2) {
                if (d > g_cplm_exp.max_log2) d = g_cplm_exp.max_log2;
                e = _mm_cvtss_f32(_mm256_castps256_ps128(Avx2CplmExp2Normal8(_mm256_set1_ps(d))));
            }
            exp_out[k] = e;
            chunk += static_cast<double>(e);
        }
        total += chunk;
    }
    return total;
#else
    (void)exp_out;
    *max_out = NegInfCplm();
    return 0.0;
#endif
}

#if SONDER_CPLM_HAS_AVX2

namespace {

#if defined(_MSC_VER)
#define SONDER_CPLM_FORCEINLINE static __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#define SONDER_CPLM_FORCEINLINE static inline __attribute__((always_inline))
#else
#define SONDER_CPLM_FORCEINLINE static inline
#endif

SONDER_CPLM_FORCEINLINE SONDER_CPLM_AVX2_F16C_TARGET __m256i CplmQ8ProjQuantFinite8(__m256 v, __m256 inv,
                                                                                    __m256i exp_mask,
                                                                                    __m256 v_neg_max,
                                                                                    __m256 v_pos_max) noexcept {
    const __m256 scaled = _mm256_mul_ps(v, inv);
    const __m256i fin = _mm256_cmpgt_epi32(exp_mask, _mm256_and_si256(_mm256_castps_si256(scaled), exp_mask));
    const __m256 clamped = _mm256_min_ps(_mm256_max_ps(scaled, v_neg_max), v_pos_max);
    const __m256 safe = _mm256_and_ps(clamped, _mm256_castsi256_ps(fin));
    return _mm256_cvtps_epi32(safe);
}

SONDER_CPLM_FORCEINLINE SONDER_CPLM_AVX2_F16C_TARGET float CplmQ8ProjQuantize32(const float* x, std::int8_t* dst) noexcept {
    const CplmQ8ProjConstants& c = g_cplm_q8_proj_constants;
    const __m256 a = _mm256_loadu_ps(x);
    const __m256 b = _mm256_loadu_ps(x + 8);
    const __m256 cc = _mm256_loadu_ps(x + 16);
    const __m256 d = _mm256_loadu_ps(x + 24);
    const __m256i abs_mask = _mm256_set1_epi32(c.abs_mask);
    const __m256i ab_m = _mm256_max_epi32(_mm256_and_si256(_mm256_castps_si256(a), abs_mask),
                                          _mm256_and_si256(_mm256_castps_si256(b), abs_mask));
    const __m256i cd_m = _mm256_max_epi32(_mm256_and_si256(_mm256_castps_si256(cc), abs_mask),
                                          _mm256_and_si256(_mm256_castps_si256(d), abs_mask));
    const __m256i m_all = _mm256_max_epi32(ab_m, cd_m);
    __m128i m128 = _mm_max_epi32(_mm256_castsi256_si128(m_all), _mm256_extracti128_si256(m_all, 1));
    m128 = _mm_max_epi32(m128, _mm_shuffle_epi32(m128, 0x4E));
    m128 = _mm_max_epi32(m128, _mm_shuffle_epi32(m128, 0xB1));
    const float peak = _mm_cvtss_f32(_mm_castsi128_ps(m128));
    const float scale = peak / c.q_max;
    const __m256 inv = _mm256_set1_ps(scale >= c.q_min ? c.q_one / scale : 0.0F);
    const __m256i exp_mask = _mm256_set1_epi32(c.exp_mask);
    const __m256 v_neg_max = _mm256_set1_ps(c.q_neg_max);
    const __m256 v_pos_max = _mm256_set1_ps(c.q_max);
    const __m256i ab = _mm256_packs_epi32(CplmQ8ProjQuantFinite8(a, inv, exp_mask, v_neg_max, v_pos_max),
                                          CplmQ8ProjQuantFinite8(b, inv, exp_mask, v_neg_max, v_pos_max));
    const __m256i cd = _mm256_packs_epi32(CplmQ8ProjQuantFinite8(cc, inv, exp_mask, v_neg_max, v_pos_max),
                                          CplmQ8ProjQuantFinite8(d, inv, exp_mask, v_neg_max, v_pos_max));
    const __m256i q = _mm256_permutevar8x32_epi32(
        _mm256_packs_epi16(ab, cd),
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c.q_perm)));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), q);
    return scale;
}

SONDER_CPLM_FORCEINLINE SONDER_CPLM_AVX2_F16C_TARGET __m256i CplmQ8ProjPartial(const std::int8_t* w, const std::int8_t* x,
                                                                                __m256i ones) noexcept {
    const __m256i xi = _mm256_broadcastd_epi32(_mm_loadu_si32(x));
    const __m256i wi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w));
    const __m256i s = _mm256_maddubs_epi16(_mm256_abs_epi8(xi), _mm256_sign_epi8(wi, xi));
    return _mm256_madd_epi16(s, ones);
}

}  // namespace

#endif  // SONDER_CPLM_HAS_AVX2

SONDER_CPLM_AVX2_F16C_TARGET void Avx2CplmPackQ8ProjTiles(const float* w, std::size_t rows, std::size_t cols,
                                                          CplmQ8ProjTile8* dst_tiles) noexcept {
#if SONDER_CPLM_HAS_AVX2
    CplmQ8ProjTile8* tile = dst_tiles;
    for (std::size_t r = 0u; r < rows; r += 8u) {
        for (std::size_t j = 0u; j < cols; j += 32u, ++tile) {
            float s[8];
            for (std::size_t i = 0u; i < 8u; ++i) {
                std::int8_t codes[32];
                s[i] = CplmQ8ProjQuantize32(w + cols * (r + i) + j, codes);
                for (std::size_t group = 0u; group < 8u; ++group) {
                    std::memcpy(tile->codes[group] + 4u * i, codes + 4u * group, 4u);
                }
            }
            _mm_storeu_si128(reinterpret_cast<__m128i*>(tile->scales),
                             _mm256_cvtps_ph(_mm256_loadu_ps(s), 0));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(tile->reserved), _mm_setzero_si128());
        }
    }
#else
    (void)w;
    (void)rows;
    (void)cols;
    (void)dst_tiles;
#endif
}

SONDER_CPLM_AVX2_F16C_TARGET void Avx2CplmFusedQ8Proj(const CplmQ8ProjTile8* tiles, std::size_t rows,
                                                      std::size_t cols, const float* h,
                                                      CplmQ8ProjInputBlock* input_scratch,
                                                      float* out) noexcept {
#if SONDER_CPLM_HAS_AVX2
    const std::size_t blocks = cols / 32u;
    const __m256i ones = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(g_cplm_q8_proj_constants.q_ones));
    for (std::size_t j = 0u; j < blocks; ++j) {
        input_scratch[j].d = CplmQ8ProjQuantize32(h + j * 32u, input_scratch[j].codes);
    }
    const CplmQ8ProjTile8* tile = tiles;
    for (std::size_t r = 0u; r < rows; r += 8u) {
        __m256 acc = _mm256_setzero_ps();
        for (std::size_t j = 0u; j < blocks; ++j, ++tile) {
            const std::int8_t* x = input_scratch[j].codes;
            const __m256i a = _mm256_add_epi32(CplmQ8ProjPartial(tile->codes[0], x, ones),
                                               CplmQ8ProjPartial(tile->codes[1], x + 4, ones));
            const __m256i b = _mm256_add_epi32(CplmQ8ProjPartial(tile->codes[2], x + 8, ones),
                                               CplmQ8ProjPartial(tile->codes[3], x + 12, ones));
            const __m256i cc = _mm256_add_epi32(CplmQ8ProjPartial(tile->codes[4], x + 16, ones),
                                                CplmQ8ProjPartial(tile->codes[5], x + 20, ones));
            const __m256i d = _mm256_add_epi32(CplmQ8ProjPartial(tile->codes[6], x + 24, ones),
                                               CplmQ8ProjPartial(tile->codes[7], x + 28, ones));
            const __m256i sum = _mm256_add_epi32(_mm256_add_epi32(a, b), _mm256_add_epi32(cc, d));
            const __m256 scales = _mm256_mul_ps(
                _mm256_set1_ps(input_scratch[j].d),
                _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tile->scales))));
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum), scales, acc);
        }
        _mm256_storeu_ps(out + r, acc);
    }
#else
    (void)tiles;
    (void)rows;
    (void)cols;
    (void)h;
    (void)input_scratch;
    (void)out;
#endif
}

}  // namespace sonder::backends::llamacpp::detail
