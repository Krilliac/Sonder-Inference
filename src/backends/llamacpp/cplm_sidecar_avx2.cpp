// Strictly isolated AVX2 + FMA translation unit for native C++ `CplmSidecar`.
// Includes ONLY `cplm_sidecar_avx2_internal.hpp`, `<cstring>`, and `<immintrin.h>`
// so MSVC `/arch:AVX2` never emits `_Avx2WmemEnabledWeakValue = 1` or VEX-encoded stdlib COMDATs.
#include "cplm_sidecar_avx2_internal.hpp"

#include <cstring>

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
#include <immintrin.h>
#define SONDER_CPLM_HAS_AVX2 1
#define SONDER_CPLM_AVX2_TARGET __attribute__((target("avx2,fma")))
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86)) && !defined(_M_ARM64) && !defined(_M_ARM64EC)
#include <immintrin.h>
#include <intrin.h>
#define SONDER_CPLM_HAS_AVX2 1
#define SONDER_CPLM_AVX2_TARGET
#else
#define SONDER_CPLM_HAS_AVX2 0
#define SONDER_CPLM_AVX2_TARGET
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
    return BitsToFloatCplm(0xFF800000u);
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

// Fast 8-lane polynomial exp(x) with IEEE-754 gradual-underflow handling.
SONDER_CPLM_AVX2_TARGET inline __m256 Avx2CplmExpPs(__m256 x) noexcept {
    const __m256 v_max = _mm256_set1_ps(88.3762626647949F);
    const __m256 v_min = _mm256_set1_ps(-103.972084F);
    x = _mm256_max_ps(_mm256_min_ps(x, v_max), v_min);

    const __m256 v_log2e = _mm256_set1_ps(1.4426950408889634F);
    const __m256 v_c1 = _mm256_set1_ps(0.693359375F);
    const __m256 v_c2 = _mm256_set1_ps(-2.12194440e-4F);

    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, v_log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    x = _mm256_fnmadd_ps(fx, v_c1, x);
    x = _mm256_fnmadd_ps(fx, v_c2, x);

    const __m256 v_p0 = _mm256_set1_ps(1.9875691500e-4F);
    const __m256 v_p1 = _mm256_set1_ps(1.3981999507e-3F);
    const __m256 v_p2 = _mm256_set1_ps(8.3334519073e-3F);
    const __m256 v_p3 = _mm256_set1_ps(4.1665795894e-2F);
    const __m256 v_p4 = _mm256_set1_ps(1.6666665459e-1F);
    const __m256 v_p5 = _mm256_set1_ps(5.0000001201e-1F);

    __m256 y = _mm256_fmadd_ps(v_p0, x, v_p1);
    y = _mm256_fmadd_ps(y, x, v_p2);
    y = _mm256_fmadd_ps(y, x, v_p3);
    y = _mm256_fmadd_ps(y, x, v_p4);
    y = _mm256_fmadd_ps(y, x, v_p5);
    y = _mm256_fmadd_ps(y, _mm256_mul_ps(x, x), _mm256_add_ps(x, _mm256_set1_ps(1.0F)));

    const __m256i v_bias = _mm256_set1_epi32(127);
    __m256i ni = _mm256_cvtps_epi32(fx);
    __m256i n1 = _mm256_srai_epi32(ni, 1);
    __m256i n2 = _mm256_sub_epi32(ni, n1);
    __m256 p1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(n1, v_bias), 23));
    __m256 p2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(n2, v_bias), 23));
    return _mm256_mul_ps(_mm256_mul_ps(y, p1), p2);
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
    const __m256 v_clamp = _mm256_set1_ps(-120.0F);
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
        if (d < -120.0F) d = -120.0F;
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
            if (d < -120.0F) d = -120.0F;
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
        if (d < -120.0F) d = -120.0F;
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
    const __m256 v_neg_lz = _mm256_set1_ps(-log_z);
    const __m256i v_cur = _mm256_set1_epi32(static_cast<int>(cur_gen));
    std::size_t v = 0;
    for (; v + 8 <= vocab_size; v += 8) {
        const __m256 cur = _mm256_loadu_ps(lp + v);
        const __m256i g = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(seen_gen + v));
        const __m256 is_seen = _mm256_castsi256_ps(_mm256_cmpeq_epi32(g, v_cur));
        const __m256 add_d = _mm256_andnot_ps(is_seen, v_delta);
        _mm256_storeu_ps(lp + v, _mm256_add_ps(_mm256_add_ps(cur, add_d), v_neg_lz));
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

}  // namespace sonder::backends::llamacpp::detail
