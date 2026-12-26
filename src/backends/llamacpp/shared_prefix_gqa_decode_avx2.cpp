// Strictly isolated AVX2 + FMA translation unit for shared-prefix multi-agent GQA decode.
// Includes ONLY `shared_prefix_gqa_decode_avx2_internal.hpp`, `<cstring>`, and `<immintrin.h>`
// so MSVC `/arch:AVX2` never emits `_Avx2WmemEnabledWeakValue = 1` or VEX-encoded stdlib COMDATs.
#include "shared_prefix_gqa_decode_avx2_internal.hpp"

#include <cstring>

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
#include <immintrin.h>
#define SONDER_HAS_X86_AVX2_INTRINSICS 1
#define SONDER_AVX2_TARGET __attribute__((target("avx2,fma")))
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86)) && !defined(_M_ARM64) && !defined(_M_ARM64EC)
#include <immintrin.h>
#define SONDER_HAS_X86_AVX2_INTRINSICS 1
#define SONDER_AVX2_TARGET
#else
#define SONDER_HAS_X86_AVX2_INTRINSICS 0
#define SONDER_AVX2_TARGET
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
    return BitsToFloatLocal(0x7FC00000u);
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

// 1-ULP (~1.2e-7 rel err) vectorized Cody-Waite + degree-6 Horner `expf` on `[-inf, +88]`,
// preserving IEEE quiet NaNs on unordered lanes.
SONDER_AVX2_TARGET inline __m256 Avx2ExpPs(__m256 x_in) noexcept {
    const __m256 nan_mask = _mm256_cmp_ps(x_in, x_in, _CMP_UNORD_Q);
    const __m256 v_min = _mm256_set1_ps(-87.33654475F);
    const __m256 v_max = _mm256_set1_ps(88.37626266F);
    const __m256 valid_mask = _mm256_cmp_ps(x_in, v_min, _CMP_GT_OQ);
    __m256 x = _mm256_min_ps(_mm256_max_ps(x_in, v_min), v_max);

    const __m256 inv_ln2 = _mm256_set1_ps(1.44269504088896341F);
    const __m256 ln2_hi = _mm256_set1_ps(0.693145751953125F);
    const __m256 ln2_lo = _mm256_set1_ps(1.428606765330187045e-6F);

    const __m256 vn = _mm256_round_ps(_mm256_mul_ps(x, inv_ln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(vn, ln2_hi, x);
    r = _mm256_fnmadd_ps(vn, ln2_lo, r);

    __m256 p = _mm256_set1_ps(1.0F / 720.0F);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0F / 120.0F));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0F / 24.0F));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0F / 6.0F));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5F));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0F));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0F));

    const __m256i ni = _mm256_cvtps_epi32(vn);
    const __m256 pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(ni, _mm256_set1_epi32(127)), 23));
    const __m256 finite_or_zero = _mm256_and_ps(_mm256_mul_ps(p, pow2n), valid_mask);
    return _mm256_or_ps(finite_or_zero, nan_mask);
}

SONDER_AVX2_TARGET inline float ExpScalarLocal(float x) noexcept {
    return _mm_cvtss_f32(_mm256_castps256_ps128(Avx2ExpPs(_mm256_set1_ps(x))));
}

}  // namespace

SONDER_AVX2_TARGET void Avx2SweepFp32TileQuery8(const float* q_base8, const float* k_tile_fp32,
                                                const float* v_tile_fp32, std::size_t tlen, std::size_t dim,
                                                float scale, float* m_acc8, float* l_acc8, float* o_base8,
                                                float* scratch_q_t, float* scratch_sc_w) noexcept {
    // 1. Pack 8 queries `[8, dim]` -> `[dim, 8]` in L1D (`4 KiB` @ dim=128) so 1 YMM holds all 8 queries.
    for (std::size_t d = 0; d < dim; ++d) {
        float* dst = scratch_q_t + d * 8u;
        for (std::size_t r = 0; r < 8u; ++r) {
            dst[r] = q_base8[r * dim + d];
        }
    }

    // 2. Zero-HorizontalSum 8-Query x 4-Token AVX2 FMA Score GEMM (IEEE -inf seed + sticky NaN mask).
    const __m256 vscale = _mm256_set1_ps(scale);
    __m256 vmax = _mm256_castsi256_ps(_mm256_set1_epi32(static_cast<int>(0xFF800000u)));
    __m256 vnan = _mm256_setzero_ps();

    std::size_t t = 0;
    for (; t + 4u <= tlen; t += 4u) {
        const float* k0 = k_tile_fp32 + (t + 0u) * dim;
        const float* k1 = k_tile_fp32 + (t + 1u) * dim;
        const float* k2 = k_tile_fp32 + (t + 2u) * dim;
        const float* k3 = k_tile_fp32 + (t + 3u) * dim;

        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();

        for (std::size_t d = 0; d < dim; ++d) {
            const __m256 vq = _mm256_loadu_ps(scratch_q_t + d * 8u);
            a0 = _mm256_fmadd_ps(vq, _mm256_broadcast_ss(k0 + d), a0);
            a1 = _mm256_fmadd_ps(vq, _mm256_broadcast_ss(k1 + d), a1);
            a2 = _mm256_fmadd_ps(vq, _mm256_broadcast_ss(k2 + d), a2);
            a3 = _mm256_fmadd_ps(vq, _mm256_broadcast_ss(k3 + d), a3);
        }

        a0 = _mm256_mul_ps(a0, vscale);
        a1 = _mm256_mul_ps(a1, vscale);
        a2 = _mm256_mul_ps(a2, vscale);
        a3 = _mm256_mul_ps(a3, vscale);

        const __m256 sum01 = _mm256_add_ps(a0, a1);
        const __m256 sum23 = _mm256_add_ps(a2, a3);
        const __m256 sum_all = _mm256_add_ps(sum01, sum23);
        vnan = _mm256_or_ps(vnan, _mm256_cmp_ps(sum_all, sum_all, _CMP_UNORD_Q));
        vmax = _mm256_max_ps(vmax, _mm256_max_ps(_mm256_max_ps(a0, a1), _mm256_max_ps(a2, a3)));

        _mm256_storeu_ps(scratch_sc_w + (t + 0u) * 8u, a0);
        _mm256_storeu_ps(scratch_sc_w + (t + 1u) * 8u, a1);
        _mm256_storeu_ps(scratch_sc_w + (t + 2u) * 8u, a2);
        _mm256_storeu_ps(scratch_sc_w + (t + 3u) * 8u, a3);
    }
    for (; t < tlen; ++t) {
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

    // 3. Vectorized 8-Query Online-Softmax Rescale (handles FP32 underflow `a_old == 0` and NaNs exactly!)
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
            const __m256 vnan_fill = _mm256_set1_ps(qnan);
            std::size_t d = 0;
            for (; d + 8u <= dim; d += 8u) {
                _mm256_storeu_ps(out_r + d, vnan_fill);
            }
            for (; d < dim; ++d) {
                out_r[d] = qnan;
            }
        } else if (!IsFiniteBits(u_prev)) {
            // Prior max was +inf; m_prev - mn is NaN if mn == +inf, propagating NaN cleanly.
            const float diff = m_prev - mn;
            a_old[r] = IsNanBits(FloatToBitsLocal(diff)) ? QuietNanLocal() : 1.0F;
            if (IsNanBits(FloatToBitsLocal(a_old[r]))) {
                const float qnan = a_old[r];
                for (std::size_t d = 0; d < dim; ++d) out_r[d] = qnan;
            }
        } else {
            const float a = ExpScalarLocal(m_prev - mn);
            a_old[r] = a;
            if (a == 0.0F) {
                // FP32 underflow (`m_prev - mn < -87.34F`): MUST zero prior `o_acc`!
                std::memset(out_r, 0, dim * sizeof(float));
            } else if (a != 1.0F) {
                const __m256 va = _mm256_set1_ps(a);
                std::size_t d = 0;
                for (; d + 8u <= dim; d += 8u) {
                    _mm256_storeu_ps(out_r + d, _mm256_mul_ps(_mm256_loadu_ps(out_r + d), va));
                }
                for (; d < dim; ++d) {
                    out_r[d] *= a;
                }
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

    // 4. Register-Resident 8-Dim x 8-Query (`64` floats in `ymm0..ymm7`) Weighted V GEMM
    std::size_t d0 = 0;
    for (; d0 + 8u <= dim; d0 += 8u) {
        alignas(32) float block8x8[8][8];
        for (std::size_t k = 0; k < 8u; ++k) {
            for (std::size_t r = 0; r < 8u; ++r) {
                block8x8[k][r] = o_base8[r * dim + d0 + k];
            }
        }
        __m256 o0 = _mm256_load_ps(block8x8[0]);
        __m256 o1 = _mm256_load_ps(block8x8[1]);
        __m256 o2 = _mm256_load_ps(block8x8[2]);
        __m256 o3 = _mm256_load_ps(block8x8[3]);
        __m256 o4 = _mm256_load_ps(block8x8[4]);
        __m256 o5 = _mm256_load_ps(block8x8[5]);
        __m256 o6 = _mm256_load_ps(block8x8[6]);
        __m256 o7 = _mm256_load_ps(block8x8[7]);

        for (std::size_t ti = 0; ti < tlen; ++ti) {
            const __m256 vw = _mm256_loadu_ps(scratch_sc_w + ti * 8u);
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

        _mm256_store_ps(block8x8[0], o0);
        _mm256_store_ps(block8x8[1], o1);
        _mm256_store_ps(block8x8[2], o2);
        _mm256_store_ps(block8x8[3], o3);
        _mm256_store_ps(block8x8[4], o4);
        _mm256_store_ps(block8x8[5], o5);
        _mm256_store_ps(block8x8[6], o6);
        _mm256_store_ps(block8x8[7], o7);
        for (std::size_t k = 0; k < 8u; ++k) {
            for (std::size_t r = 0; r < 8u; ++r) {
                o_base8[r * dim + d0 + k] = block8x8[k][r];
            }
        }
    }
    for (; d0 < dim; ++d0) {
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
    for (; i + 16u <= count; i += 16u) {
        _mm256_storeu_ps(dst_fp32 + i, LoadBf16x8AsFp32(src_bf16 + i));
        _mm256_storeu_ps(dst_fp32 + i + 8u, LoadBf16x8AsFp32(src_bf16 + i + 8u));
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
    for (std::size_t b = 0; b < num_blocks; ++b) {
        const __m256 vd = _mm256_set1_ps(Bf16ToFp32Local(src_blocks[b].d_bf16));
        const std::int8_t* qs = src_blocks[b].qs;
        float* out = dst_fp32 + b * 32u;
        _mm256_storeu_ps(out + 0u, _mm256_mul_ps(LoadInt8x8AsFp32(qs + 0u), vd));
        _mm256_storeu_ps(out + 8u, _mm256_mul_ps(LoadInt8x8AsFp32(qs + 8u), vd));
        _mm256_storeu_ps(out + 16u, _mm256_mul_ps(LoadInt8x8AsFp32(qs + 16u), vd));
        _mm256_storeu_ps(out + 24u, _mm256_mul_ps(LoadInt8x8AsFp32(qs + 24u), vd));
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

#else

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

#endif

}  // namespace sonder::backends::llamacpp::detail
