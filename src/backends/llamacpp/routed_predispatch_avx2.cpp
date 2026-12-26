// Build separately: /O2 /arch:AVX2 /fp:precise /Gy- /GF- /Zc:inline.
// No address-taken inline functions, pooled SIMD literals, or STL here.
#include "routed_predispatch_internal.hpp"

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86)) && !defined(_M_ARM64) && !defined(_M_ARM64EC)
#include <immintrin.h>
#include <intrin.h>
#define SONDER_RPRED_HAS_AVX2 1
#define SONDER_RPRED_TARGET
#define LEAF static __forceinline
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
#include <immintrin.h>
#define SONDER_RPRED_HAS_AVX2 1
#define SONDER_RPRED_TARGET __attribute__((target("avx2,fma")))
#define LEAF static inline __attribute__((always_inline))
#else
#define SONDER_RPRED_HAS_AVX2 0
#define SONDER_RPRED_TARGET
#endif

namespace sonder::backends::llamacpp::predispatch::detail {

bool HasCompiledAvx2Leaves() noexcept {
    return SONDER_RPRED_HAS_AVX2 != 0;
}

#if SONDER_RPRED_HAS_AVX2

LEAF SONDER_RPRED_TARGET int FindFirstSetBit(unsigned mask) noexcept {
    if (mask == 0u) return 0;
#if defined(_MSC_VER)
    unsigned long id = 0;
    _BitScanForward(&id, static_cast<unsigned long>(mask));
    return static_cast<int>(id);
#else
    return __builtin_ctz(mask);
#endif
}

LEAF SONDER_RPRED_TARGET __m256 splat(float v) noexcept { return _mm256_set1_ps(v); }
LEAF SONDER_RPRED_TARGET __m256 magnitude(__m256 v) noexcept {
    return _mm256_andnot_ps(splat(g_routed_moe_constants.sign), v);
}
LEAF SONDER_RPRED_TARGET __m256 finite(__m256 v) noexcept {
    const __m256i mask = _mm256_set1_epi32(g_routed_moe_constants.exp_mask);
    const __m256i exponent = _mm256_and_si256(mask, _mm256_castps_si256(v));
    return _mm256_and_ps(v, _mm256_castsi256_ps(_mm256_cmpgt_epi32(mask, exponent)));
}
LEAF SONDER_RPRED_TARGET __m256d squares(__m256 x, __m256d sum) noexcept {
    // Widen before squaring so that even finite FLT_MAX inputs have finite energy.
    const __m256d a = _mm256_cvtps_pd(_mm256_castps256_ps128(x));
    const __m256d b = _mm256_cvtps_pd(_mm256_extractf128_ps(x, 1));
    return _mm256_add_pd(sum, _mm256_fmadd_pd(a, a, _mm256_mul_pd(b, b)));
}
LEAF SONDER_RPRED_TARGET double sum4(__m256d v) noexcept {
    const __m128d t = _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v, 1));
    return _mm_cvtsd_f64(_mm_add_sd(t, _mm_unpackhi_pd(t, t)));
}
LEAF SONDER_RPRED_TARGET double inverse(double energy, float eps) noexcept {
    const double mean = energy * constants.inv_width + eps;
    if (mean == 0.0) return 0.0F;
    const __m128d m = _mm_set_sd(mean);
    return constants.one / _mm_cvtsd_f64(_mm_sqrt_sd(m, m));
}
LEAF SONDER_RPRED_TARGET float reported_inverse(double r) noexcept {
    return static_cast<float>(r < constants.max_float ? r : constants.max_float);
}
LEAF SONDER_RPRED_TARGET __m128 max8(__m256 v) noexcept {
    __m128 t = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    t = _mm_max_ps(t, _mm_permute_ps(t, 0x4e));
    return _mm_max_ps(t, _mm_permute_ps(t, 0xb1));
}

LEAF SONDER_RPRED_TARGET bool codes(__m256 a, __m256 b, __m256 c, __m256 d,
                RoutedMoeQ8& dst, float& peak) noexcept {
    const __m256 ab = _mm256_max_ps(magnitude(a), magnitude(b));
    const __m256 cd = _mm256_max_ps(magnitude(c), magnitude(d));
    peak = _mm_cvtss_f32(max8(_mm256_max_ps(ab, cd)));
    // Tiny positive peaks use the production packer's slow path in Wide.
    // For zero the finite denominator gives exact zero codes.
    if (peak > constants.limit || (peak > 0.0F && peak < constants.small)) return false;
    const auto& lut = g_routed_moe_constants;
    const float denom = _mm_cvtss_f32(_mm_max_ss(_mm_set_ss(peak), _mm_set_ss(constants.small)));
    const float factor = lut.qmax / denom;
    // |lane * factor| < 128 including rounding. CVTPS2DQ uses MXCSR RN-even.
    const __m256 f = splat(factor);
    const __m256i p = _mm256_packs_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(a, f)),
                                          _mm256_cvtps_epi32(_mm256_mul_ps(b, f)));
    const __m256i q = _mm256_packs_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(c, f)),
                                          _mm256_cvtps_epi32(_mm256_mul_ps(d, f)));
    const __m256i order = _mm256_load_si256(reinterpret_cast<const __m256i*>(lut.order));
    const __m256i packed = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p, q), order);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst.code), packed);
    return true;
}

// Four experts per YMM, two independent channel lanes each. These are
// value arguments to allow MSVC to keep loop-carried sums in registers.
template<int groups, int chain>
LEAF SONDER_RPRED_TARGET __m256 update(__m256 sum, __m256 v, const float* row) noexcept {
    constexpr int i = chain % groups;
    const float* w = row + 8 * i;
    constexpr bool all_pairs = groups >= 3 && chain < groups;
    if constexpr (all_pairs || (groups == 2 && chain < 2) || (groups == 1 && chain == 0))
        sum = _mm256_fmadd_ps(_mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(v), 0x00)),
                              _mm256_loadu_ps(w), sum);
    if constexpr (all_pairs || (groups == 2 && chain >= 2) || (groups == 1 && chain == 1))
        sum = _mm256_fmadd_ps(_mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(v), 0x55)),
                              _mm256_loadu_ps(w + groups * 8), sum);
    if constexpr (all_pairs || (groups == 2 && chain < 2) || (groups == 1 && chain == 2))
        sum = _mm256_fmadd_ps(_mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(v), 0xaa)),
                              _mm256_loadu_ps(w + groups * 16), sum);
    if constexpr (all_pairs || (groups == 2 && chain >= 2) || (groups == 1 && chain == 3))
        sum = _mm256_fmadd_ps(_mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(v), 0xff)),
                              _mm256_loadu_ps(w + groups * 24), sum);
    return sum;
}

LEAF SONDER_RPRED_TARGET __m256 merge(__m256 a, __m256 b) noexcept {
    const __m256 sums = _mm256_hadd_ps(a, b);
    return _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(sums), 0xd8));
}

template<int groups>
LEAF SONDER_RPRED_TARGET void accumulate_group(const float* row, const float* x, const float* gamma,
                           RoutedMoeQ8* dst, Partial& partial) noexcept {
    const __m256 zero = _mm256_setzero_ps();
    __m256 za = zero, zb = zero, zc = zero, zd = zero;
    __m256d energy = _mm256_setzero_pd();
    constexpr int stride = groups * 4;
    __m256 a = zero, b = zero, c = zero;
    for (int i = 0; i < shard_blocks * 4; ++i) {
        const __m256 u = finite(_mm256_loadu_ps(x + 8 * i));
        energy = squares(u, energy);
        const __m256 v = _mm256_mul_ps(u, finite(_mm256_loadu_ps(gamma + 8 * i)));
        za = update<groups, 0>(za, v, row);
        zb = update<groups, 1>(zb, v, row);
        zc = update<groups, 2>(zc, v, row);
        zd = update<groups, 3>(zd, v, row);
        row += stride * 8;
        // A three-register delay keeps the previous vectors until the fourth
        // arrives. It also bounds the live set of broadcast permutations.
        if ((i & 3) == 3 && !codes(a, b, c, v, dst[i / 4], partial.peaks[i / 4])) {
            partial.energy = constants.min_float;  // request wide recomputation
            return;
        }
        a = b;
        b = c;
        c = v;
    }
    if constexpr (groups <= 2) {
        za = _mm256_add_ps(za, zc);
        zb = _mm256_add_ps(zb, zd);
        zc = zd = zero;
    }
    if constexpr (groups == 1) {
        za = _mm256_add_ps(za, zb);
        zb = zero;
    }
    _mm256_storeu_ps(partial.dots, merge(za, zb));
    _mm256_storeu_ps(partial.dots + 8, merge(zc, zd));
    partial.energy = sum4(energy);
}

SONDER_RPRED_TARGET void Accumulate(const Router& router, int shard, const float* x, const float* gamma,
                RoutedMoeQ8* dst, Partial& partial) noexcept {
    const int off = shard * (width / shards);
    const int groups = (router.experts + 3) / 4;
    const float* row = router.packed + off * groups * 4;
    x += off;
    gamma += off;
    dst += shard * shard_blocks;
    if (groups == 1) accumulate_group<1>(row, x, gamma, dst, partial);
    else if (groups == 2) accumulate_group<2>(row, x, gamma, dst, partial);
    else if (groups == 3) accumulate_group<3>(row, x, gamma, dst, partial);
    else accumulate_group<4>(row, x, gamma, dst, partial);
}

LEAF SONDER_RPRED_TARGET __m256 reduce(const Partial* parts, int offset, float inv) noexcept {
    const __m256 a = _mm256_add_ps(_mm256_loadu_ps(parts[0].dots + offset),
                                    _mm256_loadu_ps(parts[1].dots + offset));
    const __m256 b = _mm256_add_ps(_mm256_loadu_ps(parts[2].dots + offset),
                                    _mm256_loadu_ps(parts[3].dots + offset));
    return finite(_mm256_mul_ps(_mm256_add_ps(a, b), splat(inv)));
}

LEAF SONDER_RPRED_TARGET int winner(__m256 lo, __m256 hi, __m128& score) noexcept {
    score = max8(_mm256_max_ps(lo, hi));
    const __m256 m = _mm256_broadcastss_ps(score);
    const int low = _mm256_movemask_ps(_mm256_cmp_ps(lo, m, _CMP_EQ_OQ));
    const int high = _mm256_movemask_ps(_mm256_cmp_ps(hi, m, _CMP_EQ_OQ));
    // At least two finite candidates before removal. Lowest tied ID wins.
    return FindFirstSetBit(static_cast<unsigned>(low | (high << 8)));
}

// exp(-gap) via the same base-2 polynomial and gradual underflow shift as
// routed_moe_swiglu_avx2.cpp. Clamp BEFORE conversion to integer exponents.
LEAF SONDER_RPRED_TARGET __m128 relative(__m128 gap) noexcept {
    const auto& lut = g_routed_moe_constants;
    const __m128 x = _mm_max_ps(_mm_mul_ps(gap, _mm_set1_ps(lut.neg_log2e)),
                                _mm_set1_ps(lut.floor_val));
    const __m128 low = _mm_cmplt_ps(x, _mm_set1_ps(lut.low));
    const __m128 a = _mm_add_ps(x, _mm_and_ps(low, _mm_set1_ps(lut.shift)));
    const __m128 n = _mm_round_ps(a, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m128 f = _mm_sub_ps(a, n);
    const __m128 f2 = _mm_mul_ps(f, f);
    const __m128 p0 = _mm_fmadd_ps(f, _mm_set1_ps(lut.c[1]), _mm_set1_ps(lut.c[0]));
    const __m128 p1 = _mm_fmadd_ps(f, _mm_set1_ps(lut.c[3]), _mm_set1_ps(lut.c[2]));
    const __m128 p2 = _mm_fmadd_ps(f, _mm_set1_ps(lut.c[5]), _mm_set1_ps(lut.c[4]));
    const __m128 p = _mm_fmadd_ps(f2, _mm_fmadd_ps(f2, p2, p1), p0);
    const __m128 one = _mm_set1_ps(lut.one);
    const __m128i e = _mm_slli_epi32(_mm_add_epi32(_mm_cvttps_epi32(n), _mm_set1_epi32(lut.bias)), 23);
    const __m128 v = _mm_mul_ps(_mm_fmadd_ps(f, p, one), _mm_castsi128_ps(e));
    return _mm_mul_ps(v, _mm_blendv_ps(one, _mm_set1_ps(lut.tiny), low));
}

LEAF SONDER_RPRED_TARGET void hint(const RoutedMoePair* base, Hint mode) noexcept {
    if (mode == Hint::None) return;
    // First K-block in each of the four 8-row panels of hidden tile 0.
    // At +0 both scales, at +64 gate and up stripe data.
    for (int p = 0; p < 4; ++p) {
        const char* line = reinterpret_cast<const char*>(base + p * blocks);
        if (mode == Hint::T0) {
            _mm_prefetch(line, _MM_HINT_T0);
            _mm_prefetch(line + 64, _MM_HINT_T0);
        } else {
            _mm_prefetch(line, _MM_HINT_T1);
            _mm_prefetch(line + 64, _MM_HINT_T1);
        }
    }
}

SONDER_RPRED_TARGET bool Finish(const Router& router, const Partial* part, float eps, int k,
            RoutedMoeQ8* dst, Route& route, Hint mode) noexcept {
    if (router.extreme_weights || part[0].energy < 0.0 || part[1].energy < 0.0 ||
        part[2].energy < 0.0 || part[3].energy < 0.0) return false;
    const double sum = (part[0].energy + part[1].energy) + (part[2].energy + part[3].energy);
    if (sum > constants.high_energy || (sum > 0.0 && sum < constants.low_energy)) return false;
    const float inv = reported_inverse(inverse(sum, eps));
    route.inv_rms = inv;
    __m256 lo = reduce(part, 0, inv), hi = reduce(part, 8, inv);
    _mm256_storeu_ps(route.logits, lo);
    _mm256_storeu_ps(route.logits + 8, hi);
    Rank(router, k, route, mode);
    // No second read of x, gamma, codes or router. Each d is written once.
    const double factor = static_cast<double>(inv) * constants.inv_qmax;
    for (int s = 0; s < shards; ++s) {
        for (int j = 0; j < shard_blocks; ++j) {
            const double scale = static_cast<double>(part[s].peaks[j]) * factor;
            dst[s * shard_blocks + j].d = static_cast<float>(
                scale < constants.max_float ? scale : constants.max_float);
        }
    }
    return true;
}

SONDER_RPRED_TARGET void Rank(const Router& router, int k, Route& route, Hint mode) noexcept {
    __m256 lo = _mm256_loadu_ps(route.logits), hi = _mm256_loadu_ps(route.logits + 8);
    const __m256i i0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(constants.index));
    const __m256i i1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(constants.index + 8));
    const __m256i end = _mm256_set1_epi32(router.experts);
    const __m256 neg = splat(constants.neg_inf);
    lo = _mm256_blendv_ps(neg, lo, _mm256_castsi256_ps(_mm256_cmpgt_epi32(end, i0)));
    hi = _mm256_blendv_ps(neg, hi, _mm256_castsi256_ps(_mm256_cmpgt_epi32(end, i1)));
    __m128 best, next;
    const int first = winner(lo, hi, best);
    route.ids[0] = first;
    if (router.first[first]) hint(router.first[first], mode);
    if (k == 2) {
        const __m256i id = _mm256_set1_epi32(first);
        lo = _mm256_blendv_ps(lo, neg, _mm256_castsi256_ps(_mm256_cmpeq_epi32(i0, id)));
        hi = _mm256_blendv_ps(hi, neg, _mm256_castsi256_ps(_mm256_cmpeq_epi32(i1, id)));
        const int second = winner(lo, hi, next);
        route.ids[1] = second;
        if (router.first[second]) hint(router.first[second], mode);
        const __m128 r = relative(_mm_sub_ps(best, next));
        const __m128 one = _mm_set1_ps(g_routed_moe_constants.one);
        const __m128 w = _mm_div_ps(_mm_unpacklo_ps(one, r), _mm_add_ps(one, r));
        _mm_storel_epi64(reinterpret_cast<__m128i*>(route.weights), _mm_castps_si128(w));
    } else {
        route.ids[1] = -1;
        route.weights[0] = g_routed_moe_constants.one;
        route.weights[1] = 0.0F;
    }
}

// K0 materializes the normalized row and uses ordinary row-major GEMV.
SONDER_RPRED_TARGET float Normalize(const float* x, const float* gamma, float eps, float* y) noexcept {
    __m256d energy = _mm256_setzero_pd();
    for (int i = 0; i < width; i += 8)
        energy = squares(finite(_mm256_loadu_ps(x + i)), energy);
    const double sum = sum4(energy);
    const double r = inverse(sum, eps);
    const float inv = reported_inverse(r);
    if (sum > constants.high_energy || (sum > 0.0 && sum < constants.low_energy)) {
        for (int i = 0; i < width; ++i) {
            const double v = static_cast<double>(x[i]) * r * gamma[i];
            y[i] = v >= constants.min_float && v <= constants.max_float ? static_cast<float>(v) : 0.0F;
        }
        return inv;
    }
    for (int i = 0; i < width; i += 8) {
        const __m256 v = _mm256_mul_ps(finite(_mm256_loadu_ps(x + i)), splat(inv));
        _mm256_storeu_ps(y + i, finite(_mm256_mul_ps(v, _mm256_loadu_ps(gamma + i))));
    }
    return inv;
}

SONDER_RPRED_TARGET float Dot(const float* row, const float* y) noexcept {
    __m256 a = _mm256_setzero_ps(), b = a, c = a, d = a;
    for (int i = 0; i < width; i += 32) {
        a = _mm256_fmadd_ps(_mm256_loadu_ps(row + i), _mm256_loadu_ps(y + i), a);
        b = _mm256_fmadd_ps(_mm256_loadu_ps(row + i + 8), _mm256_loadu_ps(y + i + 8), b);
        c = _mm256_fmadd_ps(_mm256_loadu_ps(row + i + 16), _mm256_loadu_ps(y + i + 16), c);
        d = _mm256_fmadd_ps(_mm256_loadu_ps(row + i + 24), _mm256_loadu_ps(y + i + 24), d);
    }
    const __m256 t = _mm256_add_ps(_mm256_add_ps(a, b), _mm256_add_ps(c, d));
    __m128 u = _mm_add_ps(_mm256_castps256_ps128(t), _mm256_extractf128_ps(t, 1));
    u = _mm_add_ps(u, _mm_permute_ps(u, 0x4e));
    const float dot = _mm_cvtss_f32(_mm_add_ss(u, _mm_permute_ps(u, 0xb1)));
    if (dot >= constants.min_float && dot <= constants.max_float) return dot;
    // Rare exceptional weights: ignore non-finite entries just as Prepare does.
    double v = 0.0;
    for (int i = 0; i < width; ++i) {
        if (row[i] >= constants.min_float && row[i] <= constants.max_float)
            v += static_cast<double>(row[i]) * y[i];
    }
    return (v >= constants.min_float && v <= constants.max_float) ? static_cast<float>(v) : 0.0F;
}
#undef LEAF
#else
void Accumulate(const Router&, int, const float*, const float*, RoutedMoeQ8*, Partial&) noexcept {}
bool Finish(const Router&, const Partial*, float, int, RoutedMoeQ8*, Route&, Hint) noexcept { return false; }
void Rank(const Router&, int, Route&, Hint) noexcept {}
float Normalize(const float*, const float*, float, float*) noexcept { return 0.0F; }
float Dot(const float*, const float*) noexcept { return 0.0F; }
#endif
}  // namespace sonder::backends::llamacpp::predispatch::detail
