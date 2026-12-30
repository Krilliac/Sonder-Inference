#include "cplm_sidecar.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <charconv>
#include <clocale>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <utility>

#if !defined(_WIN32)
#include <locale.h>
#if defined(__APPLE__)
#include <xlocale.h>
#endif
#endif

#include "cplm_sidecar_avx2_internal.hpp"
#include "ocsr14_unpack.hpp"

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
#include <cpuid.h>
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86)) && !defined(_M_ARM64) && !defined(_M_ARM64EC)
#include <intrin.h>
#endif

extern "C" {
const sonder::backends::llamacpp::CplmQ8ProjConstants g_cplm_q8_proj_constants = {
    1.17549435e-38F,
    1.0F,
    127.0F,
    -127.0F,
    0x7FFFFFFF,
    0x7F800000,
    {0, 4, 1, 5, 2, 6, 3, 7},
    {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
    {},
};
}  // extern "C"

namespace sonder::backends::llamacpp {

const CplmExpConstants g_cplm_exp{
    {0x1.ebfbep-3F, 0x1.62e430p-1F, 0x1.3b29e4p-7F,
     0x1.c6af6cp-5F, 0x1.446c82p-13F, 0x1.5f0896p-10F},
    1.4426950408889634F, -126.0F, 126.0F, -150.0F, -120.0F,
    -std::numeric_limits<float>::infinity(), -0.0F, 0x7FC00000u, 127
};

namespace {

[[nodiscard]] bool DetectCplmAvx2FmaOnce() noexcept {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(0, &eax, &ebx, &ecx, &edx) || eax < 7u) {
        return false;
    }
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        return false;
    }
    const bool osxsave = (ecx & (1u << 27u)) != 0u;
    const bool avx = (ecx & (1u << 28u)) != 0u;
    const bool fma = (ecx & (1u << 12u)) != 0u;
    if (!osxsave || !avx || !fma) {
        return false;
    }
    unsigned int xcr0_lo = 0, xcr0_hi = 0;
    __asm__ volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
    if ((xcr0_lo & 0x6u) != 0x6u) {
        return false;
    }
    if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) {
        return false;
    }
    return (ebx & (1u << 5u)) != 0u;
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86)) && !defined(_M_ARM64) && !defined(_M_ARM64EC)
    int info[4] = {0, 0, 0, 0};
    __cpuid(info, 0);
    if (info[0] < 7) {
        return false;
    }
    __cpuid(info, 1);
    const bool osxsave = (info[2] & (1 << 27)) != 0;
    const bool avx = (info[2] & (1 << 28)) != 0;
    const bool fma = (info[2] & (1 << 12)) != 0;
    if (!osxsave || !avx || !fma) {
        return false;
    }
    const unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 0x6ULL) != 0x6ULL) {
        return false;
    }
    __cpuidex(info, 7, 0);
    return (info[1] & (1 << 5)) != 0;
#else
    return false;
#endif
}

[[nodiscard]] bool DetectCplmAvx2FmaF16cOnce() noexcept {
    if (!DetectCplmAvx2FmaOnce()) {
        return false;
    }
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        return false;
    }
    return (ecx & (1u << 29u)) != 0u;
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86)) && !defined(_M_ARM64) && !defined(_M_ARM64EC)
    int info[4] = {0, 0, 0, 0};
    __cpuid(info, 1);
    return (info[2] & (1 << 29)) != 0;
#else
    return false;
#endif
}

[[nodiscard]] bool HasCplmAvx2FmaSupport() noexcept {
    static const bool supported = DetectCplmAvx2FmaOnce();
    return supported;
}

[[nodiscard]] bool HasCplmAvx2FmaF16cSupport() noexcept {
    static const bool supported = DetectCplmAvx2FmaF16cOnce();
    return supported;
}

thread_local bool g_force_cplm_scalar_for_test = false;

[[nodiscard]] inline bool UseCplmAvx2() noexcept {
    return !g_force_cplm_scalar_for_test && HasCplmAvx2FmaSupport();
}

// ---- Baseline-TU scalar fallbacks & ISA-dispatched CPLM helpers (Orphan #1 fix) ----

[[nodiscard]] float ScalarCplmDot(const float* a, const float* b, std::size_t dim) noexcept {
    float s = 0.0F;
    for (std::size_t i = 0u; i < dim; ++i) s += a[i] * b[i];
    return s;
}

[[nodiscard]] inline float DispatchCplmDot(const float* a, const float* b, std::size_t dim) noexcept {
    return UseCplmAvx2() ? detail::Avx2CplmDot(a, b, dim) : ScalarCplmDot(a, b, dim);
}

inline void DispatchCplmMatVec(const float* w, const float* x, std::size_t rows, std::size_t cols,
                               float* out) noexcept {
    if (UseCplmAvx2()) {
        detail::Avx2CplmMatVec(w, x, rows, cols, out);
        return;
    }
    for (std::size_t r = 0u; r < rows; ++r) {
        out[r] = ScalarCplmDot(w + r * cols, x, cols);
    }
}

inline void DispatchCplmPointerDots(const float* q, const float* keys, std::size_t n_keys,
                                    std::size_t dim, float scale, float* out_scores) noexcept {
    if (UseCplmAvx2()) {
        detail::Avx2CplmPointerDots(q, keys, n_keys, dim, scale, out_scores);
        return;
    }
    for (std::size_t j = 0u; j < n_keys; ++j) {
        out_scores[j] = ScalarCplmDot(q, keys + j * dim, dim) * scale;
    }
}

[[nodiscard]] detail::CplmVocabStatsRaw ComputeCplmVocabStatsWithMode(
    const float* logits, std::size_t vocab_size,
    const std::uint32_t* seen_gen, std::uint32_t cur_gen,
    bool use_avx2) noexcept {
    if (use_avx2) {
        return detail::Avx2CplmVocabStats(logits, vocab_size, seen_gen, cur_gen);
    }
    detail::CplmVocabStatsRaw out{};
    const float neg_inf = -std::numeric_limits<float>::infinity();
    out.top1 = neg_inf;
    out.top2 = neg_inf;
    out.unseen_max = neg_inf;
    if (vocab_size == 0u) return out;
    float top1 = neg_inf;
    float top2 = neg_inf;
    std::int32_t top1_idx = 0;
    float unseen_max = neg_inf;
    int has_finite = 0;
    int has_unseen = 0;
    for (std::size_t v = 0u; v < vocab_size; ++v) {
        const float z = logits[v];
        if (!std::isfinite(z)) continue;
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
    out.top2 = (vocab_size >= 2u) ? top2 : top1;
    out.top1_idx = top1_idx;
    out.unseen_max = unseen_max;
    out.has_finite = has_finite;
    out.has_unseen = has_unseen;
    if (!has_finite) return out;
    float s = 0.0F;
    float t = 0.0F;
    float s_unseen = 0.0F;
    for (std::size_t v = 0u; v < vocab_size; ++v) {
        const float z = logits[v];
        if (!std::isfinite(z)) continue;
        const float d = std::max(z - top1, -120.0F);
        const float e = std::exp(d);
        s += e;
        t -= d * e;
        if (seen_gen != nullptr && has_unseen && seen_gen[v] != cur_gen) {
            const float du = std::max(z - unseen_max, -120.0F);
            s_unseen += std::exp(du);
        }
    }
    out.sum_exp = s;
    out.sum_neg_d_exp = t;
    out.unseen_sum_exp = s_unseen;
    return out;
}

[[nodiscard]] inline detail::CplmVocabStatsRaw DispatchCplmVocabStats(
    const float* logits, std::size_t vocab_size,
    const std::uint32_t* seen_gen, std::uint32_t cur_gen) noexcept {
    return ComputeCplmVocabStatsWithMode(logits, vocab_size, seen_gen, cur_gen, UseCplmAvx2());
}

inline void DispatchCplmFillBaseLogProbs(const float* logits, std::size_t vocab_size,
                                         float base_offset, float* out_lp) noexcept {
    if (UseCplmAvx2()) {
        detail::Avx2CplmFillBaseLogProbs(logits, vocab_size, base_offset, out_lp);
        return;
    }
    for (std::size_t v = 0u; v < vocab_size; ++v) out_lp[v] = logits[v] + base_offset;
}

inline void DispatchCplmAddCenteredPrior(const float* src_logits, std::size_t vocab_size,
                                         float centering_bias, float prior_scale,
                                         const float* unigram_prior, const float* lm_delta_bias,
                                         float* dst_logits) noexcept {
    if (UseCplmAvx2()) {
        detail::Avx2CplmAddCenteredPrior(src_logits, vocab_size, centering_bias, prior_scale,
                                         unigram_prior, lm_delta_bias, dst_logits);
        return;
    }
    for (std::size_t v = 0u; v < vocab_size; ++v) {
        dst_logits[v] = src_logits[v] + centering_bias + prior_scale * unigram_prior[v] + lm_delta_bias[v];
    }
}

inline void DispatchCplmApplySupportTilt(float* lp, std::size_t vocab_size,
                                         const std::uint32_t* seen_gen, std::uint32_t cur_gen,
                                         float delta, float log_z) noexcept {
    if (UseCplmAvx2()) {
        detail::Avx2CplmApplySupportTilt(lp, vocab_size, seen_gen, cur_gen, delta, log_z);
        return;
    }
    for (std::size_t v = 0u; v < vocab_size; ++v) {
        lp[v] = (lp[v] + ((seen_gen[v] == cur_gen) ? 0.0F : delta)) - log_z;
    }
}

inline void DispatchCplmAddToUnseen(float* lp, std::size_t vocab_size,
                                    const std::uint32_t* seen_gen, std::uint32_t cur_gen,
                                    float add_unseen) noexcept {
    if (UseCplmAvx2()) {
        detail::Avx2CplmAddToUnseen(lp, vocab_size, seen_gen, cur_gen, add_unseen);
        return;
    }
    for (std::size_t v = 0u; v < vocab_size; ++v) {
        if (seen_gen[v] != cur_gen) lp[v] += add_unseen;
    }
}

void ScalarPackCplmQ8_0(const float* src, std::size_t num_blocks32, CplmPointerBlockQ8_0* dst) noexcept {
    for (std::size_t b = 0; b < num_blocks32; ++b) {
        const float* x = src + b * 32u;
        float amax = 0.0F;
        bool nonfinite = false;
        for (std::size_t i = 0; i < 32u; ++i) {
            if (!std::isfinite(x[i])) {
                nonfinite = true;
                break;
            }
            amax = std::max(amax, std::fabs(x[i]));
        }
        if (nonfinite) {
            dst[b].d = std::numeric_limits<float>::quiet_NaN();
            std::memset(dst[b].qs, 0, sizeof(dst[b].qs));
            continue;
        }
        const float d = amax / 127.0F;
        const float inv = (d >= 1.17549435e-38F) ? (1.0F / d) : 0.0F;
        dst[b].d = d;
        for (std::size_t i = 0; i < 32u; ++i) {
            const float r = std::clamp(x[i] * inv, -127.0F, 127.0F);
            const int q = static_cast<int>(std::nearbyint(r));
            dst[b].qs[i] = static_cast<std::int8_t>(std::clamp(q, -127, 127));
        }
    }
}

[[nodiscard]] float ScalarDotCplmQ8_0(const CplmPointerBlockQ8_0* a, const CplmPointerBlockQ8_0* b,
                                      std::size_t num_blocks32) noexcept {
    float sum = 0.0F;
    for (std::size_t i = 0; i < num_blocks32; ++i) {
        int acc = 0;
        for (std::size_t j = 0; j < 32u; ++j) {
            acc += static_cast<int>(a[i].qs[j]) * static_cast<int>(b[i].qs[j]);
        }
        sum += static_cast<float>(acc) * (a[i].d * b[i].d);
    }
    return sum;
}

void ScalarPointerDotsCplmQ8_0(const CplmPointerBlockQ8_0* q_blocks, const CplmPointerBlockQ8_0* keys,
                               std::size_t n_keys, std::size_t num_blocks32, float scale,
                               float* out_scores) noexcept {
    for (std::size_t j = 0; j < n_keys; ++j) {
        out_scores[j] = scale * ScalarDotCplmQ8_0(q_blocks, keys + j * num_blocks32, num_blocks32);
    }
}

// ---- Numeric helpers ----

[[nodiscard]] inline float Softplus(float x) noexcept {
    if (x > 20.0F) return x;
    if (x < -20.0F) return std::exp(x);
    return std::log1p(std::exp(x));
}

[[nodiscard]] inline float Silu(float x) noexcept {
    if (x >= 0.0F) {
        const float e = std::exp(-x);
        return x / (1.0F + e);
    }
    const float e = std::exp(x);
    return x * e / (1.0F + e);
}

[[nodiscard]] inline float LogSigmoid(float x) noexcept {
    if (x >= 0.0F) {
        return -std::log1p(std::exp(-x));
    }
    return x - std::log1p(std::exp(x));
}

[[nodiscard]] inline float Sigmoid(float x) noexcept {
    if (x >= 0.0F) {
        const float e = std::exp(-x);
        return 1.0F / (1.0F + e);
    }
    const float e = std::exp(x);
    return e / (1.0F + e);
}

[[nodiscard]] inline float LogAddExp(float a, float b) noexcept {
    const float neg_inf = -std::numeric_limits<float>::infinity();
    if (a == neg_inf) return b;
    if (b == neg_inf) return a;
    if (a >= b) {
        return a + std::log1p(std::exp(b - a));
    }
    return b + std::log1p(std::exp(a - b));
}

// Exact Wave-13A MKN_U16 log2 fixed-point decode (`orrery/cplm_lexical.py:149-160`).
// Code 0 is reserved and rejected at load/build time.
[[nodiscard]] inline float DecodeMknU16(std::uint16_t code, bool is_uni) noexcept {
    const double rate = is_uni ? 3072.0 : 2048.0;
    const double offset = is_uni ? 21.0 : 18.0;
    return static_cast<float>(std::exp2((static_cast<double>(code) - 1.0) / rate - offset));
}

// Exact Orrery `cplm_novel_lex_gate_in_features` width (`modeling_orrery.py:7566-7752`).
[[nodiscard]] inline std::size_t ExpectedNovelLexGateWidth(const CplmConfig& cfg) noexcept {
    if (cfg.use_dirichlet_backoff) {
        std::size_t extra = cfg.use_skip_bigram ? 6u : 4u;
        if (cfg.use_rich_lex_gate) {
            extra += cfg.use_skip_bigram ? 3u : 2u;  // `cards`: bi, uni [, skip]
        }
        return 12u + extra;
    }
    if (cfg.use_rich_lex_gate) {
        return 12u + (cfg.use_skip_bigram ? 9u : 6u);
    }
    return 12u + (cfg.use_skip_bigram ? 3u : 2u);
}

[[nodiscard]] inline bool ValidateMorphCsr(const std::vector<std::int16_t>& stem_of_tok,
                                           const std::vector<std::uint16_t>& indptr,
                                           const std::vector<std::uint16_t>& members,
                                           std::size_t vocab_size,
                                           std::int32_t sep_token_id,
                                           std::string& err_out) {
    if (stem_of_tok.size() != vocab_size) {
        err_out = "CPLM morph_stem_of_tok length must equal vocab_size";
        return false;
    }
    if (indptr.empty()) {
        err_out = "CPLM morph_indptr must have length >= 1";
        return false;
    }
    if (indptr.front() != 0u || static_cast<std::size_t>(indptr.back()) != members.size()) {
        err_out = "CPLM morph_indptr endpoints must match [0, len(morph_members)]";
        return false;
    }
    const std::size_t num_classes = indptr.size() - 1u;
    if (num_classes > 32767u) {
        err_out = "CPLM morph_indptr class count exceeds INT16_MAX (32767)";
        return false;
    }
    if (num_classes == 0u) {
        for (std::int16_t s : stem_of_tok) {
            if (s != -1) {
                err_out = "CPLM morph_stem_of_tok has non-negative stem with 0 classes";
                return false;
            }
        }
        return true;
    }
    std::size_t eligible = 0u;
    for (std::size_t t = 0u; t < vocab_size; ++t) {
        const std::int32_t s = stem_of_tok[t];
        if (s < -1 || (s >= 0 && static_cast<std::size_t>(s) >= num_classes)) {
            err_out = "CPLM morph_stem_of_tok entry out of [-1, num_classes)";
            return false;
        }
        if (s >= 0) ++eligible;
    }
    if (sep_token_id >= 0 && static_cast<std::size_t>(sep_token_id) < vocab_size &&
        stem_of_tok[static_cast<std::size_t>(sep_token_id)] != -1) {
        err_out = "CPLM morph_stem_of_tok[bos_token_id] must be -1";
        return false;
    }
    if (eligible != members.size()) {
        err_out = "CPLM morph_members length does not match eligible token count";
        return false;
    }
    std::vector<std::uint8_t> seen(vocab_size, 0u);
    for (std::size_t c = 0u; c < num_classes; ++c) {
        const std::size_t beg = indptr[c];
        const std::size_t end = indptr[c + 1u];
        if (end <= beg) {
            err_out = "CPLM morph_indptr contains an empty or decreasing stem class";
            return false;
        }
        for (std::size_t idx = beg; idx < end; ++idx) {
            const std::size_t tok = members[idx];
            if (tok >= vocab_size || seen[tok] != 0u ||
                stem_of_tok[tok] != static_cast<std::int16_t>(c)) {
                err_out = "CPLM morph_members contains invalid, duplicate, or mismatched token ID";
                return false;
            }
            seen[tok] = 1u;
        }
    }
    return true;
}

[[nodiscard]] inline float Bf16ToFp32Cplm(std::uint16_t b) noexcept {
    return std::bit_cast<float>(static_cast<std::uint32_t>(b) << 16u);
}

[[nodiscard]] inline float Fp16ToFp32Cplm(std::uint16_t h) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(h >> 15u) << 31u;
    const std::uint32_t exp = (static_cast<std::uint32_t>(h) >> 10u) & 0x1Fu;
    const std::uint32_t mant = static_cast<std::uint32_t>(h) & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) {
            return std::bit_cast<float>(sign);
        }
        // Subnormal IEEE FP16 -> normalized FP32.
        float v = std::ldexp(static_cast<float>(mant), -24);
        return sign != 0u ? -v : v;
    }
    if (exp == 31u) {
        const std::uint32_t u = sign | 0x7F800000u | (mant << 13u);
        return std::bit_cast<float>(u);
    }
    const std::uint32_t u = sign | ((exp + 112u) << 23u) | (mant << 13u);
    return std::bit_cast<float>(u);
}

inline void RmsNormInPlace(float* x, const float* weight_opt, std::size_t dim, float eps) noexcept {
    double sum_sq = 0.0;
    for (std::size_t i = 0; i < dim; ++i) {
        const double v = static_cast<double>(x[i]);
        sum_sq += v * v;
    }
    const float inv_rms = static_cast<float>(1.0 / std::sqrt(sum_sq / static_cast<double>(dim) + static_cast<double>(eps)));
    if (weight_opt != nullptr) {
        for (std::size_t i = 0; i < dim; ++i) {
            x[i] = (x[i] * inv_rms) * weight_opt[i];
        }
    } else {
        for (std::size_t i = 0; i < dim; ++i) {
            x[i] *= inv_rms;
        }
    }
}

// Split-half RoPE matching `modeling_orrery.py:apply_rope`:
//   x1 = x[0..half), x2 = x[half..dim)
//   out[i]        = x1 * cos - x2 * sin
//   out[i + half] = x2 * cos + x1 * sin
inline void ApplySplitHalfRopeInPlace(float* x, std::size_t rope_dim, std::int32_t doc_pos,
                                      std::span<const float> inv_freq) noexcept {
    const std::size_t half = rope_dim / 2u;
    const float pos = static_cast<float>(doc_pos);
    for (std::size_t i = 0; i < half; ++i) {
        const float angle = pos * inv_freq[i];
        if (!std::isfinite(angle)) {
            continue;
        }
        const float c = std::cos(angle);
        const float s = std::sin(angle);
        const float x1 = x[i];
        const float x2 = x[i + half];
        x[i] = x1 * c - x2 * s;
        x[i + half] = x2 * c + x1 * s;
    }
}

[[nodiscard]] inline std::uint64_t ReadLeU64(const std::uint8_t* p) noexcept {
    std::uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<std::uint64_t>(p[i]) << (8 * i);
    }
    return v;
}

[[nodiscard]] inline std::int64_t ReadLeI64(const std::uint8_t* p) noexcept {
    return std::bit_cast<std::int64_t>(ReadLeU64(p));
}

[[nodiscard]] inline std::uint16_t ReadLeU16(const std::uint8_t* p) noexcept {
    return static_cast<std::uint16_t>(static_cast<std::uint16_t>(p[0]) |
                                      (static_cast<std::uint16_t>(p[1]) << 8u));
}

[[nodiscard]] inline std::uint32_t ReadLeU32(const std::uint8_t* p) noexcept {
    return static_cast<std::uint32_t>(p[0]) |
           (static_cast<std::uint32_t>(p[1]) << 8u) |
           (static_cast<std::uint32_t>(p[2]) << 16u) |
           (static_cast<std::uint32_t>(p[3]) << 24u);
}

[[nodiscard]] inline std::int32_t ReadLeI32(const std::uint8_t* p) noexcept {
    return std::bit_cast<std::int32_t>(ReadLeU32(p));
}

// ---- Strict minimal JSON parser for safetensors header ----

struct JsonValue {
    enum class Kind { Null, Bool, Int, String, Array, Object };
    Kind kind = Kind::Null;
    bool bool_val = false;
    std::uint64_t uint_val = 0;
    std::string str_val;
    std::vector<JsonValue> arr_val;
    std::map<std::string, JsonValue> obj_val;
};

// Strict RFC 3629 UTF-8 validator shared by outer header and inner receipt JSON parsers.
bool ConsumeValidUtf8Byte(unsigned char uc,
                          const char* data,
                          std::size_t size,
                          std::size_t& pos,
                          std::string& out,
                          std::string& err) {
    if (uc < 0x80u) {
        out.push_back(static_cast<char>(uc));
        return true;
    }
    auto is_cont = [](unsigned char b) noexcept -> bool { return (b & 0xC0u) == 0x80u; };
    if (uc >= 0xC2u && uc <= 0xDFu) {
        if (size - pos < 1u) {
            err = "truncated 2-byte UTF-8 sequence in JSON string";
            return false;
        }
        const unsigned char b1 = static_cast<unsigned char>(data[pos++]);
        if (!is_cont(b1)) {
            err = "invalid 2-byte UTF-8 continuation in JSON string";
            return false;
        }
        out.push_back(static_cast<char>(uc));
        out.push_back(static_cast<char>(b1));
        return true;
    }
    if (uc >= 0xE0u && uc <= 0xEFu) {
        if (size - pos < 2u) {
            err = "truncated 3-byte UTF-8 sequence in JSON string";
            return false;
        }
        const unsigned char b1 = static_cast<unsigned char>(data[pos++]);
        const unsigned char b2 = static_cast<unsigned char>(data[pos++]);
        if (!is_cont(b1) || !is_cont(b2) ||
            (uc == 0xE0u && b1 < 0xA0u) ||
            (uc == 0xEDu && b1 > 0x9Fu)) {
            err = "invalid 3-byte UTF-8 sequence in JSON string";
            return false;
        }
        out.push_back(static_cast<char>(uc));
        out.push_back(static_cast<char>(b1));
        out.push_back(static_cast<char>(b2));
        return true;
    }
    if (uc >= 0xF0u && uc <= 0xF4u) {
        if (size - pos < 3u) {
            err = "truncated 4-byte UTF-8 sequence in JSON string";
            return false;
        }
        const unsigned char b1 = static_cast<unsigned char>(data[pos++]);
        const unsigned char b2 = static_cast<unsigned char>(data[pos++]);
        const unsigned char b3 = static_cast<unsigned char>(data[pos++]);
        if (!is_cont(b1) || !is_cont(b2) || !is_cont(b3) ||
            (uc == 0xF0u && b1 < 0x90u) ||
            (uc == 0xF4u && b1 > 0x8Fu)) {
            err = "invalid 4-byte UTF-8 sequence in JSON string";
            return false;
        }
        out.push_back(static_cast<char>(uc));
        out.push_back(static_cast<char>(b1));
        out.push_back(static_cast<char>(b2));
        out.push_back(static_cast<char>(b3));
        return true;
    }
    err = "invalid UTF-8 lead byte in JSON string";
    return false;
}

// Strict canonical RFC 4648 Base64 decoder (no whitespace, canonical padding bits & re-encode).
bool DecodeCanonicalBase64(std::string_view input, std::vector<std::uint8_t>& out) {
    out.clear();
    if (input.empty() || (input.size() % 4u) != 0u) return false;
    auto b64_val = [](unsigned char c) noexcept -> int {
        if (c >= 'A' && c <= 'Z') return static_cast<int>(c - 'A');
        if (c >= 'a' && c <= 'z') return static_cast<int>(c - 'a' + 26);
        if (c >= '0' && c <= '9') return static_cast<int>(c - '0' + 52);
        if (c == '+') return 62;
        if (c == '/') return 63;
        return -1;
    };
    const std::size_t n = input.size();
    std::size_t pad = 0u;
    if (input[n - 1u] == '=') ++pad;
    if (input[n - 2u] == '=') ++pad;
    if (pad > 2u) return false;
    out.reserve((n / 4u) * 3u - pad);
    for (std::size_t i = 0u; i < n; i += 4u) {
        const bool last = (i + 4u == n);
        const int v0 = b64_val(static_cast<unsigned char>(input[i]));
        const int v1 = b64_val(static_cast<unsigned char>(input[i + 1u]));
        if (v0 < 0 || v1 < 0) return false;
        const bool p2 = (input[i + 2u] == '=');
        const bool p3 = (input[i + 3u] == '=');
        if (!last && (p2 || p3)) return false;
        if (p2 && !p3) return false;
        const int v2 = p2 ? 0 : b64_val(static_cast<unsigned char>(input[i + 2u]));
        const int v3 = p3 ? 0 : b64_val(static_cast<unsigned char>(input[i + 3u]));
        if (v2 < 0 || v3 < 0) return false;
        if (p2 && (v1 & 0x0F) != 0) return false;
        if (!p2 && p3 && (v2 & 0x03) != 0) return false;
        const std::uint32_t triple =
            (static_cast<std::uint32_t>(v0) << 18u) |
            (static_cast<std::uint32_t>(v1) << 12u) |
            (static_cast<std::uint32_t>(v2) << 6u) |
            static_cast<std::uint32_t>(v3);
        out.push_back(static_cast<std::uint8_t>((triple >> 16u) & 0xFFu));
        if (!p2) out.push_back(static_cast<std::uint8_t>((triple >> 8u) & 0xFFu));
        if (!p3) out.push_back(static_cast<std::uint8_t>(triple & 0xFFu));
    }
    return true;
}

class StrictJsonParser {
public:
    StrictJsonParser(const char* data, std::size_t size) : data_(data), size_(size) {}

    bool Parse(JsonValue& out, std::string& err) {
        SkipWs();
        if (!ParseValue(out, 0, err)) {
            return false;
        }
        SkipWs();
        if (pos_ != size_) {
            err = "trailing bytes after safetensors JSON header";
            return false;
        }
        return true;
    }

private:
    static constexpr int kMaxDepth = 16;

    void SkipWs() noexcept {
        while (pos_ < size_) {
            const char c = data_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    static bool ParseHex4(const char* p, std::uint32_t& out) noexcept {
        std::uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = p[i];
            std::uint32_t d = 0;
            if (c >= '0' && c <= '9') d = static_cast<std::uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') d = static_cast<std::uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') d = static_cast<std::uint32_t>(c - 'A' + 10);
            else return false;
            v = (v << 4u) | d;
        }
        out = v;
        return true;
    }

    static void AppendUtf8(std::string& s, std::uint32_t cp) {
        if (cp <= 0x7Fu) {
            s.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            s.push_back(static_cast<char>(0xC0u | (cp >> 6u)));
            s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            s.push_back(static_cast<char>(0xE0u | (cp >> 12u)));
            s.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
            s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            s.push_back(static_cast<char>(0xF0u | (cp >> 18u)));
            s.push_back(static_cast<char>(0x80u | ((cp >> 12u) & 0x3Fu)));
            s.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
            s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    bool ParseString(std::string& out, std::string& err) {
        if (pos_ >= size_ || data_[pos_] != '"') {
            err = "expected JSON string";
            return false;
        }
        ++pos_;
        out.clear();
        while (pos_ < size_) {
            const unsigned char uc = static_cast<unsigned char>(data_[pos_++]);
            if (uc == '"') {
                return true;
            }
            if (uc < 0x20u) {
                err = "unescaped control character in JSON string";
                return false;
            }
            if (uc == '\\') {
                if (pos_ >= size_) {
                    err = "truncated JSON escape";
                    return false;
                }
                const char esc = data_[pos_++];
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > size_) {
                            err = "truncated \\u escape";
                            return false;
                        }
                        std::uint32_t cp = 0;
                        if (!ParseHex4(data_ + pos_, cp)) {
                            err = "invalid \\u hex escape";
                            return false;
                        }
                        pos_ += 4;
                        if (cp >= 0xD800u && cp <= 0xDBFFu) {
                            if (pos_ + 6 > size_ || data_[pos_] != '\\' || data_[pos_ + 1] != 'u') {
                                err = "unpaired UTF-16 high surrogate in JSON string";
                                return false;
                            }
                            std::uint32_t low = 0;
                            if (!ParseHex4(data_ + pos_ + 2, low) || low < 0xDC00u || low > 0xDFFFu) {
                                err = "invalid UTF-16 low surrogate in JSON string";
                                return false;
                            }
                            pos_ += 6;
                            cp = 0x10000u + (((cp - 0xD800u) << 10u) | (low - 0xDC00u));
                        } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                            err = "unexpected UTF-16 low surrogate in JSON string";
                            return false;
                        }
                        AppendUtf8(out, cp);
                        break;
                    }
                    default:
                        err = "invalid JSON escape sequence";
                        return false;
                }
            } else if (!ConsumeValidUtf8Byte(uc, data_, size_, pos_, out, err)) {
                return false;
            }
        }
        err = "unterminated JSON string";
        return false;
    }

    bool ParseUInt(std::uint64_t& out, std::string& err) {
        if (pos_ >= size_) {
            err = "expected JSON integer";
            return false;
        }
        const char first = data_[pos_];
        if (first < '0' || first > '9') {
            err = "expected non-negative JSON integer";
            return false;
        }
        if (first == '0' && pos_ + 1 < size_ && data_[pos_ + 1] >= '0' && data_[pos_ + 1] <= '9') {
            err = "leading zero in JSON integer";
            return false;
        }
        std::uint64_t v = 0;
        while (pos_ < size_) {
            const char c = data_[pos_];
            if (c < '0' || c > '9') break;
            const std::uint64_t d = static_cast<std::uint64_t>(c - '0');
            if (v > (std::numeric_limits<std::uint64_t>::max() - d) / 10u) {
                err = "JSON integer overflow";
                return false;
            }
            v = v * 10u + d;
            ++pos_;
        }
        if (pos_ < size_ && (data_[pos_] == '.' || data_[pos_] == 'e' || data_[pos_] == 'E')) {
            err = "floating-point numbers are not allowed in safetensors header";
            return false;
        }
        out = v;
        return true;
    }

    bool ParseValue(JsonValue& out, int depth, std::string& err) {
        if (depth > kMaxDepth) {
            err = "JSON nesting depth exceeded";
            return false;
        }
        SkipWs();
        if (pos_ >= size_) {
            err = "unexpected end of JSON header";
            return false;
        }
        const char c = data_[pos_];
        if (c == '{') {
            ++pos_;
            out = JsonValue{};
            out.kind = JsonValue::Kind::Object;
            SkipWs();
            if (pos_ < size_ && data_[pos_] == '}') {
                ++pos_;
                return true;
            }
            while (true) {
                SkipWs();
                std::string key;
                if (!ParseString(key, err)) return false;
                if (out.obj_val.find(key) != out.obj_val.end()) {
                    err = "duplicate key '" + key + "' in safetensors JSON header";
                    return false;
                }
                SkipWs();
                if (pos_ >= size_ || data_[pos_] != ':') {
                    err = "expected ':' after JSON object key";
                    return false;
                }
                ++pos_;
                JsonValue val;
                if (!ParseValue(val, depth + 1, err)) return false;
                out.obj_val.emplace(std::move(key), std::move(val));
                SkipWs();
                if (pos_ >= size_) {
                    err = "unterminated JSON object";
                    return false;
                }
                if (data_[pos_] == ',') {
                    ++pos_;
                    continue;
                }
                if (data_[pos_] == '}') {
                    ++pos_;
                    return true;
                }
                err = "expected ',' or '}' in JSON object";
                return false;
            }
        }
        if (c == '[') {
            ++pos_;
            out = JsonValue{};
            out.kind = JsonValue::Kind::Array;
            SkipWs();
            if (pos_ < size_ && data_[pos_] == ']') {
                ++pos_;
                return true;
            }
            while (true) {
                JsonValue elem;
                if (!ParseValue(elem, depth + 1, err)) return false;
                out.arr_val.push_back(std::move(elem));
                SkipWs();
                if (pos_ >= size_) {
                    err = "unterminated JSON array";
                    return false;
                }
                if (data_[pos_] == ',') {
                    ++pos_;
                    continue;
                }
                if (data_[pos_] == ']') {
                    ++pos_;
                    return true;
                }
                err = "expected ',' or ']' in JSON array";
                return false;
            }
        }
        if (c == '"') {
            out = JsonValue{};
            out.kind = JsonValue::Kind::String;
            return ParseString(out.str_val, err);
        }
        if (c >= '0' && c <= '9') {
            out = JsonValue{};
            out.kind = JsonValue::Kind::Int;
            return ParseUInt(out.uint_val, err);
        }
        if (pos_ + 4 <= size_ && std::memcmp(data_ + pos_, "null", 4) == 0) {
            pos_ += 4;
            out = JsonValue{};
            out.kind = JsonValue::Kind::Null;
            return true;
        }
        if (pos_ + 4 <= size_ && std::memcmp(data_ + pos_, "true", 4) == 0) {
            pos_ += 4;
            out = JsonValue{};
            out.kind = JsonValue::Kind::Bool;
            out.bool_val = true;
            return true;
        }
        if (pos_ + 5 <= size_ && std::memcmp(data_ + pos_, "false", 5) == 0) {
            pos_ += 5;
            out = JsonValue{};
            out.kind = JsonValue::Kind::Bool;
            out.bool_val = false;
            return true;
        }
        err = "unexpected token in safetensors JSON header";
        return false;
    }

    const char* data_;
    std::size_t size_;
    std::size_t pos_ = 0;
};

struct TensorEntry {
    std::string dtype;
    std::size_t elem_bytes = 0;
    std::vector<std::uint64_t> shape;
    std::uint64_t begin = 0;
    std::uint64_t end = 0;
};

[[nodiscard]] bool ParseBoolMeta(const std::map<std::string, std::string>& meta, const char* key,
                                 bool default_val, bool& out, std::string& err) {
    const auto it = meta.find(key);
    if (it == meta.end()) {
        out = default_val;
        return true;
    }
    if (it->second == "1") {
        out = true;
        return true;
    }
    if (it->second == "0") {
        out = false;
        return true;
    }
    err = std::string("CPLM metadata '") + key + "' must be '0' or '1', got '" + it->second + "'";
    return false;
}

[[nodiscard]] bool ParseU64Strict(const std::string& s, std::uint64_t& out) noexcept {
    if (s.empty()) return false;
    std::uint64_t v = 0;
    for (char c : s) {
        if (c < '0' || c > '9') return false;
        const std::uint64_t d = static_cast<std::uint64_t>(c - '0');
        if (v > (std::numeric_limits<std::uint64_t>::max() - d) / 10u) return false;
        v = v * 10u + d;
    }
    out = v;
    return true;
}

[[nodiscard]] bool ParseI32Strict(const std::string& s, std::int32_t& out) noexcept {
    if (s.empty()) return false;
    bool neg = false;
    std::size_t idx = 0;
    if (s[0] == '-') {
        neg = true;
        idx = 1;
    }
    if (idx >= s.size()) return false;
    std::uint64_t mag = 0;
    for (; idx < s.size(); ++idx) {
        const char c = s[idx];
        if (c < '0' || c > '9') return false;
        mag = mag * 10u + static_cast<std::uint64_t>(c - '0');
        if (mag > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()) + (neg ? 1u : 0u)) {
            return false;
        }
    }
    if (neg) {
        out = (mag == static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()) + 1u)
                  ? std::numeric_limits<std::int32_t>::min()
                  : -static_cast<std::int32_t>(mag);
    } else {
        out = static_cast<std::int32_t>(mag);
    }
    return true;
}

[[nodiscard]] bool ParseDoubleStrict(const std::string& s, double& out) noexcept {
    if (s.empty()) return false;
    char* end_ptr = nullptr;
    const double v = std::strtod(s.c_str(), &end_ptr);
    if (end_ptr != s.c_str() + s.size() || !std::isfinite(v)) {
        return false;
    }
    out = v;
    return true;
}

[[nodiscard]] bool CheckedMulSize(std::uint64_t a, std::uint64_t b, std::uint64_t& out) noexcept {
    if (a == 0u || b == 0u) {
        out = 0u;
        return true;
    }
    if (a > std::numeric_limits<std::uint64_t>::max() / b) {
        return false;
    }
    out = a * b;
    return true;
}

[[nodiscard]] bool DecodeTensorToFp32(const std::string& name, const TensorEntry& entry,
                                      const std::uint8_t* payload,
                                      const std::vector<std::uint64_t>& expected_shape,
                                      std::vector<float>& out, std::string& err) {
    if (entry.shape != expected_shape) {
        err = "CPLM tensor '" + name + "' has unexpected shape (rank " +
              std::to_string(entry.shape.size()) + " vs expected " +
              std::to_string(expected_shape.size()) + ")";
        return false;
    }
    std::uint64_t n_elems = 1u;
    for (std::uint64_t dim : entry.shape) {
        if (!CheckedMulSize(n_elems, dim, n_elems)) {
            err = "CPLM tensor '" + name + "' element count overflow";
            return false;
        }
    }
    const std::size_t n = static_cast<std::size_t>(n_elems);
    out.resize(n);
    const std::uint8_t* src = payload + entry.begin;
    if (entry.dtype == "F32") {
        for (std::size_t i = 0; i < n; ++i) {
            const float f = std::bit_cast<float>(ReadLeU32(src + i * 4u));
            if (!std::isfinite(f)) {
                err = "CPLM tensor '" + name + "' contains non-finite value";
                return false;
            }
            out[i] = f;
        }
    } else if (entry.dtype == "BF16") {
        for (std::size_t i = 0; i < n; ++i) {
            const float f = Bf16ToFp32Cplm(ReadLeU16(src + i * 2u));
            if (!std::isfinite(f)) {
                err = "CPLM tensor '" + name + "' contains non-finite value";
                return false;
            }
            out[i] = f;
        }
    } else if (entry.dtype == "F16") {
        for (std::size_t i = 0; i < n; ++i) {
            const float f = Fp16ToFp32Cplm(ReadLeU16(src + i * 2u));
            if (!std::isfinite(f)) {
                err = "CPLM tensor '" + name + "' contains non-finite value";
                return false;
            }
            out[i] = f;
        }
    } else {
        err = "CPLM tensor '" + name + "' has unsupported dtype '" + entry.dtype + "'";
        return false;
    }
    return true;
}

[[nodiscard]] bool DecodeScalarToFp32(const std::string& name, const TensorEntry& entry,
                                      const std::uint8_t* payload, bool allow_len1_1d,
                                      float& out, std::string& err) {
    const bool is_0d = entry.shape.empty();
    const bool is_1d_one = allow_len1_1d && entry.shape.size() == 1u && entry.shape[0] == 1u;
    if (!is_0d && !is_1d_one) {
        err = "CPLM scalar tensor '" + name + "' has unexpected shape";
        return false;
    }
    std::vector<float> tmp;
    if (!DecodeTensorToFp32(name, entry, payload, entry.shape, tmp, err)) {
        return false;
    }
    if (tmp.size() != 1u || !std::isfinite(tmp[0])) {
        err = "CPLM scalar tensor '" + name + "' is non-finite";
        return false;
    }
    out = tmp[0];
    return true;
}

[[nodiscard]] bool DecodeTensorToI64(const std::string& name, const TensorEntry& entry,
                                     const std::uint8_t* payload,
                                     std::vector<std::int64_t>& out, std::string& err) {
    if (entry.dtype != "I64") {
        err = "CPLM integer tensor '" + name + "' must have dtype I64, got '" + entry.dtype + "'";
        return false;
    }
    if (entry.shape.size() != 1u) {
        err = "CPLM integer tensor '" + name + "' must be 1-D";
        return false;
    }
    const std::size_t n = static_cast<std::size_t>(entry.shape[0]);
    out.resize(n);
    const std::uint8_t* src = payload + entry.begin;
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = ReadLeI64(src + i * 8u);
    }
    return true;
}

[[nodiscard]] bool DecodeTensorToI32(const std::string& name, const TensorEntry& entry,
                                     const std::uint8_t* payload,
                                     const std::vector<std::uint64_t>& expected_shape,
                                     std::vector<std::int32_t>& out, std::string& err) {
    if (entry.dtype != "I32") {
        err = "CPLM integer tensor '" + name + "' must have dtype I32, got '" + entry.dtype + "'";
        return false;
    }
    if (entry.shape != expected_shape) {
        err = "CPLM integer tensor '" + name + "' has unexpected shape";
        return false;
    }
    std::uint64_t n_elems = 1u;
    for (std::uint64_t dim : entry.shape) {
        if (!CheckedMulSize(n_elems, dim, n_elems)) {
            err = "CPLM integer tensor '" + name + "' element count overflow";
            return false;
        }
    }
    const std::size_t n = static_cast<std::size_t>(n_elems);
    out.resize(n);
    const std::uint8_t* src = payload + entry.begin;
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = ReadLeI32(src + i * 4u);
    }
    return true;
}

}  // namespace

// ---- CplmCsrLexTable ----

bool CplmCsrLexTable::build_bigram_directory(std::uint32_t vocab_size) noexcept {
    if (!is_bigram || !compact_u16_vocab || vocab_size == 0u || vocab_size > 65536u) {
        return false;
    }
    if (rows == 0u) {
        if (!keys_bi_u32.empty() || !prev_offsets.empty() || !cur_keys_u16.empty()) {
            return false;
        }
        dir_vocab_size = 0u;
        return true;
    }
    if (!prev_offsets.empty() || !cur_keys_u16.empty()) {
        // Already built: validate consistency with vocab_size without mutating.
        return keys_bi_u32.empty() && dir_vocab_size == vocab_size &&
               prev_offsets.size() == static_cast<std::size_t>(vocab_size) + 1u &&
               cur_keys_u16.size() == static_cast<std::size_t>(rows) &&
               prev_offsets[0] == 0u && prev_offsets[vocab_size] == rows;
    }
    const std::size_t m = static_cast<std::size_t>(rows);
    if (keys_bi_u32.size() != m) {
        return false;
    }
    for (std::size_t i = 0u; i < m; ++i) {
        const std::uint32_t k = keys_bi_u32[i];
        if ((k >> 16u) >= vocab_size || (k & 0xFFFFu) >= vocab_size ||
            (i != 0u && keys_bi_u32[i - 1u] >= k)) {
            return false;
        }
    }
    try {
        std::vector<std::uint32_t> offsets(static_cast<std::size_t>(vocab_size) + 1u, 0u);
        std::vector<std::uint16_t> currents(m, 0u);
        std::size_t cursor = 0u;
        for (std::uint32_t p = 0u; p < vocab_size; ++p) {
            offsets[p] = static_cast<std::uint32_t>(cursor);
            while (cursor < m && (keys_bi_u32[cursor] >> 16u) == p) {
                currents[cursor] = static_cast<std::uint16_t>(keys_bi_u32[cursor] & 0xFFFFu);
                ++cursor;
            }
        }
        offsets[vocab_size] = rows;
        prev_offsets = std::move(offsets);
        cur_keys_u16 = std::move(currents);
        dir_vocab_size = vocab_size;
        // Release packed u32 keys with guaranteed 0 capacity (~639 KB saved at M_bi=385k, V=32768).
        std::vector<std::uint32_t>{}.swap(keys_bi_u32);
        return true;
    } catch (...) {
        return false;
    }
}

bool CplmCsrLexTable::find_row(std::int32_t prev_tok, std::int32_t cur_tok,
                               std::size_t& out_row, bool allow_avx2) const noexcept {
    if (rows == 0u || cur_tok < 0) {
        return false;
    }
    if (!is_bigram) {
        if (compact_u16_vocab) {
            if (static_cast<std::uint32_t>(cur_tok) > 0xFFFFu) return false;
            const auto q = static_cast<std::uint16_t>(cur_tok);
            const auto it = std::lower_bound(keys_uni_u16.begin(), keys_uni_u16.end(), q);
            if (it == keys_uni_u16.end() || *it != q) return false;
            out_row = static_cast<std::size_t>(it - keys_uni_u16.begin());
            return true;
        }
        const auto q = static_cast<std::uint32_t>(cur_tok);
        const auto it = std::lower_bound(keys_uni_u32.begin(), keys_uni_u32.end(), q);
        if (it == keys_uni_u32.end() || *it != q) return false;
        out_row = static_cast<std::size_t>(it - keys_uni_u32.begin());
        return true;
    }
    if (prev_tok < 0) {
        return false;
    }
    if (!prev_offsets.empty()) {
        const auto p = static_cast<std::uint32_t>(prev_tok);
        const auto c = static_cast<std::uint32_t>(cur_tok);
        if (p >= dir_vocab_size || c >= dir_vocab_size) return false;
        std::size_t lo = prev_offsets[p];
        std::size_t hi = prev_offsets[p + 1u];
        if (lo >= hi || hi > static_cast<std::size_t>(rows)) return false;
        const auto q = static_cast<std::uint16_t>(c);
        while (hi - lo > 32u) {
            const std::size_t mid = lo + (hi - lo) / 2u;
            if (cur_keys_u16[mid] < q) lo = mid + 1u;
            else hi = mid + 1u;  // Retain equality at mid inside [lo, hi).
        }
        if (allow_avx2 && rows >= 16u && UseCplmAvx2()) {
            return detail::Avx2CplmCsrFindU16(cur_keys_u16.data(), static_cast<std::size_t>(rows),
                                               lo, hi, q, &out_row);
        }
        const std::size_t end = hi;
        while (lo < hi) {
            const std::size_t mid = lo + (hi - lo) / 2u;
            if (cur_keys_u16[mid] < q) lo = mid + 1u;
            else hi = mid;
        }
        if (lo == end || cur_keys_u16[lo] != q) return false;
        out_row = lo;
        return true;
    }
    if (compact_u16_vocab) {
        if (static_cast<std::uint32_t>(prev_tok) > 0xFFFFu ||
            static_cast<std::uint32_t>(cur_tok) > 0xFFFFu) {
            return false;
        }
        const std::uint32_t q = (static_cast<std::uint32_t>(prev_tok) << 16u) |
                                static_cast<std::uint32_t>(cur_tok);
        const auto it = std::lower_bound(keys_bi_u32.begin(), keys_bi_u32.end(), q);
        if (it == keys_bi_u32.end() || *it != q) return false;
        out_row = static_cast<std::size_t>(it - keys_bi_u32.begin());
        return true;
    }
    const std::uint64_t q = (static_cast<std::uint64_t>(prev_tok) << 32u) |
                            static_cast<std::uint64_t>(cur_tok);
    const auto it = std::lower_bound(keys_bi_u64.begin(), keys_bi_u64.end(), q);
    if (it == keys_bi_u64.end() || *it != q) return false;
    out_row = static_cast<std::size_t>(it - keys_bi_u64.begin());
    return true;
}

// ---- CplmWorkspace ----

void CplmWorkspace::EnsureVocab(std::size_t vocab_size) {
    if (accum_gen.size() != vocab_size) {
        accum_gen.assign(vocab_size, 0u);
        accum_val.assign(vocab_size, 0.0F);
        cur_accum_gen = 0u;
    }
    if (seen_gen.size() != vocab_size) {
        seen_gen.assign(vocab_size, 0u);
        cur_seen_gen = 0u;
    }
    if (logits_buf.size() < vocab_size) {
        logits_buf.resize(vocab_size);
    }
}

void CplmWorkspace::EnsureDim(std::size_t dim) {
    if (q_sym.size() < dim) q_sym.resize(dim);
    if (k_sym.size() < dim) k_sym.resize(dim);
    if (q_ind.size() < dim) q_ind.resize(dim);
    if (k_ind.size() < dim) k_ind.resize(dim);
}

void CplmWorkspace::EnsureQ8Proj(std::size_t hidden_size, std::size_t dim, bool use_induction) {
    const std::size_t blocks = hidden_size / 32u;
    const std::size_t rows = (use_induction ? 4u : 2u) * dim;
    if (blocks > 128u && q8_proj_in.size() < blocks) {
        q8_proj_in.resize(blocks);
    }
    if (rows > 512u && q8_proj_out.size() < rows) {
        q8_proj_out.resize(rows);
    }
}

void CplmWorkspace::EnsureDocLen(std::size_t doc_len) {
    if (sc_sym.size() < doc_len) sc_sym.resize(doc_len);
    if (la_sym.size() < doc_len) la_sym.resize(doc_len);
    if (sc_ind.size() < doc_len) sc_ind.resize(doc_len);
    if (la_ind.size() < doc_len) la_ind.resize(doc_len);
    if (log_dist.size() < doc_len) {
        const std::size_t old_n = log_dist.size();
        log_dist.resize(doc_len);
        for (std::size_t i = old_n; i < doc_len; ++i) {
            log_dist[i] = std::log(static_cast<float>(i + 1u));
        }
    }
}

std::uint32_t CplmWorkspace::NextAccumGen() {
    ++cur_accum_gen;
    if (cur_accum_gen == 0u) {
        std::fill(accum_gen.begin(), accum_gen.end(), 0u);
        cur_accum_gen = 1u;
    }
    touched_ids.clear();
    return cur_accum_gen;
}

std::uint32_t CplmWorkspace::NextSeenGen() {
    ++cur_seen_gen;
    if (cur_seen_gen == 0u) {
        std::fill(seen_gen.begin(), seen_gen.end(), 0u);
        cur_seen_gen = 1u;
    }
    return cur_seen_gen;
}

void CplmWorkspace::EnsureMorph(std::size_t num_stems) {
    if (morph_stem_stamp.size() < num_stems) {
        morph_stem_stamp.assign(num_stems, 0u);
        morph_occ.assign(num_stems, 0u);
        morph_wleft.assign(num_stems, 0.0);
        morph_shift.assign(num_stems, 0.0);
        morph_votes.assign(num_stems, 0.0);
        morph_active_stems.reserve(num_stems < 256u ? num_stems : 256u);
        cur_morph_gen = 0u;
    }
}

std::uint32_t CplmWorkspace::NextMorphGen() noexcept {
    ++cur_morph_gen;
    if (cur_morph_gen == 0u) {
        std::fill(morph_stem_stamp.begin(), morph_stem_stamp.end(), 0u);
        cur_morph_gen = 1u;
    }
    morph_active_stems.clear();
    return cur_morph_gen;
}

// ---- CplmSession ----

void CplmSession::Init(const CplmHead* head) {
    Reset();
    if (head == nullptr) {
        dim_ = 0;
        blocks_per_key_ = 0;
        use_induction_ = false;
        use_q8_pointer_keys_ = false;
        bos_token_id_ = -1;
        return;
    }
    dim_ = head->config().dim;
    use_induction_ = head->config().use_induction;
    use_q8_pointer_keys_ = head->config().use_q8_pointer_keys && (dim_ > 0u && (dim_ % 32u) == 0u);
    blocks_per_key_ = (dim_ % 32u == 0u) ? (dim_ / 32u) : 0u;
    bos_token_id_ = head->config().bos_token_id;
    if (head->contextual_richgate_12f_decl().enabled) {
        ConfigureDeclarationRing(head->contextual_richgate_12f_decl().ring_config);
        decl_ring_.SetKeywordTokenIds(head->weights().decl_keyword_token_ids);
    } else {
        decl_ring_ = DeclarationSymbolRing{};
        decl_snapshots_.clear();
    }
}

bool CplmSession::SetUseQ8PointerKeys(bool enabled) noexcept {
    if (!tokens_.empty()) {
        return false;
    }
    if (enabled && dim_ != 0u && (dim_ % 32u) != 0u) {
        return false;
    }
    use_q8_pointer_keys_ = enabled;
    blocks_per_key_ = (dim_ % 32u == 0u) ? (dim_ / 32u) : 0u;
    if (enabled) {
        k_sym_.clear();
        k_ind_.clear();
    } else {
        k_sym_q8_.clear();
        k_ind_q8_.clear();
    }
    return true;
}

void CplmSession::Reset() noexcept {
    tokens_.clear();
    doc_ids_.clear();
    doc_pos_.clear();
    doc_starts_.clear();
    k_sym_.clear();
    k_ind_.clear();
    k_sym_q8_.clear();
    k_ind_q8_.clear();
    decl_snapshots_.clear();
    if (decl_ring_.configured()) {
        decl_ring_.Reset();
    }
}

void CplmSession::Truncate(std::size_t new_len) noexcept {
    if (new_len >= tokens_.size()) {
        return;
    }
    tokens_.resize(new_len);
    doc_ids_.resize(new_len);
    doc_pos_.resize(new_len);
    while (!doc_starts_.empty() && doc_starts_.back() >= new_len) {
        doc_starts_.pop_back();
    }
    if (use_q8_pointer_keys_) {
        k_sym_q8_.resize(new_len * blocks_per_key_);
        if (use_induction_) {
            k_ind_q8_.resize(new_len * blocks_per_key_);
        }
    } else {
        k_sym_.resize(new_len * dim_);
        if (use_induction_) {
            k_ind_.resize(new_len * dim_);
        }
    }
    if (decl_ring_.configured()) {
        if (new_len == 0u) {
            decl_ring_.Reset();
            decl_snapshots_.clear();
        } else if (new_len < decl_snapshots_.size()) {
            decl_ring_ = decl_snapshots_[new_len];
            decl_snapshots_.resize(new_len + 1u);
        } else {
            // Fail closed: snapshot history missing for new_len > 0 so never leave stale ring state.
            decl_ring_.Reset();
            decl_snapshots_.clear();
        }
    }
}

bool CplmSession::CloneFrom(const CplmSession& src, std::size_t prefix_len) {
    if (prefix_len > src.tokens_.size()) {
        return false;
    }
    if (&src == this) {
        Truncate(prefix_len);
        return true;
    }
    if (src.decl_ring_.configured() && prefix_len > 0u && prefix_len >= src.decl_snapshots_.size()) {
        // Fail closed before mutating `this` when declaration ring snapshot history is missing.
        return false;
    }
    dim_ = src.dim_;
    blocks_per_key_ = src.blocks_per_key_;
    use_induction_ = src.use_induction_;
    use_q8_pointer_keys_ = src.use_q8_pointer_keys_;
    bos_token_id_ = src.bos_token_id_;
    tokens_.assign(src.tokens_.begin(), src.tokens_.begin() + static_cast<std::ptrdiff_t>(prefix_len));
    doc_ids_.assign(src.doc_ids_.begin(), src.doc_ids_.begin() + static_cast<std::ptrdiff_t>(prefix_len));
    doc_pos_.assign(src.doc_pos_.begin(), src.doc_pos_.begin() + static_cast<std::ptrdiff_t>(prefix_len));
    doc_starts_.clear();
    for (std::size_t ds : src.doc_starts_) {
        if (ds < prefix_len) {
            doc_starts_.push_back(ds);
        } else {
            break;
        }
    }
    if (use_q8_pointer_keys_) {
        k_sym_.clear();
        k_ind_.clear();
        k_sym_q8_.assign(src.k_sym_q8_.begin(),
                         src.k_sym_q8_.begin() + static_cast<std::ptrdiff_t>(prefix_len * blocks_per_key_));
        if (use_induction_) {
            k_ind_q8_.assign(src.k_ind_q8_.begin(),
                             src.k_ind_q8_.begin() + static_cast<std::ptrdiff_t>(prefix_len * blocks_per_key_));
        } else {
            k_ind_q8_.clear();
        }
    } else {
        k_sym_q8_.clear();
        k_ind_q8_.clear();
        k_sym_.assign(src.k_sym_.begin(), src.k_sym_.begin() + static_cast<std::ptrdiff_t>(prefix_len * dim_));
        if (use_induction_) {
            k_ind_.assign(src.k_ind_.begin(), src.k_ind_.begin() + static_cast<std::ptrdiff_t>(prefix_len * dim_));
        } else {
            k_ind_.clear();
        }
    }
    if (src.decl_ring_.configured()) {
        if (prefix_len == 0u) {
            decl_ring_ = src.decl_ring_;
            decl_ring_.Reset();
            decl_snapshots_.clear();
            decl_snapshots_.push_back(decl_ring_);
        } else {
            decl_snapshots_.assign(
                src.decl_snapshots_.begin(),
                src.decl_snapshots_.begin() + static_cast<std::ptrdiff_t>(prefix_len + 1u));
            decl_ring_ = decl_snapshots_.back();
        }
    } else {
        decl_ring_ = DeclarationSymbolRing{};
        decl_snapshots_.clear();
    }
    return true;
}

void CplmSession::Reserve(std::size_t capacity) {
    tokens_.reserve(capacity);
    doc_ids_.reserve(capacity);
    doc_pos_.reserve(capacity);
    doc_starts_.reserve(capacity);
    if (use_q8_pointer_keys_) {
        k_sym_q8_.reserve(capacity * blocks_per_key_);
        if (use_induction_) {
            k_ind_q8_.reserve(capacity * blocks_per_key_);
        }
    } else {
        k_sym_.reserve(capacity * dim_);
        if (use_induction_) {
            k_ind_.reserve(capacity * dim_);
        }
    }
}

bool CplmSession::Append(const CplmHead& head, const float* h_normed, std::int32_t token_id,
                         float* out_q_sym, float* out_q_ind, std::string* err_out,
                         CplmWorkspace* projection_ws) {
    const auto& cfg = head.config();
    if (h_normed == nullptr) {
        if (err_out != nullptr) *err_out = "CplmSession::Append received null hidden state";
        return false;
    }
    if (token_id < 0 || static_cast<std::size_t>(token_id) >= cfg.vocab_size) {
        if (err_out != nullptr) *err_out = "CplmSession::Append token_id out of vocab range";
        return false;
    }
    if (dim_ == 0) {
        if (use_q8_pointer_keys_ && (cfg.dim == 0u || (cfg.dim % 32u) != 0u)) {
            if (err_out != nullptr) {
                *err_out = "CplmSession::Append Q8_0 pointer keys require dim divisible by 32";
            }
            return false;
        }
        const bool keep_q8 = use_q8_pointer_keys_;
        Init(&head);
        if (keep_q8) {
            use_q8_pointer_keys_ = true;
            blocks_per_key_ = dim_ / 32u;
        }
    } else if (dim_ != cfg.dim || use_induction_ != cfg.use_induction) {
        if (err_out != nullptr) *err_out = "CplmSession::Append head geometry mismatch";
        return false;
    }
    if (use_q8_pointer_keys_ && (dim_ == 0u || (dim_ % 32u) != 0u)) {
        if (err_out != nullptr) {
            *err_out = "CplmSession::Append Q8_0 pointer keys require dim divisible by 32";
        }
        return false;
    }

    const std::size_t idx = tokens_.size();
    const bool is_new_doc =
        (idx == 0u) || (bos_token_id_ >= 0 && token_id == bos_token_id_);
    if (is_new_doc) {
        if (current_doc_id() >= std::numeric_limits<std::int32_t>::max()) {
            if (err_out != nullptr) *err_out = "CplmSession::Append document counter overflow";
            return false;
        }
    } else {
        if (doc_pos_.back() >= std::numeric_limits<std::int32_t>::max()) {
            if (err_out != nullptr) *err_out = "CplmSession::Append document position overflow";
            return false;
        }
    }
    const std::int32_t doc_id = is_new_doc ? (current_doc_id() + 1) : current_doc_id();
    const std::int32_t doc_pos = is_new_doc ? 0 : (doc_pos_.back() + 1);
    if (is_new_doc) {
        doc_starts_.push_back(idx);
    }

    tokens_.push_back(token_id);
    doc_ids_.push_back(doc_id);
    doc_pos_.push_back(doc_pos);
    if (decl_ring_.configured()) {
        if (decl_snapshots_.empty()) {
            decl_snapshots_.push_back(decl_ring_);
        }
        const bool is_kw = decl_ring_.IsKeywordToken(token_id);
        decl_ring_.Consume(token_id, is_kw);
        decl_snapshots_.push_back(decl_ring_);
    }

    std::vector<float> tmp_q;
    float* q_sym_dst = out_q_sym;
    if (q_sym_dst == nullptr) {
        tmp_q.resize(dim_);
        q_sym_dst = tmp_q.data();
    }

    CplmQ8ProjInputBlock* q8_in_ptr = q8_proj_in_.data();
    std::size_t q8_in_cap = q8_proj_in_.size();
    float* q8_out_ptr = q8_proj_out_.data();
    std::size_t q8_out_cap = q8_proj_out_.size();
    if (head.use_q8_projections()) {
        const std::size_t blocks = head.config().hidden_size / 32u;
        const std::size_t rows = (use_induction_ ? 4u : 2u) * dim_;
        if (projection_ws != nullptr) {
            projection_ws->EnsureQ8Proj(head.config().hidden_size, dim_, use_induction_);
            q8_in_ptr = projection_ws->q8_proj_in.data();
            q8_in_cap = projection_ws->q8_proj_in.size();
            q8_out_ptr = projection_ws->q8_proj_out.data();
            q8_out_cap = projection_ws->q8_proj_out.size();
        } else {
            if (blocks > 128u && q8_proj_in_.size() < blocks) q8_proj_in_.resize(blocks);
            if (rows > 512u && q8_proj_out_.size() < rows) q8_proj_out_.resize(rows);
            q8_in_ptr = q8_proj_in_.data();
            q8_in_cap = q8_proj_in_.size();
            q8_out_ptr = q8_proj_out_.data();
            q8_out_cap = q8_proj_out_.size();
        }
    }
    if (use_q8_pointer_keys_) {
        alignas(32) float stack_ks[128];
        alignas(32) float stack_ki[128];
        std::vector<float> heap_ks;
        std::vector<float> heap_ki;
        float* ks_dst = stack_ks;
        float* ki_dst = stack_ki;
        if (dim_ > 128u) {
            heap_ks.resize(dim_);
            ks_dst = heap_ks.data();
            if (use_induction_) {
                heap_ki.resize(dim_);
                ki_dst = heap_ki.data();
            }
        }
        float* q_ind_dst = nullptr;
        if (use_induction_) {
            q_ind_dst = out_q_ind;
            if (q_ind_dst == nullptr) {
                tmp_q.resize(dim_);
                q_ind_dst = tmp_q.data();
            }
        }
        k_sym_q8_.resize((idx + 1u) * blocks_per_key_);
        if (use_induction_) k_ind_q8_.resize((idx + 1u) * blocks_per_key_);
        head.ProjectAllQK(h_normed, doc_pos, q_sym_dst, ks_dst,
                          use_induction_ ? q_ind_dst : nullptr,
                          use_induction_ ? ki_dst : nullptr,
                          q8_in_ptr, q8_in_cap, q8_out_ptr, q8_out_cap);
        QuantizeCplmKeyFp32ToQ8_0(ks_dst, blocks_per_key_, k_sym_q8_.data() + idx * blocks_per_key_);
        if (use_induction_) {
            QuantizeCplmKeyFp32ToQ8_0(ki_dst, blocks_per_key_, k_ind_q8_.data() + idx * blocks_per_key_);
        }
        return true;
    }

    k_sym_.resize((idx + 1u) * dim_);
    float* q_ind_dst = nullptr;
    if (use_induction_) {
        k_ind_.resize((idx + 1u) * dim_);
        q_ind_dst = out_q_ind;
        if (q_ind_dst == nullptr) {
            tmp_q.resize(dim_);
            q_ind_dst = tmp_q.data();
        }
    }
    head.ProjectAllQK(h_normed, doc_pos, q_sym_dst, k_sym_.data() + idx * dim_,
                      use_induction_ ? q_ind_dst : nullptr,
                      use_induction_ ? (k_ind_.data() + idx * dim_) : nullptr,
                      q8_in_ptr, q8_in_cap, q8_out_ptr, q8_out_cap);
    return true;
}

// ---- CplmHead ----

std::optional<std::filesystem::path> CplmHead::DiscoverSidecarPath(
    const std::filesystem::path& model_path, std::string* err_out) {
    if (err_out != nullptr) err_out->clear();
    if (model_path.empty()) return std::nullopt;
    std::filesystem::path candidate = model_path;
    candidate += ".cplm.safetensors";

    std::error_code ec;
    const std::filesystem::file_status lst = std::filesystem::symlink_status(candidate, ec);
    if (ec) {
        if (ec == std::errc::no_such_file_or_directory || ec == std::errc::not_a_directory) {
            return std::nullopt;
        }
        if (err_out != nullptr) {
            *err_out = "failed to stat CPLM sidecar '" + candidate.string() + "': " + ec.message();
        }
        return std::nullopt;
    }
    if (std::filesystem::is_symlink(lst)) {
        if (err_out != nullptr) {
            *err_out = "CPLM sidecar path must not be a symlink: " + candidate.string();
        }
        return std::nullopt;
    }
    const std::filesystem::file_status st = std::filesystem::status(candidate, ec);
    if (ec) {
        if (ec == std::errc::no_such_file_or_directory || ec == std::errc::not_a_directory) {
            return std::nullopt;
        }
        if (err_out != nullptr) {
            *err_out = "failed to stat CPLM sidecar '" + candidate.string() + "': " + ec.message();
        }
        return std::nullopt;
    }
    if (!std::filesystem::exists(st)) {
        return std::nullopt;
    }
    if (!std::filesystem::is_regular_file(st)) {
        if (err_out != nullptr) {
            *err_out = "CPLM sidecar path exists but is not a regular file: " + candidate.string();
        }
        return std::nullopt;
    }
    return candidate;
}

struct CplmHead::HelperState {
    std::mutex stats_mu;
    std::unique_ptr<CplmStatsWorker> stats_worker;
    std::atomic<std::uint64_t> stats_worker_calls{0u};
    std::mutex ocsr14_mu;
    std::unique_ptr<Ocsr14Decoder4T> ocsr14_decoder;
    std::atomic<std::uint64_t> ocsr14_decoder_calls{0u};
};

namespace detail {
bool ParseScientificDoubleWithLocale(
    const char* cstr,
    std::size_t tok_len,
    bool is_neg,
    bool exp_is_negative,
    void* locale_handle,
    double& out,
    std::string& err);

bool ParseTree2DraftGateWithCanonicalSha(
    std::string_view json_text,
    Tree2DraftGate& out_gate,
    std::string& out_canonical_sha,
    std::string& err_out);
}  // namespace detail

bool CplmHead::LoadFromSafetensors(const std::filesystem::path& path,
                                   std::size_t expected_hidden_size,
                                   std::size_t expected_vocab_size,
                                   CplmHead& out_head,
                                   std::string& err_out) {
    err_out.clear();
    std::error_code ec;
    const std::filesystem::file_status lst = std::filesystem::symlink_status(path, ec);
    if (ec) {
        err_out = "cannot stat CPLM sidecar '" + path.string() + "': " + ec.message();
        return false;
    }
    if (std::filesystem::is_symlink(lst)) {
        err_out = "CPLM sidecar path must not be a symlink: " + path.string();
        return false;
    }
    if (!std::filesystem::is_regular_file(lst)) {
        err_out = "CPLM sidecar path is not a regular file: " + path.string();
        return false;
    }
    const std::uint64_t fsize = std::filesystem::file_size(path, ec);
    if (ec) {
        err_out = "cannot read CPLM sidecar size '" + path.string() + "': " + ec.message();
        return false;
    }
    if (fsize < 8u) {
        err_out = "CPLM sidecar truncated (< 8 bytes): " + path.string();
        return false;
    }
    // Safety cap: 512 MiB prevents accidental huge read on bad file.
    if (fsize > 512ull * 1024ull * 1024ull) {
        err_out = "CPLM sidecar exceeds 512 MiB safety limit: " + path.string();
        return false;
    }
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        err_out = "failed to open CPLM sidecar: " + path.string();
        return false;
    }
    std::vector<std::uint8_t> buf(static_cast<std::size_t>(fsize));
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()))) {
        err_out = "failed to read CPLM sidecar bytes: " + path.string();
        return false;
    }
    return LoadFromMemory(buf.data(), buf.size(), expected_hidden_size, expected_vocab_size, out_head, err_out);
}

bool CplmHead::LoadFromMemory(const void* data, std::size_t size,
                              std::size_t expected_hidden_size,
                              std::size_t expected_vocab_size,
                              CplmHead& out_head,
                              std::string& err_out) {
    err_out.clear();
    if (data == nullptr || size < 8u) {
        err_out = "CPLM safetensors buffer truncated (< 8 bytes)";
        return false;
    }
    const auto* bytes = static_cast<const std::uint8_t*>(data);
    const std::uint64_t header_len = ReadLeU64(bytes);
    if (header_len == 0u || header_len > kMaxCplmHeaderBytes) {
        err_out = "CPLM safetensors header length out of bounds (max 16 MiB)";
        return false;
    }
    if (header_len > size - 8u) {
        err_out = "CPLM safetensors header length exceeds file size";
        return false;
    }

    JsonValue root;
    StrictJsonParser parser(reinterpret_cast<const char*>(bytes + 8u), static_cast<std::size_t>(header_len));
    if (!parser.Parse(root, err_out)) {
        return false;
    }
    if (root.kind != JsonValue::Kind::Object) {
        err_out = "CPLM safetensors header root must be a JSON object";
        return false;
    }

    const std::uint8_t* payload = bytes + 8u + static_cast<std::size_t>(header_len);
    const std::uint64_t payload_size = static_cast<std::uint64_t>(size) - 8u - header_len;

    // Extract metadata and tensor directory.
    std::map<std::string, std::string> meta;
    std::map<std::string, TensorEntry> tensors;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;

    for (const auto& [k, v] : root.obj_val) {
        if (k == "__metadata__") {
            if (v.kind != JsonValue::Kind::Object) {
                err_out = "CPLM safetensors __metadata__ must be a JSON object";
                return false;
            }
            for (const auto& [mk, mv] : v.obj_val) {
                if (mv.kind != JsonValue::Kind::String) {
                    err_out = "CPLM safetensors __metadata__ value for '" + mk + "' must be a string";
                    return false;
                }
                meta.emplace(mk, mv.str_val);
            }
            continue;
        }
        if (v.kind != JsonValue::Kind::Object) {
            err_out = "CPLM safetensors tensor entry '" + k + "' must be an object";
            return false;
        }
        TensorEntry entry;
        const auto dt_it = v.obj_val.find("dtype");
        const auto sh_it = v.obj_val.find("shape");
        const auto of_it = v.obj_val.find("data_offsets");
        if (dt_it == v.obj_val.end() || sh_it == v.obj_val.end() || of_it == v.obj_val.end()) {
            err_out = "CPLM safetensors tensor '" + k + "' missing dtype/shape/data_offsets";
            return false;
        }
        if (dt_it->second.kind != JsonValue::Kind::String) {
            err_out = "CPLM safetensors tensor '" + k + "' dtype must be a string";
            return false;
        }
        entry.dtype = dt_it->second.str_val;
        if (entry.dtype == "F32" || entry.dtype == "I32" || entry.dtype == "U32") entry.elem_bytes = 4u;
        else if (entry.dtype == "I64" || entry.dtype == "U64") entry.elem_bytes = 8u;
        else if (entry.dtype == "BF16" || entry.dtype == "F16" || entry.dtype == "U16" || entry.dtype == "I16") entry.elem_bytes = 2u;
        else if (entry.dtype == "U8") entry.elem_bytes = 1u;
        else {
            err_out = "CPLM safetensors tensor '" + k + "' has unsupported dtype '" + entry.dtype + "'";
            return false;
        }
        if (sh_it->second.kind != JsonValue::Kind::Array) {
            err_out = "CPLM safetensors tensor '" + k + "' shape must be an array";
            return false;
        }
        std::uint64_t n_elems = 1u;
        for (const auto& dim_v : sh_it->second.arr_val) {
            if (dim_v.kind != JsonValue::Kind::Int) {
                err_out = "CPLM safetensors tensor '" + k + "' shape dimensions must be integers";
                return false;
            }
            entry.shape.push_back(dim_v.uint_val);
            if (!CheckedMulSize(n_elems, dim_v.uint_val, n_elems)) {
                err_out = "CPLM safetensors tensor '" + k + "' shape overflow";
                return false;
            }
        }
        if (of_it->second.kind != JsonValue::Kind::Array || of_it->second.arr_val.size() != 2u ||
            of_it->second.arr_val[0].kind != JsonValue::Kind::Int ||
            of_it->second.arr_val[1].kind != JsonValue::Kind::Int) {
            err_out = "CPLM safetensors tensor '" + k + "' data_offsets must be [begin, end]";
            return false;
        }
        entry.begin = of_it->second.arr_val[0].uint_val;
        entry.end = of_it->second.arr_val[1].uint_val;
        std::uint64_t expected_bytes = 0u;
        if (!CheckedMulSize(n_elems, static_cast<std::uint64_t>(entry.elem_bytes), expected_bytes)) {
            err_out = "CPLM safetensors tensor '" + k + "' byte-size overflow";
            return false;
        }
        if (entry.end < entry.begin || entry.end > payload_size || (entry.end - entry.begin) != expected_bytes) {
            err_out = "CPLM safetensors tensor '" + k + "' has invalid data_offsets";
            return false;
        }
        if (expected_bytes > 0u) {
            ranges.emplace_back(entry.begin, entry.end);
        }
        tensors.emplace(k, std::move(entry));
    }

    // Reject overlapping tensor byte slices, interior gaps, and unreferenced trailing bytes (Wave-14 lane08 Rank 17).
    std::sort(ranges.begin(), ranges.end());
    std::uint64_t max_end = 0u;
    if (!ranges.empty() && ranges[0].first != 0u) {
        err_out = "CPLM safetensors contains unreferenced leading payload gap";
        return false;
    }
    for (std::size_t i = 0; i < ranges.size(); ++i) {
        if (i > 0u) {
            if (ranges[i].first < ranges[i - 1].second) {
                err_out = "CPLM safetensors contains overlapping tensor byte ranges";
                return false;
            }
            if (ranges[i].first != ranges[i - 1].second) {
                err_out = "CPLM safetensors contains unreferenced interior payload gap";
                return false;
            }
        }
        if (ranges[i].second > max_end) {
            max_end = ranges[i].second;
        }
    }
    if (max_end != payload_size) {
        err_out = "CPLM safetensors contains unreferenced trailing payload bytes";
        return false;
    }

    // Parse and validate metadata flags.
    bool is_deployable_companion = false;
    if (const auto ck_it = meta.find("cplm_companion_kind"); ck_it != meta.end()) {
        if (ck_it->second != "deployable") {
            err_out = "CPLM metadata 'cplm_companion_kind' must be 'deployable', got '" +
                      ck_it->second + "'";
            return false;
        }
        is_deployable_companion = true;
    }
    CplmConfig cfg{};
    cfg.hidden_size = expected_hidden_size;
    cfg.vocab_size = expected_vocab_size;
    std::uint64_t dim_u64 = 64u;
    if (const auto it = meta.find("orrery_cplm_dim"); it != meta.end()) {
        if (!ParseU64Strict(it->second, dim_u64)) {
            err_out = "CPLM metadata 'orrery_cplm_dim' is not a valid unsigned integer";
            return false;
        }
    }
    if (dim_u64 < 2u || dim_u64 > 512u || (dim_u64 % 2u) != 0u) {
        err_out = "CPLM metadata 'orrery_cplm_dim' must be an even integer in [2, 512]";
        return false;
    }
    cfg.dim = static_cast<std::size_t>(dim_u64);

    if (!ParseBoolMeta(meta, "orrery_cplm_use_induction", false, cfg.use_induction, err_out) ||
        !ParseBoolMeta(meta, "orrery_cplm_use_pmi_prior", false, cfg.use_pmi_prior, err_out) ||
        !ParseBoolMeta(meta, "orrery_cplm_use_uncertainty_gate", false, cfg.use_uncertainty_gate, err_out) ||
        !ParseBoolMeta(meta, "orrery_cplm_use_support_tilt", false, cfg.use_support_tilt, err_out) ||
        !ParseBoolMeta(meta, "orrery_cplm_use_novel_lexical_mem", false, cfg.use_novel_lexical_mem, err_out) ||
        !ParseBoolMeta(meta, "orrery_cplm_use_dirichlet_backoff", false, cfg.use_dirichlet_backoff, err_out) ||
        !ParseBoolMeta(meta, "orrery_cplm_use_mkn_backoff", false, cfg.use_mkn_backoff, err_out) ||
        !ParseBoolMeta(meta, "orrery_cplm_use_skip_bigram", false, cfg.use_skip_bigram, err_out) ||
        !ParseBoolMeta(meta, "orrery_cplm_use_rich_lex_gate", false, cfg.use_rich_lex_gate, err_out) ||
        !ParseBoolMeta(meta, "orrery_cplm_use_subword_morphology", false, cfg.use_subword_morphology, err_out)) {
        return false;
    }
    if (const auto it = meta.find("orrery_cplm_lex_score_encoding"); it != meta.end()) {
        cfg.lex_score_encoding = it->second;
    } else if (cfg.use_mkn_backoff) {
        cfg.lex_score_encoding = "mkn_u16_v1";
    } else if (!cfg.use_novel_lexical_mem) {
        cfg.lex_score_encoding = "none";
    } else {
        cfg.lex_score_encoding = "raw_counts_v1";
    }
    if (cfg.lex_score_encoding != "raw_counts_v1" &&
        cfg.lex_score_encoding != "count_v1" &&
        cfg.lex_score_encoding != "mkn_u16_v1" &&
        cfg.lex_score_encoding != "none") {
        err_out = "CPLM metadata 'orrery_cplm_lex_score_encoding' has unsupported value '" +
                  cfg.lex_score_encoding + "'";
        return false;
    }
    if (cfg.use_mkn_backoff && cfg.use_dirichlet_backoff) {
        err_out = "CPLM metadata 'orrery_cplm_use_mkn_backoff=1' is mutually exclusive with dirichlet backoff";
        return false;
    }
    if ((cfg.use_mkn_backoff || cfg.use_skip_bigram || cfg.use_rich_lex_gate) &&
        !(cfg.use_induction && cfg.use_uncertainty_gate && cfg.use_novel_lexical_mem)) {
        err_out = "CPLM metadata MKN/skip/rich_lex_gate requires induction, uncertainty gate, and novel lexical memory";
        return false;
    }
    if (cfg.use_subword_morphology && !(cfg.use_induction && cfg.use_uncertainty_gate)) {
        err_out = "CPLM metadata 'orrery_cplm_use_subword_morphology=1' requires induction and uncertainty gate";
        return false;
    }
    if (cfg.use_mkn_backoff && cfg.lex_score_encoding != "mkn_u16_v1") {
        err_out = "CPLM metadata 'orrery_cplm_use_mkn_backoff=1' requires orrery_cplm_lex_score_encoding='mkn_u16_v1'";
        return false;
    }
    if (!cfg.use_mkn_backoff && cfg.lex_score_encoding == "mkn_u16_v1") {
        err_out = "CPLM metadata orrery_cplm_lex_score_encoding='mkn_u16_v1' requires orrery_cplm_use_mkn_backoff=1";
        return false;
    }
    if (cfg.use_novel_lexical_mem && cfg.lex_score_encoding == "none") {
        err_out = "CPLM metadata orrery_cplm_use_novel_lexical_mem=1 cannot use lex_score_encoding='none'";
        return false;
    }
    if (const auto it = meta.find("orrery_cplm_lexical_top_k"); it != meta.end()) {
        std::uint64_t lex_k_u64 = 0u;
        if (!ParseU64Strict(it->second, lex_k_u64) || lex_k_u64 == 0u || lex_k_u64 > 256u) {
            err_out = "CPLM metadata 'orrery_cplm_lexical_top_k' must be an integer in [1, 256]";
            return false;
        }
        cfg.lexical_top_k = static_cast<std::size_t>(lex_k_u64);
    }
    if (cfg.use_uncertainty_gate && !cfg.use_induction) {
        err_out = "CPLM metadata 'orrery_cplm_use_uncertainty_gate=1' requires 'orrery_cplm_use_induction=1'";
        return false;
    }
    if (cfg.use_support_tilt && !(cfg.use_uncertainty_gate && cfg.use_induction)) {
        err_out = "CPLM metadata 'orrery_cplm_use_support_tilt=1' requires induction and uncertainty gate";
        return false;
    }
    if (cfg.use_novel_lexical_mem && !(cfg.use_uncertainty_gate && cfg.use_induction)) {
        err_out = "CPLM metadata 'orrery_cplm_use_novel_lexical_mem=1' requires induction and uncertainty gate";
        return false;
    }
    if (cfg.use_dirichlet_backoff &&
        !(cfg.use_induction && cfg.use_uncertainty_gate && cfg.use_novel_lexical_mem)) {
        err_out = "CPLM metadata 'orrery_cplm_use_dirichlet_backoff=1' requires induction, uncertainty gate, and novel lexical memory";
        return false;
    }
    if (cfg.use_induction) {
        cfg.ind_rope_dim = std::max<std::size_t>(2u, (cfg.dim / 2u) & ~static_cast<std::size_t>(1u));
    }

    if (const auto it = meta.find("orrery_rope_theta"); it != meta.end()) {
        if (!ParseDoubleStrict(it->second, cfg.rope_theta) || cfg.rope_theta <= 0.0) {
            err_out = "CPLM metadata 'orrery_rope_theta' must be a finite positive float";
            return false;
        }
    }
    if (const auto it = meta.find("orrery_rms_norm_eps"); it != meta.end()) {
        double eps_d = 0.0;
        if (!ParseDoubleStrict(it->second, eps_d) || eps_d <= 0.0) {
            err_out = "CPLM metadata 'orrery_rms_norm_eps' must be a finite positive float";
            return false;
        }
        cfg.rms_norm_eps = static_cast<float>(eps_d);
        if (!std::isfinite(cfg.rms_norm_eps) || cfg.rms_norm_eps <= 0.0F) {
            err_out = "CPLM metadata 'orrery_rms_norm_eps' must remain finite and positive in FP32";
            return false;
        }
    }
    if (const auto it = meta.find("orrery_bos_token_id"); it != meta.end()) {
        if (!ParseI32Strict(it->second, cfg.bos_token_id)) {
            err_out = "CPLM metadata 'orrery_bos_token_id' is not a valid int32";
            return false;
        }
    }

    // Track expected tensor names to fail closed on both missing and unexpected keys.
    std::set<std::string> consumed;
    auto require_tensor = [&](const std::string& name, const std::vector<std::uint64_t>& shape,
                              std::vector<float>& dst) -> bool {
        const auto it = tensors.find(name);
        if (it == tensors.end()) {
            err_out = "CPLM sidecar missing required tensor '" + name + "'";
            return false;
        }
        consumed.insert(name);
        return DecodeTensorToFp32(name, it->second, payload, shape, dst, err_out);
    };
    auto require_scalar = [&](const std::string& name, bool allow_len1_1d, float& dst) -> bool {
        const auto it = tensors.find(name);
        if (it == tensors.end()) {
            err_out = "CPLM sidecar missing required scalar tensor '" + name + "'";
            return false;
        }
        consumed.insert(name);
        return DecodeScalarToFp32(name, it->second, payload, allow_len1_1d, dst, err_out);
    };

    // Infer D/V when caller passed 0 (standalone unit tests), otherwise enforce exact match.
    if (cfg.hidden_size == 0u) {
        const auto it = tensors.find("cplm_head.q_sym_proj.weight");
        if (it == tensors.end() || it->second.shape.size() != 2u || it->second.shape[1] == 0u) {
            err_out = "CPLM sidecar missing valid 'cplm_head.q_sym_proj.weight' to infer hidden_size";
            return false;
        }
        cfg.hidden_size = static_cast<std::size_t>(it->second.shape[1]);
    }
    if (cfg.vocab_size == 0u && cfg.use_pmi_prior) {
        const auto it = tensors.find("cplm_head.unigram_log_prior");
        if (it == tensors.end() || it->second.shape.size() != 1u || it->second.shape[0] == 0u) {
            err_out = "CPLM sidecar missing valid 'cplm_head.unigram_log_prior' to infer vocab_size";
            return false;
        }
        cfg.vocab_size = static_cast<std::size_t>(it->second.shape[0]);
    }
    if (cfg.vocab_size == 0u && cfg.use_subword_morphology) {
        const auto it = tensors.find("cplm_head.morph_stem_of_tok");
        if (it == tensors.end() || it->second.shape.size() != 1u || it->second.shape[0] == 0u) {
            err_out = "CPLM sidecar missing valid 'cplm_head.morph_stem_of_tok' to infer vocab_size";
            return false;
        }
        cfg.vocab_size = static_cast<std::size_t>(it->second.shape[0]);
    }

    const std::uint64_t dc = static_cast<std::uint64_t>(cfg.dim);
    const std::uint64_t d = static_cast<std::uint64_t>(cfg.hidden_size);
    const std::uint64_t v = static_cast<std::uint64_t>(cfg.vocab_size);

    CplmWeights w{};
    if (!require_tensor("cplm_head.q_sym_proj.weight", {dc, d}, w.q_sym_proj) ||
        !require_tensor("cplm_head.k_sym_proj.weight", {dc, d}, w.k_sym_proj) ||
        !require_tensor("cplm_head.q_sym_norm.weight", {dc}, w.q_sym_norm) ||
        !require_tensor("cplm_head.k_sym_norm.weight", {dc}, w.k_sym_norm) ||
        !require_tensor("cplm_head.w_copy_sym", {d}, w.w_copy_sym) ||
        !require_scalar("cplm_head.copy_sym_bias", true, w.copy_sym_bias) ||
        !require_tensor("cplm_head.k_sym_sink", {dc}, w.k_sym_sink) ||
        !require_scalar("cplm_head.sink_sym_bias", true, w.sink_sym_bias)) {
        return false;
    }

    if (cfg.use_induction) {
        std::vector<float> sfx_vec;
        if (!require_tensor("cplm_head.q_ind_proj.weight", {dc, d}, w.q_ind_proj) ||
            !require_tensor("cplm_head.k_ind_proj.weight", {dc, d}, w.k_ind_proj) ||
            !require_tensor("cplm_head.q_ind_norm.weight", {dc}, w.q_ind_norm) ||
            !require_tensor("cplm_head.k_ind_norm.weight", {dc}, w.k_ind_norm) ||
            !require_tensor("cplm_head.w_copy_ind", {d}, w.w_copy_ind) ||
            !require_scalar("cplm_head.copy_ind_bias", true, w.copy_ind_bias) ||
            !require_tensor("cplm_head.k_ind_sink", {dc}, w.k_ind_sink) ||
            !require_scalar("cplm_head.sink_ind_bias", true, w.sink_ind_bias) ||
            !require_scalar("cplm_head.sink_ind_len_scale", true, w.sink_ind_len_scale) ||
            !require_scalar("cplm_head.ssmax_ind", true, w.ssmax_ind) ||
            !require_tensor("cplm_head.sfx_weights", {3u}, sfx_vec) ||
            !require_scalar("cplm_head.raw_recency", true, w.raw_recency)) {
            return false;
        }
        w.sfx_weights[0] = sfx_vec[0];
        w.sfx_weights[1] = sfx_vec[1];
        w.sfx_weights[2] = sfx_vec[2];
    }

    if (cfg.use_uncertainty_gate) {
        if (!require_tensor("cplm_head.router_gate_prior", {kCplmNumGateFeatures, 2u}, w.router_gate_prior) ||
            !require_tensor("cplm_head.router_gate_fc1.weight", {kCplmGateHiddenDim, kCplmNumGateFeatures}, w.router_gate_fc1_w) ||
            !require_tensor("cplm_head.router_gate_fc1.bias", {kCplmGateHiddenDim}, w.router_gate_fc1_b) ||
            !require_tensor("cplm_head.router_gate_fc2.weight", {2u, kCplmGateHiddenDim}, w.router_gate_fc2_w)) {
            return false;
        }
    }

    if (cfg.use_pmi_prior) {
        if (!require_tensor("cplm_head.unigram_log_prior", {v}, w.unigram_log_prior) ||
            !require_scalar("cplm_head.prior_scale", true, w.prior_scale) ||
            !require_tensor("cplm_head.lm_delta_bias", {v}, w.lm_delta_bias)) {
            return false;
        }
    }

    if (cfg.use_support_tilt) {
        if (!require_tensor("cplm_head.support_tilt_proj.weight", {1u, kCplmSupportTiltFeatures}, w.support_tilt_w) ||
            !require_scalar("cplm_head.support_tilt_proj.bias", true, w.support_tilt_b)) {
            return false;
        }
    }

    std::string lex_receipt_sha256;
    std::string resolved_lex_format = "none";
    bool morph_loaded_from_rans = false;
    if (cfg.use_novel_lexical_mem) {
        if (const auto rj_it = meta.find("orrery_cplm_lex_receipt_json"); rj_it != meta.end()) {
            if (!ParseContextualRichgate6FFromReceiptJson(rj_it->second, w.contextual_richgate_6f, err_out)) {
                err_out = "CPLM metadata 'orrery_cplm_lex_receipt_json' invalid: " + err_out;
                return false;
            }
            if (!ParseContextualRichgate10FNoc3FromReceiptJson(
                    rj_it->second, w.contextual_richgate_10f_noc3, err_out)) {
                err_out = "CPLM metadata 'orrery_cplm_lex_receipt_json' invalid: " + err_out;
                return false;
            }
            if (w.contextual_richgate_6f.enabled && w.contextual_richgate_10f_noc3.enabled) {
                err_out = "CPLM metadata 'orrery_cplm_lex_receipt_json' invalid: "
                          "contextual_richgate_6f and contextual_richgate_10f_noc3 are mutually exclusive";
                return false;
            }
            if (!ParseContextualRichgate12FDeclFromReceiptJson(
                    rj_it->second,
                    w.contextual_richgate_6f.enabled || w.contextual_richgate_10f_noc3.enabled,
                    w.contextual_richgate_12f_decl,
                    err_out)) {
                err_out = "CPLM metadata 'orrery_cplm_lex_receipt_json' invalid: " + err_out;
                return false;
            }
            if (!ParseTree2DraftGateFromReceiptJson(rj_it->second, w.tree2_draft_gate, err_out)) {
                err_out = "CPLM metadata 'orrery_cplm_lex_receipt_json' invalid: " + err_out;
                return false;
            }
            if (!ParseTree2BudgetControllerFromReceiptJson(
                    rj_it->second, w.tree2_budget_controller, err_out)) {
                err_out = "CPLM metadata 'orrery_cplm_lex_receipt_json' invalid: " + err_out;
                return false;
            }
            if (!ParseTree2LazyPreGateFromReceiptJson(
                    rj_it->second, w.tree2_lazy_pregate, err_out)) {
                err_out = "CPLM metadata 'orrery_cplm_lex_receipt_json' invalid: " + err_out;
                return false;
            }
        }
        // Wave-24 lane08 companion parity: allow standalone `orrery_cplm_tree2_draft_receipt_json`
        // (and unconditionally compute & verify canonical JSON SHA-256 against embedded/meta digests).
        auto compute_t2_obj_sha = [&](std::string_view json_text, std::string& out_sha, std::string& err) -> bool {
            // Re-parse using ParseTree2DraftGateFromReceiptJson's canonicalizer via wrapped helper declared below.
            std::string canonical_sha;
            Tree2DraftGate tmp{};
            // Call internal forward-declared helper.
            return detail::ParseTree2DraftGateWithCanonicalSha(json_text, tmp, canonical_sha, err) &&
                   ((out_sha = std::move(canonical_sha)), true);
        };
        std::string meta_t2_sha_norm;
        if (const auto t2s_it = meta.find("orrery_cplm_tree2_draft_sha256"); t2s_it != meta.end()) {
            std::array<std::uint8_t, 32> digest{};
            if (!Ocsr14ParseHexSha256(t2s_it->second, digest)) {
                err_out = "CPLM metadata 'orrery_cplm_tree2_draft_sha256' must be 64 hex chars";
                return false;
            }
            meta_t2_sha_norm = Ocsr14BytesToHex(digest.data(), digest.size());
        }
        if (const auto t2_it = meta.find("orrery_cplm_tree2_draft_receipt_json"); t2_it != meta.end()) {
            Tree2DraftGate standalone_t2{};
            std::string standalone_canon_sha;
            const std::string_view t2_json = t2_it->second;
            std::string parse_err;
            const bool direct_ok = detail::ParseTree2DraftGateWithCanonicalSha(
                t2_json, standalone_t2, standalone_canon_sha, parse_err);
            if (!direct_ok) {
                err_out = "CPLM metadata 'orrery_cplm_tree2_draft_receipt_json' invalid: " + parse_err;
                return false;
            }
            if (!standalone_t2.enabled) {
                // Bare gate object: inject expected outer digest (when provided) so canonical SHA-256 is verified!
                std::string wrapped_t2;
                wrapped_t2.reserve(t2_json.size() + 128u);
                wrapped_t2.assign("{");
                if (!meta_t2_sha_norm.empty()) {
                    wrapped_t2 += "\"tree2_draft_sha256\":\"" + meta_t2_sha_norm + "\",";
                }
                wrapped_t2 += "\"tree2_draft_gate\":";
                wrapped_t2.append(t2_json);
                wrapped_t2.push_back('}');
                std::string wrap_err;
                if (!detail::ParseTree2DraftGateWithCanonicalSha(
                        wrapped_t2, standalone_t2, standalone_canon_sha, wrap_err)) {
                    err_out = "CPLM metadata 'orrery_cplm_tree2_draft_receipt_json' invalid: " + wrap_err;
                    return false;
                }
            } else if (!meta_t2_sha_norm.empty() && standalone_canon_sha != meta_t2_sha_norm) {
                err_out = "CPLM metadata 'orrery_cplm_tree2_draft_sha256' disagrees with standalone receipt digest";
                return false;
            }
            if (standalone_t2.enabled) {
                if (w.tree2_draft_gate.enabled) {
                    std::string embedded_canon_sha = w.tree2_draft_gate.sha256;
                    if (embedded_canon_sha.empty()) {
                        std::string emb_err;
                        const auto rj2 = meta.find("orrery_cplm_lex_receipt_json");
                        if (rj2 == meta.end() ||
                            !compute_t2_obj_sha(rj2->second, embedded_canon_sha, emb_err) ||
                            embedded_canon_sha.empty()) {
                            err_out = "CPLM embedded tree2_draft_gate failed canonical SHA-256 computation";
                            return false;
                        }
                    }
                    if (standalone_canon_sha.empty() || standalone_canon_sha != embedded_canon_sha) {
                        err_out = "CPLM metadata 'orrery_cplm_tree2_draft_receipt_json' canonical SHA-256 disagrees with embedded tree2_draft_gate";
                        return false;
                    }
                    for (std::size_t h = 0u; h < kCplmTree2DraftGateHeads; ++h) {
                        for (std::size_t j = 0u; j < kCplmTree2DraftGateFeatures; ++j) {
                            if (std::bit_cast<std::uint32_t>(w.tree2_draft_gate.weights[h][j]) !=
                                std::bit_cast<std::uint32_t>(standalone_t2.weights[h][j])) {
                                err_out = "CPLM metadata 'orrery_cplm_tree2_draft_receipt_json' disagrees with embedded tree2_draft_gate";
                                return false;
                            }
                        }
                    }
                } else {
                    if (standalone_t2.sha256.empty() && !meta_t2_sha_norm.empty()) {
                        standalone_t2.sha256 = meta_t2_sha_norm;
                    }
                    w.tree2_draft_gate = std::move(standalone_t2);
                }
            }
        }
        if (!meta_t2_sha_norm.empty()) {
            if (!w.tree2_draft_gate.enabled) {
                err_out = "CPLM metadata 'orrery_cplm_tree2_draft_sha256' requires an active TREE2 draft gate";
                return false;
            }
            if (!w.tree2_draft_gate.sha256.empty() && w.tree2_draft_gate.sha256 != meta_t2_sha_norm) {
                err_out = "CPLM metadata 'orrery_cplm_tree2_draft_sha256' disagrees with activation envelope";
                return false;
            }
            if (w.tree2_draft_gate.sha256.empty()) {
                err_out = "CPLM metadata 'orrery_cplm_tree2_draft_sha256' cannot be trusted without matching canonical receipt digest";
                return false;
            }
        }
        const std::uint64_t expected_lex_feats = static_cast<std::uint64_t>(ExpectedNovelLexGateWidth(cfg));
        if (!require_tensor("cplm_head.novel_lex_gate_proj.weight", {1u, expected_lex_feats}, w.novel_lex_gate_w) ||
            !require_scalar("cplm_head.novel_lex_gate_proj.bias", true, w.novel_lex_gate_b)) {
            return false;
        }
        if (cfg.use_dirichlet_backoff) {
            if (!require_scalar("cplm_head.raw_dirichlet_tau", true, w.raw_dirichlet_tau) ||
                !require_scalar("cplm_head.raw_count_gamma", true, w.raw_count_gamma)) {
                return false;
            }
        }
        if (cfg.use_skip_bigram) {
            if (cfg.use_dirichlet_backoff) {
                if (!require_scalar("cplm_head.raw_skip_tau", true, w.raw_skip_tau)) {
                    return false;
                }
            } else {
                if (!require_scalar("cplm_head.raw_beta_skip", true, w.raw_beta_skip)) {
                    return false;
                }
            }
        }
        // Optional provenance gate: fail closed if overlap_detected is present and != "0".
        if (const auto ov_it = meta.find("orrery_cplm_lex_overlap_detected"); ov_it != meta.end()) {
            if (ov_it->second != "0") {
                err_out = "CPLM metadata 'orrery_cplm_lex_overlap_detected' must be '0', got '" +
                          ov_it->second + "'";
                return false;
            }
        }
        std::string lex_format = "dense_v1";
        if (const auto fmt_it = meta.find("orrery_cplm_lex_format"); fmt_it != meta.end()) {
            lex_format = fmt_it->second;
        }
        resolved_lex_format = lex_format;
        if (const auto rec_it = meta.find("orrery_cplm_lex_receipt_sha256"); rec_it != meta.end()) {
            std::array<std::uint8_t, 32> receipt_sha{};
            if (!Ocsr14ParseHexSha256(rec_it->second, receipt_sha)) {
                err_out = "CPLM metadata 'orrery_cplm_lex_receipt_sha256' must be 64 hex chars";
                return false;
            }
            lex_receipt_sha256 = Ocsr14BytesToHex(receipt_sha.data(), receipt_sha.size());
        }
        if (lex_format == "dense_v1") {
            if (cfg.use_skip_bigram) {
                err_out = "CPLM sidecar orrery_cplm_use_skip_bigram=1 is supported only with orrery_cplm_lex_format='csr_v1'";
                return false;
            }
            auto require_i64 = [&](const std::string& name, std::vector<std::int64_t>& dst) -> bool {
                const auto it = tensors.find(name);
                if (it == tensors.end()) {
                    err_out = "CPLM sidecar missing required lexical tensor '" + name + "'";
                    return false;
                }
                consumed.insert(name);
                return DecodeTensorToI64(name, it->second, payload, dst, err_out);
            };
            auto require_i32 = [&](const std::string& name, const std::vector<std::uint64_t>& shape,
                                   std::vector<std::int32_t>& dst) -> bool {
                const auto it = tensors.find(name);
                if (it == tensors.end()) {
                    err_out = "CPLM sidecar missing required lexical tensor '" + name + "'";
                    return false;
                }
                consumed.insert(name);
                return DecodeTensorToI32(name, it->second, payload, shape, dst, err_out);
            };
            if (!require_i64("cplm_head.lex_uni_keys", w.lex_uni_keys) ||
                !require_i64("cplm_head.lex_bi_keys", w.lex_bi_keys)) {
                return false;
            }
            const std::uint64_t m_uni = static_cast<std::uint64_t>(w.lex_uni_keys.size());
            const std::uint64_t m_bi = static_cast<std::uint64_t>(w.lex_bi_keys.size());
            const std::uint64_t k_lex = static_cast<std::uint64_t>(cfg.lexical_top_k);
            if (!require_i32("cplm_head.lex_uni_ids", {m_uni, k_lex}, w.lex_uni_ids) ||
                !require_tensor("cplm_head.lex_uni_cnts", {m_uni, k_lex}, w.lex_uni_cnts) ||
                !require_i32("cplm_head.lex_bi_ids", {m_bi, k_lex}, w.lex_bi_ids) ||
                !require_tensor("cplm_head.lex_bi_cnts", {m_bi, k_lex}, w.lex_bi_cnts)) {
                return false;
            }
            if (m_uni == 0u && m_bi == 0u) {
                err_out = "CPLM sidecar has orrery_cplm_use_novel_lexical_mem=1 but both lex_uni_keys and lex_bi_keys are empty";
                return false;
            }
        } else if (lex_format == "csr_v1") {
            auto require_meta_str = [&](const char* key, std::string& out) -> bool {
                const auto it = meta.find(key);
                if (it == meta.end()) {
                    err_out = std::string("CPLM CSR v1 sidecar missing required metadata key '") + key + "'";
                    return false;
                }
                out = it->second;
                return true;
            };
            auto require_meta_u64 = [&](const char* key, std::uint64_t& out) -> bool {
                std::string s;
                if (!require_meta_str(key, s)) return false;
                if (!ParseU64Strict(s, out)) {
                    err_out = std::string("CPLM CSR v1 metadata '") + key + "' is not a valid unsigned integer";
                    return false;
                }
                return true;
            };
            // Optional provenance integer checks
            if (const auto it = meta.find("orrery_cplm_lex_tokens_read"); it != meta.end()) {
                std::uint64_t tok_read = 0u;
                if (!ParseU64Strict(it->second, tok_read)) {
                    err_out = "CPLM metadata 'orrery_cplm_lex_tokens_read' is not a valid unsigned integer";
                    return false;
                }
            }
            if (const auto it = meta.find("orrery_cplm_lex_min_count"); it != meta.end()) {
                std::uint64_t min_cnt = 0u;
                if (!ParseU64Strict(it->second, min_cnt) || min_cnt == 0u) {
                    err_out = "CPLM metadata 'orrery_cplm_lex_min_count' must be a positive unsigned integer";
                    return false;
                }
            }
            std::string dummy_top_k;
            if (!require_meta_str("orrery_cplm_lexical_top_k", dummy_top_k)) {
                return false;
            }
            std::uint64_t meta_vocab = 0u;
            std::uint64_t uni_rows = 0u, bi_rows = 0u;
            std::uint64_t uni_nnz = 0u, bi_nnz = 0u;
            std::uint64_t bi_shift = 0u;
            std::string uni_keys_dt, bi_keys_dt, indptr_dt, ids_dt, uni_cnts_dt, bi_cnts_dt;
            if (!require_meta_u64("orrery_cplm_lex_vocab_size", meta_vocab) ||
                !require_meta_u64("orrery_cplm_lex_uni_rows", uni_rows) ||
                !require_meta_u64("orrery_cplm_lex_bi_rows", bi_rows) ||
                !require_meta_u64("orrery_cplm_lex_uni_nnz", uni_nnz) ||
                !require_meta_u64("orrery_cplm_lex_bi_nnz", bi_nnz) ||
                !require_meta_str("orrery_cplm_lex_uni_keys_dtype", uni_keys_dt) ||
                !require_meta_str("orrery_cplm_lex_bi_keys_dtype", bi_keys_dt) ||
                !require_meta_u64("orrery_cplm_lex_bi_key_shift", bi_shift) ||
                !require_meta_str("orrery_cplm_lex_indptr_dtype", indptr_dt) ||
                !require_meta_str("orrery_cplm_lex_ids_dtype", ids_dt) ||
                !require_meta_str("orrery_cplm_lex_uni_cnts_dtype", uni_cnts_dt) ||
                !require_meta_str("orrery_cplm_lex_bi_cnts_dtype", bi_cnts_dt)) {
                return false;
            }
            if (meta_vocab == 0u || meta_vocab > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
                err_out = "CPLM CSR v1 metadata 'orrery_cplm_lex_vocab_size' out of [1, INT32_MAX]";
                return false;
            }
            if (cfg.vocab_size == 0u) {
                cfg.vocab_size = static_cast<std::size_t>(meta_vocab);
            } else if (meta_vocab != static_cast<std::uint64_t>(cfg.vocab_size)) {
                err_out = "CPLM CSR v1 metadata 'orrery_cplm_lex_vocab_size' does not match expected vocab_size";
                return false;
            }
            const std::uint64_t eff_v = static_cast<std::uint64_t>(cfg.vocab_size);
            if (uni_rows == 0u && bi_rows == 0u) {
                err_out = "CPLM CSR v1 sidecar has both uni_rows == 0 and bi_rows == 0";
                return false;
            }
            if (uni_rows > eff_v) {
                err_out = "CPLM CSR v1 metadata 'orrery_cplm_lex_uni_rows' exceeds vocab_size";
                return false;
            }
            if (eff_v <= std::numeric_limits<std::uint64_t>::max() / eff_v && bi_rows > eff_v * eff_v) {
                err_out = "CPLM CSR v1 metadata 'orrery_cplm_lex_bi_rows' exceeds vocab_size^2";
                return false;
            }
            const std::uint64_t k_u64 = static_cast<std::uint64_t>(cfg.lexical_top_k);
            if (uni_nnz < uni_rows || (uni_rows > 0u && uni_nnz / uni_rows > k_u64) ||
                (uni_rows == 0u && uni_nnz != 0u) ||
                (uni_rows > std::numeric_limits<std::uint64_t>::max() / k_u64) || uni_nnz > uni_rows * k_u64 ||
                bi_nnz < bi_rows || (bi_rows > 0u && bi_nnz / bi_rows > k_u64) ||
                (bi_rows == 0u && bi_nnz != 0u) ||
                (bi_rows > std::numeric_limits<std::uint64_t>::max() / k_u64) || bi_nnz > bi_rows * k_u64) {
                err_out = "CPLM CSR v1 metadata nnz violates rows <= nnz <= rows * lexical_top_k";
                return false;
            }
            const std::uint64_t u32_max = static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max());
            if (uni_rows >= u32_max || bi_rows >= u32_max || uni_nnz > u32_max || bi_nnz > u32_max) {
                err_out = "CPLM CSR v1 table rows or nnz exceed uint32_t capacity";
                return false;
            }
            const bool compact_u16_vocab = (eff_v <= 65536ULL);
            constexpr std::uint64_t kMaxCsrBytes = 256ULL * 1024ULL * 1024ULL;
            auto table_compact_bytes = [&](std::uint64_t rows, std::uint64_t nnz, bool is_bi,
                                           const std::string& cnts_dt, std::uint64_t& out_b) -> bool {
                out_b = 0u;
                if (rows == 0u) return true;
                const std::uint64_t key_elem = is_bi ? (compact_u16_vocab ? 4ULL : 8ULL)
                                                     : (compact_u16_vocab ? 2ULL : 4ULL);
                const std::uint64_t id_elem = compact_u16_vocab ? 2ULL : 4ULL;
                const std::uint64_t cnt_elem = (cnts_dt == "U16") ? 2ULL : 4ULL;
                std::uint64_t b_keys = 0u, b_ip = 0u, b_ids = 0u, b_cnts = 0u;
                if (is_bi && compact_u16_vocab) {
                    std::uint64_t b_dir = 0u, b_cur = 0u;
                    if (!CheckedMulSize(eff_v + 1u, 4ULL, b_dir) ||
                        !CheckedMulSize(rows, 2ULL, b_cur) ||
                        b_dir > std::numeric_limits<std::uint64_t>::max() - b_cur) {
                        return false;
                    }
                    b_keys = b_dir + b_cur;
                } else if (!CheckedMulSize(rows, key_elem, b_keys)) {
                    return false;
                }
                if (!CheckedMulSize(rows + 1u, 4ULL, b_ip) ||
                    !CheckedMulSize(nnz, id_elem, b_ids) ||
                    !CheckedMulSize(nnz, cnt_elem, b_cnts)) {
                    return false;
                }
                if (b_keys > std::numeric_limits<std::uint64_t>::max() - b_ip) return false;
                const std::uint64_t t0 = b_keys + b_ip;
                if (b_ids > std::numeric_limits<std::uint64_t>::max() - b_cnts) return false;
                const std::uint64_t t1 = b_ids + b_cnts;
                if (t0 > std::numeric_limits<std::uint64_t>::max() - t1) return false;
                out_b = t0 + t1;
                return true;
            };
            const bool has_skip_meta = [&]() {
                for (const auto& [mk, _] : meta) {
                    if (mk.rfind("orrery_cplm_lex_skip_", 0) == 0) return true;
                }
                return false;
            }();
            if (!cfg.use_skip_bigram && has_skip_meta) {
                err_out = "CPLM CSR v1 has unexpected orrery_cplm_lex_skip_* metadata while use_skip_bigram=0";
                return false;
            }
            std::uint64_t skip_rows = 0u, skip_nnz = 0u, skip_shift = 0u;
            std::string skip_keys_dt, skip_cnts_dt;
            if (cfg.use_skip_bigram) {
                if (!require_meta_u64("orrery_cplm_lex_skip_rows", skip_rows) ||
                    !require_meta_u64("orrery_cplm_lex_skip_nnz", skip_nnz) ||
                    !require_meta_str("orrery_cplm_lex_skip_keys_dtype", skip_keys_dt) ||
                    !require_meta_u64("orrery_cplm_lex_skip_key_shift", skip_shift) ||
                    !require_meta_str("orrery_cplm_lex_skip_cnts_dtype", skip_cnts_dt)) {
                    return false;
                }
                if (eff_v <= std::numeric_limits<std::uint64_t>::max() / eff_v && skip_rows > eff_v * eff_v) {
                    err_out = "CPLM CSR v1 metadata 'orrery_cplm_lex_skip_rows' exceeds vocab_size^2";
                    return false;
                }
                if (skip_nnz < skip_rows || (skip_rows > 0u && skip_nnz / skip_rows > k_u64) ||
                    (skip_rows == 0u && skip_nnz != 0u) ||
                    (skip_rows > std::numeric_limits<std::uint64_t>::max() / k_u64) || skip_nnz > skip_rows * k_u64) {
                    err_out = "CPLM CSR v1 metadata skip_nnz violates rows <= nnz <= rows * lexical_top_k";
                    return false;
                }
                if (skip_rows >= u32_max || skip_nnz > u32_max) {
                    err_out = "CPLM CSR v1 skip table rows or nnz exceed uint32_t capacity";
                    return false;
                }
            }
            std::uint64_t uni_bytes = 0u, bi_bytes = 0u, skip_bytes = 0u;
            if (!table_compact_bytes(uni_rows, uni_nnz, false, uni_cnts_dt, uni_bytes) ||
                !table_compact_bytes(bi_rows, bi_nnz, true, bi_cnts_dt, bi_bytes) ||
                (cfg.use_skip_bigram &&
                 !table_compact_bytes(skip_rows, skip_nnz, true, skip_cnts_dt, skip_bytes)) ||
                uni_bytes > std::numeric_limits<std::uint64_t>::max() - bi_bytes ||
                (uni_bytes + bi_bytes) > std::numeric_limits<std::uint64_t>::max() - skip_bytes ||
                (uni_bytes + bi_bytes + skip_bytes) > kMaxCsrBytes) {
                err_out = "CPLM CSR v1 compact resident table exceeds 256 MiB cap";
                return false;
            }
            if (cfg.use_skip_bigram) {
                if (skip_keys_dt == "U32") {
                    if (skip_shift != 16ULL || eff_v > 65536ULL) {
                        err_out = "CPLM CSR v1 skip_keys_dtype 'U32' requires skip_key_shift=16 and vocab_size <= 65536";
                        return false;
                    }
                } else if (skip_keys_dt == "I64") {
                    if (skip_shift != 32ULL) {
                        err_out = "CPLM CSR v1 skip_keys_dtype 'I64' requires skip_key_shift=32";
                        return false;
                    }
                } else {
                    err_out = "CPLM CSR v1 invalid skip_keys_dtype '" + skip_keys_dt + "'";
                    return false;
                }
                if (skip_cnts_dt != "U16" && skip_cnts_dt != "U32" && skip_cnts_dt != "F32") {
                    err_out = "CPLM CSR v1 invalid skip_cnts_dtype";
                    return false;
                }
            }
            if (cfg.lex_score_encoding == "mkn_u16_v1") {
                if (uni_cnts_dt != "U16" || bi_cnts_dt != "U16" ||
                    (cfg.use_skip_bigram && skip_cnts_dt != "U16")) {
                    err_out = "CPLM CSR v1 score_encoding='mkn_u16_v1' requires U16 cnts dtype on all lexical tables";
                    return false;
                }
            }
            if (uni_keys_dt != "U16" && uni_keys_dt != "U32" && uni_keys_dt != "I64") {
                err_out = "CPLM CSR v1 invalid uni_keys_dtype '" + uni_keys_dt + "'";
                return false;
            }
            if (uni_keys_dt == "U16" && eff_v > 65536ULL) {
                err_out = "CPLM CSR v1 uni_keys_dtype 'U16' requires vocab_size <= 65536";
                return false;
            }
            if (bi_keys_dt == "U32") {
                if (bi_shift != 16ULL || eff_v > 65536ULL) {
                    err_out = "CPLM CSR v1 bi_keys_dtype 'U32' requires bi_key_shift=16 and vocab_size <= 65536";
                    return false;
                }
            } else if (bi_keys_dt == "I64") {
                if (bi_shift != 32ULL) {
                    err_out = "CPLM CSR v1 bi_keys_dtype 'I64' requires bi_key_shift=32";
                    return false;
                }
            } else {
                err_out = "CPLM CSR v1 invalid bi_keys_dtype '" + bi_keys_dt + "'";
                return false;
            }
            if (indptr_dt != "U32" && indptr_dt != "U64") {
                err_out = "CPLM CSR v1 invalid indptr_dtype '" + indptr_dt + "'";
                return false;
            }
            if (ids_dt != "U16" && ids_dt != "U32") {
                err_out = "CPLM CSR v1 invalid ids_dtype '" + ids_dt + "'";
                return false;
            }
            if (ids_dt == "U16" && eff_v > 65536ULL) {
                err_out = "CPLM CSR v1 ids_dtype 'U16' requires vocab_size <= 65536";
                return false;
            }
            if ((uni_cnts_dt != "U16" && uni_cnts_dt != "U32" && uni_cnts_dt != "F32") ||
                (bi_cnts_dt != "U16" && bi_cnts_dt != "U32" && bi_cnts_dt != "F32")) {
                err_out = "CPLM CSR v1 invalid cnts dtype";
                return false;
            }

            auto require_1d = [&](const std::string& name, const std::string& exp_dt, std::uint64_t exp_len,
                                  const TensorEntry*& out_entry) -> bool {
                const auto it = tensors.find(name);
                if (it == tensors.end()) {
                    err_out = "CPLM CSR v1 sidecar missing required tensor '" + name + "'";
                    return false;
                }
                consumed.insert(name);
                if (it->second.dtype != exp_dt) {
                    err_out = "CPLM CSR v1 tensor '" + name + "' dtype mismatch: got '" +
                              it->second.dtype + "', expected '" + exp_dt + "'";
                    return false;
                }
                if (it->second.shape.size() != 1u || it->second.shape[0] != exp_len) {
                    err_out = "CPLM CSR v1 tensor '" + name + "' shape mismatch (expected 1-D length " +
                              std::to_string(exp_len) + ")";
                    return false;
                }
                out_entry = &it->second;
                return true;
            };

            auto decode_csr_table = [&](const char* label,
                                        std::uint64_t rows,
                                        std::uint64_t nnz,
                                        const std::string& keys_dt,
                                        bool is_bigram,
                                        std::uint64_t key_shift,
                                        const std::string& cnts_dt,
                                        CplmCsrLexTable& out_table) -> bool {
                const std::string prefix = std::string("cplm_head.lex_") + label;
                const TensorEntry* e_keys = nullptr;
                const TensorEntry* e_indptr = nullptr;
                const TensorEntry* e_ids = nullptr;
                const TensorEntry* e_cnts = nullptr;
                if (!require_1d(prefix + "_keys", keys_dt, rows, e_keys) ||
                    !require_1d(prefix + "_indptr", indptr_dt, rows + 1u, e_indptr) ||
                    !require_1d(prefix + "_ids", ids_dt, nnz, e_ids) ||
                    !require_1d(prefix + "_cnts", cnts_dt, nnz, e_cnts)) {
                    return false;
                }
                const std::size_t m = static_cast<std::size_t>(rows);
                const std::size_t nnz_sz = static_cast<std::size_t>(nnz);
                const std::size_t k_lex = cfg.lexical_top_k;
                const std::uint8_t* p_ip = payload + e_indptr->begin;

                if (m == 0u) {
                    const std::uint64_t ip0 = (indptr_dt == "U32")
                                                  ? static_cast<std::uint64_t>(ReadLeU32(p_ip))
                                                  : ReadLeU64(p_ip);
                    if (ip0 != 0u || nnz != 0u) {
                        err_out = std::string("CPLM CSR v1 ") + label + "_indptr endpoints do not match [0, nnz]";
                        return false;
                    }
                    out_table.clear();
                    return true;
                }

                out_table.clear();
                out_table.rows = static_cast<std::uint32_t>(rows);
                out_table.nnz = static_cast<std::uint32_t>(nnz);
                out_table.is_bigram = is_bigram;
                out_table.compact_u16_vocab = compact_u16_vocab;
                out_table.cnts_is_u16 = (cnts_dt == "U16");
                out_table.is_mkn_u16 = (cfg.lex_score_encoding == "mkn_u16_v1");

                // 1. Decode & validate indptr directly into uint32_t storage (no transient U64 copy).
                out_table.indptr.resize(m + 1u);
                for (std::size_t r = 0; r <= m; ++r) {
                    const std::uint64_t ip = (indptr_dt == "U32")
                                                 ? static_cast<std::uint64_t>(ReadLeU32(p_ip + r * 4u))
                                                 : ReadLeU64(p_ip + r * 8u);
                    if (ip > nnz) {
                        err_out = std::string("CPLM CSR v1 ") + label + "_indptr entry exceeds nnz";
                        return false;
                    }
                    out_table.indptr[r] = static_cast<std::uint32_t>(ip);
                }
                if (out_table.indptr[0] != 0u || out_table.indptr[m] != out_table.nnz) {
                    err_out = std::string("CPLM CSR v1 ") + label + "_indptr endpoints do not match [0, nnz]";
                    return false;
                }
                for (std::size_t r = 0; r < m; ++r) {
                    if (out_table.indptr[r + 1u] <= out_table.indptr[r]) {
                        err_out = std::string("CPLM CSR v1 ") + label + "_indptr contains empty or decreasing row";
                        return false;
                    }
                    if (out_table.indptr[r + 1u] - out_table.indptr[r] > static_cast<std::uint32_t>(k_lex)) {
                        err_out = std::string("CPLM CSR v1 ") + label + "_indptr row length exceeds lexical_top_k";
                        return false;
                    }
                }

                // 2. Decode & validate strictly ascending keys directly into compact width-adaptive array.
                if (!is_bigram) {
                    if (compact_u16_vocab) out_table.keys_uni_u16.resize(m);
                    else out_table.keys_uni_u32.resize(m);
                } else {
                    if (compact_u16_vocab) out_table.keys_bi_u32.resize(m);
                    else out_table.keys_bi_u64.resize(m);
                }
                const std::uint8_t* p_k = payload + e_keys->begin;
                const std::uint64_t mask_lo = (key_shift == 16ULL) ? 0xFFFFULL : 0xFFFFFFFFULL;
                std::uint64_t prev_key = 0u;
                for (std::size_t r = 0; r < m; ++r) {
                    std::uint64_t raw_key = 0u;
                    if (keys_dt == "U16") {
                        raw_key = static_cast<std::uint64_t>(ReadLeU16(p_k + r * 2u));
                    } else if (keys_dt == "U32") {
                        raw_key = static_cast<std::uint64_t>(ReadLeU32(p_k + r * 4u));
                    } else {
                        const std::int64_t sk = ReadLeI64(p_k + r * 8u);
                        if (sk < 0) {
                            err_out = std::string("CPLM CSR v1 ") + label + "_keys contains negative I64 key";
                            return false;
                        }
                        raw_key = static_cast<std::uint64_t>(sk);
                    }
                    std::uint64_t compact_key = 0u;
                    if (!is_bigram) {
                        if (raw_key >= eff_v) {
                            err_out = "CPLM CSR v1 uni_keys token ID >= vocab_size";
                            return false;
                        }
                        compact_key = raw_key;
                    } else {
                        const std::uint64_t prev_t = raw_key >> key_shift;
                        const std::uint64_t cur_t = raw_key & mask_lo;
                        if (prev_t >= eff_v || cur_t >= eff_v) {
                            err_out = "CPLM CSR v1 bi_keys unpacked token ID >= vocab_size";
                            return false;
                        }
                        compact_key = compact_u16_vocab
                                          ? ((prev_t << 16u) | cur_t)
                                          : ((prev_t << 32u) | cur_t);
                    }
                    if (r > 0u && compact_key <= prev_key) {
                        err_out = std::string("CPLM CSR v1 ") + label + "_keys must be strictly sorted ascending";
                        return false;
                    }
                    prev_key = compact_key;
                    if (!is_bigram) {
                        if (compact_u16_vocab) out_table.keys_uni_u16[r] = static_cast<std::uint16_t>(compact_key);
                        else out_table.keys_uni_u32[r] = static_cast<std::uint32_t>(compact_key);
                    } else {
                        if (compact_u16_vocab) out_table.keys_bi_u32[r] = static_cast<std::uint32_t>(compact_key);
                        else out_table.keys_bi_u64[r] = compact_key;
                    }
                }

                // 3. Decode & validate ids + cnts directly into compact CSR arrays (zero dense [M, K] alloc).
                if (compact_u16_vocab) out_table.ids_u16.resize(nnz_sz);
                else out_table.ids_u32.resize(nnz_sz);
                if (out_table.cnts_is_u16) out_table.cnts_u16.resize(nnz_sz);
                else out_table.cnts_f32.resize(nnz_sz);

                const std::uint8_t* p_id = payload + e_ids->begin;
                const std::uint8_t* p_c = payload + e_cnts->begin;
                std::vector<std::uint32_t> row_seen;
                row_seen.reserve(k_lex);
                for (std::size_t r = 0; r < m; ++r) {
                    const std::uint32_t beg = out_table.indptr[r];
                    const std::uint32_t end = out_table.indptr[r + 1u];
                    row_seen.clear();
                    double prev_cnt_d = std::numeric_limits<double>::infinity();
                    std::uint32_t prev_id_ord = 0u;
                    bool have_prev = false;
                    for (std::uint32_t idx = beg; idx < end; ++idx) {
                        const std::uint64_t cid_u64 = (ids_dt == "U16")
                                                          ? static_cast<std::uint64_t>(ReadLeU16(p_id + static_cast<std::size_t>(idx) * 2u))
                                                          : static_cast<std::uint64_t>(ReadLeU32(p_id + static_cast<std::size_t>(idx) * 4u));
                        if (cid_u64 >= eff_v) {
                            err_out = std::string("CPLM CSR v1 ") + label + "_ids contains token ID >= vocab_size";
                            return false;
                        }
                        const auto cid = static_cast<std::uint32_t>(cid_u64);
                        for (std::uint32_t prev_cid : row_seen) {
                            if (prev_cid == cid) {
                                err_out = std::string("CPLM CSR v1 ") + label + "_ids contains duplicate ID within row";
                                return false;
                            }
                        }
                        row_seen.push_back(cid);

                        double cnt_ord = 0.0;
                        if (cnts_dt == "U16") {
                            const std::uint16_t u = ReadLeU16(p_c + static_cast<std::size_t>(idx) * 2u);
                            if (u == 0u) {
                                err_out = std::string("CPLM CSR v1 ") + label + "_cnts must be strictly positive and finite";
                                return false;
                            }
                            cnt_ord = static_cast<double>(u);
                            out_table.cnts_u16[idx] = u;
                        } else if (cnts_dt == "U32") {
                            const std::uint32_t u = ReadLeU32(p_c + static_cast<std::size_t>(idx) * 4u);
                            if (u == 0u) {
                                err_out = std::string("CPLM CSR v1 ") + label + "_cnts must be strictly positive and finite";
                                return false;
                            }
                            cnt_ord = static_cast<double>(u);
                            out_table.cnts_f32[idx] = static_cast<float>(u);
                        } else {
                            const float cval = std::bit_cast<float>(ReadLeU32(p_c + static_cast<std::size_t>(idx) * 4u));
                            if (!std::isfinite(cval) || cval <= 0.0F) {
                                err_out = std::string("CPLM CSR v1 ") + label + "_cnts must be strictly positive and finite";
                                return false;
                            }
                            cnt_ord = static_cast<double>(cval);
                            out_table.cnts_f32[idx] = cval;
                        }
                        if (have_prev && (cnt_ord > prev_cnt_d || (cnt_ord == prev_cnt_d && cid <= prev_id_ord))) {
                            err_out = std::string("CPLM CSR v1 ") + label +
                                      " row is not canonically sorted by (-cnt, id)";
                            return false;
                        }
                        have_prev = true;
                        prev_cnt_d = cnt_ord;
                        prev_id_ord = cid;
                        if (compact_u16_vocab) out_table.ids_u16[idx] = static_cast<std::uint16_t>(cid);
                        else out_table.ids_u32[idx] = cid;
                    }
                }
                return true;
            };

            if (!decode_csr_table("uni", uni_rows, uni_nnz, uni_keys_dt, false, 0ULL, uni_cnts_dt, w.lex_uni_csr) ||
                !decode_csr_table("bi", bi_rows, bi_nnz, bi_keys_dt, true, bi_shift, bi_cnts_dt, w.lex_bi_csr)) {
                return false;
            }
            if (cfg.use_skip_bigram) {
                if (!decode_csr_table("skip", skip_rows, skip_nnz, skip_keys_dt, true, skip_shift, skip_cnts_dt, w.lex_skip_csr)) {
                    return false;
                }
            }
        } else if (lex_format == "rans_v1") {
            // OCSR14 encodes the document separator as token 15 in its tables.
            // Require explicit separator == 15 across all architectures (including qwen3)
            // so omitted separator metadata cannot silently disable document resets.
            if (cfg.bos_token_id != static_cast<std::int32_t>(kOcsr14SepToken)) {
                err_out = "CPLM rans_v1 (OCSR14) requires sep_token_id == 15";
                return false;
            }
            if (cfg.vocab_size != kOcsr14VocabSize) {
                err_out = "CPLM rans_v1 (OCSR14) requires vocab_size == 32768";
                return false;
            }
            if (!cfg.use_mkn_backoff || !cfg.use_skip_bigram) {
                err_out = "CPLM rans_v1 (OCSR14) requires use_mkn_backoff=1 and use_skip_bigram=1";
                return false;
            }
            if (is_deployable_companion) {
                const auto enc_it = meta.find("orrery_cplm_lex_score_encoding");
                if (enc_it == meta.end() || enc_it->second != "mkn_u16_v1") {
                    err_out = "CPLM deployable rans_v1 sidecar requires explicit orrery_cplm_lex_score_encoding='mkn_u16_v1'";
                    return false;
                }
            }
            if (const auto lv_it = meta.find("orrery_cplm_lex_vocab_size"); lv_it != meta.end()) {
                std::uint64_t meta_vocab = 0u;
                if (!ParseU64Strict(lv_it->second, meta_vocab) || meta_vocab == 0u ||
                    meta_vocab != static_cast<std::uint64_t>(kOcsr14VocabSize)) {
                    err_out = "CPLM rans_v1 metadata 'orrery_cplm_lex_vocab_size' must equal 32768";
                    return false;
                }
            } else if (is_deployable_companion) {
                err_out = "CPLM deployable rans_v1 sidecar missing required metadata key 'orrery_cplm_lex_vocab_size'";
                return false;
            }
            std::array<std::uint8_t, 32> expected_blob_sha{};
            const std::array<std::uint8_t, 32>* expected_blob_ptr = nullptr;
            if (const auto bsha_it = meta.find("orrery_cplm_lex_rans_blob_sha256"); bsha_it != meta.end()) {
                if (!Ocsr14ParseHexSha256(bsha_it->second, expected_blob_sha)) {
                    err_out = "CPLM metadata 'orrery_cplm_lex_rans_blob_sha256' must be 64 hex chars";
                    return false;
                }
                expected_blob_ptr = &expected_blob_sha;
            }
            const auto blob_it = tensors.find("cplm_head.lex_rans_v1_blob");
            if (blob_it == tensors.end()) {
                err_out = "CPLM rans_v1 sidecar missing required tensor 'cplm_head.lex_rans_v1_blob'";
                return false;
            }
            consumed.insert("cplm_head.lex_rans_v1_blob");
            if (blob_it->second.dtype != "U8" || blob_it->second.shape.size() != 1u) {
                err_out = "CPLM 'cplm_head.lex_rans_v1_blob' must be a 1-D U8 tensor";
                return false;
            }
            const std::uint64_t blob_len = blob_it->second.shape[0];
            if (blob_len < kOcsr14HeaderBytes || blob_len > kOcsr14MaxBytes) {
                err_out = "CPLM 'cplm_head.lex_rans_v1_blob' size out of [108, 16 MiB] bounds";
                return false;
            }
            Ocsr14Unpacked unpacked;
            const std::uint8_t* blob_ptr = payload + blob_it->second.begin;
            const std::size_t blob_sz = static_cast<std::size_t>(blob_len);
            bool unpacked_ok = false;
            bool used_reusable = false;
            if (out_head.use_parallel_ocsr14_decoder()) {
                if (!out_head.helper_state_) {
                    out_head.helper_state_ = std::make_unique<HelperState>();
                }
                std::lock_guard<std::mutex> dec_lock(out_head.helper_state_->ocsr14_mu);
                if (!out_head.helper_state_->ocsr14_decoder) {
                    try {
                        out_head.helper_state_->ocsr14_decoder = std::make_unique<Ocsr14Decoder4T>();
                    } catch (const std::system_error&) {
                        out_head.helper_state_->ocsr14_decoder.reset();
                    } catch (const std::bad_alloc&) {
                        out_head.helper_state_->ocsr14_decoder.reset();
                    }
                }
                if (out_head.helper_state_->ocsr14_decoder) {
                    used_reusable = true;
                    unpacked_ok = out_head.helper_state_->ocsr14_decoder->unpack(
                        blob_ptr, blob_sz, unpacked, err_out, expected_blob_ptr);
                    if (unpacked_ok) {
                        out_head.helper_state_->ocsr14_decoder_calls.fetch_add(1u, std::memory_order_relaxed);
                    }
                } else {
                    unpacked_ok = UnpackOcsr14Ans1T(
                        blob_ptr, blob_sz, unpacked, err_out, UseCplmAvx2(), expected_blob_ptr);
                }
            }
            if (!used_reusable && !out_head.use_parallel_ocsr14_decoder()) {
                unpacked_ok = UnpackOcsr14Ans(
                    blob_ptr, blob_sz, unpacked, err_out, UseCplmAvx2(), expected_blob_ptr);
            }
            if (!unpacked_ok) {
                return false;
            }
            if (const auto tsha_it = meta.find("orrery_cplm_lex_rans_tokenizer_sha256"); tsha_it != meta.end()) {
                std::array<std::uint8_t, 32> expected_tok_sha{};
                if (!Ocsr14ParseHexSha256(tsha_it->second, expected_tok_sha)) {
                    err_out = "CPLM metadata 'orrery_cplm_lex_rans_tokenizer_sha256' must be 64 hex chars";
                    return false;
                }
                if (expected_tok_sha != unpacked.header.tokenizer_sha256) {
                    err_out = "CPLM metadata 'orrery_cplm_lex_rans_tokenizer_sha256' mismatches OCSR14 header digest";
                    return false;
                }
            }
            if (const auto raw_it = meta.find("orrery_cplm_lex_rans_raw_bytes"); raw_it != meta.end()) {
                std::uint64_t expected_raw_bytes = 0u;
                if (!ParseU64Strict(raw_it->second, expected_raw_bytes)) {
                    err_out = "CPLM metadata 'orrery_cplm_lex_rans_raw_bytes' is not a valid unsigned integer";
                    return false;
                }
                const std::uint64_t actual_raw_bytes =
                    2ULL * (static_cast<std::uint64_t>(unpacked.header.stems) + 1ULL +
                            unpacked.header.members + kOcsr14VocabSize) +
                    8ULL * (static_cast<std::uint64_t>(kOcsr14VocabSize) + 1ULL) +
                    (6ULL * unpacked.header.bi_rows + 4ULL * unpacked.header.bi_nnz + 4ULL) +
                    (6ULL * unpacked.header.skip_rows + 4ULL * unpacked.header.skip_nnz + 4ULL) +
                    (6ULL * unpacked.header.uni_rows + 4ULL * unpacked.header.uni_nnz + 4ULL);
                if (actual_raw_bytes != expected_raw_bytes) {
                    err_out = "CPLM metadata 'orrery_cplm_lex_rans_raw_bytes' mismatches unpacked OCSR14 payload size";
                    return false;
                }
            }
            if (const auto psha_it = meta.find("orrery_cplm_lex_rans_payload_sha256"); psha_it != meta.end()) {
                std::array<std::uint8_t, 32> expected_payload_sha{};
                if (!Ocsr14ParseHexSha256(psha_it->second, expected_payload_sha)) {
                    err_out = "CPLM metadata 'orrery_cplm_lex_rans_payload_sha256' must be 64 hex chars";
                    return false;
                }
                if (expected_payload_sha != unpacked.header.payload_sha256) {
                    err_out = "CPLM metadata 'orrery_cplm_lex_rans_payload_sha256' mismatches OCSR14 header digest";
                    return false;
                }
            }
            auto fill_from_group = [](Ocsr14UnpackedGroup& src, CplmCsrLexTable& dst) {
                dst.clear();
                dst.rows = src.rows;
                dst.nnz = src.nnz;
                dst.is_bigram = !src.is_uni;
                dst.compact_u16_vocab = true;
                dst.cnts_is_u16 = true;
                dst.is_mkn_u16 = true;
                dst.indptr = std::move(src.indptr);
                dst.ids_u16 = std::move(src.ids);
                dst.cnts_u16 = std::move(src.codes);
                if (src.is_uni) {
                    dst.keys_uni_u16 = std::move(src.keys);
                } else {
                    dst.dir_vocab_size = kOcsr14VocabSize;
                    dst.prev_offsets = std::move(src.prev_offsets);
                    dst.cur_keys_u16 = std::move(src.keys);
                }
            };
            fill_from_group(unpacked.uni, w.lex_uni_csr);
            fill_from_group(unpacked.bi, w.lex_bi_csr);
            fill_from_group(unpacked.skip, w.lex_skip_csr);
            if (cfg.use_subword_morphology && tensors.find("cplm_head.morph_stem_of_tok") == tensors.end()) {
                w.morph_stem_of_tok = std::move(unpacked.stem_of_tok);
                w.morph_indptr = std::move(unpacked.stem_indptr);
                w.morph_members = std::move(unpacked.stem_members);
                morph_loaded_from_rans = true;
            }
        } else {
            err_out = "CPLM sidecar has unsupported orrery_cplm_lex_format '" + lex_format + "'";
            return false;
        }
    }

    if (cfg.use_subword_morphology) {
        if (morph_loaded_from_rans) {
            if (!require_tensor("cplm_head.morph_gate_proj.weight", {1u, kCplmMorphGateFeatures}, w.morph_gate_w) ||
                !require_scalar("cplm_head.morph_gate_proj.bias", true, w.morph_gate_b)) {
                return false;
            }
            if (!ValidateMorphCsr(w.morph_stem_of_tok, w.morph_indptr, w.morph_members,
                                  cfg.vocab_size, cfg.bos_token_id, err_out)) {
                return false;
            }
        } else {
            auto require_raw_1d = [&](const std::string& name, const std::string& exp_dt,
                                      const TensorEntry*& out_entry) -> bool {
                const auto it = tensors.find(name);
                if (it == tensors.end()) {
                    err_out = "CPLM sidecar missing required morphology tensor '" + name + "'";
                    return false;
                }
                consumed.insert(name);
                if (it->second.dtype != exp_dt || it->second.shape.size() != 1u) {
                    err_out = "CPLM morphology tensor '" + name + "' must be 1-D " + exp_dt;
                    return false;
                }
                out_entry = &it->second;
                return true;
            };
            const TensorEntry* e_stem = nullptr;
            const TensorEntry* e_ip = nullptr;
            const TensorEntry* e_mem = nullptr;
            if (!require_raw_1d("cplm_head.morph_stem_of_tok", "I16", e_stem) ||
                !require_raw_1d("cplm_head.morph_indptr", "U16", e_ip) ||
                !require_raw_1d("cplm_head.morph_members", "U16", e_mem) ||
                !require_tensor("cplm_head.morph_gate_proj.weight", {1u, kCplmMorphGateFeatures}, w.morph_gate_w) ||
                !require_scalar("cplm_head.morph_gate_proj.bias", true, w.morph_gate_b)) {
                return false;
            }
            const std::uint64_t n_stem_u64 = e_stem->shape[0];
            const std::uint64_t n_ip_u64 = e_ip->shape[0];
            const std::uint64_t n_mem_u64 = e_mem->shape[0];
            if (n_stem_u64 != static_cast<std::uint64_t>(cfg.vocab_size) ||
                n_ip_u64 < 1u ||
                n_ip_u64 > static_cast<std::uint64_t>(cfg.vocab_size) + 1u ||
                (n_ip_u64 - 1u) > 32767u ||
                n_mem_u64 > static_cast<std::uint64_t>(cfg.vocab_size)) {
                err_out = "CPLM morphology tensor shapes out of valid vocab/INT16_MAX bounds";
                return false;
            }
            const std::size_t n_stem = static_cast<std::size_t>(n_stem_u64);
            const std::size_t n_ip = static_cast<std::size_t>(n_ip_u64);
            const std::size_t n_mem = static_cast<std::size_t>(n_mem_u64);
            w.morph_stem_of_tok.resize(n_stem);
            w.morph_indptr.resize(n_ip);
            w.morph_members.resize(n_mem);
            const std::uint8_t* p_stem = payload + e_stem->begin;
            for (std::size_t i = 0u; i < n_stem; ++i) {
                w.morph_stem_of_tok[i] = std::bit_cast<std::int16_t>(ReadLeU16(p_stem + i * 2u));
            }
            const std::uint8_t* p_ip = payload + e_ip->begin;
            for (std::size_t i = 0u; i < n_ip; ++i) {
                w.morph_indptr[i] = ReadLeU16(p_ip + i * 2u);
            }
            const std::uint8_t* p_mem = payload + e_mem->begin;
            for (std::size_t i = 0u; i < n_mem; ++i) {
                w.morph_members[i] = ReadLeU16(p_mem + i * 2u);
            }
            if (!ValidateMorphCsr(w.morph_stem_of_tok, w.morph_indptr, w.morph_members,
                                  cfg.vocab_size, cfg.bos_token_id, err_out)) {
                return false;
            }
        }
    }

    // Check no unexpected extra tensors exist (fail closed on unimplemented features like bigram_log_pmi).
    for (const auto& [name, _] : tensors) {
        if (consumed.find(name) == consumed.end()) {
            err_out = "CPLM sidecar contains unexpected tensor '" + name + "'";
            return false;
        }
    }

    if (!BuildFromWeights(cfg, std::move(w), out_head, err_out)) {
        return false;
    }
    out_head.lex_receipt_sha256_ = std::move(lex_receipt_sha256);
    out_head.lex_format_ = cfg.use_novel_lexical_mem ? resolved_lex_format : "none";
    return true;
}

bool CplmHead::BuildFromWeights(const CplmConfig& cfg, CplmWeights weights,
                                CplmHead& out_head, std::string& err_out) {
    err_out.clear();
    if (cfg.dim < 2u || (cfg.dim % 2u) != 0u || cfg.hidden_size == 0u || cfg.vocab_size == 0u) {
        err_out = "CplmHead invalid config dimensions";
        return false;
    }
    if (cfg.vocab_size > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        err_out = "CplmHead vocab_size exceeds INT32_MAX";
        return false;
    }
    if (cfg.use_uncertainty_gate && !cfg.use_induction) {
        err_out = "CplmHead use_uncertainty_gate requires use_induction";
        return false;
    }
    if (cfg.use_support_tilt && !(cfg.use_uncertainty_gate && cfg.use_induction)) {
        err_out = "CplmHead use_support_tilt requires use_uncertainty_gate and use_induction";
        return false;
    }
    if (cfg.use_novel_lexical_mem && !(cfg.use_uncertainty_gate && cfg.use_induction)) {
        err_out = "CplmHead use_novel_lexical_mem requires use_uncertainty_gate and use_induction";
        return false;
    }
    if (cfg.use_dirichlet_backoff &&
        !(cfg.use_induction && cfg.use_uncertainty_gate && cfg.use_novel_lexical_mem)) {
        err_out = "CplmHead use_dirichlet_backoff requires use_induction, use_uncertainty_gate, and use_novel_lexical_mem";
        return false;
    }
    if (cfg.use_mkn_backoff && cfg.use_dirichlet_backoff) {
        err_out = "CplmHead use_mkn_backoff is mutually exclusive with use_dirichlet_backoff";
        return false;
    }
    if ((cfg.use_mkn_backoff || cfg.use_skip_bigram || cfg.use_rich_lex_gate) &&
        !(cfg.use_induction && cfg.use_uncertainty_gate && cfg.use_novel_lexical_mem)) {
        err_out = "CplmHead MKN/skip/rich_lex_gate requires induction, uncertainty gate, and novel lexical memory";
        return false;
    }
    if (cfg.use_subword_morphology && !(cfg.use_induction && cfg.use_uncertainty_gate)) {
        err_out = "CplmHead use_subword_morphology requires induction and uncertainty gate";
        return false;
    }
    if (cfg.lex_score_encoding != "raw_counts_v1" &&
        cfg.lex_score_encoding != "count_v1" &&
        cfg.lex_score_encoding != "mkn_u16_v1" &&
        cfg.lex_score_encoding != "none") {
        err_out = "CplmHead unsupported lex_score_encoding '" + cfg.lex_score_encoding + "'";
        return false;
    }
    if (cfg.use_mkn_backoff && cfg.lex_score_encoding != "mkn_u16_v1") {
        err_out = "CplmHead use_mkn_backoff requires lex_score_encoding='mkn_u16_v1'";
        return false;
    }
    if (!cfg.use_mkn_backoff && cfg.lex_score_encoding == "mkn_u16_v1") {
        err_out = "CplmHead lex_score_encoding='mkn_u16_v1' requires use_mkn_backoff=true";
        return false;
    }
    if (cfg.use_novel_lexical_mem && cfg.lex_score_encoding == "none") {
        err_out = "CplmHead use_novel_lexical_mem=true cannot use lex_score_encoding='none'";
        return false;
    }
    if (cfg.use_novel_lexical_mem && (cfg.lexical_top_k == 0u || cfg.lexical_top_k > 256u)) {
        err_out = "CplmHead lexical_top_k must be in [1, 256]";
        return false;
    }
    if (!std::isfinite(cfg.rope_theta) || cfg.rope_theta <= 0.0 ||
        !std::isfinite(cfg.rms_norm_eps) || cfg.rms_norm_eps <= 0.0F) {
        err_out = "CplmHead invalid rope_theta or rms_norm_eps";
        return false;
    }
    const std::size_t dc = cfg.dim;
    const std::size_t d = cfg.hidden_size;
    const std::size_t v = cfg.vocab_size;
    if (weights.q_sym_proj.size() != dc * d || weights.k_sym_proj.size() != dc * d ||
        weights.q_sym_norm.size() != dc || weights.k_sym_norm.size() != dc ||
        weights.w_copy_sym.size() != d || weights.k_sym_sink.size() != dc) {
        err_out = "CplmHead symbol stream weight shape mismatch";
        return false;
    }
    auto check_all_finite = [&](const std::vector<float>& vec, const char* label) -> bool {
        for (float f : vec) {
            if (!std::isfinite(f)) {
                err_out = std::string("CplmHead non-finite weight in ") + label;
                return false;
            }
        }
        return true;
    };
    if (!check_all_finite(weights.q_sym_proj, "q_sym_proj") ||
        !check_all_finite(weights.k_sym_proj, "k_sym_proj") ||
        !check_all_finite(weights.q_sym_norm, "q_sym_norm") ||
        !check_all_finite(weights.k_sym_norm, "k_sym_norm") ||
        !check_all_finite(weights.w_copy_sym, "w_copy_sym") ||
        !std::isfinite(weights.copy_sym_bias) ||
        !check_all_finite(weights.k_sym_sink, "k_sym_sink") ||
        !std::isfinite(weights.sink_sym_bias)) {
        if (err_out.empty()) err_out = "CplmHead non-finite symbol stream scalar";
        return false;
    }
    if (cfg.use_induction) {
        if (weights.q_ind_proj.size() != dc * d || weights.k_ind_proj.size() != dc * d ||
            weights.q_ind_norm.size() != dc || weights.k_ind_norm.size() != dc ||
            weights.w_copy_ind.size() != d || weights.k_ind_sink.size() != dc) {
            err_out = "CplmHead induction stream weight shape mismatch";
            return false;
        }
        if (!check_all_finite(weights.q_ind_proj, "q_ind_proj") ||
            !check_all_finite(weights.k_ind_proj, "k_ind_proj") ||
            !check_all_finite(weights.q_ind_norm, "q_ind_norm") ||
            !check_all_finite(weights.k_ind_norm, "k_ind_norm") ||
            !check_all_finite(weights.w_copy_ind, "w_copy_ind") ||
            !std::isfinite(weights.copy_ind_bias) ||
            !check_all_finite(weights.k_ind_sink, "k_ind_sink") ||
            !std::isfinite(weights.sink_ind_bias) ||
            !std::isfinite(weights.sink_ind_len_scale) ||
            !std::isfinite(weights.ssmax_ind) ||
            !std::isfinite(weights.sfx_weights[0]) ||
            !std::isfinite(weights.sfx_weights[1]) ||
            !std::isfinite(weights.sfx_weights[2]) ||
            !std::isfinite(weights.raw_recency)) {
            if (err_out.empty()) err_out = "CplmHead non-finite induction stream scalar";
            return false;
        }
    }
    if (cfg.use_uncertainty_gate) {
        if (weights.router_gate_prior.size() != kCplmNumGateFeatures * 2u ||
            weights.router_gate_fc1_w.size() != kCplmGateHiddenDim * kCplmNumGateFeatures ||
            weights.router_gate_fc1_b.size() != kCplmGateHiddenDim ||
            weights.router_gate_fc2_w.size() != 2u * kCplmGateHiddenDim) {
            err_out = "CplmHead uncertainty gate weight shape mismatch";
            return false;
        }
        if (!check_all_finite(weights.router_gate_prior, "router_gate_prior") ||
            !check_all_finite(weights.router_gate_fc1_w, "router_gate_fc1_w") ||
            !check_all_finite(weights.router_gate_fc1_b, "router_gate_fc1_b") ||
            !check_all_finite(weights.router_gate_fc2_w, "router_gate_fc2_w")) {
            return false;
        }
    }
    if (cfg.use_pmi_prior) {
        if (weights.unigram_log_prior.size() != v || weights.lm_delta_bias.size() != v) {
            err_out = "CplmHead PMI prior weight shape mismatch";
            return false;
        }
        if (!check_all_finite(weights.unigram_log_prior, "unigram_log_prior") ||
            !std::isfinite(weights.prior_scale) ||
            !check_all_finite(weights.lm_delta_bias, "lm_delta_bias")) {
            if (err_out.empty()) err_out = "CplmHead non-finite PMI prior_scale";
            return false;
        }
    }
    if (weights.contextual_richgate_6f.enabled) {
        for (std::size_t i = 0u; i < kCplmContextualRichgateWeights; ++i) {
            if (!std::isfinite(weights.contextual_richgate_6f.weights[i])) {
                err_out = "CplmHead contextual_richgate_6f weight is non-finite";
                return false;
            }
        }
        for (std::size_t i = 0u; i < kCplmContextualRichgateFeatures; ++i) {
            if (!std::isfinite(weights.contextual_richgate_6f.feature_mean[i])) {
                err_out = "CplmHead contextual_richgate_6f feature_mean is non-finite";
                return false;
            }
            const float sd = weights.contextual_richgate_6f.feature_std[i];
            if (!std::isfinite(sd) || sd <= 0.0F) {
                err_out = "CplmHead contextual_richgate_6f feature_std must be finite and > 0";
                return false;
            }
        }
    }
    if (cfg.use_support_tilt) {
        if (weights.support_tilt_w.size() != kCplmSupportTiltFeatures) {
            err_out = "CplmHead support_tilt weight shape mismatch";
            return false;
        }
        if (!check_all_finite(weights.support_tilt_w, "support_tilt_w") ||
            !std::isfinite(weights.support_tilt_b)) {
            if (err_out.empty()) err_out = "CplmHead non-finite support_tilt bias";
            return false;
        }
    }
    if (cfg.use_novel_lexical_mem) {
        const std::size_t expected_lex_feats = ExpectedNovelLexGateWidth(cfg);
        if (weights.novel_lex_gate_w.size() != expected_lex_feats) {
            err_out = "CplmHead novel_lex_gate_w shape mismatch";
            return false;
        }
        if (!check_all_finite(weights.novel_lex_gate_w, "novel_lex_gate_w") ||
            !std::isfinite(weights.novel_lex_gate_b)) {
            if (err_out.empty()) err_out = "CplmHead non-finite novel_lex_gate_b";
            return false;
        }
        if (cfg.use_dirichlet_backoff &&
            (!std::isfinite(weights.raw_dirichlet_tau) || !std::isfinite(weights.raw_count_gamma))) {
            err_out = "CplmHead non-finite Dirichlet backoff scalar";
            return false;
        }
        if (cfg.use_skip_bigram) {
            if (cfg.use_dirichlet_backoff && !std::isfinite(weights.raw_skip_tau)) {
                err_out = "CplmHead non-finite raw_skip_tau";
                return false;
            }
            if (!cfg.use_dirichlet_backoff && !std::isfinite(weights.raw_beta_skip)) {
                err_out = "CplmHead non-finite raw_beta_skip";
                return false;
            }
        }
        const std::size_t k_lex = cfg.lexical_top_k;
        const bool compact_u16_vocab = (v <= 65536u);
        auto validate_csr_table = [&](const char* label, bool is_bigram, const CplmCsrLexTable& tbl) -> bool {
            if (tbl.empty()) {
                if (tbl.has_any_storage()) {
                    err_out = std::string("CplmHead lexical CSR ") + label + " empty table has dangling storage";
                    return false;
                }
                return true;
            }
            if (tbl.is_bigram != is_bigram || tbl.compact_u16_vocab != compact_u16_vocab) {
                err_out = std::string("CplmHead lexical CSR ") + label + " metadata flags mismatch config";
                return false;
            }
            const std::size_t m = static_cast<std::size_t>(tbl.rows);
            const std::size_t nnz_sz = static_cast<std::size_t>(tbl.nnz);
            if (tbl.rows == std::numeric_limits<std::uint32_t>::max() ||
                tbl.indptr.size() != m + 1u) {
                err_out = std::string("CplmHead lexical CSR ") + label + " indptr shape mismatch";
                return false;
            }
            const bool has_bi_dir = !tbl.prev_offsets.empty() || !tbl.cur_keys_u16.empty() || tbl.dir_vocab_size != 0u;
            const bool keys_ok =
                (!is_bigram && !has_bi_dir &&  compact_u16_vocab && tbl.keys_uni_u16.size() == m && tbl.keys_uni_u32.empty() && tbl.keys_bi_u32.empty() && tbl.keys_bi_u64.empty()) ||
                (!is_bigram && !has_bi_dir && !compact_u16_vocab && tbl.keys_uni_u32.size() == m && tbl.keys_uni_u16.empty() && tbl.keys_bi_u32.empty() && tbl.keys_bi_u64.empty()) ||
                ( is_bigram &&  compact_u16_vocab && !has_bi_dir && tbl.keys_bi_u32.size() == m && tbl.keys_uni_u16.empty() && tbl.keys_uni_u32.empty() && tbl.keys_bi_u64.empty()) ||
                ( is_bigram &&  compact_u16_vocab &&  has_bi_dir && tbl.keys_bi_u32.empty() && tbl.dir_vocab_size == static_cast<std::uint32_t>(v) && tbl.prev_offsets.size() == v + 1u && tbl.cur_keys_u16.size() == m && tbl.keys_uni_u16.empty() && tbl.keys_uni_u32.empty() && tbl.keys_bi_u64.empty()) ||
                ( is_bigram && !has_bi_dir && !compact_u16_vocab && tbl.keys_bi_u64.size() == m && tbl.keys_uni_u16.empty() && tbl.keys_uni_u32.empty() && tbl.keys_bi_u32.empty());
            const bool ids_ok =
                ( compact_u16_vocab && tbl.ids_u16.size() == nnz_sz && tbl.ids_u32.empty()) ||
                (!compact_u16_vocab && tbl.ids_u32.size() == nnz_sz && tbl.ids_u16.empty());
            const bool cnts_ok =
                ( tbl.cnts_is_u16 && tbl.cnts_u16.size() == nnz_sz && tbl.cnts_f32.empty()) ||
                (!tbl.cnts_is_u16 && tbl.cnts_f32.size() == nnz_sz && tbl.cnts_u16.empty());
            if (!keys_ok || !ids_ok || !cnts_ok) {
                err_out = std::string("CplmHead lexical CSR ") + label + " array length mismatch";
                return false;
            }
            if (tbl.indptr[0] != 0u || tbl.indptr[m] != tbl.nnz) {
                err_out = std::string("CplmHead lexical CSR ") + label + " indptr endpoints mismatch";
                return false;
            }
            if (is_bigram && compact_u16_vocab && has_bi_dir) {
                if (tbl.prev_offsets[0] != 0u || tbl.prev_offsets[v] != tbl.rows) {
                    err_out = std::string("CplmHead lexical CSR ") + label + " prev_offsets endpoints mismatch";
                    return false;
                }
                for (std::size_t p = 0u; p < v; ++p) {
                    const std::uint32_t begin = tbl.prev_offsets[p];
                    const std::uint32_t end = tbl.prev_offsets[p + 1u];
                    if (begin > end || end > tbl.rows) {
                        err_out = std::string("CplmHead lexical CSR ") + label + " invalid prev_offsets span";
                        return false;
                    }
                    for (std::uint32_t r = begin; r < end; ++r) {
                        const std::uint32_t ck = tbl.cur_keys_u16[r];
                        if (ck >= v || (r > begin && ck <= tbl.cur_keys_u16[r - 1u])) {
                            err_out = std::string("CplmHead lexical CSR ") + label + " invalid cur_keys_u16 ordering";
                            return false;
                        }
                    }
                }
                for (std::size_t r = 0; r < m; ++r) {
                    if (tbl.indptr[r + 1u] < tbl.indptr[r] ||
                        tbl.indptr[r + 1u] - tbl.indptr[r] > static_cast<std::uint32_t>(k_lex)) {
                        err_out = std::string("CplmHead lexical CSR ") + label + " invalid indptr row span";
                        return false;
                    }
                }
            } else {
                std::uint64_t prev_key = 0u;
                for (std::size_t r = 0; r < m; ++r) {
                    if (tbl.indptr[r + 1u] < tbl.indptr[r] ||
                        tbl.indptr[r + 1u] - tbl.indptr[r] > static_cast<std::uint32_t>(k_lex)) {
                        err_out = std::string("CplmHead lexical CSR ") + label + " invalid indptr row span";
                        return false;
                    }
                    std::uint64_t cur_key = 0u;
                    if (!is_bigram) {
                        cur_key = compact_u16_vocab ? static_cast<std::uint64_t>(tbl.keys_uni_u16[r])
                                                    : static_cast<std::uint64_t>(tbl.keys_uni_u32[r]);
                        if (cur_key >= v) {
                            err_out = std::string("CplmHead lexical CSR ") + label + " key out of vocab range";
                            return false;
                        }
                    } else {
                        cur_key = compact_u16_vocab ? static_cast<std::uint64_t>(tbl.keys_bi_u32[r])
                                                    : tbl.keys_bi_u64[r];
                        const std::uint64_t p_t = compact_u16_vocab ? (cur_key >> 16u) : (cur_key >> 32u);
                        const std::uint64_t c_t = compact_u16_vocab ? (cur_key & 0xFFFFULL) : (cur_key & 0xFFFFFFFFULL);
                        if (p_t >= v || c_t >= v) {
                            err_out = std::string("CplmHead lexical CSR ") + label + " bigram key out of vocab range";
                            return false;
                        }
                    }
                    if (r > 0u && cur_key <= prev_key) {
                        err_out = std::string("CplmHead lexical CSR ") + label + " keys must be strictly sorted ascending";
                        return false;
                    }
                    prev_key = cur_key;
                }
            }
            for (std::size_t idx = 0; idx < nnz_sz; ++idx) {
                const std::uint64_t cid = compact_u16_vocab ? static_cast<std::uint64_t>(tbl.ids_u16[idx])
                                                            : static_cast<std::uint64_t>(tbl.ids_u32[idx]);
                if (cid >= v) {
                    err_out = std::string("CplmHead lexical CSR ") + label + " id out of vocab range";
                    return false;
                }
                if (tbl.cnts_is_u16) {
                    if (tbl.cnts_u16[idx] == 0u) {
                        err_out = std::string("CplmHead lexical CSR ") + label + " count must be strictly positive";
                        return false;
                    }
                } else {
                    const float c = tbl.cnts_f32[idx];
                    if (!std::isfinite(c) || c <= 0.0F) {
                        err_out = std::string("CplmHead lexical CSR ") + label + " count must be finite and positive";
                        return false;
                    }
                }
            }
            return true;
        };

        auto validate_and_compact_lex = [&](const char* label,
                                            bool is_bigram,
                                            std::vector<std::int64_t>& keys,
                                            std::vector<std::int32_t>& ids,
                                            std::vector<float>& cnts,
                                            CplmCsrLexTable& csr) -> bool {
            const bool has_legacy = !keys.empty() || !ids.empty() || !cnts.empty();
            if (!has_legacy) {
                return validate_csr_table(label, is_bigram, csr);
            }
            if (csr.has_any_storage()) {
                err_out = std::string("CplmHead lexical ") + label + " specifies both native CSR and legacy dense arrays";
                return false;
            }
            const std::size_t m = keys.size();
            if (m > std::numeric_limits<std::size_t>::max() / k_lex ||
                ids.size() != m * k_lex || cnts.size() != m * k_lex) {
                err_out = std::string("CplmHead lexical ") + label + " table shape mismatch";
                return false;
            }
            if (m >= static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
                err_out = std::string("CplmHead lexical ") + label + " row count exceeds uint32_t capacity";
                return false;
            }
            for (std::size_t i = 0; i < m; ++i) {
                if (keys[i] < 0) {
                    err_out = std::string("CplmHead lexical ") + label + "_keys contains negative key";
                    return false;
                }
                if (!is_bigram) {
                    if (static_cast<std::uint64_t>(keys[i]) >= v) {
                        err_out = std::string("CplmHead lexical ") + label + "_keys token ID >= vocab_size";
                        return false;
                    }
                } else {
                    const std::uint64_t raw = static_cast<std::uint64_t>(keys[i]);
                    const std::uint64_t p_t = raw >> 32u;
                    const std::uint64_t c_t = raw & 0xFFFFFFFFULL;
                    if (p_t >= v || c_t >= v) {
                        err_out = std::string("CplmHead lexical ") + label + "_keys bigram token ID >= vocab_size";
                        return false;
                    }
                }
                if (i > 0u && keys[i] <= keys[i - 1u]) {
                    err_out = std::string("CplmHead lexical ") + label + "_keys must be strictly sorted ascending";
                    return false;
                }
            }
            for (std::int32_t tid : ids) {
                if (tid < 0 || static_cast<std::size_t>(tid) > v) {
                    err_out = std::string("CplmHead lexical ") + label + "_ids out of [0, vocab_size] range";
                    return false;
                }
            }
            for (float c : cnts) {
                if (!std::isfinite(c) || c < 0.0F) {
                    err_out = std::string("CplmHead lexical ") + label + "_cnts must be finite and non-negative";
                    return false;
                }
            }

            // Count exact active non-zeros and check whether counts fit lossless uint16_t.
            std::uint64_t nnz_u64 = 0u;
            bool all_u16 = true;
            for (std::size_t idx = 0; idx < ids.size(); ++idx) {
                const std::size_t tid = static_cast<std::size_t>(ids[idx]);
                const float c = cnts[idx];
                if (tid == v && c > 0.0F) {
                    err_out = std::string("CplmHead lexical ") + label + " active candidate ID == vocab_size";
                    return false;
                }
                if (tid < v && c > 0.0F) {
                    ++nnz_u64;
                    if (!(c >= 1.0F && c <= 65535.0F && std::floor(c) == c)) {
                        all_u16 = false;
                    }
                }
            }
            if (nnz_u64 > static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max())) {
                err_out = std::string("CplmHead lexical ") + label + " active nnz exceeds uint32_t capacity";
                return false;
            }
            if (m > 0u) {
                csr.clear();
                csr.rows = static_cast<std::uint32_t>(m);
                csr.nnz = static_cast<std::uint32_t>(nnz_u64);
                csr.is_bigram = is_bigram;
                csr.compact_u16_vocab = compact_u16_vocab;
                csr.cnts_is_u16 = all_u16;
                csr.indptr.resize(m + 1u);
                if (!is_bigram) {
                    if (compact_u16_vocab) csr.keys_uni_u16.resize(m);
                    else csr.keys_uni_u32.resize(m);
                } else {
                    if (compact_u16_vocab) csr.keys_bi_u32.resize(m);
                    else csr.keys_bi_u64.resize(m);
                }
                const std::size_t nnz_sz = static_cast<std::size_t>(nnz_u64);
                if (compact_u16_vocab) csr.ids_u16.resize(nnz_sz);
                else csr.ids_u32.resize(nnz_sz);
                if (all_u16) csr.cnts_u16.resize(nnz_sz);
                else csr.cnts_f32.resize(nnz_sz);

                std::uint32_t out_pos = 0u;
                csr.indptr[0] = 0u;
                for (std::size_t r = 0; r < m; ++r) {
                    if (!is_bigram) {
                        if (compact_u16_vocab) csr.keys_uni_u16[r] = static_cast<std::uint16_t>(keys[r]);
                        else csr.keys_uni_u32[r] = static_cast<std::uint32_t>(keys[r]);
                    } else {
                        const std::uint64_t raw = static_cast<std::uint64_t>(keys[r]);
                        const std::uint64_t p_t = raw >> 32u;
                        const std::uint64_t c_t = raw & 0xFFFFFFFFULL;
                        if (compact_u16_vocab) csr.keys_bi_u32[r] = static_cast<std::uint32_t>((p_t << 16u) | c_t);
                        else csr.keys_bi_u64[r] = raw;
                    }
                    const std::size_t row_base = r * k_lex;
                    for (std::size_t j = 0; j < k_lex; ++j) {
                        const std::size_t tid = static_cast<std::size_t>(ids[row_base + j]);
                        const float c = cnts[row_base + j];
                        if (tid < v && c > 0.0F) {
                            if (compact_u16_vocab) csr.ids_u16[out_pos] = static_cast<std::uint16_t>(tid);
                            else csr.ids_u32[out_pos] = static_cast<std::uint32_t>(tid);
                            if (all_u16) csr.cnts_u16[out_pos] = static_cast<std::uint16_t>(c);
                            else csr.cnts_f32[out_pos] = c;
                            ++out_pos;
                        }
                    }
                    csr.indptr[r + 1u] = out_pos;
                }
            } else {
                csr.clear();
            }

            // Release legacy dense vectors with guaranteed zero capacity so only compact native CSR stays resident.
            std::vector<std::int64_t>{}.swap(keys);
            std::vector<std::int32_t>{}.swap(ids);
            std::vector<float>{}.swap(cnts);
            return true;
        };

        if (!validate_and_compact_lex("uni", false, weights.lex_uni_keys, weights.lex_uni_ids,
                                      weights.lex_uni_cnts, weights.lex_uni_csr) ||
            !validate_and_compact_lex("bi", true, weights.lex_bi_keys, weights.lex_bi_ids,
                                      weights.lex_bi_cnts, weights.lex_bi_csr)) {
            return false;
        }
        if (compact_u16_vocab && !weights.lex_bi_csr.empty()) {
            if (!weights.lex_bi_csr.build_bigram_directory(static_cast<std::uint32_t>(v))) {
                err_out = "CplmHead failed to build compact bigram prefix directory";
                return false;
            }
        }
        if (cfg.use_skip_bigram) {
            if (!validate_csr_table("skip", true, weights.lex_skip_csr)) {
                return false;
            }
            if (cfg.use_mkn_backoff && !weights.lex_skip_csr.empty() &&
                (!weights.lex_skip_csr.is_mkn_u16 || !weights.lex_skip_csr.cnts_is_u16)) {
                err_out = "CplmHead skip CSR must use MKN U16 encoding when use_mkn_backoff=true";
                return false;
            }
            if (compact_u16_vocab && !weights.lex_skip_csr.empty()) {
                if (!weights.lex_skip_csr.build_bigram_directory(static_cast<std::uint32_t>(v))) {
                    err_out = "CplmHead failed to build compact skip-bigram prefix directory";
                    return false;
                }
            }
        } else if (weights.lex_skip_csr.has_any_storage()) {
            err_out = "CplmHead unexpected lex_skip_csr storage while use_skip_bigram=false";
            return false;
        }
        if (cfg.use_mkn_backoff) {
            if ((!weights.lex_uni_csr.empty() && (!weights.lex_uni_csr.is_mkn_u16 || !weights.lex_uni_csr.cnts_is_u16)) ||
                (!weights.lex_bi_csr.empty() && (!weights.lex_bi_csr.is_mkn_u16 || !weights.lex_bi_csr.cnts_is_u16))) {
                err_out = "CplmHead uni/bi CSR must use MKN U16 encoding when use_mkn_backoff=true";
                return false;
            }
        }
    }
    if (cfg.use_subword_morphology) {
        if (weights.morph_gate_w.size() != kCplmMorphGateFeatures) {
            err_out = "CplmHead morph_gate_w shape mismatch (expected 14)";
            return false;
        }
        if (!check_all_finite(weights.morph_gate_w, "morph_gate_w") ||
            !std::isfinite(weights.morph_gate_b)) {
            if (err_out.empty()) err_out = "CplmHead non-finite morph_gate_b";
            return false;
        }
        if (!ValidateMorphCsr(weights.morph_stem_of_tok, weights.morph_indptr, weights.morph_members,
                              v, cfg.bos_token_id, err_out)) {
            return false;
        }
    } else if (!weights.morph_stem_of_tok.empty() || !weights.morph_indptr.empty() ||
               !weights.morph_members.empty() || !weights.morph_gate_w.empty()) {
        err_out = "CplmHead unexpected morphology storage while use_subword_morphology=false";
        return false;
    }

    CplmHead candidate;
    candidate.cfg_ = cfg;
    if (candidate.cfg_.use_induction) {
        candidate.cfg_.ind_rope_dim =
            std::max<std::size_t>(2u, (candidate.cfg_.dim / 2u) & ~static_cast<std::size_t>(1u));
    } else {
        candidate.cfg_.ind_rope_dim = 0u;
    }
    candidate.w_ = std::move(weights);
    if (!candidate.Finalize(err_out)) {
        return false;
    }
    const bool keep_parallel_ocsr14 = out_head.use_parallel_ocsr14_decoder();
    auto keep_helper_state = std::move(out_head.helper_state_);
    out_head = std::move(candidate);
    out_head.use_stats_worker_ = cfg.use_stats_worker;
    out_head.use_parallel_ocsr14_decoder_ = keep_parallel_ocsr14;
    if (keep_helper_state) {
        out_head.helper_state_ = std::move(keep_helper_state);
    }
    if (!out_head.use_stats_worker_) {
        out_head.ResetStatsWorker();
    }
    return true;
}

bool CplmHead::Finalize(std::string& err_out) {
    const std::size_t dc = cfg_.dim;
    if (cfg_.use_q8_pointer_keys && (dc == 0u || (dc % 32u) != 0u)) {
        err_out = "CplmHead use_q8_pointer_keys requires dim to be a positive multiple of 32";
        return false;
    }
    inv_sqrt_dim_ = 1.0F / std::sqrt(static_cast<float>(dc));
    ln_vocab_ = std::log(static_cast<float>(std::max<std::size_t>(2u, cfg_.vocab_size)));

    // Precompute RoPE inverse frequencies in FP64 (matches Orrery `RotaryEmbedding`).
    const std::size_t sym_half = dc / 2u;
    inv_freq_sym_.resize(sym_half);
    for (std::size_t i = 0; i < sym_half; ++i) {
        const double exponent = static_cast<double>(2u * i) / static_cast<double>(dc);
        const double freq_d = 1.0 / std::pow(cfg_.rope_theta, exponent);
        const float freq_f = static_cast<float>(freq_d);
        if (!std::isfinite(freq_d) || !std::isfinite(freq_f)) {
            err_out = "CplmHead rope_theta overflows FP32 symbol inverse frequency";
            return false;
        }
        inv_freq_sym_[i] = freq_f;
    }

    k_sym_sink_normed_ = w_.k_sym_sink;
    RmsNormInPlace(k_sym_sink_normed_.data(), nullptr, dc, cfg_.rms_norm_eps);

    if (cfg_.use_induction) {
        const std::size_t ind_half = cfg_.ind_rope_dim / 2u;
        inv_freq_ind_.resize(ind_half);
        for (std::size_t i = 0; i < ind_half; ++i) {
            const double exponent = static_cast<double>(2u * i) / static_cast<double>(cfg_.ind_rope_dim);
            const double freq_d = 1.0 / std::pow(cfg_.rope_theta, exponent);
            const float freq_f = static_cast<float>(freq_d);
            if (!std::isfinite(freq_d) || !std::isfinite(freq_f)) {
                err_out = "CplmHead rope_theta overflows FP32 induction inverse frequency";
                return false;
            }
            inv_freq_ind_[i] = freq_f;
        }
        k_ind_sink_normed_ = w_.k_ind_sink;
        RmsNormInPlace(k_ind_sink_normed_.data(), nullptr, dc, cfg_.rms_norm_eps);

        const float sw0 = Softplus(w_.sfx_weights[0]);
        const float sw1 = Softplus(w_.sfx_weights[1]);
        const float sw2 = Softplus(w_.sfx_weights[2]);
        sfx_c1_ = sw0;
        sfx_c2_ = sw0 + sw1;
        sfx_c3_ = sfx_c2_ + sw2;
        recency_coef_ = Softplus(w_.raw_recency);
        ssmax_coef_ = Softplus(w_.ssmax_ind);
        sink_len_coef_ = Softplus(w_.sink_ind_len_scale);
    }

    if (cfg_.use_q8_projections) {
        bool scale_rejected = false;
        if (!SetUseQ8Projections(true, &scale_rejected) && !scale_rejected) {
            err_out = "CplmHead failed to enable Q8_0 fused projections (requires dim % 8 == 0 and hidden_size % 32 == 0)";
            return false;
        }
    } else {
        use_q8_projections_ = false;
        q8_proj_tiles_.clear();
    }
    if (lex_format_.empty()) {
        lex_format_ = cfg_.use_novel_lexical_mem ? "csr_v1" : "none";
    }
    return true;
}

bool CplmHead::SetUseQ8Projections(bool enabled, bool* scale_rejected) noexcept {
    if (scale_rejected != nullptr) *scale_rejected = false;
    auto disable = [&]() noexcept {
        use_q8_projections_ = false;
        cfg_.use_q8_projections = false;
        std::vector<CplmQ8ProjTile8>{}.swap(q8_proj_tiles_);
        return false;
    };
    if (!enabled) {
        (void)disable();
        return true;
    }
    const std::size_t dc = cfg_.dim;
    const std::size_t d = cfg_.hidden_size;
    if (dc == 0u || d == 0u || (dc % 8u) != 0u || (d % 32u) != 0u) {
        return disable();
    }
    // Preflight FP16 block scales on raw FP32 weights before allocating packed storage.
    constexpr float kMaxF16Finite = 65504.0F;
    for (const auto* matrix : {&w_.q_sym_proj, &w_.k_sym_proj, &w_.q_ind_proj, &w_.k_ind_proj}) {
        if (!cfg_.use_induction && (matrix == &w_.q_ind_proj || matrix == &w_.k_ind_proj)) continue;
        if (matrix->size() != dc * d) return disable();
        for (std::size_t begin = 0u; begin < matrix->size(); begin += 32u) {
            float peak = 0.0F;
            for (std::size_t k = 0u; k < 32u; ++k) {
                const float value = (*matrix)[begin + k];
                if (!std::isfinite(value)) return disable();
                peak = std::max(peak, std::abs(value));
            }
            const float scale = peak / 127.0F;
            if (!(scale <= kMaxF16Finite)) {
                if (scale_rejected != nullptr) *scale_rejected = true;
                return disable();
            }
        }
    }
    const std::size_t n_mats = cfg_.use_induction ? 4u : 2u;
    const std::size_t rows = n_mats * dc;
    const std::size_t tiles_count = (rows / 8u) * (d / 32u);
    try {
        std::vector<float> stacked(rows * d);
        const std::size_t mat_elems = dc * d;
        std::memcpy(stacked.data() + 0u * mat_elems, w_.q_sym_proj.data(), mat_elems * sizeof(float));
        std::memcpy(stacked.data() + 1u * mat_elems, w_.k_sym_proj.data(), mat_elems * sizeof(float));
        if (cfg_.use_induction) {
            std::memcpy(stacked.data() + 2u * mat_elems, w_.q_ind_proj.data(), mat_elems * sizeof(float));
            std::memcpy(stacked.data() + 3u * mat_elems, w_.k_ind_proj.data(), mat_elems * sizeof(float));
        }
        std::vector<CplmQ8ProjTile8> packed(tiles_count);
        if (UseCplmAvx2() && HasCplmAvx2FmaF16cSupport()) {
            detail::Avx2CplmPackQ8ProjTiles(stacked.data(), rows, d, packed.data());
        } else {
            auto f32_to_f16 = [](float f) noexcept -> std::uint16_t {
                const std::uint32_t u = std::bit_cast<std::uint32_t>(f);
                const std::uint16_t sign = static_cast<std::uint16_t>((u >> 16) & 0x8000u);
                const std::uint32_t exp = (u >> 23) & 0xFFu;
                std::uint32_t mant = u & 0x7FFFFFu;
                if (exp == 255u) {
                    return static_cast<std::uint16_t>(sign | (mant ? 0x7E00u : 0x7C00u));
                }
                const int e = static_cast<int>(exp) - 127 + 15;
                if (e >= 31) return static_cast<std::uint16_t>(sign | 0x7C00u);
                if (e <= 0) {
                    if (e < -10) return sign;
                    mant |= 0x800000u;
                    const int sh = 14 - e;
                    const std::uint32_t rb = 1u << (sh - 1);
                    std::uint32_t sub = mant >> sh;
                    if ((mant & rb) && ((mant & (rb - 1u)) || (sub & 1u))) ++sub;
                    return static_cast<std::uint16_t>(sign | sub);
                }
                std::uint32_t om = mant >> 13;
                std::uint32_t oe = static_cast<std::uint32_t>(e);
                if ((mant & 0x1000u) && ((mant & 0x0FFFu) || (om & 1u))) {
                    ++om;
                    if (om == 0x400u) {
                        om = 0u;
                        ++oe;
                        if (oe >= 31u) return static_cast<std::uint16_t>(sign | 0x7C00u);
                    }
                }
                return static_cast<std::uint16_t>(sign | (oe << 10) | om);
            };
            CplmQ8ProjTile8* tile = packed.data();
            for (std::size_t r = 0u; r < rows; r += 8u) {
                for (std::size_t j = 0u; j < d; j += 32u, ++tile) {
                    for (std::size_t i = 0u; i < 8u; ++i) {
                        const float* x = stacked.data() + d * (r + i) + j;
                        std::int32_t max_bits = 0;
                        for (std::size_t k = 0u; k < 32u; ++k) {
                            const std::int32_t ab = static_cast<std::int32_t>(std::bit_cast<std::uint32_t>(x[k]) & 0x7FFFFFFFu);
                            if (ab > max_bits) max_bits = ab;
                        }
                        const float peak = std::bit_cast<float>(static_cast<std::uint32_t>(max_bits));
                        const float scale = peak / 127.0F;
                        const float inv = (scale >= 1.17549435e-38F) ? (1.0F / scale) : 0.0F;
                        tile->scales[i] = f32_to_f16(scale);
                        for (std::size_t k = 0u; k < 32u; ++k) {
                            const float scaled = x[k] * inv;
                            int qc = 0;
                            if (std::isfinite(scaled)) {
                                const float clamped = std::clamp(scaled, -127.0F, 127.0F);
                                qc = static_cast<int>(std::nearbyint(clamped));
                            }
                            tile->codes[k / 4u][4u * i + (k % 4u)] = static_cast<std::int8_t>(qc);
                        }
                    }
                    std::memset(tile->reserved, 0, sizeof(tile->reserved));
                }
            }
        }
        // Post-verify no encoded binary16 scale became Inf/NaN (exponent bits 0x7C00).
        for (const CplmQ8ProjTile8& t : packed) {
            for (std::uint16_t hs : t.scales) {
                if ((hs & 0x7C00u) == 0x7C00u) {
                    if (scale_rejected != nullptr) *scale_rejected = true;
                    return disable();
                }
            }
        }
        q8_proj_tiles_ = std::move(packed);
        use_q8_projections_ = true;
        cfg_.use_q8_projections = true;
        return true;
    } catch (...) {
        return disable();
    }
}

std::size_t CplmHead::LexicalResidentBytes() const noexcept {
    return w_.lex_uni_csr.resident_payload_bytes() +
           w_.lex_bi_csr.resident_payload_bytes() +
           w_.lex_skip_csr.resident_payload_bytes() +
           w_.morph_stem_of_tok.size() * sizeof(std::int16_t) +
           w_.morph_indptr.size() * sizeof(std::uint16_t) +
           w_.morph_members.size() * sizeof(std::uint16_t) +
           w_.morph_gate_w.size() * sizeof(float) +
           w_.lex_uni_keys.size() * sizeof(std::int64_t) +
           w_.lex_uni_ids.size() * sizeof(std::int32_t) +
           w_.lex_uni_cnts.size() * sizeof(float) +
           w_.lex_bi_keys.size() * sizeof(std::int64_t) +
           w_.lex_bi_ids.size() * sizeof(std::int32_t) +
           w_.lex_bi_cnts.size() * sizeof(float);
}

std::size_t CplmHead::LexicalAllocatedBytes() const noexcept {
    return w_.lex_uni_csr.allocated_bytes() +
           w_.lex_bi_csr.allocated_bytes() +
           w_.lex_skip_csr.allocated_bytes() +
           w_.morph_stem_of_tok.capacity() * sizeof(std::int16_t) +
           w_.morph_indptr.capacity() * sizeof(std::uint16_t) +
           w_.morph_members.capacity() * sizeof(std::uint16_t) +
           w_.morph_gate_w.capacity() * sizeof(float) +
           w_.lex_uni_keys.capacity() * sizeof(std::int64_t) +
           w_.lex_uni_ids.capacity() * sizeof(std::int32_t) +
           w_.lex_uni_cnts.capacity() * sizeof(float) +
           w_.lex_bi_keys.capacity() * sizeof(std::int64_t) +
           w_.lex_bi_ids.capacity() * sizeof(std::int32_t) +
           w_.lex_bi_cnts.capacity() * sizeof(float);
}

void CplmHead::ProjectSymQK(const float* h_normed, std::int32_t doc_pos, float* out_q, float* out_k) const noexcept {
    const std::size_t dc = cfg_.dim;
    const std::size_t d = cfg_.hidden_size;
    DispatchCplmMatVec(w_.q_sym_proj.data(), h_normed, dc, d, out_q);
    DispatchCplmMatVec(w_.k_sym_proj.data(), h_normed, dc, d, out_k);
    RmsNormInPlace(out_q, w_.q_sym_norm.data(), dc, cfg_.rms_norm_eps);
    RmsNormInPlace(out_k, w_.k_sym_norm.data(), dc, cfg_.rms_norm_eps);
    const auto freqs = inv_freq_sym();
    ApplySplitHalfRopeInPlace(out_q, dc, doc_pos, freqs);
    ApplySplitHalfRopeInPlace(out_k, dc, doc_pos, freqs);
}

void CplmHead::ProjectIndQK(const float* h_normed, std::int32_t doc_pos, float* out_q, float* out_k) const noexcept {
    const std::size_t dc = cfg_.dim;
    const std::size_t d = cfg_.hidden_size;
    const std::size_t rdim = cfg_.ind_rope_dim;
    const std::size_t off = dc - rdim;
    DispatchCplmMatVec(w_.q_ind_proj.data(), h_normed, dc, d, out_q);
    DispatchCplmMatVec(w_.k_ind_proj.data(), h_normed, dc, d, out_k);
    RmsNormInPlace(out_q, w_.q_ind_norm.data(), dc, cfg_.rms_norm_eps);
    RmsNormInPlace(out_k, w_.k_ind_norm.data(), dc, cfg_.rms_norm_eps);
    const auto freqs = inv_freq_ind();
    ApplySplitHalfRopeInPlace(out_q + off, rdim, doc_pos, freqs);
    ApplySplitHalfRopeInPlace(out_k + off, rdim, doc_pos, freqs);
}

void CplmHead::ProjectAllQK(const float* h_normed, std::int32_t doc_pos,
                            float* out_q_sym, float* out_k_sym,
                            float* out_q_ind, float* out_k_ind) const noexcept {
    ProjectAllQK(h_normed, doc_pos, out_q_sym, out_k_sym, out_q_ind, out_k_ind,
                 nullptr, 0u, nullptr, 0u);
}

void CplmHead::ProjectAllQK(const float* h_normed, std::int32_t doc_pos,
                            float* out_q_sym, float* out_k_sym,
                            float* out_q_ind, float* out_k_ind,
                            CplmQ8ProjInputBlock* q8_in_scratch, std::size_t q8_in_cap,
                            float* q8_out_scratch, std::size_t q8_out_cap) const noexcept {
    if (!use_q8_projections_ || q8_proj_tiles_.empty()) {
        ProjectSymQK(h_normed, doc_pos, out_q_sym, out_k_sym);
        if (cfg_.use_induction && out_q_ind != nullptr && out_k_ind != nullptr) {
            ProjectIndQK(h_normed, doc_pos, out_q_ind, out_k_ind);
        }
        return;
    }
    const std::size_t dc = cfg_.dim;
    const std::size_t d = cfg_.hidden_size;
    const std::size_t n_mats = cfg_.use_induction ? 4u : 2u;
    const std::size_t rows = n_mats * dc;
    const std::size_t blocks = d / 32u;

    alignas(32) CplmQ8ProjInputBlock stack_in[128];
    alignas(32) float stack_out[512];
    CplmQ8ProjInputBlock* in_buf = stack_in;
    float* out_buf = stack_out;
    if (blocks > 128u) {
        if (q8_in_scratch == nullptr || q8_in_cap < blocks) {
            // Fail closed to zero-allocation FP32 fallback; never allocate inside noexcept.
            ProjectSymQK(h_normed, doc_pos, out_q_sym, out_k_sym);
            if (cfg_.use_induction && out_q_ind != nullptr && out_k_ind != nullptr) {
                ProjectIndQK(h_normed, doc_pos, out_q_ind, out_k_ind);
            }
            return;
        }
        in_buf = q8_in_scratch;
    }
    if (rows > 512u) {
        if (q8_out_scratch == nullptr || q8_out_cap < rows) {
            ProjectSymQK(h_normed, doc_pos, out_q_sym, out_k_sym);
            if (cfg_.use_induction && out_q_ind != nullptr && out_k_ind != nullptr) {
                ProjectIndQK(h_normed, doc_pos, out_q_ind, out_k_ind);
            }
            return;
        }
        out_buf = q8_out_scratch;
    }

    if (UseCplmAvx2() && HasCplmAvx2FmaF16cSupport()) {
        detail::Avx2CplmFusedQ8Proj(q8_proj_tiles_.data(), rows, d, h_normed, in_buf, out_buf);
    } else {
        auto f16_to_f32 = [](std::uint16_t h) noexcept -> float {
            const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16u;
            std::uint32_t m = h & 1023u;
            int e = static_cast<int>((h >> 10u) & 31u);
            if (e == 31) return std::bit_cast<float>(sign | 0x7F800000u | (m << 13u));
            if (e == 0) {
                if (m == 0u) return std::bit_cast<float>(sign);
                e = 1;
                while (m < 1024u) { m <<= 1u; --e; }
                m &= 1023u;
            }
            return std::bit_cast<float>(sign | (static_cast<std::uint32_t>(e + 112) << 23u) | (m << 13u));
        };
        for (std::size_t j = 0u; j < blocks; ++j) {
            const float* x = h_normed + j * 32u;
            std::int32_t max_bits = 0;
            for (std::size_t k = 0u; k < 32u; ++k) {
                const std::int32_t ab = static_cast<std::int32_t>(std::bit_cast<std::uint32_t>(x[k]) & 0x7FFFFFFFu);
                if (ab > max_bits) max_bits = ab;
            }
            const float peak = std::bit_cast<float>(static_cast<std::uint32_t>(max_bits));
            const float scale = peak / 127.0F;
            const float inv = (scale >= 1.17549435e-38F) ? (1.0F / scale) : 0.0F;
            in_buf[j].d = scale;
            for (std::size_t k = 0u; k < 32u; ++k) {
                const float scaled = x[k] * inv;
                int qc = 0;
                if (std::isfinite(scaled)) {
                    const float clamped = std::clamp(scaled, -127.0F, 127.0F);
                    qc = static_cast<int>(std::nearbyint(clamped));
                }
                in_buf[j].codes[k] = static_cast<std::int8_t>(qc);
            }
        }
        const CplmQ8ProjTile8* tile = q8_proj_tiles_.data();
        for (std::size_t r = 0u; r < rows; r += 8u) {
            float acc[8]{};
            for (std::size_t j = 0u; j < blocks; ++j, ++tile) {
                for (std::size_t i = 0u; i < 8u; ++i) {
                    int idot = 0;
                    for (std::size_t g = 0u; g < 8u; ++g) {
                        for (std::size_t c = 0u; c < 4u; ++c) {
                            idot += static_cast<int>(tile->codes[g][4u * i + c]) *
                                    static_cast<int>(in_buf[j].codes[4u * g + c]);
                        }
                    }
                    acc[i] = std::fmaf(static_cast<float>(idot), in_buf[j].d * f16_to_f32(tile->scales[i]), acc[i]);
                }
            }
            std::memcpy(out_buf + r, acc, sizeof(acc));
        }
    }

    std::memcpy(out_q_sym, out_buf + 0u * dc, dc * sizeof(float));
    std::memcpy(out_k_sym, out_buf + 1u * dc, dc * sizeof(float));
    RmsNormInPlace(out_q_sym, w_.q_sym_norm.data(), dc, cfg_.rms_norm_eps);
    RmsNormInPlace(out_k_sym, w_.k_sym_norm.data(), dc, cfg_.rms_norm_eps);
    const auto sym_freqs = inv_freq_sym();
    ApplySplitHalfRopeInPlace(out_q_sym, dc, doc_pos, sym_freqs);
    ApplySplitHalfRopeInPlace(out_k_sym, dc, doc_pos, sym_freqs);

    if (cfg_.use_induction && out_q_ind != nullptr && out_k_ind != nullptr) {
        const std::size_t rdim = cfg_.ind_rope_dim;
        const std::size_t off = dc - rdim;
        std::memcpy(out_q_ind, out_buf + 2u * dc, dc * sizeof(float));
        std::memcpy(out_k_ind, out_buf + 3u * dc, dc * sizeof(float));
        RmsNormInPlace(out_q_ind, w_.q_ind_norm.data(), dc, cfg_.rms_norm_eps);
        RmsNormInPlace(out_k_ind, w_.k_ind_norm.data(), dc, cfg_.rms_norm_eps);
        const auto ind_freqs = inv_freq_ind();
        ApplySplitHalfRopeInPlace(out_q_ind + off, rdim, doc_pos, ind_freqs);
        ApplySplitHalfRopeInPlace(out_k_ind + off, rdim, doc_pos, ind_freqs);
    }
}

bool CplmHead::Score(CplmSession& session, CplmWorkspace& ws, const float* h_normed,
                     std::int32_t current_token_id, const float* base_logits,
                     const float* lm_w_mean_opt, float softcap,
                     float* out_log_probs, CplmScoreResult& out_result,
                     bool commit_to_session, std::string* err_out) const {
    if (!helper_state_) {
        return ScoreWithHelper(session, ws, h_normed, current_token_id, base_logits, lm_w_mean_opt,
                               softcap, out_log_probs, out_result, nullptr, commit_to_session, err_out);
    }
    {
        std::lock_guard<std::mutex> lk(helper_state_->stats_mu);
        if (use_stats_worker_) {
            if (!helper_state_->stats_worker) {
                helper_state_->stats_worker = std::make_unique<CplmStatsWorker>();
            }
            return ScoreWithHelper(session, ws, h_normed, current_token_id, base_logits, lm_w_mean_opt,
                                   softcap, out_log_probs, out_result, helper_state_->stats_worker.get(),
                                   commit_to_session, err_out);
        }
    }
    return ScoreWithHelper(session, ws, h_normed, current_token_id, base_logits, lm_w_mean_opt,
                           softcap, out_log_probs, out_result, nullptr, commit_to_session, err_out);
}

bool CplmHead::ScoreWithHelper(CplmSession& session, CplmWorkspace& ws, const float* h_normed,
                               std::int32_t current_token_id, const float* base_logits,
                               const float* lm_w_mean_opt, float softcap,
                               float* out_log_probs, CplmScoreResult& out_result,
                               CplmStatsWorker* helper,
                               bool commit_to_session, std::string* err_out) const {
    if (h_normed == nullptr || base_logits == nullptr || out_log_probs == nullptr) {
        if (err_out != nullptr) *err_out = "CplmHead::Score received null pointer argument";
        return false;
    }
    if (current_token_id < 0 || static_cast<std::size_t>(current_token_id) >= cfg_.vocab_size) {
        if (err_out != nullptr) *err_out = "CplmHead::Score token_id out of vocab range";
        return false;
    }
    if (cfg_.use_pmi_prior && lm_w_mean_opt == nullptr) {
        if (err_out != nullptr) *err_out = "CplmHead PMI prior requires non-null lm_w_mean_opt vector";
        return false;
    }
    ws.EnsureDim(cfg_.dim);
    if (use_q8_projections_) {
        ws.EnsureQ8Proj(cfg_.hidden_size, cfg_.dim, cfg_.use_induction);
    }
    if (commit_to_session) {
        const std::size_t prev_len = session.size();
        if (!session.Append(*this, h_normed, current_token_id, ws.q_sym.data(),
                            cfg_.use_induction ? ws.q_ind.data() : nullptr, err_out, &ws)) {
            return false;
        }
        const std::size_t doc_start = session.current_doc_start();
        const std::size_t doc_len = session.size() - doc_start;
        const std::int32_t dp_q = session.current_doc_pos();
        const bool use_q8 = session.use_q8_pointer_keys_;
        const bool ok = ScoreInternal(session.tokens_.data(),
                                      use_q8 ? nullptr : session.k_sym_.data(),
                                      (!use_q8 && cfg_.use_induction) ? session.k_ind_.data() : nullptr,
                                      use_q8 ? session.k_sym_q8_.data() : nullptr,
                                      (use_q8 && cfg_.use_induction) ? session.k_ind_q8_.data() : nullptr,
                                      doc_start, doc_len, dp_q,
                                      ws.q_sym.data(), cfg_.use_induction ? ws.q_ind.data() : nullptr,
                                      ws, h_normed, base_logits, lm_w_mean_opt, softcap,
                                      out_log_probs, out_result, err_out, helper, false, nullptr,
                                      &session.declaration_ring());
        if (!ok) {
            session.Truncate(prev_len);
        }
        return ok;
    }

    // Non-mutating score: construct temporary view of the active doc + pending token.
    if (session.use_q8_pointer_keys_ && (cfg_.dim == 0u || (cfg_.dim % 32u) != 0u)) {
        if (err_out != nullptr) {
            *err_out = "CplmHead::Score Q8_0 pointer keys require dim divisible by 32";
        }
        return false;
    }
    if (!session.empty() && (session.dim_ != cfg_.dim || session.use_induction_ != cfg_.use_induction)) {
        if (err_out != nullptr) {
            *err_out = "CplmHead::Score session head geometry mismatch";
        }
        return false;
    }
    const std::size_t prev_len = session.size();
    const bool is_new_doc = (prev_len == 0u) || (cfg_.bos_token_id >= 0 && current_token_id == cfg_.bos_token_id);
    if (!is_new_doc && session.current_doc_pos() >= std::numeric_limits<std::int32_t>::max()) {
        if (err_out != nullptr) {
            *err_out = "CplmHead::Score document position overflow";
        }
        return false;
    }
    const std::size_t doc_start = is_new_doc ? prev_len : session.current_doc_start();
    const std::int32_t dp_q = is_new_doc ? 0 : (session.current_doc_pos() + 1);
    const std::size_t doc_len = static_cast<std::size_t>(dp_q) + 1u;

    std::vector<std::int32_t> tmp_toks(doc_len);
    if (doc_len > 1u) {
        std::memcpy(tmp_toks.data(), session.tokens_.data() + doc_start, (doc_len - 1u) * sizeof(std::int32_t));
    }
    tmp_toks[doc_len - 1u] = current_token_id;
    DeclarationSymbolRing effective_ring = session.declaration_ring();
    if (effective_ring.configured()) {
        effective_ring.Consume(current_token_id, effective_ring.IsKeywordToken(current_token_id));
    }

    if (session.use_q8_pointer_keys_) {
        const std::size_t bpk = cfg_.dim / 32u;
        std::vector<CplmPointerBlockQ8_0> tmp_ks_q8(doc_len * bpk);
        std::vector<CplmPointerBlockQ8_0> tmp_ki_q8;
        if (doc_len > 1u) {
            std::memcpy(tmp_ks_q8.data(), session.k_sym_q8_.data() + doc_start * bpk,
                        (doc_len - 1u) * bpk * sizeof(CplmPointerBlockQ8_0));
        }
        if (cfg_.use_induction) {
            tmp_ki_q8.resize(doc_len * bpk);
            if (doc_len > 1u) {
                std::memcpy(tmp_ki_q8.data(), session.k_ind_q8_.data() + doc_start * bpk,
                            (doc_len - 1u) * bpk * sizeof(CplmPointerBlockQ8_0));
            }
        }
        ProjectAllQK(h_normed, dp_q, ws.q_sym.data(), ws.k_sym.data(),
                     cfg_.use_induction ? ws.q_ind.data() : nullptr,
                     cfg_.use_induction ? ws.k_ind.data() : nullptr,
                     ws.q8_proj_in.data(), ws.q8_proj_in.size(),
                     ws.q8_proj_out.data(), ws.q8_proj_out.size());
        QuantizeCplmKeyFp32ToQ8_0(ws.k_sym.data(), bpk, tmp_ks_q8.data() + (doc_len - 1u) * bpk);
        if (cfg_.use_induction) {
            QuantizeCplmKeyFp32ToQ8_0(ws.k_ind.data(), bpk, tmp_ki_q8.data() + (doc_len - 1u) * bpk);
        }
        return ScoreInternal(tmp_toks.data(), nullptr, nullptr,
                             tmp_ks_q8.data(), cfg_.use_induction ? tmp_ki_q8.data() : nullptr,
                             0u, doc_len, dp_q,
                             ws.q_sym.data(), cfg_.use_induction ? ws.q_ind.data() : nullptr,
                             ws, h_normed, base_logits, lm_w_mean_opt, softcap,
                             out_log_probs, out_result, err_out, helper, false, nullptr,
                             &effective_ring);
    }

    std::vector<float> tmp_ks(doc_len * cfg_.dim);
    std::vector<float> tmp_ki;
    if (doc_len > 1u) {
        std::memcpy(tmp_ks.data(), session.k_sym_.data() + doc_start * cfg_.dim,
                    (doc_len - 1u) * cfg_.dim * sizeof(float));
    }
    if (cfg_.use_induction) {
        tmp_ki.resize(doc_len * cfg_.dim);
        if (doc_len > 1u) {
            std::memcpy(tmp_ki.data(), session.k_ind_.data() + doc_start * cfg_.dim,
                        (doc_len - 1u) * cfg_.dim * sizeof(float));
        }
    }
    ProjectAllQK(h_normed, dp_q, ws.q_sym.data(), tmp_ks.data() + (doc_len - 1u) * cfg_.dim,
                 cfg_.use_induction ? ws.q_ind.data() : nullptr,
                 cfg_.use_induction ? (tmp_ki.data() + (doc_len - 1u) * cfg_.dim) : nullptr,
                 ws.q8_proj_in.data(), ws.q8_proj_in.size(),
                 ws.q8_proj_out.data(), ws.q8_proj_out.size());
    return ScoreInternal(tmp_toks.data(), tmp_ks.data(),
                         cfg_.use_induction ? tmp_ki.data() : nullptr,
                         nullptr, nullptr,
                         0u, doc_len, dp_q,
                         ws.q_sym.data(), cfg_.use_induction ? ws.q_ind.data() : nullptr,
                         ws, h_normed, base_logits, lm_w_mean_opt, softcap,
                         out_log_probs, out_result, err_out, helper, false, nullptr,
                         &effective_ring);
}

bool CplmHead::ScoreLast(const CplmSession& session, CplmWorkspace& ws, const float* h_normed,
                         const float* base_logits, const float* lm_w_mean_opt, float softcap,
                         float* out_log_probs, CplmScoreResult& out_result,
                         std::string* err_out) const {
    if (!helper_state_) {
        return ScoreLastWithHelper(session, ws, h_normed, base_logits, lm_w_mean_opt, softcap,
                                   out_log_probs, out_result, nullptr, err_out);
    }
    {
        std::lock_guard<std::mutex> lk(helper_state_->stats_mu);
        if (use_stats_worker_) {
            if (!helper_state_->stats_worker) {
                helper_state_->stats_worker = std::make_unique<CplmStatsWorker>();
            }
            return ScoreLastWithHelper(session, ws, h_normed, base_logits, lm_w_mean_opt, softcap,
                                       out_log_probs, out_result, helper_state_->stats_worker.get(), err_out);
        }
    }
    return ScoreLastWithHelper(session, ws, h_normed, base_logits, lm_w_mean_opt, softcap,
                               out_log_probs, out_result, nullptr, err_out);
}

bool CplmHead::ScoreLastWithHelper(const CplmSession& session, CplmWorkspace& ws, const float* h_normed,
                                   const float* base_logits, const float* lm_w_mean_opt, float softcap,
                                   float* out_log_probs, CplmScoreResult& out_result,
                                   CplmStatsWorker* helper,
                                   std::string* err_out) const {
    if (session.empty() || h_normed == nullptr || base_logits == nullptr || out_log_probs == nullptr) {
        if (err_out != nullptr) *err_out = "CplmHead::ScoreLast called with empty session or null hidden state";
        return false;
    }
    if (session.use_q8_pointer_keys_ && (cfg_.dim == 0u || (cfg_.dim % 32u) != 0u)) {
        if (err_out != nullptr) {
            *err_out = "CplmHead::ScoreLast Q8_0 pointer keys require dim divisible by 32";
        }
        return false;
    }
    if (session.dim_ != cfg_.dim || session.use_induction_ != cfg_.use_induction) {
        if (err_out != nullptr) {
            *err_out = "CplmHead::ScoreLast session head geometry mismatch";
        }
        return false;
    }
    if (cfg_.use_pmi_prior && lm_w_mean_opt == nullptr) {
        if (err_out != nullptr) *err_out = "CplmHead PMI prior requires non-null lm_w_mean_opt vector";
        return false;
    }
    ws.EnsureDim(cfg_.dim);
    if (use_q8_projections_) {
        ws.EnsureQ8Proj(cfg_.hidden_size, cfg_.dim, cfg_.use_induction);
    }
    ws.EnsureVocab(cfg_.vocab_size);
    const std::size_t doc_start = session.current_doc_start();
    const std::size_t doc_len = session.size() - doc_start;
    if (doc_len == 0u) {
        if (err_out != nullptr) *err_out = "CplmHead::ScoreLast empty active doc";
        return false;
    }
    const std::int32_t dp_q = session.current_doc_pos();

    // Overlap neural vocab stats with Q/K projection AND pointer scan when logits are unmodified.
    const bool need_support = cfg_.use_support_tilt || cfg_.use_novel_lexical_mem || cfg_.use_subword_morphology;
    bool helper_started = false;
    if (helper != nullptr && !cfg_.use_pmi_prior && softcap <= 0.0F && !need_support) {
        helper->Begin(base_logits, cfg_.vocab_size, nullptr, 0u, UseCplmAvx2());
        if (helper_state_ && helper == helper_state_->stats_worker.get()) {
            helper_state_->stats_worker_calls.fetch_add(1u, std::memory_order_relaxed);
        }
        helper_started = true;
    }

    ProjectAllQK(h_normed, dp_q, ws.q_sym.data(), ws.k_sym.data(),
                 cfg_.use_induction ? ws.q_ind.data() : nullptr,
                 cfg_.use_induction ? ws.k_ind.data() : nullptr,
                 ws.q8_proj_in.data(), ws.q8_proj_in.size(),
                 ws.q8_proj_out.data(), ws.q8_proj_out.size());
    const bool use_q8 = session.use_q8_pointer_keys_;
    return ScoreInternal(session.tokens_.data(),
                         use_q8 ? nullptr : session.k_sym_.data(),
                         (!use_q8 && cfg_.use_induction) ? session.k_ind_.data() : nullptr,
                         use_q8 ? session.k_sym_q8_.data() : nullptr,
                         (use_q8 && cfg_.use_induction) ? session.k_ind_q8_.data() : nullptr,
                         doc_start, doc_len, dp_q,
                         ws.q_sym.data(), cfg_.use_induction ? ws.q_ind.data() : nullptr,
                         ws, h_normed, base_logits, lm_w_mean_opt, softcap,
                         out_log_probs, out_result, err_out, helper, helper_started, nullptr,
                         &session.declaration_ring());
}

bool CplmHead::ScoreInternal(const std::int32_t* tok_ptr, const float* k_sym_ptr, const float* k_ind_ptr,
                             const CplmPointerBlockQ8_0* k_sym_q8_ptr, const CplmPointerBlockQ8_0* k_ind_q8_ptr,
                             std::size_t doc_start, std::size_t doc_len, std::int32_t dp_q,
                             const float* q_sym, const float* q_ind,
                             CplmWorkspace& ws, const float* h_normed,
                             const float* base_logits, const float* lm_w_mean_opt, float softcap,
                             float* out_log_probs, CplmScoreResult& out_result,
                             std::string* err_out,
                             CplmStatsWorker* helper,
                             bool helper_already_started,
                             const detail::CplmVocabStatsRaw* precomputed_stats,
                             const DeclarationSymbolRing* decl_ring) const {
    struct HelperJoinGuard {
        CplmStatsWorker* worker = nullptr;
        bool active = false;
        ~HelperJoinGuard() noexcept {
            if (active && worker != nullptr) {
                (void)worker->Finish();
            }
        }
    } helper_guard{helper, helper != nullptr && helper_already_started};

    out_result = {};
    if (base_logits == nullptr || out_log_probs == nullptr || doc_len == 0u) {
        if (err_out != nullptr) *err_out = "CplmHead::ScoreInternal invalid pointers or empty doc";
        return false;
    }
    if ((k_sym_q8_ptr != nullptr || k_ind_q8_ptr != nullptr) &&
        (cfg_.dim == 0u || (cfg_.dim % 32u) != 0u)) {
        if (err_out != nullptr) {
            *err_out = "CplmHead::ScoreInternal Q8_0 pointer keys require dim divisible by 32";
        }
        return false;
    }
    const std::size_t v = cfg_.vocab_size;
    const std::size_t dc = cfg_.dim;
    const std::size_t d = cfg_.hidden_size;

    ws.EnsureVocab(v);
    ws.EnsureDocLen(doc_len);

    // 1. Optional output centering + softcap + PMI prior (`modeling_orrery.py:base_lm_logits`).
    const float* eff_logits = base_logits;
    if (cfg_.use_pmi_prior || softcap > 0.0F) {
        float centering_bias = 0.0F;
        if (cfg_.use_pmi_prior) {
            if (lm_w_mean_opt == nullptr) {
                if (err_out != nullptr) {
                    *err_out = "CplmHead PMI prior requires non-null lm_w_mean_opt vector";
                }
                return false;
            }
            centering_bias = -DispatchCplmDot(h_normed, lm_w_mean_opt, d);
        }
        if (softcap > 0.0F) {
            const float inv_sc = 1.0F / softcap;
            for (std::size_t i = 0; i < v; ++i) {
                float z = base_logits[i] + centering_bias;
                z = softcap * std::tanh(z * inv_sc);
                if (cfg_.use_pmi_prior) {
                    z += w_.prior_scale * w_.unigram_log_prior[i] + w_.lm_delta_bias[i];
                }
                ws.logits_buf[i] = z;
            }
        } else {
            DispatchCplmAddCenteredPrior(base_logits, v, centering_bias, w_.prior_scale,
                                         w_.unigram_log_prior.data(), w_.lm_delta_bias.data(),
                                         ws.logits_buf.data());
        }
        eff_logits = ws.logits_buf.data();
    }

    // 2. Mark active-doc seen tokens for `support_tilt` / `novel_lexical_mem` (O(doc_len), generation-stamped).
    const bool need_support = cfg_.use_support_tilt || cfg_.use_novel_lexical_mem || cfg_.use_subword_morphology;
    const std::uint32_t* seen_ptr = nullptr;
    std::uint32_t cur_seen = 0u;
    if (need_support) {
        cur_seen = ws.NextSeenGen();
        for (std::size_t j = 0; j < doc_len; ++j) {
            const std::int32_t tid = tok_ptr[doc_start + j];
            if (tid >= 0 && static_cast<std::size_t>(tid) < v) {
                ws.seen_gen[static_cast<std::size_t>(tid)] = cur_seen;
            }
        }
        seen_ptr = ws.seen_gen.data();
    }

    // 3. Launch neural vocab stats helper concurrently with pointer scans when enabled.
    bool helper_active = helper_guard.active;
    if (helper != nullptr && precomputed_stats == nullptr && !helper_active) {
        helper->Begin(eff_logits, v, seen_ptr, cur_seen, UseCplmAvx2());
        if (helper_state_ && helper == helper_state_->stats_worker.get()) {
            helper_state_->stats_worker_calls.fetch_add(1u, std::memory_order_relaxed);
        }
        helper_guard.active = true;
        helper_active = true;
    }

    // 4. Symbol stream pointer attention over active doc `[doc_start, doc_start + doc_len)`.
    if (k_sym_q8_ptr != nullptr) {
        const std::size_t bpk = dc / 32u;
        PointerDotsCplmQ8_0(q_sym, k_sym_q8_ptr + doc_start * bpk, doc_len, bpk, inv_sqrt_dim_, ws.sc_sym.data());
    } else {
        const float* doc_ks = k_sym_ptr + doc_start * dc;
        DispatchCplmPointerDots(q_sym, doc_ks, doc_len, dc, inv_sqrt_dim_, ws.sc_sym.data());
    }
    const float sk_sym = DispatchCplmDot(q_sym, k_sym_sink_normed_.data(), dc) * inv_sqrt_dim_ + w_.sink_sym_bias;

    float max_sc_sym = ws.sc_sym[0];
    double sum_exp_sc_sym = 0.0;
    const bool use_avx2_lse = UseCplmAvx2();
    bool sym_has_exp = false;
    if (use_avx2_lse) {
        sum_exp_sc_sym = detail::Avx2CplmPointerLseAndSub(ws.sc_sym.data(), doc_len, ws.la_sym.data(), &max_sc_sym);
        sym_has_exp = std::isfinite(max_sc_sym) && sum_exp_sc_sym > 0.0;
    } else {
        for (std::size_t j = 1; j < doc_len; ++j) {
            if (ws.sc_sym[j] > max_sc_sym) max_sc_sym = ws.sc_sym[j];
        }
        for (std::size_t j = 0; j < doc_len; ++j) {
            const double ev = std::exp(static_cast<double>(ws.sc_sym[j] - max_sc_sym));
            ws.la_sym[j] = static_cast<float>(ev);
            sum_exp_sc_sym += ev;
        }
        sym_has_exp = std::isfinite(max_sc_sym) && sum_exp_sc_sym > 0.0;
    }
    const float max_sym_all = std::max(max_sc_sym, sk_sym);
    const float lse_sc_sym = max_sc_sym + static_cast<float>(std::log(sum_exp_sc_sym));
    // Exact single-pass reuse of sum_exp_sc_sym (eliminates the redundant second doc_len exp pass!).
    const double sum_exp_sym_all = sum_exp_sc_sym * std::exp(static_cast<double>(max_sc_sym) - max_sym_all) +
                                   std::exp(static_cast<double>(sk_sym) - max_sym_all);
    const float lse_sym_all = max_sym_all + static_cast<float>(std::log(sum_exp_sym_all));
    const float ls_sym = sk_sym - lse_sym_all;

    // 5. Induction stream pointer attention over `j in [0, doc_len - 1)` -> token `j + 1`.
    const std::size_t n_ind = (cfg_.use_induction && doc_len > 1u) ? (doc_len - 1u) : 0u;
    float ls_ind = -std::numeric_limits<float>::infinity();
    float max_sc_ind = 0.0F;
    float lse_ind_all = 0.0F;
    bool ind_has_exp = false;
    float sk_ind = 0.0F;
    bool has_m1 = false;
    bool has_m2 = false;
    bool has_m3 = false;

    if (cfg_.use_induction) {
        const float dp_q_f = static_cast<float>(dp_q);
        const float ss_mult_ind = 1.0F + ssmax_coef_ * std::log(dp_q_f + 2.718281828459045F) * 0.25F;
        const float sink_len_ind = sink_len_coef_ * std::log(dp_q_f + 1.0F);
        sk_ind = DispatchCplmDot(q_ind, k_ind_sink_normed_.data(), dc) * inv_sqrt_dim_ +
                 w_.sink_ind_bias + sink_len_ind;

        if (n_ind > 0u) {
            const float ind_scale = inv_sqrt_dim_ * ss_mult_ind;
            if (k_ind_q8_ptr != nullptr) {
                const std::size_t bpk = dc / 32u;
                PointerDotsCplmQ8_0(q_ind, k_ind_q8_ptr + doc_start * bpk, n_ind, bpk, ind_scale, ws.sc_ind.data());
            } else {
                const float* doc_ki = k_ind_ptr + doc_start * dc;
                DispatchCplmPointerDots(q_ind, doc_ki, n_ind, dc, ind_scale, ws.sc_ind.data());
            }

            const std::size_t q_abs_in_doc = doc_len - 1u;
            const std::int32_t q_tok0 = tok_ptr[doc_start + q_abs_in_doc];
            const std::int32_t q_tok1 = (dp_q >= 1) ? tok_ptr[doc_start + q_abs_in_doc - 1u] : -2;
            const std::int32_t q_tok2 = (dp_q >= 2) ? tok_ptr[doc_start + q_abs_in_doc - 2u] : -3;

            for (std::size_t j = 0; j < n_ind; ++j) {
                const std::int32_t k_tok0 = tok_ptr[doc_start + j];
                const bool m1 = (q_tok0 == k_tok0);
                bool m2 = false;
                bool m3 = false;
                if (m1) {
                    has_m1 = true;
                    if (dp_q >= 1 && j >= 1u && q_tok1 == tok_ptr[doc_start + j - 1u]) {
                        m2 = true;
                        has_m2 = true;
                        if (dp_q >= 2 && j >= 2u && q_tok2 == tok_ptr[doc_start + j - 2u]) {
                            m3 = true;
                            has_m3 = true;
                        }
                    }
                }
                const float sfx_bonus = m3 ? sfx_c3_ : (m2 ? sfx_c2_ : (m1 ? sfx_c1_ : 0.0F));
                ws.sc_ind[j] += sfx_bonus - recency_coef_ * ws.log_dist[q_abs_in_doc - j - 1u];
            }

            max_sc_ind = ws.sc_ind[0];
            double sum_exp_sc_ind = 0.0;
            if (use_avx2_lse) {
                sum_exp_sc_ind = detail::Avx2CplmPointerLseAndSub(ws.sc_ind.data(), n_ind, ws.la_ind.data(), &max_sc_ind);
                ind_has_exp = std::isfinite(max_sc_ind) && sum_exp_sc_ind > 0.0;
            } else {
                for (std::size_t j = 1; j < n_ind; ++j) {
                    if (ws.sc_ind[j] > max_sc_ind) max_sc_ind = ws.sc_ind[j];
                }
                for (std::size_t j = 0; j < n_ind; ++j) {
                    const double ev = std::exp(static_cast<double>(ws.sc_ind[j] - max_sc_ind));
                    ws.la_ind[j] = static_cast<float>(ev);
                    sum_exp_sc_ind += ev;
                }
                ind_has_exp = std::isfinite(max_sc_ind) && sum_exp_sc_ind > 0.0;
            }
            const float max_ind_all = std::max(max_sc_ind, sk_ind);
            const double sum_exp_ind_all = sum_exp_sc_ind * std::exp(static_cast<double>(max_sc_ind) - max_ind_all) +
                                           std::exp(static_cast<double>(sk_ind) - max_ind_all);
            lse_ind_all = max_ind_all + static_cast<float>(std::log(sum_exp_ind_all));
            ls_ind = sk_ind - lse_ind_all;
        } else {
            // No valid induction keys (`doc_pos == 0`): sink absorbs 100% of induction mass.
            ls_ind = 0.0F;
        }
    }

    // Join neural vocab stats after both pointer scans complete (Wave-14 lane07 overlap).
    detail::CplmVocabStatsRaw stats{};
    if (precomputed_stats != nullptr) {
        stats = *precomputed_stats;
    } else if (helper_active) {
        stats = helper->Finish();
        helper_guard.active = false;
    } else {
        stats = DispatchCplmVocabStats(eff_logits, v, seen_ptr, cur_seen);
    }
    if (!stats.has_finite || !(stats.sum_exp > 0.0F)) {
        if (err_out != nullptr) *err_out = "CplmHead received non-finite base logits";
        return false;
    }
    const float ln_s = std::log(stats.sum_exp);
    const float lse_base = stats.top1 + ln_s;
    out_result.lse_base = lse_base;

    // 6. Mixture gate (`log_w_lm0`, `log_w_sym`, `log_w_ind`).
    float phi[kCplmNumGateFeatures]{};
    const float base_z_sym = DispatchCplmDot(h_normed, w_.w_copy_sym.data(), d) + w_.copy_sym_bias;
    float base_z_ind = -std::numeric_limits<float>::infinity();
    float log_w_lm0 = 0.0F;
    float log_w_sym = 0.0F;
    float log_w_ind = -std::numeric_limits<float>::infinity();

    if (cfg_.use_induction) {
        base_z_ind = DispatchCplmDot(h_normed, w_.w_copy_ind.data(), d) + w_.copy_ind_bias;
    }

    if (cfg_.use_uncertainty_gate) {
        const float ent = ln_s + stats.sum_neg_d_exp / stats.sum_exp;
        const float doc_len_q = static_cast<float>(dp_q) + 1.0F;
        const float raw_ind_adv = (n_ind > 0u) ? ((max_sc_ind - sk_ind) / 3.5F) : -4.0F;

        phi[0] = ent / ln_vocab_ - 0.50F;
        phi[1] = -(stats.top1 - lse_base) / ln_vocab_ - 0.40F;
        phi[2] = 0.50F - std::tanh(std::max(0.0F, stats.top1 - stats.top2) * 0.35F);
        phi[3] = std::tanh((max_sc_sym - sk_sym) / 3.0F);
        phi[4] = std::tanh((max_sc_sym - (lse_sc_sym - std::log(doc_len_q))) / 2.5F);
        phi[5] = std::tanh(raw_ind_adv);
        phi[6] = std::log(doc_len_q) / std::log(257.0F) - 0.50F;
        phi[7] = (dp_q == 0) ? 1.0F : 0.0F;
        phi[8] = (has_m1 ? 1.0F : 0.0F) - 0.65F;
        phi[9] = (has_m2 ? 1.0F : 0.0F) + (has_m3 ? 0.50F : 0.0F);

        float hidden[kCplmGateHiddenDim]{};
        for (std::size_t h_i = 0; h_i < kCplmGateHiddenDim; ++h_i) {
            float acc = w_.router_gate_fc1_b[h_i];
            const float* row = w_.router_gate_fc1_w.data() + h_i * kCplmNumGateFeatures;
            for (std::size_t f_i = 0; f_i < kCplmNumGateFeatures; ++f_i) {
                acc += row[f_i] * phi[f_i];
            }
            hidden[h_i] = Silu(acc);
        }
        float gate_mod[2]{};
        for (std::size_t o = 0; o < 2u; ++o) {
            float prior_acc = 0.0F;
            for (std::size_t f_i = 0; f_i < kCplmNumGateFeatures; ++f_i) {
                prior_acc += phi[f_i] * w_.router_gate_prior[f_i * 2u + o];
            }
            float mlp_acc = 0.0F;
            const float* row = w_.router_gate_fc2_w.data() + o * kCplmGateHiddenDim;
            for (std::size_t h_i = 0; h_i < kCplmGateHiddenDim; ++h_i) {
                mlp_acc += hidden[h_i] * row[h_i];
            }
            gate_mod[o] = prior_acc + 4.0F * mlp_acc;
        }
        const float z_lm = 0.0F;
        const float z_sym = base_z_sym + gate_mod[0];
        const float z_ind = base_z_ind + gate_mod[1];
        const float z_max = std::max({z_lm, z_sym, z_ind});
        const float lse_g = z_max + std::log(std::exp(z_lm - z_max) + std::exp(z_sym - z_max) +
                                             std::exp(z_ind - z_max));
        log_w_lm0 = z_lm - lse_g;
        log_w_sym = z_sym - lse_g;
        log_w_ind = z_ind - lse_g;
    } else if (cfg_.use_induction) {
        const float z_lm = lse_base;
        const float z_max = std::max({z_lm, base_z_sym, base_z_ind});
        const float lse_g = z_max + std::log(std::exp(z_lm - z_max) + std::exp(base_z_sym - z_max) +
                                             std::exp(base_z_ind - z_max));
        log_w_lm0 = z_lm - lse_g;
        log_w_sym = base_z_sym - lse_g;
        log_w_ind = base_z_ind - lse_g;
    } else {
        const float z_lm = lse_base;
        const float z_max = std::max(z_lm, base_z_sym);
        const float lse_g = z_max + std::log(std::exp(z_lm - z_max) + std::exp(base_z_sym - z_max));
        log_w_lm0 = z_lm - lse_g;
        log_w_sym = base_z_sym - lse_g;
    }

    const float log_w_gen = cfg_.use_induction
                                ? LogAddExp(LogAddExp(log_w_lm0, log_w_sym + ls_sym), log_w_ind + ls_ind)
                                : LogAddExp(log_w_lm0, log_w_sym + ls_sym);

    // 7. Fill dense generative log-probs, then fuse ONLY O(|S_t|) copy entries via generation-stamped LogAddExp.
    DispatchCplmFillBaseLogProbs(eff_logits, v, log_w_gen - lse_base, out_log_probs);

    const std::uint32_t cur_gen = ws.NextAccumGen();
    const double log_sym_scale = static_cast<double>(log_w_sym) + static_cast<double>(max_sc_sym) - static_cast<double>(lse_sym_all);
    const double log_ind_scale = (n_ind > 0u)
                                     ? (static_cast<double>(log_w_ind) + static_cast<double>(max_sc_ind) - static_cast<double>(lse_ind_all))
                                     : -1000.0;
    const bool fast_linear = sym_has_exp && std::isfinite(log_sym_scale) && log_sym_scale > -80.0 &&
                             (!cfg_.use_induction || n_ind == 0u ||
                              (ind_has_exp && std::isfinite(log_ind_scale) && log_ind_scale > -80.0));
    if (fast_linear) {
        // Linear-domain scatter using AVX2 Remez exp weights already stored in ws.la_sym / ws.la_ind.
        // Cuts ~2*L scalar LogAddExp calls down to O(|unique_touched|) std::log calls.
        const float w_sym_f = static_cast<float>(std::exp(log_sym_scale));
        const float w_ind_f = (n_ind > 0u) ? static_cast<float>(std::exp(log_ind_scale)) : 0.0F;
        const std::size_t v_sz = v;
        if (cfg_.use_induction && n_ind > 0u) {
            const std::int32_t t0 = tok_ptr[doc_start];
            if (static_cast<std::size_t>(t0) < v_sz) {
                ws.accum_gen[static_cast<std::size_t>(t0)] = cur_gen;
                ws.accum_val[static_cast<std::size_t>(t0)] = w_sym_f * ws.la_sym[0];
                ws.touched_ids.push_back(t0);
            }
            for (std::size_t j = 1u; j < doc_len; ++j) {
                const std::int32_t tok_id = tok_ptr[doc_start + j];
                if (static_cast<std::size_t>(tok_id) < v_sz) {
                    const std::size_t uid = static_cast<std::size_t>(tok_id);
                    const float add = w_sym_f * ws.la_sym[j] + w_ind_f * ws.la_ind[j - 1u];
                    if (ws.accum_gen[uid] != cur_gen) {
                        ws.accum_gen[uid] = cur_gen;
                        ws.accum_val[uid] = add;
                        ws.touched_ids.push_back(tok_id);
                    } else {
                        ws.accum_val[uid] += add;
                    }
                }
            }
        } else {
            for (std::size_t j = 0u; j < doc_len; ++j) {
                const std::int32_t tok_id = tok_ptr[doc_start + j];
                if (static_cast<std::size_t>(tok_id) < v_sz) {
                    const std::size_t uid = static_cast<std::size_t>(tok_id);
                    const float add = w_sym_f * ws.la_sym[j];
                    if (ws.accum_gen[uid] != cur_gen) {
                        ws.accum_gen[uid] = cur_gen;
                        ws.accum_val[uid] = add;
                        ws.touched_ids.push_back(tok_id);
                    } else {
                        ws.accum_val[uid] += add;
                    }
                }
            }
        }
        for (std::int32_t tok_id : ws.touched_ids) {
            const std::size_t uid = static_cast<std::size_t>(tok_id);
            const float mass = ws.accum_val[uid];
            if (mass > 0.0F) {
                out_log_probs[uid] = LogAddExp(out_log_probs[uid], std::log(mass));
            }
        }
    } else {
        auto scatter_copy = [&](std::int32_t tok_id, float log_val) noexcept {
            if (tok_id < 0 || static_cast<std::size_t>(tok_id) >= v || !std::isfinite(log_val)) {
                return;
            }
            const std::size_t uid = static_cast<std::size_t>(tok_id);
            if (ws.accum_gen[uid] != cur_gen) {
                ws.accum_gen[uid] = cur_gen;
                ws.accum_val[uid] = log_val;
                ws.touched_ids.push_back(tok_id);
            } else {
                ws.accum_val[uid] = LogAddExp(ws.accum_val[uid], log_val);
            }
        };
        for (std::size_t j = 0; j < doc_len; ++j) {
            scatter_copy(tok_ptr[doc_start + j], ws.sc_sym[j] - lse_sym_all + log_w_sym);
        }
        if (cfg_.use_induction) {
            for (std::size_t j = 0; j < n_ind; ++j) {
                scatter_copy(tok_ptr[doc_start + j + 1u], ws.sc_ind[j] - lse_ind_all + log_w_ind);
            }
        }
        for (std::int32_t tok_id : ws.touched_ids) {
            const std::size_t uid = static_cast<std::size_t>(tok_id);
            out_log_probs[uid] = LogAddExp(out_log_probs[uid], ws.accum_val[uid]);
        }
    }

    const std::size_t sym_ind_touched = ws.touched_ids.size();

    // 8. Optional support-partitioned log-odds tilt + disjoint exclusive novel-token lexical memory
    //    (`modeling_orrery.py:6945-7250`).
    float log_z = 0.0F;
    float support_tilt_delta = 0.0F;
    float novel_lex_alpha = 0.0F;
    float dirichlet_lam_bi = 0.0F;
    bool last_has_bigram_hit = false;
    bool last_has_skip_hit = false;
    bool last_used_contextual_richgate = false;
    std::size_t lex_touched = 0u;
    if (need_support) {
        const bool has_outside = (stats.has_unseen != 0) && (stats.unseen_sum_exp > 0.0F);
        float lu = -std::numeric_limits<float>::infinity();
        float u_prob = 0.0F;
        if (has_outside) {
            const float lse_unseen = stats.unseen_max + std::log(stats.unseen_sum_exp);
            const float lb_outside = lse_unseen - lse_base;
            const float raw_lu = log_w_gen + lb_outside;
            if (std::isfinite(raw_lu)) {
                lu = std::min(0.0F, raw_lu);
                u_prob = std::exp(lu);
            }
        }
        const float top1_seen =
            (ws.seen_gen[static_cast<std::size_t>(stats.top1_idx)] == cur_seen) ? 1.0F : 0.0F;

        if (cfg_.use_support_tilt) {
            float tilt_dot = w_.support_tilt_b;
            for (std::size_t i = 0; i < kCplmNumGateFeatures; ++i) {
                tilt_dot += w_.support_tilt_w[i] * phi[i];
            }
            tilt_dot += w_.support_tilt_w[10] * top1_seen;
            tilt_dot += w_.support_tilt_w[11] * u_prob;
            const float cand_delta = 2.0F * std::tanh(tilt_dot * 0.5F);
            const float cand_arg = std::max(-1.0F + 1.0e-7F, u_prob * std::expm1(cand_delta));
            const float cand_log_z = std::log1p(cand_arg);
            if (std::isfinite(cand_delta) && std::isfinite(cand_log_z)) {
                support_tilt_delta = cand_delta;
                log_z = cand_log_z;
            }
        }

        if (cfg_.use_novel_lexical_mem) {
            const std::size_t q_abs_in_doc = doc_len - 1u;
            const std::int32_t q_tok = tok_ptr[doc_start + q_abs_in_doc];
            const std::int32_t q_prev_tok = (dp_q >= 1) ? tok_ptr[doc_start + q_abs_in_doc - 1u] : -1;
            const std::int32_t q_prev2_tok = (dp_q >= 2) ? tok_ptr[doc_start + q_abs_in_doc - 2u] : -1;
            const std::int32_t sep_id = cfg_.bos_token_id;
            const bool not_sep_q = (sep_id < 0) || (q_tok != sep_id);
            const bool not_sep_p1 = (sep_id < 0) || (q_prev_tok != sep_id);

            auto csr_val = [](const CplmCsrLexTable& tbl, std::uint32_t idx) noexcept -> float {
                if (tbl.cnts_is_u16) {
                    const std::uint16_t raw = tbl.cnts_u16[idx];
                    return tbl.is_mkn_u16 ? DecodeMknU16(raw, !tbl.is_bigram) : static_cast<float>(raw);
                }
                return tbl.cnts_f32[idx];
            };

            auto lookup_csr = [&](const CplmCsrLexTable& tbl,
                                  bool valid_q,
                                  std::int32_t prev_tok,
                                  std::int32_t cur_tok,
                                  std::uint32_t& out_beg,
                                  std::uint32_t& out_end,
                                  float& out_unseen_sum) noexcept -> bool {
                out_beg = 0u;
                out_end = 0u;
                out_unseen_sum = 0.0F;
                std::size_t row = 0u;
                if (!valid_q || !tbl.find_row(prev_tok, cur_tok, row, UseCplmAvx2())) return false;
                out_beg = tbl.indptr[row];
                out_end = tbl.indptr[row + 1u];
                double s = 0.0;
                for (std::uint32_t idx = out_beg; idx < out_end; ++idx) {
                    const std::size_t cid = tbl.compact_u16_vocab
                                                ? static_cast<std::size_t>(tbl.ids_u16[idx])
                                                : static_cast<std::size_t>(tbl.ids_u32[idx]);
                    if (cid < v && ws.seen_gen[cid] != cur_seen) {
                        const float val = csr_val(tbl, idx);
                        if (std::isfinite(val) && val > 0.0F) {
                            s += static_cast<double>(val);
                        }
                    }
                }
                out_unseen_sum = static_cast<float>(s);
                return std::isfinite(out_unseen_sum);
            };

            std::uint32_t bi_beg = 0u, bi_end = 0u;
            float bi_unseen_sum = 0.0F;
            const bool bi_valid = (q_prev_tok >= 0) && (static_cast<std::size_t>(q_prev_tok) < v) &&
                                  (q_tok >= 0) && (static_cast<std::size_t>(q_tok) < v);
            const bool bi_ok = lookup_csr(w_.lex_bi_csr, bi_valid, q_prev_tok, q_tok,
                                          bi_beg, bi_end, bi_unseen_sum);

            std::uint32_t uni_beg = 0u, uni_end = 0u;
            float uni_unseen_sum = 0.0F;
            const bool uni_valid = (q_tok >= 0) && (static_cast<std::size_t>(q_tok) < v);
            const bool uni_ok = lookup_csr(w_.lex_uni_csr, uni_valid, -1, q_tok,
                                           uni_beg, uni_end, uni_unseen_sum);

            std::uint32_t sk_beg = 0u, sk_end = 0u;
            float sk_unseen_sum = 0.0F;
            // Strict `<|file_sep|>` isolation: `q-2` must lie inside active doc (`dp_q >= 2`) and neither q nor q-1 is sep.
            const bool sk_valid = cfg_.use_skip_bigram && (dp_q >= 2) && not_sep_q && not_sep_p1 &&
                                  (q_prev2_tok >= 0) && (static_cast<std::size_t>(q_prev2_tok) < v) &&
                                  (q_tok >= 0) && (static_cast<std::size_t>(q_tok) < v);
            const bool sk_ok = sk_valid && lookup_csr(w_.lex_skip_csr, true, q_prev2_tok, q_tok,
                                                      sk_beg, sk_end, sk_unseen_sum);
            // Single-pass causal hit flags (0 extra table lookups, 0 extra bytes).
            const bool has_bigram_hit = bi_ok && (bi_unseen_sum > 0.0F);
            const bool has_skip_hit = sk_ok && (sk_unseen_sum > 0.0F);
            last_has_bigram_hit = has_bigram_hit;
            last_has_skip_hit = has_skip_hit;

            auto gather_raw_unmasked = [&](const CplmCsrLexTable& tbl,
                                           bool ok,
                                           std::uint32_t beg,
                                           std::uint32_t end,
                                           std::size_t* out_ids,
                                           float* out_vals,
                                           std::size_t& out_n,
                                           double& out_sum) noexcept {
                out_n = 0u;
                out_sum = 0.0;
                if (!ok || beg >= end) return;
                constexpr std::size_t kMaxLexStack = 256u;
                for (std::uint32_t idx = beg; idx < end && out_n < kMaxLexStack; ++idx) {
                    const std::size_t cid = tbl.compact_u16_vocab
                                                ? static_cast<std::size_t>(tbl.ids_u16[idx])
                                                : static_cast<std::size_t>(tbl.ids_u32[idx]);
                    if (cid >= v || ws.seen_gen[cid] == cur_seen) continue;
                    const float c = csr_val(tbl, idx);
                    if (!std::isfinite(c) || c <= 0.0F) continue;
                    out_ids[out_n] = cid;
                    out_vals[out_n] = c;
                    out_sum += static_cast<double>(c);
                    ++out_n;
                }
            };

            auto commit_lex_mix = [&](std::span<const float> gate_feats,
                                      double count_tot_d,
                                      float lex_max_prob) noexcept {
                if (!std::isfinite(count_tot_d) || count_tot_d <= 0.0 ||
                    !has_outside || !std::isfinite(lu)) {
                    return;
                }
                float log_keep = 0.0F;
                float log_mem_w = 0.0F;
                float cand_alpha = 0.0F;
                if (w_.contextual_richgate_6f.enabled || w_.contextual_richgate_10f_noc3.enabled ||
                    w_.contextual_richgate_12f_decl.enabled) {
                    // Exact causal Shannon entropy (nats) of base distribution renormalized on the unseen partition.
                    double novel_sum_d_exp = 0.0;
                    double novel_sum_exp = 0.0;
                    const double um = static_cast<double>(stats.unseen_max);
                    if (std::isfinite(um)) {
                        for (std::size_t uid = 0u; uid < v; ++uid) {
                            if (ws.seen_gen[uid] == cur_seen) continue;
                            const double dx = static_cast<double>(eff_logits[uid]) - um;
                            if (!std::isfinite(dx)) continue;
                            const double ex = std::exp(dx);
                            if (ex > 0.0 && std::isfinite(ex)) {
                                novel_sum_exp += ex;
                                novel_sum_d_exp += dx * ex;
                            }
                        }
                    }
                    const float base_novel_entropy =
                        (novel_sum_exp > 1.0e-30 && std::isfinite(novel_sum_exp) && std::isfinite(novel_sum_d_exp))
                            ? static_cast<float>(std::max(0.0, std::log(novel_sum_exp) - (novel_sum_d_exp / novel_sum_exp)))
                            : 0.0F;
                    const float pointer_seen_mass = std::clamp(1.0F - u_prob, 0.0F, 1.0F);
                    float raw_alpha = 0.0F;
                    if (w_.contextual_richgate_10f_noc3.enabled || w_.contextual_richgate_12f_decl.enabled) {
                        const double b_mass = std::max(0.0, static_cast<double>(bi_unseen_sum));
                        const double s_mass = std::max(0.0, static_cast<double>(sk_unseen_sum)) * 0.5;
                        double agree = 0.0;
                        if (b_mass > 0.0 && s_mass > 0.0 && bi_ok && sk_ok) {
                            double dot = 0.0;
                            for (std::uint32_t i_b = bi_beg; i_b < bi_end; ++i_b) {
                                const std::size_t id_b = w_.lex_bi_csr.compact_u16_vocab
                                                             ? static_cast<std::size_t>(w_.lex_bi_csr.ids_u16[i_b])
                                                             : static_cast<std::size_t>(w_.lex_bi_csr.ids_u32[i_b]);
                                if (id_b >= v || ws.seen_gen[id_b] == cur_seen) continue;
                                const double mb = static_cast<double>(csr_val(w_.lex_bi_csr, i_b));
                                if (!std::isfinite(mb) || mb <= 0.0) continue;
                                for (std::uint32_t i_s = sk_beg; i_s < sk_end; ++i_s) {
                                    const std::size_t id_s =
                                        w_.lex_skip_csr.compact_u16_vocab
                                            ? static_cast<std::size_t>(w_.lex_skip_csr.ids_u16[i_s])
                                            : static_cast<std::size_t>(w_.lex_skip_csr.ids_u32[i_s]);
                                    if (id_s == id_b) {
                                        const double ms = static_cast<double>(csr_val(w_.lex_skip_csr, i_s)) * 0.5;
                                        if (std::isfinite(ms) && ms > 0.0) dot += mb * ms;
                                    }
                                }
                            }
                            agree = dot / (b_mass * s_mass);
                        }
                        const float base_top1_prob =
                            (stats.top1_idx >= 0 && static_cast<std::size_t>(stats.top1_idx) < v && std::isfinite(lse_base))
                                ? static_cast<float>(std::clamp(
                                      std::exp(static_cast<double>(eff_logits[static_cast<std::size_t>(stats.top1_idx)]) -
                                               static_cast<double>(lse_base)),
                                      0.0, 1.0))
                                : 0.0F;
                        if (w_.contextual_richgate_12f_decl.enabled) {
                            const DeclarationRingQuery dq =
                                (decl_ring != nullptr) ? decl_ring->Query(q_tok) : DeclarationRingQuery{};
                            const std::array<double, kCplmContextualRichgate12FWeights> f12{
                                1.0,
                                static_cast<double>(base_novel_entropy),
                                std::log1p(std::max(0.0, static_cast<double>(lex_max_prob))),
                                has_bigram_hit ? 1.0 : 0.0,
                                has_skip_hit ? 1.0 : 0.0,
                                static_cast<double>(pointer_seen_mass),
                                std::log1p(b_mass),
                                std::log1p(s_mass),
                                agree,
                                static_cast<double>(base_top1_prob),
                                dq.decl_cue_hit ? 1.0 : 0.0,
                                static_cast<double>(dq.decl_top_prob),
                            };
                            raw_alpha = (dq.decl_top_prob > 0.0F)
                                            ? EvaluateContextualRichgate12FDecl(w_.contextual_richgate_12f_decl, f12)
                                            : EvaluateContextualRichgate12FDeclBaseL6(w_.contextual_richgate_12f_decl, f12);
                        } else {
                            raw_alpha = EvaluateContextualRichgate10FNoc3(
                                w_.contextual_richgate_10f_noc3,
                                base_novel_entropy,
                                lex_max_prob,
                                has_bigram_hit,
                                has_skip_hit,
                                pointer_seen_mass,
                                static_cast<float>(std::log1p(b_mass)),
                                static_cast<float>(std::log1p(s_mass)),
                                static_cast<float>(agree),
                                base_top1_prob);
                        }
                    } else {
                        raw_alpha = EvaluateContextualRichgate6F(
                            w_.contextual_richgate_6f,
                            base_novel_entropy,
                            lex_max_prob,
                            has_bigram_hit,
                            has_skip_hit,
                            pointer_seen_mass);
                    }
                    cand_alpha = std::clamp(raw_alpha, 1.0e-7F, 1.0F - 1.0e-7F);
                    log_keep = std::log(1.0F - cand_alpha);
                    log_mem_w = lu + std::log(cand_alpha);
                    last_used_contextual_richgate = true;
                } else {
                    float lex_dot = w_.novel_lex_gate_b;
                    for (std::size_t i = 0u; i < gate_feats.size() && i < w_.novel_lex_gate_w.size(); ++i) {
                        lex_dot += w_.novel_lex_gate_w[i] * gate_feats[i];
                    }
                    const float raw_b = lex_dot + kCplmNovelLexPriorBias;
                    log_keep = LogSigmoid(-raw_b);
                    log_mem_w = lu + LogSigmoid(raw_b);
                    cand_alpha = Sigmoid(raw_b);
                    if (!std::isfinite(raw_b)) {
                        return;
                    }
                }
                if (std::isfinite(log_keep) && std::isfinite(log_mem_w) && std::isfinite(cand_alpha)) {
                    novel_lex_alpha = cand_alpha;
                    DispatchCplmAddToUnseen(out_log_probs, v, ws.seen_gen.data(), cur_seen, log_keep);
                    lex_touched = ws.touched_ids.size();
                    for (std::int32_t cid : ws.touched_ids) {
                        const std::size_t uid = static_cast<std::size_t>(cid);
                        const float r_prob = ws.accum_val[uid];
                        if (std::isfinite(r_prob) && r_prob > 0.0F) {
                            out_log_probs[uid] = LogAddExp(out_log_probs[uid], log_mem_w + std::log(r_prob));
                        }
                    }
                }
            };

            if (cfg_.use_dirichlet_backoff) {
                const float raw_tau = w_.raw_dirichlet_tau;
                const float softplus_tau = (raw_tau > 20.0F) ? raw_tau : std::log1p(std::exp(raw_tau));
                const float tau = std::max(softplus_tau, 0.25F);
                const float gamma = 0.5F + 0.5F * Sigmoid(w_.raw_count_gamma);

                auto gather_pow_norm = [&](const CplmCsrLexTable& tbl, bool ok, std::uint32_t beg, std::uint32_t end,
                                           std::size_t* out_ids, float* out_p, std::size_t& out_n, float& out_sum_c) noexcept {
                    double s_d = 0.0;
                    gather_raw_unmasked(tbl, ok, beg, end, out_ids, out_p, out_n, s_d);
                    out_sum_c = static_cast<float>(s_d);
                    float sum_p = 0.0F;
                    for (std::size_t i = 0u; i < out_n; ++i) {
                        const float pn = std::pow(out_p[i], gamma);
                        out_p[i] = pn;
                        sum_p += pn;
                    }
                    const float denom = std::max(sum_p, cfg_.use_skip_bigram ? 1.0e-30F : 1.0e-12F);
                    for (std::size_t i = 0u; i < out_n; ++i) out_p[i] /= denom;
                };

                std::size_t bi_ids[256], uni_ids[256], sk_ids[256];
                float bi_p[256], uni_p[256], sk_p[256];
                std::size_t bi_n = 0u, uni_n = 0u, sk_n = 0u;
                float s_bi = 0.0F, s_uni = 0.0F, s_sk = 0.0F;
                gather_pow_norm(w_.lex_bi_csr, bi_ok, bi_beg, bi_end, bi_ids, bi_p, bi_n, s_bi);
                gather_pow_norm(w_.lex_uni_csr, uni_ok, uni_beg, uni_end, uni_ids, uni_p, uni_n, s_uni);
                if (cfg_.use_skip_bigram) {
                    gather_pow_norm(w_.lex_skip_csr, sk_ok, sk_beg, sk_end, sk_ids, sk_p, sk_n, s_sk);
                }

                const bool has_bi = (s_bi > 0.0F);
                const bool has_uni = (s_uni > 0.0F);
                const float lam_bi = (has_bi && has_uni)
                                         ? (s_bi / (s_bi + tau))
                                         : (has_bi ? 1.0F : 0.0F);
                dirichlet_lam_bi = lam_bi;

                const bool has_bu = (s_bi + s_uni) > 0.0F;
                const bool has_sk = (s_sk > 0.0F);
                float lam_sk = 0.0F;
                if (cfg_.use_skip_bigram) {
                    const float softplus_sk = (w_.raw_skip_tau > 20.0F)
                                                  ? w_.raw_skip_tau
                                                  : std::log1p(std::exp(w_.raw_skip_tau));
                    const float tau_sk = std::max(softplus_sk, 0.25F);
                    lam_sk = (has_bu && has_sk)
                                 ? (0.5F * s_sk / (s_sk + tau_sk))
                                 : (has_sk ? 1.0F : 0.0F);
                }

                const double count_tot = static_cast<double>(s_bi) + static_cast<double>(s_uni) +
                                         static_cast<double>(s_sk);
                if (std::isfinite(count_tot) && count_tot > 0.0 && has_outside && std::isfinite(lu)) {
                    const std::uint32_t lex_gen = ws.NextAccumGen();
                    auto scatter_w = [&](std::size_t uid, float w_sc) noexcept {
                        if (!std::isfinite(w_sc) || w_sc <= 0.0F) return;
                        if (ws.accum_gen[uid] != lex_gen) {
                            ws.accum_gen[uid] = lex_gen;
                            ws.accum_val[uid] = w_sc;
                            ws.touched_ids.push_back(static_cast<std::int32_t>(uid));
                        } else {
                            ws.accum_val[uid] += w_sc;
                        }
                    };
                    const float keep_bu = cfg_.use_skip_bigram ? (1.0F - lam_sk) : 1.0F;
                    for (std::size_t i = 0u; i < bi_n; ++i) scatter_w(bi_ids[i], keep_bu * lam_bi * bi_p[i]);
                    for (std::size_t j = 0u; j < uni_n; ++j) scatter_w(uni_ids[j], keep_bu * (1.0F - lam_bi) * uni_p[j]);
                    for (std::size_t k = 0u; k < sk_n; ++k) scatter_w(sk_ids[k], lam_sk * sk_p[k]);
                    double w_sum = 0.0;
                    for (std::int32_t cid : ws.touched_ids) w_sum += ws.accum_val[static_cast<std::size_t>(cid)];
                    const float inv_w = (w_sum > 1.0e-30) ? static_cast<float>(1.0 / w_sum) : 0.0F;
                    float max_w_norm = 0.0F;
                    for (std::int32_t cid : ws.touched_ids) {
                        float& wv = ws.accum_val[static_cast<std::size_t>(cid)];
                        if (cfg_.use_skip_bigram) wv *= inv_w;
                        if (wv > max_w_norm) max_w_norm = wv;
                    }
                    std::array<float, 24> feats_buf{};
                    std::size_t n_feats = 0u;
                    for (std::size_t i = 0u; i < kCplmNumGateFeatures; ++i) feats_buf[n_feats++] = phi[i];
                    feats_buf[n_feats++] = top1_seen;
                    feats_buf[n_feats++] = u_prob;
                    feats_buf[n_feats++] = std::log1p(s_bi) / 8.0F;
                    feats_buf[n_feats++] = std::log1p(s_uni) / 8.0F;
                    feats_buf[n_feats++] = lam_bi;
                    if (cfg_.use_skip_bigram) {
                        feats_buf[n_feats++] = std::log1p(s_sk) / 8.0F;
                        feats_buf[n_feats++] = lam_sk;
                    }
                    feats_buf[n_feats++] = max_w_norm;
                    if (cfg_.use_rich_lex_gate) {
                        feats_buf[n_feats++] = std::log1p(static_cast<float>(bi_n)) / 4.0F;
                        feats_buf[n_feats++] = std::log1p(static_cast<float>(uni_n)) / 4.0F;
                        if (cfg_.use_skip_bigram) {
                            feats_buf[n_feats++] = std::log1p(static_cast<float>(sk_n)) / 4.0F;
                        }
                    }
                    commit_lex_mix(std::span<const float>(feats_buf.data(), n_feats), count_tot, max_w_norm);
                }
            } else if (cfg_.use_mkn_backoff || cfg_.use_skip_bigram) {
                std::size_t bi_ids[256], uni_ids[256], sk_ids[256];
                float bi_c[256], uni_c[256], sk_c[256];
                std::size_t bi_n = 0u, uni_n = 0u, sk_n = 0u;
                double sb = 0.0, su = 0.0, ssk = 0.0;
                gather_raw_unmasked(w_.lex_bi_csr, bi_ok, bi_beg, bi_end, bi_ids, bi_c, bi_n, sb);
                gather_raw_unmasked(w_.lex_uni_csr, uni_ok, uni_beg, uni_end, uni_ids, uni_c, uni_n, su);
                double beta = 1.0;
                if (cfg_.use_skip_bigram) {
                    beta = std::clamp(static_cast<double>(Softplus(w_.raw_beta_skip)), 0.01, 10.0);
                    gather_raw_unmasked(w_.lex_skip_csr, sk_ok, sk_beg, sk_end, sk_ids, sk_c, sk_n, ssk);
                    for (std::size_t k = 0u; k < sk_n; ++k) sk_c[k] = static_cast<float>(beta * sk_c[k]);
                    ssk *= beta;
                }
                const double count_tot = sb + su + ssk;
                if (std::isfinite(count_tot) && count_tot > 0.0 && has_outside && std::isfinite(lu)) {
                    const double inv_tot = 1.0 / std::max(count_tot, 1.0e-30);
                    const std::uint32_t lex_gen = ws.NextAccumGen();
                    float max_w_norm = 0.0F;
                    auto scatter_norm = [&](std::size_t uid, float vraw) noexcept {
                        const float wn = static_cast<float>(static_cast<double>(vraw) * inv_tot);
                        if (!std::isfinite(wn) || wn <= 0.0F) return;
                        if (ws.accum_gen[uid] != lex_gen) {
                            ws.accum_gen[uid] = lex_gen;
                            ws.accum_val[uid] = wn;
                            ws.touched_ids.push_back(static_cast<std::int32_t>(uid));
                        } else {
                            ws.accum_val[uid] += wn;
                        }
                        if (ws.accum_val[uid] > max_w_norm) max_w_norm = ws.accum_val[uid];
                    };
                    for (std::size_t i = 0u; i < bi_n; ++i) scatter_norm(bi_ids[i], bi_c[i]);
                    for (std::size_t j = 0u; j < uni_n; ++j) scatter_norm(uni_ids[j], uni_c[j]);
                    for (std::size_t k = 0u; k < sk_n; ++k) scatter_norm(sk_ids[k], sk_c[k]);

                    const double tot_w = std::max(count_tot, 1.0e-30);
                    std::array<float, 24> feats_buf{};
                    std::size_t n_feats = 0u;
                    for (std::size_t i = 0u; i < kCplmNumGateFeatures; ++i) feats_buf[n_feats++] = phi[i];
                    feats_buf[n_feats++] = top1_seen;
                    feats_buf[n_feats++] = u_prob;
                    if (cfg_.use_rich_lex_gate) {
                        feats_buf[n_feats++] = static_cast<float>(std::log1p(sb) / 4.0);
                        feats_buf[n_feats++] = static_cast<float>(su);
                        if (cfg_.use_skip_bigram) {
                            feats_buf[n_feats++] = static_cast<float>(std::log1p(ssk) / 4.0);
                        }
                        feats_buf[n_feats++] = static_cast<float>(sb / tot_w);
                        if (cfg_.use_skip_bigram) {
                            feats_buf[n_feats++] = static_cast<float>(ssk / tot_w);
                        }
                        feats_buf[n_feats++] = max_w_norm;
                        feats_buf[n_feats++] = std::log1p(static_cast<float>(bi_n)) / 4.0F;
                        feats_buf[n_feats++] = std::log1p(static_cast<float>(uni_n)) / 4.0F;
                        if (cfg_.use_skip_bigram) {
                            feats_buf[n_feats++] = std::log1p(static_cast<float>(sk_n)) / 4.0F;
                        }
                    } else if (cfg_.use_mkn_backoff) {
                        feats_buf[n_feats++] = std::log1p(static_cast<float>(bi_n)) / 4.0F;
                        feats_buf[n_feats++] = std::log1p(static_cast<float>(uni_n)) / 4.0F;
                        if (cfg_.use_skip_bigram) {
                            feats_buf[n_feats++] = std::log1p(static_cast<float>(sk_n)) / 4.0F;
                        }
                    } else {
                        feats_buf[n_feats++] = static_cast<float>(std::log1p(count_tot) / 8.0);
                        feats_buf[n_feats++] = static_cast<float>(std::log1p(ssk) / 8.0);
                        feats_buf[n_feats++] = max_w_norm;
                    }
                    commit_lex_mix(std::span<const float>(feats_buf.data(), n_feats), count_tot, max_w_norm);
                }
            } else {
                const bool use2 = bi_ok && (bi_unseen_sum > 0.0F);
                const CplmCsrLexTable& sel_tbl = use2 ? w_.lex_bi_csr : w_.lex_uni_csr;
                const bool sel_ok = use2 ? bi_ok : uni_ok;
                const std::uint32_t sel_beg = use2 ? bi_beg : uni_beg;
                const std::uint32_t sel_end = use2 ? bi_end : uni_end;
                const float count_tot = use2 ? bi_unseen_sum : uni_unseen_sum;
                const bool has_cand = sel_ok && (sel_beg < sel_end) && std::isfinite(count_tot) &&
                                      (count_tot > 0.0F) && has_outside && std::isfinite(lu);

                if (has_cand) {
                    const float inv_tot = 1.0F / std::max(count_tot, 1.0F);
                    const std::uint32_t lex_gen = ws.NextAccumGen();
                    float max_w_norm = 0.0F;
                    std::size_t bi_card = 0u, uni_card = 0u;
                    if (cfg_.use_rich_lex_gate) {
                        std::size_t tmp_ids[256];
                        float tmp_c[256];
                        double tmp_s = 0.0;
                        gather_raw_unmasked(w_.lex_bi_csr, bi_ok, bi_beg, bi_end, tmp_ids, tmp_c, bi_card, tmp_s);
                        gather_raw_unmasked(w_.lex_uni_csr, uni_ok, uni_beg, uni_end, tmp_ids, tmp_c, uni_card, tmp_s);
                    }
                    for (std::uint32_t idx = sel_beg; idx < sel_end; ++idx) {
                        const std::size_t uid = sel_tbl.compact_u16_vocab
                                                    ? static_cast<std::size_t>(sel_tbl.ids_u16[idx])
                                                    : static_cast<std::size_t>(sel_tbl.ids_u32[idx]);
                        if (uid < v && ws.seen_gen[uid] != cur_seen) {
                            const float wn = csr_val(sel_tbl, idx) * inv_tot;
                            if (std::isfinite(wn) && wn > 0.0F) {
                                if (wn > max_w_norm) max_w_norm = wn;
                                if (ws.accum_gen[uid] != lex_gen) {
                                    ws.accum_gen[uid] = lex_gen;
                                    ws.accum_val[uid] = wn;
                                    ws.touched_ids.push_back(static_cast<std::int32_t>(uid));
                                } else {
                                    ws.accum_val[uid] += wn;
                                }
                            }
                        }
                    }
                    std::array<float, 24> feats_buf{};
                    std::size_t n_feats = 0u;
                    for (std::size_t i = 0u; i < kCplmNumGateFeatures; ++i) feats_buf[n_feats++] = phi[i];
                    feats_buf[n_feats++] = top1_seen;
                    feats_buf[n_feats++] = u_prob;
                    if (cfg_.use_rich_lex_gate) {
                        const double sb_d = static_cast<double>(bi_unseen_sum);
                        const double su_d = static_cast<double>(uni_unseen_sum);
                        const double tot_w = std::max(sb_d + su_d, 1.0e-30);
                        feats_buf[n_feats++] = static_cast<float>(std::log1p(sb_d) / 4.0);
                        feats_buf[n_feats++] = static_cast<float>(su_d);
                        feats_buf[n_feats++] = static_cast<float>(sb_d / tot_w);
                        feats_buf[n_feats++] = max_w_norm;
                        feats_buf[n_feats++] = std::log1p(static_cast<float>(bi_card)) / 4.0F;
                        feats_buf[n_feats++] = std::log1p(static_cast<float>(uni_card)) / 4.0F;
                    } else {
                        feats_buf[n_feats++] = std::log1p(count_tot) / 8.0F;
                        feats_buf[n_feats++] = max_w_norm;
                    }
                    commit_lex_mix(std::span<const float>(feats_buf.data(), n_feats), static_cast<double>(count_tot), max_w_norm);
                }
            }
        }

        if (cfg_.use_subword_morphology && w_.morph_indptr.size() > 1u && has_outside && std::isfinite(lu)) {
            // Causal `<|file_sep|>`-isolated subword morphology stem transfer (FP64 conservation,
            // matching `modeling_orrery.py:_compute_subword_morphology_route` and lines 7776-7796).
            // Uses pre-allocated generation-stamped flat arrays in `ws` (0 heap allocs per steady-state token).
            const std::size_t num_stems = w_.morph_indptr.size() - 1u;
            ws.EnsureMorph(num_stems);
            const std::uint32_t m_gen = ws.NextMorphGen();
            const std::int32_t q_tok_m = tok_ptr[doc_start + doc_len - 1u];
            const std::int32_t g_q = (q_tok_m >= 0 && static_cast<std::size_t>(q_tok_m) < v)
                                         ? static_cast<std::int32_t>(w_.morph_stem_of_tok[static_cast<std::size_t>(q_tok_m)])
                                         : -1;
            std::size_t live_count = 0u;
            bool any_ind_live = false;
            double z_votes = 0.0;

            auto touch_stem = [&](std::size_t s_idx) -> double {
                if (ws.morph_stem_stamp[s_idx] == m_gen) {
                    return ws.morph_wleft[s_idx];
                }
                ws.morph_stem_stamp[s_idx] = m_gen;
                ws.morph_occ[s_idx] = 0u;
                ws.morph_votes[s_idx] = 0.0;
                ws.morph_active_stems.push_back(static_cast<std::int32_t>(s_idx));
                const std::size_t beg = w_.morph_indptr[s_idx];
                const std::size_t end = w_.morph_indptr[s_idx + 1u];
                double max_hlp = -std::numeric_limits<double>::infinity();
                if (cfg_.use_pmi_prior) {
                    for (std::size_t idx = beg; idx < end; ++idx) {
                        const std::size_t mt = w_.morph_members[idx];
                        const double hlp = 0.5 * static_cast<double>(w_.unigram_log_prior[mt]);
                        if (hlp > max_hlp) max_hlp = hlp;
                    }
                } else {
                    max_hlp = 0.0;
                }
                double wleft = 0.0;
                for (std::size_t idx = beg; idx < end; ++idx) {
                    const std::size_t mt = w_.morph_members[idx];
                    if (ws.seen_gen[mt] == cur_seen) continue;
                    const double pw = cfg_.use_pmi_prior
                                          ? std::exp(std::min(0.0, 0.5 * static_cast<double>(w_.unigram_log_prior[mt]) - max_hlp))
                                          : 1.0;
                    wleft += pw;
                }
                ws.morph_wleft[s_idx] = wleft;
                ws.morph_shift[s_idx] = max_hlp;
                return wleft;
            };

            std::int32_t prev_g = -1;
            const std::size_t q_pos = doc_len - 1u;
            for (std::size_t j = 0u; j < doc_len; ++j) {
                const std::int32_t tj = tok_ptr[doc_start + j];
                const std::int32_t gj = (tj >= 0 && static_cast<std::size_t>(tj) < v)
                                            ? static_cast<std::int32_t>(w_.morph_stem_of_tok[static_cast<std::size_t>(tj)])
                                            : -1;
                if (gj >= 0 && static_cast<std::size_t>(gj) < num_stems) {
                    const std::size_t s_idx = static_cast<std::size_t>(gj);
                    const double wleft = touch_stem(s_idx);
                    const std::size_t occ = ++ws.morph_occ[s_idx];
                    if (wleft > 0.0) {
                        const bool ind_hit = (g_q >= 0 && g_q == prev_g);
                        const double lag = static_cast<double>(q_pos - j);
                        const double vote = ((1.0 / std::sqrt(1.0 + lag)) + (ind_hit ? 8.0 : 0.0)) /
                                            std::sqrt(static_cast<double>(occ));
                        ws.morph_votes[s_idx] += vote;
                        z_votes += vote;
                        ++live_count;
                        if (ind_hit) any_ind_live = true;
                    }
                }
                prev_g = gj;
            }

            if (z_votes > 0.0 && live_count > 0u) {
                float morph_dot = w_.morph_gate_b;
                for (std::size_t i = 0u; i < kCplmNumGateFeatures; ++i) {
                    morph_dot += w_.morph_gate_w[i] * phi[i];
                }
                morph_dot += w_.morph_gate_w[10] * top1_seen;
                morph_dot += w_.morph_gate_w[11] * u_prob;
                morph_dot += w_.morph_gate_w[12] * (std::log1p(static_cast<float>(live_count)) / 4.0F);
                morph_dot += w_.morph_gate_w[13] * (any_ind_live ? 1.0F : 0.0F);
                const float raw_m = morph_dot + kCplmMorphPriorShift;
                const float m_keep = LogSigmoid(-raw_m);
                const float m_mem_w = lu + LogSigmoid(raw_m);
                if (std::isfinite(raw_m) && std::isfinite(m_keep) && std::isfinite(m_mem_w)) {
                    DispatchCplmAddToUnseen(out_log_probs, v, ws.seen_gen.data(), cur_seen, m_keep);
                    for (std::int32_t stem_id : ws.morph_active_stems) {
                        const std::size_t s_idx = static_cast<std::size_t>(stem_id);
                        const double vsum = ws.morph_votes[s_idx];
                        const double wleft = ws.morph_wleft[s_idx];
                        if (vsum <= 0.0 || wleft <= 0.0) continue;
                        const double coef = (vsum / z_votes) / wleft;
                        const double max_hlp = ws.morph_shift[s_idx];
                        const std::size_t beg = w_.morph_indptr[s_idx];
                        const std::size_t end = w_.morph_indptr[s_idx + 1u];
                        for (std::size_t idx = beg; idx < end; ++idx) {
                            const std::size_t mt = w_.morph_members[idx];
                            if (ws.seen_gen[mt] == cur_seen) continue;
                            const double pw = cfg_.use_pmi_prior
                                                  ? std::exp(std::min(0.0, 0.5 * static_cast<double>(w_.unigram_log_prior[mt]) - max_hlp))
                                                  : 1.0;
                            const double r_prob = coef * pw;
                            if (std::isfinite(r_prob) && r_prob > 0.0) {
                                out_log_probs[mt] = LogAddExp(out_log_probs[mt],
                                                              m_mem_w + static_cast<float>(std::log(r_prob)));
                                ++lex_touched;
                            }
                        }
                    }
                }
            }
        }

        if (cfg_.use_support_tilt) {
            DispatchCplmApplySupportTilt(out_log_probs, v, ws.seen_gen.data(), cur_seen,
                                             support_tilt_delta, log_z);
        }
    }

    const float raw_gate = need_support
                               ? ((1.0F - std::exp(log_w_gen)) * std::exp(-log_z))
                               : (1.0F - std::exp(log_w_gen));
    out_result.copy_gate = std::clamp(raw_gate, 0.0F, 1.0F);
    out_result.log_w_lm0 = log_w_lm0;
    out_result.log_w_sym = log_w_sym;
    out_result.log_w_ind = log_w_ind;
    out_result.lse_ind_all = lse_ind_all;
    out_result.lse_sym_all = lse_sym_all;
    out_result.log_w_gen = log_w_gen;
    out_result.log_z = log_z;
    out_result.support_tilt_delta = support_tilt_delta;
    out_result.novel_lex_alpha = novel_lex_alpha;
    out_result.dirichlet_lam_bi = dirichlet_lam_bi;
    out_result.last_has_bigram_hit = last_has_bigram_hit;
    out_result.last_has_skip_hit = last_has_skip_hit;
    out_result.last_used_contextual_richgate = last_used_contextual_richgate;
    out_result.touched_vocab = sym_ind_touched + lex_touched;
    return true;
}

CplmStatsWorker::CplmStatsWorker()
    : thread_([this] {
          constexpr int kSpinLimit = 128;
          int spins = 0;
          for (;;) {
              const int st = state_.load(std::memory_order_acquire);
              if (st == 2) return;
              if (st == 1) {
                  spins = 0;
                  result_ = ComputeCplmVocabStatsWithMode(logits_, vocab_size_, seen_gen_, cur_gen_, use_avx2_);
                  {
                      std::lock_guard<std::mutex> lock(mu_);
                      state_.store(0, std::memory_order_release);
                  }
                  cv_.notify_one();
                  continue;
              }
              if (spins < kSpinLimit) {
                  ++spins;
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
                  _mm_pause();
#else
                  std::this_thread::yield();
#endif
                  continue;
              }
              std::unique_lock<std::mutex> lock(mu_);
              cv_.wait(lock, [this] { return state_.load(std::memory_order_acquire) != 0; });
              spins = 0;
          }
      }) {}

CplmStatsWorker::~CplmStatsWorker() {
    (void)Finish();
    {
        std::lock_guard<std::mutex> lock(mu_);
        state_.store(2, std::memory_order_release);
    }
    cv_.notify_one();
    if (thread_.joinable()) {
        thread_.join();
    }
}

void CplmStatsWorker::Begin(const float* logits, std::size_t vocab_size,
                            const std::uint32_t* seen_gen, std::uint32_t cur_gen,
                            bool use_avx2) noexcept {
    constexpr int kSpinLimit = 128;
    int spins = 0;
    while (state_.load(std::memory_order_acquire) != 0) {
        if (spins < kSpinLimit) {
            ++spins;
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
            _mm_pause();
#else
            std::this_thread::yield();
#endif
        } else {
            std::unique_lock<std::mutex> lock(mu_);
            cv_.wait(lock, [this] { return state_.load(std::memory_order_acquire) == 0; });
        }
    }
    logits_ = logits;
    vocab_size_ = vocab_size;
    seen_gen_ = seen_gen;
    cur_gen_ = cur_gen;
    use_avx2_ = use_avx2;
    {
        std::lock_guard<std::mutex> lock(mu_);
        state_.store(1, std::memory_order_release);
    }
    cv_.notify_one();
}

detail::CplmVocabStatsRaw CplmStatsWorker::Finish() noexcept {
    constexpr int kSpinLimit = 128;
    int spins = 0;
    while (state_.load(std::memory_order_acquire) != 0) {
        if (spins < kSpinLimit) {
            ++spins;
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
            _mm_pause();
#else
            std::this_thread::yield();
#endif
        } else {
            std::unique_lock<std::mutex> lock(mu_);
            cv_.wait(lock, [this] { return state_.load(std::memory_order_acquire) == 0; });
        }
    }
    return result_;
}

bool HasCplmPointerAvx2Support() noexcept {
    return UseCplmAvx2();
}

ScopedForceCplmScalarForTest::ScopedForceCplmScalarForTest(bool force) noexcept
    : prev_(g_force_cplm_scalar_for_test) {
    g_force_cplm_scalar_for_test = force;
}

ScopedForceCplmScalarForTest::~ScopedForceCplmScalarForTest() noexcept {
    g_force_cplm_scalar_for_test = prev_;
}

void QuantizeCplmKeyFp32ToQ8_0(const float* src, std::size_t num_blocks32,
                               CplmPointerBlockQ8_0* dst, bool allow_avx2) noexcept {
    if (src == nullptr || dst == nullptr || num_blocks32 == 0u) {
        return;
    }
    if (allow_avx2 && UseCplmAvx2()) {
        detail::Avx2CplmPackQ8_0(src, num_blocks32, dst);
        return;
    }
    ScalarPackCplmQ8_0(src, num_blocks32, dst);
}

float DotCplmKeyQ8_0(const CplmPointerBlockQ8_0* a, const CplmPointerBlockQ8_0* b,
                     std::size_t num_blocks32, bool allow_avx2) noexcept {
    if (a == nullptr || b == nullptr || num_blocks32 == 0u) {
        return 0.0F;
    }
    if (allow_avx2 && UseCplmAvx2()) {
        return detail::Avx2CplmDotQ8_0(a, b, num_blocks32);
    }
    return ScalarDotCplmQ8_0(a, b, num_blocks32);
}

void PointerDotsCplmQ8_0(const float* q_fp32, const CplmPointerBlockQ8_0* keys, std::size_t n_keys,
                         std::size_t num_blocks32, float scale, float* out_scores,
                         bool allow_avx2) {
    if (q_fp32 == nullptr || keys == nullptr || out_scores == nullptr || n_keys == 0u || num_blocks32 == 0u) {
        return;
    }
    alignas(32) CplmPointerBlockQ8_0 q_stack[4];
    std::vector<CplmPointerBlockQ8_0> q_heap;
    CplmPointerBlockQ8_0* q_blocks = q_stack;
    if (num_blocks32 > 4u) {
        q_heap.resize(num_blocks32);
        q_blocks = q_heap.data();
    }
    const bool use_avx2 = allow_avx2 && UseCplmAvx2();
    if (use_avx2) {
        detail::Avx2CplmPackQ8_0(q_fp32, num_blocks32, q_blocks);
        detail::Avx2CplmPointerDotsQ8_0(q_blocks, keys, n_keys, num_blocks32, scale, out_scores);
    } else {
        ScalarPackCplmQ8_0(q_fp32, num_blocks32, q_blocks);
        ScalarPointerDotsCplmQ8_0(q_blocks, keys, n_keys, num_blocks32, scale, out_scores);
    }
}

namespace {

struct ReceiptJsonValue {
    enum class Kind { Null, Bool, Number, String, Array, Object };
    Kind kind = Kind::Null;
    bool bool_val = false;
    bool is_int_token = false;
    double num_val = 0.0;
    std::string raw_num;
    std::string str_val;
    std::vector<ReceiptJsonValue> arr_val;
    std::map<std::string, ReceiptJsonValue> obj_val;
};

class StrictReceiptJsonParser {
public:
    StrictReceiptJsonParser(const char* data, std::size_t size) : data_(data), size_(size) {}

    bool Parse(ReceiptJsonValue& out, std::string& err) {
        SkipWs();
        if (!ParseValue(out, 0, err)) return false;
        SkipWs();
        if (pos_ != size_) {
            err = "trailing bytes after receipt JSON";
            return false;
        }
        return true;
    }

private:
    static constexpr int kMaxDepth = 16;

    void SkipWs() noexcept {
        while (pos_ < size_) {
            const char c = data_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    static bool ParseHex4(const char* p, std::uint32_t& out) noexcept {
        std::uint32_t v = 0u;
        for (int i = 0; i < 4; ++i) {
            const char c = p[i];
            std::uint32_t d = 0u;
            if (c >= '0' && c <= '9') d = static_cast<std::uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') d = static_cast<std::uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') d = static_cast<std::uint32_t>(c - 'A' + 10);
            else return false;
            v = (v << 4u) | d;
        }
        out = v;
        return true;
    }

    static void AppendUtf8(std::string& s, std::uint32_t cp) {
        if (cp <= 0x7Fu) {
            s.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            s.push_back(static_cast<char>(0xC0u | (cp >> 6u)));
            s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            s.push_back(static_cast<char>(0xE0u | (cp >> 12u)));
            s.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
            s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            s.push_back(static_cast<char>(0xF0u | (cp >> 18u)));
            s.push_back(static_cast<char>(0x80u | ((cp >> 12u) & 0x3Fu)));
            s.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
            s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    bool ParseString(std::string& out, std::string& err) {
        if (pos_ >= size_ || data_[pos_] != '"') {
            err = "expected JSON string";
            return false;
        }
        ++pos_;
        out.clear();
        while (pos_ < size_) {
            const unsigned char uc = static_cast<unsigned char>(data_[pos_++]);
            if (uc == '"') return true;
            if (uc < 0x20u) {
                err = "unescaped control character in receipt JSON string";
                return false;
            }
            if (uc == '\\') {
                if (pos_ >= size_) {
                    err = "truncated escape in receipt JSON";
                    return false;
                }
                const char esc = data_[pos_++];
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (size_ - pos_ < 4u) {
                            err = "truncated \\u escape in receipt JSON";
                            return false;
                        }
                        std::uint32_t cp = 0u;
                        if (!ParseHex4(data_ + pos_, cp)) {
                            err = "invalid \\u escape in receipt JSON";
                            return false;
                        }
                        pos_ += 4u;
                        if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                            err = "unexpected low surrogate in receipt JSON";
                            return false;
                        }
                        if (cp >= 0xD800u && cp <= 0xDBFFu) {
                            if (size_ - pos_ < 6u || data_[pos_] != '\\' || data_[pos_ + 1u] != 'u') {
                                err = "lone high surrogate in receipt JSON";
                                return false;
                            }
                            std::uint32_t low = 0u;
                            if (!ParseHex4(data_ + pos_ + 2u, low) || low < 0xDC00u || low > 0xDFFFu) {
                                err = "invalid low surrogate in receipt JSON";
                                return false;
                            }
                            pos_ += 6u;
                            cp = 0x10000u + (((cp - 0xD800u) << 10u) | (low - 0xDC00u));
                        }
                        AppendUtf8(out, cp);
                        break;
                    }
                    default:
                        err = "invalid escape in receipt JSON";
                        return false;
                }
            } else if (!ConsumeValidUtf8Byte(uc, data_, size_, pos_, out, err)) {
                return false;
            }
        }
        err = "unterminated string in receipt JSON";
        return false;
    }

    bool ParseNumber(double& out, bool& out_is_int_token, std::string& out_raw, std::string& err) {
        out_raw.clear();
        const std::size_t start = pos_;
        bool has_frac_or_exp = false;
        bool exp_is_negative = false;
        if (pos_ < size_ && data_[pos_] == '-') ++pos_;
        if (pos_ >= size_) {
            err = "invalid number in receipt JSON";
            return false;
        }
        if (data_[pos_] == '0') {
            ++pos_;
        } else if (data_[pos_] >= '1' && data_[pos_] <= '9') {
            while (pos_ < size_ && data_[pos_] >= '0' && data_[pos_] <= '9') ++pos_;
        } else {
            err = "invalid number in receipt JSON";
            return false;
        }
        if (pos_ < size_ && data_[pos_] == '.') {
            has_frac_or_exp = true;
            ++pos_;
            if (pos_ >= size_ || data_[pos_] < '0' || data_[pos_] > '9') {
                err = "invalid fractional number in receipt JSON";
                return false;
            }
            while (pos_ < size_ && data_[pos_] >= '0' && data_[pos_] <= '9') ++pos_;
        }
        if (pos_ < size_ && (data_[pos_] == 'e' || data_[pos_] == 'E')) {
            has_frac_or_exp = true;
            ++pos_;
            if (pos_ < size_ && (data_[pos_] == '+' || data_[pos_] == '-')) {
                exp_is_negative = (data_[pos_] == '-');
                ++pos_;
            }
            if (pos_ >= size_ || data_[pos_] < '0' || data_[pos_] > '9') {
                err = "invalid exponent in receipt JSON";
                return false;
            }
            while (pos_ < size_ && data_[pos_] >= '0' && data_[pos_] <= '9') ++pos_;
        }
        double val = 0.0;
        const char* const beg = data_ + start;
        const char* const end = data_ + pos_;
        const std::size_t tok_len = static_cast<std::size_t>(end - beg);
        const bool is_neg = (tok_len > 0u && beg[0] == '-');
        const auto res = std::from_chars(beg, end, val);
        if (res.ptr != end) {
            err = "invalid number in receipt JSON";
            return false;
        }
        if (res.ec == std::errc::result_out_of_range) {
            // Use C locale strtod to preserve exact IEEE-754 subnormals (e.g. 1e-320)
            // and sign bit (-0.0) on true negative underflow while still rejecting overflow.
            char stack_buf[128];
            std::string heap_buf;
            const char* cstr = nullptr;
            if (tok_len < sizeof(stack_buf)) {
                std::memcpy(stack_buf, beg, tok_len);
                stack_buf[tok_len] = '\0';
                cstr = stack_buf;
            } else {
                heap_buf.assign(beg, tok_len);
                cstr = heap_buf.c_str();
            }
            double sval = 0.0;
#if defined(_WIN32)
            static const _locale_t kCLocale = _create_locale(LC_NUMERIC, "C");
            void* loc_ptr = static_cast<void*>(kCLocale);
#else
            static const locale_t kCLocale = newlocale(LC_NUMERIC_MASK, "C", static_cast<locale_t>(0));
            void* loc_ptr = static_cast<void*>(kCLocale);
#endif
            if (!detail::ParseScientificDoubleWithLocale(
                    cstr, tok_len, is_neg, exp_is_negative, loc_ptr, sval, err)) {
                return false;
            }
            out = sval;
            out_is_int_token = false;
            out_raw = (out == 0.0 && is_neg) ? "-0.0" : std::string(beg, tok_len);
            return true;
        }
        if (res.ec != std::errc{} || !std::isfinite(val)) {
            err = "non-finite or out-of-range number in receipt JSON";
            return false;
        }
        out = val;
        out_is_int_token = !has_frac_or_exp;
        out_raw.assign(beg, tok_len);
        return true;
    }

    bool ParseValue(ReceiptJsonValue& out, int depth, std::string& err) {
        if (depth > kMaxDepth) {
            err = "receipt JSON nesting depth exceeded";
            return false;
        }
        if (pos_ >= size_) {
            err = "unexpected end of receipt JSON";
            return false;
        }
        const char c = data_[pos_];
        if (c == '{') {
            ++pos_;
            out.kind = ReceiptJsonValue::Kind::Object;
            SkipWs();
            if (pos_ < size_ && data_[pos_] == '}') {
                ++pos_;
                return true;
            }
            while (true) {
                SkipWs();
                std::string key;
                if (!ParseString(key, err)) return false;
                SkipWs();
                if (pos_ >= size_ || data_[pos_] != ':') {
                    err = "expected ':' in receipt JSON object";
                    return false;
                }
                ++pos_;
                SkipWs();
                ReceiptJsonValue child;
                if (!ParseValue(child, depth + 1, err)) return false;
                if (!out.obj_val.emplace(std::move(key), std::move(child)).second) {
                    err = "duplicate key in receipt JSON object";
                    return false;
                }
                SkipWs();
                if (pos_ >= size_) {
                    err = "unterminated object in receipt JSON";
                    return false;
                }
                if (data_[pos_] == '}') {
                    ++pos_;
                    return true;
                }
                if (data_[pos_] != ',') {
                    err = "expected ',' or '}' in receipt JSON object";
                    return false;
                }
                ++pos_;
            }
        }
        if (c == '[') {
            ++pos_;
            out.kind = ReceiptJsonValue::Kind::Array;
            SkipWs();
            if (pos_ < size_ && data_[pos_] == ']') {
                ++pos_;
                return true;
            }
            while (true) {
                SkipWs();
                ReceiptJsonValue child;
                if (!ParseValue(child, depth + 1, err)) return false;
                out.arr_val.push_back(std::move(child));
                SkipWs();
                if (pos_ >= size_) {
                    err = "unterminated array in receipt JSON";
                    return false;
                }
                if (data_[pos_] == ']') {
                    ++pos_;
                    return true;
                }
                if (data_[pos_] != ',') {
                    err = "expected ',' or ']' in receipt JSON array";
                    return false;
                }
                ++pos_;
            }
        }
        if (c == '"') {
            out.kind = ReceiptJsonValue::Kind::String;
            return ParseString(out.str_val, err);
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            out.kind = ReceiptJsonValue::Kind::Number;
            return ParseNumber(out.num_val, out.is_int_token, out.raw_num, err);
        }
        if (size_ - pos_ >= 4u && std::memcmp(data_ + pos_, "true", 4u) == 0) {
            pos_ += 4u;
            out.kind = ReceiptJsonValue::Kind::Bool;
            out.bool_val = true;
            return true;
        }
        if (size_ - pos_ >= 5u && std::memcmp(data_ + pos_, "false", 5u) == 0) {
            pos_ += 5u;
            out.kind = ReceiptJsonValue::Kind::Bool;
            out.bool_val = false;
            return true;
        }
        if (size_ - pos_ >= 4u && std::memcmp(data_ + pos_, "null", 4u) == 0) {
            pos_ += 4u;
            out.kind = ReceiptJsonValue::Kind::Null;
            return true;
        }
        err = "unexpected token in receipt JSON";
        return false;
    }

    const char* data_ = nullptr;
    std::size_t size_ = 0u;
    std::size_t pos_ = 0u;
};

// Canonical JSON serializer matching Python `json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)`.
// Uses `std::map` key order (UTF-8 byte order == Unicode code point order) and default `ensure_ascii=True`.
void AppendCanonicalJsonString(std::string_view s, std::string& out) {
    static constexpr char kHex[] = "0123456789abcdef";
    out.push_back('"');
    for (std::size_t i = 0; i < s.size();) {
        const unsigned char b = static_cast<unsigned char>(s[i]);
        if (b == '"') { out += "\\\""; ++i; }
        else if (b == '\\') { out += "\\\\"; ++i; }
        else if (b == '\b') { out += "\\b"; ++i; }
        else if (b == '\f') { out += "\\f"; ++i; }
        else if (b == '\n') { out += "\\n"; ++i; }
        else if (b == '\r') { out += "\\r"; ++i; }
        else if (b == '\t') { out += "\\t"; ++i; }
        else if (b < 0x20u) {
            out += "\\u00";
            out.push_back(kHex[(b >> 4u) & 0xFu]);
            out.push_back(kHex[b & 0xFu]);
            ++i;
        } else if (b < 0x80u) {
            out.push_back(static_cast<char>(b));
            ++i;
        } else {
            // Valid RFC 3629 UTF-8 already enforced by StrictReceiptJsonParser.
            std::uint32_t cp = 0;
            std::size_t len = 1;
            if ((b & 0xE0u) == 0xC0u && i + 1 < s.size()) {
                cp = ((b & 0x1Fu) << 6u) | (static_cast<unsigned char>(s[i + 1]) & 0x3Fu);
                len = 2;
            } else if ((b & 0xF0u) == 0xE0u && i + 2 < s.size()) {
                cp = ((b & 0x0Fu) << 12u) |
                     ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 6u) |
                     (static_cast<unsigned char>(s[i + 2]) & 0x3Fu);
                len = 3;
            } else if ((b & 0xF8u) == 0xF0u && i + 3 < s.size()) {
                cp = ((b & 0x07u) << 18u) |
                     ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 12u) |
                     ((static_cast<unsigned char>(s[i + 2]) & 0x3Fu) << 6u) |
                     (static_cast<unsigned char>(s[i + 3]) & 0x3Fu);
                len = 4;
            }
            auto emit_u16 = [&](std::uint16_t u) {
                out += "\\u";
                out.push_back(kHex[(u >> 12u) & 0xFu]);
                out.push_back(kHex[(u >> 8u) & 0xFu]);
                out.push_back(kHex[(u >> 4u) & 0xFu]);
                out.push_back(kHex[u & 0xFu]);
            };
            if (cp <= 0xFFFFu) {
                emit_u16(static_cast<std::uint16_t>(cp));
            } else {
                const std::uint32_t adj = cp - 0x10000u;
                emit_u16(static_cast<std::uint16_t>(0xD800u | (adj >> 10u)));
                emit_u16(static_cast<std::uint16_t>(0xDC00u | (adj & 0x3FFu)));
            }
            i += len;
        }
    }
    out.push_back('"');
}

void FormatCanonicalPythonFloat(double v, std::string& out) {
    if (v == 0.0) {
        out += std::signbit(v) ? "-0.0" : "0.0";
        return;
    }
    const double mag = std::fabs(v);
    if (std::signbit(v)) out.push_back('-');
    char buf[64]{};
    // Python json.dumps / repr(float) uses fixed form for 1e-4 <= |x| < 1e16 and
    // scientific form (lowercase 'e' with >= 2 exponent digits) otherwise.
    if (mag >= 1.0e-4 && mag < 1.0e16) {
        const auto r = std::to_chars(buf, buf + sizeof(buf), mag, std::chars_format::fixed);
        if (r.ec == std::errc{}) {
            std::string_view s(buf, static_cast<std::size_t>(r.ptr - buf));
            out.append(s);
            if (s.find('.') == std::string_view::npos) {
                out += ".0";
            }
            return;
        }
    } else {
        const auto r = std::to_chars(buf, buf + sizeof(buf), mag, std::chars_format::scientific);
        if (r.ec == std::errc{}) {
            std::string_view s(buf, static_cast<std::size_t>(r.ptr - buf));
            // Strip redundant trailing zeros in mantissa & normalize exponent to >=2 digits.
            const std::size_t epos = s.find('e');
            if (epos != std::string_view::npos) {
                std::string_view mant = s.substr(0u, epos);
                std::string_view exp = s.substr(epos + 1u);
                if (mant.find('.') != std::string_view::npos) {
                    while (mant.size() > 1u && mant.back() == '0') mant.remove_suffix(1u);
                    if (!mant.empty() && mant.back() == '.') mant.remove_suffix(1u);
                }
                out.append(mant);
                out.push_back('e');
                if (!exp.empty() && (exp[0] == '+' || exp[0] == '-')) {
                    out.push_back(exp[0]);
                    exp.remove_prefix(1u);
                }
                if (exp.size() == 1u) out.push_back('0');
                out.append(exp);
                return;
            }
            out.append(s);
            return;
        }
    }
    const auto r = std::to_chars(buf, buf + sizeof(buf), mag);
    if (r.ec == std::errc{}) out.append(buf, static_cast<std::size_t>(r.ptr - buf));
    else out += "0.0";
}

void SerializeCanonicalReceiptJson(const ReceiptJsonValue& v, std::string& out) {
    switch (v.kind) {
        case ReceiptJsonValue::Kind::Null:
            out += "null";
            return;
        case ReceiptJsonValue::Kind::Bool:
            out += (v.bool_val ? "true" : "false");
            return;
        case ReceiptJsonValue::Kind::Number:
            if (v.is_int_token && !v.raw_num.empty()) {
                out += v.raw_num;
            } else {
                FormatCanonicalPythonFloat(v.num_val, out);
            }
            return;
        case ReceiptJsonValue::Kind::String:
            AppendCanonicalJsonString(v.str_val, out);
            return;
        case ReceiptJsonValue::Kind::Array:
            out.push_back('[');
            for (std::size_t i = 0; i < v.arr_val.size(); ++i) {
                if (i) out.push_back(',');
                SerializeCanonicalReceiptJson(v.arr_val[i], out);
            }
            out.push_back(']');
            return;
        case ReceiptJsonValue::Kind::Object: {
            out.push_back('{');
            bool first = true;
            for (const auto& [k, child] : v.obj_val) {
                if (!first) out.push_back(',');
                first = false;
                AppendCanonicalJsonString(k, out);
                out.push_back(':');
                SerializeCanonicalReceiptJson(child, out);
            }
            out.push_back('}');
            return;
        }
    }
}

bool IsKnownTree2TargetSchema(std::string_view schema) noexcept {
    return schema == "contextual_richgate_6f_v1" ||
           schema == "contextual_richgate_10f_noc3_v1" ||
           schema == "contextual_richgate_12f_decl_v1" ||
           schema == "legacy_cplm_richgate_v1";
}

bool IsProducerActivationEnvelope(const std::map<std::string, ReceiptJsonValue>& root) noexcept {
    const auto it = root.find("schema_version");
    return it != root.end() && it->second.kind == ReceiptJsonValue::Kind::String &&
           it->second.str_val == "orrery_cplm_lex_activation_v1";
}

template <std::size_t N>
bool ExtractFiniteFloatArray(const std::map<std::string, ReceiptJsonValue>& obj,
                             const char* key,
                             bool require_positive,
                             std::array<float, N>& out,
                             std::string& err_out,
                             const char* schema_label = "contextual_richgate_6f") {
    const auto it = obj.find(key);
    if (it == obj.end() || it->second.kind != ReceiptJsonValue::Kind::Array) {
        err_out = std::string(schema_label) + " missing array '" + key + "'";
        return false;
    }
    if (it->second.arr_val.size() != N) {
        err_out = std::string(schema_label) + " '" + key + "' must have length " + std::to_string(N);
        return false;
    }
    for (std::size_t i = 0u; i < N; ++i) {
        const auto& elem = it->second.arr_val[i];
        if (elem.kind != ReceiptJsonValue::Kind::Number || !std::isfinite(elem.num_val)) {
            err_out = std::string(schema_label) + " '" + key + "' contains non-finite or non-numeric element";
            return false;
        }
        const float f = static_cast<float>(elem.num_val);
        if (!std::isfinite(f)) {
            err_out = std::string(schema_label) + " '" + key + "' overflows float32";
            return false;
        }
        if (require_positive && f <= 0.0F) {
            err_out = std::string(schema_label) + " '" + key + "' elements must be strictly > 0";
            return false;
        }
        out[i] = f;
    }
    return true;
}

}  // namespace

float EvaluateContextualRichgate6F(
    const ContextualRichgate6F& gate,
    float base_novel_entropy,
    float lex_max_prob,
    bool has_bigram_hit,
    bool has_skip_hit,
    float pointer_seen_mass) noexcept {
    if (!gate.enabled) {
        return kCplmLegacyRichgateCap;
    }
    if (!std::isfinite(base_novel_entropy) || !std::isfinite(lex_max_prob) ||
        !std::isfinite(pointer_seen_mass) || !std::isfinite(gate.weights[0])) {
        return 0.0F;
    }
    const double x[kCplmContextualRichgateFeatures] = {
        static_cast<double>(base_novel_entropy),
        std::log1p(std::max(0.0, static_cast<double>(lex_max_prob))),
        has_bigram_hit ? 1.0 : 0.0,
        has_skip_hit ? 1.0 : 0.0,
        static_cast<double>(pointer_seen_mass),
    };
    double z = static_cast<double>(gate.weights[0]);
    for (std::size_t j = 0u; j < kCplmContextualRichgateFeatures; ++j) {
        const double w = static_cast<double>(gate.weights[j + 1u]);
        const double mu = static_cast<double>(gate.feature_mean[j]);
        const double sd = static_cast<double>(gate.feature_std[j]);
        if (!std::isfinite(w) || !std::isfinite(mu) || !std::isfinite(sd) || sd <= 0.0) {
            return 0.0F;
        }
        z += w * ((x[j] - mu) / sd);
    }
    if (!std::isfinite(z)) {
        return (z > 0.0) ? 1.0F : 0.0F;
    }
    const double z_clamped = std::clamp(z, -30.0, 30.0);
    const double alpha = 1.0 / (1.0 + std::exp(-z_clamped));
    if (!std::isfinite(alpha)) {
        return (z_clamped >= 0.0) ? 1.0F : 0.0F;
    }
    return static_cast<float>(std::clamp(alpha, 0.0, 1.0));
}

bool ParseContextualRichgate6FFromReceiptJson(
    std::string_view json_text,
    ContextualRichgate6F& out_gate,
    std::string& err_out) {
    out_gate = ContextualRichgate6F{};
    err_out.clear();
    if (json_text.empty()) {
        err_out = "receipt JSON is empty";
        return false;
    }
    ReceiptJsonValue root;
    StrictReceiptJsonParser parser(json_text.data(), json_text.size());
    if (!parser.Parse(root, err_out)) {
        return false;
    }
    if (root.kind != ReceiptJsonValue::Kind::Object) {
        err_out = "receipt JSON root must be an object";
        return false;
    }
    std::string validated_richgate_sha256;
    if (const auto sha_it = root.obj_val.find("richgate_sha256"); sha_it != root.obj_val.end()) {
        if (sha_it->second.kind != ReceiptJsonValue::Kind::String) {
            err_out = "receipt JSON 'richgate_sha256' must be a 64-hex string";
            return false;
        }
        std::array<std::uint8_t, 32> digest{};
        if (!Ocsr14ParseHexSha256(sha_it->second.str_val, digest)) {
            err_out = "receipt JSON 'richgate_sha256' must be 64 hex chars";
            return false;
        }
        validated_richgate_sha256 = Ocsr14BytesToHex(digest.data(), digest.size());
    }
    const auto it = root.obj_val.find("contextual_richgate_6f");
    if (it == root.obj_val.end() || it->second.kind == ReceiptJsonValue::Kind::Null) {
        if (!validated_richgate_sha256.empty()) {
            err_out = "receipt JSON 'richgate_sha256' requires an active 'contextual_richgate_6f' object";
            return false;
        }
        return true;  // Absent => disabled legacy behavior.
    }
    if (it->second.kind != ReceiptJsonValue::Kind::Object) {
        err_out = "contextual_richgate_6f must be a JSON object";
        return false;
    }
    const auto& obj = it->second.obj_val;
    const auto sv_it = obj.find("schema_version");
    if (sv_it == obj.end() || sv_it->second.kind != ReceiptJsonValue::Kind::String ||
        sv_it->second.str_val != "contextual_richgate_6f_v1") {
        err_out = "contextual_richgate_6f requires schema_version=='contextual_richgate_6f_v1'";
        return false;
    }
    if (const auto pb_it = obj.find("param_bytes"); pb_it != obj.end()) {
        if (pb_it->second.kind != ReceiptJsonValue::Kind::Number ||
            !pb_it->second.is_int_token ||
            pb_it->second.num_val != 128.0) {
            err_out = "contextual_richgate_6f 'param_bytes' must be integer 128";
            return false;
        }
    }
    ContextualRichgate6F parsed;
    if (!ExtractFiniteFloatArray(obj, "weights", /*require_positive=*/false, parsed.weights, err_out) ||
        !ExtractFiniteFloatArray(obj, "feature_mean", /*require_positive=*/false, parsed.feature_mean, err_out) ||
        !ExtractFiniteFloatArray(obj, "feature_std", /*require_positive=*/true, parsed.feature_std, err_out)) {
        return false;
    }
    parsed.enabled = true;
    parsed.richgate_sha256 = std::move(validated_richgate_sha256);
    out_gate = std::move(parsed);
    return true;
}

float EvaluateContextualRichgate10FNoc3(
    const ContextualRichgate10FNoc3& gate,
    float base_novel_entropy,
    float lex_max_prob,
    bool has_bigram_hit,
    bool has_skip_hit,
    float pointer_seen_mass,
    float log1p_bigram_mass,
    float log1p_skip_mass,
    float bigram_skip_agreement,
    float base_top1_prob) noexcept {
    if (!gate.enabled) {
        return kCplmLegacyRichgateCap;
    }
    if (!std::isfinite(base_novel_entropy) || !std::isfinite(lex_max_prob) ||
        !std::isfinite(pointer_seen_mass) || !std::isfinite(log1p_bigram_mass) ||
        !std::isfinite(log1p_skip_mass) || !std::isfinite(bigram_skip_agreement) ||
        !std::isfinite(base_top1_prob) || !std::isfinite(gate.weights[0])) {
        return 0.0F;
    }
    const double x[kCplmContextualRichgate10FFeatures] = {
        static_cast<double>(base_novel_entropy),
        std::log1p(std::max(0.0, static_cast<double>(lex_max_prob))),
        has_bigram_hit ? 1.0 : 0.0,
        has_skip_hit ? 1.0 : 0.0,
        static_cast<double>(pointer_seen_mass),
        static_cast<double>(log1p_bigram_mass),
        static_cast<double>(log1p_skip_mass),
        static_cast<double>(bigram_skip_agreement),
        static_cast<double>(base_top1_prob),
    };
    double z = static_cast<double>(gate.weights[0]);
    for (std::size_t j = 0u; j < kCplmContextualRichgate10FFeatures; ++j) {
        const double w = static_cast<double>(gate.weights[j + 1u]);
        const double mu = static_cast<double>(gate.feature_mean[j]);
        const double sd = static_cast<double>(gate.feature_std[j]);
        if (!std::isfinite(w) || !std::isfinite(mu) || !std::isfinite(sd) || sd <= 0.0) {
            return 0.0F;
        }
        z += w * ((x[j] - mu) / sd);
    }
    if (!std::isfinite(z)) {
        return (z > 0.0) ? 1.0F : 0.0F;
    }
    const double z_clamped = std::clamp(z, -30.0, 30.0);
    const double alpha = 1.0 / (1.0 + std::exp(-z_clamped));
    if (!std::isfinite(alpha)) {
        return (z_clamped >= 0.0) ? 1.0F : 0.0F;
    }
    return static_cast<float>(std::clamp(alpha, 0.0, 1.0));
}

bool ParseContextualRichgate10FNoc3FromReceiptJson(
    std::string_view json_text,
    ContextualRichgate10FNoc3& out_gate,
    std::string& err_out) {
    out_gate = ContextualRichgate10FNoc3{};
    err_out.clear();
    if (json_text.empty()) {
        err_out = "receipt JSON is empty";
        return false;
    }
    ReceiptJsonValue root;
    StrictReceiptJsonParser parser(json_text.data(), json_text.size());
    if (!parser.Parse(root, err_out)) {
        return false;
    }
    if (root.kind != ReceiptJsonValue::Kind::Object) {
        err_out = "receipt JSON root must be an object";
        return false;
    }
    std::string validated_sha256;
    if (const auto sha_it = root.obj_val.find("richgate_10f_noc3_sha256"); sha_it != root.obj_val.end()) {
        if (sha_it->second.kind != ReceiptJsonValue::Kind::String) {
            err_out = "receipt JSON 'richgate_10f_noc3_sha256' must be a 64-hex string";
            return false;
        }
        std::array<std::uint8_t, 32> digest{};
        if (!Ocsr14ParseHexSha256(sha_it->second.str_val, digest)) {
            err_out = "receipt JSON 'richgate_10f_noc3_sha256' must be 64 hex chars";
            return false;
        }
        validated_sha256 = Ocsr14BytesToHex(digest.data(), digest.size());
    }
    const auto it = root.obj_val.find("contextual_richgate_10f_noc3");
    if (it == root.obj_val.end() || it->second.kind == ReceiptJsonValue::Kind::Null) {
        if (!validated_sha256.empty()) {
            err_out = "receipt JSON 'richgate_10f_noc3_sha256' requires an active 'contextual_richgate_10f_noc3' object";
            return false;
        }
        return true;  // Absent or null => disabled.
    }
    if (it->second.kind != ReceiptJsonValue::Kind::Object) {
        err_out = "contextual_richgate_10f_noc3 must be a JSON object";
        return false;
    }
    const auto& obj = it->second.obj_val;
    const auto sv_it = obj.find("schema_version");
    if (sv_it == obj.end() || sv_it->second.kind != ReceiptJsonValue::Kind::String ||
        sv_it->second.str_val != kCplmContextualRichgate10FSchema) {
        err_out = "contextual_richgate_10f_noc3 requires schema_version=='contextual_richgate_10f_noc3_v1'";
        return false;
    }
    if (const auto pb_it = obj.find("param_bytes"); pb_it != obj.end()) {
        if (pb_it->second.kind != ReceiptJsonValue::Kind::Number ||
            !pb_it->second.is_int_token ||
            pb_it->second.num_val != static_cast<double>(kCplmContextualRichgate10FBytes)) {
            err_out = "contextual_richgate_10f_noc3 'param_bytes' must be integer 112";
            return false;
        }
    }
    if (const auto fn_it = obj.find("feature_names"); fn_it != obj.end()) {
        static constexpr std::array<std::string_view, kCplmContextualRichgate10FWeights> k10fNames = {
            "intercept", "base_novel_entropy", "log1p_lex_max_prob",
            "has_bigram_hit", "has_skip_hit", "pointer_seen_mass",
            "log1p_bigram_mass", "log1p_skip_mass", "bigram_skip_agreement", "base_top1_prob",
        };
        if (fn_it->second.kind != ReceiptJsonValue::Kind::Array ||
            fn_it->second.arr_val.size() != kCplmContextualRichgate10FWeights) {
            err_out = "contextual_richgate_10f_noc3 'feature_names' must have length 10";
            return false;
        }
        for (std::size_t i = 0u; i < kCplmContextualRichgate10FWeights; ++i) {
            const auto& elem = fn_it->second.arr_val[i];
            if (elem.kind != ReceiptJsonValue::Kind::String || elem.str_val != k10fNames[i]) {
                err_out = "contextual_richgate_10f_noc3 'feature_names' mismatch at index " + std::to_string(i);
                return false;
            }
        }
    }
    ContextualRichgate10FNoc3 parsed;
    if (!ExtractFiniteFloatArray(obj, "weights", /*require_positive=*/false, parsed.weights, err_out) ||
        !ExtractFiniteFloatArray(obj, "feature_mean", /*require_positive=*/false, parsed.feature_mean, err_out) ||
        !ExtractFiniteFloatArray(obj, "feature_std", /*require_positive=*/true, parsed.feature_std, err_out)) {
        return false;
    }
    parsed.enabled = true;
    parsed.richgate_sha256 = std::move(validated_sha256);
    out_gate = std::move(parsed);
    return true;
}

void DeclarationSymbolRing::PushPending() noexcept {
    if (pending_len_ == 0u) return;
    DeclarationRingEntry e{};
    e.file_index = file_index_;
    e.len = static_cast<std::uint8_t>(std::min<std::size_t>(pending_len_, kMaxChain));
    for (std::size_t i = 0u; i < e.len; ++i) {
        e.pieces[i] = pending_[i];
    }
    if (entry_count_ < kMaxEntries) {
        entries_[(head_ + entry_count_) % kMaxEntries] = e;
        ++entry_count_;
    } else {
        entries_[head_] = e;
        head_ = (head_ + 1u) % kMaxEntries;
    }
    pending_len_ = 0u;
}

void DeclarationSymbolRing::Boundary() noexcept {
    if (!configured_) return;
    PushPending();
    in_decl_ = false;
    ++file_index_;
}

void DeclarationSymbolRing::Consume(std::int32_t token_id, bool is_keyword_token) noexcept {
    if (!configured_) return;
    for (std::size_t i = 0u; i < clear_id_count_; ++i) {
        if (token_id == clear_ids_[i]) {
            Reset();
            return;
        }
    }
    if (token_id == file_sep_id_) {
        Boundary();
        return;
    }
    if (is_keyword_token) {
        PushPending();
        in_decl_ = true;
        return;
    }
    if (in_decl_) {
        if (pending_len_ < kMaxChain) {
            pending_[pending_len_++] = token_id;
        }
        if (pending_len_ >= kMaxChain) {
            PushPending();
            in_decl_ = false;
        }
    }
}

DeclarationRingQuery DeclarationSymbolRing::Query(std::int32_t prev_token_id) const noexcept {
    DeclarationRingQuery out{};
    if (!configured_ || entry_count_ == 0u) return out;
    // Count continuations after `prev_token_id` across active FIFO entries.
    std::array<std::int32_t, 64> cand_ids{};
    std::array<std::uint32_t, 64> cand_cnt{};
    std::size_t cand_n = 0u;
    std::uint32_t total = 0u;
    for (std::size_t ei = 0u; ei < entry_count_; ++ei) {
        const DeclarationRingEntry& e = entry_at(ei);
        const std::size_t len = e.size();
        for (std::size_t i = 0u; i + 1u < len; ++i) {
            if (e.pieces[i] != prev_token_id) continue;
            const std::int32_t next_id = e.pieces[i + 1u];
            ++total;
            bool found = false;
            for (std::size_t k = 0u; k < cand_n; ++k) {
                if (cand_ids[k] == next_id) {
                    ++cand_cnt[k];
                    found = true;
                    break;
                }
            }
            if (!found && cand_n < cand_ids.size()) {
                cand_ids[cand_n] = next_id;
                cand_cnt[cand_n] = 1u;
                ++cand_n;
            }
        }
    }
    if (total == 0u || cand_n == 0u) return out;
    std::uint32_t best_cnt = 0u;
    std::int32_t best_id = -1;
    for (std::size_t k = 0u; k < cand_n; ++k) {
        if (cand_cnt[k] > best_cnt || (cand_cnt[k] == best_cnt && (best_id < 0 || cand_ids[k] < best_id))) {
            best_cnt = cand_cnt[k];
            best_id = cand_ids[k];
        }
    }
    out.decl_cue_hit = true;
    out.top_token_id = best_id;
    out.decl_top_prob = static_cast<float>(static_cast<double>(best_cnt) / static_cast<double>(total));
    return out;
}

float EvaluateContextualRichgate12FDeclBaseL6(
    const ContextualRichgate12FDecl& gate,
    const std::array<double, kCplmContextualRichgate12FWeights>& features_12f) noexcept {
    if (!gate.enabled) {
        return kCplmLegacyRichgateCap;
    }
    for (double v : features_12f) {
        if (!std::isfinite(v)) return 0.0F;
    }
    double z = static_cast<double>(gate.l6_weights[0]);
    for (std::size_t j = 0u; j < kCplmContextualRichgate12FStats; ++j) {
        const double sd = static_cast<double>(gate.feature_std[j]);
        const double mu = static_cast<double>(gate.feature_mean[j]);
        const double w = static_cast<double>(gate.l6_weights[j + 1u]);
        if (!std::isfinite(w) || !std::isfinite(mu) || !std::isfinite(sd) || sd <= 0.0) {
            return 0.0F;
        }
        z += w * ((features_12f[j + 1u] - mu) / sd);
    }
    if (!std::isfinite(z)) return (z > 0.0) ? 1.0F : 0.0F;
    const double zc = std::clamp(z, -30.0, 30.0);
    const double alpha = 1.0 / (1.0 + std::exp(-zc));
    return std::isfinite(alpha) ? static_cast<float>(std::clamp(alpha, 0.0, 1.0)) : ((zc >= 0.0) ? 1.0F : 0.0F);
}

float EvaluateContextualRichgate12FDecl(
    const ContextualRichgate12FDecl& gate,
    const std::array<double, kCplmContextualRichgate12FWeights>& features_12f) noexcept {
    if (!gate.enabled) {
        return kCplmLegacyRichgateCap;
    }
    for (double v : features_12f) {
        if (!std::isfinite(v)) return 0.0F;
    }
    // Exact Orrery 12f_decl abstention rule: 0.0 residual whenever decl_top_prob <= 0.0.
    if (features_12f[11] <= 0.0) {
        return 0.0F;
    }
    std::array<double, kCplmContextualRichgate12FWeights> z12{};
    z12[0] = 1.0;
    for (std::size_t j = 0u; j < kCplmContextualRichgate12FStats; ++j) {
        const double sd = static_cast<double>(gate.feature_std[j]);
        const double mu = static_cast<double>(gate.feature_mean[j]);
        if (!std::isfinite(mu) || !std::isfinite(sd) || sd <= 0.0) {
            return 0.0F;
        }
        z12[j + 1u] = (features_12f[j + 1u] - mu) / sd;
    }
    z12[10] = features_12f[10];
    z12[11] = features_12f[11];
    double dot = 0.0;
    for (std::size_t j = 0u; j < kCplmContextualRichgate12FWeights; ++j) {
        const double w = static_cast<double>(gate.residual_weights[j]);
        if (!std::isfinite(w)) return 0.0F;
        dot += z12[j] * w;
    }
    if (!std::isfinite(dot)) return (dot > 0.0) ? 1.0F : 0.0F;
    const double zc = std::clamp(dot, -30.0, 30.0);
    const double alpha = 1.0 / (1.0 + std::exp(-zc));
    return std::isfinite(alpha) ? static_cast<float>(std::clamp(alpha, 0.0, 1.0)) : ((zc >= 0.0) ? 1.0F : 0.0F);
}

bool ParseContextualRichgate12FDeclFromReceiptJson(
    std::string_view json_text,
    bool has_other_richgate,
    ContextualRichgate12FDecl& out_gate,
    std::string& err_out) {
    out_gate = ContextualRichgate12FDecl{};
    err_out.clear();
    if (json_text.empty()) {
        err_out = "receipt JSON is empty";
        return false;
    }
    ReceiptJsonValue root;
    StrictReceiptJsonParser parser(json_text.data(), json_text.size());
    if (!parser.Parse(root, err_out)) {
        return false;
    }
    if (root.kind != ReceiptJsonValue::Kind::Object) {
        err_out = "receipt JSON root must be an object";
        return false;
    }

    // Support both direct receipt JSON (`schema_version == contextual_richgate_12f_decl_v1`)
    // and outer activation envelope (`orrery_cplm_lex_activation_v1` containing `contextual_richgate_12f_decl`).
    std::string rg12_sha;
    const ReceiptJsonValue* gate_val = nullptr;
    const bool is_envelope = IsProducerActivationEnvelope(root.obj_val);
    if (const auto s12 = root.obj_val.find("richgate_12f_decl_sha256"); s12 != root.obj_val.end()) {
        if (s12->second.kind != ReceiptJsonValue::Kind::String) {
            err_out = "receipt JSON 'richgate_12f_decl_sha256' must be a 64-hex string";
            return false;
        }
        std::array<std::uint8_t, 32> digest12{};
        if (!Ocsr14ParseHexSha256(s12->second.str_val, digest12) ||
            s12->second.str_val != Ocsr14BytesToHex(digest12.data(), digest12.size())) {
            err_out = "receipt JSON 'richgate_12f_decl_sha256' must be lowercase 64 hex chars";
            return false;
        }
        rg12_sha = s12->second.str_val;
    }

    const auto sv_root = root.obj_val.find("schema_version");
    const bool is_direct = (sv_root != root.obj_val.end() &&
                            sv_root->second.kind == ReceiptJsonValue::Kind::String &&
                            sv_root->second.str_val == kCplmContextualRichgate12FSchema);
    if (is_direct) {
        gate_val = &root;
    } else {
        const auto it12 = root.obj_val.find("contextual_richgate_12f_decl");
        const bool has_12f_obj = (it12 != root.obj_val.end() && it12->second.kind != ReceiptJsonValue::Kind::Null);
        if (!has_12f_obj) {
            if (!rg12_sha.empty()) {
                err_out = "receipt JSON 'richgate_12f_decl_sha256' requires an active 'contextual_richgate_12f_decl' object";
                return false;
            }
            return true;  // Absent or null => disabled.
        }
        if (it12->second.kind != ReceiptJsonValue::Kind::Object) {
            err_out = "contextual_richgate_12f_decl must be a JSON object";
            return false;
        }
        gate_val = &it12->second;
    }

    if (has_other_richgate) {
        err_out = "contextual_richgate_12f_decl is mutually exclusive with 6f/10f_noc3";
        return false;
    }
    if (is_envelope && rg12_sha.empty()) {
        err_out = "orrery_cplm_lex_activation_v1 with active 'contextual_richgate_12f_decl' requires 'richgate_12f_decl_sha256'";
        return false;
    }
    // Check conflicting sibling keys inside outer envelope.
    if (is_envelope) {
        for (const char* other_key : {"contextual_richgate_6f", "contextual_richgate_10f_noc3"}) {
            const auto oi = root.obj_val.find(other_key);
            if (oi != root.obj_val.end() && oi->second.kind != ReceiptJsonValue::Kind::Null) {
                err_out = std::string("contextual_richgate_12f_decl conflicts with active '") + other_key + "'";
                return false;
            }
        }
    }

    const auto& obj = gate_val->obj_val;
    const auto sv_it = obj.find("schema_version");
    if (sv_it == obj.end() || sv_it->second.kind != ReceiptJsonValue::Kind::String ||
        sv_it->second.str_val != kCplmContextualRichgate12FSchema) {
        err_out = "contextual_richgate_12f_decl requires schema_version=='contextual_richgate_12f_decl_v1'";
        return false;
    }
    const auto pb_it = obj.find("param_bytes");
    if (pb_it == obj.end() || pb_it->second.kind != ReceiptJsonValue::Kind::Number ||
        !pb_it->second.is_int_token ||
        pb_it->second.num_val != static_cast<double>(kCplmContextualRichgate12FBytes)) {
        err_out = "contextual_richgate_12f_decl requires integer 'param_bytes' == 160";
        return false;
    }

    // Strict canonical 12 feature names.
    static constexpr std::array<std::string_view, kCplmContextualRichgate12FWeights> k12fNames = {
        "intercept", "base_novel_entropy", "log1p_lex_max_prob",
        "has_bigram_hit", "has_skip_hit", "pointer_seen_mass",
        "log1p_bigram_mass", "log1p_skip_mass", "bigram_skip_agreement",
        "base_top1_prob", "decl_cue_hit", "decl_top_prob",
    };
    const auto fn_it = obj.find("feature_names");
    if (fn_it == obj.end() || fn_it->second.kind != ReceiptJsonValue::Kind::Array ||
        fn_it->second.arr_val.size() != kCplmContextualRichgate12FWeights) {
        err_out = "contextual_richgate_12f_decl requires canonical 'feature_names' of length 12";
        return false;
    }
    for (std::size_t i = 0u; i < kCplmContextualRichgate12FWeights; ++i) {
        const auto& elem = fn_it->second.arr_val[i];
        if (elem.kind != ReceiptJsonValue::Kind::String || elem.str_val != k12fNames[i]) {
            err_out = "contextual_richgate_12f_decl 'feature_names' mismatch at index " + std::to_string(i);
            return false;
        }
    }

    // Extract exact 10+9+9+12 arrays.
    ContextualRichgate12FDecl parsed;
    if (!ExtractFiniteFloatArray(obj, "l6_weights", /*require_positive=*/false, parsed.l6_weights, err_out,
                                 "contextual_richgate_12f_decl") ||
        !ExtractFiniteFloatArray(obj, "feature_mean", /*require_positive=*/false, parsed.feature_mean, err_out,
                                 "contextual_richgate_12f_decl") ||
        !ExtractFiniteFloatArray(obj, "feature_std", /*require_positive=*/true, parsed.feature_std, err_out,
                                 "contextual_richgate_12f_decl") ||
        !ExtractFiniteFloatArray(obj, "residual_weights", /*require_positive=*/false, parsed.residual_weights, err_out,
                                 "contextual_richgate_12f_decl")) {
        return false;
    }

    // Strict 160 B little-endian float32 payload_b64 + payload_sha256 verification.
    const auto b64_it = obj.find("payload_b64");
    const auto psha_it = obj.find("payload_sha256");
    if (b64_it == obj.end() || psha_it == obj.end() ||
        b64_it->second.kind != ReceiptJsonValue::Kind::String ||
        psha_it->second.kind != ReceiptJsonValue::Kind::String) {
        err_out = "contextual_richgate_12f_decl requires string 'payload_b64' and 'payload_sha256'";
        return false;
    }
    std::array<std::uint8_t, 32> expected_payload_sha{};
    if (!Ocsr14ParseHexSha256(psha_it->second.str_val, expected_payload_sha) ||
        psha_it->second.str_val != Ocsr14BytesToHex(expected_payload_sha.data(), expected_payload_sha.size())) {
        err_out = "contextual_richgate_12f_decl 'payload_sha256' must be lowercase 64-hex";
        return false;
    }
    std::vector<std::uint8_t> raw_payload;
    if (!DecodeCanonicalBase64(b64_it->second.str_val, raw_payload) ||
        raw_payload.size() != kCplmContextualRichgate12FBytes) {
        err_out = "contextual_richgate_12f_decl 'payload_b64' must decode canonically to 160 bytes";
        return false;
    }
    const auto actual_payload_sha = Ocsr14Sha256(raw_payload.data(), raw_payload.size());
    if (actual_payload_sha != expected_payload_sha) {
        err_out = "contextual_richgate_12f_decl 'payload_sha256' digest mismatch";
        return false;
    }
    std::size_t off = 0u;
    auto check_f32_block = [&](const float* mirror, std::size_t count, const char* name) -> bool {
        for (std::size_t i = 0u; i < count; ++i, off += sizeof(float)) {
            const std::uint32_t bits =
                static_cast<std::uint32_t>(raw_payload[off]) |
                (static_cast<std::uint32_t>(raw_payload[off + 1u]) << 8u) |
                (static_cast<std::uint32_t>(raw_payload[off + 2u]) << 16u) |
                (static_cast<std::uint32_t>(raw_payload[off + 3u]) << 24u);
            const float unpacked = std::bit_cast<float>(bits);
            if (!std::isfinite(unpacked) || std::bit_cast<std::uint32_t>(mirror[i]) != bits) {
                err_out = std::string("contextual_richgate_12f_decl '") + name +
                          "' disagrees with unpacked 'payload_b64'";
                return false;
            }
        }
        return true;
    };
    if (!check_f32_block(parsed.l6_weights.data(), parsed.l6_weights.size(), "l6_weights") ||
        !check_f32_block(parsed.feature_mean.data(), parsed.feature_mean.size(), "feature_mean") ||
        !check_f32_block(parsed.feature_std.data(), parsed.feature_std.size(), "feature_std") ||
        !check_f32_block(parsed.residual_weights.data(), parsed.residual_weights.size(), "residual_weights")) {
        return false;
    }

    // Strict 5-key ring_config validation.
    const auto rc_it = obj.find("ring_config");
    if (rc_it == obj.end() || rc_it->second.kind != ReceiptJsonValue::Kind::Object) {
        err_out = "contextual_richgate_12f_decl requires object 'ring_config'";
        return false;
    }
    const auto& rc = rc_it->second.obj_val;
    if (rc.size() != 5u) {
        err_out = "contextual_richgate_12f_decl 'ring_config' must have exact 5 keys";
        return false;
    }
    auto req_int = [&](const char* key, std::int64_t& out_v) -> bool {
        const auto it = rc.find(key);
        if (it == rc.end() || it->second.kind != ReceiptJsonValue::Kind::Number ||
            !it->second.is_int_token || !std::isfinite(it->second.num_val)) {
            err_out = std::string("contextual_richgate_12f_decl 'ring_config.") + key + "' must be an integer";
            return false;
        }
        out_v = static_cast<std::int64_t>(it->second.num_val);
        return true;
    };
    std::int64_t max_entries = 0, max_chain = 0, file_sep_id = 0;
    if (!req_int("max_entries", max_entries) || !req_int("max_chain", max_chain) ||
        !req_int("file_sep_id", file_sep_id)) {
        return false;
    }
    if (max_entries != 64 || max_chain != 12 || file_sep_id != 15) {
        err_out = "contextual_richgate_12f_decl 'ring_config' requires max_entries==64, max_chain==12, file_sep_id==15";
        return false;
    }
    parsed.ring_config.max_entries = static_cast<std::size_t>(max_entries);
    parsed.ring_config.max_chain = static_cast<std::size_t>(max_chain);
    parsed.ring_config.file_sep_id = static_cast<std::int32_t>(file_sep_id);

    const auto ci_it = rc.find("clear_ids");
    if (ci_it == rc.end() || ci_it->second.kind != ReceiptJsonValue::Kind::Array) {
        err_out = "contextual_richgate_12f_decl 'ring_config.clear_ids' must be an integer array";
        return false;
    }
    static constexpr std::array<std::int32_t, 3> kCanonicalClearIds{1, 2, 14};
    if (ci_it->second.arr_val.size() != kCanonicalClearIds.size()) {
        err_out = "contextual_richgate_12f_decl 'ring_config.clear_ids' must be [1, 2, 14]";
        return false;
    }
    for (std::size_t i = 0u; i < kCanonicalClearIds.size(); ++i) {
        const auto& elem = ci_it->second.arr_val[i];
        if (elem.kind != ReceiptJsonValue::Kind::Number || !elem.is_int_token ||
            static_cast<std::int64_t>(elem.num_val) != kCanonicalClearIds[i]) {
            err_out = "contextual_richgate_12f_decl 'ring_config.clear_ids' must be [1, 2, 14]";
            return false;
        }
        parsed.ring_config.clear_ids.push_back(kCanonicalClearIds[i]);
    }
    static constexpr std::array<std::string_view, 10> kCanonicalKeywords{
        "def", "class", "fn", "function", "interface",
        "type", "struct", "import", "from", "#include",
    };
    const auto kw_it = rc.find("keywords");
    if (kw_it == rc.end() || kw_it->second.kind != ReceiptJsonValue::Kind::Array ||
        kw_it->second.arr_val.size() != kCanonicalKeywords.size()) {
        err_out = "contextual_richgate_12f_decl 'ring_config.keywords' must match canonical DECL_RING_KEYWORDS";
        return false;
    }
    for (std::size_t i = 0u; i < kCanonicalKeywords.size(); ++i) {
        const auto& elem = kw_it->second.arr_val[i];
        if (elem.kind != ReceiptJsonValue::Kind::String || elem.str_val != kCanonicalKeywords[i]) {
            err_out = "contextual_richgate_12f_decl 'ring_config.keywords' mismatch at index " + std::to_string(i);
            return false;
        }
        parsed.ring_config.keywords.push_back(elem.str_val);
    }

    if (!rg12_sha.empty()) {
        std::string canonical_12f;
        canonical_12f.reserve(1024u);
        SerializeCanonicalReceiptJson(*gate_val, canonical_12f);
        const auto actual_env_sha = Ocsr14Sha256(
            reinterpret_cast<const std::uint8_t*>(canonical_12f.data()), canonical_12f.size());
        if (Ocsr14BytesToHex(actual_env_sha.data(), actual_env_sha.size()) != rg12_sha) {
            err_out = "receipt JSON 'richgate_12f_decl_sha256' does not match canonical SHA-256 of 'contextual_richgate_12f_decl'";
            return false;
        }
    }

    parsed.enabled = true;
    parsed.payload_sha256 = psha_it->second.str_val;
    parsed.richgate_sha256 = std::move(rg12_sha);
    out_gate = std::move(parsed);
    return true;
}

bool ValidateContextualRichgate12FDeclFromReceiptJson(
    std::string_view json_text,
    bool has_other_richgate,
    std::string& err_out) {
    ContextualRichgate12FDecl parsed;
    return ParseContextualRichgate12FDeclFromReceiptJson(json_text, has_other_richgate, parsed, err_out);
}

bool ParseTree2LazyPreGateFromReceiptJson(
    std::string_view json_text,
    Tree2LazyPreGate& out_gate,
    std::string& err_out) {
    out_gate = Tree2LazyPreGate{};
    err_out.clear();
    if (json_text.empty()) {
        err_out = "receipt JSON is empty";
        return false;
    }
    ReceiptJsonValue root;
    StrictReceiptJsonParser parser(json_text.data(), json_text.size());
    if (!parser.Parse(root, err_out)) {
        return false;
    }
    if (root.kind != ReceiptJsonValue::Kind::Object) {
        err_out = "receipt JSON root must be an object";
        return false;
    }
    std::string outer_sha;
    const bool is_envelope = IsProducerActivationEnvelope(root.obj_val);
    if (const auto s_it = root.obj_val.find("tree2_lazy_pregate_sha256"); s_it != root.obj_val.end()) {
        if (s_it->second.kind != ReceiptJsonValue::Kind::String) {
            err_out = "receipt JSON 'tree2_lazy_pregate_sha256' must be a 64-hex string";
            return false;
        }
        std::array<std::uint8_t, 32> digest{};
        if (!Ocsr14ParseHexSha256(s_it->second.str_val, digest) ||
            s_it->second.str_val != Ocsr14BytesToHex(digest.data(), digest.size())) {
            err_out = "receipt JSON 'tree2_lazy_pregate_sha256' must be lowercase 64-hex";
            return false;
        }
        outer_sha = s_it->second.str_val;
    }
    const ReceiptJsonValue* doc_val = nullptr;
    const auto sv_root = root.obj_val.find("schema_version");
    const bool is_direct = (sv_root != root.obj_val.end() &&
                            sv_root->second.kind == ReceiptJsonValue::Kind::String &&
                            sv_root->second.str_val == kCplmTree2LazyPreGateSchema);
    if (is_direct) {
        doc_val = &root;
    } else {
        const auto it = root.obj_val.find("tree2_lazy_pregate");
        if (it == root.obj_val.end() || it->second.kind == ReceiptJsonValue::Kind::Null) {
            if (!outer_sha.empty()) {
                err_out = "receipt JSON 'tree2_lazy_pregate_sha256' requires an active 'tree2_lazy_pregate' object";
                return false;
            }
            return true;  // Absent or null => disabled.
        }
        if (it->second.kind != ReceiptJsonValue::Kind::Object) {
            err_out = "tree2_lazy_pregate must be a JSON object";
            return false;
        }
        doc_val = &it->second;
    }
    if (is_envelope && outer_sha.empty()) {
        err_out = "orrery_cplm_lex_activation_v1 with active 'tree2_lazy_pregate' requires 'tree2_lazy_pregate_sha256'";
        return false;
    }
    const auto& obj = doc_val->obj_val;
    const auto sv_it = obj.find("schema_version");
    if (sv_it == obj.end() || sv_it->second.kind != ReceiptJsonValue::Kind::String ||
        sv_it->second.str_val != kCplmTree2LazyPreGateSchema) {
        err_out = "tree2_lazy_pregate requires schema_version=='cplm_tree2_lazy_pregate_v1'";
        return false;
    }
    if (const auto sl_it = obj.find("slots"); sl_it != obj.end()) {
        if (sl_it->second.kind != ReceiptJsonValue::Kind::Number || !sl_it->second.is_int_token ||
            static_cast<std::int64_t>(sl_it->second.num_val) != static_cast<std::int64_t>(kCplmTree2LazyPreGateSlots)) {
            err_out = "tree2_lazy_pregate 'slots' must be integer 66";
            return false;
        }
    }
    const auto pb_it = obj.find("param_bytes");
    if (pb_it == obj.end() || pb_it->second.kind != ReceiptJsonValue::Kind::Number ||
        !pb_it->second.is_int_token ||
        static_cast<std::int64_t>(pb_it->second.num_val) != static_cast<std::int64_t>(kCplmTree2LazyPreGateBytes)) {
        err_out = "tree2_lazy_pregate requires integer 'param_bytes' == 1056";
        return false;
    }
    if (const auto md_it = obj.find("modes"); md_it != obj.end()) {
        if (md_it->second.kind != ReceiptJsonValue::Kind::Array || md_it->second.arr_val.size() != 2u ||
            md_it->second.arr_val[0].kind != ReceiptJsonValue::Kind::String ||
            md_it->second.arr_val[0].str_val != "greedy" ||
            md_it->second.arr_val[1].kind != ReceiptJsonValue::Kind::String ||
            md_it->second.arr_val[1].str_val != "T0.8") {
            err_out = "tree2_lazy_pregate 'modes' must be [\"greedy\", \"T0.8\"]";
            return false;
        }
    }
    const auto b64_it = obj.find("payload_b64");
    const auto psha_it = obj.find("payload_sha256");
    if (b64_it == obj.end() || psha_it == obj.end() ||
        b64_it->second.kind != ReceiptJsonValue::Kind::String ||
        psha_it->second.kind != ReceiptJsonValue::Kind::String) {
        err_out = "tree2_lazy_pregate requires string 'payload_b64' and 'payload_sha256'";
        return false;
    }
    std::array<std::uint8_t, 32> expected_payload_sha{};
    if (!Ocsr14ParseHexSha256(psha_it->second.str_val, expected_payload_sha) ||
        psha_it->second.str_val != Ocsr14BytesToHex(expected_payload_sha.data(), expected_payload_sha.size())) {
        err_out = "tree2_lazy_pregate 'payload_sha256' must be lowercase 64-hex";
        return false;
    }
    std::vector<std::uint8_t> raw_payload;
    if (!DecodeCanonicalBase64(b64_it->second.str_val, raw_payload) ||
        raw_payload.size() != kCplmTree2LazyPreGateBytes) {
        err_out = "tree2_lazy_pregate 'payload_b64' must decode canonically to 1056 bytes";
        return false;
    }
    if (Ocsr14Sha256(raw_payload.data(), raw_payload.size()) != expected_payload_sha) {
        err_out = "tree2_lazy_pregate 'payload_sha256' digest mismatch";
        return false;
    }
    Tree2LazyPreGate parsed;
    std::size_t off = 0u;
    for (std::size_t m = 0u; m < kCplmTree2LazyPreGateModes; ++m) {
        for (std::size_t s = 0u; s < kCplmTree2LazyPreGateSlots; ++s) {
            for (std::size_t k = 0u; k < 2u; ++k, off += sizeof(float)) {
                const std::uint32_t bits =
                    static_cast<std::uint32_t>(raw_payload[off]) |
                    (static_cast<std::uint32_t>(raw_payload[off + 1u]) << 8u) |
                    (static_cast<std::uint32_t>(raw_payload[off + 2u]) << 16u) |
                    (static_cast<std::uint32_t>(raw_payload[off + 3u]) << 24u);
                const float val = std::bit_cast<float>(bits);
                if (!std::isfinite(val)) {
                    err_out = "tree2_lazy_pregate payload contains non-finite float32";
                    return false;
                }
                parsed.survival[m][s][k] = val;
            }
            const double p = static_cast<double>(parsed.survival[m][s][0]);
            const double j = static_cast<double>(parsed.survival[m][s][1]);
            if (j < 0.0 || p > 1.0 || j > p) {
                err_out = "tree2_lazy_pregate violates monotone survival bounds 0 <= joint <= primary <= 1";
                return false;
            }
        }
    }
    auto read_double_pair = [&](const char* key, bool strictly_pos, std::array<double, 2>& dst) -> bool {
        const auto it = obj.find(key);
        if (it == obj.end() || it->second.kind != ReceiptJsonValue::Kind::Array || it->second.arr_val.size() != 2u) {
            err_out = std::string("tree2_lazy_pregate requires 2-element array '") + key + "'";
            return false;
        }
        for (std::size_t i = 0u; i < 2u; ++i) {
            const auto& e = it->second.arr_val[i];
            if (e.kind != ReceiptJsonValue::Kind::Number || !std::isfinite(e.num_val) ||
                (strictly_pos ? (e.num_val <= 0.0) : (e.num_val < 0.0))) {
                err_out = std::string("tree2_lazy_pregate '") + key + "' invalid element";
                return false;
            }
            dst[i] = e.num_val;
        }
        return true;
    };
    if (const auto pp_it = obj.find("price_profile"); pp_it != obj.end()) {
        if (pp_it->second.kind != ReceiptJsonValue::Kind::Array || pp_it->second.arr_val.size() != 4u) {
            err_out = "tree2_lazy_pregate 'price_profile' must have length 4";
            return false;
        }
        for (std::size_t i = 0u; i < 4u; ++i) {
            const auto& e = pp_it->second.arr_val[i];
            if (e.kind != ReceiptJsonValue::Kind::Number || !std::isfinite(e.num_val) || e.num_val <= 0.0) {
                err_out = "tree2_lazy_pregate 'price_profile' entries must be finite and > 0";
                return false;
            }
            if (i > 0u && e.num_val < parsed.price_profile[i - 1u]) {
                err_out = "tree2_lazy_pregate 'price_profile' must be monotonically non-decreasing";
                return false;
            }
            parsed.price_profile[i] = e.num_val;
        }
    }
    if (const auto ru_it = obj.find("root_us"); ru_it != obj.end()) {
        if (ru_it->second.kind != ReceiptJsonValue::Kind::Number || !std::isfinite(ru_it->second.num_val) ||
            ru_it->second.num_val < 0.0) {
            err_out = "tree2_lazy_pregate 'root_us' must be finite >= 0";
            return false;
        }
        parsed.root_us = ru_it->second.num_val;
    }
    if (const auto pu_it = obj.find("preview_us"); pu_it != obj.end()) {
        if (pu_it->second.kind != ReceiptJsonValue::Kind::Number || !std::isfinite(pu_it->second.num_val) ||
            pu_it->second.num_val < 0.0) {
            err_out = "tree2_lazy_pregate 'preview_us' must be finite >= 0";
            return false;
        }
        parsed.preview_us = pu_it->second.num_val;
    }
    if (const auto pc_it = obj.find("pseudo_count"); pc_it != obj.end()) {
        if (pc_it->second.kind != ReceiptJsonValue::Kind::Number || !std::isfinite(pc_it->second.num_val) ||
            pc_it->second.num_val < 0.0) {
            err_out = "tree2_lazy_pregate 'pseudo_count' must be finite >= 0";
            return false;
        }
        parsed.pseudo_count = pc_it->second.num_val;
    }
    if (!read_double_pair("gain_us", true, parsed.gain_us) ||
        !read_double_pair("root_cut", false, parsed.root_cut) ||
        !read_double_pair("child_cut", false, parsed.child_cut)) {
        return false;
    }
    for (std::size_t idx = 0u; idx < 2u; ++idx) {
        const double exp_root = (parsed.price_profile[1] - parsed.price_profile[0] + parsed.root_us) / parsed.gain_us[idx];
        const double exp_child = (parsed.price_profile[3] - parsed.price_profile[1] + parsed.preview_us) / parsed.gain_us[idx];
        if (std::abs(parsed.root_cut[idx] - exp_root) > 1e-6 * std::max(1.0, std::abs(exp_root))) {
            err_out = "tree2_lazy_pregate 'root_cut' disagrees with (C2-C1+root_us)/G";
            return false;
        }
        if (std::abs(parsed.child_cut[idx] - exp_child) > 1e-6 * std::max(1.0, std::abs(exp_child))) {
            err_out = "tree2_lazy_pregate 'child_cut' disagrees with (C4-C2+preview_us)/G";
            return false;
        }
    }
    for (std::size_t m = 0u; m < 2u; ++m) {
        for (std::size_t s = 0u; s < kCplmTree2LazyPreGateSlots; ++s) {
            const double p = static_cast<double>(parsed.survival[m][s][0]);
            const double j = static_cast<double>(parsed.survival[m][s][1]);
            parsed.actions[m][s] = (p > parsed.root_cut[m])
                                       ? ((j > parsed.child_cut[m]) ? static_cast<std::uint8_t>(LazyTree2Action::kFullPreviewB4)
                                                                    : static_cast<std::uint8_t>(LazyTree2Action::kRootOnlyB2))
                                       : static_cast<std::uint8_t>(LazyTree2Action::kAbstainB1);
        }
    }
    if (const auto ac_it = obj.find("actions"); ac_it != obj.end() && ac_it->second.kind != ReceiptJsonValue::Kind::Null) {
        if (ac_it->second.kind != ReceiptJsonValue::Kind::Array || ac_it->second.arr_val.size() != 2u) {
            err_out = "tree2_lazy_pregate 'actions' must be a 2x66 array";
            return false;
        }
        for (std::size_t m = 0u; m < 2u; ++m) {
            const auto& row = ac_it->second.arr_val[m];
            if (row.kind != ReceiptJsonValue::Kind::Array || row.arr_val.size() != kCplmTree2LazyPreGateSlots) {
                err_out = "tree2_lazy_pregate 'actions' row must have length 66";
                return false;
            }
            for (std::size_t s = 0u; s < kCplmTree2LazyPreGateSlots; ++s) {
                const auto& e = row.arr_val[s];
                if (e.kind != ReceiptJsonValue::Kind::Number || !e.is_int_token ||
                    e.num_val < 0.0 || e.num_val > 2.0 ||
                    static_cast<std::uint8_t>(e.num_val) != parsed.actions[m][s]) {
                    err_out = "tree2_lazy_pregate 'actions' disagrees with survival table and thresholds";
                    return false;
                }
            }
        }
    }
    if (const auto gf_it = obj.find("greedy_fixed_budget"); gf_it != obj.end()) {
        if (gf_it->second.kind != ReceiptJsonValue::Kind::Number || !gf_it->second.is_int_token ||
            gf_it->second.num_val < 1.0 || gf_it->second.num_val > 4.0) {
            err_out = "tree2_lazy_pregate 'greedy_fixed_budget' must be integer in [1, 4]";
            return false;
        }
        parsed.greedy_fixed_budget = static_cast<int>(gf_it->second.num_val);
    }
    if (const auto gd_it = obj.find("greedy_dynamic_opt_in"); gd_it != obj.end()) {
        if (gd_it->second.kind != ReceiptJsonValue::Kind::Bool) {
            err_out = "tree2_lazy_pregate 'greedy_dynamic_opt_in' must be bool";
            return false;
        }
        parsed.greedy_dynamic_opt_in = gd_it->second.bool_val;
    }
    if (const auto ts_it = obj.find("target_schema");
        ts_it != obj.end() && ts_it->second.kind != ReceiptJsonValue::Kind::Null) {
        if (ts_it->second.kind != ReceiptJsonValue::Kind::String || ts_it->second.str_val.empty()) {
            err_out = "tree2_lazy_pregate 'target_schema' must be a non-empty string";
            return false;
        }
    }
    if (!outer_sha.empty()) {
        std::string canonical_lp;
        canonical_lp.reserve(2048u);
        SerializeCanonicalReceiptJson(*doc_val, canonical_lp);
        const auto actual_env_sha = Ocsr14Sha256(
            reinterpret_cast<const std::uint8_t*>(canonical_lp.data()), canonical_lp.size());
        if (Ocsr14BytesToHex(actual_env_sha.data(), actual_env_sha.size()) != outer_sha) {
            err_out = "receipt JSON 'tree2_lazy_pregate_sha256' does not match canonical SHA-256 of 'tree2_lazy_pregate'";
            return false;
        }
    }
    parsed.enabled = true;
    parsed.payload_sha256 = psha_it->second.str_val;
    parsed.sha256 = std::move(outer_sha);
    out_gate = std::move(parsed);
    return true;
}

void CplmHead::BindDeclarationKeywordVocab(std::span<const std::string_view> vocab_pieces) {
    w_.decl_keyword_token_ids.clear();
    if (!w_.contextual_richgate_12f_decl.enabled) return;
    const auto& kws = w_.contextual_richgate_12f_decl.ring_config.keywords;
    for (std::size_t tid = 0u; tid < vocab_pieces.size(); ++tid) {
        std::string_view piece = vocab_pieces[tid];
        while (!piece.empty() && (piece.front() == ' ' || piece.front() == '\n' ||
                                  piece.front() == '\t' || piece.front() == '\r')) {
            piece.remove_prefix(1u);
        }
        while (!piece.empty() && (piece.back() == ' ' || piece.back() == '\n' ||
                                  piece.back() == '\t' || piece.back() == '\r')) {
            piece.remove_suffix(1u);
        }
        for (const auto& kw : kws) {
            if (piece == kw) {
                w_.decl_keyword_token_ids.push_back(static_cast<std::int32_t>(tid));
                break;
            }
        }
    }
}

void CplmHead::ComputeTree2LazyDeciles(std::int32_t prev_tok,
                                       std::int32_t last_tok,
                                       int& out_uni_code,
                                       int& out_bi_code) const noexcept {
    out_uni_code = 0;
    out_bi_code = 0;
    auto concentration_decile = [](const CplmCsrLexTable& tbl, std::uint32_t beg,
                                   std::uint32_t end) noexcept -> int {
        if (end <= beg) return 0;
        double sum = 0.0;
        double mx = 0.0;
        for (std::uint32_t i = beg; i < end; ++i) {
            const double val = tbl.cnts_is_u16
                                   ? static_cast<double>(tbl.is_mkn_u16
                                                             ? DecodeMknU16(tbl.cnts_u16[i], !tbl.is_bigram)
                                                             : static_cast<float>(tbl.cnts_u16[i]))
                                   : static_cast<double>(tbl.cnts_f32[i]);
            if (std::isfinite(val) && val > 0.0) {
                sum += val;
                if (val > mx) mx = val;
            }
        }
        if (sum <= 0.0 || mx <= 0.0) return 0;
        const double top_p = std::clamp(mx / sum, 0.0, 1.0);
        const int dec = static_cast<int>(std::floor(top_p * 10.0));
        return 1 + std::min(dec, 9);
    };
    auto find_csr_range = [](const CplmCsrLexTable& tbl, bool is_bi,
                             std::int32_t p, std::int32_t cur,
                             std::uint32_t& beg, std::uint32_t& end) noexcept -> bool {
        beg = 0u; end = 0u;
        if (tbl.rows == 0u || cur < 0) return false;
        if (is_bi) {
            if (p < 0) return false;
            if (tbl.compact_u16_vocab) {
                if (static_cast<std::size_t>(p) + 1u >= tbl.prev_offsets.size()) return false;
                const std::uint32_t lo = tbl.prev_offsets[static_cast<std::size_t>(p)];
                const std::uint32_t hi = tbl.prev_offsets[static_cast<std::size_t>(p) + 1u];
                if (lo > hi || hi > tbl.cur_keys_u16.size()) return false;
                const auto it = std::lower_bound(tbl.cur_keys_u16.begin() + lo,
                                                 tbl.cur_keys_u16.begin() + hi,
                                                 static_cast<std::uint16_t>(cur));
                if (it == tbl.cur_keys_u16.begin() + hi || *it != static_cast<std::uint16_t>(cur)) return false;
                const std::size_t row = static_cast<std::size_t>(it - tbl.cur_keys_u16.begin());
                if (row + 1u >= tbl.indptr.size()) return false;
                beg = tbl.indptr[row];
                end = tbl.indptr[row + 1u];
                return true;
            }
            const std::uint64_t key = (static_cast<std::uint64_t>(static_cast<std::uint32_t>(p)) << 32u) |
                                      static_cast<std::uint32_t>(cur);
            const auto it = std::lower_bound(tbl.keys_bi_u64.begin(), tbl.keys_bi_u64.end(), key);
            if (it == tbl.keys_bi_u64.end() || *it != key) return false;
            const std::size_t row = static_cast<std::size_t>(it - tbl.keys_bi_u64.begin());
            if (row + 1u >= tbl.indptr.size()) return false;
            beg = tbl.indptr[row];
            end = tbl.indptr[row + 1u];
            return true;
        }
        if (tbl.compact_u16_vocab) {
            const auto it = std::lower_bound(tbl.keys_uni_u16.begin(), tbl.keys_uni_u16.end(),
                                             static_cast<std::uint16_t>(cur));
            if (it == tbl.keys_uni_u16.end() || *it != static_cast<std::uint16_t>(cur)) return false;
            const std::size_t row = static_cast<std::size_t>(it - tbl.keys_uni_u16.begin());
            if (row + 1u >= tbl.indptr.size()) return false;
            beg = tbl.indptr[row];
            end = tbl.indptr[row + 1u];
            return true;
        }
        const auto it = std::lower_bound(tbl.keys_uni_u32.begin(), tbl.keys_uni_u32.end(),
                                         static_cast<std::uint32_t>(cur));
        if (it == tbl.keys_uni_u32.end() || *it != static_cast<std::uint32_t>(cur)) return false;
        const std::size_t row = static_cast<std::size_t>(it - tbl.keys_uni_u32.begin());
        if (row + 1u >= tbl.indptr.size()) return false;
        beg = tbl.indptr[row];
        end = tbl.indptr[row + 1u];
        return true;
    };

    if (last_tok < 0 || last_tok >= 32768) return;
    std::uint32_t ub = 0u, ue = 0u;
    out_uni_code = find_csr_range(w_.lex_uni_csr, false, -1, last_tok, ub, ue)
                       ? concentration_decile(w_.lex_uni_csr, ub, ue)
                       : 0;
    if (prev_tok < 0 || prev_tok >= 32768) return;
    std::uint32_t bb = 0u, be = 0u;
    out_bi_code = find_csr_range(w_.lex_bi_csr, true, prev_tok, last_tok, bb, be)
                      ? concentration_decile(w_.lex_bi_csr, bb, be)
                      : 0;
}

std::size_t CplmHead::ComputeTree2LazyBucket(std::int32_t prev_tok,
                                             std::int32_t last_tok,
                                             bool repeated_in_tile) const noexcept {
    int uni_code = 0;
    int bi_code = 0;
    ComputeTree2LazyDeciles(prev_tok, last_tok, uni_code, bi_code);
    if (last_tok < 0 || last_tok >= 32768) return 0u;
    if (prev_tok < 0 || prev_tok >= 32768) return static_cast<std::size_t>(uni_code);
    const std::size_t base = (bi_code != 0) ? (static_cast<std::size_t>(bi_code) + 11u)
                                            : static_cast<std::size_t>(uni_code);
    return base + (repeated_in_tile ? 44u : 22u);
}

namespace detail {
bool ParseScientificDoubleWithLocale(
    const char* cstr,
    std::size_t tok_len,
    bool is_neg,
    bool exp_is_negative,
    void* locale_handle,
    double& out,
    std::string& err) {
    if (cstr == nullptr || tok_len == 0u) {
        err = "non-finite or out-of-range number in receipt JSON";
        return false;
    }
    errno = 0;
    char* endp = nullptr;
#if defined(_WIN32)
    if (locale_handle == nullptr) {
        err = "C numeric locale unavailable in receipt JSON";
        return false;
    }
    const double sval = _strtod_l(cstr, &endp, static_cast<_locale_t>(locale_handle));
#else
    if (locale_handle == nullptr) {
        err = "C numeric locale unavailable in receipt JSON";
        return false;
    }
    const double sval = strtod_l(cstr, &endp, static_cast<locale_t>(locale_handle));
#endif
    if (endp == cstr + tok_len && std::isfinite(sval) &&
        (sval != 0.0 || exp_is_negative)) {
        out = (sval == 0.0 && is_neg) ? -0.0 : sval;
        return true;
    }
    err = "non-finite or out-of-range number in receipt JSON";
    return false;
}

bool ParseTree2DraftGateWithCanonicalSha(
    std::string_view json_text,
    Tree2DraftGate& out_gate,
    std::string& out_canonical_sha,
    std::string& err_out) {
    out_gate = Tree2DraftGate{};
    out_canonical_sha.clear();
    err_out.clear();
    if (json_text.empty()) {
        err_out = "receipt JSON is empty";
        return false;
    }
    ReceiptJsonValue root;
    StrictReceiptJsonParser parser(json_text.data(), json_text.size());
    if (!parser.Parse(root, err_out)) {
        return false;
    }
    if (root.kind != ReceiptJsonValue::Kind::Object) {
        err_out = "receipt JSON root must be an object";
        return false;
    }
    if (!ParseTree2DraftGateFromReceiptJson(json_text, out_gate, err_out)) {
        return false;
    }
    if (out_gate.enabled) {
        const auto it = root.obj_val.find("tree2_draft_gate");
        if (it != root.obj_val.end() && it->second.kind == ReceiptJsonValue::Kind::Object) {
            std::string canonical_t2;
            canonical_t2.reserve(1024u);
            SerializeCanonicalReceiptJson(it->second, canonical_t2);
            const auto digest = Ocsr14Sha256(
                reinterpret_cast<const std::uint8_t*>(canonical_t2.data()), canonical_t2.size());
            out_canonical_sha = Ocsr14BytesToHex(digest.data(), digest.size());
        }
    }
    return true;
}
}  // namespace detail

bool ParseTree2DraftGateFromReceiptJson(
    std::string_view json_text,
    Tree2DraftGate& out_gate,
    std::string& err_out) {
    out_gate = Tree2DraftGate{};
    err_out.clear();
    if (json_text.empty()) {
        err_out = "receipt JSON is empty";
        return false;
    }
    ReceiptJsonValue root;
    StrictReceiptJsonParser parser(json_text.data(), json_text.size());
    if (!parser.Parse(root, err_out)) {
        return false;
    }
    if (root.kind != ReceiptJsonValue::Kind::Object) {
        err_out = "receipt JSON root must be an object";
        return false;
    }
    std::string validated_sha256;
    if (const auto sha_it = root.obj_val.find("tree2_draft_sha256"); sha_it != root.obj_val.end()) {
        if (sha_it->second.kind != ReceiptJsonValue::Kind::String) {
            err_out = "receipt JSON 'tree2_draft_sha256' must be a 64-hex string";
            return false;
        }
        std::array<std::uint8_t, 32> digest{};
        if (!Ocsr14ParseHexSha256(sha_it->second.str_val, digest)) {
            err_out = "receipt JSON 'tree2_draft_sha256' must be 64 hex chars";
            return false;
        }
        validated_sha256 = Ocsr14BytesToHex(digest.data(), digest.size());
    }
    const auto it = root.obj_val.find("tree2_draft_gate");
    if (it == root.obj_val.end() || it->second.kind == ReceiptJsonValue::Kind::Null) {
        if (!validated_sha256.empty()) {
            err_out = "receipt JSON 'tree2_draft_sha256' requires an active 'tree2_draft_gate' object";
            return false;
        }
        return true;  // Absent => disabled.
    }
    if (it->second.kind != ReceiptJsonValue::Kind::Object) {
        err_out = "tree2_draft_gate must be a JSON object";
        return false;
    }
    const auto& obj = it->second.obj_val;
    const auto sv_it = obj.find("schema_version");
    if (sv_it == obj.end() || sv_it->second.kind != ReceiptJsonValue::Kind::String ||
        sv_it->second.str_val != kCplmTree2DraftGateSchema) {
        err_out = "tree2_draft_gate requires schema_version=='cplm_tree2_draft_gate_2x16_v1'";
        return false;
    }
    const auto pb_it = obj.find("param_bytes");
    if (pb_it == obj.end() || pb_it->second.kind != ReceiptJsonValue::Kind::Number ||
        !pb_it->second.is_int_token ||
        pb_it->second.num_val != static_cast<double>(kCplmTree2DraftGateBytes)) {
        err_out = "tree2_draft_gate requires integer 'param_bytes' == 128";
        return false;
    }
    // Seam 1: reject unknown `target_schema` values (must belong to the closed CPLM schema set).
    if (const auto ts_it = obj.find("target_schema"); ts_it != obj.end()) {
        if (ts_it->second.kind != ReceiptJsonValue::Kind::String ||
            !IsKnownTree2TargetSchema(ts_it->second.str_val)) {
            err_out = "tree2_draft_gate has unknown or invalid 'target_schema'";
            return false;
        }
    }
    // Seam 1: producer activation envelopes MUST carry outer `tree2_draft_sha256`.
    if (IsProducerActivationEnvelope(root.obj_val) && validated_sha256.empty()) {
        err_out = "orrery_cplm_lex_activation_v1 with active 'tree2_draft_gate' requires outer 'tree2_draft_sha256'";
        return false;
    }
    auto check_pair_str = [](const ReceiptJsonValue& v) noexcept -> bool {
        return v.kind == ReceiptJsonValue::Kind::Array &&
               v.arr_val.size() == kCplmTree2DraftGateHeads &&
               v.arr_val[0].kind == ReceiptJsonValue::Kind::String &&
               v.arr_val[0].str_val == "pointer" &&
               v.arr_val[1].kind == ReceiptJsonValue::Kind::String &&
               v.arr_val[1].str_val == "lexical";
    };
    const auto eo_it = obj.find("expert_order");
    const auto hd_it = obj.find("heads");
    if (eo_it == obj.end() || !check_pair_str(eo_it->second)) {
        err_out = "tree2_draft_gate requires 'expert_order' == [\"pointer\", \"lexical\"]";
        return false;
    }
    if (hd_it != obj.end() && !check_pair_str(hd_it->second)) {
        err_out = "tree2_draft_gate optional alias 'heads' must be [\"pointer\", \"lexical\"]";
        return false;
    }
    static constexpr std::array<std::string_view, kCplmTree2DraftGateFeatures> kCanonicalFeatures = {
        "bias", "length/32", "distinct_successors/32", "ind_hit",
        "ind_fraction", "ptr_top", "ptr_next", "lex_hit",
        "lex_top", "lex_next", "bi_hit", "skip_hit",
        "log1p_bi", "log1p_skip_half", "log(.001+ptr_top)", "log(.001+lex_top)",
    };
    const auto fn_it = obj.find("feature_names");
    if (fn_it == obj.end() || fn_it->second.kind != ReceiptJsonValue::Kind::Array ||
        fn_it->second.arr_val.size() != kCplmTree2DraftGateFeatures) {
        err_out = "tree2_draft_gate requires 'feature_names' of length 16";
        return false;
    }
    for (std::size_t i = 0u; i < kCplmTree2DraftGateFeatures; ++i) {
        const auto& elem = fn_it->second.arr_val[i];
        if (elem.kind != ReceiptJsonValue::Kind::String || elem.str_val != kCanonicalFeatures[i]) {
            err_out = "tree2_draft_gate 'feature_names' does not match canonical lane04 ordering at index " +
                      std::to_string(i);
            return false;
        }
    }
    auto parse_2x16 = [&](const ReceiptJsonValue& val,
                          const char* label,
                          std::array<std::array<float, kCplmTree2DraftGateFeatures>, kCplmTree2DraftGateHeads>& dst)
        -> bool {
        if (val.kind != ReceiptJsonValue::Kind::Array || val.arr_val.size() != kCplmTree2DraftGateHeads) {
            err_out = std::string("tree2_draft_gate '") + label + "' must be a 2x16 float32 array";
            return false;
        }
        for (std::size_t h = 0u; h < kCplmTree2DraftGateHeads; ++h) {
            const auto& row = val.arr_val[h];
            if (row.kind != ReceiptJsonValue::Kind::Array ||
                row.arr_val.size() != kCplmTree2DraftGateFeatures) {
                err_out = std::string("tree2_draft_gate '") + label + "' rows must each have length 16";
                return false;
            }
            for (std::size_t j = 0u; j < kCplmTree2DraftGateFeatures; ++j) {
                const auto& elem = row.arr_val[j];
                if (elem.kind != ReceiptJsonValue::Kind::Number || !std::isfinite(elem.num_val)) {
                    err_out = std::string("tree2_draft_gate '") + label +
                              "' contains non-finite or non-numeric element";
                    return false;
                }
                const float f = static_cast<float>(elem.num_val);
                if (!std::isfinite(f)) {
                    err_out = std::string("tree2_draft_gate '") + label + "' overflows float32";
                    return false;
                }
                dst[h][j] = f;
            }
        }
        return true;
    };

    const auto wf_it = obj.find("weights_f32");
    const auto wa_it = obj.find("weights");
    if (wf_it == obj.end() && wa_it == obj.end()) {
        err_out = "tree2_draft_gate requires 'weights_f32' (or legacy 'weights') 2x16 float32 array";
        return false;
    }
    Tree2DraftGate parsed;
    if (wf_it != obj.end()) {
        if (!parse_2x16(wf_it->second, "weights_f32", parsed.weights)) return false;
        if (wa_it != obj.end()) {
            decltype(parsed.weights) alias{};
            if (!parse_2x16(wa_it->second, "weights", alias)) return false;
            for (std::size_t h = 0u; h < kCplmTree2DraftGateHeads; ++h) {
                for (std::size_t j = 0u; j < kCplmTree2DraftGateFeatures; ++j) {
                    if (std::bit_cast<std::uint32_t>(parsed.weights[h][j]) !=
                        std::bit_cast<std::uint32_t>(alias[h][j])) {
                        err_out = "tree2_draft_gate 'weights_f32' and 'weights' disagree";
                        return false;
                    }
                }
            }
        }
    } else {
        if (!parse_2x16(wa_it->second, "weights", parsed.weights)) return false;
    }

    const auto b64_it = obj.find("payload_b64");
    const auto psha_it = obj.find("payload_sha256");
    const bool has_b64 = (b64_it != obj.end());
    const bool has_psha = (psha_it != obj.end());
    if (has_b64 != has_psha) {
        err_out = "tree2_draft_gate 'payload_b64' and 'payload_sha256' must be provided together";
        return false;
    }
    if (!validated_sha256.empty() && !has_b64) {
        err_out = "receipt JSON 'tree2_draft_sha256' requires cryptographic 'payload_b64' + 'payload_sha256'";
        return false;
    }
    if (has_b64) {
        if (b64_it->second.kind != ReceiptJsonValue::Kind::String ||
            psha_it->second.kind != ReceiptJsonValue::Kind::String) {
            err_out = "tree2_draft_gate 'payload_b64' and 'payload_sha256' must be strings";
            return false;
        }
        std::array<std::uint8_t, 32> expected_sha{};
        if (!Ocsr14ParseHexSha256(psha_it->second.str_val, expected_sha) ||
            psha_it->second.str_val != Ocsr14BytesToHex(expected_sha.data(), expected_sha.size())) {
            err_out = "tree2_draft_gate 'payload_sha256' must be lowercase 64-hex";
            return false;
        }
        std::vector<std::uint8_t> raw_payload;
        if (!DecodeCanonicalBase64(b64_it->second.str_val, raw_payload) ||
            raw_payload.size() != kCplmTree2DraftGateBytes) {
            err_out = "tree2_draft_gate 'payload_b64' must decode canonically to 128 bytes";
            return false;
        }
        const auto actual_sha = Ocsr14Sha256(raw_payload.data(), raw_payload.size());
        if (actual_sha != expected_sha) {
            err_out = "tree2_draft_gate 'payload_sha256' digest mismatch";
            return false;
        }
        for (std::size_t h = 0u; h < kCplmTree2DraftGateHeads; ++h) {
            for (std::size_t j = 0u; j < kCplmTree2DraftGateFeatures; ++j) {
                const std::size_t off = (h * kCplmTree2DraftGateFeatures + j) * sizeof(float);
                std::uint32_t bits =
                    static_cast<std::uint32_t>(raw_payload[off]) |
                    (static_cast<std::uint32_t>(raw_payload[off + 1u]) << 8u) |
                    (static_cast<std::uint32_t>(raw_payload[off + 2u]) << 16u) |
                    (static_cast<std::uint32_t>(raw_payload[off + 3u]) << 24u);
                const float unpacked = std::bit_cast<float>(bits);
                if (!std::isfinite(unpacked) ||
                    std::bit_cast<std::uint32_t>(parsed.weights[h][j]) != bits) {
                    err_out = "tree2_draft_gate 'weights_f32' does not match unpacked 'payload_b64'";
                    return false;
                }
            }
        }
    }

    if (!validated_sha256.empty()) {
        std::string canonical_t2;
        canonical_t2.reserve(1024u);
        SerializeCanonicalReceiptJson(it->second, canonical_t2);
        const auto actual_env_sha = Ocsr14Sha256(
            reinterpret_cast<const std::uint8_t*>(canonical_t2.data()), canonical_t2.size());
        if (Ocsr14BytesToHex(actual_env_sha.data(), actual_env_sha.size()) != validated_sha256) {
            err_out = "receipt JSON 'tree2_draft_sha256' does not match canonical SHA-256 of 'tree2_draft_gate'";
            return false;
        }
    }

    parsed.enabled = true;
    parsed.sha256 = std::move(validated_sha256);
    out_gate = std::move(parsed);
    return true;
}

bool ParseTree2BudgetControllerFromReceiptJson(
    std::string_view json_text,
    Tree2BudgetController& out_ctrl,
    std::string& err_out) {
    out_ctrl = Tree2BudgetController{};
    err_out.clear();
    if (json_text.empty()) {
        err_out = "receipt JSON is empty";
        return false;
    }
    ReceiptJsonValue root;
    StrictReceiptJsonParser parser(json_text.data(), json_text.size());
    if (!parser.Parse(root, err_out)) {
        return false;
    }
    if (root.kind != ReceiptJsonValue::Kind::Object) {
        err_out = "receipt JSON root must be an object";
        return false;
    }
    std::string validated_sha256;
    if (const auto sha_it = root.obj_val.find("tree2_budget_sha256"); sha_it != root.obj_val.end()) {
        if (sha_it->second.kind != ReceiptJsonValue::Kind::String) {
            err_out = "receipt JSON 'tree2_budget_sha256' must be a 64-hex string";
            return false;
        }
        std::array<std::uint8_t, 32> digest{};
        if (!Ocsr14ParseHexSha256(sha_it->second.str_val, digest)) {
            err_out = "receipt JSON 'tree2_budget_sha256' must be 64 hex chars";
            return false;
        }
        validated_sha256 = Ocsr14BytesToHex(digest.data(), digest.size());
    }
    const auto it_pref = root.obj_val.find("cplm_tree2_budget_controller");
    const auto it_alias = root.obj_val.find("tree2_budget_controller");
    const bool has_pref = (it_pref != root.obj_val.end() && it_pref->second.kind != ReceiptJsonValue::Kind::Null);
    const bool has_alias = (it_alias != root.obj_val.end() && it_alias->second.kind != ReceiptJsonValue::Kind::Null);
    if (it_pref != root.obj_val.end() && it_alias != root.obj_val.end()) {
        err_out = "receipt JSON must not specify both 'cplm_tree2_budget_controller' and 'tree2_budget_controller'";
        return false;
    }
    const auto it = has_pref ? it_pref : (has_alias ? it_alias : root.obj_val.end());
    if (it == root.obj_val.end()) {
        if (!validated_sha256.empty()) {
            err_out = "receipt JSON 'tree2_budget_sha256' requires an active budget controller object";
            return false;
        }
        return true;  // Absent or null => disabled.
    }
    if (it->second.kind != ReceiptJsonValue::Kind::Object) {
        err_out = "budget controller entry must be a JSON object";
        return false;
    }
    // Inside a producer activation envelope, outer `tree2_budget_sha256` is mandatory.
    if (IsProducerActivationEnvelope(root.obj_val) && validated_sha256.empty()) {
        err_out = "orrery_cplm_lex_activation_v1 with active budget controller requires outer 'tree2_budget_sha256'";
        return false;
    }
    const auto& obj = it->second.obj_val;
    const auto sv_it = obj.find("schema_version");
    const auto sc_it = obj.find("schema");
    const ReceiptJsonValue* schema_val = (sv_it != obj.end()) ? &sv_it->second
                                       : (sc_it != obj.end()) ? &sc_it->second
                                                              : nullptr;
    if (sv_it != obj.end() && sc_it != obj.end()) {
        if (sv_it->second.kind != ReceiptJsonValue::Kind::String ||
            sc_it->second.kind != ReceiptJsonValue::Kind::String ||
            sv_it->second.str_val != sc_it->second.str_val) {
            err_out = "cplm_tree2_budget_controller 'schema_version' and 'schema' disagree";
            return false;
        }
    }
    if (schema_val == nullptr || schema_val->kind != ReceiptJsonValue::Kind::String ||
        schema_val->str_val != kCplmTree2BudgetControllerSchema) {
        err_out = "cplm_tree2_budget_controller requires schema=='cplm_tree2_budget_controller_v1'";
        return false;
    }
    const auto pb_it = obj.find("param_bytes");
    if (pb_it == obj.end() || pb_it->second.kind != ReceiptJsonValue::Kind::Number ||
        !pb_it->second.is_int_token ||
        pb_it->second.num_val != static_cast<double>(kCplmTree2BudgetControllerBytes)) {
        err_out = "cplm_tree2_budget_controller requires integer 'param_bytes' == 96";
        return false;
    }
    const auto b64_it = obj.find("payload_b64");
    const auto psha_it = obj.find("payload_sha256");
    if (b64_it == obj.end() || psha_it == obj.end() ||
        b64_it->second.kind != ReceiptJsonValue::Kind::String ||
        psha_it->second.kind != ReceiptJsonValue::Kind::String) {
        err_out = "cplm_tree2_budget_controller requires string 'payload_b64' and 'payload_sha256'";
        return false;
    }
    std::array<std::uint8_t, 32> expected_psha{};
    if (!Ocsr14ParseHexSha256(psha_it->second.str_val, expected_psha) ||
        psha_it->second.str_val != Ocsr14BytesToHex(expected_psha.data(), expected_psha.size())) {
        err_out = "cplm_tree2_budget_controller 'payload_sha256' must be lowercase 64-hex";
        return false;
    }
    std::vector<std::uint8_t> raw_payload;
    if (!DecodeCanonicalBase64(b64_it->second.str_val, raw_payload) ||
        raw_payload.size() != kCplmTree2BudgetControllerBytes) {
        err_out = "cplm_tree2_budget_controller 'payload_b64' must decode canonically to 96 bytes";
        return false;
    }
    const auto actual_psha = Ocsr14Sha256(raw_payload.data(), raw_payload.size());
    if (actual_psha != expected_psha) {
        err_out = "cplm_tree2_budget_controller 'payload_sha256' digest mismatch";
        return false;
    }
    Tree2BudgetController parsed;
    for (std::size_t i = 0u; i < kCplmTree2BudgetControllerWeights; ++i) {
        const std::size_t off = i * sizeof(float);
        const std::uint32_t bits =
            static_cast<std::uint32_t>(raw_payload[off]) |
            (static_cast<std::uint32_t>(raw_payload[off + 1u]) << 8u) |
            (static_cast<std::uint32_t>(raw_payload[off + 2u]) << 16u) |
            (static_cast<std::uint32_t>(raw_payload[off + 3u]) << 24u);
        const float v = std::bit_cast<float>(bits);
        if (!std::isfinite(v)) {
            err_out = "cplm_tree2_budget_controller payload contains non-finite float32 weight";
            return false;
        }
        parsed.weights[i] = v;
    }
    // Optional `weights_f32` mirror accepts Orrery's 2x12 nested array or flat-24,
    // and must match the decoded 96 B payload bitwise.
    if (const auto wf_it = obj.find("weights_f32"); wf_it != obj.end()) {
        std::array<float, kCplmTree2BudgetControllerWeights> listed{};
        if (wf_it->second.kind != ReceiptJsonValue::Kind::Array) {
            err_out = "cplm_tree2_budget_controller 'weights_f32' must be a 2x12 or flat-24 array";
            return false;
        }
        const auto& outer = wf_it->second.arr_val;
        if (outer.size() == 2u &&
            outer[0].kind == ReceiptJsonValue::Kind::Array &&
            outer[1].kind == ReceiptJsonValue::Kind::Array) {
            if (outer[0].arr_val.size() != 12u || outer[1].arr_val.size() != 12u) {
                err_out = "cplm_tree2_budget_controller 'weights_f32' nested rows must each have length 12";
                return false;
            }
            for (std::size_t row = 0u; row < 2u; ++row) {
                for (std::size_t col = 0u; col < 12u; ++col) {
                    const auto& elem = outer[row].arr_val[col];
                    if (elem.kind != ReceiptJsonValue::Kind::Number || !std::isfinite(elem.num_val)) {
                        err_out = "cplm_tree2_budget_controller 'weights_f32' contains non-finite or non-numeric element";
                        return false;
                    }
                    const float f = static_cast<float>(elem.num_val);
                    if (!std::isfinite(f)) {
                        err_out = "cplm_tree2_budget_controller 'weights_f32' overflows float32";
                        return false;
                    }
                    listed[row * 12u + col] = f;
                }
            }
        } else if (!ExtractFiniteFloatArray(obj, "weights_f32", /*require_positive=*/false, listed, err_out,
                                            "cplm_tree2_budget_controller")) {
            return false;
        }
        for (std::size_t i = 0u; i < kCplmTree2BudgetControllerWeights; ++i) {
            if (std::bit_cast<std::uint32_t>(listed[i]) !=
                std::bit_cast<std::uint32_t>(parsed.weights[i])) {
                err_out = "cplm_tree2_budget_controller 'weights_f32' disagrees with 'payload_b64'";
                return false;
            }
        }
    }
    // Require strictly positive finite B1..B4 price profile.
    const auto pp_it = obj.find("price_profile");
    const auto pr_it = obj.find("prices");
    const ReceiptJsonValue* price_val = (pp_it != obj.end()) ? &pp_it->second
                                      : (pr_it != obj.end()) ? &pr_it->second
                                                             : nullptr;
    if (price_val == nullptr) {
        err_out = "cplm_tree2_budget_controller requires positive B1..B4 'price_profile' or 'prices'";
        return false;
    }
    if (price_val->kind == ReceiptJsonValue::Kind::Array) {
        if (price_val->arr_val.size() != 4u) {
            err_out = "cplm_tree2_budget_controller price profile array must have length 4";
            return false;
        }
        double p4[4]{};
        for (std::size_t i = 0u; i < 4u; ++i) {
            const auto& e = price_val->arr_val[i];
            if (e.kind != ReceiptJsonValue::Kind::Number || !std::isfinite(e.num_val) || !(e.num_val > 0.0)) {
                err_out = "cplm_tree2_budget_controller price profile values must be strictly positive finite numbers";
                return false;
            }
            p4[i] = e.num_val;
        }
        parsed.prices = {p4[0], p4[1], p4[2], p4[3]};
    } else if (price_val->kind == ReceiptJsonValue::Kind::Object) {
        const char* lkeys[4] = {"b1", "b2", "b3", "b4"};
        const char* ukeys[4] = {"B1", "B2", "B3", "B4"};
        const bool has_lower = price_val->obj_val.find("b1") != price_val->obj_val.end();
        const bool has_upper = price_val->obj_val.find("B1") != price_val->obj_val.end();
        if (price_val->obj_val.size() != 4u || (has_lower == has_upper)) {
            err_out = "cplm_tree2_budget_controller price profile object must contain exactly {b1,b2,b3,b4} or {B1,B2,B3,B4}";
            return false;
        }
        const char* const* keys = has_lower ? lkeys : ukeys;
        double p4[4]{};
        for (std::size_t i = 0u; i < 4u; ++i) {
            const auto kit = price_val->obj_val.find(keys[i]);
            if (kit == price_val->obj_val.end() ||
                kit->second.kind != ReceiptJsonValue::Kind::Number ||
                !std::isfinite(kit->second.num_val) || !(kit->second.num_val > 0.0)) {
                err_out = std::string("cplm_tree2_budget_controller price profile missing positive '") + keys[i] + "'";
                return false;
            }
            p4[i] = kit->second.num_val;
        }
        parsed.prices = {p4[0], p4[1], p4[2], p4[3]};
    } else {
        err_out = "cplm_tree2_budget_controller 'price_profile' must be an object or 4-element array";
        return false;
    }
    const auto dg_legacy_it = obj.find("dynamic_greedy");
    const auto dg_opt_in_it = obj.find("greedy_dynamic_opt_in");
    bool has_dg_legacy = false;
    bool dg_legacy = false;
    if (dg_legacy_it != obj.end()) {
        if (dg_legacy_it->second.kind != ReceiptJsonValue::Kind::Bool) {
            err_out = "cplm_tree2_budget_controller 'dynamic_greedy' must be boolean";
            return false;
        }
        has_dg_legacy = true;
        dg_legacy = dg_legacy_it->second.bool_val;
    }
    bool has_dg_opt_in = false;
    bool dg_opt_in = false;
    if (dg_opt_in_it != obj.end()) {
        if (dg_opt_in_it->second.kind != ReceiptJsonValue::Kind::Bool) {
            err_out = "cplm_tree2_budget_controller 'greedy_dynamic_opt_in' must be boolean";
            return false;
        }
        has_dg_opt_in = true;
        dg_opt_in = dg_opt_in_it->second.bool_val;
    }
    if (has_dg_legacy && has_dg_opt_in && dg_legacy != dg_opt_in) {
        err_out = "cplm_tree2_budget_controller 'greedy_dynamic_opt_in' and 'dynamic_greedy' disagree";
        return false;
    }
    if (has_dg_opt_in) {
        parsed.dynamic_greedy = dg_opt_in;
    } else if (has_dg_legacy) {
        parsed.dynamic_greedy = dg_legacy;
    }
    if (const auto gf_it = obj.find("greedy_fixed_budget"); gf_it != obj.end()) {
        if (gf_it->second.kind != ReceiptJsonValue::Kind::Number ||
            !gf_it->second.is_int_token || !std::isfinite(gf_it->second.num_val) ||
            gf_it->second.num_val < 1.0 || gf_it->second.num_val > 4.0 ||
            std::floor(gf_it->second.num_val) != gf_it->second.num_val) {
            err_out = "cplm_tree2_budget_controller 'greedy_fixed_budget' must be an integer in [1, 4]";
            return false;
        }
        parsed.greedy_fixed_budget = static_cast<int>(gf_it->second.num_val);
    }
    if (!validated_sha256.empty()) {
        std::string canonical_bc;
        canonical_bc.reserve(1024u);
        SerializeCanonicalReceiptJson(it->second, canonical_bc);
        const auto actual_env_sha = Ocsr14Sha256(
            reinterpret_cast<const std::uint8_t*>(canonical_bc.data()), canonical_bc.size());
        if (Ocsr14BytesToHex(actual_env_sha.data(), actual_env_sha.size()) != validated_sha256) {
            err_out = "receipt JSON 'tree2_budget_sha256' does not match canonical SHA-256 of 'cplm_tree2_budget_controller'";
            return false;
        }
    }
    parsed.enabled = true;
    parsed.payload_sha256 = psha_it->second.str_val;
    parsed.sha256 = std::move(validated_sha256);
    out_ctrl = std::move(parsed);
    return true;
}

int SelectTree2SpeculativeBudget(
    const Tree2BudgetController& ctrl,
    const Tree2BudgetFeatures& feats,
    float temperature,
    int remaining_max_tokens,
    int context_room,
    int kv_room,
    int scratch_seqs,
    double preview_overhead_ratio) noexcept {
    int max_b = 4;
    max_b = std::min(max_b, std::max(1, remaining_max_tokens));
    max_b = std::min(max_b, std::max(1, context_room));
    max_b = std::min(max_b, std::max(1, kv_room));
    if (scratch_seqs <= 0) {
        max_b = std::min(max_b, 2);
    }
    if (!ctrl.enabled || !ctrl.prices.valid() || !std::isfinite(temperature) || temperature < 0.0F) {
        return max_b;
    }
    if (temperature <= 0.0F && !ctrl.dynamic_greedy) {
        const int fixed_b = std::clamp(ctrl.greedy_fixed_budget, 1, 4);
        return std::min(fixed_b, max_b);
    }
    if (!feats.has_primary) {
        return 1;
    }
    const std::size_t base = (temperature <= 0.0F) ? 0u : 12u;
    auto sigmoid = [](double z) noexcept -> double {
        if (!std::isfinite(z)) return std::isnan(z) ? 0.0 : (z > 0.0 ? 1.0 : 0.0);
        const double zc = std::clamp(z, -30.0, 30.0);
        return 1.0 / (1.0 + std::exp(-zc));
    };
    const double ptr_top_feat = feats.has_split_primary_scores
                                    ? feats.pointer_top_if_primary
                                    : (feats.routed_lexical_primary ? 0.0 : feats.primary_top_score);
    const double lex_top_feat = feats.has_split_primary_scores
                                    ? feats.lex_top_if_primary
                                    : (feats.routed_lexical_primary ? feats.primary_top_score : 0.0);
    // Ordered vector matching Orrery `TREE2_BUDGET_PRIMARY_FEATURES`.
    const double x_prim[kCplmTree2BudgetPrimaryFeatures] = {
        1.0,
        feats.pointer_match_prob,
        feats.lexical_match_prob,
        ptr_top_feat,
        lex_top_feat,
        feats.lex_top2_mass,
        feats.entropy_top1_top2_rem,
        feats.suffix_len_over_sqrt_lag,
        feats.decl_cue,
    };
    const double x_child[kCplmTree2BudgetPrimaryFeatures] = {
        1.0,
        feats.has_child_features ? feats.child_pointer_match_prob : feats.pointer_match_prob,
        feats.has_child_features ? feats.child_lexical_match_prob : feats.lexical_match_prob,
        feats.has_child_features ? feats.child_pointer_top_if_primary : ptr_top_feat,
        feats.has_child_features ? feats.child_lex_top_if_primary : lex_top_feat,
        feats.has_child_features ? feats.child_lex_top2_mass : feats.lex_top2_mass,
        feats.has_child_features ? feats.child_entropy_top1_top2_rem : feats.entropy_top1_top2_rem,
        feats.has_child_features ? feats.child_suffix_len_over_sqrt_lag : feats.suffix_len_over_sqrt_lag,
        feats.has_child_features ? feats.child_decl_cue : feats.decl_cue,
    };
    double zp = 0.0;
    double zc = 0.0;
    for (std::size_t j = 0u; j < kCplmTree2BudgetPrimaryFeatures; ++j) {
        const double w = static_cast<double>(ctrl.weights[base + j]);
        if (!std::isfinite(w)) return 1;
        zp += w * (std::isfinite(x_prim[j]) ? x_prim[j] : 0.0);
        zc += w * (std::isfinite(x_child[j]) ? x_child[j] : 0.0);
    }
    const double a = std::clamp(sigmoid(zp), 0.0, 1.0);
    const double c = feats.has_child ? std::clamp(sigmoid(zc), 0.0, 1.0) : 0.0;
    double zs = static_cast<double>(ctrl.weights[base + 9u]) +
                static_cast<double>(ctrl.weights[base + 10u]) * (std::isfinite(feats.secondary_conf) ? feats.secondary_conf : 0.0) +
                static_cast<double>(ctrl.weights[base + 11u]) * (std::isfinite(feats.other_raw_score) ? feats.other_raw_score : 0.0);
    const double b = feats.has_sibling ? std::clamp(sigmoid(zs), 0.0, 1.0) : 0.0;

    const double overhead = (std::isfinite(preview_overhead_ratio) && preview_overhead_ratio > 0.0)
                                ? preview_overhead_ratio * ctrl.prices.b1
                                : 0.0;
    const double cost[4] = {
        ctrl.prices.b1 + overhead,
        ctrl.prices.b2 + overhead,
        ctrl.prices.b3 + overhead,
        ctrl.prices.b4 + overhead,
    };
    const double expected[4] = {
        1.0,
        1.0 + a,
        1.0 + a + (1.0 - a) * b,
        1.0 + a + (1.0 - a) * b + a * c,
    };
    int best_b = 1;
    double best_score = expected[0] / cost[0];
    for (int cand_b = 2; cand_b <= max_b; ++cand_b) {
        if (cand_b >= 3 && !feats.has_sibling) continue;
        if (cand_b == 4 && !feats.has_child) continue;
        const double score = expected[cand_b - 1] / cost[cand_b - 1];
        if (std::isfinite(score) && score > best_score) {
            best_score = score;
            best_b = cand_b;
        }
    }
    return best_b;
}

bool CplmHead::ProposeTree2RoutedDraft(
    std::span<const std::int32_t> prefix_tokens,
    int max_children,
    std::int32_t eos_token_id,
    std::int32_t sep_token_id,
    Tree2DraftProposal& out_proposal) const noexcept {
    out_proposal = Tree2DraftProposal{};
    if (!w_.tree2_draft_gate.enabled || prefix_tokens.empty()) {
        return false;
    }
    const bool allow_avx2 = UseCplmAvx2();
    const auto is_stop = [eos_token_id, sep_token_id](std::int32_t tok) noexcept -> bool {
        return tok < 0 || (eos_token_id >= 0 && tok == eos_token_id) ||
               (sep_token_id >= 0 && tok == sep_token_id);
    };
    const auto csr_weight = [](const CplmCsrLexTable& tbl, std::uint32_t idx) noexcept -> double {
        if (tbl.cnts_is_u16) {
            const std::uint16_t raw = tbl.cnts_u16[idx];
            return static_cast<double>(tbl.is_mkn_u16 ? DecodeMknU16(raw, !tbl.is_bigram) : static_cast<float>(raw));
        }
        return static_cast<double>(tbl.cnts_f32[idx]);
    };

    struct Pair {
        std::int32_t id[2]{-1, -1};
        double w[2]{0.0, 0.0};
        void add(std::int32_t token, double weight) noexcept {
            if (token < 0 || !(weight > 0.0) || !std::isfinite(weight)) return;
            for (int i = 0; i < 2; ++i) {
                if (weight > w[i] || (weight == w[i] && token < id[i])) {
                    if (i == 0) {
                        id[1] = id[0];
                        w[1] = w[0];
                    }
                    id[i] = token;
                    w[i] = weight;
                    break;
                }
            }
        }
    };
    struct Row {
        std::int32_t token = -1;
        double sym = 0.0;
        double ind = 0.0;
        double lex = 0.0;
    };
    struct State {
        Pair ptr;
        Pair lex;
        double f[kCplmTree2DraftGateFeatures]{};
    };

    auto scan = [&](const std::int32_t* h, int n) noexcept -> State {
        State s;
        constexpr int kMaxRows = 32 + 3 * 32;
        Row buf[kMaxRows];
        int used = 0;
        const std::int32_t last = h[n - 1];
        double sym = 0.0;
        double ind = 0.0;
        for (int j = 1; j < n; ++j) {
            const std::int32_t tok = h[j];
            if (tok < 0) continue;
            int k = 0;
            while (k < used && buf[k].token != tok) ++k;
            if (k == used) {
                if (used >= kMaxRows) continue;
                buf[used++] = Row{tok, 0.0, 0.0, 0.0};
            }
            const double m = 1.0 / std::sqrt(static_cast<double>(n - j));
            sym += m;
            buf[k].sym += m;
            if (h[j - 1] == last) {
                ind += m;
                buf[k].ind += m;
            }
        }
        const int seen = used;
        if (sym > 0.0) {
            for (int k = 0; k < seen; ++k) {
                const Row& r = buf[k];
                const double w_tok = 0.12 * (r.sym / sym) + (ind > 0.0 ? 0.18 * (r.ind / ind) : 0.0);
                s.ptr.add(r.token, w_tok);
            }
        }
        double mass[3]{0.0, 0.0, 0.0};
        double total = 0.0;
        for (int a = 0; a < 3 && a < n; ++a) {
            const CplmCsrLexTable& tbl = (a == 0) ? w_.lex_uni_csr : (a == 1) ? w_.lex_bi_csr : w_.lex_skip_csr;
            if (tbl.empty()) continue;
            const std::int32_t prev_tok = (a == 0) ? -1 : h[n - 1 - a];
            if (last < 0 || (a > 0 && prev_tok < 0)) continue;
            std::size_t row_idx = 0u;
            if (!tbl.find_row(prev_tok, last, row_idx, allow_avx2)) continue;
            const std::uint32_t beg = tbl.indptr[row_idx];
            const std::uint32_t end = tbl.indptr[row_idx + 1u];
            const std::uint32_t capped_end = (end - beg > 32u) ? (beg + 32u) : end;
            for (std::uint32_t j = beg; j < capped_end; ++j) {
                const std::int32_t cid = tbl.compact_u16_vocab
                                             ? static_cast<std::int32_t>(tbl.ids_u16[j])
                                             : static_cast<std::int32_t>(tbl.ids_u32[j]);
                if (cid < 0) continue;
                const double m = csr_weight(tbl, j) * (a == 2 ? 0.5 : 1.0);
                if (!std::isfinite(m) || m <= 0.0) continue;
                int k = 0;
                while (k < used && buf[k].token != cid) ++k;
                if (k < seen) continue;
                if (k == used) {
                    if (used >= kMaxRows) continue;
                    buf[used++] = Row{cid, 0.0, 0.0, 0.0};
                }
                buf[k].lex += m;
                mass[a] += m;
                total += m;
            }
        }
        if (total > 0.0) {
            for (int k = seen; k < used; ++k) {
                s.lex.add(buf[k].token, buf[k].lex / total);
            }
        }
        double* f = s.f;
        f[0] = 1.0;
        f[1] = static_cast<double>(n) / 32.0;
        f[2] = static_cast<double>(seen) / 32.0;
        f[3] = ind > 0.0 ? 1.0 : 0.0;
        f[4] = sym > 0.0 ? (ind / sym) : 0.0;
        f[5] = s.ptr.w[0];
        f[6] = s.ptr.w[1];
        f[7] = total > 0.0 ? 1.0 : 0.0;
        f[8] = s.lex.w[0];
        f[9] = s.lex.w[1];
        f[10] = mass[1] > 0.0 ? 1.0 : 0.0;
        f[11] = mass[2] > 0.0 ? 1.0 : 0.0;
        f[12] = std::log1p(mass[1]);
        f[13] = std::log1p(mass[2]);
        f[14] = std::log(0.001 + f[5]);
        f[15] = std::log(0.001 + f[8]);
        return s;
    };

    auto predict = [&](const State& s, double (&p)[2]) noexcept {
        for (int k = 0; k < 2; ++k) {
            const bool active = (k == 0 ? s.ptr.id[0] : s.lex.id[0]) >= 0;
            if (!active) {
                p[k] = 0.0;
                continue;
            }
            double z = 0.0;
            for (std::size_t j = 0u; j < kCplmTree2DraftGateFeatures; ++j) {
                z += s.f[j] * static_cast<double>(w_.tree2_draft_gate.weights[static_cast<std::size_t>(k)][j]);
            }
            if (!std::isfinite(z)) {
                p[k] = std::isnan(z) ? 0.0 : (z > 0.0 ? 1.0 : 0.0);
            } else {
                p[k] = 1.0 / (1.0 + std::exp(-z));
            }
        }
    };

    std::int32_t win[32];
    const std::size_t take = std::min<std::size_t>(prefix_tokens.size(), 32u);
    const std::size_t start = prefix_tokens.size() - take;
    const int n = static_cast<int>(take);
    for (int i = 0; i < n; ++i) {
        win[i] = prefix_tokens[start + static_cast<std::size_t>(i)];
    }

    auto lex_entropy = [](double x_top1, double y_top2) noexcept -> double {
        const double rest = std::max(0.0, 1.0 - x_top1 - y_top2);
        auto hterm = [](double p) noexcept -> double { return (p > 0.0) ? (-p * std::log(p)) : 0.0; };
        return hterm(x_top1) + hterm(y_top2) + hterm(rest);
    };
    auto suffix_score_of = [](const std::int32_t* w, int len_w) noexcept -> double {
        int best_lag = 0;
        int best_len = 0;
        for (int j = len_w - 2; j >= 0; --j) {
            if (w[j] == w[len_w - 1]) {
                int len = 1;
                while (j - len >= 0 && len_w - 1 - len >= 0 && w[j - len] == w[len_w - 1 - len]) {
                    ++len;
                }
                if (len > best_len) {
                    best_len = len;
                    best_lag = (len_w - 1) - j;
                }
            }
        }
        return (best_lag > 0) ? (static_cast<double>(best_len) / std::sqrt(static_cast<double>(best_lag))) : 0.0;
    };

    const State s = scan(win, n);
    double conf[2]{0.0, 0.0};
    predict(s, conf);
    out_proposal.confidence = {conf[0], conf[1]};
    out_proposal.pointer_top_score = s.ptr.w[0];
    out_proposal.pointer_second_score = s.ptr.w[1];
    out_proposal.lex_top_score = s.lex.w[0];
    out_proposal.lex_second_score = s.lex.w[1];
    out_proposal.lex_top2_mass = s.lex.w[0] + s.lex.w[1];
    out_proposal.entropy_top1_top2_rem = lex_entropy(s.lex.w[0], s.lex.w[1]);
    out_proposal.suffix_len_over_sqrt_lag = suffix_score_of(win, n);
    out_proposal.decl_cue = 0.0;  // Caller overrides from declaration_ring when configured.
    if (s.ptr.id[0] < 0 && s.lex.id[0] < 0) {
        return true;  // Clean abstention (empty support).
    }
    if (s.ptr.id[0] < 0) {
        out_proposal.root_id = {s.lex.id[0], s.lex.id[1]};
        out_proposal.root_weight = {s.lex.w[0], s.lex.w[1]};
        out_proposal.routed_lexical_primary = true;
    } else if (s.lex.id[0] < 0) {
        out_proposal.root_id = {s.ptr.id[0], s.ptr.id[1]};
        out_proposal.root_weight = {s.ptr.w[0], s.ptr.w[1]};
        out_proposal.routed_lexical_primary = false;
    } else {
        const bool lex_wins = conf[1] > conf[0];
        const int l = lex_wins ? 1 : 0;
        out_proposal.routed_lexical_primary = lex_wins;
        out_proposal.root_id[static_cast<std::size_t>(l)] = s.ptr.id[0];
        out_proposal.root_id[static_cast<std::size_t>(1 - l)] = s.lex.id[0];
        out_proposal.root_weight[static_cast<std::size_t>(l)] = conf[0];
        out_proposal.root_weight[static_cast<std::size_t>(1 - l)] = conf[1];
    }

    const int n_children = std::clamp(max_children, 0, 2);
    for (int i = 0; i < n_children; ++i) {
        const std::int32_t tok = out_proposal.root_id[static_cast<std::size_t>(i)];
        if (is_stop(tok)) continue;
        std::int32_t next[32];
        const int skip = (n == 32) ? 1 : 0;
        for (int j = skip; j < n; ++j) {
            next[j - skip] = win[j];
        }
        next[n - skip] = tok;
        const int next_len = n + 1 - skip;
        const State u = scan(next, next_len);
        double pc[2]{0.0, 0.0};
        predict(u, pc);
        const std::int32_t cid = (pc[1] > pc[0] ? u.lex : u.ptr).id[0];
        out_proposal.child_id[static_cast<std::size_t>(i)] = cid;
        if (i == 0 && cid >= 0) {
            const bool child_lex_wins = (pc[1] > pc[0]);
            out_proposal.has_child_features = true;
            out_proposal.child_routed_lexical_primary = child_lex_wins;
            out_proposal.child_pointer_prob = pc[0];
            out_proposal.child_lexical_prob = pc[1];
            out_proposal.child_pointer_top_score = u.ptr.w[0];
            out_proposal.child_lex_top_score = u.lex.w[0];
            out_proposal.child_lex_top2_mass = u.lex.w[0] + u.lex.w[1];
            out_proposal.child_entropy_top1_top2_rem = lex_entropy(u.lex.w[0], u.lex.w[1]);
            out_proposal.child_suffix_len_over_sqrt_lag = suffix_score_of(next, next_len);
        }
    }
    return true;
}

CplmHead::CplmHead() : helper_state_(std::make_unique<HelperState>()) {}
CplmHead::~CplmHead() {
    ResetStatsWorker();
    ResetOcsr14Decoder();
}
CplmHead::CplmHead(CplmHead&&) noexcept = default;
CplmHead& CplmHead::operator=(CplmHead&&) noexcept = default;

void CplmHead::SetUseStatsWorker(bool enabled) {
    if (!helper_state_) {
        helper_state_ = std::make_unique<HelperState>();
    }
    std::lock_guard<std::mutex> lk(helper_state_->stats_mu);
    use_stats_worker_ = enabled;
    if (!enabled) {
        helper_state_->stats_worker.reset();
    }
}

bool CplmHead::use_stats_worker() const noexcept {
    if (!helper_state_) return false;
    std::lock_guard<std::mutex> lk(helper_state_->stats_mu);
    return use_stats_worker_;
}

void CplmHead::ResetStatsWorker() noexcept {
    if (!helper_state_) return;
    std::lock_guard<std::mutex> lk(helper_state_->stats_mu);
    helper_state_->stats_worker.reset();
}

std::uint64_t CplmHead::stats_worker_calls() const noexcept {
    if (!helper_state_) return 0u;
    return helper_state_->stats_worker_calls.load(std::memory_order_relaxed);
}

void CplmHead::SetUseParallelOcsr14Decoder(bool enabled) {
    if (enabled) {
        if (!helper_state_) {
            helper_state_ = std::make_unique<HelperState>();
        }
        use_parallel_ocsr14_decoder_ = true;
    } else {
        use_parallel_ocsr14_decoder_ = false;
        ResetOcsr14Decoder();
    }
}

void CplmHead::ResetOcsr14Decoder() noexcept {
    if (!helper_state_) return;
    std::lock_guard<std::mutex> lk(helper_state_->ocsr14_mu);
    helper_state_->ocsr14_decoder.reset();
}

std::uint64_t CplmHead::ocsr14_decoder_calls() const noexcept {
    if (!helper_state_) return 0u;
    return helper_state_->ocsr14_decoder_calls.load(std::memory_order_relaxed);
}

}  // namespace sonder::backends::llamacpp
