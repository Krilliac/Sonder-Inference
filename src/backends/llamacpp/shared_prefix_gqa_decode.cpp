#include "shared_prefix_gqa_decode.hpp"

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <unordered_map>

// Test GCC/Clang (including `clang-cl`, which defines both `__clang__` and `_MSC_VER`) BEFORE `_MSC_VER`
// so `clang-cl` uses `<cpuid.h>` + inline `xgetbv` instead of requiring `-mxsave` for `_xgetbv(0)`.
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
#include <cpuid.h>
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86)) && !defined(_M_ARM64) && !defined(_M_ARM64EC)
#include <intrin.h>
#endif

namespace sonder::backends::llamacpp {

const SharedPrefixAvx2Constants g_shared_prefix_avx2_constants = {
    {
        0.17677669529663689F,  // fp32[0]
        -103.972084F,  // fp32[1]
        88.37626266F,  // fp32[2]
        1.44269504088896341F,  // fp32[3]
        0.693145751953125F,  // fp32[4]
        1.428606765330187045e-6F,  // fp32[5]
        1.0F / 720.0F,  // fp32[6]
        1.0F / 120.0F,  // fp32[7]
        1.0F / 24.0F,  // fp32[8]
        1.0F / 6.0F,  // fp32[9]
        0.5F,  // fp32[10]
        1.0F,  // fp32[11]
        -127.0F,  // fp32[12]
        127.0F,  // fp32[13]
        -0.0F,  // fp32[14]
        1.17549435e-38F,  // fp32[15]
        8.5F,  // fp32[16]
        0.0F,  // fp32[17]
        15.0F,  // fp32[18]
        8.0F,  // fp32[19]
        -0.125F,  // fp32[20]
        0.94F,  // fp32[21]
        0.88F,  // fp32[22]
    },
    {
        127,  // i32[0]
        0x7FFFFFFF,  // i32[1]
        0x7F800000,  // i32[2]
        0x7FFF,  // i32[3]
        1,  // i32[4]
        0x0040,  // i32[5]
        static_cast<int>(0xFF800000u),  // i32[6]
        15,  // i32[7]
        8,  // i32[8]
    },
    {
        {31, 30, 29, 28, 27, 26, 25, 24},
        {0, 4, 1, 5, 2, 6, 3, 7},
    },
    {3956060125u, 4109384457u, 3654357765u, 2118016365u},
    0x7FC00000u,
};

namespace {

[[nodiscard]] bool CheckedMul(std::size_t a, std::size_t b, std::size_t* out) noexcept {
    if (a == 0u || b == 0u) {
        *out = 0u;
        return true;
    }
    if (a > (std::numeric_limits<std::size_t>::max() / b)) {
        return false;
    }
    *out = a * b;
    return true;
}

[[nodiscard]] bool CheckedAdd(std::size_t a, std::size_t b, std::size_t* out) noexcept {
    if (a > (std::numeric_limits<std::size_t>::max() - b)) {
        return false;
    }
    *out = a + b;
    return true;
}

[[nodiscard]] bool CheckedMul3(std::size_t a, std::size_t b, std::size_t c, std::size_t* out) noexcept {
    std::size_t ab = 0u;
    return CheckedMul(a, b, &ab) && CheckedMul(ab, c, out);
}

[[nodiscard]] inline bool IsNegInfFp32(float x) noexcept {
    return std::bit_cast<std::uint32_t>(x) == 0xFF800000u;
}

[[nodiscard]] inline float MaxPreservingNan(float a, float b) noexcept {
    if (std::isnan(a)) return a;
    if (std::isnan(b)) return b;
    return (a > b) ? a : b;
}

// Rescales an existing `o_acc` row of length `dim` when merging prior online-softmax maximum `m_prev`
// into updated maximum `m_new` (`m_new = MaxPreservingNan(m_prev, m_tile)`).
// Returns `a_old` (the factor multiplying `l_prev`).
//
// CRITICAL: When `m_prev != -inf` (prior tokens exist) and `std::exp(m_prev - m_new)` underflows FP32
// to `0.0F` (`m_new - m_prev > 88.73F`), `o_acc` MUST be zeroed (`std::memset`), never skipped!
[[nodiscard]] inline float RescalePriorOnlineSoftmaxRow(float m_prev, float m_new, float* o_row,
                                                        std::size_t dim) noexcept {
    if (IsNegInfFp32(m_prev)) {
        // First non-empty tile: `o_row` and `l_acc` are already 0.0F.
        return 0.0F;
    }
    if (std::isnan(m_prev) || std::isnan(m_new)) {
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        for (std::size_t d = 0; d < dim; ++d) {
            o_row[d] = qnan;
        }
        return qnan;
    }
    if (!std::isfinite(m_prev)) {
        // `m_prev == +inf`
        const float diff = m_prev - m_new;
        if (std::isnan(diff)) {
            const float qnan = std::numeric_limits<float>::quiet_NaN();
            for (std::size_t d = 0; d < dim; ++d) {
                o_row[d] = qnan;
            }
            return qnan;
        }
        return 1.0F;
    }
    const float a = std::exp(m_prev - m_new);
    if (a == 0.0F) {
        std::memset(o_row, 0, dim * sizeof(float));
    } else if (a != 1.0F) {
        for (std::size_t d = 0; d < dim; ++d) {
            o_row[d] *= a;
        }
    }
    return a;
}

[[nodiscard]] bool DetectAvx2FmaOnce() noexcept {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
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
        return false;  // OS has not enabled XMM + YMM context saving
    }
    __cpuidex(info, 7, 0);
    const bool avx2 = (info[1] & (1 << 5)) != 0;
    return avx2;
#else
    return false;
#endif
}

// Scalar reference helpers (used on non-AVX2 hosts and when `allow_avx2 == false` in parity tests).
void ScalarDotBf16Batch4(const float* q0, const float* q1, const float* q2, const float* q3,
                         const std::uint16_t* k_bf16, std::size_t dim, float scale, float* out4) noexcept {
    float s0 = 0.0F;
    float s1 = 0.0F;
    float s2 = 0.0F;
    float s3 = 0.0F;
    for (std::size_t d = 0; d < dim; ++d) {
        const float kv = Bf16ToFp32(k_bf16[d]);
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

float ScalarDotBf16Single(const float* q, const std::uint16_t* k_bf16, std::size_t dim, float scale) noexcept {
    float s = 0.0F;
    for (std::size_t d = 0; d < dim; ++d) {
        s += q[d] * Bf16ToFp32(k_bf16[d]);
    }
    return s * scale;
}

void ScalarAxpyBf16Batch4(float w0, float w1, float w2, float w3, const std::uint16_t* v_bf16,
                          std::size_t dim, float* o0, float* o1, float* o2, float* o3) noexcept {
    for (std::size_t d = 0; d < dim; ++d) {
        const float vv = Bf16ToFp32(v_bf16[d]);
        o0[d] += w0 * vv;
        o1[d] += w1 * vv;
        o2[d] += w2 * vv;
        o3[d] += w3 * vv;
    }
}

void ScalarAxpyBf16Single(float w, const std::uint16_t* v_bf16, std::size_t dim, float* o) noexcept {
    for (std::size_t d = 0; d < dim; ++d) {
        o[d] += w * Bf16ToFp32(v_bf16[d]);
    }
}

void ScalarDotQ8_0Batch4(const float* q0, const float* q1, const float* q2, const float* q3,
                         const SharedKvBlockQ8_0* k_blocks, std::size_t num_blocks, float scale,
                         float* out4) noexcept {
    float s0 = 0.0F;
    float s1 = 0.0F;
    float s2 = 0.0F;
    float s3 = 0.0F;
    for (std::size_t b = 0; b < num_blocks; ++b) {
        const float d = Bf16ToFp32(k_blocks[b].d_bf16);
        const std::size_t base = b * 32u;
        float b0 = 0.0F;
        float b1 = 0.0F;
        float b2 = 0.0F;
        float b3 = 0.0F;
        for (std::size_t j = 0; j < 32u; ++j) {
            const float kv = static_cast<float>(k_blocks[b].qs[j]);
            b0 += q0[base + j] * kv;
            b1 += q1[base + j] * kv;
            b2 += q2[base + j] * kv;
            b3 += q3[base + j] * kv;
        }
        s0 += d * b0;
        s1 += d * b1;
        s2 += d * b2;
        s3 += d * b3;
    }
    out4[0] = s0 * scale;
    out4[1] = s1 * scale;
    out4[2] = s2 * scale;
    out4[3] = s3 * scale;
}

float ScalarDotQ8_0Single(const float* q, const SharedKvBlockQ8_0* k_blocks, std::size_t num_blocks,
                          float scale) noexcept {
    float s = 0.0F;
    for (std::size_t b = 0; b < num_blocks; ++b) {
        const float d = Bf16ToFp32(k_blocks[b].d_bf16);
        const std::size_t base = b * 32u;
        float bsum = 0.0F;
        for (std::size_t j = 0; j < 32u; ++j) {
            bsum += q[base + j] * static_cast<float>(k_blocks[b].qs[j]);
        }
        s += d * bsum;
    }
    return s * scale;
}

void ScalarAxpyQ8_0Batch4(float w0, float w1, float w2, float w3, const SharedKvBlockQ8_0* v_blocks,
                          std::size_t num_blocks, float* o0, float* o1, float* o2, float* o3) noexcept {
    for (std::size_t b = 0; b < num_blocks; ++b) {
        const float d = Bf16ToFp32(v_blocks[b].d_bf16);
        const float wd0 = w0 * d;
        const float wd1 = w1 * d;
        const float wd2 = w2 * d;
        const float wd3 = w3 * d;
        const std::size_t base = b * 32u;
        for (std::size_t j = 0; j < 32u; ++j) {
            const float vv = static_cast<float>(v_blocks[b].qs[j]);
            o0[base + j] += wd0 * vv;
            o1[base + j] += wd1 * vv;
            o2[base + j] += wd2 * vv;
            o3[base + j] += wd3 * vv;
        }
    }
}

void ScalarAxpyQ8_0Single(float w, const SharedKvBlockQ8_0* v_blocks, std::size_t num_blocks,
                          float* o) noexcept {
    for (std::size_t b = 0; b < num_blocks; ++b) {
        const float wd = w * Bf16ToFp32(v_blocks[b].d_bf16);
        const std::size_t base = b * 32u;
        for (std::size_t j = 0; j < 32u; ++j) {
            o[base + j] += wd * static_cast<float>(v_blocks[b].qs[j]);
        }
    }
}

[[nodiscard]] bool ValidateGeometryCommon(const SharedPrefixGqaGeometry& geom,
                                          std::span<const std::uint16_t* const> k_suffix_per_agent,
                                          std::span<const std::uint16_t* const> v_suffix_per_agent,
                                          std::span<const std::size_t> suffix_lens,
                                          const std::uint16_t* q_agents_bf16,
                                          const std::uint16_t* out_bf16,
                                          const float* out_fp32) noexcept {
    if (geom.num_agents == 0u || geom.num_q_heads == 0u || geom.num_kv_heads == 0u || geom.head_dim == 0u) {
        return false;
    }
    if ((geom.num_q_heads % geom.num_kv_heads) != 0u) {
        return false;
    }
    if (q_agents_bf16 == nullptr || (out_bf16 == nullptr && out_fp32 == nullptr)) {
        return false;
    }
    if (suffix_lens.size() != geom.num_agents || k_suffix_per_agent.size() != geom.num_agents ||
        v_suffix_per_agent.size() != geom.num_agents) {
        return false;
    }
    std::size_t q_elems = 0u;
    std::size_t sh_elems = 0u;
    std::size_t m_total = 0u;
    std::size_t packed_elems = 0u;
    std::size_t tile_elems = 0u;
    const std::size_t groups = geom.num_q_heads / geom.num_kv_heads;
    const std::size_t eff_tile = std::max<std::size_t>(16u, geom.tile_tokens);
    if (!CheckedMul3(geom.num_agents, geom.num_q_heads, geom.head_dim, &q_elems) ||
        !CheckedMul3(geom.num_kv_heads, geom.shared_len, geom.head_dim, &sh_elems) ||
        !CheckedMul(geom.num_agents, groups, &m_total) ||
        !CheckedMul(m_total, geom.head_dim, &packed_elems) ||
        !CheckedMul(eff_tile, geom.head_dim, &tile_elems) ||
        !CheckedMul(std::max<std::size_t>(m_total, 12u), eff_tile, &tile_elems)) {
        return false;
    }
    for (std::size_t i = 0; i < geom.num_agents; ++i) {
        std::size_t suf_elems = 0u;
        if (!CheckedMul3(geom.num_kv_heads, suffix_lens[i], geom.head_dim, &suf_elems)) {
            return false;
        }
        if (suffix_lens[i] > 0u && (k_suffix_per_agent[i] == nullptr || v_suffix_per_agent[i] == nullptr)) {
            return false;
        }
        if (geom.shared_len == 0u && suffix_lens[i] == 0u) {
            return false;  // Every query must attend to at least 1 token
        }
    }
    return true;
}

// Reusable per-worker-thread scratch buffers eliminating per-layer `std::vector` heap churn
// across 20+ layer decode steps (with re-entrancy guard falling back to stack-owned scratch).
struct GqaThreadScratch {
    std::vector<float> q_unrot;
    std::vector<float> q_rot;
    std::vector<float> q_t;
    std::vector<float> o_t;
    std::vector<float> m_acc;
    std::vector<float> l_acc;
    std::vector<float> o_acc;
    std::vector<float> k_tile_fp32;
    std::vector<float> v_tile_fp32;
    std::vector<float> score_buf;
    std::vector<float> weight_buf;
    std::vector<float> splitk_arena;
    bool in_use = false;
};

struct ScopedGqaScratch {
    GqaThreadScratch* ptr = nullptr;
    GqaThreadScratch fallback{};
    bool owns_tls = false;

    ScopedGqaScratch() {
        thread_local GqaThreadScratch tls;
        if (!tls.in_use) {
            tls.in_use = true;
            owns_tls = true;
            ptr = &tls;
        } else {
            ptr = &fallback;
        }
    }

    ~ScopedGqaScratch() noexcept {
        if (owns_tls && ptr != nullptr) {
            ptr->in_use = false;
        }
    }

    ScopedGqaScratch(const ScopedGqaScratch&) = delete;
    ScopedGqaScratch& operator=(const ScopedGqaScratch&) = delete;

    [[nodiscard]] GqaThreadScratch& get() noexcept { return *ptr; }
};

[[nodiscard]] inline float* EnsureScratchFloats(std::vector<float>& buf, std::size_t needed) {
    if (buf.size() < needed) {
        buf.resize(needed);
    }
    return buf.data();
}

// High-throughput L2-unpacked FP32 remainder tile sweep for `0 < rem_queries < 8`.
void SweepUnpackedFp32RemainderTileAvx2(const float* q_fp32,       // [rem_queries, D]
                                        std::size_t rem_queries,   // 1..7
                                        const float* k_tile_fp32,  // [tlen, D]
                                        const float* v_tile_fp32,  // [tlen, D]
                                        std::size_t tlen,
                                        std::size_t dim,
                                        float scale,
                                        float* m_acc,              // [rem_queries]
                                        float* l_acc,              // [rem_queries]
                                        float* o_acc,              // [rem_queries, D]
                                        float* score_mat,          // [>= rem_queries * tlen]
                                        float* weight_mat) noexcept {
    std::size_t m = 0;
    for (; m + 4u <= rem_queries; m += 4u) {
        const float* q0 = q_fp32 + (m + 0u) * dim;
        const float* q1 = q_fp32 + (m + 1u) * dim;
        const float* q2 = q_fp32 + (m + 2u) * dim;
        const float* q3 = q_fp32 + (m + 3u) * dim;
        float* sc0 = score_mat + (m + 0u) * tlen;
        float* sc1 = score_mat + (m + 1u) * tlen;
        float* sc2 = score_mat + (m + 2u) * tlen;
        float* sc3 = score_mat + (m + 3u) * tlen;

        float mt0 = -std::numeric_limits<float>::infinity();
        float mt1 = -std::numeric_limits<float>::infinity();
        float mt2 = -std::numeric_limits<float>::infinity();
        float mt3 = -std::numeric_limits<float>::infinity();

        std::size_t t = 0;
        for (; t + 2u <= tlen; t += 2u) {
            float s_t0[4];
            float s_t1[4];
            detail::Avx2DotFp32Batch4x2(q0, q1, q2, q3, k_tile_fp32 + t * dim, k_tile_fp32 + (t + 1u) * dim, dim,
                                        scale, s_t0, s_t1);
            sc0[t] = s_t0[0]; sc0[t + 1u] = s_t1[0];
            sc1[t] = s_t0[1]; sc1[t + 1u] = s_t1[1];
            sc2[t] = s_t0[2]; sc2[t + 1u] = s_t1[2];
            sc3[t] = s_t0[3]; sc3[t + 1u] = s_t1[3];
            mt0 = MaxPreservingNan(MaxPreservingNan(mt0, s_t0[0]), s_t1[0]);
            mt1 = MaxPreservingNan(MaxPreservingNan(mt1, s_t0[1]), s_t1[1]);
            mt2 = MaxPreservingNan(MaxPreservingNan(mt2, s_t0[2]), s_t1[2]);
            mt3 = MaxPreservingNan(MaxPreservingNan(mt3, s_t0[3]), s_t1[3]);
        }
        for (; t < tlen; ++t) {
            float s4[4];
            detail::Avx2DotFp32Batch4(q0, q1, q2, q3, k_tile_fp32 + t * dim, dim, scale, s4);
            sc0[t] = s4[0]; sc1[t] = s4[1]; sc2[t] = s4[2]; sc3[t] = s4[3];
            mt0 = MaxPreservingNan(mt0, s4[0]);
            mt1 = MaxPreservingNan(mt1, s4[1]);
            mt2 = MaxPreservingNan(mt2, s4[2]);
            mt3 = MaxPreservingNan(mt3, s4[3]);
        }

        const float mn0 = MaxPreservingNan(m_acc[m + 0u], mt0);
        const float mn1 = MaxPreservingNan(m_acc[m + 1u], mt1);
        const float mn2 = MaxPreservingNan(m_acc[m + 2u], mt2);
        const float mn3 = MaxPreservingNan(m_acc[m + 3u], mt3);

        float* o0 = o_acc + (m + 0u) * dim;
        float* o1 = o_acc + (m + 1u) * dim;
        float* o2 = o_acc + (m + 2u) * dim;
        float* o3 = o_acc + (m + 3u) * dim;
        const float a0 = RescalePriorOnlineSoftmaxRow(m_acc[m + 0u], mn0, o0, dim);
        const float a1 = RescalePriorOnlineSoftmaxRow(m_acc[m + 1u], mn1, o1, dim);
        const float a2 = RescalePriorOnlineSoftmaxRow(m_acc[m + 2u], mn2, o2, dim);
        const float a3 = RescalePriorOnlineSoftmaxRow(m_acc[m + 3u], mn3, o3, dim);

        float* w0_row = weight_mat + 0u * tlen;
        float* w1_row = weight_mat + 1u * tlen;
        float* w2_row = weight_mat + 2u * tlen;
        float* w3_row = weight_mat + 3u * tlen;
        float lsum0 = 0.0F, lsum1 = 0.0F, lsum2 = 0.0F, lsum3 = 0.0F;
        detail::Avx2ExpSubMaxAndSum(sc0, mn0, tlen, w0_row, &lsum0);
        detail::Avx2ExpSubMaxAndSum(sc1, mn1, tlen, w1_row, &lsum1);
        detail::Avx2ExpSubMaxAndSum(sc2, mn2, tlen, w2_row, &lsum2);
        detail::Avx2ExpSubMaxAndSum(sc3, mn3, tlen, w3_row, &lsum3);

        t = 0;
        for (; t + 2u <= tlen; t += 2u) {
            const float wt0[4] = {w0_row[t], w1_row[t], w2_row[t], w3_row[t]};
            const float wt1[4] = {w0_row[t + 1u], w1_row[t + 1u], w2_row[t + 1u], w3_row[t + 1u]};
            detail::Avx2AxpyFp32Batch4x2(wt0, wt1, v_tile_fp32 + t * dim, v_tile_fp32 + (t + 1u) * dim, dim,
                                         o0, o1, o2, o3);
        }
        for (; t < tlen; ++t) {
            detail::Avx2AxpyFp32Batch4(w0_row[t], w1_row[t], w2_row[t], w3_row[t], v_tile_fp32 + t * dim, dim,
                                       o0, o1, o2, o3);
        }

        l_acc[m + 0u] = a0 * l_acc[m + 0u] + lsum0;
        l_acc[m + 1u] = a1 * l_acc[m + 1u] + lsum1;
        l_acc[m + 2u] = a2 * l_acc[m + 2u] + lsum2;
        l_acc[m + 3u] = a3 * l_acc[m + 3u] + lsum3;
        m_acc[m + 0u] = mn0;
        m_acc[m + 1u] = mn1;
        m_acc[m + 2u] = mn2;
        m_acc[m + 3u] = mn3;
    }

    for (; m < rem_queries; ++m) {
        const float* q = q_fp32 + m * dim;
        float* sc = score_mat + m * tlen;
        float mt = -std::numeric_limits<float>::infinity();
        for (std::size_t t = 0; t < tlen; ++t) {
            float s = 0.0F;
            const float* kt = k_tile_fp32 + t * dim;
            for (std::size_t d = 0; d < dim; ++d) s += q[d] * kt[d];
            s *= scale;
            sc[t] = s;
            mt = MaxPreservingNan(mt, s);
        }
        const float mn = MaxPreservingNan(m_acc[m], mt);
        float* o = o_acc + m * dim;
        const float a = RescalePriorOnlineSoftmaxRow(m_acc[m], mn, o, dim);
        float lsum = 0.0F;
        detail::Avx2ExpSubMaxAndSum(sc, mn, tlen, weight_mat, &lsum);
        for (std::size_t t = 0; t < tlen; ++t) {
            const float w = weight_mat[t];
            const float* vt = v_tile_fp32 + t * dim;
            for (std::size_t d = 0; d < dim; ++d) o[d] += w * vt[d];
        }
        l_acc[m] = a * l_acc[m] + lsum;
        m_acc[m] = mn;
    }
}

void PackPrepackedQueryAndOutputBlocksAvx2(const float* q_fp32, const float* m_acc, const float* o_acc,
                                           std::size_t m8, std::size_t dim, float* q_t_all, float* o_t_all) noexcept {
    for (std::size_t m = 0; m < m8; m += 8u) {
        detail::Avx2PackQueries8(q_fp32 + m * dim, dim, q_t_all + m * dim);
        bool all_neginf = true;
        for (std::size_t r = 0; r < 8u; ++r) {
            if (!IsNegInfFp32(m_acc[m + r])) {
                all_neginf = false;
                break;
            }
        }
        if (all_neginf) {
            std::memset(o_t_all + m * dim, 0, 8u * dim * sizeof(float));
        } else {
            detail::Avx2PackQueries8(o_acc + m * dim, dim, o_t_all + m * dim);
        }
    }
}

void UnpackPrepackedOutputBlocksAvx2(const float* o_t_all, std::size_t m8, std::size_t dim, float* o_acc,
                                     bool apply_fwht32_per_block = false) noexcept {
    const std::size_t blocks32_per_8q = 8u * (dim / 32u);
    for (std::size_t m = 0; m < m8; m += 8u) {
        float* dst8 = o_acc + m * dim;
        detail::Avx2UnpackOutputs8(o_t_all + m * dim, dim, dst8);
        if (apply_fwht32_per_block) {
            // Transform while this 4 KiB 8-query block is still hot in L1D!
            detail::Avx2Fwht32InPlace(dst8, blocks32_per_8q);
        }
    }
}

void DispatchPrepackedFp32TileAvx2(const float* q_fp32, const float* q_t_all, std::size_t num_queries,
                                   const float* k_tile_fp32, const float* v_tile_fp32, std::size_t tlen,
                                   std::size_t dim, float scale, float* m_acc, float* l_acc, float* o_t_all,
                                   float* o_acc, float* score_scratch, float* weight_scratch) noexcept {
    std::size_t m = 0;
    for (; m + 16u <= num_queries; m += 16u) {
        detail::Avx2SweepFp32TileQuery16Prepacked(q_t_all + m * dim, q_t_all + (m + 8u) * dim, k_tile_fp32,
                                                  v_tile_fp32, tlen, dim, scale, m_acc + m, l_acc + m,
                                                  o_t_all + m * dim, o_t_all + (m + 8u) * dim, score_scratch);
    }
    for (; m + 8u <= num_queries; m += 8u) {
        detail::Avx2SweepFp32TileQuery8Prepacked(q_t_all + m * dim, k_tile_fp32, v_tile_fp32, tlen, dim, scale,
                                                 m_acc + m, l_acc + m, o_t_all + m * dim, score_scratch);
    }
    if (m < num_queries) {
        SweepUnpackedFp32RemainderTileAvx2(q_fp32 + m * dim, num_queries - m, k_tile_fp32, v_tile_fp32, tlen, dim,
                                           scale, m_acc + m, l_acc + m, o_acc + m * dim, score_scratch,
                                           weight_scratch);
    }
}

// Sweeps `[0, span_len)` BF16 K/V in L2 tiles of `tile_tokens` for `M` queries sharing a KV head,
// updating `(m_acc, l_acc, o_acc)` in place via exact FP32 online softmax.
void SweepBf16SpanOnlineSoftmax(const float* q_fp32,       // [M, D]
                                std::size_t num_queries,   // M
                                const std::uint16_t* k_h,  // [span_len, D]
                                const std::uint16_t* v_h,  // [span_len, D]
                                std::size_t span_len,
                                std::size_t dim,
                                std::size_t tile_tokens,
                                float scale,
                                bool use_avx2,
                                float* m_acc,              // [M]
                                float* l_acc,              // [M]
                                float* o_acc,              // [M, D]
                                GqaThreadScratch& scratch) {
    if (span_len == 0u) {
        return;
    }
    const std::size_t tile = std::max<std::size_t>(16u, tile_tokens);
    const std::size_t max_tlen = std::min(tile, span_len);
    if (use_avx2 && num_queries >= 8u) {
        // When `M * D * 4B > 48 KiB` L1D (`M >= 96` @ D=128), sub-tile K/V at 64 tokens (`32 KiB`)
        // so `k_tile_fp32` / `v_tile_fp32` stay L1D-resident while `q_t_all` streams across `Query16` passes.
        const std::size_t eff_tile =
            (num_queries >= 96u && dim >= 128u) ? std::min<std::size_t>(tile, 64u) : tile;
        const std::size_t eff_max_tlen = std::min(eff_tile, span_len);
        const std::size_t m8 = (num_queries / 8u) * 8u;
        float* q_t_all = EnsureScratchFloats(scratch.q_t, m8 * dim);
        float* o_t_all = EnsureScratchFloats(scratch.o_t, m8 * dim);
        float* k_tile_fp32 = EnsureScratchFloats(scratch.k_tile_fp32, eff_max_tlen * dim);
        float* v_tile_fp32 = EnsureScratchFloats(scratch.v_tile_fp32, eff_max_tlen * dim);
        float* score_scratch = EnsureScratchFloats(scratch.score_buf, 16u * eff_max_tlen);
        float* weight_scratch = EnsureScratchFloats(scratch.weight_buf, 4u * eff_max_tlen);

        PackPrepackedQueryAndOutputBlocksAvx2(q_fp32, m_acc, o_acc, m8, dim, q_t_all, o_t_all);
        for (std::size_t t0 = 0; t0 < span_len; t0 += eff_tile) {
            const std::size_t tlen = std::min(eff_tile, span_len - t0);
            detail::Avx2UnpackBf16ToFp32(k_h + t0 * dim, k_tile_fp32, tlen * dim);
            detail::Avx2UnpackBf16ToFp32(v_h + t0 * dim, v_tile_fp32, tlen * dim);
            DispatchPrepackedFp32TileAvx2(q_fp32, q_t_all, num_queries, k_tile_fp32, v_tile_fp32, tlen, dim, scale,
                                          m_acc, l_acc, o_t_all, o_acc, score_scratch, weight_scratch);
        }
        UnpackPrepackedOutputBlocksAvx2(o_t_all, m8, dim, o_acc);
        return;
    }
    // Pre-allocate `[4*max_tlen interleaved | 4*max_tlen sc_t | 4*max_tlen wt_t]` once (zero inner-loop allocations!).
    float* score_buf = EnsureScratchFloats(scratch.score_buf, (use_avx2 ? 12u : 4u) * max_tlen);

    for (std::size_t t0 = 0; t0 < span_len; t0 += tile) {
        const std::size_t tlen = std::min(tile, span_len - t0);
        const std::uint16_t* kt_base = k_h + t0 * dim;
        const std::uint16_t* vt_base = v_h + t0 * dim;

        std::size_t m = 0;
        for (; m + 4u <= num_queries; m += 4u) {
            const float* q0 = q_fp32 + (m + 0u) * dim;
            const float* q1 = q_fp32 + (m + 1u) * dim;
            const float* q2 = q_fp32 + (m + 2u) * dim;
            const float* q3 = q_fp32 + (m + 3u) * dim;

            float mt0 = -std::numeric_limits<float>::infinity();
            float mt1 = -std::numeric_limits<float>::infinity();
            float mt2 = -std::numeric_limits<float>::infinity();
            float mt3 = -std::numeric_limits<float>::infinity();

            for (std::size_t t = 0; t < tlen; ++t) {
                float s4[4];
                if (use_avx2) {
                    detail::Avx2DotBf16Batch4(q0, q1, q2, q3, kt_base + t * dim, dim, scale, s4);
                } else {
                    ScalarDotBf16Batch4(q0, q1, q2, q3, kt_base + t * dim, dim, scale, s4);
                }
                score_buf[t * 4u + 0u] = s4[0];
                score_buf[t * 4u + 1u] = s4[1];
                score_buf[t * 4u + 2u] = s4[2];
                score_buf[t * 4u + 3u] = s4[3];
                mt0 = MaxPreservingNan(mt0, s4[0]);
                mt1 = MaxPreservingNan(mt1, s4[1]);
                mt2 = MaxPreservingNan(mt2, s4[2]);
                mt3 = MaxPreservingNan(mt3, s4[3]);
            }

            const float mn0 = MaxPreservingNan(m_acc[m + 0u], mt0);
            const float mn1 = MaxPreservingNan(m_acc[m + 1u], mt1);
            const float mn2 = MaxPreservingNan(m_acc[m + 2u], mt2);
            const float mn3 = MaxPreservingNan(m_acc[m + 3u], mt3);

            float* o0 = o_acc + (m + 0u) * dim;
            float* o1 = o_acc + (m + 1u) * dim;
            float* o2 = o_acc + (m + 2u) * dim;
            float* o3 = o_acc + (m + 3u) * dim;
            const float a0 = RescalePriorOnlineSoftmaxRow(m_acc[m + 0u], mn0, o0, dim);
            const float a1 = RescalePriorOnlineSoftmaxRow(m_acc[m + 1u], mn1, o1, dim);
            const float a2 = RescalePriorOnlineSoftmaxRow(m_acc[m + 2u], mn2, o2, dim);
            const float a3 = RescalePriorOnlineSoftmaxRow(m_acc[m + 3u], mn3, o3, dim);

            float lsum0 = 0.0F;
            float lsum1 = 0.0F;
            float lsum2 = 0.0F;
            float lsum3 = 0.0F;
            if (use_avx2) {
                float* sc_t = score_buf + 4u * max_tlen;
                float* wt_t = score_buf + 8u * max_tlen;
                for (std::size_t t = 0; t < tlen; ++t) {
                    sc_t[0u * tlen + t] = score_buf[t * 4u + 0u];
                    sc_t[1u * tlen + t] = score_buf[t * 4u + 1u];
                    sc_t[2u * tlen + t] = score_buf[t * 4u + 2u];
                    sc_t[3u * tlen + t] = score_buf[t * 4u + 3u];
                }
                detail::Avx2ExpSubMaxAndSum(sc_t + 0u * tlen, mn0, tlen, wt_t + 0u * tlen, &lsum0);
                detail::Avx2ExpSubMaxAndSum(sc_t + 1u * tlen, mn1, tlen, wt_t + 1u * tlen, &lsum1);
                detail::Avx2ExpSubMaxAndSum(sc_t + 2u * tlen, mn2, tlen, wt_t + 2u * tlen, &lsum2);
                detail::Avx2ExpSubMaxAndSum(sc_t + 3u * tlen, mn3, tlen, wt_t + 3u * tlen, &lsum3);
                for (std::size_t t = 0; t < tlen; ++t) {
                    detail::Avx2AxpyBf16Batch4(wt_t[0u * tlen + t], wt_t[1u * tlen + t], wt_t[2u * tlen + t],
                                               wt_t[3u * tlen + t], vt_base + t * dim, dim, o0, o1, o2, o3);
                }
            } else {
                for (std::size_t t = 0; t < tlen; ++t) {
                    const float w0 = std::exp(score_buf[t * 4u + 0u] - mn0);
                    const float w1 = std::exp(score_buf[t * 4u + 1u] - mn1);
                    const float w2 = std::exp(score_buf[t * 4u + 2u] - mn2);
                    const float w3 = std::exp(score_buf[t * 4u + 3u] - mn3);
                    lsum0 += w0;
                    lsum1 += w1;
                    lsum2 += w2;
                    lsum3 += w3;
                    ScalarAxpyBf16Batch4(w0, w1, w2, w3, vt_base + t * dim, dim, o0, o1, o2, o3);
                }
            }

            l_acc[m + 0u] = a0 * l_acc[m + 0u] + lsum0;
            l_acc[m + 1u] = a1 * l_acc[m + 1u] + lsum1;
            l_acc[m + 2u] = a2 * l_acc[m + 2u] + lsum2;
            l_acc[m + 3u] = a3 * l_acc[m + 3u] + lsum3;
            m_acc[m + 0u] = mn0;
            m_acc[m + 1u] = mn1;
            m_acc[m + 2u] = mn2;
            m_acc[m + 3u] = mn3;
        }

        // Tail queries (`num_queries % 4 != 0`)
        for (; m < num_queries; ++m) {
            const float* q = q_fp32 + m * dim;
            float mt = -std::numeric_limits<float>::infinity();
            for (std::size_t t = 0; t < tlen; ++t) {
                const float s = use_avx2 ? detail::Avx2DotBf16Single(q, kt_base + t * dim, dim, scale)
                                         : ScalarDotBf16Single(q, kt_base + t * dim, dim, scale);
                score_buf[t] = s;
                mt = MaxPreservingNan(mt, s);
            }
            const float mn = MaxPreservingNan(m_acc[m], mt);
            float* o = o_acc + m * dim;
            const float a = RescalePriorOnlineSoftmaxRow(m_acc[m], mn, o, dim);
            float lsum = 0.0F;
            if (use_avx2) {
                float* wt = score_buf + 4u * max_tlen;
                detail::Avx2ExpSubMaxAndSum(score_buf, mn, tlen, wt, &lsum);
                for (std::size_t t = 0; t < tlen; ++t) {
                    detail::Avx2AxpyBf16Single(wt[t], vt_base + t * dim, dim, o);
                }
            } else {
                for (std::size_t t = 0; t < tlen; ++t) {
                    const float w = std::exp(score_buf[t] - mn);
                    lsum += w;
                    ScalarAxpyBf16Single(w, vt_base + t * dim, dim, o);
                }
            }
            l_acc[m] = a * l_acc[m] + lsum;
            m_acc[m] = mn;
        }
    }
}

void SweepQ8_0SpanOnlineSoftmax(const float* q_fp32,                // [M, D]
                                std::size_t num_queries,            // M
                                const SharedKvBlockQ8_0* k_h,       // [span_len, D / 32]
                                const SharedKvBlockQ8_0* v_h,       // [span_len, D / 32]
                                std::size_t span_len,
                                std::size_t dim,
                                std::size_t tile_tokens,
                                float scale,
                                bool use_avx2,
                                bool fuse_inverse_fwht32,
                                float* m_acc,                       // [M]
                                float* l_acc,                       // [M]
                                float* o_acc,                       // [M, D]
                                GqaThreadScratch& scratch) {
    if (span_len == 0u) {
        return;
    }
    const std::size_t blocks_per_tok = dim / 32u;
    const std::size_t tile = std::max<std::size_t>(16u, tile_tokens);
    const std::size_t max_tlen = std::min(tile, span_len);
    if (use_avx2 && num_queries >= 8u) {
        const std::size_t eff_tile =
            (num_queries >= 96u && dim >= 128u) ? std::min<std::size_t>(tile, 64u) : tile;
        const std::size_t eff_max_tlen = std::min(eff_tile, span_len);
        const std::size_t m8 = (num_queries / 8u) * 8u;
        float* q_t_all = EnsureScratchFloats(scratch.q_t, m8 * dim);
        float* o_t_all = EnsureScratchFloats(scratch.o_t, m8 * dim);
        float* k_tile_fp32 = EnsureScratchFloats(scratch.k_tile_fp32, eff_max_tlen * dim);
        float* v_tile_fp32 = EnsureScratchFloats(scratch.v_tile_fp32, eff_max_tlen * dim);
        float* score_scratch = EnsureScratchFloats(scratch.score_buf, 16u * eff_max_tlen);
        float* weight_scratch = EnsureScratchFloats(scratch.weight_buf, 4u * eff_max_tlen);

        PackPrepackedQueryAndOutputBlocksAvx2(q_fp32, m_acc, o_acc, m8, dim, q_t_all, o_t_all);
        for (std::size_t t0 = 0; t0 < span_len; t0 += eff_tile) {
            const std::size_t tlen = std::min(eff_tile, span_len - t0);
            detail::Avx2UnpackQ8_0ToFp32(k_h + t0 * blocks_per_tok, k_tile_fp32, tlen * blocks_per_tok);
            detail::Avx2UnpackQ8_0ToFp32(v_h + t0 * blocks_per_tok, v_tile_fp32, tlen * blocks_per_tok);
            DispatchPrepackedFp32TileAvx2(q_fp32, q_t_all, num_queries, k_tile_fp32, v_tile_fp32, tlen, dim, scale,
                                          m_acc, l_acc, o_t_all, o_acc, score_scratch, weight_scratch);
        }
        UnpackPrepackedOutputBlocksAvx2(o_t_all, m8, dim, o_acc, fuse_inverse_fwht32);
        if (fuse_inverse_fwht32 && m8 < num_queries) {
            detail::Avx2Fwht32InPlace(o_acc + m8 * dim, (num_queries - m8) * blocks_per_tok);
        }
        return;
    }
    float* score_buf = EnsureScratchFloats(scratch.score_buf, (use_avx2 ? 12u : 4u) * max_tlen);

    for (std::size_t t0 = 0; t0 < span_len; t0 += tile) {
        const std::size_t tlen = std::min(tile, span_len - t0);
        const SharedKvBlockQ8_0* kt_base = k_h + t0 * blocks_per_tok;
        const SharedKvBlockQ8_0* vt_base = v_h + t0 * blocks_per_tok;

        std::size_t m = 0;
        for (; m + 4u <= num_queries; m += 4u) {
            const float* q0 = q_fp32 + (m + 0u) * dim;
            const float* q1 = q_fp32 + (m + 1u) * dim;
            const float* q2 = q_fp32 + (m + 2u) * dim;
            const float* q3 = q_fp32 + (m + 3u) * dim;

            float mt0 = -std::numeric_limits<float>::infinity();
            float mt1 = -std::numeric_limits<float>::infinity();
            float mt2 = -std::numeric_limits<float>::infinity();
            float mt3 = -std::numeric_limits<float>::infinity();

            for (std::size_t t = 0; t < tlen; ++t) {
                float s4[4];
                if (use_avx2) {
                    detail::Avx2DotQ8_0Batch4(q0, q1, q2, q3, kt_base + t * blocks_per_tok, blocks_per_tok, scale, s4);
                } else {
                    ScalarDotQ8_0Batch4(q0, q1, q2, q3, kt_base + t * blocks_per_tok, blocks_per_tok, scale, s4);
                }
                score_buf[t * 4u + 0u] = s4[0];
                score_buf[t * 4u + 1u] = s4[1];
                score_buf[t * 4u + 2u] = s4[2];
                score_buf[t * 4u + 3u] = s4[3];
                mt0 = MaxPreservingNan(mt0, s4[0]);
                mt1 = MaxPreservingNan(mt1, s4[1]);
                mt2 = MaxPreservingNan(mt2, s4[2]);
                mt3 = MaxPreservingNan(mt3, s4[3]);
            }

            const float mn0 = MaxPreservingNan(m_acc[m + 0u], mt0);
            const float mn1 = MaxPreservingNan(m_acc[m + 1u], mt1);
            const float mn2 = MaxPreservingNan(m_acc[m + 2u], mt2);
            const float mn3 = MaxPreservingNan(m_acc[m + 3u], mt3);

            float* o0 = o_acc + (m + 0u) * dim;
            float* o1 = o_acc + (m + 1u) * dim;
            float* o2 = o_acc + (m + 2u) * dim;
            float* o3 = o_acc + (m + 3u) * dim;
            const float a0 = RescalePriorOnlineSoftmaxRow(m_acc[m + 0u], mn0, o0, dim);
            const float a1 = RescalePriorOnlineSoftmaxRow(m_acc[m + 1u], mn1, o1, dim);
            const float a2 = RescalePriorOnlineSoftmaxRow(m_acc[m + 2u], mn2, o2, dim);
            const float a3 = RescalePriorOnlineSoftmaxRow(m_acc[m + 3u], mn3, o3, dim);

            float lsum0 = 0.0F;
            float lsum1 = 0.0F;
            float lsum2 = 0.0F;
            float lsum3 = 0.0F;
            if (use_avx2) {
                float* sc_t = score_buf + 4u * max_tlen;
                float* wt_t = score_buf + 8u * max_tlen;
                for (std::size_t t = 0; t < tlen; ++t) {
                    sc_t[0u * tlen + t] = score_buf[t * 4u + 0u];
                    sc_t[1u * tlen + t] = score_buf[t * 4u + 1u];
                    sc_t[2u * tlen + t] = score_buf[t * 4u + 2u];
                    sc_t[3u * tlen + t] = score_buf[t * 4u + 3u];
                }
                detail::Avx2ExpSubMaxAndSum(sc_t + 0u * tlen, mn0, tlen, wt_t + 0u * tlen, &lsum0);
                detail::Avx2ExpSubMaxAndSum(sc_t + 1u * tlen, mn1, tlen, wt_t + 1u * tlen, &lsum1);
                detail::Avx2ExpSubMaxAndSum(sc_t + 2u * tlen, mn2, tlen, wt_t + 2u * tlen, &lsum2);
                detail::Avx2ExpSubMaxAndSum(sc_t + 3u * tlen, mn3, tlen, wt_t + 3u * tlen, &lsum3);
                for (std::size_t t = 0; t < tlen; ++t) {
                    detail::Avx2AxpyQ8_0Batch4(wt_t[0u * tlen + t], wt_t[1u * tlen + t], wt_t[2u * tlen + t],
                                               wt_t[3u * tlen + t], vt_base + t * blocks_per_tok, blocks_per_tok,
                                               o0, o1, o2, o3);
                }
            } else {
                for (std::size_t t = 0; t < tlen; ++t) {
                    const float w0 = std::exp(score_buf[t * 4u + 0u] - mn0);
                    const float w1 = std::exp(score_buf[t * 4u + 1u] - mn1);
                    const float w2 = std::exp(score_buf[t * 4u + 2u] - mn2);
                    const float w3 = std::exp(score_buf[t * 4u + 3u] - mn3);
                    lsum0 += w0;
                    lsum1 += w1;
                    lsum2 += w2;
                    lsum3 += w3;
                    ScalarAxpyQ8_0Batch4(w0, w1, w2, w3, vt_base + t * blocks_per_tok, blocks_per_tok,
                                         o0, o1, o2, o3);
                }
            }

            l_acc[m + 0u] = a0 * l_acc[m + 0u] + lsum0;
            l_acc[m + 1u] = a1 * l_acc[m + 1u] + lsum1;
            l_acc[m + 2u] = a2 * l_acc[m + 2u] + lsum2;
            l_acc[m + 3u] = a3 * l_acc[m + 3u] + lsum3;
            m_acc[m + 0u] = mn0;
            m_acc[m + 1u] = mn1;
            m_acc[m + 2u] = mn2;
            m_acc[m + 3u] = mn3;
        }

        for (; m < num_queries; ++m) {
            const float* q = q_fp32 + m * dim;
            float mt = -std::numeric_limits<float>::infinity();
            for (std::size_t t = 0; t < tlen; ++t) {
                const float s = use_avx2 ? detail::Avx2DotQ8_0Single(q, kt_base + t * blocks_per_tok,
                                                                     blocks_per_tok, scale)
                                         : ScalarDotQ8_0Single(q, kt_base + t * blocks_per_tok,
                                                               blocks_per_tok, scale);
                score_buf[t] = s;
                mt = MaxPreservingNan(mt, s);
            }
            const float mn = MaxPreservingNan(m_acc[m], mt);
            float* o = o_acc + m * dim;
            const float a = RescalePriorOnlineSoftmaxRow(m_acc[m], mn, o, dim);
            float lsum = 0.0F;
            if (use_avx2) {
                float* wt = score_buf + 4u * max_tlen;
                detail::Avx2ExpSubMaxAndSum(score_buf, mn, tlen, wt, &lsum);
                for (std::size_t t = 0; t < tlen; ++t) {
                    detail::Avx2AxpyQ8_0Single(wt[t], vt_base + t * blocks_per_tok, blocks_per_tok, o);
                }
            } else {
                for (std::size_t t = 0; t < tlen; ++t) {
                    const float w = std::exp(score_buf[t] - mn);
                    lsum += w;
                    ScalarAxpyQ8_0Single(w, vt_base + t * blocks_per_tok, blocks_per_tok, o);
                }
            }
            l_acc[m] = a * l_acc[m] + lsum;
            m_acc[m] = mn;
        }
    }
}

void ScalarUnpackQ4_0ToFp32(const SharedKvBlockQ4_0* src_blocks, float* dst_fp32,
                            std::size_t num_blocks) noexcept {
    for (std::size_t b = 0; b < num_blocks; ++b) {
        const float d = Fp16ToFp32(src_blocks[b].d_f16);
        float* dst = dst_fp32 + b * 32u;
        for (std::size_t j = 0; j < 16u; ++j) {
            const std::uint8_t byte = src_blocks[b].qs[j];
            dst[j] = static_cast<float>(static_cast<int>(byte & 0x0Fu) - 8) * d;
            dst[j + 16u] = static_cast<float>(static_cast<int>(byte >> 4u) - 8) * d;
        }
    }
}

void SweepQ4_0SpanOnlineSoftmax(const float* q_fp32,                // [M, D]
                                std::size_t num_queries,            // M
                                const SharedKvBlockQ4_0* k_h,       // [span_len, D / 32]
                                const SharedKvBlockQ4_0* v_h,       // [span_len, D / 32]
                                std::size_t span_len,
                                std::size_t dim,
                                std::size_t tile_tokens,
                                float scale,
                                bool use_avx2_f16c,
                                float* m_acc,                       // [M]
                                float* l_acc,                       // [M]
                                float* o_acc,                       // [M, D]
                                GqaThreadScratch& scratch) {
    if (span_len == 0u) {
        return;
    }
    const std::size_t blocks_per_tok = dim / 32u;
    const std::size_t tile = std::max<std::size_t>(16u, tile_tokens);
    if (use_avx2_f16c && num_queries >= 8u) {
        const std::size_t eff_tile =
            (num_queries >= 96u && dim >= 128u) ? std::min<std::size_t>(tile, 64u) : tile;
        const std::size_t eff_max_tlen = std::min(eff_tile, span_len);
        const std::size_t m8 = (num_queries / 8u) * 8u;
        float* q_t_all = EnsureScratchFloats(scratch.q_t, m8 * dim);
        float* o_t_all = EnsureScratchFloats(scratch.o_t, m8 * dim);
        float* k_tile_fp32 = EnsureScratchFloats(scratch.k_tile_fp32, eff_max_tlen * dim);
        float* v_tile_fp32 = EnsureScratchFloats(scratch.v_tile_fp32, eff_max_tlen * dim);
        float* score_scratch = EnsureScratchFloats(scratch.score_buf, 16u * eff_max_tlen);
        float* weight_scratch = EnsureScratchFloats(scratch.weight_buf, 4u * eff_max_tlen);

        PackPrepackedQueryAndOutputBlocksAvx2(q_fp32, m_acc, o_acc, m8, dim, q_t_all, o_t_all);
        for (std::size_t t0 = 0; t0 < span_len; t0 += eff_tile) {
            const std::size_t tlen = std::min(eff_tile, span_len - t0);
            detail::Avx2UnpackQ4_0ToFp32(k_h + t0 * blocks_per_tok, k_tile_fp32, tlen * blocks_per_tok);
            detail::Avx2UnpackQ4_0ToFp32(v_h + t0 * blocks_per_tok, v_tile_fp32, tlen * blocks_per_tok);
            DispatchPrepackedFp32TileAvx2(q_fp32, q_t_all, num_queries, k_tile_fp32, v_tile_fp32, tlen, dim, scale,
                                          m_acc, l_acc, o_t_all, o_acc, score_scratch, weight_scratch);
        }
        UnpackPrepackedOutputBlocksAvx2(o_t_all, m8, dim, o_acc, /*fuse_inverse_fwht32=*/false);
        return;
    }

    const std::size_t eff_tile = std::min<std::size_t>(tile, 64u);
    const std::size_t max_tlen = std::min(eff_tile, span_len);
    float* k_tile_fp32 = EnsureScratchFloats(scratch.k_tile_fp32, max_tlen * dim);
    float* v_tile_fp32 = EnsureScratchFloats(scratch.v_tile_fp32, max_tlen * dim);
    float* score_buf = EnsureScratchFloats(scratch.score_buf, max_tlen);

    for (std::size_t t0 = 0; t0 < span_len; t0 += eff_tile) {
        const std::size_t tlen = std::min(eff_tile, span_len - t0);
        if (use_avx2_f16c) {
            detail::Avx2UnpackQ4_0ToFp32(k_h + t0 * blocks_per_tok, k_tile_fp32, tlen * blocks_per_tok);
            detail::Avx2UnpackQ4_0ToFp32(v_h + t0 * blocks_per_tok, v_tile_fp32, tlen * blocks_per_tok);
        } else {
            ScalarUnpackQ4_0ToFp32(k_h + t0 * blocks_per_tok, k_tile_fp32, tlen * blocks_per_tok);
            ScalarUnpackQ4_0ToFp32(v_h + t0 * blocks_per_tok, v_tile_fp32, tlen * blocks_per_tok);
        }
        for (std::size_t m = 0; m < num_queries; ++m) {
            const float* q = q_fp32 + m * dim;
            float mt = -std::numeric_limits<float>::infinity();
            for (std::size_t t = 0; t < tlen; ++t) {
                const float* kt = k_tile_fp32 + t * dim;
                float s = 0.0F;
                for (std::size_t d = 0; d < dim; ++d) {
                    s += q[d] * kt[d];
                }
                s *= scale;
                score_buf[t] = s;
                mt = MaxPreservingNan(mt, s);
            }
            const float mn = MaxPreservingNan(m_acc[m], mt);
            float* o = o_acc + m * dim;
            const float a = RescalePriorOnlineSoftmaxRow(m_acc[m], mn, o, dim);
            float lsum = 0.0F;
            for (std::size_t t = 0; t < tlen; ++t) {
                const float w = std::exp(score_buf[t] - mn);
                lsum += w;
                const float* vt = v_tile_fp32 + t * dim;
                for (std::size_t d = 0; d < dim; ++d) {
                    o[d] += w * vt[d];
                }
            }
            l_acc[m] = a * l_acc[m] + lsum;
            m_acc[m] = mn;
        }
    }
}

void RunAcrossKvHeads(std::size_t num_kv_heads, GqaDecodeThreadPool* pool,
                      const std::function<void(std::size_t)>& fn) {
    if (pool != nullptr && pool->num_threads() > 1u && num_kv_heads > 1u) {
        pool->ParallelFor(num_kv_heads, fn);
    } else {
        for (std::size_t h_kv = 0; h_kv < num_kv_heads; ++h_kv) {
            fn(h_kv);
        }
    }
}

struct SplitKBlock {
    float* m = nullptr;
    float* l = nullptr;
    float* u = nullptr;  // Null only for split 0 when `borrow_fp32 == true`.
};

inline void ResetSplitKBlock(SplitKBlock b, std::size_t n, std::size_t dim) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        b.m[i] = -std::numeric_limits<float>::infinity();
        b.l[i] = 0.0F;
    }
    if (b.u != nullptr) {
        std::memset(b.u, 0, n * dim * sizeof(float));
    }
}

inline SplitKBlock GetSplitKBlock(const SplitKPlan& p, float* arena, std::size_t h, std::size_t s) noexcept {
    const std::size_t task = s * p.geom.num_kv_heads + h;
    float* const m = arena + task * p.scalar_pitch;
    const std::size_t skip = p.borrow_fp32 ? p.geom.num_kv_heads : 0u;
    float* const u = (task < skip)
                         ? nullptr
                         : (arena + p.tasks * p.scalar_pitch + (task - skip) * p.vector_pitch);
    return {m, m + p.rows, u};
}

template <class Fn>
inline void DispatchSplitK(GqaDecodeThreadPool* pool, std::size_t n, const Fn& fn) {
    if (pool != nullptr && pool->num_threads() > 1u && n > 1u) {
        pool->ParallelFor(n, fn);
    } else {
        for (std::size_t i = 0; i < n; ++i) {
            fn(i);
        }
    }
}

template <class Ops>
inline bool RunSplitK(const SplitKPlan& p, float* arena, std::size_t capacity,
                      GqaDecodeThreadPool* pool, const Ops& ops) noexcept {
    if (arena == nullptr || capacity < p.floats) {
        return false;
    }
    const std::size_t heads = p.geom.num_kv_heads;
    const std::size_t dim = p.geom.head_dim;
    const std::size_t n = p.geom.num_agents;
    const std::size_t g = p.groups;

    const auto finish = [&](std::size_t h, std::size_t a) {
        const std::size_t r = a * g;
        const SplitKBlock z = GetSplitKBlock(p, arena, h, 0u);
        SplitKBlock dst{z.m + r, z.l + r, z.u != nullptr ? (z.u + r * dim) : ops.output(h, a)};
        // Canonical ascending merge order across s = 1..S-1 (100% schedule-deterministic).
        for (std::size_t s = 1u; s < p.splits; ++s) {
            const SplitKBlock b = GetSplitKBlock(p, arena, h, s);
            for (std::size_t j = 0; j < g; ++j) {
                MergeOnlineSoftmaxRow(dst.m[j], dst.l[j], dst.u + j * dim,
                                      b.m[r + j], b.l[r + j], b.u + (r + j) * dim, dim);
            }
        }
        if (ops.suffix_len(a) > 0u) {
            if (p.splits == 1u) {
                ops.suffix(h, a, dst);
            } else {
                // Recycle just rows [r, r+g) of split 1 (already consumed above by this same (h, a) task).
                const SplitKBlock tmp = GetSplitKBlock(p, arena, h, 1u);
                const SplitKBlock tail{tmp.m + r, tmp.l + r, tmp.u + r * dim};
                ResetSplitKBlock(tail, g, dim);
                ops.suffix(h, a, tail);
                for (std::size_t j = 0; j < g; ++j) {
                    MergeOnlineSoftmaxRow(dst.m[j], dst.l[j], dst.u + j * dim,
                                          tail.m[j], tail.l[j], tail.u + j * dim, dim);
                }
            }
        }
        ops.store(h, a, dst);
    };

    try {
        DispatchSplitK(pool, p.tasks, [&](std::size_t task) {
            const std::size_t h = task % heads;
            const std::size_t s = task / heads;
            const SplitKBlock b = GetSplitKBlock(p, arena, h, s);
            ResetSplitKBlock(b, p.rows, dim);
            const SplitKRange span = PartitionSplitK(p, s);
            if (span.count > 0u) {
                ops.prefix(h, span, b);
            } else if (b.u == nullptr) {
                for (std::size_t a = 0; a < n; ++a) {
                    std::memset(ops.output(h, a), 0, g * dim * sizeof(float));
                }
            }
            if (p.splits == 1u) {
                for (std::size_t a = 0; a < n; ++a) {
                    finish(h, a);
                }
            }
        });
        if (p.splits > 1u) {
            DispatchSplitK(pool, heads * n, [&](std::size_t i) {
                finish(i % heads, i / heads);
            });
        }
        return true;
    } catch (...) {
        return false;
    }
}

template <class Ops, class ScanFn>
inline void RunPackedSplitKPrefix(const Ops& ops, std::size_t h, SplitKBlock b,
                                  GqaThreadScratch& sc, const ScanFn& scan) {
    const SplitKPlan& p = ops.p;
    const std::size_t stride = p.groups * p.geom.head_dim;
    if (b.u != nullptr) {
        scan(b);
        return;
    }
    b.u = EnsureScratchFloats(sc.o_acc, p.rows * p.geom.head_dim);
    std::memset(b.u, 0, p.rows * p.geom.head_dim * sizeof(float));
    scan(b);
    for (std::size_t a = 0; a < p.geom.num_agents; ++a) {
        std::memcpy(ops.output(h, a), b.u + a * stride, stride * sizeof(float));
    }
}

inline void StoreSplitKOutputRow(std::size_t out_offset,
                                 std::size_t dim, float l_val, const float* u_row,
                                 bool use_avx2, std::uint16_t* out_bf16, float* out_fp32) noexcept {
    const float inv_l = (l_val > 0.0F && std::isfinite(l_val)) ? (1.0F / l_val) : (std::isnan(l_val) ? std::numeric_limits<float>::quiet_NaN() : 0.0F);
    if (use_avx2) {
        detail::Avx2ScaleAndPackBf16(u_row, inv_l, dim,
                                     out_bf16 != nullptr ? (out_bf16 + out_offset) : nullptr,
                                     out_fp32 != nullptr ? (out_fp32 + out_offset) : nullptr);
    } else {
        if (out_fp32 != nullptr) {
            float* dst_f = out_fp32 + out_offset;
            for (std::size_t d = 0; d < dim; ++d) {
                dst_f[d] = u_row[d] * inv_l;
            }
        }
        if (out_bf16 != nullptr) {
            std::uint16_t* dst_b = out_bf16 + out_offset;
            for (std::size_t d = 0; d < dim; ++d) {
                dst_b[d] = Fp32ToBf16Rne(u_row[d] * inv_l);
            }
        }
    }
}

}  // namespace

bool MakeSplitKPlan(const SharedPrefixGqaGeometry& geom,
                    std::size_t threads,
                    bool borrow_fp32,
                    SplitKPlan& out) noexcept {
    out = {};
    if (threads == 0u || geom.num_agents == 0u || geom.num_kv_heads == 0u ||
        geom.num_q_heads == 0u || geom.head_dim == 0u ||
        (geom.num_q_heads % geom.num_kv_heads) != 0u) {
        return false;
    }
    SharedPrefixGqaGeometry g = geom;
    if (g.tile_tokens < 16u) {
        g.tile_tokens = 16u;
    }
    const std::size_t tile = g.tile_tokens;
    const std::size_t grain_tiles = 1u + 255u / tile;
    const std::size_t budget = (g.shared_len / tile) / grain_tiles;
    const std::size_t wanted = 1u + (threads - 1u) / g.num_kv_heads;
    const std::size_t s = (budget == 0u) ? 1u : std::min(wanted, budget);
    const std::size_t groups = g.num_q_heads / g.num_kv_heads;

    std::size_t rows = 0u, tasks = 0u, elems = 0u, full = 0u, plane = 0u, shared = 0u;
    constexpr std::size_t kPtrDiffMax = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
    constexpr std::size_t kSizeMax = std::numeric_limits<std::size_t>::max();
    if (!CheckedMul(g.num_agents, groups, &rows) ||
        !CheckedMul(g.num_kv_heads, s, &tasks) ||
        !CheckedMul(rows, g.head_dim, &elems) ||
        !CheckedMul(elems, g.num_kv_heads, &full) ||
        !CheckedMul(g.num_kv_heads, g.head_dim, &plane) ||
        !CheckedMul(plane, g.shared_len, &shared) ||
        full > kPtrDiffMax / sizeof(float) ||
        shared > kPtrDiffMax / sizeof(std::uint16_t) ||
        rows > (kSizeMax - 15u) / 2u ||
        elems > (kSizeMax - 15u)) {
        return false;
    }
    const std::size_t mp = ((2u * rows + 15u) / 16u) * 16u;
    const std::size_t vp = ((elems + 15u) / 16u) * 16u;
    std::size_t sm = 0u, sv = 0u;
    if (!CheckedMul(mp, tasks, &sm) ||
        !CheckedMul(vp, tasks - (borrow_fp32 ? g.num_kv_heads : 0u), &sv) ||
        sm > kSizeMax - sv ||
        (sm + sv) > kPtrDiffMax / sizeof(float)) {
        return false;
    }
    out = SplitKPlan{g, groups, rows, s, tasks, mp, vp, sm + sv, borrow_fp32};
    return true;
}

SplitKRange PartitionSplitK(const SplitKPlan& p, std::size_t split) noexcept {
    if (p.splits == 0u || split >= p.splits) {
        return {0u, 0u};
    }
    const std::size_t tile = p.geom.tile_tokens;
    const std::size_t full = p.geom.shared_len / tile;
    const std::size_t q = full / p.splits;
    const std::size_t r = full % p.splits;
    const std::size_t first = (split * q + std::min(split, r)) * tile;
    const std::size_t len = (q + (split < r ? 1u : 0u)) * tile;
    const std::size_t tail = (split + 1u == p.splits) ? (p.geom.shared_len % tile) : 0u;
    return {first, len + tail};
}

void MergeOnlineSoftmaxRow(float& m, float& l, float* u,
                           float mb, float lb, const float* ub,
                           std::size_t dim) noexcept {
    if (std::isnan(mb) || std::isnan(lb) || std::isnan(m) || std::isnan(l)) {
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        m = qnan;
        l = qnan;
        for (std::size_t d = 0; d < dim; ++d) {
            u[d] = qnan;
        }
        return;
    }
    if (lb == 0.0F) {
        return;
    }
    if (l == 0.0F) {
        m = mb;
        l = lb;
        std::memcpy(u, ub, dim * sizeof(float));
        return;
    }
    const float peak = (m < mb) ? mb : m;
    const float a = (m == peak) ? 1.0F : std::exp(m - peak);
    const float b = (mb == peak) ? 1.0F : std::exp(mb - peak);
    if (a == 0.0F) {
        for (std::size_t d = 0; d < dim; ++d) {
            u[d] = b * ub[d];
        }
    } else if (b == 0.0F) {
        for (std::size_t d = 0; d < dim; ++d) {
            u[d] = a * u[d];
        }
    } else {
        for (std::size_t d = 0; d < dim; ++d) {
            u[d] = a * u[d] + b * ub[d];
        }
    }
    l = a * l + b * lb;
    m = peak;
}

bool HasSharedPrefixAvx2FmaSupport() noexcept {
    static const bool supported = DetectAvx2FmaOnce();
    return supported;
}

[[nodiscard]] bool DetectAvx2FmaF16cOnce() noexcept {
    if (!HasSharedPrefixAvx2FmaSupport()) {
        return false;
    }
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        return false;
    }
    return (ecx & (1u << 29u)) != 0u;  // F16C
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86)) && !defined(_M_ARM64) && !defined(_M_ARM64EC)
    int info[4] = {0, 0, 0, 0};
    __cpuid(info, 1);
    return (info[2] & (1 << 29)) != 0;  // F16C
#else
    return false;
#endif
}

bool HasSharedPrefixAvx2FmaF16cSupport() noexcept {
    static const bool supported = DetectAvx2FmaF16cOnce();
    return supported;
}

float Fp16ToFp32(std::uint16_t h) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16u;
    const std::uint32_t exp = (h >> 10u) & 0x1Fu;
    const std::uint32_t mant = h & 0x03FFu;
    std::uint32_t out = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            // Subnormal binary16 -> normal FP32
            std::uint32_t m = mant;
            std::int32_t e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1u;
                --e;
            }
            m &= 0x03FFu;
            out = sign | (static_cast<std::uint32_t>(e + 127) << 23u) | (m << 13u);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant != 0u ? (0x00400000u | (mant << 13u)) : 0u);
    } else {
        out = sign | ((exp + 112u) << 23u) | (mant << 13u);
    }
    return std::bit_cast<float>(out);
}

std::uint16_t Fp32ToFp16Rne(float f) noexcept {
    const std::uint32_t x = std::bit_cast<std::uint32_t>(f);
    const std::uint32_t sign = (x >> 16u) & 0x8000u;
    const std::uint32_t exp = (x >> 23u) & 0xFFu;
    const std::uint32_t mant = x & 0x007FFFFFu;
    if (exp == 0xFFu) {
        return static_cast<std::uint16_t>(sign | 0x7C00u | (mant != 0u ? 0x0200u : 0u));
    }
    const std::int32_t e = static_cast<std::int32_t>(exp) - 127 + 15;
    if (e >= 31) {
        return static_cast<std::uint16_t>(sign | 0x7C00u);
    }
    if (e <= 0) {
        if (e < -10) {
            return static_cast<std::uint16_t>(sign);
        }
        const std::uint32_t m = mant | 0x00800000u;
        const std::uint32_t shift = static_cast<std::uint32_t>(14 - e);
        const std::uint32_t half = std::uint32_t{1} << (shift - 1u);
        const std::uint32_t round_mask = (std::uint32_t{1} << shift) - 1u;
        const std::uint32_t rem = m & round_mask;
        std::uint32_t sub = m >> shift;
        if (rem > half || (rem == half && (sub & 1u) != 0u)) {
            ++sub;
        }
        return static_cast<std::uint16_t>(sign | sub);
    }
    const std::uint32_t rem = mant & 0x1FFFu;
    std::uint32_t h = (static_cast<std::uint32_t>(e) << 10u) | (mant >> 13u);
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u) != 0u)) {
        ++h;
    }
    return static_cast<std::uint16_t>(sign | h);
}

namespace {

void ScalarFirHad32Transform128Impl(const float* src128, float* dst128, bool inverse,
                                    bool use_fir_interleave) noexcept {
    constexpr float kInvSqrt32 = 0.17677669529663689F;
    float buf[128];
    if (use_fir_interleave && !inverse) {
        // (Px)[32b + 16h + j] = x[b + 4j + 64h]
        for (std::size_t b = 0; b < 4u; ++b) {
            for (std::size_t h = 0; h < 2u; ++h) {
                for (std::size_t j = 0; j < 16u; ++j) {
                    buf[32u * b + 16u * h + j] = src128[b + 4u * j + 64u * h];
                }
            }
        }
    } else {
        std::memcpy(buf, src128, sizeof(buf));
    }

    auto fwht32 = [&](float* x) noexcept {
        for (std::size_t len = 1u; len < 32u; len <<= 1u) {
            const std::size_t step = len << 1u;
            for (std::size_t i = 0; i < 32u; i += step) {
                for (std::size_t j = 0; j < len; ++j) {
                    const float u = x[i + j];
                    const float v = x[i + j + len];
                    x[i + j] = u + v;
                    x[i + j + len] = u - v;
                }
            }
        }
        for (std::size_t j = 0; j < 32u; ++j) {
            x[j] *= kInvSqrt32;
        }
    };

    for (std::size_t b = 0; b < 4u; ++b) {
        float* seg = buf + 32u * b;
        if (inverse) {
            fwht32(seg);
        }
        if (use_fir_interleave) {
            const std::uint32_t mask = kFirHad32SignMasks[b];
            for (std::size_t j = 0; j < 32u; ++j) {
                if (((mask >> j) & 1u) != 0u) {
                    seg[j] = -seg[j];
                }
            }
        }
        if (!inverse) {
            fwht32(seg);
        }
    }

    if (use_fir_interleave && inverse) {
        for (std::size_t b = 0; b < 4u; ++b) {
            for (std::size_t h = 0; h < 2u; ++h) {
                for (std::size_t j = 0; j < 16u; ++j) {
                    dst128[b + 4u * j + 64u * h] = buf[32u * b + 16u * h + j];
                }
            }
        }
    } else {
        std::memcpy(dst128, buf, sizeof(buf));
    }
}

void ScalarPackQ4Block32(const float* x, SharedKvBlockQ4_0* out, float alpha) noexcept {
    float amax = 0.0F;
    std::size_t first = 0u;
    for (std::size_t i = 0; i < 32u; ++i) {
        const float v = x[i];
        if (!std::isfinite(v)) {
            out->d_f16 = 0x7E00u;
            std::memset(out->qs, 0, sizeof(out->qs));
            return;
        }
        const float av = std::fabs(v);
        if (i == 0u || av > amax) {
            amax = av;
            first = i;
        }
    }
    const float base_d = x[first] * (-0.125F);
    auto eval = [&](float scale, SharedKvBlockQ4_0& cand) noexcept -> float {
        std::uint16_t h = Fp32ToFp16Rne(scale);
        const bool overflowed = ((h & 0x7C00u) == 0x7C00u);
        if (overflowed) {
            // Clamp non-finite FP16 scale to signed max finite binary16 (+/-65504.0F) so
            // 0 * Inf = NaN can never poison trial selection or unpacked outputs.
            h = static_cast<std::uint16_t>((h & 0x8000u) | 0x7BFFu);
            scale = Fp16ToFp32(h);
        }
        const float inv = (std::fabs(scale) >= 1.17549435e-38F) ? (1.0F / scale) : 0.0F;
        const float d_eff = Fp16ToFp32(h);
        cand.d_f16 = h;
        std::uint8_t u[32];
        float sse = 0.0F;
        for (std::size_t i = 0; i < 32u; ++i) {
            const float qf = std::clamp(x[i] * inv + 8.5F, 0.0F, 15.0F);
            const int qi = static_cast<int>(qf);
            u[i] = static_cast<std::uint8_t>(qi);
            if (!overflowed) {
                const float recon = static_cast<float>(qi - 8) * d_eff;
                const float err = recon - x[i];
                sse += err * err;
            }
        }
        for (std::size_t j = 0; j < 16u; ++j) {
            cand.qs[j] = static_cast<std::uint8_t>(u[j] | (u[j + 16u] << 4u));
        }
        return overflowed ? std::numeric_limits<float>::infinity() : sse;
    };

    SharedKvBlockQ4_0 best{};
    float best_sse = eval(base_d * (alpha == 0.0F ? 1.0F : alpha), best);
    if (alpha == 0.0F) {
        constexpr float kAlphas[2] = {0.94F, 0.88F};
        for (const float a : kAlphas) {
            SharedKvBlockQ4_0 cand{};
            const float sse = eval(base_d * a, cand);
            const bool better = (!std::isfinite(best_sse) && std::isfinite(sse)) || (sse < best_sse);
            if (better) {
                best_sse = sse;
                best = cand;
            }
        }
    }
    *out = best;
}

}  // namespace

void ApplyFirHad32Transform128(const float* src128, float* dst128, bool inverse,
                               bool use_fir_interleave, bool allow_avx2) noexcept {
    if (src128 == nullptr || dst128 == nullptr) {
        return;
    }
    if (allow_avx2 && HasSharedPrefixAvx2FmaSupport()) {
        detail::Avx2FirHad32Transform128(src128, dst128, inverse, use_fir_interleave);
        return;
    }
    ScalarFirHad32Transform128Impl(src128, dst128, inverse, use_fir_interleave);
}

void QuantizeSharedKvBf16ToQ4_0(const std::uint16_t* src_bf16,
                                std::size_t num_kv_heads,
                                std::size_t shared_len,
                                std::size_t head_dim,
                                SharedKvBlockQ4_0* dst_blocks,
                                bool apply_hadamard32,
                                bool use_fir_interleave,
                                float alpha,
                                bool allow_avx2) noexcept {
    if (src_bf16 == nullptr || dst_blocks == nullptr || head_dim == 0u || (head_dim % 32u) != 0u) {
        return;
    }
    if (!std::isfinite(alpha) || alpha < 0.0F || alpha > 1.0F) {
        return;
    }
    if (use_fir_interleave && (!apply_hadamard32 || head_dim != 128u)) {
        return;
    }
    std::size_t total_rows = 0u;
    std::size_t total_blocks = 0u;
    const std::size_t blocks_per_row = head_dim / 32u;
    if (!CheckedMul(num_kv_heads, shared_len, &total_rows) ||
        !CheckedMul(total_rows, blocks_per_row, &total_blocks)) {
        return;
    }
    if (allow_avx2 && HasSharedPrefixAvx2FmaF16cSupport()) {
        detail::Avx2QuantizeRowBf16ToQ4_0(src_bf16, total_rows, head_dim, dst_blocks,
                                          apply_hadamard32, use_fir_interleave, alpha);
        return;
    }
    try {
        std::vector<float> in(head_dim);
        std::vector<float> tx(head_dim);
        for (std::size_t r = 0; r < total_rows; ++r) {
            const std::uint16_t* src = src_bf16 + r * head_dim;
            for (std::size_t d = 0; d < head_dim; ++d) {
                in[d] = Bf16ToFp32(src[d]);
            }
            if (use_fir_interleave) {
                ScalarFirHad32Transform128Impl(in.data(), tx.data(), /*inverse=*/false, /*use_fir_interleave=*/true);
            } else {
                std::memcpy(tx.data(), in.data(), head_dim * sizeof(float));
                if (apply_hadamard32) {
                    ApplyNormalizedFwht32InPlace(tx.data(), head_dim, /*allow_avx2=*/false);
                }
            }
            for (std::size_t b = 0; b < blocks_per_row; ++b) {
                ScalarPackQ4Block32(tx.data() + b * 32u, dst_blocks + r * blocks_per_row + b, alpha);
            }
        }
    } catch (...) {
        return;
    }
}

void ApplyNormalizedFwht32InPlace(float* data, std::size_t head_dim, bool allow_avx2) noexcept {
    if (data == nullptr || head_dim == 0u || (head_dim % 32u) != 0u) {
        return;
    }
    if (allow_avx2 && HasSharedPrefixAvx2FmaSupport()) {
        detail::Avx2Fwht32InPlace(data, head_dim / 32u);
        return;
    }
    constexpr float kInvSqrt32 = 0.17677669529663689F;  // 1.0f / sqrt(32.0f)
    for (std::size_t base = 0; base + 32u <= head_dim; base += 32u) {
        float* x = data + base;
        for (std::size_t len = 1u; len < 32u; len <<= 1u) {
            const std::size_t step = len << 1u;
            for (std::size_t i = 0; i < 32u; i += step) {
                for (std::size_t j = 0; j < len; ++j) {
                    const float u = x[i + j];
                    const float v = x[i + j + len];
                    x[i + j] = u + v;
                    x[i + j + len] = u - v;
                }
            }
        }
        for (std::size_t j = 0; j < 32u; ++j) {
            x[j] *= kInvSqrt32;
        }
    }
}

void QuantizeSharedKvBf16ToQ8_0(const std::uint16_t* src_bf16,
                                std::size_t num_kv_heads,
                                std::size_t shared_len,
                                std::size_t head_dim,
                                SharedKvBlockQ8_0* dst_blocks,
                                bool apply_hadamard32,
                                bool allow_avx2) noexcept {
    if (src_bf16 == nullptr || dst_blocks == nullptr || head_dim == 0u || (head_dim % 32u) != 0u) {
        return;
    }
    std::size_t total_vecs = 0u;
    std::size_t total_elems = 0u;
    std::size_t total_blocks = 0u;
    const std::size_t blocks_per_vec = head_dim / 32u;
    if (!CheckedMul(num_kv_heads, shared_len, &total_vecs) ||
        !CheckedMul(total_vecs, head_dim, &total_elems) ||
        !CheckedMul(total_vecs, blocks_per_vec, &total_blocks)) {
        return;
    }

    if (allow_avx2 && HasSharedPrefixAvx2FmaSupport()) {
        detail::Avx2QuantizeRowBf16ToQ8_0(src_bf16, total_blocks, dst_blocks, apply_hadamard32);
        return;
    }

    try {
        std::vector<float> tmp(head_dim);
        for (std::size_t v = 0; v < total_vecs; ++v) {
            const std::uint16_t* src = src_bf16 + v * head_dim;
            for (std::size_t d = 0; d < head_dim; ++d) {
                tmp[d] = Bf16ToFp32(src[d]);
            }
            if (apply_hadamard32) {
                ApplyNormalizedFwht32InPlace(tmp.data(), head_dim, /*allow_avx2=*/false);
            }
            SharedKvBlockQ8_0* dst = dst_blocks + v * blocks_per_vec;
            for (std::size_t b = 0; b < blocks_per_vec; ++b) {
                const float* seg = tmp.data() + b * 32u;
                float amax = 0.0F;
                bool any_nonfinite = false;
                for (std::size_t j = 0; j < 32u; ++j) {
                    const float val = seg[j];
                    if (!std::isfinite(val)) {
                        any_nonfinite = true;
                        break;
                    }
                    amax = std::max(amax, std::fabs(val));
                }
                if (any_nonfinite || !std::isfinite(amax)) {
                    // Fail-safe NaN poisoning without C++ [conv.fpint] UB; dequantizes `NaN * 0 = NaN`.
                    dst[b].d_bf16 = Fp32ToBf16Rne(std::numeric_limits<float>::quiet_NaN());
                    std::memset(dst[b].qs, 0, sizeof(dst[b].qs));
                    continue;
                }
                const float scale_raw = amax / 127.0F;
                const std::uint16_t scale_bf16 = Fp32ToBf16Rne(scale_raw);
                const float scale_eff = Bf16ToFp32(scale_bf16);
                const float inv_scale = (scale_eff > 0.0F && std::isfinite(scale_eff)) ? (1.0F / scale_eff) : 0.0F;
                dst[b].d_bf16 = scale_bf16;
                for (std::size_t j = 0; j < 32u; ++j) {
                    float scaled = seg[j] * inv_scale;
                    if (!std::isfinite(scaled)) {
                        scaled = (seg[j] >= 0.0F) ? 127.0F : -127.0F;
                    } else {
                        scaled = std::clamp(scaled, -127.0F, 127.0F);
                    }
                    const int q = static_cast<int>(std::nearbyint(scaled));
                    dst[b].qs[j] = static_cast<std::int8_t>(std::clamp(q, -127, 127));
                }
            }
        }
    } catch (...) {
        return;
    }
}

GqaDecodeThreadPool::GqaDecodeThreadPool(std::size_t num_threads)
    : GqaDecodeThreadPool(num_threads, {}) {}

GqaDecodeThreadPool::GqaDecodeThreadPool(std::size_t num_threads,
                                         const std::function<void(std::size_t)>& before_spawn) {
    const std::size_t extra = num_threads > 1u ? (num_threads - 1u) : 0u;
    try {
        workers_.reserve(extra);
        for (std::size_t i = 0; i < extra; ++i) {
            if (before_spawn) {
                before_spawn(i);
            }
            workers_.emplace_back([this, i]() { WorkerLoop(i); });
        }
    } catch (...) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++generation_;
        }
        cv_start_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) {
                t.join();
            }
        }
        throw;
    }
}

GqaDecodeThreadPool::~GqaDecodeThreadPool() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
        ++generation_;
    }
    cv_start_.notify_all();
    for (auto& t : workers_) {
        if (t.joinable()) {
            t.join();
        }
    }
}

void GqaDecodeThreadPool::ParallelFor(std::size_t num_tasks, const std::function<void(std::size_t)>& fn) {
    if (num_tasks == 0u) {
        return;
    }
    if (workers_.empty() || num_tasks == 1u) {
        for (std::size_t i = 0; i < num_tasks; ++i) {
            fn(i);
        }
        return;
    }

    // Serialize concurrent `ParallelFor` callers so `current_fn_` / `generation_` are never clobbered.
    std::lock_guard<std::mutex> dispatch_lock(dispatch_mu_);
    {
        std::lock_guard<std::mutex> err_lk(err_mu_);
        first_exception_ = nullptr;
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        current_fn_ = &fn;
        num_tasks_ = num_tasks;
        next_task_.store(0u, std::memory_order_relaxed);
        active_workers_ = workers_.size();
        ++generation_;
    }
    cv_start_.notify_all();

    while (true) {
        const std::size_t idx = next_task_.fetch_add(1u, std::memory_order_relaxed);
        if (idx >= num_tasks) {
            break;
        }
        try {
            fn(idx);
        } catch (...) {
            next_task_.store(num_tasks, std::memory_order_relaxed);
            std::lock_guard<std::mutex> err_lk(err_mu_);
            if (!first_exception_) {
                first_exception_ = std::current_exception();
            }
            break;
        }
    }

    // Always drain all worker threads before `fn` goes out of scope on stack unwind.
    {
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [this]() { return active_workers_ == 0u; });
        current_fn_ = nullptr;
    }

    std::exception_ptr rethrow_ex;
    {
        std::lock_guard<std::mutex> err_lk(err_mu_);
        rethrow_ex = first_exception_;
        first_exception_ = nullptr;
    }
    if (rethrow_ex) {
        std::rethrow_exception(rethrow_ex);
    }
}

void GqaDecodeThreadPool::WorkerLoop(std::size_t /*worker_id*/) {
    std::uint64_t seen_gen = 0;
    while (true) {
        const std::function<void(std::size_t)>* fn = nullptr;
        std::size_t limit = 0;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_start_.wait(lk, [this, seen_gen]() { return stop_ || generation_ != seen_gen; });
            if (stop_) {
                return;
            }
            seen_gen = generation_;
            fn = current_fn_;
            limit = num_tasks_;
        }

        while (true) {
            const std::size_t idx = next_task_.fetch_add(1u, std::memory_order_relaxed);
            if (idx >= limit) {
                break;
            }
            try {
                (*fn)(idx);
            } catch (...) {
                next_task_.store(limit, std::memory_order_relaxed);
                std::lock_guard<std::mutex> err_lk(err_mu_);
                if (!first_exception_) {
                    first_exception_ = std::current_exception();
                }
                break;
            }
        }

        {
            std::lock_guard<std::mutex> lk(mu_);
            if (--active_workers_ == 0u) {
                cv_done_.notify_one();
            }
        }
    }
}

std::size_t ComputeUncoalescedKvBytesBf16(const SharedPrefixGqaGeometry& geom,
                                          std::span<const std::size_t> suffix_lens) noexcept {
    std::size_t total_tok = 0u;
    for (std::size_t i = 0; i < geom.num_agents && i < suffix_lens.size(); ++i) {
        std::size_t seq_tok = 0u;
        if (!CheckedAdd(geom.shared_len, suffix_lens[i], &seq_tok) ||
            !CheckedAdd(total_tok, seq_tok, &total_tok)) {
            return 0u;
        }
    }
    std::size_t bytes_per_tok = 0u;
    std::size_t out = 0u;
    if (!CheckedMul3(2u * sizeof(std::uint16_t), geom.num_kv_heads, geom.head_dim, &bytes_per_tok) ||
        !CheckedMul(bytes_per_tok, total_tok, &out)) {
        return 0u;
    }
    return out;
}

std::size_t ComputeFusedKvBytesBf16(const SharedPrefixGqaGeometry& geom,
                                    std::span<const std::size_t> suffix_lens) noexcept {
    std::size_t suf_tok = 0u;
    for (std::size_t i = 0; i < geom.num_agents && i < suffix_lens.size(); ++i) {
        if (!CheckedAdd(suf_tok, suffix_lens[i], &suf_tok)) {
            return 0u;
        }
    }
    std::size_t fused_tok = 0u;
    std::size_t bytes_per_tok = 0u;
    std::size_t out = 0u;
    if (!CheckedAdd(geom.shared_len, suf_tok, &fused_tok) ||
        !CheckedMul3(2u * sizeof(std::uint16_t), geom.num_kv_heads, geom.head_dim, &bytes_per_tok) ||
        !CheckedMul(bytes_per_tok, fused_tok, &out)) {
        return 0u;
    }
    return out;
}

std::size_t ComputeFusedKvBytesQ8_0(const SharedPrefixGqaGeometry& geom,
                                    std::span<const std::size_t> suffix_lens) noexcept {
    std::size_t suf_tok = 0u;
    for (std::size_t i = 0; i < geom.num_agents && i < suffix_lens.size(); ++i) {
        if (!CheckedAdd(suf_tok, suffix_lens[i], &suf_tok)) {
            return 0u;
        }
    }
    const std::size_t blocks_per_tok = geom.head_dim / 32u;
    std::size_t shared_blocks = 0u;
    std::size_t shared_bytes = 0u;
    std::size_t suffix_elems = 0u;
    std::size_t suffix_bytes = 0u;
    std::size_t out = 0u;
    if (!CheckedMul3(geom.num_kv_heads, geom.shared_len, blocks_per_tok, &shared_blocks) ||
        !CheckedMul(2u * sizeof(SharedKvBlockQ8_0), shared_blocks, &shared_bytes) ||
        !CheckedMul3(geom.num_kv_heads, suf_tok, geom.head_dim, &suffix_elems) ||
        !CheckedMul(2u * sizeof(std::uint16_t), suffix_elems, &suffix_bytes) ||
        !CheckedAdd(shared_bytes, suffix_bytes, &out)) {
        return 0u;
    }
    return out;
}

std::size_t ComputeFusedKvBytesQ4_0(const SharedPrefixGqaGeometry& geom,
                                    std::span<const std::size_t> suffix_lens) noexcept {
    if (geom.head_dim == 0u || (geom.head_dim % 32u) != 0u) {
        return 0u;
    }
    std::size_t suf_tok = 0u;
    for (std::size_t i = 0; i < geom.num_agents && i < suffix_lens.size(); ++i) {
        if (!CheckedAdd(suf_tok, suffix_lens[i], &suf_tok)) {
            return 0u;
        }
    }
    const std::size_t blocks_per_tok = geom.head_dim / 32u;
    std::size_t shared_blocks = 0u;
    std::size_t shared_bytes = 0u;
    std::size_t suffix_elems = 0u;
    std::size_t suffix_bytes = 0u;
    std::size_t out = 0u;
    if (!CheckedMul3(geom.num_kv_heads, geom.shared_len, blocks_per_tok, &shared_blocks) ||
        !CheckedMul(2u * sizeof(SharedKvBlockQ4_0), shared_blocks, &shared_bytes) ||
        !CheckedMul3(geom.num_kv_heads, suf_tok, geom.head_dim, &suffix_elems) ||
        !CheckedMul(2u * sizeof(std::uint16_t), suffix_elems, &suffix_bytes) ||
        !CheckedAdd(shared_bytes, suffix_bytes, &out)) {
        return 0u;
    }
    return out;
}

bool ExecuteUncoalescedGqaDecodePerAgentBf16(const SharedPrefixGqaGeometry& geom,
                                             const std::uint16_t* q_agents_bf16,
                                             std::span<const std::uint16_t* const> k_shared_per_agent,
                                             std::span<const std::uint16_t* const> v_shared_per_agent,
                                             std::span<const std::uint16_t* const> k_suffix_per_agent,
                                             std::span<const std::uint16_t* const> v_suffix_per_agent,
                                             std::span<const std::size_t> suffix_lens,
                                             std::uint16_t* out_bf16,
                                             float* out_fp32,
                                             GqaDecodeThreadPool* pool,
                                             bool allow_avx2) noexcept {
    if (!ValidateGeometryCommon(geom, k_suffix_per_agent, v_suffix_per_agent, suffix_lens, q_agents_bf16, out_bf16,
                                out_fp32)) {
        return false;
    }
    if (geom.shared_len > 0u) {
        if (k_shared_per_agent.size() != geom.num_agents || v_shared_per_agent.size() != geom.num_agents) {
            return false;
        }
        for (std::size_t ag = 0; ag < geom.num_agents; ++ag) {
            if (k_shared_per_agent[ag] == nullptr || v_shared_per_agent[ag] == nullptr) {
                return false;
            }
        }
    }

    try {
        const std::size_t n_agents = geom.num_agents;
        const std::size_t h_q = geom.num_q_heads;
        const std::size_t h_kv = geom.num_kv_heads;
        const std::size_t groups = h_q / h_kv;
        const std::size_t dim = geom.head_dim;
        const float scale = 1.0F / std::sqrt(static_cast<float>(dim));
        const bool use_avx2 = allow_avx2 && HasSharedPrefixAvx2FmaSupport();

        RunAcrossKvHeads(h_kv, pool, [&](std::size_t kv_idx) {
            ScopedGqaScratch scratch_guard;
            GqaThreadScratch& scratch = scratch_guard.get();
            float* q_buf = EnsureScratchFloats(scratch.q_unrot, groups * dim);
            float* m_acc = EnsureScratchFloats(scratch.m_acc, groups);
            float* l_acc = EnsureScratchFloats(scratch.l_acc, groups);
            float* o_acc = EnsureScratchFloats(scratch.o_acc, groups * dim);

            for (std::size_t ag = 0; ag < n_agents; ++ag) {
                const std::size_t q_base_head = kv_idx * groups;
                const std::uint16_t* q_ag_src = q_agents_bf16 + (ag * h_q + q_base_head) * dim;
                if (use_avx2) {
                    detail::Avx2UnpackBf16ToFp32(q_ag_src, q_buf, groups * dim);
                } else {
                    for (std::size_t i = 0; i < groups * dim; ++i) {
                        q_buf[i] = Bf16ToFp32(q_ag_src[i]);
                    }
                }
                for (std::size_t g = 0; g < groups; ++g) {
                    m_acc[g] = -std::numeric_limits<float>::infinity();
                    l_acc[g] = 0.0F;
                }
                std::memset(o_acc, 0, groups * dim * sizeof(float));

                if (geom.shared_len > 0u) {
                    const std::uint16_t* k_sh_h = k_shared_per_agent[ag] + kv_idx * geom.shared_len * dim;
                    const std::uint16_t* v_sh_h = v_shared_per_agent[ag] + kv_idx * geom.shared_len * dim;
                    SweepBf16SpanOnlineSoftmax(q_buf, groups, k_sh_h, v_sh_h, geom.shared_len, dim,
                                               geom.tile_tokens, scale, use_avx2, m_acc, l_acc,
                                               o_acc, scratch);
                }

                const std::size_t slen = suffix_lens[ag];
                if (slen > 0u) {
                    const std::uint16_t* k_suf_h = k_suffix_per_agent[ag] + kv_idx * slen * dim;
                    const std::uint16_t* v_suf_h = v_suffix_per_agent[ag] + kv_idx * slen * dim;
                    SweepBf16SpanOnlineSoftmax(q_buf, groups, k_suf_h, v_suf_h, slen, dim, geom.tile_tokens,
                                               scale, use_avx2, m_acc, l_acc, o_acc, scratch);
                }

                for (std::size_t g = 0; g < groups; ++g) {
                    const float inv_l = 1.0F / l_acc[g];
                    const float* o_src = o_acc + g * dim;
                    const std::size_t out_offset = (ag * h_q + q_base_head + g) * dim;
                    if (use_avx2) {
                        detail::Avx2ScaleAndPackBf16(o_src, inv_l, dim,
                                                     out_bf16 != nullptr ? (out_bf16 + out_offset) : nullptr,
                                                     out_fp32 != nullptr ? (out_fp32 + out_offset) : nullptr);
                    } else {
                        if (out_fp32 != nullptr) {
                            float* dst_f = out_fp32 + out_offset;
                            for (std::size_t d = 0; d < dim; ++d) {
                                dst_f[d] = o_src[d] * inv_l;
                            }
                        }
                        if (out_bf16 != nullptr) {
                            std::uint16_t* dst_b = out_bf16 + out_offset;
                            for (std::size_t d = 0; d < dim; ++d) {
                                dst_b[d] = Fp32ToBf16Rne(o_src[d] * inv_l);
                            }
                        }
                    }
                }
            }
        });
        return true;
    } catch (...) {
        return false;
    }
}

bool ExecuteUncoalescedGqaDecodeBf16(const SharedPrefixGqaGeometry& geom,
                                     const std::uint16_t* q_agents_bf16,
                                     const std::uint16_t* k_shared_bf16,
                                     const std::uint16_t* v_shared_bf16,
                                     std::span<const std::uint16_t* const> k_suffix_per_agent,
                                     std::span<const std::uint16_t* const> v_suffix_per_agent,
                                     std::span<const std::size_t> suffix_lens,
                                     std::uint16_t* out_bf16,
                                     float* out_fp32,
                                     GqaDecodeThreadPool* pool,
                                     bool allow_avx2) noexcept {
    if (geom.shared_len > 0u && (k_shared_bf16 == nullptr || v_shared_bf16 == nullptr)) {
        return false;
    }
    try {
        std::vector<const std::uint16_t*> k_ptrs(geom.num_agents, k_shared_bf16);
        std::vector<const std::uint16_t*> v_ptrs(geom.num_agents, v_shared_bf16);
        return ExecuteUncoalescedGqaDecodePerAgentBf16(geom, q_agents_bf16, k_ptrs, v_ptrs, k_suffix_per_agent,
                                                       v_suffix_per_agent, suffix_lens, out_bf16, out_fp32, pool,
                                                       allow_avx2);
    } catch (...) {
        return false;
    }
}

bool ExecuteSharedPrefixGqaDecodeBf16(const SharedPrefixGqaGeometry& geom,
                                      const std::uint16_t* q_agents_bf16,
                                      const std::uint16_t* k_shared_bf16,
                                      const std::uint16_t* v_shared_bf16,
                                      std::span<const std::uint16_t* const> k_suffix_per_agent,
                                      std::span<const std::uint16_t* const> v_suffix_per_agent,
                                      std::span<const std::size_t> suffix_lens,
                                      std::uint16_t* out_bf16,
                                      float* out_fp32,
                                      GqaDecodeThreadPool* pool,
                                      bool allow_avx2) noexcept {
    if (!ValidateGeometryCommon(geom, k_suffix_per_agent, v_suffix_per_agent, suffix_lens, q_agents_bf16, out_bf16,
                                out_fp32)) {
        return false;
    }
    if (geom.shared_len > 0u && (k_shared_bf16 == nullptr || v_shared_bf16 == nullptr)) {
        return false;
    }

    try {
        const std::size_t n_agents = geom.num_agents;
        const std::size_t h_q = geom.num_q_heads;
        const std::size_t h_kv = geom.num_kv_heads;
        const std::size_t groups = h_q / h_kv;
        const std::size_t m_total = n_agents * groups;
        const std::size_t dim = geom.head_dim;
        const float scale = 1.0F / std::sqrt(static_cast<float>(dim));
        const bool use_avx2 = allow_avx2 && HasSharedPrefixAvx2FmaSupport();

        const std::size_t n_threads = (pool != nullptr) ? pool->num_threads() : 1u;
        SplitKPlan sk_plan{};
        const bool try_splitk =
            (n_threads > h_kv) && (geom.shared_len >= 512u) &&
            MakeSplitKPlan(geom, n_threads, /*borrow_fp32=*/(out_fp32 != nullptr), sk_plan) &&
            (sk_plan.splits > 1u);
        if (try_splitk) {
            ScopedGqaScratch arena_guard;
            float* const arena_ptr = EnsureScratchFloats(arena_guard.get().splitk_arena, sk_plan.floats);
            const std::size_t arena_cap = arena_guard.get().splitk_arena.size();
            struct Bf16SplitKOps {
                const SplitKPlan& p;
                const std::uint16_t* q;
                const std::uint16_t* k;
                const std::uint16_t* v;
                std::span<const std::uint16_t* const> ks;
                std::span<const std::uint16_t* const> vs;
                std::span<const std::size_t> lens;
                std::uint16_t* out_bf16;
                float* out_fp32;
                float scale;
                bool use_avx2;

                [[nodiscard]] std::size_t offset(std::size_t h, std::size_t a) const noexcept {
                    return (a * p.geom.num_q_heads + h * p.groups) * p.geom.head_dim;
                }
                [[nodiscard]] float* output(std::size_t h, std::size_t a) const noexcept {
                    return (out_fp32 != nullptr) ? (out_fp32 + offset(h, a)) : nullptr;
                }
                [[nodiscard]] std::size_t suffix_len(std::size_t a) const noexcept { return lens[a]; }
                void prefix(std::size_t h, SplitKRange span, SplitKBlock b) const {
                    ScopedGqaScratch sc_guard;
                    GqaThreadScratch& sc = sc_guard.get();
                    const std::size_t d = p.geom.head_dim;
                    const std::size_t stride = p.groups * d;
                    float* const q_packed = EnsureScratchFloats(sc.q_unrot, p.rows * d);
                    for (std::size_t a = 0; a < p.geom.num_agents; ++a) {
                        const std::uint16_t* q_src = q + offset(h, a);
                        float* q_dst = q_packed + a * stride;
                        if (use_avx2) {
                            detail::Avx2UnpackBf16ToFp32(q_src, q_dst, stride);
                        } else {
                            for (std::size_t i = 0; i < stride; ++i) {
                                q_dst[i] = Bf16ToFp32(q_src[i]);
                            }
                        }
                    }
                    const std::size_t start = h * p.geom.shared_len + span.begin;
                    RunPackedSplitKPrefix(*this, h, b, sc, [&](SplitKBlock acc) {
                        SweepBf16SpanOnlineSoftmax(q_packed, p.rows, k + start * d, v + start * d,
                                                   span.count, d, p.geom.tile_tokens, scale, use_avx2,
                                                   acc.m, acc.l, acc.u, sc);
                    });
                }
                void suffix(std::size_t h, std::size_t a, SplitKBlock b) const {
                    ScopedGqaScratch sc_guard;
                    GqaThreadScratch& sc = sc_guard.get();
                    const std::size_t d = p.geom.head_dim;
                    const std::size_t stride = p.groups * d;
                    float* const q_packed = EnsureScratchFloats(sc.q_unrot, stride);
                    const std::uint16_t* q_src = q + offset(h, a);
                    if (use_avx2) {
                        detail::Avx2UnpackBf16ToFp32(q_src, q_packed, stride);
                    } else {
                        for (std::size_t i = 0; i < stride; ++i) {
                            q_packed[i] = Bf16ToFp32(q_src[i]);
                        }
                    }
                    const std::size_t start = h * lens[a] * d;
                    SweepBf16SpanOnlineSoftmax(q_packed, p.groups, ks[a] + start, vs[a] + start,
                                               lens[a], d, p.geom.tile_tokens, scale, use_avx2,
                                               b.m, b.l, b.u, sc);
                }
                void store(std::size_t h, std::size_t a, SplitKBlock b) const noexcept {
                    const std::size_t d = p.geom.head_dim;
                    const std::size_t base_off = offset(h, a);
                    for (std::size_t j = 0; j < p.groups; ++j) {
                        StoreSplitKOutputRow(base_off + j * d, d, b.l[j], b.u + j * d,
                                             use_avx2, out_bf16, out_fp32);
                    }
                }
            };
            const Bf16SplitKOps ops{sk_plan, q_agents_bf16, k_shared_bf16, v_shared_bf16,
                                    k_suffix_per_agent, v_suffix_per_agent, suffix_lens,
                                    out_bf16, out_fp32, scale, use_avx2};
            return RunSplitK(sk_plan, arena_ptr, arena_cap, pool, ops);
        }

        RunAcrossKvHeads(h_kv, pool, [&](std::size_t kv_idx) {
            ScopedGqaScratch scratch_guard;
            GqaThreadScratch& scratch = scratch_guard.get();
            const std::size_t q_base_head = kv_idx * groups;
            float* q_packed = EnsureScratchFloats(scratch.q_unrot, m_total * dim);
            float* m_acc = EnsureScratchFloats(scratch.m_acc, m_total);
            float* l_acc = EnsureScratchFloats(scratch.l_acc, m_total);
            float* o_acc = EnsureScratchFloats(scratch.o_acc, m_total * dim);
            for (std::size_t m = 0; m < m_total; ++m) {
                m_acc[m] = -std::numeric_limits<float>::infinity();
                l_acc[m] = 0.0F;
            }
            std::memset(o_acc, 0, m_total * dim * sizeof(float));

            for (std::size_t ag = 0; ag < n_agents; ++ag) {
                const std::uint16_t* q_src = q_agents_bf16 + (ag * h_q + q_base_head) * dim;
                float* q_dst = q_packed + (ag * groups) * dim;
                if (use_avx2) {
                    detail::Avx2UnpackBf16ToFp32(q_src, q_dst, groups * dim);
                } else {
                    for (std::size_t i = 0; i < groups * dim; ++i) {
                        q_dst[i] = Bf16ToFp32(q_src[i]);
                    }
                }
            }

            // Stage 1: Single L2-tiled shared-prefix KV sweep across ALL `N * G` queries simultaneously.
            if (geom.shared_len > 0u) {
                const std::uint16_t* k_sh_h = k_shared_bf16 + kv_idx * geom.shared_len * dim;
                const std::uint16_t* v_sh_h = v_shared_bf16 + kv_idx * geom.shared_len * dim;
                SweepBf16SpanOnlineSoftmax(q_packed, m_total, k_sh_h, v_sh_h, geom.shared_len, dim,
                                           geom.tile_tokens, scale, use_avx2, m_acc, l_acc,
                                           o_acc, scratch);
            }

            // Stage 2: Per-agent divergent suffix sweep merged seamlessly into `(m_acc, l_acc, o_acc)`.
            for (std::size_t ag = 0; ag < n_agents; ++ag) {
                const std::size_t slen = suffix_lens[ag];
                const std::size_t ag_off = ag * groups;
                if (slen > 0u) {
                    const std::uint16_t* k_suf_h = k_suffix_per_agent[ag] + kv_idx * slen * dim;
                    const std::uint16_t* v_suf_h = v_suffix_per_agent[ag] + kv_idx * slen * dim;
                    SweepBf16SpanOnlineSoftmax(q_packed + ag_off * dim, groups, k_suf_h, v_suf_h, slen, dim,
                                               geom.tile_tokens, scale, use_avx2, m_acc + ag_off,
                                               l_acc + ag_off, o_acc + ag_off * dim, scratch);
                }

                for (std::size_t g = 0; g < groups; ++g) {
                    const float l_val = l_acc[ag_off + g];
                    const float inv_l = (l_val > 0.0F && std::isfinite(l_val))
                                            ? (1.0F / l_val)
                                            : (std::isnan(l_val) ? std::numeric_limits<float>::quiet_NaN() : 0.0F);
                    const float* o_src = o_acc + (ag_off + g) * dim;
                    const std::size_t out_offset = (ag * h_q + q_base_head + g) * dim;
                    if (use_avx2) {
                        detail::Avx2ScaleAndPackBf16(o_src, inv_l, dim,
                                                     out_bf16 != nullptr ? (out_bf16 + out_offset) : nullptr,
                                                     out_fp32 != nullptr ? (out_fp32 + out_offset) : nullptr);
                    } else {
                        if (out_fp32 != nullptr) {
                            float* dst_f = out_fp32 + out_offset;
                            for (std::size_t d = 0; d < dim; ++d) {
                                dst_f[d] = o_src[d] * inv_l;
                            }
                        }
                        if (out_bf16 != nullptr) {
                            std::uint16_t* dst_b = out_bf16 + out_offset;
                            for (std::size_t d = 0; d < dim; ++d) {
                                dst_b[d] = Fp32ToBf16Rne(o_src[d] * inv_l);
                            }
                        }
                    }
                }
            }
        });
        return true;
    } catch (...) {
        return false;
    }
}

bool ExecuteSharedPrefixGqaDecodeQ8_0(const SharedPrefixGqaGeometry& geom,
                                      const std::uint16_t* q_agents_bf16,
                                      const SharedKvBlockQ8_0* k_shared_q8,
                                      const SharedKvBlockQ8_0* v_shared_q8,
                                      std::span<const std::uint16_t* const> k_suffix_per_agent,
                                      std::span<const std::uint16_t* const> v_suffix_per_agent,
                                      std::span<const std::size_t> suffix_lens,
                                      std::uint16_t* out_bf16,
                                      float* out_fp32,
                                      bool hadamard32_rotated,
                                      GqaDecodeThreadPool* pool,
                                      bool allow_avx2) noexcept {
    if (!ValidateGeometryCommon(geom, k_suffix_per_agent, v_suffix_per_agent, suffix_lens, q_agents_bf16, out_bf16,
                                out_fp32)) {
        return false;
    }
    if ((geom.head_dim % 32u) != 0u) {
        return false;
    }
    if (geom.shared_len > 0u && (k_shared_q8 == nullptr || v_shared_q8 == nullptr)) {
        return false;
    }

    try {
        const std::size_t n_agents = geom.num_agents;
        const std::size_t h_q = geom.num_q_heads;
        const std::size_t h_kv = geom.num_kv_heads;
        const std::size_t groups = h_q / h_kv;
        const std::size_t m_total = n_agents * groups;
        const std::size_t dim = geom.head_dim;
        const std::size_t blocks_per_tok = dim / 32u;
        const float scale = 1.0F / std::sqrt(static_cast<float>(dim));
        const bool use_avx2 = allow_avx2 && HasSharedPrefixAvx2FmaSupport();

        const std::size_t n_threads = (pool != nullptr) ? pool->num_threads() : 1u;
        SplitKPlan sk_plan{};
        const bool try_splitk =
            (n_threads > h_kv) && (geom.shared_len >= 512u) &&
            MakeSplitKPlan(geom, n_threads, /*borrow_fp32=*/(out_fp32 != nullptr), sk_plan) &&
            (sk_plan.splits > 1u);
        if (try_splitk) {
            ScopedGqaScratch arena_guard;
            float* const arena_ptr = EnsureScratchFloats(arena_guard.get().splitk_arena, sk_plan.floats);
            const std::size_t arena_cap = arena_guard.get().splitk_arena.size();
            struct Q8SplitKOps {
                const SplitKPlan& p;
                const std::uint16_t* q;
                const SharedKvBlockQ8_0* k8;
                const SharedKvBlockQ8_0* v8;
                std::span<const std::uint16_t* const> ks;
                std::span<const std::uint16_t* const> vs;
                std::span<const std::size_t> lens;
                std::uint16_t* out_bf16;
                float* out_fp32;
                float scale;
                bool hadamard32_rotated;
                bool use_avx2;

                [[nodiscard]] std::size_t offset(std::size_t h, std::size_t a) const noexcept {
                    return (a * p.geom.num_q_heads + h * p.groups) * p.geom.head_dim;
                }
                [[nodiscard]] float* output(std::size_t h, std::size_t a) const noexcept {
                    return (out_fp32 != nullptr) ? (out_fp32 + offset(h, a)) : nullptr;
                }
                [[nodiscard]] std::size_t suffix_len(std::size_t a) const noexcept { return lens[a]; }
                void prefix(std::size_t h, SplitKRange span, SplitKBlock b) const {
                    ScopedGqaScratch sc_guard;
                    GqaThreadScratch& sc = sc_guard.get();
                    const std::size_t d = p.geom.head_dim;
                    const std::size_t blocks_tok = d / 32u;
                    const std::size_t stride = p.groups * d;
                    float* const q_unrot = EnsureScratchFloats(sc.q_unrot, p.rows * d);
                    float* const q_scan = hadamard32_rotated ? EnsureScratchFloats(sc.q_rot, p.rows * d) : nullptr;
                    for (std::size_t a = 0; a < p.geom.num_agents; ++a) {
                        const std::uint16_t* q_src = q + offset(h, a);
                        float* q_dst = q_unrot + a * stride;
                        if (use_avx2) {
                            detail::Avx2UnpackBf16ToFp32(q_src, q_dst, stride);
                            if (q_scan != nullptr) {
                                detail::Avx2Fwht32Copy(q_dst, q_scan + a * stride, p.groups * blocks_tok);
                            }
                        } else {
                            for (std::size_t i = 0; i < stride; ++i) {
                                q_dst[i] = Bf16ToFp32(q_src[i]);
                            }
                        }
                    }
                    const float* q_for_shared = q_unrot;
                    if (hadamard32_rotated) {
                        if (!use_avx2) {
                            std::memcpy(q_scan, q_unrot, p.rows * d * sizeof(float));
                            ApplyNormalizedFwht32InPlace(q_scan, p.rows * d, /*allow_avx2=*/false);
                        }
                        q_for_shared = q_scan;
                    }
                    const std::size_t blk_start = (h * p.geom.shared_len + span.begin) * blocks_tok;
                    const bool fused_inv_fwht = hadamard32_rotated && use_avx2 && (p.rows >= 8u);
                    RunPackedSplitKPrefix(*this, h, b, sc, [&](SplitKBlock acc) {
                        SweepQ8_0SpanOnlineSoftmax(q_for_shared, p.rows, k8 + blk_start, v8 + blk_start,
                                                   span.count, d, p.geom.tile_tokens, scale, use_avx2,
                                                   fused_inv_fwht, acc.m, acc.l, acc.u, sc);
                        // Inverse-rotate once per partial numerator before MergeOnlineSoftmaxRow; never rotate suffix!
                        if (hadamard32_rotated && !fused_inv_fwht) {
                            ApplyNormalizedFwht32InPlace(acc.u, p.rows * d, use_avx2);
                        }
                    });
                }
                void suffix(std::size_t h, std::size_t a, SplitKBlock b) const {
                    ScopedGqaScratch sc_guard;
                    GqaThreadScratch& sc = sc_guard.get();
                    const std::size_t d = p.geom.head_dim;
                    const std::size_t stride = p.groups * d;
                    float* const q_unrot = EnsureScratchFloats(sc.q_unrot, stride);
                    const std::uint16_t* q_src = q + offset(h, a);
                    if (use_avx2) {
                        detail::Avx2UnpackBf16ToFp32(q_src, q_unrot, stride);
                    } else {
                        for (std::size_t i = 0; i < stride; ++i) {
                            q_unrot[i] = Bf16ToFp32(q_src[i]);
                        }
                    }
                    const std::size_t start = h * lens[a] * d;
                    SweepBf16SpanOnlineSoftmax(q_unrot, p.groups, ks[a] + start, vs[a] + start,
                                               lens[a], d, p.geom.tile_tokens, scale, use_avx2,
                                               b.m, b.l, b.u, sc);
                }
                void store(std::size_t h, std::size_t a, SplitKBlock b) const noexcept {
                    const std::size_t d = p.geom.head_dim;
                    const std::size_t base_off = offset(h, a);
                    for (std::size_t j = 0; j < p.groups; ++j) {
                        StoreSplitKOutputRow(base_off + j * d, d, b.l[j], b.u + j * d,
                                             use_avx2, out_bf16, out_fp32);
                    }
                }
            };
            const Q8SplitKOps ops{sk_plan, q_agents_bf16, k_shared_q8, v_shared_q8,
                                  k_suffix_per_agent, v_suffix_per_agent, suffix_lens,
                                  out_bf16, out_fp32, scale, hadamard32_rotated, use_avx2};
            return RunSplitK(sk_plan, arena_ptr, arena_cap, pool, ops);
        }

        RunAcrossKvHeads(h_kv, pool, [&](std::size_t kv_idx) {
            ScopedGqaScratch scratch_guard;
            GqaThreadScratch& scratch = scratch_guard.get();
            const std::size_t q_base_head = kv_idx * groups;
            float* q_unrot = EnsureScratchFloats(scratch.q_unrot, m_total * dim);
            float* m_acc = EnsureScratchFloats(scratch.m_acc, m_total);
            float* l_acc = EnsureScratchFloats(scratch.l_acc, m_total);
            float* o_acc = EnsureScratchFloats(scratch.o_acc, m_total * dim);
            for (std::size_t m = 0; m < m_total; ++m) {
                m_acc[m] = -std::numeric_limits<float>::infinity();
                l_acc[m] = 0.0F;
            }
            std::memset(o_acc, 0, m_total * dim * sizeof(float));

            float* q_scan = (geom.shared_len > 0u && hadamard32_rotated)
                                ? EnsureScratchFloats(scratch.q_rot, m_total * dim)
                                : nullptr;

            for (std::size_t ag = 0; ag < n_agents; ++ag) {
                const std::uint16_t* q_src = q_agents_bf16 + (ag * h_q + q_base_head) * dim;
                float* q_dst = q_unrot + (ag * groups) * dim;
                if (use_avx2) {
                    detail::Avx2UnpackBf16ToFp32(q_src, q_dst, groups * dim);
                    if (q_scan != nullptr) {
                        detail::Avx2Fwht32Copy(q_dst, q_scan + (ag * groups) * dim, groups * blocks_per_tok);
                    }
                } else {
                    for (std::size_t i = 0; i < groups * dim; ++i) {
                        q_dst[i] = Bf16ToFp32(q_src[i]);
                    }
                }
            }

            // Stage 1: Single L2-tiled `Q8_0` / `KVarN-Q8_0` shared-prefix sweep across all `N * G` queries.
            if (geom.shared_len > 0u) {
                const float* q_for_shared = q_unrot;
                if (hadamard32_rotated) {
                    if (!use_avx2) {
                        std::memcpy(q_scan, q_unrot, m_total * dim * sizeof(float));
                        ApplyNormalizedFwht32InPlace(q_scan, m_total * dim, /*allow_avx2=*/false);
                    }
                    q_for_shared = q_scan;
                }

                const SharedKvBlockQ8_0* k_sh_h = k_shared_q8 + kv_idx * geom.shared_len * blocks_per_tok;
                const SharedKvBlockQ8_0* v_sh_h = v_shared_q8 + kv_idx * geom.shared_len * blocks_per_tok;
                const bool fused_inv_fwht = hadamard32_rotated && use_avx2 && (m_total >= 8u);
                SweepQ8_0SpanOnlineSoftmax(q_for_shared, m_total, k_sh_h, v_sh_h, geom.shared_len, dim,
                                           geom.tile_tokens, scale, use_avx2, fused_inv_fwht, m_acc, l_acc,
                                           o_acc, scratch);

                if (hadamard32_rotated && !fused_inv_fwht) {
                    ApplyNormalizedFwht32InPlace(o_acc, m_total * dim, use_avx2);
                }
            }

            // Stage 2: Unrotated BF16 per-agent divergent suffix merged via exact online softmax `(m, l, o)`.
            for (std::size_t ag = 0; ag < n_agents; ++ag) {
                const std::size_t slen = suffix_lens[ag];
                const std::size_t ag_off = ag * groups;
                if (slen > 0u) {
                    const std::uint16_t* k_suf_h = k_suffix_per_agent[ag] + kv_idx * slen * dim;
                    const std::uint16_t* v_suf_h = v_suffix_per_agent[ag] + kv_idx * slen * dim;
                    SweepBf16SpanOnlineSoftmax(q_unrot + ag_off * dim, groups, k_suf_h, v_suf_h, slen, dim,
                                               geom.tile_tokens, scale, use_avx2, m_acc + ag_off,
                                               l_acc + ag_off, o_acc + ag_off * dim, scratch);
                }

                for (std::size_t g = 0; g < groups; ++g) {
                    const float l_val = l_acc[ag_off + g];
                    const float inv_l = (l_val > 0.0F && std::isfinite(l_val))
                                            ? (1.0F / l_val)
                                            : (std::isnan(l_val) ? std::numeric_limits<float>::quiet_NaN() : 0.0F);
                    const float* o_src = o_acc + (ag_off + g) * dim;
                    const std::size_t out_offset = (ag * h_q + q_base_head + g) * dim;
                    if (use_avx2) {
                        detail::Avx2ScaleAndPackBf16(o_src, inv_l, dim,
                                                     out_bf16 != nullptr ? (out_bf16 + out_offset) : nullptr,
                                                     out_fp32 != nullptr ? (out_fp32 + out_offset) : nullptr);
                    } else {
                        if (out_fp32 != nullptr) {
                            float* dst_f = out_fp32 + out_offset;
                            for (std::size_t d = 0; d < dim; ++d) {
                                dst_f[d] = o_src[d] * inv_l;
                            }
                        }
                        if (out_bf16 != nullptr) {
                            std::uint16_t* dst_b = out_bf16 + out_offset;
                            for (std::size_t d = 0; d < dim; ++d) {
                                dst_b[d] = Fp32ToBf16Rne(o_src[d] * inv_l);
                            }
                        }
                    }
                }
            }
        });
        return true;
    } catch (...) {
        return false;
    }
}

bool ExecuteSharedPrefixGqaDecodeQ4_0(const SharedPrefixGqaGeometry& geom,
                                      const std::uint16_t* q_agents_bf16,
                                      const SharedKvBlockQ4_0* k_shared_q4,
                                      const SharedKvBlockQ4_0* v_shared_q4,
                                      std::span<const std::uint16_t* const> k_suffix_per_agent,
                                      std::span<const std::uint16_t* const> v_suffix_per_agent,
                                      std::span<const std::size_t> suffix_lens,
                                      std::uint16_t* out_bf16,
                                      float* out_fp32,
                                      bool hadamard32_rotated,
                                      bool fir_interleave,
                                      GqaDecodeThreadPool* pool,
                                      bool allow_avx2) noexcept {
    if (!ValidateGeometryCommon(geom, k_suffix_per_agent, v_suffix_per_agent, suffix_lens, q_agents_bf16, out_bf16,
                                out_fp32)) {
        return false;
    }
    if ((geom.head_dim % 32u) != 0u) {
        return false;
    }
    if (fir_interleave && (!hadamard32_rotated || geom.head_dim != 128u)) {
        return false;
    }
    if (geom.shared_len > 0u && (k_shared_q4 == nullptr || v_shared_q4 == nullptr)) {
        return false;
    }

    try {
        const std::size_t n_agents = geom.num_agents;
        const std::size_t h_q = geom.num_q_heads;
        const std::size_t h_kv = geom.num_kv_heads;
        const std::size_t groups = h_q / h_kv;
        const std::size_t m_total = n_agents * groups;
        const std::size_t dim = geom.head_dim;
        const std::size_t blocks_per_tok = dim / 32u;
        const float scale = 1.0F / std::sqrt(static_cast<float>(dim));
        const bool use_avx2 = allow_avx2 && HasSharedPrefixAvx2FmaSupport();
        const bool use_avx2_f16c = allow_avx2 && HasSharedPrefixAvx2FmaF16cSupport();

        auto transform_queries = [&](const float* q_src, float* q_dst, std::size_t rows) noexcept {
            if (fir_interleave) {
                for (std::size_t r = 0; r < rows; ++r) {
                    ApplyFirHad32Transform128(q_src + r * dim, q_dst + r * dim,
                                              /*inverse=*/false, /*use_fir_interleave=*/true, use_avx2);
                }
            } else {
                std::memcpy(q_dst, q_src, rows * dim * sizeof(float));
                ApplyNormalizedFwht32InPlace(q_dst, rows * dim, use_avx2);
            }
        };
        auto inverse_transform_outputs = [&](float* o_buf, std::size_t rows) noexcept {
            if (fir_interleave) {
                for (std::size_t r = 0; r < rows; ++r) {
                    float* row = o_buf + r * dim;
                    alignas(32) float tmp[128];
                    ApplyFirHad32Transform128(row, tmp, /*inverse=*/true, /*use_fir_interleave=*/true, use_avx2);
                    std::memcpy(row, tmp, sizeof(tmp));
                }
            } else {
                ApplyNormalizedFwht32InPlace(o_buf, rows * dim, use_avx2);
            }
        };

        const std::size_t n_threads = (pool != nullptr) ? pool->num_threads() : 1u;
        SplitKPlan sk_plan{};
        const bool try_splitk =
            (n_threads > h_kv) && (geom.shared_len >= 512u) &&
            MakeSplitKPlan(geom, n_threads, /*borrow_fp32=*/(out_fp32 != nullptr), sk_plan) &&
            (sk_plan.splits > 1u);
        if (try_splitk) {
            ScopedGqaScratch arena_guard;
            float* const arena_ptr = EnsureScratchFloats(arena_guard.get().splitk_arena, sk_plan.floats);
            const std::size_t arena_cap = arena_guard.get().splitk_arena.size();
            struct Q4SplitKOps {
                const SplitKPlan& p;
                const std::uint16_t* q;
                const SharedKvBlockQ4_0* k4;
                const SharedKvBlockQ4_0* v4;
                std::span<const std::uint16_t* const> ks;
                std::span<const std::uint16_t* const> vs;
                std::span<const std::size_t> lens;
                std::uint16_t* out_bf16;
                float* out_fp32;
                float scale;
                bool hadamard32_rotated;
                bool fir_interleave;
                bool use_avx2;
                bool use_avx2_f16c;

                [[nodiscard]] std::size_t offset(std::size_t h, std::size_t a) const noexcept {
                    return (a * p.geom.num_q_heads + h * p.groups) * p.geom.head_dim;
                }
                [[nodiscard]] float* output(std::size_t h, std::size_t a) const noexcept {
                    return (out_fp32 != nullptr) ? (out_fp32 + offset(h, a)) : nullptr;
                }
                [[nodiscard]] std::size_t suffix_len(std::size_t a) const noexcept { return lens[a]; }
                void prefix(std::size_t h, SplitKRange span, SplitKBlock b) const {
                    ScopedGqaScratch sc_guard;
                    GqaThreadScratch& sc = sc_guard.get();
                    const std::size_t d = p.geom.head_dim;
                    const std::size_t blocks_tok = d / 32u;
                    const std::size_t stride = p.groups * d;
                    float* const q_unrot = EnsureScratchFloats(sc.q_unrot, p.rows * d);
                    float* const q_scan = hadamard32_rotated ? EnsureScratchFloats(sc.q_rot, p.rows * d) : nullptr;
                    for (std::size_t a = 0; a < p.geom.num_agents; ++a) {
                        const std::uint16_t* q_src = q + offset(h, a);
                        float* q_dst = q_unrot + a * stride;
                        if (use_avx2) {
                            detail::Avx2UnpackBf16ToFp32(q_src, q_dst, stride);
                        } else {
                            for (std::size_t i = 0; i < stride; ++i) {
                                q_dst[i] = Bf16ToFp32(q_src[i]);
                            }
                        }
                    }
                    const float* q_for_shared = q_unrot;
                    if (hadamard32_rotated) {
                        if (fir_interleave) {
                            for (std::size_t r = 0; r < p.rows; ++r) {
                                ApplyFirHad32Transform128(q_unrot + r * d, q_scan + r * d,
                                                          /*inverse=*/false, /*use_fir_interleave=*/true, use_avx2);
                            }
                        } else {
                            std::memcpy(q_scan, q_unrot, p.rows * d * sizeof(float));
                            ApplyNormalizedFwht32InPlace(q_scan, p.rows * d, use_avx2);
                        }
                        q_for_shared = q_scan;
                    }
                    const std::size_t blk_start = (h * p.geom.shared_len + span.begin) * blocks_tok;
                    RunPackedSplitKPrefix(*this, h, b, sc, [&](SplitKBlock acc) {
                        SweepQ4_0SpanOnlineSoftmax(q_for_shared, p.rows, k4 + blk_start, v4 + blk_start,
                                                   span.count, d, p.geom.tile_tokens, scale, use_avx2_f16c,
                                                   acc.m, acc.l, acc.u, sc);
                        if (hadamard32_rotated) {
                            if (fir_interleave) {
                                for (std::size_t r = 0; r < p.rows; ++r) {
                                    float* row = acc.u + r * d;
                                    alignas(32) float tmp[128];
                                    ApplyFirHad32Transform128(row, tmp, /*inverse=*/true,
                                                              /*use_fir_interleave=*/true, use_avx2);
                                    std::memcpy(row, tmp, sizeof(tmp));
                                }
                            } else {
                                ApplyNormalizedFwht32InPlace(acc.u, p.rows * d, use_avx2);
                            }
                        }
                    });
                }
                void suffix(std::size_t h, std::size_t a, SplitKBlock b) const {
                    ScopedGqaScratch sc_guard;
                    GqaThreadScratch& sc = sc_guard.get();
                    const std::size_t d = p.geom.head_dim;
                    const std::size_t stride = p.groups * d;
                    float* const q_unrot = EnsureScratchFloats(sc.q_unrot, stride);
                    const std::uint16_t* q_src = q + offset(h, a);
                    if (use_avx2) {
                        detail::Avx2UnpackBf16ToFp32(q_src, q_unrot, stride);
                    } else {
                        for (std::size_t i = 0; i < stride; ++i) {
                            q_unrot[i] = Bf16ToFp32(q_src[i]);
                        }
                    }
                    const std::size_t start = h * lens[a] * d;
                    SweepBf16SpanOnlineSoftmax(q_unrot, p.groups, ks[a] + start, vs[a] + start,
                                               lens[a], d, p.geom.tile_tokens, scale, use_avx2,
                                               b.m, b.l, b.u, sc);
                }
                void store(std::size_t h, std::size_t a, SplitKBlock b) const noexcept {
                    const std::size_t d = p.geom.head_dim;
                    const std::size_t base_off = offset(h, a);
                    for (std::size_t j = 0; j < p.groups; ++j) {
                        StoreSplitKOutputRow(base_off + j * d, d, b.l[j], b.u + j * d,
                                             use_avx2, out_bf16, out_fp32);
                    }
                }
            };
            const Q4SplitKOps ops{sk_plan, q_agents_bf16, k_shared_q4, v_shared_q4,
                                  k_suffix_per_agent, v_suffix_per_agent, suffix_lens,
                                  out_bf16, out_fp32, scale, hadamard32_rotated, fir_interleave,
                                  use_avx2, use_avx2_f16c};
            return RunSplitK(sk_plan, arena_ptr, arena_cap, pool, ops);
        }

        RunAcrossKvHeads(h_kv, pool, [&](std::size_t kv_idx) {
            ScopedGqaScratch scratch_guard;
            GqaThreadScratch& scratch = scratch_guard.get();
            const std::size_t q_base_head = kv_idx * groups;
            float* q_unrot = EnsureScratchFloats(scratch.q_unrot, m_total * dim);
            float* m_acc = EnsureScratchFloats(scratch.m_acc, m_total);
            float* l_acc = EnsureScratchFloats(scratch.l_acc, m_total);
            float* o_acc = EnsureScratchFloats(scratch.o_acc, m_total * dim);
            for (std::size_t m = 0; m < m_total; ++m) {
                m_acc[m] = -std::numeric_limits<float>::infinity();
                l_acc[m] = 0.0F;
            }
            std::memset(o_acc, 0, m_total * dim * sizeof(float));

            float* q_scan = (geom.shared_len > 0u && hadamard32_rotated)
                                ? EnsureScratchFloats(scratch.q_rot, m_total * dim)
                                : nullptr;

            for (std::size_t ag = 0; ag < n_agents; ++ag) {
                const std::uint16_t* q_src = q_agents_bf16 + (ag * h_q + q_base_head) * dim;
                float* q_dst = q_unrot + (ag * groups) * dim;
                if (use_avx2) {
                    detail::Avx2UnpackBf16ToFp32(q_src, q_dst, groups * dim);
                } else {
                    for (std::size_t i = 0; i < groups * dim; ++i) {
                        q_dst[i] = Bf16ToFp32(q_src[i]);
                    }
                }
            }

            if (geom.shared_len > 0u) {
                const float* q_for_shared = q_unrot;
                if (hadamard32_rotated) {
                    transform_queries(q_unrot, q_scan, m_total);
                    q_for_shared = q_scan;
                }
                const SharedKvBlockQ4_0* k_sh_h = k_shared_q4 + kv_idx * geom.shared_len * blocks_per_tok;
                const SharedKvBlockQ4_0* v_sh_h = v_shared_q4 + kv_idx * geom.shared_len * blocks_per_tok;
                SweepQ4_0SpanOnlineSoftmax(q_for_shared, m_total, k_sh_h, v_sh_h, geom.shared_len, dim,
                                           geom.tile_tokens, scale, use_avx2_f16c, m_acc, l_acc, o_acc, scratch);
                if (hadamard32_rotated) {
                    inverse_transform_outputs(o_acc, m_total);
                }
            }

            for (std::size_t ag = 0; ag < n_agents; ++ag) {
                const std::size_t slen = suffix_lens[ag];
                const std::size_t ag_off = ag * groups;
                if (slen > 0u) {
                    const std::uint16_t* k_suf_h = k_suffix_per_agent[ag] + kv_idx * slen * dim;
                    const std::uint16_t* v_suf_h = v_suffix_per_agent[ag] + kv_idx * slen * dim;
                    SweepBf16SpanOnlineSoftmax(q_unrot + ag_off * dim, groups, k_suf_h, v_suf_h, slen, dim,
                                               geom.tile_tokens, scale, use_avx2, m_acc + ag_off,
                                               l_acc + ag_off, o_acc + ag_off * dim, scratch);
                }
                for (std::size_t g = 0; g < groups; ++g) {
                    const float l_val = l_acc[ag_off + g];
                    const float inv_l = (l_val > 0.0F && std::isfinite(l_val))
                                            ? (1.0F / l_val)
                                            : (std::isnan(l_val) ? std::numeric_limits<float>::quiet_NaN() : 0.0F);
                    const float* o_src = o_acc + (ag_off + g) * dim;
                    const std::size_t out_offset = (ag * h_q + q_base_head + g) * dim;
                    if (use_avx2) {
                        detail::Avx2ScaleAndPackBf16(o_src, inv_l, dim,
                                                     out_bf16 != nullptr ? (out_bf16 + out_offset) : nullptr,
                                                     out_fp32 != nullptr ? (out_fp32 + out_offset) : nullptr);
                    } else {
                        if (out_fp32 != nullptr) {
                            float* dst_f = out_fp32 + out_offset;
                            for (std::size_t d = 0; d < dim; ++d) {
                                dst_f[d] = o_src[d] * inv_l;
                            }
                        }
                        if (out_bf16 != nullptr) {
                            std::uint16_t* dst_b = out_bf16 + out_offset;
                            for (std::size_t d = 0; d < dim; ++d) {
                                dst_b[d] = Fp32ToBf16Rne(o_src[d] * inv_l);
                            }
                        }
                    }
                }
            }
        });
        return true;
    } catch (...) {
        return false;
    }
}

SharedPrefixDecodeStepPlan SharedPrefixDecodePlanner::PlanStep(
    std::span<const DecodeSlotPrefixView> decode_views,
    std::vector<PlannedBatchItem>& planned_items) const {
    SharedPrefixDecodeStepPlan out;
    if (!IsEnabled() || decode_views.size() < 2u) {
        return out;
    }

    const std::size_t n = decode_views.size();
    std::vector<bool> assigned(n, false);
    std::unordered_map<std::size_t, std::size_t> slot_to_group;
    slot_to_group.reserve(n);

    auto effective_shareable_len = [&](const DecodeSlotPrefixView& v) noexcept -> std::size_t {
        std::size_t len = std::min(v.committed_tokens.size(), v.kv_pos);
        if (v.require_physical_kv_sharing) {
            if (v.physical_kv_lineage == 0u) {
                return 0u;
            }
            len = std::min(len, v.physical_shared_kv_len);
        }
        return len;
    };

    for (std::size_t i = 0; i < n; ++i) {
        if (assigned[i]) {
            continue;
        }
        const auto& vi = decode_views[i];
        const std::size_t eff_len_i = effective_shareable_len(vi);
        const bool eligible_i =
            !(config_.swa_window_tokens > 0u && vi.kv_pos > config_.swa_window_tokens) &&
            (eff_len_i >= config_.min_shared_prefix_tokens);

        std::vector<std::size_t> members;
        members.push_back(i);
        std::size_t group_shared = eligible_i ? eff_len_i : 0u;

        if (eligible_i) {
            for (std::size_t j = i + 1u; j < n; ++j) {
                if (assigned[j]) {
                    continue;
                }
                const auto& vj = decode_views[j];
                if (config_.swa_window_tokens > 0u && vj.kv_pos > config_.swa_window_tokens) {
                    continue;
                }
                if ((vi.require_physical_kv_sharing || vj.require_physical_kv_sharing) &&
                    (vi.physical_kv_lineage == 0u || vi.physical_kv_lineage != vj.physical_kv_lineage)) {
                    continue;
                }
                const std::size_t eff_len_j = effective_shareable_len(vj);
                if (eff_len_j < config_.min_shared_prefix_tokens) {
                    continue;
                }
                const std::size_t lcp = LongestCommonPrefix(
                    vi.committed_tokens.first(group_shared),
                    vj.committed_tokens.first(eff_len_j));
                if (lcp >= config_.min_shared_prefix_tokens) {
                    group_shared = lcp;
                    members.push_back(j);
                }
            }
        }

        for (const std::size_t idx : members) {
            assigned[idx] = true;
        }

        SharedPrefixDecodeGroup grp;
        grp.shared_prefix_len = (members.size() >= 2u) ? group_shared : 0u;
        grp.slot_indices.reserve(members.size());
        grp.suffix_lens.reserve(members.size());

        std::uint64_t uncoalesced = 0;
        std::uint64_t suffix_sum = 0;
        for (const std::size_t idx : members) {
            const auto& vm = decode_views[idx];
            grp.slot_indices.push_back(vm.slot_index);
            const std::size_t total_kv = vm.kv_pos;
            const std::size_t suf = (total_kv > grp.shared_prefix_len) ? (total_kv - grp.shared_prefix_len) : 0u;
            grp.suffix_lens.push_back(suf);
            uncoalesced += total_kv;
            suffix_sum += suf;
        }

        grp.kv_token_reads_uncoalesced = uncoalesced;
        if (members.size() >= 2u) {
            grp.kv_token_reads_fused = grp.shared_prefix_len + suffix_sum;
            grp.kv_token_reads_saved =
                (uncoalesced > grp.kv_token_reads_fused) ? (uncoalesced - grp.kv_token_reads_fused) : 0u;
            ++out.fused_groups;
            out.fused_agents += members.size();
        } else {
            grp.kv_token_reads_fused = uncoalesced;
            grp.kv_token_reads_saved = 0u;
        }

        out.kv_token_reads_uncoalesced += grp.kv_token_reads_uncoalesced;
        out.kv_token_reads_fused += grp.kv_token_reads_fused;
        out.kv_token_reads_saved += grp.kv_token_reads_saved;

        const std::size_t group_id = out.groups.size();
        for (const std::size_t s_idx : grp.slot_indices) {
            slot_to_group[s_idx] = group_id;
        }
        out.groups.push_back(std::move(grp));
    }

    // Contiguously pack sibling decode items by group while keeping prefill items untouched.
    if (out.fused_groups > 0u && planned_items.size() >= 2u) {
        std::vector<PlannedBatchItem> decode_items;
        std::vector<PlannedBatchItem> prefill_items;
        decode_items.reserve(planned_items.size());
        prefill_items.reserve(planned_items.size());

        for (const PlannedBatchItem& item : planned_items) {
            if (item.is_prefill) {
                prefill_items.push_back(item);
            } else {
                decode_items.push_back(item);
            }
        }

        std::stable_sort(decode_items.begin(), decode_items.end(),
                         [&](const PlannedBatchItem& a, const PlannedBatchItem& b) {
                             const auto ita = slot_to_group.find(a.slot_index);
                             const auto itb = slot_to_group.find(b.slot_index);
                             const std::size_t ga = (ita != slot_to_group.end()) ? ita->second : out.groups.size();
                             const std::size_t gb = (itb != slot_to_group.end()) ? itb->second : out.groups.size();
                             return ga < gb;
                         });

        planned_items.clear();
        planned_items.insert(planned_items.end(), decode_items.begin(), decode_items.end());
        planned_items.insert(planned_items.end(), prefill_items.begin(), prefill_items.end());
    }

    return out;
}

namespace {

bool VerifyLineageForCustom4d(const SlotSharedKvLineageTable* lineage_table,
                              std::span<const std::size_t> slot_indices,
                              std::size_t num_agents,
                              std::size_t shared_len) noexcept {
    if (lineage_table == nullptr) {
        return true;
    }
    if (slot_indices.size() != num_agents || num_agents == 0u) {
        return false;
    }
    const std::uint64_t ref_lid = lineage_table->lineage(slot_indices[0]);
    if (ref_lid == 0u) {
        return false;
    }
    for (std::size_t i = 0; i < num_agents; ++i) {
        const std::size_t si = slot_indices[i];
        if (lineage_table->lineage(si) != ref_lid || lineage_table->shared_len(si) < shared_len) {
            return false;
        }
    }
    return true;
}

void SharedPrefixGqaCustom4dCallback(ggml_tensor* dst, int ith, int nth, void* userdata) {
    (void)nth;
    if (ith != 0 || dst == nullptr || userdata == nullptr) {
        return;
    }
    auto* state = static_cast<SharedPrefixCustom4dOpState*>(userdata);
    state->executed = true;
    state->ok = false;
    state->executed_saved_kv_bytes = 0u;

    const ggml_tensor* q_t = dst->src[0];
    const ggml_tensor* k_t = dst->src[1];
    const ggml_tensor* v_t = dst->src[2];
    if (q_t == nullptr || k_t == nullptr || v_t == nullptr) {
        return;
    }
    const auto* q_ptr = static_cast<const std::uint16_t*>(q_t->data);
    const auto* k_ptr = static_cast<const std::uint16_t*>(k_t->data);
    const auto* v_ptr = static_cast<const std::uint16_t*>(v_t->data);
    std::uint16_t* out_bf16 = (dst->type == GGML_TYPE_BF16) ? static_cast<std::uint16_t*>(dst->data) : nullptr;
    float* out_fp32 = (dst->type == GGML_TYPE_F32) ? static_cast<float*>(dst->data) : nullptr;
    if (out_bf16 == nullptr && out_fp32 == nullptr) {
        return;
    }

    const bool ok = ExecuteSharedPrefixGqaDecodeBf16(
        state->geom, q_ptr, k_ptr, v_ptr,
        state->k_suffix_per_agent, state->v_suffix_per_agent, state->suffix_lens,
        out_bf16, out_fp32, state->pool, state->allow_avx2);
    state->ok = ok;
    if (ok) {
        state->kv_bytes_uncoalesced = ComputeUncoalescedKvBytesBf16(state->geom, state->suffix_lens);
        state->kv_bytes_fused = ComputeFusedKvBytesBf16(state->geom, state->suffix_lens);
        state->executed_saved_kv_bytes = (state->kv_bytes_uncoalesced > state->kv_bytes_fused)
                                             ? (state->kv_bytes_uncoalesced - state->kv_bytes_fused)
                                             : 0u;
    }
}

}  // namespace

ggml_tensor* BuildSharedPrefixGqaCustom4dOp(
    ggml_context* ctx,
    ggml_tensor* q_agents_bf16,
    ggml_tensor* k_shared_bf16,
    ggml_tensor* v_shared_bf16,
    SharedPrefixCustom4dOpState& state,
    const SlotSharedKvLineageTable* lineage_table,
    std::span<const std::size_t> slot_indices,
    bool output_fp32) noexcept {
    if (ctx == nullptr || q_agents_bf16 == nullptr || k_shared_bf16 == nullptr || v_shared_bf16 == nullptr) {
        return nullptr;
    }
    if (q_agents_bf16->type != GGML_TYPE_BF16 || k_shared_bf16->type != GGML_TYPE_BF16 ||
        v_shared_bf16->type != GGML_TYPE_BF16) {
        return nullptr;
    }
    if (!ggml_is_contiguous(q_agents_bf16) || !ggml_is_contiguous(k_shared_bf16) ||
        !ggml_is_contiguous(v_shared_bf16)) {
        return nullptr;
    }
    const auto& g = state.geom;
    if (g.num_agents == 0u || g.num_q_heads == 0u || g.num_kv_heads == 0u ||
        g.head_dim == 0u || (g.num_q_heads % g.num_kv_heads) != 0u) {
        return nullptr;
    }
    if (q_agents_bf16->ne[0] != static_cast<std::int64_t>(g.head_dim) ||
        q_agents_bf16->ne[1] != static_cast<std::int64_t>(g.num_q_heads) ||
        q_agents_bf16->ne[2] != static_cast<std::int64_t>(g.num_agents) ||
        q_agents_bf16->ne[3] != 1) {
        return nullptr;
    }
    if (g.shared_len > 0u) {
        if (k_shared_bf16->ne[0] != static_cast<std::int64_t>(g.head_dim) ||
            k_shared_bf16->ne[1] != static_cast<std::int64_t>(g.shared_len) ||
            k_shared_bf16->ne[2] != static_cast<std::int64_t>(g.num_kv_heads) ||
            k_shared_bf16->ne[3] != 1 ||
            v_shared_bf16->ne[0] != static_cast<std::int64_t>(g.head_dim) ||
            v_shared_bf16->ne[1] != static_cast<std::int64_t>(g.shared_len) ||
            v_shared_bf16->ne[2] != static_cast<std::int64_t>(g.num_kv_heads) ||
            v_shared_bf16->ne[3] != 1) {
            return nullptr;
        }
    }
    if (!VerifyLineageForCustom4d(lineage_table, slot_indices, g.num_agents, g.shared_len)) {
        return nullptr;
    }
    state.executed = false;
    state.ok = false;
    state.kv_bytes_uncoalesced = 0u;
    state.kv_bytes_fused = 0u;
    state.executed_saved_kv_bytes = 0u;

    ggml_tensor* args[3]{q_agents_bf16, k_shared_bf16, v_shared_bf16};
    return ggml_custom_4d(
        ctx,
        output_fp32 ? GGML_TYPE_F32 : GGML_TYPE_BF16,
        static_cast<std::int64_t>(g.head_dim),
        static_cast<std::int64_t>(g.num_q_heads),
        static_cast<std::int64_t>(g.num_agents),
        1,
        args,
        3,
        &SharedPrefixGqaCustom4dCallback,
        /*n_tasks=*/1,
        &state);
}

SharedPrefixCustom4dExecutionResult ExecuteSharedPrefixGqaCustom4dGraph(
    const SharedPrefixGqaGeometry& geom,
    const std::uint16_t* q_agents_bf16,
    const std::uint16_t* k_shared_bf16,
    const std::uint16_t* v_shared_bf16,
    std::span<const std::uint16_t* const> k_suffix_per_agent,
    std::span<const std::uint16_t* const> v_suffix_per_agent,
    std::span<const std::size_t> suffix_lens,
    std::uint16_t* out_bf16,
    float* out_fp32,
    const SlotSharedKvLineageTable* lineage_table,
    std::span<const std::size_t> slot_indices,
    bool enable_hook,
    bool allow_avx2,
    GqaDecodeThreadPool* pool) noexcept {
    SharedPrefixCustom4dExecutionResult res{};
    if (!ValidateGeometryCommon(geom, k_suffix_per_agent, v_suffix_per_agent, suffix_lens, q_agents_bf16, out_bf16,
                                out_fp32)) {
        return res;
    }
    res.kv_bytes_uncoalesced = ComputeUncoalescedKvBytesBf16(geom, suffix_lens);
    res.kv_bytes_fused = ComputeFusedKvBytesBf16(geom, suffix_lens);
    const std::uint64_t planned =
        (res.kv_bytes_uncoalesced > res.kv_bytes_fused) ? (res.kv_bytes_uncoalesced - res.kv_bytes_fused) : 0u;
    const bool lineage_ok = VerifyLineageForCustom4d(lineage_table, slot_indices, geom.num_agents, geom.shared_len);
    if (lineage_ok && geom.num_agents >= 2u && geom.shared_len > 0u) {
        res.planned_saved_kv_bytes = planned;
    }

    if (!enable_hook || !lineage_ok) {
        // Hook disabled or lineage unverified: run baseline per-agent path; NEVER report executed savings.
        res.hook_executed = false;
        res.executed_saved_kv_bytes = 0u;
        res.ok = ExecuteUncoalescedGqaDecodeBf16(
            geom, q_agents_bf16, k_shared_bf16, v_shared_bf16,
            k_suffix_per_agent, v_suffix_per_agent, suffix_lens,
            out_bf16, out_fp32, pool, allow_avx2);
        return res;
    }

    try {
        const std::size_t mem_bytes =
            ggml_tensor_overhead() * 8u + ggml_graph_overhead() + 8192u;
        thread_local std::vector<std::uint8_t> arena;
        if (arena.size() < mem_bytes) {
            arena.resize(mem_bytes);
        }
        ggml_init_params gparams{arena.size(), arena.data(), /*no_alloc=*/true};
        ggml_context* gctx = ggml_init(gparams);
        if (gctx == nullptr) {
            return res;
        }
        auto free_ctx = [](ggml_context* p) noexcept {
            if (p != nullptr) ggml_free(p);
        };
        std::unique_ptr<ggml_context, decltype(free_ctx)> guard(gctx, free_ctx);

        const std::int64_t s_len_t = static_cast<std::int64_t>(std::max<std::size_t>(1u, geom.shared_len));
        ggml_tensor* q_t = ggml_new_tensor_3d(
            gctx, GGML_TYPE_BF16,
            static_cast<std::int64_t>(geom.head_dim),
            static_cast<std::int64_t>(geom.num_q_heads),
            static_cast<std::int64_t>(geom.num_agents));
        ggml_tensor* k_t = ggml_new_tensor_3d(
            gctx, GGML_TYPE_BF16,
            static_cast<std::int64_t>(geom.head_dim),
            s_len_t,
            static_cast<std::int64_t>(geom.num_kv_heads));
        ggml_tensor* v_t = ggml_new_tensor_3d(
            gctx, GGML_TYPE_BF16,
            static_cast<std::int64_t>(geom.head_dim),
            s_len_t,
            static_cast<std::int64_t>(geom.num_kv_heads));
        if (q_t == nullptr || k_t == nullptr || v_t == nullptr) {
            return res;
        }
        q_t->data = const_cast<std::uint16_t*>(q_agents_bf16);
        k_t->data = const_cast<std::uint16_t*>(k_shared_bf16);
        v_t->data = const_cast<std::uint16_t*>(v_shared_bf16);

        SharedPrefixCustom4dOpState state;
        state.geom = geom;
        state.k_suffix_per_agent = k_suffix_per_agent;
        state.v_suffix_per_agent = v_suffix_per_agent;
        state.suffix_lens = suffix_lens;
        state.allow_avx2 = allow_avx2;
        state.pool = pool;

        const bool want_fp32_out = (out_fp32 != nullptr && out_bf16 == nullptr);
        ggml_tensor* out_t = BuildSharedPrefixGqaCustom4dOp(
            gctx, q_t, k_t, v_t, state, lineage_table, slot_indices, want_fp32_out);
        if (out_t == nullptr) {
            return res;
        }
        if (want_fp32_out) {
            out_t->data = out_fp32;
        } else {
            out_t->data = out_bf16;
        }

        ggml_cgraph* gf = ggml_new_graph(gctx);
        if (gf == nullptr) {
            return res;
        }
        ggml_build_forward_expand(gf, out_t);
        const ggml_status gst = ggml_graph_compute_with_ctx(gctx, gf, /*n_threads=*/1);
        if (gst != GGML_STATUS_SUCCESS || !state.executed || !state.ok) {
            return res;
        }
        if (out_bf16 != nullptr && out_fp32 != nullptr) {
            const std::size_t n_elems = geom.num_agents * geom.num_q_heads * geom.head_dim;
            for (std::size_t i = 0; i < n_elems; ++i) {
                out_fp32[i] = Bf16ToFp32(out_bf16[i]);
            }
        }
        res.ok = true;
        res.hook_executed = true;
        res.executed_saved_kv_bytes = (geom.num_agents >= 2u && geom.shared_len > 0u)
                                          ? state.executed_saved_kv_bytes
                                          : 0u;
        return res;
    } catch (...) {
        res.ok = false;
        res.hook_executed = false;
        res.executed_saved_kv_bytes = 0u;
        return res;
    }
}

namespace {

[[nodiscard]] inline float ReadMaskValSlice(const ggml_tensor* mask_t,
                                            std::size_t slice,
                                            std::size_t row,
                                            std::size_t col) noexcept {
    const auto* row_ptr = static_cast<const std::uint8_t*>(mask_t->data) +
                          slice * mask_t->nb[3] + row * mask_t->nb[1];
    if (mask_t->type == GGML_TYPE_F16) {
        const auto* f16 = reinterpret_cast<const ggml_fp16_t*>(row_ptr);
        return ggml_fp16_to_fp32(f16[col]);
    }
    const auto* f32 = reinterpret_cast<const float*>(row_ptr);
    return f32[col];
}

[[nodiscard]] inline const std::int32_t* ReadKvRowsSlice(const ggml_tensor* kv_rows_t, std::size_t slice) noexcept {
    if (kv_rows_t == nullptr) return nullptr;
    return reinterpret_cast<const std::int32_t*>(
        static_cast<const std::uint8_t*>(kv_rows_t->data) + slice * kv_rows_t->nb[1]);
}

[[nodiscard]] inline const std::uint8_t* ReadQTokPtr(const ggml_tensor* q_t,
                                                     std::size_t flat_tok,
                                                     std::size_t n_tok_per_slice) noexcept {
    const std::size_t slice = flat_tok / n_tok_per_slice;
    const std::size_t tok_in_slice = flat_tok % n_tok_per_slice;
    return static_cast<const std::uint8_t*>(q_t->data) + slice * q_t->nb[3] + tok_in_slice * q_t->nb[1];
}

[[nodiscard]] inline float* WriteDstTokPtr(ggml_tensor* dst,
                                           std::size_t flat_tok,
                                           std::size_t n_tok_per_slice) noexcept {
    const std::size_t slice = flat_tok / n_tok_per_slice;
    const std::size_t tok_in_slice = flat_tok % n_tok_per_slice;
    return reinterpret_cast<float*>(
        static_cast<std::uint8_t*>(dst->data) + slice * dst->nb[3] + tok_in_slice * dst->nb[2]);
}

// Reuses our exact online-softmax helper + AVX2 BF16 dot/axpy kernels directly against strided
// `llama_kv_cache` rows (`k_base + cell * k_nb1 + h_kv * k_nb2`), reading each shared-prefix
// KV cell `[c_0, ..., c_{S-1}]` ONCE across all `num_agents * (h_q / h_kv)` queries.
void ComputeStridedKvBf16OnlineSoftmaxRow(const float* q_fp32,       // [M, D]
                                          std::size_t num_queries,   // M
                                          const std::uint8_t* k_h_base,
                                          std::size_t k_nb1,
                                          const std::uint8_t* v_h_base,
                                          std::size_t v_nb1,
                                          std::span<const std::int32_t> cells,
                                          std::size_t dim,
                                          std::size_t tile_tokens,
                                          float scale,
                                          bool use_avx2,
                                          float* m_acc,
                                          float* l_acc,
                                          float* o_acc,
                                          GqaThreadScratch& scratch) {
    const std::size_t n_cells = cells.size();
    if (n_cells == 0u) {
        return;
    }
    const std::size_t tile = std::max<std::size_t>(16u, tile_tokens);
    const std::size_t max_tlen = std::min(tile, n_cells);

    if (use_avx2 && num_queries >= 8u) {
        const std::size_t eff_tile =
            (num_queries >= 96u && dim >= 128u) ? std::min<std::size_t>(tile, 64u) : tile;
        const std::size_t eff_max_tlen = std::min(eff_tile, n_cells);
        const std::size_t m8 = (num_queries / 8u) * 8u;
        float* q_t_all = EnsureScratchFloats(scratch.q_t, m8 * dim);
        float* o_t_all = EnsureScratchFloats(scratch.o_t, m8 * dim);
        float* k_tile_fp32 = EnsureScratchFloats(scratch.k_tile_fp32, eff_max_tlen * dim);
        float* v_tile_fp32 = EnsureScratchFloats(scratch.v_tile_fp32, eff_max_tlen * dim);
        float* score_scratch = EnsureScratchFloats(scratch.score_buf, 16u * eff_max_tlen);
        float* weight_scratch = EnsureScratchFloats(scratch.weight_buf, 4u * eff_max_tlen);

        PackPrepackedQueryAndOutputBlocksAvx2(q_fp32, m_acc, o_acc, m8, dim, q_t_all, o_t_all);
        for (std::size_t t0 = 0; t0 < n_cells; t0 += eff_tile) {
            const std::size_t tlen = std::min(eff_tile, n_cells - t0);
            for (std::size_t t = 0; t < tlen; ++t) {
                const std::size_t cell = static_cast<std::size_t>(cells[t0 + t]);
                const auto* k_row = reinterpret_cast<const std::uint16_t*>(k_h_base + cell * k_nb1);
                const auto* v_row = reinterpret_cast<const std::uint16_t*>(v_h_base + cell * v_nb1);
                detail::Avx2UnpackBf16ToFp32(k_row, k_tile_fp32 + t * dim, dim);
                detail::Avx2UnpackBf16ToFp32(v_row, v_tile_fp32 + t * dim, dim);
            }
            DispatchPrepackedFp32TileAvx2(q_fp32, q_t_all, num_queries, k_tile_fp32, v_tile_fp32, tlen, dim, scale,
                                          m_acc, l_acc, o_t_all, o_acc, score_scratch, weight_scratch);
        }
        UnpackPrepackedOutputBlocksAvx2(o_t_all, m8, dim, o_acc);
        return;
    }

    float* score_buf = EnsureScratchFloats(scratch.score_buf, (use_avx2 ? 12u : 4u) * max_tlen);
    for (std::size_t t0 = 0; t0 < n_cells; t0 += tile) {
        const std::size_t tlen = std::min(tile, n_cells - t0);
        std::size_t m = 0;
        for (; m + 4u <= num_queries; m += 4u) {
            const float* q0 = q_fp32 + (m + 0u) * dim;
            const float* q1 = q_fp32 + (m + 1u) * dim;
            const float* q2 = q_fp32 + (m + 2u) * dim;
            const float* q3 = q_fp32 + (m + 3u) * dim;
            float mt0 = -std::numeric_limits<float>::infinity();
            float mt1 = -std::numeric_limits<float>::infinity();
            float mt2 = -std::numeric_limits<float>::infinity();
            float mt3 = -std::numeric_limits<float>::infinity();
            for (std::size_t t = 0; t < tlen; ++t) {
                const std::size_t cell = static_cast<std::size_t>(cells[t0 + t]);
                const auto* k_row = reinterpret_cast<const std::uint16_t*>(k_h_base + cell * k_nb1);
                float s4[4];
                if (use_avx2) {
                    detail::Avx2DotBf16Batch4(q0, q1, q2, q3, k_row, dim, scale, s4);
                } else {
                    ScalarDotBf16Batch4(q0, q1, q2, q3, k_row, dim, scale, s4);
                }
                score_buf[t * 4u + 0u] = s4[0];
                score_buf[t * 4u + 1u] = s4[1];
                score_buf[t * 4u + 2u] = s4[2];
                score_buf[t * 4u + 3u] = s4[3];
                mt0 = MaxPreservingNan(mt0, s4[0]);
                mt1 = MaxPreservingNan(mt1, s4[1]);
                mt2 = MaxPreservingNan(mt2, s4[2]);
                mt3 = MaxPreservingNan(mt3, s4[3]);
            }
            const float mn0 = MaxPreservingNan(m_acc[m + 0u], mt0);
            const float mn1 = MaxPreservingNan(m_acc[m + 1u], mt1);
            const float mn2 = MaxPreservingNan(m_acc[m + 2u], mt2);
            const float mn3 = MaxPreservingNan(m_acc[m + 3u], mt3);
            float* o0 = o_acc + (m + 0u) * dim;
            float* o1 = o_acc + (m + 1u) * dim;
            float* o2 = o_acc + (m + 2u) * dim;
            float* o3 = o_acc + (m + 3u) * dim;
            const float a0 = RescalePriorOnlineSoftmaxRow(m_acc[m + 0u], mn0, o0, dim);
            const float a1 = RescalePriorOnlineSoftmaxRow(m_acc[m + 1u], mn1, o1, dim);
            const float a2 = RescalePriorOnlineSoftmaxRow(m_acc[m + 2u], mn2, o2, dim);
            const float a3 = RescalePriorOnlineSoftmaxRow(m_acc[m + 3u], mn3, o3, dim);
            float lsum0 = 0.0F, lsum1 = 0.0F, lsum2 = 0.0F, lsum3 = 0.0F;
            if (use_avx2) {
                float* sc_t = score_buf + 4u * max_tlen;
                float* wt_t = score_buf + 8u * max_tlen;
                for (std::size_t t = 0; t < tlen; ++t) {
                    sc_t[0u * tlen + t] = score_buf[t * 4u + 0u];
                    sc_t[1u * tlen + t] = score_buf[t * 4u + 1u];
                    sc_t[2u * tlen + t] = score_buf[t * 4u + 2u];
                    sc_t[3u * tlen + t] = score_buf[t * 4u + 3u];
                }
                detail::Avx2ExpSubMaxAndSum(sc_t + 0u * tlen, mn0, tlen, wt_t + 0u * tlen, &lsum0);
                detail::Avx2ExpSubMaxAndSum(sc_t + 1u * tlen, mn1, tlen, wt_t + 1u * tlen, &lsum1);
                detail::Avx2ExpSubMaxAndSum(sc_t + 2u * tlen, mn2, tlen, wt_t + 2u * tlen, &lsum2);
                detail::Avx2ExpSubMaxAndSum(sc_t + 3u * tlen, mn3, tlen, wt_t + 3u * tlen, &lsum3);
                for (std::size_t t = 0; t < tlen; ++t) {
                    const std::size_t cell = static_cast<std::size_t>(cells[t0 + t]);
                    const auto* v_row = reinterpret_cast<const std::uint16_t*>(v_h_base + cell * v_nb1);
                    detail::Avx2AxpyBf16Batch4(wt_t[0u * tlen + t], wt_t[1u * tlen + t], wt_t[2u * tlen + t],
                                               wt_t[3u * tlen + t], v_row, dim, o0, o1, o2, o3);
                }
            } else {
                for (std::size_t t = 0; t < tlen; ++t) {
                    const float w0 = std::exp(score_buf[t * 4u + 0u] - mn0);
                    const float w1 = std::exp(score_buf[t * 4u + 1u] - mn1);
                    const float w2 = std::exp(score_buf[t * 4u + 2u] - mn2);
                    const float w3 = std::exp(score_buf[t * 4u + 3u] - mn3);
                    lsum0 += w0; lsum1 += w1; lsum2 += w2; lsum3 += w3;
                    const std::size_t cell = static_cast<std::size_t>(cells[t0 + t]);
                    const auto* v_row = reinterpret_cast<const std::uint16_t*>(v_h_base + cell * v_nb1);
                    ScalarAxpyBf16Batch4(w0, w1, w2, w3, v_row, dim, o0, o1, o2, o3);
                }
            }
            l_acc[m + 0u] = a0 * l_acc[m + 0u] + lsum0;
            l_acc[m + 1u] = a1 * l_acc[m + 1u] + lsum1;
            l_acc[m + 2u] = a2 * l_acc[m + 2u] + lsum2;
            l_acc[m + 3u] = a3 * l_acc[m + 3u] + lsum3;
            m_acc[m + 0u] = mn0; m_acc[m + 1u] = mn1; m_acc[m + 2u] = mn2; m_acc[m + 3u] = mn3;
        }
        for (; m < num_queries; ++m) {
            const float* q = q_fp32 + m * dim;
            float mt = -std::numeric_limits<float>::infinity();
            for (std::size_t t = 0; t < tlen; ++t) {
                const std::size_t cell = static_cast<std::size_t>(cells[t0 + t]);
                const auto* k_row = reinterpret_cast<const std::uint16_t*>(k_h_base + cell * k_nb1);
                const float s = use_avx2 ? detail::Avx2DotBf16Single(q, k_row, dim, scale)
                                         : ScalarDotBf16Single(q, k_row, dim, scale);
                score_buf[t] = s;
                mt = MaxPreservingNan(mt, s);
            }
            const float mn = MaxPreservingNan(m_acc[m], mt);
            float* o = o_acc + m * dim;
            const float a = RescalePriorOnlineSoftmaxRow(m_acc[m], mn, o, dim);
            float lsum = 0.0F;
            if (use_avx2) {
                float* wt = score_buf + 4u * max_tlen;
                detail::Avx2ExpSubMaxAndSum(score_buf, mn, tlen, wt, &lsum);
                for (std::size_t t = 0; t < tlen; ++t) {
                    const std::size_t cell = static_cast<std::size_t>(cells[t0 + t]);
                    const auto* v_row = reinterpret_cast<const std::uint16_t*>(v_h_base + cell * v_nb1);
                    detail::Avx2AxpyBf16Single(wt[t], v_row, dim, o);
                }
            } else {
                for (std::size_t t = 0; t < tlen; ++t) {
                    const float w = std::exp(score_buf[t] - mn);
                    lsum += w;
                    const std::size_t cell = static_cast<std::size_t>(cells[t0 + t]);
                    const auto* v_row = reinterpret_cast<const std::uint16_t*>(v_h_base + cell * v_nb1);
                    ScalarAxpyBf16Single(w, v_row, dim, o);
                }
            }
            l_acc[m] = a * l_acc[m] + lsum;
            m_acc[m] = mn;
        }
    }
}

void ComputeSingleRowExactStridedKvBf16(const ggml_tensor* q_t,
                                        const ggml_tensor* k_t,
                                        const ggml_tensor* v_t,
                                        const ggml_tensor* mask_t,
                                        const ggml_tensor* kv_rows_t,
                                        std::size_t flat_tok,
                                        std::size_t n_tok_per_slice,
                                        float kq_scale,
                                        bool use_avx2,
                                        ggml_tensor* dst,
                                        GqaThreadScratch& scratch) {
    const std::size_t slice = flat_tok / n_tok_per_slice;
    const std::size_t tok_in_slice = flat_tok % n_tok_per_slice;
    const std::size_t dim = static_cast<std::size_t>(q_t->ne[0]);
    const std::size_t n_head = static_cast<std::size_t>(q_t->ne[2]);
    const std::size_t n_kv_head = static_cast<std::size_t>(k_t->ne[2]);
    const std::size_t n_kv = static_cast<std::size_t>(k_t->ne[1]);
    const std::size_t g_ratio = n_head / n_kv_head;
    const std::size_t n_kv_cols = kv_rows_t ? static_cast<std::size_t>(kv_rows_t->ne[0]) : n_kv;
    const std::int32_t* rows = ReadKvRowsSlice(kv_rows_t, slice);

    thread_local std::vector<std::int32_t> active_cells;
    thread_local std::vector<float> active_biases;
    active_cells.clear();
    active_biases.clear();
    for (std::size_t c = 0; c < n_kv_cols; ++c) {
        const std::int32_t cell = rows ? rows[c] : static_cast<std::int32_t>(c);
        if (cell < 0 || static_cast<std::size_t>(cell) >= n_kv) continue;
        const float mv = ReadMaskValSlice(mask_t, slice, tok_in_slice, c);
        if (mv == -std::numeric_limits<float>::infinity()) continue;
        active_cells.push_back(cell);
        active_biases.push_back(mv);
    }

    const auto* q_base = ReadQTokPtr(q_t, flat_tok, n_tok_per_slice);
    const auto* k_base = static_cast<const std::uint8_t*>(k_t->data);
    const auto* v_base = static_cast<const std::uint8_t*>(v_t->data);
    auto* dst_base = WriteDstTokPtr(dst, flat_tok, n_tok_per_slice);

    if (active_cells.empty()) {
        std::memset(dst_base, 0, n_head * dim * sizeof(float));
        return;
    }

    bool all_zero_bias = true;
    for (float b : active_biases) {
        if (b != 0.0F) {
            all_zero_bias = false;
            break;
        }
    }

    for (std::size_t h_kv = 0; h_kv < n_kv_head; ++h_kv) {
        const auto* kh = k_base + h_kv * k_t->nb[2];
        const auto* vh = v_base + h_kv * v_t->nb[2];
        if (all_zero_bias) {
            float* q_buf = EnsureScratchFloats(scratch.q_unrot, g_ratio * dim);
            float* m_buf = EnsureScratchFloats(scratch.m_acc, g_ratio);
            float* l_buf = EnsureScratchFloats(scratch.l_acc, g_ratio);
            float* o_buf = EnsureScratchFloats(scratch.o_acc, g_ratio * dim);
            for (std::size_t g = 0; g < g_ratio; ++g) {
                const std::size_t h_q = h_kv * g_ratio + g;
                const auto* q_ptr = reinterpret_cast<const float*>(q_base + h_q * q_t->nb[2]);
                std::memcpy(q_buf + g * dim, q_ptr, dim * sizeof(float));
                m_buf[g] = -std::numeric_limits<float>::infinity();
                l_buf[g] = 0.0F;
            }
            std::memset(o_buf, 0, g_ratio * dim * sizeof(float));
            ComputeStridedKvBf16OnlineSoftmaxRow(q_buf, g_ratio, kh, k_t->nb[1], vh, v_t->nb[1],
                                                active_cells, dim, /*tile_tokens=*/256u, kq_scale,
                                                use_avx2, m_buf, l_buf, o_buf, scratch);
            for (std::size_t g = 0; g < g_ratio; ++g) {
                const std::size_t h_q = h_kv * g_ratio + g;
                float* out_row = dst_base + h_q * dim;
                const float inv_l = (l_buf[g] > 0.0F && std::isfinite(l_buf[g])) ? (1.0F / l_buf[g]) : 0.0F;
                for (std::size_t d = 0; d < dim; ++d) {
                    out_row[d] = o_buf[g * dim + d] * inv_l;
                }
            }
        } else {
            for (std::size_t g = 0; g < g_ratio; ++g) {
                const std::size_t h_q = h_kv * g_ratio + g;
                const auto* q_ptr = reinterpret_cast<const float*>(q_base + h_q * q_t->nb[2]);
                float* sc = EnsureScratchFloats(scratch.score_buf, active_cells.size());
                float max_s = -std::numeric_limits<float>::infinity();
                for (std::size_t t = 0; t < active_cells.size(); ++t) {
                    const auto* kr = reinterpret_cast<const std::uint16_t*>(kh + static_cast<std::size_t>(active_cells[t]) * k_t->nb[1]);
                    const float s = ScalarDotBf16Single(q_ptr, kr, dim, kq_scale) + active_biases[t];
                    sc[t] = s;
                    max_s = MaxPreservingNan(max_s, s);
                }
                float* out_row = dst_base + h_q * dim;
                std::memset(out_row, 0, dim * sizeof(float));
                float sum_w = 0.0F;
                for (std::size_t t = 0; t < active_cells.size(); ++t) {
                    const float w = std::exp(sc[t] - max_s);
                    sum_w += w;
                    const auto* vr = reinterpret_cast<const std::uint16_t*>(vh + static_cast<std::size_t>(active_cells[t]) * v_t->nb[1]);
                    ScalarAxpyBf16Single(w, vr, dim, out_row);
                }
                const float inv_w = (sum_w > 0.0F && std::isfinite(sum_w)) ? (1.0F / sum_w) : 0.0F;
                for (std::size_t d = 0; d < dim; ++d) out_row[d] *= inv_w;
            }
        }
    }
}

void ComputeSingleRowExactStridedKvNative(const ggml_tensor* q_t,
                                          const ggml_tensor* k_t,
                                          const ggml_tensor* v_t,
                                          const ggml_tensor* mask_t,
                                          const ggml_tensor* kv_rows_t,
                                          std::size_t flat_tok,
                                          std::size_t n_tok_per_slice,
                                          float kq_scale,
                                          ggml_tensor* dst,
                                          GqaThreadScratch& scratch);

void LiveSharedPrefixFaCustom4dCallback(ggml_tensor* dst, int ith, int nth, void* userdata) {
    (void)nth;
    if (ith != 0 || dst == nullptr || userdata == nullptr) {
        return;
    }
    auto* layer_state = static_cast<LiveSharedPrefixFaLayerState*>(userdata);
    auto* owner = layer_state->owner;
    if (owner == nullptr) {
        return;
    }
    layer_state->executed = true;
    layer_state->ok = false;
    layer_state->executed_saved_kv_reads = 0u;
    layer_state->executed_saved_kv_bytes = 0u;
    owner->callback_invocations.fetch_add(1u, std::memory_order_relaxed);

    const ggml_tensor* q_t = dst->src[0];
    const ggml_tensor* k_t = dst->src[1];
    const ggml_tensor* v_t = dst->src[2];
    const ggml_tensor* mask_t = dst->src[3];
    const ggml_tensor* kv_rows_t = dst->src[4];
    if (q_t == nullptr || k_t == nullptr || v_t == nullptr || mask_t == nullptr || dst->type != GGML_TYPE_F32) {
        owner->failed_layers.fetch_add(1u, std::memory_order_relaxed);
        return;
    }

    try {
        const std::size_t dim = static_cast<std::size_t>(q_t->ne[0]);
        const std::size_t n_tok_per_slice = static_cast<std::size_t>(q_t->ne[1]);
        const std::size_t n_slices = static_cast<std::size_t>(q_t->ne[3]);
        const std::size_t n_tokens = n_tok_per_slice * n_slices;
        const std::size_t n_head = static_cast<std::size_t>(q_t->ne[2]);
        const std::size_t n_kv = static_cast<std::size_t>(k_t->ne[1]);
        const std::size_t n_kv_head = static_cast<std::size_t>(k_t->ne[2]);
        if (dim == 0u || n_tok_per_slice == 0u || n_slices == 0u || n_kv == 0u || n_kv_head == 0u ||
            (n_head % n_kv_head) != 0u || n_tokens != owner->batch_n_tokens) {
            owner->failed_layers.fetch_add(1u, std::memory_order_relaxed);
            return;
        }
        const std::size_t g_ratio = n_head / n_kv_head;
        const std::size_t n_kv_cols = kv_rows_t ? static_cast<std::size_t>(kv_rows_t->ne[0]) : n_kv;
        const bool use_avx2 = owner->allow_avx2 && HasSharedPrefixAvx2FmaSupport();

        thread_local std::vector<std::uint8_t> handled;
        handled.assign(n_tokens, 0u);
        thread_local std::vector<std::int32_t> shared_cells;
        thread_local std::vector<std::vector<std::int32_t>> agent_cells;
        thread_local std::vector<std::vector<std::int32_t>> suffix_cells;
        thread_local std::vector<std::uint32_t> cell_gen;
        thread_local std::vector<std::uint32_t> cell_cnt;
        thread_local std::uint32_t cur_cell_gen = 0u;

        if (cell_gen.size() < n_kv) {
            cell_gen.assign(n_kv, 0u);
            cell_cnt.assign(n_kv, 0u);
            cur_cell_gen = 0u;
        }

        const bool is_q4_native = (k_t->type == GGML_TYPE_Q4_0 && v_t->type == GGML_TYPE_Q4_0);
        const bool is_q8_native = (k_t->type == GGML_TYPE_Q8_0 && v_t->type == GGML_TYPE_Q8_0);
        const bool is_bf16 = (k_t->type == GGML_TYPE_BF16 && v_t->type == GGML_TYPE_BF16);
        if (!is_q8_native && !is_q4_native && !is_bf16) {
            owner->failed_layers.fetch_add(1u, std::memory_order_relaxed);
            return;
        }
        std::uint64_t layer_saved_reads = 0u;
        std::uint64_t layer_saved_bytes = 0u;
        const std::uint64_t bytes_per_tok_layer =
            (is_q8_native || is_q4_native)
                ? (static_cast<std::uint64_t>(n_kv_head) * static_cast<std::uint64_t>(dim / 32u) * 2u * (is_q4_native ? 18u : 34u))
                : (static_cast<std::uint64_t>(n_kv_head) * static_cast<std::uint64_t>(dim) * 2u * sizeof(std::uint16_t));

        const auto* k_base = static_cast<const std::uint8_t*>(k_t->data);
        const auto* v_base = static_cast<const std::uint8_t*>(v_t->data);

        for (const LiveSharedPrefixFaGroupHint& grp : owner->groups) {
            if (grp.num_agents < 2u || grp.tok_start > n_tokens ||
                grp.num_agents > (n_tokens - grp.tok_start) || grp.verified_shared_len == 0u) {
                continue;
            }
            bool overlap = false;
            for (std::size_t a = 0; a < grp.num_agents; ++a) {
                if (handled[grp.tok_start + a] != 0u) {
                    overlap = true;
                    break;
                }
            }
            if (overlap) continue;

            // Gather physical unified-KV cell IDs attended by each agent (works identically for
            // both `n_slices == 1` and `n_slices == N` from `llama_kv_cache::get_n_kv_slices`!).
            if (agent_cells.size() < grp.num_agents) agent_cells.resize(grp.num_agents);
            if (suffix_cells.size() < grp.num_agents) suffix_cells.resize(grp.num_agents);
            shared_cells.clear();
            bool has_nonzero_finite_mask = false;
            bool all_agents_nonempty = true;
            ++cur_cell_gen;
            if (cur_cell_gen == 0u) {
                std::fill(cell_gen.begin(), cell_gen.end(), 0u);
                cur_cell_gen = 1u;
            }

            for (std::size_t a = 0; a < grp.num_agents && !has_nonzero_finite_mask; ++a) {
                const std::size_t flat_tok = grp.tok_start + a;
                const std::size_t slice = flat_tok / n_tok_per_slice;
                const std::size_t tok_in_slice = flat_tok % n_tok_per_slice;
                const std::int32_t* rows = ReadKvRowsSlice(kv_rows_t, slice);
                auto& ac = agent_cells[a];
                ac.clear();
                suffix_cells[a].clear();
                for (std::size_t c = 0; c < n_kv_cols; ++c) {
                    const std::int32_t cell = rows ? rows[c] : static_cast<std::int32_t>(c);
                    if (cell < 0 || static_cast<std::size_t>(cell) >= n_kv) continue;
                    const float mv = ReadMaskValSlice(mask_t, slice, tok_in_slice, c);
                    if (mv == 0.0F) {
                        ac.push_back(cell);
                    } else if (mv != -std::numeric_limits<float>::infinity()) {
                        has_nonzero_finite_mask = true;
                        break;
                    }
                }
                if (ac.empty()) {
                    all_agents_nonempty = false;
                    break;
                }
            }
            if (has_nonzero_finite_mask || !all_agents_nonempty) {
                continue;
            }

            // Recompute exact physical cell intersection using generation-stamped counts:
            // increment once per unique cell across agents 0..N-1.
            ++cur_cell_gen;
            if (cur_cell_gen == 0u) {
                std::fill(cell_gen.begin(), cell_gen.end(), 0u);
                cur_cell_gen = 1u;
            }
            for (std::int32_t cell : agent_cells[0]) {
                const std::size_t uc = static_cast<std::size_t>(cell);
                if (cell_gen[uc] != cur_cell_gen) {
                    cell_gen[uc] = cur_cell_gen;
                    cell_cnt[uc] = 1u;
                }
            }
            for (std::size_t a = 1u; a < grp.num_agents; ++a) {
                const std::uint32_t prev_needed = static_cast<std::uint32_t>(a);
                const std::uint32_t next_cnt = static_cast<std::uint32_t>(a + 1u);
                for (std::int32_t cell : agent_cells[a]) {
                    const std::size_t uc = static_cast<std::size_t>(cell);
                    if (cell_gen[uc] == cur_cell_gen && cell_cnt[uc] == prev_needed) {
                        cell_cnt[uc] = next_cnt;
                    }
                }
            }

            // Mark shared cells (up to `verified_shared_len`) with sentinel `cur_cell_gen + 1`?
            // Use `cell_cnt[uc] = UINT32_MAX` to distinguish promoted shared cells cleanly!
            constexpr std::uint32_t kSharedMark = std::numeric_limits<std::uint32_t>::max();
            const std::uint32_t full_n = static_cast<std::uint32_t>(grp.num_agents);
            for (std::int32_t cell : agent_cells[0]) {
                const std::size_t uc = static_cast<std::size_t>(cell);
                if (cell_gen[uc] == cur_cell_gen && cell_cnt[uc] == full_n &&
                    shared_cells.size() < grp.verified_shared_len) {
                    cell_cnt[uc] = kSharedMark;
                    shared_cells.push_back(cell);
                }
            }
            for (std::size_t a = 0u; a < grp.num_agents; ++a) {
                auto& sf = suffix_cells[a];
                for (std::int32_t cell : agent_cells[a]) {
                    const std::size_t uc = static_cast<std::size_t>(cell);
                    if (!(cell_gen[uc] == cur_cell_gen && cell_cnt[uc] == kSharedMark)) {
                        sf.push_back(cell);
                    }
                }
            }

            if (is_q8_native || is_q4_native) {
                bool has_dup_id = false;
                if (grp.num_agents <= static_cast<std::size_t>(kGgmlQ8MaxAgents) &&
                    dim == static_cast<std::size_t>(kGgmlQ8HeadDim) &&
                    n_head == static_cast<std::size_t>(kGgmlQ8NumHq) &&
                    n_kv_head == static_cast<std::size_t>(kGgmlQ8NumHkv) &&
                    n_kv <= static_cast<std::size_t>(std::numeric_limits<int>::max())) {
                    // Reject groups containing duplicate physical IDs in any agent row (route to exact fallback).
                    for (std::size_t a = 0u; a < grp.num_agents && !has_dup_id; ++a) {
                        ++cur_cell_gen;
                        if (cur_cell_gen == 0u) {
                            std::fill(cell_gen.begin(), cell_gen.end(), 0u);
                            cur_cell_gen = 1u;
                        }
                        for (std::int32_t cell : agent_cells[a]) {
                            const std::size_t uc = static_cast<std::size_t>(cell);
                            if (cell_gen[uc] == cur_cell_gen) {
                                has_dup_id = true;
                                break;
                            }
                            cell_gen[uc] = cur_cell_gen;
                        }
                    }
                    if (!has_dup_id && !shared_cells.empty()) {
                        const std::size_t q_floats = grp.num_agents * static_cast<std::size_t>(kGgmlQ8NumHq) *
                                                     static_cast<std::size_t>(kGgmlQ8HeadDim);
                        float* packed_q = EnsureScratchFloats(owner->native_q8_packed_q, q_floats);
                        float* packed_out = EnsureScratchFloats(owner->native_q8_packed_out, q_floats);
                        for (std::size_t a = 0u; a < grp.num_agents; ++a) {
                            const auto* q_tok_ptr = ReadQTokPtr(q_t, grp.tok_start + a, n_tok_per_slice);
                            for (std::size_t h = 0u; h < static_cast<std::size_t>(kGgmlQ8NumHq); ++h) {
                                std::memcpy(packed_q + (a * static_cast<std::size_t>(kGgmlQ8NumHq) + h) *
                                                           static_cast<std::size_t>(kGgmlQ8HeadDim),
                                            q_tok_ptr + h * q_t->nb[2],
                                            static_cast<std::size_t>(kGgmlQ8HeadDim) * sizeof(float));
                            }
                        }
                        std::size_t k_nb1_span = 0u, k_nb2_span = 0u, k_req_sz = 0u;
                        std::size_t v_nb1_span = 0u, v_nb2_span = 0u, v_req_sz = 0u;
                        const bool bytes_ok =
                            CheckedMul(n_kv - 1u, k_t->nb[1], &k_nb1_span) &&
                            CheckedMul(n_kv_head - 1u, k_t->nb[2], &k_nb2_span) &&
                            CheckedAdd(k_nb1_span, k_nb2_span, &k_req_sz) &&
                            CheckedAdd(k_req_sz, is_q4_native ? 72u : 136u, &k_req_sz) &&
                            CheckedMul(n_kv - 1u, v_t->nb[1], &v_nb1_span) &&
                            CheckedMul(n_kv_head - 1u, v_t->nb[2], &v_nb2_span) &&
                            CheckedAdd(v_nb1_span, v_nb2_span, &v_req_sz) &&
                            CheckedAdd(v_req_sz, is_q4_native ? 72u : 136u, &v_req_sz);
                        if (!bytes_ok) {
                            continue;
                        }
                        const std::uint64_t k_req_bytes = static_cast<std::uint64_t>(k_req_sz);
                        const std::uint64_t v_req_bytes = static_cast<std::uint64_t>(v_req_sz);
                        GgmlQ8SharedPrefixBatch qb{};
                        qb.n_agents = static_cast<int>(grp.num_agents);
                        qb.scale = layer_state->kq_scale;
                        qb.query = packed_q;
                        qb.output = packed_out;
                        qb.k = {k_base, k_req_bytes, k_t->nb[1], k_t->nb[2], k_t->nb[3], static_cast<int>(n_kv), 1};
                        qb.v = {v_base, v_req_bytes, v_t->nb[1], v_t->nb[2], v_t->nb[3], static_cast<int>(n_kv), 1};
                        qb.prefix = {shared_cells.data(), static_cast<int>(shared_cells.size())};
                        for (std::size_t a = 0u; a < grp.num_agents; ++a) {
                            qb.suffix[a] = {suffix_cells[a].data(), static_cast<int>(suffix_cells[a].size())};
                        }
                        if ((is_q4_native ? ExecuteSharedPrefixGqaDecodeGgmlQ4_0 : ExecuteSharedPrefixGqaDecodeGgmlQ8_0)(
                                qb, owner->native_q8_ws, owner->pool, 8, owner->allow_avx2)) {
                            for (std::size_t a = 0u; a < grp.num_agents; ++a) {
                                float* dst_tok = WriteDstTokPtr(dst, grp.tok_start + a, n_tok_per_slice);
                                std::memcpy(dst_tok,
                                            packed_out + a * static_cast<std::size_t>(kGgmlQ8NumHq) *
                                                             static_cast<std::size_t>(kGgmlQ8HeadDim),
                                            static_cast<std::size_t>(kGgmlQ8NumHq) *
                                                static_cast<std::size_t>(kGgmlQ8HeadDim) * sizeof(float));
                                handled[grp.tok_start + a] = 1u;
                            }
                            const std::uint64_t saved_reads =
                                static_cast<std::uint64_t>(grp.num_agents - 1u) *
                                static_cast<std::uint64_t>(shared_cells.size());
                            layer_saved_reads += saved_reads;
                            layer_saved_bytes += saved_reads * bytes_per_tok_layer;
                        }
                    }
                }
                continue;
            }

            // Bind plain pointers on the calling thread so worker threads inside `ParallelFor`
            // NEVER resolve function-local `thread_local` variables on their own uninitialized TLS.
            const std::vector<std::int32_t>* const shared_cells_ptr = &shared_cells;
            const std::vector<std::vector<std::int32_t>>* const suffix_cells_ptr = &suffix_cells;
            const std::size_t m_total = grp.num_agents * g_ratio;
            const std::size_t n_threads = (owner->pool != nullptr) ? owner->pool->num_threads() : 1u;
            SplitKPlan sk_plan{};
            const SharedPrefixGqaGeometry sk_geom{grp.num_agents, n_head, n_kv_head, dim, shared_cells.size(), 256u};
            const bool use_splitk =
                (n_threads > n_kv_head) && (shared_cells.size() >= 512u) &&
                MakeSplitKPlan(sk_geom, n_threads, /*borrow_fp32=*/true, sk_plan) &&
                (sk_plan.splits > 1u);

            if (use_splitk) {
                float* const arena_ptr = EnsureScratchFloats(owner->splitk_arena, sk_plan.floats);
                const std::size_t arena_cap = owner->splitk_arena.size();
                struct LiveSplitKOps {
                    const SplitKPlan& p;
                    const ggml_tensor* q;
                    const ggml_tensor* k;
                    const ggml_tensor* v;
                    ggml_tensor* dst;
                    const std::vector<std::int32_t>* shared;
                    const std::vector<std::vector<std::int32_t>>* tails;
                    std::size_t tok_start;
                    std::size_t per_slice;
                    float scale;
                    bool simd;

                    [[nodiscard]] float* output(std::size_t h, std::size_t a) const noexcept {
                        return WriteDstTokPtr(dst, tok_start + a, per_slice) + h * p.groups * p.geom.head_dim;
                    }
                    [[nodiscard]] std::size_t suffix_len(std::size_t a) const noexcept {
                        return (*tails)[a].size();
                    }
                    void scan(std::size_t h, std::size_t a0, std::size_t agents,
                              std::span<const std::int32_t> cells, SplitKBlock b, GqaThreadScratch& sc) const {
                        const std::size_t d = p.geom.head_dim;
                        const std::size_t rows = agents * p.groups;
                        float* const queries = EnsureScratchFloats(sc.q_unrot, rows * d);
                        for (std::size_t a = 0; a < agents; ++a) {
                            const auto* tok = ReadQTokPtr(q, tok_start + a0 + a, per_slice);
                            for (std::size_t j = 0; j < p.groups; ++j) {
                                std::memcpy(queries + (a * p.groups + j) * d,
                                            tok + (h * p.groups + j) * q->nb[2],
                                            d * sizeof(float));
                            }
                        }
                        const auto* kh = static_cast<const std::uint8_t*>(k->data) + h * k->nb[2];
                        const auto* vh = static_cast<const std::uint8_t*>(v->data) + h * v->nb[2];
                        ComputeStridedKvBf16OnlineSoftmaxRow(queries, rows, kh, k->nb[1], vh, v->nb[1],
                                                            cells, d, p.geom.tile_tokens, scale, simd,
                                                            b.m, b.l, b.u, sc);
                    }
                    void prefix(std::size_t h, SplitKRange span, SplitKBlock b) const {
                        ScopedGqaScratch sc_guard;
                        RunPackedSplitKPrefix(*this, h, b, sc_guard.get(), [&](SplitKBlock acc) {
                            scan(h, 0u, p.geom.num_agents,
                                 std::span<const std::int32_t>(*shared).subspan(span.begin, span.count),
                                 acc, sc_guard.get());
                        });
                    }
                    void suffix(std::size_t h, std::size_t a, SplitKBlock b) const {
                        ScopedGqaScratch sc_guard;
                        scan(h, a, 1u, (*tails)[a], b, sc_guard.get());
                    }
                    void store(std::size_t h, std::size_t a, SplitKBlock b) const noexcept {
                        const std::size_t d = p.geom.head_dim;
                        float* const row = output(h, a);
                        for (std::size_t j = 0; j < p.groups; ++j) {
                            const float inv_l = (b.l[j] > 0.0F && std::isfinite(b.l[j]))
                                                    ? (1.0F / b.l[j])
                                                    : (std::isnan(b.l[j]) ? std::numeric_limits<float>::quiet_NaN() : 0.0F);
                            for (std::size_t di = 0; di < d; ++di) {
                                row[j * d + di] = b.u[j * d + di] * inv_l;
                            }
                        }
                    }
                };
                const LiveSplitKOps live_ops{sk_plan, q_t, k_t, v_t, dst, shared_cells_ptr, suffix_cells_ptr,
                                             grp.tok_start, n_tok_per_slice, layer_state->kq_scale, use_avx2};
                if (!RunSplitK(sk_plan, arena_ptr, arena_cap, owner->pool, live_ops)) {
                    layer_state->ok = false;
                    owner->failed_layers.fetch_add(1u, std::memory_order_relaxed);
                    return;
                }
            } else {
                auto run_kv_head = [&, shared_cells_ptr, suffix_cells_ptr](std::size_t h_kv) {
                    ScopedGqaScratch scratch_guard;
                    GqaThreadScratch& sc = scratch_guard.get();
                    float* q_packed = EnsureScratchFloats(sc.q_unrot, m_total * dim);
                    float* m_acc = EnsureScratchFloats(sc.m_acc, m_total);
                    float* l_acc = EnsureScratchFloats(sc.l_acc, m_total);
                    float* o_acc = EnsureScratchFloats(sc.o_acc, m_total * dim);
                    std::fill(m_acc, m_acc + m_total, -std::numeric_limits<float>::infinity());
                    std::fill(l_acc, l_acc + m_total, 0.0F);
                    std::memset(o_acc, 0, m_total * dim * sizeof(float));

                    for (std::size_t a = 0; a < grp.num_agents; ++a) {
                        const auto* q_tok_ptr = ReadQTokPtr(q_t, grp.tok_start + a, n_tok_per_slice);
                        for (std::size_t g = 0; g < g_ratio; ++g) {
                            const std::size_t h_q = h_kv * g_ratio + g;
                            const auto* q_row = reinterpret_cast<const float*>(q_tok_ptr + h_q * q_t->nb[2]);
                            std::memcpy(q_packed + (a * g_ratio + g) * dim, q_row, dim * sizeof(float));
                        }
                    }

                    const auto* kh = k_base + h_kv * k_t->nb[2];
                    const auto* vh = v_base + h_kv * v_t->nb[2];
                    ComputeStridedKvBf16OnlineSoftmaxRow(q_packed, m_total, kh, k_t->nb[1], vh, v_t->nb[1],
                                                        *shared_cells_ptr, dim, /*tile_tokens=*/256u, layer_state->kq_scale,
                                                        use_avx2, m_acc, l_acc, o_acc, sc);
                    for (std::size_t a = 0; a < grp.num_agents; ++a) {
                        const auto& sf_a = (*suffix_cells_ptr)[a];
                        if (sf_a.empty()) continue;
                        const std::size_t row_off = a * g_ratio;
                        ComputeStridedKvBf16OnlineSoftmaxRow(q_packed + row_off * dim, g_ratio, kh, k_t->nb[1],
                                                            vh, v_t->nb[1], sf_a, dim, /*tile_tokens=*/256u,
                                                            layer_state->kq_scale, use_avx2,
                                                            m_acc + row_off, l_acc + row_off, o_acc + row_off * dim, sc);
                    }
                    for (std::size_t a = 0; a < grp.num_agents; ++a) {
                        float* dst_tok = WriteDstTokPtr(dst, grp.tok_start + a, n_tok_per_slice);
                        for (std::size_t g = 0; g < g_ratio; ++g) {
                            const std::size_t h_q = h_kv * g_ratio + g;
                            const std::size_t r = a * g_ratio + g;
                            const float inv_l = (l_acc[r] > 0.0F && std::isfinite(l_acc[r])) ? (1.0F / l_acc[r]) : 0.0F;
                            float* out_row = dst_tok + h_q * dim;
                            const float* acc_row = o_acc + r * dim;
                            for (std::size_t d = 0; d < dim; ++d) {
                                out_row[d] = acc_row[d] * inv_l;
                            }
                        }
                    }
                };

                if (owner->pool != nullptr && owner->pool->num_threads() > 1u && n_kv_head > 1u) {
                    owner->pool->ParallelFor(n_kv_head, run_kv_head);
                } else {
                    for (std::size_t h_kv = 0; h_kv < n_kv_head; ++h_kv) {
                        run_kv_head(h_kv);
                    }
                }
            }

            for (std::size_t a = 0; a < grp.num_agents; ++a) {
                handled[grp.tok_start + a] = 1u;
            }
            if (!shared_cells.empty()) {
                const std::uint64_t saved_reads =
                    static_cast<std::uint64_t>(grp.num_agents - 1u) * static_cast<std::uint64_t>(shared_cells.size());
                layer_saved_reads += saved_reads;
                layer_saved_bytes += saved_reads * bytes_per_tok_layer;
            }
        }

        ScopedGqaScratch sc_guard;
        for (std::size_t t = 0; t < n_tokens; ++t) {
            if (handled[t] != 0u) continue;
            if (is_q8_native || is_q4_native) {
                ComputeSingleRowExactStridedKvNative(q_t, k_t, v_t, mask_t, kv_rows_t, t, n_tok_per_slice,
                                                     layer_state->kq_scale, dst, sc_guard.get());
            } else {
                ComputeSingleRowExactStridedKvBf16(q_t, k_t, v_t, mask_t, kv_rows_t, t, n_tok_per_slice,
                                                   layer_state->kq_scale, use_avx2, dst, sc_guard.get());
            }
        }

        layer_state->ok = true;
        layer_state->executed_saved_kv_reads = layer_saved_reads;
        layer_state->executed_saved_kv_bytes = layer_saved_bytes;
        owner->executed_saved_kv_reads.fetch_add(layer_saved_reads, std::memory_order_relaxed);
        owner->executed_saved_kv_bytes.fetch_add(layer_saved_bytes, std::memory_order_relaxed);
    } catch (...) {
        layer_state->ok = false;
        owner->failed_layers.fetch_add(1u, std::memory_order_relaxed);
    }
}

}  // namespace

extern "C" {
const GgmlQ8SharedPrefixMath g_ggml_q8_shared_prefix_math = {
    {1.0, 0.6931471805459308, 0.24022650695467546,
     0.05550410941214501, 0.009618129228492806, 0.0013333450561146018,
     0.0001540341163388599, 1.531008096906667e-05, 1.3264068707857743e-06},
    1.4426950408889634074,
    -151.0,
    129.0,
    1023.0,
    -2139062144,
    0x10001,
    0x400000,
    0x0f0f0f0f,
    0x08080808,
};
}  // extern "C"

namespace {

[[nodiscard]] float GgmlQ8FromHalf(std::uint16_t h) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16u;
    std::uint32_t m = h & 1023u;
    int e = static_cast<int>((h >> 10u) & 31u);
    if (e == 31) {
        return std::bit_cast<float>(sign | 0x7F800000u | (m << 13u) | (m != 0u ? 0x400000u : 0u));
    }
    if (e == 0) {
        if (m == 0u) return std::bit_cast<float>(sign);
        e = 1;
        while (m < 1024u) {
            m <<= 1u;
            --e;
        }
        m &= 1023u;
    }
    return std::bit_cast<float>(sign | (static_cast<std::uint32_t>(e + 112) << 23u) | (m << 13u));
}

[[nodiscard]] float GgmlQ8ScaleAt(const std::uint8_t* p) noexcept {
    std::uint16_t h = 0;
    std::memcpy(&h, p, 2);
    return GgmlQ8FromHalf(h);
}

void GgmlQ8QuantizeQuery(GgmlQ8WorkingQuery& q, const float* f) noexcept {
    q.f32 = f;
    q.nan = 0.0F;
    for (int b = 0; b < 4; ++b) {
        float a = 0.0F;
        for (int j = 0; j < 32; ++j) {
            const float x = f[b * 32 + j];
            if (!std::isfinite(x)) {
                if (!std::isnan(q.nan)) {
                    q.nan = std::bit_cast<float>(std::bit_cast<std::uint32_t>(x) | 0x400000u);
                }
            } else if (std::abs(x) > a) {
                a = std::abs(x);
            }
        }
        q.d[b] = a / 127.0F;
        int sum = 0;
        const double inv = (a > 0.0F) ? (127.0 / static_cast<double>(a)) : 0.0;
        for (int j = 0; j < 32; ++j) {
            const int i = b * 32 + j;
            const double x = std::isfinite(f[i]) ? (static_cast<double>(f[i]) * inv) : 0.0;
            const int v = static_cast<int>(x + (x < 0.0 ? -0.5 : 0.5));
            sum += v;
            q.qs[i] = static_cast<std::int8_t>(v);
        }
        q.s[b] = sum;
    }
}

// Borrowed FP32 input; writes only this task's working query. No allocation or TLS.
void GgmlQ4QuantizeQuery(GgmlQ8WorkingQuery& q, const float* f) noexcept {
    q.f32 = f;
    q.nan = 0.0F;
    for (int i = 0; i < kGgmlQ8HeadDim; ++i) {
        if (!std::isfinite(f[i])) {
            GgmlQ8QuantizeQuery(q, f);  // Propagate NaNs without converting them to integers.
            return;
        }
    }
    alignas(32) GgmlBlockQ8_0 packed[4]{};
    ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(f, packed, kGgmlQ8HeadDim);
    for (int b = 0; b < 4; ++b) {
        q.d[b] = GgmlQ8FromHalf(packed[b].d_f16);
        q.s[b] = 0;
        for (int j = 0; j < 32; ++j) {
            q.qs[b * 32 + j] = packed[b].qs[j];
            q.s[b] += packed[b].qs[j];
        }
    }
}

[[nodiscard]] inline int NativeKvCode(const std::int8_t* payload, std::size_t j, bool q4) noexcept {
    if (!q4) return payload[j];
    const unsigned byte = static_cast<unsigned char>(payload[j % 16u]);
    return static_cast<int>((byte >> (j < 16u ? 0u : 4u)) & 15u) - 8;
}

void GgmlNativeScalarScan(const GgmlQ8ScanDesc& s, bool native_q4) noexcept {
    const int stride = native_q4 ? 18 : 34;
    for (int t = 0; t < s.count; ++t) {
        const int idx = s.first + t;
        const int c = s.ids ? s.ids[idx] : idx;
        const std::uint8_t* k = s.kh + s.ks * static_cast<std::uint64_t>(c);
        const std::uint8_t* v = s.vh + s.vs * static_cast<std::uint64_t>(c);
        float values[kGgmlQ8HeadDim];
        for (int b = 0; b < 4; ++b) {
            const float vd = GgmlQ8ScaleAt(v + b * stride);
            const auto* p = reinterpret_cast<const std::int8_t*>(v + b * stride + 2);
            for (int j = 0; j < 32; ++j) {
                values[32 * b + j] = vd * static_cast<float>(NativeKvCode(p, j, native_q4));
            }
        }
        for (int r = 0; r < s.nr; ++r) {
            const GgmlQ8WorkingQuery& q = s.q[r];
            GgmlQ8ScanRow& row = s.rows[r];
            float blocks[4];
            for (int b = 0; b < 4; ++b) {
                const auto* p = reinterpret_cast<const std::int8_t*>(k + b * stride + 2);
                int dot = 0;
                for (int j = 0; j < 32; ++j) {
                    dot += NativeKvCode(p, j, native_q4) * static_cast<int>(q.qs[b * 32 + j]);
                }
                blocks[b] = (GgmlQ8ScaleAt(k + b * stride) * q.d[b]) * static_cast<float>(dot);
            }
            float z = (blocks[0] + blocks[2]) + (blocks[1] + blocks[3]);
            z = std::isnan(q.nan) ? q.nan : (z * s.scale);
            if (row.logits != nullptr) row.logits[s.trace_offset + t] = z;
            if (!std::isnan(row.m) && (z > row.m || std::isnan(z))) {
                const float a = std::exp(row.m - z);
                row.l *= a;
                for (float& u : row.u) u *= a;
                row.m = z;
            }
            if (z == -std::numeric_limits<float>::infinity() &&
                row.m == -std::numeric_limits<float>::infinity()) {
                continue;
            }
            const float w = std::exp(z - row.m);
            row.l += w;
            for (int j = 0; j < kGgmlQ8HeadDim; ++j) {
                row.u[j] += w * values[j];
            }
        }
    }
}

[[nodiscard]] bool GgmlQ8CheckExtent(std::uint64_t& remaining, std::uint64_t stride, int n) noexcept {
    if (n < 1 || (n > 1 && (stride == 0u || static_cast<std::uint64_t>(n - 1) > remaining / stride))) {
        return false;
    }
    remaining -= static_cast<std::uint64_t>(n - 1) * stride;
    return true;
}

[[nodiscard]] bool ValidNativeKvLayout(const GgmlQ8KvView& x, std::uint64_t kWidth) noexcept {
    if (x.bytes < kWidth ||
        x.bytes > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) ||
        x.nb1 < kWidth || x.nb2 < kWidth) {
        return false;
    }
    std::uint64_t rest = x.bytes - kWidth;
    if (!GgmlQ8CheckExtent(rest, x.nb1, x.cells) ||
        !GgmlQ8CheckExtent(rest, x.nb2, kGgmlQ8NumHkv) ||
        !GgmlQ8CheckExtent(rest, x.nb3, x.slices)) {
        return false;
    }
    if (x.slices > 1 &&
        x.nb3 < kWidth + static_cast<std::uint64_t>(x.cells - 1) * x.nb1 +
                    static_cast<std::uint64_t>(kGgmlQ8NumHkv - 1) * x.nb2) {
        return false;
    }
    for (std::uint64_t i = 1u; i < static_cast<std::uint64_t>(kGgmlQ8NumHkv); ++i) {
        const std::uint64_t y = i * x.nb2;
        const std::uint64_t n = y / x.nb1;
        const std::uint64_t r = y % x.nb1;
        if ((n < static_cast<std::uint64_t>(x.cells) && r < kWidth) ||
            (n + 1u < static_cast<std::uint64_t>(x.cells) && x.nb1 - r < kWidth)) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] bool GgmlQ8ValidCells(GgmlQ8CellList c, int cells) noexcept {
    if (c.count < 0 || (c.count > 0 && c.ids == nullptr)) return false;
    for (int t = 0; t < c.count; ++t) {
        if (c.ids[t] < 0 || c.ids[t] >= cells) return false;
    }
    return true;
}

void GgmlQ8FinishRow(float* dst, const GgmlQ8ScanRow& x, const GgmlQ8ScanRow* y) noexcept {
    constexpr float kNegInf = -std::numeric_limits<float>::infinity();
    if (std::isnan(x.m) || (y != nullptr && std::isnan(y->m))) {
        const float nan = std::isnan(x.m) ? x.m : y->m;
        for (int i = 0; i < kGgmlQ8HeadDim; ++i) dst[i] = nan;
    } else if (y == nullptr) {
        if (x.m == kNegInf || !(x.l > 0.0F)) {
            for (int i = 0; i < kGgmlQ8HeadDim; ++i) dst[i] = 0.0F;
            return;
        }
        const float inv = 1.0F / x.l;
        for (int i = 0; i < kGgmlQ8HeadDim; ++i) dst[i] = x.u[i] * inv;
    } else {
        const float m = (x.m > y->m) ? x.m : y->m;
        const float a = (x.m == kNegInf || !(x.l > 0.0F)) ? 0.0F : std::exp(x.m - m);
        const float b = (y->m == kNegInf || !(y->l > 0.0F)) ? 0.0F : std::exp(y->m - m);
        const float denom = a * x.l + b * y->l;
        if (!(denom > 0.0F)) {
            for (int i = 0; i < kGgmlQ8HeadDim; ++i) dst[i] = 0.0F;
            return;
        }
        const float inv = 1.0F / denom;
        for (int i = 0; i < kGgmlQ8HeadDim; ++i) {
            dst[i] = (a * x.u[i] + b * y->u[i]) * inv;
        }
    }
}

void ComputeSingleRowExactStridedKvNative(const ggml_tensor* q_t,
                                          const ggml_tensor* k_t,
                                          const ggml_tensor* v_t,
                                          const ggml_tensor* mask_t,
                                          const ggml_tensor* kv_rows_t,
                                          std::size_t flat_tok,
                                          std::size_t n_tok_per_slice,
                                          float kq_scale,
                                          ggml_tensor* dst,
                                          GqaThreadScratch& scratch) {
    const std::size_t slice = flat_tok / n_tok_per_slice;
    const std::size_t tok_in_slice = flat_tok % n_tok_per_slice;
    const std::size_t dim = static_cast<std::size_t>(q_t->ne[0]);
    const std::size_t n_head = static_cast<std::size_t>(q_t->ne[2]);
    const std::size_t n_kv_head = static_cast<std::size_t>(k_t->ne[2]);
    const std::size_t n_kv = static_cast<std::size_t>(k_t->ne[1]);
    const std::size_t g_ratio = n_head / n_kv_head;
    const std::size_t n_blocks = dim / 32u;
    const bool q4 = k_t->type == GGML_TYPE_Q4_0;
    const std::size_t block_bytes = q4 ? 18u : 34u;
    const std::size_t n_kv_cols = kv_rows_t ? static_cast<std::size_t>(kv_rows_t->ne[0]) : n_kv;
    const std::int32_t* rows = ReadKvRowsSlice(kv_rows_t, slice);

    thread_local std::vector<std::int32_t> active_cells;
    thread_local std::vector<float> active_biases;
    active_cells.clear();
    active_biases.clear();
    for (std::size_t c = 0; c < n_kv_cols; ++c) {
        const std::int32_t cell = rows ? rows[c] : static_cast<std::int32_t>(c);
        if (cell < 0 || static_cast<std::size_t>(cell) >= n_kv) continue;
        const float mv = ReadMaskValSlice(mask_t, slice, tok_in_slice, c);
        if (mv == -std::numeric_limits<float>::infinity()) continue;
        active_cells.push_back(cell);
        active_biases.push_back(mv);
    }

    const auto* q_base = ReadQTokPtr(q_t, flat_tok, n_tok_per_slice);
    const auto* k_base = static_cast<const std::uint8_t*>(k_t->data);
    const auto* v_base = static_cast<const std::uint8_t*>(v_t->data);
    auto* dst_base = WriteDstTokPtr(dst, flat_tok, n_tok_per_slice);

    if (active_cells.empty()) {
        std::memset(dst_base, 0, n_head * dim * sizeof(float));
        return;
    }

    float* sc = EnsureScratchFloats(scratch.score_buf, active_cells.size());
    for (std::size_t h_kv = 0; h_kv < n_kv_head; ++h_kv) {
        const auto* kh = k_base + h_kv * k_t->nb[2];
        const auto* vh = v_base + h_kv * v_t->nb[2];
        for (std::size_t g = 0; g < g_ratio; ++g) {
            const std::size_t h_q = h_kv * g_ratio + g;
            const auto* q_ptr = reinterpret_cast<const float*>(q_base + h_q * q_t->nb[2]);
            GgmlQ8WorkingQuery query{};
            if (q4) GgmlQ4QuantizeQuery(query, q_ptr);
            float max_s = -std::numeric_limits<float>::infinity();
            for (std::size_t t = 0; t < active_cells.size(); ++t) {
                const auto* kr = kh + static_cast<std::size_t>(active_cells[t]) * k_t->nb[1];
                float dot = 0.0F;
                for (std::size_t b = 0; b < n_blocks; ++b) {
                    const float kd = GgmlQ8ScaleAt(kr + b * block_bytes);
                    const auto* kp = reinterpret_cast<const std::int8_t*>(kr + b * block_bytes + 2u);
                    float bd = 0.0F;
                    for (std::size_t j = 0; j < 32u; ++j) {
                        const int code = NativeKvCode(kp, j, q4);
                        bd += static_cast<float>(code) * (q4 ? static_cast<float>(query.qs[b * 32u + j]) : q_ptr[b * 32u + j]);
                    }
                    dot += kd * (q4 ? query.d[b] : 1.0F) * bd;
                }
                const float s = (q4 && std::isnan(query.nan)) ? query.nan : dot * kq_scale + active_biases[t];
                sc[t] = s;
                max_s = MaxPreservingNan(max_s, s);
            }
            float* out_row = dst_base + h_q * dim;
            std::memset(out_row, 0, dim * sizeof(float));
            float sum_w = 0.0F;
            for (std::size_t t = 0; t < active_cells.size(); ++t) {
                const float w = std::exp(sc[t] - max_s);
                sum_w += w;
                const auto* vr = vh + static_cast<std::size_t>(active_cells[t]) * v_t->nb[1];
                for (std::size_t b = 0; b < n_blocks; ++b) {
                    const float vd = GgmlQ8ScaleAt(vr + b * block_bytes);
                    const auto* vp = reinterpret_cast<const std::int8_t*>(vr + b * block_bytes + 2u);
                    const float wv = w * vd;
                    for (std::size_t j = 0; j < 32u; ++j) {
                        out_row[b * 32u + j] += wv * static_cast<float>(NativeKvCode(vp, j, q4));
                    }
                }
            }
            if (std::isnan(max_s) || std::isnan(sum_w)) {
                const float qnan = std::numeric_limits<float>::quiet_NaN();
                for (std::size_t d = 0; d < dim; ++d) out_row[d] = qnan;
            } else {
                const float inv_w = (sum_w > 0.0F && std::isfinite(sum_w)) ? (1.0F / sum_w) : 0.0F;
                for (std::size_t d = 0; d < dim; ++d) out_row[d] *= inv_w;
            }
        }
    }
}

}  // namespace

bool HasGgmlQ8Avx2FmaF16cSupport() noexcept {
    static const bool kSupported = []() noexcept -> bool {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
        unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
        if (!__get_cpuid(0, &eax, &ebx, &ecx, &edx) || eax < 7u) return false;
        if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) return false;
        constexpr unsigned int kReq1 = (1u << 12) | (1u << 26) | (1u << 27) | (1u << 28) | (1u << 29);
        if ((ecx & kReq1) != kReq1) return false;
        unsigned int xcr0_lo = 0, xcr0_hi = 0;
        __asm__ __volatile__("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
        if ((xcr0_lo & 6u) != 6u) return false;
        if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) return false;
        return (ebx & (1u << 5)) != 0u;
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86)) && !defined(_M_ARM64) && !defined(_M_ARM64EC)
        int x[4]{};
        __cpuid(x, 0);
        if (x[0] < 7) return false;
        __cpuid(x, 1);
        constexpr int kReq1 = (1 << 12) | (1 << 26) | (1 << 27) | (1 << 28) | (1 << 29);
        if ((x[2] & kReq1) != kReq1) return false;
        if ((_xgetbv(0) & 6ULL) != 6ULL) return false;
        __cpuidex(x, 7, 0);
        return (x[1] & (1 << 5)) != 0;
#else
        return false;
#endif
    }();
    return kSupported;
}

// Borrows immutable batch spans for this synchronous call; owns only bounded stack queries.
// Worker tasks touch disjoint workspace partials; the caller serializes workspace reuse.
// No KV allocation/repack. The format branch is uniform per scan; AVX2 is runtime-gated.
static bool ExecuteSharedPrefixGqaDecodeGgmlNative(const GgmlQ8SharedPrefixBatch& b,
                                          GgmlQ8SharedPrefixWorkspace& w,
                                          GqaDecodeThreadPool* pool,
                                          int max_threads,
                                          bool allow_avx2, bool native_q4) noexcept {
    if (b.n_agents < 1 || b.n_agents > kGgmlQ8MaxAgents ||
        b.query == nullptr || b.output == nullptr || !std::isfinite(b.scale) ||
        !b.k.data || !b.v.data || b.k.cells != b.v.cells ||
        !ValidNativeKvLayout(b.k, native_q4 ? 72u : 136u) ||
        !ValidNativeKvLayout(b.v, native_q4 ? 72u : 136u) ||
        b.slice < 0 || b.slice > b.k.slices - 1 || b.slice > b.v.slices - 1 ||
        !GgmlQ8ValidCells(b.prefix, b.k.cells)) {
        return false;
    }
    int total_suffix = 0;
    for (int a = 0; a < b.n_agents; ++a) {
        const GgmlQ8CellList c = b.suffix[a];
        if (!GgmlQ8ValidCells(c, b.k.cells) ||
            c.count > std::numeric_limits<int>::max() - total_suffix ||
            c.count > std::numeric_limits<int>::max() - b.prefix.count ||
            (c.count + b.prefix.count) == 0 ||
            (b.trace != nullptr && b.trace_stride < c.count + b.prefix.count)) {
            return false;
        }
        total_suffix += c.count;
    }

    const int pool_threads = (pool != nullptr) ? static_cast<int>(pool->num_threads()) : 1;
    const int threads = std::clamp(std::min(pool_threads, max_threads), 1, 8);
    const int splits = (threads > kGgmlQ8NumHkv && b.prefix.count >= 512) ? 2 : 1;
    const bool use_avx2 = allow_avx2 && HasGgmlQ8Avx2FmaF16cSupport();

    GgmlQ8WorkingQuery queries[kGgmlQ8NumHkv][kGgmlQ8MaxRows]{};
    for (int a = 0; a < b.n_agents; ++a) {
        for (int h = 0; h < kGgmlQ8NumHq; ++h) {
            (native_q4 ? GgmlQ4QuantizeQuery : GgmlQ8QuantizeQuery)(queries[h / kGgmlQ8Group][a * kGgmlQ8Group + (h % kGgmlQ8Group)],
                                b.query + static_cast<std::size_t>(a * kGgmlQ8NumHq + h) * kGgmlQ8HeadDim);
        }
    }

    const int n_tasks = kGgmlQ8NumHkv * splits;
    auto run_task = [&](std::size_t task_idx) noexcept {
        const int task = static_cast<int>(task_idx);
        const int h = task % kGgmlQ8NumHkv;
        const int split = task / kGgmlQ8NumHkv;
        const int begin = (split == 0) ? 0 : (b.prefix.count / 2);
        const int end = (split + 1 == splits) ? b.prefix.count : (b.prefix.count / 2);
        GgmlQ8ScanRow* rows = w.partial[split][h];
        const int nr = b.n_agents * kGgmlQ8Group;
        for (int i = 0; i < nr; ++i) {
            GgmlQ8ScanRow& r = rows[i];
            std::memset(r.u, 0, sizeof(r.u));
            r.m = -std::numeric_limits<float>::infinity();
            r.l = 0.0F;
            const std::size_t qh = static_cast<std::size_t>((i / kGgmlQ8Group) * kGgmlQ8NumHq +
                                                            h * kGgmlQ8Group + (i % kGgmlQ8Group));
            r.logits = (b.trace != nullptr) ? (b.trace + qh * static_cast<std::size_t>(b.trace_stride)) : nullptr;
        }
        const std::uint8_t* kh = b.k.data + static_cast<std::uint64_t>(b.slice) * b.k.nb3 +
                                 static_cast<std::uint64_t>(h) * b.k.nb2;
        const std::uint8_t* vh = b.v.data + static_cast<std::uint64_t>(b.slice) * b.v.nb3 +
                                 static_cast<std::uint64_t>(h) * b.v.nb2;
        GgmlQ8ScanDesc s{};
        s.kh = kh;
        s.vh = vh;
        s.ks = b.k.nb1;
        s.vs = b.v.nb1;
        s.ids = b.prefix.ids;
        s.first = begin;
        s.count = end - begin;
        s.trace_offset = begin;
        s.scale = b.scale;
        s.q = queries[h];
        s.rows = rows;
        s.nr = nr;
        if (s.count > 0) {
            if (use_avx2) {
                (native_q4 ? detail::Avx2GgmlQ4SharedPrefixScan : detail::Avx2GgmlQ8SharedPrefixScan)(s);
            } else {
                GgmlNativeScalarScan(s, native_q4);
            }
        }
        if (split + 1 != splits) return;
        for (int a = 0; a < b.n_agents; ++a) {
            s.ids = b.suffix[a].ids;
            s.first = 0;
            s.count = b.suffix[a].count;
            s.trace_offset = b.prefix.count;
            s.q = queries[h] + a * kGgmlQ8Group;
            s.rows = rows + a * kGgmlQ8Group;
            s.nr = kGgmlQ8Group;
            if (s.count > 0) {
                if (use_avx2) {
                    (native_q4 ? detail::Avx2GgmlQ4SharedPrefixScan : detail::Avx2GgmlQ8SharedPrefixScan)(s);
                } else {
                    GgmlNativeScalarScan(s, native_q4);
                }
            }
        }
    };

    try {
        const int worker_lanes = std::min(n_tasks, threads);
        if (pool != nullptr && worker_lanes > 1) {
            pool->ParallelFor(static_cast<std::size_t>(worker_lanes), [&](std::size_t lane_idx) noexcept {
                for (int t = static_cast<int>(lane_idx); t < n_tasks; t += worker_lanes) {
                    run_task(static_cast<std::size_t>(t));
                }
            });
        } else {
            for (int t = 0; t < n_tasks; ++t) {
                run_task(static_cast<std::size_t>(t));
            }
        }
    } catch (...) {
        return false;
    }

    for (int h = 0; h < kGgmlQ8NumHkv; ++h) {
        for (int i = 0; i < b.n_agents * kGgmlQ8Group; ++i) {
            float* dst = b.output + static_cast<std::size_t>((i / kGgmlQ8Group) * kGgmlQ8NumHq +
                                                             h * kGgmlQ8Group + (i % kGgmlQ8Group)) *
                                        kGgmlQ8HeadDim;
            GgmlQ8FinishRow(dst, w.partial[0][h][i], (splits == 2) ? &w.partial[1][h][i] : nullptr);
        }
    }
    return true;
}

bool ExecuteSharedPrefixGqaDecodeGgmlQ8_0(const GgmlQ8SharedPrefixBatch& b,
                                          GgmlQ8SharedPrefixWorkspace& w,
                                          GqaDecodeThreadPool* pool, int threads, bool avx2) noexcept {
    return ExecuteSharedPrefixGqaDecodeGgmlNative(b, w, pool, threads, avx2, false);
}

bool ExecuteSharedPrefixGqaDecodeGgmlQ4_0(const GgmlQ4SharedPrefixBatch& b,
                                          GgmlQ4SharedPrefixWorkspace& w,
                                          GqaDecodeThreadPool* pool, int threads, bool avx2) noexcept {
    return ExecuteSharedPrefixGqaDecodeGgmlNative(b, w, pool, threads, avx2, true);
}

ggml_tensor* BuildLiveSharedPrefixFaCustom4dNode(ggml_context* ctx,
                                                 ggml_tensor* q,
                                                 ggml_tensor* k,
                                                 ggml_tensor* v,
                                                 ggml_tensor* kq_mask,
                                                 ggml_tensor* kv_rows,
                                                 float kq_scale,
                                                 int il,
                                                 void* user_data) noexcept {
    if (ctx == nullptr || q == nullptr || k == nullptr || v == nullptr || kq_mask == nullptr || user_data == nullptr) {
        return nullptr;
    }
    auto* state = static_cast<LiveSharedPrefixFaHookState*>(user_data);
    if (state->groups.empty() || state->batch_n_tokens < 2u) {
        return nullptr;
    }
    const bool is_bf16 = (k->type == GGML_TYPE_BF16 && v->type == GGML_TYPE_BF16);
    const bool is_q8 = (state->enable_q8_native && k->type == GGML_TYPE_Q8_0 && v->type == GGML_TYPE_Q8_0 &&
                        q->ne[0] == kGgmlQ8HeadDim && q->ne[2] == kGgmlQ8NumHq &&
                        k->ne[2] == kGgmlQ8NumHkv && v->ne[2] == kGgmlQ8NumHkv &&
                        k->nb[0] == 34 && v->nb[0] == 34 && k->ne[1] > 0 &&
                        k->ne[1] <= std::numeric_limits<int>::max());
    const bool is_q4 = (state->enable_q4_native && k->type == GGML_TYPE_Q4_0 && v->type == GGML_TYPE_Q4_0 &&
                        q->ne[0] == kGgmlQ8HeadDim && q->ne[2] == kGgmlQ8NumHq &&
                        k->ne[2] == kGgmlQ8NumHkv && v->ne[2] == kGgmlQ8NumHkv &&
                        k->nb[0] == 18 && v->nb[0] == 18 && k->ne[1] > 0 &&
                        k->ne[1] <= std::numeric_limits<int>::max());
    if (q->type != GGML_TYPE_F32 || (!is_bf16 && !is_q8 && !is_q4)) {
        return nullptr;
    }
    if (q->nb[0] != sizeof(float) ||
        (is_bf16 && (k->nb[0] != sizeof(std::uint16_t) || v->nb[0] != sizeof(std::uint16_t)))) {
        return nullptr;
    }
    if (kq_mask->type != GGML_TYPE_F16 && kq_mask->type != GGML_TYPE_F32) {
        return nullptr;
    }
    const std::size_t mask_elem_sz = (kq_mask->type == GGML_TYPE_F16) ? sizeof(ggml_fp16_t) : sizeof(float);
    if (kq_mask->nb[0] != mask_elem_sz) {
        return nullptr;
    }
    if (kv_rows != nullptr && (kv_rows->type != GGML_TYPE_I32 || kv_rows->nb[0] != sizeof(std::int32_t))) {
        return nullptr;
    }
    const std::int64_t n_slices = q->ne[3];
    if (q->ne[1] <= 0 || n_slices <= 0 || (n_slices > 1 && kv_rows == nullptr)) {
        return nullptr;
    }
    if (q->ne[1] > (std::numeric_limits<std::int64_t>::max() / n_slices)) {
        return nullptr;
    }
    if (static_cast<std::size_t>(q->ne[1] * n_slices) != state->batch_n_tokens ||
        k->ne[3] != 1 || v->ne[3] != 1 || q->ne[0] != k->ne[0] || k->ne[0] != v->ne[0] ||
        k->ne[1] != v->ne[1] || k->ne[2] <= 0 || k->ne[2] != v->ne[2] || (q->ne[2] % k->ne[2]) != 0) {
        return nullptr;
    }
    if (kq_mask->ne[1] != q->ne[1] || kq_mask->ne[2] != 1 || kq_mask->ne[3] != n_slices) {
        return nullptr;
    }
    const std::int64_t expected_cols = kv_rows ? kv_rows->ne[0] : k->ne[1];
    if (kq_mask->ne[0] != expected_cols || (kv_rows != nullptr && kv_rows->ne[1] != n_slices)) {
        return nullptr;
    }

    if (is_q4) {
        const auto valid = [](const ggml_tensor* t) noexcept {
            // Graph construction can precede storage allocation. Validate shape and strides only.
            const GgmlQ8KvView view{nullptr, ggml_nbytes(t),
                t->nb[1], t->nb[2], t->nb[3], static_cast<int>(t->ne[1]), 1};
            return ValidNativeKvLayout(view, 72u);
        };
        if (expected_cols <= 0 || expected_cols > std::numeric_limits<int>::max() ||
            !valid(k) || !valid(v) || !std::isfinite(kq_scale) ||
            kq_mask->nb[1] % mask_elem_sz != 0 || kq_mask->nb[3] % mask_elem_sz != 0 ||
            (kv_rows && kv_rows->nb[1] % alignof(std::int32_t) != 0) ||
            q->nb[1] % alignof(float) != 0 || q->nb[2] % alignof(float) != 0 ||
            q->nb[3] % alignof(float) != 0) return nullptr;
    }

    try {
        LiveSharedPrefixFaLayerState& layer_state = state->layer_states.emplace_back();
        layer_state.owner = state;
        layer_state.kq_scale = kq_scale;
        layer_state.layer_idx = il;

        ggml_tensor* args[5]{q, k, v, kq_mask, kv_rows};
        const int n_args = (kv_rows != nullptr) ? 5 : 4;
        return ggml_custom_4d(
            ctx,
            GGML_TYPE_F32,
            q->ne[0],
            q->ne[2],
            q->ne[1],
            n_slices,
            args,
            n_args,
            &LiveSharedPrefixFaCustom4dCallback,
            /*n_tasks=*/1,
            &layer_state);
    } catch (...) {
        return nullptr;
    }
}

}  // namespace sonder::backends::llamacpp
