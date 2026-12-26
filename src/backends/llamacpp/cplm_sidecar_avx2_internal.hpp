// Minimal zero-STL/zero-UCRT internal header shared between `cplm_sidecar.cpp`
// and the `/arch:AVX2`-compiled `cplm_sidecar_avx2.cpp` translation unit.
//
// CRITICAL: Keep this header strictly limited to `<cstddef>` and `<cstdint>` so compiling
// `cplm_sidecar_avx2.cpp` with `/arch:AVX2` never pulls in `<cwchar>` / `<string>`
// (`_Avx2WmemEnabledWeakValue = 1`) or VEX-encoded stdlib COMDATs.
#pragma once

#include <cstddef>
#include <cstdint>

namespace sonder::backends::llamacpp {

// 36-byte symmetric INT8 pointer-key block over 32 contiguous channels
// (`float` FP32 scale `absmax / 127.0f` + 32 RNE `int8_t` codes clamped to `[-127, 127]`).
// Two blocks per 64-D key = `72 B/key/stream` (`3.56x` smaller than `256 B` FP32).
// Excluding `-128` keeps `VPSIGNB` + `VPMADDUBSW` strictly overflow-free (`2 * 127^2 = 32258 < 32767`).
struct alignas(4) CplmPointerBlockQ8_0 {
    float d = 0.0F;
    std::int8_t qs[32]{};
};
static_assert(sizeof(CplmPointerBlockQ8_0) == 36, "CplmPointerBlockQ8_0 must be tightly packed at 36 bytes");

// Wave-15B lane10 Q2 fused Q8_0 4-projection ([q_sym; k_sym; q_ind; k_ind]) layout.
// Each tile packs 8 output rows x 32 input channels (288 bytes = 256B codes + 16B FP16 scales + 16B pad).
struct alignas(32) CplmQ8ProjInputBlock {
    std::int8_t codes[32]{};
    float d = 0.0F;
    std::uint8_t pad[28]{};
};
struct alignas(32) CplmQ8ProjTile8 {
    std::int8_t codes[8][32]{};
    std::uint16_t scales[8]{};
    std::uint8_t reserved[16]{};
};
static_assert(sizeof(CplmQ8ProjInputBlock) == 64, "CplmQ8ProjInputBlock must be 64 bytes");
static_assert(sizeof(CplmQ8ProjTile8) == 288, "CplmQ8ProjTile8 must be 288 bytes");

// External read-only constants defined in baseline TU (`cplm_sidecar.cpp`) so the
// isolated `/arch:AVX2` TU emits 0 new COMDATs.
struct CplmExpConstants {
    float poly[6];
    float log2e, min_log2, max_log2, denorm_floor, clamp, neg_inf, neg_zero;
    std::uint32_t qnan_bits;
    int bias;
};
extern const CplmExpConstants g_cplm_exp;

struct alignas(32) CplmQ8ProjConstants {
    float q_min;
    float q_one;
    float q_max;
    float q_neg_max;
    int abs_mask;
    int exp_mask;
    int q_perm[8];
    std::int16_t q_ones[16];
    std::uint8_t pad[8];
};
static_assert(sizeof(CplmQ8ProjConstants) == 96, "CplmQ8ProjConstants must be 96 bytes");

}  // namespace sonder::backends::llamacpp

extern "C" {
extern const sonder::backends::llamacpp::CplmQ8ProjConstants g_cplm_q8_proj_constants;
}

namespace sonder::backends::llamacpp::detail {

// Single-precision dot product: sum_{i=0}^{dim-1} a[i] * b[i].
float Avx2CplmDot(const float* a, const float* b, std::size_t dim) noexcept;

// Row-major matrix-vector multiply: out[r] = dot(w[r * cols ..], x), r in [0, rows).
void Avx2CplmMatVec(const float* w, const float* x, std::size_t rows, std::size_t cols, float* out) noexcept;

// Pointer attention dot products: out_scores[j] = dot(q, keys[j * dim ..]) * scale, j in [0, n_keys).
void Avx2CplmPointerDots(const float* q, const float* keys, std::size_t n_keys, std::size_t dim, float scale,
                         float* out_scores) noexcept;

// Two-pass L2-resident AVX2 vocabulary stats for exact CPLM uncertainty features + optional unseen support LSE.
// Matches `CPLMPointerHead._vocab_chunked_logits_stats`:
//   d = max(z - top1, -120.0), e = exp(d), s = sum(e), t = -sum(d * e).
// Caller computes final `log(s)` outside this TU to keep `<cmath>` out of the `/arch:AVX2` TU.
struct CplmVocabStatsRaw {
    float top1 = 0.0F;
    float top2 = 0.0F;
    std::int32_t top1_idx = 0;
    float sum_exp = 0.0F;
    float sum_neg_d_exp = 0.0F;
    float unseen_max = 0.0F;
    float unseen_sum_exp = 0.0F;
    int has_finite = 0;
    int has_unseen = 0;
};

CplmVocabStatsRaw Avx2CplmVocabStats(const float* logits, std::size_t vocab_size, const std::uint32_t* seen_gen,
                                     std::uint32_t cur_gen) noexcept;

// Vectorized base-LM log-prob fill: out_lp[v] = base_offset + logits[v].
void Avx2CplmFillBaseLogProbs(const float* logits, std::size_t vocab_size, float base_offset,
                              float* out_lp) noexcept;

// Vectorized softcap + optional centering + PMI prior add into `out_logits` (used when `use_pmi_prior` or `softcap > 0`).
// Here `centering_bias = -h_dot_w_mean`; prior is `prior_scale * unigram_prior[v] + lm_delta_bias[v]`.
void Avx2CplmAddCenteredPrior(const float* src_logits, std::size_t vocab_size, float centering_bias,
                              float prior_scale, const float* unigram_prior, const float* lm_delta_bias,
                              float* dst_logits) noexcept;

// Applies exact support-partitioned tilt in place:
//   out[v] = (seen ? lp[v] : lp[v] + delta) - log_z.
void Avx2CplmApplySupportTilt(float* lp, std::size_t vocab_size, const std::uint32_t* seen_gen,
                              std::uint32_t cur_gen, float delta, float log_z) noexcept;

// Adds a constant scalar strictly to unseen (novel) entries (`seen_gen[v] != cur_gen`):
//   if (seen_gen[v] != cur_gen) lp[v] += add_unseen;
void Avx2CplmAddToUnseen(float* lp, std::size_t vocab_size, const std::uint32_t* seen_gen,
                          std::uint32_t cur_gen, float add_unseen) noexcept;

// Pure leaf AVX2 16-way u16 lookup inside a pre-narrowed sorted slice [lo, hi) with hi - lo <= 32.
// Caller must gate on full CPUID + OSXSAVE + XGETBV YMM support and guarantee keys[0..rows-1] remain
// immutable during the call. Anchors 32-byte loads inside [0, rows) so short buckets never read OOB.
bool Avx2CplmCsrFindU16(const std::uint16_t* keys, std::size_t rows,
                        std::size_t lo, std::size_t hi, std::uint16_t query,
                        std::size_t* out_row) noexcept;

// Pure-leaf AVX2 symmetric `Q8_0` pointer-key pack (`[-127, 127]` clamped, FP32 scale).
void Avx2CplmPackQ8_0(const float* src, std::size_t num_blocks32,
                      CplmPointerBlockQ8_0* dst) noexcept;

// Pure-leaf AVX2 `VPSIGNB` + `VPMADDUBSW` + `VPMADDWD` dot product over `num_blocks32` blocks.
float Avx2CplmDotQ8_0(const CplmPointerBlockQ8_0* a, const CplmPointerBlockQ8_0* b,
                      std::size_t num_blocks32) noexcept;

// Pure-leaf AVX2 `Q8_0` pointer-key sweep: `out_scores[j] = scale * dot(q_blocks, keys[j * num_blocks32 ..])`.
void Avx2CplmPointerDotsQ8_0(const CplmPointerBlockQ8_0* q_blocks, const CplmPointerBlockQ8_0* keys,
                             std::size_t n_keys, std::size_t num_blocks32, float scale,
                             float* out_scores) noexcept;

// Pure-leaf AVX2 fast Remez `exp2`-based shifted exp sum:
//   *sum_out = sum_j exp(scores[j] - max_val) in FP64.
// Entries with (scores[j] - max_val) * log2(e) < -126.0F contribute exact +0.0F;
// upper differences are clamped to 126.0F / log2(e). Propagates quiet NaN deterministically.
void Avx2CplmExpSubMaxSum(const float* scores, std::size_t n, float max_val,
                          double* sum_out) noexcept;

// Pure-leaf AVX2 fast Remez `exp2` max+sum+exp-weight sweep for pointer streams.
// Writes `exp(scores[j] - *max_out)` to `exp_out[j]` (when non-null) and returns
// `sum(exp(scores[j] - *max_out))` in FP64 (`< 1.06 ULP` per lane via Lane 07 `exp2_normal_8`).
// Propagates quiet NaN deterministically regardless of lane position.
double Avx2CplmPointerLseAndSub(const float* scores, std::size_t n, float* exp_out,
                                float* max_out) noexcept;

// Wave-15B lane10 Q2 fused Q8_0 4-projection packing & forward pass (rows % 8 == 0, cols % 32 == 0).
void Avx2CplmPackQ8ProjTiles(const float* w, std::size_t rows, std::size_t cols,
                             CplmQ8ProjTile8* dst_tiles) noexcept;
void Avx2CplmFusedQ8Proj(const CplmQ8ProjTile8* tiles, std::size_t rows, std::size_t cols,
                         const float* h, CplmQ8ProjInputBlock* input_scratch,
                         float* out) noexcept;

}  // namespace sonder::backends::llamacpp::detail
