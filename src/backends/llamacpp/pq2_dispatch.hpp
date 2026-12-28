// Runtime-dispatched PQ2_0 x Q8_0 B=1..4 GEMV with OS AVX2+F16C+YMM check,
// shape/finite-scale validation, and exact scalar fallback matching pq2_avx2.c.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#include "pq2_avx2.h"

namespace sonder::backends::llamacpp {

inline float Pq2Fp16ToF32Scalar(std::uint16_t bits) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(bits >> 15u) << 31u;
    const std::uint32_t exp = (bits >> 10u) & 0x1Fu;
    const std::uint32_t mant = bits & 0x03FFu;
    std::uint32_t fbits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            fbits = sign;
        } else {
            std::uint32_t m = mant;
            std::uint32_t e = 113u;
            while ((m & 0x0400u) == 0u) {
                m <<= 1u;
                --e;
            }
            m &= 0x03FFu;
            fbits = sign | (e << 23u) | (m << 13u);
        }
    } else if (exp == 31u) {
        fbits = sign | 0x7F800000u | (mant << 13u);
    } else {
        fbits = sign | ((exp + 112u) << 23u) | (mant << 13u);
    }
    float out = 0.0F;
    std::memcpy(&out, &fbits, sizeof(out));
    return out;
}

inline bool ValidatePq2Q8GemvInputs(
    const std::uint8_t* weights,
    const std::uint8_t* activations,
    const float* output,
    std::size_t rows,
    std::size_t columns,
    unsigned batch) noexcept {
    if (!weights || !activations || !output) return false;
    if (batch < 1u || batch > 4u || rows == 0u || columns == 0u || (columns % 128u) != 0u) return false;
    const std::size_t kMaxSz = std::numeric_limits<std::size_t>::max();
    if (columns / 128u > kMaxSz / 34u || columns / 32u > kMaxSz / 34u) return false;
    const std::size_t w_stride = (columns / 128u) * 34u;
    const std::size_t a_stride = (columns / 32u) * 34u;
    if (rows > kMaxSz / w_stride || rows > kMaxSz / static_cast<std::size_t>(batch) ||
        static_cast<std::size_t>(batch) > kMaxSz / a_stride) {
        return false;
    }
    for (std::size_t r = 0u; r < rows; ++r) {
        const std::uint8_t* wr = weights + r * w_stride;
        for (std::size_t b = 0u; b < columns / 128u; ++b) {
            const std::uint8_t* p = wr + b * 34u;
            const std::uint16_t h = static_cast<std::uint16_t>(p[0]) |
                                    static_cast<std::uint16_t>(static_cast<std::uint16_t>(p[1]) << 8u);
            if (!std::isfinite(Pq2Fp16ToF32Scalar(h))) return false;
        }
    }
    for (unsigned bi = 0u; bi < batch; ++bi) {
        const std::uint8_t* ar = activations + static_cast<std::size_t>(bi) * a_stride;
        for (std::size_t blk = 0u; blk < columns / 32u; ++blk) {
            const std::uint8_t* p = ar + blk * 34u;
            const std::uint16_t h = static_cast<std::uint16_t>(p[0]) |
                                    static_cast<std::uint16_t>(static_cast<std::uint16_t>(p[1]) << 8u);
            if (!std::isfinite(Pq2Fp16ToF32Scalar(h))) return false;
        }
    }
    return true;
}

inline void Pq2Q8GemvB1B4Scalar(
    const std::uint8_t* weights,
    const std::uint8_t* activations,
    float* output,
    std::size_t rows,
    std::size_t columns,
    unsigned batch) noexcept {
    const std::size_t weight_stride = (columns / 128u) * 34u;
    const std::size_t activation_stride = (columns / 32u) * 34u;
    for (std::size_t row = 0u; row < rows; ++row) {
        const std::uint8_t* wr = weights + row * weight_stride;
        float sums[4] = {0.0F, 0.0F, 0.0F, 0.0F};
        for (std::size_t blk = 0u; blk < columns / 128u; ++blk) {
            const std::uint8_t* w = wr + blk * 34u;
            const std::uint16_t wh = static_cast<std::uint16_t>(w[0]) |
                                     static_cast<std::uint16_t>(static_cast<std::uint16_t>(w[1]) << 8u);
            const float wd = Pq2Fp16ToF32Scalar(wh);
            for (unsigned q = 0u; q < 4u; ++q) {
                const std::uint8_t* codes = w + 2u + q * 8u;
                const std::size_t aoff = (blk * 4u + q) * 34u;
                for (unsigned b = 0u; b < batch; ++b) {
                    const std::uint8_t* a = activations + static_cast<std::size_t>(b) * activation_stride + aoff;
                    const std::uint16_t ah = static_cast<std::uint16_t>(a[0]) |
                                             static_cast<std::uint16_t>(static_cast<std::uint16_t>(a[1]) << 8u);
                    const float ad = Pq2Fp16ToF32Scalar(ah);
                    std::int32_t dot = 0;
                    for (unsigned j = 0u; j < 32u; ++j) {
                        const std::int32_t coeff =
                            static_cast<std::int32_t>((codes[j / 4u] >> ((j % 4u) * 2u)) & 3u) - 1;
                        const std::int32_t act = static_cast<std::int32_t>(static_cast<std::int8_t>(a[2u + j]));
                        dot += coeff * act;
                    }
                    const float scale = wd * ad;
                    const float contrib = static_cast<float>(dot) * scale;
                    sums[b] = sums[b] + contrib;
                }
            }
        }
        for (unsigned b = 0u; b < batch; ++b) {
            output[row * batch + b] = sums[b];
        }
    }
}

inline bool DispatchPq2Q8GemvB1B4(
    const std::uint8_t* weights,
    const std::uint8_t* activations,
    float* output,
    std::size_t rows,
    std::size_t columns,
    unsigned batch,
    bool* used_avx2 = nullptr) noexcept {
    if (!ValidatePq2Q8GemvInputs(weights, activations, output, rows, columns, batch)) {
        if (used_avx2) *used_avx2 = false;
        return false;
    }
#if defined(SONDER_WAVE15K)
    if (sonder_pq2_has_avx2_f16c() != 0) {
        sonder_pq2_q8_gemv_b1_b4_avx2(weights, activations, output, rows, columns, batch);
        if (used_avx2) *used_avx2 = true;
        return true;
    }
#endif
    Pq2Q8GemvB1B4Scalar(weights, activations, output, rows, columns, batch);
    if (used_avx2) *used_avx2 = false;
    return true;
}

}  // namespace sonder::backends::llamacpp
