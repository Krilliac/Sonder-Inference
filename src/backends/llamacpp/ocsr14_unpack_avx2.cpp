// Strictly isolated AVX2 translation unit for Wave-14 lane01 OCSR14 rANS frame decoding.
// Includes ONLY `ocsr14_unpack_avx2_internal.hpp` and `<immintrin.h>`.
// Compile with `/arch:AVX2 /Gy- /GF- /Zc:inline` on MSVC x64 to guarantee
// 0 COMDAT sections, 0 `_Avx2WmemEnabledWeakValue`, and 0 `std::` symbols.
#include "ocsr14_unpack_avx2_internal.hpp"

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
#include <immintrin.h>
#define SONDER_OCSR14_HAS_AVX2 1
#define SONDER_OCSR14_TARGET __attribute__((target("avx2")))
#define SONDER_OCSR14_INLINE static inline __attribute__((always_inline))
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86)) && !defined(_M_ARM64) && !defined(_M_ARM64EC)
#include <immintrin.h>
#define SONDER_OCSR14_HAS_AVX2 1
#define SONDER_OCSR14_TARGET
#define SONDER_OCSR14_INLINE static __forceinline
#else
#define SONDER_OCSR14_HAS_AVX2 0
#define SONDER_OCSR14_TARGET
#define SONDER_OCSR14_INLINE static inline
#endif

#if SONDER_OCSR14_HAS_AVX2

SONDER_OCSR14_INLINE std::uint16_t ocsr14_read_u16_le(const std::uint8_t* p) noexcept {
    return static_cast<std::uint16_t>(static_cast<std::uint32_t>(p[0]) |
                                      (static_cast<std::uint32_t>(p[1]) << 8));
}

#endif

namespace sonder::backends::llamacpp::detail {

SONDER_OCSR14_TARGET int Avx2Ocsr14DecodeFrame(int form,
                                               std::uint32_t n,
                                               const std::uint32_t* decode_table,
                                               const std::uint32_t* lut,
                                               const std::uint32_t* init_states,
                                               const std::uint8_t* renorm,
                                               std::size_t renorm_bytes,
                                               const std::uint8_t* literals,
                                               std::size_t literal_bytes,
                                               std::uint16_t* out_buf) noexcept {
#if SONDER_OCSR14_HAS_AVX2
    if (decode_table == nullptr || init_states == nullptr || (n > 0u && out_buf == nullptr)) {
        return 0;
    }
    if (form < 0 || form > 2) {
        return 0;
    }
    if (form == 1 && lut == nullptr) {
        return 0;
    }
    if (form == 2 && literal_bytes != static_cast<std::size_t>(n)) {
        return 0;
    }
    if ((renorm_bytes & 1u) != 0u) {
        return 0;
    }

    constexpr std::uint32_t kMinState = 65536u;
    const __m256i v_mask = _mm256_load_si256(reinterpret_cast<const __m256i*>(g_ocsr14_avx2_constants.mask4095));
    const __m256i v_one = _mm256_load_si256(reinterpret_cast<const __m256i*>(g_ocsr14_avx2_constants.one));

    __m256i st[8];
    for (int g = 0; g < 8; ++g) {
        for (int k = 0; k < 8; ++k) {
            if (init_states[g * 8 + k] < kMinState) {
                return 0;
            }
        }
        st[g] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(init_states + g * 8));
    }

    const std::uint8_t* ip = renorm;
    const std::uint8_t* const ip_end = renorm + renorm_bytes;
    const std::uint8_t* ep = literals;
    const std::uint8_t* const ep_end = literals + literal_bytes;

    alignas(32) std::uint32_t tmp_x[8];
    alignas(32) std::uint32_t tmp_s[8];

    for (std::uint32_t i = 0u; i < n; i += 64u) {
        for (int g = 0; g < 8; ++g) {
            const __m256i idx = _mm256_and_si256(st[g], v_mask);
            const __m256i t = _mm256_i32gather_epi32(reinterpret_cast<const int*>(decode_table), idx, 4);
            const __m256i f = _mm256_add_epi32(v_one, _mm256_and_si256(_mm256_srli_epi32(t, 12), v_mask));
            const __m256i q = _mm256_srli_epi32(st[g], 12);
            const __m256i rem = _mm256_and_si256(t, v_mask);
            const __m256i x = _mm256_add_epi32(_mm256_mullo_epi32(q, f), rem);
            const __m256i s = _mm256_srli_epi32(t, 24);

            _mm256_store_si256(reinterpret_cast<__m256i*>(tmp_x), x);
            _mm256_store_si256(reinterpret_cast<__m256i*>(tmp_s), s);

            const std::uint32_t off = i + static_cast<std::uint32_t>(g * 8);
            for (int k = 0; k < 8; ++k) {
                std::uint32_t xv = tmp_x[k];
                if (xv < kMinState) {
                    if (ip_end - ip < 2) {
                        return 0;
                    }
                    const std::uint32_t w = ocsr14_read_u16_le(ip);
                    ip += 2;
                    xv = (xv << 16) | w;
                }
                tmp_x[k] = xv;

                const std::uint32_t sv = tmp_s[k];
                std::uint16_t val = 0u;
                if (form == 2) {
                    const std::uint32_t pos = off + static_cast<std::uint32_t>(k);
                    const std::uint32_t low = (pos < n) ? static_cast<std::uint32_t>(literals[pos]) : 0u;
                    val = static_cast<std::uint16_t>(low | (sv << 8));
                } else if (sv == 255u) {
                    if (ep_end - ep < 2) {
                        return 0;
                    }
                    val = ocsr14_read_u16_le(ep);
                    ep += 2;
                } else if (form == 1) {
                    val = static_cast<std::uint16_t>(lut[sv]);
                } else {
                    val = static_cast<std::uint16_t>(sv);
                }
                out_buf[off + static_cast<std::uint32_t>(k)] = val;
            }
            st[g] = _mm256_load_si256(reinterpret_cast<const __m256i*>(tmp_x));
        }
    }

    if (ip != ip_end) {
        return 0;
    }
    if (form != 2 && ep != ep_end) {
        return 0;
    }

    for (int g = 0; g < 8; ++g) {
        _mm256_store_si256(reinterpret_cast<__m256i*>(tmp_x), st[g]);
        for (int k = 0; k < 8; ++k) {
            if (tmp_x[k] != kMinState) {
                return 0;
            }
        }
    }
    return 1;
#else
    (void)form;
    (void)n;
    (void)decode_table;
    (void)lut;
    (void)init_states;
    (void)renorm;
    (void)renorm_bytes;
    (void)literals;
    (void)literal_bytes;
    (void)out_buf;
    return 0;
#endif
}

}  // namespace sonder::backends::llamacpp::detail
