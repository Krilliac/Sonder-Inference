// Minimal zero-STL/zero-UCRT internal header shared between `ocsr14_unpack.cpp`
// and the `/arch:AVX2`-compiled `ocsr14_unpack_avx2.cpp` translation unit.
//
// CRITICAL: Keep this header strictly limited to `<cstddef>` and `<cstdint>` so compiling
// `ocsr14_unpack_avx2.cpp` with `/arch:AVX2 /Gy- /GF- /Zc:inline` emits
// 0 COMDAT sections, 0 `_Avx2WmemEnabledWeakValue`, and 0 `std::` symbols.
#pragma once

#include <cstddef>
#include <cstdint>

namespace sonder::backends::llamacpp::detail {

struct alignas(32) Ocsr14Avx2Constants {
    std::uint32_t mask4095[8];
    std::uint32_t one[8];
};

extern const Ocsr14Avx2Constants g_ocsr14_avx2_constants;

// Decodes a 64-state OCSR14 mode=5 rANS frame using AVX2 8-wide gathers (`_mm256_i32gather_epi32`).
// `form`: 0 = Direct, 1 = Mapped, 2 = High.
// `decode_table` must hold 4096 packed entries: (sym << 24) | ((freq - 1) << 12) | rank.
// `lut` must hold 256 mapped uint32 values when `form == 1` (unused otherwise).
// `init_states` must hold 64 initial states (each >= 65536).
// `out_buf` must hold at least `((n + 63) & ~63)` uint16 entries.
// Returns 1 on success (exact stream consumption and all 64 final states == 65536), 0 on error.
int Avx2Ocsr14DecodeFrame(int form,
                          std::uint32_t n,
                          const std::uint32_t* decode_table,
                          const std::uint32_t* lut,
                          const std::uint32_t* init_states,
                          const std::uint8_t* renorm,
                          std::size_t renorm_bytes,
                          const std::uint8_t* literals,
                          std::size_t literal_bytes,
                          std::uint16_t* out_buf) noexcept;

}  // namespace sonder::backends::llamacpp::detail
