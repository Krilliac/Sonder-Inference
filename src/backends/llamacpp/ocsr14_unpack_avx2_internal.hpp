// Shared POD only. All vector constants live in the baseline translation unit.
#pragma once
#include <cstddef>
#include <cstdint>

namespace sonder::backends::llamacpp::detail {
struct alignas(32) Ocsr14Avx2Constants {
    std::uint32_t mask4095[8], one[8], escape[8], min_state[8], vocab[8], sep[8], row_max[8];
    // One pshufb control per 8-lane mask, with 0x80 for implicit zeros.
    std::uint8_t expand[256][16], rows[256][16], count[256];
};
extern const Ocsr14Avx2Constants g_ocsr14_avx2_constants;

// Optional publication of complete, validated prefix blocks while decoding
// Direct lengths. Only consumed for Direct frames without escape literals.
struct PrefixStream {
    std::uint32_t* out;
    std::uint32_t expected;
    void* context;
};
void PublishOcsr14Prefix(void* context, std::uint32_t count) noexcept;

// Table = symbol:8, frequency-minus-one:12, slot-rank:12.
// Caller supplies 64 states and round_up(n,64) output elements. No input padding.
int Avx2Ocsr14DecodeFrame(int form, std::uint32_t n, const std::uint32_t* decode_table,
                          const std::uint32_t* lut, const std::uint32_t* init_states,
                          const std::uint8_t* renorm, std::size_t renorm_bytes,
                          const std::uint8_t* literals, std::size_t literal_bytes,
                          std::uint16_t* out_buf, const PrefixStream* stream=nullptr) noexcept;
bool Avx2Prefix(const std::uint16_t* in, std::uint32_t n, std::uint32_t* out,
                std::uint32_t expected, bool lengths) noexcept;

// Ranges [first,stop) start and finish on an eight-element boundary.
// keys, last and diff have >= 8 spare readable uint16_t entries.
// The dictionary is widened to 32 bits. Offsets contain V + 1 entries.
struct RankJob {
    const std::uint8_t* ends;
    const std::uint16_t *keys, *ranks, *last, *diff;
    const std::uint32_t *prev, *dictionary;
    std::uint16_t *ids, *codes;
};
bool Avx2Ranks(const RankJob& job, std::uint32_t first, std::uint32_t stop,
               std::uint32_t row) noexcept;
}  // namespace sonder::backends::llamacpp::detail
