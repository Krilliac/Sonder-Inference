// Minimal zero-STL/zero-UCRT internal header shared between `routed_moe_swiglu.cpp`
// and the `/arch:AVX2`-compiled `routed_moe_swiglu_avx2.cpp` translation unit.
//
// CRITICAL: Keep this header strictly limited to `<cstddef>` and `<cstdint>` so compiling
// `routed_moe_swiglu_avx2.cpp` with `/arch:AVX2 /Gy- /GF- /Zc:inline` emits
// 0 COMDAT sections, 0 `_Avx2WmemEnabledWeakValue`, and 0 `std::` symbols.
#pragma once

#include <cstddef>
#include <cstdint>

namespace sonder::backends::llamacpp {

// 36-byte symmetric Q8_0 activation block over 32 contiguous channels.
struct alignas(4) RoutedMoeQ8 {
    float d = 0.0F;
    std::int8_t code[32]{};
};

// 16-byte packed Q4_0 nibble codes (low nibble = col j, high nibble = col j + 16, biased by +8).
struct RoutedMoeCodes {
    std::uint8_t byte[16]{};
};

// 144-byte transposed 8-row Q4_0 panel per 32-column K-block.
struct RoutedMoePanel {
    std::uint16_t d[8]{};
    RoutedMoeCodes row[8]{};
};

// 288-byte interleaved 8-row gate+up Q4_0 pair per 32-column K-block.
// Each 64-byte stripe holds adjacent gate/up 4-byte dwords for row r (cols 4*j..4*j+3 lo, +16 hi).
struct RoutedMoePair {
    std::uint16_t gd[8]{};
    std::uint16_t ud[8]{};
    struct {
        std::uint8_t g[8][4]{};
        std::uint8_t u[8][4]{};
    } stripe[4]{};
};

static_assert(sizeof(RoutedMoeQ8) == 36);
static_assert(sizeof(RoutedMoeCodes) == 16);
static_assert(sizeof(RoutedMoePanel) == 144);
static_assert(sizeof(RoutedMoePair) == 288);

inline constexpr int kRoutedMoeCal = 64;

struct RoutedMoeFitResult {
    double before = 0.0;
    double after = 0.0;
    int changed = 0;
};

// Defined once as read-only data in the baseline TU (`routed_moe_swiglu.cpp`).
// Keeping constants out of the `/arch:AVX2` TU prevents MSVC from emitting pick-any COMDATs.
struct alignas(32) RoutedMoeConstants {
    int order[8];
    int bias;
    int ones;
    int mask;
    int offset;
    int lower;
    int exp_mask;
    float sign;
    float low;
    float shift;
    float tiny;
    float floor_val;
    float neg_log2e;
    float one;
    float c[6];
    float qmax;
    float q4scale;
    float round_bias;
    float invroot;
    float alpha[3];
    std::uint8_t pad[24];
};
static_assert(sizeof(RoutedMoeConstants) == 160, "RoutedMoeConstants must be 160 bytes");

}  // namespace sonder::backends::llamacpp

extern "C" {
extern const sonder::backends::llamacpp::RoutedMoeConstants g_routed_moe_constants;

void sonder_routed_moe_fwht32_avx2(float* x) noexcept;
void sonder_routed_moe_exp2_avx2(const float* x, float* y) noexcept;
void sonder_routed_moe_quantize_avx2(const float* x, sonder::backends::llamacpp::RoutedMoeQ8* y) noexcept;
void sonder_routed_moe_pair_avx2(const sonder::backends::llamacpp::RoutedMoePair* w,
                                 const sonder::backends::llamacpp::RoutedMoeQ8* x,
                                 int blocks,
                                 sonder::backends::llamacpp::RoutedMoeQ8* h) noexcept;
void sonder_routed_moe_pair_had32_avx2(const sonder::backends::llamacpp::RoutedMoePair* w,
                                       const sonder::backends::llamacpp::RoutedMoeQ8* x,
                                       int blocks,
                                       sonder::backends::llamacpp::RoutedMoeQ8* h) noexcept;
void sonder_routed_moe_probe_avx2(const sonder::backends::llamacpp::RoutedMoePair* w,
                                  const sonder::backends::llamacpp::RoutedMoeQ8* x,
                                  int blocks,
                                  float* h) noexcept;
void sonder_routed_moe_down_avx2(const sonder::backends::llamacpp::RoutedMoePanel* w,
                                 const sonder::backends::llamacpp::RoutedMoeQ8* x,
                                 int blocks,
                                 float* y,
                                 float route,
                                 bool add) noexcept;
void sonder_routed_moe_project_avx2(const sonder::backends::llamacpp::RoutedMoePanel* w,
                                    const sonder::backends::llamacpp::RoutedMoeQ8* x,
                                    int blocks,
                                    float* y) noexcept;
void sonder_routed_moe_product_avx2(const float* g, const float* u, float* h) noexcept;
void sonder_routed_moe_dense_avx2(const float* w, const float* x, int k, float* y,
                                  float route, bool add) noexcept;
void sonder_routed_moe_pack_avx2(const float* w, int k,
                                 sonder::backends::llamacpp::RoutedMoePanel* out) noexcept;
sonder::backends::llamacpp::RoutedMoeFitResult sonder_routed_moe_fit_avx2(
    const float* gate, const float* up, int k,
    sonder::backends::llamacpp::RoutedMoePair* w, int row,
    const float* design, const float* route2, float* scratch) noexcept;
sonder::backends::llamacpp::RoutedMoeFitResult sonder_routed_moe_down_fit_avx2(
    const float* rot, sonder::backends::llamacpp::RoutedMoePanel* panel, int row,
    const float* design) noexcept;
}
