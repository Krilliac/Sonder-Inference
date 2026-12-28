// Private MSVC x64 C ABI. The C++ caller uses the actual packed types.
#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
#include "routed_moe_swiglu_avx2_internal.hpp"
using JQ8 = sonder::backends::llamacpp::RoutedMoeQ8;
using JPair = sonder::backends::llamacpp::RoutedMoePair;
using JPanel = sonder::backends::llamacpp::RoutedMoePanel;
using JLut = sonder::backends::llamacpp::RoutedMoeConstants;
#define J_ASSERT static_assert
extern "C" {
#else
typedef struct { float d; int8_t code[32]; } JQ8;
typedef struct {
    uint16_t gd[8], ud[8];
    struct { uint8_t g[8][4], u[8][4]; } stripe[4];
} JPair;
typedef struct { uint16_t d[8]; struct { uint8_t byte[16]; } row[8]; } JPanel;
typedef struct __declspec(align(32)) {
    int order[8], bias, ones, mask, offset, lower, exp_mask;
    float sign, low, shift, tiny, floor_val, neg_log2e, one, c[6];
    float qmax, q4scale, round_bias, invroot, alpha[3];
    uint8_t pad[24];
} JLut;
extern const JLut g_routed_moe_constants;
#define J_ASSERT _Static_assert
#endif
J_ASSERT(sizeof(JQ8) == 36 && offsetof(JQ8, code) == 4, "Q8 ABI");
J_ASSERT(sizeof(JPair) == 288 && offsetof(JPair, ud) == 16 &&
         offsetof(JPair, stripe) == 32 && sizeof(((JPair*)0)->stripe[0]) == 64, "pair ABI");
J_ASSERT(sizeof(JPanel) == 144 && offsetof(JPanel, row) == 16, "down ABI");
J_ASSERT(sizeof(JLut) == 160 && offsetof(JLut, sign) == 56 &&
         offsetof(JLut, c) == 84 && offsetof(JLut, invroot) == 120, "constants ABI");

// Caller has checked AVX2/F16C/FMA. Immutable K1 input, 1..64 blocks.
// One correction vector per token is shared by all experts and all tiles.
typedef struct { const JQ8* x; int correction[64]; } JInput;
J_ASSERT(sizeof(JInput) == 264 && offsetof(JInput, correction) == 8, "prepared input ABI");
#undef J_ASSERT
void sonder_moe_prepare_j(JInput* dst, const JQ8* x, int blocks);
// One hidden tile, 4 * blocks pairs, B distinct outputs of one Q8 each.
void sonder_moe_pair_j(int batch, const JPair* w, const JInput* const* in,
                       int blocks, JQ8* const* out, int had32);
// Produce a scaled contribution for each member, no prior output read.
// Each output holds panels * 8 floats. Caller's final sum preserves slot order.
void sonder_moe_down_j(int batch, const JPanel* w, const JQ8* const* in,
                       int blocks, int panels, const float* route, float* const* out);
#ifdef __cplusplus
}
#endif
