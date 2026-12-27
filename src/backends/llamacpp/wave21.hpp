#pragma once
#include "routed_moe_swiglu_avx2_internal.hpp"

using Act = sonder::backends::llamacpp::RoutedMoeQ8;
using Panel = sonder::backends::llamacpp::RoutedMoePanel;
using U64 = unsigned long long;
struct Q4 { unsigned short d; unsigned char q[16]; };
struct Q8 { unsigned short d; signed char q[32]; };
static_assert(sizeof(Q4)==18 && sizeof(Q8)==34);
struct Math21 {
    int mask, offset, ones, delta, bias, mant, base, exp;
    float one, half, inv, c7, c5, c3, c1, ln2;
};
struct Item21 { float z; int id; };
struct alignas(64) Top21 { Item21 a[64]; int n, invalid; unsigned char pad[56]; };
struct alignas(64) Top8_21 { Item21 a[8]; int n, invalid; unsigned char pad[56]; };
struct alignas(32) State21 { U64 s[8][4]; };
static_assert(sizeof(Top21) == 576);
static_assert(sizeof(Top8_21) == 128);
extern "C" {
extern const Math21 math21;
// Internal AVX2 leaf ABI. The caller validates extents, 1..64 k and finite parameters.
// The activation codes in the Q8 head must be symmetric (-127 through 127).
// Pass exactly one of logits or a zero-initialized heap, append tiles in ascending order.
void w21_head(const Q8* w, const Act* x, int blocks, int firstTile, int endTile,
              float* logits, Top21* heap, int k) noexcept;
// Zero-logit-buffer fused Q8_0 x Q8_0 lm_head + centered atanh Gumbel-Max / Top-k (1 <= k <= 8).
// When t == 0.0f, runs the exact greedy branch without touching rng.
// Never uses uncentered degree-3 fast_log2f. Appends into caller-zeroed Top8_21.
void w21_head_gumbel(const Q8* w, const Act* x, int blocks, int firstTile, int endTile,
                     float t, State21* rng, Top8_21* out, int k) noexcept;
int w21_merge_top8(const Top8_21* parts, int nt, int k, Item21* out) noexcept;
void w21_collect(const float* z, int begin, int end, Top21* heap, int k) noexcept;
int w21_merge(const Top21* heaps, int nt, int k, double logCut, Item21* out) noexcept;
void w21_seed(State21* rng, U64 seed) noexcept;
int w21_draw(const Item21* sorted, int n, double t, State21* rng) noexcept;
void w21_q4(int batch, const Q4* w, const Act* const* x, float* const* y,
            int blocks, int rows) noexcept;
void w21_b5(int batch, const Panel* w, const Act* const* x, float* const* y,
            int blocks, int panels, const float* routes, int add) noexcept;
U64 w21_stream(const void* data, int units128) noexcept;
}
