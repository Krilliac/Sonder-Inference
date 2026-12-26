// Private ABI for an isolated /arch:AVX2 leaf. No containers or CRT helpers.
#pragma once
#include "routed_moe_swiglu_avx2_internal.hpp"

namespace sonder::backends::llamacpp::predispatch {

inline constexpr int width = 2048;
inline constexpr int blocks = width / 32;
inline constexpr int shards = 4;
inline constexpr int shard_blocks = blocks / shards;
static_assert(sizeof(RoutedMoeQ8) == 36 && offsetof(RoutedMoeQ8, code) == 4);
static_assert(sizeof(RoutedMoePair) == 288);

enum class Hint { None, T1, T0 };

struct alignas(64) Router {
    // [channel pair][expert group][4 experts][2 channels]. Zero padded.
    float packed[16 * width];
    const RoutedMoePair* first[16];
    int experts = 0;
    bool extreme_weights;
    unsigned char pad[59];
};

struct Route {
    float logits[16];
    int ids[2];
    float weights[2];
    float inv_rms;
};
static_assert(sizeof(Route) == 84);

namespace detail {
struct alignas(64) Partial {
    float peaks[shard_blocks];
    float dots[16];
    double energy;
    unsigned char pad[56];
};
struct alignas(32) Constants {
    int index[16];
    float neg_inf, max_float, min_float, small;
    double inv_width, one, inv_qmax;
    double low_energy, high_energy;
    float limit;
    unsigned char pad[4];
};
extern const Constants constants;

bool HasCompiledAvx2Leaves() noexcept;
void Accumulate(const Router& router, int shard, const float* x, const float* gamma,
                RoutedMoeQ8* dst, Partial& partial) noexcept;
bool Finish(const Router& router, const Partial* partial, float eps, int k,
            RoutedMoeQ8* dst, Route& route, Hint mode) noexcept;
void Rank(const Router& router, int k, Route& route, Hint mode) noexcept;
float Normalize(const float* x, const float* gamma, float eps, float* y) noexcept;
float Dot(const float* row, const float* y) noexcept;
}  // namespace detail
}  // namespace sonder::backends::llamacpp::predispatch
