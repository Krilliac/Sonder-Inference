// Minimal zero-STL/zero-UCRT internal header shared between `shared_prefix_gqa_decode.hpp`
// and the `/arch:AVX2`-compiled `shared_prefix_gqa_decode_avx2.cpp` translation unit.
//
// CRITICAL: Keep this header strictly limited to `<cstddef>` and `<cstdint>` so compiling
// `shared_prefix_gqa_decode_avx2.cpp` with `/arch:AVX2` never pulls in `<cwchar>` / `<string>`
// (`_Avx2WmemEnabledWeakValue = 1`) or VEX-encoded `<cmath>` / `<bit>` weak COMDATs that
// the linker could select globally for non-AVX2 translation units.
#pragma once

#include <cstddef>
#include <cstdint>

namespace sonder::backends::llamacpp {

// 34-byte symmetric INT8 block over 32 contiguous head-dimension channels
// (`1.0625 B/elem` vs `2.0000 B/elem` BF16 = `1.8824x` bandwidth reduction).
struct alignas(2) SharedKvBlockQ8_0 {
    std::uint16_t d_bf16 = 0;
    std::int8_t qs[32]{};
};
static_assert(sizeof(SharedKvBlockQ8_0) == 34, "SharedKvBlockQ8_0 must be tightly packed at 34 bytes");

// 18-byte ggml `Q4_0` binary16-scale block over 32 contiguous head-dimension channels
// (`0.5625 B/elem` vs `2.0000 B/elem` BF16 = `3.5556x` prefix compression).
// Layout: little-endian IEEE binary16 scale `d_f16` + 16 packed bytes
// `qs[j] = u[j] | (u[j + 16] << 4)`, signed nibble `c = u - 8 in [-8, 7]`.
struct alignas(2) SharedKvBlockQ4_0 {
    std::uint16_t d_f16 = 0;
    std::uint8_t qs[16]{};
};
static_assert(sizeof(SharedKvBlockQ4_0) == 18, "SharedKvBlockQ4_0 must be tightly packed at 18 bytes");

// Frozen Wave-11/12 FIR-Had32 deterministic 32-bit sign masks for the 4 RoPE-interleaved bands.
inline constexpr std::uint32_t kFirHad32SignMasks[4] = {
    3956060125u,
    4109384457u,
    3654357765u,
    2118016365u,
};

// Native unaligned 34-byte ggml `block_q8_0` (`binary16` scale + 32 signed int8 codes).
// Separate ABI from `SharedKvBlockQ8_0` (which uses `d_bf16`!) — NEVER reinterpret one as the other.
struct GgmlBlockQ8_0 {
    std::uint16_t d_f16 = 0;
    std::int8_t qs[32]{};
};
static_assert(sizeof(GgmlBlockQ8_0) == 34, "GgmlBlockQ8_0 must match ggml block_q8_0 (34 bytes)");

inline constexpr int kGgmlQ8HeadDim = 128;
inline constexpr int kGgmlQ8NumHq = 16;
inline constexpr int kGgmlQ8NumHkv = 4;
inline constexpr int kGgmlQ8Group = 4;
inline constexpr int kGgmlQ8MaxAgents = 16;
inline constexpr int kGgmlQ8MaxSplit = 2;
inline constexpr int kGgmlQ8MaxRows = kGgmlQ8MaxAgents * kGgmlQ8Group;
inline constexpr int kGgmlQ8Tile = 32;

// Exact accumulator-domain Q8_1 working query representation (`d * s` stays exact in int32).
struct alignas(32) GgmlQ8WorkingQuery {
    std::int8_t qs[kGgmlQ8HeadDim]{};
    float d[4]{};
    std::int32_t s[4]{};
    const float* f32 = nullptr;
    float nan = 0.0F;
    std::uint8_t pad[20]{};
};

// Keep the row trivial. The owning workspace value-initializes the entire
// array, avoiding per-element constructor expansion for 512 rows on MSVC.
struct alignas(64) GgmlQ8ScanRow {
    float u[kGgmlQ8HeadDim];
    float m;
    float l;
    float* logits;
    std::uint8_t pad[48];
};

struct GgmlQ8ScanDesc {
    const std::uint8_t* kh = nullptr;
    const std::uint8_t* vh = nullptr;
    std::uint64_t ks = 0;
    std::uint64_t vs = 0;
    const std::int32_t* ids = nullptr;
    int first = 0;
    int count = 0;
    int trace_offset = 0;
    float scale = 0.0F;
    const GgmlQ8WorkingQuery* q = nullptr;
    GgmlQ8ScanRow* rows = nullptr;
    int nr = 0;
};

// All nonzero constants live in the baseline TU (`shared_prefix_gqa_decode.cpp`)
// so the isolated `/arch:AVX2` TU emits 0 new `__real@`/`__ymm@` COMDATs.
struct GgmlQ8SharedPrefixMath {
    double poly[9];
    double log2e;
    double lo;
    double hi;
    double bias;
    int sign;
    int ones;
    int quiet;
    int nibble_mask;
    int nibble_bias;
};

extern "C" {
extern const GgmlQ8SharedPrefixMath g_ggml_q8_shared_prefix_math;
}

// Immutable tables are owned by the baseline translation unit. SIMD workers borrow them
// concurrently, with no mutation, allocation, ownership transfer or thread affinity.
// External loads prevent MSVC from emitting selectable AVX2 constant COMDAT sections.
struct SharedPrefixAvx2Constants {
    float fp32[23];
    int i32[9];
    int lanes[2][8];
    std::uint32_t fir_sign_masks[4];
    std::uint32_t quiet_nan;
};
extern const SharedPrefixAvx2Constants g_shared_prefix_avx2_constants;

namespace detail {

void Avx2GgmlQ4SharedPrefixScan(const GgmlQ8ScanDesc& s) noexcept;

// In-register 4-YMM normalized orthogonal 32-point Fast Walsh-Hadamard Transform (`y = H_32 * x / sqrt(32)`).
void Avx2Fwht32InPlace(float* data, std::size_t num_blocks32) noexcept;

void Avx2Fwht32Copy(const float* src, float* dst, std::size_t num_blocks32) noexcept;

// Orthogonal `FIR-Had32` 128-D transform `T = (I4 x H32) S P` (forward) or `T^T = P^T S (I4 x H32)` (inverse).
// When `use_fir_interleave` is false, computes plain `(I4 x H32)`.
void Avx2FirHad32Transform128(const float* src128, float* dst128, bool inverse,
                              bool use_fir_interleave) noexcept;

// Vectorized BF16 -> (optional `FIR-Had32` / `Had32`) -> ggml `Q4_0` block quantizer with IEEE NaN/Inf fail-safe.
// `alpha == 0.0F` selects blockwise SSE-minimizing clipping from `{1.0F, 0.94F, 0.88F}`.
void Avx2QuantizeRowBf16ToQ4_0(const std::uint16_t* src_bf16, std::size_t num_rows, std::size_t head_dim,
                                SharedKvBlockQ4_0* dst_blocks, bool apply_hadamard32,
                                bool use_fir_interleave, float alpha) noexcept;

void Avx2UnpackQ4_0ToFp32(const SharedKvBlockQ4_0* src_blocks, float* dst_fp32,
                          std::size_t num_blocks) noexcept;

// Wave-15 lane03 A3: zero-repack native-ggml 34-byte `block_q8_0` shared-prefix scan (128-D, 4 blocks).
void Avx2GgmlQ8SharedPrefixScan(const GgmlQ8ScanDesc& scan) noexcept;

// Vectorized BF16 -> (optional 4-YMM FWHT-32) -> symmetric `Q8_0` block quantizer with IEEE NaN/Inf fail-safe.
void Avx2QuantizeRowBf16ToQ8_0(const std::uint16_t* src_bf16, std::size_t num_blocks32,
                               SharedKvBlockQ8_0* dst_blocks, bool apply_hadamard32) noexcept;

// SIMD 8x8 matrix transpose helpers for packing `[8, dim] -> [dim, 8]` once before an L2-tile sweep
// and unpacking `[dim, 8] -> [8, dim]` once after all tiles finish (eliminating per-tile transposes).
void Avx2PackQueries8(const float* q_row8, std::size_t dim, float* q_t8) noexcept;

void Avx2UnpackOutputs8(const float* o_t8, std::size_t dim, float* o_row8) noexcept;

void Avx2ScaleAndPackBf16(const float* src_fp32, float scale, std::size_t count, std::uint16_t* dst_bf16,
                          float* dst_fp32) noexcept;

// Pre-packed 16-query (`2` YMMs x `4` tokens / `4` dims = `8` YMM FMA accumulators) L2-tile microkernel.
// `q_t_lo`, `q_t_hi`, `o_t_lo`, `o_t_hi` are `[dim, 8]`; `scratch_sc_w16` has capacity `>= 16 * tlen`.
void Avx2SweepFp32TileQuery16Prepacked(const float* q_t_lo, const float* q_t_hi, const float* k_tile_fp32,
                                       const float* v_tile_fp32, std::size_t tlen, std::size_t dim, float scale,
                                       float* m_acc16, float* l_acc16, float* o_t_lo, float* o_t_hi,
                                       float* scratch_sc_w16) noexcept;

// Pre-packed 8-query (`[dim, 8]` `q_t` and `o_t`, zero per-tile 8x8 transposes) L2-tile microkernel.
// `scratch_sc_w8` has capacity `>= 8 * tlen`.
void Avx2SweepFp32TileQuery8Prepacked(const float* q_t, const float* k_tile_fp32, const float* v_tile_fp32,
                                      std::size_t tlen, std::size_t dim, float scale, float* m_acc8, float* l_acc8,
                                      float* o_t, float* scratch_sc_w8) noexcept;

void Avx2SweepFp32TileQuery8(const float* q_base8, const float* k_tile_fp32, const float* v_tile_fp32,
                             std::size_t tlen, std::size_t dim, float scale, float* m_acc8, float* l_acc8,
                             float* o_base8, float* scratch_q_t, float* scratch_sc_w) noexcept;

void Avx2UnpackBf16ToFp32(const std::uint16_t* src_bf16, float* dst_fp32, std::size_t count) noexcept;

void Avx2UnpackQ8_0ToFp32(const SharedKvBlockQ8_0* src_blocks, float* dst_fp32, std::size_t num_blocks) noexcept;

void Avx2ExpSubMaxAndSum(const float* scores, float max_val, std::size_t len, float* weights_out,
                         float* sum_out) noexcept;

void Avx2DotFp32Batch4x2(const float* q0, const float* q1, const float* q2, const float* q3,
                         const float* k0_fp32, const float* k1_fp32, std::size_t dim, float scale,
                         float* out_t0_4, float* out_t1_4) noexcept;

void Avx2DotFp32Batch4(const float* q0, const float* q1, const float* q2, const float* q3,
                       const float* k_fp32, std::size_t dim, float scale, float* out4) noexcept;

void Avx2AxpyFp32Batch4x2(const float* w_t0_4, const float* w_t1_4, const float* v0_fp32,
                          const float* v1_fp32, std::size_t dim, float* o0, float* o1, float* o2,
                          float* o3) noexcept;

void Avx2AxpyFp32Batch4(float w0, float w1, float w2, float w3, const float* v_fp32, std::size_t dim,
                        float* o0, float* o1, float* o2, float* o3) noexcept;

void Avx2DotBf16Batch4(const float* q0, const float* q1, const float* q2, const float* q3,
                       const std::uint16_t* k_bf16, std::size_t dim, float scale, float* out4) noexcept;

float Avx2DotBf16Single(const float* q, const std::uint16_t* k_bf16, std::size_t dim, float scale) noexcept;

void Avx2AxpyBf16Batch4(float w0, float w1, float w2, float w3, const std::uint16_t* v_bf16,
                        std::size_t dim, float* o0, float* o1, float* o2, float* o3) noexcept;

void Avx2AxpyBf16Single(float w, const std::uint16_t* v_bf16, std::size_t dim, float* o) noexcept;

void Avx2DotQ8_0Batch4(const float* q0, const float* q1, const float* q2, const float* q3,
                       const SharedKvBlockQ8_0* k_blocks, std::size_t num_blocks, float scale,
                       float* out4) noexcept;

float Avx2DotQ8_0Single(const float* q, const SharedKvBlockQ8_0* k_blocks, std::size_t num_blocks,
                        float scale) noexcept;

void Avx2AxpyQ8_0Batch4(float w0, float w1, float w2, float w3, const SharedKvBlockQ8_0* v_blocks,
                        std::size_t num_blocks, float* o0, float* o1, float* o2, float* o3) noexcept;

void Avx2AxpyQ8_0Single(float w, const SharedKvBlockQ8_0* v_blocks, std::size_t num_blocks,
                        float* o) noexcept;

}  // namespace detail
}  // namespace sonder::backends::llamacpp
