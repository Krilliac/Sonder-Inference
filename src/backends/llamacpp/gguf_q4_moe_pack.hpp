#pragma once

#include "routed_moe_swiglu.hpp"
#include "routed_predispatch.hpp"

#include <cstddef>
#include <cstdint>
#include <istream>
#include <span>
#include <string>

namespace sonder::backends::llamacpp::gguf_moe {

// Borrowed, immutable source description. Exactly one of memory / stream is set.
// Memory extent is memory.size(); streams require the actual file extent in bytes.
// Streams must be binary, seekable, initially good, and exclusively used for the
// call. Their cursor changes; caller owns their lifetime and closes them.
// Views are freely copyable/movable; no ownership or thread affinity is implied.
struct Source {
    std::span<const std::byte> memory;
    std::istream* stream = nullptr;
    std::uint64_t stream_bytes = 0;
};

// Native little-endian GGUF Q4_0 [experts, rows, columns], with byte strides
// corresponding to ggml nb[2], nb[1], nb[0]. columns is divisible by 32.
// A block is exactly 18 bytes: binary16 delta followed by 16 biased nibble bytes.
// Positive padded strides are allowed; overlapping rows/experts are rejected.
// offset and all strides are relative to Source, not to the GGUF data section.
struct Q4TensorView {
    Source source;
    std::uint64_t offset = 0;
    std::uint64_t experts = 0;
    std::uint64_t rows = 0;
    std::uint64_t columns = 0;
    std::uint64_t block_stride = 18;
    std::uint64_t row_stride = 0;
    std::uint64_t expert_stride = 0;
    std::uint32_t ggml_type = 2; // GGML_TYPE_Q4_0, verified against pinned ggml.h.
};

struct TensorTriplet {
    Q4TensorView gate; // [E,H,D]
    Q4TensorView up;   // [E,H,D]
    Q4TensorView down; // [E,D,H]
};

enum class DownEncoding {
    Native,             // Ordinary GGUF down payload; B3 execution.
    AlreadyHad32Rotated, // Caller guarantees normalized Had32 rotation before Q4.
    RotateAndRequantizeHad32 // Explicit lossy native Q4 -> Had32 -> Q4 conversion.
};

// Synchronous, single-caller load-time operation; never runs worker threads or
// SIMD and never maps a file. Output owns its buffers and moves only on success.
// If shared != nullptr, its E must be 1 and it becomes expert 0; routed experts
// follow in source order. Otherwise the first source expert is shared expert 0.
// Native / AlreadyHad32Rotated copy scales/codes bit-exactly. The explicit
// RotateAndRequantizeHad32 mode dequantizes one 8x32 down panel, applies SI's
// scalar normalized Had32, and repacks using SI scalar RTN (no scale fitting).
// NaN/Inf binary16 scales, bad types/shapes/strides/extents, overflow, short reads,
// and insufficient budget fail with out unchanged. No retained source pointers.
// Budget covers old output capacity, new output elements and metadata, and fixed
// scratch. It excludes caller source memory, stream buffers, allocator overhead,
// and process RSS. The caller must enforce the process's RSS ceiling separately.
[[nodiscard]] bool PackLayer(const TensorTriplet& routed,
                             const TensorTriplet* shared,
                             DownEncoding down_encoding,
                             std::size_t max_resident_bytes,
                             RoutedMoeLayerPacked& out,
                             std::string* error = nullptr);

// Exactly E*2048 finite row-major FP32 values, E in [3,16], routed candidates
// only. Uses existing predispatch::Prepare with nullptr hints. out unchanged on
// failure; resulting router owns its packed data and retains no row pointers.
// Single caller, no thread affinity, no allocations except error strings.
// Budget includes caller's old Router and the temporary new Router.
[[nodiscard]] bool PrepareRouter(std::span<const float> rows, int experts,
                                 std::size_t max_resident_bytes,
                                 predispatch::Router& out,
                                 std::string* error = nullptr);

} // namespace sonder::backends::llamacpp::gguf_moe
