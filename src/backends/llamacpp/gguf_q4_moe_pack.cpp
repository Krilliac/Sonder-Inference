#include "gguf_q4_moe_pack.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <utility>

namespace sonder::backends::llamacpp::gguf_moe {
namespace {
constexpr std::uint64_t kBlockBytes = 18;
constexpr std::size_t kChunkBlocks = 256;
constexpr std::size_t kInputScratchBytes = kChunkBlocks * kBlockBytes;
constexpr std::size_t kScratchBytes = kInputScratchBytes + 8 * 32 * sizeof(float);

bool Fail(std::string* error, const char* message) {
    if (error) *error = message;
    return false;
}

bool Add(std::uint64_t a, std::uint64_t b, std::uint64_t& out) noexcept {
    if (b > std::numeric_limits<std::uint64_t>::max() - a) return false;
    out = a + b;
    return true;
}

bool Mul(std::uint64_t a, std::uint64_t b, std::uint64_t& out) noexcept {
    if (a && b > std::numeric_limits<std::uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

// Adds storage with overflow checking. Private helpers borrow every argument,
// have no thread affinity, and neither retain pointers nor transfer ownership.
bool Storage(std::uint64_t count, std::uint64_t size, std::uint64_t& total) noexcept {
    std::uint64_t bytes = 0;
    return Mul(count, size, bytes) && Add(total, bytes, total);
}

bool Validate(const Q4TensorView& v, std::string* error) {
    const bool memory = !v.source.memory.empty();
    const bool stream = v.source.stream != nullptr;
    if (memory == stream || (stream && v.source.memory.data() != nullptr))
        return Fail(error, "Q4 source requires exactly one memory span or stream");
    if (stream && !v.source.stream->good())
        return Fail(error, "Q4 stream is not initially good");
    if (v.ggml_type != 2 || !v.experts || !v.rows || !v.columns || v.columns % 32)
        return Fail(error, "Q4 type or tensor dimensions are invalid");
    if (v.block_stride < kBlockBytes)
        return Fail(error, "Q4 block stride overlaps blocks");
    std::uint64_t row_end = 0, plane_end = 0, tensor_end = 0;
    if (!Mul(v.columns / 32 - 1, v.block_stride, row_end) ||
        !Add(row_end, kBlockBytes, row_end) || v.row_stride < row_end ||
        !Mul(v.rows - 1, v.row_stride, plane_end) ||
        !Add(plane_end, row_end, plane_end) || v.expert_stride < plane_end ||
        !Mul(v.experts - 1, v.expert_stride, tensor_end) ||
        !Add(tensor_end, plane_end, tensor_end) ||
        !Add(tensor_end, v.offset, tensor_end))
        return Fail(error, "Q4 strides overlap or extent arithmetic overflows");
    const std::uint64_t available = memory ? v.source.memory.size() : v.source.stream_bytes;
    if (tensor_end > available)
        return Fail(error, "Q4 tensor exceeds source extent");
    if (stream && tensor_end > static_cast<std::uint64_t>(std::numeric_limits<std::streamoff>::max()))
        return Fail(error, "Q4 tensor exceeds stream seek range");
    return true;
}

bool TripletValid(const TensorTriplet& t, std::string* error) {
    if (!Validate(t.gate, error) || !Validate(t.up, error) || !Validate(t.down, error)) return false;
    if (t.gate.rows != t.up.rows || t.gate.columns != t.up.columns ||
        t.gate.experts != t.up.experts || t.gate.experts != t.down.experts ||
        t.down.rows != t.gate.columns || t.down.columns != t.gate.rows ||
        t.gate.rows % 32 || t.gate.rows > static_cast<std::uint64_t>(std::numeric_limits<int>::max()) ||
        t.gate.columns > static_cast<std::uint64_t>(std::numeric_limits<int>::max()))
        return Fail(error, "Q4 gate/up/down shapes disagree or are unsupported");
    return true;
}

bool Read(const Source& source, std::uint64_t offset, std::size_t bytes, std::uint64_t& cursor,
          std::byte* dst, std::string* error) {
    // All address arithmetic and extents were validated before allocation.
    // Byte copies avoid alignment/aliasing UB; no cast to block_q4_0 is needed.
    if (!source.memory.empty()) {
        std::memcpy(dst, source.memory.data() + static_cast<std::size_t>(offset), bytes);
        return true;
    }
    auto& in = *source.stream;
    if (cursor != offset) in.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    if (!in) return Fail(error, "Q4 source seek failed");
    in.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(bytes));
    if (!in || in.gcount() != static_cast<std::streamsize>(bytes))
        return Fail(error, "Q4 source short read");
    cursor = offset + bytes;
    return true;
}

enum class Destination { Gate, Up, Down };

// Linear source reads, bounded stack scratch, no per-row allocations. Destination
// writes transpose rows into 8-row panels, preserving all bytes. This load-time
// path has scalar validation branches and invokes no ISA-specific instructions.
bool CopyTensor(const Q4TensorView& v, std::uint64_t expert,
                RoutedMoeExpertPacked& dst, Destination which, std::string* error) {
    std::array<std::byte, kInputScratchBytes> scratch;
    std::uint64_t cursor = std::numeric_limits<std::uint64_t>::max();
    const std::uint64_t blocks = v.columns / 32;
    for (std::uint64_t r = 0; r < v.rows; ++r) {
        const std::uint64_t row_offset = v.offset + expert * v.expert_stride + r * v.row_stride;
        for (std::uint64_t b = 0; b < blocks;) {
            const auto count = static_cast<std::size_t>(std::min<std::uint64_t>(blocks - b, kChunkBlocks));
            const std::byte* chunk = scratch.data();
            if (v.block_stride == kBlockBytes && !v.source.memory.empty()) {
                chunk = v.source.memory.data() + row_offset + b * kBlockBytes;
            } else if (v.block_stride == kBlockBytes) {
                if (!Read(v.source, row_offset + b * kBlockBytes, count * kBlockBytes, cursor, scratch.data(), error))
                    return false;
            } else {
                for (std::size_t j = 0; j < count; ++j) {
                    if (!Read(v.source, row_offset + (b + j) * v.block_stride,
                              kBlockBytes, cursor, scratch.data() + j * kBlockBytes, error)) return false;
                }
            }
            for (std::size_t j = 0; j < count; ++j) {
                const std::byte* block = chunk + j * kBlockBytes;
                const auto scale = static_cast<std::uint16_t>(
                    std::to_integer<unsigned>(block[0]) | (std::to_integer<unsigned>(block[1]) << 8));
                if ((scale & 0x7c00U) == 0x7c00U)
                    return Fail(error, "Q4 scale is NaN or infinity");
                const auto index = static_cast<std::size_t>((r / 8) * blocks + b + j);
                const auto lane = static_cast<std::size_t>(r % 8);
                if (which == Destination::Down) {
                    auto& panel = dst.down[index];
                    panel.d[lane] = scale;
                    std::memcpy(panel.row[lane].byte, block + 2, 16);
                } else {
                    auto& pair = dst.gate_up[index];
                    if (which == Destination::Gate) pair.gd[lane] = scale;
                    else pair.ud[lane] = scale;
                    for (std::size_t stripe = 0; stripe < 4; ++stripe) {
                        auto* codes = which == Destination::Gate ? pair.stripe[stripe].g[lane] : pair.stripe[stripe].u[lane];
                        std::memcpy(codes, block + 2 + stripe * 4, 4);
                    }
                }
            }
            b += count;
        }
    }
    return true;
}

bool OldStorage(const RoutedMoeLayerPacked& layer, std::uint64_t& total) noexcept {
    if (!Storage(layer.experts.capacity(), sizeof(RoutedMoeExpertPacked), total)) return false;
    for (const auto& expert : layer.experts) {
        if (!Storage(expert.gate_up.capacity(), sizeof(RoutedMoePair), total) ||
            !Storage(expert.down.capacity(), sizeof(RoutedMoePanel), total)) return false;
    }
    return true;
}

// Caller exclusively owns the panel. Fixed 1 KiB stack tile, no heap allocation;
// normalized Had32 and RTN delegate to the existing scalar SI primitives.
bool RotateDown(RoutedMoeExpertPacked& expert, std::string* error) {
    std::array<float, 8 * 32> tile;
    for (auto& panel : expert.down) {
        for (std::size_t r = 0; r < 8; ++r) {
            const auto half = panel.d[r];
            const int exponent = (half >> 10) & 31;
            const int fraction = half & 1023;
            float scale = exponent == 0 ? std::ldexp(static_cast<float>(fraction), -24) :
                std::ldexp(static_cast<float>(1024 + fraction), exponent - 25);
            if (half & 0x8000U) scale = -scale;
            for (std::size_t j = 0; j < 16; ++j) {
                const auto byte = panel.row[r].byte[j];
                tile[r * 32 + j] = scale * static_cast<float>(static_cast<int>(byte & 15) - 8);
                tile[r * 32 + j + 16] = scale * static_cast<float>(static_cast<int>(byte >> 4) - 8);
            }
            RoutedMoeFwht32(tile.data() + r * 32, false);
        }
        RoutedMoePackPanelRtn(tile.data(), 32, &panel, false);
        for (auto scale : panel.d) {
            if ((scale & 0x7c00U) == 0x7c00U)
                return Fail(error, "Had32 requantization exceeds finite Q4 scale range");
        }
    }
    return true;
}
} // namespace

bool PackLayer(const TensorTriplet& routed, const TensorTriplet* shared,
               DownEncoding down_encoding, std::size_t max_resident_bytes,
               RoutedMoeLayerPacked& out, std::string* error) {
    if (error) error->clear();
    if (down_encoding != DownEncoding::Native && down_encoding != DownEncoding::AlreadyHad32Rotated &&
        down_encoding != DownEncoding::RotateAndRequantizeHad32)
        return Fail(error, "Q4 down encoding is invalid");
    if (!TripletValid(routed, error)) return false;
    if (shared && (!TripletValid(*shared, error) || shared->gate.experts != 1 ||
                   shared->gate.rows != routed.gate.rows || shared->gate.columns != routed.gate.columns))
        return Fail(error, "Q4 shared triplet must contain one matching expert");
    std::uint64_t experts = 0;
    if (!Add(routed.gate.experts, shared ? 1U : 0U, experts) ||
        experts > static_cast<std::uint64_t>(std::numeric_limits<int>::max()))
        return Fail(error, "Q4 expert count exceeds SI integer range");
    const auto d = routed.gate.columns;
    const auto h = routed.gate.rows;
    std::uint64_t gu = 0, dn = 0, bytes = sizeof(RoutedMoeLayerPacked) * 2 + kScratchBytes;
    if (!Mul(h / 8, d / 32, gu) || !Mul(d / 8, h / 32, dn) ||
        gu > std::numeric_limits<std::size_t>::max() / sizeof(RoutedMoePair) ||
        dn > std::numeric_limits<std::size_t>::max() / sizeof(RoutedMoePanel) ||
        !OldStorage(out, bytes) || !Storage(experts, sizeof(RoutedMoeExpertPacked), bytes))
        return Fail(error, "Q4 output size overflows");
    std::uint64_t per_expert = 0;
    if (!Storage(gu, sizeof(RoutedMoePair), per_expert) ||
        !Storage(dn, sizeof(RoutedMoePanel), per_expert) ||
        !Storage(experts, per_expert, bytes) || bytes > max_resident_bytes)
        return Fail(error, "Q4 packing exceeds resident storage budget");
    try {
        RoutedMoeLayerPacked next;
        next.dim = static_cast<int>(d);
        next.ffn_dim = static_cast<int>(h);
        next.num_experts = static_cast<int>(experts);
        next.down_had32 = down_encoding != DownEncoding::Native;
        next.experts.resize(static_cast<std::size_t>(experts));
        for (std::uint64_t e = 0; e < experts; ++e) {
            auto& dst = next.experts[static_cast<std::size_t>(e)];
            dst.gate_up.resize(static_cast<std::size_t>(gu));
            dst.down.resize(static_cast<std::size_t>(dn));
            const auto& src = shared && e == 0 ? *shared : routed;
            const auto source_e = shared && e != 0 ? e - 1 : (shared ? 0 : e);
            if (!CopyTensor(src.gate, source_e, dst, Destination::Gate, error) ||
                !CopyTensor(src.up, source_e, dst, Destination::Up, error) ||
                !CopyTensor(src.down, source_e, dst, Destination::Down, error)) return false;
            if (down_encoding == DownEncoding::RotateAndRequantizeHad32 && !RotateDown(dst, error)) return false;
        }
        // Actual vector capacities can exceed requested sizes on some libraries.
        std::uint64_t actual = sizeof(RoutedMoeLayerPacked) * 2 + kScratchBytes;
        if (!OldStorage(out, actual) || !OldStorage(next, actual) || actual > max_resident_bytes)
            return Fail(error, "Q4 allocated capacities exceed storage budget");
        out = std::move(next);
        return true;
    } catch (const std::bad_alloc&) {
        return Fail(error, "Q4 packing allocation failed");
    } catch (const std::length_error&) {
        return Fail(error, "Q4 packing exceeds vector limits");
    } catch (const std::ios_base::failure&) {
        return Fail(error, "Q4 source stream operation failed");
    }
}

bool PrepareRouter(std::span<const float> rows, int experts,
                   std::size_t max_resident_bytes, predispatch::Router& out,
                   std::string* error) {
    if (error) error->clear();
    if (experts < 3 || experts > 16 || rows.size() != static_cast<std::size_t>(experts) * predispatch::width)
        return Fail(error, "K1 router requires 3..16 rows of width 2048");
    if (max_resident_bytes < 2 * sizeof(predispatch::Router))
        return Fail(error, "K1 router exceeds resident storage budget");
    for (float value : rows) {
        if (!std::isfinite(value)) return Fail(error, "K1 router weights must be finite");
    }
    auto next = std::make_unique<predispatch::Router>();
    if (!predispatch::Prepare(*next, rows.data(), experts, nullptr))
        return Fail(error, "K1 router preparation failed");
    out = *next;
    return true;
}
} // namespace sonder::backends::llamacpp::gguf_moe
