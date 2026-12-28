// Wave-15I internal server helper functions shared between server.cpp and server unit tests.
#pragma once

#include <cstdint>
#include <limits>
#include <optional>
#include <string_view>

#include "sonder/inference/backend.hpp"

namespace sonder::inference::server::detail {

// Full W3C SSE multi-line frame terminal detector (SI-02), zero-allocation & truly noexcept.
// Accepts complete frames ending in "\n\n" or "\r\n\r\n" and parses every line:
//   - Ignores empty lines and comment lines starting with ':'.
//   - Splits at first ':', stripping at most one leading ' ' from the value.
//   - Tracks whether there is exactly one data: line whose value equals "[DONE]"
//     (since "[DONE]" contains no '\n', any subsequent data: line can never match).
//   - Returns true iff complete data payload equals "[DONE]" OR event field equals
//     "message_stop", "response.completed", or "response.incomplete".
[[nodiscard]] inline bool is_terminal_sse_frame(std::string_view frame) noexcept {
    if (!frame.ends_with("\n\n") && !frame.ends_with("\r\n\r\n")) {
        return false;
    }
    enum class DataState : std::uint8_t { kNone, kExactDone, kOther };
    DataState data_state = DataState::kNone;
    std::string_view event_name;

    std::size_t pos = 0u;
    while (pos < frame.size()) {
        const std::size_t nl = frame.find('\n', pos);
        const std::size_t line_end = (nl == std::string_view::npos) ? frame.size() : nl;
        std::string_view line = frame.substr(pos, line_end - pos);
        pos = (nl == std::string_view::npos) ? frame.size() : (nl + 1u);
        if (!line.empty() && line.back() == '\r') {
            line.remove_suffix(1u);
        }
        if (line.empty() || line.front() == ':') {
            continue;
        }
        const std::size_t colon = line.find(':');
        const std::string_view field = (colon == std::string_view::npos) ? line : line.substr(0u, colon);
        std::string_view val = (colon == std::string_view::npos) ? std::string_view{} : line.substr(colon + 1u);
        if (!val.empty() && val.front() == ' ') {
            val.remove_prefix(1u);
        }
        if (field == "data") {
            if (data_state == DataState::kNone && val == "[DONE]") {
                data_state = DataState::kExactDone;
            } else {
                data_state = DataState::kOther;
            }
        } else if (field == "event") {
            event_name = val;
        }
    }

    if (data_state == DataState::kExactDone) {
        return true;
    }
    return event_name == "message_stop" ||
           event_name == "response.completed" ||
           event_name == "response.incomplete";
}

// Partial GPU offload classifier (SI-03): returns true when some (not all) layers/weights
// are placed on GPU, tensor overrides exist, or output layer stays on CPU.
[[nodiscard]] inline bool is_partial_gpu_offload(
    const std::optional<ModelOffloadSummary>& offload) noexcept {
    if (!offload || offload->gpu_layers <= 0) {
        return false;
    }
    return offload->gpu_layers < offload->total_layers ||
           offload->tensor_overrides ||
           !offload->output_on_gpu;
}

// Overflow-checked exact KV block count from configured bytes per token (SI-06).
[[nodiscard]] inline std::uint64_t compute_exact_kv_blocks(
    std::uint64_t remaining_bytes,
    std::uint64_t kv_bytes_per_token,
    std::uint64_t block_size_tokens) noexcept {
    const std::uint64_t max_u64 = std::numeric_limits<std::uint64_t>::max();
    if (kv_bytes_per_token == 0u || block_size_tokens == 0u ||
        kv_bytes_per_token > max_u64 / block_size_tokens) {
        return 0u;
    }
    return remaining_bytes / (kv_bytes_per_token * block_size_tokens);
}

}  // namespace sonder::inference::server::detail
