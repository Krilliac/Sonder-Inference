#pragma once

#include "gguf_q4_moe_pack.hpp"
#include <filesystem>

namespace sonder::backends::llamacpp::gguf_moe {

// Narrow GGUF contract: one shared expert and 3..16 routed experts, all
// D=2048 and the same H. Router is FP32, projection weights are native Q4_0.
// Caller owns model-level eligibility (activation, routing policy, bias, etc.).
// Use a fresh destination. Neither output changes on failure. The budget is
// for the packer, router and router staging, excluding GGUF metadata and I/O.
[[nodiscard]] bool LoadLayer(const std::filesystem::path& path, int block,
                             std::size_t budget, RoutedMoeLayerPacked& layer,
                             predispatch::Router& router, std::string& error);

} // namespace sonder::backends::llamacpp::gguf_moe
