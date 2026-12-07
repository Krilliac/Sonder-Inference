// Sonder Inference: logical KV prefix-cache eviction policy selector.
#pragma once

#include <cstdint>

namespace sonder::inference {

enum class EvictionPolicyKind : std::uint8_t { lru, priority_aware };

}  // namespace sonder::inference
