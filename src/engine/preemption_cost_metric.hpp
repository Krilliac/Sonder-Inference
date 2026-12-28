#pragma once

#include <cstdint>

namespace sonder::inference::detail {

enum class PreemptionCostMetric : std::uint8_t { prefill, spill, restore };

/// Owned value snapshot, with -1 meaning no live observation has been accepted.
struct PreemptionCostObservationDiagnostics {
    std::uint64_t updates = 0;
    std::uint64_t rejected_updates = 0;
    std::int64_t age_us = -1;
    double prefill_tokens_per_sec = 0.0;
    double spill_bandwidth_bytes_per_sec = 0.0;
    double restore_bandwidth_bytes_per_sec = 0.0;
};

}  // namespace sonder::inference::detail
