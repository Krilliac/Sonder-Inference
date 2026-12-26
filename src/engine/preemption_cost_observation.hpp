#pragma once

#include <cstdint>

#include "engine/preemption_cost_metric.hpp"
#include "sonder/inference/scheduler/scheduler.hpp"

namespace sonder::inference::detail {

/// No allocations or retained references. Caller owns scheduler and serializes
/// this function with all other scheduler operations. Samples describe actual
/// successful work, excluding admission wait and unexecuted logical chunks.
inline bool observe_preemption_cost(scheduler::Scheduler& scheduler, PreemptionCostMetric metric,
                                    std::uint64_t units, std::uint64_t elapsed_ns) noexcept {
    auto model = scheduler.config().preemption_cost;
    const double rate = elapsed_ns == 0 ? 0.0
        : static_cast<double>(units) * 1.0e9 / static_cast<double>(elapsed_ns);
    // Rate bounds and rejection accounting live in the scheduler, so all
    // callers use the same limits. A missing denominator yields an invalid zero.
    switch (metric) {
        case PreemptionCostMetric::prefill: model.prefill_tokens_per_sec = rate; break;
        case PreemptionCostMetric::spill: model.spill_bandwidth_bytes_per_sec = rate; break;
        case PreemptionCostMetric::restore: model.restore_bandwidth_bytes_per_sec = rate; break;
        default: return false;
    }
    return scheduler.update_preemption_cost_model(model);
}

}  // namespace sonder::inference::detail
