// Shared pure production helpers for Wave-15K SI-RAM-01 footprint split and
// Seam 3 BatchPlannerDiagnostics JSON serialization.
#pragma once

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "sonder/backends/llamacpp/llamacpp_backend.h"
#include "sonder/inference/backend.hpp"
#include "sonder/inference/json.hpp"
#include "speculation_transition.hpp"

namespace sonder::backends::llamacpp {

struct PartialOffloadWeightSplit {
    std::uint64_t ram_weights_bytes = 0;
    std::uint64_t vram_weights_bytes = 0;
};

[[nodiscard]] inline PartialOffloadWeightSplit ComputePartialOffloadWeightBytes(
    std::uint64_t size_bytes,
    const std::optional<sonder::inference::ModelOffloadSummary>& offload) noexcept {
    PartialOffloadWeightSplit out{};
    const bool is_gpu = offload && offload->gpu_layers > 0;
    if (!is_gpu) {
        out.ram_weights_bytes = size_bytes;
        return out;
    }
    const bool partial_gpu =
        (offload->gpu_layers < offload->total_layers || offload->tensor_overrides || !offload->output_on_gpu);
    if (!partial_gpu) {
        out.vram_weights_bytes = size_bytes;
        return out;
    }
    const bool exact_layer_split =
        offload->total_layers > 0 &&
        offload->gpu_layers > 0 &&
        offload->gpu_layers < offload->total_layers &&
        !offload->tensor_overrides &&
        offload->output_on_gpu;
    if (exact_layer_split && size_bytes > 0u) {
        const std::uint64_t total_l = static_cast<std::uint64_t>(offload->total_layers);
        const std::uint64_t gpu_l = static_cast<std::uint64_t>(offload->gpu_layers);
        const std::uint64_t q = size_bytes / total_l;
        const std::uint64_t r = size_bytes % total_l;
        std::uint64_t gpu_bytes = q * gpu_l + ((r * gpu_l + total_l / 2u) / total_l);
        std::uint64_t ram_bytes = (gpu_bytes < size_bytes) ? (size_bytes - gpu_bytes) : 0u;
        if (size_bytes >= 2u) {
            if (gpu_bytes == 0u) {
                gpu_bytes = 1u;
                ram_bytes = size_bytes - 1u;
            } else if (ram_bytes == 0u) {
                ram_bytes = 1u;
                gpu_bytes = size_bytes - 1u;
            }
        } else {
            gpu_bytes = size_bytes;
            ram_bytes = size_bytes;
        }
        out.vram_weights_bytes = gpu_bytes;
        out.ram_weights_bytes = ram_bytes;
        return out;
    }
    out.ram_weights_bytes = size_bytes;
    out.vram_weights_bytes = size_bytes;
    return out;
}

[[nodiscard]] inline sonder::inference::json::Object BuildBatchPlannerDiagnosticsJson(
    const BatchPlannerDiagnostics& batch_planner) {
    namespace json = sonder::inference::json;
    const bool has_preempt_choice =
        batch_planner.has_last_preemption_choice ||
        batch_planner.preemption_spills > 0u ||
        batch_planner.preemption_recomputes > 0u;
    const auto clean_nonneg_ms = [](double v) noexcept -> double {
        return (std::isfinite(v) && v > 0.0) ? v : 0.0;
    };
    const std::string_view reason_sv =
        ToString(static_cast<SpecSuspendReason>(batch_planner.spec_last_suspend_reason));
    return json::Object{
        {"planned_steps", batch_planner.planned_steps},
        {"observed_steps", batch_planner.observed_steps},
        {"floor_bound_steps", batch_planner.floor_bound_steps},
        {"starvation_floor_steps", batch_planner.starvation_floor_steps},
        {"min_chunk_floor_steps", batch_planner.min_chunk_floor_steps},
        {"retry_steps", batch_planner.retry_steps},
        {"aborted_plans", batch_planner.aborted_plans},
        {"active_preemptions", batch_planner.active_preemptions},
        {"preemption_spills", batch_planner.preemption_spills},
        {"preemption_recomputes", batch_planner.preemption_recomputes},
        {"preemption_budget_exceeded", batch_planner.preemption_budget_exceeded},
        {"preemption_requeue_limit_hits", batch_planner.preemption_requeue_limit_hits},
        {"preemption_protected_bypasses", batch_planner.preemption_protected_bypasses},
        {"last_preemption_recompute_cost_us",
         has_preempt_choice ? json::Value(clean_nonneg_ms(batch_planner.last_preemption_recompute_cost_us))
                            : json::Value(nullptr)},
        {"last_preemption_spill_cost_us",
         has_preempt_choice ? json::Value(clean_nonneg_ms(batch_planner.last_preemption_spill_cost_us))
                            : json::Value(nullptr)},
        {"last_preemption_used_spill",
         has_preempt_choice ? json::Value(batch_planner.last_preemption_used_spill)
                            : json::Value(nullptr)},
        {"last_victim_action",
         has_preempt_choice
             ? json::Value(batch_planner.last_preemption_used_spill ? "spill" : "recompute")
             : json::Value(nullptr)},
        {"last_predicted_step_ms", clean_nonneg_ms(batch_planner.last_predicted_step_ms)},
        {"last_observed_step_ms", clean_nonneg_ms(batch_planner.last_observed_step_ms)},
        {"last_target_itl_ms", clean_nonneg_ms(batch_planner.last_target_itl_ms)},
        {"last_effective_budget", static_cast<std::int64_t>(batch_planner.last_effective_budget)},
        {"last_prefill_budget", static_cast<std::int64_t>(batch_planner.last_prefill_budget)},
        {"last_used_cost_estimator", batch_planner.last_used_cost_estimator},
        {"last_used_fallback_default", batch_planner.last_used_fallback_default},
        {"estimator_total_samples", batch_planner.estimator_total_samples},
        {"estimator_decode_samples", batch_planner.estimator_decode_samples},
        {"estimator_mixed_samples", batch_planner.estimator_mixed_samples},
        {"estimator_last_observed_ms", clean_nonneg_ms(batch_planner.estimator_last_observed_ms)},
        {"estimator_base_ms", clean_nonneg_ms(batch_planner.estimator_base_ms)},
        {"estimator_ms_per_decode_token", clean_nonneg_ms(batch_planner.estimator_ms_per_decode_token)},
        {"estimator_ms_per_kv_ktoken", clean_nonneg_ms(batch_planner.estimator_ms_per_kv_ktoken)},
        {"spec_batch_suspends", batch_planner.spec_batch_suspends},
        {"spec_permanently_disabled_slots", batch_planner.spec_permanently_disabled_slots},
        {"spec_max_low_concurrency_steps", batch_planner.spec_max_low_concurrency_steps},
        {"spec_reactivations", batch_planner.spec_reactivations},
        {"spec_last_suspend_reason", std::string(reason_sv)}};
}

[[nodiscard]] inline sonder::inference::json::Object BuildConcurrentSpecCostGateDiagnosticsJson(
    const ConcurrentSpecCostDiagnostics& cost_gate) {
    namespace json = sonder::inference::json;
    const double plain_ema =
        (std::isfinite(cost_gate.plain_ms_per_tok_ema) && cost_gate.plain_ms_per_tok_ema > 0.0)
            ? cost_gate.plain_ms_per_tok_ema
            : 0.0;
    const double spec_ema =
        (std::isfinite(cost_gate.spec_ms_per_tok_ema) && cost_gate.spec_ms_per_tok_ema > 0.0)
            ? cost_gate.spec_ms_per_tok_ema
            : 0.0;
    return json::Object{
        {"plain_ms_per_tok_ema", plain_ema},
        {"spec_ms_per_tok_ema", spec_ema},
        {"plain_samples", static_cast<std::uint64_t>(cost_gate.plain_samples)},
        {"spec_samples", static_cast<std::uint64_t>(cost_gate.spec_samples)},
        {"regression_trips", static_cast<std::uint64_t>(cost_gate.regression_trips)},
        {"cooldown_remaining", static_cast<std::uint64_t>(cost_gate.cooldown_remaining)},
        {"regressed", cost_gate.regressed}};
}

}  // namespace sonder::backends::llamacpp
