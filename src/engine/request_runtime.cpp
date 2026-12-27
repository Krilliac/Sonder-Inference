#include "engine/request_runtime.hpp"

#if defined(SONDER_HAS_KV_CACHE) && defined(SONDER_HAS_SCHEDULER)

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <map>
#include <mutex>
#include <limits>
#include <optional>
#include <span>
#include <string_view>
#include <thread>
#include <utility>
#include <variant>

#include "engine/kv_capacity_adapter.hpp"
#include "engine/preemption_cost_observation.hpp"
#include "sonder/inference/cache/kv_cache_manager.hpp"
#include "sonder/inference/scheduler/scheduler.hpp"

namespace sonder::inference::detail {
namespace {

namespace sch = scheduler;
namespace kvc = cache;

class SteadyClock final : public sch::Clock {
public:
    SteadyClock() : origin_(std::chrono::steady_clock::now()) {}
    [[nodiscard]] sch::TimeUs now() const noexcept override {
        return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - origin_)
            .count();
    }

private:
    std::chrono::steady_clock::time_point origin_;
};

std::uint32_t at_least_one(std::uint32_t v) { return v == 0 ? 1u : v; }

kvc::KvCacheConfig make_cache_config(const SchedulingOptions& o, const CheckpointStoreOptions& cp) {
    kvc::KvCacheConfig c;
    c.block_size_tokens = at_least_one(o.kv_block_size_tokens);
    c.num_blocks = at_least_one(o.kv_num_blocks);
    c.enable_prefix_caching = o.prefix_caching;
    c.eviction_policy = o.kv_eviction_policy;
    c.max_checkpoint_bytes = cp.max_bytes;
    c.max_checkpoints = cp.max_checkpoints;
    return c;
}

// Bounded, leaf-mutex-protected store for serialized recurrent-state blobs.
// Entries are keyed 1:1 with KvCacheManager checkpoints via CheckpointHandle
// and evicted synchronously whenever KvCacheManager emits checkpoint_evicted.
class CheckpointBlobStore {
public:
    explicit CheckpointBlobStore(std::uint64_t max_bytes) noexcept : max_bytes_(max_bytes) {}

    [[nodiscard]] std::uint64_t max_bytes() const noexcept { return max_bytes_; }

    bool put(const CheckpointHandle& handle, std::shared_ptr<const std::vector<std::uint8_t>> blob) {
        if (!blob || blob->empty()) {
            return false;
        }
        const auto size = static_cast<std::uint64_t>(blob->size());
        std::lock_guard<std::mutex> lock(mutex_);
        if (size > max_bytes_) {
            return false;
        }
        auto existing = blobs_.find(handle);
        std::uint64_t existing_bytes = 0;
        if (existing != blobs_.end() && existing->second) {
            existing_bytes = static_cast<std::uint64_t>(existing->second->size());
        }
        const std::uint64_t base_bytes = total_bytes_ >= existing_bytes ? (total_bytes_ - existing_bytes) : 0;
        if (size > max_bytes_ - base_bytes) {
            return false;
        }
        if (existing != blobs_.end()) {
            existing->second = std::move(blob);
        } else {
            blobs_.emplace(handle, std::move(blob));
        }
        total_bytes_ = base_bytes + size;
        return true;
    }

    [[nodiscard]] std::shared_ptr<const std::vector<std::uint8_t>> get(const CheckpointHandle& handle) const {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto it = blobs_.find(handle);
        return it == blobs_.end() ? nullptr : it->second;
    }

    bool erase(const CheckpointHandle& handle) {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto it = blobs_.find(handle);
        if (it == blobs_.end()) {
            return false;
        }
        const std::uint64_t sz = it->second ? static_cast<std::uint64_t>(it->second->size()) : 0;
        total_bytes_ = total_bytes_ >= sz ? (total_bytes_ - sz) : 0;
        blobs_.erase(it);
        ++evictions_;
        return true;
    }

    void clear() {
        std::lock_guard<std::mutex> lock(mutex_);
        blobs_.clear();
        total_bytes_ = 0;
    }

    [[nodiscard]] CheckpointStoreUsage usage() const {
        std::lock_guard<std::mutex> lock(mutex_);
        CheckpointStoreUsage u;
        u.entries = blobs_.size();
        u.total_bytes = total_bytes_;
        u.max_bytes = max_bytes_;
        u.evictions = evictions_;
        return u;
    }

private:
    std::uint64_t max_bytes_ = 0;
    mutable std::mutex mutex_;
    std::map<CheckpointHandle, std::shared_ptr<const std::vector<std::uint8_t>>> blobs_;
    std::uint64_t total_bytes_ = 0;
    std::uint64_t evictions_ = 0;
};

sch::SchedulerConfig make_scheduler_config(const SchedulingOptions& o) {
    sch::SchedulerConfig c;
    c.strict_priority_admission = o.strict_priority_admission;
    c.max_running_sequences = at_least_one(o.max_running_sequences);
    c.max_step_sequences = at_least_one(o.max_step_sequences);
    c.max_step_tokens = at_least_one(o.max_step_tokens);
    c.prefill_chunk_tokens = at_least_one(o.prefill_chunk_tokens);
    c.max_step_prefill_tokens = std::max(c.prefill_chunk_tokens, c.max_step_tokens / 2);
    c.admission_watermark_blocks = o.admission_watermark_blocks;
    c.max_requeue_count = o.max_requeue_count;
    c.anti_starvation_preemption_cap = o.anti_starvation_preemption_cap;
    c.enable_priority_preemption = o.enable_priority_preemption;
    c.enable_swap = o.enable_spill_preemption;
    c.swap_min_tokens = o.spill_min_tokens;
    c.preemption_cost.kv_bytes_per_token = o.kv_bytes_per_token;
    c.preemption_cost.prefill_tokens_per_sec = o.prefill_tokens_per_sec;
    c.preemption_cost.spill_bandwidth_bytes_per_sec = o.spill_bandwidth_bytes_per_sec;
    c.preemption_cost.restore_bandwidth_bytes_per_sec = o.restore_bandwidth_bytes_per_sec;
    if (o.strict_priority_admission) {
        c.admission_lookahead = 0;
        c.aging_interval_us = std::numeric_limits<sch::TimeUs>::max();
        c.starvation_threshold_us = std::numeric_limits<sch::TimeUs>::max();
        c.enable_priority_preemption = false;
    }
    return c;
}

std::string str(std::string_view v) { return std::string(v); }

double ms_since(sch::TimeUs from_us, sch::TimeUs to_us) { return static_cast<double>(to_us - from_us) / 1000.0; }

struct Req {
    sch::RequestId id = 0;
    TelemetryContext ctx;
    std::vector<kvc::TokenId> tokens;  // prompt + produced tokens
    std::size_t prompt_tokens = 0;
    kvc::CacheFingerprint fingerprint{};
    ModelArchitecture architecture = ModelArchitecture::attention_only;
    kvc::Priority cache_priority = 0;
    sch::TimeUs submitted_at = 0;
    std::uint32_t credits = 0;  // grants not yet acquired by the session
    std::uint32_t pending = 0;  // grants not yet produced
    bool done = false;                 // session finished; no more tokens will come
    bool passthrough = false;          // scheduler completed it; later tokens are not gated
    bool passthrough_pending = false;  // loop-internal completion awaiting causal telemetry drain
    // Missed a step deadline with a grant outstanding (pending > 0). Left out
    // of the step barrier, and not granted again, until it produces that token.
    bool lagging = false;
    std::optional<Status> failure;
    bool failed_internal = false;  // loop-internal failure awaiting causal telemetry drain
    bool in_cache = false;
    std::size_t cached_tokens = 0;
    std::uint64_t admission_reused = 0;
    bool admitted_once = false;
    std::shared_ptr<RequestAdmission> admission;
    // false: one admission grant at the end of the logical prefill, then the
    // session streams without grants (SchedulerMode::account).
    bool gated = true;
    bool grant_queued = false;
    bool retain_for_checkpoint = false;
    std::optional<RestoredCheckpoint> restored_checkpoint;
    bool preempted_pending = false;
    sch::PreemptionMode last_preemption_mode = sch::PreemptionMode::Recompute;
    const char* last_preemption_reason = nullptr;
    RuntimeRequestSummary summary;
    std::shared_ptr<std::condition_variable> waiter = std::make_shared<std::condition_variable>();
};

struct EvBypassed {
    std::uint64_t prompt = 0;
    std::uint64_t capacity = 0;
};
struct EvRejected {
    sch::RequestId id = 0;
    const char* reason_literal = nullptr;
    sch::FailureReason reason_enum = sch::FailureReason::None;
    std::uint64_t prompt = 0;
    std::optional<std::uint64_t> capacity;
};
struct EvEnqueued {
    sch::RequestId id = 0;
    sch::WorkloadClass workload = sch::WorkloadClass::ImplementationWorker;
    int priority_rank = 0;
    std::uint64_t prompt = 0;
    bool exact_tokens = false;
    std::uint64_t max_new = 0;
    std::uint32_t context_limit = 0;
    bool gated = true;
};
struct EvKvEvicted {
    std::size_t blocks = 0;
    sch::RequestId trigger = 0;
    std::uint64_t total_evictions = 0;
};
struct EvKvCheckpointEvicted {
    std::size_t checkpoints = 0;
    std::uint64_t bytes = 0;
    sch::RequestId trigger = 0;
    std::uint64_t total_checkpoint_evictions = 0;
};
struct EvKvPressure {
    kvc::PressureLevel level = kvc::PressureLevel::normal;
    double utilization = 0.0;
    std::size_t pinned_blocks = 0;
    std::size_t total_blocks = 0;
};
struct EvKvFreed {
    sch::RequestId id = 0;
    std::size_t blocks = 0;
    const char* reason = nullptr;
};
struct EvKvAllocated {
    sch::RequestId id = 0;
    std::size_t blocks = 0;
    std::size_t tokens = 0;
};
struct EvKvReused {
    sch::RequestId id = 0;
    std::size_t tokens = 0;
    std::size_t blocks = 0;
    bool recompute = false;
};
struct EvPreempted {
    sch::PreemptionEvent ev{};
    std::uint32_t preemptions = 0;
    double queue_ms = 0.0;
    sch::PreemptionCostDiagnostics cost_model;
};
struct EvAdmitted {
    sch::RequestId id = 0;
    std::uint64_t step = 0;
    double queue_ms = 0.0;
    bool resumed = false;
    std::size_t reserved_blocks = 0;
};
struct EvPrefillChunk {
    sch::RequestId id = 0;
    std::uint64_t step = 0;
    sch::TokenCount tokens = 0;
    sch::TokenCount context_offset = 0;
    std::size_t reused_tokens = 0;
    bool completes_prefill = false;
    bool recompute = false;
};
struct EvPrefillCompleted {
    sch::RequestId id = 0;
    std::size_t context_tokens = 0;
    std::size_t prompt_tokens = 0;
    std::uint64_t reused_tokens = 0;
    bool recompute = false;
};
struct EvBatchFormed {
    std::uint64_t step = 0;
    std::size_t work_size = 0;
    sch::TokenCount prefill_tokens = 0;
    sch::TokenCount decode_tokens = 0;
    std::size_t admitted = 0;
    std::size_t preempted = 0;
    std::size_t running = 0;
};
struct EvBatchCompleted {
    std::uint64_t step = 0;
    double duration_ms = 0.0;
    std::size_t finished = 0;
};
struct EvStalled {
    sch::RequestId id = 0;
    std::uint64_t step = 0;
    bool prefill = false;
    std::uint64_t timeout_ms = 0;
};

using DeferredPayload = std::variant<EvBypassed, EvRejected, EvEnqueued, EvKvEvicted, EvKvCheckpointEvicted,
                                     EvKvPressure, EvKvFreed, EvKvAllocated, EvKvReused, EvPreempted, EvAdmitted,
                                     EvPrefillChunk, EvPrefillCompleted, EvBatchFormed, EvBatchCompleted, EvStalled>;

struct DeferredEvent {
    std::uint64_t seq = 0;
    TelemetryContext ctx;
    TelemetryLevel level = TelemetryLevel::metrics;
    DeferredPayload payload;
};

struct PendingPublication {
    enum class Kind { grant, passthrough, failure, preempted, clear_preempted };
    Kind kind = Kind::grant;
    sch::RequestId id = 0;
    bool gated = true;
    Status status = Status::success();
    sch::PreemptionMode preemption_mode = sch::PreemptionMode::Recompute;
    const char* preemption_reason = nullptr;
};

#if defined(SONDER_INFERENCE_TEST_HOOKS)
thread_local const void* g_tls_runtime_mu_owner = nullptr;
#endif

class SchedulingRuntime final : public RequestRuntime {
public:
    SchedulingRuntime(const SchedulingOptions& options, TelemetryBus& bus, TelemetryContext engine_context,
                      CheckpointStoreOptions checkpoint_options)
        : bus_(bus),
          engine_ctx_(std::move(engine_context)),
          blob_store_(checkpoint_options.max_bytes),
          cache_(make_cache_config(options, checkpoint_options)),
          adapter_(cache_),
          scheduler_(make_scheduler_config(options), clock_, adapter_),
          stall_timeout_(std::max<std::uint32_t>(1, options.step_stall_timeout_ms)),
          strict_priority_(options.strict_priority_admission) {
        cache_.set_event_listener([this](const kvc::CacheEvent& e) { on_cache_event(e); });
        // Free a request's sequence the moment the scheduler drops its
        // reservation so preemption sees the blocks come back (recompute).
        // Checkpoint-enabled requests keep their sequence attached on normal
        // scheduler completion until Session registers any captured checkpoint
        // and calls finish().
        adapter_.set_release_hook([this](sch::RequestId id) {
            if (Req* r = find(id)) {
                if (r->retain_for_checkpoint && !r->done && release_reason_ != nullptr &&
                    std::string_view(release_reason_) == "completed") {
                    return;
                }
                free_cache(*r, release_reason_);
            }
        });
        thread_ = std::thread([this] { loop(); });
    }

    ~SchedulingRuntime() override {
        std::vector<std::shared_ptr<std::condition_variable>> waiters;
        std::uint64_t target_seq = 0;
        {
            MuGuard lock(*this);
            stopping_ = true;
            target_seq = last_queued_event_seq_;
            for (auto& [_, r] : reqs_) {
                if (r.waiter) waiters.push_back(r.waiter);
            }
        }
        drain_events_unlocked(target_seq);
        notify_loop_all();
        for (auto& w : waiters) {
            notify_waiter(*w);
        }
        if (thread_.joinable()) {
            thread_.join();
        }
        std::uint64_t final_seq = 0;
        {
            MuGuard lock(*this);
            final_seq = last_queued_event_seq_;
        }
        drain_events_unlocked(final_seq);
        cache_.set_event_listener({});
        blob_store_.clear();
    }

    Result<RuntimeSubmission> submit(RuntimeRequestSpec spec) override {
        std::uint64_t target_seq = 0;
        RuntimeSubmission submission;
        bool wake_loop = false;
        std::optional<Status> reject_status;
        {
            MuGuard lock(*this);
            if (spec.prompt_tokens.empty()) {
                return Status(ErrorCode::invalid_argument, "request has no prompt tokens");
            }
            const std::uint64_t block = cache_.config().block_size_tokens;
            const std::uint64_t capacity = block * cache_.config().num_blocks;
            const std::uint64_t prompt = spec.prompt_tokens.size();
            const sch::RequestId id = next_id_++;

            if (prompt + 1 > capacity && !spec.gated) {
                // Ungated (remote-process) requests keep their KV upstream: a
                // prompt beyond the logical pool runs unscheduled instead of
                // being refused for a limit the upstream does not have.
                queue_event(spec.context, TelemetryLevel::metrics, EvBypassed{prompt, capacity});
                target_seq = last_queued_event_seq_;
                submission.bypassed = true;
                submission.max_new_tokens = std::max<std::uint32_t>(1, spec.max_new_tokens);
                if (spec.context_limit > 0) {
                    submission.max_new_tokens = static_cast<std::uint32_t>(std::max<std::uint64_t>(
                        1, std::min<std::uint64_t>(submission.max_new_tokens,
                                                   spec.context_limit > prompt ? spec.context_limit - prompt : 1)));
                }
            } else if (prompt + 1 > capacity) {
                queue_event(spec.context, TelemetryLevel::metrics,
                            EvRejected{id, "never_fits", sch::FailureReason::None, prompt, capacity});
                target_seq = last_queued_event_seq_;
                reject_status = Status(ErrorCode::invalid_argument, "prompt needs " + std::to_string(prompt + 1) +
                                                                        " KV tokens but the engine KV pool holds " +
                                                                        std::to_string(capacity));
            } else if (spec.exact_tokens && spec.context_limit > 0 && prompt >= spec.context_limit) {
                queue_event(spec.context, TelemetryLevel::metrics,
                            EvRejected{id, "invalid_request", sch::FailureReason::None, prompt, std::nullopt});
                target_seq = last_queued_event_seq_;
                reject_status =
                    Status(ErrorCode::invalid_argument, "prompt leaves no room for generation in the context window");
            } else {
                std::uint64_t max_new = std::max<std::uint32_t>(1, spec.max_new_tokens);
                if (spec.context_limit > 0) {
                    max_new = std::min<std::uint64_t>(max_new,
                                                      spec.context_limit > prompt ? spec.context_limit - prompt : 1);
                }
                if (spec.gated) {
                    // Ungated output is not accounted in the pool (it leaves the
                    // scheduler after its prefill), so only gated requests are capped.
                    max_new = std::max<std::uint64_t>(1, std::min<std::uint64_t>(max_new, capacity - prompt));
                }

                int rank = static_cast<int>(spec.workload) - spec.priority;
                // Numeric HTTP headers retain the legacy scheduler rank, including
                // explicit zero. Their host ticket still enforces interactive FIFO.
                if (strict_priority_ && !spec.preserve_numeric_priority) {
                    // Hosted requests have three explicit classes. Missing metadata
                    // is deliberately interactive, matching the server default.
                    rank = spec.priority_class == RequestPriority::background ? 2
                           : spec.priority_class == RequestPriority::subagent ? 1
                                                                              : 0;
                }
                sch::RequestSpec rs;
                rs.id = id;
                rs.workload = static_cast<sch::WorkloadClass>(static_cast<int>(spec.workload));
                if (strict_priority_ || spec.priority != 0) {
                    rs.priority_override = rank;
                }
                rs.task_id = spec.context.task_id.value_or("");
                rs.prompt_tokens = static_cast<sch::TokenCount>(prompt);
                // An ungated request completes in the scheduler with its first token,
                // i.e. at the end of its logical prefill (admission + prompt KV).
                rs.max_new_tokens = static_cast<sch::TokenCount>(spec.gated ? max_new : 1);
                rs.cancellable = true;
                if (spec.admission) {
                    rs.try_admit = [admission = spec.admission] { return admission->try_acquire(); };
                    rs.admission_ready = [admission = spec.admission] { return admission->ready(); };
                    rs.admission_order = spec.admission->order();
                }
                const sch::SubmitResult submitted = scheduler_.submit(rs);
                if (!submitted.accepted) {
                    queue_event(spec.context, TelemetryLevel::metrics,
                                EvRejected{id, nullptr, submitted.reason, prompt, std::nullopt});
                    target_seq = last_queued_event_seq_;
                    const bool caller_error = submitted.reason == sch::FailureReason::NeverFits ||
                                              submitted.reason == sch::FailureReason::InvalidRequest;
                    reject_status = Status(caller_error ? ErrorCode::invalid_argument : ErrorCode::internal,
                                           "scheduler rejected the request: " + str(sch::to_string(submitted.reason)));
                } else {
                    Req r;
                    r.id = id;
                    r.ctx = spec.context;
                    r.tokens = std::move(spec.prompt_tokens);
                    r.prompt_tokens = r.tokens.size();
                    r.fingerprint = kvc::CacheFingerprint{spec.fingerprint};
                    r.architecture = spec.architecture;
                    r.cache_priority = static_cast<kvc::Priority>(std::clamp(6 - rank, 0, 255));
                    r.submitted_at = clock_.now();
                    r.gated = spec.gated;
                    r.retain_for_checkpoint = spec.retain_for_checkpoint;
                    r.admission = std::move(spec.admission);
                    queue_event(r.ctx, TelemetryLevel::metrics,
                                EvEnqueued{id, rs.workload, rank, prompt, spec.exact_tokens, max_new,
                                           spec.context_limit, spec.gated});
                    reqs_.emplace(id, std::move(r));
                    ++generation_;
                    target_seq = last_queued_event_seq_;
                    wake_loop = true;
                    submission.id = static_cast<std::uint64_t>(id);
                    submission.max_new_tokens = static_cast<std::uint32_t>(max_new);
                }
            }
        }
        // Wake the loop before draining: the drain may wait on emit_mu_ while
        // another thread emits, and admission must not wait behind telemetry.
        // Ordering is unaffected: events carry their mu_-assigned sequence and
        // are emitted in that order by whichever thread drains them, and the
        // loop drains everything queued (including this enqueued event) before
        // it publishes any grant.
        if (wake_loop) {
            notify_loop_one();
        }
        drain_events_unlocked(target_seq);
        if (reject_status) {
            return *reject_status;
        }
        return submission;
    }

    Status acquire_token(std::uint64_t id, const CancellationToken& cancel,
                         std::optional<std::chrono::steady_clock::time_point> deadline) override {
        return wait_for_grant(id, cancel, deadline, true);
    }

    GatePollResult try_acquire_token_nonblocking(std::uint64_t id, const CancellationToken& cancel) override {
        MuGuard lock(*this);
        auto it = reqs_.find(id);
        if (it == reqs_.end()) {
            return GatePollResult{GatePollStatus::failed, Status(ErrorCode::internal, "unknown scheduled request"),
                                  "unknown_request"};
        }
        Req& r = it->second;
        if (r.failure) {
            return GatePollResult{GatePollStatus::failed, *r.failure, "scheduler_failed"};
        }
        if (cancel.cancelled()) {
            return GatePollResult{GatePollStatus::cancelled,
                                  Status(ErrorCode::cancelled, "cancelled during non-blocking gate poll"),
                                  "cancelled"};
        }
        if (r.preempted_pending) {
            const GatePollStatus st = r.last_preemption_mode == sch::PreemptionMode::SpillToCheckpoint
                                          ? GatePollStatus::yield_spill
                                          : GatePollStatus::yield_recompute;
            return GatePollResult{st, Status::success(),
                                  r.last_preemption_reason ? r.last_preemption_reason : "preempted"};
        }
        if (r.passthrough) {
            return GatePollResult{GatePollStatus::granted, Status::success(), nullptr};
        }
        if (r.credits > 0) {
            --r.credits;
            return GatePollResult{GatePollStatus::granted, Status::success(), nullptr};
        }
        if (stopping_) {
            return GatePollResult{GatePollStatus::failed, Status(ErrorCode::unavailable, "engine is shutting down"),
                                  "stopping"};
        }
        // No credit immediately available; do NOT block shared worker threads.
        return GatePollResult{GatePollStatus::yield_recompute, Status::success(), "gate_wait"};
    }

    SuspendDecision poll_suspend_decision(std::uint64_t id, const CancellationToken& cancel) override {
        MuGuard lock(*this);
        if (cancel.cancelled() || stopping_) {
            return SuspendDecision{};
        }
        auto it = reqs_.find(id);
        if (it == reqs_.end()) {
            return SuspendDecision{};
        }
        const Req& r = it->second;
        if (!r.preempted_pending) {
            return SuspendDecision{};
        }
        SuspendDecision d;
        d.action = r.last_preemption_mode == sch::PreemptionMode::SpillToCheckpoint
                       ? SuspendAction::yield_spill
                       : SuspendAction::yield_recompute;
        d.reason = r.last_preemption_reason ? r.last_preemption_reason : "preempted";
        return d;
    }

    Status admit_backend(std::uint64_t id, const CancellationToken& cancel,
                         std::optional<std::chrono::steady_clock::time_point> deadline) override {
        return wait_for_grant(id, cancel, deadline, false);
    }

    // The first backend admission and later token gates share the same wait.
    // Only the initial admission has a deadline argument: running deadlines
    // cancel through the session's token, preserving partial-result semantics.
    Status wait_for_grant(std::uint64_t id, const CancellationToken& cancel,
                          std::optional<std::chrono::steady_clock::time_point> deadline, bool consume) {
        // Declared before `lock` so reverse destruction unlocks `mu_` before
        // `~CancellationRegistration()` waits on any in-flight cancel callback.
        CancellationRegistration cancel_reg;
        bool cancel_registered = false;
        std::unique_lock<std::mutex> lock(mu_);
        MuOwnerScope owner_scope(*this);
#if defined(SONDER_INFERENCE_TEST_HOOKS)
        bool waited = false;
#endif
        for (;;) {
            auto it = reqs_.find(id);
            if (it == reqs_.end()) return Status(ErrorCode::internal, "unknown scheduled request");
            Req& r = it->second;
            if (r.failure) return *r.failure;
            if (cancel.cancelled()) return Status(ErrorCode::cancelled, "cancelled while waiting for the scheduler");
            if (deadline && std::chrono::steady_clock::now() >= *deadline) {
                return Status(ErrorCode::timeout, "request deadline exceeded while waiting for admission");
            }
            if (r.passthrough) return Status::success();
            if (r.credits > 0) {
                if (consume) --r.credits;
                return Status::success();
            }
            if (stopping_) return Status(ErrorCode::unavailable, "engine is shutting down");
            auto waiter = r.waiter;
            if (!cancel_registered && cancel.can_be_cancelled()) {
                cancel_registered = true;
                ScopedMuUnlocked unlock(*this, lock);
                cancel_reg = cancel.on_cancel([this, waiter]() {
                    {
                        // Synchronize with wait_for_grant's check-under-mu_ before wait.
                        MuGuard fence(*this);
                    }
                    notify_waiter(*waiter);
                });
                continue;
            }
#if defined(SONDER_INFERENCE_TEST_HOOKS)
            if (waited) {
                unproductive_wait_wakeups_.fetch_add(1, std::memory_order_relaxed);
            }
            waited = true;
#endif
            ScopedMuOwnerDrop drop(*this);
            if (deadline) {
                waiter->wait_until(lock, *deadline);
            } else {
                waiter->wait(lock);
            }
        }
    }

    void token_produced(std::uint64_t id, TokenId token) override {
        bool wake_loop = false;
        {
            MuGuard lock(*this);
            auto it = reqs_.find(id);
            if (it == reqs_.end()) {
                return;
            }
            Req& r = it->second;
            r.tokens.push_back(token);
            const bool was_pending = r.pending > 0;
            if (r.pending > 0) {
                --r.pending;
            }
            if (r.pending == 0) {
                r.lagging = false;
            }
            if (was_pending && r.pending == 0) {
                ++generation_;
                wake_loop = loop_waiting_progress_ ||
                            (active_barrier_plan_ != nullptr && step_consumed(*active_barrier_plan_));
            }
        }
        if (wake_loop) {
            notify_loop_one();
        }
    }

    RuntimeRequestSummary finish(std::uint64_t id, RequestOutcome outcome) override {
        RuntimeRequestSummary summary;
        std::uint64_t target_seq = 0;
        std::shared_ptr<std::condition_variable> self_waiter;
        bool wake_loop = false;
        {
            MuGuard lock(*this);
            auto it = reqs_.find(id);
            if (it == reqs_.end()) {
                return summary;
            }
            Req& r = it->second;
            r.done = true;
            r.restored_checkpoint.reset();
            self_waiter = r.waiter;
            const auto state = scheduler_.state(id);
            bool terminal = !state || sch::is_terminal(*state);
            if (!terminal) {
                const bool running = *state == sch::RequestState::Prefill || *state == sch::RequestState::Decode;
                if (outcome != RequestOutcome::completed || !running) {
                    // Releases the KV reservation (and the sequence) immediately.
                    ScopedReleaseReason guard(release_reason_, to_string(outcome));
                    (void)scheduler_.cancel(id);
                    terminal = true;
                }
                // Otherwise the next step reports it as finished early and the
                // scheduler records a normal completion.
            }
            free_cache(r, to_string(outcome));
            summary = r.summary;
            if (terminal) {
                reqs_.erase(it);
                (void)scheduler_.forget(id);
            }
            ++generation_;
            target_seq = last_queued_event_seq_;
            wake_loop = true;
        }
        // Wake the loop first so freed KV can admit queued work without
        // waiting on emit_mu_ (see submit() for why ordering still holds).
        if (wake_loop) {
            notify_loop_one();
        }
        drain_events_unlocked(target_seq);
        if (self_waiter) {
            notify_waiter(*self_waiter);
        }
        return summary;
    }

    void observe_preemption_cost(PreemptionCostMetric metric, std::uint64_t units,
                                 std::uint64_t elapsed_ns) override {
        MuGuard lock(*this);
        (void)detail::observe_preemption_cost(scheduler_, metric, units, elapsed_ns);
    }

    PreemptionCostObservationDiagnostics preemption_cost_diagnostics() const override {
        MuGuard lock(*this);
        const auto d = scheduler_.preemption_cost_diagnostics();
        const auto& model = scheduler_.config().preemption_cost;
        return {d.updates, d.rejected_updates, d.age_us, model.prefill_tokens_per_sec,
                model.spill_bandwidth_bytes_per_sec, model.restore_bandwidth_bytes_per_sec};
    }

    Status register_checkpoint(std::uint64_t id, std::uint64_t token_position,
                               std::vector<std::uint8_t> bytes) override {
        if (token_position == 0) {
            return Status(ErrorCode::invalid_argument, "checkpoint token_position must be > 0");
        }
        if constexpr (sizeof(std::size_t) < sizeof(std::uint64_t)) {
            if (token_position > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
                return Status(ErrorCode::invalid_argument, "checkpoint token_position exceeds addressable range");
            }
        }
        if (bytes.empty()) {
            return Status(ErrorCode::invalid_argument, "checkpoint state is empty");
        }
        if (bytes.size() > kMaxRecurrentCheckpointBytes) {
            return Status(ErrorCode::invalid_argument, "checkpoint state exceeds kMaxRecurrentCheckpointBytes");
        }
        std::uint64_t target_seq = 0;
        Status result = Status::success();
        {
            MuGuard lock(*this);
            if (static_cast<std::uint64_t>(bytes.size()) > blob_store_.max_bytes()) {
                return Status(ErrorCode::invalid_argument, "checkpoint state exceeds checkpoint store budget");
            }
            Req* r = find(id);
            if (r == nullptr || !r->in_cache) {
                return Status(ErrorCode::not_found, "active cache sequence not found for checkpoint registration");
            }
            if (r->architecture == ModelArchitecture::attention_only) {
                return Status(ErrorCode::invalid_argument,
                              "recurrent checkpoints require hybrid or recurrent architecture");
            }
            const auto pos = static_cast<std::size_t>(token_position);
            const auto byte_size = static_cast<std::uint64_t>(bytes.size());
            Status st = cache_.save_checkpoint(id, pos, byte_size);
            if (!st.ok()) {
                flush_cache_events(r->ctx, id);
                target_seq = last_queued_event_seq_;
                result = st;
            } else {
                const CheckpointHandle handle{id, token_position};
                auto blob = std::make_shared<const std::vector<std::uint8_t>>(std::move(bytes));
                if (!blob_store_.put(handle, std::move(blob))) {
                    // Roll back cache bookkeeping without emitting a spurious
                    // kv.checkpoint.evicted event for a blob that was never stored.
                    const std::size_t prev_evicted = checkpoint_evicted_pending_;
                    const std::uint64_t prev_bytes = checkpoint_evicted_bytes_pending_;
                    (void)cache_.remove_checkpoint(id, pos);
                    checkpoint_evicted_pending_ = prev_evicted;
                    checkpoint_evicted_bytes_pending_ = prev_bytes;
                    flush_cache_events(r->ctx, id);
                    target_seq = last_queued_event_seq_;
                    result = Status(ErrorCode::unavailable, "checkpoint blob store budget exceeded");
                } else {
                    flush_cache_events(r->ctx, id);
                    target_seq = last_queued_event_seq_;
                }
            }
        }
        drain_events_unlocked(target_seq);
        return result;
    }

    std::optional<RestoredCheckpoint> lookup_restored_checkpoint(std::uint64_t id) const override {
        MuGuard lock(*this);
        const auto it = reqs_.find(id);
        if (it == reqs_.end()) {
            return std::nullopt;
        }
        return it->second.restored_checkpoint;
    }

    void release_checkpoint_retention(std::uint64_t id) override {
        std::uint64_t target_seq = 0;
        bool wake_loop = false;
        {
            MuGuard lock(*this);
            Req* r = find(id);
            if (r == nullptr || !r->retain_for_checkpoint) {
                return;
            }
            r->retain_for_checkpoint = false;
            const auto state = scheduler_.state(id);
            const bool terminal = !state || sch::is_terminal(*state);
            if (terminal || !r->gated) {
                free_cache(*r, "completed");
                ++generation_;
                wake_loop = true;
                target_seq = last_queued_event_seq_;
            }
        }
        if (wake_loop) {
            notify_loop_one();
        }
        drain_events_unlocked(target_seq);
    }

    CheckpointStoreUsage checkpoint_store_usage() const override { return blob_store_.usage(); }

    Result<LogicalBranchInfo> ensure_logical_sequence(
        std::uint64_t existing_seq_id, std::span<const TokenId> tokens, std::uint64_t fingerprint,
        ModelArchitecture architecture, std::int32_t priority,
        std::span<const std::uint8_t> recurrent_checkpoint_blob) override {
        std::uint64_t target_seq = 0;
        Result<LogicalBranchInfo> out = LogicalBranchInfo{};
        {
            MuGuard lock(*this);
            kvc::SequenceId seq_id = existing_seq_id;
            if (seq_id != 0 && cache_.has_sequence(seq_id)) {
                if (cache_.num_tokens(seq_id) == tokens.size()) {
                    return branch_info_locked(seq_id, 0);
                }
                (void)cache_.free_sequence(seq_id);
            }
            seq_id = next_branch_seq_id_++;
            kvc::SequenceOptions so;
            so.fingerprint = kvc::CacheFingerprint{fingerprint};
            so.priority = static_cast<kvc::Priority>(std::clamp(priority, 0, 255));
            so.architecture = architecture;
            if (Status st = cache_.add_sequence(seq_id, so); !st.ok()) {
                flush_cache_events(engine_ctx_, 0);
                target_seq = last_queued_event_seq_;
                out = st;
            } else {
                kvc::AppendResult ar;
                Status append_status = Status::success();
                if (!tokens.empty()) {
                    append_status = cache_.append_tokens(seq_id, tokens, &ar);
                    (void)cache_.take_pending_copies();
                    if (!append_status.ok()) {
                        (void)cache_.free_sequence(seq_id);
                    } else if (architecture != ModelArchitecture::attention_only && !recurrent_checkpoint_blob.empty()) {
                        (void)cache_.save_checkpoint(seq_id, tokens.size(),
                                                     static_cast<std::uint64_t>(recurrent_checkpoint_blob.size()));
                    }
                }
                flush_cache_events(engine_ctx_, 0);
                target_seq = last_queued_event_seq_;
                out = append_status.ok() ? Result<LogicalBranchInfo>(branch_info_locked(seq_id, ar.copy_on_write))
                                         : Result<LogicalBranchInfo>(append_status);
            }
        }
        drain_events_unlocked(target_seq);
        return out;
    }

    Result<LogicalBranchInfo> fork_logical_sequence(
        std::uint64_t parent_seq_id, std::optional<std::size_t> rewind_to_tokens,
        std::optional<std::int32_t> child_priority) override {
        std::uint64_t target_seq = 0;
        Result<LogicalBranchInfo> out = LogicalBranchInfo{};
        {
            MuGuard lock(*this);
            if (parent_seq_id == 0 || !cache_.has_sequence(parent_seq_id)) {
                return Status(ErrorCode::not_found, "parent logical KV sequence not found");
            }
            const kvc::SequenceId child_id = next_branch_seq_id_++;
            std::optional<kvc::Priority> prio;
            if (child_priority) {
                prio = static_cast<kvc::Priority>(std::clamp(*child_priority, 0, 255));
            }
            if (Status st = cache_.fork_sequence(parent_seq_id, child_id, prio); !st.ok()) {
                flush_cache_events(engine_ctx_, 0);
                target_seq = last_queued_event_seq_;
                out = st;
            } else if (rewind_to_tokens.has_value()) {
                if (Status trunc_st = cache_.truncate(child_id, *rewind_to_tokens); !trunc_st.ok()) {
                    (void)cache_.free_sequence(child_id);
                    flush_cache_events(engine_ctx_, 0);
                    target_seq = last_queued_event_seq_;
                    out = trunc_st;
                } else {
                    flush_cache_events(engine_ctx_, 0);
                    target_seq = last_queued_event_seq_;
                    out = branch_info_locked(child_id, 0);
                }
            } else {
                flush_cache_events(engine_ctx_, 0);
                target_seq = last_queued_event_seq_;
                out = branch_info_locked(child_id, 0);
            }
        }
        drain_events_unlocked(target_seq);
        return out;
    }

    Result<LogicalBranchInfo> truncate_logical_sequence(std::uint64_t seq_id, std::size_t new_length) override {
        LogicalBranchInfo info;
        std::uint64_t target_seq = 0;
        {
            MuGuard lock(*this);
            if (seq_id == 0 || !cache_.has_sequence(seq_id)) {
                return Status(ErrorCode::not_found, "logical KV sequence not found");
            }
            if (Status st = cache_.truncate(seq_id, new_length); !st.ok()) {
                return st;
            }
            flush_cache_events(engine_ctx_, 0);
            ++generation_;
            target_seq = last_queued_event_seq_;
            info = branch_info_locked(seq_id, 0);
        }
        notify_loop_one();
        drain_events_unlocked(target_seq);
        return info;
    }

    Result<LogicalBranchInfo> append_logical_sequence(std::uint64_t seq_id,
                                                      std::span<const TokenId> suffix_tokens) override {
        std::uint64_t target_seq = 0;
        Result<LogicalBranchInfo> out = LogicalBranchInfo{};
        {
            MuGuard lock(*this);
            if (seq_id == 0 || !cache_.has_sequence(seq_id)) {
                return Status(ErrorCode::not_found, "logical KV sequence not found");
            }
            kvc::AppendResult ar;
            Status st = Status::success();
            if (!suffix_tokens.empty()) {
                st = cache_.append_tokens(seq_id, suffix_tokens, &ar);
                (void)cache_.take_pending_copies();
                flush_cache_events(engine_ctx_, 0);
                target_seq = last_queued_event_seq_;
            }
            out = st.ok() ? Result<LogicalBranchInfo>(branch_info_locked(seq_id, ar.copy_on_write))
                          : Result<LogicalBranchInfo>(st);
        }
        drain_events_unlocked(target_seq);
        return out;
    }

    void release_logical_sequence(std::uint64_t seq_id) override {
        if (seq_id == 0) {
            return;
        }
        std::uint64_t target_seq = 0;
        bool wake_loop = false;
        {
            MuGuard lock(*this);
            if (cache_.has_sequence(seq_id)) {
                (void)cache_.free_sequence(seq_id);
                flush_cache_events(engine_ctx_, 0);
                ++generation_;
                target_seq = last_queued_event_seq_;
                wake_loop = true;
            }
        }
        if (wake_loop) {
            notify_loop_one();
        }
        drain_events_unlocked(target_seq);
    }

    std::optional<LogicalBranchInfo> inspect_logical_sequence(std::uint64_t seq_id) const override {
        if (seq_id == 0) {
            return std::nullopt;
        }
        MuGuard lock(*this);
        if (!cache_.has_sequence(seq_id)) {
            return std::nullopt;
        }
        return branch_info_locked(seq_id, 0);
    }

    std::size_t tracked_requests() const override {
        MuGuard lock(*this);
        return std::max(reqs_.size(), scheduler_.tracked());
    }

    KvUsage kv_usage() const override {
        MuGuard lock(*this);
        const kvc::KvCacheStats s = cache_.stats();
        KvUsage u;
        u.active = true;
        u.block_size_tokens = s.block_size_tokens;
        u.total_blocks = s.total_blocks;
        u.free_blocks = s.free_blocks;
        u.cached_blocks = s.cached_blocks;
        u.pinned_blocks = s.pinned_blocks;
        u.shared_blocks = s.shared_blocks;
        u.sequences = s.sequences;
        u.prefix_hit_blocks = s.prefix_hit_blocks;
        u.avoided_prefill_tokens = s.avoided_prefill_tokens;
        u.evictions = s.evictions;
        return u;
    }

    SchedulerCounters scheduler_counters() const override {
        MuGuard lock(*this);
        const sch::SchedulerStats s = scheduler_.counters();
        SchedulerCounters c;
        c.active = true;
        c.steps = s.steps;
        c.empty_steps = s.empty_steps;
        c.prefill_tokens = s.prefill_tokens;
        c.decode_tokens = s.decode_tokens;
        c.active_sequences = s.active_sequences;
        c.queued_sequences = s.queued_sequences;
        c.oldest_queue_age_us = s.current_oldest_queue_age < 0 ? 0 : static_cast<std::uint64_t>(s.current_oldest_queue_age);
        c.max_starvation_age_us = s.max_starvation_age < 0 ? 0 : static_cast<std::uint64_t>(s.max_starvation_age);
        c.admission_kv_blocked = s.admission_kv_blocked;
        c.lookahead_admissions = s.lookahead_admissions;
        c.starvation_promotions = s.starvation_promotions;
        c.preemptions_kv_pressure = s.preemptions_kv_pressure;
        c.preemptions_priority = s.preemptions_priority;
        c.preemptions_recompute = s.preemptions_recompute;
        c.preemptions_swap = s.preemptions_swap;
        c.recomputed_tokens = s.recomputed_tokens;
        c.swapped_tokens = s.swapped_tokens;
        c.spill_budget_fallbacks = s.spill_budget_fallbacks;
        c.anti_starvation_protections = s.anti_starvation_protections;
        c.batch_token_occupancy = s.batch_token_occupancy();
        c.plan_in_flight = scheduler_.plan_in_flight();
        c.mean_batch_sequences = s.mean_batch_sequences();
        c.prefill_share = s.prefill_share();
        return c;
    }

#if defined(SONDER_INFERENCE_TEST_HOOKS)
    std::size_t take_pending_kv_copies_for_test() {
        MuGuard lock(*this);
        return cache_.take_pending_copies().size();
    }
    std::uint64_t locked_emits_for_test() const noexcept { return loop_locked_emits_.load(std::memory_order_relaxed); }
    std::uint64_t locked_notifies_for_test() const noexcept {
        return loop_locked_notifies_.load(std::memory_order_relaxed);
    }
    std::uint64_t unproductive_wait_wakeups_for_test() const noexcept {
        return unproductive_wait_wakeups_.load(std::memory_order_relaxed);
    }
#endif

private:
    class MuOwnerScope {
    public:
        explicit MuOwnerScope(const SchedulingRuntime& self) noexcept : self_(self) {
#if defined(SONDER_INFERENCE_TEST_HOOKS)
            g_tls_runtime_mu_owner = &self_;
#else
            (void)self_;
#endif
        }
        ~MuOwnerScope() noexcept {
#if defined(SONDER_INFERENCE_TEST_HOOKS)
            g_tls_runtime_mu_owner = nullptr;
#endif
        }
        MuOwnerScope(const MuOwnerScope&) = delete;
        MuOwnerScope& operator=(const MuOwnerScope&) = delete;

    private:
        const SchedulingRuntime& self_;
    };

    class ScopedMuOwnerDrop {
    public:
        explicit ScopedMuOwnerDrop(const SchedulingRuntime& self) noexcept : self_(self) {
#if defined(SONDER_INFERENCE_TEST_HOOKS)
            g_tls_runtime_mu_owner = nullptr;
#else
            (void)self_;
#endif
        }
        ~ScopedMuOwnerDrop() noexcept {
#if defined(SONDER_INFERENCE_TEST_HOOKS)
            g_tls_runtime_mu_owner = &self_;
#endif
        }
        ScopedMuOwnerDrop(const ScopedMuOwnerDrop&) = delete;
        ScopedMuOwnerDrop& operator=(const ScopedMuOwnerDrop&) = delete;

    private:
        const SchedulingRuntime& self_;
    };

    class MuGuard {
    public:
        explicit MuGuard(const SchedulingRuntime& self) : lock_(self.mu_), owner_(self) {}
        MuGuard(const MuGuard&) = delete;
        MuGuard& operator=(const MuGuard&) = delete;

    private:
        std::lock_guard<std::mutex> lock_;
        MuOwnerScope owner_;
    };

    class ScopedMuUnlocked {
    public:
        ScopedMuUnlocked(const SchedulingRuntime& self, std::unique_lock<std::mutex>& lock)
            : self_(self), lock_(lock) {
#if defined(SONDER_INFERENCE_TEST_HOOKS)
            g_tls_runtime_mu_owner = nullptr;
#else
            (void)self_;
#endif
            lock_.unlock();
        }
        ~ScopedMuUnlocked() {
            lock_.lock();
#if defined(SONDER_INFERENCE_TEST_HOOKS)
            g_tls_runtime_mu_owner = &self_;
#endif
        }
        ScopedMuUnlocked(const ScopedMuUnlocked&) = delete;
        ScopedMuUnlocked& operator=(const ScopedMuUnlocked&) = delete;

    private:
        const SchedulingRuntime& self_;
        std::unique_lock<std::mutex>& lock_;
    };

    class ScopedReleaseReason {
    public:
        ScopedReleaseReason(const char*& slot, const char* next) noexcept : slot_(slot), prev_(slot) { slot_ = next; }
        ~ScopedReleaseReason() noexcept { slot_ = prev_; }
        ScopedReleaseReason(const ScopedReleaseReason&) = delete;
        ScopedReleaseReason& operator=(const ScopedReleaseReason&) = delete;

    private:
        const char*& slot_;
        const char* prev_;
    };

    void notify_loop_one() noexcept {
#if defined(SONDER_INFERENCE_TEST_HOOKS)
        if (g_tls_runtime_mu_owner == this) {
            loop_locked_notifies_.fetch_add(1, std::memory_order_relaxed);
        }
#endif
        loop_cv_.notify_one();
    }

    void notify_loop_all() noexcept {
#if defined(SONDER_INFERENCE_TEST_HOOKS)
        if (g_tls_runtime_mu_owner == this) {
            loop_locked_notifies_.fetch_add(1, std::memory_order_relaxed);
        }
#endif
        loop_cv_.notify_all();
    }

    void notify_waiter(std::condition_variable& waiter) noexcept {
#if defined(SONDER_INFERENCE_TEST_HOOKS)
        if (g_tls_runtime_mu_owner == this) {
            loop_locked_notifies_.fetch_add(1, std::memory_order_relaxed);
        }
#endif
        waiter.notify_all();
    }

    Req* find(sch::RequestId id) {
        auto it = reqs_.find(id);
        return it == reqs_.end() ? nullptr : &it->second;
    }

    void on_cache_event(const kvc::CacheEvent& e) {
        if (e.kind == kvc::CacheEvent::Kind::evicted) {
            ++evicted_pending_;
        } else if (e.kind == kvc::CacheEvent::Kind::pressure_changed) {
            pressure_pending_ = e.pressure;
        } else if (e.kind == kvc::CacheEvent::Kind::checkpoint_evicted && e.checkpoint) {
            const CheckpointHandle handle{static_cast<std::uint64_t>(e.checkpoint->owner),
                                          static_cast<std::uint64_t>(e.checkpoint->position)};
            blob_store_.erase(handle);
            ++checkpoint_evicted_pending_;
            checkpoint_evicted_bytes_pending_ += e.checkpoint->state_size;
        }
    }

    void emit_bus(std::string_view event_type, const TelemetryContext& ctx, json::Object attrs, TelemetryLevel level) {
#if defined(SONDER_INFERENCE_TEST_HOOKS)
        if (g_tls_runtime_mu_owner == this) {
            loop_locked_emits_.fetch_add(1, std::memory_order_relaxed);
        }
#endif
        bus_.emit(event_type, ctx, std::move(attrs), level);
    }

    void queue_event(const TelemetryContext& ctx, TelemetryLevel level, DeferredPayload payload) {
        if (!bus_.enabled(level)) {
            return;
        }
        const std::uint64_t seq = ++last_queued_event_seq_;
        deferred_events_.push_back(DeferredEvent{seq, ctx, level, std::move(payload)});
    }

    void drain_events_unlocked(std::uint64_t target_seq) {
        if (target_seq == 0 || emitted_event_seq_.load(std::memory_order_acquire) >= target_seq) {
            return;
        }
        std::lock_guard<std::mutex> emit_lock(emit_mu_);
        while (emitted_event_seq_.load(std::memory_order_relaxed) < target_seq) {
            std::vector<DeferredEvent> batch;
            {
                MuGuard lock(*this);
                if (deferred_events_.empty()) {
                    break;
                }
                batch.swap(deferred_events_);
            }
            const std::uint64_t last_seq = batch.back().seq;
            struct AdvanceSeq {
                std::atomic<std::uint64_t>& slot;
                std::uint64_t value;
                ~AdvanceSeq() noexcept { slot.store(value, std::memory_order_release); }
            } advance{emitted_event_seq_, last_seq};
            emit_deferred(batch);
        }
    }

    void emit_deferred(const std::vector<DeferredEvent>& events) {
        for (const DeferredEvent& ev : events) {
            std::visit(
                [&](const auto& p) {
                    using P = std::decay_t<decltype(p)>;
                    if constexpr (std::is_same_v<P, EvBypassed>) {
                        emit_bus("scheduler.bypassed", ev.ctx,
                                 json::Object{{"reason", "exceeds_kv_pool"},
                                              {"prompt_tokens", p.prompt},
                                              {"kv_capacity_tokens", p.capacity}},
                                 ev.level);
                    } else if constexpr (std::is_same_v<P, EvRejected>) {
                        json::Object attrs{
                            {"scheduler_request_id", p.id},
                            {"reason", p.reason_literal ? std::string(p.reason_literal) : str(sch::to_string(p.reason_enum))},
                            {"prompt_tokens", p.prompt}};
                        if (p.capacity.has_value()) {
                            attrs.set("kv_capacity_tokens", *p.capacity);
                        }
                        emit_bus("scheduler.rejected", ev.ctx, std::move(attrs), ev.level);
                    } else if constexpr (std::is_same_v<P, EvEnqueued>) {
                        emit_bus("scheduler.enqueued", ev.ctx,
                                 json::Object{{"scheduler_request_id", p.id},
                                              {"workload", str(sch::to_string(p.workload))},
                                              {"priority_rank", p.priority_rank},
                                              {"prompt_tokens", p.prompt},
                                              {"exact_prompt_tokens", p.exact_tokens},
                                              {"max_new_tokens", p.max_new},
                                              {"context_limit", p.context_limit},
                                              {"gated", p.gated}},
                                 ev.level);
                    } else if constexpr (std::is_same_v<P, EvKvEvicted>) {
                        emit_bus("kv.evicted", ev.ctx,
                                 json::Object{{"blocks", p.blocks},
                                              {"trigger_scheduler_request_id", p.trigger},
                                              {"total_evictions", p.total_evictions}},
                                 ev.level);
                    } else if constexpr (std::is_same_v<P, EvKvCheckpointEvicted>) {
                        emit_bus("kv.checkpoint.evicted", ev.ctx,
                                 json::Object{{"checkpoints", p.checkpoints},
                                              {"bytes", p.bytes},
                                              {"trigger_scheduler_request_id", p.trigger},
                                              {"total_checkpoint_evictions", p.total_checkpoint_evictions}},
                                 ev.level);
                    } else if constexpr (std::is_same_v<P, EvKvPressure>) {
                        emit_bus("kv.pressure", ev.ctx,
                                 json::Object{{"level", kvc::to_string(p.level)},
                                              {"occupancy", p.utilization},
                                              {"utilization", p.utilization},
                                              {"pinned_blocks", p.pinned_blocks},
                                              {"total_blocks", p.total_blocks}},
                                 ev.level);
                    } else if constexpr (std::is_same_v<P, EvKvFreed>) {
                        emit_bus("kv.freed", ev.ctx,
                                 json::Object{{"scheduler_request_id", p.id}, {"blocks", p.blocks}, {"reason", p.reason}},
                                 ev.level);
                    } else if constexpr (std::is_same_v<P, EvKvAllocated>) {
                        emit_bus("kv.allocated", ev.ctx,
                                 json::Object{{"scheduler_request_id", p.id}, {"blocks", p.blocks}, {"tokens", p.tokens}},
                                 ev.level);
                    } else if constexpr (std::is_same_v<P, EvKvReused>) {
                        emit_bus("kv.reused", ev.ctx,
                                 json::Object{{"scheduler_request_id", p.id},
                                              {"tokens", p.tokens},
                                              {"avoided_prefill_tokens", p.tokens},
                                              {"blocks", p.blocks},
                                              {"recompute", p.recompute}},
                                 ev.level);
                    } else if constexpr (std::is_same_v<P, EvPreempted>) {
                        emit_bus("scheduler.preempted", ev.ctx,
                                 json::Object{{"scheduler_request_id", p.ev.id},
                                              {"reason", str(sch::to_string(p.ev.reason))},
                                              {"mode", str(sch::to_string(p.ev.mode))},
                                              {"kv_tokens", p.ev.kv_tokens},
                                              {"recompute_cost_us", p.ev.recompute_cost_us},
                                              {"spill_restore_cost_us", p.ev.spill_restore_cost_us},
                                              {"estimated_spill_bytes", p.ev.estimated_spill_bytes},
                                              {"cost_model_age_us", p.cost_model.age_us},
                                              {"cost_model_updates", p.cost_model.updates},
                                              {"cost_model_rejected_updates", p.cost_model.rejected_updates},
                                              {"beneficiary_scheduler_request_id", p.ev.beneficiary},
                                              {"preemptions", p.preemptions},
                                              {"queue_ms", p.queue_ms},
                                              {"failed", p.ev.failed}},
                                 ev.level);
                    } else if constexpr (std::is_same_v<P, EvAdmitted>) {
                        emit_bus("scheduler.admitted", ev.ctx,
                                 json::Object{{"scheduler_request_id", p.id},
                                              {"step", p.step},
                                              {"queue_ms", p.queue_ms},
                                              {"resumed", p.resumed},
                                              {"reserved_blocks", p.reserved_blocks}},
                                 ev.level);
                    } else if constexpr (std::is_same_v<P, EvPrefillChunk>) {
                        emit_bus("scheduler.prefill.chunk", ev.ctx,
                                 json::Object{{"scheduler_request_id", p.id},
                                              {"step", p.step},
                                              {"tokens", p.tokens},
                                              {"context_offset", p.context_offset},
                                              {"reused_tokens", p.reused_tokens},
                                              {"completes_prefill", p.completes_prefill},
                                              {"recompute", p.recompute}},
                                 ev.level);
                    } else if constexpr (std::is_same_v<P, EvPrefillCompleted>) {
                        emit_bus("scheduler.prefill.completed", ev.ctx,
                                 json::Object{{"scheduler_request_id", p.id},
                                              {"context_tokens", p.context_tokens},
                                              {"prompt_tokens", p.prompt_tokens},
                                              {"reused_tokens", p.reused_tokens},
                                              {"recompute", p.recompute}},
                                 ev.level);
                    } else if constexpr (std::is_same_v<P, EvBatchFormed>) {
                        emit_bus("scheduler.batch.formed", ev.ctx,
                                 json::Object{{"step", p.step},
                                              {"batch_size", p.work_size},
                                              {"sequences", p.work_size},
                                              {"prefill_tokens", p.prefill_tokens},
                                              {"decode_tokens", p.decode_tokens},
                                              {"admitted", p.admitted},
                                              {"preempted", p.preempted},
                                              {"running", p.running}},
                                 ev.level);
                    } else if constexpr (std::is_same_v<P, EvBatchCompleted>) {
                        emit_bus("scheduler.batch.completed", ev.ctx,
                                 json::Object{{"step", p.step},
                                              {"duration_ms", p.duration_ms},
                                              {"finished", p.finished}},
                                 ev.level);
                    } else if constexpr (std::is_same_v<P, EvStalled>) {
                        emit_bus("scheduler.stalled", ev.ctx,
                                 json::Object{{"scheduler_request_id", p.id},
                                              {"step", p.step},
                                              {"phase", p.prefill ? "prefill" : "decode"},
                                              {"timeout_ms", p.timeout_ms}},
                                 ev.level);
                    }
                },
                ev.payload);
        }
    }

    void queue_req_wakeup(const Req& r) {
        if (r.waiter) {
            pending_req_wakeups_.push_back(r.waiter);
        }
    }

    void flush_unlocked(std::unique_lock<std::mutex>& lock, std::vector<PendingPublication>& local_pubs,
                        std::vector<std::shared_ptr<std::condition_variable>>& wakeups) {
        const std::uint64_t target_seq = last_queued_event_seq_;
        local_pubs.clear();
        wakeups.clear();
        local_pubs.swap(pending_publications_);
        wakeups.swap(pending_req_wakeups_);
        const bool need_emit = target_seq > 0 && emitted_event_seq_.load(std::memory_order_acquire) < target_seq;
        if (!need_emit && local_pubs.empty() && wakeups.empty()) {
            return;
        }
        if (need_emit) {
            ScopedMuUnlocked unlock(*this, lock);
            drain_events_unlocked(target_seq);
        }
        for (const PendingPublication& pub : local_pubs) {
            Req* r = find(pub.id);
            if (r == nullptr) {
                continue;
            }
            switch (pub.kind) {
                case PendingPublication::Kind::grant:
                    r->grant_queued = false;
                    if (!r->done && !r->failure && !r->failed_internal) {
                        ++r->credits;
                        if (pub.gated) {
                            ++r->pending;
                        }
                        if (r->waiter) {
                            wakeups.push_back(r->waiter);
                        }
                    }
                    break;
                case PendingPublication::Kind::passthrough:
                    r->passthrough = true;
                    if (r->waiter) {
                        wakeups.push_back(r->waiter);
                    }
                    break;
                case PendingPublication::Kind::failure:
                    if (!r->failure) {
                        r->failure = pub.status;
                    }
                    if (r->waiter) {
                        wakeups.push_back(r->waiter);
                    }
                    break;
                case PendingPublication::Kind::preempted:
                    r->preempted_pending = true;
                    r->last_preemption_mode = pub.preemption_mode;
                    r->last_preemption_reason = pub.preemption_reason;
                    if (r->waiter) {
                        wakeups.push_back(r->waiter);
                    }
                    break;
                case PendingPublication::Kind::clear_preempted:
                    r->preempted_pending = false;
                    r->last_preemption_reason = nullptr;
                    break;
            }
        }
        if (!wakeups.empty()) {
            ScopedMuUnlocked unlock(*this, lock);
            for (auto& w : wakeups) {
                notify_waiter(*w);
            }
        }
    }

    // Queues aggregated eviction/pressure events after a cache mutation.
    void flush_cache_events(const TelemetryContext& ctx, sch::RequestId trigger) {
        if (evicted_pending_ > 0) {
            queue_event(ctx, TelemetryLevel::metrics,
                        EvKvEvicted{evicted_pending_, trigger, cache_.stats().evictions});
            evicted_pending_ = 0;
        }
        if (checkpoint_evicted_pending_ > 0) {
            queue_event(ctx, TelemetryLevel::metrics,
                        EvKvCheckpointEvicted{checkpoint_evicted_pending_, checkpoint_evicted_bytes_pending_, trigger,
                                              cache_.stats().checkpoint_evictions});
            checkpoint_evicted_pending_ = 0;
            checkpoint_evicted_bytes_pending_ = 0;
        }
        if (pressure_pending_) {
            const auto s = cache_.stats();
            queue_event(engine_ctx_, TelemetryLevel::metrics,
                        EvKvPressure{*pressure_pending_, s.utilization, s.pinned_blocks, s.total_blocks});
            pressure_pending_.reset();
        }
    }

    void free_cache(Req& r, const char* reason) {
        if (!r.in_cache) {
            return;
        }
        const std::size_t blocks = cache_.block_table(r.id).size();
        (void)cache_.free_sequence(r.id);
        r.in_cache = false;
        r.cached_tokens = 0;
        queue_event(r.ctx, TelemetryLevel::metrics, EvKvFreed{r.id, blocks, reason});
        flush_cache_events(r.ctx, r.id);
    }

    void fail(Req& r, Status status) {
        if (!r.failed_internal && !r.failure) {
            r.failed_internal = true;
            PendingPublication pub;
            pub.kind = PendingPublication::Kind::failure;
            pub.id = r.id;
            pub.status = std::move(status);
            pending_publications_.push_back(std::move(pub));
        }
        free_cache(r, "failed");
    }

    // Appends tokens [offset, offset + n) of the request to its cache sequence.
    bool append(Req& r, std::size_t offset, std::size_t n, kvc::AppendResult& result) {
        if (!r.in_cache) {
            kvc::SequenceOptions so;
            so.fingerprint = r.fingerprint;
            so.priority = r.cache_priority;
            so.architecture = r.architecture;
            if (Status st = cache_.add_sequence(r.id, so); !st.ok()) {
                fail(r, Status(ErrorCode::internal, "KV cache: " + st.message()));
                return false;
            }
            r.in_cache = true;
            r.cached_tokens = 0;
        }
        if (offset != r.cached_tokens || offset >= r.tokens.size()) {
            return true;  // nothing to account (e.g. finished request)
        }
        n = std::min(n, r.tokens.size() - offset);
        const std::span<const kvc::TokenId> span(r.tokens.data() + offset, n);
        Status st = cache_.append_tokens(r.id, span, &result);
        (void)cache_.take_pending_copies();
        flush_cache_events(r.ctx, r.id);
        if (!st.ok()) {
            {
                ScopedReleaseReason guard(release_reason_, "failed");
                (void)scheduler_.cancel(r.id);
            }
            fail(r, Status(ErrorCode::unavailable, "KV cache exhausted: " + st.message()));
            return false;
        }
        r.cached_tokens += n;
        if (result.blocks_allocated > 0) {
            queue_event(r.ctx, TelemetryLevel::standard,
                        EvKvAllocated{r.id, result.blocks_allocated, result.tokens_appended});
        }
        return true;
    }

    // At most one grant is outstanding per request: a request still owing a
    // token from an earlier step (lagging) is not granted another.
    // Credit publication is deferred until flush_unlocked() has emitted the
    // step's telemetry events so lifecycle ordering (e.g. prefill.completed
    // before decode.started) holds without holding mu_ across TelemetryBus.
    void grant(Req& r) {
        if (r.pending > 0 || r.grant_queued || r.failed_internal || r.passthrough_pending) {
            r.lagging = true;
            return;
        }
        r.grant_queued = true;
        PendingPublication pub;
        pub.kind = PendingPublication::Kind::grant;
        pub.id = r.id;
        pub.gated = true;
        pending_publications_.push_back(std::move(pub));
    }

    // Returns the ids of planned requests that were lagging when the plan was
    // applied: their work is not executed (no KV append, no grant) until they
    // produce the token they already owe.
    std::vector<sch::RequestId> apply_plan(const sch::StepPlan& plan) {
        std::vector<sch::RequestId> lagging;
        const sch::TimeUs now = clock_.now();
        for (const sch::PreemptionEvent& ev : plan.preempted) {
            Req* r = find(ev.id);
            if (r == nullptr) {
                continue;
            }
            ++r->summary.preemptions;
            r->grant_queued = false;
            r->restored_checkpoint.reset();
            const char* reason =
                ev.reason == sch::PreemptionReason::KvPressure ? "kv_pressure" : "priority_admission";
            free_cache(*r, "preempted");
            queue_event(r->ctx, TelemetryLevel::metrics,
                        EvPreempted{ev, r->summary.preemptions, r->summary.queue_ms,
                                    scheduler_.preemption_cost_diagnostics()});
            PendingPublication pub;
            pub.kind = PendingPublication::Kind::preempted;
            pub.id = ev.id;
            pub.preemption_mode = ev.mode;
            pub.preemption_reason = reason;
            pending_publications_.push_back(std::move(pub));
            if (ev.failed) {
                fail(*r, Status(ErrorCode::unavailable,
                                "request preempted more than max_requeue_count times under KV pressure"));
            }
        }
        for (const sch::RequestId id : plan.admitted) {
            Req* r = find(id);
            if (r == nullptr) {
                continue;
            }
            PendingPublication clear_pub;
            clear_pub.kind = PendingPublication::Kind::clear_preempted;
            clear_pub.id = id;
            pending_publications_.push_back(std::move(clear_pub));
            const double queue_ms = ms_since(r->submitted_at, now);
            if (!r->admitted_once) {
                r->admitted_once = true;
                r->summary.queue_ms = r->admission ? r->admission->queue_ms() : queue_ms;
            }
            r->admission_reused = 0;
            r->restored_checkpoint.reset();
            queue_event(r->ctx, TelemetryLevel::metrics,
                        EvAdmitted{id, plan.step_index, queue_ms, r->summary.preemptions > 0, adapter_.blocks_held(id)});
        }
        for (const sch::ScheduledWork& w : plan.work) {
            Req* r = find(w.id);
            if (r == nullptr || r->done || r->failure || r->failed_internal) {
                continue;
            }
            if (r->lagging) {
                lagging.push_back(w.id);
                continue;
            }
            kvc::AppendResult ar;
            if (w.phase == sch::Phase::Prefill) {
                if (!append(*r, w.context_offset, w.num_tokens, ar)) {
                    continue;
                }
                if (ar.checkpoint) {
                    const CheckpointHandle handle{static_cast<std::uint64_t>(ar.checkpoint->owner),
                                                  static_cast<std::uint64_t>(ar.checkpoint->position)};
                    if (auto blob = blob_store_.get(handle)) {
                        r->restored_checkpoint = RestoredCheckpoint{handle, std::move(blob)};
                    }
                }
                r->admission_reused += ar.tokens_reused;
                const bool recompute = r->summary.preemptions > 0;
                if (ar.tokens_reused > 0) {
                    queue_event(r->ctx, TelemetryLevel::metrics,
                                EvKvReused{w.id, ar.tokens_reused, ar.blocks_reused, recompute});
                }
                queue_event(r->ctx, TelemetryLevel::standard,
                            EvPrefillChunk{w.id, plan.step_index, w.num_tokens, w.context_offset, ar.tokens_reused,
                                           w.completes_prefill, recompute});
                if (w.completes_prefill) {
                    if (!recompute) {
                        r->summary.reused_prompt_tokens = r->admission_reused;
                    }
                    queue_event(r->ctx, TelemetryLevel::metrics,
                                EvPrefillCompleted{w.id, r->cached_tokens, r->prompt_tokens, r->admission_reused,
                                                   recompute});
                    if (r->gated) {
                        grant(*r);
                    } else if (!r->grant_queued) {
                        // Admission grant only: nothing is owed back, so the
                        // step barrier never waits on an ungated request.
                        r->grant_queued = true;
                        PendingPublication pub;
                        pub.kind = PendingPublication::Kind::grant;
                        pub.id = r->id;
                        pub.gated = false;
                        pending_publications_.push_back(std::move(pub));
                    }
                }
            } else {
                if (!append(*r, w.context_offset, 1, ar)) {
                    continue;
                }
                grant(*r);
            }
        }
        if (!plan.empty() || !plan.preempted.empty()) {
            queue_event(engine_ctx_, TelemetryLevel::standard,
                        EvBatchFormed{plan.step_index, plan.work.size(), plan.prefill_tokens, plan.decode_tokens,
                                      plan.admitted.size(), plan.preempted.size(), scheduler_.running().size()});
        }
        return lagging;
    }

    bool step_consumed(const sch::StepPlan& plan) {
        for (const sch::ScheduledWork& w : plan.work) {
            const Req* r = find(w.id);
            if (r == nullptr || r->done || r->failure || r->failed_internal || r->passthrough ||
                r->passthrough_pending || r->lagging) {
                continue;
            }
            if (r->pending > 0) {
                return false;
            }
        }
        return true;
    }

    void post_step(const sch::StepPlan& plan, sch::TimeUs started) {
        std::size_t finished = 0;
        auto settle = [&](sch::RequestId id) {
            auto it = reqs_.find(id);
            if (it == reqs_.end()) {
                return;
            }
            Req& r = it->second;
            const auto state = scheduler_.state(id);
            if (state && !sch::is_terminal(*state)) {
                return;
            }
            if (state == sch::RequestState::Completed) {
                if (!r.passthrough && !r.passthrough_pending) {
                    r.passthrough_pending = true;
                    PendingPublication pub;
                    pub.kind = PendingPublication::Kind::passthrough;
                    pub.id = id;
                    pending_publications_.push_back(std::move(pub));
                }
                ++finished;
            } else if (state == sch::RequestState::Failed && !r.failure && !r.failed_internal) {
                fail(r, Status(ErrorCode::unavailable, "request failed in the scheduler"));
            }
            if (r.done) {
                free_cache(r, "completed");
                reqs_.erase(it);
                (void)scheduler_.forget(id);
            }
        };
        for (const auto& w : plan.work) settle(w.id);
        for (const auto& ev : plan.preempted) settle(ev.id);
        if (!plan.empty()) {
            queue_event(engine_ctx_, TelemetryLevel::standard,
                        EvBatchCompleted{plan.step_index, ms_since(started, clock_.now()), finished});
        }
    }

    void wait_for_progress(std::unique_lock<std::mutex>& lock, std::uint64_t seen) {
        const auto changed = [&] { return stopping_ || generation_ != seen; };
        if (changed()) {
            return;
        }
        const bool host_waiting = std::any_of(reqs_.begin(), reqs_.end(), [](const auto& entry) {
            const Req& r = entry.second;
            return r.admission && !r.admitted_once && !r.done && !r.failure && !r.failed_internal;
        });
        struct ProgressScope {
            bool& flag;
            explicit ProgressScope(bool& f) noexcept : flag(f) { flag = true; }
            ~ProgressScope() noexcept { flag = false; }
        } progress_scope{loop_waiting_progress_};
        ScopedMuOwnerDrop drop(*this);
        if (host_waiting) {
            // Host permits outlive finish(): releasing one signals the host's
            // condition variable, not this runtime's generation counter. Also
            // recheck when a queued host ticket is removed without an engine
            // event. Keep the legacy event-only wait for unticketed requests.
            loop_cv_.wait_for(lock, std::chrono::milliseconds(20), changed);
        } else {
            loop_cv_.wait(lock, changed);
        }
    }

    void loop() {
        std::vector<PendingPublication> local_pubs;
        std::vector<std::shared_ptr<std::condition_variable>> wakeups;
        local_pubs.reserve(16);
        wakeups.reserve(16);

        std::unique_lock<std::mutex> lock(mu_);
        MuOwnerScope owner_scope(*this);
        while (!stopping_) {
            if (scheduler_.idle()) {
                flush_unlocked(lock, local_pubs, wakeups);
                if (stopping_) {
                    break;
                }
                if (!scheduler_.idle()) {
                    continue;
                }
                ScopedMuOwnerDrop drop(*this);
                loop_cv_.wait(lock, [&] { return stopping_ || !scheduler_.idle(); });
                continue;
            }
            const sch::TimeUs started = clock_.now();
            const sch::StepPlan plan = [&] {
                ScopedReleaseReason guard(release_reason_, "preempted");
                return scheduler_.plan_step();
            }();
            const std::vector<sch::RequestId> lagging = apply_plan(plan);
            if (plan.empty()) {
                {
                    ScopedReleaseReason guard(release_reason_, "completed");
                    scheduler_.complete_step(plan);
                }
                post_step(plan, started);
                const std::uint64_t pre_unlock_gen = generation_;
                const bool state_changed = !plan.preempted.empty() || !plan.admitted.empty() || !plan.failed.empty();
                flush_unlocked(lock, local_pubs, wakeups);
                if (stopping_) {
                    break;
                }
                if (state_changed || generation_ != pre_unlock_gen) {
                    continue;  // state changed; plan again
                }
                // Nothing runnable: either engine progress or a host permit
                // becoming available can make the next plan runnable.
                wait_for_progress(lock, pre_unlock_gen);
                continue;
            }
            const bool anything_runnable = std::any_of(plan.work.begin(), plan.work.end(), [&](const auto& w) {
                const Req* r = find(w.id);
                return r == nullptr || !r->lagging;
            });
            const std::uint64_t pre_unlock_gen = generation_;
            flush_unlocked(lock, local_pubs, wakeups);
            if (stopping_) {
                break;
            }
            // Bounded barrier: wait for this step's grants, but never longer
            // than the stall timeout. A step whose planned requests are all
            // still catching up on earlier grants has nothing to wait for but
            // their progress (or a submit/finish), so it sleeps until then
            // instead of spinning.
            if (anything_runnable) {
                const auto deadline = std::chrono::steady_clock::now() + stall_timeout_;
                struct BarrierScope {
                    const sch::StepPlan*& slot;
                    BarrierScope(const sch::StepPlan*& s, const sch::StepPlan& p) noexcept : slot(s) { slot = &p; }
                    ~BarrierScope() noexcept { slot = nullptr; }
                } barrier_scope{active_barrier_plan_, plan};
                ScopedMuOwnerDrop drop(*this);
                loop_cv_.wait_until(lock, deadline, [&] { return stopping_ || step_consumed(plan); });
            } else {
                wait_for_progress(lock, pre_unlock_gen);
            }
            if (stopping_) {
                break;
            }
            sch::StepOutcome outcome;
            for (const auto& w : plan.work) {
                Req* r = find(w.id);
                if (r == nullptr || r->done) {
                    outcome.finished_early.push_back(w.id);
                    continue;
                }
                if (r->failure || r->failed_internal || r->passthrough || r->passthrough_pending) {
                    continue;
                }
                const bool was_lagging = std::find(lagging.begin(), lagging.end(), w.id) != lagging.end();
                if (r->pending > 0) {
                    // Missed the deadline (or still owes an earlier token):
                    // the work did not happen this step.
                    outcome.stalled.push_back(w.id);
                    if (!r->lagging) {
                        r->lagging = true;
                        queue_event(r->ctx, TelemetryLevel::metrics,
                                    EvStalled{w.id, plan.step_index, w.phase == sch::Phase::Prefill,
                                              static_cast<std::uint64_t>(stall_timeout_.count())});
                    }
                } else if (was_lagging) {
                    // Caught up during this step: the token it produced is
                    // this step's work. Account its KV now (append skips
                    // anything already accounted).
                    kvc::AppendResult ar;
                    (void)append(*r, w.context_offset, w.phase == sch::Phase::Prefill ? w.num_tokens : 1, ar);
                }
            }
            {
                ScopedReleaseReason guard(release_reason_, "completed");
                scheduler_.complete_step(plan, outcome);
            }
            post_step(plan, started);
            flush_unlocked(lock, local_pubs, wakeups);
        }
        // Wake sessions blocked in acquire_token().
        for (auto& [_, r] : reqs_) {
            queue_req_wakeup(r);
        }
        flush_unlocked(lock, local_pubs, wakeups);
    }

    LogicalBranchInfo branch_info_locked(kvc::SequenceId seq_id, std::size_t cow_count) const {
        LogicalBranchInfo info;
        info.sequence_id = static_cast<std::uint64_t>(seq_id);
        info.num_tokens = cache_.num_tokens(seq_id);
        const auto bt = cache_.block_table(seq_id);
        info.block_count = bt.size();
        for (const kvc::BlockId b : bt) {
            if (cache_.ref_count(b) > 1) {
                ++info.shared_block_count;
            }
        }
        info.copy_on_write_count = cow_count;
        return info;
    }

    TelemetryBus& bus_;
    TelemetryContext engine_ctx_;
    SteadyClock clock_;
    CheckpointBlobStore blob_store_;
    kvc::KvCacheManager cache_;
    KvCacheCapacityAdapter adapter_;
    sch::Scheduler scheduler_;

    mutable std::mutex mu_;
    std::mutex emit_mu_;
    std::condition_variable loop_cv_;
    std::map<sch::RequestId, Req> reqs_;
    std::vector<DeferredEvent> deferred_events_;
    std::uint64_t last_queued_event_seq_ = 0;
    std::atomic<std::uint64_t> emitted_event_seq_{0};
    std::vector<PendingPublication> pending_publications_;
    std::vector<std::shared_ptr<std::condition_variable>> pending_req_wakeups_;
    const sch::StepPlan* active_barrier_plan_ = nullptr;
    bool loop_waiting_progress_ = false;
    sch::RequestId next_id_ = 1;
    kvc::SequenceId next_branch_seq_id_ = (std::uint64_t{1} << 62) + 1;
    std::uint64_t generation_ = 0;
    std::size_t evicted_pending_ = 0;
    std::size_t checkpoint_evicted_pending_ = 0;
    std::uint64_t checkpoint_evicted_bytes_pending_ = 0;
    std::optional<kvc::PressureLevel> pressure_pending_;
    const char* release_reason_ = "completed";  // kv.freed reason for the release hook
    std::chrono::milliseconds stall_timeout_;
    bool strict_priority_ = false;
    bool stopping_ = false;
#if defined(SONDER_INFERENCE_TEST_HOOKS)
    mutable std::atomic<std::uint64_t> loop_locked_emits_{0};
    mutable std::atomic<std::uint64_t> loop_locked_notifies_{0};
    mutable std::atomic<std::uint64_t> unproductive_wait_wakeups_{0};
#endif

    std::thread thread_;
};

}  // namespace

#if defined(SONDER_INFERENCE_TEST_HOOKS)
std::size_t test_take_pending_kv_copies(RequestRuntime& runtime) {
    if (auto* sr = dynamic_cast<SchedulingRuntime*>(&runtime)) {
        return sr->take_pending_kv_copies_for_test();
    }
    return 0;
}

std::uint64_t test_runtime_locked_emits(const RequestRuntime& runtime) {
    if (const auto* sr = dynamic_cast<const SchedulingRuntime*>(&runtime)) {
        return sr->locked_emits_for_test();
    }
    return 0;
}

std::uint64_t test_runtime_locked_notifies(const RequestRuntime& runtime) {
    if (const auto* sr = dynamic_cast<const SchedulingRuntime*>(&runtime)) {
        return sr->locked_notifies_for_test();
    }
    return 0;
}

std::uint64_t test_runtime_unproductive_wait_wakeups(const RequestRuntime& runtime) {
    if (const auto* sr = dynamic_cast<const SchedulingRuntime*>(&runtime)) {
        return sr->unproductive_wait_wakeups_for_test();
    }
    return 0;
}
#endif

std::unique_ptr<RequestRuntime> make_request_runtime(const SchedulingOptions& options, TelemetryBus& bus,
                                                     TelemetryContext engine_context,
                                                     CheckpointStoreOptions checkpoint_options) {
    if (!options.enabled) {
        return nullptr;
    }
    return std::make_unique<SchedulingRuntime>(options, bus, std::move(engine_context), checkpoint_options);
}

}  // namespace sonder::inference::detail

#else  // modules not built

namespace sonder::inference::detail {

#if defined(SONDER_INFERENCE_TEST_HOOKS)
std::size_t test_take_pending_kv_copies(RequestRuntime&) { return 0; }
std::uint64_t test_runtime_locked_emits(const RequestRuntime&) { return 0; }
std::uint64_t test_runtime_locked_notifies(const RequestRuntime&) { return 0; }
std::uint64_t test_runtime_unproductive_wait_wakeups(const RequestRuntime&) { return 0; }
#endif

std::unique_ptr<RequestRuntime> make_request_runtime(const SchedulingOptions&, TelemetryBus&, TelemetryContext,
                                                     CheckpointStoreOptions) {
    return nullptr;
}

}  // namespace sonder::inference::detail

#endif
