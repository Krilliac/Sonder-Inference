#include "sonder/inference/server.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <set>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

#include "anthropic.hpp"
#include "chat_handler.hpp"
#include "http.hpp"
#include "identity.hpp"
#include "json_schema_gbnf.hpp"
#include "live_hub.hpp"
#include "common/log_queue.hpp"
#include "openai.hpp"
#include "priority_admission.hpp"
#include "request_path.hpp"
#include "residency.hpp"
#include "responses_handler.hpp"
#include "server_endpoints.hpp"
#include "server_policy.hpp"
#include "socket.hpp"
#include "tool_call_parser.hpp"
#include "wave15i_server_helpers.hpp"
#include "sonder/inference/engine.hpp"
#include "sonder/inference/json.hpp"
#if defined(SONDER_HAS_SCHEDULER)
#include "sonder/inference/scheduler/kv_capacity.hpp"
#endif

namespace sonder::inference::server {

namespace detail {
IdentityResult gguf_backend_identity_with_template(const std::string& backend, const std::string& model_id,
                                                   const std::string& gguf_path, std::uint64_t context_tokens,
                                                   const std::optional<std::string>& backend_version,
                                                   const std::vector<GpuDeviceInfo>* gpus,
                                                   const std::string& chat_template_file,
                                                   const std::optional<BackendRuntimeStatus>& runtime_status);
}  // namespace detail

using namespace detail;  // NOLINT(google-build-using-namespace)

// ============================================================ Server::Impl

struct Server::Impl {
    explicit Impl(ServerOptions o)
        : opts(std::move(o)),
          log_queue(opts.log, opts.log_queue_capacity, log_drop_reporter(opts.log_format == LogFormat::json)),
          response_history(ResponseHistoryStore::kMaxEntries, ResponseHistoryStore::kMaxTotalBytes,
                           opts.disable_response_store ? std::chrono::milliseconds(0) : opts.response_history_ttl) {
        if (!opts.token.empty()) {
            token_digest = sha256_digest(opts.token);
            has_token_digest = true;
        }
        parse_gate.max_active = std::clamp<std::size_t>(opts.max_connections / 4, 4, 16);
        parse_gate.max_bytes = std::max<std::size_t>(opts.max_body_bytes * 4, 16u << 20);
        ResidencyConfig residency_cfg;
        residency_cfg.idle_ttl = opts.model_idle_ttl;
        residency_cfg.max_resident = opts.max_resident_models;
        residency_cfg.max_resident_vram_bytes = opts.max_resident_vram_bytes;
        residency_cfg.max_resident_ram_bytes = opts.max_resident_ram_bytes;
        residency = std::make_shared<ModelResidency>(
            residency_cfg,
            [this](const std::string& id) { return load_served_model(id); },
            [this](Eviction& ev) { on_model_evicted(ev); },
            [this](const std::string& id, const std::shared_ptr<Model>& model,
                   const ModelResourceFootprint& reserved) { return observe_model_footprint(id, model, reserved); });
    }

    ServerOptions opts;
    std::array<std::uint8_t, 32> token_digest{};
    bool has_token_digest = false;
    ParseGate parse_gate;
    // Access-log and diagnostic lines on their way to `opts.log`, which is
    // only ever called on the queue's logger thread (never on a request or
    // accept thread). Declared right after `opts` (it is built from them) and
    // before everything else, so it is destroyed last and anything that still
    // logs while the other members go away finds it alive. Mutable: the
    // logging helpers are const and the queue synchronizes itself.
    mutable LogQueue log_queue;
    std::atomic<State> state{State::starting};

    Socket listener;
    // Spare descriptor for answering connections at EMFILE (accept thread
    // only after start; acquired before that thread exists).
    ReserveDescriptor reserve;
    std::uint16_t bound_port = 0;
    std::string url;
    bool loopback = true;
    bool synthetic = false;

    std::shared_ptr<LiveTelemetryHub> hub;
    std::string instance_id;
    std::string node_id;
    std::chrono::steady_clock::time_point started_at;

    mutable std::mutex engine_mu;
    std::unique_ptr<Engine> engine;
    // Scheduler/KV health block, refreshed at most once a second so polling
    // never rescans the KV block table. Guarded by engine_mu.
    SchedulerHealth sched_health_cache;
    std::chrono::steady_clock::time_point sched_health_at{};
    bool sched_health_valid = false;
    std::shared_ptr<Backend> backend;
    // Served models: registered during start(), loaded eagerly (default) or
    // on first use, pinned by in-flight requests, optionally evicted when
    // idle (docs/SERVER.md "Model residency").
    std::shared_ptr<ModelResidency> residency;

    // Dynamic KV pool capacity tracked against remaining resident VRAM budget (Wave-15G).
    mutable std::mutex kv_cap_mu;
#if defined(SONDER_HAS_SCHEDULER)
    scheduler::DynamicKvCapacity dynamic_kv_capacity{0, 16};
    scheduler::KvGeometry kv_cap_geometry{};
    bool kv_cap_geometry_valid = false;
#endif
    DynamicKvCapacitySnapshot kv_cap_snap{};

    // Backend probe cache (health must stay cheap: it never does backend I/O).
    BackendProbeRefresher probe;

    std::atomic<bool> stopping{false};   // listener closing; idle reads end
    std::atomic<bool> hard_stop{false};  // abort writes and streams
    std::thread accept_thread;
    std::atomic<bool> started{false};

    // Startup steps (bind, backend construction, each model load) run one at
    // a time. stop() sets cancel_start and waits for the step in progress
    // (bounded by the backend's own timeouts); start() checks cancel_start
    // before every step. Engine and backend locks are never held across
    // backend I/O, so health keeps answering "starting" meanwhile.
    std::mutex startup_mu;
    std::condition_variable startup_cv;
    bool cancel_start = false;
    bool in_step = false;

    std::mutex conns_mu;
    std::vector<std::pair<std::thread, std::shared_ptr<ConnFlags>>> conns;
    std::atomic<std::size_t> active{0};
    std::atomic<std::uint64_t> http_requests_total{0};
    std::atomic<std::uint64_t> http_requests_2xx{0};
    std::atomic<std::uint64_t> http_requests_4xx{0};
    std::atomic<std::uint64_t> http_requests_5xx{0};
    std::atomic<std::uint64_t> http_requests_other{0};

    std::mutex inflight_mu;
    std::condition_variable inflight_cv;
    std::set<std::shared_ptr<Session>> inflight;
    PriorityAdmission admission;
    ResponseHistoryStore response_history;
    mutable CompiledGrammarCache grammar_cache;

    std::once_flag stop_once;
    std::mutex stopped_mu;
    std::condition_variable stopped_cv;
    bool stopped = false;

    // Accept-thread-only bounded drainer for rejected (503) sockets so
    // lingering closes never block accept_loop under unauthenticated bursts.
    static constexpr std::size_t kMaxPendingRejects = 64;
    std::deque<PendingOverloadReject> pending_rejects;

    // ------------------------------------------------------------- logging

    void log_line(std::string line) const {
        if (opts.log) {
            (void)log_queue.push(std::move(line));
        }
    }

    void stop_log_queue() {
        (void)log_queue.stop(std::max(opts.shutdown_grace, std::chrono::milliseconds(100)));
    }

    void log_message(const char* level, const std::string& message) const {
        log_line(format_log_message(opts.log_format, level, message));
    }

    void access_log(const Exchange& ex) const { log_line(format_access_log(opts.log_format, ex)); }

    void record_http_response(int status) noexcept {
        if (status <= 0) {
            return;
        }
        http_requests_total.fetch_add(1, std::memory_order_relaxed);
        if (status >= 200 && status < 300) {
            http_requests_2xx.fetch_add(1, std::memory_order_relaxed);
        } else if (status >= 400 && status < 500) {
            http_requests_4xx.fetch_add(1, std::memory_order_relaxed);
        } else if (status >= 500 && status < 600) {
            http_requests_5xx.fetch_add(1, std::memory_order_relaxed);
        } else {
            http_requests_other.fetch_add(1, std::memory_order_relaxed);
        }
    }

    // ------------------------------------------------------------ writing

    bool write_raw(Exchange& ex, std::string_view data) const {
        return send_raw(ex, data, opts.write_stall_timeout, hard_stop);
    }

    void write_text(Exchange& ex, int status, const std::string& content_type, const std::string& body,
                    const Headers& extra = {}) const {
        if (stopping.load()) ex.keep_alive = false;
        send_response(ex, status, content_type, body, opts.write_stall_timeout, hard_stop, extra);
    }

    void write_json(Exchange& ex, int status, const json::Object& body, const Headers& extra = {}) const {
        if (stopping.load()) ex.keep_alive = false;
        send_json(ex, status, body, opts.write_stall_timeout, hard_stop, extra);
    }

    void write_error(Exchange& ex, const ApiError& error, Headers extra = {}) const {
        if (stopping.load()) ex.keep_alive = false;
        send_error(ex, error, opts.write_stall_timeout, hard_stop, std::move(extra));
    }

    // ------------------------------------------------------ model residency

    // Loads a served model on the engine (residency loader; no lock held).
    Result<std::shared_ptr<Model>> load_served_model(const std::string& id) {
        Engine* e = nullptr;
        std::string backend_name;
        {
            std::lock_guard<std::mutex> lock(engine_mu);
            e = engine.get();
            if (backend) {
                backend_name = backend->name();
            }
        }
        if (e == nullptr || backend_name.empty()) {
            return Status(ErrorCode::unavailable, "the engine is not running");
        }
        // A lazy load that would start after stop() began only delays the
        // shutdown: refuse it (503 not_ready, safe to retry elsewhere).
        if (stopping.load()) {
            return Status(ErrorCode::unavailable, "sonder-inference is draining");
        }
        // Every load goes through here: eager, lazy and after an eviction.
        auto loaded = e->load_model(backend_name, make_model_load_options(opts, id));
        if (!loaded.ok()) {
            return loaded;
        }
        const bool has_budget = opts.max_resident_vram_bytes > 0 || opts.max_resident_ram_bytes > 0;
        if (has_budget && loaded.value() && loaded.value()->descriptor().size_bytes == 0u) {
            const ModelProfileBinding* binding = find_profile_binding(opts, id);
            const bool estimated_empty = (binding == nullptr) || binding->estimated_footprint.empty();
            if (estimated_empty) {
                const bool partial_gpu =
                    detail::is_partial_gpu_offload(loaded.value()->backend_model().offload_summary());
                const auto bfp = loaded.value()->backend_model().observed_footprint();
                if (partial_gpu || !bfp || (bfp->ram_weights_bytes == 0u && bfp->vram_weights_bytes == 0u)) {
                    const std::string model_instance = loaded.value()->instance_id();
                    loaded.value().reset();
                    (void)e->unload_model(model_instance);
                    return Status(ErrorCode::invalid_state,
                                  "cannot admit model '" + id +
                                      "' under active RAM/VRAM budget: weight footprint unknown (size_bytes=0)");
                }
            }
        }
        return loaded;
    }

    // Reconciles a freshly loaded model's pre-load byte reservation against
    // backend runtime GPU memory observations and model descriptor metadata.
    std::optional<ModelResourceFootprint> observe_model_footprint(const std::string& id,
                                                                  const std::shared_ptr<Model>& model,
                                                                  const ModelResourceFootprint& reserved) {
        (void)id;
        ModelResourceFootprint observed = reserved;
        if (model) {
            if (const auto bfp = model->backend_model().observed_footprint()) {
                observed.vram.weights_bytes = std::max(observed.vram.weights_bytes, bfp->vram_weights_bytes);
                observed.vram.kv_cache_bytes = std::max(observed.vram.kv_cache_bytes, bfp->vram_kv_cache_bytes);
                observed.vram.workspace_bytes = std::max(observed.vram.workspace_bytes, bfp->vram_workspace_bytes);
                observed.ram.weights_bytes = std::max(observed.ram.weights_bytes, bfp->ram_weights_bytes);
                observed.ram.kv_cache_bytes = std::max(observed.ram.kv_cache_bytes, bfp->ram_kv_cache_bytes);
                observed.ram.workspace_bytes = std::max(observed.ram.workspace_bytes, bfp->ram_workspace_bytes);
            }
            const bool partial_gpu = detail::is_partial_gpu_offload(model->backend_model().offload_summary());
            if (partial_gpu && model->descriptor().size_bytes > 0) {
                // Wave-15K SI-RAM-01: partial offload must never leave host RAM weights at 0.
                if (observed.ram.weights_bytes == 0) {
                    observed.ram.weights_bytes = model->descriptor().size_bytes;
                }
                if (observed.vram.weights_bytes == 0) {
                    observed.vram.weights_bytes = model->descriptor().size_bytes;
                }
            } else if (!partial_gpu && observed.vram.weights_bytes == 0 && observed.ram.weights_bytes == 0 &&
                       model->descriptor().size_bytes > 0) {
                if (model->device_id().rfind("gpu:", 0) == 0) {
                    observed.vram.weights_bytes = model->descriptor().size_bytes;
                } else {
                    observed.ram.weights_bytes = model->descriptor().size_bytes;
                }
            }
        }
        std::shared_ptr<Backend> b;
        {
            std::lock_guard<std::mutex> lock(engine_mu);
            b = backend;
        }
        if (b) {
            if (const auto runtime = b->runtime_status()) {
                if (runtime->gpu_memory.status == "ok" && runtime->gpu_memory.dedicated_bytes > 0) {
                    const std::uint64_t other_vram = residency ? residency->totals().resident_vram_bytes : 0;
                    if (runtime->gpu_memory.dedicated_bytes > other_vram) {
                        const std::uint64_t observed_delta = runtime->gpu_memory.dedicated_bytes - other_vram;
                        const std::uint64_t est_vram = observed.vram_bytes();
                        if (est_vram == 0) {
                            observed.vram.weights_bytes = observed_delta;
                        } else if (observed_delta > est_vram) {
                            const std::uint64_t extra = observed_delta - est_vram;
                            const std::uint64_t max_u64 = std::numeric_limits<std::uint64_t>::max();
                            observed.vram.workspace_bytes =
                                observed.vram.workspace_bytes > max_u64 - extra
                                    ? max_u64
                                    : observed.vram.workspace_bytes + extra;
                        }
                    }
                }
            }
        }
        return observed;
    }

    static bool is_terminal_sse_frame(std::string_view data) noexcept {
        return detail::is_terminal_sse_frame(data);
    }

    struct ReconcileGuard {
        Impl* self = nullptr;
        std::string id;
        std::shared_ptr<Model> model;
        bool done = false;
        void finish() {
            if (!done && self && model && !id.empty()) {
                done = true;
                self->reconcile_runtime_footprint(id, model);
            }
        }
        ~ReconcileGuard() noexcept {
            try {
                finish();
            } catch (...) {
            }
        }
    };

    void refresh_dynamic_kv_capacity() {
#if defined(SONDER_HAS_SCHEDULER)
        if (opts.max_resident_vram_bytes == 0 || !residency) {
            return;
        }
        // Strict lock order: kv_cap_mu -> residency->mu_ (residency never touches kv_cap_mu).
        // Serializes totals() read + update_from_vram_budget() + kv_cap_snap publish atomically.
        std::lock_guard<std::mutex> lk(kv_cap_mu);
        const ResidencyTotals t = residency->totals();
        const std::uint64_t remaining =
            opts.max_resident_vram_bytes > t.resident_vram_bytes
                ? (opts.max_resident_vram_bytes - t.resident_vram_bytes)
                : 0u;
        if (!kv_cap_geometry_valid) {
            kv_cap_geometry.kv_layers = 32;
            kv_cap_geometry.kv_heads = 8;
            kv_cap_geometry.head_dim_k = 128;
            kv_cap_geometry.block_size_tokens = 16;
            kv_cap_geometry.k_format = scheduler::KvQuantFormat::f16;
            kv_cap_geometry.v_format = scheduler::KvQuantFormat::f16;
            kv_cap_geometry_valid = true;
        }
        // A configured byte count is exact, including odd values. Do not floor it
        // through a fabricated f16 K+V geometry.
        if (opts.kv_bytes_per_token && *opts.kv_bytes_per_token > 0) {
            const std::uint64_t blocks = detail::compute_exact_kv_blocks(
                remaining, *opts.kv_bytes_per_token, dynamic_kv_capacity.block_size_tokens());
            dynamic_kv_capacity.set_total_blocks(blocks);
        } else {
            dynamic_kv_capacity.update_from_vram_budget(remaining, kv_cap_geometry);
        }
        std::uint64_t observed_used_blocks = dynamic_kv_capacity.used_blocks();
        if (engine_ptr() && engine_ptr()->scheduling_active()) {
            const KvUsage u = engine_ptr()->kv_usage();
            if (u.total_blocks >= u.free_blocks) {
                observed_used_blocks = u.total_blocks - u.free_blocks;
            }
        }
        kv_cap_snap.configured = true;
        kv_cap_snap.budget_bytes = remaining;
        kv_cap_snap.block_size_tokens = dynamic_kv_capacity.block_size_tokens();
        kv_cap_snap.total_blocks = dynamic_kv_capacity.total_blocks();
        kv_cap_snap.used_blocks = observed_used_blocks;
        kv_cap_snap.free_blocks = kv_cap_snap.total_blocks > observed_used_blocks
                                      ? (kv_cap_snap.total_blocks - observed_used_blocks)
                                      : 0u;
        kv_cap_snap.over_budget_blocks = observed_used_blocks > kv_cap_snap.total_blocks
                                             ? (observed_used_blocks - kv_cap_snap.total_blocks)
                                             : 0u;
        kv_cap_snap.resize_count = dynamic_kv_capacity.resize_count();
#endif
    }

    void reconcile_runtime_footprint(const std::string& id, const std::shared_ptr<Model>& model) {
        if (!residency || !model) {
            return;
        }
        const auto observed = observe_model_footprint(id, model, ModelResourceFootprint{});
        if (!observed || observed->empty()) {
            refresh_dynamic_kv_capacity();
            return;
        }
        bool changed = false;
        for (const auto& s : residency->snapshot()) {
            if (s.id == id && s.state == ResidencyState::resident) {
                changed = (s.observed_footprint.vram_bytes() != observed->vram_bytes()) ||
                          (s.observed_footprint.ram_bytes() != observed->ram_bytes());
                break;
            }
        }
        if (changed) {
            (void)residency->reconcile_footprint(id, *observed);
        }
        refresh_dynamic_kv_capacity();
    }

    // Residency evictor: `model.evicted`, then the engine's `model.unload`.
    void on_model_evicted(Eviction& ev) {
        if (!ev.model) {
            return;
        }
        const std::string model_instance = ev.model->instance_id();
        const std::string device_id = ev.model->device_id();
        ev.model.reset();
        Engine* e = engine_ptr();
        if (e == nullptr) {
            return;
        }
        TelemetryContext ctx = e->engine_context();
        ctx.model_instance_id = model_instance;
        if (!device_id.empty()) {
            ctx.device_id = device_id;
        }
        e->telemetry().emit("model.evicted", ctx,
                            json::Object{{"backend", ev.backend},
                                         {"model", ev.id},
                                         {"reason", std::string(ev.reason)},
                                         {"idle_ms", ev.idle_ms},
                                         {"freed_vram_bytes", ev.freed_footprint.vram_bytes()},
                                         {"freed_ram_bytes", ev.freed_footprint.ram_bytes()},
                                         {"eviction_cost", ev.eviction_cost}},
                            TelemetryLevel::metrics);
        (void)e->unload_model(model_instance);
        refresh_dynamic_kv_capacity();
        log_message("info", "unloaded model '" + ev.id + "' (" + ev.reason + ")");
    }

    // ------------------------------------------------------------ routes

    bool backend_has_capability(Capability cap) {
        std::lock_guard<std::mutex> lock(engine_mu);
        return backend && backend->capabilities().has(cap);
    }

    static ApiError not_ready_error(State s) {
        return make_error(503, "not_ready",
                          std::string("sonder-inference is ") + state_name(s) +
                              "; nothing was executed, the request is safe to send elsewhere");
    }

    // X-Sonder-Local-Only against a remote provider (ollama_cloud): refused
    // here, before residency resolution, because acquiring a model that is
    // not resident (lazy residency, or evicted) loads it, and a remote model
    // load is itself authenticated network I/O. Nothing is sent.
    bool refuse_local_only_remote(Exchange& ex, const Correlation& corr) {
        if (!corr.local_only) {
            return false;
        }
        std::string name;
        {
            std::lock_guard<std::mutex> lock(engine_mu);
            if (!backend) {
                return false;
            }
            name = backend->name();
        }
        if (name != kRemoteProviderBackend) {
            return false;
        }
        write_error(ex, make_error(400, "invalid_request",
                                   "backend '" + name +
                                       "' is a remote provider and the request is local-only (X-Sonder-Local-Only); "
                                       "nothing was sent to the provider",
                                   "X-Sonder-Local-Only"));
        return true;
    }

    bool require_ready(Exchange& ex) {
        const State s = state.load();
        if (s == State::ready) {
            return true;
        }
        write_error(ex, not_ready_error(s));
        return false;
    }

    void fail_inference_request(Exchange& ex, std::string_view kind, const ApiError& err,
                                const Correlation& corr = {},
                                std::optional<RequestPriority> job_prio = std::nullopt,
                                std::string_view resolved_model = {},
                                std::string_view requested_model = {},
                                const std::shared_ptr<Model>& loaded_model = nullptr,
                                const std::shared_ptr<Session>& session = nullptr) {
        if (Engine* e = engine_ptr()) {
            TelemetryContext ctx = session ? session->telemetry_context(ex.request_id) : e->engine_context();
            ctx.request_id = ex.request_id;
            if (!session) {
                if (loaded_model) {
                    ctx.model_instance_id = loaded_model->instance_id();
                    ctx.device_id = loaded_model->device_id();
                    ctx.synthetic_work = is_synthetic_backend(loaded_model->backend_name());
                } else {
                    ctx.synthetic_work = synthetic;
                }
            }
            emit_pre_execution_failure(e->telemetry(), std::move(ctx), kind, err.code, corr, job_prio,
                                       resolved_model, requested_model);
        }
        write_error(ex, err);
    }

    std::optional<ModelResidency::Pin> acquire_inference_model(
        Exchange& ex, std::string_view kind, const std::string& served_id, const Correlation& corr,
        std::optional<RequestPriority> job_prio, std::string_view requested_model,
        std::optional<std::uint64_t> job_deadline_ms) {
        const auto eff_deadline_ms = corr.deadline_ms ? corr.deadline_ms : job_deadline_ms;
        std::optional<ModelResidency::Clock::time_point> deadline;
        if (eff_deadline_ms.has_value()) {
            deadline = ex.started + std::chrono::milliseconds(static_cast<std::int64_t>(*eff_deadline_ms));
        }
        bool peer_closed = false;
        auto pinned = residency->acquire(served_id, deadline, [&] {
            if (stopping.load() || hard_stop.load()) {
                return true;
            }
            if (peer_gone(ex.sock)) {
                peer_closed = true;
                return true;
            }
            return false;
        });
        if (pinned.ok()) {
            return std::move(pinned).value();
        }
        if (peer_closed) {
            ex.status = 499;
            if (Engine* e = engine_ptr()) {
                TelemetryContext ctx = e->engine_context();
                ctx.request_id = ex.request_id;
                ctx.synthetic_work = synthetic;
                emit_pre_execution_failure(e->telemetry(), std::move(ctx), kind, "client_disconnected", corr, job_prio,
                                           served_id, requested_model, /*cancelled=*/true);
            }
            return std::nullopt;
        }
        if (pinned.status().code() == ErrorCode::timeout) {
            fail_inference_request(
                ex, kind,
                make_error(504, "deadline_exceeded",
                           "request deadline expired while acquiring model '" + served_id + "'; nothing was executed"),
                corr, job_prio, served_id, requested_model);
            return std::nullopt;
        }
        fail_inference_request(ex, kind, load_failure_error(served_id, pinned.status()), corr, job_prio, served_id,
                               requested_model);
        return std::nullopt;
    }

    std::optional<ModelResidency::Pin> acquire_utility_model(Exchange& ex, const std::string& served_id,
                                                             const Correlation& corr) {
        std::optional<ModelResidency::Clock::time_point> deadline;
        if (corr.deadline_ms.has_value()) {
            deadline = ex.started + std::chrono::milliseconds(static_cast<std::int64_t>(*corr.deadline_ms));
        }
        bool peer_closed = false;
        auto pinned = residency->acquire(served_id, deadline, [&] {
            if (stopping.load() || hard_stop.load()) {
                return true;
            }
            if (peer_gone(ex.sock)) {
                peer_closed = true;
                return true;
            }
            return false;
        });
        if (pinned.ok()) {
            return std::move(pinned).value();
        }
        if (peer_closed) {
            ex.status = 499;
            return std::nullopt;
        }
        if (pinned.status().code() == ErrorCode::timeout) {
            write_error(ex, make_error(504, "deadline_exceeded",
                                       "request deadline expired while acquiring model '" + served_id +
                                           "'; nothing was executed"));
            return std::nullopt;
        }
        write_error(ex, load_failure_error(served_id, pinned.status()));
        return std::nullopt;
    }

    // include_inflight is true only for /metrics; /v1/sonder/health never reads
    // HttpMetricsSnapshot::inflight_requests, so it skips taking inflight_mu.
    HealthSnapshot collect_health_snapshot(bool include_inflight) {
        const State s = state.load();
        bool available = false;
        std::string version;
        probe.status(available, version);
        std::shared_ptr<Backend> b;
        std::uint64_t emitted = 0;
        std::uint64_t dropped = 0;
        SchedulerHealth sched;
        {
            // Lock order: engine_mu, then the runtime's mu_ (inside the
            // engine calls). The runtime never calls back into the server.
            std::lock_guard<std::mutex> lock(engine_mu);
            b = backend;
            if (engine) {
                emitted = engine->telemetry().emitted_events();
                dropped = engine->telemetry().dropped_events();
                const auto now = std::chrono::steady_clock::now();
                if (!sched_health_valid || now - sched_health_at >= std::chrono::seconds(1)) {
                    SchedulerHealth fresh;
                    fresh.active = engine->scheduling_active();
                    if (fresh.active) {
                        fresh.kv = engine->kv_usage();
                        fresh.counters = engine->scheduler_counters();
                    }
                    sched_health_cache = std::move(fresh);
                    sched_health_at = now;
                    sched_health_valid = true;
                }
                sched = sched_health_cache;
            }
        }
        std::uint64_t inflight_count = 0;
        if (include_inflight) {
            std::lock_guard<std::mutex> lock(inflight_mu);
            inflight_count = static_cast<std::uint64_t>(inflight.size());
        }
        const HttpMetricsSnapshot http_metrics{
            static_cast<std::uint64_t>(active.load(std::memory_order_relaxed)),
            inflight_count,
            http_requests_total.load(std::memory_order_relaxed),
            http_requests_2xx.load(std::memory_order_relaxed),
            http_requests_4xx.load(std::memory_order_relaxed),
            http_requests_5xx.load(std::memory_order_relaxed),
            http_requests_other.load(std::memory_order_relaxed)};
        DynamicKvCapacitySnapshot kv_cap;
        {
            std::lock_guard<std::mutex> lk(kv_cap_mu);
            kv_cap = kv_cap_snap;
        }
        return HealthSnapshot{
            opts, s, available, std::move(version), std::move(b), *residency, hub->stats(), emitted, dropped,
            admission.queued(), log_queue.stats(), instance_id, node_id, started_at, synthetic,
            grammar_cache.stats(), std::move(sched), http_metrics, kv_cap};
    }

    void handle_health(Exchange& ex) {
        const HealthSnapshot snapshot = collect_health_snapshot(false);
        write_json(ex, snapshot.state == State::ready ? 200 : 503, build_health_body(snapshot));
    }

    void handle_metrics(Exchange& ex) {
        const HealthSnapshot snapshot = collect_health_snapshot(true);
        write_text(ex, 200, "text/plain; version=0.0.4; charset=utf-8", build_metrics_body(snapshot));
    }

    void handle_models(Exchange& ex) {
        if (!require_ready(ex)) {
            return;
        }
        std::shared_ptr<Backend> b;
        {
            std::lock_guard<std::mutex> lock(engine_mu);
            b = backend;
        }
        write_json(ex, 200, build_models_body(opts, *residency, b, synthetic));
    }

    void handle_identity(Exchange& ex, const RequestHead& head) {
        if (!require_ready(ex)) {
            return;
        }
        std::string wanted = "default";
        if (!head.query.empty()) {
            if (const auto m = query_param(head.query, "model")) {
                const bool has_non_space =
                    std::any_of(m->begin(), m->end(), [](unsigned char ch) { return !std::isspace(ch); });
                if (has_non_space) {
                    wanted = *m;
                }
            }
        }
        const auto served_id = residency->resolve(wanted);
        if (!served_id) {
            write_error(ex, make_error(404, "model_not_found", "model '" + wanted + "' is not served", "model"));
            return;
        }
        bool available = false;
        std::string version;
        probe.status(available, version);
        std::shared_ptr<Backend> b;
        {
            std::lock_guard<std::mutex> lock(engine_mu);
            b = backend;
        }
        const std::optional<std::string> probed = available ? std::optional<std::string>(version) : std::nullopt;
        json::Object doc = build_identity_body(opts, *residency, *served_id, synthetic, probed, b);
        const std::optional<BackendRuntimeStatus> rt_status =
            (b && b->name() == "llamacpp") ? b->runtime_status() : std::nullopt;
        const bool has_rt_tpl = rt_status.has_value() && rt_status->diagnostics.has_value() &&
                                rt_status->diagnostics->find("chat_template") != nullptr;
        if (has_rt_tpl) {
            const std::shared_ptr<Model> resident = residency->resident_model(*served_id);
            std::string backend_name;
            std::optional<ModelDescriptor> last_desc;
            const ModelDescriptor* descriptor = nullptr;
            if (resident != nullptr) {
                backend_name = resident->backend_name();
                descriptor = &resident->descriptor();
            } else {
                for (const auto& m : residency->snapshot()) {
                    if (m.id == *served_id) {
                        backend_name = m.backend;
                    }
                }
                last_desc = residency->last_descriptor(*served_id);
                if (last_desc.has_value()) {
                    descriptor = &*last_desc;
                }
            }
            if (backend_name == "llamacpp" && descriptor != nullptr) {
                std::string load_name = *served_id;
                if (const ModelProfileBinding* binding = find_profile_binding(opts, *served_id);
                    binding != nullptr && !binding->load_name.empty()) {
                    load_name = binding->load_name;
                }
                std::string gguf_path;
                const std::filesystem::path direct = path_from_utf8(load_name);
                std::error_code direct_ec;
                if (const auto st = std::filesystem::status(direct, direct_ec);
                    !direct_ec && std::filesystem::is_regular_file(st)) {
                    gguf_path = load_name;
                } else if (!direct.is_absolute()) {
                    for (const std::string& dir : opts.backend.model_dirs) {
                        if (dir.empty()) continue;
                        const std::filesystem::path cand = path_from_utf8(dir) / direct;
                        std::error_code dir_ec;
                        if (const auto cst = std::filesystem::status(cand, dir_ec);
                            !dir_ec && std::filesystem::is_regular_file(cst)) {
                            gguf_path = path_to_utf8(cand);
                            break;
                        }
                    }
                }
                if (!gguf_path.empty()) {
                    std::string prev_hw;
                    if (const json::Value* bi = doc.find("backend_identity"); bi != nullptr && bi->is_object()) {
                        if (const json::Value* hw = bi->find("hardware"); hw != nullptr && hw->is_string()) {
                            prev_hw = hw->as_string();
                        }
                    }
                    IdentityResult eff = gguf_backend_identity_with_template(
                        backend_name, *served_id, gguf_path, descriptor->context_length, probed, nullptr,
                        std::string(), rt_status);
                    if (!prev_hw.empty() && eff.backend_identity.is_object()) {
                        json::Object bi_obj = eff.backend_identity.as_object();
                        bi_obj.set("hardware", prev_hw);
                        eff.backend_identity = std::move(bi_obj);
                    }
                    doc.set("backend_identity", std::move(eff.backend_identity));
                    doc.set("reason", eff.reason ? json::Value(*eff.reason) : json::Value(nullptr));
                }
            }
        }
        write_json(ex, 200, doc);
    }

    void handle_node(Exchange& ex) {
        if (!require_ready(ex)) {
            return;
        }
        bool available = false;
        std::string version;
        probe.status(available, version);
        std::shared_ptr<Backend> b;
        {
            std::lock_guard<std::mutex> lock(engine_mu);
            b = backend;
        }
        const NodeSnapshot snapshot{opts,       available,   std::move(version), std::move(b),
                                    *residency, instance_id, node_id,            synthetic};
        write_json(ex, 200, build_node_body(snapshot));
    }

    void handle_plan(Exchange& ex, const std::string& body) {
        std::variant<PlanHttpRequest, ApiError> parsed = make_error(500, "internal_error", "uninitialized");
        {
            const auto parse_timeout = std::min(opts.read_timeout, std::chrono::milliseconds(2000));
            auto parse_guard = parse_gate.acquire(body.size(), parse_timeout);
            if (!parse_guard) {
                if (!require_ready(ex)) {
                    return;
                }
                ApiError e = make_error(503, "overloaded", "request parser concurrency limit reached; retry later");
                e.retry_after = 1;
                write_error(ex, e);
                return;
            }
            parsed = parse_plan_request(body);
        }
        if (auto* e = std::get_if<ApiError>(&parsed)) {
            write_error(ex, *e);
            return;
        }
        if (!require_ready(ex)) {
            return;
        }
        auto planned = execute_plan_request(opts, std::get<PlanHttpRequest>(parsed));
        if (auto* e = std::get_if<ApiError>(&planned)) {
            write_error(ex, *e);
            return;
        }
        write_json(ex, 200, std::get<json::Object>(planned));
    }

    static bool is_canonical_kv_prefix_revoke_json(std::string_view raw) noexcept {
        constexpr std::size_t kMaxBytes = 512u;
        constexpr std::string_view kPrefix = "{\"minimum_generation\":";
        constexpr std::string_view kMid1 = ",\"principal_sha256\":\"";
        constexpr std::string_view kMid2 = "\",\"schema\":\"sonder.runtime.kv_prefix_revoke/1\",\"scope_sha256\":\"";
        constexpr std::string_view kSuffix = "\"}";
        if (raw.empty() || raw.size() > kMaxBytes) return false;
        auto take = [&](std::string_view lit) noexcept -> bool {
            if (raw.size() < lit.size() || raw.substr(0, lit.size()) != lit) return false;
            raw.remove_prefix(lit.size());
            return true;
        };
        auto take_hex64 = [&]() noexcept -> bool {
            if (raw.size() < 64u) return false;
            for (std::size_t i = 0; i < 64u; ++i) {
                const char c = raw[i];
                if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
            }
            raw.remove_prefix(64u);
            return true;
        };
        if (!take(kPrefix)) return false;
        if (raw.empty() || raw[0] < '1' || raw[0] > '9') return false;
        std::uint64_t gen = 0;
        constexpr std::uint64_t kMaxInt = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
        while (!raw.empty() && raw[0] >= '0' && raw[0] <= '9') {
            const auto d = static_cast<std::uint64_t>(raw[0] - '0');
            if (gen > (kMaxInt - d) / 10u) return false;
            gen = gen * 10u + d;
            raw.remove_prefix(1);
        }
        return gen >= 1u && take(kMid1) && take_hex64() && take(kMid2) && take_hex64() &&
               take(kSuffix) && raw.empty();
    }

    void handle_kv_prefix_revoke(Exchange& ex, const std::string& body) {
        {
            const auto parse_timeout = std::min(opts.read_timeout, std::chrono::milliseconds(2000));
            auto parse_guard = parse_gate.acquire(body.size(), parse_timeout);
            if (!parse_guard) {
                if (!require_ready(ex)) {
                    return;
                }
                ApiError e = make_error(503, "overloaded", "request parser concurrency limit reached; retry later");
                e.retry_after = 1;
                write_error(ex, e);
                return;
            }
            if (!is_canonical_kv_prefix_revoke_json(body)) {
                write_error(ex, make_error(400, "invalid_request",
                                           "invalid canonical sonder.runtime.kv_prefix_revoke/1 payload"));
                return;
            }
        }
        if (!require_ready(ex)) {
            return;
        }
        Engine* e = engine_ptr();
        if (e == nullptr) {
            write_error(ex, not_ready_error(state.load()));
            return;
        }
        bool any_revoked = false;
        for (const std::string& bname : e->backend_names()) {
            auto backend_ptr = e->find_backend(bname);
            if (!backend_ptr) continue;
            auto res = backend_ptr->revoke_kv_prefix_hint_json(body);
            if (!res.ok()) {
                if (res.status().code() == ErrorCode::invalid_argument) {
                    write_error(ex, make_error(400, "invalid_request", res.status().message()));
                    return;
                }
                if (res.status().code() == ErrorCode::unsupported) {
                    continue;
                }
                write_error(ex, make_error(500, "internal_error", res.status().message()));
                return;
            }
            if (res.value()) {
                any_revoked = true;
            }
        }
        write_json(ex, 200, json::Object{{"ok", true}, {"revoked", any_revoked}});
    }

    static bool is_lower_hex64(std::string_view s) noexcept {
        if (s.size() != 64u) return false;
        for (const char c : s) {
            if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
        }
        return true;
    }

    static bool is_printable_ascii_bounded(std::string_view s, std::size_t max_len) noexcept {
        if (s.size() > max_len) return false;
        for (const char ch : s) {
            const auto c = static_cast<unsigned char>(ch);
            if (c < 0x20u || c > 0x7Eu) return false;
        }
        return true;
    }

    static std::optional<std::string> validate_kv_prefix_inspect_json(std::string_view body) {
        if (body.empty() || body.size() > kKvPrefixInspectMaxBodyBytes) {
            return std::string("invalid kv_prefix_inspect request size");
        }
        const auto parsed = json::parse(body, json::ParseLimits{/*max_depth=*/4, /*max_values=*/32,
                                                                /*reject_duplicate_keys=*/true});
        if (!parsed.ok() || !parsed.value().is_object()) {
            return std::string("invalid sonder.runtime.kv_prefix_inspect/1 JSON payload");
        }
        bool has_schema = false;
        bool has_principal = false;
        bool has_scope = false;
        for (const auto& [k, v] : parsed.value().as_object()) {
            if (k == "schema") {
                if (!v.is_string() || v.as_string() != "sonder.runtime.kv_prefix_inspect/1") {
                    return std::string("invalid schema for kv_prefix_inspect");
                }
                has_schema = true;
            } else if (k == "principal_sha256") {
                if (!v.is_string() || !is_lower_hex64(v.as_string())) {
                    return std::string("principal_sha256 must be 64 lowercase hex");
                }
                has_principal = true;
            } else if (k == "scope_sha256") {
                if (!v.is_string() || !is_lower_hex64(v.as_string())) {
                    return std::string("scope_sha256 must be 64 lowercase hex");
                }
                has_scope = true;
            } else if (k == "model_id" || k == "tokenizer" || k == "chat_template") {
                if (!v.is_string() || !is_printable_ascii_bounded(v.as_string(), 128u)) {
                    return k + " must be printable ASCII <= 128 chars";
                }
            } else {
                return "unknown key in kv_prefix_inspect payload: " + k;
            }
        }
        if (!has_schema || !has_principal || !has_scope) {
            return std::string("kv_prefix_inspect requires schema, principal_sha256, and scope_sha256");
        }
        return std::nullopt;
    }

    static std::optional<std::string> validate_w2_repack_plan_json(std::string_view body) {
        if (body.empty() || body.size() > kW2RepackPlanMaxBodyBytes) {
            return std::string("invalid w2_repack_plan request size");
        }
        const auto parsed = json::parse(body, json::ParseLimits{/*max_depth=*/4, /*max_values=*/32,
                                                                /*reject_duplicate_keys=*/true});
        if (!parsed.ok() || !parsed.value().is_object()) {
            return std::string("invalid sonder.runtime.w2_repack_plan_request/1 JSON payload");
        }
        bool has_schema = false;
        bool has_format = false;
        bool has_blocks = false;
        bool has_training = false;
        for (const auto& [k, v] : parsed.value().as_object()) {
            if (k == "schema") {
                if (!v.is_string() || v.as_string() != "sonder.runtime.w2_repack_plan_request/1") {
                    return std::string("invalid schema for w2_repack_plan");
                }
                has_schema = true;
            } else if (k == "format") {
                if (!v.is_string() || (v.as_string() != "pq2_0" && v.as_string() != "q4_0")) {
                    return std::string("format must be pq2_0 or q4_0");
                }
                has_format = true;
            } else if (k == "blocks") {
                if (!v.is_integer()) {
                    return std::string("blocks must be an integer");
                }
                const auto opt = v.try_as_int();
                if (!opt.has_value() || *opt < 0 || *opt > 16777216) {
                    return std::string("blocks must be in [0, 16777216]");
                }
                has_blocks = true;
            } else if (k == "training_active") {
                if (!v.is_bool()) {
                    return std::string("training_active must be a boolean");
                }
                has_training = true;
            } else if (k == "igpu_available") {
                if (!v.is_bool()) {
                    return std::string("igpu_available must be a boolean");
                }
            } else if (k == "ccd1_us_per_group") {
                if (!v.is_number()) {
                    return std::string("ccd1_us_per_group must be a number");
                }
                double d = 0.0;
                if (v.is_integer()) {
                    const auto opt = v.try_as_int();
                    if (!opt.has_value()) {
                        return std::string("ccd1_us_per_group out of range");
                    }
                    d = static_cast<double>(*opt);
                } else {
                    d = v.as_double();
                }
                if (!std::isfinite(d) || !(d > 0.0) || d > 1000.0) {
                    return std::string("ccd1_us_per_group must be finite in (0.0, 1000.0]");
                }
            } else {
                return "unknown key in w2_repack_plan payload: " + k;
            }
        }
        if (!has_schema || !has_format || !has_blocks || !has_training) {
            return std::string("w2_repack_plan requires schema, format, blocks, and training_active");
        }
        return std::nullopt;
    }

    void handle_kv_prefix_inspect(Exchange& ex, const std::string& body) {
        {
            const auto parse_timeout = std::min(opts.read_timeout, std::chrono::milliseconds(2000));
            auto parse_guard = parse_gate.acquire(body.size(), parse_timeout);
            if (!parse_guard) {
                if (!require_ready(ex)) {
                    return;
                }
                ApiError e = make_error(503, "overloaded", "request parser concurrency limit reached; retry later");
                e.retry_after = 1;
                write_error(ex, e);
                return;
            }
            if (auto err = validate_kv_prefix_inspect_json(body); err.has_value()) {
                write_error(ex, make_error(400, "invalid_request", *err));
                return;
            }
        }
        if (!require_ready(ex)) {
            return;
        }
        Engine* e = engine_ptr();
        if (e == nullptr) {
            write_error(ex, not_ready_error(state.load()));
            return;
        }
        std::string fallback_json;
        for (const std::string& bname : e->backend_names()) {
            auto backend_ptr = e->find_backend(bname);
            if (!backend_ptr) continue;
            auto res = backend_ptr->inspect_kv_prefix_hint_json(body);
            if (!res.ok()) {
                if (res.status().code() == ErrorCode::invalid_argument) {
                    write_error(ex, make_error(400, "invalid_request", res.status().message()));
                    return;
                }
                if (res.status().code() == ErrorCode::unsupported) {
                    continue;
                }
                write_error(ex, make_error(500, "internal_error", res.status().message()));
                return;
            }
            const auto parsed_receipt = json::parse(res.value());
            if (parsed_receipt.ok() && parsed_receipt.value().is_object()) {
                const json::Value* found_val = parsed_receipt.value().find("found");
                if (found_val != nullptr && found_val->is_bool() && found_val->as_bool()) {
                    write_text(ex, 200, "application/json", res.value());
                    return;
                }
            }
            if (fallback_json.empty()) {
                fallback_json = res.value();
            }
        }
        if (!fallback_json.empty()) {
            write_text(ex, 200, "application/json", fallback_json);
            return;
        }
        write_json(ex, 200,
                   json::Object{
                       {"ok", true},
                       {"schema", "sonder.inference.kv_prefix_inspect_receipt/1"},
                       {"found", false},
                       {"payload_bytes", std::uint64_t{0}},
                       {"dft_state_blob_bytes", std::uint64_t{0}},
                       {"mtp_pending_h_len", std::uint64_t{0}},
                       {"token_count", std::uint64_t{0}},
                       {"reuse_count", std::uint64_t{0}},
                       {"soft_lease_active", false},
                       {"pin_count", std::uint64_t{0}},
                       {"pinned_entries", std::uint64_t{0}},
                   });
    }

    void handle_w2_repack_plan(Exchange& ex, const std::string& body) {
        {
            const auto parse_timeout = std::min(opts.read_timeout, std::chrono::milliseconds(2000));
            auto parse_guard = parse_gate.acquire(body.size(), parse_timeout);
            if (!parse_guard) {
                if (!require_ready(ex)) {
                    return;
                }
                ApiError e = make_error(503, "overloaded", "request parser concurrency limit reached; retry later");
                e.retry_after = 1;
                write_error(ex, e);
                return;
            }
            if (auto err = validate_w2_repack_plan_json(body); err.has_value()) {
                write_error(ex, make_error(400, "invalid_request", *err));
                return;
            }
        }
        if (!require_ready(ex)) {
            return;
        }
        Engine* e = engine_ptr();
        if (e == nullptr) {
            write_error(ex, not_ready_error(state.load()));
            return;
        }
        for (const std::string& bname : e->backend_names()) {
            auto backend_ptr = e->find_backend(bname);
            if (!backend_ptr) continue;
            auto res = backend_ptr->plan_w2_repack_tier_json(body);
            if (!res.ok()) {
                if (res.status().code() == ErrorCode::invalid_argument) {
                    write_error(ex, make_error(400, "invalid_request", res.status().message()));
                    return;
                }
                if (res.status().code() == ErrorCode::unsupported) {
                    continue;
                }
                write_error(ex, make_error(500, "internal_error", res.status().message()));
                return;
            }
            write_text(ex, 200, "application/json", res.value());
            return;
        }
        write_error(ex, make_error(501, "not_implemented", "w2_repack_plan unsupported by active backends"));
    }

    void handle_chat(Exchange& ex, const RequestHead& head, const std::string& body,
                     ChatProtocol protocol = ChatProtocol::openai) {
        ex.request_id = make_id("req");
        auto corr_v = parse_correlation(head);
        if (auto* e = std::get_if<ApiError>(&corr_v)) {
            fail_inference_request(ex, "chat", *e);
            return;
        }
        const Correlation corr = std::get<Correlation>(corr_v);
        std::variant<ChatJob, ApiError> job_v = make_error(500, "internal_error", "uninitialized");
        {
            const auto parse_timeout = std::min(opts.read_timeout, std::chrono::milliseconds(2000));
            auto parse_guard = parse_gate.acquire(body.size(), parse_timeout);
            if (!parse_guard) {
                if (const State s = state.load(); s != State::ready) {
                    fail_inference_request(ex, "chat", not_ready_error(s), corr);
                    return;
                }
                ApiError e = make_error(503, "overloaded", "request parser concurrency limit reached; retry later");
                e.retry_after = 1;
                fail_inference_request(ex, "chat", e, corr);
                return;
            }
            job_v = protocol == ChatProtocol::anthropic
                        ? parse_messages_request(body)
                        : parse_chat_request_with_mode(body, StructuredParseMode::defer_grammar_compile);
        }
        if (auto* e = std::get_if<ApiError>(&job_v)) {
            fail_inference_request(ex, "chat", *e, corr);
            return;
        }
        ChatJob job = std::move(std::get<ChatJob>(job_v));
        if (const State s = state.load(); s != State::ready) {
            fail_inference_request(ex, "chat", not_ready_error(s), corr, job.priority_class, job.model, job.model);
            return;
        }
        if (refuse_local_only_remote(ex, corr)) {
            return;
        }
        const auto served_id = residency->resolve(job.model);
        if (!served_id) {
            fail_inference_request(
                ex, "chat", make_error(404, "model_not_found", "model '" + job.model + "' is not served", "model"),
                corr, job.priority_class, job.model, job.model);
            return;
        }
        // Pins the model for the whole request (never evicted meanwhile);
        // loads it first when it is not resident (lazy residency, or evicted
        // after its idle TTL). Released after the response, when the session
        // (declared later, destroyed earlier) is gone.
        auto pinned =
            acquire_inference_model(ex, "chat", *served_id, corr, job.priority_class, job.model, job.deadline_ms);
        if (!pinned) {
            return;
        }
        const ModelResidency::Pin pin = std::move(*pinned);
        ReconcileGuard reconcile_guard{this, pin.id(), pin.model()};
        if ((job.response_format_type.has_value() || !job.grammar.empty()) &&
            !backend_has_capability(Capability::structured_output)) {
            fail_inference_request(
                ex, "chat",
                make_error(400, "unsupported_parameter",
                           "backend '" + pin.backend() + "' does not support structured output / grammar constraints",
                           job.response_format_type ? "response_format" : "grammar"),
                corr, job.priority_class, pin.id(), job.model, pin.model());
            return;
        }
        if (job.sampling.logprobs && !backend_has_capability(Capability::logprobs)) {
            fail_inference_request(
                ex, "chat",
                make_error(400, "unsupported_parameter",
                           "backend '" + pin.backend() + "' does not support logprobs", "logprobs"),
                corr, job.priority_class, pin.id(), job.model, pin.model());
            return;
        }
        const bool has_media = has_chat_media(job.messages);
        if (has_media && !backend_has_capability(Capability::multimodal)) {
            fail_inference_request(
                ex, "chat",
                make_error(400, "unsupported_parameter",
                           "backend '" + pin.backend() + "' does not support multimodal image inputs", "messages"),
                corr, job.priority_class, pin.id(), job.model, pin.model());
            return;
        }
        const ModelDescriptor* desc_ptr = pin.model() ? &pin.model()->descriptor() : nullptr;
        const std::string tokenizer_id = build_tokenizer_identity_key(pin.backend(), pin.id(), desc_ptr);
        if (auto err = prepare_chat_grammar(job, tokenizer_id,
                                            backend_has_capability(Capability::structured_output),
                                            backend_has_capability(Capability::tool_calling),
                                            pin.backend(), &grammar_cache)) {
            fail_inference_request(ex, "chat", *err, corr, job.priority_class, pin.id(), job.model, pin.model());
            return;
        }
        // Launch profile defaults fill only the fields the request left unset
        // (both chat protocols; "default" resolves to the served id first).
        if (const ModelProfileBinding* binding = find_profile_binding(opts, *served_id)) {
            apply_sampling_defaults(binding->sampling_defaults, job.sampling);
        }

        SessionOptions so;
        so.sampling = job.sampling;
        so.run_id = corr.run_id;
        so.agent_id = corr.agent_id;
        so.task_id = corr.task_id;
        so.workload = corr.workload;
        so.priority = corr.priority;
        std::shared_ptr<Session> session;
        {
            std::lock_guard<std::mutex> lock(engine_mu);
            if (!engine) {
                write_error(ex, make_error(503, "not_ready", "sonder-inference is draining"));
                return;
            }
            auto created = engine->create_session(pin.model(), so);
            if (!created.ok()) {
                const ApiError err = map_session_failure(created.status(), false);
                TelemetryContext ctx = engine->engine_context();
                ctx.request_id = ex.request_id;
                ctx.model_instance_id = pin.model()->instance_id();
                ctx.device_id = pin.model()->device_id();
                ctx.synthetic_work = is_synthetic_backend(pin.model()->backend_name());
                emit_pre_execution_failure(engine->telemetry(), std::move(ctx), "chat", err.code, corr,
                                           job.priority_class, pin.id(), job.model);
                write_error(ex, err);
                return;
            }
            session = created.value();
        }
        {
            std::lock_guard<std::mutex> lock(inflight_mu);
            if (state.load() != State::ready) {
                const ApiError err = make_error(
                    503, "not_ready",
                    "sonder-inference is draining; nothing was executed, the request is safe to send elsewhere");
                fail_inference_request(ex, "chat", err, corr, job.priority_class, pin.id(), job.model, pin.model(),
                                       session);
                session->close();
                return;
            }
            inflight.insert(session);
        }

        ChatExchange exchange{
            opts, ex.sock, ex.request_id, ex.status, synthetic,
            ex.started, admission, hard_stop, engine_ptr()->telemetry(),
            [&] {
                {
                    std::lock_guard<std::mutex> lock(inflight_mu);
                    inflight.erase(session);
                }
                inflight_cv.notify_all();
            },
            [&](std::string_view data) {
                if (is_terminal_sse_frame(data)) {
                    reconcile_guard.finish();
                }
                return write_raw(ex, data);
            },
            [&] {
                ex.status = 200;
                ex.keep_alive = false;
                Headers h = base_headers(ex, "text/event-stream; charset=utf-8");
                h.emplace_back("X-Accel-Buffering", "no");
                return write_raw(ex, format_head(200, h));
            },
            [&](int status, const json::Object& doc) {
                reconcile_guard.finish();
                write_json(ex, status, doc);
            },
            [&](const ApiError& error) {
                reconcile_guard.finish();
                write_error(ex, error);
            },
            [&] { log_message("warning", "cannot start a request thread; chat request refused (503)"); }};
        execute_chat(exchange, job, corr, pin.id(), pin.backend(), session, protocol,
                     backend_has_capability(Capability::tool_calling), &grammar_cache, tokenizer_id,
                     backend_has_capability(Capability::structured_output));
    }

    void handle_responses(Exchange& ex, const RequestHead& head, const std::string& body) {
        ex.request_id = make_id("req");
        auto corr_v = parse_correlation(head);
        if (auto* e = std::get_if<ApiError>(&corr_v)) {
            fail_inference_request(ex, "chat", *e);
            return;
        }
        const Correlation corr = std::get<Correlation>(corr_v);
        std::variant<ResponsesJob, ApiError> job_v = make_error(500, "internal_error", "uninitialized");
        {
            const auto parse_timeout = std::min(opts.read_timeout, std::chrono::milliseconds(2000));
            auto parse_guard = parse_gate.acquire(body.size(), parse_timeout);
            if (!parse_guard) {
                if (const State s = state.load(); s != State::ready) {
                    fail_inference_request(ex, "chat", not_ready_error(s), corr);
                    return;
                }
                ApiError e = make_error(503, "overloaded", "request parser concurrency limit reached; retry later");
                e.retry_after = 1;
                fail_inference_request(ex, "chat", e, corr);
                return;
            }
            job_v = parse_responses_request_with_mode(body, StructuredParseMode::defer_grammar_compile);
        }
        if (auto* e = std::get_if<ApiError>(&job_v)) {
            fail_inference_request(ex, "chat", *e, corr);
            return;
        }
        ResponsesJob job = std::move(std::get<ResponsesJob>(job_v));
        if (const State s = state.load(); s != State::ready) {
            fail_inference_request(ex, "chat", not_ready_error(s), corr, job.priority_class, job.model, job.model);
            return;
        }
        if (refuse_local_only_remote(ex, corr)) {
            return;
        }
        const auto served_id = residency->resolve(job.model);
        if (!served_id) {
            fail_inference_request(
                ex, "chat", make_error(404, "model_not_found", "model '" + job.model + "' is not served", "model"),
                corr, job.priority_class, job.model, job.model);
            return;
        }
        auto pinned =
            acquire_inference_model(ex, "chat", *served_id, corr, job.priority_class, job.model, job.deadline_ms);
        if (!pinned) {
            return;
        }
        const ModelResidency::Pin pin = std::move(*pinned);
        ReconcileGuard reconcile_guard{this, pin.id(), pin.model()};
        if ((job.response_format_type.has_value() || !job.grammar.empty()) &&
            !backend_has_capability(Capability::structured_output)) {
            fail_inference_request(
                ex, "chat",
                make_error(400, "unsupported_parameter",
                           "backend '" + pin.backend() + "' does not support structured output / grammar constraints",
                           "text.format"),
                corr, job.priority_class, pin.id(), job.model, pin.model());
            return;
        }
        if (job.sampling.logprobs && !backend_has_capability(Capability::logprobs)) {
            fail_inference_request(
                ex, "chat",
                make_error(400, "unsupported_parameter",
                           "backend '" + pin.backend() + "' does not support logprobs", "logprobs"),
                corr, job.priority_class, pin.id(), job.model, pin.model());
            return;
        }
        const bool has_media = has_chat_media(job.input_messages);
        if (has_media && !backend_has_capability(Capability::multimodal)) {
            fail_inference_request(
                ex, "chat",
                make_error(400, "unsupported_parameter",
                           "backend '" + pin.backend() + "' does not support multimodal image inputs", "input"),
                corr, job.priority_class, pin.id(), job.model, pin.model());
            return;
        }
        const ModelDescriptor* desc_ptr = pin.model() ? &pin.model()->descriptor() : nullptr;
        const std::string tokenizer_id = build_tokenizer_identity_key(pin.backend(), pin.id(), desc_ptr);
        if (auto err = prepare_responses_grammar(job, tokenizer_id,
                                                 backend_has_capability(Capability::structured_output),
                                                 backend_has_capability(Capability::tool_calling),
                                                 pin.backend(), &grammar_cache)) {
            fail_inference_request(ex, "chat", *err, corr, job.priority_class, pin.id(), job.model, pin.model());
            return;
        }
        if (const ModelProfileBinding* binding = find_profile_binding(opts, *served_id)) {
            apply_sampling_defaults(binding->sampling_defaults, job.sampling);
        }

        SessionOptions so;
        so.sampling = job.sampling;
        so.run_id = corr.run_id;
        so.agent_id = corr.agent_id;
        so.task_id = corr.task_id;
        so.workload = corr.workload;
        so.priority = corr.priority;
        std::shared_ptr<Session> session;
        {
            std::lock_guard<std::mutex> lock(engine_mu);
            if (!engine) {
                write_error(ex, make_error(503, "not_ready", "sonder-inference is draining"));
                return;
            }
            auto created = engine->create_session(pin.model(), so);
            if (!created.ok()) {
                const ApiError err = map_session_failure(created.status(), false);
                TelemetryContext ctx = engine->engine_context();
                ctx.request_id = ex.request_id;
                ctx.model_instance_id = pin.model()->instance_id();
                ctx.device_id = pin.model()->device_id();
                ctx.synthetic_work = is_synthetic_backend(pin.model()->backend_name());
                emit_pre_execution_failure(engine->telemetry(), std::move(ctx), "chat", err.code, corr,
                                           job.priority_class, pin.id(), job.model);
                write_error(ex, err);
                return;
            }
            session = created.value();
        }
        {
            std::lock_guard<std::mutex> lock(inflight_mu);
            if (state.load() != State::ready) {
                const ApiError err = make_error(
                    503, "not_ready",
                    "sonder-inference is draining; nothing was executed, the request is safe to send elsewhere");
                fail_inference_request(ex, "chat", err, corr, job.priority_class, pin.id(), job.model, pin.model(),
                                       session);
                session->close();
                return;
            }
            inflight.insert(session);
        }

        ChatExchange exchange{
            opts, ex.sock, ex.request_id, ex.status, synthetic,
            ex.started, admission, hard_stop, engine_ptr()->telemetry(),
            [&] {
                {
                    std::lock_guard<std::mutex> lock(inflight_mu);
                    inflight.erase(session);
                }
                inflight_cv.notify_all();
            },
            [&](std::string_view data) {
                if (is_terminal_sse_frame(data)) {
                    reconcile_guard.finish();
                }
                return write_raw(ex, data);
            },
            [&] {
                ex.status = 200;
                ex.keep_alive = false;
                Headers h = base_headers(ex, "text/event-stream; charset=utf-8");
                h.emplace_back("X-Accel-Buffering", "no");
                return write_raw(ex, format_head(200, h));
            },
            [&](int status, const json::Object& doc) {
                reconcile_guard.finish();
                write_json(ex, status, doc);
            },
            [&](const ApiError& error) {
                reconcile_guard.finish();
                write_error(ex, error);
            },
            [&] { log_message("warning", "cannot start a request thread; responses request refused (503)"); }};
        const std::string caller_scope = derive_responses_caller_scope(head, corr);
        execute_responses(exchange, job, corr, pin.id(), pin.backend(), session, response_history,
                          backend_has_capability(Capability::tool_calling),
                          backend_has_capability(Capability::multimodal), caller_scope, &grammar_cache,
                          tokenizer_id, backend_has_capability(Capability::structured_output));
    }

    void handle_completions(Exchange& ex, const RequestHead& head, const std::string& body, bool infill = false) {
        ex.request_id = make_id("req");
        auto corr_v = parse_correlation(head);
        if (auto* e = std::get_if<ApiError>(&corr_v)) {
            fail_inference_request(ex, "generate", *e);
            return;
        }
        const Correlation corr = std::get<Correlation>(corr_v);
        std::variant<CompletionJob, ApiError> job_v = make_error(500, "internal_error", "uninitialized");
        {
            const auto parse_timeout = std::min(opts.read_timeout, std::chrono::milliseconds(2000));
            auto parse_guard = parse_gate.acquire(body.size(), parse_timeout);
            if (!parse_guard) {
                if (const State s = state.load(); s != State::ready) {
                    fail_inference_request(ex, "generate", not_ready_error(s), corr);
                    return;
                }
                ApiError e = make_error(503, "overloaded", "request parser concurrency limit reached; retry later");
                e.retry_after = 1;
                fail_inference_request(ex, "generate", e, corr);
                return;
            }
            job_v = infill ? parse_infill_request(body) : parse_completion_request(body);
        }
        if (auto* e = std::get_if<ApiError>(&job_v)) {
            fail_inference_request(ex, "generate", *e, corr);
            return;
        }
        CompletionJob job = std::move(std::get<CompletionJob>(job_v));
        if (const State s = state.load(); s != State::ready) {
            fail_inference_request(ex, "generate", not_ready_error(s), corr, job.priority_class, job.model, job.model);
            return;
        }
        if (refuse_local_only_remote(ex, corr)) {
            return;
        }
        const auto served_id = residency->resolve(job.model);
        if (!served_id) {
            fail_inference_request(
                ex, "generate", make_error(404, "model_not_found", "model '" + job.model + "' is not served", "model"),
                corr, job.priority_class, job.model, job.model);
            return;
        }
        auto pinned =
            acquire_inference_model(ex, "generate", *served_id, corr, job.priority_class, job.model, job.deadline_ms);
        if (!pinned) {
            return;
        }
        const ModelResidency::Pin pin = std::move(*pinned);
        ReconcileGuard reconcile_guard{this, pin.id(), pin.model()};
        if (job.fim) {
            // Fill-in-the-middle is assembled by token id inside the backend (llamacpp only; the
            // mock does not advertise Capability::fim). Other backends (llamaserver, ollama, ollama_cloud, remote)
            // refuse with a clear 400, as does a model whose vocabulary has no FIM tokens.
            const char* fim_param = job.infill ? "input_suffix" : "suffix";
            if (!backend_has_capability(Capability::fim)) {
                fail_inference_request(
                    ex, "generate",
                    make_error(400, "unsupported_parameter",
                               "backend '" + pin.backend() + "' does not support fill-in-the-middle", fim_param),
                    corr, job.priority_class, pin.id(), job.model, pin.model());
                return;
            }
            if (!pin.model()->descriptor().fim) {
                fail_inference_request(
                    ex, "generate",
                    make_error(400, "unsupported_parameter", "model has no FIM tokens", fim_param), corr,
                    job.priority_class, pin.id(), job.model, pin.model());
                return;
            }
        }
        if (!job.grammar.empty() && !backend_has_capability(Capability::structured_output)) {
            fail_inference_request(
                ex, "generate",
                make_error(400, "unsupported_parameter",
                           "backend '" + pin.backend() + "' does not support grammar constraints", "grammar"),
                corr, job.priority_class, pin.id(), job.model, pin.model());
            return;
        }
        if (job.sampling.logprobs && !backend_has_capability(Capability::logprobs)) {
            fail_inference_request(
                ex, "generate",
                make_error(400, "unsupported_parameter",
                           "backend '" + pin.backend() + "' does not support logprobs", "logprobs"),
                corr, job.priority_class, pin.id(), job.model, pin.model());
            return;
        }
        if (const ModelProfileBinding* binding = find_profile_binding(opts, *served_id)) {
            apply_sampling_defaults(binding->sampling_defaults, job.sampling);
        }

        SessionOptions so;
        so.sampling = job.sampling;
        so.run_id = corr.run_id;
        so.agent_id = corr.agent_id;
        so.task_id = corr.task_id;
        so.workload = corr.workload;
        so.priority = corr.priority;
        std::shared_ptr<Session> session;
        {
            std::lock_guard<std::mutex> lock(engine_mu);
            if (!engine) {
                write_error(ex, make_error(503, "not_ready", "sonder-inference is draining"));
                return;
            }
            auto created = engine->create_session(pin.model(), so);
            if (!created.ok()) {
                const ApiError err = map_session_failure(created.status(), false);
                TelemetryContext ctx = engine->engine_context();
                ctx.request_id = ex.request_id;
                ctx.model_instance_id = pin.model()->instance_id();
                ctx.device_id = pin.model()->device_id();
                ctx.synthetic_work = is_synthetic_backend(pin.model()->backend_name());
                emit_pre_execution_failure(engine->telemetry(), std::move(ctx), "generate", err.code, corr,
                                           job.priority_class, pin.id(), job.model);
                write_error(ex, err);
                return;
            }
            session = created.value();
        }
        {
            std::lock_guard<std::mutex> lock(inflight_mu);
            if (state.load() != State::ready) {
                const ApiError err = make_error(
                    503, "not_ready",
                    "sonder-inference is draining; nothing was executed, the request is safe to send elsewhere");
                fail_inference_request(ex, "generate", err, corr, job.priority_class, pin.id(), job.model, pin.model(),
                                       session);
                session->close();
                return;
            }
            inflight.insert(session);
        }

        Headers completion_extra_headers;
        if (!job.infill && !job.fim.has_value() && has_raw_fim_tags_in_completion_prompt(job.prompt)) {
            completion_extra_headers.emplace_back("X-Sonder-Warning", kRawFimPromptWarningHeader);
        }

        ChatExchange exchange{
            opts, ex.sock, ex.request_id, ex.status, synthetic,
            ex.started, admission, hard_stop, engine_ptr()->telemetry(),
            [&] {
                {
                    std::lock_guard<std::mutex> lock(inflight_mu);
                    inflight.erase(session);
                }
                inflight_cv.notify_all();
            },
            [&](std::string_view data) {
                if (is_terminal_sse_frame(data)) {
                    reconcile_guard.finish();
                }
                return write_raw(ex, data);
            },
            [&] {
                ex.status = 200;
                ex.keep_alive = false;
                Headers h = base_headers(ex, "text/event-stream; charset=utf-8");
                h.emplace_back("X-Accel-Buffering", "no");
                for (const auto& kv : completion_extra_headers) {
                    h.push_back(kv);
                }
                return write_raw(ex, format_head(200, h));
            },
            [&](int status, const json::Object& doc) {
                reconcile_guard.finish();
                write_json(ex, status, doc, completion_extra_headers);
            },
            [&](const ApiError& error) {
                reconcile_guard.finish();
                write_error(ex, error);
            },
            [&] { log_message("warning", "cannot start a request thread; completion request refused (503)"); }};
        execute_completion(exchange, job, corr, pin.id(), pin.backend(), session);
    }

    void handle_embeddings(Exchange& ex, const RequestHead& head, const std::string& body) {
        ex.request_id = make_id("req");
        auto corr_v = parse_correlation(head);
        if (auto* e = std::get_if<ApiError>(&corr_v)) {
            fail_inference_request(ex, "embed", *e);
            return;
        }
        const Correlation corr = std::get<Correlation>(corr_v);
        std::variant<EmbedJob, ApiError> job_v = make_error(500, "internal_error", "uninitialized");
        {
            const auto parse_timeout = std::min(opts.read_timeout, std::chrono::milliseconds(2000));
            auto parse_guard = parse_gate.acquire(body.size(), parse_timeout);
            if (!parse_guard) {
                if (const State s = state.load(); s != State::ready) {
                    fail_inference_request(ex, "embed", not_ready_error(s), corr);
                    return;
                }
                ApiError e = make_error(503, "overloaded", "request parser concurrency limit reached; retry later");
                e.retry_after = 1;
                fail_inference_request(ex, "embed", e, corr);
                return;
            }
            job_v = parse_embed_request(body);
        }
        if (auto* e = std::get_if<ApiError>(&job_v)) {
            fail_inference_request(ex, "embed", *e, corr);
            return;
        }
        const EmbedJob job = std::move(std::get<EmbedJob>(job_v));
        if (const State s = state.load(); s != State::ready) {
            fail_inference_request(ex, "embed", not_ready_error(s), corr, job.priority_class, job.model, job.model);
            return;
        }
        if (refuse_local_only_remote(ex, corr)) {
            return;
        }
        const auto served_id = residency->resolve(job.model);
        if (!served_id) {
            fail_inference_request(
                ex, "embed", make_error(404, "model_not_found", "model '" + job.model + "' is not served", "model"),
                corr, job.priority_class, job.model, job.model);
            return;
        }
        auto pinned =
            acquire_inference_model(ex, "embed", *served_id, corr, job.priority_class, job.model, job.deadline_ms);
        if (!pinned) {
            return;
        }
        const ModelResidency::Pin pin = std::move(*pinned);
        ReconcileGuard reconcile_guard{this, pin.id(), pin.model()};

        SessionOptions so;
        so.run_id = corr.run_id;
        so.agent_id = corr.agent_id;
        so.task_id = corr.task_id;
        so.workload = corr.workload;
        so.priority = corr.priority;
        std::shared_ptr<Session> session;
        {
            std::lock_guard<std::mutex> lock(engine_mu);
            if (!engine) {
                write_error(ex, make_error(503, "not_ready", "sonder-inference is draining"));
                return;
            }
            auto created = engine->create_session(pin.model(), so);
            if (!created.ok()) {
                const ApiError err = map_session_failure(created.status(), false);
                TelemetryContext ctx = engine->engine_context();
                ctx.request_id = ex.request_id;
                ctx.model_instance_id = pin.model()->instance_id();
                ctx.device_id = pin.model()->device_id();
                ctx.synthetic_work = is_synthetic_backend(pin.model()->backend_name());
                emit_pre_execution_failure(engine->telemetry(), std::move(ctx), "embed", err.code, corr,
                                           job.priority_class, pin.id(), job.model);
                write_error(ex, err);
                return;
            }
            session = created.value();
        }
        {
            std::lock_guard<std::mutex> lock(inflight_mu);
            if (state.load() != State::ready) {
                const ApiError err = make_error(
                    503, "not_ready",
                    "sonder-inference is draining; nothing was executed, the request is safe to send elsewhere");
                fail_inference_request(ex, "embed", err, corr, job.priority_class, pin.id(), job.model, pin.model(),
                                       session);
                session->close();
                return;
            }
            inflight.insert(session);
        }

        ChatExchange exchange{
            opts, ex.sock, ex.request_id, ex.status, synthetic,
            ex.started, admission, hard_stop, engine_ptr()->telemetry(),
            [&] {
                {
                    std::lock_guard<std::mutex> lock(inflight_mu);
                    inflight.erase(session);
                }
                inflight_cv.notify_all();
            },
            [&](std::string_view data) { return write_raw(ex, data); },
            [&] { return false; },
            [&](int status, const json::Object& doc) {
                reconcile_guard.finish();
                write_json(ex, status, doc);
            },
            [&](const ApiError& error) {
                reconcile_guard.finish();
                write_error(ex, error);
            },
            [&] { log_message("warning", "cannot start a request thread; embeddings request refused (503)"); }};
        execute_embeddings(exchange, job, corr, pin.id(), pin.backend(), session);
    }

    void handle_rerank(Exchange& ex, const RequestHead& head, const std::string& body) {
        ex.request_id = make_id("req");
        auto corr_v = parse_correlation(head);
        if (auto* e = std::get_if<ApiError>(&corr_v)) {
            fail_inference_request(ex, "rerank", *e);
            return;
        }
        const Correlation corr = std::get<Correlation>(corr_v);
        std::variant<RerankJob, ApiError> job_v = make_error(500, "internal_error", "uninitialized");
        {
            const auto parse_timeout = std::min(opts.read_timeout, std::chrono::milliseconds(2000));
            auto parse_guard = parse_gate.acquire(body.size(), parse_timeout);
            if (!parse_guard) {
                if (const State s = state.load(); s != State::ready) {
                    fail_inference_request(ex, "rerank", not_ready_error(s), corr);
                    return;
                }
                ApiError e = make_error(503, "overloaded", "request parser concurrency limit reached; retry later");
                e.retry_after = 1;
                fail_inference_request(ex, "rerank", e, corr);
                return;
            }
            job_v = parse_rerank_request(body);
        }
        if (auto* e = std::get_if<ApiError>(&job_v)) {
            fail_inference_request(ex, "rerank", *e, corr);
            return;
        }
        const RerankJob job = std::move(std::get<RerankJob>(job_v));
        if (const State s = state.load(); s != State::ready) {
            fail_inference_request(ex, "rerank", not_ready_error(s), corr, job.priority_class, job.model, job.model);
            return;
        }
        if (refuse_local_only_remote(ex, corr)) {
            return;
        }
        const auto served_id = residency->resolve(job.model);
        if (!served_id) {
            fail_inference_request(
                ex, "rerank", make_error(404, "model_not_found", "model '" + job.model + "' is not served", "model"),
                corr, job.priority_class, job.model, job.model);
            return;
        }
        auto pinned =
            acquire_inference_model(ex, "rerank", *served_id, corr, job.priority_class, job.model, job.deadline_ms);
        if (!pinned) {
            return;
        }
        const ModelResidency::Pin pin = std::move(*pinned);
        ReconcileGuard reconcile_guard{this, pin.id(), pin.model()};

        SessionOptions so;
        so.run_id = corr.run_id;
        so.agent_id = corr.agent_id;
        so.task_id = corr.task_id;
        so.workload = corr.workload;
        so.priority = corr.priority;
        std::shared_ptr<Session> session;
        {
            std::lock_guard<std::mutex> lock(engine_mu);
            if (!engine) {
                write_error(ex, make_error(503, "not_ready", "sonder-inference is draining"));
                return;
            }
            auto created = engine->create_session(pin.model(), so);
            if (!created.ok()) {
                const ApiError err = map_session_failure(created.status(), false);
                TelemetryContext ctx = engine->engine_context();
                ctx.request_id = ex.request_id;
                ctx.model_instance_id = pin.model()->instance_id();
                ctx.device_id = pin.model()->device_id();
                ctx.synthetic_work = is_synthetic_backend(pin.model()->backend_name());
                emit_pre_execution_failure(engine->telemetry(), std::move(ctx), "rerank", err.code, corr,
                                           job.priority_class, pin.id(), job.model);
                write_error(ex, err);
                return;
            }
            session = created.value();
        }
        {
            std::lock_guard<std::mutex> lock(inflight_mu);
            if (state.load() != State::ready) {
                const ApiError err = make_error(
                    503, "not_ready",
                    "sonder-inference is draining; nothing was executed, the request is safe to send elsewhere");
                fail_inference_request(ex, "rerank", err, corr, job.priority_class, pin.id(), job.model, pin.model(),
                                       session);
                session->close();
                return;
            }
            inflight.insert(session);
        }

        ChatExchange exchange{
            opts, ex.sock, ex.request_id, ex.status, synthetic,
            ex.started, admission, hard_stop, engine_ptr()->telemetry(),
            [&] {
                {
                    std::lock_guard<std::mutex> lock(inflight_mu);
                    inflight.erase(session);
                }
                inflight_cv.notify_all();
            },
            [&](std::string_view data) { return write_raw(ex, data); },
            [&] { return false; },
            [&](int status, const json::Object& doc) {
                reconcile_guard.finish();
                write_json(ex, status, doc);
            },
            [&](const ApiError& error) {
                reconcile_guard.finish();
                write_error(ex, error);
            },
            [&] { log_message("warning", "cannot start a request thread; rerank request refused (503)"); }};
        execute_rerank(exchange, job, corr, pin.id(), pin.backend(), session);
    }

    void handle_score(Exchange& ex, const RequestHead& head, const std::string& body) {
        ex.request_id = make_id("req");
        auto corr_v = parse_correlation(head);
        if (auto* e = std::get_if<ApiError>(&corr_v)) {
            fail_inference_request(ex, "score", *e);
            return;
        }
        const Correlation corr = std::get<Correlation>(corr_v);
        std::variant<ScoreJob, ApiError> job_v = make_error(500, "internal_error", "uninitialized");
        {
            const auto parse_timeout = std::min(opts.read_timeout, std::chrono::milliseconds(2000));
            auto parse_guard = parse_gate.acquire(body.size(), parse_timeout);
            if (!parse_guard) {
                if (const State s = state.load(); s != State::ready) {
                    fail_inference_request(ex, "score", not_ready_error(s), corr);
                    return;
                }
                ApiError e = make_error(503, "overloaded", "request parser concurrency limit reached; retry later");
                e.retry_after = 1;
                fail_inference_request(ex, "score", e, corr);
                return;
            }
            job_v = parse_score_request(body);
        }
        if (auto* e = std::get_if<ApiError>(&job_v)) {
            fail_inference_request(ex, "score", *e, corr);
            return;
        }
        const ScoreJob job = std::move(std::get<ScoreJob>(job_v));
        if (const State s = state.load(); s != State::ready) {
            fail_inference_request(ex, "score", not_ready_error(s), corr, job.priority_class, job.model, job.model);
            return;
        }
        if (refuse_local_only_remote(ex, corr)) {
            return;
        }
        const auto served_id = residency->resolve(job.model);
        if (!served_id) {
            fail_inference_request(
                ex, "score", make_error(404, "model_not_found", "model '" + job.model + "' is not served", "model"),
                corr, job.priority_class, job.model, job.model);
            return;
        }
        auto pinned =
            acquire_inference_model(ex, "score", *served_id, corr, job.priority_class, job.model, job.deadline_ms);
        if (!pinned) {
            return;
        }
        const ModelResidency::Pin pin = std::move(*pinned);
        ReconcileGuard reconcile_guard{this, pin.id(), pin.model()};

        SessionOptions so;
        so.run_id = corr.run_id;
        so.agent_id = corr.agent_id;
        so.task_id = corr.task_id;
        so.workload = corr.workload;
        so.priority = corr.priority;
        std::shared_ptr<Session> session;
        {
            std::lock_guard<std::mutex> lock(engine_mu);
            if (!engine) {
                write_error(ex, make_error(503, "not_ready", "sonder-inference is draining"));
                return;
            }
            auto created = engine->create_session(pin.model(), so);
            if (!created.ok()) {
                const ApiError err = map_session_failure(created.status(), false);
                TelemetryContext ctx = engine->engine_context();
                ctx.request_id = ex.request_id;
                ctx.model_instance_id = pin.model()->instance_id();
                ctx.device_id = pin.model()->device_id();
                ctx.synthetic_work = is_synthetic_backend(pin.model()->backend_name());
                emit_pre_execution_failure(engine->telemetry(), std::move(ctx), "score", err.code, corr,
                                           job.priority_class, pin.id(), job.model);
                write_error(ex, err);
                return;
            }
            session = created.value();
        }
        {
            std::lock_guard<std::mutex> lock(inflight_mu);
            if (state.load() != State::ready) {
                const ApiError err = make_error(
                    503, "not_ready",
                    "sonder-inference is draining; nothing was executed, the request is safe to send elsewhere");
                fail_inference_request(ex, "score", err, corr, job.priority_class, pin.id(), job.model, pin.model(),
                                       session);
                session->close();
                return;
            }
            inflight.insert(session);
        }

        ChatExchange exchange{
            opts, ex.sock, ex.request_id, ex.status, synthetic,
            ex.started, admission, hard_stop, engine_ptr()->telemetry(),
            [&] {
                {
                    std::lock_guard<std::mutex> lock(inflight_mu);
                    inflight.erase(session);
                }
                inflight_cv.notify_all();
            },
            [&](std::string_view data) { return write_raw(ex, data); },
            [&] { return false; },
            [&](int status, const json::Object& doc) {
                reconcile_guard.finish();
                write_json(ex, status, doc);
            },
            [&](const ApiError& error) {
                reconcile_guard.finish();
                write_error(ex, error);
            },
            [&] { log_message("warning", "cannot start a request thread; score request refused (503)"); }};
        execute_score(exchange, job, corr, pin.id(), pin.backend(), session);
    }

    void handle_tokenize(Exchange& ex, const RequestHead& head, const std::string& body) {
        auto corr_v = parse_correlation(head);
        if (auto* e = std::get_if<ApiError>(&corr_v)) {
            write_error(ex, *e);
            return;
        }
        const Correlation corr = std::get<Correlation>(corr_v);
        std::variant<TokenizeJob, ApiError> job_v = make_error(500, "internal_error", "uninitialized");
        {
            const auto parse_timeout = std::min(opts.read_timeout, std::chrono::milliseconds(2000));
            auto parse_guard = parse_gate.acquire(body.size(), parse_timeout);
            if (!parse_guard) {
                if (!require_ready(ex)) {
                    return;
                }
                ApiError e = make_error(503, "overloaded", "request parser concurrency limit reached; retry later");
                e.retry_after = 1;
                write_error(ex, e);
                return;
            }
            job_v = parse_tokenize_request(body);
        }
        if (auto* e = std::get_if<ApiError>(&job_v)) {
            write_error(ex, *e);
            return;
        }
        const TokenizeJob job = std::move(std::get<TokenizeJob>(job_v));
        if (!require_ready(ex)) {
            return;
        }
        if (refuse_local_only_remote(ex, corr)) {
            return;
        }
        const auto served_id = residency->resolve(job.model);
        if (!served_id) {
            write_error(ex, make_error(404, "model_not_found", "model '" + job.model + "' is not served", "model"));
            return;
        }
        auto pinned = acquire_utility_model(ex, *served_id, corr);
        if (!pinned) {
            return;
        }
        const ModelResidency::Pin pin = std::move(*pinned);
        auto res = pin.model()->backend_model().tokenize(job.content);
        if (!res.ok()) {
            if (res.status().code() == ErrorCode::unsupported) {
                write_error(ex, make_error(501, "not_implemented", res.status().message()));
            } else {
                write_error(ex, map_session_failure(res.status(), false));
            }
            return;
        }
        json::Array toks;
        toks.reserve(res.value().size());
        for (const TokenId id : res.value()) {
            toks.emplace_back(static_cast<std::int64_t>(id));
        }
        json::Object meta{{"api_version", kApiVersion},
                          {"request_id", ex.request_id},
                          {"backend", pin.backend()},
                          {"synthetic", synthetic}};
        write_json(ex, 200,
                   json::Object{{"tokens", std::move(toks)},
                                {"count", static_cast<std::uint64_t>(res.value().size())},
                                {"model", pin.id()},
                                {"sonder", std::move(meta)}});
    }

    void handle_detokenize(Exchange& ex, const RequestHead& head, const std::string& body) {
        auto corr_v = parse_correlation(head);
        if (auto* e = std::get_if<ApiError>(&corr_v)) {
            write_error(ex, *e);
            return;
        }
        const Correlation corr = std::get<Correlation>(corr_v);
        std::variant<DetokenizeJob, ApiError> job_v = make_error(500, "internal_error", "uninitialized");
        {
            const auto parse_timeout = std::min(opts.read_timeout, std::chrono::milliseconds(2000));
            auto parse_guard = parse_gate.acquire(body.size(), parse_timeout);
            if (!parse_guard) {
                if (!require_ready(ex)) {
                    return;
                }
                ApiError e = make_error(503, "overloaded", "request parser concurrency limit reached; retry later");
                e.retry_after = 1;
                write_error(ex, e);
                return;
            }
            job_v = parse_detokenize_request(body);
        }
        if (auto* e = std::get_if<ApiError>(&job_v)) {
            write_error(ex, *e);
            return;
        }
        const DetokenizeJob job = std::move(std::get<DetokenizeJob>(job_v));
        if (!require_ready(ex)) {
            return;
        }
        if (refuse_local_only_remote(ex, corr)) {
            return;
        }
        const auto served_id = residency->resolve(job.model);
        if (!served_id) {
            write_error(ex, make_error(404, "model_not_found", "model '" + job.model + "' is not served", "model"));
            return;
        }
        auto pinned = acquire_utility_model(ex, *served_id, corr);
        if (!pinned) {
            return;
        }
        const ModelResidency::Pin pin = std::move(*pinned);
        auto res = pin.model()->backend_model().detokenize(job.tokens);
        if (!res.ok()) {
            if (res.status().code() == ErrorCode::unsupported) {
                write_error(ex, make_error(501, "not_implemented", res.status().message()));
            } else {
                write_error(ex, map_session_failure(res.status(), false));
            }
            return;
        }
        json::Object meta{{"api_version", kApiVersion},
                          {"request_id", ex.request_id},
                          {"backend", pin.backend()},
                          {"synthetic", synthetic}};
        write_json(ex, 200,
                   json::Object{{"content", std::move(res).value()}, {"model", pin.id()}, {"sonder", std::move(meta)}});
    }

    static bool is_safe_slot_filename(std::string_view name) noexcept {
        if (name.empty() || name.size() > 255u || name == "." || name == "..") {
            return false;
        }
        if (name.size() <= 5u || name.substr(name.size() - 5u) != ".slot") {
            return false;
        }
        if (name.back() == '.' || name.back() == ' ') {
            return false;
        }
        for (const char raw : name) {
            const auto ch = static_cast<unsigned char>(raw);
            if (ch < 0x20u || ch == 0x7Fu) return false;
            if (ch == '/' || ch == '\\' || ch == ':' || ch == '<' || ch == '>' ||
                ch == '"' || ch == '|' || ch == '?' || ch == '*') {
                return false;
            }
        }
        const std::size_t dot = name.find('.');
        std::string_view stem = (dot == std::string_view::npos) ? name : name.substr(0, dot);
        while (!stem.empty() && stem.back() == ' ') stem.remove_suffix(1);
        auto lower = [](char c) noexcept {
            return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
        };
        if (stem.size() == 3u) {
            const char c0 = lower(stem[0]), c1 = lower(stem[1]), c2 = lower(stem[2]);
            if ((c0 == 'c' && c1 == 'o' && c2 == 'n') || (c0 == 'p' && c1 == 'r' && c2 == 'n') ||
                (c0 == 'a' && c1 == 'u' && c2 == 'x') || (c0 == 'n' && c1 == 'u' && c2 == 'l')) {
                return false;
            }
        } else if (stem.size() == 4u || stem.size() == 5u) {
            const char c0 = lower(stem[0]), c1 = lower(stem[1]), c2 = lower(stem[2]);
            const bool com_lpt = (c0 == 'c' && c1 == 'o' && c2 == 'm') || (c0 == 'l' && c1 == 'p' && c2 == 't');
            if (com_lpt) {
                if (stem.size() == 4u && stem[3] >= '0' && stem[3] <= '9') {
                    return false;
                }
                if (stem.size() == 5u && static_cast<unsigned char>(stem[3]) == 0xC2u) {
                    const auto lo = static_cast<unsigned char>(stem[4]);
                    if (lo == 0xB2u || lo == 0xB3u || lo == 0xB9u) return false;
                }
            }
        }
        return true;
    }

    static bool parse_slot_action_query(std::string_view query, std::string& out_action) {
        out_action.clear();
        if (query.empty()) return false;
        // Strict: accept exactly one query parameter `action=save` or `action=restore`.
        if (query.find('&') != std::string_view::npos || query.find(';') != std::string_view::npos) {
            return false;
        }
        constexpr std::string_view kKey = "action=";
        if (query.size() <= kKey.size() || query.substr(0, kKey.size()) != kKey) {
            return false;
        }
        const auto decoded = url_decode(query.substr(kKey.size()));
        if (!decoded) return false;
        if (*decoded != "save" && *decoded != "restore") return false;
        out_action = *decoded;
        return true;
    }

    void handle_slot_action(Exchange& ex, const RequestHead& head, const std::string& body) {
        auto corr_v = parse_correlation(head);
        if (auto* e = std::get_if<ApiError>(&corr_v)) {
            write_error(ex, *e);
            return;
        }
        const Correlation corr = std::get<Correlation>(corr_v);
        if (opts.slot_save_path.empty()) {
            write_error(ex, make_error(403, "slot_persistence_disabled",
                                       "slot persistence is disabled; configure slot_save_path to enable POST /slots/{id}"));
            return;
        }
        std::int32_t slot_id = -1;
        if (!parse_slot_route_id(head.path, slot_id)) {
            write_error(ex, make_error(400, "invalid_request",
                                       "slot_id in path must be a non-negative integer (/slots/{id})"));
            return;
        }
        std::string action;
        if (!parse_slot_action_query(head.query, action)) {
            write_error(ex, make_error(400, "invalid_request",
                                       "query string must specify exactly action=save or action=restore"));
            return;
        }
        std::string filename;
        std::string model_req = "default";
        {
            const auto parse_timeout = std::min(opts.read_timeout, std::chrono::milliseconds(2000));
            auto parse_guard = parse_gate.acquire(body.size(), parse_timeout);
            if (!parse_guard) {
                if (!require_ready(ex)) return;
                ApiError e = make_error(503, "overloaded", "request parser concurrency limit reached; retry later");
                e.retry_after = 1;
                write_error(ex, e);
                return;
            }
            const auto parsed = json::parse(body);
            if (!parsed.ok() || !parsed.value().is_object()) {
                write_error(ex, make_error(400, "invalid_request", "request body must be a JSON object"));
                return;
            }
            const json::Object& obj = parsed.value().as_object();
            bool has_filename = false;
            for (const auto& kv : obj) {
                if (kv.first == "filename") {
                    if (!kv.second.is_string()) {
                        write_error(ex, make_error(400, "invalid_request", "'filename' must be a string", "filename"));
                        return;
                    }
                    filename = kv.second.as_string();
                    has_filename = true;
                } else if (kv.first == "model") {
                    if (!kv.second.is_string() || kv.second.as_string().empty()) {
                        write_error(ex, make_error(400, "invalid_request", "'model' must be a non-empty string", "model"));
                        return;
                    }
                    model_req = kv.second.as_string();
                } else {
                    write_error(ex, make_error(400, "invalid_request", "unknown field '" + kv.first + "'", kv.first));
                    return;
                }
            }
            if (!has_filename || !is_safe_slot_filename(filename)) {
                write_error(ex, make_error(400, "invalid_request",
                                           "'filename' must be a safe basename ending in '.slot'", "filename"));
                return;
            }
        }
        if (!require_ready(ex)) {
            return;
        }
        if (refuse_local_only_remote(ex, corr)) {
            return;
        }
        const auto served_id = residency->resolve(model_req);
        if (!served_id) {
            write_error(ex, make_error(404, "model_not_found", "model '" + model_req + "' is not served", "model"));
            return;
        }
        auto pinned = acquire_utility_model(ex, *served_id, corr);
        if (!pinned) {
            return;
        }
        const ModelResidency::Pin pin = std::move(*pinned);
        const Status st = (action == "save")
                              ? pin.model()->backend_model().save_slot(slot_id, opts.slot_save_path, filename)
                              : pin.model()->backend_model().restore_slot(slot_id, opts.slot_save_path, filename);
        if (!st.ok()) {
            const std::string& msg = st.message();
            switch (st.code()) {
                case ErrorCode::unsupported:
                    write_error(ex, make_error(403, "unsupported", msg));
                    return;
                case ErrorCode::not_found:
                    write_error(ex, make_error(404, "slot_file_not_found", msg));
                    return;
                case ErrorCode::invalid_argument:
                    if (msg.find("busy") != std::string::npos) {
                        write_error(ex, make_error(409, "slot_busy", msg));
                    } else {
                        write_error(ex, make_error(400, "invalid_request", msg));
                    }
                    return;
                case ErrorCode::unavailable:
                case ErrorCode::cancelled:
                case ErrorCode::timeout:
                    write_error(ex, make_error(503, "not_ready", msg));
                    return;
                default:
                    write_error(ex, make_error(409, "slot_action_failed", msg));
                    return;
            }
        }
        write_json(ex, 200,
                   json::Object{{"ok", true},
                                {"slot_id", static_cast<std::int64_t>(slot_id)},
                                {"action", action},
                                {"model", pin.id()},
                                {"filename", filename}});
    }

    // --------------------------------------------------------- connection

    void serve_connection(Socket sock, ConnFlags& flags) {
        std::string buffer;
        std::size_t requests_on_conn = 0;
        for (;;) {
            if (requests_on_conn > 0) {
                if (stopping.load() || hard_stop.load()) {
                    break;
                }
                const auto now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                        std::chrono::steady_clock::now().time_since_epoch())
                                        .count();
                flags.head_started_ns.store(now_ns, std::memory_order_release);
                flags.in_head.store(true, std::memory_order_release);
                if (buffer.empty()) {
                    const auto idle_deadline = std::chrono::steady_clock::now() + opts.keep_alive_timeout;
                    bool got_bytes = false;
                    char chunk[4096];
                    for (;;) {
                        if (stopping.load() || hard_stop.load() || flags.evict.load()) {
                            break;
                        }
                        const auto now = std::chrono::steady_clock::now();
                        if (now >= idle_deadline) {
                            break;
                        }
                        const auto rem_ms = std::max<std::chrono::milliseconds>(
                            std::chrono::milliseconds(1),
                            std::chrono::duration_cast<std::chrono::milliseconds>(idle_deadline - now));
                        const auto slice = std::min(rem_ms, std::chrono::milliseconds(50));
                        const auto w = wait_socket(sock.get(), false, slice, &stopping);
                        if (w == WaitResult::timeout) {
                            continue;
                        }
                        if (w != WaitResult::ready) {
                            break;
                        }
                        const long long n = recv_some(sock.get(), chunk, sizeof(chunk));
                        if (n > 0) {
                            buffer.append(chunk, static_cast<std::size_t>(n));
                            got_bytes = true;
                            break;
                        }
                        if (n == 0 || n == -1) {
                            break;
                        }
                    }
                    if (!got_bytes) {
                        flags.in_head.store(false, std::memory_order_release);
                        break;
                    }
                }
                // Refresh head_started_ns once the next request actually begins
                // arriving so idle keep-alive time does not cause spurious 408 eviction.
                const auto req_start_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                              std::chrono::steady_clock::now().time_since_epoch())
                                              .count();
                flags.head_started_ns.store(req_start_ns, std::memory_order_release);
            }
            Exchange ex;
            ex.sock = sock.get();
            ex.started = std::chrono::steady_clock::now();
            ex.request_id = make_id("http");
            RequestHead head;
            std::size_t head_bytes = 0;
            const bool head_ok = read_head(ex, buffer, head, head_bytes, flags, opts, stopping, hard_stop);
            flags.in_head.store(false, std::memory_order_release);
            if (!head_ok) {
                if (ex.status != 0) {
                    record_http_response(ex.status);
                    access_log(ex);
                    sock.shutdown_write();
                    linger(ex, hard_stop);
                }
                break;
            }
            ++requests_on_conn;
            ex.method = head.method;
            ex.path = head.path;
            const RouteInfo route_info = lookup_route(head.path);
            const bool is_streaming_route = route_info.route == Route::telemetry ||
                                            route_info.route == Route::telemetry_sse ||
                                            route_info.route == Route::telemetry_ndjson;
            const bool can_keep_alive = opts.keep_alive && !stopping.load() && !hard_stop.load() &&
                                        head.minor_version >= 1 && !client_wants_close(head) &&
                                        !is_streaming_route && requests_on_conn < opts.max_keep_alive_requests;
            ex.keep_alive = can_keep_alive;
            ex.keep_alive_timeout = opts.keep_alive_timeout;
            ex.keep_alive_remaining =
                opts.max_keep_alive_requests > requests_on_conn ? (opts.max_keep_alive_requests - requests_on_conn) : 0;

            // Until read_body() consumes it, the declared body counts as unread.
            const std::uint64_t buffered = buffer.size() - head_bytes;
            if (head.has_transfer_encoding) {
                ex.unread_input = kLingerUnknownLength;
            } else if (head.content_length && *head.content_length > buffered) {
                ex.unread_input = *head.content_length - buffered;
            }
            dispatch(ex, head, buffer, head_bytes, flags);
            record_http_response(ex.status);
            access_log(ex);

            const bool continue_alive = ex.keep_alive && !stopping.load() && !hard_stop.load() &&
                                        !flags.evict.load() && ex.unread_input == 0 && !ex.write_failed &&
                                        !flags.streaming.load() && ex.status != 499 &&
                                        requests_on_conn < opts.max_keep_alive_requests;
            if (!continue_alive) {
                // Let the peer read everything before the socket closes.
                sock.shutdown_write();
                linger(ex, hard_stop);
                break;
            }
        }
    }

    void dispatch(Exchange& ex, const RequestHead& head, std::string& buffer, std::size_t head_bytes,
                  ConnFlags& flags) {
        PreDispatchResult checked =
            run_request_guards(ex, head, buffer, head_bytes, opts, loopback, has_token_digest, token_digest, hard_stop);
        if (!checked.proceed) {
            return;
        }
        switch (checked.route) {
            case Route::health: handle_health(ex); break;
            case Route::metrics: handle_metrics(ex); break;
            case Route::models: handle_models(ex); break;
            case Route::identity: handle_identity(ex, head); break;
            case Route::sonder_node: handle_node(ex); break;
            case Route::sonder_plan: handle_plan(ex, checked.body); break;
            case Route::sonder_kv_prefix_revoke: handle_kv_prefix_revoke(ex, checked.body); break;
            case Route::sonder_kv_prefix_inspect: handle_kv_prefix_inspect(ex, checked.body); break;
            case Route::sonder_w2_repack_plan: handle_w2_repack_plan(ex, checked.body); break;
            case Route::chat: handle_chat(ex, head, checked.body); break;
            case Route::completions: handle_completions(ex, head, checked.body); break;
            case Route::infill: handle_completions(ex, head, checked.body, /*infill=*/true); break;
            case Route::responses: handle_responses(ex, head, checked.body); break;
            case Route::messages: handle_chat(ex, head, checked.body, ChatProtocol::anthropic); break;
            case Route::embeddings: handle_embeddings(ex, head, checked.body); break;
            case Route::rerank: handle_rerank(ex, head, checked.body); break;
            case Route::score: handle_score(ex, head, checked.body); break;
            case Route::tokenize: handle_tokenize(ex, head, checked.body); break;
            case Route::detokenize: handle_detokenize(ex, head, checked.body); break;
            case Route::slot_action: handle_slot_action(ex, head, checked.body); break;
            case Route::discovery:
                write_json(ex, 200, build_discovery_document(opts, *hub, instance_id, node_id, synthetic));
                break;
            case Route::telemetry:
            case Route::telemetry_sse:
            case Route::telemetry_ndjson:
                handle_telemetry_stream(ex, head, checked.route, flags, opts, *hub, instance_id, hard_stop);
                break;
            case Route::none: break;
        }
    }

    // ------------------------------------------------------------ accept

    // At the connection limit: makes room by evicting the oldest connection
    // that is still sending its request head after kEvictableHeadAge. Evicted
    // connections leave within one 50 ms wait slice; until then they may take
    // the process over the limit, never by more than the limit itself.
    // Connections past their head (authorized work, streams) are never
    // evicted. Returns true when the new connection may be served.
    bool evict_slow_head() {
        std::lock_guard<std::mutex> lock(conns_mu);
        std::size_t evicting = 0;
        ConnFlags* oldest = nullptr;
        std::int64_t oldest_ns = 0;
        const std::int64_t now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                        std::chrono::steady_clock::now().time_since_epoch())
                                        .count();
        const std::int64_t min_age_ns =
            std::chrono::duration_cast<std::chrono::nanoseconds>(kEvictableHeadAge).count();
        for (const auto& [conn_thread, flags] : conns) {
            (void)conn_thread;
            if (flags->done.load()) {
                continue;
            }
            if (flags->evict.load()) {
                ++evicting;
                continue;
            }
            if (flags->in_head.load(std::memory_order_acquire)) {
                const std::int64_t started_ns = flags->head_started_ns.load(std::memory_order_acquire);
                if (now_ns - started_ns >= min_age_ns && (oldest == nullptr || started_ns < oldest_ns)) {
                    oldest = flags.get();
                    oldest_ns = started_ns;
                }
            }
        }
        if (evicting >= opts.max_connections) {
            return false;
        }
        if (active.load() < opts.max_connections + evicting) {
            return true;  // an eviction already in progress frees this slot
        }
        if (oldest == nullptr) {
            return false;
        }
        oldest->evict.store(true);
        return true;
    }

    void reap_finished() {
        std::vector<std::thread> finished;
        {
            std::lock_guard<std::mutex> lock(conns_mu);
            for (auto it = conns.begin(); it != conns.end();) {
                if (it->second->done.load()) {
                    finished.push_back(std::move(it->first));
                    it = conns.erase(it);
                } else {
                    ++it;
                }
            }
        }
        for (auto& t : finished) {
            t.join();
        }
    }

    void poll_pending_rejects() {
        if (pending_rejects.empty()) {
            return;
        }
        if (stopping.load() || hard_stop.load()) {
            pending_rejects.clear();
            return;
        }
        const auto now = std::chrono::steady_clock::now();
        for (auto it = pending_rejects.begin(); it != pending_rejects.end();) {
            if (step_pending_overload_reject(*it, now)) {
                ++it;
            } else {
                it = pending_rejects.erase(it);
            }
        }
    }

    void reject_overloaded(Socket client, const std::string& reason, bool allow_linger = true) {
        PendingOverloadReject pending;
        const Exchange ex =
            reject_overloaded_socket(std::move(client), reason, allow_linger ? &pending : nullptr);
        if (allow_linger && pending.socket.valid()) {
            if (pending_rejects.size() >= kMaxPendingRejects) {
                pending_rejects.pop_front();
            }
            pending_rejects.push_back(std::move(pending));
        }
        record_http_response(ex.status);
        access_log(ex);
    }

    // Sleeps `d` on the accept thread, waking early when stopping.
    void backoff(std::chrono::milliseconds d) const {
        const auto deadline = std::chrono::steady_clock::now() + d;
        while (!stopping.load() && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    }

    void accept_loop() {
        bool exhausted_reported = false;
        bool failure_reported = false;
        while (!stopping.load()) {
            const auto wait_ms =
                pending_rejects.empty() ? std::chrono::milliseconds(100) : std::chrono::milliseconds(10);
            const auto w = wait_socket(listener.get(), false, wait_ms, &stopping);
            poll_pending_rejects();
            reap_finished();
            if (w != WaitResult::ready) {
                continue;
            }
            constexpr std::size_t kMaxAcceptBatch = 32;
            for (std::size_t batch = 0; batch < kMaxAcceptBatch && !stopping.load(); ++batch) {
                Accepted a = accept_client(listener);
                if (a.status == AcceptStatus::none_pending) {
                    break;
                }
                if (a.status == AcceptStatus::out_of_descriptors) {
                    // Release any lingering rejected sockets first to reclaim FDs immediately.
                    pending_rejects.clear();
                    if (!exhausted_reported) {
                        exhausted_reported = true;
                        log_message("warning",
                                    "out of file descriptors (accept failed, errno " + std::to_string(a.native_error) +
                                        "); answering new connections with 503 overloaded until descriptors free up. "
                                        "Raise the limit (ulimit -n) or lower --max-connections");
                    }
                    if (reserve.held() || reserve.acquire()) {
                        reserve.release();
                        Accepted spare = accept_client(listener);
                        if (spare.status == AcceptStatus::accepted) {
                            reject_overloaded(std::move(spare.socket), "out of file descriptors",
                                              /*allow_linger=*/false);
                        }
                        const bool reacquired = reserve.acquire();
                        if (spare.status == AcceptStatus::accepted && reacquired) {
                            continue;
                        }
                    }
                    backoff(std::chrono::milliseconds(50));
                    break;
                }
                if (a.status == AcceptStatus::failed) {
                    if (!failure_reported) {
                        failure_reported = true;
                        log_message("warning", "accept failed (errno " + std::to_string(a.native_error) +
                                                   "); backing off");
                    }
                    backoff(std::chrono::milliseconds(50));
                    break;
                }
                exhausted_reported = false;
                failure_reported = false;
                (void)reserve.acquire();
                Socket client = std::move(a.socket);
                if (active.load() >= opts.max_connections && !evict_slow_head()) {
                    reject_overloaded(std::move(client),
                                      "connection limit reached (" + std::to_string(opts.max_connections) + ")");
                    continue;
                }
                auto flags = std::make_shared<ConnFlags>();
                active.fetch_add(1);
                bool slot_reserved = false;
                try {
                    {
                        std::lock_guard<std::mutex> lock(conns_mu);
                        conns.emplace_back(std::thread{}, flags);
                        slot_reserved = true;
                    }
                    std::thread t([this, flags, s = std::move(client)]() mutable {
                        try {
                            serve_connection(std::move(s), *flags);
                        } catch (const std::exception& e) {
                            log_message("error", std::string("request failed with an exception: ") + e.what());
                        } catch (...) {
                            log_message("error", "request failed with an unknown exception");
                        }
                        active.fetch_sub(1);
                        flags->done.store(true);
                    });
                    std::lock_guard<std::mutex> lock(conns_mu);
                    conns.back().first = std::move(t);  // noexcept; slot already allocated
                } catch (const std::system_error&) {
                    if (slot_reserved) {
                        std::lock_guard<std::mutex> lock(conns_mu);
                        if (!conns.empty() && conns.back().second == flags && !conns.back().first.joinable()) {
                            conns.pop_back();
                        }
                    }
                    active.fetch_sub(1);
                    log_message("warning", "cannot start a connection thread; connection dropped");
                } catch (const std::bad_alloc&) {
                    active.fetch_sub(1);
                    log_message("warning", "cannot allocate connection slot; connection dropped");
                }
            }
            poll_pending_rejects();
            reap_finished();
        }
        pending_rejects.clear();
        listener.close();
    }

    // ------------------------------------------------------------- start

    bool begin_step() {
        std::lock_guard<std::mutex> lock(startup_mu);
        if (cancel_start) {
            return false;
        }
        in_step = true;
        return true;
    }

    void end_step() {
        {
            std::lock_guard<std::mutex> lock(startup_mu);
            in_step = false;
        }
        startup_cv.notify_all();
    }

    struct StepGuard {
        Impl& impl;
        ~StepGuard() { impl.end_step(); }
    };

    static Status cancelled_start() {
        return Status(ErrorCode::cancelled, "the server was stopped while starting");
    }

    Engine* engine_ptr() const {
        std::lock_guard<std::mutex> lock(engine_mu);
        return engine.get();
    }

    // Step 1: bind, build the engine, start accepting.
    Status open_listener() {
        bool in_use = false;
        auto listened = listen_tcp(opts.host, opts.port, in_use);
        if (!listened.ok()) {
            return listened.status();
        }
        listener = std::move(listened.value().socket);
        bound_port = listened.value().port;
        loopback = is_loopback_bind(opts.host);
        url = format_listen_url(opts.host, bound_port, listened.value().ipv6);

        synthetic = is_synthetic_backend(opts.backend_instance ? opts.backend_instance->name() : opts.backend.backend);
        hub = std::make_shared<LiveTelemetryHub>(opts.telemetry_buffer, opts.max_subscribers, opts.subscriber_queue);
        EngineOptions eo;
        eo.telemetry.level = opts.telemetry_level;
        eo.telemetry.capture_text = opts.capture_text;
        eo.telemetry.text_capture = opts.text_capture;
        eo.telemetry.role = "inference";
        eo.telemetry.synthetic = synthetic;
        eo.telemetry.queue_capacity = std::max<std::size_t>(4096, opts.telemetry_buffer);
        apply_telemetry_tuning(opts, eo.telemetry);
        eo.telemetry_sinks.push_back(hub);
        for (const auto& s : opts.extra_sinks) {
            eo.telemetry_sinks.push_back(s);
        }
        eo.server = EngineServerInfo{opts.host, bound_port, kApiVersion};
        apply_scheduling(opts, eo.scheduling);
        // Preserve the origin scheduler's default ordering unless the
        // operator actually enabled the server-side priority policy.
        eo.scheduling.strict_priority_admission = priority_admission_enabled(opts);
        {
            std::lock_guard<std::mutex> lock(engine_mu);
            engine = std::make_unique<Engine>(std::move(eo));
            instance_id = engine->telemetry().instance_id();
            node_id = engine->telemetry().options().node_id;
        }
        hub->set_instance_id(instance_id);
        started_at = std::chrono::steady_clock::now();
        if (const std::uint64_t limit = descriptor_limit();
            limit != 0 && opts.max_connections + kDescriptorHeadroom > limit) {
            log_message("warning", "--max-connections " + std::to_string(opts.max_connections) +
                                       " plus headroom exceeds the open-file limit (" + std::to_string(limit) +
                                       "); connections beyond it get 503 overloaded. Raise ulimit -n or lower "
                                       "--max-connections");
        }
        {
            std::lock_guard<std::mutex> lock(startup_mu);
            started.store(true);
        }
#if !defined(_WIN32)
        if (!reserve.acquire()) {
            log_message("warning", "cannot reserve a spare descriptor; at the open-file limit new connections wait "
                                   "in the backlog instead of getting 503");
        }
#endif
        accept_thread = std::thread([this] { accept_loop(); });
        return Status::success();
    }

    Status start(const std::function<void()>& on_listening) {
        if (started.load()) {
            return Status(ErrorCode::invalid_state, "server already started");
        }
        if (Status st = validate_options(opts); !st.ok()) {
            return st;
        }
        if (!begin_step()) {
            return cancelled_start();
        }
        {
            StepGuard step{*this};
            if (Status st = open_listener(); !st.ok()) {
                return st;
            }
        }
        if (on_listening) {
            on_listening();
        }

        std::shared_ptr<Backend> made;
        {
            if (!begin_step()) {
                return cancelled_start();
            }
            StepGuard step{*this};
            if (opts.backend_instance) {
                made = opts.backend_instance;
            } else {
                // Forward --telemetry-level and the engine's bus so backends
                // with their own emitters (llamacpp layer/operator telemetry
                // at deep) publish onto the same stream as the engine. The
                // Engine drops its backends before destroying the bus, and
                // stop() releases `backend` before the Engine.
                BackendSetup setup = opts.backend;
                setup.telemetry_level = opts.telemetry_level;
                attach_engine_telemetry(setup, *engine_ptr());
                // Forward the engine's caps to physical preemption (carried through, not yet effective:
                // requeue_count is always 0 and nothing acts on hit_requeue_limit).
                const SchedulingOptions& engine_sched = engine_ptr()->scheduling_options();
                setup.llamacpp_preempt_max_requeue_count = engine_sched.max_requeue_count;
                setup.llamacpp_preempt_anti_starvation_cap = engine_sched.anti_starvation_preemption_cap;
                auto built = make_backend(setup);
                if (!built.ok()) {
                    return built.status();
                }
                made = built.value();
            }
            if (Status st = engine_ptr()->register_backend(made); !st.ok()) {
                return st;
            }
            std::lock_guard<std::mutex> lock(engine_mu);
            backend = made;
        }
        std::vector<std::string> ids = opts.models;
        if (ids.empty()) {
            ids.emplace_back("mock");
        }
        const std::string backend_name = made->name();
        for (std::size_t i = 0; i < ids.size(); ++i) {
            if (!begin_step()) {
                return cancelled_start();
            }
            StepGuard step{*this};
            ModelResourceFootprint estimated;
            if (const ModelProfileBinding* binding = find_profile_binding(opts, ids[i])) {
                estimated = binding->estimated_footprint;
            }
            const bool has_budget = opts.max_resident_vram_bytes > 0 || opts.max_resident_ram_bytes > 0;
            const bool estimated_empty = estimated.empty();
            (void)residency->add(ids[i], backend_name, i == 0, std::move(estimated));
            if (opts.lazy_models || (opts.max_resident_models != 0 && i >= opts.max_resident_models)) {
                continue;
            }
            auto loaded = residency->acquire(ids[i]);
            if (!loaded.ok()) {
                return Status(loaded.status().code(), "cannot load model '" + ids[i] + "' on " + backend_name + ": " +
                                                          loaded.status().message());
            }
            if (has_budget && estimated_empty && loaded.value().model() &&
                loaded.value().model()->descriptor().size_bytes == 0u) {
                const bool partial_gpu =
                    detail::is_partial_gpu_offload(loaded.value().model()->backend_model().offload_summary());
                const auto bfp = loaded.value().model()->backend_model().observed_footprint();
                if (partial_gpu || !bfp || (bfp->ram_weights_bytes == 0u && bfp->vram_weights_bytes == 0u)) {
                    loaded.value().release();
                    return Status(ErrorCode::invalid_state,
                                  "cannot admit model '" + ids[i] +
                                      "' under active RAM/VRAM budget: weight footprint unknown (size_bytes=0)");
                }
            }
        }
        {
            if (!begin_step()) {
                return cancelled_start();
            }
            StepGuard step{*this};
            probe.record(made->probe());
            probe.start(made);
            residency->start_sweeper();
        }
        if (priority_admission_enabled(opts)) {
            const std::size_t capacity = opts.backend_capacity != 0 ? opts.backend_capacity
                                                                   : made->max_concurrent_requests();
            admission.configure(capacity, opts.max_concurrent_subagent, opts.max_concurrent_background,
                                opts.max_queue_per_class);
        }
        refresh_dynamic_kv_capacity();
        State expected = State::starting;
        state.compare_exchange_strong(expected, State::ready);
        return Status::success();
    }

    // -------------------------------------------------------------- stop

    template <class Pred>
    bool wait_until(Pred pred, std::chrono::steady_clock::time_point deadline) {
        while (!pred()) {
            if (std::chrono::steady_clock::now() >= deadline) {
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        return true;
    }

    bool all_connections_done(bool ignore_streams) {
        std::lock_guard<std::mutex> lock(conns_mu);
        return std::all_of(conns.begin(), conns.end(), [ignore_streams](const auto& c) {
            return c.second->done.load() || (ignore_streams && c.second->streaming.load());
        });
    }

    void do_stop() {
        // 0. Abandon a start() in progress: health reports draining at once,
        // and the startup step running now (a model load, say) is the last.
        state.store(State::draining);
        bool was_started = false;
        {
            std::unique_lock<std::mutex> lock(startup_mu);
            cancel_start = true;
            startup_cv.wait(lock, [this] { return !in_step; });
            was_started = started.load();
        }
        if (!was_started) {
            stop_log_queue();
            state.store(State::stopped);
            std::lock_guard<std::mutex> lock(stopped_mu);
            stopped = true;
            stopped_cv.notify_all();
            return;
        }
        // 1. New chats get 503 not_ready.
        // 2. Stop accepting.
        stopping.store(true);
        parse_gate.close();
        if (accept_thread.joinable()) {
            accept_thread.join();
        }
        // 3. In-flight requests get the grace period, then are cancelled.
        {
            std::unique_lock<std::mutex> lock(inflight_mu);
            inflight_cv.wait_for(lock, opts.shutdown_grace, [this] { return inflight.empty(); });
            for (const auto& s : inflight) {
                s->cancel();
            }
        }
        const auto grace_deadline = std::chrono::steady_clock::now() + opts.shutdown_grace;
        if (!wait_until([this] { return all_connections_done(true); }, grace_deadline)) {
            hard_stop.store(true);  // responses to peers that stopped reading
            wait_until([this] { return all_connections_done(true); },
                       std::chrono::steady_clock::time_point::max());
        }
        // 4. engine.stopped (and a final telemetry.dropped) reach the hub.
        if (!probe.stop(std::max(opts.shutdown_grace, std::chrono::milliseconds(100)))) {
            log_message("warning", "backend probe still blocked in backend I/O at shutdown; not waiting for it");
        }
        residency->stop_sweeper();
        residency->clear();
        std::unique_ptr<Engine> doomed;
        {
            std::lock_guard<std::mutex> lock(engine_mu);
            backend.reset();
            doomed = std::move(engine);
        }
        doomed.reset();
        // 5. Telemetry streams deliver what they hold, then end.
        hub->close();
        if (!wait_until([this] { return all_connections_done(false); },
                        std::chrono::steady_clock::now() + opts.shutdown_grace)) {
            hard_stop.store(true);
        }
        std::vector<std::thread> threads;
        {
            std::lock_guard<std::mutex> lock(conns_mu);
            for (auto& c : conns) {
                threads.push_back(std::move(c.first));
            }
            conns.clear();
        }
        for (auto& t : threads) {
            t.join();
        }
        // 6. Nothing logs any more: the queued access-log lines are written,
        // unless the sink is blocked, which shutdown does not wait out.
        stop_log_queue();
        state.store(State::stopped);
        std::lock_guard<std::mutex> lock(stopped_mu);
        stopped = true;
        stopped_cv.notify_all();
    }
};

// ================================================================= Server

Server::Server(ServerOptions options) : impl_(std::make_unique<Impl>(std::move(options))) {}

Server::~Server() { stop(); }

Status Server::start(const std::function<void()>& on_listening) {
    // A repeated start() is rejected by Impl::start; only a start that failed
    // after this call made the server "started" is torn down, never a server
    // that was already running.
    const bool was_started = impl_->started.load();
    Status st = impl_->start(on_listening);
    if (!st.ok() && !was_started && impl_->started.load()) {
        stop();
    }
    return st;
}

void Server::stop() {
    std::call_once(impl_->stop_once, [this] { impl_->do_stop(); });
    wait();
}

void Server::wait() {
    std::unique_lock<std::mutex> lock(impl_->stopped_mu);
    impl_->stopped_cv.wait(lock, [this] { return impl_->stopped; });
}

std::uint16_t Server::port() const noexcept { return impl_->bound_port; }
std::string Server::url() const { return impl_->url; }
std::string Server::instance_id() const { return impl_->instance_id; }

Engine* Server::engine() noexcept {
    std::lock_guard<std::mutex> lock(impl_->engine_mu);
    return impl_->engine.get();
}

}  // namespace sonder::inference::server
