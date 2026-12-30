#include "supervisor.hpp"

#include <algorithm>
#include <charconv>
#include <exception>
#include <optional>
#include <utility>

#include "net/http_client.hpp"
#include "prefix_warmup.hpp"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#else
#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace sonder::inference::llamaserver {
namespace {
using Clock = std::chrono::steady_clock;
using Milliseconds = std::chrono::milliseconds;

ChildMetricsOptions metrics_options(const SupervisorOptions &options) {
    auto result = options.stall_guard;
    for (std::size_t i = 0; i < options.arguments.size(); ++i) {
        std::string_view arg = options.arguments[i];
        std::string_view value;
        if (arg == "--spec-draft-n-max") {
            if (i + 1 < options.arguments.size()) value = options.arguments[++i];
        } else if (arg.starts_with("--spec-draft-n-max=")) {
            value = arg.substr(std::string_view("--spec-draft-n-max=").size());
        } else {
            continue;
        }
        result.n_max.reset();
        if (value.empty())
            continue;
        std::uint64_t parsed = 0;
        const auto number = std::from_chars(value.data(), value.data() + value.size(), parsed);
        if (number.ec == std::errc{} && number.ptr == value.data() + value.size())
            result.n_max = parsed;
    }
    return result;
}

Result<std::uint16_t> ephemeral_port() {
#if defined(_WIN32)
    struct WinsockScope {
        WSADATA data{};
        int result = WSAStartup(MAKEWORD(2, 2), &data);
        ~WinsockScope() {
            if (result == 0)
                WSACleanup();
        }
    } winsock;
    if (winsock.result != 0)
        return Status(ErrorCode::io_error, "llamaserver: WSAStartup failed");
    const SOCKET fd = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (fd == INVALID_SOCKET)
        return Status(ErrorCode::io_error, "llamaserver: socket failed");
    const auto close_socket = [&] { closesocket(fd); };
#else
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0)
        return Status(ErrorCode::io_error, "llamaserver: socket failed");
    const auto close_socket = [&] { close(fd); };
#endif
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    if (bind(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
        close_socket();
        return Status(ErrorCode::unavailable, "llamaserver: cannot reserve loopback port");
    }
#if defined(_WIN32)
    int size = sizeof(addr);
#else
    socklen_t size = sizeof(addr);
#endif
    const int result = getsockname(fd, reinterpret_cast<sockaddr *>(&addr), &size);
    close_socket();
    if (result != 0 || addr.sin_port == 0)
        return Status(ErrorCode::io_error, "llamaserver: getsockname failed");
    // llama-server cannot inherit this listener. A bind handoff is unavoidable.
    return ntohs(addr.sin_port);
}
} // namespace

Supervisor::Supervisor(SupervisorOptions options, std::unique_ptr<ProcessLauncher> launcher)
    : options_(std::move(options)), launcher_(launcher ? std::move(launcher) : make_process_launcher()),
      residency_(options_.spill_guard.residency,
                 expects_gpu_offload(options_.arguments, options_.spill_guard.residency.expect_gpu)),
      child_metrics_(metrics_options(options_), options_.metrics_poll, options_.metrics_clock) {
    arguments_ = options_.arguments;
    host_floor_ = HostMemoryFloorGuard(options_.host_memory.floor);
    auto log_path = find_log_file(arguments_);
    if (!log_path && !options_.log_file.empty()) {
        arguments_.push_back("--log-file");
        arguments_.push_back(options_.log_file);
        log_path = options_.log_file;
    }
    if (log_path)
        log_tail_ = std::make_unique<LogTail>(*log_path);
    if (options_.kv_pairing_check)
        config_warnings_ = check_kv_cache_pairing(arguments_);
    const auto &guard = options_.spill_guard;
    if (guard.enabled) {
        gpu_source_ = options_.gpu_counters ? options_.gpu_counters : make_gpu_counter_source();
        gpu_.probe = gpu_source_->name();
        gpu_.status = gpu_source_->supported() ? "not_sampled" : "unsupported";
        if (!gpu_source_->supported())
            gpu_.error = "per-process GPU memory counters are not available on this platform";
    } else {
        gpu_.probe = "none";
        gpu_.status = "disabled";
    }
    gpu_.shared_baseline_bytes = effective_baseline(guard, find_context_size(options_.arguments));
    gpu_.spill_threshold_bytes = guard.threshold_bytes;
    context_.policy = to_string(guard.policy);
    context_.configured_ctx = find_context_size(options_.arguments);
    context_.fitted_ctx = context_.configured_ctx;
    context_.outcome = "not_needed";
}
Supervisor::~Supervisor() { stop(); }

Result<std::uint16_t> Supervisor::start(const CancellationToken &cancel) {
    std::unique_lock lock(mutex_);
    if (cancel.cancelled())
        return Status(ErrorCode::cancelled, "llamaserver: request cancelled");
    if (shutdown_.cancelled())
        return Status(ErrorCode::cancelled, "llamaserver: supervisor stopped");
    if (state_ == State::idle) {
        const auto valid_duration = [](Milliseconds value) {
            return value.count() > 0 && value <= std::chrono::hours(24);
        };
        Status valid = validate_process_arguments(options_.arguments);
        if ((!options_.attached_endpoint && options_.executable.empty()) || options_.executable.find('\0') != std::string::npos ||
            !valid_duration(options_.readiness_timeout) || !valid_duration(options_.health_poll_interval) ||
            !valid_duration(options_.restart_initial_backoff) ||
            !valid_duration(options_.restart_max_backoff) || !valid_duration(options_.shutdown_timeout) ||
            !valid_duration(options_.healthy_reset_after) ||
            options_.restart_initial_backoff > options_.restart_max_backoff || options_.max_restarts > 1000) {
            valid = Status(ErrorCode::invalid_argument, "llamaserver: invalid process supervision options");
        }
        if (valid.ok() && options_.spill_guard.enabled)
            valid = validate_spill_guard(options_.spill_guard);
        if (valid.ok() && (options_.stall_guard.stall_seconds < std::chrono::seconds(1) ||
                           options_.stall_guard.stall_seconds > std::chrono::hours(24) ||
                           (options_.stall_guard.policy != "warn" && options_.stall_guard.policy != "restart")))
            valid = Status(ErrorCode::invalid_argument, "llamaserver: invalid stall_guard options");
        if (valid.ok())
            valid = validate_host_memory_options(options_.host_memory);
        if (valid.ok() && options_.log_file.find('\0') != std::string::npos)
            valid = Status(ErrorCode::invalid_argument, "llamaserver: log file path contains NUL");
        if (valid.ok() && options_.spill_guard.enabled && options_.spill_guard.policy == SpillPolicy::auto_fit &&
            !context_.configured_ctx)
            valid = Status(ErrorCode::invalid_argument,
                           "llamaserver: spill_guard.policy=auto_fit needs an explicit --ctx-size/-c argument");
        if (!valid.ok()) {
            state_ = State::failed;
            failure_ = valid;
            return valid;
        }
        state_ = State::starting;
        try {
            monitor_thread_ = std::thread(&Supervisor::monitor, this);
        } catch (const std::exception &e) {
            state_ = State::failed;
            failure_ = Status(ErrorCode::unavailable,
                              std::string("llamaserver: monitor startup failed: ") + e.what());
        }
    }
    auto deadline = Clock::now() + options_.readiness_timeout + options_.restart_max_backoff;
    auto seen_epoch = epoch_;
    for (;;) {
        if (cancel.cancelled() || shutdown_.cancelled())
            return Status(ErrorCode::cancelled, "llamaserver: readiness wait cancelled");
        if (epoch_ != seen_epoch) {
            // An auto_fit relaunch loads the model again: allow it a full
            // readiness budget. Bounded by spill_guard.max_attempts.
            seen_epoch = epoch_;
            deadline = Clock::now() + options_.readiness_timeout + options_.restart_max_backoff;
        }
        if (state_ == State::ready && !maintenance_pending_)
            return port_;
        if (state_ == State::failed)
            return failure_;
        if (Clock::now() >= deadline)
            return settle_after_deadline(lock, cancel, deadline);
        wake_.wait_until(lock, std::min(deadline, Clock::now() + Milliseconds(10)));
    }
}

Result<std::uint16_t> Supervisor::settle_after_deadline(std::unique_lock<std::mutex> &lock,
                                                        const CancellationToken &cancel,
                                                        Clock::time_point deadline) {
    // The monitor may still be inside a health probe (up to one 250 ms budget)
    // or stopping the child. Give it a bounded grace to publish its outcome so
    // startup normally reports the settled result. During maintenance an old
    // request may still be draining; a new caller can time out independently.
    const auto grace_end = deadline + Milliseconds(250) + options_.shutdown_timeout;
    while ((state_ != State::ready || maintenance_pending_) && state_ != State::failed && !cancel.cancelled() &&
           !shutdown_.cancelled() && Clock::now() < grace_end)
        wake_.wait_until(lock, std::min(grace_end, Clock::now() + Milliseconds(10)));
    if (state_ == State::ready && !maintenance_pending_)
        return port_;
    if (state_ == State::failed)
        return failure_;
    if (cancel.cancelled() || shutdown_.cancelled())
        return Status(ErrorCode::cancelled, "llamaserver: readiness wait cancelled");
    return Status(ErrorCode::timeout, "llamaserver: readiness wait timed out");
}

bool Supervisor::pause(Milliseconds duration) {
    std::unique_lock lock(mutex_);
    return wake_.wait_for(lock, duration, [&] { return shutdown_.cancelled(); });
}

bool Supervisor::health_ok(std::uint16_t port, Milliseconds budget) {
    if (options_.health_check)
        return options_.health_check(port, budget);
    net::HttpRequest request;
    request.host = "127.0.0.1";
    request.port = port;
    request.target = "/health";
    request.connect_timeout = budget;
    request.total_timeout = budget;
    std::string body;
    const auto response = net::http_request_buffered(request, body, shutdown_.token(), 4096);
    return response.ok() && response->status == 200;
}

// A fault line alone is not terminal: log text can echo caller-controlled
// strings. Require a second signal, the child gone or its /health failing.
bool Supervisor::device_fault_confirmed(Process &child, std::uint16_t port) {
    if (!log_diagnostics_.device_fault())
        return false;
    if (!child.running())
        return true;
    return !health_ok(port, Milliseconds(250));
}

// Keeps a fault that is not confirmed visible before the log is reset for the
// next child.
void Supervisor::note_unconfirmed_fault() {
    if (const auto &fault = log_diagnostics_.device_fault())
        runtime_events_->push("backend.device_fault_unconfirmed",
                              {{"backend", fault->backend}, {"reason", fault->reason}, {"device", fault->device},
                               {"description", fault->description}});
}

Status Supervisor::wait_ready(Process &child, std::uint16_t port) {
    const auto deadline = Clock::now() + options_.readiness_timeout;
    while (!shutdown_.cancelled()) {
        if (!child.running())
            return Status(ErrorCode::unavailable, "llamaserver: child exited during startup");
        const auto remaining = std::chrono::duration_cast<Milliseconds>(deadline - Clock::now());
        if (remaining.count() <= 0)
            return Status(ErrorCode::timeout, "llamaserver: /health readiness timed out");
        const auto budget = std::min(remaining, Milliseconds(250));
        const bool healthy = health_ok(port, budget);
        if (healthy && child.running())
            return Status::success();
        const auto left = std::chrono::duration_cast<Milliseconds>(deadline - Clock::now());
        if (left.count() > 0)
            pause(std::min(left, options_.health_poll_interval));
    }
    return Status(ErrorCode::cancelled, "llamaserver: startup cancelled");
}

void Supervisor::fail(Status status) {
    std::lock_guard lock(mutex_);
    failure_ = std::move(status);
    port_ = 0;
    state_ = State::failed;
    wake_.notify_all();
}

void Supervisor::monitor() {
    // Only this thread accesses Process: native wait, reap and stop never race.
    std::size_t restarts = 0;
    auto backoff = options_.restart_initial_backoff;
    std::optional<Clock::time_point> ready_since;
    try {
        if (options_.attached_endpoint) {
            monitor_attached();
            return;
        }
        bool host_relaunch = false;
        while (!shutdown_.cancelled()) {
            bool stalled_restart = false;
            Status result;
            // Refuse before spawning anything when the host cannot hold the
            // model: a terminal failure, never retried by the crash budget.
            // A relaunch the floor guard itself asked for (smaller context) is
            // not re-judged against the unchanged whole-model estimate.
            if (const Status admitted = std::exchange(host_relaunch, false) ? Status::success() : admit_host_memory();
                !admitted.ok()) {
                fail(admitted);
                return;
            }
            auto selected = ephemeral_port();
            if (!selected.ok()) {
                result = selected.status();
            } else {
                ProcessSpec spec{options_.executable, launch_arguments(), selected.value(), options_.shutdown_timeout,
                                 options_.environment, options_.output_file};
                spec.arguments.insert(spec.arguments.end(),
                                      {"--host", "127.0.0.1", "--port", std::to_string(spec.port)});
                if (shutdown_.cancelled())
                    break;
                auto launched = launcher_->start(spec);
                if (!launched.ok()) {
                    result = launched.status();
                } else if (!launched.value()) {
                    result = Status(ErrorCode::internal, "llamaserver: launcher returned no process");
                } else {
                    auto child = std::move(launched.value());
                    begin_child();
                    ready_since.reset();
                    result = wait_ready(*child, spec.port);
                    if (result.ok() && !shutdown_.cancelled()) {
                        log_diagnostics_.ready(arguments_);
                        const auto verdict = guard_after_ready(*child);
                        if (verdict.action == GuardAction::refuse) {
                            if (options_.warmup)
                                options_.warmup->stop();
                            child->stop(options_.shutdown_timeout);
                            fail(verdict.status);
                            return;
                        }
                        if (verdict.action == GuardAction::refit) {
                            // Relaunch with a smaller context. This neither uses
                            // the crash-restart budget nor waits for its backoff;
                            // refits are bounded by spill_guard.max_attempts.
                            if (options_.warmup)
                                options_.warmup->stop();
                            if (drain_device_fault()) {
                                if (device_fault_confirmed(*child, spec.port)) {
                                    child->stop(options_.shutdown_timeout);
                                    fail_device_unhealthy();
                                    return;
                                }
                                note_unconfirmed_fault();
                            }
                            child->stop(options_.shutdown_timeout);
                            std::lock_guard lock(mutex_);
                            arguments_ = with_context_size(arguments_, verdict.next_ctx);
                            context_.fitted_ctx = verdict.next_ctx;
                            ++context_.fit_attempts;
                            ++epoch_;
                            port_ = 0;
                            state_ = State::starting;
                            wake_.notify_all();
                            // The next monitor iteration starts a fresh
                            // warm-up after the replacement is ready.
                            continue;
                        }
                        {
                            std::lock_guard lock(mutex_);
                            port_ = spec.port;
                            child_metrics_.reset(spec.port);
                            if (options_.native_completion) {
                                ChildSnapshot snapshot;
                                snapshot.port = spec.port;
                                child_status_ = snapshot.to_json();
                                child_status_->set("sampled_at", nullptr);
                            }
                            state_ = State::ready;
                            ready_since = Clock::now();
                            maintenance_pending_ = false;
                            residency_maintenance_ = false;
                            if (gpu_.residency && gpu_.residency->action == "restarting")
                                gpu_.residency->action = "restarted";
                            failure_ = Status::success();
                            wake_.notify_all();
                        }
                        if (options_.warmup && !shutdown_.cancelled())
                            options_.warmup->start("http://127.0.0.1:" + std::to_string(spec.port));
                        auto next_sample = Clock::now() + options_.spill_guard.sample_interval;
                        auto next_metrics = metrics_now();
                        auto maintenance = ResidencyAction::none;
                        bool host_restart = false;
                        bool fault_noted = false;
                        while (!shutdown_.cancelled() && child->running()) {
                            pause(options_.health_poll_interval);
                            if (Clock::now() >= next_sample && !shutdown_.cancelled() && child->running()) {
                                observe(*child);
                                next_sample = Clock::now() + options_.spill_guard.sample_interval;
                                // A device fault is fatal for this child even if it
                                // is still answering; stop and mark the device.
                                if (log_diagnostics_.device_fault()) {
                                    if (device_fault_confirmed(*child, spec.port))
                                        break;
                                    if (!fault_noted) {
                                        note_unconfirmed_fault();
                                        fault_noted = true;
                                    }
                                }
                            }
                            if (options_.native_completion && metrics_now() >= next_metrics &&
                                !shutdown_.cancelled() && child->running()) {
                                net::HttpRequest endpoint;
                                endpoint.host = "127.0.0.1";
                                endpoint.port = spec.port;
                                const auto sample_time = metrics_now();
                                stalled_restart = sample_child(std::move(endpoint));
                                next_metrics = sample_time + std::max(options_.spill_guard.sample_interval, Milliseconds(5000));
                                if (stalled_restart)
                                    break;
                            }
                            if (!shutdown_.cancelled() && child->running()) {
                                maintenance = residency_action();
                                if (maintenance != ResidencyAction::none)
                                    break;
                            }
                            // Host RAM floor guard: one cheap OS read per
                            // sample_interval on this thread, never on the
                            // request path.
                            if (!shutdown_.cancelled() && child->running() && host_memory_tick()) {
                                host_restart = true;
                                break;
                            }
                        }
                        const bool relaunching = host_restart || maintenance != ResidencyAction::none;
                        if (relaunching && !shutdown_.cancelled() && drain_device_fault()) {
                            if (device_fault_confirmed(*child, spec.port)) {
                                if (options_.warmup)
                                    options_.warmup->stop();
                                child->stop(options_.shutdown_timeout);
                                fail_device_unhealthy();
                                return;
                            }
                            if (!fault_noted)
                                note_unconfirmed_fault();
                        }
                        if (host_restart) {
                            if (options_.warmup)
                                options_.warmup->stop();
                            child->stop(options_.shutdown_timeout);
                            // arguments_ already carry the smaller context; the
                            // next iteration relaunches without a new admission check.
                            host_relaunch = true;
                            continue;
                        }
                        if (maintenance != ResidencyAction::none) {
                            if (options_.warmup)
                                options_.warmup->stop();
                            child->stop(options_.shutdown_timeout);
                            if (maintenance == ResidencyAction::refuse) {
                                Status reason;
                                {
                                    std::lock_guard lock(mutex_);
                                    reason = missing_offload_failure();
                                }
                                fail(std::move(reason));
                                return;
                            }
                            // Dedicated-residency restarts have their own lifetime
                            // budget and keep the configured/fitted context intact.
                            continue;
                        }
                        result = Status(ErrorCode::unavailable, stalled_restart ? "llamaserver: backend_stalled" :
                                                                                 "llamaserver: child exited");
                    }
                    if (options_.warmup)
                        options_.warmup->stop();
                    {
                        std::lock_guard lock(mutex_);
                        port_ = 0;
                        state_ = State::backoff;
                    }
                    child->stop(options_.shutdown_timeout);
                    // The child is gone; its last log lines may name a device
                    // fault. Relaunching into a lost device only crash-loops
                    // (and a hung dock GPU can wedge the host), so stop here.
                    if (!shutdown_.cancelled() && drain_device_fault()) {
                        fail_device_unhealthy();
                        return;
                    }
                }
            }
            if (shutdown_.cancelled())
                break;
            // A child that served for a healthy period before dying starts a fresh
            // restart budget; only consecutive short-lived runs exhaust it.
            if (ready_since && Clock::now() - *ready_since >= options_.healthy_reset_after) {
                restarts = 0;
                backoff = options_.restart_initial_backoff;
            }
            ready_since.reset();
            // A live child that never becomes ready has timed out; do not
            // repeatedly load a model behind the caller's back in that case.
            if (result.code() == ErrorCode::timeout || result.code() == ErrorCode::invalid_argument ||
                restarts == options_.max_restarts) {
                fail(result);
                return;
            }
            ++restarts;
            if (stalled_restart)
                runtime_events_->push("backend.restart", {{"reason", "backend_stalled"},
                                                           {"attempt", static_cast<std::uint64_t>(restarts)}});
            {
                std::lock_guard lock(mutex_);
                state_ = State::backoff;
                failure_ = result;
                wake_.notify_all();
            }
            if (pause(backoff))
                break;
            backoff = std::min(options_.restart_max_backoff, backoff * 2);
            {
                std::lock_guard lock(mutex_);
                state_ = State::starting;
            }
        }
    } catch (const std::exception &e) {
        if (options_.warmup)
            options_.warmup->stop();
        fail(Status(ErrorCode::internal, std::string("llamaserver: supervisor failure: ") + e.what()));
        return;
    } catch (...) {
        if (options_.warmup)
            options_.warmup->stop();
        fail(Status(ErrorCode::internal, "llamaserver: supervisor failure"));
        return;
    }
    std::lock_guard lock(mutex_);
    state_ = State::stopped;
    port_ = 0;
    wake_.notify_all();
}

std::vector<std::string> Supervisor::launch_arguments() const {
    std::lock_guard lock(mutex_);
    return arguments_;
}

void Supervisor::begin_child() {
    host_floor_.reset(host_now());
    // A new child truncates (or appends to) its log; parse it from the start.
    log_diagnostics_.reset();
    diagnostics_warning_sent_ = false;
    if (log_tail_)
        log_tail_->rewind();
    std::lock_guard lock(mutex_);
    residency_.reset();
    reported_missing_ = false;
    reported_eviction_ = false;
    maintenance_pending_ = false;
    residency_maintenance_ = false;
    host_admission_closed_ = false;
    host_restart_maintenance_ = false;
    std::erase_if(host_warnings_, [](const BackendWarning &warning) { return warning.code == "host_memory_low"; });
    log_warnings_.clear();
    child_warnings_.clear();
    child_status_.reset();
    stall_status_.reset();
    diagnostics_status_.reset();
    if (gpu_.status == "ok" || gpu_.status == "error") {
        gpu_.status = "not_sampled";
        gpu_.error.clear();
    }
    gpu_.dedicated_bytes = 0;
    gpu_.shared_bytes = 0;
    gpu_.peak_shared_bytes = 0;
    gpu_.spilled = false;
    gpu_.samples = 0;
}

void Supervisor::observe(Process &child) {
    if (log_tail_) {
        // Bounded read per tick. A missing file is not an error: the child may
        // not have created it yet.
        (void)log_tail_->poll(log_diagnostics_);
    }
    publish_diagnostics();
    if (!gpu_source_ || !gpu_source_->supported())
        return;
    const auto pid = child.pid();
    auto read = gpu_source_->read(pid);
    std::lock_guard lock(mutex_);
    if (!child.running()) {
        residency_.unavailable();
        return;
    }
    if (!read.ok()) {
        residency_.unavailable();
        gpu_.status = read.status().code() == ErrorCode::unsupported ? "unsupported" : "error";
        gpu_.error = read.status().message();
        return;
    }
    const auto sample = summarize_gpu_counters(pid, read.value());
    gpu_.status = "ok";
    gpu_.error.clear();
    gpu_.dedicated_bytes = sample.dedicated_bytes;
    gpu_.shared_bytes = sample.shared_bytes;
    gpu_.peak_shared_bytes = std::max(gpu_.peak_shared_bytes, sample.shared_bytes);
    const auto ctx = find_context_size(arguments_);
    gpu_.shared_baseline_bytes = effective_baseline(options_.spill_guard, ctx);
    gpu_.spilled = is_spilled(sample, options_.spill_guard, ctx);
    ++gpu_.samples;
    if (pid != 0)
        residency_.observe(sample.dedicated_bytes, sample.shared_bytes);
    else
        residency_.unavailable();  // an unknown process id cannot prove missing offload
    record_residency();
}

namespace {
std::string mib_text(std::uint64_t bytes) { return std::to_string((bytes + kMiB / 2) / kMiB) + " MiB"; }
} // namespace

Supervisor::GuardVerdict Supervisor::guard_after_ready(Process &child) {
    observe(child);
    GuardVerdict verdict;
    std::lock_guard lock(mutex_);
    const auto &guard = options_.spill_guard;
    if (guard.enabled && gpu_.status == "ok" && residency_.gpu_offload_missing() &&
        guard.policy == SpillPolicy::refuse) {
        gpu_.residency->action = "refused";
        verdict.action = GuardAction::refuse;
        verdict.status = missing_offload_failure();
        return verdict;
    }
    // A probe error or an unsupported platform cannot classify the child: it
    // is served (and the error is reported), never refused or refitted.
    if (!guard.enabled || gpu_.status != "ok" || !gpu_.spilled) {
        if (context_.fit_attempts > 0 && gpu_.status == "ok" && !gpu_.spilled)
            context_.outcome = "fitted";
        return verdict;
    }
    if (guard.policy == SpillPolicy::warn)
        return verdict;
    const auto current = find_context_size(arguments_);
    const std::string numbers = "shared GPU memory " + mib_text(gpu_.shared_bytes) + " exceeds the " +
                                mib_text(guard.threshold_bytes) + " spill threshold above a " +
                                mib_text(effective_baseline(guard, current)) + " baseline (dedicated " +
                                mib_text(gpu_.dedicated_bytes) +
                                (current ? ", ctx " + std::to_string(*current) : std::string()) + ")";
    if (guard.policy == SpillPolicy::refuse) {
        context_.outcome = "refused";
        verdict.action = GuardAction::refuse;
        verdict.status = Status(ErrorCode::unavailable,
                                "llamaserver: VRAM spill detected: " + numbers +
                                    "; refusing to serve (spill_guard.policy=refuse). Lower --ctx-size or the KV "
                                    "cache precision, or use policy auto_fit");
        return verdict;
    }
    const auto next = current ? next_fit_context(*current, guard) : std::nullopt;
    if (!next) {
        context_.outcome = "floor_reached";
        verdict.action = GuardAction::refuse;
        verdict.status = Status(ErrorCode::unavailable, "llamaserver: VRAM spill persists at the minimum context " +
                                                            std::to_string(guard.min_ctx) + " after " +
                                                            std::to_string(context_.fit_attempts) +
                                                            " context reduction(s): " + numbers);
        return verdict;
    }
    if (context_.fit_attempts >= guard.max_attempts) {
        context_.outcome = "exhausted";
        verdict.action = GuardAction::refuse;
        verdict.status = Status(ErrorCode::unavailable, "llamaserver: VRAM spill persists after " +
                                                            std::to_string(context_.fit_attempts) +
                                                            " context reduction(s) (spill_guard.max_attempts): " +
                                                            numbers);
        return verdict;
    }
    verdict.action = GuardAction::refit;
    verdict.next_ctx = *next;
    return verdict;
}

BackendRuntimeStatus Supervisor::runtime_status() const {
    std::lock_guard lock(mutex_);
    BackendRuntimeStatus status;
    status.child = child_status_;
    if (status.child) status.child->set("port", port_);
    status.stall = stall_status_;
    status.diagnostics = diagnostics_status_;
    status.take_events = [events = runtime_events()] { return events->drain(); };
    status.gpu_memory = gpu_;
    status.context = context_;
    status.warnings = config_warnings_;
    status.warnings.insert(status.warnings.end(), log_warnings_.begin(), log_warnings_.end());
    status.warnings.insert(status.warnings.end(), child_warnings_.begin(), child_warnings_.end());
    status.warnings.insert(status.warnings.end(), host_warnings_.begin(), host_warnings_.end());
    append_residency_warnings(status);
    if (gpu_.status == "ok" && gpu_.spilled) {
        std::vector<std::pair<std::string, std::string>> details{
            {"dedicated_bytes", std::to_string(gpu_.dedicated_bytes)},
            {"shared_bytes", std::to_string(gpu_.shared_bytes)},
            {"shared_baseline_bytes", std::to_string(gpu_.shared_baseline_bytes)},
            {"spill_threshold_bytes", std::to_string(gpu_.spill_threshold_bytes)}};
        if (context_.fitted_ctx)
            details.emplace_back("ctx", std::to_string(*context_.fitted_ctx));
        status.warnings.push_back(BackendWarning{
            "vram_spill", "warning", "gpu_probe",
            "llama-server keeps " + mib_text(gpu_.shared_bytes) + " in shared system memory (threshold " +
                mib_text(gpu_.spill_threshold_bytes) + " above a " + mib_text(gpu_.shared_baseline_bytes) +
                " baseline): VRAM overflowed into system RAM (measured spills ran 12% to 15x slower). Lower "
                "--ctx-size or the KV cache precision, or set spill_guard.policy to auto_fit or refuse",
            std::move(details), 1});
    }
    return status;
}

void Supervisor::stop() {
    std::lock_guard stop_lock(stop_mutex_);
    {
        std::lock_guard lock(mutex_);
        shutdown_.cancel();
        wake_.notify_all();
    }
    if (options_.warmup)
        options_.warmup->stop();
    if (monitor_thread_.joinable())
        monitor_thread_.join();
    std::lock_guard lock(mutex_);
    state_ = State::stopped;
    port_ = 0;
}

bool Supervisor::running() const {
    std::lock_guard lock(mutex_);
    return state_ == State::ready;
}
std::uint16_t Supervisor::port() const {
    std::lock_guard lock(mutex_);
    return port_;
}
Status Supervisor::failure() const {
    std::lock_guard lock(mutex_);
    return failure_;
}

void Supervisor::RuntimeEvents::push(std::string type, json::Object attrs) {
    std::lock_guard lock(mutex);
    if (pending.size() == 64) {
        ++dropped;
        return;
    }
    pending.emplace_back(std::move(type), std::move(attrs));
}

std::vector<Supervisor::RuntimeEvent> Supervisor::RuntimeEvents::drain() {
    std::lock_guard lock(mutex);
    std::vector<RuntimeEvent> result;
    result.swap(pending);
    if (dropped != 0) {
        result.emplace_back("backend.metrics.dropped", json::Object{{"dropped_events", dropped}});
        dropped = 0;
    }
    return result;
}

Clock::time_point Supervisor::metrics_now() const {
    return options_.metrics_clock ? options_.metrics_clock() : Clock::now();
}

json::Object Supervisor::child_runtime_status() const {
    std::lock_guard lock(mutex_);
    json::Object result;
    if (child_status_) {
        auto child = *child_status_;
        child.set("port", port_);
        result.set("child", std::move(child));
    }
    if (stall_status_)
        result.set("stall", *stall_status_);
    if (diagnostics_status_)
        result.set("diagnostics", *diagnostics_status_);
    return result;
}

bool Supervisor::drain_device_fault() {
    if (log_tail_) {
        // Bounded per poll; a few polls cover a child that logged a burst while dying.
        for (int i = 0; i < 8; ++i) {
            const auto before = log_diagnostics_.lines();
            if (!log_tail_->poll(log_diagnostics_).ok() || log_diagnostics_.lines() == before)
                break;
        }
        log_diagnostics_.finish();
    }
    publish_diagnostics();
    return log_diagnostics_.device_fault().has_value();
}

void Supervisor::fail_device_unhealthy() {
    const auto &fault = *log_diagnostics_.device_fault();
    json::Object attrs{{"backend", fault.backend}, {"reason", fault.reason}, {"device", fault.device},
                       {"description", fault.description}};
    runtime_events_->push("backend.device_unhealthy", std::move(attrs));
    if (options_.warmup)
        options_.warmup->stop();
    fail(Status(ErrorCode::unavailable,
                "llamaserver: device_unhealthy: " + fault.backend + " " + fault.reason +
                    (fault.device.empty() ? std::string() : " on " + fault.device) +
                    "; the device is not scheduled again until it is recovered and the runtime restarted"));
}

void Supervisor::publish_diagnostics() {
    const auto &warnings = log_diagnostics_.warnings();
    if (!diagnostics_warning_sent_) {
        for (const auto &warning : warnings) {
            if (warning.code != "diagnostics_blind")
                continue;
            auto attrs = to_json(warning);
            attrs.set("kind", warning.code);
            runtime_events_->push("backend.warning", std::move(attrs));
            diagnostics_warning_sent_ = true;
            break;
        }
    }
    std::lock_guard lock(mutex_);
    log_warnings_ = warnings;
    diagnostics_status_ = json::Object{{"offload", log_diagnostics_.offload_status()}};
    if (const auto &fault = log_diagnostics_.device_fault()) {
        json::Array details;
        for (const auto &line : fault->details)
            details.emplace_back(line);
        diagnostics_status_->set("device", json::Object{{"status", "unhealthy"},
                                                        {"backend", fault->backend},
                                                        {"reason", fault->reason},
                                                        {"device", fault->device},
                                                        {"description", fault->description},
                                                        {"details", std::move(details)}});
    }
}

bool Supervisor::sample_child(net::HttpRequest endpoint) {
    const auto sample = child_metrics_.sample_at(endpoint, metrics_now(), shutdown_.token());
    if (shutdown_.cancelled() || !sample.polled)
        return false;
    if (sample.snapshot) {
        auto attrs = sample.snapshot->to_json();
        attrs.set("status", "ok");
        runtime_events_->push("backend.metrics.sample", std::move(attrs));
    } else {
        runtime_events_->push("backend.metrics.sample", {{"port", endpoint.port},
            {"status", sample.metrics_unavailable ? "unavailable" : "error"},
            {"sampled_at", std::chrono::duration_cast<Milliseconds>(metrics_now().time_since_epoch()).count()}});
    }
    for (const auto &warning : sample.warnings) {
        auto attrs = to_json(warning);
        attrs.set("kind", warning.code);
        if (warning.code == "backend_stalled" && sample.snapshot && sample.stall) {
            attrs.set("processing", sample.snapshot->metrics.requests_processing);
            attrs.set("deferred", sample.snapshot->metrics.requests_deferred);
            attrs.set("since_ms", *sample.stall->find("since_ms"));
        }
        runtime_events_->push("backend.warning", std::move(attrs));
    }
    std::lock_guard lock(mutex_);
    if (sample.snapshot)
        child_status_ = sample.snapshot->to_json();
    stall_status_ = sample.stall;
    std::erase_if(child_warnings_, [&](const BackendWarning &warning) {
        return (warning.code == "backend_stalled" && !sample.stall) ||
               (warning.code == "metrics_scrape_failed" && sample.snapshot);
    });
    for (const auto &warning : sample.warnings) {
        if (std::none_of(child_warnings_.begin(), child_warnings_.end(), [&](const BackendWarning &old) {
                return old.code == warning.code;
            }))
            child_warnings_.push_back(warning);
    }
    return sample.restart_requested && !options_.attached_endpoint;
}

void Supervisor::monitor_attached() {
    const auto endpoint = *options_.attached_endpoint;
    child_metrics_.reset(endpoint.port);
    log_diagnostics_.ready(options_.arguments);
    publish_diagnostics();
    {
        std::lock_guard lock(mutex_);
        port_ = endpoint.port;
        ChildSnapshot snapshot;
        snapshot.port = port_;
        child_status_ = snapshot.to_json();
        child_status_->set("sampled_at", nullptr);
        state_ = State::ready;
        wake_.notify_all();
    }
    auto next_sample = metrics_now();
    while (!shutdown_.cancelled()) {
        if (metrics_now() >= next_sample) {
            const auto sample_time = metrics_now();
            (void)sample_child(endpoint);
            next_sample = sample_time + std::max(options_.spill_guard.sample_interval, Milliseconds(5000));
        }
        pause(options_.health_poll_interval);
    }
    std::lock_guard lock(mutex_);
    state_ = State::stopped;
    port_ = 0;
    wake_.notify_all();
}

} // namespace sonder::inference::llamaserver
