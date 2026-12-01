// Sonder Inference: cooperative cancellation.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace sonder::inference {

namespace detail {

struct CancellationState {
    std::atomic<bool> cancelled{false};
    std::mutex mu;
    std::condition_variable done_cv;
    bool firing = false;
    std::thread::id firing_thread{};
    std::uint64_t next_id = 1;
    std::vector<std::pair<std::uint64_t, std::function<void()>>> callbacks;

    void cancel() noexcept {
        if (cancelled.exchange(true, std::memory_order_acq_rel)) {
            return;
        }
        std::vector<std::pair<std::uint64_t, std::function<void()>>> pending;
        {
            std::lock_guard<std::mutex> lock(mu);
            pending.swap(callbacks);
            if (pending.empty()) {
                return;
            }
            firing = true;
            firing_thread = std::this_thread::get_id();
        }
        struct ResetFiring {
            CancellationState& state;
            ~ResetFiring() noexcept {
                {
                    std::lock_guard<std::mutex> lock(state.mu);
                    state.firing = false;
                    state.firing_thread = std::thread::id{};
                }
                state.done_cv.notify_all();
            }
        } reset_guard{*this};
        for (auto& [_, cb] : pending) {
            if (cb) {
                try {
                    cb();
                } catch (...) {
                }
            }
        }
    }

    std::uint64_t add_callback(std::function<void()> cb) {
        if (!cb) {
            return 0;
        }
        if (cancelled.load(std::memory_order_acquire)) {
            cb();
            return 0;
        }
        std::uint64_t id = 0;
        bool already_cancelled = false;
        {
            std::lock_guard<std::mutex> lock(mu);
            if (cancelled.load(std::memory_order_acquire)) {
                already_cancelled = true;
            } else {
                id = next_id++;
                callbacks.emplace_back(id, std::move(cb));
            }
        }
        if (already_cancelled) {
            cb();
            return 0;
        }
        return id;
    }

    void remove_callback(std::uint64_t id) noexcept {
        if (id == 0) {
            return;
        }
        std::unique_lock<std::mutex> lock(mu);
        for (std::size_t i = 0; i < callbacks.size(); ++i) {
            if (callbacks[i].first == id) {
                callbacks[i] = std::move(callbacks.back());
                callbacks.pop_back();
                return;
            }
        }
        // Not found in callbacks: cancel() already extracted it. Wait until any
        // in-flight callback invocation finishes (unless called re-entrantly from
        // the firing thread) so callers can safely destroy captured resources.
        if (firing && firing_thread != std::this_thread::get_id()) {
            done_cv.wait(lock, [this] { return !firing; });
        }
    }
};

}  // namespace detail

// RAII handle for a callback registered via CancellationToken::on_cancel().
// Destroying or resetting the registration unregisters the callback and, if
// cancel() is already firing it on another thread, waits until it returns.
class CancellationRegistration {
public:
    CancellationRegistration() = default;
    CancellationRegistration(const CancellationRegistration&) = delete;
    CancellationRegistration& operator=(const CancellationRegistration&) = delete;

    CancellationRegistration(CancellationRegistration&& other) noexcept
        : state_(std::move(other.state_)), id_(std::exchange(other.id_, 0)) {}

    CancellationRegistration& operator=(CancellationRegistration&& other) noexcept {
        if (this != &other) {
            reset();
            state_ = std::move(other.state_);
            id_ = std::exchange(other.id_, 0);
        }
        return *this;
    }

    ~CancellationRegistration() noexcept { reset(); }

    explicit operator bool() const noexcept { return id_ != 0 && static_cast<bool>(state_); }

    void reset() noexcept {
        if (state_ && id_ != 0) {
            state_->remove_callback(id_);
        }
        id_ = 0;
        state_.reset();
    }

private:
    friend class CancellationToken;
    CancellationRegistration(std::shared_ptr<detail::CancellationState> state, std::uint64_t id) noexcept
        : state_(std::move(state)), id_(id) {}

    std::shared_ptr<detail::CancellationState> state_;
    std::uint64_t id_ = 0;
};

// Read side of a cancellation flag. Cheap to copy and to poll from hot paths
// (one acquire atomic load). A default-constructed token is never cancelled.
class CancellationToken {
public:
    CancellationToken() = default;

    [[nodiscard]] bool cancelled() const noexcept {
        return state_ && state_->cancelled.load(std::memory_order_acquire);
    }
    [[nodiscard]] bool can_be_cancelled() const noexcept { return static_cast<bool>(state_); }

    // Registers a one-shot callback invoked immediately when the source is
    // cancelled (or synchronously if already cancelled). Returns an RAII
    // registration handle; empty if the token cannot be cancelled or fired now.
    [[nodiscard]] CancellationRegistration on_cancel(std::function<void()> cb) const {
        if (!state_ || !cb) {
            return {};
        }
        const std::uint64_t id = state_->add_callback(std::move(cb));
        if (id == 0) {
            return {};
        }
        return CancellationRegistration(state_, id);
    }

private:
    friend class CancellationSource;
    explicit CancellationToken(std::shared_ptr<detail::CancellationState> state) : state_(std::move(state)) {}
    std::shared_ptr<detail::CancellationState> state_;
};

// Write side. Cancellation is sticky and idempotent; safe from any thread.
class CancellationSource {
public:
    CancellationSource() : state_(std::make_shared<detail::CancellationState>()) {}

    void cancel() noexcept { state_->cancel(); }
    [[nodiscard]] bool cancelled() const noexcept { return state_->cancelled.load(std::memory_order_acquire); }
    [[nodiscard]] CancellationToken token() const { return CancellationToken(state_); }

private:
    std::shared_ptr<detail::CancellationState> state_;
};

}  // namespace sonder::inference
