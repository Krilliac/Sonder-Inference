// Cancellable admission to the model lock (stdlib-only so it is unit-testable without llama.cpp).
//
// The llama.cpp model wrapper serializes generations behind a std::shared_mutex that is held for a
// whole generation. A request queued behind it used to block in lock() with no way out, so a client
// disconnect or deadline had no effect until the running generation finished. These helpers poll
// try_lock()/try_lock_shared() and re-check the caller's cancellation predicate between attempts.
//
// Ownership: on success the lock object owns the mutex; on false it owns nothing.
// Thread affinity: callable from any thread; `cancelled` must be safe to call concurrently.
// Cost: the uncontended path is a single try_lock; contention sleeps kPollInterval between attempts.
#pragma once

#include <chrono>
#include <mutex>
#include <shared_mutex>
#include <thread>

namespace sonder::backends::llamacpp {

inline constexpr std::chrono::milliseconds kModelLockPollInterval{2};

// Takes `m` exclusively. Returns false (lock empty) if `cancelled()` became true first.
template <class Cancelled>
[[nodiscard]] bool LockExclusiveCancellable(std::shared_mutex& m, std::unique_lock<std::shared_mutex>& out,
                                            Cancelled&& cancelled) {
    std::unique_lock<std::shared_mutex> lock(m, std::try_to_lock);
    while (!lock.owns_lock()) {
        if (cancelled()) return false;
        std::this_thread::sleep_for(kModelLockPollInterval);
        lock.try_lock();
    }
    out = std::move(lock);
    return true;
}

// Takes `m` shared. Returns false (lock empty) if `cancelled()` became true first.
template <class Cancelled>
[[nodiscard]] bool LockSharedCancellable(std::shared_mutex& m, std::shared_lock<std::shared_mutex>& out,
                                         Cancelled&& cancelled) {
    std::shared_lock<std::shared_mutex> lock(m, std::try_to_lock);
    while (!lock.owns_lock()) {
        if (cancelled()) return false;
        std::this_thread::sleep_for(kModelLockPollInterval);
        lock.try_lock();
    }
    out = std::move(lock);
    return true;
}

}  // namespace sonder::backends::llamacpp
