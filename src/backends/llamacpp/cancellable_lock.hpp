// Cancellable, writer-preferring model lock (stdlib-only so it is unit-testable without llama.cpp).
//
// The llama.cpp model wrapper serializes generations behind a reader/writer lock that is held for a
// whole generation: shared for continuous-batching generations on a slots > 1 model, exclusive for
// slots == 1, checkpoint generations, embed, rerank and score. A request queued behind it must be
// able to leave when its client disconnects or its deadline passes, so the waits here re-check a
// cancellation predicate. std::shared_mutex cannot be waited on with a timeout, so this is a small
// mutex + condition-variable gate instead.
//
// Writer preference: once an exclusive waiter is queued, new shared acquisitions wait behind it, so
// overlapping shared holders cannot starve an exclusive waiter. (Polling try_lock() could: with two
// overlapping streams there may never be a moment with zero readers.) Hand-off is by notification,
// not by polling; the timed wait only bounds how late a cancellation is noticed. Waiters of the same
// kind are not ordered FIFO (neither is std::shared_mutex).
//
// Ownership: the mutex owns no resources besides its state. Not copyable or movable.
// Thread affinity: any thread. Not recursive: a thread that holds it (shared or exclusive) must not
// acquire it again, and the cancellation predicate must not touch this mutex (it is called with the
// internal state mutex held; it should be a cheap atomic read such as CancellationToken::cancelled).
// Cost: uncontended acquire/release is one std::mutex lock/unlock and no allocation.
#pragma once

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <shared_mutex>

namespace sonder::backends::llamacpp {

// Upper bound on how late a queued waiter notices that it was cancelled.
inline constexpr std::chrono::milliseconds kModelLockCancelPollInterval{5};

// Meets the standard SharedMutex requirements (lock/try_lock/unlock, lock_shared/try_lock_shared/
// unlock_shared), so std::unique_lock and std::shared_lock work with it, plus cancellable waits.
class CancellableSharedMutex {
public:
    CancellableSharedMutex() = default;
    CancellableSharedMutex(const CancellableSharedMutex&) = delete;
    CancellableSharedMutex& operator=(const CancellableSharedMutex&) = delete;
    ~CancellableSharedMutex() = default;

    void lock() {
        std::unique_lock<std::mutex> g(state_);
        ++writers_waiting_;
        writer_cv_.wait(g, [this] { return free_for_writer(); });
        --writers_waiting_;
        writer_ = true;
    }

    [[nodiscard]] bool try_lock() {
        std::lock_guard<std::mutex> g(state_);
        if (!free_for_writer()) return false;
        writer_ = true;
        return true;
    }

    void unlock() {
        bool wake_writer = false;
        {
            std::lock_guard<std::mutex> g(state_);
            writer_ = false;
            wake_writer = writers_waiting_ > 0;
        }
        // A queued writer goes next; readers only proceed when no writer is queued.
        if (wake_writer) {
            writer_cv_.notify_one();
        } else {
            reader_cv_.notify_all();
        }
    }

    void lock_shared() {
        std::unique_lock<std::mutex> g(state_);
        reader_cv_.wait(g, [this] { return free_for_reader(); });
        ++readers_;
    }

    [[nodiscard]] bool try_lock_shared() {
        std::lock_guard<std::mutex> g(state_);
        if (!free_for_reader()) return false;
        ++readers_;
        return true;
    }

    void unlock_shared() {
        bool wake_writer = false;
        {
            std::lock_guard<std::mutex> g(state_);
            --readers_;
            wake_writer = readers_ == 0 && writers_waiting_ > 0;
        }
        if (wake_writer) writer_cv_.notify_one();
    }

    // Takes the lock exclusively. Returns false (lock not taken) if `cancelled()` became true first.
    // While queued, it holds back new shared acquisitions; leaving on cancellation releases them.
    template <class Cancelled>
    [[nodiscard]] bool lock_cancellable(Cancelled&& cancelled) {
        std::unique_lock<std::mutex> g(state_);
        ++writers_waiting_;
        while (!free_for_writer()) {
            if (cancelled()) {
                --writers_waiting_;
                const bool release_readers = writers_waiting_ == 0 && !writer_;
                g.unlock();
                if (release_readers) reader_cv_.notify_all();
                return false;
            }
            writer_cv_.wait_for(g, kModelLockCancelPollInterval);
        }
        --writers_waiting_;
        writer_ = true;
        return true;
    }

    // Takes the lock shared. Returns false (lock not taken) if `cancelled()` became true first.
    template <class Cancelled>
    [[nodiscard]] bool lock_shared_cancellable(Cancelled&& cancelled) {
        std::unique_lock<std::mutex> g(state_);
        while (!free_for_reader()) {
            if (cancelled()) return false;
            reader_cv_.wait_for(g, kModelLockCancelPollInterval);
        }
        ++readers_;
        return true;
    }

private:
    // Callers hold state_.
    [[nodiscard]] bool free_for_writer() const noexcept { return !writer_ && readers_ == 0; }
    [[nodiscard]] bool free_for_reader() const noexcept { return !writer_ && writers_waiting_ == 0; }

    std::mutex state_;
    std::condition_variable writer_cv_;
    std::condition_variable reader_cv_;
    std::size_t readers_ = 0;          // current shared holders
    std::size_t writers_waiting_ = 0;  // queued exclusive waiters (blocking and cancellable)
    bool writer_ = false;              // an exclusive holder is inside
};

// Takes `m` exclusively into `out`. Returns false (`out` left empty) if `cancelled()` became true first.
template <class Cancelled>
[[nodiscard]] bool LockExclusiveCancellable(CancellableSharedMutex& m, std::unique_lock<CancellableSharedMutex>& out,
                                            Cancelled&& cancelled) {
    if (!m.lock_cancellable(cancelled)) return false;
    out = std::unique_lock<CancellableSharedMutex>(m, std::adopt_lock);
    return true;
}

// Takes `m` shared into `out`. Returns false (`out` left empty) if `cancelled()` became true first.
template <class Cancelled>
[[nodiscard]] bool LockSharedCancellable(CancellableSharedMutex& m, std::shared_lock<CancellableSharedMutex>& out,
                                         Cancelled&& cancelled) {
    if (!m.lock_shared_cancellable(cancelled)) return false;
    out = std::shared_lock<CancellableSharedMutex>(m, std::adopt_lock);
    return true;
}

}  // namespace sonder::backends::llamacpp
