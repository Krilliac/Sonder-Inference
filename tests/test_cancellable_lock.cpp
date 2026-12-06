// Cancellable model-lock admission (stdlib-only).
#include <atomic>
#include <chrono>
#include <mutex>
#include <shared_mutex>
#include <thread>

#include "backends/llamacpp/cancellable_lock.hpp"
#include <doctest/doctest.h>

using namespace sonder::backends::llamacpp;

TEST_CASE("cancellable lock: uncontended exclusive and shared acquisition succeeds") {
    std::shared_mutex m;
    std::unique_lock<std::shared_mutex> ex;
    CHECK(LockExclusiveCancellable(m, ex, [] { return false; }));
    CHECK(ex.owns_lock());
    ex.unlock();
    std::shared_lock<std::shared_mutex> sh;
    CHECK(LockSharedCancellable(m, sh, [] { return false; }));
    CHECK(sh.owns_lock());
}

TEST_CASE("cancellable lock: a queued waiter returns promptly when cancelled while the lock is held") {
    std::shared_mutex m;
    std::unique_lock<std::shared_mutex> holder(m);  // request A is generating
    std::atomic<bool> cancel{false};
    std::atomic<bool> got{true};
    std::chrono::steady_clock::duration waited{};
    std::thread waiter([&] {
        std::unique_lock<std::shared_mutex> lock;
        const auto t0 = std::chrono::steady_clock::now();
        got = LockExclusiveCancellable(m, lock, [&] { return cancel.load(); });
        waited = std::chrono::steady_clock::now() - t0;
        CHECK_FALSE(lock.owns_lock());
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    cancel = true;  // request B is cancelled while A still holds the lock
    waiter.join();
    CHECK_FALSE(got.load());
    CHECK(waited < std::chrono::seconds(2));
    CHECK(holder.owns_lock());
}

TEST_CASE("cancellable lock: a shared waiter blocked behind a writer is cancellable and then admitted") {
    std::shared_mutex m;
    std::unique_lock<std::shared_mutex> writer(m);
    std::atomic<bool> cancel{false};
    std::shared_lock<std::shared_mutex> sh;
    std::thread canceller([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        cancel = true;
    });
    CHECK_FALSE(LockSharedCancellable(m, sh, [&] { return cancel.load(); }));
    canceller.join();
    writer.unlock();
    CHECK(LockSharedCancellable(m, sh, [] { return false; }));
    CHECK(sh.owns_lock());
}
