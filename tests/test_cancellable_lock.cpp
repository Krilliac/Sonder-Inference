// Cancellable, writer-preferring model lock (stdlib-only; backends/llamacpp/cancellable_lock.hpp).
#include <atomic>
#include <chrono>
#include <mutex>
#include <shared_mutex>
#include <thread>
#include <vector>

#include "backends/llamacpp/cancellable_lock.hpp"
#include <doctest/doctest.h>

using namespace sonder::backends::llamacpp;
using ModelMutex = CancellableSharedMutex;
using Clock = std::chrono::steady_clock;

namespace {

// Waits until `done` is true or `limit` passes; returns `done`.
bool WaitFor(const std::atomic<bool>& done, Clock::duration limit) {
    const auto deadline = Clock::now() + limit;
    while (!done.load() && Clock::now() < deadline) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    return done.load();
}

}  // namespace

TEST_CASE("cancellable lock: uncontended exclusive and shared acquisition succeeds") {
    ModelMutex m;
    std::unique_lock<ModelMutex> ex;
    CHECK(LockExclusiveCancellable(m, ex, [] { return false; }));
    CHECK(ex.owns_lock());
    ex.unlock();
    std::shared_lock<ModelMutex> sh;
    CHECK(LockSharedCancellable(m, sh, [] { return false; }));
    CHECK(sh.owns_lock());
    std::shared_lock<ModelMutex> sh2;  // shared holders coexist
    CHECK(LockSharedCancellable(m, sh2, [] { return false; }));
    CHECK_FALSE(m.try_lock());
}

TEST_CASE("cancellable lock: works with the standard lock types and try_lock") {
    ModelMutex m;
    {
        std::unique_lock<ModelMutex> ex(m);
        CHECK_FALSE(m.try_lock_shared());
    }
    {
        std::shared_lock<ModelMutex> a(m);
        std::shared_lock<ModelMutex> b(m, std::try_to_lock);
        CHECK(b.owns_lock());
        CHECK_FALSE(m.try_lock());
    }
    CHECK(m.try_lock());
    m.unlock();
}

TEST_CASE("cancellable lock: a queued waiter returns promptly when cancelled while the lock is held") {
    ModelMutex m;
    std::unique_lock<ModelMutex> holder(m);  // request A is generating
    std::atomic<bool> cancel{false};
    std::atomic<bool> got{true};
    std::atomic<bool> owned{true};
    Clock::duration waited{};
    std::thread waiter([&] {
        std::unique_lock<ModelMutex> lock;
        const auto t0 = Clock::now();
        got = LockExclusiveCancellable(m, lock, [&] { return cancel.load(); });
        waited = Clock::now() - t0;
        owned = lock.owns_lock();
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    cancel = true;  // request B is cancelled while A still holds the lock
    waiter.join();
    CHECK_FALSE(got.load());
    CHECK_FALSE(owned.load());
    CHECK(waited < std::chrono::seconds(2));
    CHECK(holder.owns_lock());
}

TEST_CASE("cancellable lock: a shared waiter blocked behind a writer is cancellable and then admitted") {
    ModelMutex m;
    std::unique_lock<ModelMutex> writer(m);
    std::atomic<bool> cancel{false};
    std::shared_lock<ModelMutex> sh;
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

// The finding's liveness case: overlapping shared holders (concurrent chats on a slots > 1 model) must
// not starve an exclusive waiter (embed, rerank, score, checkpoint generation). The readers below always
// keep at least one shared holder inside: each releases only once another reader is in (or after a 50 ms
// cap), then re-enters at once. A waiter that polls try_lock() never sees a free lock here; a writer that
// blocks new readers is admitted when the readers already inside leave.
TEST_CASE("cancellable lock: an exclusive waiter is admitted under continuous overlapping shared load") {
    ModelMutex m;
    std::atomic<bool> stop{false};
    std::atomic<int> holders{0};
    std::atomic<int> entries{0};
    std::vector<std::thread> readers;
    for (int i = 0; i < 3; ++i) {
        readers.emplace_back([&] {
            while (!stop.load()) {
                std::shared_lock<ModelMutex> sh(m);
                holders.fetch_add(1);
                entries.fetch_add(1);
                const auto t0 = Clock::now();
                while (holders.load() < 2 && !stop.load() && Clock::now() - t0 < std::chrono::milliseconds(50)) {
                    std::this_thread::yield();
                }
                holders.fetch_sub(1);
            }
        });
    }
    // Let the readers reach steady overlapping load first.
    const auto warm = Clock::now() + std::chrono::seconds(5);
    while (entries.load() < 100 && Clock::now() < warm) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    REQUIRE(entries.load() >= 100);

    const auto t0 = Clock::now();
    const auto deadline = t0 + std::chrono::seconds(3);
    std::unique_lock<ModelMutex> ex;
    const bool got = LockExclusiveCancellable(m, ex, [&] { return Clock::now() > deadline; });
    const auto waited = Clock::now() - t0;
    const int holders_while_exclusive = holders.load();
    stop = true;
    if (ex.owns_lock()) ex.unlock();
    for (std::thread& t : readers) t.join();
    CHECK(got);
    CHECK(holders_while_exclusive == 0);
    CHECK(waited < std::chrono::seconds(2));
}

TEST_CASE("cancellable lock: a cancelled writer releases the readers it was holding back") {
    ModelMutex m;
    std::shared_lock<ModelMutex> inside(m);  // a reader is in, so the writer must wait
    std::atomic<bool> cancel{false};
    std::atomic<bool> writer_got{true};
    std::atomic<bool> writer_done{false};
    std::thread writer([&] {
        std::unique_lock<ModelMutex> ex;
        writer_got = LockExclusiveCancellable(m, ex, [&] { return cancel.load(); });
        writer_done = true;
    });
    // Once the writer is queued, new readers are refused.
    const auto deadline = Clock::now() + std::chrono::seconds(5);
    bool queued = false;
    while (!queued && Clock::now() < deadline) {
        if (m.try_lock_shared()) {
            m.unlock_shared();
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        } else {
            queued = true;
        }
    }
    REQUIRE(queued);
    std::atomic<bool> admitted{false};
    std::thread late_reader([&] {
        std::shared_lock<ModelMutex> sh(m);  // blocking acquire: woken only by a notification
        admitted = true;
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    CHECK_FALSE(admitted.load());  // writer preference: the late reader waits behind the queued writer
    cancel = true;
    writer.join();
    CHECK(writer_done.load());
    CHECK_FALSE(writer_got.load());
    const bool woke = WaitFor(admitted, std::chrono::seconds(2));
    CHECK(woke);
    if (!woke) {  // unblock the late reader so a failure reports instead of hanging
        inside.unlock();
        m.lock();
        m.unlock();
    }
    late_reader.join();
}

TEST_CASE("cancellable lock: a blocking writer is handed the lock on release") {
    ModelMutex m;
    std::unique_lock<ModelMutex> holder(m);
    std::atomic<bool> got{false};
    std::thread waiter([&] {
        std::unique_lock<ModelMutex> ex(m);  // non-cancellable lock(): no polling, woken by unlock()
        got = true;
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    CHECK_FALSE(got.load());
    holder.unlock();
    const bool woke = WaitFor(got, std::chrono::seconds(2));
    CHECK(woke);
    if (!woke && m.try_lock()) m.unlock();  // a stray notify so a failure reports instead of hanging
    waiter.join();
}
