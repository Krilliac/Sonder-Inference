#include <doctest/doctest.h>

#include <atomic>
#include <chrono>
#include <memory>
#include <thread>

#include "test_helpers.hpp"

using namespace sonder::inference;
using namespace std::chrono_literals;

TEST_SUITE("cancellation") {
TEST_CASE("tokens are cheap, sticky, and shared") {
    CancellationToken never;
    CHECK_FALSE(never.cancelled());
    CHECK_FALSE(never.can_be_cancelled());

    CancellationSource src;
    auto a = src.token();
    auto b = a;
    CHECK(a.can_be_cancelled());
    CHECK_FALSE(b.cancelled());
    src.cancel();
    src.cancel();  // idempotent
    CHECK(a.cancelled());
    CHECK(b.cancelled());
    CHECK(src.cancelled());
}

TEST_CASE("cancel from inside the stream callback") {
    sonder_test::Harness h;
    auto session = h.session(SamplingConfig::greedy(64));
    REQUIRE(session);
    int seen = 0;
    auto r = session->generate("cancel me", [&](const TokenChunk&) {
        if (++seen == 3) {
            session->cancel();
        }
        return true;
    });
    REQUIRE(r.ok());
    CHECK(r.value().outcome == RequestOutcome::cancelled);
    CHECK(r.value().stats.stop_reason == StopReason::cancelled);
    CHECK(r.value().stats.chunks == 3);
    CHECK(session->last_outcome() == RequestOutcome::cancelled);
    CHECK(session->state() == SessionState::idle);

    auto cancelled = h.events_of("request.cancelled");
    REQUIRE(cancelled.size() == 1);
    const auto& attrs = *cancelled[0].find("attributes");
    CHECK(attrs.find("outcome")->as_string() == "cancelled");
    CHECK(attrs.find("chunks")->as_int() == 3);
    REQUIRE(attrs.find("cancel_latency_ms") != nullptr);
    CHECK(attrs.find("cancel_latency_ms")->as_double() >= 0.0);
    CHECK(h.events_of("request.completed").empty());
}

TEST_CASE("cancel from another thread returns promptly") {
    MockBackendOptions slow;
    slow.token_delay = 50ms;
    slow.default_completion_tokens = 200;  // ~10 s if never cancelled
    sonder_test::Harness h(slow);
    auto session = h.session(SamplingConfig::greedy(200));
    REQUIRE(session);

    std::thread canceller([&] {
        std::this_thread::sleep_for(150ms);
        session->cancel();
    });
    const auto t0 = std::chrono::steady_clock::now();
    auto r = session->generate("slow request");
    const auto elapsed = std::chrono::steady_clock::now() - t0;
    canceller.join();
    REQUIRE(r.ok());
    CHECK(r.value().outcome == RequestOutcome::cancelled);
    CHECK(elapsed < 3s);
    CHECK(r.value().stats.chunks < 200);
}

TEST_CASE("cancel while idle does not poison the next request") {
    sonder_test::Harness h;
    auto session = h.session();
    REQUIRE(session);
    session->cancel();
    auto r = session->generate("after idle cancel");
    REQUIRE(r.ok());
    CHECK(r.value().outcome == RequestOutcome::completed);
}

TEST_CASE("close cancels an in-flight request and is terminal") {
    MockBackendOptions slow;
    slow.token_delay = 20ms;
    slow.default_completion_tokens = 500;
    sonder_test::Harness h(slow);
    auto session = h.session(SamplingConfig::greedy(500));
    REQUIRE(session);
    std::thread closer([&] {
        std::this_thread::sleep_for(100ms);
        session->close();
    });
    auto r = session->generate("closing");
    closer.join();
    REQUIRE(r.ok());
    CHECK(r.value().outcome == RequestOutcome::cancelled);
    CHECK(session->state() == SessionState::closed);
    CHECK(session->generate("again").status().code() == ErrorCode::invalid_state);
}

TEST_CASE("on_cancel invokes callbacks immediately on cancel and synchronizes unregistration") {
    // Default token never fires.
    CancellationToken never;
    std::atomic<int> never_fired{0};
    auto never_reg = never.on_cancel([&] { never_fired.fetch_add(1); });
    CHECK_FALSE(static_cast<bool>(never_reg));
    CHECK(never_fired.load() == 0);

    // Active token fires once on cancel; repeated cancel is idempotent.
    CancellationSource src;
    auto tok = src.token();
    std::atomic<int> fired{0};
    auto reg = tok.on_cancel([&] { fired.fetch_add(1); });
    CHECK(static_cast<bool>(reg));
    CHECK(fired.load() == 0);
    src.cancel();
    src.cancel();
    CHECK(fired.load() == 1);

    // Already-cancelled token fires synchronously inside on_cancel.
    std::atomic<int> late_fired{0};
    auto late_reg = tok.on_cancel([&] { late_fired.fetch_add(1); });
    CHECK_FALSE(static_cast<bool>(late_reg));
    CHECK(late_fired.load() == 1);

    // Unregistering before cancel prevents firing.
    CancellationSource src2;
    std::atomic<int> suppressed{0};
    {
        auto scoped = src2.token().on_cancel([&] { suppressed.fetch_add(1); });
        CHECK(static_cast<bool>(scoped));
    }
    src2.cancel();
    CHECK(suppressed.load() == 0);

    // Destroying a registration concurrently with cancel() waits until the
    // in-flight callback has completed.
    CancellationSource src3;
    std::atomic<bool> entered{false};
    std::atomic<bool> callback_done{false};
    auto reg3 = std::make_unique<CancellationRegistration>(src3.token().on_cancel([&] {
        entered.store(true, std::memory_order_release);
        std::this_thread::sleep_for(25ms);
        callback_done.store(true, std::memory_order_release);
    }));
    std::thread canceller([&] { src3.cancel(); });
    while (!entered.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }
    reg3.reset();
    CHECK(callback_done.load(std::memory_order_acquire));
    canceller.join();
}
}
