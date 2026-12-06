// Pure unit tests for the native backend's physical KV telemetry: byte maths per
// KV type, the usage rate limiter, event shapes and the bounded queue. No model.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "kv_sequence_events.hpp"
#include "kv_telemetry.hpp"
#include "llamacpp_internal.hpp"
#include "sonder/inference/backends/llamacpp.hpp"
#include "sonder/inference/engine.hpp"
#include "sonder/inference/json.hpp"
#include <doctest/doctest.h>

using namespace sonder::backends::llamacpp;

namespace {

std::int64_t GetInt(const KvEvent& ev, std::string_view key) {
    const KvAttrValue* v = ev.Find(key);
    REQUIRE_MESSAGE(v != nullptr, "missing attr " << std::string(key) << " in " << ev.type);
    const auto* p = std::get_if<std::int64_t>(v);
    REQUIRE_MESSAGE(p != nullptr, "attr " << std::string(key) << " is not an int");
    return *p;
}
std::string GetStr(const KvEvent& ev, std::string_view key) {
    const KvAttrValue* v = ev.Find(key);
    REQUIRE_MESSAGE(v != nullptr, "missing attr " << std::string(key) << " in " << ev.type);
    const auto* p = std::get_if<std::string>(v);
    REQUIRE_MESSAGE(p != nullptr, "attr " << std::string(key) << " is not a string");
    return *p;
}
double GetNum(const KvEvent& ev, std::string_view key) {
    const KvAttrValue* v = ev.Find(key);
    REQUIRE_MESSAGE(v != nullptr, "missing attr " << std::string(key) << " in " << ev.type);
    const auto* p = std::get_if<double>(v);
    REQUIRE_MESSAGE(p != nullptr, "attr " << std::string(key) << " is not a number");
    return *p;
}
bool GetBool(const KvEvent& ev, std::string_view key) {
    const KvAttrValue* v = ev.Find(key);
    REQUIRE_MESSAGE(v != nullptr, "missing attr " << std::string(key) << " in " << ev.type);
    const auto* p = std::get_if<bool>(v);
    REQUIRE_MESSAGE(p != nullptr, "attr " << std::string(key) << " is not a bool");
    return *p;
}

KvPoolConfig SamplePool() {
    KvPoolConfig c;
    c.n_ctx = 8192;
    c.n_ctx_seq = 2048;
    c.n_seq = 4;
    c.kv_unified = false;
    c.type_k = "q8_0";
    c.type_v = "f16";
    c.bytes_per_token = 1000;
    c.bytes_per_token_source = "estimate";
    c.device = "gpu";
    return c;
}

}  // namespace

TEST_CASE("kv telemetry: row bytes for every supported KV type") {
    struct Row {
        const char* type;
        std::uint64_t n;
        std::uint64_t bytes;
    };
    const Row rows[] = {
        {"f32", 128, 512},   {"f16", 128, 256},   {"bf16", 128, 256}, {"q8_0", 128, 136},
        {"q4_0", 128, 72},   {"q4_1", 128, 80},   {"q5_0", 128, 88},  {"q5_1", 128, 96},
        {"iq4_nl", 128, 72}, {"f16", 1, 2},       {"f32", 0, 0},
    };
    for (const auto& r : rows) {
        const auto got = KvRowBytes(r.type, r.n);
        INFO(r.type << " n=" << r.n);
        REQUIRE(got.has_value());
        CHECK(*got == r.bytes);
    }
    // Quantised types need whole blocks of 32 elements.
    CHECK_FALSE(KvRowBytes("q8_0", 100).has_value());
    CHECK_FALSE(KvRowBytes("q4_0", 33).has_value());
    // Unknown or non-cache types.
    CHECK_FALSE(KvRowBytes("q2_k", 256).has_value());
    CHECK_FALSE(KvRowBytes("", 128).has_value());
    CHECK_FALSE(KvRowBytes("F16", 128).has_value());
    // A row that does not fit in 64 bits is refused, not wrapped.
    CHECK_FALSE(KvRowBytes("f32", std::uint64_t{1} << 62).has_value());
    CHECK_FALSE(KvRowBytes("q8_0", std::numeric_limits<std::uint64_t>::max() - 31).has_value());
}

TEST_CASE("kv telemetry: bytes per token") {
    KvShape s;
    s.n_layer_kv = 32;
    s.n_embd_k_gqa = 1024;
    s.n_embd_v_gqa = 1024;
    CHECK(KvBytesPerToken(s, "f16", "f16") == std::optional<std::uint64_t>(32u * (2048u + 2048u)));
    CHECK(KvBytesPerToken(s, "f32", "f32") == std::optional<std::uint64_t>(32u * (4096u + 4096u)));
    // q8_0 K (32 blocks of 34 B = 1088) + q4_0 V (32 blocks of 18 B = 576).
    CHECK(KvBytesPerToken(s, "q8_0", "q4_0") == std::optional<std::uint64_t>(32u * (1088u + 576u)));
    // K and V widths may differ (MLA-style models).
    s.n_embd_v_gqa = 512;
    CHECK(KvBytesPerToken(s, "f16", "f16") == std::optional<std::uint64_t>(32u * (2048u + 1024u)));
    // No token-indexed layers: a valid, zero answer.
    s.n_layer_kv = 0;
    CHECK(KvBytesPerToken(s, "f16", "f16") == std::optional<std::uint64_t>(0u));
    // Bad inputs.
    s.n_layer_kv = 4;
    CHECK_FALSE(KvBytesPerToken(s, "f16", "bogus").has_value());
    s.n_embd_k_gqa = 100;  // not a multiple of 32
    CHECK_FALSE(KvBytesPerToken(s, "q8_0", "f16").has_value());
    // Overflow across layers is refused.
    s.n_embd_k_gqa = std::uint64_t{1} << 50;
    s.n_embd_v_gqa = std::uint64_t{1} << 50;
    s.n_layer_kv = std::numeric_limits<std::uint32_t>::max();
    CHECK_FALSE(KvBytesPerToken(s, "f32", "f32").has_value());
}

TEST_CASE("kv telemetry: kv.pool.configured shape") {
    const KvEvent ev = MakeKvPoolConfiguredEvent(SamplePool());
    CHECK(ev.type == "kv.pool.configured");
    CHECK(GetStr(ev, "scope") == "physical");
    CHECK(GetInt(ev, "n_ctx") == 8192);
    CHECK(GetInt(ev, "n_ctx_seq") == 2048);
    CHECK(GetInt(ev, "n_seq") == 4);
    CHECK_FALSE(GetBool(ev, "kv_unified"));
    CHECK(GetStr(ev, "type_k") == "q8_0");
    CHECK(GetStr(ev, "type_v") == "f16");
    CHECK(GetInt(ev, "bytes_per_token") == 1000);
    CHECK(GetStr(ev, "bytes_per_token_source") == "estimate");
    CHECK(GetInt(ev, "total_bytes") == 8192 * 1000);
    CHECK(GetStr(ev, "device") == "gpu");
    CHECK(ev.Find("nope") == nullptr);
}

TEST_CASE("kv telemetry: kv.pool.configured with unknown bytes and huge values") {
    KvPoolConfig c = SamplePool();
    c.bytes_per_token = 0;
    c.bytes_per_token_source = "unavailable";
    const KvEvent ev = MakeKvPoolConfiguredEvent(c);
    CHECK(GetInt(ev, "bytes_per_token") == 0);
    CHECK(GetInt(ev, "total_bytes") == 0);
    CHECK(GetStr(ev, "bytes_per_token_source") == "unavailable");

    // n_ctx * bytes_per_token saturates instead of wrapping; values beyond
    // int64 are clamped so JSON never sees a negative size.
    c.n_ctx = std::numeric_limits<std::uint64_t>::max();
    c.bytes_per_token = std::numeric_limits<std::uint64_t>::max();
    const KvEvent big = MakeKvPoolConfiguredEvent(c);
    CHECK(GetInt(big, "n_ctx") == std::numeric_limits<std::int64_t>::max());
    CHECK(GetInt(big, "bytes_per_token") == std::numeric_limits<std::int64_t>::max());
    CHECK(GetInt(big, "total_bytes") == std::numeric_limits<std::int64_t>::max());
}

TEST_CASE("kv telemetry: kv.usage shape and byte maths") {
    const KvEvent ev = MakeKvUsageEvent(KvUsageSample{1000, 4000}, 512);
    CHECK(ev.type == "kv.usage");
    CHECK(GetStr(ev, "scope") == "physical");
    CHECK(GetInt(ev, "cells_used") == 1000);
    CHECK(GetInt(ev, "cells_total") == 4000);
    CHECK(GetInt(ev, "bytes_used") == 1000 * 512);
    CHECK(GetInt(ev, "bytes_total") == 4000 * 512);
    CHECK(GetNum(ev, "occupancy") == doctest::Approx(0.25));

    // Zero total: no division by zero.
    const KvEvent z = MakeKvUsageEvent(KvUsageSample{0, 0}, 512);
    CHECK(GetNum(z, "occupancy") == doctest::Approx(0.0));
    // Over-full is reported raw but occupancy is capped at 1.
    const KvEvent over = MakeKvUsageEvent(KvUsageSample{5000, 4000}, 1);
    CHECK(GetInt(over, "cells_used") == 5000);
    CHECK(GetNum(over, "occupancy") == doctest::Approx(1.0));
    // Unknown bytes per token (0) gives zero byte figures, not garbage.
    const KvEvent nb = MakeKvUsageEvent(KvUsageSample{10, 20}, 0);
    CHECK(GetInt(nb, "bytes_used") == 0);
    CHECK(GetInt(nb, "bytes_total") == 0);
}

TEST_CASE("kv telemetry: kv.evicted and kv.shifted shapes") {
    const KvEvent ev = MakeKvEvictedEvent(3, 1500, 100, "idle_lru");
    CHECK(ev.type == "kv.evicted");
    CHECK(GetStr(ev, "scope") == "physical");
    CHECK(GetInt(ev, "seq_id") == 3);
    CHECK(GetInt(ev, "tokens") == 1500);
    CHECK(GetInt(ev, "bytes") == 150000);
    CHECK(GetStr(ev, "reason") == "idle_lru");

    const KvEvent sh = MakeKvShiftedEvent(2, 4, 1028, -1024, 1024, 100);
    CHECK(sh.type == "kv.shifted");
    CHECK(GetStr(sh, "scope") == "physical");
    CHECK(GetInt(sh, "seq_id") == 2);
    CHECK(GetInt(sh, "p0") == 4);
    CHECK(GetInt(sh, "p1") == 1028);
    CHECK(GetInt(sh, "delta") == -1024);
    CHECK(GetInt(sh, "tokens_discarded") == 1024);
    CHECK(GetInt(sh, "bytes_discarded") == 102400);
}

TEST_CASE("kv telemetry: limiter needs both the token count and the interval") {
    KvUsageLimiter lim(100, 500);
    // The first observation is always allowed.
    CHECK(lim.TryAcquire(10'000));

    // Interval met, tokens not.
    lim.AddTokens(99);
    CHECK_FALSE(lim.WouldAllow(11'000));
    CHECK_FALSE(lim.TryAcquire(11'000));
    // Tokens met, interval not.
    lim.AddTokens(1);
    CHECK_FALSE(lim.WouldAllow(10'499));
    CHECK_FALSE(lim.TryAcquire(10'499));
    // Both met: exactly at the boundary is allowed.
    CHECK(lim.WouldAllow(10'500));
    CHECK(lim.TryAcquire(10'500));
    // The window restarted: tokens were reset.
    CHECK_FALSE(lim.TryAcquire(20'000));
    lim.AddTokens(100);
    CHECK(lim.TryAcquire(20'000));
}

TEST_CASE("kv telemetry: limiter edge cases") {
    {
        KvUsageLimiter lim(100, 500);
        lim.AddTokens(1000);
        CHECK(lim.TryAcquire(0));  // first call, at time zero
        lim.AddTokens(1000);
        // A clock that steps backwards counts as zero elapsed time.
        CHECK_FALSE(lim.TryAcquire(0));
        CHECK(lim.TryAcquire(500));
    }
    {
        KvUsageLimiter lim(0, 0);  // no limits: every observation passes
        CHECK(lim.TryAcquire(5));
        CHECK(lim.TryAcquire(5));
    }
    {
        KvUsageLimiter lim(10, 500);
        CHECK(lim.TryAcquire(1000));
        lim.AddTokens(std::numeric_limits<std::uint64_t>::max());
        lim.AddTokens(std::numeric_limits<std::uint64_t>::max());  // saturates, no wrap to a small value
        CHECK(lim.TryAcquire(1500));
    }
    {
        KvUsageLimiter lim;  // defaults: 64 tokens, 500 ms
        CHECK(lim.TryAcquire(0));
        lim.AddTokens(KvUsageLimiter::kDefaultMinTokens);
        CHECK_FALSE(lim.TryAcquire(KvUsageLimiter::kDefaultMinIntervalMs - 1));
        CHECK(lim.TryAcquire(KvUsageLimiter::kDefaultMinIntervalMs));
        lim.Reset();
        CHECK(lim.TryAcquire(KvUsageLimiter::kDefaultMinIntervalMs));  // first again after a reset
    }
}

TEST_CASE("kv telemetry: Configure queues kv.pool.configured with observed_ms") {
    KvTelemetry kv;
    CHECK(kv.BytesPerToken() == 0);
    kv.Configure(SamplePool(), 1234);
    CHECK(kv.BytesPerToken() == 1000);
    auto evs = kv.Drain();
    REQUIRE(evs.size() == 1);
    CHECK(evs[0].type == "kv.pool.configured");
    CHECK(GetInt(evs[0], "observed_ms") == 1234);
    CHECK(kv.Drain().empty());
}

TEST_CASE("kv telemetry: usage is a coalesced gauge and the last state is never lost") {
    KvTelemetryOptions opt;
    opt.min_tokens = 100;
    opt.min_interval_ms = 500;
    KvTelemetry kv(opt);
    kv.Configure(SamplePool(), 0);
    (void)kv.Drain();

    // First observation passes the limiter.
    CHECK(kv.WantsUsageSample(1000));
    kv.ObserveUsage(KvUsageSample{10, 8192}, 1000);
    // Subsequent ones inside the window are suppressed...
    kv.OnTokens(5);
    CHECK_FALSE(kv.WantsUsageSample(1100));
    kv.ObserveUsage(KvUsageSample{20, 8192}, 1100);
    kv.ObserveUsage(KvUsageSample{30, 8192}, 1200);

    // ...but Drain still reports the newest state, exactly once.
    auto evs = kv.Drain();
    REQUIRE(evs.size() == 1);
    CHECK(evs[0].type == "kv.usage");
    CHECK(GetInt(evs[0], "cells_used") == 30);
    CHECK(GetInt(evs[0], "observed_ms") == 1200);
    CHECK(GetInt(evs[0], "bytes_used") == 30 * 1000);
    CHECK(kv.Drain().empty());

    // Two allowed observations between drains collapse to the newest one.
    kv.OnTokens(100);
    CHECK(kv.WantsUsageSample(2000));
    kv.ObserveUsage(KvUsageSample{100, 8192}, 2000);
    kv.OnTokens(100);
    CHECK(kv.WantsUsageSample(2600));
    kv.ObserveUsage(KvUsageSample{200, 8192}, 2600);
    evs = kv.Drain();
    REQUIRE(evs.size() == 1);
    CHECK(GetInt(evs[0], "cells_used") == 200);
}

TEST_CASE("kv telemetry: discrete events keep order, usage comes last, queue is bounded") {
    KvTelemetryOptions opt;
    opt.max_queued_events = 3;
    KvTelemetry kv(opt);
    kv.Configure(SamplePool(), 1);
    kv.ObserveUsage(KvUsageSample{1, 2}, 2);
    kv.NoteEvicted(0, 10, "idle_lru", 3);
    kv.NoteShifted(1, 0, 8, -8, 8, 4);

    auto evs = kv.Drain();
    REQUIRE(evs.size() == 4);
    CHECK(evs[0].type == "kv.pool.configured");
    CHECK(evs[1].type == "kv.evicted");
    CHECK(GetInt(evs[1], "observed_ms") == 3);
    CHECK(evs[2].type == "kv.shifted");
    CHECK(evs[3].type == "kv.usage");
    CHECK(kv.Dropped() == 0);

    // Over the bound the NEWEST discrete events are dropped (the configured
    // event always survives) and counted.
    kv.Configure(SamplePool(), 10);
    for (int i = 0; i < 5; ++i) kv.NoteEvicted(i, 1, "idle_lru", 11);
    CHECK(kv.Dropped() == 3);
    evs = kv.Drain();
    REQUIRE(evs.size() == 3);
    CHECK(evs[0].type == "kv.pool.configured");
    CHECK(GetInt(evs[1], "seq_id") == 0);
    CHECK(GetInt(evs[2], "seq_id") == 1);
    // The bound frees up after a drain.
    kv.NoteEvicted(9, 1, "idle_lru", 12);
    CHECK(kv.Drain().size() == 1);
}

TEST_CASE("kv telemetry: bytes use the configured bytes_per_token, unknown gives zero") {
    KvTelemetry kv;
    KvPoolConfig c = SamplePool();
    c.bytes_per_token = 0;
    kv.Configure(c, 0);
    (void)kv.Drain();
    kv.NoteEvicted(0, 50, "idle_lru", 1);
    auto evs = kv.Drain();
    REQUIRE(evs.size() == 1);
    CHECK(GetInt(evs[0], "bytes") == 0);
    CHECK(GetInt(evs[0], "tokens") == 50);

    c.bytes_per_token = 64;
    kv.Configure(c, 2);
    (void)kv.Drain();
    kv.NoteEvicted(0, 50, "idle_lru", 3);
    evs = kv.Drain();
    REQUIRE(evs.size() == 1);
    CHECK(GetInt(evs[0], "bytes") == 3200);
}

TEST_CASE("kv telemetry: concurrent producers and a drainer") {
    KvTelemetry kv;
    kv.Configure(SamplePool(), 0);
    std::atomic<bool> stop{false};
    std::atomic<std::uint64_t> drained_usage{0};
    std::thread drainer([&] {
        while (!stop.load()) {
            for (const auto& e : kv.Drain()) {
                if (e.type == "kv.usage") drained_usage.fetch_add(1);
            }
        }
    });
    std::vector<std::thread> producers;
    for (int t = 0; t < 4; ++t) {
        producers.emplace_back([&kv, t] {
            for (std::uint64_t i = 0; i < 2000; ++i) {
                kv.OnTokens(1);
                if (kv.WantsUsageSample(i)) kv.ObserveUsage(KvUsageSample{i, 4096}, i);
                if (i % 100 == 0) kv.NoteEvicted(t, i, "idle_lru", i);
            }
        });
    }
    for (auto& p : producers) p.join();
    stop.store(true);
    drainer.join();
    // Whatever interleaving happened, a final drain empties the queue and the
    // newest usage observation was delivered at some point.
    std::uint64_t usage = drained_usage.load();
    for (const auto& e : kv.Drain()) {
        if (e.type == "kv.usage") ++usage;
    }
    CHECK(kv.Drain().empty());
    CHECK(usage > 0);
}

// ---------------------------------------------------------------------------
// Engine wiring: events a backend queues in BackendRuntimeStatus::take_events
// reach the telemetry bus, and `kv.*` ones are standard-level.
// ---------------------------------------------------------------------------

namespace {

using sonder::inference::Backend;
using sonder::inference::BackendCapabilities;
using sonder::inference::BackendModel;
using sonder::inference::BackendRuntimeStatus;
using sonder::inference::Engine;
using sonder::inference::EngineOptions;
using sonder::inference::ErrorCode;
using sonder::inference::MemoryTelemetrySink;
using sonder::inference::ModelDescriptor;
using sonder::inference::ModelLoadOptions;
using sonder::inference::Result;
using sonder::inference::SchedulingOptions;
using sonder::inference::Status;
using sonder::inference::TelemetryLevel;
namespace json = sonder::inference::json;

// Reports one kv.usage and one non-kv event through take_events, once.
class EventBackend final : public Backend {
public:
    std::string name() const override { return "fake-kv"; }
    std::string description() const override { return "fake backend that queues runtime events"; }
    BackendCapabilities capabilities() const override { return {}; }
    Result<std::string> probe() override { return std::string("ok"); }
    Result<std::vector<ModelDescriptor>> list_models() override { return std::vector<ModelDescriptor>{}; }
    Result<std::shared_ptr<BackendModel>> load_model(const ModelLoadOptions&) override {
        return Status(ErrorCode::unsupported, "fake backend loads nothing");
    }
    std::optional<BackendRuntimeStatus> runtime_status() const override {
        BackendRuntimeStatus status;
        status.take_events = [sent = sent_] {
            std::vector<std::pair<std::string, json::Object>> out;
            if (!sent->exchange(true)) {
                out.emplace_back("kv.usage", json::Object{{"cells_used", 5}, {"scope", "physical"}});
                out.emplace_back("kv.pool.configured", json::Object{{"n_ctx", 4096}, {"scope", "physical"}});
                out.emplace_back("backend.fake.marker", json::Object{});
            }
            return out;
        };
        return status;
    }

private:
    std::shared_ptr<std::atomic<bool>> sent_ = std::make_shared<std::atomic<bool>>(false);
};

// Event types seen on the bus once the marker (a metrics-level event from the same
// drain) has arrived, so an absent kv.* event proves the level filter, not a missed drain.
std::set<std::string> RunEngineAndCollect(TelemetryLevel level, std::vector<json::Value>* kv_usage_events = nullptr) {
    auto sink = std::make_shared<MemoryTelemetrySink>();
    EngineOptions eo;
    eo.telemetry.level = level;
    eo.telemetry_sinks.push_back(sink);
    eo.sample_devices_on_start = false;
    eo.sample_gpu_devices = false;
    eo.device_sample_interval = std::chrono::milliseconds{10};
    std::set<std::string> types;
    {
        Engine engine(eo);
        REQUIRE(engine.register_backend(std::make_shared<EventBackend>()).ok());
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (std::chrono::steady_clock::now() < deadline) {
            engine.telemetry().flush();
            types.clear();
            for (const auto& line : sink->lines()) {
                const auto parsed = json::parse(line);
                if (!parsed.ok()) continue;
                const std::string type = parsed.value().find("event_type")->as_string();
                types.insert(type);
                if (kv_usage_events != nullptr && type == "kv.usage") kv_usage_events->push_back(parsed.value());
            }
            if (types.count("backend.fake.marker") != 0) break;
            std::this_thread::sleep_for(std::chrono::milliseconds{10});
        }
    }
    return types;
}

}  // namespace

TEST_CASE("kv telemetry: engine emits backend kv events at standard level") {
    std::vector<json::Value> usage;
    const auto types = RunEngineAndCollect(TelemetryLevel::standard, &usage);
    REQUIRE(types.count("backend.fake.marker") == 1);
    CHECK(types.count("kv.usage") == 1);
    CHECK(types.count("kv.pool.configured") == 1);
    REQUIRE(usage.size() == 1);
    const auto* attrs = usage[0].find("attributes");
    REQUIRE(attrs != nullptr);
    CHECK(attrs->find("backend")->as_string() == "fake-kv");
    CHECK(attrs->find("scope")->as_string() == "physical");
    CHECK(attrs->find("cells_used")->as_int() == 5);
}

TEST_CASE("kv telemetry: engine drops backend kv events at metrics level but keeps other events") {
    const auto types = RunEngineAndCollect(TelemetryLevel::metrics);
    // The marker arrived (the drain ran) ...
    REQUIRE(types.count("backend.fake.marker") == 1);
    // ... and the kv.* events from that same drain were filtered by level.
    CHECK(types.count("kv.usage") == 0);
    CHECK(types.count("kv.pool.configured") == 0);
}

TEST_CASE("scheduler.configured carries the logical KV capacity in tokens") {
    auto sink = std::make_shared<MemoryTelemetrySink>();
    EngineOptions eo;
    eo.telemetry_sinks.push_back(sink);
    eo.sample_devices_on_start = false;
    eo.sample_gpu_devices = false;
    eo.device_sample_interval = std::chrono::milliseconds{0};
    eo.scheduling.kv_block_size_tokens = 32;
    eo.scheduling.kv_num_blocks = 100;
    Engine engine(eo);
    REQUIRE(engine.scheduling_active());
    engine.telemetry().flush();
    int seen = 0;
    for (const auto& line : sink->lines()) {
        const auto parsed = json::parse(line);
        if (!parsed.ok() || parsed.value().find("event_type")->as_string() != "scheduler.configured") continue;
        ++seen;
        const auto* attrs = parsed.value().find("attributes");
        REQUIRE(attrs != nullptr);
        CHECK(attrs->find("kv_block_size_tokens")->as_int() == 32);
        CHECK(attrs->find("kv_num_blocks")->as_int() == 100);
        CHECK(attrs->find("kv_capacity_tokens")->as_int() == 3200);
        CHECK(attrs->find("mode")->as_string() == "automatic");
    }
    CHECK(seen == 1);
}

TEST_CASE("kv telemetry: core backend exposes a drain that is empty before any model loads") {
    auto be = sonder::inference::llamacpp_detail::MakeLlamaCppBackendForTest(
        {},
        []() -> sonder::inference::llamacpp_detail::ProcessGpuMemoryReading { return {"none", "ok", "", 0, 0}; },
        std::chrono::milliseconds{0}, /*force_uma_mode=*/false, /*force_gpu_offload=*/false);
    const auto status = be->runtime_status();
    REQUIRE(status.has_value());
    REQUIRE(static_cast<bool>(status->take_events));
    CHECK(status->take_events().empty());
}

// ---------------------------------------------------------------------------
// Multi-model residency: per-model KvTelemetry registry isolation & tagging.
// ---------------------------------------------------------------------------

TEST_CASE("kv telemetry registry: two models keep separate bytes_per_token, usage gauges, limiters and attribution") {
    KvTelemetryRegistry reg;
    KvTelemetryOptions opt;
    opt.min_tokens = 100;
    opt.min_interval_ms = 500;
    auto kv_a = std::make_shared<KvTelemetry>(opt);
    auto kv_b = std::make_shared<KvTelemetry>(opt);

    reg.Register(1, "alpha-7b.gguf", kv_a);
    reg.Register(2, "beta-32b.gguf", kv_b);
    CHECK(reg.ActiveCount() == 2);

    KvPoolConfig cfg_a = SamplePool();
    cfg_a.n_ctx = 4096;
    cfg_a.n_ctx_seq = 4096;
    cfg_a.n_seq = 1;
    cfg_a.bytes_per_token = 1000;
    kv_a->Configure(cfg_a, 100);

    // Loading/configuring model B must NOT overwrite model A's bytes_per_token or reset A's limiter.
    kv_a->ObserveUsage(KvUsageSample{50, 4096}, 200);
    CHECK_FALSE(kv_a->WantsUsageSample(250));  // A is now inside its limiter window

    KvPoolConfig cfg_b = SamplePool();
    cfg_b.n_ctx = 16384;
    cfg_b.n_ctx_seq = 8192;
    cfg_b.n_seq = 2;
    cfg_b.bytes_per_token = 8192;
    kv_b->Configure(cfg_b, 260);

    CHECK(kv_a->BytesPerToken() == 1000);
    CHECK(kv_b->BytesPerToken() == 8192);
    CHECK_FALSE(kv_a->WantsUsageSample(270));  // B's Configure did not reset A's limiter

    // Interleaved usage, eviction, and shift events across both models.
    kv_b->ObserveUsage(KvUsageSample{10, 16384}, 280);
    kv_a->NoteEvicted(0, 20, "idle_lru", 290);
    kv_b->NoteEvicted(1, 5, "slot_reset", 300);
    kv_a->NoteShifted(0, 4, 44, -4, 4, 310);
    // B emits a second (limiter-suppressed) usage sample: updates B's gauge only, never overwrites A's.
    kv_b->ObserveUsage(KvUsageSample{25, 16384}, 320);

    const auto evs = reg.DrainAll();
    std::vector<KvEvent> evs_a;
    std::vector<KvEvent> evs_b;
    for (const auto& ev : evs) {
        const std::int64_t mid = GetInt(ev, "model_id");
        if (mid == 1) {
            CHECK(GetStr(ev, "model") == "alpha-7b.gguf");
            evs_a.push_back(ev);
        } else if (mid == 2) {
            CHECK(GetStr(ev, "model") == "beta-32b.gguf");
            evs_b.push_back(ev);
        } else {
            FAIL_CHECK("unexpected model_id " << mid);
        }
    }

    // Model A: configured, evicted, shifted, usage (4 events) — all using 1000 bytes/token.
    REQUIRE(evs_a.size() == 4);
    CHECK(evs_a[0].type == "kv.pool.configured");
    CHECK(GetInt(evs_a[0], "bytes_per_token") == 1000);
    CHECK(GetInt(evs_a[0], "total_bytes") == 4096 * 1000);
    CHECK(evs_a[1].type == "kv.evicted");
    CHECK(GetInt(evs_a[1], "bytes") == 20 * 1000);
    CHECK(evs_a[2].type == "kv.shifted");
    CHECK(GetInt(evs_a[2], "bytes_discarded") == 4 * 1000);
    CHECK(evs_a[3].type == "kv.usage");
    CHECK(GetInt(evs_a[3], "cells_used") == 50);
    CHECK(GetInt(evs_a[3], "bytes_used") == 50 * 1000);
    CHECK(GetInt(evs_a[3], "bytes_total") == 4096 * 1000);

    // Model B: configured, evicted, usage (3 events) — all using 8192 bytes/token.
    REQUIRE(evs_b.size() == 3);
    CHECK(evs_b[0].type == "kv.pool.configured");
    CHECK(GetInt(evs_b[0], "bytes_per_token") == 8192);
    CHECK(GetInt(evs_b[0], "total_bytes") == 16384 * 8192);
    CHECK(evs_b[1].type == "kv.evicted");
    CHECK(GetInt(evs_b[1], "bytes") == 5 * 8192);
    CHECK(evs_b[2].type == "kv.usage");
    CHECK(GetInt(evs_b[2], "cells_used") == 25);
    CHECK(GetInt(evs_b[2], "bytes_used") == 25 * 8192);
    CHECK(GetInt(evs_b[2], "bytes_total") == 16384 * 8192);

    // Drained clean.
    CHECK(reg.DrainAll().empty());
}

TEST_CASE("kv telemetry registry: duplicate filenames stay separable by model_id, Unregister removes entry") {
    KvTelemetryRegistry reg;
    auto kv1 = std::make_shared<KvTelemetry>();
    auto kv2 = std::make_shared<KvTelemetry>();

    reg.Register(10, "shared.gguf", kv1);
    reg.Register(20, "shared.gguf", kv2);
    reg.Register(30, "ignored", nullptr);  // null ignored
    CHECK(reg.ActiveCount() == 2);

    KvPoolConfig c1 = SamplePool();
    c1.bytes_per_token = 512;
    KvPoolConfig c2 = SamplePool();
    c2.bytes_per_token = 2048;
    kv1->Configure(c1, 1);
    kv2->Configure(c2, 2);
    kv1->ObserveUsage(KvUsageSample{10, 100}, 3);
    kv2->ObserveUsage(KvUsageSample{10, 100}, 4);

    const auto evs = reg.DrainAll();
    int usage_10 = 0;
    int usage_20 = 0;
    for (const auto& ev : evs) {
        if (ev.type != "kv.usage") continue;
        CHECK(GetStr(ev, "model") == "shared.gguf");
        const std::int64_t mid = GetInt(ev, "model_id");
        if (mid == 10) {
            CHECK(GetInt(ev, "bytes_used") == 10 * 512);
            ++usage_10;
        } else if (mid == 20) {
            CHECK(GetInt(ev, "bytes_used") == 10 * 2048);
            ++usage_20;
        }
    }
    CHECK(usage_10 == 1);
    CHECK(usage_20 == 1);

    // Unregister model 10: further events on kv1 are not drained; model 20 continues.
    reg.Unregister(10);
    reg.Unregister(999);  // unknown id is a no-op
    CHECK(reg.ActiveCount() == 1);
    kv1->NoteEvicted(0, 10, "idle_lru", 5);
    kv2->NoteEvicted(0, 10, "idle_lru", 6);
    const auto after = reg.DrainAll();
    REQUIRE(after.size() == 1);
    CHECK(GetInt(after[0], "model_id") == 20);
    CHECK(GetInt(after[0], "bytes") == 10 * 2048);

    // Empty model name omits the `model` attribute while keeping `model_id`.
    auto kv3 = std::make_shared<KvTelemetry>();
    reg.Register(30, "", kv3);
    kv3->NoteEvicted(0, 1, "idle_lru", 7);
    const auto unnamed = reg.DrainAll();
    REQUIRE(unnamed.size() == 1);
    CHECK(GetInt(unnamed[0], "model_id") == 30);
    CHECK(unnamed[0].Find("model") == nullptr);
}

TEST_CASE("kv telemetry registry: concurrent Register, Unregister, producers, and DrainAll") {
    KvTelemetryRegistry reg;
    auto sentinel = std::make_shared<KvTelemetry>();
    reg.Register(1, "sentinel.gguf", sentinel);
    KvPoolConfig sc = SamplePool();
    sc.bytes_per_token = 64;
    sentinel->Configure(sc, 0);
    std::atomic<bool> stop{false};
    std::atomic<std::uint64_t> sentinel_seen{0};

    std::thread drainer([&] {
        while (!stop.load()) {
            const auto evs = reg.DrainAll();
            for (const auto& ev : evs) {
                CHECK(ev.Find("model_id") != nullptr);
                if (GetInt(ev, "model_id") == 1) sentinel_seen.fetch_add(1);
            }
        }
    });

    std::vector<std::thread> workers;
    for (std::uint64_t t = 1; t <= 4; ++t) {
        workers.emplace_back([&reg, t] {
            for (std::uint64_t round = 0; round < 20; ++round) {
                const std::uint64_t id = t * 100 + round;
                auto kv = std::make_shared<KvTelemetry>();
                reg.Register(id, "m" + std::to_string(t), kv);
                KvPoolConfig c = SamplePool();
                c.bytes_per_token = t * 128;
                kv->Configure(c, round);
                kv->ObserveUsage(KvUsageSample{round, 1024}, round + 1);
                reg.Unregister(id);
            }
        });
    }
    for (auto& w : workers) w.join();
    stop.store(true);
    drainer.join();
    for (const auto& ev : reg.DrainAll()) {
        if (GetInt(ev, "model_id") == 1) sentinel_seen.fetch_add(1);
    }
    CHECK(sentinel_seen.load() >= 1);
    CHECK(reg.ActiveCount() == 1);
    reg.Unregister(1);
    CHECK(reg.ActiveCount() == 0);
    CHECK(reg.DrainAll().empty());
}

// ---------------------------------------------------------------------------
// kv.sequence.usage (the KV sequence owner). A fake clock is the `now_ms` the
// backend would pass; the direct sink is a recording lambda.
// ---------------------------------------------------------------------------

namespace {

namespace seqjson = sonder::inference::json;

KvPoolConfig SeqPool(std::uint32_t n_seq, bool unified, bool prefix_cache, std::uint64_t n_ctx = 8192) {
    KvPoolConfig c = SamplePool();
    c.n_ctx = n_ctx;
    c.n_ctx_seq = unified ? n_ctx : n_ctx / std::max<std::uint32_t>(1u, n_seq);
    c.n_seq = n_seq;
    c.kv_unified = unified;
    c.prefix_cache = prefix_cache;
    return c;
}

KvSequenceInput SeqIn(std::int64_t id, std::int64_t pmin, std::int64_t pmax, bool active, std::string tag,
                      std::uint64_t last_active_ms) {
    KvSequenceInput in;
    in.seq_id = id;
    in.pos_min = pmin;
    in.pos_max = pmax;
    in.active = active;
    in.owner_tag = std::move(tag);
    in.last_active_ms = last_active_ms;
    return in;
}

struct SeqRecorder {
    std::vector<KvSequenceSnapshot> got;
    bool accept = true;
    KvSequenceSink Sink() {
        return [this](const KvSequenceSnapshot& s) {
            got.push_back(s);
            return accept;
        };
    }
};

const KvSequenceEntry* FindSeq(const KvSequenceSnapshot& s, std::int64_t id) {
    for (const auto& e : s.sequences) {
        if (e.seq_id == id) return &e;
    }
    return nullptr;
}

}  // namespace

TEST_CASE("kv.sequence.usage: shape, order, and an empty sequence omits its positions") {
    const KvPoolConfig pool = SeqPool(3, /*unified=*/true, /*prefix_cache=*/true);
    // Deliberately out of order.
    std::vector<KvSequenceInput> in{SeqIn(2, 0, 99, true, "req-a", 900), SeqIn(1, -1, -1, false, "", 0),
                                    SeqIn(0, 10, 49, false, "req-old", 700)};
    const KvSequenceSnapshot snap = BuildKvSequenceSnapshot(pool, std::move(in), 1000);
    REQUIRE(snap.sequences.size() == 3);
    CHECK(snap.sequences[0].seq_id == 0);
    CHECK(snap.sequences[1].seq_id == 1);
    CHECK(snap.sequences[2].seq_id == 2);
    CHECK(snap.shared_possible);
    CHECK_FALSE(snap.sequences_truncated);

    const auto attrs = BuildKvSequenceUsageAttributes(snap, 7, "alpha.gguf", "llamacpp");
    CHECK(attrs.find("scope")->as_string() == "physical");
    CHECK(attrs.find("backend")->as_string() == "llamacpp");
    CHECK(attrs.find("model_id")->as_int() == 7);
    CHECK(attrs.find("model")->as_string() == "alpha.gguf");
    CHECK(attrs.find("observed_ms")->as_int() == 1000);
    CHECK(attrs.find("n_ctx")->as_int() == 8192);
    CHECK(attrs.find("n_seq")->as_int() == 3);
    CHECK(attrs.find("kv_unified")->as_bool());
    CHECK(attrs.find("shared_possible")->as_bool());
    CHECK(attrs.find("delivery")->as_string() == "batched");
    CHECK(attrs.find("sequences_truncated") == nullptr);
    const auto& arr = attrs.find("sequences")->as_array();
    REQUIRE(arr.size() == 3);
    // seq 0: idle, no request named (an idle slot never exposes its last request), idle 300 ms.
    CHECK(arr[0].find("state")->as_string() == "idle");
    CHECK(arr[0].find("cells")->as_int() == 40);
    CHECK(arr[0].find("pos_min")->as_int() == 10);
    CHECK(arr[0].find("pos_max")->as_int() == 49);
    CHECK(arr[0].find("last_request_id") == nullptr);
    CHECK(arr[0].find("idle_ms")->as_int() == 300);
    CHECK(arr[0].find("request_id") == nullptr);
    CHECK(arr[0].dump().find("req-old") == std::string::npos);
    // seq 1: empty, no positions and no ids.
    CHECK(arr[1].find("state")->as_string() == "empty");
    CHECK(arr[1].find("cells")->as_int() == 0);
    CHECK(arr[1].find("pos_min") == nullptr);
    CHECK(arr[1].find("pos_max") == nullptr);
    CHECK(arr[1].find("request_id") == nullptr);
    CHECK(arr[1].find("last_request_id") == nullptr);
    CHECK(arr[1].find("idle_ms") == nullptr);
    // seq 2: active, request known, no idle time.
    CHECK(arr[2].find("state")->as_string() == "active");
    CHECK(arr[2].find("cells")->as_int() == 100);
    CHECK(arr[2].find("request_id")->as_string() == "req-a");
    CHECK(arr[2].find("last_request_id") == nullptr);
    CHECK(arr[2].find("idle_ms") == nullptr);
}

TEST_CASE("kv.sequence.usage: more than 64 slots are cut and flagged") {
    std::vector<KvSequenceInput> in;
    for (std::int64_t i = 70; i-- > 0;) in.push_back(SeqIn(i, 0, 9, false, "", 0));
    const auto snap = BuildKvSequenceSnapshot(SeqPool(70, false, false), std::move(in), 5);
    REQUIRE(snap.sequences.size() == kKvSequenceMaxEntries);
    CHECK(snap.sequences_truncated);
    CHECK(snap.sequences.front().seq_id == 0);
    CHECK(snap.sequences.back().seq_id == 63);
    const auto attrs = BuildKvSequenceUsageAttributes(snap, 1, "", "");
    CHECK(attrs.find("sequences_truncated")->as_bool());
    CHECK(attrs.find("model") == nullptr);
    CHECK(attrs.find("backend") == nullptr);
}

TEST_CASE("kv.sequence.usage: 100 ownership changes in one second give at most 4 direct events and the last state arrives") {
    KvTelemetry kv;
    kv.Configure(SeqPool(2, true, true), 0);
    SeqRecorder rec;
    kv.SetSequenceSink(rec.Sink());
    for (std::uint64_t i = 0; i < 100; ++i) {
        const std::uint64_t now = 1000 + i * 10;  // 1000 .. 1990 ms
        kv.ObserveSequences({SeqIn(0, 0, 50, true, "req-" + std::to_string(i), now)}, /*growth_due=*/false, now);
    }
    CHECK(rec.got.size() <= 4);
    CHECK(rec.got.size() >= 1);
    for (const auto& s : rec.got) CHECK(s.delivery == "direct");
    // The final state (req-99) was suppressed by the gap: the drain delivers it, labelled batched.
    const auto last = kv.DrainSequences();
    REQUIRE(last.has_value());
    CHECK(last->delivery == "batched");
    REQUIRE(last->sequences.size() == 1);
    CHECK(last->sequences[0].request_id == "req-99");
    CHECK_FALSE(kv.DrainSequences().has_value());
}

TEST_CASE("kv.sequence.usage: growth waits for the usage limiter, ownership change does not") {
    KvTelemetry kv;
    kv.Configure(SeqPool(1, false, true), 0);
    SeqRecorder rec;
    kv.SetSequenceSink(rec.Sink());
    kv.ObserveSequences({SeqIn(0, 0, 10, true, "r", 1)}, false, 1);     // first sight: ownership change
    REQUIRE(rec.got.size() == 1);
    kv.ObserveSequences({SeqIn(0, 0, 20, true, "r", 1)}, false, 600);   // growth, limiter not due
    CHECK(rec.got.size() == 1);
    kv.ObserveSequences({SeqIn(0, 0, 30, true, "r", 1)}, true, 700);    // growth, due, gap ok
    REQUIRE(rec.got.size() == 2);
    CHECK(rec.got.back().sequences[0].pos_max == 30);
    kv.ObserveSequences({SeqIn(0, 0, 30, false, "r", 800)}, false, 800);  // release, but inside the gap
    CHECK(rec.got.size() == 2);
    kv.ObserveSequences({SeqIn(0, 0, 30, false, "r", 800)}, false, 1000);  // gap passed: pending change goes out
    REQUIRE(rec.got.size() == 3);
    CHECK(rec.got.back().sequences[0].state == KvSeqState::kIdle);
}

TEST_CASE("kv.sequence.usage: assign, release, reassign changes the owner and idle_ms follows the clock") {
    KvTelemetry kv;
    kv.Configure(SeqPool(1, false, true), 0);
    SeqRecorder rec;
    kv.SetSequenceSink(rec.Sink());
    kv.ObserveSequences({SeqIn(0, 0, 40, true, "req-A", 1000)}, false, 1000);
    kv.ObserveSequences({SeqIn(0, 0, 90, false, "req-A", 1300)}, false, 1300);  // released at 1300
    kv.ObserveSequences({SeqIn(0, 0, 90, false, "req-A", 1300)}, true, 1600);   // still idle, 300 ms later
    kv.ObserveSequences({SeqIn(0, 0, 90, true, "req-B", 1900)}, false, 1900);   // reassigned
    REQUIRE(rec.got.size() == 4);
    const auto* a = FindSeq(rec.got[0], 0);
    REQUIRE(a != nullptr);
    CHECK(a->state == KvSeqState::kActive);
    CHECK(a->request_id == "req-A");
    const auto* released = FindSeq(rec.got[1], 0);
    CHECK(released->state == KvSeqState::kIdle);
    CHECK(released->request_id.empty());
    CHECK(released->request_id.empty());
    REQUIRE(released->idle_ms.has_value());
    CHECK(*released->idle_ms == 0);
    const auto* later = FindSeq(rec.got[2], 0);
    REQUIRE(later->idle_ms.has_value());
    CHECK(*later->idle_ms == 300);
    const auto* b = FindSeq(rec.got[3], 0);
    CHECK(b->state == KvSeqState::kActive);
    CHECK(b->request_id == "req-B");
    CHECK_FALSE(b->idle_ms.has_value());
}

TEST_CASE("kv.sequence.usage: without an owner tag the id keys are absent") {
    const auto snap = BuildKvSequenceSnapshot(
        SeqPool(2, false, false), {SeqIn(0, 0, 5, true, "", 10), SeqIn(1, 0, 5, false, "", 0)}, 100);
    const auto attrs = BuildKvSequenceUsageAttributes(snap, 1, "m", "llamacpp");
    const auto& arr = attrs.find("sequences")->as_array();
    REQUIRE(arr.size() == 2);
    CHECK(arr[0].find("state")->as_string() == "active");
    CHECK(arr[0].find("request_id") == nullptr);
    CHECK(arr[1].find("state")->as_string() == "idle");
    CHECK(arr[1].find("last_request_id") == nullptr);
    CHECK(arr[1].find("request_id") == nullptr);
    CHECK(arr[1].find("idle_ms") == nullptr);  // release time unknown
}

TEST_CASE("kv.sequence.usage: attribute keys stay inside the allowlist") {
    const std::set<std::string> top{"scope",     "backend",        "model_id",        "model",
                                    "observed_ms", "n_ctx",       "n_ctx_seq",       "n_seq",
                                    "kv_unified", "shared_possible", "delivery",      "sequences",
                                    "sequences_truncated"};
    const std::set<std::string> entry{"seq_id", "state",           "cells",   "pos_min",
                                      "pos_max", "request_id", "idle_ms"};
    std::vector<KvSequenceInput> in;
    for (std::int64_t i = 0; i < 66; ++i) in.push_back(SeqIn(i, 0, 9, (i % 2) == 0, "req-" + std::to_string(i), 5));
    in.push_back(SeqIn(100, -1, -1, false, "", 0));
    const auto snap = BuildKvSequenceSnapshot(SeqPool(67, true, true), std::move(in), 50);
    const auto attrs = BuildKvSequenceUsageAttributes(snap, 3, "model.gguf", "llamacpp");
    std::set<std::string> seen_top;
    for (const auto& [k, v] : attrs) {
        CHECK_MESSAGE(top.count(k) == 1, "unexpected top-level key " << k);
        seen_top.insert(k);
    }
    CHECK(seen_top == top);  // every key is exercised by this input
    for (const auto& e : attrs.find("sequences")->as_array()) {
        for (const auto& [k, v] : e.as_object()) CHECK_MESSAGE(entry.count(k) == 1, "unexpected entry key " << k);
    }
}

TEST_CASE("kv.sequence.usage: the sum of cells is not clamped to n_ctx") {
    KvTelemetry kv;
    kv.Configure(SeqPool(2, /*unified=*/true, /*prefix_cache=*/true, /*n_ctx=*/100), 0);
    // Positions are logical, so a range can be longer than the pool: it is reported as read.
    kv.ObserveSequences({SeqIn(0, 0, 99, false, "a", 1), SeqIn(1, 0, 149, true, "b", 2)}, false, 10);
    const auto snap = kv.DrainSequences();
    REQUIRE(snap.has_value());
    std::uint64_t sum = 0;
    for (const auto& e : snap->sequences) sum += e.cells;
    CHECK(sum == 250);
    CHECK(snap->sequences[1].cells == 150);
    CHECK(snap->n_ctx == 100);
    CHECK(snap->shared_possible);
}

TEST_CASE("kv.sequence.usage: shared_possible needs a unified pool, several slots and the prefix cache") {
    const auto make = [](const KvPoolConfig& c) { return BuildKvSequenceSnapshot(c, {}, 0).shared_possible; };
    CHECK(make(SeqPool(2, true, true)));
    CHECK_FALSE(make(SeqPool(1, true, true)));
    CHECK_FALSE(make(SeqPool(2, false, true)));
    CHECK_FALSE(make(SeqPool(2, true, false)));
}

TEST_CASE("kv.sequence.usage: two models stay separate") {
    KvTelemetryRegistry reg;
    auto kv_a = std::make_shared<KvTelemetry>();
    auto kv_b = std::make_shared<KvTelemetry>();
    reg.Register(5, "alpha.gguf", kv_a);
    reg.Register(2, "beta.gguf", kv_b);
    kv_a->Configure(SeqPool(1, false, true), 0);
    kv_b->Configure(SeqPool(2, true, true), 0);
    kv_a->ObserveSequences({SeqIn(0, 0, 9, true, "req-a", 1)}, false, 1);
    kv_b->ObserveSequences({SeqIn(0, 0, 4, false, "req-b", 1), SeqIn(1, -1, -1, false, "", 0)}, false, 1);
    const auto drained = reg.DrainAllSequences();
    REQUIRE(drained.size() == 2);
    CHECK(drained[0].model_id == 2);  // ascending model_id
    CHECK(drained[0].model == "beta.gguf");
    CHECK(drained[0].snapshot.sequences.size() == 2);
    CHECK(drained[0].snapshot.sequences[0].request_id.empty());  // idle: no request named
    CHECK(drained[0].snapshot.sequences[0].state == KvSeqState::kIdle);
    CHECK(drained[1].model_id == 5);
    CHECK(drained[1].snapshot.sequences.size() == 1);
    CHECK(drained[1].snapshot.sequences[0].request_id == "req-a");
    CHECK(reg.DrainAllSequences().empty());
}

TEST_CASE("kv.sequence.usage: no sink means batched delivery, and a refused direct emit falls back to the drain") {
    {
        KvTelemetry kv;
        kv.Configure(SeqPool(1, false, true), 0);
        kv.ObserveSequences({SeqIn(0, 0, 9, true, "r", 1)}, true, 1);
        const auto snap = kv.DrainSequences();
        REQUIRE(snap.has_value());
        CHECK(snap->delivery == "batched");
    }
    {
        KvTelemetry kv;
        kv.Configure(SeqPool(1, false, true), 0);
        SeqRecorder rec;
        rec.accept = false;  // the bus filtered or dropped the event
        kv.SetSequenceSink(rec.Sink());
        kv.ObserveSequences({SeqIn(0, 0, 9, true, "r", 1)}, true, 1);
        REQUIRE(rec.got.size() == 1);
        CHECK(rec.got[0].delivery == "direct");
        const auto snap = kv.DrainSequences();
        REQUIRE(snap.has_value());
        CHECK(snap->delivery == "batched");
        CHECK(snap->sequences[0].request_id == "r");
    }
}

TEST_CASE("kv.sequence.usage: standard level emits on the bus and metrics level drops") {
    const auto snap = BuildKvSequenceSnapshot(SeqPool(1, false, true), {SeqIn(0, 0, 9, true, "req-z", 1)}, 10);
    sonder::inference::TelemetryContext ctx;
    ctx.session_id = "sess-seq";
    {
        auto sink = std::make_shared<MemoryTelemetrySink>();
        sonder::inference::TelemetryOptions topts;
        topts.level = TelemetryLevel::standard;
        sonder::inference::TelemetryBus bus(topts);
        bus.add_sink(sink);
        CHECK(EmitKvSequenceUsage(bus, ctx, snap, 4, "m.gguf", "llamacpp"));
        bus.flush();
        const auto lines = sink->lines();
        REQUIRE(lines.size() == 1);
        const auto parsed = seqjson::parse(lines[0]);
        REQUIRE(parsed.ok());
        CHECK(parsed.value().find("event_type")->as_string() == "kv.sequence.usage");
        const auto* attrs = parsed.value().find("attributes");
        REQUIRE(attrs != nullptr);
        CHECK(attrs->find("model_id")->as_int() == 4);
        CHECK(attrs->find("sequences")->as_array().size() == 1);
    }
    {
        auto sink = std::make_shared<MemoryTelemetrySink>();
        sonder::inference::TelemetryOptions topts;
        topts.level = TelemetryLevel::metrics;
        sonder::inference::TelemetryBus bus(topts);
        bus.add_sink(sink);
        CHECK_FALSE(EmitKvSequenceUsage(bus, ctx, snap, 4, "m.gguf", "llamacpp"));
        bus.flush();
        CHECK(sink->lines().empty());
    }
}

TEST_CASE("kv.sequence.usage: last_request_id is never emitted, whatever the slot state") {
    std::vector<KvSequenceInput> in{SeqIn(0, 0, 9, false, "resp-secret-0", 5), SeqIn(1, 0, 9, true, "req-1", 5),
                                    SeqIn(2, -1, -1, false, "resp-secret-2", 5)};
    const auto snap = BuildKvSequenceSnapshot(SeqPool(3, false, true), std::move(in), 50);
    const auto attrs = BuildKvSequenceUsageAttributes(snap, 1, "m", "llamacpp");
    const std::string dumped = seqjson::Value(attrs).dump();
    CHECK(dumped.find("last_request_id") == std::string::npos);
    CHECK(dumped.find("resp-secret") == std::string::npos);
    CHECK(dumped.find("req-1") != std::string::npos);
}

TEST_CASE("kv.sequence.usage: a reversed position range reports 0 cells, not a wrapped count") {
    const auto snap = BuildKvSequenceSnapshot(SeqPool(1, false, true), {SeqIn(0, 50, 10, false, "", 0)}, 1);
    REQUIRE(snap.sequences.size() == 1);
    CHECK(snap.sequences[0].cells == 0);
}

TEST_CASE("kv.sequence.usage: request_id is cut to 128 bytes on a UTF-8 boundary") {
    // 127 ASCII bytes then a 3-byte character: byte 128 would split it.
    std::string id(127, 'a');
    id += "\xE2\x82\xAC";
    id += "tail";
    const auto snap = BuildKvSequenceSnapshot(SeqPool(1, false, true), {SeqIn(0, 0, 4, true, id, 0)}, 1);
    CHECK(snap.sequences[0].request_id == std::string(127, 'a'));
    const std::string ascii(300, 'b');
    const auto snap2 = BuildKvSequenceSnapshot(SeqPool(1, false, true), {SeqIn(0, 0, 4, true, ascii, 0)}, 1);
    CHECK(snap2.sequences[0].request_id.size() == kKvSequenceMaxRequestIdBytes);
}

TEST_CASE("kv.sequence.usage: the registry clears the direct sink on unregister") {
    KvTelemetryRegistry reg;
    auto kv = std::make_shared<KvTelemetry>();
    SeqRecorder rec;
    reg.Register(1, "m", kv);
    kv->SetSequenceSink(rec.Sink());
    reg.Unregister(1);
    kv->ObserveSequences({SeqIn(0, 0, 9, true, "r", 1)}, true, 1);
    CHECK(rec.got.empty());
    CHECK(kv->DrainSequences().has_value());
}

TEST_CASE("kv.sequence.usage: a direct event has the same run_id and session_id as a batched one") {
    auto sink = std::make_shared<MemoryTelemetrySink>();
    EngineOptions eo;
    eo.telemetry.level = TelemetryLevel::standard;
    eo.telemetry_sinks.push_back(sink);
    eo.sample_devices_on_start = false;
    eo.sample_gpu_devices = false;
    eo.device_sample_interval = std::chrono::milliseconds{10};
    std::string batched_run;
    std::string batched_session;
    std::string direct_run;
    std::string direct_session;
    {
        Engine engine(eo);
        REQUIRE(engine.register_backend(std::make_shared<EventBackend>()).ok());
        const auto ctx = MakeKvSequenceContext(engine.engine_id(), sonder::inference::TelemetryContext{}, "llamacpp");
        const auto snap = BuildKvSequenceSnapshot(SeqPool(1, false, true), {SeqIn(0, 0, 9, true, "req", 1)}, 10);
        REQUIRE(EmitKvSequenceUsage(engine.telemetry(), ctx, snap, 1, "m", "fake-kv"));
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (std::chrono::steady_clock::now() < deadline && (batched_run.empty() || direct_run.empty())) {
            engine.telemetry().flush();
            for (const auto& line : sink->lines()) {
                const auto parsed = json::parse(line);
                if (!parsed.ok()) continue;
                const std::string type = parsed.value().find("event_type")->as_string();
                const auto* run = parsed.value().find("run_id");
                const auto* sess = parsed.value().find("session_id");
                if (run == nullptr || sess == nullptr) continue;
                // The batched reference: a kv event the engine sampler stamped itself.
                if (type == "kv.usage") {
                    batched_run = run->as_string();
                    batched_session = sess->as_string();
                } else if (type == "kv.sequence.usage") {
                    direct_run = run->as_string();
                    direct_session = sess->as_string();
                }
            }
            if (batched_run.empty() || direct_run.empty()) std::this_thread::sleep_for(std::chrono::milliseconds{10});
        }
        CHECK(batched_run == engine.engine_id());
    }
    CHECK_FALSE(direct_run.empty());
    CHECK(direct_run == batched_run);
    CHECK(direct_session == batched_session);
}

TEST_CASE("kv.sequence.usage: without an engine id the configured context is used") {
    sonder::inference::TelemetryContext configured;
    configured.run_id = "run-1";
    const auto a = MakeKvSequenceContext("", configured, "llamacpp");
    CHECK(a.run_id == std::optional<std::string>("run-1"));
    CHECK(a.session_id == "llamacpp");
}

TEST_CASE("kv.sequence.usage: observations lost to allocation failure are counted and readable") {
    auto kv = std::make_shared<KvTelemetry>();
    CHECK(kv->ObserveFailed() == 0);
    LlamaCppBackend backend;
    CHECK(backend.GetKvObserveDropped() == 0);  // no telemetry attached
    backend.SetKvTelemetry(kv);
    CHECK(backend.GetKvObserveDropped() == 0);
    kv->NoteObserveFailed();
    kv->NoteObserveFailed();
    CHECK(kv->ObserveFailed() == 2);
    CHECK(backend.GetKvObserveDropped() == 2);
    CHECK(kv->Dropped() == 0);  // separate from the discrete-event queue drops
}
