// Live telemetry over HTTP: discovery, SSE and NDJSON framing, heartbeats,
// resume (same instance, unknown instance, older than the window), since=now,
// the subscriber cap, and a stalled subscriber that loses events while chat
// requests keep completing.
#include <doctest/doctest.h>

#include <atomic>
#include <cmath>
#include <condition_variable>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "server_test_support.hpp"
#include "src/openai.hpp"
#include "src/server_endpoints.hpp"
#include "src/test_hooks.hpp"

using namespace server_test;
namespace json = sonder::inference::json;

namespace {

struct SseEvent {
    std::string id;
    std::string data;
    bool has_event_field = false;
};

// Parses complete SSE events (blocks ending in a blank line) from `text`;
// comment lines are collected separately.
std::vector<SseEvent> parse_sse(const std::string& text, std::vector<std::string>* comments = nullptr) {
    std::vector<SseEvent> out;
    std::size_t pos = 0;
    for (;;) {
        const auto end = text.find("\n\n", pos);
        if (end == std::string::npos) break;
        const std::string block = text.substr(pos, end - pos);
        pos = end + 2;
        SseEvent ev;
        bool any_data = false;
        std::size_t lp = 0;
        while (lp <= block.size()) {
            const auto le = block.find('\n', lp);
            const std::string line = block.substr(lp, le == std::string::npos ? std::string::npos : le - lp);
            if (line.rfind(":", 0) == 0) {
                if (comments) comments->push_back(line);
            } else if (line.rfind("id: ", 0) == 0) {
                ev.id = line.substr(4);
            } else if (line.rfind("data: ", 0) == 0) {
                ev.data = line.substr(6);
                any_data = true;
            } else if (line.rfind("event:", 0) == 0) {
                ev.has_event_field = true;
            }
            if (le == std::string::npos) break;
            lp = le + 1;
        }
        if (any_data) out.push_back(ev);
    }
    return out;
}

// Body of a streaming response (after the head).
std::string body_of(const std::string& raw) {
    const auto p = raw.find("\r\n\r\n");
    return p == std::string::npos ? std::string() : raw.substr(p + 4);
}

}  // namespace

TEST_CASE("discovery: producer document per contract 5.1") {
    Fixture f;
    f.envelopes();  // startup events have reached the hub
    const Reply r = get(f.port, "/.well-known/sonder-telemetry");
    REQUIRE(r.status == 200);
    CHECK(r.header("content-type") == "application/json");
    const json::Value d = r.json();
    CHECK(d.find("schema")->as_string() == "sonder.telemetry.producer/1");
    const json::Value* p = d.find("producer");
    REQUIRE(p != nullptr);
    CHECK(p->find("name")->as_string() == "sonder-inference");
    CHECK_FALSE(p->find("version")->as_string().empty());
    CHECK_FALSE(p->find("node_id")->as_string().empty());
    CHECK(p->find("instance_id")->as_string() == f.server->instance_id());
    CHECK(p->find("role")->as_string() == "inference");
    CHECK(p->find("synthetic")->as_bool());
    CHECK(d.find("event_schema")->as_string() == "sonder.observatory.event/1");
    const auto& streams = d.find("streams")->as_array();
    REQUIRE(streams.size() == 2);
    CHECK(streams[0].find("transport")->as_string() == "sse");
    CHECK(streams[0].find("url")->as_string() == "/v1/telemetry/sse");
    CHECK(streams[1].find("transport")->as_string() == "ndjson");
    CHECK(streams[1].find("url")->as_string() == "/v1/telemetry/ndjson");
    const json::Value* resume = d.find("resume");
    CHECK(resume->find("header")->as_string() == "Last-Event-ID");
    CHECK(resume->find("query")->as_string() == "last_event_id");
    CHECK(resume->find("retained_events")->as_int() > 0);
    CHECK(resume->find("oldest_sequence")->as_int() == 0);
    CHECK(resume->find("next_sequence")->as_int() > 0);
    CHECK_FALSE(d.find("auth")->find("required")->as_bool());
    CHECK(d.find("auth")->find("schemes")->as_array()[0].as_string() == "bearer");
    CHECK(d.find("clock")->find("mono_ns")->as_string() == "host-monotonic");
    CHECK(d.find("sampling_level")->as_string() == "standard");
    CHECK(d.find("text_capture")->as_string() == "off");
    CHECK(d.find("links")->find("health")->as_string() == "/v1/sonder/health");
    CHECK(d.find("links")->find("identity")->as_string() == "/v1/sonder/identity");
    CHECK(d.find("links")->find("models")->as_string() == "/v1/models");
    CHECK(d.find("vocabularies")->find("sonder.inference.events")->as_int() == 1);

    // Envelopes carry the same instance id, the role and the synthetic flag.
    const auto started = f.of_type("engine.started");
    REQUIRE(started.size() == 1);
    CHECK(started[0].find("producer")->find("instance_id")->as_string() == f.server->instance_id());
    const json::Value* server_attr = started[0].find("attributes")->find("server");
    REQUIRE(server_attr != nullptr);
    CHECK(server_attr->find("host")->as_string() == "127.0.0.1");
    CHECK(server_attr->find("port")->as_int() == f.port);
    CHECK(server_attr->find("api_version")->as_int() == 1);
}

TEST_CASE("sse: retry line, id == event_id, one envelope per data line, no event field") {
    Fixture f;
    Conn c(f.port);
    c.send(build_request("GET", "/v1/telemetry/sse", f.port, {{"Accept", "text/event-stream"}}));
    std::string acc;
    REQUIRE(c.read_until(acc, "engine.started"));
    const Reply head = parse_reply(acc);
    CHECK(head.status == 200);
    CHECK(head.header("content-type") == "text/event-stream; charset=utf-8");
    CHECK(head.header("x-sonder-inference-api") == "1");
    CHECK(head.header("cache-control") == "no-store");
    CHECK_FALSE(head.has_header("content-length"));
    const std::string body = body_of(acc);
    CHECK(body.rfind("retry: 2000\n\n", 0) == 0);

    // A chat request appears live on the stream.
    const Reply chat = post(f.port, "/v1/chat/completions", chat_body(R"(,"max_tokens":3)"));
    REQUIRE(chat.status == 200);
    const std::string request_id = chat.json().find("sonder")->find("request_id")->as_string();
    REQUIRE(c.read_until(acc, "\"request.completed\""));
    c.read_until(acc, "\n\n", std::chrono::milliseconds(200));
    const auto events = parse_sse(body_of(acc));
    REQUIRE(events.size() > 3);
    // Each sequence stream (main, samples) is contiguous from 0 on its own.
    std::int64_t expected_seq[2] = {0, 0};
    bool saw_chat = false;
    for (const auto& ev : events) {
        CHECK_FALSE(ev.has_event_field);
        auto env = json::parse(ev.data);
        REQUIRE(env.ok());
        CHECK(env.value().find("event_id")->as_string() == ev.id);
        const json::Value* named = env.value().find("producer")->find("stream");
        const int k = (named != nullptr && named->is_string() && named->as_string() == "samples") ? 1 : 0;
        CHECK(env.value().find("sequence")->as_int() == expected_seq[k]);
        ++expected_seq[k];
        const json::Value* rid = env.value().find("request_id");
        if (rid != nullptr && rid->is_string() && rid->as_string() == request_id) saw_chat = true;
    }
    CHECK(saw_chat);
}

TEST_CASE("ndjson: one envelope per line, format selection by path, query and Accept") {
    Fixture f;
    for (const auto& [target, accept] : std::vector<std::pair<std::string, std::string>>{
             {"/v1/telemetry/ndjson", ""},
             {"/v1/telemetry?format=ndjson", ""},
             {"/v1/telemetry", "application/x-ndjson"}}) {
        CAPTURE(target);
        Conn c(f.port);
        std::vector<std::pair<std::string, std::string>> h;
        if (!accept.empty()) h.emplace_back("Accept", accept);
        c.send(build_request("GET", target, f.port, h));
        std::string acc;
        REQUIRE(c.read_until(acc, "scheduler.configured"));
        c.read_until(acc, "\n", std::chrono::milliseconds(100));
        const Reply head = parse_reply(acc);
        CHECK(head.header("content-type") == "application/x-ndjson");
        std::string body = body_of(acc);
        body = body.substr(0, body.rfind('\n'));
        std::size_t pos = 0;
        int lines = 0;
        while (pos < body.size()) {
            const auto nl = body.find('\n', pos);
            const std::string line = body.substr(pos, nl == std::string::npos ? std::string::npos : nl - pos);
            if (!line.empty()) {
                auto env = json::parse(line);
                REQUIRE_MESSAGE(env.ok(), line);
                CHECK(env.value().find("schema")->as_string() == "sonder.observatory.event/1");
                ++lines;
            }
            if (nl == std::string::npos) break;
            pos = nl + 1;
        }
        CHECK(lines >= 2);
        CHECK(body.find("retry:") == std::string::npos);
    }
    // ?format=sse on the generic path, and a bad format.
    Conn sse(f.port);
    sse.send(build_request("GET", "/v1/telemetry?format=sse", f.port, {{"Accept", "application/x-ndjson"}}));
    std::string acc;
    REQUIRE(sse.read_until(acc, "retry: 2000"));
    CHECK(get(f.port, "/v1/telemetry?format=xml").status == 400);
}

TEST_CASE("sample stream: both transports are contiguous per stream, with start-up samples and no notices") {
    Fixture f;
    REQUIRE(post(f.port, "/v1/chat/completions", chat_body(R"(,"max_tokens":3)")).status == 200);
    f.envelopes();  // everything so far has reached the hub
    const std::string instance = f.server->instance_id();
    const json::Value disc = get(f.port, "/.well-known/sonder-telemetry").json();
    const json::Value* samples = disc.find("resume")->find("streams")->find("samples");
    REQUIRE(samples != nullptr);
    const std::int64_t sample_next = samples->find("next_sequence")->as_int();
    REQUIRE(sample_next > 0);  // the start-up device samples
    CHECK(samples->find("retained_events")->as_int() == sample_next);
    CHECK(samples->find("oldest_sequence")->as_int() == 0);
    const std::int64_t main_next = disc.find("resume")->find("next_sequence")->as_int();
    CHECK(disc.find("resume")->find("retained_events")->as_int() == main_next);
    CHECK(disc.find("resume")->find("retained_sample_events") == nullptr);

    Conn sse(f.port);
    sse.send(build_request("GET", "/v1/telemetry/sse", f.port));
    std::string acc;
    REQUIRE(sse.read_until(acc, "id: " + instance + "-" + std::to_string(main_next - 1) + "\n"));
    REQUIRE(sse.read_until(acc, "id: " + instance + "-s" + std::to_string(sample_next - 1) + "\n"));
    sse.read_until(acc, "\n\n", std::chrono::milliseconds(200));
    const std::string text = body_of(acc);
    CHECK(text.find("resume-gap") == std::string::npos);
    CHECK(text.find("id: " + instance + "-0\n") != std::string::npos);
    CHECK(text.find("id: " + instance + "-s0\n") != std::string::npos);
    const auto failures = sse_sequence_failures(text.substr(0, text.rfind("\n\n") + 2), instance, {});
    CHECK_MESSAGE(failures.empty(), (failures.empty() ? std::string() : failures.front()));

    Conn nd(f.port);
    nd.send(build_request("GET", "/v1/telemetry/ndjson", f.port));
    std::string nacc;
    REQUIRE(nd.read_until(nacc, "\"event_id\":\"" + instance + "-s" + std::to_string(sample_next - 1) + "\""));
    REQUIRE(nd.read_until(nacc, "\"event_id\":\"" + instance + "-" + std::to_string(main_next - 1) + "\""));
    nd.read_until(nacc, "\n", std::chrono::milliseconds(200));
    std::string body = body_of(nacc);
    body = body.substr(0, body.rfind('\n') + 1);
    std::int64_t next[2] = {0, 0};
    std::size_t pos = 0;
    while (pos < body.size()) {
        const auto nl = body.find('\n', pos);
        const std::string line = body.substr(pos, nl - pos);
        pos = nl + 1;
        auto env = json::parse(line);
        REQUIRE_MESSAGE(env.ok(), line);
        const json::Value* named = env.value().find("producer")->find("stream");
        const int k = (named != nullptr && named->is_string() && named->as_string() == "samples") ? 1 : 0;
        CHECK(env.value().find("sequence")->as_int() == next[k]++);
    }
    CHECK(next[0] >= main_next);
    CHECK(next[1] >= sample_next);
}

TEST_CASE("heartbeats: SSE comment and NDJSON blank line while idle") {
    auto o = Fixture::defaults();
    o.heartbeat_interval = std::chrono::milliseconds(100);
    Fixture f(o);
    Conn sse(f.port);
    sse.send(build_request("GET", "/v1/telemetry/sse?since=now", f.port));
    std::string acc;
    REQUIRE(sse.read_until(acc, ": keepalive\n\n", std::chrono::milliseconds(3000)));
    Conn nd(f.port);
    nd.send(build_request("GET", "/v1/telemetry/ndjson?since=now", f.port));
    std::string nacc;
    REQUIRE(nd.read_until(nacc, "\r\n\r\n"));
    const std::size_t head_end = nacc.find("\r\n\r\n") + 4;
    REQUIRE(nd.read_until(nacc, "\n", std::chrono::milliseconds(3000)));
    CHECK(eventually([&] {
        nd.read_until(nacc, "\n\n", std::chrono::milliseconds(300));
        return nacc.size() > head_end && nacc.substr(head_end).find_first_not_of('\n') == std::string::npos;
    }));
}

TEST_CASE("resume: Last-Event-ID from the same instance, unknown instance, too old, and since=now") {
    auto o = Fixture::defaults();
    o.telemetry_buffer = 16;
    Fixture f(o);
    const std::string instance = f.server->instance_id();
    // Generate enough events to overflow the 16-event window.
    for (int i = 0; i < 3; ++i) {
        REQUIRE(post(f.port, "/v1/chat/completions", chat_body(R"(,"max_tokens":4)")).status == 200);
    }
    f.envelopes();
    const json::Value disc = get(f.port, "/.well-known/sonder-telemetry").json();
    const std::int64_t oldest = disc.find("resume")->find("oldest_sequence")->as_int();
    const std::int64_t next = disc.find("resume")->find("next_sequence")->as_int();
    REQUIRE(oldest > 1);
    CHECK(disc.find("resume")->find("retained_events")->as_int() == 16);
    CHECK(next - oldest == 16);

    // The ids of the main stream in a replay (samples-stream ids carry an `s`
    // before the number), in order. `raw_out` receives the framed text.
    const auto first_ids = [&](const std::vector<std::pair<std::string, std::string>>& headers,
                               const std::string& target, std::string* comments_out, std::string* raw_out = nullptr) {
        Conn c(f.port);
        c.send(build_request("GET", target, f.port, headers));
        std::string acc;
        c.read_until(acc, "id: " + instance + "-" + std::to_string(next - 1) + "\n", std::chrono::milliseconds(3000));
        c.read_until(acc, "\n\n", std::chrono::milliseconds(200));
        std::vector<std::string> comments;
        const auto events = parse_sse(body_of(acc), &comments);
        if (comments_out) {
            for (const auto& cm : comments) *comments_out += cm + "\n";
        }
        if (raw_out) *raw_out = body_of(acc);
        std::vector<std::string> ids;
        for (const auto& e : events) {
            if (e.id.compare(0, instance.size() + 2, instance + "-s") != 0) ids.push_back(e.id);
        }
        return ids;
    };
    // Same instance inside the window: resumes right after the id (header).
    const std::int64_t mid = oldest + 5;
    auto ids = first_ids({{"Last-Event-ID", instance + "-" + std::to_string(mid)}}, "/v1/telemetry/sse", nullptr);
    REQUIRE_FALSE(ids.empty());
    CHECK(ids.front() == instance + "-" + std::to_string(mid + 1));
    // The query parameter works too, and the header wins over it.
    ids = first_ids({}, "/v1/telemetry/sse?last_event_id=" + instance + "-" + std::to_string(mid + 2), nullptr);
    REQUIRE_FALSE(ids.empty());
    CHECK(ids.front() == instance + "-" + std::to_string(mid + 3));
    ids = first_ids({{"Last-Event-ID", instance + "-" + std::to_string(mid)}},
                    "/v1/telemetry/sse?last_event_id=" + instance + "-" + std::to_string(mid + 2), nullptr);
    REQUIRE_FALSE(ids.empty());
    CHECK(ids.front() == instance + "-" + std::to_string(mid + 1));
    // Unknown instance (producer restarted): the whole retained window.
    ids = first_ids({{"Last-Event-ID", "tel-0000000000000000-3"}}, "/v1/telemetry/sse", nullptr);
    REQUIRE_FALSE(ids.empty());
    CHECK(ids.front() == instance + "-" + std::to_string(oldest));
    // Older than the window: resume-gap comment, then the whole window.
    std::string comments;
    std::string raw;
    ids = first_ids({{"Last-Event-ID", instance + "-0"}}, "/v1/telemetry/sse", &comments, &raw);
    REQUIRE_FALSE(ids.empty());
    CHECK(ids.front() == instance + "-" + std::to_string(oldest));
    const std::string notice = ": resume-gap 1-" + std::to_string(oldest - 1);
    CHECK(comments.find(notice) != std::string::npos);
    // One notice, directly before the first replayed main event. Samples
    // replayed alongside (no samples cursor) come without a notice.
    CHECK(raw.find(notice + "\n\nid: " + instance + "-" + std::to_string(oldest) + "\n") != std::string::npos);
    CHECK(raw.find(notice) == raw.rfind(notice));
    CHECK(raw.find("resume-gap s") == std::string::npos);
    // since=now: nothing replayed, only live events.
    Conn live(f.port);
    live.send(build_request("GET", "/v1/telemetry/sse?since=now", f.port));
    std::string acc;
    REQUIRE(live.read_until(acc, "retry: 2000\n\n"));
    REQUIRE(post(f.port, "/v1/chat/completions", chat_body(R"(,"max_tokens":2)")).status == 200);
    REQUIRE(live.read_until(acc, "request.completed"));
    const auto live_events = parse_sse(body_of(acc));
    REQUIRE_FALSE(live_events.empty());
    CHECK(json::parse(live_events.front().data).value().find("sequence")->as_int() >= next);
}

TEST_CASE("subscriber cap: the ninth stream gets 429 overloaded") {
    Fixture f;
    std::vector<std::unique_ptr<Conn>> streams;
    for (int i = 0; i < 8; ++i) {
        streams.push_back(std::make_unique<Conn>(f.port));
        streams.back()->send(build_request("GET", "/v1/telemetry/sse?since=now", f.port));
        std::string acc;
        REQUIRE(streams.back()->read_until(acc, "retry: 2000"));
    }
    CHECK(get(f.port, "/v1/sonder/health").json().find("telemetry")->find("subscribers")->as_int() == 8);
    const Reply over = get(f.port, "/v1/telemetry/ndjson");
    CHECK(over.status == 429);
    CHECK(over.header("retry-after") == "1");
    CHECK(over.json().find("error")->find("code")->as_string() == "overloaded");
    CHECK(over.json().find("error")->find("type")->as_string() == "rate_limit_error");
    streams.front()->close();
    CHECK(eventually([&] {
        return get(f.port, "/v1/sonder/health").json().find("telemetry")->find("subscribers")->as_int() == 7;
    }));
}

TEST_CASE("backpressure: a stalled subscriber loses events (counted) while chats keep completing") {
    auto o = Fixture::defaults();
    o.subscriber_queue = 8;
    o.write_stall_timeout = std::chrono::milliseconds(20000);
    Fixture f(o);
    // Subscribe and never read: the socket buffers fill, the stream thread
    // blocks in send, and the hub drops from this subscriber's queue.
    Conn stalled(f.port);
    stalled.shrink_receive_buffer();
    stalled.send(build_request("GET", "/v1/telemetry/ndjson", f.port));
    const auto t0 = std::chrono::steady_clock::now();
    int completed = 0;
    for (int i = 0; i < 3000; ++i) {
        const Reply r = post(f.port, "/v1/chat/completions", chat_body(R"(,"max_tokens":16)"));
        if (r.status == 200) ++completed;
        const auto health = get(f.port, "/v1/sonder/health").json();
        if (health.find("telemetry")->find("subscriber_dropped_events")->as_int() > 0 && i > 5) break;
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    CHECK(completed > 5);
    CHECK(seconds < 60.0);
    const auto health = get(f.port, "/v1/sonder/health").json();
    CHECK(health.find("telemetry")->find("subscriber_dropped_events")->as_int() > 0);
    // Bus-level drops are a different counter and stay at zero.
    CHECK(health.find("telemetry")->find("dropped")->as_int() == 0);
    const auto disc = get(f.port, "/.well-known/sonder-telemetry").json();
    CHECK(disc.find("stats")->find("subscriber_dropped_events")->as_int() > 0);
    stalled.close();
}

TEST_CASE("backpressure: a stalled SSE subscriber sees ': dropped N' and a matching sequence gap") {
    auto o = Fixture::defaults();
    o.subscriber_queue = 8;
    o.write_stall_timeout = std::chrono::milliseconds(20000);
    Fixture f(o);
    Conn stalled(f.port, 4096);
    stalled.send(build_request("GET", "/v1/telemetry/sse?since=now", f.port));
    std::string acc;
    REQUIRE(stalled.read_until(acc, "retry: 2000\n\n"));

    // Anchor both sequence streams (main and samples) BEFORE stalling so both
    // streams have a deterministic pre-stall baseline already read into `acc`.
    // The chat's event burst can overflow the 8-event queue before the stream
    // thread takes its first batch, so the stream may open with `: dropped N`
    // ahead of its first id: those events are older than any id the client
    // holds, and no gap can show them. Accounting therefore starts at
    // `account_from`, the end of an anchor round whose region carries no drop
    // notice of its own; ids before it only set the per-stream baseline. Every
    // later notice then covers events newer than that baseline, and every
    // later gap is announced after it.
    sonder::inference::TelemetryContext sample_ctx;
    sample_ctx.session_id = "test-session";
    REQUIRE(post(f.port, "/v1/chat/completions", chat_body(R"(,"max_tokens":1)")).status == 200);
    std::size_t account_from = std::string::npos;
    for (int round = 0; round < 5 && account_from == std::string::npos; ++round) {
        const std::size_t round_mark = acc.size();
        REQUIRE(f.server->engine()->telemetry().emit("test.backpressure.pre.sample", sample_ctx, {}));
        REQUIRE(f.server->engine()->telemetry().emit("test.backpressure.before", sample_ctx, {}));
        f.server->engine()->telemetry().flush();
        std::size_t round_end = std::string::npos;
        const auto locate = [&] {
            const auto p1 = acc.find("\"test.backpressure.pre.sample\"", round_mark);
            const auto p2 = acc.find("\"test.backpressure.before\"", round_mark);
            if (p1 == std::string::npos || p2 == std::string::npos) return false;
            const auto block_end = acc.find("\n\n", std::max(p1, p2));
            if (block_end == std::string::npos) return false;
            round_end = block_end + 2;
            return true;
        };
        REQUIRE(eventually([&] {
            if (locate()) return true;
            std::string extra;
            (void)stalled.read_until(extra, "\n\n", std::chrono::milliseconds(100));
            acc += extra;
            return locate();
        }, std::chrono::milliseconds(10000)));
        const auto notice = acc.find(": dropped ", round_mark);
        if (notice == std::string::npos || notice >= round_end) {
            account_from = round_end;
        }
    }
    REQUIRE_MESSAGE(account_from != std::string::npos,
                    "every one of 5 anchor rounds carried a ': dropped' notice; stream so far: " << acc);

    const auto dropped_so_far = [&] {
        return get(f.port, "/v1/sonder/health").json().find("telemetry")->find("subscriber_dropped_events")->as_int();
    };
    const std::int64_t baseline = dropped_so_far();
    bool emitted_stalled_sample = false;
    int posts_after_sample = 0;
    for (int i = 0; i < 3000; ++i) {
        (void)post(f.port, "/v1/chat/completions", chat_body(R"(,"max_tokens":16)"));
        if (dropped_so_far() > baseline && i > 5) {
            if (!emitted_stalled_sample) {
                // Also exercise a sample emitted while stalled (which may be
                // evicted from the 8-event subscriber queue during the flood).
                REQUIRE(f.server->engine()->telemetry().emit("test.backpressure.stalled.sample", sample_ctx, {}));
                f.server->engine()->telemetry().flush();
                emitted_stalled_sample = true;
            } else if (++posts_after_sample >= 2) {
                break;
            }
        }
    }
    REQUIRE(dropped_so_far() > baseline);

    // Drain the stalled stream: per-subscriber loss is reported in-band as
    // `: dropped N` comments, never as `telemetry.dropped` on the shared stream.
    const std::size_t mark = acc.size();
    REQUIRE_MESSAGE(eventually([&] {
        std::string more;
        (void)stalled.read_until(more, ": dropped ", std::chrono::milliseconds(200));
        acc += more;
        return acc.find(": dropped ", mark) != std::string::npos;
    }, std::chrono::milliseconds(20000)),
                    "stream closed: " << stalled.closed() << ", bytes read: " << acc.size());
    for (;;) {
        std::string drain;
        (void)stalled.read_until(drain, "\n\n\n", std::chrono::milliseconds(150));
        if (drain.empty()) break;
        acc += drain;
    }

    // With the subscriber actively reading again, emit closing anchors on both
    // streams so any main or sample drops during the flood are closed cleanly.
    const std::size_t post_mark = acc.size();
    REQUIRE(f.server->engine()->telemetry().emit("test.backpressure.after", sample_ctx, {}));
    REQUIRE(f.server->engine()->telemetry().emit("test.backpressure.post.sample", sample_ctx, {}));
    f.server->engine()->telemetry().flush();
    REQUIRE(eventually([&] {
        std::string more;
        (void)stalled.read_until(more, "\n\n", std::chrono::milliseconds(200));
        acc += more;
        const auto p1 = acc.find("\"test.backpressure.after\"", post_mark);
        const auto p2 = acc.find("\"test.backpressure.post.sample\"", post_mark);
        if (p1 == std::string::npos || p2 == std::string::npos) return false;
        return acc.find("\n\n", std::max(p1, p2)) != std::string::npos;
    }, std::chrono::milliseconds(10000)));

    const std::size_t frame_end = acc.rfind("\n\n");
    REQUIRE(frame_end != std::string::npos);
    const std::string framed = acc.substr(0, frame_end + 2);

    // Walk both streams: `: dropped N` counts evicted events across main and
    // samples combined; every gap on either stream must be covered by announced
    // drops and total gaps across both streams must equal total announced drops.
    // Lines before `account_from` only set the baseline id of each stream.
    std::uint64_t unaccounted_drops = 0;
    std::uint64_t total_announced_drops = 0;
    std::uint64_t total_gaps = 0;
    std::optional<std::uint64_t> last_main;
    std::optional<std::uint64_t> last_sample;
    int announced_comments = 0;
    int sample_ids = 0;
    std::size_t pos = 0;
    while (pos < framed.size()) {
        const std::size_t eol = framed.find('\n', pos);
        if (eol == std::string::npos) break;
        const std::string line = framed.substr(pos, eol - pos);
        const bool counted = pos >= account_from;
        pos = eol + 1;
        if (line.rfind(": dropped ", 0) == 0) {
            const std::uint64_t n = std::stoull(line.substr(10));
            CHECK(n > 0);
            if (!counted) continue;
            unaccounted_drops += n;
            total_announced_drops += n;
            ++announced_comments;
        } else if (line.rfind("id: ", 0) == 0) {
            const std::string suffix = line.substr(line.rfind('-') + 1);
            if (!suffix.empty() && suffix[0] == 's') {
                ++sample_ids;
                const std::uint64_t sseq = std::stoull(suffix.substr(1));
                if (last_sample) {
                    REQUIRE(sseq > *last_sample);
                }
                if (last_sample && counted) {
                    const std::uint64_t sgap = sseq - *last_sample - 1;
                    CHECK(sgap <= unaccounted_drops);
                    unaccounted_drops -= std::min(sgap, unaccounted_drops);
                    total_gaps += sgap;
                }
                last_sample = sseq;
                continue;
            }
            const std::uint64_t seq = std::stoull(suffix);
            if (last_main) {
                REQUIRE(seq > *last_main);
            }
            if (last_main && counted) {
                const std::uint64_t gap = seq - *last_main - 1;
                CHECK(gap <= unaccounted_drops);
                unaccounted_drops -= std::min(gap, unaccounted_drops);
                total_gaps += gap;
            }
            last_main = seq;
        }
    }
    CHECK(announced_comments > 0);
    CHECK(total_announced_drops > 0);
    CHECK(total_gaps == total_announced_drops);
    CHECK(unaccounted_drops == 0);
    CHECK(sample_ids >= 2);
    CHECK(acc.find("\"telemetry.dropped\"") == std::string::npos);
    stalled.close();
}

TEST_CASE("drain: a chat that arrives after shutdown began gets 503 not_ready (nothing executed)") {
    Fixture f;
    const std::string body = chat_body(R"(,"max_tokens":2)");
    // The head is read before shutdown; the body arrives during the drain.
    Conn c(f.port);
    c.send("POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
           "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n");
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    std::thread stopper([&] { f.server->stop(); });
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    c.send(body);
    const Reply r = parse_reply(c.read_all(std::chrono::milliseconds(5000)));
    stopper.join();
    CHECK(r.status == 503);
    const json::Value doc = r.json();
    const json::Value* err = doc.find("error");
    REQUIRE(err != nullptr);
    CHECK(err->find("code")->as_string() == "not_ready");
    CHECK(err->find("message")->as_string().find("safe to send elsewhere") != std::string::npos);
    CHECK(f.of_type("request.queued").empty());
}

TEST_CASE("timings_json computes prompt_per_second from uncached tokens and omits rate on full cache hit") {
    // 1. 99% prefix cache hit (llamacpp / llamaserver with backend_timings):
    //    1000 total prompt tokens, 990 cached, 10 uncached evaluated in 5 ms -> 2000 tok/s (not 200,000!).
    {
        si::GenerationResult r;
        r.stats.prompt_tokens = 1000;
        r.stats.cached_tokens = 990;
        r.stats.completion_tokens = 20;
        r.stats.prompt_eval_ns = 5'000'000;  // 5.0 ms
        r.stats.eval_ns = 200'000'000;       // 200.0 ms
        si::BackendTimings bt;
        bt.prompt_n = 10;
        bt.cache_n = 990;
        bt.prompt_ms = 5.0;
        r.stats.backend_timings = bt;

        const auto usage = json::Value(det::usage_json(r));
        const auto timings = json::Value(det::timings_json(r));
        CHECK(usage.find("prompt_tokens")->as_uint() == 1000u);
        CHECK(usage.find("prompt_tokens_details")->find("cached_tokens")->as_uint() == 990u);
        CHECK(timings.find("prompt_n")->as_uint() == 10u);
        CHECK(timings.find("cache_n")->as_uint() == 990u);
        CHECK(timings.find("prompt_ms")->as_double() == doctest::Approx(5.0));
        REQUIRE(timings.find("prompt_per_second") != nullptr);
        CHECK(timings.find("prompt_per_second")->as_double() == doctest::Approx(2000.0));
        REQUIRE(timings.find("predicted_per_second") != nullptr);
        CHECK(timings.find("predicted_per_second")->as_double() == doctest::Approx(100.0));
    }

    // 2. 100% prefix cache hit (0 uncached tokens): prompt_n == 0 and prompt_per_second is omitted.
    {
        si::GenerationResult r;
        r.stats.prompt_tokens = 1000;
        r.stats.cached_tokens = 1000;
        r.stats.prompt_eval_ns = 500'000;  // 0.5 ms overhead
        si::BackendTimings bt;
        bt.prompt_n = 0;
        bt.cache_n = 1000;
        r.stats.backend_timings = bt;

        const auto timings = json::Value(det::timings_json(r));
        CHECK(timings.find("prompt_n")->as_uint() == 0u);
        CHECK(timings.find("cache_n")->as_uint() == 1000u);
        CHECK(timings.find("prompt_ms")->as_double() == doctest::Approx(0.5));
        CHECK(timings.find("prompt_per_second") == nullptr);
    }

    // 3. Partial and full cache hits without backend_timings (e.g. Ollama / checkpoint restore).
    {
        si::GenerationResult r;
        r.stats.prompt_tokens = 500;
        r.stats.cached_tokens = 450;
        r.stats.prompt_eval_ns = 25'000'000;  // 25.0 ms

        const auto timings = json::Value(det::timings_json(r));
        CHECK(timings.find("prompt_n")->as_uint() == 50u);
        CHECK(timings.find("cache_n")->as_uint() == 450u);
        REQUIRE(timings.find("prompt_per_second") != nullptr);
        CHECK(timings.find("prompt_per_second")->as_double() == doctest::Approx(2000.0));

        // 100% cached and cached > prompt_tokens clamp cleanly to 0 without underflow.
        r.stats.cached_tokens = 500;
        const auto full_hit = json::Value(det::timings_json(r));
        CHECK(full_hit.find("prompt_n")->as_uint() == 0u);
        CHECK(full_hit.find("prompt_per_second") == nullptr);

        r.stats.cached_tokens = 750;
        const auto clamped = json::Value(det::timings_json(r));
        CHECK(clamped.find("prompt_n")->as_uint() == 0u);
        CHECK(clamped.find("prompt_per_second") == nullptr);
    }

    // 4. Cache miss (cached_tokens == 0 or unset) preserves full prompt_tokens and rate.
    {
        si::GenerationResult r;
        r.stats.prompt_tokens = 200;
        r.stats.cached_tokens = 0;
        r.stats.prompt_eval_ns = 100'000'000;  // 100.0 ms
        const auto miss = json::Value(det::timings_json(r));
        CHECK(miss.find("prompt_n")->as_uint() == 200u);
        CHECK(miss.find("cache_n")->as_uint() == 0u);
        REQUIRE(miss.find("prompt_per_second") != nullptr);
        CHECK(miss.find("prompt_per_second")->as_double() == doctest::Approx(2000.0));

        r.stats.cached_tokens.reset();
        const auto unreported = json::Value(det::timings_json(r));
        CHECK(unreported.find("prompt_n")->as_uint() == 200u);
        CHECK(unreported.find("cache_n") == nullptr);
        REQUIRE(unreported.find("prompt_per_second") != nullptr);
        CHECK(unreported.find("prompt_per_second")->as_double() == doctest::Approx(2000.0));
    }

    // 5. backend_timings.cache_n acts as fallback when cached_tokens is unset, while existing cached_tokens wins.
    {
        si::GenerationResult r;
        r.stats.prompt_tokens = 40;
        r.stats.prompt_eval_ns = 5'000'000;  // 5.0 ms
        si::BackendTimings bt;
        bt.cache_n = 30;
        r.stats.backend_timings = bt;

        const auto fallback = json::Value(det::timings_json(r));
        CHECK(fallback.find("cache_n")->as_uint() == 30u);
        CHECK(fallback.find("prompt_n")->as_uint() == 10u);
        REQUIRE(fallback.find("prompt_per_second") != nullptr);
        CHECK(fallback.find("prompt_per_second")->as_double() == doctest::Approx(2000.0));

        r.stats.cached_tokens = 0;
        bt.prompt_n = 20;
        bt.cache_n = 19;
        r.stats.backend_timings = bt;
        r.stats.prompt_eval_ns = 4'000'000;  // 4.0 ms
        const auto precedence = json::Value(det::timings_json(r));
        CHECK(precedence.find("cache_n")->as_uint() == 0u);
        CHECK(precedence.find("prompt_n")->as_uint() == 20u);
        REQUIRE(precedence.find("prompt_per_second") != nullptr);
        CHECK(precedence.find("prompt_per_second")->as_double() == doctest::Approx(5000.0));
    }

    // 6. Unmeasured prompt_eval_ns omits prompt_ms and prompt_per_second.
    {
        si::GenerationResult r;
        r.stats.prompt_tokens = 128;
        r.stats.cached_tokens = 64;
        r.stats.prompt_eval_ns = 0;
        const auto unmeasured = json::Value(det::timings_json(r));
        CHECK(unmeasured.find("prompt_n")->as_uint() == 64u);
        CHECK(unmeasured.find("cache_n")->as_uint() == 64u);
        CHECK(unmeasured.find("prompt_ms") == nullptr);
        CHECK(unmeasured.find("prompt_per_second") == nullptr);
    }

    // 7. Seam 6: timing-only SSE consumers see prompt_total_n = prompt_n + cache_n (overflow-checked).
    {
        si::GenerationResult r;
        r.stats.prompt_tokens = 8;
        r.stats.cached_tokens = 3;
        const auto timings = json::Value(det::timings_json(r));
        CHECK(timings.find("prompt_n")->as_uint() == 5u);
        CHECK(timings.find("cache_n")->as_uint() == 3u);
        REQUIRE(timings.find("prompt_total_n") != nullptr);
        CHECK(timings.find("prompt_total_n")->as_uint() == 8u);

        // Overflow guard omits prompt_total_n instead of wrapping.
        si::GenerationResult ovf;
        si::BackendTimings ovf_bt;
        ovf_bt.prompt_n = std::numeric_limits<std::uint64_t>::max();
        ovf_bt.cache_n = 1u;
        ovf.stats.backend_timings = ovf_bt;
        const auto ovf_timings = json::Value(det::timings_json(ovf));
        CHECK(ovf_timings.find("prompt_total_n") == nullptr);

        // When !has_cached_tokens and backend_timings->prompt_n < stats.prompt_tokens,
        // prompt_total_n never under-reports stats.prompt_tokens.
        si::GenerationResult nc;
        nc.stats.prompt_tokens = 12u;
        si::BackendTimings nc_bt;
        nc_bt.prompt_n = 7u;
        nc.stats.backend_timings = nc_bt;
        const auto nc_timings = json::Value(det::timings_json(nc));
        CHECK(nc_timings.find("cache_n") == nullptr);
        CHECK(nc_timings.find("prompt_n")->as_uint() == 7u);
        REQUIRE(nc_timings.find("prompt_total_n") != nullptr);
        CHECK(nc_timings.find("prompt_total_n")->as_uint() == 12u);
    }
}

TEST_CASE("embeddings: HTTP correlation headers emit request.queued, request.started and terminal telemetry") {
    Fixture f;
    const Reply r = post(f.port, "/v1/embeddings", R"({"input":["alpha","beta"]})",
                         {{"X-Sonder-Run-Id", "embed-run-42"},
                          {"X-Sonder-Parent-Request-Id", "turn-E42"},
                          {"X-Sonder-Agent-Id", "agent-embed"},
                          {"X-Sonder-Task-Id", "task-embed"},
                          {"X-Sonder-Workload", "owner_orchestrator"},
                          {"X-Sonder-Priority", "subagent"}});
    REQUIRE_MESSAGE(r.status == 200, r.body);
    const std::string request_id = r.json().find("sonder")->find("request_id")->as_string();
    REQUIRE_FALSE(request_id.empty());

    std::vector<std::string> lifecycle;
    for (const auto& e : f.envelopes()) {
        const json::Value* rid = e.find("request_id");
        if (rid == nullptr || !rid->is_string() || rid->as_string() != request_id) continue;
        const std::string type = e.find("event_type")->as_string();
        if (type.rfind("request.", 0) != 0) continue;
        lifecycle.push_back(type);
        CHECK(e.find("run_id")->as_string() == "embed-run-42");
        CHECK(e.find("agent_id")->as_string() == "agent-embed");
        CHECK(e.find("task_id")->as_string() == "task-embed");
        const json::Value* attrs = e.find("attributes");
        REQUIRE(attrs != nullptr);
        CHECK(attrs->find("kind")->as_string() == "embed");
        REQUIRE(attrs->find("parent_request_id") != nullptr);
        CHECK(attrs->find("parent_request_id")->as_string() == "turn-E42");
        REQUIRE(attrs->find("priority_class") != nullptr);
        CHECK(attrs->find("priority_class")->as_string() == "subagent");
        REQUIRE(attrs->find("admission") != nullptr);
        CHECK(attrs->find("admission")->find("priority")->as_string() == "subagent");
        if (type == "request.started") {
            CHECK(attrs->find("inputs")->as_uint() == 2u);
            CHECK_FALSE(attrs->find("scheduled")->as_bool());
        } else if (type == "request.completed") {
            CHECK(attrs->find("outcome")->as_string() == "completed");
            CHECK(attrs->find("inputs")->as_uint() == 2u);
            CHECK(attrs->find("prompt_tokens")->as_uint() > 0u);
            CHECK(attrs->find("total_ms")->as_double() >= 0.0);
        }
    }
    CHECK(lifecycle == std::vector<std::string>{"request.queued", "request.started", "request.completed"});

    // Plain /v1/embeddings without headers still emits request.started and omits parent_request_id.
    const Reply plain = post(f.port, "/v1/embeddings", R"({"input":"plain"})");
    REQUIRE(plain.status == 200);
    const std::string plain_id = plain.json().find("sonder")->find("request_id")->as_string();
    std::vector<std::string> plain_lifecycle;
    for (const auto& e : f.envelopes()) {
        const json::Value* rid = e.find("request_id");
        if (rid == nullptr || !rid->is_string() || rid->as_string() != plain_id) continue;
        const std::string type = e.find("event_type")->as_string();
        if (type.rfind("request.", 0) != 0) continue;
        plain_lifecycle.push_back(type);
        CHECK(e.find("attributes")->find("parent_request_id") == nullptr);
    }
    CHECK(plain_lifecycle == std::vector<std::string>{"request.queued", "request.started", "request.completed"});

    // Unsupported backend (501) still emits request.queued -> request.started -> request.failed with parent_request_id.
    struct NoEmbedModel final : si::BackendModel {
        si::ModelDescriptor desc;
        NoEmbedModel() {
            desc.name = "noembed:tiny";
            desc.backend = "noembed";
            desc.context_length = 4096;
        }
        const si::ModelDescriptor& descriptor() const override { return desc; }
        si::Result<si::GenerateStats> generate(const si::GenerateRequest&, const si::CancellationToken&,
                                               const si::TokenCallback&) override {
            return si::Status(si::ErrorCode::unsupported, "unused");
        }
    };
    struct NoEmbedBackend final : si::Backend {
        std::shared_ptr<NoEmbedModel> model = std::make_shared<NoEmbedModel>();
        std::string name() const override { return "noembed"; }
        std::string description() const override { return "no-embed test backend"; }
        si::BackendCapabilities capabilities() const override { return {}; }
        si::Result<std::string> probe() override { return std::string("1"); }
        si::Result<std::vector<si::ModelDescriptor>> list_models() override {
            return std::vector<si::ModelDescriptor>{model->desc};
        }
        si::Result<std::shared_ptr<si::BackendModel>> load_model(const si::ModelLoadOptions&) override {
            return std::shared_ptr<si::BackendModel>(model);
        }
    };
    auto opts = Fixture::defaults();
    opts.models = {"noembed:tiny"};
    opts.backend.backend.clear();
    opts.backend_instance = std::make_shared<NoEmbedBackend>();
    Fixture noembed(opts);
    const Reply fail = post(noembed.port, "/v1/embeddings", R"({"input":"x"})",
                            {{"X-Sonder-Run-Id", "embed-run-501"},
                             {"X-Sonder-Parent-Request-Id", "turn-E501"}});
    CHECK(fail.status == 501);
    std::vector<std::string> fail_lifecycle;
    for (const auto& e : noembed.envelopes()) {
        const json::Value* run = e.find("run_id");
        if (run == nullptr || !run->is_string() || run->as_string() != "embed-run-501") continue;
        const std::string type = e.find("event_type")->as_string();
        if (type.rfind("request.", 0) != 0) continue;
        fail_lifecycle.push_back(type);
        const json::Value* attrs = e.find("attributes");
        REQUIRE(attrs != nullptr);
        CHECK(attrs->find("kind")->as_string() == "embed");
        REQUIRE(attrs->find("parent_request_id") != nullptr);
        CHECK(attrs->find("parent_request_id")->as_string() == "turn-E501");
        if (type == "request.failed") {
            CHECK(attrs->find("error_code")->as_string() == "unsupported");
        }
    }
    CHECK(fail_lifecycle == std::vector<std::string>{"request.queued", "request.started", "request.failed"});
}

TEST_CASE("telemetry level metrics: live SSE and NDJSON streams emit complete request lifecycle and model attribution") {
    auto o = Fixture::defaults();
    o.telemetry_level = si::TelemetryLevel::metrics;
    o.models = {"mock:tiny", "mock:alt"};
    o.lazy_models = true;
    Fixture f(o);

    const Reply disc_reply = get(f.port, "/.well-known/sonder-telemetry");
    REQUIRE(disc_reply.status == 200);
    CHECK(disc_reply.json().find("sampling_level")->as_string() == "metrics");

    Conn sse(f.port);
    sse.send(build_request("GET", "/v1/telemetry/sse?since=now", f.port));
    std::string sse_acc;
    REQUIRE(sse.read_until(sse_acc, "retry: 2000\n\n"));

    Conn nd(f.port);
    nd.send(build_request("GET", "/v1/telemetry/ndjson?since=now", f.port));
    std::string nd_acc;
    REQUIRE(nd.read_until(nd_acc, "\r\n\r\n"));

    const std::vector<std::pair<std::string, std::string>> corr_headers = {
        {"X-Sonder-Run-Id", "vis01-metrics-run"},
        {"X-Sonder-Parent-Request-Id", "rt-parent-1"},
        {"X-Sonder-Agent-Id", "agent-vis01"},
        {"X-Sonder-Task-Id", "task-vis01"},
        {"X-Sonder-Priority", "interactive"}};

    const Reply chat_res = post(f.port, "/v1/chat/completions", chat_body(R"(,"max_tokens":3)"), corr_headers);
    REQUIRE_MESSAGE(chat_res.status == 200, chat_res.body);
    const std::string chat_id = chat_res.json().find("sonder")->find("request_id")->as_string();
    CHECK(chat_res.header("x-sonder-request-id") == chat_id);

    const Reply msg_res = post(
        f.port, "/v1/messages",
        R"({"model":"mock:alt","max_tokens":3,"messages":[{"role":"user","content":"hello anthropic"}]})",
        corr_headers);
    REQUIRE_MESSAGE(msg_res.status == 200, msg_res.body);
    const std::string msg_id = msg_res.header("x-sonder-request-id");
    REQUIRE_FALSE(msg_id.empty());

    const Reply resp_res = post(f.port, "/v1/responses", R"({"model":"default","input":"hello responses","max_output_tokens":3})",
                                corr_headers);
    REQUIRE_MESSAGE(resp_res.status == 200, resp_res.body);
    const std::string resp_id = resp_res.header("x-sonder-request-id");
    REQUIRE_FALSE(resp_id.empty());

    const Reply comp_res = post(f.port, "/v1/completions", R"({"model":"default","prompt":"hello comp","max_tokens":3})",
                                corr_headers);
    REQUIRE_MESSAGE(comp_res.status == 200, comp_res.body);
    const std::string comp_id = comp_res.json().find("sonder")->find("request_id")->as_string();

    const Reply emb_res = post(f.port, "/v1/embeddings", R"({"model":"default","input":"embed me"})", corr_headers);
    REQUIRE_MESSAGE(emb_res.status == 200, emb_res.body);
    const std::string emb_id = emb_res.json().find("sonder")->find("request_id")->as_string();

    const Reply rerank_res = post(
        f.port, "/v1/rerank",
        R"({"model":"mock:alt","query":"q","documents":["doc a","doc b"]})", corr_headers);
    REQUIRE_MESSAGE(rerank_res.status == 200, rerank_res.body);
    const std::string rerank_id = rerank_res.json().find("sonder")->find("request_id")->as_string();

    const Reply score_res = post(
        f.port, "/v1/score",
        R"({"model":"default","pairs":[["q","doc a"]]})", corr_headers);
    REQUIRE_MESSAGE(score_res.status == 200, score_res.body);
    const std::string score_id = score_res.json().find("sonder")->find("request_id")->as_string();

    // Flush the bus so every event has reached the hub, then read up to the exact
    // latest main-stream sequence on both live SSE and NDJSON transports.
    f.envelopes();
    const std::string instance = f.server->instance_id();
    const std::int64_t main_next =
        get(f.port, "/.well-known/sonder-telemetry").json().find("resume")->find("next_sequence")->as_int();
    REQUIRE(main_next > 0);
    const std::string want_sse_tail = "id: " + instance + "-" + std::to_string(main_next - 1) + "\ndata: ";
    REQUIRE(sse.read_until(sse_acc, want_sse_tail));
    // Ensure the trailing "\n\n" of that final SSE frame has arrived.
    REQUIRE(eventually([&] {
        const auto pos = sse_acc.find(want_sse_tail);
        if (pos == std::string::npos) return false;
        if (sse_acc.find("\n\n", pos) != std::string::npos) return true;
        std::string extra;
        sse.read_until(extra, "\n\n", std::chrono::milliseconds(100));
        sse_acc += extra;
        return sse_acc.find("\n\n", pos) != std::string::npos;
    }));
    const std::string want_nd_tail = "\"event_id\":\"" + instance + "-" + std::to_string(main_next - 1) + "\"";
    REQUIRE(nd.read_until(nd_acc, want_nd_tail));
    REQUIRE(eventually([&] {
        const auto pos = nd_acc.find(want_nd_tail);
        if (pos == std::string::npos) return false;
        if (nd_acc.find('\n', pos) != std::string::npos) return true;
        std::string extra;
        nd.read_until(extra, "\n", std::chrono::milliseconds(100));
        nd_acc += extra;
        return nd_acc.find('\n', pos) != std::string::npos;
    }));

    const auto sse_frames = parse_sse(body_of(sse_acc));
    REQUIRE_FALSE(sse_frames.empty());
    std::vector<json::Value> live_envs;
    for (const auto& fr : sse_frames) {
        auto parsed = json::parse(fr.data);
        REQUIRE(parsed.ok());
        live_envs.push_back(parsed.value());
    }

    auto check_request = [&](const std::string& rid, const std::string& expected_kind,
                             const std::string& expected_model, const std::string& expected_req_model,
                             bool expect_decode_stages) {
        CAPTURE(rid);
        std::vector<std::string> req_events;
        bool saw_decode_started = false;
        bool saw_prefill_completed = false;
        bool saw_decode_completed = false;
        for (const auto& e : live_envs) {
            CHECK(e.find("event_type")->as_string() != "inference.token.generated");
            const json::Value* erid = e.find("request_id");
            if (erid == nullptr || !erid->is_string() || erid->as_string() != rid) continue;
            CHECK(e.find("sampling")->find("level")->as_string() == "metrics");
            CHECK(e.find("producer")->find("stream") == nullptr);
            CHECK(e.find("run_id")->as_string() == "vis01-metrics-run");
            CHECK(e.find("agent_id")->as_string() == "agent-vis01");
            CHECK(e.find("task_id")->as_string() == "task-vis01");
            const std::string type = e.find("event_type")->as_string();
            if (type == "inference.decode.started") saw_decode_started = true;
            if (type == "inference.prefill.completed") saw_prefill_completed = true;
            if (type == "inference.decode.completed") saw_decode_completed = true;
            if (type.rfind("request.", 0) == 0) {
                req_events.push_back(type);
                const json::Value* attrs = e.find("attributes");
                REQUIRE(attrs != nullptr);
                REQUIRE(attrs->find("kind") != nullptr);
                CHECK(attrs->find("kind")->as_string() == expected_kind);
                REQUIRE(attrs->find("model") != nullptr);
                CHECK(attrs->find("model")->as_string() == expected_model);
                REQUIRE(attrs->find("requested_model") != nullptr);
                CHECK(attrs->find("requested_model")->as_string() == expected_req_model);
                REQUIRE(attrs->find("parent_request_id") != nullptr);
                CHECK(attrs->find("parent_request_id")->as_string() == "rt-parent-1");
            }
        }
        CHECK(req_events == std::vector<std::string>{"request.queued", "request.started", "request.completed"});
        if (expect_decode_stages) {
            CHECK(saw_decode_started);
            CHECK(saw_prefill_completed);
            CHECK(saw_decode_completed);
        }
    };

    check_request(chat_id, "chat", "mock:tiny", "default", true);
    check_request(msg_id, "chat", "mock:alt", "mock:alt", true);
    check_request(resp_id, "chat", "mock:tiny", "default", true);
    check_request(comp_id, "generate", "mock:tiny", "default", true);
    check_request(emb_id, "embed", "mock:tiny", "default", false);
    check_request(rerank_id, "rerank", "mock:alt", "mock:alt", false);
    check_request(score_id, "score", "mock:tiny", "default", false);

    // NDJSON carries the same metrics-level request.completed for the final request.
    CHECK(nd_acc.find("\"event_type\":\"request.completed\"") != std::string::npos);
    CHECK(nd_acc.find("\"inference.token.generated\"") == std::string::npos);
}

TEST_CASE("telemetry level metrics: pre-session and lazy-load failures emit request.failed on live stream without request.started") {
    auto o = Fixture::defaults();
    o.telemetry_level = si::TelemetryLevel::metrics;
    o.models = {"mock:tiny", "not-a-mock-model"};
    o.lazy_models = true;
    Fixture f(o);

    Conn sse(f.port);
    sse.send(build_request("GET", "/v1/telemetry/sse?since=now", f.port));
    std::string sse_acc;
    REQUIRE(sse.read_until(sse_acc, "retry: 2000\n\n"));

    const std::vector<std::pair<std::string, std::string>> corr_headers = {
        {"X-Sonder-Run-Id", "vis01-fail-run"},
        {"X-Sonder-Parent-Request-Id", "rt-fail-parent"},
        {"X-Sonder-Agent-Id", "agent-fail"},
        {"X-Sonder-Task-Id", "task-fail"},
        {"X-Sonder-Priority", "subagent"}};

    // 1. Lazy model load failure in residency->acquire (registered model cannot load on backend).
    const Reply lazy_fail = post(
        f.port, "/v1/chat/completions",
        R"({"model":"not-a-mock-model","messages":[{"role":"user","content":"hi"}]})", corr_headers);
    CHECK(lazy_fail.status == 404);
    const std::string lazy_rid = lazy_fail.header("x-sonder-request-id");
    REQUIRE_FALSE(lazy_rid.empty());

    // 2. Unserved model (404 model_not_found) across completions, embeddings, rerank, score.
    const Reply comp_404 = post(
        f.port, "/v1/completions", R"({"model":"ghost:model","prompt":"hi"})", corr_headers);
    CHECK(comp_404.status == 404);
    const std::string comp_rid = comp_404.header("x-sonder-request-id");
    REQUIRE_FALSE(comp_rid.empty());

    const Reply emb_404 = post(
        f.port, "/v1/embeddings", R"({"model":"ghost:model","input":"hi"})", corr_headers);
    CHECK(emb_404.status == 404);
    const std::string emb_rid = emb_404.header("x-sonder-request-id");
    REQUIRE_FALSE(emb_rid.empty());

    const Reply rerank_404 = post(
        f.port, "/v1/rerank", R"({"model":"ghost:model","query":"q","documents":["a"]})", corr_headers);
    CHECK(rerank_404.status == 404);
    const std::string rerank_rid = rerank_404.header("x-sonder-request-id");
    REQUIRE_FALSE(rerank_rid.empty());

    const Reply score_404 = post(
        f.port, "/v1/score", R"({"model":"ghost:model","pairs":[["q","a"]]})", corr_headers);
    CHECK(score_404.status == 404);
    const std::string score_rid = score_404.header("x-sonder-request-id");
    REQUIRE_FALSE(score_rid.empty());

    // 3. Grammar validation refusal before Session creation, /v1/responses missing history, and watcher-thread 503.
    const Reply cap_400 = post(
        f.port, "/v1/chat/completions",
        R"({"model":"default","response_format":{"type":"json_schema","json_schema":{"name":"bad","schema":{"type":"not_a_type"}}},"messages":[{"role":"user","content":"hi"}]})",
        corr_headers);
    CHECK(cap_400.status == 400);
    const std::string cap_rid = cap_400.header("x-sonder-request-id");
    REQUIRE_FALSE(cap_rid.empty());

    const Reply resp_404 = post(
        f.port, "/v1/responses",
        R"({"model":"default","previous_response_id":"resp_missing","input":"hi"})", corr_headers);
    CHECK(resp_404.status == 404);
    const std::string resp_rid = resp_404.header("x-sonder-request-id");
    REQUIRE_FALSE(resp_rid.empty());

    det::fail_watcher_spawns_for_test().store(1);
    const Reply watcher_503 = post(
        f.port, "/v1/chat/completions",
        R"({"model":"default","messages":[{"role":"user","content":"hi"}]})", corr_headers);
    det::fail_watcher_spawns_for_test().store(0);
    CHECK(watcher_503.status == 503);
    const std::string watcher_rid = watcher_503.header("x-sonder-request-id");
    REQUIRE_FALSE(watcher_rid.empty());

    // 4. Malformed JSON body and hostile oversized UTF-8/control-char model name on authenticated inference endpoint.
    const Reply bad_json = post(f.port, "/v1/chat/completions", "{not-json", corr_headers);
    CHECK(bad_json.status == 400);
    const std::string bad_rid = bad_json.header("x-sonder-request-id");
    REQUIRE_FALSE(bad_rid.empty());

    std::string huge_model;
    huge_model.reserve(8192);
    for (int i = 0; i < 2000; ++i) huge_model += "\xF0\x9F\x9A\x80";  // 4-byte UTF-8 rocket (8000 bytes total)
    const Reply huge_404 = post(
        f.port, "/v1/chat/completions",
        json::Value(json::Object{{"model", huge_model},
                                 {"messages", json::Array{json::Object{{"role", "user"}, {"content", "hi"}}}}}).dump(),
        corr_headers);
    CHECK(huge_404.status == 404);
    const std::string huge_rid = huge_404.header("x-sonder-request-id");
    REQUIRE_FALSE(huge_rid.empty());

    f.envelopes();
    const std::string instance = f.server->instance_id();
    const std::int64_t main_next =
        get(f.port, "/.well-known/sonder-telemetry").json().find("resume")->find("next_sequence")->as_int();
    REQUIRE(main_next > 0);
    const std::string want_tail = "id: " + instance + "-" + std::to_string(main_next - 1) + "\ndata: ";
    REQUIRE(sse.read_until(sse_acc, want_tail, std::chrono::milliseconds(3000)));
    REQUIRE(eventually([&] {
        const auto pos = sse_acc.find(want_tail);
        if (pos == std::string::npos) return false;
        if (sse_acc.find("\n\n", pos) != std::string::npos) return true;
        std::string extra;
        sse.read_until(extra, "\n\n", std::chrono::milliseconds(100));
        sse_acc += extra;
        return sse_acc.find("\n\n", pos) != std::string::npos;
    }));

    const auto sse_frames = parse_sse(body_of(sse_acc));
    std::vector<json::Value> live_envs;
    for (const auto& fr : sse_frames) {
        auto parsed = json::parse(fr.data);
        REQUIRE(parsed.ok());
        live_envs.push_back(parsed.value());
    }

    auto verify_pre_session_failure = [&](const std::string& rid, const std::string& expected_kind,
                                          const std::string& expected_code,
                                          const std::optional<std::string>& expected_model,
                                          const std::optional<std::string>& expected_req_model) {
        CAPTURE(rid);
        int failed_count = 0;
        for (const auto& e : live_envs) {
            const json::Value* erid = e.find("request_id");
            if (erid == nullptr || !erid->is_string() || erid->as_string() != rid) continue;
            const std::string type = e.find("event_type")->as_string();
            CHECK(type != "request.started");
            CHECK(type != "request.queued");
            if (type != "request.failed") continue;
            ++failed_count;
            CHECK(e.find("sampling")->find("level")->as_string() == "metrics");
            CHECK(e.find("run_id")->as_string() == "vis01-fail-run");
            CHECK(e.find("agent_id")->as_string() == "agent-fail");
            CHECK(e.find("task_id")->as_string() == "task-fail");
            const json::Value* attrs = e.find("attributes");
            REQUIRE(attrs != nullptr);
            CHECK(attrs->find("kind")->as_string() == expected_kind);
            CHECK(attrs->find("outcome")->as_string() == "failed");
            CHECK(attrs->find("error_code")->as_string() == expected_code);
            CHECK_FALSE(attrs->find("backend_started")->as_bool());
            CHECK(attrs->find("parent_request_id")->as_string() == "rt-fail-parent");
            CHECK(attrs->find("priority_class")->as_string() == "subagent");
            if (expected_model) {
                REQUIRE(attrs->find("model") != nullptr);
                CHECK(attrs->find("model")->as_string() == *expected_model);
            }
            if (expected_req_model) {
                REQUIRE(attrs->find("requested_model") != nullptr);
                CHECK(attrs->find("requested_model")->as_string() == *expected_req_model);
            }
        }
        CHECK(failed_count == 1);
    };

    verify_pre_session_failure(lazy_rid, "chat", "model_not_found", "not-a-mock-model", "not-a-mock-model");
    verify_pre_session_failure(comp_rid, "generate", "model_not_found", "ghost:model", "ghost:model");
    verify_pre_session_failure(emb_rid, "embed", "model_not_found", "ghost:model", "ghost:model");
    verify_pre_session_failure(rerank_rid, "rerank", "model_not_found", "ghost:model", "ghost:model");
    verify_pre_session_failure(score_rid, "score", "model_not_found", "ghost:model", "ghost:model");
    verify_pre_session_failure(cap_rid, "chat", "unsupported_parameter", "mock:tiny", "default");
    verify_pre_session_failure(resp_rid, "chat", "not_found", "mock:tiny", "default");
    verify_pre_session_failure(watcher_rid, "chat", "overloaded", "mock:tiny", "default");
    verify_pre_session_failure(bad_rid, "chat", "invalid_json", std::nullopt, std::nullopt);
    verify_pre_session_failure(huge_rid, "chat", "model_not_found", std::nullopt, std::nullopt);
    for (const auto& e : live_envs) {
        const json::Value* erid = e.find("request_id");
        if (erid == nullptr || !erid->is_string() || erid->as_string() != huge_rid) continue;
        const json::Value* attrs = e.find("attributes");
        REQUIRE(attrs != nullptr);
        const std::string m = attrs->find("model")->as_string();
        const std::string rm = attrs->find("requested_model")->as_string();
        CHECK_FALSE(m.empty());
        CHECK(m.size() <= si::kMaxEvidenceStringBytes);
        CHECK(m.size() % 4 == 0);  // truncated cleanly on a 4-byte UTF-8 codepoint boundary
        CHECK(rm == m);
    }
}

#if defined(SONDER_HAS_LLAMACPP_BACKEND)
// VIS-00: `serve --telemetry-level deep` only reached the engine's TelemetryBus;
// make_backend(opts.backend) built the llamacpp backend at the default (standard)
// level, so backend.layer.timing / backend.operator.activity could never fire.
// With no model loaded the observable seam is the backend's layer_telemetry
// capability, which the llamacpp backend advertises only when it was configured
// at TelemetryLevel::deep.
namespace {
srv::ServerOptions llamacpp_options_at(si::TelemetryLevel level) {
    auto o = Fixture::defaults();
    o.backend.backend = "llamacpp";
    o.models = {"unused.gguf"};
    o.lazy_models = true;  // no model weights needed: register only
    o.telemetry_level = level;
    return o;
}

const si::CapabilityStatus* layer_cap(const std::vector<si::CapabilityStatusEntry>& entries) {
    for (const auto& e : entries) {
        if (e.first == "layer_telemetry") return &e.second;
    }
    return nullptr;
}
}  // namespace

TEST_CASE("serve telemetry level deep reaches the llamacpp backend (layer/operator emitters configured)") {
    Fixture f(llamacpp_options_at(si::TelemetryLevel::deep));
    REQUIRE(f.server->engine() != nullptr);
    auto backend = f.server->engine()->find_backend("llamacpp");
    REQUIRE(backend != nullptr);
    CHECK(backend->capabilities().has(si::Capability::layer_telemetry));
    const auto statuses = backend->capability_statuses();
    const auto* cap = layer_cap(statuses);
    REQUIRE(cap != nullptr);
    CHECK(cap->configured == si::CapabilityState::yes);
}

TEST_CASE("serve telemetry level standard/metrics/off keeps llamacpp layer telemetry off") {
    for (const auto level : {si::TelemetryLevel::off, si::TelemetryLevel::metrics, si::TelemetryLevel::standard}) {
        CAPTURE(static_cast<int>(level));
        Fixture f(llamacpp_options_at(level));
        REQUIRE(f.server->engine() != nullptr);
        auto backend = f.server->engine()->find_backend("llamacpp");
        REQUIRE(backend != nullptr);
        CHECK_FALSE(backend->capabilities().has(si::Capability::layer_telemetry));
        const auto statuses = backend->capability_statuses();
        const auto* cap = layer_cap(statuses);
        REQUIRE(cap != nullptr);
        CHECK(cap->configured == si::CapabilityState::no);
    }
}
#endif

#if defined(SONDER_INFERENCE_TEST_HOOKS)
namespace sonder::inference::detail {
std::uint64_t telemetry_bus_lock_acquisitions_on_this_thread() noexcept;
bool take_telemetry_serialized_under_bus_lock_on_this_thread() noexcept;
}  // namespace sonder::inference::detail
#endif

namespace {
class BlockingTelemetrySink final : public si::TelemetrySink {
public:
    void write_stream_event(si::TelemetryStream stream, std::uint64_t sequence, std::string_view line) override {
        std::unique_lock<std::mutex> lock(mu_);
        entered_ = true;
        cv_.notify_all();
        cv_.wait(lock, [this] { return open_; });
        seen_.push_back({stream, sequence, std::string(line)});
    }
    void write(std::string_view) override {}

    bool wait_entered() {
        std::unique_lock<std::mutex> lock(mu_);
        return cv_.wait_for(lock, std::chrono::seconds(5), [this] { return entered_; });
    }

    void open() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            open_ = true;
        }
        cv_.notify_all();
    }

    struct Entry {
        si::TelemetryStream stream;
        std::uint64_t sequence;
        std::string line;
    };

    std::vector<Entry> entries() const {
        std::lock_guard<std::mutex> lock(mu_);
        return seen_;
    }

private:
    mutable std::mutex mu_;
    std::condition_variable cv_;
    bool entered_ = false;
    bool open_ = false;
    std::vector<Entry> seen_;
};
}  // namespace

TEST_CASE("TelemetryBus emit serializes outside mutex with single lock and gap-free contention ordering") {
#if defined(SONDER_INFERENCE_TEST_HOOKS)
    {
        auto gate = std::make_shared<BlockingTelemetrySink>();
        si::TelemetryOptions opts;
        opts.level = si::TelemetryLevel::deep;
        opts.queue_capacity = 2;
        opts.drop_report_interval = std::chrono::hours(1);
        opts.synthetic = false;
        si::TelemetryBus bus(opts);

        // Before any sink is attached, enabled() is lock-free and false.
        const auto before_no_sink = si::detail::telemetry_bus_lock_acquisitions_on_this_thread();
        CHECK_FALSE(bus.enabled(si::TelemetryLevel::metrics));
        CHECK(si::detail::telemetry_bus_lock_acquisitions_on_this_thread() - before_no_sink == 0);

        bus.add_sink(gate);

        // With an active sink, enabled() must not acquire the bus mutex.
        const auto before_enabled = si::detail::telemetry_bus_lock_acquisitions_on_this_thread();
        CHECK(bus.enabled(si::TelemetryLevel::standard));
        CHECK(si::detail::telemetry_bus_lock_acquisitions_on_this_thread() - before_enabled == 0);

        si::TelemetryContext ctx;
        ctx.session_id = "sess-lock-check";
        ctx.run_id = "run-lock-1";
        ctx.request_id = "req-lock-1";
        ctx.agent_id = "agent-1";
        ctx.task_id = "task-1";
        ctx.model_instance_id = "inst-1";
        ctx.device_id = "gpu-0";
        ctx.synthetic_work = true;

        (void)si::detail::take_telemetry_serialized_under_bus_lock_on_this_thread();
        const auto before_emit = si::detail::telemetry_bus_lock_acquisitions_on_this_thread();
        REQUIRE(bus.emit("inference.token.generated", ctx,
                         json::Object{{"index", 0}, {"text", "hello \"world\"\n\xF0\x9F\x9A\x80"}},
                         si::TelemetryLevel::standard));
        const auto emit_locks = si::detail::telemetry_bus_lock_acquisitions_on_this_thread() - before_emit;
        const bool serialized_under_lock = si::detail::take_telemetry_serialized_under_bus_lock_on_this_thread();
        CHECK(emit_locks == 1);
        CHECK_FALSE(serialized_under_lock);

        // Wait until writer pops event 0 and blocks inside the sink, then fill queue_capacity (2).
        REQUIRE(gate->wait_entered());
        REQUIRE(bus.emit("device.memory.sample", ctx, json::Object{{"vram", 1234}}, si::TelemetryLevel::metrics));
        REQUIRE(bus.emit("inference.token.generated", ctx, json::Object{{"index", 1}}, si::TelemetryLevel::standard));

        // Queue is now full: drop-on-full takes at most 1 lock and skips envelope serialization.
        (void)si::detail::take_telemetry_serialized_under_bus_lock_on_this_thread();
        const auto before_drop = si::detail::telemetry_bus_lock_acquisitions_on_this_thread();
        CHECK_FALSE(bus.emit("inference.token.generated", ctx, json::Object{{"index", 2}},
                             si::TelemetryLevel::standard));
        const auto drop_locks = si::detail::telemetry_bus_lock_acquisitions_on_this_thread() - before_drop;
        CHECK(drop_locks <= 1);
        CHECK_FALSE(si::detail::take_telemetry_serialized_under_bus_lock_on_this_thread());
        CHECK(bus.dropped_events() == 1);

        gate->open();
        REQUIRE(bus.shutdown());

        // Verify exact envelope structure parity against make_envelope on both streams.
        const auto entries = gate->entries();
        REQUIRE(entries.size() == 4);  // 2 main + 1 sample + 1 final telemetry.dropped
        auto first_parsed = json::parse(entries[0].line);
        REQUIRE(first_parsed.ok());
        const auto expected_env = json::Value(bus.make_envelope(
            "inference.token.generated", ctx,
            json::Object{{"index", 0}, {"text", "hello \"world\"\n\xF0\x9F\x9A\x80"}}, 0,
            si::TelemetryLevel::standard));
        CHECK(first_parsed.value().find("schema")->as_string() == expected_env.find("schema")->as_string());
        CHECK(first_parsed.value().find("event_id")->as_string() == expected_env.find("event_id")->as_string());
        CHECK(first_parsed.value().find("sequence")->as_uint() == 0u);
        CHECK(first_parsed.value().find("event_type")->as_string() == "inference.token.generated");
        CHECK(first_parsed.value().find("session_id")->as_string() == "sess-lock-check");
        CHECK(first_parsed.value().find("run_id")->as_string() == "run-lock-1");
        CHECK(first_parsed.value().find("request_id")->as_string() == "req-lock-1");
        CHECK(first_parsed.value().find("agent_id")->as_string() == "agent-1");
        CHECK(first_parsed.value().find("task_id")->as_string() == "task-1");
        CHECK(first_parsed.value().find("model_instance_id")->as_string() == "inst-1");
        CHECK(first_parsed.value().find("device_id")->as_string() == "gpu-0");
        CHECK(first_parsed.value().find("producer")->dump() == expected_env.find("producer")->dump());
        CHECK(first_parsed.value().find("sampling")->dump() == expected_env.find("sampling")->dump());
        CHECK(first_parsed.value().find("attributes")->dump() == expected_env.find("attributes")->dump());
    }
#endif

    // Contention check (unpressured and drop-on-full): 8 concurrent producers across both streams
    // must deliver strictly ordered, gap-free per-stream sequence numbers.
    for (const std::size_t cap : {std::size_t{4096}, std::size_t{16}}) {
        CAPTURE(cap);
        auto sink = std::make_shared<BlockingTelemetrySink>();
        sink->open();
        si::TelemetryOptions opts;
        opts.level = si::TelemetryLevel::standard;
        opts.queue_capacity = cap;
        opts.drop_report_interval = std::chrono::hours(1);
        opts.synthetic = true;
        si::TelemetryBus bus(opts);
        bus.add_sink(sink);

        constexpr unsigned kProducers = 8;
        constexpr unsigned kPerProducer = 200;
        std::atomic<std::uint64_t> accepted{0};
        std::vector<std::thread> producers;
        producers.reserve(kProducers);
        for (unsigned p = 0; p < kProducers; ++p) {
            producers.emplace_back([&, p] {
                si::TelemetryContext ctx;
                ctx.session_id = "sess-p-" + std::to_string(p);
                for (unsigned i = 0; i < kPerProducer; ++i) {
                    const char* type = (i % 4 == 0) ? "device.memory.sample" : "inference.token.generated";
                    if (bus.emit(type, ctx, json::Object{{"p", p}, {"i", i}}, si::TelemetryLevel::standard)) {
                        accepted.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            });
        }
        for (auto& t : producers) t.join();
        REQUIRE(bus.shutdown());

        const std::uint64_t total_attempts = static_cast<std::uint64_t>(kProducers) * kPerProducer;
        CHECK(accepted.load() == bus.emitted_events());
        CHECK(accepted.load() + bus.dropped_events() == total_attempts);
        if (cap >= total_attempts) {
            CHECK(bus.dropped_events() == 0);
        }

        std::uint64_t expected_seq[2] = {0, 0};
        std::uint64_t drop_reports = 0;
        const auto entries = sink->entries();
        for (const auto& entry : entries) {
            const std::size_t sidx = entry.stream == si::TelemetryStream::samples ? 1u : 0u;
            CHECK(entry.sequence == expected_seq[sidx]);
            auto parsed = json::parse(entry.line);
            REQUIRE(parsed.ok());
            CHECK(parsed.value().find("sequence")->as_uint() == expected_seq[sidx]);
            const std::string want_id =
                bus.instance_id() + (sidx == 1u ? "-s" : "-") + std::to_string(expected_seq[sidx]);
            CHECK(parsed.value().find("event_id")->as_string() == want_id);
            if (parsed.value().find("event_type")->as_string() == "telemetry.dropped") {
                ++drop_reports;
            }
            ++expected_seq[sidx];
        }
        if (bus.dropped_events() > 0) {
            CHECK(drop_reports >= 1u);
        } else {
            CHECK(drop_reports == 0u);
        }
        CHECK(expected_seq[0] + expected_seq[1] == accepted.load() + drop_reports);
    }
}

TEST_CASE("rerank: TEI texts, Jina/Cohere object documents, and /rerank + /v1/reranking route aliases") {
    // 1. Parser: TEI `texts` array of strings.
    {
        const auto parsed = det::parse_rerank_request(R"({"query":"kv cache","texts":["doc0","doc1"],"top_n":1})");
        REQUIRE(std::holds_alternative<det::RerankJob>(parsed));
        const auto& job = std::get<det::RerankJob>(parsed);
        CHECK(job.query == "kv cache");
        CHECK(job.documents == std::vector<std::string>{"doc0", "doc1"});
        CHECK(job.top_n == std::optional<std::size_t>(1u));
    }
    // 2. Parser: Jina/Cohere structured document objects `{ "text": "..." }` (mixed or uniform, in documents or texts).
    {
        const auto parsed = det::parse_rerank_request(
            R"({"query":"kv cache","documents":[{"text":"first doc","id":"a"},{"text":"second doc"},"third doc"]})");
        REQUIRE(std::holds_alternative<det::RerankJob>(parsed));
        const auto& job = std::get<det::RerankJob>(parsed);
        CHECK(job.documents == std::vector<std::string>{"first doc", "second doc", "third doc"});
    }
    {
        const auto parsed = det::parse_rerank_request(
            R"({"query":"kv cache","texts":[{"text":"tei obj 1"},{"text":"tei obj 2"}]})");
        REQUIRE(std::holds_alternative<det::RerankJob>(parsed));
        const auto& job = std::get<det::RerankJob>(parsed);
        CHECK(job.documents == std::vector<std::string>{"tei obj 1", "tei obj 2"});
    }
    // 3. Parser rejections: both documents and texts, empty/over-limit texts, malformed object without string `text`, NUL bytes.
    for (const auto& [bad_body, expected_param] : std::vector<std::pair<std::string, std::string>>{
             {R"({"query":"q","documents":["a"],"texts":["b"]})", "documents"},
             {R"({"query":"q","texts":[]})", "texts"},
             {R"({"query":"q","texts":"not-an-array"})", "texts"},
             {R"({"query":"q","documents":[{}]})", "documents"},
             {R"({"query":"q","documents":[{"text":123}]})", "documents"},
             {R"({"query":"q","documents":[{"text":null}]})", "documents"},
             {R"({"query":"q","texts":[{"title":"missing text"}]})", "texts"},
             {std::string("{\"query\":\"q\",\"documents\":[{\"text\":\"a\\u0000b\"}]}"), "documents"},
             {std::string("{\"query\":\"q\",\"texts\":[\"a\\u0000b\"]}"), "texts"}}) {
        CAPTURE(bad_body);
        const auto parsed = det::parse_rerank_request(bad_body);
        REQUIRE(std::holds_alternative<det::ApiError>(parsed));
        const auto& err = std::get<det::ApiError>(parsed);
        CHECK(err.status == 400);
        CHECK(err.code == "invalid_request");
        CHECK(err.param == std::optional<std::string>(expected_param));
    }
    {
        std::string too_many = R"({"query":"q","texts":[)";
        for (std::size_t i = 0; i < det::kMaxRerankDocuments + 1; ++i) {
            if (i > 0) too_many += ',';
            too_many += R"({"text":"d"})";
        }
        too_many += "]}";
        const auto parsed = det::parse_rerank_request(too_many);
        REQUIRE(std::holds_alternative<det::ApiError>(parsed));
        CHECK(std::get<det::ApiError>(parsed).param == std::optional<std::string>("texts"));
    }

    // 4. End-to-end HTTP route aliases `/rerank` and `/v1/reranking` match `/v1/rerank`.
    Fixture f;
    const Reply base = post(f.port, "/v1/rerank", R"({
        "query": "sonder kv cache prefix reuse",
        "documents": ["unrelated banana", "exact sonder kv cache prefix reuse"],
        "return_documents": true
    })");
    REQUIRE_MESSAGE(base.status == 200, base.body);
    const json::Value base_doc = base.json();
    const double best_score = base_doc.find("results")->as_array()[0].find("relevance_score")->as_double();

    const Reply tei = post(f.port, "/rerank", R"({
        "query": "sonder kv cache prefix reuse",
        "texts": ["unrelated banana", "exact sonder kv cache prefix reuse"],
        "return_documents": true
    })");
    REQUIRE_MESSAGE(tei.status == 200, tei.body);
    const json::Value tei_doc = tei.json();
    const auto& tei_res = tei_doc.find("results")->as_array();
    REQUIRE(tei_res.size() == 2u);
    CHECK(tei_res[0].find("index")->as_int() == 1);
    CHECK(tei_res[0].find("relevance_score")->as_double() == doctest::Approx(best_score));
    CHECK(tei_res[0].find("document")->find("text")->as_string() == "exact sonder kv cache prefix reuse");

    const Reply jina = post(f.port, "/v1/reranking", R"({
        "query": "sonder kv cache prefix reuse",
        "documents": [{"text": "unrelated banana"}, {"text": "exact sonder kv cache prefix reuse", "id": 7}],
        "return_documents": true
    })");
    REQUIRE_MESSAGE(jina.status == 200, jina.body);
    const json::Value jina_doc = jina.json();
    const auto& jina_res = jina_doc.find("results")->as_array();
    REQUIRE(jina_res.size() == 2u);
    CHECK(jina_res[0].find("index")->as_int() == 1);
    CHECK(jina_res[0].find("relevance_score")->as_double() == doctest::Approx(best_score));
    CHECK(jina_res[0].find("document")->find("text")->as_string() == "exact sonder kv cache prefix reuse");

    CHECK(get(f.port, "/rerank").status == 405);
    CHECK(get(f.port, "/v1/reranking").status == 405);
}

#if defined(SONDER_INFERENCE_TEST_HOOKS)
namespace sonder::inference::server::detail {
std::uint64_t chat_sse_object_copies_for_test() noexcept;
std::uint64_t chat_sse_frame_buffer_reuses_for_test() noexcept;
}  // namespace sonder::inference::server::detail
#endif

TEST_CASE("chat SSE streaming moves chunk objects and reuses frame buffer without altering wire output") {
    Fixture f;

#if defined(SONDER_INFERENCE_TEST_HOOKS)
    const auto copies_before = det::chat_sse_object_copies_for_test();
    const auto reuses_before = det::chat_sse_frame_buffer_reuses_for_test();
#endif

    // 1. OpenAI chat streaming (`POST /v1/chat/completions`, stream: true, include_usage: true).
    const Reply chat_sse = post(f.port, "/v1/chat/completions",
                                chat_body(R"(,"max_tokens":5,"stream":true,"stream_options":{"include_usage":true})"));
    REQUIRE_MESSAGE(chat_sse.status == 200, chat_sse.body);
    CHECK(chat_sse.header("content-type") == "text/event-stream; charset=utf-8");
    const auto chat_events = parse_sse(chat_sse.body);
    REQUIRE(chat_events.size() >= 4u);
    CHECK(chat_events.back().data == "[DONE]");
    for (std::size_t i = 0; i + 1 < chat_events.size(); ++i) {
        const auto parsed = json::parse(chat_events[i].data);
        REQUIRE_MESSAGE(parsed.ok(), chat_events[i].data);
        CHECK(parsed.value().find("object")->as_string() == "chat.completion.chunk");
    }
    const auto final_chunk = json::parse(chat_events[chat_events.size() - 2].data);
    REQUIRE(final_chunk.ok());
    CHECK(final_chunk.value().find("usage") != nullptr);
    CHECK(final_chunk.value().find("timings") != nullptr);

    // 2. OpenAI legacy completions streaming (`POST /v1/completions`, stream: true, echo: true).
    const Reply cmpl_sse = post(f.port, "/v1/completions",
                                R"({"model":"default","prompt":"hello ","max_tokens":4,"stream":true,"echo":true})");
    REQUIRE_MESSAGE(cmpl_sse.status == 200, cmpl_sse.body);
    const auto cmpl_events = parse_sse(cmpl_sse.body);
    REQUIRE(cmpl_events.size() >= 4u);
    CHECK(cmpl_events.back().data == "[DONE]");

    // 3. Anthropic streaming (`POST /v1/messages`, stream: true) remains intact.
    const Reply msg_sse = post(
        f.port, "/v1/messages",
        R"({"model":"default","max_tokens":4,"stream":true,"messages":[{"role":"user","content":"hello"}]})");
    REQUIRE_MESSAGE(msg_sse.status == 200, msg_sse.body);
    CHECK(msg_sse.body.find("event: message_start") != std::string::npos);
    CHECK(msg_sse.body.find("event: message_stop") != std::string::npos);

#if defined(SONDER_INFERENCE_TEST_HOOKS)
    CHECK(det::chat_sse_object_copies_for_test() - copies_before == 0u);
    CHECK(det::chat_sse_frame_buffer_reuses_for_test() - reuses_before >= 6u);
#endif
}

namespace {

struct ParsedMetrics {
    std::map<std::string, std::string> help;
    std::map<std::string, std::string> type;
    std::map<std::string, double> samples;  // key = "name" or "name{labels}"
};

ParsedMetrics parse_prometheus_text(const std::string& body) {
    REQUIRE_FALSE(body.empty());
    CHECK(body.back() == '\n');
    ParsedMetrics out;
    std::set<std::string> seen_type;
    std::size_t pos = 0;
    while (pos < body.size()) {
        const std::size_t nl = body.find('\n', pos);
        const std::string line = body.substr(pos, nl == std::string::npos ? std::string::npos : nl - pos);
        pos = (nl == std::string::npos) ? body.size() : nl + 1;
        if (line.empty()) continue;
        if (line.rfind("# HELP ", 0) == 0) {
            const std::size_t sp = line.find(' ', 7);
            REQUIRE_MESSAGE(sp != std::string::npos, line);
            const std::string name = line.substr(7, sp - 7);
            const std::string desc = line.substr(sp + 1);
            CHECK_FALSE(name.empty());
            CHECK_FALSE(desc.empty());
            out.help[name] = desc;
            continue;
        }
        if (line.rfind("# TYPE ", 0) == 0) {
            const std::size_t sp = line.find(' ', 7);
            REQUIRE_MESSAGE(sp != std::string::npos, line);
            const std::string name = line.substr(7, sp - 7);
            const std::string kind = line.substr(sp + 1);
            const bool valid_type = (kind == "counter" || kind == "gauge");
            CHECK_MESSAGE(valid_type, line);
            CHECK_MESSAGE(seen_type.insert(name).second, "duplicate # TYPE for " << name);
            out.type[name] = kind;
            continue;
        }
        REQUIRE_MESSAGE(line[0] != '#', "unexpected comment line: " << line);
        const std::size_t sp = line.rfind(' ');
        REQUIRE_MESSAGE(sp != std::string::npos, line);
        const std::string lhs = line.substr(0, sp);
        const std::string rhs = line.substr(sp + 1);
        const std::size_t brace = lhs.find('{');
        const std::string metric_name = brace == std::string::npos ? lhs : lhs.substr(0, brace);
        CHECK_MESSAGE(out.help.count(metric_name) == 1u, "missing # HELP before sample: " << line);
        CHECK_MESSAGE(out.type.count(metric_name) == 1u, "missing # TYPE before sample: " << line);
        std::size_t consumed = 0;
        const double value = std::stod(rhs, &consumed);
        CHECK_MESSAGE(consumed == rhs.size(), "trailing chars in value: " << line);
        CHECK_MESSAGE(std::isfinite(value), "non-finite value: " << line);
        out.samples[lhs] = value;
    }
    return out;
}

}  // namespace

TEST_CASE("metrics: GET /metrics renders Prometheus text exposition format 0.0.4 with live server telemetry") {
    Fixture f;
    // Complete one chat request before the first metrics scrape so scheduler
    // token counters and HTTP request counters are non-zero on the fresh snapshot.
    const Reply chat = post(f.port, "/v1/chat/completions", chat_body(R"(,"max_tokens":4)"));
    REQUIRE_MESSAGE(chat.status == 200, chat.body);
    f.envelopes();

    const Reply r = get(f.port, "/metrics");
    REQUIRE_MESSAGE(r.status == 200, r.body);
    CHECK(r.complete);
    CHECK(r.header("content-type") == "text/plain; version=0.0.4; charset=utf-8");
    CHECK(r.header("x-sonder-inference-api") == "1");
    CHECK(r.header("cache-control") == "no-store");
    CHECK_FALSE(r.header("x-sonder-request-id").empty());

    const ParsedMetrics m = parse_prometheus_text(r.body);

    CHECK(m.type.at("sonder_inference_info") == "gauge");
    CHECK(m.type.at("sonder_inference_ready") == "gauge");
    CHECK(m.samples.at("sonder_inference_ready") == doctest::Approx(1.0));
    CHECK(m.type.at("sonder_inference_uptime_seconds") == "gauge");
    CHECK(m.samples.at("sonder_inference_uptime_seconds") >= 0.0);
    CHECK(m.type.at("sonder_inference_backend_available") == "gauge");
    CHECK(m.samples.at("sonder_inference_backend_available") == doctest::Approx(1.0));

    CHECK(m.type.at("sonder_inference_http_active_connections") == "gauge");
    CHECK(m.samples.at("sonder_inference_http_active_connections") >= 1.0);
    CHECK(m.type.at("sonder_inference_inflight_requests") == "gauge");
    CHECK(m.samples.at("sonder_inference_inflight_requests") >= 0.0);
    CHECK(m.type.at("sonder_inference_http_requests_total") == "counter");
    CHECK(m.samples.at(R"(sonder_inference_http_requests_total{status_class="2xx"})") >= 1.0);
    CHECK(m.samples.count(R"(sonder_inference_http_requests_total{status_class="4xx"})") == 1u);
    CHECK(m.samples.count(R"(sonder_inference_http_requests_total{status_class="5xx"})") == 1u);

    CHECK(m.type.at("sonder_inference_admission_queued_requests") == "gauge");
    CHECK(m.samples.at(R"(sonder_inference_admission_queued_requests{priority_class="interactive"})") ==
          doctest::Approx(0.0));
    CHECK(m.samples.at(R"(sonder_inference_admission_queued_requests{priority_class="subagent"})") ==
          doctest::Approx(0.0));
    CHECK(m.samples.at(R"(sonder_inference_admission_queued_requests{priority_class="background"})") ==
          doctest::Approx(0.0));

    CHECK(m.type.at("sonder_inference_residency_models") == "gauge");
    CHECK(m.samples.at(R"(sonder_inference_residency_models{state="registered"})") == doctest::Approx(1.0));
    CHECK(m.samples.at(R"(sonder_inference_residency_models{state="resident"})") == doctest::Approx(1.0));
    CHECK(m.type.at("sonder_inference_residency_loads_total") == "counter");
    CHECK(m.samples.at("sonder_inference_residency_loads_total") >= 1.0);
    CHECK(m.type.at("sonder_inference_residency_load_failures_total") == "counter");
    CHECK(m.samples.at("sonder_inference_residency_load_failures_total") == doctest::Approx(0.0));
    CHECK(m.type.at("sonder_inference_residency_evictions_total") == "counter");
    CHECK(m.samples.at("sonder_inference_residency_evictions_total") == doctest::Approx(0.0));
    CHECK(m.type.at("sonder_inference_residency_admission_rejections_total") == "counter");
    CHECK(m.samples.at("sonder_inference_residency_admission_rejections_total") == doctest::Approx(0.0));
    CHECK(m.type.at("sonder_inference_model_resident") == "gauge");
    CHECK(m.samples.at(R"(sonder_inference_model_resident{model="mock:tiny",backend="mock"})") == doctest::Approx(1.0));
    CHECK(m.type.at("sonder_inference_model_in_flight") == "gauge");
    CHECK(m.samples.at(R"(sonder_inference_model_in_flight{model="mock:tiny",backend="mock"})") ==
          doctest::Approx(0.0));

    CHECK(m.type.at("sonder_inference_scheduler_active") == "gauge");
    CHECK(m.samples.at("sonder_inference_scheduler_active") == doctest::Approx(1.0));
    CHECK(m.type.at("sonder_inference_tokens_total") == "counter");
    CHECK(m.samples.at(R"(sonder_inference_tokens_total{stage="prefill"})") > 0.0);
    CHECK(m.samples.at(R"(sonder_inference_tokens_total{stage="decode"})") > 0.0);
    CHECK(m.type.at("sonder_inference_kv_blocks") == "gauge");
    CHECK(m.samples.at(R"(sonder_inference_kv_blocks{state="total"})") > 0.0);
    CHECK(m.type.at("sonder_inference_kv_usage_ratio") == "gauge");
    CHECK(m.samples.at("sonder_inference_kv_usage_ratio") >= 0.0);
    CHECK(m.samples.at("sonder_inference_kv_usage_ratio") <= 1.0);

    CHECK(m.type.at("sonder_inference_telemetry_subscribers") == "gauge");
    CHECK(m.type.at("sonder_inference_telemetry_events_emitted_total") == "counter");
    CHECK(m.samples.at("sonder_inference_telemetry_events_emitted_total") > 0.0);
    CHECK(m.type.at("sonder_inference_telemetry_events_dropped_total") == "counter");
    CHECK(m.samples.at("sonder_inference_telemetry_events_dropped_total") == doctest::Approx(0.0));
    CHECK(m.type.at("sonder_inference_telemetry_subscriber_dropped_events_total") == "counter");
    CHECK(m.samples.at("sonder_inference_telemetry_subscriber_dropped_events_total") == doctest::Approx(0.0));

    CHECK(m.type.at("sonder_inference_log_queued") == "gauge");
    CHECK(m.type.at("sonder_inference_log_written_total") == "counter");
    CHECK(m.type.at("sonder_inference_log_dropped_total") == "counter");
    CHECK(m.type.at("sonder_inference_grammar_cache_entries") == "gauge");
    CHECK(m.type.at("sonder_inference_grammar_cache_hits_total") == "counter");
    CHECK(m.type.at("sonder_inference_grammar_cache_misses_total") == "counter");

    // Discovery links advertise /metrics alongside /v1/sonder/health.
    const json::Value disc = get(f.port, "/.well-known/sonder-telemetry").json();
    const json::Value* links = disc.find("links");
    REQUIRE(links != nullptr);
    REQUIRE(links->find("metrics") != nullptr);
    CHECK(links->find("metrics")->as_string() == "/metrics");
}

TEST_CASE("metrics: auth, Host, CORS and method policy match /v1/sonder/health") {
    auto o = Fixture::defaults();
    o.token = "metrics-secret";
    Fixture f(o);

    // Bearer auth required when token is configured.
    const Reply missing = get(f.port, "/metrics");
    CHECK(missing.status == 401);
    CHECK(missing.header("www-authenticate") == "Bearer");
    CHECK(get(f.port, "/metrics", {{"Authorization", "Bearer wrong-token"}}).status == 401);

    const Reply authed = get(f.port, "/metrics", {{"Authorization", "Bearer metrics-secret"}});
    REQUIRE(authed.status == 200);
    CHECK(authed.header("content-type") == "text/plain; version=0.0.4; charset=utf-8");

    // Only GET (and OPTIONS preflight) is allowed.
    const Reply wrong_method = post(f.port, "/metrics", "{}", {{"Authorization", "Bearer metrics-secret"}});
    CHECK(wrong_method.status == 405);
    CHECK(wrong_method.header("allow") == "GET, OPTIONS");

    // DNS-rebinding Host check on loopback binds.
    const Reply bad_host = roundtrip(
        f.port, build_request("GET", "/metrics", f.port,
                              {{"Host", "evil.example"}, {"Authorization", "Bearer metrics-secret"}}, std::nullopt,
                              /*host_header=*/false));
    CHECK(bad_host.status == 403);

    // CORS: default read-only Observatory origin allowed, unknown origin rejected, OPTIONS preflight works.
    const Reply cors_ok =
        get(f.port, "/metrics", {{"Authorization", "Bearer metrics-secret"}, {"Origin", "http://127.0.0.1:5173"}});
    CHECK(cors_ok.status == 200);
    CHECK(cors_ok.header("access-control-allow-origin") == "http://127.0.0.1:5173");
    CHECK(cors_ok.header("vary") == "Origin");

    const Reply cors_bad =
        get(f.port, "/metrics", {{"Authorization", "Bearer metrics-secret"}, {"Origin", "http://evil.example"}});
    CHECK(cors_bad.status == 403);
    CHECK_FALSE(cors_bad.has_header("access-control-allow-origin"));

    const Reply preflight = roundtrip(f.port, build_request("OPTIONS", "/metrics", f.port,
                                                            {{"Origin", "http://127.0.0.1:5173"},
                                                             {"Access-Control-Request-Method", "GET"}}));
    CHECK(preflight.status == 204);
    CHECK(preflight.header("access-control-allow-origin") == "http://127.0.0.1:5173");
}

TEST_CASE("metrics: --scheduler off reports scheduler_active 0 without KV or scheduler counter families") {
    auto o = Fixture::defaults();
    o.scheduler = srv::SchedulerPolicy::off;
    Fixture f(o);

    const Reply r = get(f.port, "/metrics");
    REQUIRE(r.status == 200);
    CHECK(r.header("content-type") == "text/plain; version=0.0.4; charset=utf-8");
    const ParsedMetrics m = parse_prometheus_text(r.body);
    CHECK(m.samples.at("sonder_inference_scheduler_active") == doctest::Approx(0.0));
    CHECK(m.type.count("sonder_inference_tokens_total") == 0u);
    CHECK(m.type.count("sonder_inference_kv_blocks") == 0u);
}

TEST_CASE("metrics: build_metrics_body renders HealthSnapshot counters, gauges, KV ratio and escaped labels") {
    srv::ServerOptions opts = Fixture::defaults();
    det::ModelResidency residency(
        det::ResidencyConfig{},
        [](const std::string&) -> si::Result<std::shared_ptr<si::Model>> {
            return si::Status(si::ErrorCode::unavailable, "unused");
        },
        [](det::Eviction&) {});
    REQUIRE(residency.add(R"(org/model "quoted"\v1)", "mock", true));

    det::HubStats hub_stats;
    hub_stats.subscribers = 3;
    hub_stats.retained = 128;
    hub_stats.capacity = 8192;
    hub_stats.subscriber_dropped_events = 9;

    det::LogQueueStats log_stats;
    log_stats.queued = 4;
    log_stats.capacity = 4096;
    log_stats.written = 500;
    log_stats.dropped = 2;

    det::CompiledGrammarCacheStats grammar_stats;
    grammar_stats.entries = 7;
    grammar_stats.used_bytes = 12345;
    grammar_stats.hits = 40;
    grammar_stats.misses = 10;
    grammar_stats.evictions = 1;
    grammar_stats.compile_failures = 3;

    si::KvUsage kv;
    kv.active = true;
    kv.block_size_tokens = 16;
    kv.total_blocks = 100;
    kv.free_blocks = 25;
    kv.cached_blocks = 30;
    kv.pinned_blocks = 45;
    kv.shared_blocks = 12;
    kv.sequences = 4;
    kv.prefix_hit_blocks = 18;
    kv.avoided_prefill_tokens = 288;
    kv.evictions = 5;

    si::SchedulerCounters counters;
    counters.active = true;
    counters.steps = 200;
    counters.empty_steps = 11;
    counters.prefill_tokens = 1500;
    counters.decode_tokens = 450;
    counters.active_sequences = 4;
    counters.queued_sequences = 2;
    counters.oldest_queue_age_us = 250000;
    counters.max_starvation_age_us = 500000;
    counters.admission_kv_blocked = 6;
    counters.lookahead_admissions = 8;
    counters.starvation_promotions = 2;
    counters.preemptions_kv_pressure = 3;
    counters.preemptions_priority = 1;
    counters.preemptions_recompute = 2;
    counters.preemptions_swap = 1;
    counters.batch_token_occupancy = 0.75;

    det::SchedulerHealth sched;
    sched.active = true;
    sched.kv = kv;
    sched.counters = counters;

    det::HttpMetricsSnapshot http;
    http.active_connections = 5;
    http.inflight_requests = 2;
    http.requests_total = 38;
    http.requests_2xx = 30;
    http.requests_4xx = 4;
    http.requests_5xx = 1;
    http.requests_other = 3;

    const std::string instance_id = "tel-unit-1";
    const std::string node_id = "node-unit";
    const det::HealthSnapshot snap{opts,
                                   det::State::draining,
                                   false,
                                   "1.0",
                                   nullptr,
                                   residency,
                                   hub_stats,
                                   900,
                                   7,
                                   {1, 2, 3},
                                   log_stats,
                                   instance_id,
                                   node_id,
                                   std::chrono::steady_clock::now() -
                                       std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                           std::chrono::duration<double>(1234567.25)),
                                   true,
                                   grammar_stats,
                                   sched,
                                   http};

    const std::string text = det::build_metrics_body(snap);
    const ParsedMetrics m = parse_prometheus_text(text);

    // Full precision: "%.6g" would have rendered 1.23457e+06.
    CHECK(text.find("sonder_inference_uptime_seconds 1234567.") != std::string::npos);
    CHECK(m.samples.at("sonder_inference_uptime_seconds") >= 1234567.25);
    CHECK(m.samples.at("sonder_inference_uptime_seconds") < 1234568.25);
    CHECK(m.samples.at(R"(sonder_inference_http_requests_total{status_class="other"})") == doctest::Approx(3.0));

    CHECK(m.samples.at("sonder_inference_ready") == doctest::Approx(0.0));
    CHECK(m.samples.at("sonder_inference_backend_available") == doctest::Approx(0.0));
    CHECK(m.samples.at("sonder_inference_http_active_connections") == doctest::Approx(5.0));
    CHECK(m.samples.at("sonder_inference_inflight_requests") == doctest::Approx(2.0));
    CHECK(m.samples.at(R"(sonder_inference_http_requests_total{status_class="2xx"})") == doctest::Approx(30.0));
    CHECK(m.samples.at(R"(sonder_inference_http_requests_total{status_class="4xx"})") == doctest::Approx(4.0));
    CHECK(m.samples.at(R"(sonder_inference_http_requests_total{status_class="5xx"})") == doctest::Approx(1.0));
    CHECK(m.samples.at(R"(sonder_inference_admission_queued_requests{priority_class="interactive"})") ==
          doctest::Approx(1.0));
    CHECK(m.samples.at(R"(sonder_inference_admission_queued_requests{priority_class="subagent"})") ==
          doctest::Approx(2.0));
    CHECK(m.samples.at(R"(sonder_inference_admission_queued_requests{priority_class="background"})") ==
          doctest::Approx(3.0));
    const std::string escaped_model_key =
        R"(sonder_inference_model_resident{model="org/model \"quoted\"\\v1",backend="mock"})";
    CHECK(m.samples.at(escaped_model_key) == doctest::Approx(0.0));
    CHECK(m.samples.at(R"(sonder_inference_tokens_total{stage="prefill"})") == doctest::Approx(1500.0));
    CHECK(m.samples.at(R"(sonder_inference_tokens_total{stage="decode"})") == doctest::Approx(450.0));
    CHECK(m.samples.at("sonder_inference_kv_usage_ratio") == doctest::Approx(0.75));
    CHECK(m.samples.at(R"(sonder_inference_kv_blocks{state="pinned"})") == doctest::Approx(45.0));
    CHECK(m.samples.at("sonder_inference_kv_avoided_prefill_tokens_total") == doctest::Approx(288.0));
    CHECK(m.samples.at("sonder_inference_scheduler_oldest_queue_age_seconds") == doctest::Approx(0.25));
    CHECK(m.samples.at("sonder_inference_scheduler_max_starvation_age_seconds") == doctest::Approx(0.5));
    CHECK(m.samples.at("sonder_inference_scheduler_admission_kv_blocked_total") == doctest::Approx(6.0));
    CHECK(m.samples.at(R"(sonder_inference_scheduler_preemptions_total{reason="kv_pressure"})") ==
          doctest::Approx(3.0));
    CHECK(m.samples.at("sonder_inference_scheduler_batch_token_occupancy") == doctest::Approx(0.75));
    CHECK(m.samples.at("sonder_inference_telemetry_events_emitted_total") == doctest::Approx(900.0));
    CHECK(m.samples.at("sonder_inference_telemetry_events_dropped_total") == doctest::Approx(7.0));
    CHECK(m.samples.at("sonder_inference_telemetry_subscriber_dropped_events_total") == doctest::Approx(9.0));
    CHECK(m.samples.at("sonder_inference_log_written_total") == doctest::Approx(500.0));
    CHECK(m.samples.at("sonder_inference_log_dropped_total") == doctest::Approx(2.0));
    CHECK(m.samples.at("sonder_inference_grammar_cache_entries") == doctest::Approx(7.0));
    CHECK(m.samples.at("sonder_inference_grammar_cache_used_bytes") == doctest::Approx(12345.0));
    CHECK(m.samples.at("sonder_inference_grammar_cache_hits_total") == doctest::Approx(40.0));
    CHECK(m.samples.at("sonder_inference_grammar_cache_misses_total") == doctest::Approx(10.0));
    CHECK(m.samples.at("sonder_inference_grammar_cache_evictions_total") == doctest::Approx(1.0));
    CHECK(m.samples.at("sonder_inference_grammar_cache_compile_failures_total") == doctest::Approx(3.0));
    CHECK(m.samples.count("sonder_inference_scheduler_recomputed_tokens_total") == 1u);
    CHECK(m.samples.count("sonder_inference_scheduler_swapped_tokens_total") == 1u);
    CHECK(m.samples.count("sonder_inference_scheduler_spill_budget_fallbacks_total") == 1u);
    CHECK(m.samples.count("sonder_inference_scheduler_anti_starvation_protections_total") == 1u);
}
