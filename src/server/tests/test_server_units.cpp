// Pure-function tests for the server module: SHA-256, the HTTP head parser,
// query decoding, OpenAI request mapping, correlation headers, error mapping,
// the live telemetry hub (ring, fan-out, resume), backend setup and identity,
// and the log queue (bounded, never waits for its sink).
#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

#include "server_test_support.hpp"
#include "src/health_features.hpp"
#include "src/http.hpp"
#include "src/identity.hpp"
#include "src/json_schema_gbnf.hpp"
#include "src/live_hub.hpp"
#include "common/log_queue.hpp"
#include "src/openai.hpp"
#include "src/responses_handler.hpp"
#include "src/serve_options.hpp"
#include "src/server_endpoints.hpp"
#include "src/sha256.hpp"
#include "src/tool_call_parser.hpp"
#include "sonder/inference/backend_setup.hpp"
#include "sonder/inference/launch_profile.hpp"

using namespace sonder::inference;
using namespace sonder::inference::server::detail;

TEST_CASE("sha256: FIPS 180-4 test vectors") {
    CHECK(sha256_hex("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha256_hex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(sha256_hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    // 1,000,000 x 'a' fed in odd-sized pieces exercises block boundaries.
    Sha256 h;
    const std::string piece(997, 'a');
    std::size_t fed = 0;
    while (fed + piece.size() <= 1000000) {
        h.update(piece);
        fed += piece.size();
    }
    h.update(std::string(1000000 - fed, 'a'));
    const auto d = h.finish();
    CHECK(d[0] == 0xcd);
    CHECK(d[1] == 0xc7);
    CHECK(d[31] == 0xd0);
}

TEST_CASE("http: parses a request head") {
    RequestHead head;
    const std::string raw =
        "GET /v1/sonder/identity?model=mock%3Atiny&x=1 HTTP/1.1\r\nHost: 127.0.0.1:1\r\nX-Test:  padded  \r\n\r\nrest";
    const ParseResult r = parse_request_head(raw, head);
    REQUIRE(r.state == ParseState::complete);
    CHECK(r.head_bytes == raw.size() - 4);
    CHECK(head.method == "GET");
    CHECK(head.path == "/v1/sonder/identity");
    CHECK(head.query == "model=mock%3Atiny&x=1");
    REQUIRE(head.header("x-test") != nullptr);
    CHECK(*head.header("x-test") == "padded");
    CHECK(query_param(head.query, "model") == std::optional<std::string>("mock:tiny"));
    CHECK(query_param(head.query, "x") == std::optional<std::string>("1"));
    CHECK_FALSE(query_param(head.query, "y").has_value());
    CHECK_FALSE(url_decode("%zz").has_value());
    CHECK_FALSE(url_decode("%4").has_value());
    CHECK(url_decode("a+b%20c") == std::optional<std::string>("a b c"));
}

TEST_CASE("http: incomplete, malformed and oversized heads") {
    RequestHead head;
    CHECK(parse_request_head("GET / HTTP/1.1\r\nHost: x\r\n", head).state == ParseState::incomplete);
    const auto status_of = [&](const std::string& raw) {
        const ParseResult r = parse_request_head(raw, head);
        return r.state == ParseState::error ? r.status : 0;
    };
    CHECK(status_of("GET / HTTP/1.1 extra\r\n\r\n") == 400);
    CHECK(status_of("GET http://x/ HTTP/1.1\r\n\r\n") == 400);
    CHECK(status_of("GET / HTTP/2.0\r\n\r\n") == 505);
    CHECK(status_of("GET / HTTX/1.1\r\n\r\n") == 400);
    CHECK(status_of("GET / HTTP/1.1\r\nBad Header: x\r\n\r\n") == 400);
    CHECK(status_of("GET / HTTP/1.1\r\nA: b\r\n folded\r\n\r\n") == 400);
    CHECK(status_of("GET / HTTP/1.1\r\nNoColon\r\n\r\n") == 400);
    CHECK(status_of("POST / HTTP/1.1\r\nContent-Length: 1\r\nContent-Length: 2\r\n\r\n") == 400);
    CHECK(status_of("POST / HTTP/1.1\r\nContent-Length: -1\r\n\r\n") == 400);
    CHECK(status_of("POST / HTTP/1.1\r\nContent-Length: 3\r\nTransfer-Encoding: chunked\r\n\r\n") == 400);
    CHECK(status_of("GET / HTTP/1.1\r\nA: b\x01\r\n\r\n") == 400);
    // RFC 9112 section 3.2: more than one Host line is a 400, in any order.
    CHECK(status_of("GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nHost: evil.com\r\n\r\n") == 400);
    CHECK(status_of("GET / HTTP/1.1\r\nHost: evil.com\r\nX: y\r\nhost: 127.0.0.1\r\n\r\n") == 400);

    std::string many = "GET / HTTP/1.1\r\n";
    for (int i = 0; i < 65; ++i) many += "H" + std::to_string(i) + ": v\r\n";
    CHECK(status_of(many + "\r\n") == 431);
    const std::string big = "GET / HTTP/1.1\r\nX: " + std::string(kMaxHeadBytes, 'a') + "\r\n\r\n";
    CHECK(status_of(big) == 431);
    // No terminator yet but already over the limit.
    CHECK(status_of("GET / HTTP/1.1\r\nX: " + std::string(kMaxHeadBytes + 1, 'a')) == 431);

    REQUIRE(parse_request_head("POST /x HTTP/1.1\r\nContent-Length: 12\r\n\r\n", head).state == ParseState::complete);
    CHECK(head.content_length == std::optional<std::uint64_t>(12));
    REQUIRE(parse_request_head("POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n", head).state ==
            ParseState::complete);
    CHECK(head.has_transfer_encoding);
}

TEST_CASE("http: helpers") {
    CHECK(constant_time_equals("secret", "secret"));
    CHECK_FALSE(constant_time_equals("secret", "secreT"));
    CHECK_FALSE(constant_time_equals("secret", "secret2"));
    CHECK(is_correlation_value("rt-abc_1.2:3"));
    CHECK_FALSE(is_correlation_value(""));
    CHECK_FALSE(is_correlation_value("has space"));
    CHECK_FALSE(is_correlation_value(std::string(129, 'a')));
    CHECK(is_correlation_value(std::string(128, 'a')));
    CHECK(is_loopback_host_header("127.0.0.1"));
    CHECK(is_loopback_host_header("127.0.0.1:11437"));
    CHECK(is_loopback_host_header("LocalHost:80"));
    CHECK(is_loopback_host_header("[::1]:5"));
    CHECK(is_loopback_host_header("[::1]"));
    // Any 127/8 literal is loopback (the bind guard accepts the same set).
    CHECK(is_loopback_host_header("127.0.0.2"));
    CHECK(is_loopback_host_header("127.0.0.2:11437"));
    CHECK(is_loopback_host_header("127.255.0.9:80"));
    CHECK_FALSE(is_loopback_host_header("127.0.0.256"));
    CHECK_FALSE(is_loopback_host_header("127.0.0.2.evil.example"));
    CHECK_FALSE(is_loopback_host_header("127.evil"));
    CHECK_FALSE(is_loopback_host_header("128.0.0.1"));
    CHECK_FALSE(is_loopback_host_header("evil.example:11437"));
    CHECK_FALSE(is_loopback_host_header("127.0.0.1.evil.example"));
    CHECK_FALSE(is_loopback_host_header("0.0.0.0:11437"));
    CHECK_FALSE(is_loopback_host_header("127.0.0.1:"));
    CHECK_FALSE(is_loopback_host_header("127.0.0.1:abc"));
    const std::string head = format_head(200, {{"A", "b\r\nInjected: 1"}});
    CHECK(head == "HTTP/1.1 200 OK\r\nA: bInjected: 1\r\n\r\n");
}

TEST_CASE("openai: request mapping and Sonder extensions") {
    const auto parsed = parse_chat_request(
        R"({"model":"m","messages":[{"role":"system","content":"s"},{"role":"user","content":"u","name":"x"}],
            "temperature":0.5,"top_p":0.9,"top_k":7,"min_p":0.05,"seed":9,"max_tokens":12,"stop":"END",
            "presence_penalty":0.1,"frequency_penalty":0.2,"repeat_penalty":1.3,"logit_bias":{"5":-1.5},
            "num_ctx":2048,"typical_p":0.8,"repeat_last_n":-1,"user":"ignored","chat_template_kwargs":{},
            "some_future_field":true,"n":1,"logprobs":false,"stream":true,"stream_options":{"include_usage":true}})");
    REQUIRE(std::holds_alternative<ChatJob>(parsed));
    const ChatJob& job = std::get<ChatJob>(parsed);
    CHECK(job.model == "m");
    REQUIRE(job.messages.size() == 2);
    CHECK(job.messages[1].content == "u");
    CHECK(job.stream);
    CHECK(job.include_usage);
    CHECK(job.sampling.temperature == doctest::Approx(0.5));
    CHECK(job.sampling.top_p == doctest::Approx(0.9));
    CHECK(job.sampling.top_k == 7);
    CHECK(job.sampling.min_p == doctest::Approx(0.05));
    CHECK(job.sampling.seed == std::optional<std::uint64_t>(9));
    CHECK(job.sampling.max_tokens == 12);
    REQUIRE(job.sampling.stop.size() == 1);
    CHECK(job.sampling.stop[0] == "END");
    CHECK(job.sampling.repeat_penalty == doctest::Approx(1.3));
    REQUIRE(job.sampling.logit_bias.size() == 1);
    CHECK(job.sampling.logit_bias[0].token == 5);
    CHECK(job.sampling.num_ctx == 2048);
    CHECK(job.sampling.typical_p == doctest::Approx(0.8));
    CHECK(job.sampling.repeat_last_n == -1);
    CHECK(job.sampling.explicit_only);
    CHECK(job.sampling.is_explicit(SamplingConfig::kTemperature));
    CHECK(job.sampling.is_explicit(SamplingConfig::kTopK));
    CHECK(job.sampling.is_explicit(SamplingConfig::kRepeatPenalty));
    CHECK(job.sampling.is_explicit(SamplingConfig::kRepeatLastN));

    const auto minimal = parse_chat_request(R"({"messages":[{"role":"user","content":"hi"}]})");
    REQUIRE(std::holds_alternative<ChatJob>(minimal));
    CHECK(std::get<ChatJob>(minimal).model == "default");
    CHECK(std::get<ChatJob>(minimal).sampling.max_tokens == kDefaultMaxTokens);
    // No sampler field in the request: a model-default backend keeps its own.
    CHECK(std::get<ChatJob>(minimal).sampling.explicit_only);
    CHECK(std::get<ChatJob>(minimal).sampling.explicit_fields == 0u);

    const auto only_temp =
        parse_chat_request(R"({"messages":[{"role":"user","content":"hi"}],"temperature":0.2,"top_p":null})");
    REQUIRE(std::holds_alternative<ChatJob>(only_temp));
    CHECK(std::get<ChatJob>(only_temp).sampling.explicit_fields == SamplingConfig::kTemperature);
    CHECK_FALSE(std::get<ChatJob>(minimal).stream);

    const auto both = parse_chat_request(
        R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":5,"max_completion_tokens":7})");
    REQUIRE(std::holds_alternative<ChatJob>(both));
    CHECK(std::get<ChatJob>(both).sampling.max_tokens == 7);
}

TEST_CASE("openai: rejected and invalid requests name the field") {
    const auto error_of = [](const std::string& body) {
        const auto parsed = parse_chat_request(body);
        REQUIRE(std::holds_alternative<ApiError>(parsed));
        return std::get<ApiError>(parsed);
    };
    const std::string msgs = R"("messages":[{"role":"user","content":"hi"}])";
    CHECK(error_of("{").code == "invalid_json");
    CHECK(error_of("[]").code == "invalid_json");
    for (const char* key : {"functions", "function_call"}) {
        const ApiError e = error_of("{" + msgs + R"(,")" + key + R"(":[1]})");
        CHECK(e.status == 400);
        CHECK(e.code == "unsupported_parameter");
        CHECK(e.param == std::optional<std::string>(key));
    }
    // Valid response_format is accepted; malformed/unknown types are rejected.
    {
        const auto rf_ok = parse_chat_request("{" + msgs + R"(,"response_format":{"type":"json_object"}})");
        REQUIRE(std::holds_alternative<ChatJob>(rf_ok));
        CHECK(std::get<ChatJob>(rf_ok).response_format_type == std::optional<std::string>("json_object"));
        CHECK_FALSE(std::get<ChatJob>(rf_ok).grammar.empty());
    }
    CHECK(error_of("{" + msgs + R"(,"response_format":{"type":"xml"}})").code == "unsupported_parameter");
    CHECK(error_of("{" + msgs + R"(,"response_format":[1]})").code == "invalid_request");
    // Valid logprobs + top_logprobs accepted; top_logprobs without logprobs:true or >20 rejected.
    {
        const auto lp_ok = parse_chat_request("{" + msgs + R"(,"logprobs":true,"top_logprobs":5})");
        REQUIRE(std::holds_alternative<ChatJob>(lp_ok));
        CHECK(std::get<ChatJob>(lp_ok).sampling.logprobs);
        CHECK(std::get<ChatJob>(lp_ok).sampling.top_logprobs == 5);
    }
    CHECK(error_of("{" + msgs + R"(,"top_logprobs":3})").code == "invalid_sampling");
    CHECK(error_of("{" + msgs + R"(,"logprobs":true,"top_logprobs":21})").code == "invalid_sampling");
    CHECK(error_of("{" + msgs + R"(,"logprobs":"yes"})").code == "invalid_sampling");
    CHECK(error_of("{" + msgs + R"(,"n":2})").code == "unsupported_parameter");
    // Text/image content parts and assistant tool_calls are supported; unknown parts / SSRF URLs rejected.
    {
        const auto parts_ok =
            parse_chat_request(R"({"messages":[{"role":"user","content":[{"type":"text","text":"x"}]}]})");
        REQUIRE(std::holds_alternative<ChatJob>(parts_ok));
        CHECK(std::get<ChatJob>(parts_ok).messages[0].content == "x");
    }
    CHECK(error_of(R"({"messages":[{"role":"user","content":[{"type":"input_audio","data":"x"}]}]})").code ==
          "unsupported_parameter");
    CHECK(error_of(R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"http://127.0.0.1/a.png"}}]}]})")
              .code == "invalid_request");
    {
        const auto tc_ok = parse_chat_request(
            R"({"messages":[{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}}]},{"role":"tool","tool_call_id":"c1","content":"ok"}]})");
        REQUIRE(std::holds_alternative<ChatJob>(tc_ok));
        REQUIRE(std::get<ChatJob>(tc_ok).messages.size() == 2u);
        REQUIRE(std::get<ChatJob>(tc_ok).messages[0].tool_calls.size() == 1u);
        CHECK(std::get<ChatJob>(tc_ok).messages[1].tool_call_id == std::optional<std::string>("c1"));
    }
    CHECK(error_of("{" + msgs + R"(,"tool_choice":"required"})").code == "invalid_request");
    CHECK(error_of(R"({"messages":[]})").code == "invalid_messages");
    CHECK(error_of(R"({"messages":[{"role":"narrator","content":"x"}]})").code == "invalid_messages");
    CHECK(error_of(R"({"messages":[{"role":"user","content":"x"},{"role":"assistant","content":"y"}]})").code ==
          "invalid_messages");
    const ApiError temp = error_of("{" + msgs + R"(,"temperature":"hot"})");
    CHECK(temp.code == "invalid_sampling");
    CHECK(temp.param == std::optional<std::string>("temperature"));
    const ApiError range = error_of("{" + msgs + R"(,"temperature":50})");
    CHECK(range.code == "invalid_sampling");
    CHECK(range.message.find("temperature") != std::string::npos);
    CHECK(error_of("{" + msgs + R"(,"max_tokens":0})").param == std::optional<std::string>("max_tokens"));
    CHECK(error_of("{" + msgs + R"(,"seed":-1})").code == "invalid_sampling");
    CHECK(error_of("{" + msgs + R"(,"stop":["a","b","c","d","e"]})").code == "invalid_sampling");
    CHECK(error_of("{" + msgs + R"(,"logit_bias":{"x":1}})").code == "invalid_sampling");
    CHECK(error_of("{" + msgs + R"(,"top_k":1.5})").code == "invalid_sampling");
    CHECK(error_of("{" + msgs + R"(,"model":7})").param == std::optional<std::string>("model"));
    CHECK(error_of("{" + msgs + R"(,"stream":"yes"})").param == std::optional<std::string>("stream"));

    const json::Object body = error_body(make_error(400, "invalid_json", "bad", std::nullopt));
    const json::Value* err = body.find("error");
    REQUIRE(err != nullptr);
    CHECK(err->find("type")->as_string() == "invalid_request_error");
    CHECK(err->find("param")->is_null());
    CHECK(body.find("sonder")->find("api_version")->as_int() == 1);
}

TEST_CASE("openai: logit_bias rejects out-of-range doubles before float narrowing") {
    const std::string msgs = R"("messages":[{"role":"user","content":"hi"}])";
    // -1e300 would overflow double->float to -inf (UB + bypasses [-100, 100] as a ban).
    for (const char* bad_val : {"-1e300", "1e300", "-100.5", "100.5"}) {
        const auto chat = parse_chat_request("{" + msgs + R"(,"logit_bias":{"1":)" + bad_val + "}}");
        REQUIRE_MESSAGE(std::holds_alternative<ApiError>(chat), "chat accepted logit_bias=" << std::string(bad_val));
        CHECK(std::get<ApiError>(chat).code == "invalid_sampling");
        CHECK(std::get<ApiError>(chat).param == std::optional<std::string>("logit_bias"));

        const auto comp = parse_completion_request(std::string(R"({"prompt":"hi","logit_bias":{"1":)") + bad_val + "}}");
        REQUIRE_MESSAGE(std::holds_alternative<ApiError>(comp), "completion accepted logit_bias=" << std::string(bad_val));
        CHECK(std::get<ApiError>(comp).code == "invalid_sampling");

        const auto infill = parse_infill_request(
            std::string(R"({"input_prefix":"a","input_suffix":"b","logit_bias":{"1":)") + bad_val + "}}");
        REQUIRE_MESSAGE(std::holds_alternative<ApiError>(infill), "infill accepted logit_bias=" << std::string(bad_val));
        CHECK(std::get<ApiError>(infill).code == "invalid_sampling");
    }
    // Boundary values [-100, 100] remain accepted.
    const auto ok = parse_chat_request("{" + msgs + R"(,"logit_bias":{"1":-100,"2":100}})");
    REQUIRE(std::holds_alternative<ChatJob>(ok));
    REQUIRE(std::get<ChatJob>(ok).sampling.logit_bias.size() == 2u);
}

TEST_CASE("openai: correlation headers") {
    RequestHead head;
    head.headers = {{"x-sonder-run-id", "rt-1"},
                    {"x-sonder-parent-request-id", "turn:42"},
                    {"x-sonder-agent-id", "agent.a"},
                    {"x-sonder-task-id", "task_b"},
                    {"x-sonder-workload", "maintenance"},
                    {"x-sonder-priority", "-16"}};
    const auto ok = parse_correlation(head);
    REQUIRE(std::holds_alternative<Correlation>(ok));
    const Correlation& c = std::get<Correlation>(ok);
    CHECK(c.run_id == std::optional<std::string>("rt-1"));
    CHECK(c.parent_request_id == std::optional<std::string>("turn:42"));
    CHECK(c.workload == WorkloadClass::maintenance);
    CHECK(c.priority == -16);
    CHECK(c.priority_class == RequestPriority::interactive);

    for (const auto* value : {"interactive", "subagent", "background"}) {
        RequestHead class_head;
        class_head.headers = {{"x-sonder-priority", value}};
        const auto class_result = parse_correlation(class_head);
        REQUIRE(std::holds_alternative<Correlation>(class_result));
        CHECK(std::get<Correlation>(class_result).priority == 0);
        CHECK(std::get<Correlation>(class_result).priority_class == parse_request_priority(value));
    }

    RequestHead none;
    const auto defaults = parse_correlation(none);
    REQUIRE(std::holds_alternative<Correlation>(defaults));
    CHECK(std::get<Correlation>(defaults).workload == WorkloadClass::interactive_user);
    CHECK_FALSE(std::get<Correlation>(defaults).local_only);

    for (const auto& [value, expected] : std::vector<std::pair<std::string, bool>>{
             {"1", true}, {"true", true}, {"TRUE", true}, {"0", false}, {"false", false}}) {
        RequestHead local;
        local.headers = {{"x-sonder-local-only", value}};
        const auto r = parse_correlation(local);
        REQUIRE(std::holds_alternative<Correlation>(r));
        CHECK(std::get<Correlation>(r).local_only == expected);
    }
    RequestHead twice;
    twice.headers = {{"x-sonder-local-only", "1"}, {"x-sonder-local-only", "0"}};
    CHECK(std::holds_alternative<ApiError>(parse_correlation(twice)));

    for (const auto& [name, value] : std::vector<std::pair<std::string, std::string>>{
             {"x-sonder-run-id", "has space"},
             {"x-sonder-agent-id", std::string(129, 'a')},
             {"x-sonder-workload", "urgent"},
             {"x-sonder-priority", "17"},
             {"x-sonder-priority", "backgroundx"},
             {"x-sonder-priority", "1.5"},
             {"x-sonder-priority", ""},
             {"x-sonder-local-only", "yes"},
             {"x-sonder-local-only", ""}}) {
        RequestHead bad;
        bad.headers = {{name, value}};
        const auto r = parse_correlation(bad);
        REQUIRE(std::holds_alternative<ApiError>(r));
        CHECK(std::get<ApiError>(r).code == "invalid_correlation_header");
    }
}

TEST_CASE("openai: session failures map to API errors") {
    const ApiError rejected = map_session_failure(Status(ErrorCode::internal, "scheduler rejected"), true);
    CHECK(rejected.status == 429);
    CHECK(rejected.code == "overloaded");
    CHECK(rejected.retry_after == std::optional<int>(1));
    const ApiError never_fits = map_session_failure(Status(ErrorCode::invalid_argument, "prompt needs 9 KV tokens"), true);
    CHECK(never_fits.status == 400);
    CHECK(never_fits.code == "invalid_messages");
    CHECK(never_fits.param == std::optional<std::string>("messages"));
    // Backend refusals of a request field are not blamed on the messages.
    const ApiError bias = map_session_failure(
        Status(ErrorCode::invalid_argument, "the ollama backend does not support logit_bias"), false);
    CHECK(bias.status == 400);
    CHECK(bias.code == "unsupported_parameter");
    CHECK(bias.param == std::optional<std::string>("logit_bias"));
    const ApiError other = map_session_failure(Status(ErrorCode::invalid_argument, "temperature out of range"), false);
    CHECK(other.status == 400);
    CHECK(other.code == "invalid_request");
    CHECK_FALSE(other.param.has_value());
    CHECK(map_session_failure(Status(ErrorCode::invalid_argument, "backend does not support 42!"), false).code ==
          "invalid_request");
    CHECK(map_session_failure(Status(ErrorCode::invalid_argument, "sampling failed: x"), false).code ==
          "invalid_sampling");
    CHECK(map_session_failure(Status(ErrorCode::not_found, "x"), false).code == "model_not_found");
    CHECK(map_session_failure(Status(ErrorCode::unsupported, "x"), false).code == "unsupported_parameter");
    CHECK(map_session_failure(Status(ErrorCode::unavailable, "x"), false).code == "backend_unavailable");
    CHECK(map_session_failure(Status(ErrorCode::backend_error, "x"), false).status == 503);
    const ApiError internal = map_session_failure(Status(ErrorCode::internal, "x"), false);
    CHECK(internal.status == 500);
    CHECK(internal.code == "internal_error");
    CHECK(std::string(error_type(500)) == "server_error");
    CHECK(std::string(error_type(503)) == "service_unavailable");
}

TEST_CASE("hub: ring, fan-out, per-subscriber drops and resume") {
    LiveTelemetryHub hub(4, 2, 3);
    hub.set_instance_id("tel-abc");
    for (std::uint64_t i = 0; i < 6; ++i) {
        hub.write_event(i, "{\"sequence\":" + std::to_string(i) + "}");
    }
    HubStats st = hub.stats();
    CHECK(st.retained == 4);
    CHECK(st.oldest_sequence == std::optional<std::uint64_t>(2));
    CHECK(st.next_sequence == 6);

    const auto sequences = [](const Subscription::Batch& b) {
        std::vector<std::uint64_t> out;
        for (const auto& e : b.events) out.push_back(e->sequence);
        return out;
    };

    // Same instance, inside the window: replay after the id.
    {
        ResumeRequest r;
        r.last_event_id = "tel-abc-3";
        auto s = hub.subscribe(r);
        REQUIRE(s.subscription);
        const auto batch = s.subscription->next(std::chrono::milliseconds(0), nullptr);
        CHECK(batch.gaps.empty());
        CHECK(sequences(batch) == std::vector<std::uint64_t>{4, 5});
        hub.unsubscribe(s.subscription);
    }
    // Same instance, older than the window: the whole window. The queue of 3
    // keeps the newest three and counts one drop; the event the gap notice was
    // attached to is the one evicted, so the drop count covers the notice.
    {
        ResumeRequest r;
        r.last_event_id = "tel-abc-0";
        auto s = hub.subscribe(r);
        REQUIRE(s.subscription);
        const auto batch = s.subscription->next(std::chrono::milliseconds(0), nullptr);
        CHECK(sequences(batch) == std::vector<std::uint64_t>{3, 4, 5});
        CHECK(batch.dropped == 1);
        CHECK(batch.gaps.empty());
        hub.unsubscribe(s.subscription);
    }
    // Unknown instance (producer restarted) and malformed ids: whole window.
    for (const char* id : {"tel-other-5", "garbage", "tel-abc-x"}) {
        ResumeRequest r;
        r.last_event_id = id;
        auto s = hub.subscribe(r);
        REQUIRE(s.subscription);
        const auto whole = s.subscription->next(std::chrono::milliseconds(0), nullptr);
        CHECK(whole.gaps.empty());
        CHECK(whole.events.size() == 3);
        hub.unsubscribe(s.subscription);
    }
    // Caught up: nothing replayed. since=now: live only.
    {
        ResumeRequest caught;
        caught.last_event_id = "tel-abc-5";
        auto a = hub.subscribe(caught);
        ResumeRequest now;
        now.since_now = true;
        auto b = hub.subscribe(now);
        REQUIRE(a.subscription);
        REQUIRE(b.subscription);
        CHECK(a.subscription->next(std::chrono::milliseconds(0), nullptr).events.empty());
        CHECK(b.subscription->next(std::chrono::milliseconds(0), nullptr).events.empty());
        // Cap of two subscribers.
        CHECK(hub.subscribe(ResumeRequest{}).error == LiveTelemetryHub::SubscribeError::over_capacity);
        // Live fan-out; a subscriber that does not drain loses its oldest events.
        for (std::uint64_t i = 6; i < 11; ++i) {
            hub.write_event(i, "{}");
        }
        const auto live = a.subscription->next(std::chrono::milliseconds(0), nullptr);
        CHECK(sequences(live) == std::vector<std::uint64_t>{8, 9, 10});
        CHECK(live.dropped == 2);
        CHECK(hub.stats().subscriber_dropped_events >= 2);
        hub.close();
        CHECK(b.subscription->next(std::chrono::milliseconds(0), nullptr).events.size() == 3);
        CHECK(b.subscription->next(std::chrono::milliseconds(0), nullptr).closed);
        CHECK(hub.subscribe(ResumeRequest{}).error == LiveTelemetryHub::SubscribeError::closed);
    }
}

TEST_CASE("hub: recovers the sequence when fed through write()") {
    LiveTelemetryHub hub(8, 1, 8);
    hub.write(R"({"sequence":41,"event_type":"x"})");
    hub.write("not json");
    CHECK(hub.stats().retained == 1);
    CHECK(hub.stats().next_sequence == 42);
}

TEST_CASE("hub: write() routes on producer.stream") {
    LiveTelemetryHub hub(8, 1, 0, 4);
    hub.write(R"({"sequence":5,"event_type":"x.sample","producer":{"stream":"samples"}})");
    CHECK(hub.stats().retained == 0);
    CHECK(hub.stats().sample_retained == 1);
    CHECK(hub.stats().sample_next_sequence == 6);
    // Any other name, an absent field and a null field stay on the main stream.
    hub.write(R"({"sequence":7,"producer":{"stream":"other"}})");
    hub.write(R"({"sequence":8,"producer":{}})");
    hub.write(R"({"sequence":9,"producer":{"stream":null}})");
    hub.write(R"({"sequence":10})");
    CHECK(hub.stats().retained == 4);
    CHECK(hub.stats().next_sequence == 11);
    CHECK(hub.stats().sample_retained == 1);
}

namespace {

constexpr TelemetryStream kMain = TelemetryStream::main;
constexpr TelemetryStream kSamples = TelemetryStream::samples;

// A minimal envelope with the fields the contract reads (instance tel-abc).
std::string hub_env(TelemetryStream stream, std::uint64_t seq) {
    const bool samples = stream == kSamples;
    return std::string("{\"event_id\":\"tel-abc-") + (samples ? "s" : "") + std::to_string(seq) +
           "\",\"sequence\":" + std::to_string(seq) + ",\"event_type\":\"" + (samples ? "x.sample" : "x.event") +
           "\",\"producer\":{\"instance_id\":\"tel-abc\"" + (samples ? ",\"stream\":\"samples\"" : "") + "}}";
}

void hub_emit(LiveTelemetryHub& hub, TelemetryStream stream, std::uint64_t seq) {
    hub.write_stream_event(stream, seq, hub_env(stream, seq));
}

using StreamSeq = std::pair<TelemetryStream, std::uint64_t>;

std::vector<StreamSeq> stream_seqs(const Subscription::Batch& batch) {
    std::vector<StreamSeq> out;
    for (const auto& e : batch.events) out.emplace_back(e->stream, e->sequence);
    return out;
}

std::vector<StreamSeq> expected_range(TelemetryStream stream, std::uint64_t first, std::uint64_t last) {
    std::vector<StreamSeq> out;
    for (std::uint64_t i = first; i <= last; ++i) out.emplace_back(stream, i);
    return out;
}

Subscription::Batch replay_of(LiveTelemetryHub& hub, const std::optional<std::string>& cursor, bool since_now = false) {
    ResumeRequest r;
    r.last_event_id = cursor;
    r.since_now = since_now;
    auto s = hub.subscribe(r);
    REQUIRE(s.subscription);
    auto batch = s.subscription->next(std::chrono::milliseconds(0), nullptr);
    hub.unsubscribe(s.subscription);
    return batch;
}

using server_test::sse_sequence_failures;

// Main 0,1; samples 0..1001 (window of 4 keeps 998..1001); main 2.
void flood(LiveTelemetryHub& hub) {
    hub_emit(hub, kMain, 0);
    hub_emit(hub, kMain, 1);
    for (std::uint64_t i = 0; i < 1002; ++i) hub_emit(hub, kSamples, i);
    hub_emit(hub, kMain, 2);
}

std::vector<StreamSeq> flood_replay_order() {
    std::vector<StreamSeq> expected{{kMain, 0}, {kMain, 1}};
    for (std::uint64_t i = 998; i < 1002; ++i) expected.emplace_back(kSamples, i);
    expected.emplace_back(kMain, 2);
    return expected;
}

std::string replace_first(std::string text, const std::string& from, const std::string& to) {
    const std::size_t at = text.find(from);
    REQUIRE(at != std::string::npos);
    text.replace(at, from.size(), to);
    return text;
}

}  // namespace

TEST_CASE("hub: a sample flood leaves a contiguous main window and a contiguous sample window") {
    LiveTelemetryHub hub(8, 2, 0, 4);
    hub.set_instance_id("tel-abc");
    flood(hub);
    const HubStats st = hub.stats();
    CHECK(st.retained == 3);
    CHECK(st.oldest_sequence == std::optional<std::uint64_t>(0));
    CHECK(st.next_sequence == 3);
    CHECK(st.capacity == 8);
    CHECK(st.sample_retained == 4);
    CHECK(st.sample_oldest_sequence == std::optional<std::uint64_t>(998));
    CHECK(st.sample_next_sequence == 1002);
    CHECK(st.sample_capacity == 4);

    // A fresh subscriber gets both windows in arrival order, no notices, and
    // the default queue (8 + 4) holds the whole replay.
    const auto batch = replay_of(hub, std::nullopt);
    CHECK(stream_seqs(batch) == flood_replay_order());
    CHECK(batch.gaps.empty());
    CHECK(batch.dropped == 0);
}

TEST_CASE("hub: main events do not evict samples") {
    LiveTelemetryHub hub(8, 2, 0, 4);
    hub.set_instance_id("tel-abc");
    for (std::uint64_t i = 0; i < 3; ++i) hub_emit(hub, kSamples, i);
    for (std::uint64_t i = 0; i < 100; ++i) hub_emit(hub, kMain, i);
    const HubStats st = hub.stats();
    CHECK(st.retained == 8);
    CHECK(st.oldest_sequence == std::optional<std::uint64_t>(92));
    CHECK(st.sample_retained == 3);
    CHECK(st.sample_oldest_sequence == std::optional<std::uint64_t>(0));
    const auto batch = replay_of(hub, std::nullopt);
    auto expected = expected_range(kSamples, 0, 2);
    const auto mains = expected_range(kMain, 92, 99);
    expected.insert(expected.end(), mains.begin(), mains.end());
    CHECK(stream_seqs(batch) == expected);
    CHECK(batch.gaps.empty());
}

TEST_CASE("hub: the resume cursor has one member per stream") {
    LiveTelemetryHub hub(8, 2, 0, 4);
    hub.set_instance_id("tel-abc");
    flood(hub);
    // Arrival order of what is newer than the cursor: samples 1000, 1001, main 2.
    const std::vector<StreamSeq> newer{{kSamples, 1000}, {kSamples, 1001}, {kMain, 2}};
    for (const char* cursor : {"tel-abc-1,tel-abc-s999", "tel-abc-s999,tel-abc-1", " tel-abc-s999 ,\ttel-abc-1 "}) {
        CAPTURE(cursor);
        const auto batch = replay_of(hub, std::string(cursor));
        CHECK(stream_seqs(batch) == newer);
        CHECK(batch.gaps.empty());
    }
    // One member: the other stream replays its whole window.
    {
        const auto batch = replay_of(hub, std::string("tel-abc-1"));
        std::vector<StreamSeq> expected = expected_range(kSamples, 998, 1001);
        expected.emplace_back(kMain, 2);
        CHECK(stream_seqs(batch) == expected);
        CHECK(batch.gaps.empty());
    }
    {
        const auto batch = replay_of(hub, std::string("tel-abc-s1001"));
        CHECK(stream_seqs(batch) == std::vector<StreamSeq>{{kMain, 0}, {kMain, 1}, {kMain, 2}});
    }
    // Another instance, malformed members and an empty cursor are ignored.
    for (const char* cursor : {"tel-zzz-1", "tel-abc-sx", "tel-abc-s", "", "tel-abc-", "tel-abc-s-1", "garbage",
                               "tel-zzz-1,tel-abc-sx"}) {
        CAPTURE(cursor);
        const auto batch = replay_of(hub, std::string(cursor));
        CHECK(stream_seqs(batch) == flood_replay_order());
        CHECK(batch.gaps.empty());
    }
    // A repeated stream keeps the larger member; members past the fourth are ignored.
    CHECK(stream_seqs(replay_of(hub, std::string("tel-abc-0,tel-abc-1,tel-abc-s999"))) == newer);
    CHECK(stream_seqs(replay_of(hub, std::string("tel-zzz-1,tel-zzz-2,tel-zzz-3,tel-zzz-4,tel-abc-1,tel-abc-s999"))) ==
          flood_replay_order());
    // Caught up on both streams: nothing replayed.
    CHECK(replay_of(hub, std::string("tel-abc-2,tel-abc-s1001")).events.empty());
}

TEST_CASE("hub: a cursor older than one window announces that stream only") {
    LiveTelemetryHub hub(8, 2, 0, 4);
    hub.set_instance_id("tel-abc");
    flood(hub);
    const auto batch = replay_of(hub, std::string("tel-abc-s5"));
    // The main stream has no cursor, so it replays whole without a notice.
    CHECK(stream_seqs(batch) == flood_replay_order());
    REQUIRE(batch.gaps.size() == 1);
    CHECK(batch.gaps[0].gap.stream == kSamples);
    CHECK(batch.gaps[0].gap.from == 6);
    CHECK(batch.gaps[0].gap.to == 997);
    CHECK(batch.gaps[0].before == 2);  // the first sample event
    CHECK(batch.events[batch.gaps[0].before]->stream == kSamples);
    CHECK(batch.events[batch.gaps[0].before]->sequence == 998);
}

TEST_CASE("hub: since=now replays nothing and the default queue holds a full replay") {
    LiveTelemetryHub hub(8, 2, 0, 4);
    hub.set_instance_id("tel-abc");
    flood(hub);
    CHECK(replay_of(hub, std::nullopt, true).events.empty());
    CHECK(replay_of(hub, std::string("tel-abc-0"), true).events.empty());

    ResumeRequest live;
    live.since_now = true;
    auto s = hub.subscribe(live);
    REQUIRE(s.subscription);
    // 12 = 8 + 4 events fit; the 13th evicts the oldest.
    for (std::uint64_t i = 0; i < 8; ++i) hub_emit(hub, kMain, 3 + i);
    for (std::uint64_t i = 0; i < 4; ++i) hub_emit(hub, kSamples, 1002 + i);
    hub_emit(hub, kMain, 11);
    const auto batch = s.subscription->next(std::chrono::milliseconds(0), nullptr);
    CHECK(batch.events.size() == 12);
    CHECK(batch.dropped == 1);
    hub.unsubscribe(s.subscription);
}

TEST_CASE("hub: gap notices are dropped with the event they were attached to") {
    LiveTelemetryHub hub(8, 2, 3, 4);  // queue of 3
    hub.set_instance_id("tel-abc");
    for (std::uint64_t i = 0; i < 20; ++i) hub_emit(hub, kMain, i);  // keeps 12..19
    const auto batch = replay_of(hub, std::string("tel-abc-2"));
    // 8 events replayed into a queue of 3: the first event carried the notice and was evicted.
    CHECK(batch.events.size() == 3);
    CHECK(batch.dropped == 5);
    CHECK(batch.gaps.empty());
}

TEST_CASE("sse framing: a fresh flood replay has no notices and per-stream contiguity") {
    LiveTelemetryHub hub(8, 2, 0, 4);
    hub.set_instance_id("tel-abc");
    flood(hub);
    const auto batch = replay_of(hub, std::nullopt);
    const std::string text = format_sse_batch("tel-abc", batch);
    CHECK(text.find("resume-gap") == std::string::npos);
    CHECK(text.find("id: tel-abc-0\ndata: ") != std::string::npos);
    CHECK(text.find("id: tel-abc-s998\ndata: ") != std::string::npos);
    CHECK(text.find("id: tel-abc-s0\n") == std::string::npos);
    CHECK(sse_sequence_failures(text, "tel-abc", {}).empty());
}

TEST_CASE("sse framing: each notice sits directly before the first event of its stream") {
    LiveTelemetryHub hub(8, 2, 0, 4);
    hub.set_instance_id("tel-abc");
    for (std::uint64_t i = 0; i < 20; ++i) {
        hub_emit(hub, kMain, i);  // keeps 12..19
        if (i < 10) hub_emit(hub, kSamples, i);  // keeps 6..9
    }
    const auto batch = replay_of(hub, std::string("tel-abc-2,tel-abc-s1"));
    REQUIRE(batch.gaps.size() == 2);
    const std::string text = format_sse_batch("tel-abc", batch);
    const std::string samples_notice = ": resume-gap s2-s5\n\nid: tel-abc-s6\ndata: ";
    const std::string main_notice = ": resume-gap 3-11\n\nid: tel-abc-12\ndata: ";
    CHECK(text.find(samples_notice) != std::string::npos);
    CHECK(text.find(main_notice) != std::string::npos);
    std::size_t notices = 0;
    for (std::size_t at = text.find("resume-gap"); at != std::string::npos; at = text.find("resume-gap", at + 1)) ++notices;
    CHECK(notices == 2);
    const std::array<std::optional<std::uint64_t>, 2> seed{2, 1};
    CHECK(sse_sequence_failures(text, "tel-abc", seed).empty());

    // Negative controls: the helper must notice each defect.
    const std::string no_notices =
        replace_first(replace_first(text, ": resume-gap s2-s5\n\n", ""), ": resume-gap 3-11\n\n", "");
    CHECK_FALSE(sse_sequence_failures(no_notices, "tel-abc", seed).empty());
    // Wrong form for the samples hole.
    CHECK_FALSE(sse_sequence_failures(replace_first(text, ": resume-gap s2-s5", ": resume-gap 2-5"), "tel-abc", seed).empty());
    CHECK_FALSE(sse_sequence_failures(replace_first(text, ": resume-gap s2-s5", ": resume-gap s2-5"), "tel-abc", seed).empty());
    // Both notices moved ahead of every event (the earlier defect).
    {
        std::string events_only = replace_first(replace_first(text, ": resume-gap s2-s5\n\n", ""), ": resume-gap 3-11\n\n", "");
        const std::string front = ": resume-gap 3-11\n\n: resume-gap s2-s5\n\n";
        CHECK_FALSE(sse_sequence_failures(front + events_only, "tel-abc", seed).empty());
    }
    // A notice after the event it should precede.
    {
        const std::string moved = replace_first(text, samples_notice, "id: tel-abc-s6\ndata: ");
        const std::size_t after = moved.find("\n\n", moved.find("id: tel-abc-s6\n")) + 2;
        std::string out = moved;
        out.insert(after, ": resume-gap s2-s5\n\n");
        CHECK_FALSE(sse_sequence_failures(out, "tel-abc", seed).empty());
    }
}

TEST_CASE("sse framing: a dropped count comes first and ids carry the stream form") {
    Subscription::Batch batch;
    batch.dropped = 3;
    batch.events.push_back(std::make_shared<const HubEvent>(HubEvent{kSamples, 4, 0, hub_env(kSamples, 4)}));
    batch.events.push_back(std::make_shared<const HubEvent>(HubEvent{kMain, 9, 1, hub_env(kMain, 9)}));
    const std::string text = format_sse_batch("tel-abc", batch);
    CHECK(text.rfind(": dropped 3\n\nid: tel-abc-s4\ndata: ", 0) == 0);
    CHECK(text.find("\n\nid: tel-abc-9\ndata: ") != std::string::npos);
    // `dropped` excuses a hole on either stream.
    CHECK(sse_sequence_failures(text, "tel-abc", {std::optional<std::uint64_t>(1), std::optional<std::uint64_t>(1)}).empty());
    batch.dropped = 0;
    CHECK_FALSE(sse_sequence_failures(format_sse_batch("tel-abc", batch), "tel-abc",
                                      {std::optional<std::uint64_t>(1), std::optional<std::uint64_t>(1)})
                    .empty());
}

TEST_CASE("ndjson framing: one envelope per line, contiguous per stream, nothing else") {
    LiveTelemetryHub hub(8, 2, 0, 4);
    hub.set_instance_id("tel-abc");
    flood(hub);
    const auto batch = replay_of(hub, std::nullopt);
    const std::string text = format_ndjson_batch(batch);
    std::array<std::optional<std::uint64_t>, 2> last;
    std::size_t lines = 0;
    std::size_t at = 0;
    while (at < text.size()) {
        const std::size_t end = text.find('\n', at);
        REQUIRE(end != std::string::npos);
        const std::string line = text.substr(at, end - at);
        at = end + 1;
        auto parsed = json::parse(line);
        REQUIRE(parsed.ok());
        const json::Value* named = parsed.value().find("producer")->find("stream");
        const std::size_t k = (named != nullptr && named->is_string() && named->as_string() == "samples") ? 1 : 0;
        const auto seq = static_cast<std::uint64_t>(parsed.value().find("sequence")->as_int());
        if (last[k]) CHECK(seq == *last[k] + 1);
        last[k] = seq;
        ++lines;
    }
    CHECK(lines == batch.events.size());
    CHECK(lines == 7);
}

TEST_CASE("backend setup: env defaults and factory") {
    const auto env = backend_env_defaults([](const char* name) -> std::optional<std::string> {
        const std::string n = name;
        if (n == "SONDER_INFER_BACKEND") return std::string("ollama");
        if (n == "SONDER_INFER_MODEL") return std::string("");
        if (n == "OLLAMA_HOST") return std::string("0.0.0.0");
        return std::nullopt;
    });
    CHECK(env.backend == std::optional<std::string>("ollama"));
    CHECK_FALSE(env.model.has_value());
    CHECK(env.ollama_url == std::optional<std::string>("http://127.0.0.1:11434"));
    const auto explicit_url = backend_env_defaults([](const char* name) -> std::optional<std::string> {
        const std::string n = name;
        if (n == "SONDER_OLLAMA_URL") return std::string("http://127.0.0.1:9");
        if (n == "OLLAMA_HOST") return std::string("ignored:1");
        return std::nullopt;
    });
    CHECK(explicit_url.ollama_url == std::optional<std::string>("http://127.0.0.1:9"));
    CHECK(normalize_ollama_host("myhost") == "http://myhost:11434");
    CHECK(normalize_ollama_host("myhost:1234") == "http://myhost:1234");
    CHECK(normalize_ollama_host("https://h/") == "https://h:443");
    CHECK(normalize_ollama_host("[::1]:7") == "http://[::1]:7");

    const auto names = available_backend_names();
    REQUIRE_FALSE(names.empty());
    CHECK(names.front() == "mock");
    CHECK(is_synthetic_backend("mock"));
    CHECK_FALSE(is_synthetic_backend("ollama"));
    BackendSetup mock;
    mock.backend = "mock";
    auto made = make_backend(mock);
    REQUIRE(made.ok());
    CHECK(made.value()->name() == "mock");
    BackendSetup unknown;
    unknown.backend = "vllm";
    CHECK(make_backend(unknown).status().code() == ErrorCode::invalid_argument);
}

TEST_CASE("identity: mock has the nine keys and 64-hex digests, others are honest nulls") {
    auto backend = make_mock_backend();
    ModelLoadOptions lo;
    lo.model = "mock:tiny";
    auto impl = backend->load_model(lo);
    REQUIRE(impl.ok());
    Model model("model-1", "mock", "cpu:0", impl.value());
    const IdentityResult id = backend_identity(model, std::string("mock-1"));
    REQUIRE(id.backend_identity.is_object());
    CHECK_FALSE(id.reason.has_value());
    const auto& o = id.backend_identity.as_object();
    CHECK(o.size() == 9);
    for (const char* key : {"backend", "model", "model_digest", "quantization", "backend_version", "tokenizer_digest",
                            "template_digest", "context_tokens", "hardware"}) {
        CHECK_MESSAGE(o.contains(key), key);
    }
    for (const char* key : {"model_digest", "tokenizer_digest", "template_digest"}) {
        const std::string& digest = o.find(key)->as_string();
        CHECK(digest.size() == 64);
        CHECK(digest.find_first_not_of("0123456789abcdef") == std::string::npos);
    }
    CHECK(o.find("context_tokens")->as_int() > 0);
    CHECK_FALSE(o.find("hardware")->as_string().empty());
    CHECK(o.find("backend_version")->as_string() == "mock-1");
    // Deterministic across calls.
    CHECK(backend_identity(model, std::string("mock-1")).backend_identity.dump() == id.backend_identity.dump());

    Model ollama_model("model-2", "ollama", "cpu:0", impl.value());
    const IdentityResult none = backend_identity(ollama_model, std::nullopt);
    CHECK(none.backend_identity.is_null());
    REQUIRE(none.reason.has_value());
    CHECK(none.reason->find("tokenizer") != std::string::npos);
    Model llama_model("model-3", "llamacpp", "cpu:0", impl.value());
    CHECK(backend_identity(llama_model, std::nullopt).backend_identity.is_null());
}

TEST_CASE("options: refused combinations") {
    namespace srv = sonder::inference::server;
    srv::ServerOptions o;
    o.backend.backend = "mock";
    CHECK(srv::validate_options(o).ok());
    o.host = "0.0.0.0";
    CHECK(srv::validate_options(o).code() == ErrorCode::invalid_argument);
    o.token = "t";
    CHECK(srv::validate_options(o).ok());
    // A DNS name that only looks like loopback may resolve to a LAN address:
    // it needs a token like any other non-loopback bind.
    o.token.clear();
    for (const char* host : {"127.0.0.1.attacker.example", "127.evil", "127.0.0.1.", "127.0.0.01", "127.1"}) {
        CAPTURE(host);
        o.host = host;
        CHECK(srv::validate_options(o).code() == ErrorCode::invalid_argument);
    }
    for (const char* host : {"127.0.0.1", "127.9.8.7", "localhost", "::1", "[::1]"}) {
        CAPTURE(host);
        o.host = host;
        CHECK(srv::validate_options(o).ok());
    }
    o.host = "127.0.0.1";
    o.token.clear();
    o.capture_text = true;
    CHECK(srv::validate_options(o).message().find("--capture-text") != std::string::npos);
    o.capture_text = false;
    o.backend.backend = "ollama";
    CHECK(srv::validate_options(o).message().find("sonder-infer models --backend ollama") != std::string::npos);
    o.models = {"a", "a"};
    CHECK_FALSE(srv::validate_options(o).ok());
    o.models = {"default"};
    CHECK_FALSE(srv::validate_options(o).ok());
    o.models = {"a"};
    o.cors_origins = {"*"};
    CHECK_FALSE(srv::validate_options(o).ok());
    // Only origins a browser can send match: scheme://host[:port], lowercase.
    for (const char* bad : {"http://127.0.0.1:4173/", "http://127.0.0.1:4173/app", "HTTP://127.0.0.1:4173",
                            "http://Localhost:5173", "null", "127.0.0.1:4173", "http://", "http://a b",
                            "http://127.0.0.1:", "http://127.0.0.1:12x", "http://u@127.0.0.1", "http://h?x=1",
                            "http://[::1", "http://[]:80", "http://a,http://b"}) {
        CAPTURE(bad);
        o.cors_origins = {bad};
        CHECK(srv::validate_options(o).code() == ErrorCode::invalid_argument);
    }
    for (const char* good : {"http://127.0.0.1:4173", "https://observatory.example", "tauri://localhost",
                             "http://tauri.localhost", "http://[::1]:5173"}) {
        CAPTURE(good);
        o.cors_origins = {good};
        CHECK(srv::validate_options(o).ok());
    }
    o.cors_origins.clear();
    // A backend this build does not have is a usage error, not a runtime one.
    o.backend.backend = "vllm";
    const Status unknown = srv::validate_options(o);
    CHECK(unknown.code() == ErrorCode::invalid_argument);
    CHECK(unknown.message().find("vllm") != std::string::npos);
    CHECK(unknown.message().find("mock") != std::string::npos);
    // A caller-built backend replaces the name check.
    o.backend.backend.clear();
    o.backend_instance = sonder::inference::make_mock_backend();
    o.models.clear();
    CHECK(srv::validate_options(o).ok());
    // The log queue needs room for at least one line.
    o.log_queue_capacity = 0;
    const Status no_queue = srv::validate_options(o);
    CHECK(no_queue.code() == ErrorCode::invalid_argument);
    CHECK(no_queue.message().find("log_queue_capacity") != std::string::npos);
    o.log_queue_capacity = 1;
    CHECK(srv::validate_options(o).ok());
}

TEST_CASE("backend setup: tensor overrides parse as PATTERN=DEVICE") {
    auto ok = parse_tensor_override("ffn_.*_exps=cpu");
    REQUIRE(ok);
    CHECK(ok.value().first == "ffn_.*_exps");
    CHECK(ok.value().second == "cpu");
    // Split at the last '=' so a pattern may itself contain '='.
    auto eq = parse_tensor_override("a=b=Vulkan0");
    REQUIRE(eq);
    CHECK(eq.value().first == "a=b");
    CHECK(eq.value().second == "Vulkan0");
    CHECK_FALSE(parse_tensor_override("no-device"));
    CHECK_FALSE(parse_tensor_override("=cpu"));
    CHECK_FALSE(parse_tensor_override("pattern="));
    CHECK(parse_tensor_override("=cpu").status().code() == ErrorCode::invalid_argument);
}

TEST_CASE("backend setup: llama.cpp context options are validated up front") {
    BackendSetup unset;
    unset.backend = "llamacpp";
    CHECK(validate_backend_setup(unset).ok());  // defaults are always valid
    CHECK_FALSE(unset.llamacpp_batch_size.has_value());
    CHECK_FALSE(unset.llamacpp_ubatch_size.has_value());
    CHECK_FALSE(unset.llamacpp_kv_cache_type_k.has_value());
    CHECK_FALSE(unset.llamacpp_kv_cache_type_v.has_value());
    CHECK_FALSE(unset.llamacpp_flash_attention.has_value());

    BackendSetup ok = unset;
    ok.llamacpp_kv_cache_type_k = "q8_0";
    ok.llamacpp_kv_cache_type_v = "q8_0";
    ok.llamacpp_flash_attention = "on";
    ok.llamacpp_batch_size = 1024;
    ok.llamacpp_ubatch_size = 256;
    CHECK(validate_backend_setup(ok).ok());

    BackendSetup bad = unset;
    bad.llamacpp_kv_cache_type_v = "q4_0";
    bad.llamacpp_flash_attention = "off";
    // Options for other backends are never checked.
    BackendSetup mock = bad;
    mock.backend = "mock";
    CHECK(validate_backend_setup(mock).ok());
#if defined(SONDER_HAS_LLAMACPP_BACKEND)
    const Status st = validate_backend_setup(bad);
    CHECK(st.code() == ErrorCode::invalid_argument);
    CHECK(st.message().find("flash attention") != std::string::npos);
    CHECK(make_backend(bad).status().code() == ErrorCode::invalid_argument);
    BackendSetup name = unset;
    name.llamacpp_kv_cache_type_k = "q9_9";
    CHECK(validate_backend_setup(name).code() == ErrorCode::invalid_argument);
    BackendSetup ub = unset;
    ub.llamacpp_ubatch_size = 1024;  // > default batch 512
    CHECK(validate_backend_setup(ub).code() == ErrorCode::invalid_argument);
    BackendSetup tov = unset;
    tov.llamacpp_tensor_overrides = {"no-device"};
    CHECK(validate_backend_setup(tov).code() == ErrorCode::invalid_argument);
    auto made = make_backend(ok);
    REQUIRE(made.ok());
    CHECK(made.value()->name() == "llamacpp");
#else
    // Without llama.cpp there is nothing to check against.
    CHECK(validate_backend_setup(bad).ok());
#endif
}

namespace {

// A LogQueue sink that records every line and, while closed, blocks each
// call. A blocked call gives up after 10 s and leaves the gate open, so a
// queue that waits for its sink fails the test instead of hanging the suite.
// The destructor opens the gate and waits for the call in progress: a logger
// thread that stop() gave up on may still be inside write().
struct SinkGate {
    std::mutex mu;
    std::condition_variable cv;
    bool is_open = true;                // guarded by mu
    std::vector<std::string> received;  // guarded by mu
    std::atomic<int> waiting{0};        // calls blocked at the closed gate
    std::atomic<int> inside{0};         // calls in progress

    ~SinkGate() {
        release();
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
        while (inside.load() != 0 && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    void write(const std::string& text) {
        ++inside;
        {
            std::unique_lock<std::mutex> lock(mu);
            received.push_back(text);
            if (!is_open) {
                ++waiting;
                if (!cv.wait_for(lock, std::chrono::seconds(10), [this] { return is_open; })) {
                    is_open = true;
                }
                --waiting;
            }
        }
        --inside;  // last access to the gate
    }
    void shut() {
        std::lock_guard<std::mutex> lock(mu);
        is_open = false;
    }
    void release() {
        {
            std::lock_guard<std::mutex> lock(mu);
            is_open = true;
        }
        cv.notify_all();
    }
    std::vector<std::string> lines() {
        std::lock_guard<std::mutex> lock(mu);
        return received;
    }
    LogQueue::Sink sink() {
        return [this](const std::string& text) { write(text); };
    }
};

std::string test_drop_line(std::uint64_t dropped, bool final_report) {
    return "dropped " + std::to_string(dropped) + (final_report ? " final" : " live");
}

bool is_drop_line(const std::string& text) { return text.rfind("dropped ", 0) == 0; }

}  // namespace

TEST_CASE("log queue: push never waits for a blocked sink, and every line is written or counted as dropped") {
    constexpr std::size_t kCapacity = 16;
    constexpr std::size_t kLines = 10 * kCapacity;
    SinkGate gate;
    gate.shut();
    LogQueue q(gate.sink(), kCapacity, test_drop_line);

    std::vector<std::string> expected;  // the lines the queue accepted, in order
    const auto t0 = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < kLines; ++i) {
        std::string text = "line " + std::to_string(i);
        if (q.push(text)) expected.push_back(std::move(text));
    }
    const auto took = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0);
    // A push that called the sink, or waited for it, would sit at the gate
    // for 10 s. The bound is generous so a loaded machine does not trip it.
    CHECK_MESSAGE(took < std::chrono::milliseconds(1000), "the pushes took " << took.count() << " ms");

    // The queue holds `capacity` lines; the logger thread may have taken one
    // batch (at most `capacity` more) out before it blocked in the sink.
    const std::size_t accepted = expected.size();
    CHECK(accepted >= kCapacity);
    CHECK(accepted <= 2 * kCapacity);
    const std::uint64_t refused = static_cast<std::uint64_t>(kLines - accepted);
    LogQueueStats s = q.stats();
    CHECK(s.capacity == kCapacity);
    CHECK(s.queued <= kCapacity);
    CHECK(s.dropped == refused);
    CHECK(s.written == 0);

    gate.release();
    CHECK(q.stop(std::chrono::seconds(10)));
    s = q.stats();
    CHECK(s.written == static_cast<std::uint64_t>(accepted));
    CHECK(s.dropped == refused);
    CHECK(s.queued == 0);

    // The sink got the accepted lines in push order, and one report with the
    // number of dropped lines (not counted as written).
    std::vector<std::string> written_lines;
    std::vector<std::string> reports;
    for (const auto& text : gate.lines()) {
        if (is_drop_line(text)) {
            reports.push_back(text);
        } else {
            written_lines.push_back(text);
        }
    }
    CHECK(written_lines == expected);
    REQUIRE(reports.size() == 1);
    CHECK(reports[0].rfind("dropped " + std::to_string(refused) + " ", 0) == 0);
}

TEST_CASE("log queue: the sink gets the lines in push order") {
    SinkGate gate;
    LogQueue q(gate.sink(), 256, test_drop_line);
    std::vector<std::string> expected;
    for (int i = 0; i < 200; ++i) {
        expected.push_back("line " + std::to_string(i));
        REQUIRE(q.push(expected.back()));
    }
    CHECK(q.stop(std::chrono::seconds(10)));
    CHECK(gate.lines() == expected);
    const LogQueueStats s = q.stats();
    CHECK(s.written == 200);
    CHECK(s.dropped == 0);
    CHECK(s.queued == 0);
    CHECK(s.capacity == 256);

    // Stopped: a later line is refused and counted, and stop() keeps its answer.
    CHECK_FALSE(q.push("late"));
    CHECK(q.stats().dropped == 1);
    CHECK(q.stop(std::chrono::milliseconds(0)));
    CHECK(gate.lines() == expected);
}

TEST_CASE("log queue: concurrent producers keep their own order and every line is accounted for") {
    constexpr int kThreads = 4;
    constexpr int kPerThread = 500;
    SinkGate gate;
    LogQueue q(gate.sink(), 64, test_drop_line);
    std::atomic<std::uint64_t> accepted{0};
    std::vector<std::thread> producers;
    for (int t = 0; t < kThreads; ++t) {
        producers.emplace_back([&q, &accepted, t] {
            for (int i = 0; i < kPerThread; ++i) {
                if (q.push(std::to_string(t) + ":" + std::to_string(i))) ++accepted;
            }
        });
    }
    for (auto& p : producers) p.join();
    CHECK(q.stop(std::chrono::seconds(10)));

    // Drops are allowed here (the queue is small on purpose); losing a line
    // without counting it is not.
    const LogQueueStats s = q.stats();
    CHECK(s.written == accepted.load());
    CHECK(s.written + s.dropped == static_cast<std::uint64_t>(kThreads * kPerThread));
    CHECK(s.queued == 0);

    std::vector<int> last(static_cast<std::size_t>(kThreads), -1);
    std::uint64_t seen = 0;
    bool ordered = true;
    for (const auto& text : gate.lines()) {
        if (is_drop_line(text)) continue;
        const std::size_t colon = text.find(':');
        REQUIRE(colon != std::string::npos);
        const std::size_t producer = static_cast<std::size_t>(std::stoi(text.substr(0, colon)));
        const int index = std::stoi(text.substr(colon + 1));
        REQUIRE(producer < last.size());
        ordered = ordered && index > last[producer];
        last[producer] = index;
        ++seen;
    }
    CHECK(ordered);
    CHECK(seen == s.written);
}

TEST_CASE("log queue: stop() gives up on a blocked sink after its patience") {
    SinkGate gate;
    gate.shut();
    LogQueue q(gate.sink(), 8, test_drop_line);
    REQUIRE(q.push("first"));
    REQUIRE(server_test::eventually([&] { return gate.waiting.load() == 1; }));
    // The logger thread is inside the sink with "first"; these wait behind it.
    REQUIRE(q.push("second"));
    REQUIRE(q.push("third"));
    CHECK(q.stats().queued == 2);

    const auto t0 = std::chrono::steady_clock::now();
    const bool drained = q.stop(std::chrono::milliseconds(100));
    const auto took = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0);
    CHECK_FALSE(drained);
    // It waited for its patience, and not for the sink (the gate's own
    // backstop is 10 s).
    CHECK_MESSAGE(took >= std::chrono::milliseconds(90), "stop() took " << took.count() << " ms");
    CHECK_MESSAGE(took < std::chrono::milliseconds(2000), "stop() took " << took.count() << " ms");

    // What never reached the sink is counted as dropped; nothing is queued.
    const LogQueueStats s = q.stats();
    CHECK(s.written == 0);
    CHECK(s.dropped == 2);
    CHECK(s.queued == 0);
    CHECK_FALSE(q.push("late"));
    CHECK(q.stats().dropped == 3);
    CHECK_FALSE(q.stop(std::chrono::milliseconds(0)));  // same answer, no second wait

    // The call that was in progress finishes on its own, and the sink is not
    // entered again.
    gate.release();
    CHECK(server_test::eventually([&] { return gate.inside.load() == 0 && q.stats().written == 1; }));
    CHECK(gate.lines() == std::vector<std::string>{"first"});
    CHECK(q.stats().dropped == 3);
}

TEST_CASE("log queue: stop() queues the final drop report even when the queue is full") {
    constexpr std::size_t kCapacity = 4;
    SinkGate gate;
    gate.shut();
    std::atomic<bool> final_built{false};
    LogQueue q(gate.sink(), kCapacity, [&final_built](std::uint64_t dropped, bool final_report) {
        if (final_report) final_built.store(true);
        return test_drop_line(dropped, final_report);
    });
    std::vector<std::string> expected{"first"};
    REQUIRE(q.push("first"));
    REQUIRE(server_test::eventually([&] { return gate.waiting.load() == 1; }));
    // The logger thread is blocked in the sink with "first": the next
    // `capacity` lines fill the queue and the rest are dropped. No live
    // report can be queued, because the logger thread is not coming back.
    std::uint64_t refused = 0;
    for (int i = 0; i < 20; ++i) {
        std::string text = "line " + std::to_string(i);
        if (q.push(text)) {
            expected.push_back(std::move(text));
        } else {
            ++refused;
        }
    }
    CHECK(refused == 16);
    CHECK(q.stats().queued == kCapacity);
    CHECK(q.stats().dropped == refused);

    // stop() adds the report to the full queue, then waits for the drain.
    std::future<bool> drained = std::async(std::launch::async, [&q] { return q.stop(std::chrono::seconds(10)); });
    const bool built = server_test::eventually([&] { return final_built.load(); });
    gate.release();  // before any assertion that can throw: stop() must be able to finish
    CHECK(built);
    REQUIRE(drained.wait_for(std::chrono::seconds(15)) == std::future_status::ready);
    CHECK(drained.get());

    // Everything accepted was written, in order, and the report came last.
    expected.push_back(test_drop_line(refused, true));
    CHECK(gate.lines() == expected);
    const LogQueueStats s = q.stats();
    CHECK(s.written == 5);
    CHECK(s.dropped == refused);
    CHECK(s.queued == 0);
}

TEST_CASE("log queue: a sink that throws loses only that line") {
    std::mutex mu;
    std::vector<std::string> got;  // guarded by mu
    const auto snapshot = [&mu, &got] {
        std::lock_guard<std::mutex> lock(mu);
        return got;
    };
    LogQueue q(
        [&mu, &got](const std::string& text) {
            if (text == "bad") throw std::runtime_error("sink failed");
            std::lock_guard<std::mutex> lock(mu);
            got.push_back(text);
        },
        16, test_drop_line);
    REQUIRE(q.push("one"));
    REQUIRE(q.push("bad"));
    REQUIRE(q.push("two"));
    // The line the sink threw on is counted as dropped, and the line behind
    // it still arrives.
    REQUIRE(server_test::eventually([&] {
        const LogQueueStats now_stats = q.stats();
        return now_stats.written == 2 && now_stats.dropped == 1;
    }));
    // So does a later one, and the drop is reported like any other.
    REQUIRE(q.push("three"));
    CHECK(server_test::eventually([&] {
        const std::vector<std::string> seen = snapshot();
        return q.stats().written == 3 && std::count(seen.begin(), seen.end(), "dropped 1 live") == 1;
    }));

    // stop() is not held up by the failure.
    const auto t0 = std::chrono::steady_clock::now();
    CHECK(q.stop(std::chrono::seconds(10)));
    const auto took = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0);
    CHECK_MESSAGE(took < std::chrono::milliseconds(5000), "stop() took " << took.count() << " ms");
    const LogQueueStats s = q.stats();
    CHECK(s.written == 3);
    CHECK(s.dropped == 1);
    CHECK(s.queued == 0);
    std::vector<std::string> delivered;
    int reports = 0;
    for (const auto& text : snapshot()) {
        if (is_drop_line(text)) {
            ++reports;
        } else {
            delivered.push_back(text);
        }
    }
    CHECK(delivered == std::vector<std::string>{"one", "two", "three"});
    CHECK(reports == 1);
}

TEST_CASE("log queue: without a sink every line is counted as dropped and stop() has nothing to wait for") {
    LogQueue q(LogQueue::Sink{}, 8, test_drop_line);
    CHECK_FALSE(q.push("lost"));
    CHECK_FALSE(q.push("lost too"));
    // True means that no logger thread is left and that stop() itself threw
    // nothing away; the lines push() refused are in the count.
    CHECK(q.stop(std::chrono::seconds(10)));
    const LogQueueStats s = q.stats();
    CHECK(s.written == 0);
    CHECK(s.dropped == 2);
    CHECK(s.queued == 0);
    CHECK(s.capacity == 8);
}

namespace {

// Puts one queue (capacity 2) through two rounds of drops with the sink
// gated, so that the logger thread's batches are known, then stops it and
// returns every line the sink received. Round 1 drops 2 lines, round 2 drops
// 3 more.
std::vector<std::string> two_rounds_of_drops(std::chrono::milliseconds report_interval) {
    SinkGate gate;
    gate.shut();
    LogQueue q(gate.sink(), 2, test_drop_line, report_interval);

    // Round 1: "a" is in the sink, "b" and "c" fill the queue, "d" and "e"
    // are dropped.
    REQUIRE(q.push("a"));
    REQUIRE(server_test::eventually([&] { return gate.waiting.load() == 1; }));
    REQUIRE(q.push("b"));
    REQUIRE(q.push("c"));
    CHECK_FALSE(q.push("d"));
    CHECK_FALSE(q.push("e"));
    gate.release();
    // The first drop is reported at once: the report is queued when the
    // batch in progress ("a") is done, behind "b" and "c". Wait until that
    // fourth sink call has returned.
    REQUIRE(server_test::eventually([&] { return gate.lines().size() == 4 && gate.inside.load() == 0; }));

    // Round 2: "f" is in the sink, "g" and "h" fill the queue, "i", "j" and
    // "k" are dropped.
    gate.shut();
    REQUIRE(q.push("f"));
    REQUIRE(server_test::eventually([&] { return gate.waiting.load() == 1; }));
    REQUIRE(q.push("g"));
    REQUIRE(q.push("h"));
    CHECK_FALSE(q.push("i"));
    CHECK_FALSE(q.push("j"));
    CHECK_FALSE(q.push("k"));
    gate.release();
    REQUIRE(server_test::eventually([&] { return q.stats().written == 6; }));
    // One more line. The logger thread decides about a report after each
    // batch and queues it before it takes the next one, so a report for
    // round 2 is ahead of "z" in the queue: once "z" is written, a second
    // live report is in the sink if there is ever going to be one.
    REQUIRE(q.push("z"));
    REQUIRE(server_test::eventually([&] { return q.stats().written == 7; }));

    CHECK(q.stop(std::chrono::seconds(10)));
    const LogQueueStats s = q.stats();
    CHECK(s.written == 7);
    CHECK(s.dropped == 5);
    return gate.lines();
}

}  // namespace

TEST_CASE("log queue: drop reports are rate limited and stop() reports what is left") {
    // An interval the test never reaches: after the first report no second
    // live one appears, however many more lines are dropped, and the final
    // report at stop() carries the total (5), of which 3 were unreported.
    const std::vector<std::string> got = two_rounds_of_drops(std::chrono::hours(1));
    const std::vector<std::string> expected{"a", "b", "c", "dropped 2 live", "f", "g", "h", "z", "dropped 5 final"};
    CHECK(got == expected);
}

TEST_CASE("log queue: with no report interval every round of drops is reported live") {
    // The same rounds with the limit off: the second round is reported live
    // (so the case above passes because of the interval, not by accident),
    // and stop() has nothing left to report.
    const std::vector<std::string> got = two_rounds_of_drops(std::chrono::milliseconds(0));
    const std::vector<std::string> expected{"a", "b", "c", "dropped 2 live", "f", "g", "h", "dropped 5 live", "z"};
    CHECK(got == expected);
}

TEST_CASE("auth: fixed-size SHA-256 constant-time token comparison (L-05)") {
    CHECK(constant_time_equals("", ""));
    CHECK(constant_time_equals("sonder-secret-token", "sonder-secret-token"));
    CHECK_FALSE(constant_time_equals("sonder-secret-token", "sonder-secret-tokeN"));
    CHECK_FALSE(constant_time_equals("short", "much-longer-secret-token"));
    CHECK_FALSE(constant_time_equals("prefix", "prefix-extended"));

    const auto digest = sha256_digest("bearer-token-value-123");
    CHECK(constant_time_equals_digest("bearer-token-value-123", digest));
    CHECK_FALSE(constant_time_equals_digest("bearer-token-value-124", digest));
    CHECK_FALSE(constant_time_equals_digest("", digest));
    CHECK_FALSE(constant_time_equals_digest("bearer-token-value-123-extra", digest));
}

TEST_CASE("openai: ingress JSON parser rejects high-node-count array bombs (M-17)") {
    std::string bomb = "{\"model\":\"m\",\"messages\":[";
    for (int i = 0; i < 70000; ++i) {
        if (i > 0) bomb.push_back(',');
        bomb.push_back('0');
    }
    bomb += "]}";
    const auto parsed = parse_chat_request(bomb);
    const auto* err = std::get_if<ApiError>(&parsed);
    REQUIRE(err != nullptr);
    CHECK(err->status == 400);
    CHECK(err->code == "invalid_json");
}

namespace {

class SyntheticGgufBuilder {
public:
    void kv_str(std::string_view key, std::string_view value) {
        append_str(kv_bytes_, key);
        append_u32(kv_bytes_, 8);
        append_str(kv_bytes_, value);
        ++kv_count_;
    }
    void kv_u32(std::string_view key, std::uint32_t value) {
        append_str(kv_bytes_, key);
        append_u32(kv_bytes_, 4);
        append_u32(kv_bytes_, value);
        ++kv_count_;
    }
    void kv_bool(std::string_view key, bool value) {
        append_str(kv_bytes_, key);
        append_u32(kv_bytes_, 7);
        kv_bytes_.push_back(value ? static_cast<char>(1) : static_cast<char>(0));
        ++kv_count_;
    }
    void kv_str_array(std::string_view key, const std::vector<std::string>& values) {
        append_str(kv_bytes_, key);
        append_u32(kv_bytes_, 9);
        append_u32(kv_bytes_, 8);
        append_u64(kv_bytes_, values.size());
        for (const std::string& item : values) {
            append_str(kv_bytes_, item);
        }
        ++kv_count_;
    }
    void kv_i32_array(std::string_view key, const std::vector<std::int32_t>& values) {
        append_str(kv_bytes_, key);
        append_u32(kv_bytes_, 9);
        append_u32(kv_bytes_, 5);
        append_u64(kv_bytes_, values.size());
        for (const std::int32_t item : values) {
            append_u32(kv_bytes_, static_cast<std::uint32_t>(item));
        }
        ++kv_count_;
    }
    void kv_f32_array(std::string_view key, const std::vector<float>& values) {
        append_str(kv_bytes_, key);
        append_u32(kv_bytes_, 9);
        append_u32(kv_bytes_, 6);
        append_u64(kv_bytes_, values.size());
        for (const float item : values) {
            std::uint32_t bits = 0;
            std::memcpy(&bits, &item, sizeof(bits));
            append_u32(kv_bytes_, bits);
        }
        ++kv_count_;
    }
    void tensor(std::string_view name, const std::vector<std::uint64_t>& dims, std::uint32_t ggml_type) {
        append_str(tensor_bytes_, name);
        append_u32(tensor_bytes_, static_cast<std::uint32_t>(dims.size()));
        for (const std::uint64_t dim : dims) {
            append_u64(tensor_bytes_, dim);
        }
        append_u32(tensor_bytes_, ggml_type);
        append_u64(tensor_bytes_, 0);
        ++tensor_count_;
    }
    std::string finish(std::string_view trailing_payload = {}) const {
        std::string out = "GGUF";
        append_u32(out, 3);
        append_u64(out, tensor_count_);
        append_u64(out, kv_count_);
        out.append(kv_bytes_);
        out.append(tensor_bytes_);
        out.append(trailing_payload);
        return out;
    }

private:
    static void append_u32(std::string& dst, std::uint32_t v) {
        for (unsigned shift = 0; shift < 32; shift += 8) {
            dst.push_back(static_cast<char>((v >> shift) & 0xFFu));
        }
    }
    static void append_u64(std::string& dst, std::uint64_t v) {
        for (unsigned shift = 0; shift < 64; shift += 8) {
            dst.push_back(static_cast<char>((v >> shift) & 0xFFu));
        }
    }
    static void append_str(std::string& dst, std::string_view s) {
        append_u64(dst, s.size());
        dst.append(s);
    }

    std::string kv_bytes_;
    std::string tensor_bytes_;
    std::uint64_t kv_count_ = 0;
    std::uint64_t tensor_count_ = 0;
};

struct TempGgufFile {
    std::filesystem::path path;

    explicit TempGgufFile(const std::string& content)
        : path(std::filesystem::temp_directory_path() / (make_id("sonder-gguf-id") + ".gguf")) {
        write(content);
    }
    ~TempGgufFile() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
    TempGgufFile(const TempGgufFile&) = delete;
    TempGgufFile& operator=(const TempGgufFile&) = delete;

    void write(const std::string& content) const {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        REQUIRE(out.good());
        out.write(content.data(), static_cast<std::streamsize>(content.size()));
        REQUIRE(out.good());
    }
    std::string path_string() const { return path_to_utf8(path); }
};

struct TempGgufDir {
    std::filesystem::path dir;

    TempGgufDir() : dir(std::filesystem::temp_directory_path() / make_id("sonder-gguf-dir")) {
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        REQUIRE_FALSE(ec);
    }
    ~TempGgufDir() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
    TempGgufDir(const TempGgufDir&) = delete;
    TempGgufDir& operator=(const TempGgufDir&) = delete;

    std::string write_file(std::string_view utf8_filename, const std::string& content) const {
        const std::filesystem::path file_path = dir / path_from_utf8(utf8_filename);
        std::ofstream out(file_path, std::ios::binary | std::ios::trunc);
        REQUIRE(out.good());
        out.write(content.data(), static_cast<std::streamsize>(content.size()));
        REQUIRE(out.good());
        return path_to_utf8(file_path);
    }
    std::string dir_string() const { return path_to_utf8(dir); }
};

class StubLlamaCppBackendModel final : public BackendModel {
public:
    explicit StubLlamaCppBackendModel(ModelDescriptor descriptor) : descriptor_(std::move(descriptor)) {}
    [[nodiscard]] const ModelDescriptor& descriptor() const override { return descriptor_; }
    Result<GenerateStats> generate(const GenerateRequest& request, const CancellationToken& cancel,
                                   const TokenCallback& on_chunk) override {
        (void)request;
        (void)cancel;
        (void)on_chunk;
        return Status(ErrorCode::unsupported, "stub backend model");
    }

private:
    ModelDescriptor descriptor_;
};

std::string build_complete_synthetic_gguf(const std::vector<std::string>& tokens, std::string_view chat_template,
                                          std::string_view payload, bool reverse_tokenizer_order = false) {
    SyntheticGgufBuilder b;
    b.kv_str("general.architecture", "llama");
    b.kv_u32("llama.block_count", 2);
    b.kv_u32("llama.context_length", 8192);
    b.kv_u32("general.file_type", 15);  // Q4_K_M
    if (!reverse_tokenizer_order) {
        b.kv_str("tokenizer.ggml.model", "llama");
        b.kv_str("tokenizer.ggml.pre", "default");
        b.kv_str_array("tokenizer.ggml.tokens", tokens);
        b.kv_str_array("tokenizer.ggml.merges", {"h e", "he llo"});
        b.kv_f32_array("tokenizer.ggml.scores", {0.0f, -1.0f, -2.0f, 0.0f});
        b.kv_i32_array("tokenizer.ggml.token_type", {3, 1, 1, 3});
        b.kv_u32("tokenizer.ggml.bos_token_id", 0);
        b.kv_u32("tokenizer.ggml.eos_token_id", 3);
        b.kv_bool("tokenizer.ggml.add_bos_token", true);
    } else {
        b.kv_bool("tokenizer.ggml.add_bos_token", true);
        b.kv_u32("tokenizer.ggml.eos_token_id", 3);
        b.kv_u32("tokenizer.ggml.bos_token_id", 0);
        b.kv_i32_array("tokenizer.ggml.token_type", {3, 1, 1, 3});
        b.kv_f32_array("tokenizer.ggml.scores", {0.0f, -1.0f, -2.0f, 0.0f});
        b.kv_str_array("tokenizer.ggml.merges", {"h e", "he llo"});
        b.kv_str_array("tokenizer.ggml.tokens", tokens);
        b.kv_str("tokenizer.ggml.pre", "default");
        b.kv_str("tokenizer.ggml.model", "llama");
    }
    if (!chat_template.empty()) {
        b.kv_str("tokenizer.chat_template", chat_template);
    }
    b.tensor("blk.0.attn_q.weight", {64, 64}, 12);  // Q4_K
    return b.finish(payload);
}

}  // namespace

TEST_CASE("identity: llamacpp GGUF produces all nine keys with real SHA-256 digests and cache invalidation") {
    const std::string chat_template = "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}";
    const std::vector<std::string> tokens_a = {"<s>", "hello", "world", "</s>"};
    const std::string bytes_a = build_complete_synthetic_gguf(tokens_a, chat_template, "synthetic-weights-v1");
    TempGgufFile file(bytes_a);

    const IdentityResult id =
        gguf_backend_identity("llamacpp", "tiny-llama", file.path_string(), 4096, std::string("llama.cpp b11195"));
    REQUIRE_MESSAGE(id.backend_identity.is_object(), id.reason.value_or(""));
    CHECK_FALSE(id.reason.has_value());
    const auto& o = id.backend_identity.as_object();
    CHECK(o.size() == 9);
    for (const char* key : {"backend", "model", "model_digest", "quantization", "backend_version", "tokenizer_digest",
                            "template_digest", "context_tokens", "hardware"}) {
        CHECK_MESSAGE(o.contains(key), key);
    }
    CHECK(o.find("backend")->as_string() == "llamacpp");
    CHECK(o.find("model")->as_string() == "tiny-llama");
    CHECK(o.find("model_digest")->as_string() == sha256_hex(bytes_a));
    CHECK(o.find("quantization")->as_string() == "Q4_K_M");
    CHECK(o.find("backend_version")->as_string() == "llama.cpp b11195");
    CHECK(o.find("template_digest")->as_string() == sha256_hex(chat_template));
    const std::string tok_digest_a = o.find("tokenizer_digest")->as_string();
    CHECK(tok_digest_a.size() == 64);
    CHECK(tok_digest_a.find_first_not_of("0123456789abcdef") == std::string::npos);
    CHECK(o.find("context_tokens")->as_int() == 4096);
    CHECK_FALSE(o.find("hardware")->as_string().empty());

    // Deterministic across repeated calls (cache hit).
    const IdentityResult id_again =
        gguf_backend_identity("llamacpp", "tiny-llama", file.path_string(), 4096, std::string("llama.cpp b11195"));
    REQUIRE(id_again.backend_identity.is_object());
    CHECK(id_again.backend_identity.dump() == id.backend_identity.dump());

    // Zero runtime context falls back to <arch>.context_length from the GGUF.
    const IdentityResult id_train_ctx =
        gguf_backend_identity("llamacpp", "tiny-llama", file.path_string(), 0, std::string("llama.cpp b11195"));
    REQUIRE(id_train_ctx.backend_identity.is_object());
    CHECK(id_train_ctx.backend_identity.find("context_tokens")->as_int() == 8192);

    // backend_identity resolves GGUF path from either model_id or descriptor->name.
    ModelDescriptor desc;
    desc.name = "tiny-llama.gguf";
    desc.backend = "llamacpp";
    desc.format = "gguf";
    desc.context_length = 4096;
    const IdentityResult via_model_id =
        backend_identity("llamacpp", file.path_string(), &desc, std::string("llama.cpp b11195"));
    REQUIRE_MESSAGE(via_model_id.backend_identity.is_object(), via_model_id.reason.value_or(""));
    CHECK(via_model_id.backend_identity.find("model_digest")->as_string() == sha256_hex(bytes_a));
    CHECK(via_model_id.backend_identity.find("tokenizer_digest")->as_string() == tok_digest_a);

    desc.name = file.path_string();
    const IdentityResult via_desc_name =
        backend_identity("llamacpp", "served-alias", &desc, std::string("llama.cpp b11195"));
    REQUIRE_MESSAGE(via_desc_name.backend_identity.is_object(), via_desc_name.reason.value_or(""));
    CHECK(via_desc_name.backend_identity.find("model")->as_string() == "served-alias");
    CHECK(via_desc_name.backend_identity.find("model_digest")->as_string() == sha256_hex(bytes_a));

    // Tokenizer digest is canonical across KV order and sensitive to vocab elements.
    const std::string bytes_reordered =
        build_complete_synthetic_gguf(tokens_a, chat_template, "synthetic-weights-v1", true);
    const auto parsed_reordered = parse_gguf_model_info(bytes_reordered);
    REQUIRE(parsed_reordered.ok());
    CHECK(parsed_reordered.value().tokenizer_digest == tok_digest_a);
    CHECK(parsed_reordered.value().template_digest == sha256_hex(chat_template));
    CHECK(parsed_reordered.value().training_context_length == 8192);
    for (const auto& [meta_k, meta_v] : parsed_reordered.value().metadata) {
        (void)meta_v;
        CHECK(meta_k != "tokenizer.ggml.token_type");
    }

    const std::string bytes_diff_vocab =
        build_complete_synthetic_gguf({"<s>", "hello", "sonder", "</s>"}, chat_template, "synthetic-weights-v1");
    const auto parsed_diff_vocab = parse_gguf_model_info(bytes_diff_vocab);
    REQUIRE(parsed_diff_vocab.ok());
    CHECK(parsed_diff_vocab.value().tokenizer_digest.size() == 64);
    CHECK(parsed_diff_vocab.value().tokenizer_digest != tok_digest_a);

    // Cache invalidation on size change.
    const std::string bytes_b =
        build_complete_synthetic_gguf(tokens_a, chat_template, "synthetic-weights-v2-extended");
    REQUIRE(bytes_b.size() != bytes_a.size());
    file.write(bytes_b);
    const IdentityResult id_b =
        gguf_backend_identity("llamacpp", "tiny-llama", file.path_string(), 4096, std::string("llama.cpp b11195"));
    REQUIRE(id_b.backend_identity.is_object());
    CHECK(id_b.backend_identity.find("model_digest")->as_string() == sha256_hex(bytes_b));
    CHECK(id_b.backend_identity.find("model_digest")->as_string() != sha256_hex(bytes_a));

    // Cache invalidation on same-size content rewrite with updated mtime.
    const std::string bytes_c =
        build_complete_synthetic_gguf(tokens_a, chat_template, "synthetic-weights-v3-extended");
    REQUIRE(bytes_c.size() == bytes_b.size());
    std::error_code ec;
    const auto prev_mtime = std::filesystem::last_write_time(file.path, ec);
    REQUIRE_FALSE(ec);
    file.write(bytes_c);
    std::filesystem::last_write_time(file.path, prev_mtime + std::chrono::seconds(5), ec);
    REQUIRE_FALSE(ec);
    const IdentityResult id_c =
        gguf_backend_identity("llamacpp", "tiny-llama", file.path_string(), 4096, std::string("llama.cpp b11195"));
    REQUIRE(id_c.backend_identity.is_object());
    CHECK(id_c.backend_identity.find("model_digest")->as_string() == sha256_hex(bytes_c));
    CHECK(id_c.backend_identity.find("model_digest")->as_string() != sha256_hex(bytes_b));
}

TEST_CASE("identity: llamacpp GGUF missing chat template or tokenizer honestly returns null") {
    // Missing tokenizer.chat_template must never fabricate template_digest.
    const std::string no_template = build_complete_synthetic_gguf({"<s>", "hi", "there", "</s>"}, "", "payload");
    TempGgufFile file_no_tpl(no_template);
    const auto info_no_tpl = read_gguf_model_info(file_no_tpl.path_string());
    REQUIRE(info_no_tpl.ok());
    CHECK(info_no_tpl.value().tokenizer_digest.size() == 64);
    CHECK(info_no_tpl.value().template_digest.empty());

    const IdentityResult res_no_tpl =
        gguf_backend_identity("llamacpp", "no-tpl", file_no_tpl.path_string(), 4096, std::string("llama.cpp"));
    CHECK(res_no_tpl.backend_identity.is_null());
    REQUIRE(res_no_tpl.reason.has_value());
    CHECK(res_no_tpl.reason->find("tokenizer.chat_template missing in GGUF") != std::string::npos);

    // Missing all tokenizer.ggml.* metadata must never fabricate tokenizer_digest.
    SyntheticGgufBuilder b;
    b.kv_str("general.architecture", "llama");
    b.kv_u32("llama.block_count", 1);
    b.kv_u32("llama.context_length", 4096);
    b.kv_u32("general.file_type", 7);  // Q8_0
    b.kv_str("tokenizer.chat_template", "{{ prompt }}");
    b.tensor("blk.0.attn_q.weight", {32, 32}, 8);
    TempGgufFile file_no_tok(b.finish("payload"));
    const auto info_no_tok = read_gguf_model_info(file_no_tok.path_string());
    REQUIRE(info_no_tok.ok());
    CHECK(info_no_tok.value().tokenizer_digest.empty());
    CHECK(info_no_tok.value().template_digest == sha256_hex("{{ prompt }}"));

    const IdentityResult res_no_tok =
        gguf_backend_identity("llamacpp", "no-tok", file_no_tok.path_string(), 4096, std::string("llama.cpp"));
    CHECK(res_no_tok.backend_identity.is_null());
    REQUIRE(res_no_tok.reason.has_value());
    CHECK(res_no_tok.reason->find("tokenizer") != std::string::npos);

    // Lazy residency (null descriptor) reports an honest null reason.
    const IdentityResult lazy = backend_identity("llamacpp", "unloaded.gguf", nullptr, std::nullopt);
    CHECK(lazy.backend_identity.is_null());
    REQUIRE(lazy.reason.has_value());
    CHECK(lazy.reason->find("lazy") != std::string::npos);
}

TEST_CASE("identity: llamacpp missing or non-regular GGUF path returns null with clear reason") {
    const std::string missing_path =
        path_to_utf8(std::filesystem::temp_directory_path() / (make_id("sonder-missing-gguf") + ".gguf"));
    const IdentityResult missing_res =
        gguf_backend_identity("llamacpp", "missing", missing_path, 4096, std::string("llama.cpp b11195"));
    CHECK(missing_res.backend_identity.is_null());
    REQUIRE(missing_res.reason.has_value());
    CHECK_FALSE(missing_res.reason->empty());

    std::string hex;
    std::string err;
    CHECK_FALSE(compute_gguf_file_sha256(missing_path, hex, err));
    CHECK(hex.empty());
    CHECK_FALSE(err.empty());

    const IdentityResult empty_res =
        gguf_backend_identity("llamacpp", "empty", "", 4096, std::string("llama.cpp b11195"));
    CHECK(empty_res.backend_identity.is_null());
    REQUIRE(empty_res.reason.has_value());
    CHECK_FALSE(compute_gguf_file_sha256("", hex, err));
    CHECK_FALSE(err.empty());

    const std::string dir_path = path_to_utf8(std::filesystem::temp_directory_path());
    const IdentityResult dir_res =
        gguf_backend_identity("llamacpp", "dir", dir_path, 4096, std::string("llama.cpp b11195"));
    CHECK(dir_res.backend_identity.is_null());
    REQUIRE(dir_res.reason.has_value());
    CHECK(dir_res.reason->find("regular") != std::string::npos);
    CHECK_FALSE(compute_gguf_file_sha256(dir_path, hex, err));
    CHECK(err.find("regular") != std::string::npos);
}

TEST_CASE("gguf header: quantization mapping, dominant tensor fallback and multi-chunk file hashing") {
    // Without general.file_type, quantization falls back to the largest-footprint tensor type.
    SyntheticGgufBuilder fallback_builder;
    fallback_builder.kv_str("general.architecture", "llama");
    fallback_builder.kv_u32("llama.block_count", 1);
    fallback_builder.tensor("blk.0.attn_norm.weight", {64}, 0);         // F32: 256 B
    fallback_builder.tensor("blk.0.ffn_gate.weight", {128, 32}, 142);   // PQ2_0: 32 * 34 = 1088 B
    const auto fallback_info = parse_gguf_model_info(fallback_builder.finish());
    REQUIRE(fallback_info.ok());
    CHECK(fallback_info.value().quantization == "PQ2_0");

    // Explicit general.file_type takes precedence, including 0 (F32) and ternary/1-bit values.
    const std::vector<std::pair<std::uint32_t, std::string>> ftypes = {
        {0, "F32"}, {1, "F16"}, {15, "Q4_K_M"}, {25, "IQ4_NL"}, {36, "TQ1_0"}, {37, "TQ2_0"}, {40, "Q1_0"},
    };
    for (const auto& [ftype, expected_name] : ftypes) {
        CAPTURE(ftype);
        SyntheticGgufBuilder b;
        b.kv_str("general.architecture", "llama");
        b.kv_u32("llama.block_count", 1);
        b.kv_u32("general.file_type", ftype);
        b.tensor("blk.0.attn_q.weight", {32, 32}, 8);  // Q8_0 tensor overridden by general.file_type
        const auto info = parse_gguf_model_info(b.finish());
        REQUIRE(info.ok());
        CHECK(info.value().quantization == expected_name);
    }

    // Streaming file SHA-256 across multiple 64 KiB chunks matches in-memory SHA-256 exactly.
    std::string big_payload(150000, '\0');
    for (std::size_t idx = 0; idx < big_payload.size(); ++idx) {
        big_payload[idx] = static_cast<char>((idx * 37u + 13u) & 0xFFu);
    }
    TempGgufFile big_file(big_payload);
    std::string streamed_hex;
    std::string hash_err;
    REQUIRE(compute_gguf_file_sha256(big_file.path_string(), streamed_hex, hash_err));
    CHECK(hash_err.empty());
    CHECK(streamed_hex == sha256_hex(big_payload));
}

TEST_CASE("identity: llamacpp GGUF rejects missing or empty backend version honestly") {
    const std::string bytes =
        build_complete_synthetic_gguf({"<s>", "hello", "world", "</s>"}, "{{ prompt }}", "ver-check");
    TempGgufFile file(bytes);

    const IdentityResult null_ver =
        gguf_backend_identity("llamacpp", "tiny-llama", file.path_string(), 4096, std::nullopt);
    CHECK(null_ver.backend_identity.is_null());
    REQUIRE(null_ver.reason.has_value());
    CHECK(null_ver.reason->find("backend version") != std::string::npos);

    const IdentityResult empty_ver =
        gguf_backend_identity("llamacpp", "tiny-llama", file.path_string(), 4096, std::string(""));
    CHECK(empty_ver.backend_identity.is_null());
    REQUIRE(empty_ver.reason.has_value());
    CHECK(empty_ver.reason->find("backend version") != std::string::npos);

    // Caller-supplied cached GPU inventory is formatted into `hardware`.
    GpuDeviceInfo fake_gpu;
    fake_gpu.id = "gpu:0";
    fake_gpu.name = "Synthetic Accelerator";
    fake_gpu.dedicated_total = MemoryReading::known(16384ull << 20);
    const std::vector<GpuDeviceInfo> gpus{fake_gpu};
    const IdentityResult with_gpu =
        gguf_backend_identity("llamacpp", "tiny-llama", file.path_string(), 4096, std::string("llama.cpp b11195"),
                              &gpus);
    REQUIRE_MESSAGE(with_gpu.backend_identity.is_object(), with_gpu.reason.value_or(""));
    const std::string hw = with_gpu.backend_identity.find("hardware")->as_string();
    CHECK(hw.find("gpu:0 Synthetic Accelerator (16384 MiB)") != std::string::npos);
}

TEST_CASE("identity: build_identity_body resolves llamacpp GGUF via model_dirs and profile bindings") {
    TempGgufDir models_dir;
    const std::string chat_template = "{% for m in messages %}{{ m.content }}{% endfor %}";
    const std::string dir_bytes =
        build_complete_synthetic_gguf({"<s>", "dir", "model", "</s>"}, chat_template, "dir-payload");
    const std::string profile_bytes =
        build_complete_synthetic_gguf({"<s>", "profile", "model", "</s>"}, chat_template, "profile-payload-v2");
    (void)models_dir.write_file("dir-model.gguf", dir_bytes);
    const std::string profile_full_path = models_dir.write_file("profile-model.gguf", profile_bytes);

    auto residency = std::make_shared<ModelResidency>(
        ResidencyConfig{},
        [](const std::string& id) -> Result<std::shared_ptr<Model>> {
            ModelDescriptor d;
            d.backend = "llamacpp";
            d.format = "gguf";
            d.context_length = 4096;
            // Match LlamaCppCoreBackend::load_model(), which stores only the filename in descriptor().name.
            if (id == "dir-model.gguf") {
                d.name = "dir-model.gguf";
            } else if (id == "profile-alias") {
                d.name = "profile-model.gguf";
            } else {
                d.name = "dir-model.gguf";
            }
            auto impl = std::make_shared<StubLlamaCppBackendModel>(std::move(d));
            return std::make_shared<Model>("inst-" + id, "llamacpp", "cpu:0", std::move(impl));
        },
        [](Eviction&) {});

    REQUIRE(residency->add("dir-model.gguf", "llamacpp", true));
    REQUIRE(residency->add("profile-alias", "llamacpp", false));
    REQUIRE(residency->add("stale-alias", "llamacpp", false));

    auto pin_dir = residency->acquire("dir-model.gguf");
    REQUIRE(pin_dir.ok());
    auto pin_profile = residency->acquire("profile-alias");
    REQUIRE(pin_profile.ok());
    auto pin_stale = residency->acquire("stale-alias");
    REQUIRE(pin_stale.ok());

    server::ServerOptions opts;
    opts.backend.backend = "llamacpp";
    opts.backend.model_dirs = {models_dir.dir_string()};

    server::ModelProfileBinding profile_binding;
    profile_binding.model = "profile-alias";
    profile_binding.load_name = profile_full_path;
    opts.profile_bindings.push_back(std::move(profile_binding));

    server::ModelProfileBinding stale_binding;
    stale_binding.model = "stale-alias";
    stale_binding.load_name =
        path_to_utf8(std::filesystem::temp_directory_path() / (make_id("sonder-absent") + ".gguf"));
    opts.profile_bindings.push_back(std::move(stale_binding));

    // Case 1: basename served_id resolved via opts.backend.model_dirs (NOT in CWD).
    const json::Object dir_body =
        build_identity_body(opts, *residency, "dir-model.gguf", false, std::string("llama.cpp b11195"));
    const json::Value* dir_id = dir_body.find("backend_identity");
    REQUIRE(dir_id != nullptr);
    REQUIRE(dir_id->is_object());
    CHECK(dir_body.find("reason")->is_null());
    CHECK(dir_id->find("model")->as_string() == "dir-model.gguf");
    CHECK(dir_id->find("model_digest")->as_string() == sha256_hex(dir_bytes));
    CHECK(dir_id->find("template_digest")->as_string() == sha256_hex(chat_template));

    // Case 2: profile alias resolved via opts.profile_bindings[i].load_name.
    const json::Object profile_body =
        build_identity_body(opts, *residency, "profile-alias", false, std::string("llama.cpp b11195"));
    const json::Value* profile_id = profile_body.find("backend_identity");
    REQUIRE(profile_id != nullptr);
    REQUIRE(profile_id->is_object());
    CHECK(profile_body.find("reason")->is_null());
    CHECK(profile_id->find("model")->as_string() == "profile-alias");
    CHECK(profile_id->find("model_digest")->as_string() == sha256_hex(profile_bytes));

    // Case 3: missing profile load_name must NOT fall back to descriptor->name in model_dirs or CWD.
    const json::Object stale_body =
        build_identity_body(opts, *residency, "stale-alias", false, std::string("llama.cpp b11195"));
    const json::Value* stale_id = stale_body.find("backend_identity");
    REQUIRE(stale_id != nullptr);
    CHECK(stale_id->is_null());
    REQUIRE(stale_body.find("reason") != nullptr);
    CHECK(stale_body.find("reason")->is_string());
    CHECK_FALSE(stale_body.find("reason")->as_string().empty());
}

TEST_CASE("identity: llamacpp GGUF handles non-ASCII UTF-8 filenames cleanly") {
    TempGgufDir utf8_dir;
    const std::string utf8_name = "sonder-caf\xC3\xA9-\xE6\xA8\xA1\xE5\x9E\x8B.gguf";
    const std::string chat_template = "{% for m in messages %}{{ m.content }}{% endfor %}";
    std::vector<std::string> vocab;
    vocab.reserve(4);
    vocab.emplace_back("<s>");
    vocab.emplace_back("utf8");
    vocab.emplace_back("path");
    vocab.emplace_back("</s>");
    const std::string bytes = build_complete_synthetic_gguf(vocab, chat_template, "utf8-payload");
    const std::string utf8_path = utf8_dir.write_file(utf8_name, bytes);

    const auto parsed = read_gguf_model_info(utf8_path);
    REQUIRE_MESSAGE(parsed.ok(), parsed.status().message());
    CHECK(parsed.value().template_digest == sha256_hex(chat_template));
    CHECK(parsed.value().tokenizer_digest.size() == 64);

    std::string hex;
    std::string err;
    REQUIRE_MESSAGE(compute_gguf_file_sha256(utf8_path, hex, err), err);
    CHECK(hex == sha256_hex(bytes));

    // Passing empty model_id also exercises UTF-8 filename extraction without ANSI narrowing.
    const IdentityResult id =
        gguf_backend_identity("llamacpp", "", utf8_path, 4096, std::string("llama.cpp b11195"));
    REQUIRE_MESSAGE(id.backend_identity.is_object(), id.reason.value_or(""));
    CHECK(id.backend_identity.find("model")->as_string() == utf8_name);
    CHECK(id.backend_identity.find("model_digest")->as_string() == sha256_hex(bytes));
    CHECK(id.backend_identity.find("template_digest")->as_string() == sha256_hex(chat_template));
    CHECK(id.backend_identity.find("tokenizer_digest")->as_string() == parsed.value().tokenizer_digest);
}

TEST_CASE("tool_call_parser: incremental byte-by-byte XML and fenced blocks, fallback, and GBNF") {
    // 1. Byte-by-byte feed across <tool_call> and </tool_call> never leaks markup into visible_text.
    {
        const std::string raw =
            "Before <tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"NYC\"}}</tool_call> after";
        ToolCallStreamParser parser("call_t_");
        std::string visible;
        std::vector<ParsedToolEvent> events;
        for (const char ch : raw) {
            const auto out = parser.feed(std::string_view(&ch, 1));
            visible += out.visible_text;
            for (const auto& ev : out.tool_calls) events.push_back(ev);
        }
        const auto tail = parser.flush();
        visible += tail.visible_text;
        for (const auto& ev : tail.tool_calls) events.push_back(ev);

        CHECK(visible == "Before  after");
        REQUIRE(events.size() == 1u);
        CHECK(events[0].index == 0u);
        CHECK(events[0].id == "call_t_0");
        CHECK(events[0].name == "get_weather");
        CHECK(events[0].arguments_json == R"({"city":"NYC"})");
    }

    // 2. Fenced ```tool_call blocks + multiple sequential calls
    {
        const std::string raw =
            "```tool_call\n{\"name\":\"a\",\"arguments\":{\"k\":1}}\n```\n"
            "<tool_call>{\"name\":\"b\",\"arguments\":{\"k\":2}}</tool_call>";
        const auto ext = extract_tool_calls(raw, "c_");
        REQUIRE(ext.tool_calls.size() == 2u);
        CHECK(ext.tool_calls[0].name == "a");
        CHECK(ext.tool_calls[0].id == "c_0");
        CHECK(ext.tool_calls[1].name == "b");
        CHECK(ext.tool_calls[1].id == "c_1");
        CHECK(ext.visible_text.find("tool_call") == std::string::npos);
    }

    // 3. Invalid JSON inside <tool_call> falls back to visible text safely (never drops output).
    {
        const auto ext = extract_tool_calls("<tool_call>not json</tool_call>");
        CHECK(ext.tool_calls.empty());
        CHECK(ext.visible_text == "<tool_call>not json</tool_call>");
    }

    // 4. build_tool_call_gbnf for required and named function
    {
        const std::vector<ToolDefinition> tools = {
            {"alpha", "desc a", R"({"type":"object","properties":{"n":{"type":"integer"}},"required":["n"],"additionalProperties":false})"},
            {"beta", "desc b", R"({"type":"object","properties":{"s":{"type":"string"}},"additionalProperties":false})"},
        };
        const auto g_req = build_tool_call_gbnf(tools, ToolChoice{ToolChoiceMode::required, ""});
        REQUIRE_MESSAGE(g_req.ok(), g_req.status().message());
        CHECK(g_req.value().find("<tool_call>") != std::string::npos);
        CHECK(g_req.value().find("alpha") != std::string::npos);
        CHECK(g_req.value().find("beta") != std::string::npos);

        const auto g_fn = build_tool_call_gbnf(tools, ToolChoice{ToolChoiceMode::function, "beta"});
        REQUIRE_MESSAGE(g_fn.ok(), g_fn.status().message());
        CHECK(g_fn.value().find("beta") != std::string::npos);
        CHECK(g_fn.value().find("alpha") == std::string::npos);
    }
}

TEST_CASE("multimodal base64: strict RFC 4648 decode, size limit, and SSRF URI rejection") {
    const std::vector<std::uint8_t> raw = {0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A};
    const std::string b64 = encode_base64(raw);
    const auto uri_ok = parse_data_image_uri("data:image/png;base64," + b64, "url");
    REQUIRE(std::holds_alternative<MediaContent>(uri_ok));
    CHECK(std::get<MediaContent>(uri_ok).mime_type == "image/png");
    CHECK(std::get<MediaContent>(uri_ok).bytes == raw);

    // Enforces max decoded size cap
    const auto too_big = decode_strict_base64(b64, 4, "img");
    REQUIRE(std::holds_alternative<ApiError>(too_big));
    CHECK(std::get<ApiError>(too_big).code == "invalid_request");

    // Rejects non-canonical padding bits and whitespace
    CHECK(std::holds_alternative<ApiError>(decode_strict_base64("AB==", 16, "img")));
    CHECK(std::holds_alternative<ApiError>(decode_strict_base64("AA == ", 16, "img")));

    // Rejects remote & file URLs strictly
    for (const char* url : {"http://example.com/a.png", "https://example.com/a.png", "file:///etc/passwd",
                            "data:text/plain;base64,SGVsbG8="}) {
        CAPTURE(url);
        const auto res = parse_data_image_uri(url, "url");
        REQUIRE(std::holds_alternative<ApiError>(res));
        CHECK(std::get<ApiError>(res).status == 400);
        CHECK(std::get<ApiError>(res).code == "invalid_request");
    }
}

TEST_CASE("responses_handler: LRU history store eviction and request parsing") {
    ResponseHistoryStore store(3);
    store.put({"r1", "sk1", "m", {{"user", "1"}}});
    store.put({"r2", "sk2", "m", {{"user", "2"}}});
    store.put({"r3", "sk3", "m", {{"user", "3"}}});
    CHECK(store.size() == 3u);
    // Touch r1 so r2 becomes LRU victim.
    REQUIRE(store.get("r1").has_value());
    store.put({"r4", "sk4", "m", {{"user", "4"}}});
    CHECK(store.size() == 3u);
    CHECK(store.get("r1").has_value());
    CHECK_FALSE(store.get("r2").has_value());
    CHECK(store.get("r3").has_value());
    CHECK(store.get("r4").has_value());

    // Valid responses request parsing (flat tool + text.format + reasoning + input array)
    const auto parsed = parse_responses_request(
        R"({"model":"m","instructions":"sys","previous_response_id":"resp_1",
            "input":[{"role":"user","content":[{"type":"input_text","text":"hi"}]}],
            "tools":[{"type":"function","name":"fn1","parameters":{"type":"object"}}],
            "tool_choice":{"type":"function","name":"fn1"},
            "text":{"format":{"type":"json_object"}},
            "reasoning":{"effort":"medium"},
            "max_output_tokens":32,"temperature":0.2,"stream":true})");
    REQUIRE(std::holds_alternative<ResponsesJob>(parsed));
    const auto& job = std::get<ResponsesJob>(parsed);
    CHECK(job.model == "m");
    CHECK(job.instructions == std::optional<std::string>("sys"));
    CHECK(job.previous_response_id == std::optional<std::string>("resp_1"));
    REQUIRE(job.tools.size() == 1u);
    CHECK(job.tools[0].name == "fn1");
    REQUIRE(job.tool_choice.has_value());
    CHECK(job.tool_choice->mode == ToolChoiceMode::function);
    CHECK(job.tool_choice->function_name == "fn1");
    CHECK(job.response_format_type == std::optional<std::string>("json_object"));
    CHECK(job.sampling.max_tokens == 32);
    CHECK(job.thinking.reasoning_effort == std::optional<std::string>("medium"));
    CHECK(job.stream);

    // SamplingConfig validation for logprobs / top_logprobs
    SamplingConfig sc;
    sc.logprobs = false;
    sc.top_logprobs = 2;
    CHECK_FALSE(validate(sc).ok());
    sc.logprobs = true;
    sc.top_logprobs = 20;
    CHECK(validate(sc).ok());
    sc.top_logprobs = 21;
    CHECK_FALSE(validate(sc).ok());
}

TEST_CASE("security hardening: tool_call_parser embedded close tag, gbnf regex/sibling/DAG guards, history byte cap") {
    // 1. Embedded </tool_call> inside JSON string literal must not prematurely close the block.
    {
        const std::string raw =
            R"(<tool_call>{"name":"write_doc","arguments":{"text":"literal </tool_call> marker"}}</tool_call> done)";
        const auto ext = extract_tool_calls(raw, "c_");
        REQUIRE(ext.tool_calls.size() == 1u);
        CHECK(ext.tool_calls[0].name == "write_doc");
        auto args = json::parse(ext.tool_calls[0].arguments_json);
        REQUIRE(args.ok());
        CHECK(args.value().find("text")->as_string() == "literal </tool_call> marker");
        CHECK(ext.visible_text == " done");
    }

    // 2. json_schema_gbnf rejects nested unbounded quantifiers, explosive nested repeats, and sibling constraints.
    {
        auto p1 = json::parse(R"({"type":"string","pattern":"^(a+)+$"})");
        REQUIRE(p1.ok());
        CHECK_FALSE(json_schema_to_gbnf(p1.value()).ok());

        auto p2 = json::parse(R"({"type":"string","pattern":"^((a{10}){10}){10}$"})");
        REQUIRE(p2.ok());
        CHECK_FALSE(json_schema_to_gbnf(p2.value()).ok());

        // Top-level anchored alternation compiles cleanly.
        auto p3 = json::parse(R"({"type":"string","pattern":"^(foo|bar)$"})");
        REQUIRE(p3.ok());
        CHECK(json_schema_to_gbnf(p3.value()).ok());

        // Sibling constraint next to $ref fails closed; annotation keywords remain allowed.
        auto p4 = json::parse(R"({"$defs":{"s":{"type":"string"}},"$ref":"#/$defs/s","minLength":3})");
        REQUIRE(p4.ok());
        CHECK_FALSE(json_schema_to_gbnf(p4.value()).ok());

        auto p5 = json::parse(R"({"$defs":{"s":{"type":"string"}},"$ref":"#/$defs/s","description":"ok","deprecated":true})");
        REQUIRE(p5.ok());
        CHECK(json_schema_to_gbnf(p5.value()).ok());

        // Deep shared-$defs DAG in oneOf terminates quickly via memoization instead of exponential walk.
        auto dag = json::parse(R"({
            "$defs": {
                "d0": {"const": "x"},
                "d1": {"anyOf": [{"$ref":"#/$defs/d0"}, {"$ref":"#/$defs/d0"}]},
                "d2": {"anyOf": [{"$ref":"#/$defs/d1"}, {"$ref":"#/$defs/d1"}]},
                "d3": {"anyOf": [{"$ref":"#/$defs/d2"}, {"$ref":"#/$defs/d2"}]},
                "d4": {"anyOf": [{"$ref":"#/$defs/d3"}, {"$ref":"#/$defs/d3"}]}
            },
            "oneOf": [{"$ref":"#/$defs/d4"}, {"type":"integer"}]
        })");
        REQUIRE(dag.ok());
        CHECK(json_schema_to_gbnf(dag.value()).ok());
    }

    // 3. ResponseHistoryStore enforces total byte budget and drops oversized single entries.
    {
        ResponseHistoryStore store(64, 4096);
        ResponseHistoryStore::Entry big;
        big.id = "r_big";
        big.session_key = "sk";
        big.model = "m";
        big.messages.push_back(ChatMessage{"user", std::string(3000, 'a')});
        store.put(big);
        CHECK(store.size() == 1u);

        ResponseHistoryStore::Entry second = big;
        second.id = "r_big2";
        store.put(second);
        // Second 3000-byte entry evicts r_big to stay within the 4096-byte cap.
        CHECK(store.size() == 1u);
        CHECK_FALSE(store.get("r_big").has_value());
        CHECK(store.get("r_big2").has_value());

        // Media blobs are stripped before retention (both legacy media and ordered ImageContentPart).
        ResponseHistoryStore::Entry with_media;
        with_media.id = "r_media";
        with_media.session_key = "sk";
        with_media.model = "m";
        ChatMessage m{"user", "look after"};
        m.media.push_back(MediaContent{"image/png", {1, 2, 3, 4}});
        m.parts = {
            TextContentPart{"look"},
            ImageContentPart{MediaContent{"image/png", {1, 2, 3, 4}}},
            TextContentPart{" after"},
        };
        with_media.messages.push_back(std::move(m));
        store.put(with_media);
        auto got = store.get("r_media");
        REQUIRE(got.has_value());
        REQUIRE(got->messages.size() == 1u);
        CHECK(got->messages[0].media.empty());
        CHECK(count_message_images(got->messages[0]) == 0u);
        CHECK(message_text_content(got->messages[0]) == "look after");
    }
}

TEST_CASE("responses_handler: overwriting same entry id updates LRU and byte budget safely") {
    ResponseHistoryStore store(4, 4096);
    for (int i = 0; i < 6; ++i) {
        ResponseHistoryStore::Entry e;
        e.id = "same_id";
        e.session_key = "sk_" + std::to_string(i);
        e.model = "m";
        e.messages.push_back(ChatMessage{"user", std::string(static_cast<std::size_t>(200 + i * 100), 'x')});
        store.put(std::move(e));
        CHECK(store.size() == 1u);
        auto got = store.get("same_id");
        REQUIRE(got.has_value());
        CHECK(got->session_key == "sk_" + std::to_string(i));
    }

    // Overwrite same_id with a small entry, then verify another large entry fits
    // (proving old_b was subtracted cleanly without UAF or byte-budget drift).
    ResponseHistoryStore::Entry tiny;
    tiny.id = "same_id";
    tiny.session_key = "sk_tiny";
    tiny.model = "m";
    tiny.messages.push_back(ChatMessage{"user", "hi"});
    store.put(std::move(tiny));

    ResponseHistoryStore::Entry big;
    big.id = "other_id";
    big.session_key = "sk_big";
    big.model = "m";
    big.messages.push_back(ChatMessage{"user", std::string(3500, 'y')});
    store.put(std::move(big));
    CHECK(store.size() == 2u);
    CHECK(store.get("same_id").has_value());
    CHECK(store.get("other_id").has_value());
}

TEST_CASE("tool_call_parser: unclosed tags and malformed JSON fall back to visible text") {
    ToolCallStreamParser parser("call_u_");
    std::string visible;
    std::vector<ParsedToolEvent> events;
    const std::string raw = "Hello <tool_call>{\"name\":\"fn\",\"arguments\":{\"k\":1}";
    for (const char ch : raw) {
        const auto out = parser.feed(std::string_view(&ch, 1));
        visible += out.visible_text;
        for (const auto& ev : out.tool_calls) events.push_back(ev);
    }
    const auto tail = parser.flush();
    visible += tail.visible_text;
    for (const auto& ev : tail.tool_calls) events.push_back(ev);
    CHECK(events.empty());
    CHECK(visible == raw);
}

TEST_CASE("health_features: derives sonder.features from BackendCapabilities while preserving mock and llamaserver") {
    auto contains_feature = [](const json::Object& meta, std::string_view name) {
        const auto* arr = meta.find("features");
        if (arr == nullptr || !arr->is_array()) return false;
        for (const auto& item : arr->as_array()) {
            if (item.is_string() && item.as_string() == name) return true;
        }
        return false;
    };

    // 1. Direct llamacpp backend derives features from its declared Capability flags.
    {
        BackendCapabilities llamacpp_caps;
        llamacpp_caps.add(Capability::tokenization)
            .add(Capability::streaming)
            .add(Capability::batched_prefill)
            .add(Capability::prefix_reuse)
            .add(Capability::speculative_decode)
            .add(Capability::structured_output)
            .add(Capability::embeddings)
            .add(Capability::deterministic)
            .add(Capability::recurrent_checkpoint)
            .add(Capability::logprobs);

        const auto meta = health_features("llamacpp", llamacpp_caps, {}, {});
        CHECK(contains_feature(meta, "native_tools"));
        CHECK_FALSE(contains_feature(meta, "backend_native_tools"));
        CHECK(contains_feature(meta, "responses_api"));
        CHECK(contains_feature(meta, "priority_classes"));
        CHECK(contains_feature(meta, "streaming"));
        CHECK(contains_feature(meta, "tokenization"));
        CHECK(contains_feature(meta, "batched_prefill"));
        CHECK(contains_feature(meta, "prefix_reuse"));
        CHECK(contains_feature(meta, "prompt_cache_key"));
        CHECK(contains_feature(meta, "speculative_decode"));
        CHECK(contains_feature(meta, "structured_output"));
        CHECK(contains_feature(meta, "embeddings"));
        CHECK(contains_feature(meta, "logprobs"));
        CHECK(contains_feature(meta, "recurrent_checkpoint"));
        CHECK_FALSE(contains_feature(meta, "continuous_batch_decode"));
        CHECK_FALSE(contains_feature(meta, "multimodal"));

        // Adding optional slots > 1 and mmproj flags reflects dynamically.
        llamacpp_caps.add(Capability::continuous_batch_decode).add(Capability::multimodal);
        const auto rich = health_features("llamacpp", llamacpp_caps, {}, {});
        CHECK(contains_feature(rich, "continuous_batch_decode"));
        CHECK(contains_feature(rich, "multimodal"));
    }

    // 2. Ollama backend reflects native tool_calling + structured_output + embeddings without logprobs.
    {
        BackendCapabilities ollama_caps;
        ollama_caps.add(Capability::streaming)
            .add(Capability::remote_process)
            .add(Capability::embeddings)
            .add(Capability::structured_output)
            .add(Capability::tool_calling);
        const auto meta = health_features("ollama", ollama_caps, {}, {});
        CHECK(contains_feature(meta, "native_tools"));
        CHECK(contains_feature(meta, "backend_native_tools"));
        CHECK(contains_feature(meta, "responses_api"));
        CHECK(contains_feature(meta, "structured_output"));
        CHECK(contains_feature(meta, "embeddings"));
        CHECK_FALSE(contains_feature(meta, "logprobs"));
        CHECK_FALSE(contains_feature(meta, "multimodal"));
    }

    // 3. Mock stays explicitly empty and llamaserver keeps its exact 7 legacy strings.
    {
        BackendCapabilities all_caps;
        all_caps.add(Capability::tool_calling)
            .add(Capability::structured_output)
            .add(Capability::embeddings)
            .add(Capability::logprobs);
        const auto mock = health_features("mock", all_caps, {}, {});
        REQUIRE(mock.find("features") != nullptr);
        CHECK(mock.find("features")->as_array().empty());

        const auto ls = health_features("llamaserver", all_caps, {}, {});
        const auto& ls_arr = ls.find("features")->as_array();
        const std::vector<std::string> expected = {"thinking", "chat_template_kwargs", "enable_thinking",
                                                   "reasoning_effort", "reasoning_budget", "prompt_cache_key",
                                                   "priority_classes"};
        REQUIRE(ls_arr.size() == expected.size());
        for (std::size_t i = 0; i < expected.size(); ++i) {
            CHECK(ls_arr[i].as_string() == expected[i]);
        }
    }
}

TEST_CASE("responses_handler: TTL expiry, caller-scope isolation, and disabled store") {
    using Clock = std::chrono::steady_clock;
    Clock::time_point fake_now = Clock::now();
    auto clock_fn = [&] { return fake_now; };

    // 1. Deterministic TTL expiry + byte-budget reclamation.
    {
        ResponseHistoryStore store(8, 4096, std::chrono::seconds(30), clock_fn);
        ResponseHistoryStore::Entry e1;
        e1.id = "r1";
        e1.session_key = "sk1";
        e1.model = "m";
        e1.caller_scope = "scope-a";
        e1.messages.push_back(ChatMessage{"user", std::string(2800, 'a')});
        store.put(std::move(e1));
        CHECK(store.size() == 1u);
        CHECK(store.get("r1", "scope-a").has_value());

        // Advance just before TTL: still alive.
        fake_now += std::chrono::seconds(29);
        CHECK(store.get("r1", "scope-a").has_value());
        CHECK(store.size() == 1u);

        // Advance past absolute TTL: expired and reclaimed.
        fake_now += std::chrono::seconds(2);
        CHECK(store.size() == 0u);
        CHECK_FALSE(store.get("r1", "scope-a").has_value());

        // Adding another large entry succeeds without byte-budget leak.
        ResponseHistoryStore::Entry e2;
        e2.id = "r2";
        e2.session_key = "sk2";
        e2.model = "m";
        e2.caller_scope = "scope-a";
        e2.messages.push_back(ChatMessage{"user", std::string(2800, 'b')});
        store.put(std::move(e2));
        CHECK(store.size() == 1u);
        CHECK(store.get("r2", "scope-a").has_value());
    }

    // 2. Caller-scope isolation: cross-scope reads fail and cannot overwrite or refresh LRU.
    {
        ResponseHistoryStore store(2, 65536, std::chrono::hours(1), clock_fn);
        ResponseHistoryStore::Entry a;
        a.id = "r_a";
        a.session_key = "ska";
        a.model = "m";
        a.caller_scope = "scope-alpha";
        a.messages.push_back(ChatMessage{"user", "secret alpha"});
        store.put(a);

        ResponseHistoryStore::Entry b;
        b.id = "r_b";
        b.session_key = "skb";
        b.model = "m";
        b.caller_scope = "scope-beta";
        b.messages.push_back(ChatMessage{"user", "secret beta"});
        store.put(b);

        CHECK(store.get("r_a", "scope-alpha").has_value());
        CHECK_FALSE(store.get("r_a", "scope-beta").has_value());
        CHECK_FALSE(store.get("r_a", "").has_value());

        // Cross-scope overwrite attempt with same id is ignored.
        ResponseHistoryStore::Entry hijack = a;
        hijack.caller_scope = "scope-beta";
        hijack.session_key = "hijacked";
        store.put(std::move(hijack));
        auto still_a = store.get("r_a", "scope-alpha");
        REQUIRE(still_a.has_value());
        CHECK(still_a->session_key == "ska");
    }

    // 3. Zero TTL disables retention completely.
    {
        ResponseHistoryStore disabled(8, 65536, std::chrono::milliseconds(0), clock_fn);
        ResponseHistoryStore::Entry e;
        e.id = "r_off";
        e.session_key = "sk";
        e.model = "m";
        e.messages.push_back(ChatMessage{"user", "hi"});
        disabled.put(std::move(e));
        CHECK(disabled.size() == 0u);
        CHECK_FALSE(disabled.get("r_off").has_value());
    }
}

TEST_CASE("responses_handler: caller scope hashing, logprobs/budget parsing, and CLI store flags") {
    // 1. Caller scope derivation hashes tokens and prevents delimiter collisions.
    {
        RequestHead h1;
        h1.headers = {{"authorization", "Bearer secret-alpha"}};
        RequestHead h1_lower;
        h1_lower.headers = {{"authorization", "bearer secret-alpha"}};
        RequestHead h2;
        h2.headers = {{"authorization", "Bearer secret-beta"}};
        Correlation c_empty;
        const std::string s1 = derive_responses_caller_scope(h1, c_empty);
        const std::string s1_lower = derive_responses_caller_scope(h1_lower, c_empty);
        const std::string s2 = derive_responses_caller_scope(h2, c_empty);
        CHECK(s1.size() == 64u);
        CHECK(s1 == s1_lower);
        CHECK(s1 != s2);
        CHECK(s1.find("secret-alpha") == std::string::npos);

        // Length-prefixing avoids boundary collision between run_id and agent_id.
        Correlation c_a;
        c_a.run_id = "ab";
        c_a.agent_id = "c";
        Correlation c_b;
        c_b.run_id = "a";
        c_b.agent_id = "bc";
        RequestHead empty_head;
        CHECK(derive_responses_caller_scope(empty_head, c_a) != derive_responses_caller_scope(empty_head, c_b));
    }

    // 2. parse_responses_request parses logprobs, include, top_logprobs, and reasoning_budget fields.
    {
        const auto ok = parse_responses_request(
            R"({"input":"hi","logprobs":true,"top_logprobs":5,"reasoning_budget_tokens":128,"reasoning_budget_message":"wrap up"})");
        REQUIRE(std::holds_alternative<ResponsesJob>(ok));
        const auto& job = std::get<ResponsesJob>(ok);
        CHECK(job.sampling.logprobs);
        CHECK(job.sampling.top_logprobs == 5);
        CHECK(job.reasoning_budget_tokens == std::optional<std::int64_t>(128));
        CHECK(job.reasoning_budget_message == std::optional<std::string>("wrap up"));

        const auto via_include = parse_responses_request(
            R"({"input":"hi","include":["message.output_text.logprobs"],"top_logprobs":3})");
        REQUIRE(std::holds_alternative<ResponsesJob>(via_include));
        CHECK(std::get<ResponsesJob>(via_include).sampling.logprobs);
        CHECK(std::get<ResponsesJob>(via_include).sampling.top_logprobs == 3);

        // Validation failures
        CHECK(std::holds_alternative<ApiError>(parse_responses_request(R"({"input":"hi","top_logprobs":2})")));
        CHECK(std::holds_alternative<ApiError>(
            parse_responses_request(R"({"input":"hi","logprobs":true,"top_logprobs":21})")));
        CHECK(std::holds_alternative<ApiError>(parse_responses_request(R"({"input":"hi","logprobs":"yes"})")));
        CHECK(std::holds_alternative<ApiError>(parse_responses_request(R"({"input":"hi","include":"bad"})")));
        CHECK(std::holds_alternative<ApiError>(
            parse_responses_request(R"({"input":"hi","reasoning_budget_tokens":-2})")));
    }

    // 3. CLI options --disable-response-store and --response-history-ttl parse and validate cleanly.
    {
        ParsedServeArgs parsed;
        std::string parse_err;
        REQUIRE_MESSAGE(parse_serve_args(
                            {"--backend", "mock", "--disable-response-store", "--response-history-ttl", "120"},
                            parsed, parse_err),
                        parse_err);
        std::ostringstream err_stream;
        auto log = std::make_shared<LockedLog>(err_stream);
        ServeCliConfig cfg;
        CHECK(build_serve_options(parsed, log, cfg) == 0);
        log->close();
        CHECK(cfg.options.disable_response_store);
        CHECK(cfg.options.response_history_ttl == std::chrono::seconds(120));

        // Out-of-range TTL rejected.
        ParsedServeArgs bad_ttl;
        REQUIRE(parse_serve_args({"--backend", "mock", "--response-history-ttl", "86401"}, bad_ttl, parse_err));
        std::ostringstream bad_err;
        auto bad_log = std::make_shared<LockedLog>(bad_err);
        ServeCliConfig bad_cfg;
        CHECK(build_serve_options(bad_ttl, bad_log, bad_cfg) == 2);
        bad_log->close();

        // Negative programmatic TTL rejected by validate_options.
        server::ServerOptions neg;
        neg.backend.backend = "mock";
        neg.response_history_ttl = std::chrono::milliseconds(-1);
        CHECK(server::validate_options(neg).code() == ErrorCode::invalid_argument);
    }
}

TEST_CASE("tool_calling: strict schema validation, non-strict fallback, and parallel_tool_calls") {
    // 1. parse_openai_tools & parse_anthropic_tools preserve strict flag and reject non-bool strict.
    {
        std::vector<ToolDefinition> chat_tools;
        const auto parsed = json::parse(
            R"([
                {"type":"function","function":{"name":"strict_ok","parameters":{"type":"object","properties":{"q":{"type":"string"}},"additionalProperties":false},"strict":true}},
                {"type":"function","function":{"name":"loose_fn","parameters":{"type":"object"},"strict":false}},
                {"type":"function","function":{"name":"default_fn","parameters":{"type":"object"}}}
            ])");
        REQUIRE(parsed.ok());
        CHECK_FALSE(parse_openai_tools(parsed.value(), chat_tools, false).has_value());
        REQUIRE(chat_tools.size() == 3u);
        CHECK(chat_tools[0].strict == std::optional<bool>(true));
        CHECK(chat_tools[1].strict == std::optional<bool>(false));
        CHECK_FALSE(chat_tools[2].strict.has_value());

        std::vector<ToolDefinition> resp_tools;
        const auto resp_parsed = json::parse(
            R"([{"type":"function","name":"flat_strict","parameters":{"type":"object","properties":{"n":{"type":"integer"}},"additionalProperties":false},"strict":true}])");
        REQUIRE(resp_parsed.ok());
        CHECK_FALSE(parse_openai_tools(resp_parsed.value(), resp_tools, true).has_value());
        REQUIRE(resp_tools.size() == 1u);
        CHECK(resp_tools[0].strict == std::optional<bool>(true));

        const auto bad_strict = json::parse(R"([{"type":"function","function":{"name":"bad","strict":"yes"}}])");
        REQUIRE(bad_strict.ok());
        const auto err = parse_openai_tools(bad_strict.value(), chat_tools, false);
        REQUIRE(err.has_value());
        CHECK(err->status == 400);
        CHECK(err->param == std::optional<std::string>("tools[0].function.strict"));

        std::vector<ToolDefinition> ant_tools;
        const auto ant_ok = json::parse(
            R"([{"name":"lookup","input_schema":{"type":"object","properties":{"id":{"type":"string"}},"additionalProperties":false},"strict":true}])");
        REQUIRE(ant_ok.ok());
        CHECK_FALSE(parse_anthropic_tools(ant_ok.value(), ant_tools).has_value());
        REQUIRE(ant_tools.size() == 1u);
        CHECK(ant_tools[0].strict == std::optional<bool>(true));
    }

    // 2. parse_chat_request & parse_responses_request preserve parallel_tool_calls and reject non-boolean values.
    {
        const auto chat_false = parse_chat_request(
            R"({"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f"}}],"parallel_tool_calls":false})");
        REQUIRE(std::holds_alternative<ChatJob>(chat_false));
        CHECK(std::get<ChatJob>(chat_false).parallel_tool_calls == std::optional<bool>(false));

        const auto chat_bad = parse_chat_request(R"({"messages":[{"role":"user","content":"hi"}],"parallel_tool_calls":"no"})");
        REQUIRE(std::holds_alternative<ApiError>(chat_bad));
        CHECK(std::get<ApiError>(chat_bad).param == std::optional<std::string>("parallel_tool_calls"));

        const auto resp_false = parse_responses_request(
            R"({"input":"hi","tools":[{"type":"function","name":"f"}],"parallel_tool_calls":false})");
        REQUIRE(std::holds_alternative<ResponsesJob>(resp_false));
        CHECK(std::get<ResponsesJob>(resp_false).parallel_tool_calls == std::optional<bool>(false));

        const auto resp_bad = parse_responses_request(R"({"input":"hi","parallel_tool_calls":1})");
        REQUIRE(std::holds_alternative<ApiError>(resp_bad));
        CHECK(std::get<ApiError>(resp_bad).param == std::optional<std::string>("parallel_tool_calls"));
    }

    // 3. Strict schema enforcement fails closed BEFORE generation (no silent unrestricted fallback).
    {
        const ToolDefinition strict_valid{
            "strict_valid", "d",
            R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false})",
            true};
        const ToolDefinition strict_defs{
            "strict_defs", "d",
            R"({"$defs":{"Loc":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false}},"type":"object","properties":{"loc":{"$ref":"#/$defs/Loc"}},"required":["loc"],"additionalProperties":false})",
            true};
        const ToolDefinition strict_allof{
            "strict_allof", "d",
            R"({"type":"object","allOf":[{"properties":{"a":{"type":"string"}}},{"required":["a"]}]})",
            true};
        const ToolDefinition strict_permissive_ap{
            "strict_ap", "d",
            R"({"type":"object","properties":{"a":{"type":"string"}},"additionalProperties":true})",
            true};
        const ToolDefinition strict_bad_json{"strict_bad", "d", "{not-json", true};
        const ToolDefinition non_strict_allof{
            "loose_allof", "d",
            R"({"type":"object","allOf":[{"properties":{"a":{"type":"string"}}},{"required":["a"]}]})",
            false};
        const ToolDefinition unset_allof{
            "unset_allof", "d",
            R"({"type":"object","allOf":[{"properties":{"a":{"type":"string"}}},{"required":["a"]}]})",
            std::nullopt};

        // Valid strict schemas (including $defs/$ref) compile cleanly.
        CHECK(validate_strict_tool_schemas({strict_valid, strict_defs}, std::nullopt).ok());
        const auto g_valid = build_tool_call_gbnf({strict_valid}, ToolChoice{ToolChoiceMode::required, ""});
        REQUIRE_MESSAGE(g_valid.ok(), g_valid.status().message());
        CHECK(g_valid.value().find("city") != std::string::npos);

        const auto g_defs = build_tool_call_gbnf({strict_defs}, ToolChoice{ToolChoiceMode::function, "strict_defs"});
        REQUIRE_MESSAGE(g_defs.ok(), g_defs.status().message());
        CHECK(g_defs.value().find("city") != std::string::npos);

        // Unsupported strict:true schemas fail closed with invalid_argument.
        for (const auto& bad_tool : {strict_allof, strict_permissive_ap, strict_bad_json}) {
            CAPTURE(bad_tool.name);
            const Status st = validate_strict_tool_schemas({bad_tool}, ToolChoice{ToolChoiceMode::auto_choice, ""});
            CHECK(st.code() == ErrorCode::invalid_argument);
            const auto g_req = build_tool_call_gbnf({bad_tool}, ToolChoice{ToolChoiceMode::required, ""});
            CHECK_FALSE(g_req.ok());
            CHECK(g_req.status().code() == ErrorCode::invalid_argument);
            const auto g_fn = build_tool_call_gbnf({bad_tool}, ToolChoice{ToolChoiceMode::function, bad_tool.name});
            CHECK_FALSE(g_fn.ok());
            CHECK(g_fn.status().code() == ErrorCode::invalid_argument);
        }

        // tool_choice: none bypasses strict schema enforcement.
        CHECK(validate_strict_tool_schemas({strict_allof}, ToolChoice{ToolChoiceMode::none, ""}).ok());

        // Non-strict (false or unset) preserves legacy object fallback.
        for (const auto& loose_tool : {non_strict_allof, unset_allof}) {
            CAPTURE(loose_tool.name);
            CHECK(validate_strict_tool_schemas({loose_tool}, std::nullopt).ok());
            const auto g_req = build_tool_call_gbnf({loose_tool}, ToolChoice{ToolChoiceMode::required, ""});
            REQUIRE_MESSAGE(g_req.ok(), g_req.status().message());
            CHECK(g_req.value().find(loose_tool.name) != std::string::npos);
        }
    }

    // 4. format_tools_system_prompt and ToolCallStreamParser / extract_tool_calls honor parallel_tool_calls == false.
    {
        const std::vector<ToolDefinition> tools = {{"a", "desc a", ""}, {"b", "desc b", ""}};
        const std::string prompt_single =
            format_tools_system_prompt(tools, ToolChoice{ToolChoiceMode::auto_choice, ""}, false);
        CHECK(prompt_single.find("at most one tool") != std::string::npos);

        const std::string prompt_none = format_tools_system_prompt(tools, ToolChoice{ToolChoiceMode::none, ""}, false);
        CHECK(prompt_none.find("at most one tool") == std::string::npos);

        const std::string two_tags =
            "Intro <tool_call>{\"name\":\"a\",\"arguments\":{\"x\":1}}</tool_call> mid "
            "<tool_call>{\"name\":\"b\",\"arguments\":{\"y\":2}}</tool_call> end";
        const auto ext_single = extract_tool_calls(two_tags, "c_", /*allow_parallel=*/false);
        REQUIRE(ext_single.tool_calls.size() == 1u);
        CHECK(ext_single.tool_calls[0].name == "a");
        CHECK(ext_single.visible_text == "Intro  mid  end");

        const auto ext_parallel = extract_tool_calls(two_tags, "c_", /*allow_parallel=*/true);
        REQUIRE(ext_parallel.tool_calls.size() == 2u);

        // JSON array inside a single <tool_call> tag is also capped to 1 when allow_parallel == false.
        const std::string arr_tag =
            R"(<tool_call>[{"name":"a","arguments":{"x":1}},{"name":"b","arguments":{"y":2}}]</tool_call>)";
        const auto ext_arr_single = extract_tool_calls(arr_tag, "c_", /*allow_parallel=*/false);
        REQUIRE(ext_arr_single.tool_calls.size() == 1u);
        CHECK(ext_arr_single.tool_calls[0].name == "a");
        CHECK(ext_arr_single.visible_text.empty());
    }
}

TEST_CASE("NAT-07 make_model_load_options: a profile devices list reaches ModelLoadOptions") {
    server::ServerOptions opts;
    opts.backend.backend = "llamacpp";
    opts.models = {"pinned", "plain"};
    opts.device = "";  // CPU default when a profile does not pin devices

    server::ModelProfileBinding pinned;
    pinned.model = "pinned";
    pinned.load_name = "/weights/pinned.gguf";
    pinned.devices = {"CUDA0", "Vulkan1"};
    server::ModelProfileBinding plain;
    plain.model = "plain";
    plain.load_name = "/weights/plain.gguf";
    opts.profile_bindings = {pinned, plain};

    const ModelLoadOptions pinned_lo = make_model_load_options(opts, "pinned");
    CHECK(pinned_lo.model == "/weights/pinned.gguf");
    CHECK(pinned_lo.devices == std::vector<std::string>{"CUDA0", "Vulkan1"});
    // A non-empty profile devices list forces GPU offload even when --device is unset or cpu:*.
    CHECK(pinned_lo.device_id == "gpu:0");

    opts.device = "cpu:0";
    const ModelLoadOptions pinned_from_cpu = make_model_load_options(opts, "pinned");
    CHECK(pinned_from_cpu.device_id == "gpu:0");
    CHECK(pinned_from_cpu.devices == std::vector<std::string>{"CUDA0", "Vulkan1"});

    opts.device = "gpu:2";
    const ModelLoadOptions pinned_from_gpu = make_model_load_options(opts, "pinned");
    CHECK(pinned_from_gpu.device_id == "gpu:2");

    opts.device = "cpu:0";
    const ModelLoadOptions plain_lo = make_model_load_options(opts, "plain");
    CHECK(plain_lo.model == "/weights/plain.gguf");
    CHECK(plain_lo.devices.empty());
    CHECK(plain_lo.device_id == "cpu:0");

    const ModelLoadOptions unmapped_lo = make_model_load_options(opts, "other");
    CHECK(unmapped_lo.model == "other");
    CHECK(unmapped_lo.devices.empty());
    CHECK(unmapped_lo.device_id == "cpu:0");
}

TEST_CASE("responses_handler: oversized history entry refusal surfaces warning in sonder metadata") {
    // 1. Direct ResponseHistoryStore::put result checks.
    {
        ResponseHistoryStore store;
        ResponseHistoryStore::Entry ok_entry;
        ok_entry.id = "resp_ok";
        ok_entry.caller_scope = "scope_a";
        ok_entry.messages.push_back(ChatMessage{"user", "hello"});
        CHECK(store.put(ok_entry) == ResponseHistoryStore::PutResult::stored);

        ResponseHistoryStore::Entry conflict_entry = ok_entry;
        conflict_entry.caller_scope = "scope_b";
        CHECK(store.put(conflict_entry) == ResponseHistoryStore::PutResult::scope_conflict);

        ResponseHistoryStore::Entry huge_entry;
        huge_entry.id = "resp_huge";
        huge_entry.messages.push_back(ChatMessage{"assistant", std::string(ResponseHistoryStore::kMaxEntryBytes + 512u, 'x')});
        CHECK(store.put(huge_entry) == ResponseHistoryStore::PutResult::entry_too_large);

        ResponseHistoryStore::Entry many_msgs;
        many_msgs.id = "resp_many";
        many_msgs.messages.assign(ResponseHistoryStore::kMaxMessagesPerEntry + 1u, ChatMessage{"user", "m"});
        CHECK(store.put(many_msgs) == ResponseHistoryStore::PutResult::too_many_messages);

        ResponseHistoryStore disabled_store(16, 65536, std::chrono::milliseconds(0));
        CHECK(disabled_store.put(ok_entry) == ResponseHistoryStore::PutResult::disabled);
    }

    // 2. End-to-end HTTP /v1/responses surfaces warning in sonder.warnings when entry exceeds 4 MiB.
    struct OversizedReplyBackend final : Backend {
        struct ModelImpl final : BackendModel {
            ModelDescriptor desc;
            std::string reply_text;
            explicit ModelImpl(std::string text) : reply_text(std::move(text)) {
                desc.name = "big:test";
                desc.backend = "big-test";
                desc.context_length = 4096;
            }
            const ModelDescriptor& descriptor() const override { return desc; }
            bool has_native_chat() const override { return true; }
            Result<GenerateStats> generate(const GenerateRequest&, const CancellationToken&,
                                           const TokenCallback&) override {
                return Status(ErrorCode::unsupported, "unused");
            }
            Result<GenerateStats> chat(const ChatRequest&, const CancellationToken&,
                                       const TokenCallback& on_chunk) override {
                if (on_chunk) (void)on_chunk(TokenChunk{reply_text, 0});
                GenerateStats st;
                st.prompt_tokens = 4;
                st.completion_tokens = 1;
                st.chunks = 1;
                st.token_counts_from_backend = true;
                st.stop_reason = StopReason::end_of_sequence;
                return st;
            }
        };
        std::shared_ptr<ModelImpl> model;
        explicit OversizedReplyBackend(std::size_t bytes)
            : model(std::make_shared<ModelImpl>(std::string(bytes, 'z'))) {}
        std::string name() const override { return "big-test"; }
        std::string description() const override { return "oversized reply backend"; }
        BackendCapabilities capabilities() const override {
            return BackendCapabilities{}.add(Capability::streaming);
        }
        Result<std::string> probe() override { return std::string("big-1"); }
        Result<std::vector<ModelDescriptor>> list_models() override {
            return std::vector<ModelDescriptor>{model->descriptor()};
        }
        Result<std::shared_ptr<BackendModel>> load_model(const ModelLoadOptions&) override {
            return std::static_pointer_cast<BackendModel>(model);
        }
    };

    auto be = std::make_shared<OversizedReplyBackend>(ResponseHistoryStore::kMaxEntryBytes + 1024u);
    auto opts = server_test::Fixture::defaults();
    opts.models = {"big:test"};
    opts.backend.backend.clear();
    opts.backend_instance = be;
    server_test::Fixture f(opts);

    const server_test::Reply r1 =
        server_test::post(f.port, "/v1/responses", R"({"model":"big:test","input":"make huge","store":true})");
    REQUIRE_MESSAGE(r1.status == 200, r1.body);
    const auto doc = r1.json();
    const std::string resp_id = doc.find("id")->as_string();
    const auto* warnings = doc.find("sonder")->find("warnings");
    REQUIRE((warnings != nullptr && warnings->is_array() && !warnings->as_array().empty()));
    bool saw_storage_warning = false;
    for (const auto& w : warnings->as_array()) {
        if (w.is_string() && w.as_string().find("history") != std::string::npos) {
            saw_storage_warning = true;
        }
    }
    CHECK(saw_storage_warning);

    const server_test::Reply r2 = server_test::post(
        f.port, "/v1/responses",
        R"({"model":"big:test","previous_response_id":")" + resp_id + R"(","input":"follow up"})");
    CHECK(r2.status == 404);
}

namespace sonder::inference::server::detail {
IdentityResult gguf_backend_identity_with_template(const std::string& backend, const std::string& model_id,
                                                   const std::string& gguf_path, std::uint64_t context_tokens,
                                                   const std::optional<std::string>& backend_version,
                                                   const std::vector<GpuDeviceInfo>* gpus,
                                                   const std::string& chat_template_file,
                                                   const std::optional<BackendRuntimeStatus>& runtime_status);
}  // namespace sonder::inference::server::detail

TEST_CASE("identity: effective chat template override updates template_digest or reports incomplete identity") {
    struct FakeLlamaCppTemplateBackend final : Backend {
        ModelDescriptor desc;
        mutable std::mutex mu;
        std::optional<json::Object> diagnostics;

        FakeLlamaCppTemplateBackend() {
            desc.name = "tpl-model.gguf";
            desc.backend = "llamacpp";
            desc.format = "gguf";
            desc.context_length = 4096;
        }
        std::string name() const override { return "llamacpp"; }
        std::string description() const override { return "fake llamacpp template backend"; }
        BackendCapabilities capabilities() const override {
            return BackendCapabilities{}.add(Capability::streaming);
        }
        std::optional<BackendRuntimeStatus> runtime_status() const override {
            std::lock_guard<std::mutex> lock(mu);
            BackendRuntimeStatus st;
            st.diagnostics = diagnostics;
            return st;
        }
        Result<std::string> probe() override { return std::string("llama.cpp test"); }
        Result<std::vector<ModelDescriptor>> list_models() override {
            return std::vector<ModelDescriptor>{desc};
        }
        Result<std::shared_ptr<BackendModel>> load_model(const ModelLoadOptions&) override {
            return std::static_pointer_cast<BackendModel>(std::make_shared<StubLlamaCppBackendModel>(desc));
        }
    };

    TempGgufDir dir;
    const std::string gguf_tpl = "{% for m in messages %}GGUF:{{ m.content }}{% endfor %}";
    const std::string override_tpl = "{% for m in messages %}OVERRIDE:{{ m.content }}{% endfor %}";
    const std::string file_tpl = "{% for m in messages %}FILE:{{ m.content }}{% endfor %}";
    const std::string gguf_bytes =
        build_complete_synthetic_gguf({"<s>", "a", "b", "</s>"}, gguf_tpl, "tpl-override-payload");
    const std::string gguf_path = dir.write_file("tpl-model.gguf", gguf_bytes);
    const std::string tpl_file_path = dir.write_file("custom.jinja", file_tpl);
    const std::string bad_nul_path = dir.write_file("bad_nul.jinja", std::string("abc\0def", 7));

    // Direct unit checks on gguf_backend_identity_with_template (default, file override, invalid file override).
    {
        const std::vector<GpuDeviceInfo> no_gpus;
        const auto def_id = gguf_backend_identity_with_template(
            "llamacpp", "tpl-model.gguf", gguf_path, 4096, std::string("llama.cpp 1.0"), &no_gpus, {}, std::nullopt);
        REQUIRE(def_id.backend_identity.is_object());
        CHECK(def_id.backend_identity.find("template_digest")->as_string() == sha256_hex(gguf_tpl));

        const auto file_id = gguf_backend_identity_with_template(
            "llamacpp", "tpl-model.gguf", gguf_path, 4096, std::string("llama.cpp 1.0"), &no_gpus, tpl_file_path,
            std::nullopt);
        REQUIRE(file_id.backend_identity.is_object());
        CHECK(file_id.backend_identity.find("template_digest")->as_string() == sha256_hex(file_tpl));

        const auto bad_id = gguf_backend_identity_with_template(
            "llamacpp", "tpl-model.gguf", gguf_path, 4096, std::string("llama.cpp 1.0"), &no_gpus, bad_nul_path,
            std::nullopt);
        CHECK(bad_id.backend_identity.is_null());
        REQUIRE(bad_id.reason.has_value());
        CHECK_FALSE(bad_id.reason->empty());
    }

    auto be = std::make_shared<FakeLlamaCppTemplateBackend>();
    auto opts = server_test::Fixture::defaults();
    opts.models = {"tpl-model.gguf"};
    opts.backend.backend = "llamacpp";
    opts.backend.model_dirs = {dir.dir_string()};
    opts.backend_instance = be;
    server_test::Fixture f(opts);

    // 1. No override configured -> reports GGUF tokenizer.chat_template digest.
    {
        const auto r = server_test::get(f.port, "/v1/sonder/identity");
        REQUIRE_MESSAGE(r.status == 200, r.body);
        const auto doc = r.json();
        REQUIRE(doc.find("backend_identity")->is_object());
        CHECK(doc.find("backend_identity")->find("template_digest")->as_string() == sha256_hex(gguf_tpl));
    }

    // 2. Override active with measured source_sha256 -> reports effective override digest.
    {
        {
            std::lock_guard<std::mutex> lock(be->mu);
            be->diagnostics = json::Object{
                {"chat_template",
                 json::Object{{"overridden", true}, {"source_sha256", sha256_hex(override_tpl)}}}};
        }
        const auto r = server_test::get(f.port, "/v1/sonder/identity");
        REQUIRE_MESSAGE(r.status == 200, r.body);
        const auto doc = r.json();
        REQUIRE_MESSAGE(doc.find("backend_identity")->is_object(), r.body);
        CHECK(doc.find("backend_identity")->find("template_digest")->as_string() == sha256_hex(override_tpl));
    }

    // 3. Override active without a measurable source_sha256 -> returns null identity with reason.
    {
        {
            std::lock_guard<std::mutex> lock(be->mu);
            be->diagnostics = json::Object{{"chat_template", json::Object{{"overridden", true}}}};
        }
        const auto r = server_test::get(f.port, "/v1/sonder/identity");
        REQUIRE_MESSAGE(r.status == 200, r.body);
        const auto doc = r.json();
        CHECK(doc.find("backend_identity")->is_null());
        REQUIRE(doc.find("reason") != nullptr);
        CHECK(doc.find("reason")->is_string());
        CHECK_FALSE(doc.find("reason")->as_string().empty());
    }
}

#if defined(SONDER_INFERENCE_TEST_HOOKS)
namespace {

struct CoalesceHashProbe {
    static std::atomic<int>& calls() {
        static std::atomic<int> v{0};
        return v;
    }
    static std::atomic<int>& active() {
        static std::atomic<int> v{0};
        return v;
    }
    static std::atomic<int>& max_active() {
        static std::atomic<int> v{0};
        return v;
    }
    static void reset() {
        calls().store(0, std::memory_order_relaxed);
        active().store(0, std::memory_order_relaxed);
        max_active().store(0, std::memory_order_relaxed);
    }
    static void on_hash() {
        calls().fetch_add(1, std::memory_order_relaxed);
        const int cur = active().fetch_add(1, std::memory_order_acq_rel) + 1;
        int prev = max_active().load(std::memory_order_relaxed);
        while (prev < cur && !max_active().compare_exchange_weak(prev, cur, std::memory_order_relaxed)) {
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(60));
        active().fetch_sub(1, std::memory_order_acq_rel);
    }
};

}  // namespace

TEST_CASE("identity: concurrent /v1/sonder/identity requests coalesce cold GGUF hashing per path") {
    struct FakeMultiGgufBackend final : Backend {
        std::vector<ModelDescriptor> models;

        FakeMultiGgufBackend() {
            for (const char* name : {"coalesce-a.gguf", "coalesce-b.gguf"}) {
                ModelDescriptor d;
                d.name = name;
                d.backend = "llamacpp";
                d.format = "gguf";
                d.context_length = 4096;
                models.push_back(std::move(d));
            }
        }
        std::string name() const override { return "llamacpp"; }
        std::string description() const override { return "fake llamacpp multi-gguf backend"; }
        BackendCapabilities capabilities() const override {
            return BackendCapabilities{}.add(Capability::streaming);
        }
        Result<std::string> probe() override { return std::string("llama.cpp test"); }
        Result<std::vector<ModelDescriptor>> list_models() override { return models; }
        Result<std::shared_ptr<BackendModel>> load_model(const ModelLoadOptions& lo) override {
            ModelDescriptor d;
            d.name = lo.model;
            d.backend = "llamacpp";
            d.format = "gguf";
            d.context_length = 4096;
            return std::static_pointer_cast<BackendModel>(std::make_shared<StubLlamaCppBackendModel>(std::move(d)));
        }
    };

    struct ObserverReset {
        ~ObserverReset() { set_gguf_hash_observer_for_test(nullptr); }
    } reset_guard;

    TempGgufDir dir;
    const std::string tpl = "{% for m in messages %}{{ m.content }}{% endfor %}";
    const std::string bytes_a = build_complete_synthetic_gguf({"<s>", "alpha", "one", "</s>"}, tpl, "payload-alpha-1");
    const std::string bytes_b = build_complete_synthetic_gguf({"<s>", "beta", "two", "</s>"}, tpl, "payload-beta-22");
    const std::string bytes_c = build_complete_synthetic_gguf({"<s>", "gamma", "six", "</s>"}, tpl, "payload-gamma-333");
    (void)dir.write_file("coalesce-a.gguf", bytes_a);
    (void)dir.write_file("coalesce-b.gguf", bytes_b);
    const std::string path_c = dir.write_file("coalesce-c.gguf", bytes_c);

    auto be = std::make_shared<FakeMultiGgufBackend>();
    auto opts = server_test::Fixture::defaults();
    opts.models = {"coalesce-a.gguf", "coalesce-b.gguf"};
    opts.backend.backend = "llamacpp";
    opts.backend.model_dirs = {dir.dir_string()};
    opts.backend_instance = be;
    opts.max_connections = 32;
    server_test::Fixture f(opts);

    CoalesceHashProbe::reset();
    set_gguf_hash_observer_for_test(&CoalesceHashProbe::on_hash);

    // 1. N parallel HTTP GET /v1/sonder/identity calls on the same cold GGUF trigger exactly 1 SHA-256 hash.
    constexpr int kParallel = 8;
    std::vector<server_test::Reply> replies(kParallel);
    std::mutex start_mu;
    std::condition_variable start_cv;
    int ready = 0;
    bool go = false;
    std::vector<std::thread> workers;
    workers.reserve(kParallel);
    for (int i = 0; i < kParallel; ++i) {
        workers.emplace_back([&, i] {
            {
                std::unique_lock<std::mutex> lk(start_mu);
                ++ready;
                if (ready == kParallel) {
                    start_cv.notify_all();
                }
                start_cv.wait(lk, [&] { return go; });
            }
            replies[static_cast<std::size_t>(i)] =
                server_test::get(f.port, "/v1/sonder/identity?model=coalesce-a.gguf");
        });
    }
    {
        std::unique_lock<std::mutex> lk(start_mu);
        start_cv.wait(lk, [&] { return ready == kParallel; });
        go = true;
    }
    start_cv.notify_all();
    for (auto& t : workers) {
        t.join();
    }

    const std::string expected_digest_a = sha256_hex(bytes_a);
    for (int i = 0; i < kParallel; ++i) {
        REQUIRE_MESSAGE(replies[static_cast<std::size_t>(i)].status == 200, replies[static_cast<std::size_t>(i)].body);
        const auto doc = replies[static_cast<std::size_t>(i)].json();
        const json::Value* id = doc.find("backend_identity");
        REQUIRE(id != nullptr);
        REQUIRE(id->is_object());
        CHECK(id->as_object().size() == 9);
        CHECK(id->find("model_digest")->as_string() == expected_digest_a);
    }
    CHECK(CoalesceHashProbe::calls().load() == 1);
    CHECK(CoalesceHashProbe::max_active().load() == 1);

    // Warm follow-up hits the populated cache without hashing again.
    const auto warm = server_test::get(f.port, "/v1/sonder/identity?model=coalesce-a.gguf");
    REQUIRE(warm.status == 200);
    CHECK(warm.json().find("backend_identity")->find("model_digest")->as_string() == expected_digest_a);
    CHECK(CoalesceHashProbe::calls().load() == 1);

    // 2. Concurrent requests across two distinct cold GGUFs coalesce independently (1 hash per path).
    CoalesceHashProbe::reset();
    constexpr int kPerModel = 4;
    std::vector<server_test::Reply> replies_b(kPerModel);
    std::vector<IdentityResult> results_c(kPerModel);
    const std::vector<GpuDeviceInfo> no_gpus;
    ready = 0;
    go = false;
    workers.clear();
    for (int i = 0; i < kPerModel * 2; ++i) {
        workers.emplace_back([&, i] {
            {
                std::unique_lock<std::mutex> lk(start_mu);
                ++ready;
                if (ready == kPerModel * 2) {
                    start_cv.notify_all();
                }
                start_cv.wait(lk, [&] { return go; });
            }
            if (i < kPerModel) {
                replies_b[static_cast<std::size_t>(i)] =
                    server_test::get(f.port, "/v1/sonder/identity?model=coalesce-b.gguf");
            } else {
                results_c[static_cast<std::size_t>(i - kPerModel)] =
                    gguf_backend_identity("llamacpp", "coalesce-c.gguf", path_c, 4096, std::string("llama.cpp test"),
                                          &no_gpus);
            }
        });
    }
    {
        std::unique_lock<std::mutex> lk(start_mu);
        start_cv.wait(lk, [&] { return ready == kPerModel * 2; });
        go = true;
    }
    start_cv.notify_all();
    for (auto& t : workers) {
        t.join();
    }

    for (int i = 0; i < kPerModel; ++i) {
        REQUIRE(replies_b[static_cast<std::size_t>(i)].status == 200);
        CHECK(replies_b[static_cast<std::size_t>(i)].json().find("backend_identity")->find("model_digest")->as_string() ==
              sha256_hex(bytes_b));
        REQUIRE(results_c[static_cast<std::size_t>(i)].backend_identity.is_object());
        CHECK(results_c[static_cast<std::size_t>(i)].backend_identity.find("model_digest")->as_string() ==
              sha256_hex(bytes_c));
    }
    CHECK(CoalesceHashProbe::calls().load() == 2);
}

namespace {

// Shared state for the observer-driven identity cache tests below (the observer is a plain function
// pointer, so its state is static; every test resets it and clears the observer on exit).
struct FlightProbe {
    static std::atomic<int>& calls() {
        static std::atomic<int> v{0};
        return v;
    }
    static std::atomic<bool>& in_hash() {
        static std::atomic<bool> v{false};
        return v;
    }
    static std::atomic<bool>& release() {
        static std::atomic<bool> v{false};
        return v;
    }
    static std::string& path() {
        static std::string v;
        return v;
    }
    static void reset(const std::string& file_path) {
        calls().store(0);
        in_hash().store(false);
        release().store(false);
        path() = file_path;
    }
    // Leader (first call) sleeps so every follower queues, then appends a byte to the file.
    static void change_file_during_first_hash() {
        if (calls().fetch_add(1) != 0) {
            return;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        std::ofstream out(path(), std::ios::binary | std::ios::app);
        out.put('x');
    }
    // Leader (first call) sleeps so every follower queues, then throws.
    static void throw_during_first_hash() {
        if (calls().fetch_add(1) != 0) {
            return;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        throw std::runtime_error("injected hash failure");
    }
    // Leader (first call) parks until the test releases it.
    static void park_first_hash() {
        if (calls().fetch_add(1) != 0) {
            return;
        }
        in_hash().store(true);
        for (int i = 0; i < 10000 && !release().load(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
};

struct FlightObserverReset {
    ~FlightObserverReset() { set_gguf_hash_observer_for_test(nullptr); }
};

IdentityResult flight_identity(const std::string& path) {
    const std::vector<GpuDeviceInfo> no_gpus;
    return gguf_backend_identity("llamacpp", "flight.gguf", path, 4096, std::string("llama.cpp test"), &no_gpus);
}

}  // namespace

TEST_CASE("identity: a failed cold GGUF measurement reaches every concurrent caller and is not cached") {
    FlightObserverReset reset_guard;
    const std::string bytes = build_complete_synthetic_gguf({"<s>", "alpha", "one", "</s>"}, "{{ prompt }}", "payload");
    TempGgufFile file(bytes);
    FlightProbe::reset(file.path_string());
    set_gguf_hash_observer_for_test(&FlightProbe::change_file_during_first_hash);

    constexpr int kParallel = 6;
    std::vector<IdentityResult> results(kParallel);
    std::mutex start_mu;
    std::condition_variable start_cv;
    int ready = 0;
    bool go = false;
    std::vector<std::thread> workers;
    for (int i = 0; i < kParallel; ++i) {
        workers.emplace_back([&, i] {
            {
                std::unique_lock<std::mutex> lk(start_mu);
                if (++ready == kParallel) {
                    start_cv.notify_all();
                }
                start_cv.wait(lk, [&] { return go; });
            }
            results[static_cast<std::size_t>(i)] = flight_identity(file.path_string());
        });
    }
    {
        std::unique_lock<std::mutex> lk(start_mu);
        start_cv.wait(lk, [&] { return ready == kParallel; });
        go = true;
    }
    start_cv.notify_all();
    for (auto& t : workers) {
        t.join();
    }

    CHECK(FlightProbe::calls().load() == 1);
    for (const auto& r : results) {
        CHECK(r.backend_identity.is_null());
        REQUIRE(r.reason.has_value());
        CHECK(r.reason->find("GGUF file changed while measuring identity") != std::string::npos);
    }

    // Nothing was cached from the failure: the next call (file now stable) hashes again and succeeds.
    const IdentityResult again = flight_identity(file.path_string());
    CHECK(again.backend_identity.is_object());
    CHECK(FlightProbe::calls().load() == 2);
}

TEST_CASE("identity: a follower whose file stat differs from the leader retries and reports the change") {
    FlightObserverReset reset_guard;
    const std::string bytes = build_complete_synthetic_gguf({"<s>", "alpha", "one", "</s>"}, "{{ prompt }}", "payload");
    TempGgufFile file(bytes);
    FlightProbe::reset(file.path_string());
    const auto original_mtime = std::filesystem::last_write_time(file.path);
    set_gguf_hash_observer_for_test(&FlightProbe::park_first_hash);

    IdentityResult leader_result;
    std::thread leader([&] { leader_result = flight_identity(file.path_string()); });
    for (int i = 0; i < 10000 && !FlightProbe::in_hash().load(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    REQUIRE(FlightProbe::in_hash().load());

    // The leader is registered and parked mid-hash. Move the mtime so the follower's stat differs, then put
    // it back before releasing the leader so the leader's own post-hash check still passes.
    std::filesystem::last_write_time(file.path, original_mtime + std::chrono::hours(1));
    IdentityResult follower_result;
    std::thread follower([&] { follower_result = flight_identity(file.path_string()); });
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    std::filesystem::last_write_time(file.path, original_mtime);
    FlightProbe::release().store(true);
    leader.join();
    follower.join();

    REQUIRE(leader_result.backend_identity.is_object());
    CHECK(leader_result.backend_identity.find("model_digest")->as_string() == sha256_hex(bytes));
    // The follower discarded the leader's outcome (different size/mtime), measured the file itself on its
    // second attempt (second hash) and found it changed under it.
    CHECK(follower_result.backend_identity.is_null());
    REQUIRE(follower_result.reason.has_value());
    CHECK(follower_result.reason->find("GGUF file changed while measuring identity") != std::string::npos);
    CHECK(FlightProbe::calls().load() == 2);

    // The leader's entry (original mtime) was cached: a later call does not hash again.
    CHECK(flight_identity(file.path_string()).backend_identity.is_object());
    CHECK(FlightProbe::calls().load() == 2);
}

TEST_CASE("identity: a throwing measurement wakes followers with the aborted reason and clears the flight") {
    FlightObserverReset reset_guard;
    const std::string bytes = build_complete_synthetic_gguf({"<s>", "alpha", "one", "</s>"}, "{{ prompt }}", "payload");
    TempGgufFile file(bytes);
    FlightProbe::reset(file.path_string());
    set_gguf_hash_observer_for_test(&FlightProbe::throw_during_first_hash);

    constexpr int kParallel = 6;
    std::vector<IdentityResult> results(kParallel);
    std::atomic<int> thrown{0};
    std::mutex start_mu;
    std::condition_variable start_cv;
    int ready = 0;
    bool go = false;
    std::vector<std::thread> workers;
    for (int i = 0; i < kParallel; ++i) {
        workers.emplace_back([&, i] {
            {
                std::unique_lock<std::mutex> lk(start_mu);
                if (++ready == kParallel) {
                    start_cv.notify_all();
                }
                start_cv.wait(lk, [&] { return go; });
            }
            try {
                results[static_cast<std::size_t>(i)] = flight_identity(file.path_string());
            } catch (const std::runtime_error&) {
                thrown.fetch_add(1);
            }
        });
    }
    {
        std::unique_lock<std::mutex> lk(start_mu);
        start_cv.wait(lk, [&] { return ready == kParallel; });
        go = true;
    }
    start_cv.notify_all();
    for (auto& t : workers) {
        t.join();
    }

    CHECK(thrown.load() == 1);
    CHECK(FlightProbe::calls().load() == 1);
    int aborted = 0;
    for (const auto& r : results) {
        if (r.reason.has_value()) {
            CHECK(r.backend_identity.is_null());
            CHECK(r.reason->find("GGUF identity measurement aborted unexpectedly") != std::string::npos);
            ++aborted;
        }
    }
    CHECK(aborted == kParallel - 1);

    // The aborted flight was removed and nothing was cached: the next call measures afresh and succeeds.
    const IdentityResult again = flight_identity(file.path_string());
    CHECK(again.backend_identity.is_object());
    CHECK(FlightProbe::calls().load() == 2);
}

#endif  // SONDER_INFERENCE_TEST_HOOKS

namespace {

std::vector<std::pair<std::string, std::string>> parse_unit_sse(const std::string& body) {
    std::vector<std::pair<std::string, std::string>> out;
    std::size_t pos = 0;
    while (pos < body.size()) {
        const std::size_t end = body.find("\n\n", pos);
        const std::string block =
            end == std::string::npos ? body.substr(pos) : body.substr(pos, end - pos);
        pos = end == std::string::npos ? body.size() : end + 2;
        if (block.empty()) continue;
        std::string ev;
        std::string data;
        std::size_t line_pos = 0;
        while (line_pos < block.size()) {
            const std::size_t nl = block.find('\n', line_pos);
            std::string line =
                nl == std::string::npos ? block.substr(line_pos) : block.substr(line_pos, nl - line_pos);
            line_pos = nl == std::string::npos ? block.size() : nl + 1;
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.rfind("event: ", 0) == 0) {
                ev = line.substr(7);
            } else if (line.rfind("data: ", 0) == 0) {
                if (!data.empty()) data.push_back('\n');
                data += line.substr(6);
            }
        }
        if (!data.empty()) out.emplace_back(std::move(ev), std::move(data));
    }
    return out;
}

}  // namespace

TEST_CASE("responses_handler streaming: emits reasoning summary SSE item and delta events before visible text") {
    struct ReasoningStreamBackend final : Backend {
        struct ModelImpl final : BackendModel {
            ModelDescriptor desc;
            ModelImpl() {
                desc.name = "reason:test";
                desc.backend = "reason-test";
                desc.context_length = 4096;
            }
            const ModelDescriptor& descriptor() const override { return desc; }
            bool has_native_chat() const override { return true; }
            Result<GenerateStats> generate(const GenerateRequest&, const CancellationToken&,
                                           const TokenCallback&) override {
                return Status(ErrorCode::unsupported, "unused");
            }
            Result<GenerateStats> chat(const ChatRequest&, const CancellationToken&,
                                       const TokenCallback& on_chunk) override {
                if (on_chunk) {
                    TokenChunk c0;
                    c0.index = 0;
                    c0.reasoning = "step one ";
                    (void)on_chunk(c0);
                    TokenChunk c1;
                    c1.index = 1;
                    c1.reasoning = "step two";
                    (void)on_chunk(c1);
                    TokenChunk c2{"final answer", 2};
                    (void)on_chunk(c2);
                }
                GenerateStats st;
                st.prompt_tokens = 5;
                st.completion_tokens = 3;
                st.chunks = 3;
                st.token_counts_from_backend = true;
                st.stop_reason = StopReason::end_of_sequence;
                return st;
            }
        };
        std::shared_ptr<ModelImpl> model = std::make_shared<ModelImpl>();
        std::string name() const override { return "reason-test"; }
        std::string description() const override { return "reasoning stream backend"; }
        BackendCapabilities capabilities() const override {
            return BackendCapabilities{}.add(Capability::streaming);
        }
        Result<std::string> probe() override { return std::string("reason-1"); }
        Result<std::vector<ModelDescriptor>> list_models() override {
            return std::vector<ModelDescriptor>{model->descriptor()};
        }
        Result<std::shared_ptr<BackendModel>> load_model(const ModelLoadOptions&) override {
            return std::static_pointer_cast<BackendModel>(model);
        }
    };

    auto be = std::make_shared<ReasoningStreamBackend>();
    auto opts = server_test::Fixture::defaults();
    opts.models = {"reason:test"};
    opts.backend.backend.clear();
    opts.backend_instance = be;
    server_test::Fixture f(opts);

    const server_test::Reply r =
        server_test::post(f.port, "/v1/responses", R"({"model":"reason:test","input":"solve","stream":true})");
    REQUIRE_MESSAGE(r.status == 200, r.body);
    const auto frames = parse_unit_sse(r.body);

    int item_added_pos = -1;
    int part_added_pos = -1;
    int first_delta_pos = -1;
    int text_done_pos = -1;
    int part_done_pos = -1;
    int item_done_pos = -1;
    int visible_delta_pos = -1;
    std::string streamed_reasoning;
    std::string streamed_rs_id;
    std::int64_t streamed_rs_idx = -1;
    json::Array final_output;

    for (std::size_t i = 0; i < frames.size(); ++i) {
        const auto& [ev, data] = frames[i];
        auto p = json::parse(data);
        REQUIRE(p.ok());
        const int pos = static_cast<int>(i);
        if (ev == "response.output_item.added" &&
            p.value().find("item")->find("type")->as_string() == "reasoning") {
            item_added_pos = pos;
            streamed_rs_id = p.value().find("item")->find("id")->as_string();
            streamed_rs_idx = p.value().find("output_index")->as_int();
        } else if (ev == "response.reasoning_summary_part.added") {
            part_added_pos = pos;
        } else if (ev == "response.reasoning_summary_text.delta") {
            if (first_delta_pos < 0) first_delta_pos = pos;
            streamed_reasoning += p.value().find("delta")->as_string();
            CHECK(p.value().find("item_id")->as_string() == streamed_rs_id);
            CHECK(p.value().find("output_index")->as_int() == streamed_rs_idx);
        } else if (ev == "response.reasoning_summary_text.done") {
            text_done_pos = pos;
            CHECK(p.value().find("text")->as_string() == "step one step two");
        } else if (ev == "response.reasoning_summary_part.done") {
            part_done_pos = pos;
        } else if (ev == "response.output_item.done" &&
                   p.value().find("item")->find("type")->as_string() == "reasoning") {
            item_done_pos = pos;
        } else if (ev == "response.output_text.delta") {
            if (visible_delta_pos < 0) visible_delta_pos = pos;
        } else if (ev == "response.completed") {
            final_output = p.value().find("response")->find("output")->as_array();
        }
    }

    CHECK(item_added_pos > 0);
    CHECK(part_added_pos > item_added_pos);
    CHECK(first_delta_pos > part_added_pos);
    CHECK(streamed_reasoning == "step one step two");
    CHECK(text_done_pos > first_delta_pos);
    CHECK(part_done_pos > text_done_pos);
    CHECK(item_done_pos > part_done_pos);
    CHECK(visible_delta_pos > item_done_pos);
    REQUIRE(final_output.size() >= 2u);
    CHECK(streamed_rs_idx == 0);
    CHECK(final_output[0].find("id")->as_string() == streamed_rs_id);
    CHECK(final_output[0].find("type")->as_string() == "reasoning");
}
