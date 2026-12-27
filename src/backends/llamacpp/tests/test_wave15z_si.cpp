// Wave-15Z CTest verification suite covering:
//   1) Shared-library Win32 Winsock linkage (ws2_32 linked on sonder_llamacpp_tests).
//   2) ConcurrentSpecCostGate -> ConcurrentSpecCostDiagnostics -> AggregateModelBackendStats
//      -> BuildConcurrentSpecCostGateDiagnosticsJson -> loopback GET /v1/sonder/health
//      additive `concurrent_spec_cost_gate` object, non-finite sanitization, regression trip
//      + cooldown decrement, and closed schema preservation (9-key backend_identity,
//      11-key /v1/sonder/kv-prefix/inspect, and Observatory closed sub-object keysets).
//   3) All 5 wired C++ header AST orphans:
//        - CplmHead::use_parallel_ocsr14_decoder()
//        - CplmHead::inv_freq_sym()
//        - CplmHead::inv_freq_ind()
//        - GraphTelemetryAggregator::EvalCount()
//        - sonder::inference::net::TlsOptions::has_pin()

#include <doctest/doctest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <process.h>
#include <winsock2.h>
#include <ws2tcpip.h>
#ifdef FormatMessage
#undef FormatMessage
#endif
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include "cplm_sidecar.hpp"
#include "graph_telemetry.hpp"
#include "net/http_client.hpp"
#include "net/tls.hpp"
#include "sonder/backends/llamacpp/llamacpp_backend.h"
#include "sonder/inference/backend.hpp"
#include "sonder/inference/backends/llamacpp.hpp"
#include "sonder/inference/json.hpp"
#include "sonder/inference/server.hpp"
#include "speculation_transition.hpp"
#include "wave15k_diag_helpers.hpp"

namespace {

using namespace sonder::backends::llamacpp;
namespace si = sonder::inference;
namespace srv = sonder::inference::server;
namespace json = sonder::inference::json;
namespace net = sonder::inference::net;

std::string PathToUtf8(const std::filesystem::path& p) {
    const std::u8string u = p.u8string();
    return std::string(reinterpret_cast<const char*>(u.data()), u.size());
}

class TempDir {
public:
    TempDir() {
        static std::atomic<std::uint64_t> seq{0};
#if defined(_WIN32)
        const auto pid = static_cast<std::uint64_t>(_getpid());
#else
        const auto pid = static_cast<std::uint64_t>(getpid());
#endif
        const auto base = std::filesystem::temp_directory_path();
        for (int attempt = 0; attempt < 1024; ++attempt) {
            const auto ticks = static_cast<std::uint64_t>(
                std::chrono::steady_clock::now().time_since_epoch().count());
            const auto candidate =
                base / ("sonder-w15z-" + std::to_string(pid) + "-" +
                        std::to_string(ticks) + "-" +
                        std::to_string(seq.fetch_add(1u, std::memory_order_relaxed)));
            std::error_code ec;
            if (std::filesystem::create_directory(candidate, ec)) {
                dir_ = candidate;
                return;
            }
            if (ec && ec != std::errc::file_exists) {
                FAIL("TempDir create_directory failed: " << ec.message());
            }
        }
        FAIL("TempDir failed to allocate a unique directory");
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(dir_, ec);
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
    [[nodiscard]] std::filesystem::path path() const { return dir_; }
    [[nodiscard]] std::filesystem::path file(const std::string& name) const { return dir_ / name; }

private:
    std::filesystem::path dir_;
};

void PushU32(std::vector<std::uint8_t>& b, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFu));
}
void PushI32(std::vector<std::uint8_t>& b, std::int32_t v) { PushU32(b, static_cast<std::uint32_t>(v)); }
void PushU64(std::vector<std::uint8_t>& b, std::uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFu));
}
void PushF32(std::vector<std::uint8_t>& b, float v) {
    std::uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    PushU32(b, u);
}
void PushStr(std::vector<std::uint8_t>& b, std::string_view s) {
    PushU64(b, static_cast<std::uint64_t>(s.size()));
    b.insert(b.end(), s.begin(), s.end());
}
void KvU32(std::vector<std::uint8_t>& b, std::string_view k, std::uint32_t v) {
    PushStr(b, k);
    PushU32(b, 4u);
    PushU32(b, v);
}
void KvF32(std::vector<std::uint8_t>& b, std::string_view k, float v) {
    PushStr(b, k);
    PushU32(b, 6u);
    PushF32(b, v);
}
void KvBool(std::vector<std::uint8_t>& b, std::string_view k, bool v) {
    PushStr(b, k);
    PushU32(b, 7u);
    b.push_back(v ? 1u : 0u);
}
void KvStr(std::vector<std::uint8_t>& b, std::string_view k, std::string_view v) {
    PushStr(b, k);
    PushU32(b, 8u);
    PushStr(b, v);
}
void KvStrArr(std::vector<std::uint8_t>& b, std::string_view k, const std::vector<std::string>& vals) {
    PushStr(b, k);
    PushU32(b, 9u);
    PushU32(b, 8u);
    PushU64(b, static_cast<std::uint64_t>(vals.size()));
    for (const auto& s : vals) PushStr(b, s);
}
void KvF32Arr(std::vector<std::uint8_t>& b, std::string_view k, const std::vector<float>& vals) {
    PushStr(b, k);
    PushU32(b, 9u);
    PushU32(b, 6u);
    PushU64(b, static_cast<std::uint64_t>(vals.size()));
    for (float v : vals) PushF32(b, v);
}
void KvI32Arr(std::vector<std::uint8_t>& b, std::string_view k, const std::vector<std::int32_t>& vals) {
    PushStr(b, k);
    PushU32(b, 9u);
    PushU32(b, 5u);
    PushU64(b, static_cast<std::uint64_t>(vals.size()));
    for (std::int32_t v : vals) PushI32(b, v);
}

struct TensorSpec {
    std::string name;
    std::vector<std::uint64_t> shape;
};

std::filesystem::path WriteSyntheticLlamaGguf(const TempDir& dir, const std::string& filename) {
    constexpr std::uint64_t kAlign = 32u;
    constexpr std::uint64_t kDim = 64u;
    constexpr std::uint64_t kFf = 128u;
    constexpr std::uint64_t kVocab = 320u;

    std::vector<std::string> tokens;
    std::vector<std::int32_t> types;
    tokens.reserve(kVocab);
    types.reserve(kVocab);
    tokens.emplace_back("<unk>");
    types.push_back(2);
    tokens.emplace_back("<s>");
    types.push_back(3);
    tokens.emplace_back("</s>");
    types.push_back(3);
    for (int i = 0; i < 256; ++i) {
        char buf[16];
        std::snprintf(buf, sizeof(buf), "<0x%02X>", i);
        tokens.emplace_back(buf);
        types.push_back(6);
    }
    for (int i = 32; i < 93; ++i) {
        tokens.emplace_back(1, static_cast<char>(i));
        types.push_back(1);
    }
    std::vector<float> scores(kVocab, 0.0F);

    const std::vector<TensorSpec> tensors = {
        {"token_embd.weight", {kDim, kVocab}},
        {"output_norm.weight", {kDim}},
        {"output.weight", {kDim, kVocab}},
        {"blk.0.attn_norm.weight", {kDim}},
        {"blk.0.attn_q.weight", {kDim, kDim}},
        {"blk.0.attn_k.weight", {kDim, kDim}},
        {"blk.0.attn_v.weight", {kDim, kDim}},
        {"blk.0.attn_output.weight", {kDim, kDim}},
        {"blk.0.ffn_norm.weight", {kDim}},
        {"blk.0.ffn_gate.weight", {kDim, kFf}},
        {"blk.0.ffn_down.weight", {kFf, kDim}},
        {"blk.0.ffn_up.weight", {kDim, kFf}},
    };

    std::vector<std::uint8_t> hdr;
    hdr.reserve(16384);
    hdr.push_back('G');
    hdr.push_back('G');
    hdr.push_back('U');
    hdr.push_back('F');
    PushU32(hdr, 3u);
    PushU64(hdr, static_cast<std::uint64_t>(tensors.size()));
    PushU64(hdr, 24u);

    KvStr(hdr, "general.architecture", "llama");
    KvStr(hdr, "general.name", "wave15z synthetic llama");
    KvU32(hdr, "general.alignment", static_cast<std::uint32_t>(kAlign));
    KvU32(hdr, "general.file_type", 0u);
    KvU32(hdr, "llama.context_length", 256u);
    KvU32(hdr, "llama.embedding_length", static_cast<std::uint32_t>(kDim));
    KvU32(hdr, "llama.block_count", 1u);
    KvU32(hdr, "llama.feed_forward_length", static_cast<std::uint32_t>(kFf));
    KvU32(hdr, "llama.attention.head_count", 4u);
    KvU32(hdr, "llama.attention.head_count_kv", 4u);
    KvF32(hdr, "llama.attention.layer_norm_rms_epsilon", 1.0e-5F);
    KvU32(hdr, "llama.rope.dimension_count", 16u);
    KvF32(hdr, "llama.rope.freq_base", 10000.0F);
    KvStr(hdr, "tokenizer.ggml.model", "llama");
    KvStrArr(hdr, "tokenizer.ggml.tokens", tokens);
    KvF32Arr(hdr, "tokenizer.ggml.scores", scores);
    KvI32Arr(hdr, "tokenizer.ggml.token_type", types);
    KvU32(hdr, "tokenizer.ggml.unknown_token_id", 0u);
    KvU32(hdr, "tokenizer.ggml.bos_token_id", 1u);
    KvU32(hdr, "tokenizer.ggml.eos_token_id", 2u);
    KvBool(hdr, "tokenizer.ggml.add_bos_token", false);
    KvBool(hdr, "tokenizer.ggml.add_eos_token", false);
    KvBool(hdr, "tokenizer.ggml.add_space_prefix", false);
    KvStr(hdr, "tokenizer.chat_template", "{% for m in messages %}{{ m.content }}{% endfor %}");

    auto align_up = [](std::uint64_t x) -> std::uint64_t {
        return (x + kAlign - 1u) / kAlign * kAlign;
    };

    std::uint64_t offset = 0u;
    for (const auto& t : tensors) {
        PushStr(hdr, t.name);
        PushU32(hdr, static_cast<std::uint32_t>(t.shape.size()));
        for (std::uint64_t d : t.shape) PushU64(hdr, d);
        PushU32(hdr, 0u);  // F32
        PushU64(hdr, offset);
        std::uint64_t elems = 1u;
        for (std::uint64_t d : t.shape) elems *= d;
        offset = align_up(offset + elems * 4u);
    }
    while (hdr.size() % kAlign != 0u) hdr.push_back(0u);

    const std::filesystem::path path = dir.file(filename);
    std::ofstream out(path, std::ios::binary);
    REQUIRE(out.good());
    out.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));

    std::uint32_t rng = 1526u;
    auto next_f32 = [&]() -> float {
        rng = rng * 1664525u + 1013904223u;
        const float u = static_cast<float>(rng & 0xFFFFu) / 32768.0F - 1.0F;
        return u * 0.02F;
    };

    std::vector<std::uint8_t> buf;
    for (const auto& t : tensors) {
        std::uint64_t elems = 1u;
        for (std::uint64_t d : t.shape) elems *= d;
        const std::uint64_t padded = align_up(elems * 4u);
        buf.assign(static_cast<std::size_t>(padded), 0u);
        const bool is_norm = (t.name.find("norm") != std::string::npos);
        for (std::uint64_t i = 0; i < elems; ++i) {
            const float v = is_norm ? 1.0F : next_f32();
            std::memcpy(buf.data() + i * 4u, &v, 4u);
        }
        out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    }
    REQUIRE(out.good());
    return path;
}

struct HttpReply {
    int status = 0;
    std::string body;
};

HttpReply SendRawHttp(std::uint16_t port, const std::string& raw_request) {
    HttpReply out{};
#if defined(_WIN32)
    struct ScopedWsa {
        bool active = false;
        ~ScopedWsa() noexcept {
            if (active) WSACleanup();
        }
    };
    struct ScopedSocket {
        SOCKET fd = INVALID_SOCKET;
        ~ScopedSocket() noexcept {
            if (fd != INVALID_SOCKET) closesocket(fd);
        }
    };
    WSADATA wsa{};
    const ScopedWsa wsa_guard{WSAStartup(MAKEWORD(2, 2), &wsa) == 0};
    REQUIRE(wsa_guard.active);
    const ScopedSocket sock{socket(AF_INET, SOCK_STREAM, IPPROTO_TCP)};
    REQUIRE(sock.fd != INVALID_SOCKET);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    REQUIRE(inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) == 1);
    REQUIRE(connect(sock.fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == 0);

    std::size_t sent = 0u;
    while (sent < raw_request.size()) {
        const int chunk = static_cast<int>(std::min<std::size_t>(
            raw_request.size() - sent,
            static_cast<std::size_t>(std::numeric_limits<int>::max())));
        const int n = send(sock.fd, raw_request.data() + sent, chunk, 0);
        REQUIRE(n > 0);
        sent += static_cast<std::size_t>(n);
    }
    std::string raw;
    char buf[4096];
    for (;;) {
        const int n = recv(sock.fd, buf, static_cast<int>(sizeof(buf)), 0);
        if (n <= 0) break;
        raw.append(buf, static_cast<std::size_t>(n));
    }
#else
    struct ScopedFd {
        int fd = -1;
        ~ScopedFd() noexcept {
            if (fd >= 0) close(fd);
        }
    };
    const ScopedFd sock{socket(AF_INET, SOCK_STREAM, 0)};
    REQUIRE(sock.fd >= 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    REQUIRE(inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) == 1);
    REQUIRE(connect(sock.fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == 0);

    std::size_t sent = 0u;
    while (sent < raw_request.size()) {
        const ssize_t n = send(sock.fd, raw_request.data() + sent, raw_request.size() - sent, 0);
        REQUIRE(n > 0);
        sent += static_cast<std::size_t>(n);
    }
    std::string raw;
    char buf[4096];
    for (;;) {
        const ssize_t n = recv(sock.fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        raw.append(buf, static_cast<std::size_t>(n));
    }
#endif
    const auto sep = raw.find("\r\n\r\n");
    if (sep != std::string::npos && raw.rfind("HTTP/1.1 ", 0) == 0) {
        out.status = std::atoi(raw.c_str() + 9);
        out.body = raw.substr(sep + 4u);
    }
    return out;
}

HttpReply HttpGet(std::uint16_t port, const std::string& path, const std::string& token) {
    const std::string req =
        "GET " + path + " HTTP/1.1\r\n"
        "Host: 127.0.0.1\r\n"
        "Authorization: Bearer " + token + "\r\n"
        "Connection: close\r\n\r\n";
    return SendRawHttp(port, req);
}

#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
HttpReply HttpPost(std::uint16_t port, const std::string& path, const std::string& body,
                   const std::string& token) {
    const std::string req =
        "POST " + path + " HTTP/1.1\r\n"
        "Host: 127.0.0.1\r\n"
        "Authorization: Bearer " + token + "\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: " + std::to_string(body.size()) + "\r\n"
        "Connection: close\r\n\r\n" + body;
    return SendRawHttp(port, req);
}
#endif

void CheckCostGateObject(const json::Object& obj) {
    CHECK(obj.size() == 7u);
    for (const char* k : {"plain_ms_per_tok_ema", "spec_ms_per_tok_ema"}) {
        const auto* v = obj.find(k);
        REQUIRE_MESSAGE(v != nullptr, k);
        CHECK_MESSAGE(v->is_number(), k);
        CHECK_MESSAGE(std::isfinite(v->as_double(-1.0)), k);
        CHECK_MESSAGE(v->as_double(-1.0) >= 0.0, k);
    }
    for (const char* k : {"plain_samples", "spec_samples", "regression_trips", "cooldown_remaining"}) {
        const auto* v = obj.find(k);
        REQUIRE_MESSAGE(v != nullptr, k);
        CHECK_MESSAGE(v->is_integer(), k);
        CHECK_MESSAGE(v->as_int(-1) >= 0, k);
    }
    const auto* reg = obj.find("regressed");
    REQUIRE(reg != nullptr);
    CHECK(reg->is_bool());
}

}  // namespace

TEST_CASE("wave15z: ConcurrentSpecCostGate diagnostics, aggregation, non-finite immunity, and JSON") {
    ConcurrentSpecCostGate gate;
    ConcurrentSpecPolicy policy{};
    policy.enabled = true;
    policy.min_cost_samples = 2u;
    policy.verify_regression_ratio = 1.05;
    policy.regression_cooldown_steps = 3u;

    // Non-finite / zero-token inputs must be ignored cleanly.
    gate.ObservePlainStep(std::numeric_limits<double>::quiet_NaN(), 2u);
    gate.ObservePlainStep(std::numeric_limits<double>::infinity(), 2u);
    gate.ObservePlainStep(-5.0, 2u);
    gate.ObservePlainStep(10.0, 0u);
    CHECK(gate.plain_samples() == 0u);
    CHECK(gate.plain_ms_per_tok_ema() == 0.0);

    // Build baseline plain cost: 2 samples at 10 ms/tok.
    gate.ObservePlainStep(20.0, 2u);
    gate.ObservePlainStep(20.0, 2u);
    CHECK(gate.plain_samples() == 2u);

    // Speculative steps noticeably slower (30 ms/tok) trip regression cooldown.
    CHECK_FALSE(gate.ObserveSpecStep(60.0, 2u, 2u, 2u, policy));
    CHECK(gate.ObserveSpecStep(60.0, 2u, 2u, 2u, policy));
    const ConcurrentSpecCostSnapshot tripped = gate.Snapshot();
    CHECK(tripped.plain_samples == 2u);
    CHECK(tripped.spec_samples == 2u);
    CHECK(tripped.regression_trips == 1u);
    CHECK(tripped.cooldown_remaining == 3u);
    CHECK(tripped.regressed);
    CHECK(tripped.plain_ms_per_tok_ema == doctest::Approx(10.0));
    CHECK(tripped.spec_ms_per_tok_ema == doctest::Approx(30.0));

    // Cooldown decrements cleanly on plain steps.
    gate.NotePlainStepInCooldown();
    CHECK(gate.Snapshot().cooldown_remaining == 2u);
    CHECK(gate.Snapshot().regressed);
    gate.NotePlainStepInCooldown();
    gate.NotePlainStepInCooldown();
    CHECK(gate.Snapshot().cooldown_remaining == 0u);
    CHECK_FALSE(gate.Snapshot().regressed);

    // Multi-model AggregateModelBackendStats: weighted EMA, order-independence, saturation, NaN immunity.
    ModelBackendStatsSnapshot s_a{};
    s_a.model_id = 1u;
    s_a.concurrent_spec_cost_gate.plain_ms_per_tok_ema = 10.0;
    s_a.concurrent_spec_cost_gate.spec_ms_per_tok_ema = 20.0;
    s_a.concurrent_spec_cost_gate.plain_samples = 2u;
    s_a.concurrent_spec_cost_gate.spec_samples = 1u;
    s_a.concurrent_spec_cost_gate.regression_trips = 1u;
    s_a.concurrent_spec_cost_gate.cooldown_remaining = 4u;
    s_a.concurrent_spec_cost_gate.regressed = true;

    ModelBackendStatsSnapshot s_b{};
    s_b.model_id = 2u;
    s_b.concurrent_spec_cost_gate.plain_ms_per_tok_ema = 20.0;
    s_b.concurrent_spec_cost_gate.spec_ms_per_tok_ema = 5.0;
    s_b.concurrent_spec_cost_gate.plain_samples = 2u;
    s_b.concurrent_spec_cost_gate.spec_samples = 3u;
    s_b.concurrent_spec_cost_gate.regression_trips = 2u;
    s_b.concurrent_spec_cost_gate.cooldown_remaining = 1u;
    s_b.concurrent_spec_cost_gate.regressed = false;

    const ModelBackendStatsSnapshot ab[2] = {s_a, s_b};
    const ModelBackendStatsSnapshot ba[2] = {s_b, s_a};
    const auto agg_ab = AggregateModelBackendStats(ab);
    const auto agg_ba = AggregateModelBackendStats(ba);
    CHECK(agg_ab.concurrent_spec_cost_gate.plain_ms_per_tok_ema == doctest::Approx(15.0));
    CHECK(agg_ba.concurrent_spec_cost_gate.plain_ms_per_tok_ema == doctest::Approx(15.0));
    CHECK(agg_ab.concurrent_spec_cost_gate.spec_ms_per_tok_ema == doctest::Approx(8.75));
    CHECK(agg_ba.concurrent_spec_cost_gate.spec_ms_per_tok_ema == doctest::Approx(8.75));
    CHECK(agg_ab.concurrent_spec_cost_gate.plain_samples == 4u);
    CHECK(agg_ab.concurrent_spec_cost_gate.spec_samples == 4u);
    CHECK(agg_ab.concurrent_spec_cost_gate.regression_trips == 3u);
    CHECK(agg_ab.concurrent_spec_cost_gate.cooldown_remaining == 4u);
    CHECK(agg_ab.concurrent_spec_cost_gate.regressed);

    // Non-finite values in JSON helper and aggregator sanitize cleanly to 0.0.
    ConcurrentSpecCostDiagnostics dirty{};
    dirty.plain_ms_per_tok_ema = std::numeric_limits<double>::quiet_NaN();
    dirty.spec_ms_per_tok_ema = std::numeric_limits<double>::infinity();
    dirty.plain_samples = 3u;
    dirty.spec_samples = 4u;
    dirty.regression_trips = 2u;
    dirty.cooldown_remaining = 5u;
    dirty.regressed = true;
    const json::Object dirty_json = BuildConcurrentSpecCostGateDiagnosticsJson(dirty);
    CheckCostGateObject(dirty_json);
    CHECK(dirty_json.find("plain_ms_per_tok_ema")->as_double(-1.0) == 0.0);
    CHECK(dirty_json.find("spec_ms_per_tok_ema")->as_double(-1.0) == 0.0);
    CHECK(dirty_json.find("plain_samples")->as_int(-1) == 3);
    CHECK(dirty_json.find("spec_samples")->as_int(-1) == 4);
    CHECK(dirty_json.find("regression_trips")->as_int(-1) == 2);
    CHECK(dirty_json.find("cooldown_remaining")->as_int(-1) == 5);
    CHECK(dirty_json.find("regressed")->as_bool());

    ModelBackendStatsSnapshot s_nan{};
    s_nan.concurrent_spec_cost_gate = dirty;
    const auto agg_nan = AggregateModelBackendStats(std::span<const ModelBackendStatsSnapshot>(&s_nan, 1u));
    CHECK(agg_nan.concurrent_spec_cost_gate.plain_ms_per_tok_ema == 0.0);
    CHECK(agg_nan.concurrent_spec_cost_gate.spec_ms_per_tok_ema == 0.0);

    // Saturation check on uint32 counters.
    ModelBackendStatsSnapshot s_max1{}, s_max2{};
    s_max1.concurrent_spec_cost_gate.plain_samples = std::numeric_limits<std::uint32_t>::max();
    s_max2.concurrent_spec_cost_gate.plain_samples = 7u;
    s_max1.concurrent_spec_cost_gate.spec_samples = std::numeric_limits<std::uint32_t>::max();
    s_max2.concurrent_spec_cost_gate.spec_samples = 9u;
    s_max1.concurrent_spec_cost_gate.regression_trips = std::numeric_limits<std::uint32_t>::max();
    s_max2.concurrent_spec_cost_gate.regression_trips = 3u;
    const ModelBackendStatsSnapshot sat[2] = {s_max1, s_max2};
    const auto agg_sat = AggregateModelBackendStats(sat);
    CHECK(agg_sat.concurrent_spec_cost_gate.plain_samples == std::numeric_limits<std::uint32_t>::max());
    CHECK(agg_sat.concurrent_spec_cost_gate.spec_samples == std::numeric_limits<std::uint32_t>::max());
    CHECK(agg_sat.concurrent_spec_cost_gate.regression_trips == std::numeric_limits<std::uint32_t>::max());
}

TEST_CASE("wave15z: loopback /v1/sonder/health exposes concurrent_spec_cost_gate and preserves closed schemas") {
    TempDir tmp;
    const std::filesystem::path gguf_path_fs = WriteSyntheticLlamaGguf(tmp, "wave15z-tiny.gguf");
    const std::string gguf_path = PathToUtf8(gguf_path_fs);

    si::LlamaCppBackendOptions bopts;
    bopts.model_dirs = {PathToUtf8(tmp.path())};
    bopts.gpu_layers = 0;
    bopts.threads = 2;
    bopts.context_length = 64;
    bopts.batch_size = 16;
    bopts.ubatch_size = 16;
    bopts.use_mmap = false;
    auto core = si::make_llamacpp_backend(bopts);
    REQUIRE(core != nullptr);

    srv::ServerOptions sopts;
    sopts.host = "127.0.0.1";
    sopts.port = 0;
    sopts.token = "w15z-secret-token";
    sopts.backend_instance = core;
    sopts.models = {gguf_path};
    sopts.device = "cpu:0";
    sopts.scheduler = srv::SchedulerPolicy::off;

    srv::Server server(sopts);
    const auto st = server.start();
    REQUIRE_MESSAGE(st.ok(), st.message());
    const std::uint16_t port = server.port();

    // 1. /v1/sonder/health exposes additive concurrent_spec_cost_gate on both
    //    backends[0].runtime.diagnostics and top-level diagnostics without mutating
    //    Observatory's closed sub-object keysets.
    const HttpReply hz = HttpGet(port, "/v1/sonder/health", sopts.token);
    REQUIRE(hz.status == 200);
    const auto hz_parsed = json::parse(hz.body);
    REQUIRE(hz_parsed.ok());
    const json::Object& hz_obj = hz_parsed.value().as_object();

    const auto* backends_v = hz_obj.find("backends");
    REQUIRE(backends_v != nullptr);
    REQUIRE(backends_v->is_array());
    REQUIRE_FALSE(backends_v->as_array().empty());
    const json::Object& be0 = backends_v->as_array()[0].as_object();
    REQUIRE(be0.find("name") != nullptr);
    CHECK(be0.find("name")->as_string() == "llamacpp");
    const auto* runtime_v = be0.find("runtime");
    REQUIRE(runtime_v != nullptr);
    REQUIRE(runtime_v->is_object());
    const auto* rtd_v = runtime_v->as_object().find("diagnostics");
    REQUIRE(rtd_v != nullptr);
    REQUIRE(rtd_v->is_object());
    const json::Object& rtd = rtd_v->as_object();

    const auto* cg_v = rtd.find("concurrent_spec_cost_gate");
    REQUIRE(cg_v != nullptr);
    REQUIRE(cg_v->is_object());
    CheckCostGateObject(cg_v->as_object());

    const auto* top_diag_v = hz_obj.find("diagnostics");
    REQUIRE(top_diag_v != nullptr);
    REQUIRE(top_diag_v->is_object());
    const auto* top_cg_v = top_diag_v->as_object().find("concurrent_spec_cost_gate");
    REQUIRE(top_cg_v != nullptr);
    REQUIRE(top_cg_v->is_object());
    CheckCostGateObject(top_cg_v->as_object());

    // Closed Observatory sub-objects must not gain extra keys.
    REQUIRE(rtd.find("fused_q4_cpu_moe_swiglu") != nullptr);
    CHECK(rtd.find("fused_q4_cpu_moe_swiglu")->as_object().size() == 7u);
    REQUIRE(rtd.find("prefix_coalescer") != nullptr);
    CHECK(rtd.find("prefix_coalescer")->as_object().size() == 9u);
    REQUIRE(rtd.find("fused_q8_lm_head") != nullptr);
    CHECK(rtd.find("fused_q8_lm_head")->as_object().size() == 9u);
    REQUIRE(rtd.find("tree_draft_verify") != nullptr);
    CHECK(rtd.find("tree_draft_verify")->as_object().size() == 5u);

    // 2. Closed 9-key backend_identity preserved.
    const HttpReply id = HttpGet(port, "/v1/sonder/identity", sopts.token);
    REQUIRE(id.status == 200);
    const auto id_parsed = json::parse(id.body);
    REQUIRE(id_parsed.ok());
    const auto* bi_v = id_parsed.value().as_object().find("backend_identity");
    REQUIRE(bi_v != nullptr);
    REQUIRE(bi_v->is_object());
    CHECK(bi_v->as_object().size() == 9u);
    CHECK(bi_v->as_object().find("concurrent_spec_cost_gate") == nullptr);

#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
    // 3. Closed 11-key /v1/sonder/kv-prefix/inspect preserved.
    const std::string served_id = gguf_path_fs.filename().string();
    const std::string p_hex(64u, 'a');
    const std::string s_hex(64u, 'b');
    const std::string cal_hex(64u, 'c');
    const std::string pfx_hex(64u, 'd');

    si::LlamaCppVerifiedPrefixBinding bind{};
    bind.principal = p_hex;
    bind.scope = s_hex;
    bind.model = served_id;
    bind.tokenizer = "tok-v1";
    bind.chat_template = "chat-v1";
    bind.calibration_sha256 = cal_hex;
    bind.prefix_sha256 = pfx_hex;
    bind.shared_bytes = 64u;
    bind.selection_epoch = 1u;
    bind.policy_epoch = 1u;
    bind.revision = 1u;
    bind.generation = 1u;
    bind.tokens = {1, 2, 3, 4};
    REQUIRE(si::authorize_llamacpp_kv_prefix_hint(*core, served_id, bind));
    const std::vector<std::uint8_t> blob(64u, 0x5Au);
    REQUIRE(si::publish_llamacpp_verified_foreground_prefix(*core, served_id, bind, blob, 1.0));

    const std::string inspect_req =
        "{\"schema\":\"sonder.runtime.kv_prefix_inspect/1\","
        "\"principal_sha256\":\"" + p_hex + "\","
        "\"scope_sha256\":\"" + s_hex + "\"}";
    const HttpReply ir = HttpPost(port, "/v1/sonder/kv-prefix/inspect", inspect_req, sopts.token);
    REQUIRE(ir.status == 200);
    const auto ir_parsed = json::parse(ir.body);
    REQUIRE(ir_parsed.ok());
    const json::Object& ir_obj = ir_parsed.value().as_object();
    CHECK(ir_obj.size() == 11u);
    CHECK(ir_obj.find("concurrent_spec_cost_gate") == nullptr);
#endif

    server.stop();
}

TEST_CASE("wave15z: wired C++ header AST orphans (CPLM, GraphTelemetry, TlsOptions)") {
    // 1-3. CplmHead::use_parallel_ocsr14_decoder(), inv_freq_sym(), inv_freq_ind().
    CplmConfig cfg{};
    cfg.dim = 8u;
    cfg.hidden_size = 16u;
    cfg.vocab_size = 64u;
    cfg.rope_theta = 10000.0F;
    cfg.use_induction = true;
    CplmWeights w{};
    w.q_sym_proj.assign(cfg.dim * cfg.hidden_size, 0.05F);
    w.k_sym_proj.assign(cfg.dim * cfg.hidden_size, 0.04F);
    w.q_sym_norm.assign(cfg.dim, 1.0F);
    w.k_sym_norm.assign(cfg.dim, 1.0F);
    w.w_copy_sym.assign(cfg.hidden_size, 0.02F);
    w.k_sym_sink.assign(cfg.dim, 0.03F);
    w.q_ind_proj.assign(cfg.dim * cfg.hidden_size, 0.03F);
    w.k_ind_proj.assign(cfg.dim * cfg.hidden_size, 0.02F);
    w.q_ind_norm.assign(cfg.dim, 1.0F);
    w.k_ind_norm.assign(cfg.dim, 1.0F);
    w.w_copy_ind.assign(cfg.hidden_size, 0.01F);
    w.k_ind_sink.assign(cfg.dim, 0.02F);

    CplmHead head;
    CHECK_FALSE(head.use_parallel_ocsr14_decoder());
    head.SetUseParallelOcsr14Decoder(true);
    CHECK(head.use_parallel_ocsr14_decoder());

    std::string err;
    REQUIRE_MESSAGE(CplmHead::BuildFromWeights(cfg, w, head, err), err);
    // Preserved across BuildFromWeights move-assignment via public accessor.
    CHECK(head.use_parallel_ocsr14_decoder());
    head.SetUseParallelOcsr14Decoder(false);
    CHECK_FALSE(head.use_parallel_ocsr14_decoder());
    head.ResetOcsr14Decoder();

    const std::span<const float> sym = head.inv_freq_sym();
    const std::span<const float> ind = head.inv_freq_ind();
    REQUIRE(sym.size() == cfg.dim / 2u);
    REQUIRE(ind.size() == head.config().ind_rope_dim / 2u);
    CHECK(sym[0] == doctest::Approx(1.0F));
    CHECK(ind[0] == doctest::Approx(1.0F));
    for (float f : sym) CHECK(std::isfinite(f));
    for (float f : ind) CHECK(std::isfinite(f));

    std::vector<float> h(cfg.hidden_size, 0.1F);
    std::vector<float> q_sym(cfg.dim, 0.0F), k_sym(cfg.dim, 0.0F);
    std::vector<float> q_ind(cfg.dim, 0.0F), k_ind(cfg.dim, 0.0F);
    head.ProjectAllQK(h.data(), 3, q_sym.data(), k_sym.data(), q_ind.data(), k_ind.data());
    for (float v : q_sym) CHECK(std::isfinite(v));
    for (float v : k_ind) CHECK(std::isfinite(v));

    // 4. GraphTelemetryAggregator::EvalCount().
    GraphTelemetryAggregator agg;
    GraphTelemetryConfig gcfg{};
    gcfg.level = si::TelemetryLevel::deep;
    gcfg.sample_every_n = 2u;
    gcfg.collect_timings = false;
    agg.Configure(gcfg);
    CHECK(agg.EvalCount() == 0u);

    GraphEvalSummary summary{};
    CHECK(agg.BeginEval(GraphEvalKind::kDecode, 1));
    CHECK(agg.EvalCount() == 1u);
    (void)agg.OnNodeAsk("Qcur-0", 1, "MUL_MAT", "CPU");
    REQUIRE(agg.EndEval(summary));
    CHECK(summary.eval_index == agg.EvalCount());
    CHECK(summary.eval_index == 1u);

    CHECK_FALSE(agg.BeginEval(GraphEvalKind::kDecode, 1));
    CHECK(agg.EvalCount() == 2u);

    CHECK(agg.BeginEval(GraphEvalKind::kPrefill, 4));
    CHECK(agg.EvalCount() == 3u);
    (void)agg.OnNodeAsk("Kcur-1", 2, "MUL_MAT", "CPU");
    REQUIRE(agg.EndEval(summary));
    CHECK(summary.eval_index == agg.EvalCount());
    CHECK(summary.eval_index == 3u);

    // 5. sonder::inference::net::TlsOptions::has_pin() & validate_http_request().
    net::TlsOptions opts{};
    CHECK_FALSE(opts.has_pin());
    opts.pinned_sha256 = "00:11:22:33";
    CHECK(opts.has_pin());
    opts.pinned_sha256.clear();
    opts.pinned_cert_path = "leaf.pem";
    CHECK(opts.has_pin());
    opts.pinned_sha256 = "deadbeef";
    CHECK(opts.has_pin());

    net::HttpRequest req{};
    req.method = "GET";
    req.host = "127.0.0.1";
    req.port = 8080;
    req.target = "/v1/models";
    req.use_tls = false;
    CHECK(net::validate_http_request(req).ok());

    req.tls.pinned_sha256 = "deadbeef";
    CHECK_FALSE(net::validate_http_request(req).ok());

    req.use_tls = true;
    CHECK(net::validate_http_request(req).ok());
}
