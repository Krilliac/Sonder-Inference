// Wave-16A CTest verification suite covering:
//   1) Live non-zero ConcurrentSpecCostGate step observations (ObservePlainStep +
//      ObserveSpecStep driving a regression trip with cooldown_remaining > 0 and
//      regressed == true) propagating through ConcurrentSpecCostDiagnostics ->
//      AggregateModelBackendStats -> BuildConcurrentSpecCostGateDiagnosticsJson
//      -> loopback GET /v1/sonder/health with exact non-zero values, plus live
//      2-slot concurrent Generate() on LlamaCppBackend.
//   2) Synthetic mock backend GET /v1/models regression test verifying exact
//      4-key data[0] (id, object, owned_by, sonder; no created in current
//      build_models_body) and exact 5-key data[0].sonder (backend, default,
//      synthetic, resident, context_length) without tool_calling_posture
//      pollution, while non-mock llamacpp still serves closed 5-key
//      tool_calling_posture.
//   3) All 4 wired Wave-23 zero-caller C++ AST orphans in src/:
//        - BatchStepCostEstimator::base_ms()
//        - BatchStepCostEstimator::ms_per_decode_token()
//        - BatchStepCostEstimator::ms_per_kv_ktoken()
//        - SpeculationTransitionState::suspend_count()
//      including live LlamaCppBackend::GetBatchPlannerDiagnostics(),
//      AggregateModelBackendStats sanitization, Unload() reset, and
//      non-double-counting of SuspendForBatch.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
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
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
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
#include <sys/time.h>
#include <unistd.h>
#endif

#include "batch_scheduler.hpp"
#include "sonder/backends/llamacpp/llamacpp_backend.h"
#include "sonder/inference/backend.hpp"
#include "sonder/inference/backends.hpp"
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
                base / ("sonder-w16a-" + std::to_string(pid) + "-" +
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
    KvStr(hdr, "general.name", "wave16a synthetic llama");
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
        PushU32(hdr, 0u);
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

    std::uint32_t rng = 1601u;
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
        explicit ScopedWsa(bool ok) noexcept : active(ok) {}
        ScopedWsa(const ScopedWsa&) = delete;
        ScopedWsa& operator=(const ScopedWsa&) = delete;
        ScopedWsa(ScopedWsa&&) = delete;
        ScopedWsa& operator=(ScopedWsa&&) = delete;
        ~ScopedWsa() noexcept {
            if (active) WSACleanup();
        }
    };
    struct ScopedSocket {
        SOCKET fd = INVALID_SOCKET;
        explicit ScopedSocket(SOCKET s) noexcept : fd(s) {}
        ScopedSocket(const ScopedSocket&) = delete;
        ScopedSocket& operator=(const ScopedSocket&) = delete;
        ScopedSocket(ScopedSocket&&) = delete;
        ScopedSocket& operator=(ScopedSocket&&) = delete;
        ~ScopedSocket() noexcept {
            if (fd != INVALID_SOCKET) closesocket(fd);
        }
    };
    WSADATA wsa{};
    const ScopedWsa wsa_guard{WSAStartup(MAKEWORD(2, 2), &wsa) == 0};
    REQUIRE(wsa_guard.active);
    const ScopedSocket sock{socket(AF_INET, SOCK_STREAM, IPPROTO_TCP)};
    REQUIRE(sock.fd != INVALID_SOCKET);
    const DWORD timeout_ms = 5000;
    CHECK(setsockopt(sock.fd, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&timeout_ms),
                     sizeof(timeout_ms)) == 0);
    CHECK(setsockopt(sock.fd, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&timeout_ms),
                     sizeof(timeout_ms)) == 0);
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
        explicit ScopedFd(int f) noexcept : fd(f) {}
        ScopedFd(const ScopedFd&) = delete;
        ScopedFd& operator=(const ScopedFd&) = delete;
        ScopedFd(ScopedFd&&) = delete;
        ScopedFd& operator=(ScopedFd&&) = delete;
        ~ScopedFd() noexcept {
            if (fd >= 0) close(fd);
        }
    };
    const ScopedFd sock{socket(AF_INET, SOCK_STREAM, 0)};
    REQUIRE(sock.fd >= 0);
    timeval tv{};
    tv.tv_sec = 5;
    CHECK(setsockopt(sock.fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)) == 0);
    CHECK(setsockopt(sock.fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv)) == 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    REQUIRE(inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) == 1);
    REQUIRE(connect(sock.fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == 0);

#ifdef MSG_NOSIGNAL
    constexpr int kSendFlags = MSG_NOSIGNAL;
#else
    constexpr int kSendFlags = 0;
#endif
    std::size_t sent = 0u;
    while (sent < raw_request.size()) {
        const ssize_t n = send(sock.fd, raw_request.data() + sent, raw_request.size() - sent, kSendFlags);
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

// Lightweight forwarding backend that exposes a pre-computed runtime diagnostics
// object to test exact ConcurrentSpecCostGate regression-trip propagation over HTTP.
class TrippedCostGateBackend final : public si::Backend {
public:
    TrippedCostGateBackend(std::shared_ptr<si::Backend> inner, json::Object cost_gate_json)
        : inner_(std::move(inner)), cost_gate_json_(std::move(cost_gate_json)) {}

    std::string name() const override { return "llamacpp"; }
    std::string description() const override { return "wave16a cost-gate health wrapper"; }
    si::BackendCapabilities capabilities() const override { return inner_->capabilities(); }
    si::Result<std::string> probe() override { return inner_->probe(); }
    si::Result<std::vector<si::ModelDescriptor>> list_models() override { return inner_->list_models(); }
    si::Result<std::shared_ptr<si::BackendModel>> load_model(const si::ModelLoadOptions& options) override {
        return inner_->load_model(options);
    }
    std::optional<si::BackendRuntimeStatus> runtime_status() const override {
        si::BackendRuntimeStatus rt;
        json::Object diag;
        diag.set("concurrent_spec_cost_gate", cost_gate_json_);
        rt.diagnostics = std::move(diag);
        return rt;
    }

private:
    std::shared_ptr<si::Backend> inner_;
    json::Object cost_gate_json_;
};

void CheckTrippedCostGateJson(const json::Object& obj, double expected_plain_ema,
                              double expected_spec_ema, std::int64_t expected_plain_samples,
                              std::int64_t expected_spec_samples, std::int64_t expected_trips,
                              std::int64_t expected_cooldown) {
    REQUIRE(obj.size() == 7u);
    const auto* plain_ema = obj.find("plain_ms_per_tok_ema");
    const auto* spec_ema = obj.find("spec_ms_per_tok_ema");
    const auto* plain_samples = obj.find("plain_samples");
    const auto* spec_samples = obj.find("spec_samples");
    const auto* trips = obj.find("regression_trips");
    const auto* cooldown = obj.find("cooldown_remaining");
    const auto* regressed = obj.find("regressed");
    REQUIRE(plain_ema != nullptr);
    REQUIRE(spec_ema != nullptr);
    REQUIRE(plain_samples != nullptr);
    REQUIRE(spec_samples != nullptr);
    REQUIRE(trips != nullptr);
    REQUIRE(cooldown != nullptr);
    REQUIRE(regressed != nullptr);
    CHECK(plain_ema->as_double(-1.0) == doctest::Approx(expected_plain_ema));
    CHECK(spec_ema->as_double(-1.0) == doctest::Approx(expected_spec_ema));
    CHECK(plain_samples->as_int(-1) == expected_plain_samples);
    CHECK(spec_samples->as_int(-1) == expected_spec_samples);
    CHECK(trips->as_int(-1) == expected_trips);
    CHECK(cooldown->as_int(-1) == expected_cooldown);
    CHECK(regressed->as_bool() == true);
}

}  // namespace

TEST_CASE("wave16a: non-zero ConcurrentSpecCostGate regression trip propagates to GET /v1/sonder/health") {
    // 1. Drive a real ConcurrentSpecCostGate into regression cooldown.
    ConcurrentSpecCostGate gate;
    ConcurrentSpecPolicy policy{};
    policy.enabled = true;
    policy.min_cost_samples = 2u;
    policy.verify_regression_ratio = 1.05;
    policy.regression_cooldown_steps = 5u;

    gate.ObservePlainStep(20.0, 2u);  // 10 ms/tok
    gate.ObservePlainStep(24.0, 2u);  // 12 ms/tok
    CHECK(gate.plain_samples() == 2u);
    CHECK_FALSE(gate.ObserveSpecStep(50.0, 2u, 2u, 2u, policy));  // 25 ms/tok
    CHECK(gate.ObserveSpecStep(70.0, 2u, 2u, 2u, policy));        // 35 ms/tok -> trip!

    const ConcurrentSpecCostSnapshot snap = gate.Snapshot();
    REQUIRE(snap.regressed);
    REQUIRE(snap.cooldown_remaining == 5u);
    REQUIRE(snap.regression_trips == 1u);
    REQUIRE(snap.plain_samples == 2u);
    REQUIRE(snap.spec_samples == 2u);
    REQUIRE(snap.plain_ms_per_tok_ema > 0.0);
    REQUIRE(snap.spec_ms_per_tok_ema > snap.plain_ms_per_tok_ema);

    ModelBackendStatsSnapshot model_snap{};
    model_snap.model_id = 1u;
    model_snap.concurrent_spec_cost_gate.plain_ms_per_tok_ema = snap.plain_ms_per_tok_ema;
    model_snap.concurrent_spec_cost_gate.spec_ms_per_tok_ema = snap.spec_ms_per_tok_ema;
    model_snap.concurrent_spec_cost_gate.plain_samples = snap.plain_samples;
    model_snap.concurrent_spec_cost_gate.spec_samples = snap.spec_samples;
    model_snap.concurrent_spec_cost_gate.regression_trips = snap.regression_trips;
    model_snap.concurrent_spec_cost_gate.cooldown_remaining = snap.cooldown_remaining;
    model_snap.concurrent_spec_cost_gate.regressed = snap.regressed;

    const ModelBackendStatsSnapshot agg =
        AggregateModelBackendStats(std::span<const ModelBackendStatsSnapshot>(&model_snap, 1u));
    const json::Object gate_json =
        BuildConcurrentSpecCostGateDiagnosticsJson(agg.concurrent_spec_cost_gate);

    // 2. Serve through loopback srv::Server and assert exact non-zero values on BOTH
    //    backends[0].runtime.diagnostics and top-level diagnostics.
    auto wrapper = std::make_shared<TrippedCostGateBackend>(si::make_mock_backend(), gate_json);
    srv::ServerOptions sopts;
    sopts.host = "127.0.0.1";
    sopts.port = 0;
    sopts.token = "w16a-health-token";
    sopts.backend_instance = wrapper;
    sopts.models = {"w16a-tripped"};
    sopts.device = "cpu:0";
    sopts.lazy_models = true;
    sopts.scheduler = srv::SchedulerPolicy::off;

    srv::Server server(sopts);
    const auto st = server.start();
    REQUIRE_MESSAGE(st.ok(), st.message());

    const HttpReply hz = HttpGet(server.port(), "/v1/sonder/health", sopts.token);
    REQUIRE(hz.status == 200);
    const auto hz_doc = json::parse(hz.body);
    REQUIRE(hz_doc.ok());
    const json::Object& hz_obj = hz_doc.value().as_object();

    const auto* backends_v = hz_obj.find("backends");
    REQUIRE((backends_v != nullptr && backends_v->is_array() && !backends_v->as_array().empty()));
    const json::Object& be0 = backends_v->as_array()[0].as_object();
    const auto* rt_v = be0.find("runtime");
    REQUIRE((rt_v != nullptr && rt_v->is_object()));
    const auto* rtd_v = rt_v->as_object().find("diagnostics");
    REQUIRE((rtd_v != nullptr && rtd_v->is_object()));
    const auto* be_cg_v = rtd_v->as_object().find("concurrent_spec_cost_gate");
    REQUIRE((be_cg_v != nullptr && be_cg_v->is_object()));
    CheckTrippedCostGateJson(be_cg_v->as_object(), snap.plain_ms_per_tok_ema, snap.spec_ms_per_tok_ema, 2, 2, 1, 5);

    const auto* top_diag_v = hz_obj.find("diagnostics");
    REQUIRE((top_diag_v != nullptr && top_diag_v->is_object()));
    const auto* top_cg_v = top_diag_v->as_object().find("concurrent_spec_cost_gate");
    REQUIRE((top_cg_v != nullptr && top_cg_v->is_object()));
    CheckTrippedCostGateJson(top_cg_v->as_object(), snap.plain_ms_per_tok_ema, snap.spec_ms_per_tok_ema, 2, 2, 1, 5);

    server.stop();

    // 3. Also verify real 2-slot LlamaCppBackend concurrent Generate() + Unload() reset.
    TempDir tmp;
    const std::string gguf_path = PathToUtf8(WriteSyntheticLlamaGguf(tmp, "wave16a-conc.gguf"));
    LlamaCppBackend be;
    LoadOptions opts{};
    opts.model_path = gguf_path;
    opts.vocab_only = false;
    opts.use_mmap = false;
    opts.n_ctx = 128;
    opts.n_batch = 32;
    opts.n_slots = 2;
    opts.n_gpu_layers = 0;
    opts.n_threads = 2;
    REQUIRE_MESSAGE(be.Load(opts).ok(), "Load tiny GGUF failed");

    GenerateResult r1{}, r2{};
    std::thread t1([&] {
        GenerateRequest req{};
        req.prompt = {1, 3, 4, 5};
        req.max_new_tokens = 12;
        req.sampling.temperature = 0.0F;
        r1 = be.Generate(req, [](const TokenEvent&) { return true; });
    });
    std::thread t2([&] {
        GenerateRequest req{};
        req.prompt = {1, 6, 7, 8};
        req.max_new_tokens = 12;
        req.sampling.temperature = 0.0F;
        r2 = be.Generate(req, [](const TokenEvent&) { return true; });
    });
    t1.join();
    t2.join();
    REQUIRE_MESSAGE(r1.status.ok(), r1.status.message);
    REQUIRE_MESSAGE(r2.status.ok(), r2.status.message);

    const ConcurrentSpecCostDiagnostics live = be.GetConcurrentSpecCostDiagnostics();
    CHECK(std::isfinite(live.plain_ms_per_tok_ema));
    CHECK(live.plain_ms_per_tok_ema >= 0.0);
    CHECK(std::isfinite(live.spec_ms_per_tok_ema));
    CHECK(live.spec_ms_per_tok_ema >= 0.0);
    // If both threads overlapped on the batch worker, plain_samples > 0 and EMA > 0.
    if (live.plain_samples > 0u) {
        CHECK(live.plain_ms_per_tok_ema > 0.0);
    }

    be.Unload();
    const ConcurrentSpecCostDiagnostics reset = be.GetConcurrentSpecCostDiagnostics();
    CHECK(reset.plain_samples == 0u);
    CHECK(reset.spec_samples == 0u);
    CHECK(reset.plain_ms_per_tok_ema == 0.0);
    CHECK(reset.spec_ms_per_tok_ema == 0.0);
    CHECK(reset.regression_trips == 0u);
    CHECK(reset.cooldown_remaining == 0u);
    CHECK_FALSE(reset.regressed);
}

TEST_CASE("wave16a: synthetic mock GET /v1/models preserves 5-key sonder without tool_calling_posture") {
    // 1. Synthetic mock backend.
    {
        srv::ServerOptions sopts;
        sopts.host = "127.0.0.1";
        sopts.port = 0;
        sopts.token = "w16a-mock-token";
        sopts.backend_instance = si::make_mock_backend();
        sopts.models = {"mock:tiny"};
        sopts.device = "cpu:0";
        sopts.lazy_models = false;
        sopts.scheduler = srv::SchedulerPolicy::off;

        srv::Server server(sopts);
        const auto st = server.start();
        REQUIRE_MESSAGE(st.ok(), st.message());

        const HttpReply models = HttpGet(server.port(), "/v1/models", sopts.token);
        REQUIRE(models.status == 200);
        const auto doc = json::parse(models.body);
        REQUIRE(doc.ok());
        REQUIRE(doc.value().is_object());
        const auto* data_v = doc.value().as_object().find("data");
        REQUIRE((data_v != nullptr && data_v->is_array()));
        const auto& arr = data_v->as_array();
        REQUIRE(arr.size() == 1u);

        // Current build_models_body emits 4 top-level keys (id, object, owned_by, sonder; no created).
        REQUIRE(arr[0].is_object());
        const json::Object& entry = arr[0].as_object();
        CHECK(entry.size() == 4u);
        CHECK(entry.find("id") != nullptr);
        CHECK(entry.find("object") != nullptr);
        CHECK(entry.find("owned_by") != nullptr);
        CHECK(entry.find("created") == nullptr);
        const auto* sonder_v = entry.find("sonder");
        REQUIRE((sonder_v != nullptr && sonder_v->is_object()));

        // Synthetic mock data[0].sonder stays exact 5 keys and is NOT polluted with tool_calling_posture.
        const json::Object& s_ext = sonder_v->as_object();
        CHECK(s_ext.size() == 5u);
        const auto* backend_v = s_ext.find("backend");
        REQUIRE((backend_v != nullptr && backend_v->is_string()));
        CHECK(backend_v->as_string() == "mock");
        CHECK(s_ext.find("default") != nullptr);
        const auto* synthetic_v = s_ext.find("synthetic");
        REQUIRE((synthetic_v != nullptr && synthetic_v->is_bool()));
        CHECK(synthetic_v->as_bool() == true);
        const auto* resident_v = s_ext.find("resident");
        REQUIRE((resident_v != nullptr && resident_v->is_bool()));
        CHECK(resident_v->as_bool() == true);
        CHECK(s_ext.find("context_length") != nullptr);

        CHECK(s_ext.find("tool_calling") == nullptr);
        CHECK(s_ext.find("prompt_injected_tools_ready") == nullptr);
        CHECK(s_ext.find("server_prompt_injected_tools") == nullptr);
        CHECK(s_ext.find("tool_calling_posture") == nullptr);

        server.stop();
    }

    // 2. Non-mock llamacpp backend still serves closed 5-key tool_calling_posture.
    {
        TempDir tmp;
        const std::filesystem::path gguf_path_fs = WriteSyntheticLlamaGguf(tmp, "llama_w16a.gguf");
        const std::string served_id = gguf_path_fs.filename().string();

        si::LlamaCppBackendOptions bopts;
        bopts.model_dirs = {PathToUtf8(tmp.path())};
        bopts.gpu_layers = 0;
        bopts.threads = 2;
        bopts.context_length = 64;
        bopts.batch_size = 16;
        bopts.ubatch_size = 16;
        bopts.use_mmap = false;
        bopts.native_tools = false;
        auto core = si::make_llamacpp_backend(bopts);
        REQUIRE(core != nullptr);

        srv::ServerOptions sopts;
        sopts.host = "127.0.0.1";
        sopts.port = 0;
        sopts.token = "w16a-llama-token";
        sopts.backend.backend = "llamacpp";
        sopts.backend.model_dirs = {PathToUtf8(tmp.path())};
        sopts.backend_instance = core;
        sopts.models = {served_id};
        sopts.device = "cpu:0";
        sopts.lazy_models = true;
        sopts.scheduler = srv::SchedulerPolicy::off;
        srv::ModelProfileBinding binding;
        binding.model = served_id;
        binding.load_name = PathToUtf8(gguf_path_fs);
        sopts.profile_bindings.push_back(std::move(binding));

        srv::Server server(sopts);
        const auto st = server.start();
        REQUIRE_MESSAGE(st.ok(), st.message());

        const HttpReply models = HttpGet(server.port(), "/v1/models", sopts.token);
        REQUIRE(models.status == 200);
        const auto doc = json::parse(models.body);
        REQUIRE(doc.ok());
        REQUIRE(doc.value().is_object());
        const auto* data_v = doc.value().as_object().find("data");
        REQUIRE((data_v != nullptr && data_v->is_array() && !data_v->as_array().empty()));
        const auto* s_ext_v = data_v->as_array()[0].as_object().find("sonder");
        REQUIRE((s_ext_v != nullptr && s_ext_v->is_object()));
        const json::Object& s_ext = s_ext_v->as_object();
        const auto* posture_v = s_ext.find("tool_calling_posture");
        REQUIRE((posture_v != nullptr && posture_v->is_object()));
        CHECK(posture_v->as_object().size() == 5u);
        const auto* mode_v = posture_v->as_object().find("mode");
        REQUIRE(mode_v != nullptr);
        CHECK(mode_v->as_string() == "server_prompt_injected");

        server.stop();
    }
}

TEST_CASE("wave16a: wired Wave-23 zero-caller C++ AST orphans (StepCostEstimator + suspend_count)") {
    // 1. Direct verification of estimator coefficients and non-double-counted suspend_count.
    StepCostEstimator est;
    est.Reset();
    CHECK(est.base_ms() == 0.0);
    CHECK(est.ms_per_decode_token() == 0.0);
    CHECK(est.ms_per_kv_ktoken() == 0.0);
    for (int i = 0; i < 6; ++i) {
        est.Observe(StepCostObservation{1, 0, 1024, 5.0});
        est.Observe(StepCostObservation{4, 16, 4096, 18.0});
    }
    CHECK(std::isfinite(est.base_ms()));
    CHECK(est.base_ms() >= 0.0);
    CHECK(std::isfinite(est.ms_per_decode_token()));
    CHECK(est.ms_per_decode_token() >= 0.0);
    CHECK(std::isfinite(est.ms_per_kv_ktoken()));
    CHECK(est.ms_per_kv_ktoken() >= 0.0);

    SpeculationTransitionState tr;
    SlotSpecCapability cap{};
    cap.architecture = si::ModelArchitecture::attention_only;
    cap.configured_mode = SlotSpecMode::kSuffix;
    cap.configured_draft_max = 4;
    tr.Configure(cap);
    CHECK(tr.suspend_count() == 0u);
    tr.SuspendForBatch(SpecSuspendReason::kMultiRequestBatch);
    CHECK(tr.suspend_count() == 1u);
    // Repeated suspend while already suspended does not increment suspend_count.
    tr.SuspendForBatch(SpecSuspendReason::kMultiRequestBatch);
    CHECK(tr.suspend_count() == 1u);

    // 2. AggregateModelBackendStats propagates valid fields and sanitizes NaN/negative values.
    ModelBackendStatsSnapshot s1{};
    s1.batch_planner.estimator_total_samples = 4u;
    s1.batch_planner.estimator_base_ms = 1.25;
    s1.batch_planner.estimator_ms_per_decode_token = 0.75;
    s1.batch_planner.estimator_ms_per_kv_ktoken = 0.50;
    s1.batch_planner.spec_batch_suspends = 2u;

    ModelBackendStatsSnapshot s2{};
    s2.batch_planner.estimator_total_samples = 2u;
    s2.batch_planner.estimator_base_ms = std::numeric_limits<double>::quiet_NaN();
    s2.batch_planner.estimator_ms_per_decode_token = -3.0;
    s2.batch_planner.estimator_ms_per_kv_ktoken = std::numeric_limits<double>::infinity();
    s2.batch_planner.spec_batch_suspends = 3u;

    const std::array<ModelBackendStatsSnapshot, 2> snaps{s1, s2};
    const ModelBackendStatsSnapshot agg = AggregateModelBackendStats(snaps);
    CHECK(agg.batch_planner.estimator_base_ms == doctest::Approx(1.25));
    CHECK(agg.batch_planner.estimator_ms_per_decode_token == doctest::Approx(0.75));
    CHECK(agg.batch_planner.estimator_ms_per_kv_ktoken == doctest::Approx(0.50));
    CHECK(agg.batch_planner.spec_batch_suspends == 5u);

    // 3. Live LlamaCppBackend single-slot Generate() records finite estimator coefficients
    //    and Unload() resets all 4 fields cleanly to 0.
    TempDir tmp;
    const std::string gguf_path = PathToUtf8(WriteSyntheticLlamaGguf(tmp, "wave16a-est.gguf"));
    LlamaCppBackend be;
    LoadOptions opts{};
    opts.model_path = gguf_path;
    opts.vocab_only = false;
    opts.use_mmap = false;
    opts.n_ctx = 128;
    opts.n_batch = 32;
    opts.n_slots = 2;
    opts.n_gpu_layers = 0;
    opts.n_threads = 2;
    REQUIRE_MESSAGE(be.Load(opts).ok(), "Load tiny GGUF failed");

    GenerateRequest req{};
    req.prompt = {1, 3, 4, 5};
    req.max_new_tokens = 4;
    req.sampling.temperature = 0.0F;
    const GenerateResult res = be.Generate(req, [](const TokenEvent&) { return true; });
    REQUIRE_MESSAGE(res.status.ok(), res.status.message);

    const BatchPlannerDiagnostics after = be.GetBatchPlannerDiagnostics();
    CHECK(after.estimator_total_samples >= 2u);
    CHECK(std::isfinite(after.estimator_base_ms));
    CHECK(after.estimator_base_ms >= 0.0);
    CHECK(std::isfinite(after.estimator_ms_per_decode_token));
    CHECK(after.estimator_ms_per_decode_token >= 0.0);
    CHECK(std::isfinite(after.estimator_ms_per_kv_ktoken));
    CHECK(after.estimator_ms_per_kv_ktoken >= 0.0);

    be.Unload();
    const BatchPlannerDiagnostics reset = be.GetBatchPlannerDiagnostics();
    CHECK(reset.estimator_base_ms == 0.0);
    CHECK(reset.estimator_ms_per_decode_token == 0.0);
    CHECK(reset.estimator_ms_per_kv_ktoken == 0.0);
    CHECK(reset.spec_batch_suspends == 0u);
}
