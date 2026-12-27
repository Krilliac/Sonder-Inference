// Wave-15X CTest verification suite covering:
//   1) Deliverable A:
//        - GET /v1/sonder/identity empty/whitespace ?model= fallback to "default"
//          while keeping explicit unknown ?model=nope -> 404 model_not_found.
//        - Exact closed 9-key backend_identity invariance.
//        - Additive configured_ctx / fitted_ctx discovery on GET /v1/models
//          (data[0].sonder) and GET /v1/sonder/identity (top-level "context",
//          zero filesystem paths) across lazy and resident states.
//        - Closed 11-key POST /v1/sonder/kv-prefix/inspect receipt invariance
//          (under SONDER_WAVE15M).
//   2) Deliverable B: All 4 wired Wave-20 C++ AST orphans:
//        - DeviceHealthError::is_device_unhealthy
//        - IsHistoryBasedSpecStrategy
//        - SpeculativeVerifier::requested_mode
//        - SchedulerStats::prefill_share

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
#include <random>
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

#include "device_health.hpp"
#include "sonder/backends/llamacpp/llamacpp_backend.h"
#include "sonder/inference/backend.hpp"
#include "sonder/inference/backends/llamacpp.hpp"
#include "sonder/inference/engine.hpp"
#include "sonder/inference/json.hpp"
#include "sonder/inference/scheduler/kv_capacity.hpp"
#include "sonder/inference/scheduler/scheduler.hpp"
#include "sonder/inference/scheduler/stats.hpp"
#include "sonder/inference/server.hpp"
#include "sonder/inference/speculative_verifier.hpp"
#include "spec_controller.hpp"

namespace {

using namespace sonder::backends::llamacpp;
namespace si = sonder::inference;
namespace sch = sonder::inference::scheduler;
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
                base / ("sonder-w15x-" + std::to_string(pid) + "-" +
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
    KvStr(hdr, "general.name", "wave15x synthetic llama");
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

    std::uint32_t rng = 1524u;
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
        const int n = send(sock.fd, raw_request.data() + sent,
                           static_cast<int>(raw_request.size() - sent), 0);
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
        out.body = raw.substr(sep + 4);
    }
    return out;
}

HttpReply HttpGet(std::uint16_t port, std::string_view path, const std::string& bearer_token = {}) {
    std::string req = "GET " + std::string(path) + " HTTP/1.1\r\n"
                      "Host: 127.0.0.1:" + std::to_string(port) + "\r\n"
                      "Connection: close\r\n";
    if (!bearer_token.empty()) {
        req += "Authorization: Bearer " + bearer_token + "\r\n";
    }
    req += "\r\n";
    return SendRawHttp(port, req);
}

HttpReply HttpPost(std::uint16_t port,
                   std::string_view path,
                   const std::string& body,
                   const std::string& bearer_token = {}) {
    std::string req = "POST " + std::string(path) + " HTTP/1.1\r\n"
                      "Host: 127.0.0.1:" + std::to_string(port) + "\r\n"
                      "Content-Type: application/json\r\n"
                      "Connection: close\r\n";
    if (!bearer_token.empty()) {
        req += "Authorization: Bearer " + bearer_token + "\r\n";
    }
    req += "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
    return SendRawHttp(port, req);
}

}  // namespace

TEST_CASE("wave15x: wired Wave-20 C++ orphans behave identically through live callers") {
    // 1. DeviceHealthError::is_device_unhealthy wired into FormatMessage() and ToInferenceStatus().
    {
        DeviceHealthError ok_err{};
        ok_err.kind = DeviceHealthErrorKind::kOk;
        CHECK_FALSE(ok_err.is_device_unhealthy());
        CHECK(ok_err.FormatMessage().empty());
        CHECK(ok_err.ToInferenceStatus().ok());

        DeviceHealthError invalid_err{};
        invalid_err.kind = DeviceHealthErrorKind::kInvalidDevice;
        CHECK_FALSE(invalid_err.is_device_unhealthy());
        CHECK(invalid_err.FormatMessage() == "invalid device identifier");
        CHECK(invalid_err.ToInferenceStatus().code() == si::ErrorCode::invalid_argument);

        DeviceHealthError unhealthy_err{};
        unhealthy_err.kind = DeviceHealthErrorKind::kDeviceUnhealthy;
        unhealthy_err.device = "Vulkan0";
        unhealthy_err.reason = DeviceFaultReason::kDeviceLost;
        unhealthy_err.raw_status = kVkErrorDeviceLost;
        CHECK(unhealthy_err.is_device_unhealthy());
        CHECK(unhealthy_err.FormatMessage().find("device_unhealthy:") == 0u);
        const si::Status st = unhealthy_err.ToInferenceStatus();
        CHECK(st.code() == si::ErrorCode::unavailable);
        CHECK(IsDeviceUnhealthyInferenceStatus(st));
    }

    // 2. IsHistoryBasedSpecStrategy wired into ParseSpecPolicyOverlay().
    {
        SpecPolicyOverlay out{};
        std::string err;
        for (const char* hist_mode : {"ngram", "ngram-mod", "suffix", "none"}) {
            err.clear();
            const std::string text = std::string("mode=") + hist_mode + ",p_min=0.5";
            CHECK_FALSE(ParseSpecPolicyOverlay(text, out, err));
            CHECK(err.find("model-based strategies") != std::string::npos);

            err.clear();
            const std::string ok_text = std::string("mode=") + hist_mode + ",p_min=0.0";
            CHECK(ParseSpecPolicyOverlay(ok_text, out, err));
            if (std::string_view(hist_mode) != "none") {
                REQUIRE(out.mode.has_value());
                CHECK(IsHistoryBasedSpecStrategy(*out.mode));
            }
        }
        for (const char* model_mode : {"draft-model", "draft-mtp"}) {
            err.clear();
            const std::string text = std::string("mode=") + model_mode + ",p_min=0.5";
            CHECK(ParseSpecPolicyOverlay(text, out, err));
            REQUIRE(out.mode.has_value());
            CHECK_FALSE(IsHistoryBasedSpecStrategy(*out.mode));
        }
    }

    // 3. SpeculativeVerifier::requested_mode wired into verify_token_impl() and verify_sequence_lazy().
    {
        si::SpeculativeVerifierConfig vcfg{};
        vcfg.mode = si::SpeculativeVerificationMode::StochasticRejection;
        si::SpeculativeVerifier verifier(vcfg);
        CHECK(verifier.requested_mode() == si::SpeculativeVerificationMode::StochasticRejection);

        std::mt19937_64 rng(42u);
        const std::array<double, 4> p{0.1, 0.7, 0.1, 0.1};
        const std::array<double, 4> q{0.2, 0.6, 0.1, 0.1};
        const auto d_stoch = verifier.verify_token<double>(1, p, q, rng);
        REQUIRE(d_stoch.ok);
        CHECK(d_stoch.effective_mode == si::SpeculativeVerificationMode::StochasticRejection);

        const auto d_no_q = verifier.verify_token<double>(1, p, std::span<const double>{}, rng);
        REQUIRE(d_no_q.ok);
        CHECK(d_no_q.effective_mode == si::SpeculativeVerificationMode::TargetMatch);

        const std::array<std::int32_t, 1> draft{1};
        const auto seq_stoch = verifier.verify_sequence_lazy(
            draft, /*has_proposal_dists=*/true,
            [&](std::size_t, std::vector<double>& out_p) {
                out_p.assign(p.begin(), p.end());
                return true;
            },
            [&](std::size_t, std::vector<double>& out_q) {
                out_q.assign(q.begin(), q.end());
                return true;
            },
            [](std::size_t, std::int32_t) noexcept {}, rng);
        CHECK(seq_stoch.effective_mode == si::SpeculativeVerificationMode::StochasticRejection);

        verifier.set_mode(si::SpeculativeVerificationMode::TargetMatch);
        CHECK(verifier.requested_mode() == si::SpeculativeVerificationMode::TargetMatch);
        const auto seq_target = verifier.verify_sequence_lazy(
            draft, /*has_proposal_dists=*/true,
            [&](std::size_t, std::vector<double>& out_p) {
                out_p.assign(p.begin(), p.end());
                return true;
            },
            [&](std::size_t, std::vector<double>& out_q) {
                out_q.assign(q.begin(), q.end());
                return true;
            },
            [](std::size_t, std::int32_t) noexcept {}, rng);
        CHECK(seq_target.effective_mode == si::SpeculativeVerificationMode::TargetMatch);
    }

    // 4. SchedulerStats::prefill_share wired into RequestRuntime::scheduler_counters() and SchedulerCounters.
    {
        sch::SchedulerConfig scfg{};
        scfg.max_step_tokens = 64;
        scfg.max_step_sequences = 4;
        sch::SimClock clk;
        sch::FixedKvCapacity kv(32, 4);
        sch::Scheduler sched(scfg, clk, kv);
        CHECK(sched.stats().prefill_share() == 0.0);

        sch::RequestSpec req{};
        req.id = 1;
        req.prompt_tokens = 4;
        req.max_new_tokens = 2;
        REQUIRE(sched.submit(req, 0).accepted);

        const auto p1 = sched.plan_step();
        clk.advance(1000);
        sched.complete_step(p1, {});
        const auto s1 = sched.stats();
        CHECK(s1.prefill_tokens == 4u);
        CHECK(s1.decode_tokens == 0u);
        CHECK(s1.prefill_share() == doctest::Approx(1.0));

        const auto p2 = sched.plan_step();
        clk.advance(1000);
        sched.complete_step(p2, {});
        const auto s2 = sched.stats();
        REQUIRE(s2.prefill_tokens + s2.decode_tokens > 0u);
        const double expected = static_cast<double>(s2.prefill_tokens) /
                                static_cast<double>(s2.prefill_tokens + s2.decode_tokens);
        CHECK(s2.prefill_share() == doctest::Approx(expected));

        si::SchedulerCounters counters{};
        CHECK_FALSE(counters.prefill_share.has_value());
        counters.prefill_share = s2.prefill_share();
        CHECK(*counters.prefill_share == doctest::Approx(expected));
    }
}

TEST_CASE("wave15x: identity empty-query fallback, configured_ctx/fitted_ctx discovery, and closed schemas") {
    TempDir tmp;
    const auto gguf_path_fs = WriteSyntheticLlamaGguf(tmp, "llama_w15x.gguf");
    const std::string gguf_path = PathToUtf8(gguf_path_fs);
    const std::string served_id = gguf_path_fs.filename().string();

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
    sopts.token = "w15x-secret-token";
    sopts.backend.backend = "llamacpp";
    sopts.backend.model_dirs = {PathToUtf8(tmp.path())};
    sopts.backend_instance = core;
    sopts.models = {served_id};
    sopts.device = "cpu:0";
    sopts.lazy_models = true;
    sopts.scheduler = srv::SchedulerPolicy::account;
    srv::ModelProfileBinding binding;
    binding.model = served_id;
    binding.load_name = gguf_path;
    sopts.profile_bindings.push_back(std::move(binding));

    srv::Server server(sopts);
    const auto st = server.start();
    REQUIRE_MESSAGE(st.ok(), st.message());
    const std::uint16_t port = server.port();

    // 1. Lazy (pre-load) discovery on /v1/sonder/identity, ?model=, ?model=%20%20, ?model=<served>, ?model=nope, and /v1/models.
    {
        const HttpReply id_default = HttpGet(port, "/v1/sonder/identity", sopts.token);
        REQUIRE(id_default.status == 200);
        const auto id_doc_res = json::parse(id_default.body);
        REQUIRE(id_doc_res.ok());
        const json::Object& id_obj = id_doc_res.value().as_object();
        CHECK(id_obj.find("schema")->as_string() == "sonder.inference.identity/1");
        CHECK(id_obj.find("model")->as_string() == served_id);

        const auto* ctx_v = id_obj.find("context");
        REQUIRE((ctx_v != nullptr && ctx_v->is_object()));
        const json::Object& ctx = ctx_v->as_object();
        CHECK(ctx.find("context_length")->as_uint() == 64u);
        CHECK(ctx.find("configured_ctx")->as_uint() == 64u);
        CHECK(ctx.find("fitted_ctx")->is_null());
        CHECK_FALSE(ctx.find("resident")->as_bool());
        const std::string ctx_dump = ctx_v->dump();
        CHECK(ctx_dump.find('/') == std::string::npos);
        CHECK(ctx_dump.find('\\') == std::string::npos);

        const HttpReply id_empty = HttpGet(port, "/v1/sonder/identity?model=", sopts.token);
        REQUIRE(id_empty.status == 200);
        const auto empty_doc = json::parse(id_empty.body);
        REQUIRE(empty_doc.ok());
        CHECK(empty_doc.value().as_object().find("model")->as_string() == served_id);

        const HttpReply id_ws = HttpGet(port, "/v1/sonder/identity?model=%20%20", sopts.token);
        REQUIRE(id_ws.status == 200);
        const auto ws_doc = json::parse(id_ws.body);
        REQUIRE(ws_doc.ok());
        CHECK(ws_doc.value().as_object().find("model")->as_string() == served_id);

        const HttpReply id_named = HttpGet(port, "/v1/sonder/identity?model=" + served_id, sopts.token);
        REQUIRE(id_named.status == 200);

        const HttpReply id_nope = HttpGet(port, "/v1/sonder/identity?model=nope", sopts.token);
        REQUIRE(id_nope.status == 404);
        const auto nope_doc = json::parse(id_nope.body);
        REQUIRE(nope_doc.ok());
        const auto* err_obj = nope_doc.value().as_object().find("error");
        REQUIRE((err_obj != nullptr && err_obj->is_object()));
        CHECK(err_obj->find("type")->as_string() == "not_found_error");
        CHECK(err_obj->find("code")->as_string() == "model_not_found");

        const HttpReply models = HttpGet(port, "/v1/models", sopts.token);
        REQUIRE(models.status == 200);
        const auto m_doc = json::parse(models.body);
        REQUIRE(m_doc.ok());
        const auto& arr = m_doc.value().as_object().find("data")->as_array();
        REQUIRE(arr.size() == 1u);
        const json::Object& s_ext = arr[0].find("sonder")->as_object();
        CHECK(s_ext.find("context_length")->as_uint() == 64u);
        CHECK(s_ext.find("configured_ctx")->as_uint() == 64u);
        CHECK_FALSE(s_ext.find("resident")->as_bool());
    }

    // 2. Load the model via a 1-token completion so runtime_status().context.fitted_ctx and resident state are live.
    // The synthetic GGUF has train ctx 256 while backend options configured 64; verify both are reported accurately.
    {
        const std::string comp_req =
            "{\"model\":\"" + served_id + "\",\"prompt\":\"a\",\"max_tokens\":1}";
        const HttpReply cr = HttpPost(port, "/v1/completions", comp_req, sopts.token);
        REQUIRE_MESSAGE(cr.status == 200, cr.body);

        const auto rt = core->runtime_status();
        REQUIRE(rt.has_value());
        REQUIRE(rt->context.configured_ctx.has_value());
        CHECK(*rt->context.configured_ctx == 64u);
        REQUIRE(rt->context.fitted_ctx.has_value());
        CHECK(*rt->context.fitted_ctx > 0u);
        const std::uint64_t live_fitted = *rt->context.fitted_ctx;

        const HttpReply id_res = HttpGet(port, "/v1/sonder/identity?model=", sopts.token);
        REQUIRE(id_res.status == 200);
        const auto id_doc = json::parse(id_res.body);
        REQUIRE(id_doc.ok());
        const json::Object& id_obj = id_doc.value().as_object();
        const auto* bi = id_obj.find("backend_identity");
        REQUIRE((bi != nullptr && bi->is_object()));
        CHECK(bi->as_object().size() == 9u);

        const auto* ctx_v = id_obj.find("context");
        REQUIRE((ctx_v != nullptr && ctx_v->is_object()));
        const json::Object& ctx = ctx_v->as_object();
        CHECK(ctx.find("context_length")->as_uint() == live_fitted);
        CHECK(ctx.find("configured_ctx")->as_uint() == 64u);
        CHECK(ctx.find("fitted_ctx")->as_uint() == live_fitted);
        CHECK(ctx.find("resident")->as_bool());
        const std::string ctx_dump = ctx_v->dump();
        CHECK(ctx_dump.find('/') == std::string::npos);
        CHECK(ctx_dump.find('\\') == std::string::npos);

        const HttpReply models = HttpGet(port, "/v1/models", sopts.token);
        REQUIRE(models.status == 200);
        const auto m_doc = json::parse(models.body);
        REQUIRE(m_doc.ok());
        const auto& arr = m_doc.value().as_object().find("data")->as_array();
        REQUIRE(arr.size() == 1u);
        const json::Object& s_ext = arr[0].find("sonder")->as_object();
        CHECK(s_ext.find("context_length")->as_uint() == live_fitted);
        CHECK(s_ext.find("configured_ctx")->as_uint() == 64u);
        CHECK(s_ext.find("fitted_ctx")->as_uint() == live_fitted);
        CHECK(s_ext.find("resident")->as_bool());

        // Check live scheduler.counters.prefill_share exposure on /v1/sonder/health.
        const HttpReply hz = HttpGet(port, "/v1/sonder/health", sopts.token);
        REQUIRE(hz.status == 200);
        const auto hz_doc = json::parse(hz.body);
        REQUIRE(hz_doc.ok());
        const auto* sched_v = hz_doc.value().as_object().find("scheduler");
        REQUIRE((sched_v != nullptr && sched_v->is_object()));
        const auto* counters_v = sched_v->as_object().find("counters");
        REQUIRE((counters_v != nullptr && counters_v->is_object()));
        const auto* ps_v = counters_v->as_object().find("prefill_share");
        REQUIRE(ps_v != nullptr);
        CHECK(ps_v->is_number());
        CHECK(std::isfinite(ps_v->as_double(-1.0)));
        CHECK(ps_v->as_double(-1.0) >= 0.0);
        CHECK(ps_v->as_double(2.0) <= 1.0);
    }

#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
    // 3. Closed 11-key POST /v1/sonder/kv-prefix/inspect receipt invariance.
    {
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
        REQUIRE(ir_obj.find("schema") != nullptr);
        REQUIRE(ir_obj.find("found") != nullptr);
        CHECK(ir_obj.find("schema")->as_string() == "sonder.inference.kv_prefix_inspect_receipt/1");
        CHECK(ir_obj.find("found")->as_bool());
        CHECK(ir_obj.find("configured_ctx") == nullptr);
        CHECK(ir_obj.find("fitted_ctx") == nullptr);
        CHECK(ir_obj.find("context_length") == nullptr);
        CHECK(ir_obj.find("context") == nullptr);
        CHECK(ir_obj.find("prefill_share") == nullptr);
    }
#endif

    server.stop();
}
