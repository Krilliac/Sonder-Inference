// Wave-16C CTest verification suite covering:
//   1) Additive 28 -> 36 key BuildBatchPlannerDiagnosticsJson serialization
//      (estimator_base_ms, estimator_ms_per_decode_token, estimator_ms_per_kv_ktoken,
//       spec_batch_suspends, spec_permanently_disabled_slots,
//       spec_max_low_concurrency_steps, spec_reactivations, spec_last_suspend_reason),
//      including finite/-0.0/NaN/Inf sanitization to +0.0, SpecSuspendReason 0..11 +
//      out-of-range "unknown" mapping, AggregateModelBackendStats rollup, and
//      loopback GET /v1/sonder/health end-to-end JSON verification.
//   2) Direct behavioral unit tests for all 4 wired Wave-25 C++ header orphans:
//        - SI-1: sonder::inference::MemoryReading::is_known_zero() in check_host_admission
//        - SI-2: sonder::backends::llamacpp::SpeculationTransitionState::history_synced()
//                in LlamaCppBackend slot transition synchronization
//        - SI-3: sonder::inference::llamacpp_detail::ChatTokenTrack::desynced()
//                in ChatStreamChunkAdapter::token_id_loss()
//        - SI-4: sonder::inference::llamaserver::HostMemoryFloorGuard::unknown_samples()
//                in Supervisor host_memory_unknown BackendWarning details
//   3) Comment/string-stripped non-test production C++ token occurrence verification
//      (code_occ >= 2 for all 4 wired Wave-25 header orphans).

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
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

#include "chat_plan.hpp"
#include "chat_token_track.hpp"
#include "sonder/backends/llamacpp/llamacpp_backend.h"
#include "sonder/inference/backend.hpp"
#include "sonder/inference/backends.hpp"
#include "sonder/inference/backends/llamacpp.hpp"
#include "sonder/inference/device.hpp"
#include "sonder/inference/json.hpp"
#include "sonder/inference/server.hpp"
#include "speculation_transition.hpp"
#include "wave15k_diag_helpers.hpp"

#if defined(SONDER_LLAMACPP_HAS_COMMON_CHAT)
#include "chat_format_test_util.hpp"
#endif

#if defined(SONDER_HAS_LLAMASERVER_BACKEND) && SONDER_HAS_LLAMASERVER_BACKEND
#include "backends/llamaserver/host_memory.hpp"
#include "backends/llamaserver/supervisor.hpp"
#include "backends/llamaserver/tests/fake_process.hpp"
#endif

namespace {

using namespace sonder::backends::llamacpp;
namespace si = sonder::inference;
namespace ld = sonder::inference::llamacpp_detail;
namespace srv = sonder::inference::server;
namespace json = sonder::inference::json;

constexpr std::size_t kExpectedBatchPlannerKeyCount = 36u;

constexpr std::array<std::string_view, kExpectedBatchPlannerKeyCount> kExpectedBatchPlannerKeys = {
    "planned_steps",
    "observed_steps",
    "floor_bound_steps",
    "starvation_floor_steps",
    "min_chunk_floor_steps",
    "retry_steps",
    "aborted_plans",
    "active_preemptions",
    "preemption_spills",
    "preemption_recomputes",
    "preemption_budget_exceeded",
    "preemption_requeue_limit_hits",
    "preemption_protected_bypasses",
    "last_preemption_recompute_cost_us",
    "last_preemption_spill_cost_us",
    "last_preemption_used_spill",
    "last_victim_action",
    "last_predicted_step_ms",
    "last_observed_step_ms",
    "last_target_itl_ms",
    "last_effective_budget",
    "last_prefill_budget",
    "last_used_cost_estimator",
    "last_used_fallback_default",
    "estimator_total_samples",
    "estimator_decode_samples",
    "estimator_mixed_samples",
    "estimator_last_observed_ms",
    "estimator_base_ms",
    "estimator_ms_per_decode_token",
    "estimator_ms_per_kv_ktoken",
    "spec_batch_suspends",
    "spec_permanently_disabled_slots",
    "spec_max_low_concurrency_steps",
    "spec_reactivations",
    "spec_last_suspend_reason",
};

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
                base / ("sonder-w16c-" + std::to_string(pid) + "-" +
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
    std::vector<float> scores(kVocab, 0.0f);
    tokens.push_back("<unk>");
    types.push_back(2);
    tokens.push_back("<s>");
    types.push_back(3);
    tokens.push_back("</s>");
    types.push_back(3);
    for (int i = 0; i < 256; ++i) {
        char hex_buf[16];
        std::snprintf(hex_buf, sizeof(hex_buf), "<0x%02X>", i);
        tokens.emplace_back(hex_buf);
        types.push_back(6);
    }
    for (int i = 32; i < 93; ++i) {
        tokens.emplace_back(1, static_cast<char>(i));
        types.push_back(1);
    }

    const std::vector<TensorSpec> tensors = {
        {"token_embd.weight", {kDim, kVocab}},
        {"blk.0.attn_norm.weight", {kDim}},
        {"blk.0.attn_q.weight", {kDim, kDim}},
        {"blk.0.attn_k.weight", {kDim, kDim}},
        {"blk.0.attn_v.weight", {kDim, kDim}},
        {"blk.0.attn_output.weight", {kDim, kDim}},
        {"blk.0.ffn_norm.weight", {kDim}},
        {"blk.0.ffn_gate.weight", {kDim, kFf}},
        {"blk.0.ffn_up.weight", {kDim, kFf}},
        {"blk.0.ffn_down.weight", {kFf, kDim}},
        {"output_norm.weight", {kDim}},
        {"output.weight", {kDim, kVocab}},
    };

    std::vector<std::uint8_t> buf;
    buf.reserve(512u * 1024u);
    buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
    PushU32(buf, 3u);
    PushU64(buf, static_cast<std::uint64_t>(tensors.size()));
    PushU64(buf, 21u);

    KvStr(buf, "general.architecture", "llama");
    KvStr(buf, "general.name", "wave16c-tiny-llama");
    KvU32(buf, "llama.context_length", 128u);
    KvU32(buf, "llama.embedding_length", static_cast<std::uint32_t>(kDim));
    KvU32(buf, "llama.block_count", 1u);
    KvU32(buf, "llama.feed_forward_length", static_cast<std::uint32_t>(kFf));
    KvU32(buf, "llama.attention.head_count", 4u);
    KvU32(buf, "llama.attention.head_count_kv", 4u);
    KvF32(buf, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    KvF32(buf, "llama.rope.freq_base", 10000.0f);
    KvU32(buf, "general.file_type", 0u);
    KvStr(buf, "tokenizer.ggml.model", "llama");
    KvStrArr(buf, "tokenizer.ggml.tokens", tokens);
    KvF32Arr(buf, "tokenizer.ggml.scores", scores);
    KvI32Arr(buf, "tokenizer.ggml.token_type", types);
    KvU32(buf, "tokenizer.ggml.unknown_token_id", 0u);
    KvU32(buf, "tokenizer.ggml.bos_token_id", 1u);
    KvU32(buf, "tokenizer.ggml.eos_token_id", 2u);
    KvBool(buf, "tokenizer.ggml.add_bos_token", false);
    KvBool(buf, "tokenizer.ggml.add_eos_token", false);
    KvBool(buf, "tokenizer.ggml.add_space_prefix", false);

    std::uint64_t offset = 0u;
    std::vector<std::uint64_t> counts;
    counts.reserve(tensors.size());
    for (const auto& t : tensors) {
        std::uint64_t n = 1u;
        for (const std::uint64_t d : t.shape) n *= d;
        counts.push_back(n);
        PushStr(buf, t.name);
        PushU32(buf, static_cast<std::uint32_t>(t.shape.size()));
        for (const std::uint64_t d : t.shape) PushU64(buf, d);
        PushU32(buf, 0u);
        PushU64(buf, offset);
        const std::uint64_t bytes = n * sizeof(float);
        offset += (bytes + kAlign - 1u) & ~(kAlign - 1u);
    }

    while ((buf.size() % kAlign) != 0u) buf.push_back(0u);

    for (std::size_t ti = 0; ti < tensors.size(); ++ti) {
        const std::uint64_t n = counts[ti];
        const bool is_norm = tensors[ti].name.find("norm") != std::string::npos;
        for (std::uint64_t i = 0; i < n; ++i) {
            const float val =
                is_norm ? 1.0f : (static_cast<float>(static_cast<int>((i + ti * 7u) % 13u) - 6) * 0.01f);
            PushF32(buf, val);
        }
        while ((buf.size() % kAlign) != 0u) buf.push_back(0u);
    }

    const std::filesystem::path out = dir.file(filename);
    std::ofstream ofs(out, std::ios::binary | std::ios::trunc);
    REQUIRE(ofs.is_open());
    ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    REQUIRE(ofs.good());
    return out;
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
        ~ScopedWsa() noexcept {
            if (active) WSACleanup();
        }
    };
    struct ScopedSocket {
        SOCKET fd = INVALID_SOCKET;
        explicit ScopedSocket(SOCKET s) noexcept : fd(s) {}
        ScopedSocket(const ScopedSocket&) = delete;
        ScopedSocket& operator=(const ScopedSocket&) = delete;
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

HttpReply HttpPostJson(std::uint16_t port, const std::string& path, const std::string& token,
                       const std::string& json_body) {
    const std::string req =
        "POST " + path + " HTTP/1.1\r\n"
        "Host: 127.0.0.1\r\n"
        "Authorization: Bearer " + token + "\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: " + std::to_string(json_body.size()) + "\r\n"
        "Connection: close\r\n\r\n" +
        json_body;
    return SendRawHttp(port, req);
}

class BatchPlannerHealthBackend final : public si::Backend {
public:
    BatchPlannerHealthBackend(std::shared_ptr<si::Backend> inner, json::Object bp_json)
        : inner_(std::move(inner)), bp_json_(std::move(bp_json)) {}

    std::string name() const override { return "llamacpp"; }
    std::string description() const override { return "wave16c batch-planner health wrapper"; }
    si::BackendCapabilities capabilities() const override { return inner_->capabilities(); }
    si::Result<std::string> probe() override { return inner_->probe(); }
    si::Result<std::vector<si::ModelDescriptor>> list_models() override { return inner_->list_models(); }
    si::Result<std::shared_ptr<si::BackendModel>> load_model(const si::ModelLoadOptions& options) override {
        return inner_->load_model(options);
    }
    std::optional<si::BackendRuntimeStatus> runtime_status() const override {
        si::BackendRuntimeStatus rt;
        json::Object diag;
        diag.set("batch_planner", bp_json_);
        rt.diagnostics = std::move(diag);
        return rt;
    }

private:
    std::shared_ptr<si::Backend> inner_;
    json::Object bp_json_;
};

void CheckAll36KeysPresent(const json::Object& obj) {
    CHECK(obj.size() == kExpectedBatchPlannerKeyCount);
    for (const std::string_view key : kExpectedBatchPlannerKeys) {
        INFO("Checking batch_planner JSON key: " << key);
        CHECK(obj.find(key) != nullptr);
    }
}

bool IsIdentStart(char c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}

bool IsIdentContinue(char c) noexcept {
    return IsIdentStart(c) || (c >= '0' && c <= '9');
}

// Strips C++ comments (// and /*...*/), string literals ("..."), raw string
// literals (R"delim(...)delim"), and character literals ('...'), replacing
// stripped spans with spaces so identifier token boundaries stay intact.
std::string StripCppCommentsAndLiterals(std::string_view src) {
    std::string out;
    out.reserve(src.size());
    std::size_t i = 0u;
    const std::size_t n = src.size();
    while (i < n) {
        const char c = src[i];
        // Line comment.
        if (c == '/' && i + 1u < n && src[i + 1u] == '/') {
            out.push_back(' ');
            i += 2u;
            while (i < n && src[i] != '\n') {
                if (src[i] == '\\' && i + 1u < n) {
                    i += 2u;
                    continue;
                }
                ++i;
            }
            continue;
        }
        // Block comment.
        if (c == '/' && i + 1u < n && src[i + 1u] == '*') {
            out.push_back(' ');
            i += 2u;
            while (i + 1u < n && !(src[i] == '*' && src[i + 1u] == '/')) {
                if (src[i] == '\n') out.push_back('\n');
                ++i;
            }
            i = (i + 1u < n) ? (i + 2u) : n;
            continue;
        }
        // Raw string literal: R"delim(...)delim" (also u8R", L", uR", UR").
        if (c == 'R' && i + 1u < n && src[i + 1u] == '"' &&
            (i == 0u || !IsIdentContinue(src[i - 1u]) ||
             src[i - 1u] == 'L' || src[i - 1u] == 'u' || src[i - 1u] == 'U' || src[i - 1u] == '8')) {
            const std::size_t d_start = i + 2u;
            std::size_t d_end = d_start;
            while (d_end < n && src[d_end] != '(' && src[d_end] != '\n' && (d_end - d_start) <= 16u) {
                ++d_end;
            }
            if (d_end < n && src[d_end] == '(') {
                const std::string close_seq = ")" + std::string(src.substr(d_start, d_end - d_start)) + "\"";
                const std::size_t end_pos = src.find(close_seq, d_end + 1u);
                out.push_back(' ');
                if (end_pos == std::string_view::npos) {
                    break;
                }
                i = end_pos + close_seq.size();
                continue;
            }
        }
        // Ordinary string or char literal.
        if (c == '"' || c == '\'') {
            const char quote = c;
            out.push_back(' ');
            ++i;
            while (i < n) {
                if (src[i] == '\\' && i + 1u < n) {
                    i += 2u;
                    continue;
                }
                if (src[i] == quote) {
                    ++i;
                    break;
                }
                if (src[i] == '\n') out.push_back('\n');
                ++i;
            }
            continue;
        }
        out.push_back(c);
        ++i;
    }
    return out;
}

std::size_t CountCodeIdentifierOccurrences(std::string_view code, std::string_view ident) {
    const std::string stripped = StripCppCommentsAndLiterals(code);
    std::size_t count = 0u;
    std::size_t i = 0u;
    const std::size_t n = stripped.size();
    while (i < n) {
        if (IsIdentStart(stripped[i])) {
            const std::size_t start = i;
            ++i;
            while (i < n && IsIdentContinue(stripped[i])) ++i;
            if (std::string_view(stripped).substr(start, i - start) == ident) {
                ++count;
            }
        } else {
            ++i;
        }
    }
    return count;
}

std::filesystem::path LocateRepoRoot() {
#ifdef SONDER_CHAT_FORMAT_GOLDEN_DIR
    std::filesystem::path cur(SONDER_CHAT_FORMAT_GOLDEN_DIR);
#else
    std::filesystem::path cur(__FILE__);
#endif
    for (int depth = 0; depth < 10 && !cur.empty(); ++depth) {
        std::error_code ec;
        if (std::filesystem::exists(cur / "include" / "sonder" / "inference" / "device.hpp", ec) &&
            std::filesystem::exists(cur / "src" / "backends" / "llamacpp" / "wave15k_diag_helpers.hpp", ec)) {
            return cur;
        }
        const std::filesystem::path parent = cur.parent_path();
        if (parent == cur) break;
        cur = parent;
    }
    return {};
}

std::string ReadFileText(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    REQUIRE_MESSAGE(ifs.is_open(), "Failed to open source file: " << PathToUtf8(path));
    return std::string(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
}

#if defined(SONDER_LLAMACPP_HAS_COMMON_CHAT)
const chat_format_test::TemplateCase& FindTemplateCase(std::string_view name) {
    for (const chat_format_test::TemplateCase& tc : chat_format_test::Templates()) {
        if (std::string_view(tc.name) == name) return tc;
    }
    FAIL("unknown template case: " << name);
    return chat_format_test::Templates().front();
}
#endif

}  // namespace

TEST_CASE("wave16c: BuildBatchPlannerDiagnosticsJson emits exact 36-key schema, sanitizes doubles, and maps SpecSuspendReason") {
    // 1. Default zero-initialized struct emits all 36 keys cleanly.
    {
        const BatchPlannerDiagnostics empty{};
        const json::Object obj = BuildBatchPlannerDiagnosticsJson(empty);
        CheckAll36KeysPresent(obj);

        CHECK(obj.find("estimator_base_ms")->as_double(-1.0) == 0.0);
        CHECK(!std::signbit(obj.find("estimator_base_ms")->as_double(-1.0)));
        CHECK(obj.find("estimator_ms_per_decode_token")->as_double(-1.0) == 0.0);
        CHECK(!std::signbit(obj.find("estimator_ms_per_decode_token")->as_double(-1.0)));
        CHECK(obj.find("estimator_ms_per_kv_ktoken")->as_double(-1.0) == 0.0);
        CHECK(!std::signbit(obj.find("estimator_ms_per_kv_ktoken")->as_double(-1.0)));
        CHECK(obj.find("spec_batch_suspends")->as_uint(99u) == 0u);
        CHECK(obj.find("spec_permanently_disabled_slots")->as_uint(99u) == 0u);
        CHECK(obj.find("spec_max_low_concurrency_steps")->as_uint(99u) == 0u);
        CHECK(obj.find("spec_reactivations")->as_uint(99u) == 0u);
        CHECK(obj.find("spec_last_suspend_reason")->as_string() == "none");
        CHECK(obj.find("last_preemption_recompute_cost_us")->is_null());
        CHECK(obj.find("last_victim_action")->is_null());
    }

    // 2. Non-zero finite values + >32-bit uint64 counters round-trip through JSON serialization.
    {
        BatchPlannerDiagnostics bp{};
        bp.planned_steps = 42u;
        bp.observed_steps = 40u;
        bp.estimator_total_samples = 18u;
        bp.estimator_decode_samples = 15u;
        bp.estimator_mixed_samples = 3u;
        bp.estimator_last_observed_ms = 6.25;
        bp.estimator_base_ms = 1.375;
        bp.estimator_ms_per_decode_token = 0.625;
        bp.estimator_ms_per_kv_ktoken = 0.25;
        bp.spec_batch_suspends = (std::uint64_t{1} << 34) + 11u;
        bp.spec_permanently_disabled_slots = 3u;
        bp.spec_max_low_concurrency_steps = 7u;
        bp.spec_reactivations = 9u;
        bp.spec_last_suspend_reason = static_cast<std::uint8_t>(SpecSuspendReason::kVerifyCostRegression);

        const json::Object obj = BuildBatchPlannerDiagnosticsJson(bp);
        CheckAll36KeysPresent(obj);

        const std::string wire = json::Value(obj).dump();
        const auto parsed = json::parse(wire);
        REQUIRE(parsed.ok());
        const json::Object& rt = parsed.value().as_object();
        CheckAll36KeysPresent(rt);

        CHECK(rt.find("estimator_base_ms")->as_double(-1.0) == doctest::Approx(1.375));
        CHECK(rt.find("estimator_ms_per_decode_token")->as_double(-1.0) == doctest::Approx(0.625));
        CHECK(rt.find("estimator_ms_per_kv_ktoken")->as_double(-1.0) == doctest::Approx(0.25));
        CHECK(rt.find("spec_batch_suspends")->as_uint() == ((std::uint64_t{1} << 34) + 11u));
        CHECK(rt.find("spec_permanently_disabled_slots")->as_uint() == 3u);
        CHECK(rt.find("spec_max_low_concurrency_steps")->as_uint() == 7u);
        CHECK(rt.find("spec_reactivations")->as_uint() == 9u);
        CHECK(rt.find("spec_last_suspend_reason")->as_string() == "verify_cost_regression");
    }

    // 3. Sanitization of -0.0, negatives, NaN, +Inf, -Inf to +0.0 on all 3 estimator coefficients.
    {
        const std::array<double, 5> bad_doubles = {
            -0.0,
            -2.75,
            std::numeric_limits<double>::quiet_NaN(),
            std::numeric_limits<double>::infinity(),
            -std::numeric_limits<double>::infinity(),
        };
        for (const double bad : bad_doubles) {
            BatchPlannerDiagnostics bp{};
            bp.estimator_base_ms = bad;
            bp.estimator_ms_per_decode_token = bad;
            bp.estimator_ms_per_kv_ktoken = bad;

            const json::Object obj = BuildBatchPlannerDiagnosticsJson(bp);
            for (const std::string_view key : std::array<std::string_view, 3>{
                     "estimator_base_ms", "estimator_ms_per_decode_token", "estimator_ms_per_kv_ktoken"}) {
                const json::Value* v = obj.find(key);
                REQUIRE(v != nullptr);
                const double d = v->as_double(-1.0);
                CHECK(d == 0.0);
                CHECK(!std::signbit(d));
            }
            const std::string wire = json::Value(obj).dump();
            CHECK(wire.find("-0") == std::string::npos);
            CHECK(wire.find("nan") == std::string::npos);
            CHECK(wire.find("NaN") == std::string::npos);
            CHECK(wire.find("inf") == std::string::npos);
            CHECK(wire.find("Inf") == std::string::npos);
        }
    }

    // 4. Exhaustive SpecSuspendReason 0..11 + out-of-range 12 and 255 token mapping.
    {
        struct ReasonCase {
            std::uint8_t code;
            std::string_view expected;
        };
        constexpr std::array<ReasonCase, 14> kCases = {{
            {0u, "none"},
            {1u, "multi_request_batch"},
            {2u, "pending_request"},
            {3u, "exclusive_pending"},
            {4u, "cancelled"},
            {5u, "architecture_unsupported"},
            {6u, "mtp_state_drifted"},
            {7u, "budget_too_small"},
            {8u, "cooldown_active"},
            {9u, "verify_cost_regression"},
            {10u, "slot_invalidated"},
            {11u, "history_out_of_sync"},
            {12u, "unknown"},
            {255u, "unknown"},
        }};
        for (const ReasonCase& rc : kCases) {
            BatchPlannerDiagnostics bp{};
            bp.spec_last_suspend_reason = rc.code;
            const json::Object obj = BuildBatchPlannerDiagnosticsJson(bp);
            const json::Value* v = obj.find("spec_last_suspend_reason");
            REQUIRE((v != nullptr && v->is_string()));
            CHECK(v->as_string() == rc.expected);
        }
    }

    // 5. AggregateModelBackendStats rollup -> BuildBatchPlannerDiagnosticsJson.
    {
        ModelBackendStatsSnapshot m1{};
        m1.model_id = 1u;
        m1.batch_planner.estimator_total_samples = 4u;
        m1.batch_planner.estimator_base_ms = 1.5;
        m1.batch_planner.estimator_ms_per_decode_token = 0.8;
        m1.batch_planner.estimator_ms_per_kv_ktoken = 0.4;
        m1.batch_planner.spec_batch_suspends = std::numeric_limits<std::uint64_t>::max() - 2u;
        m1.batch_planner.spec_permanently_disabled_slots = 2u;
        m1.batch_planner.spec_max_low_concurrency_steps = 9u;
        m1.batch_planner.spec_reactivations = 4u;
        m1.batch_planner.spec_last_suspend_reason = static_cast<std::uint8_t>(SpecSuspendReason::kPendingRequest);

        // m2 has 0 estimator samples (must not clobber m1's estimator_* coefficients)
        // and spec_last_suspend_reason == 0 (must not clobber m1's non-zero reason),
        // while contributing saturating suspend count + higher low-concurrency watermark.
        ModelBackendStatsSnapshot m2{};
        m2.model_id = 2u;
        m2.batch_planner.estimator_total_samples = 0u;
        m2.batch_planner.estimator_base_ms = 99.0;
        m2.batch_planner.spec_batch_suspends = 10u;
        m2.batch_planner.spec_permanently_disabled_slots = 1u;
        m2.batch_planner.spec_max_low_concurrency_steps = 14u;
        m2.batch_planner.spec_reactivations = 3u;
        m2.batch_planner.spec_last_suspend_reason = 0u;

        const std::array<ModelBackendStatsSnapshot, 2> snaps = {m1, m2};
        const ModelBackendStatsSnapshot agg = AggregateModelBackendStats(snaps);
        const json::Object obj = BuildBatchPlannerDiagnosticsJson(agg.batch_planner);
        CheckAll36KeysPresent(obj);

        CHECK(obj.find("estimator_base_ms")->as_double(-1.0) == doctest::Approx(1.5));
        CHECK(obj.find("estimator_ms_per_decode_token")->as_double(-1.0) == doctest::Approx(0.8));
        CHECK(obj.find("estimator_ms_per_kv_ktoken")->as_double(-1.0) == doctest::Approx(0.4));
        CHECK(obj.find("spec_batch_suspends")->as_uint() == std::numeric_limits<std::uint64_t>::max());
        CHECK(obj.find("spec_permanently_disabled_slots")->as_uint() == 3u);
        CHECK(obj.find("spec_max_low_concurrency_steps")->as_uint() == 14u);
        CHECK(obj.find("spec_reactivations")->as_uint() == 7u);
        CHECK(obj.find("spec_last_suspend_reason")->as_string() == "pending_request");
    }
}

TEST_CASE("wave16c: GET /v1/sonder/health exposes 36-key batch_planner JSON end-to-end") {
    // 1. Deterministic populated Wave-16C fields served over loopback GET /v1/sonder/health.
    {
        BatchPlannerDiagnostics bp{};
        bp.planned_steps = 12u;
        bp.observed_steps = 11u;
        bp.estimator_total_samples = 11u;
        bp.estimator_decode_samples = 9u;
        bp.estimator_mixed_samples = 2u;
        bp.estimator_last_observed_ms = 5.5;
        bp.estimator_base_ms = 1.25;
        bp.estimator_ms_per_decode_token = 0.75;
        bp.estimator_ms_per_kv_ktoken = 0.50;
        bp.spec_batch_suspends = 6u;
        bp.spec_permanently_disabled_slots = 1u;
        bp.spec_max_low_concurrency_steps = 4u;
        bp.spec_reactivations = 5u;
        bp.spec_last_suspend_reason = static_cast<std::uint8_t>(SpecSuspendReason::kMultiRequestBatch);

        auto wrapper = std::make_shared<BatchPlannerHealthBackend>(
            si::make_mock_backend(), BuildBatchPlannerDiagnosticsJson(bp));

        srv::ServerOptions sopts;
        sopts.host = "127.0.0.1";
        sopts.port = 0;
        sopts.token = "w16c-bp-token";
        sopts.backend_instance = wrapper;
        sopts.models = {"w16c-mock"};
        sopts.device = "cpu:0";
        sopts.lazy_models = true;
        sopts.scheduler = srv::SchedulerPolicy::off;

        srv::Server server(sopts);
        const auto st = server.start();
        REQUIRE_MESSAGE(st.ok(), st.message());

        const HttpReply hz = HttpGet(server.port(), "/v1/sonder/health", sopts.token);
        server.stop();
        REQUIRE(hz.status == 200);
        const auto doc = json::parse(hz.body);
        REQUIRE(doc.ok());
        const json::Object& root = doc.value().as_object();

        const auto check_bp = [](const json::Object& obj) {
            CheckAll36KeysPresent(obj);
            CHECK(obj.find("estimator_base_ms")->as_double(-1.0) == doctest::Approx(1.25));
            CHECK(obj.find("estimator_ms_per_decode_token")->as_double(-1.0) == doctest::Approx(0.75));
            CHECK(obj.find("estimator_ms_per_kv_ktoken")->as_double(-1.0) == doctest::Approx(0.50));
            CHECK(obj.find("spec_batch_suspends")->as_uint() == 6u);
            CHECK(obj.find("spec_permanently_disabled_slots")->as_uint() == 1u);
            CHECK(obj.find("spec_max_low_concurrency_steps")->as_uint() == 4u);
            CHECK(obj.find("spec_reactivations")->as_uint() == 5u);
            CHECK(obj.find("spec_last_suspend_reason")->as_string() == "multi_request_batch");
        };

        const auto* backends_v = root.find("backends");
        REQUIRE((backends_v != nullptr && backends_v->is_array() && !backends_v->as_array().empty()));
        const auto* rt_v = backends_v->as_array()[0].as_object().find("runtime");
        REQUIRE((rt_v != nullptr && rt_v->is_object()));
        const auto* rtd_v = rt_v->as_object().find("diagnostics");
        REQUIRE((rtd_v != nullptr && rtd_v->is_object()));
        const auto* be_bp_v = rtd_v->as_object().find("batch_planner");
        REQUIRE((be_bp_v != nullptr && be_bp_v->is_object()));
        check_bp(be_bp_v->as_object());
    }

    // 2. Live make_llamacpp_backend + synthetic tiny GGUF + real HTTP /v1/completions
    //    -> GET /v1/sonder/health emits live 36-key batch_planner diagnostics.
    {
        TempDir tmp;
        const std::filesystem::path gguf_fs = WriteSyntheticLlamaGguf(tmp, "wave16c-live-health.gguf");
        const std::string served_id = gguf_fs.filename().string();

        si::LlamaCppBackendOptions bopts;
        bopts.model_dirs = {PathToUtf8(tmp.path())};
        bopts.gpu_layers = 0;
        bopts.threads = 2;
        bopts.context_length = 128;
        bopts.batch_size = 32;
        bopts.ubatch_size = 32;
        bopts.slots = 2;
        bopts.use_mmap = false;
        bopts.native_tools = false;
        auto core = si::make_llamacpp_backend(bopts);
        REQUIRE(core != nullptr);

        srv::ServerOptions sopts;
        sopts.host = "127.0.0.1";
        sopts.port = 0;
        sopts.token = "w16c-live-token";
        sopts.backend.backend = "llamacpp";
        sopts.backend.model_dirs = {PathToUtf8(tmp.path())};
        sopts.backend_instance = core;
        sopts.models = {served_id};
        sopts.device = "cpu:0";
        sopts.lazy_models = false;
        sopts.scheduler = srv::SchedulerPolicy::off;
        srv::ModelProfileBinding binding;
        binding.model = served_id;
        binding.load_name = PathToUtf8(gguf_fs);
        sopts.profile_bindings.push_back(std::move(binding));

        srv::Server server(sopts);
        const auto st = server.start();
        REQUIRE_MESSAGE(st.ok(), st.message());

        const std::string comp_body =
            "{\"model\":\"" + served_id + "\",\"prompt\":\"HELLO WORLD\",\"max_tokens\":4,\"temperature\":0}";
        const HttpReply comp = HttpPostJson(server.port(), "/v1/completions", sopts.token, comp_body);
        REQUIRE_MESSAGE(comp.status == 200, comp.body);

        const HttpReply hz = HttpGet(server.port(), "/v1/sonder/health", sopts.token);
        server.stop();
        REQUIRE(hz.status == 200);

        const auto doc = json::parse(hz.body);
        REQUIRE(doc.ok());
        const json::Object& root = doc.value().as_object();
        const auto* backends_v = root.find("backends");
        REQUIRE((backends_v != nullptr && backends_v->is_array() && !backends_v->as_array().empty()));
        const auto* rt_v = backends_v->as_array()[0].as_object().find("runtime");
        REQUIRE((rt_v != nullptr && rt_v->is_object()));
        const auto* rtd_v = rt_v->as_object().find("diagnostics");
        REQUIRE((rtd_v != nullptr && rtd_v->is_object()));
        const auto* be_bp_v = rtd_v->as_object().find("batch_planner");
        REQUIRE((be_bp_v != nullptr && be_bp_v->is_object()));
        const json::Object& live_bp = be_bp_v->as_object();

        CheckAll36KeysPresent(live_bp);
        CHECK(live_bp.find("estimator_total_samples")->as_uint() >= 2u);
        CHECK(live_bp.find("estimator_base_ms")->as_double(-1.0) >= 0.0);
        CHECK(live_bp.find("estimator_ms_per_decode_token")->as_double(-1.0) >= 0.0);
        CHECK(live_bp.find("estimator_ms_per_kv_ktoken")->as_double(-1.0) >= 0.0);
        CHECK(live_bp.find("spec_permanently_disabled_slots")->as_uint(99u) == 0u);
        CHECK(live_bp.find("spec_last_suspend_reason")->is_string());
    }
}

TEST_CASE("wave16c: Wave-25 C++ header orphans SI-1..SI-4 behavioral verification") {
    // SI-1: sonder::inference::MemoryReading::is_known_zero() wired into check_host_admission.
    {
        const si::MemoryReading unk = si::MemoryReading::unknown();
        const si::MemoryReading zero = si::MemoryReading::known(0u);
        const si::MemoryReading nonzero = si::MemoryReading::known(4096u);
        CHECK_FALSE(unk.is_known_zero());
        CHECK(zero.is_known_zero());
        CHECK_FALSE(nonzero.is_known_zero());

#if defined(SONDER_HAS_LLAMASERVER_BACKEND) && SONDER_HAS_LLAMASERVER_BACKEND
        namespace ls = sonder::inference::llamaserver;
        constexpr std::uint64_t kGiB = 1ULL << 30;

        ls::HostMemoryAdmissionOptions opts{};
        opts.estimated_resident_bytes = 1u * kGiB;
        opts.estimated_commit_bytes = 0u;
        opts.reserve_bytes = 0u;

        // Known-zero physical memory refuses admission.
        si::HostMemory phys_zero{};
        phys_zero.total_physical = si::MemoryReading::known(32u * kGiB);
        phys_zero.available_physical = si::MemoryReading::known(0u);
        phys_zero.available_commit = si::MemoryReading::unknown();
        phys_zero.source = "wave16c-test";
        const ls::HostAdmissionVerdict v_phys_zero = ls::check_host_admission(opts, phys_zero);
        CHECK(v_phys_zero.outcome == ls::HostAdmissionVerdict::Outcome::refused);
        CHECK_FALSE(v_phys_zero.admit());

        // Known-zero available commit memory refuses admission EVEN when estimated_commit_bytes == 0
        // and reserve_bytes == 0 (commit_required == 0), while known non-zero (1 byte) or unknown
        // available commit with estimated_commit_bytes == 0 admits!
        si::HostMemory commit_zero{};
        commit_zero.total_physical = si::MemoryReading::known(32u * kGiB);
        commit_zero.available_physical = si::MemoryReading::known(16u * kGiB);
        commit_zero.available_commit = si::MemoryReading::known(0u);
        commit_zero.source = "wave16c-test";
        const ls::HostAdmissionVerdict v_commit_zero = ls::check_host_admission(opts, commit_zero);
        CHECK(v_commit_zero.outcome == ls::HostAdmissionVerdict::Outcome::refused);
        CHECK(v_commit_zero.message.find("available commit is 0 MiB") != std::string::npos);

        si::HostMemory commit_one = commit_zero;
        commit_one.available_commit = si::MemoryReading::known(1u);
        CHECK(ls::check_host_admission(opts, commit_one).outcome == ls::HostAdmissionVerdict::Outcome::admitted);

        si::HostMemory commit_unk = commit_zero;
        commit_unk.available_commit = si::MemoryReading::unknown();
        CHECK(ls::check_host_admission(opts, commit_unk).outcome == ls::HostAdmissionVerdict::Outcome::admitted);
#endif
    }

    // SI-2: SpeculationTransitionState::history_synced() & live LlamaCppBackend slot transition sync.
    {
        SpeculationTransitionState st;
        CHECK_FALSE(st.history_synced());

        SlotSpecCapability cap{};
        cap.configured_mode = SlotSpecMode::kSuffix;
        cap.configured_draft_max = 4;
        cap.architecture = si::ModelArchitecture::attention_only;
        st.Configure(cap);
        CHECK_FALSE(st.history_synced());

        st.MarkHistorySynced(true);
        CHECK(st.history_synced());

        // Suspending for batch immediately marks history out of sync so stale local matchers reset.
        st.SuspendForBatch(SpecSuspendReason::kMultiRequestBatch);
        CHECK_FALSE(st.history_synced());

        SpeculationReactivationPolicy pol{};
        pol.cooldown_steps = 1u;
        SpeculationReactivationInput in{};
        in.active_count = 1u;
        in.pending_count = 0u;
        in.in_decode_phase = true;
        in.slot_valid = true;
        in.remaining_max_tokens = 32;
        in.remaining_ctx_tokens = 64;
        in.target_pos = 8;
        in.committed_history_len = 8u;
        in.history_matches_target_pos = true;

        const SpeculationTransitionDecision dec = st.EvaluateSingleRequestStep(in, pol);
        REQUIRE(dec.should_reactivate);
        REQUIRE(dec.requires_history_rebuild);
        st.CommitReactivation(dec);
        CHECK(st.history_synced());

        st.MarkSlotInvalidated();
        CHECK_FALSE(st.history_synced());

        // Live 2-slot suffix speculation exercises rebuild_slot_history_drafter ->
        // suspend_slot_for_batch -> reactivation rebuild and serializes into 36-key JSON.
        TempDir tmp;
        const std::string gguf_path = PathToUtf8(WriteSyntheticLlamaGguf(tmp, "wave16c-suffix.gguf"));
        LoadOptions lopts{};
        lopts.model_path = gguf_path;
        lopts.vocab_only = false;
        lopts.use_mmap = false;
        lopts.n_ctx = 128;
        lopts.n_batch = 32;
        lopts.n_ubatch = 32;
        lopts.n_slots = 2;
        lopts.n_gpu_layers = 0;
        lopts.n_threads = 2;
        lopts.spec_type = "suffix";
        lopts.spec_draft_max = 4;
        lopts.spec_reactivation_cooldown_steps = 2;
        lopts.prefix_cache = false;
        lopts.startup_smoke_test = false;

        LlamaCppBackend be;
        REQUIRE_MESSAGE(be.Load(lopts).ok(), "suffix Load failed");

        GenerateRequest peer{};
        peer.prompt = {1, 3, 4, 5};
        peer.max_new_tokens = 3;
        peer.sampling.temperature = 0.0F;
        peer.spec_override = SpeculativeType::kNone;

        GenerateRequest target{};
        target.prompt = {1, 6, 7, 8, 6, 7, 8};
        target.max_new_tokens = 20;
        target.sampling.temperature = 0.0F;
        target.spec_override = SpeculativeType::kSuffix;

        std::future<GenerateResult> target_fut;
        std::atomic<bool> target_started{false};
        std::atomic<int> peer_toks{0};

        const GenerateResult peer_res = be.Generate(peer, [&](const TokenEvent& ev) {
            if (ev.token < 0) return true;
            if (peer_toks.fetch_add(1) == 0 && !target_started.exchange(true)) {
                target_fut = std::async(std::launch::async, [&] {
                    return be.Generate(target, [](const TokenEvent&) { return true; });
                });
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                while (std::chrono::steady_clock::now() < deadline) {
                    if (be.GetQueueStats().pending_requests > 0u) break;
                    std::this_thread::yield();
                }
            }
            return true;
        });
        REQUIRE_MESSAGE(peer_res.status.ok(), peer_res.status.message);
        REQUIRE(target_fut.valid());
        const GenerateResult target_res = target_fut.get();
        REQUIRE_MESSAGE(target_res.status.ok(), target_res.status.message);

        const BatchPlannerDiagnostics live_diag = be.GetBatchPlannerDiagnostics();
        const json::Object live_json = BuildBatchPlannerDiagnosticsJson(live_diag);
        CheckAll36KeysPresent(live_json);
        CHECK(live_json.find("spec_batch_suspends")->as_uint() > 0u);
        CHECK(live_json.find("spec_reactivations")->as_uint() > 0u);
        CHECK(live_json.find("spec_max_low_concurrency_steps")->as_uint() >= 2u);
        CHECK(live_json.find("spec_last_suspend_reason")->as_string() != "none");
        be.Unload();
    }

    // SI-3: ChatTokenTrack::desynced() wired into ChatStreamChunkAdapter::token_id_loss().
    {
        ld::ChatStreamChunkAdapter null_adapter(nullptr, "req-null", [](const si::TokenChunk&) { return true; });
        CHECK_FALSE(null_adapter.token_track().desynced());
        CHECK_FALSE(null_adapter.token_id_loss());
        (void)null_adapter.token_track().Take("unrecorded");
        CHECK(null_adapter.token_track().desynced());
        CHECK_FALSE(null_adapter.token_id_loss());

#if defined(SONDER_LLAMACPP_HAS_COMMON_CHAT)
        // Stream with needs_token_ids() == true: desyncing track_ immediately reports
        // token_id_loss() == true EVEN before any subsequent non-empty OnChunk sets
        // stream_->token_ids_missing() and while track_.ids_lost() is false.
        {
            LlamaCppBackend be;
            std::string tmpl_src;
            const chat_format_test::QwenTagVocab& vocab = chat_format_test::MakeQwenTagVocab();
            REQUIRE_MESSAGE(vocab.error.empty(), vocab.error);
            const std::string err = chat_format_test::LoadVocabAndTemplate(
                vocab.path, chat_format_test::TemplatePath(FindTemplateCase("qwen3.5-4b")), be, tmpl_src);
            REQUIRE_MESSAGE(err.empty(), err);

            ChatFmtRequest req;
            req.messages = {{"user", "Check weather", "", {}, "", ""}};
            req.tools = chat_format_test::TwoTools();
            req.extract_reasoning = true;
            ChatFmtPlan plan;
            std::unique_ptr<ChatFmtStream> stream;
            REQUIRE(be.PlanChat(req, plan, stream).ok());
            REQUIRE(plan.parser_needs_token_ids);
            REQUIRE((stream != nullptr && stream->needs_token_ids()));
            REQUIRE_FALSE(stream->token_ids_missing());

            ld::ChatStreamChunkAdapter adapter(std::move(stream), "req-w16c",
                                               [](const si::TokenChunk&) { return true; });
            CHECK_FALSE(adapter.token_track().desynced());
            CHECK_FALSE(adapter.token_track().ids_lost());
            CHECK_FALSE(adapter.token_id_loss());

            // Desync the track directly without calling OnChunk (so stream_->token_ids_missing()
            // remains false and track_.ids_lost() remains false).
            (void)adapter.token_track().Take("mismatch");
            CHECK(adapter.token_track().desynced());
            CHECK_FALSE(adapter.token_track().ids_lost());
            CHECK(adapter.token_id_loss());
        }

        // Stream with needs_token_ids() == false: desyncing track_ does NOT report token_id_loss().
        {
            LlamaCppBackend be;
            std::string tmpl_src;
            const std::string err =
                chat_format_test::LoadCase(FindTemplateCase("sonder-reasoning-standin"), be, tmpl_src);
            REQUIRE_MESSAGE(err.empty(), err);

            ChatFmtRequest req;
            req.messages = {{"user", "Hello", "", {}, "", ""}};
            req.extract_reasoning = true;
            ChatFmtPlan plan;
            std::unique_ptr<ChatFmtStream> stream;
            REQUIRE(be.PlanChat(req, plan, stream).ok());
            REQUIRE_FALSE(plan.parser_needs_token_ids);
            REQUIRE((stream != nullptr && !stream->needs_token_ids()));

            ld::ChatStreamChunkAdapter adapter(std::move(stream), "req-w16c-literal",
                                               [](const si::TokenChunk&) { return true; });
            (void)adapter.token_track().Take("mismatch");
            CHECK(adapter.token_track().desynced());
            CHECK_FALSE(adapter.token_id_loss());
        }
#endif
    }

    // SI-4: HostMemoryFloorGuard::unknown_samples() wired into host_memory_unknown warning details.
    {
#if defined(SONDER_HAS_LLAMASERVER_BACKEND) && SONDER_HAS_LLAMASERVER_BACKEND
        namespace ls = sonder::inference::llamaserver;
        constexpr std::uint64_t kGiB = 1ULL << 30;

        ls::HostMemoryFloorOptions fopts{};
        fopts.enabled = true;
        fopts.policy = ls::HostFloorPolicy::warn;
        fopts.floor_bytes = 8u * kGiB;
        fopts.resume_bytes = 12u * kGiB;
        fopts.consecutive_samples = 2u;
        fopts.sample_interval = std::chrono::milliseconds(10);

        ls::HostMemoryFloorGuard guard(fopts);
        auto now = std::chrono::steady_clock::time_point{} + std::chrono::seconds(10);
        guard.reset(now);
        CHECK(guard.unknown_samples() == 0u);

        CHECK(guard.observe(si::MemoryReading::unknown(), now).unknown_sample);
        CHECK(guard.unknown_samples() == 1u);
        now += std::chrono::milliseconds(10);
        CHECK(guard.observe(si::MemoryReading::unknown(), now).unknown_sample);
        CHECK(guard.unknown_samples() == 2u);
        guard.reset(now);
        CHECK(guard.unknown_samples() == 0u);

        // End-to-end Supervisor integration: host_memory_unknown warning details map carries
        // "unknown_samples" >= 1 alongside "floor_bytes", and clears when a known reading arrives.
        auto launches = std::make_shared<sonder_test::LaunchState>();
        ls::SupervisorOptions sopts = sonder_test::base_options();
        sopts.arguments = {"--model", "model.gguf", "--ctx-size", "4096"};
        sopts.health_check = [](std::uint16_t, std::chrono::milliseconds) { return true; };
        sopts.spill_guard.enabled = false;
        sopts.native_completion = false;
        sopts.kv_pairing_check = false;
        sopts.host_memory.floor = fopts;

        std::atomic<bool> emit_unknown{true};
        sopts.host_memory.provider = [&emit_unknown] {
            si::HostMemory m{};
            m.total_physical = si::MemoryReading::known(64u * kGiB);
            m.available_physical =
                emit_unknown.load() ? si::MemoryReading::unknown() : si::MemoryReading::known(40u * kGiB);
            m.source = "wave16c-fake";
            m.note = emit_unknown.load() ? "sensor offline" : "";
            return m;
        };

        auto sup = std::make_unique<ls::Supervisor>(sopts, std::make_unique<sonder_test::FakeLauncher>(launches));
        REQUIRE(sup->start().ok());

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        std::uint64_t observed_unknown_samples = 0u;
        std::string observed_floor_bytes;
        while (std::chrono::steady_clock::now() < deadline) {
            const si::BackendRuntimeStatus st = sup->runtime_status();
            for (const si::BackendWarning& w : st.warnings) {
                if (w.code == "host_memory_unknown") {
                    std::string unk_val;
                    std::string flr_val;
                    for (const auto& [dk, dv] : w.details) {
                        if (dk == "unknown_samples") unk_val = dv;
                        if (dk == "floor_bytes") flr_val = dv;
                    }
                    if (!unk_val.empty() && !flr_val.empty()) {
                        observed_unknown_samples = std::stoull(unk_val);
                        observed_floor_bytes = flr_val;
                    }
                }
            }
            if (observed_unknown_samples >= 1u) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        CHECK(observed_unknown_samples >= 1u);
        CHECK(observed_floor_bytes == std::to_string(fopts.floor_bytes));

        emit_unknown.store(false);
        bool cleared = false;
        while (std::chrono::steady_clock::now() < deadline) {
            const si::BackendRuntimeStatus st = sup->runtime_status();
            const bool present = std::any_of(st.warnings.begin(), st.warnings.end(),
                                             [](const si::BackendWarning& w) { return w.code == "host_memory_unknown"; });
            if (!present) {
                cleared = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        CHECK(cleared);
#endif
    }
}

TEST_CASE("wave16c: comment-stripped non-test production code_occ >= 2 for all 4 Wave-25 C++ header orphans") {
    // Sanity-check comment/string stripper itself so a broken stripper cannot fabricate passes.
    CHECK(CountCodeIdentifierOccurrences(
              "// is_known_zero\n/* is_known_zero */\nconst char* s = \"is_known_zero\";\nauto r = R\"(is_known_zero)\";\n",
              "is_known_zero") == 0u);
    CHECK(CountCodeIdentifierOccurrences("bool f() { return x.is_known_zero(); }", "is_known_zero") == 1u);

    const std::filesystem::path root = LocateRepoRoot();
    REQUIRE_MESSAGE(!root.empty(), "Could not locate Sonder-Inference repository root");

    const auto sum_code_occ = [&](std::string_view ident,
                                  std::span<const std::string_view> rel_paths) -> std::size_t {
        std::size_t total = 0u;
        for (const std::string_view rel : rel_paths) {
            std::filesystem::path p = root;
            std::size_t start = 0u;
            while (start < rel.size()) {
                const std::size_t slash = rel.find('/', start);
                const std::string_view part =
                    (slash == std::string_view::npos) ? rel.substr(start) : rel.substr(start, slash - start);
                p /= std::string(part);
                if (slash == std::string_view::npos) break;
                start = slash + 1u;
            }
            total += CountCodeIdentifierOccurrences(ReadFileText(p), ident);
        }
        return total;
    };

    constexpr std::array<std::string_view, 2> kSi1Files = {
        "include/sonder/inference/device.hpp",
        "src/backends/llamaserver/host_memory.cpp",
    };
    constexpr std::array<std::string_view, 2> kSi2Files = {
        "src/backends/llamacpp/speculation_transition.hpp",
        "src/backends/llamacpp/llamacpp_backend.cpp",
    };
    constexpr std::array<std::string_view, 2> kSi3Files = {
        "src/backends/llamacpp/chat_token_track.hpp",
        "src/backends/llamacpp/chat_plan.hpp",
    };
    constexpr std::array<std::string_view, 2> kSi4Files = {
        "src/backends/llamaserver/host_memory.hpp",
        "src/backends/llamaserver/supervisor_host_memory.cpp",
    };

    const std::size_t occ_is_known_zero = sum_code_occ("is_known_zero", kSi1Files);
    const std::size_t occ_history_synced = sum_code_occ("history_synced", kSi2Files);
    const std::size_t occ_desynced = sum_code_occ("desynced", kSi3Files);
    const std::size_t occ_unknown_samples = sum_code_occ("unknown_samples", kSi4Files);

    CHECK(occ_is_known_zero >= 2u);
    CHECK(occ_history_synced >= 2u);
    CHECK(occ_desynced >= 2u);
    CHECK(occ_unknown_samples >= 2u);
}
