// Wave-15U CTest verification suite covering:
//   1) PrefixCoalescer::Configure compile-time noexcept guarantee (eliminating any
//      theoretical std::terminate risk inside ~CleanupGuard() noexcept).
//   2) End-to-end authorized binding -> L2 Radix seed -> RegisterKvPrefixResidentFromL2 ->
//      ApplyKvPrefixHintJson -> revoke/expire -> drain -> re-link next generation ->
//      ApplyKvPrefixHintJson fresh soft-lease refresh + InspectKvPrefixHint verification.
//   3) Multi-threaded concurrent drain + RegisterKvPrefixResidentFromL2 + ApplyKvPrefixHintJson
//      barrier stress test (>= 4 threads, >= 200 iterations each) proving zero deadlocks,
//      zero crashes, and deterministic post-barrier L2 soft-lease refresh.
//   4) Closed 11-key HTTP POST /v1/sonder/kv-prefix/inspect receipt invariance +
//      /v1/sonder/health exposing the 4 newly wired Wave-17 StepCostEstimator fields.
//   5) All 4 wired Wave-17 StepCostEstimator orphans (total_samples, decode_samples,
//      mixed_samples, last_observed_ms) across prefill, pure-decode, mixed observations,
//      Reset(), AggregateModelBackendStats, BuildBatchPlannerDiagnosticsJson, and live
//      LlamaCppBackend::Generate -> GetBatchPlannerDiagnostics() -> Unload().

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include "batch_scheduler.hpp"
#include "ggml.h"
#include "gguf.h"
#include "ocsr14_unpack.hpp"
#include "prefix_coalescer.hpp"
#include "sonder/backends/llamacpp/llamacpp_backend.h"
#include "sonder/inference/backend.hpp"
#include "sonder/inference/backends/llamacpp.hpp"
#include "sonder/inference/json.hpp"
#include "sonder/inference/server.hpp"
#include "wave15k_diag_helpers.hpp"

namespace {

using namespace sonder::backends::llamacpp;
namespace si = sonder::inference;
namespace srv = sonder::inference::server;
namespace json = sonder::inference::json;

static_assert(noexcept(std::declval<PrefixCoalescer&>().Configure(PrefixCoalescerConfig{})));

struct ScopedFileRemove {
    std::string path;
    ~ScopedFileRemove() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

std::string MakeTempTinyGgufPath(const std::string& suffix) {
    static std::atomic<unsigned> seq{0};
    const std::string fname = "sonder_w15u_" +
                              std::to_string(static_cast<unsigned long long>(
                                  std::chrono::steady_clock::now().time_since_epoch().count())) +
                              "_" + std::to_string(seq.fetch_add(1u)) + "_" + suffix;
    const std::u8string u8 = (std::filesystem::temp_directory_path() / fname).u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

std::string WriteTinyLlamaGguf(const std::string& suffix) {
    struct GgufDeleter {
        void operator()(gguf_context* p) const noexcept {
            if (p != nullptr) gguf_free(p);
        }
    };
    struct GgmlDeleter {
        void operator()(ggml_context* p) const noexcept {
            if (p != nullptr) ggml_free(p);
        }
    };

    constexpr std::int64_t kEmbd = 32;
    constexpr std::int64_t kHead = 1;
    constexpr std::int64_t kHeadKv = 1;
    constexpr std::int64_t kFf = 32;
    constexpr std::int64_t kVocab = 18;

    std::unique_ptr<gguf_context, GgufDeleter> ctx(gguf_init_empty());
    REQUIRE(ctx != nullptr);
    gguf_set_val_str(ctx.get(), "general.architecture", "llama");
    gguf_set_val_str(ctx.get(), "general.name", "w15u-tiny-llama");
    gguf_set_val_u32(ctx.get(), "llama.context_length", 128u);
    gguf_set_val_u32(ctx.get(), "llama.embedding_length", static_cast<std::uint32_t>(kEmbd));
    gguf_set_val_u32(ctx.get(), "llama.block_count", 1u);
    gguf_set_val_u32(ctx.get(), "llama.feed_forward_length", static_cast<std::uint32_t>(kFf));
    gguf_set_val_u32(ctx.get(), "llama.attention.head_count", static_cast<std::uint32_t>(kHead));
    gguf_set_val_u32(ctx.get(), "llama.attention.head_count_kv", static_cast<std::uint32_t>(kHeadKv));
    gguf_set_val_f32(ctx.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_f32(ctx.get(), "llama.rope.freq_base", 10000.0f);
    gguf_set_val_str(ctx.get(), "tokenizer.ggml.model", "llama");
    gguf_set_val_str(ctx.get(), "tokenizer.ggml.pre", "default");
    gguf_set_val_u32(ctx.get(), "tokenizer.ggml.bos_token_id", 1u);
    gguf_set_val_u32(ctx.get(), "tokenizer.ggml.eos_token_id", 2u);
    gguf_set_val_bool(ctx.get(), "tokenizer.ggml.add_bos_token", true);

    std::vector<std::string> toks = {"<unk>", "<s>", "</s>", "a", "b", "c", "d", "e", "f",
                                     "g", "h", "i", "j", "k", "l", "m", "n", "o"};
    std::vector<const char*> tok_ptrs;
    std::vector<float> scores(kVocab, 0.0f);
    std::vector<std::int32_t> types(kVocab, 1);
    types[0] = 3;
    types[1] = 3;
    types[2] = 3;
    for (const auto& t : toks) tok_ptrs.push_back(t.c_str());
    gguf_set_arr_str(ctx.get(), "tokenizer.ggml.tokens", tok_ptrs.data(), tok_ptrs.size());
    gguf_set_arr_data(ctx.get(), "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
    gguf_set_arr_data(ctx.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());

    ggml_init_params gp{16u * 1024u * 1024u, nullptr, false};
    std::unique_ptr<ggml_context, GgmlDeleter> gctx(ggml_init(gp));
    REQUIRE(gctx != nullptr);

    auto add_1d = [&](const char* name, std::int64_t n, float val) {
        ggml_tensor* t = ggml_new_tensor_1d(gctx.get(), GGML_TYPE_F32, n);
        ggml_set_name(t, name);
        auto* p = static_cast<float*>(t->data);
        std::fill(p, p + n, val);
        gguf_add_tensor(ctx.get(), t);
    };
    auto add_2d = [&](const char* name, std::int64_t n0, std::int64_t n1) {
        ggml_tensor* t = ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, n0, n1);
        ggml_set_name(t, name);
        auto* p = static_cast<float*>(t->data);
        const std::int64_t total = n0 * n1;
        for (std::int64_t i = 0; i < total; ++i) {
            p[i] = static_cast<float>(((i * 37) % 19) - 9) * 0.01f;
        }
        gguf_add_tensor(ctx.get(), t);
    };

    add_2d("token_embd.weight", kEmbd, kVocab);
    add_2d("output.weight", kEmbd, kVocab);
    add_1d("output_norm.weight", kEmbd, 1.0f);
    add_1d("blk.0.attn_norm.weight", kEmbd, 1.0f);
    add_2d("blk.0.attn_q.weight", kEmbd, kEmbd);
    add_2d("blk.0.attn_k.weight", kEmbd, kEmbd);
    add_2d("blk.0.attn_v.weight", kEmbd, kEmbd);
    add_2d("blk.0.attn_output.weight", kEmbd, kEmbd);
    add_1d("blk.0.ffn_norm.weight", kEmbd, 1.0f);
    add_2d("blk.0.ffn_gate.weight", kEmbd, kFf);
    add_2d("blk.0.ffn_up.weight", kEmbd, kFf);
    add_2d("blk.0.ffn_down.weight", kFf, kEmbd);

    const std::string path = MakeTempTinyGgufPath(suffix);
    REQUIRE(gguf_write_to_file(ctx.get(), path.c_str(), false));
    return path;
}

#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
std::string Sha256Hex(std::string_view s) {
    const auto d = Ocsr14Sha256(reinterpret_cast<const std::uint8_t*>(s.data()), s.size());
    return Ocsr14BytesToHex(d.data(), d.size());
}

std::string MakeCanonicalHintJson(
    const std::string& p_hex, const std::string& s_hex,
    const std::string& cal_sha, const std::string& pfx_sha,
    std::uint64_t bytes, std::uint64_t gen, std::uint64_t rev, std::uint64_t ttl_ms) {
    const std::uint64_t est_tokens = (bytes + 3u) / 4u;
    const std::string slot_hex = Sha256Hex("[\"" + s_hex + "\",\"" + pfx_sha + "\"]");
    std::uint64_t seed = 0u;
    for (std::size_t i = 0u; i < 8u; ++i) {
        const char c = slot_hex[i];
        seed = seed * 16u + static_cast<std::uint64_t>(c <= '9' ? c - '0' : c - 'a' + 10);
    }
    const std::uint64_t slot_hint = seed % 8u;
    const std::string hint_id = Sha256Hex(
        "[\"sonder.runtime.kv_prefix_hint/1\",\"" + p_hex + "\",\"" + s_hex + "\",\"" +
        pfx_sha + "\"," + std::to_string(bytes) + "," + std::to_string(est_tokens) +
        ",1,1," + std::to_string(rev) + ",\"" + cal_sha + "\"," +
        std::to_string(ttl_ms) + "," + std::to_string(slot_hint) + "," +
        std::to_string(gen) + "]");
    return "{\"calibration_sha256\":\"" + cal_sha +
           "\",\"estimated_shared_tokens\":" + std::to_string(est_tokens) +
           ",\"generation\":" + std::to_string(gen) +
           ",\"hint_id\":\"" + hint_id +
           "\",\"mode\":\"pin_existing_only\",\"policy_epoch\":1"
           ",\"prefix_sha256\":\"" + pfx_sha +
           "\",\"principal_sha256\":\"" + p_hex +
           "\",\"revision\":" + std::to_string(rev) +
           ",\"schema\":\"sonder.runtime.kv_prefix_hint/1\""
           ",\"scope_sha256\":\"" + s_hex +
           "\",\"selection_epoch\":1,\"shared_byte_len\":" + std::to_string(bytes) +
           ",\"slot_hint\":" + std::to_string(slot_hint) +
           ",\"ttl_ms\":" + std::to_string(ttl_ms) + "}";
}
#endif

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

#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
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
#endif

}  // namespace

TEST_CASE("wave15u: PrefixCoalescer::Configure is noexcept and resets active state and stats") {
    PrefixCoalescerConfig cfg{};
    cfg.enabled = true;
    cfg.architecture = si::ModelArchitecture::attention_only;
    cfg.min_coalesce_prefix_tokens = 4u;
    cfg.max_followers_per_producer = 4u;
    cfg.max_coalesce_wait_ms = 5000u;
    PrefixCoalescer c(cfg);

    const std::vector<Token> prefix{1, 2, 3, 4, 5, 6};
    CHECK(c.OnAdmit(0u, prefix, 0u, 0u, "sc").role == CoalesceRole::kIndependent);
    CHECK(c.OnAdmit(1u, prefix, 0u, 1u, "sc").role == CoalesceRole::kHeldFollower);
    CHECK(c.ActiveSlotCount() == 2u);

    PrefixCoalescerConfig reset_cfg{};
    reset_cfg.enabled = false;
    c.Configure(reset_cfg);
    CHECK_FALSE(c.IsEnabled());
    CHECK(c.ActiveSlotCount() == 0u);
    CHECK(c.ProducerSlotCount() == 0u);
    CHECK(c.HeldFollowerCount() == 0u);
    CHECK(c.stats().coalesced_groups == 0u);
}

TEST_CASE("wave15u: end-to-end revoke/expire -> drain -> re-link -> ApplyKvPrefixHintJson refreshes L2 soft lease") {
#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
    std::atomic<std::uint64_t> now{10'000u};
    LlamaCppBackend be;
    be.SetRadixCacheClock([&]() { return now.load(std::memory_order_acquire); });

    const std::string p_hex(64u, 'a');
    const std::string s_hex(64u, 'b');
    const std::string cal_hex(64u, 'c');
    const std::string pfx_hex(64u, 'd');
    const KvPrefixHintIdentity auth{p_hex, s_hex, "m", "t", "c"};
    const std::array<Token, 4> toks{20, 21, 22, 23};

    // Generation 1: authorize, seed L2 Radix entry, link, apply hint, verify soft lease active.
    REQUIRE(be.AuthorizeKvPrefixHintScope(auth, cal_hex, pfx_hex, 128u, 1u, 1u, 1u, 1u, toks));
    bool gen1_ok = false;
    be.WithPinnedRadixEntryForTest(s_hex, toks, 128u, [&] {
        REQUIRE(be.RegisterKvPrefixResidentFromL2(toks, "test-pin-sess", s_hex, 128u, /*require_scope_match=*/true));
        const std::string hint1 = MakeCanonicalHintJson(p_hex, s_hex, cal_hex, pfx_hex, 128u, 1u, 1u, 5'000u);
        REQUIRE(be.ApplyKvPrefixHintJson(auth, hint1) == KvPrefixHintOutcome::kAccepted);
        CHECK(be.GetRadixSoftLeaseDiagnostics().active_leases == 1u);

        const auto m1 = be.InspectKvPrefixHint(auth);
        REQUIRE(m1.has_value());
        CHECK(m1->soft_lease_active);
        CHECK(m1->session_total_bytes == 128u);
        gen1_ok = true;

        // Preempt/revoke generation 1 (bumping minimum generation to 2) -> drains L2 revoke.
        REQUIRE(be.RevokeKvPrefixHintByPrincipalScope(p_hex, s_hex, 2u));
        CHECK(be.GetPendingL2HintRevokeCount() == 0u);
        CHECK(be.GetRadixSoftLeaseDiagnostics().active_leases == 0u);
    });
    REQUIRE(gen1_ok);

    // Generation 2: re-authorize next generation, seed updated L2 entry, drain + re-link, apply hint.
    REQUIRE(be.AuthorizeKvPrefixHintScope(auth, cal_hex, pfx_hex, 256u, 1u, 1u, 2u, 2u, toks));
    bool gen2_ok = false;
    be.WithPinnedRadixEntryForTest(s_hex, toks, 256u, [&] {
        REQUIRE(be.TickKvPrefixHints());
        CHECK(be.GetPendingL2HintRevokeCount() == 0u);
        REQUIRE(be.RegisterKvPrefixResidentFromL2(toks, "test-pin-sess", s_hex, 256u, /*require_scope_match=*/true));
        const std::string hint2 = MakeCanonicalHintJson(p_hex, s_hex, cal_hex, pfx_hex, 256u, 2u, 2u, 4'000u);
        REQUIRE(be.ApplyKvPrefixHintJson(auth, hint2) == KvPrefixHintOutcome::kAccepted);
        CHECK(be.GetRadixSoftLeaseDiagnostics().active_leases == 1u);

        const auto m2 = be.InspectKvPrefixHint(auth);
        REQUIRE(m2.has_value());
        CHECK(m2->soft_lease_active);
        CHECK(m2->session_total_bytes >= 256u);
        CHECK(m2->session_total_bytes == be.GetRadixSessionBytes("test-pin-sess"));

        // Advance past TTL expiry, tick to drain, then re-link gen 3 and verify fresh soft lease.
        now.store(20'000u, std::memory_order_release);
        REQUIRE(be.TickKvPrefixHints());
        CHECK(be.GetPendingL2HintRevokeCount() == 0u);
        CHECK(be.GetRadixSoftLeaseDiagnostics().active_leases == 0u);

        REQUIRE(be.AuthorizeKvPrefixHintScope(auth, cal_hex, pfx_hex, 256u, 1u, 1u, 3u, 2u, toks));
        REQUIRE(be.RegisterKvPrefixResidentFromL2(toks, "test-pin-sess", s_hex, 256u, /*require_scope_match=*/true));
        const std::string hint3 = MakeCanonicalHintJson(p_hex, s_hex, cal_hex, pfx_hex, 256u, 2u, 3u, 6'000u);
        REQUIRE(be.ApplyKvPrefixHintJson(auth, hint3) == KvPrefixHintOutcome::kAccepted);
        CHECK(be.GetRadixSoftLeaseDiagnostics().active_leases == 1u);

        const auto m3 = be.InspectKvPrefixHint(auth);
        REQUIRE(m3.has_value());
        CHECK(m3->soft_lease_active);
        CHECK(m3->session_total_bytes >= 256u);
        gen2_ok = true;
    });
    REQUIRE(gen2_ok);
#else
    CHECK(true);
#endif
}

TEST_CASE("wave15u: concurrent drain, RegisterKvPrefixResidentFromL2, and ApplyKvPrefixHintJson barrier") {
#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
    std::atomic<std::uint64_t> now{50'000u};
    LlamaCppBackend be;
    be.SetRadixCacheClock([&]() { return now.load(std::memory_order_acquire); });

    const std::string p_hex(64u, '1');
    const std::string s_hex(64u, '2');
    const std::string cal_hex(64u, '3');
    const std::string pfx_hex(64u, '4');
    const KvPrefixHintIdentity auth{p_hex, s_hex, "m", "t", "c"};
    const std::array<Token, 4> toks{30, 31, 32, 33};

    REQUIRE(be.AuthorizeKvPrefixHintScope(auth, cal_hex, pfx_hex, 128u, 1u, 1u, 1u, 1u, toks));
    bool stress_ran = false;
    be.WithPinnedRadixEntryForTest(s_hex, toks, 128u, [&] {
        constexpr int kIters = 240;
        std::atomic<bool> go{false};
        std::atomic<int> rev_ops{0};
        std::atomic<int> relink_ops{0};
        std::atomic<int> apply_ops{0};
        std::atomic<int> tick_ops{0};

        std::thread t_preempt;
        std::thread t_relink;
        std::thread t_apply;
        std::thread t_tick_relink;
        struct ThreadJoinGuard {
            std::atomic<bool>& go;
            std::array<std::thread*, 4> threads;
            ~ThreadJoinGuard() noexcept {
                go.store(true, std::memory_order_release);
                for (std::thread* t : threads) {
                    if (t != nullptr && t->joinable()) t->join();
                }
            }
        } join_guard{go, {&t_preempt, &t_relink, &t_apply, &t_tick_relink}};

        t_preempt = std::thread([&] {
            while (!go.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            for (int i = 0; i < kIters; ++i) {
                be.NotifyKvPrefixHintForegroundStart();
                (void)be.TickKvPrefixHints();
                be.NotifyKvPrefixHintForegroundEnd();
                if ((i & 15) == 15) {
                    (void)be.RevokeKvPrefixHintByPrincipalScope(p_hex, s_hex, 1u);
                }
                rev_ops.fetch_add(1, std::memory_order_relaxed);
            }
        });

        t_relink = std::thread([&] {
            while (!go.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            for (int i = 0; i < kIters; ++i) {
                (void)be.RegisterKvPrefixResidentFromL2(
                    toks, "test-pin-sess", s_hex, 128u, /*require_scope_match=*/true);
                relink_ops.fetch_add(1, std::memory_order_relaxed);
            }
        });

        t_apply = std::thread([&] {
            while (!go.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            for (int i = 0; i < kIters; ++i) {
                const std::string h = MakeCanonicalHintJson(
                    p_hex, s_hex, cal_hex, pfx_hex, 128u, 1u,
                    static_cast<std::uint64_t>(i + 1), 10'000u);
                (void)be.ApplyKvPrefixHintJson(auth, h);
                apply_ops.fetch_add(1, std::memory_order_relaxed);
            }
        });

        t_tick_relink = std::thread([&] {
            while (!go.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            for (int i = 0; i < kIters; ++i) {
                (void)be.TickKvPrefixHints();
                (void)be.RegisterKvPrefixResidentFromL2(
                    toks, "test-pin-sess", s_hex, 128u, /*require_scope_match=*/true);
                tick_ops.fetch_add(1, std::memory_order_relaxed);
            }
        });

        go.store(true, std::memory_order_release);
        t_preempt.join();
        t_relink.join();
        t_apply.join();
        t_tick_relink.join();

        CHECK(rev_ops.load() == kIters);
        CHECK(relink_ops.load() == kIters);
        CHECK(apply_ops.load() == kIters);
        CHECK(tick_ops.load() == kIters);

        // Deterministic post-barrier verification: drain any pending revokes, re-authorize
        // fresh generation, re-link L2, and confirm ApplyKvPrefixHintJson activates a fresh lease.
        REQUIRE(be.TickKvPrefixHints());
        CHECK(be.GetPendingL2HintRevokeCount() == 0u);
        REQUIRE(be.AuthorizeKvPrefixHintScope(auth, cal_hex, pfx_hex, 128u, 1u, 1u, 1000u, 1u, toks));
        REQUIRE(be.RegisterKvPrefixResidentFromL2(
            toks, "test-pin-sess", s_hex, 128u, /*require_scope_match=*/true));
        const std::string final_hint = MakeCanonicalHintJson(
            p_hex, s_hex, cal_hex, pfx_hex, 128u, 1u, 1000u, 15'000u);
        REQUIRE(be.ApplyKvPrefixHintJson(auth, final_hint) == KvPrefixHintOutcome::kAccepted);
        CHECK(be.GetRadixSoftLeaseDiagnostics().active_leases == 1u);

        const auto inspected = be.InspectKvPrefixHint(auth);
        REQUIRE(inspected.has_value());
        CHECK(inspected->soft_lease_active);
        CHECK(inspected->session_total_bytes == 128u);
        stress_ran = true;
    });
    REQUIRE(stress_ran);
#else
    CHECK(true);
#endif
}

TEST_CASE("wave15u: StepCostEstimator 4 wired fields across prefill, decode, mixed, Reset, and live Generate") {
    // 1. Direct StepCostEstimator transitions: prefill -> pure-decode -> mixed -> invalid -> Reset().
    StepCostEstimator est{};
    CHECK(est.total_samples() == 0u);
    CHECK(est.decode_samples() == 0u);
    CHECK(est.mixed_samples() == 0u);
    CHECK(est.last_observed_ms() == doctest::Approx(0.0));

    est.Observe(StepCostObservation{0, 128, 0, 12.5});
    CHECK(est.total_samples() == 1u);
    CHECK(est.decode_samples() == 0u);
    CHECK(est.mixed_samples() == 0u);
    CHECK(est.last_observed_ms() == doctest::Approx(12.5));

    est.Observe(StepCostObservation{4, 0, 128, 3.25});
    CHECK(est.total_samples() == 2u);
    CHECK(est.decode_samples() == 1u);
    CHECK(est.mixed_samples() == 0u);
    CHECK(est.last_observed_ms() == doctest::Approx(3.25));

    est.Observe(StepCostObservation{2, 64, 256, 9.75});
    CHECK(est.total_samples() == 3u);
    CHECK(est.decode_samples() == 2u);
    CHECK(est.mixed_samples() == 1u);
    CHECK(est.last_observed_ms() == doctest::Approx(9.75));

    // Invalid observations are ignored without disturbing the 4 gauges.
    est.Observe(StepCostObservation{1, 0, 64, -1.0});
    est.Observe(StepCostObservation{1, 0, 64, std::numeric_limits<double>::quiet_NaN()});
    est.Observe(StepCostObservation{0, 0, 64, 5.0});
    CHECK(est.total_samples() == 3u);
    CHECK(est.decode_samples() == 2u);
    CHECK(est.mixed_samples() == 1u);
    CHECK(est.last_observed_ms() == doctest::Approx(9.75));

    est.Reset();
    CHECK(est.total_samples() == 0u);
    CHECK(est.decode_samples() == 0u);
    CHECK(est.mixed_samples() == 0u);
    CHECK(est.last_observed_ms() == doctest::Approx(0.0));

    // 2. AggregateModelBackendStats & BuildBatchPlannerDiagnosticsJson propagation.
    ModelBackendStatsSnapshot s1{};
    s1.batch_planner.estimator_total_samples = 2u;
    s1.batch_planner.estimator_decode_samples = 1u;
    s1.batch_planner.estimator_mixed_samples = 0u;
    s1.batch_planner.estimator_last_observed_ms = 4.0;
    ModelBackendStatsSnapshot s2{};
    s2.batch_planner.estimator_total_samples = 3u;
    s2.batch_planner.estimator_decode_samples = 2u;
    s2.batch_planner.estimator_mixed_samples = 1u;
    s2.batch_planner.estimator_last_observed_ms = 7.5;
    const std::array<ModelBackendStatsSnapshot, 2> snaps{s1, s2};
    const ModelBackendStatsSnapshot agg = AggregateModelBackendStats(snaps);
    CHECK(agg.batch_planner.estimator_total_samples == 5u);
    CHECK(agg.batch_planner.estimator_decode_samples == 3u);
    CHECK(agg.batch_planner.estimator_mixed_samples == 1u);
    CHECK(agg.batch_planner.estimator_last_observed_ms == doctest::Approx(7.5));

    const json::Object bp_json = BuildBatchPlannerDiagnosticsJson(agg.batch_planner);
    REQUIRE(bp_json.find("estimator_total_samples") != nullptr);
    REQUIRE(bp_json.find("estimator_decode_samples") != nullptr);
    REQUIRE(bp_json.find("estimator_mixed_samples") != nullptr);
    REQUIRE(bp_json.find("estimator_last_observed_ms") != nullptr);
    CHECK(bp_json.find("estimator_total_samples")->as_int() == 5);
    CHECK(bp_json.find("estimator_decode_samples")->as_int() == 3);
    CHECK(bp_json.find("estimator_mixed_samples")->as_int() == 1);
    CHECK(bp_json.find("estimator_last_observed_ms")->as_double() == doctest::Approx(7.5));

    // 3. Live LlamaCppBackend single-slot Generate() surfaces estimator snapshots race-free
    //    on GetBatchPlannerDiagnostics(), and Unload() clears all 4 fields to 0.
    const std::string gguf_path = WriteTinyLlamaGguf("step_cost_15u.gguf");
    const ScopedFileRemove cleanup{gguf_path};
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

    const auto d_init = be.GetBatchPlannerDiagnostics();
    CHECK(d_init.estimator_total_samples == 0u);
    CHECK(d_init.estimator_decode_samples == 0u);
    CHECK(d_init.estimator_mixed_samples == 0u);
    CHECK(d_init.estimator_last_observed_ms == doctest::Approx(0.0));

    GenerateRequest req{};
    req.prompt = {1, 3, 4, 5};
    req.max_new_tokens = 3;
    req.sampling.temperature = 0.0F;
    const GenerateResult res = be.Generate(req, [](const TokenEvent&) { return true; });
    REQUIRE_MESSAGE(res.status.ok(), res.status.message);

    const auto d_after = be.GetBatchPlannerDiagnostics();
    CHECK(d_after.estimator_total_samples >= 2u);
    CHECK(d_after.estimator_decode_samples >= 1u);
    CHECK(d_after.estimator_mixed_samples == 0u);
    CHECK(std::isfinite(d_after.estimator_last_observed_ms));
    CHECK(d_after.estimator_last_observed_ms >= 0.0);

    be.Unload();
    const auto d_reset = be.GetBatchPlannerDiagnostics();
    CHECK(d_reset.estimator_total_samples == 0u);
    CHECK(d_reset.estimator_decode_samples == 0u);
    CHECK(d_reset.estimator_mixed_samples == 0u);
    CHECK(d_reset.estimator_last_observed_ms == doctest::Approx(0.0));
}

TEST_CASE("wave15u: /v1/sonder/health exposes estimator fields and inspect remains closed 11 keys") {
    const std::string gguf_path = WriteTinyLlamaGguf("health_inspect_15u.gguf");
    const ScopedFileRemove cleanup{gguf_path};

    si::LlamaCppBackendOptions bopts;
    bopts.gpu_layers = 0;
    bopts.use_mmap = false;
    auto core = si::make_llamacpp_backend(bopts);
    REQUIRE(core != nullptr);

    srv::ServerOptions sopts;
    sopts.host = "127.0.0.1";
    sopts.port = 0;
    sopts.token = "w15u-secret-token";
    sopts.backend_instance = core;
    sopts.models = {gguf_path};
    sopts.device = "cpu:0";
    sopts.scheduler = srv::SchedulerPolicy::off;

    srv::Server server(sopts);
    const auto st = server.start();
    REQUIRE_MESSAGE(st.ok(), st.message());
    const std::uint16_t port = server.port();

    const HttpReply hz = HttpGet(port, "/v1/sonder/health", sopts.token);
    REQUIRE(hz.status == 200);
    const auto hz_parsed = json::parse(hz.body);
    REQUIRE(hz_parsed.ok());

    const json::Object* rt_bp = nullptr;
    const auto* backends_v = hz_parsed.value().as_object().find("backends");
    REQUIRE(backends_v != nullptr);
    REQUIRE(backends_v->is_array());
    for (const auto& bv : backends_v->as_array()) {
        if (!bv.is_object()) continue;
        const auto* name_v = bv.as_object().find("name");
        if (name_v == nullptr || name_v->as_string() != "llamacpp") continue;
        const auto* rt_v = bv.as_object().find("runtime");
        if (rt_v != nullptr && rt_v->is_object()) {
            const auto* rtd_v = rt_v->as_object().find("diagnostics");
            if (rtd_v != nullptr && rtd_v->is_object()) {
                const auto* bp_v = rtd_v->as_object().find("batch_planner");
                if (bp_v != nullptr && bp_v->is_object()) {
                    rt_bp = &bp_v->as_object();
                }
            }
        }
    }
    REQUIRE(rt_bp != nullptr);
    REQUIRE(rt_bp->find("estimator_total_samples") != nullptr);
    REQUIRE(rt_bp->find("estimator_decode_samples") != nullptr);
    REQUIRE(rt_bp->find("estimator_mixed_samples") != nullptr);
    REQUIRE(rt_bp->find("estimator_last_observed_ms") != nullptr);
    CHECK(rt_bp->find("estimator_total_samples")->as_int() == 0);
    CHECK(rt_bp->find("estimator_decode_samples")->as_int() == 0);
    CHECK(rt_bp->find("estimator_mixed_samples")->as_int() == 0);
    CHECK(rt_bp->find("estimator_last_observed_ms")->as_double() == doctest::Approx(0.0));

#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
    const std::string p_hex(64u, 'a');
    const std::string s_hex(64u, 'b');
    const std::string cal_hex(64u, 'c');
    const std::string pfx_hex(64u, 'd');
    const std::string model_id = std::filesystem::path(gguf_path).filename().string();

    si::LlamaCppVerifiedPrefixBinding bind{};
    bind.principal = p_hex;
    bind.scope = s_hex;
    bind.model = model_id;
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
    REQUIRE(si::authorize_llamacpp_kv_prefix_hint(*core, model_id, bind));
    const std::vector<std::uint8_t> blob(64u, 0x5Au);
    REQUIRE(si::publish_llamacpp_verified_foreground_prefix(*core, model_id, bind, blob, 1.5));

    const std::string inspect_req =
        "{\"schema\":\"sonder.runtime.kv_prefix_inspect/1\","
        "\"principal_sha256\":\"" + p_hex + "\","
        "\"scope_sha256\":\"" + s_hex + "\"}";
    const HttpReply ir = HttpPost(port, "/v1/sonder/kv-prefix/inspect", inspect_req, sopts.token);
    REQUIRE(ir.status == 200);
    const auto ir_parsed = json::parse(ir.body);
    REQUIRE(ir_parsed.ok());
    const auto& ir_obj = ir_parsed.value().as_object();
    CHECK(ir_obj.size() == 11u);
    REQUIRE(ir_obj.find("schema") != nullptr);
    REQUIRE(ir_obj.find("found") != nullptr);
    CHECK(ir_obj.find("schema")->as_string() == "sonder.inference.kv_prefix_inspect_receipt/1");
    CHECK(ir_obj.find("found")->as_bool());
    CHECK(ir_obj.find("session_total_bytes") == nullptr);
#endif

    server.stop();
}
