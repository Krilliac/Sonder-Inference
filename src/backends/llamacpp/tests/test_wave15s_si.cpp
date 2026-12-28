// Wave-15S CTest verification suite covering:
//   1) Clock-epoch swap hygiene: prior-epoch soft leases expire under
//      RadixPrefixCache::SetClock (preserving hard pins) and
//      LlamaCppBackend::SetRadixCacheClock synchronously drains pending L2
//      hint revocations.
//   2) Per-path FusedQ8LmHeadDiagnostics (topk_gumbel_* and wave15i_*) and
//      TreeDraftVerifyDiagnostics (VerifyTreeDraftRow accept, resample,
//      invalid fallback) plus /healthz JSON exposure.
//   3) All 4 Wave-15 C++ AST orphans:
//      - RestoreCostGate::PredictRestoreMs (RadixEntryMetrics ->
//        KvPrefixHintInspectMetrics -> LlamaCppKvPrefixHintMetrics)
//      - RadixPrefixCache::active_soft_leases
//      - RadixPrefixCache::session_soft_lease_cap_bytes
//      - PrefixCoalescer::ActiveSlotCount
//   4) Closed 11-key wire contract regression for POST /v1/sonder/kv-prefix/inspect.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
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
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include "ggml.h"
#include "gguf.h"
#include "ocsr14_unpack.hpp"
#include "prefix_coalescer.hpp"
#include "radix_cache.hpp"
#include "routed_moe_swiglu.hpp"
#include "si_kv_prefix_receiver.hpp"
#include "sonder/backends/llamacpp/llamacpp_backend.h"
#include "sonder/inference/backend.hpp"
#include "sonder/inference/backends/llamacpp.hpp"
#include "sonder/inference/json.hpp"
#include "sonder/inference/server.hpp"

namespace {

using namespace sonder::backends::llamacpp;
namespace si = sonder::inference;
namespace srv = sonder::inference::server;
namespace json = sonder::inference::json;

struct ScopedFileRemove {
    std::string path;
    ~ScopedFileRemove() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

std::string MakeTempTinyGgufPath(const std::string& suffix) {
    static std::atomic<unsigned> seq{0};
    const std::string fname = "sonder_w15s_" +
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
    gguf_set_val_str(ctx.get(), "general.name", "w15s-tiny-llama");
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

struct HttpReply {
    int status = 0;
    std::string body;
};

HttpReply SendRawHttp(std::uint16_t port, const std::string& raw_request) {
    HttpReply out{};
#if defined(_WIN32)
    WSADATA wsa{};
    const bool wsa_ok = (WSAStartup(MAKEWORD(2, 2), &wsa) == 0);
    SOCKET fd = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    REQUIRE(fd != INVALID_SOCKET);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    REQUIRE(inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) == 1);
    REQUIRE(connect(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == 0);

    std::size_t sent = 0u;
    while (sent < raw_request.size()) {
        const int n = send(fd, raw_request.data() + sent,
                           static_cast<int>(raw_request.size() - sent), 0);
        REQUIRE(n > 0);
        sent += static_cast<std::size_t>(n);
    }
    std::string raw;
    char buf[4096];
    for (;;) {
        const int n = recv(fd, buf, static_cast<int>(sizeof(buf)), 0);
        if (n <= 0) break;
        raw.append(buf, static_cast<std::size_t>(n));
    }
    closesocket(fd);
    if (wsa_ok) WSACleanup();
#else
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    REQUIRE(fd >= 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    REQUIRE(inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) == 1);
    REQUIRE(connect(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == 0);

    std::size_t sent = 0u;
    while (sent < raw_request.size()) {
        const ssize_t n = send(fd, raw_request.data() + sent, raw_request.size() - sent, 0);
        REQUIRE(n > 0);
        sent += static_cast<std::size_t>(n);
    }
    std::string raw;
    char buf[4096];
    for (;;) {
        const ssize_t n = recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        raw.append(buf, static_cast<std::size_t>(n));
    }
    close(fd);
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

TEST_CASE("wave15s: clock-epoch swap expires prior soft leases and drains pending L2 revokes") {
    // 1. Direct RadixPrefixCache::SetClock preemption + hard-pin safety.
    {
        std::atomic<std::uint64_t> now{1'000'000u};
        std::atomic<std::uint64_t> lower_now{100u};
        RadixCachePolicy pol{};
        pol.default_soft_lease_ttl_ms = 30'000u;
        pol.max_soft_lease_ttl_ms = 120'000u;
        pol.max_session_soft_lease_fraction = 0.50;
        RadixPrefixCache cache(4096u, pol, [&]() { return now.load(); });

        const std::vector<Token> p_lease{1, 2, 3, 4};
        const std::vector<Token> p_pin{5, 6, 7, 8};

        RadixCacheEntry e1;
        e1.state_blob.assign(256u, 0x11u);
        e1.session_key = "sess-a";
        e1.request_soft_lease = true;
        REQUIRE(cache.Insert(p_lease, std::move(e1), "scope"));

        RadixCacheEntry e2;
        e2.state_blob.assign(256u, 0x22u);
        e2.session_key = "sess-b";
        e2.request_soft_lease = true;
        REQUIRE(cache.Insert(p_pin, std::move(e2), "scope"));

        auto pin = cache.LookupAndPin(p_pin, p_pin.size(), false, "sess-b", "scope");
        REQUIRE(pin.found());
        REQUIRE(cache.active_soft_leases() == 2u);
        REQUIRE(cache.session_soft_leased_bytes("sess-a") == 256u);
        REQUIRE(cache.session_soft_leased_bytes("sess-b") == 256u);
        REQUIRE(cache.pinned_entries() == 1u);
        const std::uint64_t expired_before = cache.soft_leases_expired();

        cache.SetClock([&]() { return lower_now.load(); });

        CHECK(cache.active_soft_leases() == 0u);
        CHECK(cache.session_soft_leased_bytes("sess-a") == 0u);
        CHECK(cache.session_soft_leased_bytes("sess-b") == 0u);
        CHECK(cache.soft_leases_expired() == expired_before + 2u);
        CHECK(cache.CheckInvariants());

        const auto m1 = cache.InspectEntry(p_lease, "scope");
        REQUIRE(m1.has_value());
        CHECK_FALSE(m1->soft_lease_active);
        CHECK(m1->soft_lease_expires_ms == 0u);

        const auto m2 = cache.InspectEntry(p_pin, "scope");
        REQUIRE(m2.has_value());
        CHECK_FALSE(m2->soft_lease_active);
        CHECK(m2->pin_count == 1u);
        CHECK(cache.pinned_entries() == 1u);
        pin.Release();
        CHECK(cache.pinned_entries() == 0u);
    }

    // 2. Direct KvPrefixHintReceiver::SetClock marks linked L2 revoke pending.
    {
        std::atomic<std::uint64_t> rx_now{1'000'000u};
        std::atomic<std::uint64_t> rx_low{100u};
        kv_hint::KvPrefixHintReceiver rx(65536u, [&]() { return rx_now.load(); });
        const std::string p_hex(64u, 'a');
        const std::string s_hex(64u, 'b');
        const std::string cal_hex(64u, 'c');
        const std::string pfx_hex(64u, 'd');
        kv_hint::Binding b{};
        b.owner = {p_hex, s_hex, "m", "t", "c"};
        b.calibration = cal_hex;
        b.prefix = pfx_hex;
        b.bytes = 64u;
        b.selection = 1u;
        b.policy = 1u;
        b.revision = 1u;
        b.generation = 1u;
        b.tokens = {1, 2, 3, 4};
        REQUIRE(rx.Authorize(b));
        RadixCacheEntry e;
        e.state_blob.assign(64u, 7u);
        REQUIRE(rx.StoreResident(b, std::move(e)));
        REQUIRE(rx.RegisterResidentFromL2(b.tokens, "l2-sess", "l2-scope", 64u));
        const std::string hint = MakeCanonicalHintJson(p_hex, s_hex, cal_hex, pfx_hex, 64u, 1u, 1u, 5000u);
        REQUIRE(rx.ApplyKvPrefixHintJson(b.owner, hint) == kv_hint::Result::accepted);
        CHECK(rx.Cache().active_soft_leases() == 1u);
        CHECK(rx.PendingL2RevokeCount() == 0u);

        rx.SetClock([&]() { return rx_low.load(); });
        CHECK(rx.Cache().active_soft_leases() == 0u);
        CHECK(rx.PendingL2RevokeCount() == 1u);
        kv_hint::LinkedHintTarget rev{};
        CHECK(rx.PopPendingL2Revoke(rev));
        CHECK(rx.PendingL2RevokeCount() == 0u);

        // 2b. RollbackUnpreemptedAccept makes unpreempted kBusy cleanly retryable,
        // while leaving a genuinely preempted row non-rearmable.
        b.revision = 2u;
        REQUIRE(rx.Authorize(b));
        RadixCacheEntry e_rb;
        e_rb.state_blob.assign(64u, 8u);
        REQUIRE(rx.StoreResident(b, std::move(e_rb)));
        REQUIRE(rx.RegisterResidentFromL2(b.tokens, "l2-sess", "l2-scope", 64u));
        const std::string hint_rb = MakeCanonicalHintJson(p_hex, s_hex, cal_hex, pfx_hex, 64u, 1u, 2u, 5000u);
        kv_hint::LinkedHintTarget linked_rb{};
        REQUIRE(rx.ApplyKvPrefixHintJson(b.owner, hint_rb, &linked_rb) == kv_hint::Result::accepted);
        CHECK(linked_rb.accept_seq > 0u);
        rx.RollbackUnpreemptedAccept(b.owner, linked_rb.accept_seq);
        CHECK(rx.Cache().active_soft_leases() == 0u);
        CHECK(rx.PendingL2RevokeCount() == 0u);
        // Same hint retries cleanly after unpreempted rollback!
        kv_hint::LinkedHintTarget linked_retry{};
        REQUIRE(rx.ApplyKvPrefixHintJson(b.owner, hint_rb, &linked_retry) == kv_hint::Result::accepted);
        CHECK(linked_retry.accept_seq == 0u);  // has_l2_link was cleared on rollback

        // Preempting bumps accept_seq so a stale RollbackUnpreemptedAccept cannot unconsume it.
        b.revision = 3u;
        REQUIRE(rx.Authorize(b));
        RadixCacheEntry e_pr;
        e_pr.state_blob.assign(64u, 9u);
        REQUIRE(rx.StoreResident(b, std::move(e_pr)));
        REQUIRE(rx.RegisterResidentFromL2(b.tokens, "l2-sess", "l2-scope", 64u));
        const std::string hint_pr = MakeCanonicalHintJson(p_hex, s_hex, cal_hex, pfx_hex, 64u, 1u, 3u, 5000u);
        kv_hint::LinkedHintTarget linked_pr{};
        REQUIRE(rx.ApplyKvPrefixHintJson(b.owner, hint_pr, &linked_pr) == kv_hint::Result::accepted);
        rx.OnMemoryPressure(true);
        rx.RollbackUnpreemptedAccept(b.owner, linked_pr.accept_seq);
        rx.OnMemoryPressure(false);
        const std::string hint_pr_bad = MakeCanonicalHintJson(p_hex, s_hex, cal_hex, pfx_hex, 64u, 1u, 3u, 6000u);
        CHECK(rx.ApplyKvPrefixHintJson(b.owner, hint_pr_bad) == kv_hint::Result::denied);
        CHECK(rx.ApplyKvPrefixHintJson(b.owner, hint_pr) == kv_hint::Result::duplicate);
    }

    // 3. LlamaCppBackend::SetRadixCacheClock expires L2 leases and drains pending L2 revokes synchronously.
    {
        std::atomic<std::uint64_t> be_now{1'000'000u};
        std::atomic<std::uint64_t> lower_now{100u};
        LlamaCppBackend be;
        be.SetRadixCacheClock([&]() { return be_now.load(); });

#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
        const std::string p_hex(64u, '1');
        const std::string s_hex(64u, '2');
        const std::string cal_hex(64u, '3');
        const std::string pfx_hex(64u, '4');
        const KvPrefixHintIdentity auth{p_hex, s_hex, "m", "t", "c"};
        const std::array<Token, 4> toks{10, 11, 12, 13};
        REQUIRE(be.AuthorizeKvPrefixHintScope(auth, cal_hex, pfx_hex, 64u, 1u, 1u, 1u, 1u, toks));
        const KvPrefixHintBinding vb{auth, cal_hex, pfx_hex, 64u, 1u, 1u, 1u, 1u, {10, 11, 12, 13}};
        const std::array<std::uint8_t, 64> blob{};
        REQUIRE(be.PublishVerifiedForegroundPrefix(vb, blob, 2.0));
        const std::string hint = MakeCanonicalHintJson(p_hex, s_hex, cal_hex, pfx_hex, 64u, 1u, 1u, 10000u);
        REQUIRE(be.ApplyKvPrefixHintJson(auth, hint) == KvPrefixHintOutcome::kAccepted);

        auto before = be.InspectKvPrefixHint(auth);
        REQUIRE(before.has_value());
        CHECK(before->soft_lease_active);
        CHECK(before->predicted_restore_ms > 0.0);
#endif

        bool ran_pin_check = false;
        const std::array<Token, 4> pin_toks{21, 22, 23, 24};
        be.WithPinnedRadixEntryForTest("pin-scope", pin_toks, 128u, [&] {
            ran_pin_check = true;
            CHECK(be.GetRadixSoftLeaseDiagnostics().pinned_entries == 1u);

            be.SetRadixCacheClock([&]() { return lower_now.load(); });

            CHECK(be.GetPendingL2HintRevokeCount() == 0u);
#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
            auto after = be.InspectKvPrefixHint(auth);
            REQUIRE(after.has_value());
            CHECK_FALSE(after->soft_lease_active);
#endif
            const auto sl = be.GetRadixSoftLeaseDiagnostics();
            CHECK(sl.active_leases == 0u);
            CHECK(sl.pinned_entries == 1u);
            CHECK(sl.session_soft_lease_cap_bytes > 0u);
        });
        REQUIRE(ran_pin_check);
        CHECK(be.GetRadixSoftLeaseDiagnostics().pinned_entries == 0u);
    }
}

TEST_CASE("wave15s: per-path fused Q8 lm_head and tree draft verify diagnostics") {
    LlamaCppBackend be;

    // TreeDraftVerifyDiagnostics: accept, resample, and invalid-input fallbacks.
    {
        const auto t0 = be.GetTreeDraftVerifyDiagnostics();
        CHECK(t0.calls == 0u);
        CHECK(t0.invalid_fallbacks == 0u);
        CHECK(t0.accepted_draws == 0u);
        CHECK(t0.resampled_draws == 0u);
        CHECK(t0.total_attempts == 0u);

        std::array<double, 4> logits_acc{0.1, 3.0, 0.2, 0.1};
        std::array<Token, 4> order{};
        const std::array<TreeDraftProposal, 2> kids_acc{{{1, 0.8}, {2, 0.2}}};
        const auto d_acc = be.VerifyTreeDraftRow(logits_acc, order, 0.0, 1.0, kids_acc, nullptr);

        std::array<double, 4> logits_rej{0.1, 0.2, 4.0, 0.1};
        const std::array<TreeDraftProposal, 2> kids_rej{{{0, 0.5}, {3, 0.5}}};
        const auto d_rej = be.VerifyTreeDraftRow(logits_rej, order, 0.0, 1.0, kids_rej, nullptr);

        // Invalid input cases: >3 kids, mismatched order size, empty logits, NaN temp,
        // out-of-range top_p, missing next_uniform when temperature > 0, and NaN logits.
        const std::array<TreeDraftProposal, 4> too_many{{{0, 0.25}, {1, 0.25}, {2, 0.25}, {3, 0.25}}};
        std::array<Token, 2> short_order{};
        std::array<double, 4> nan_logits{0.1, std::numeric_limits<double>::quiet_NaN(), 0.2, 0.1};
        CHECK(be.VerifyTreeDraftRow(logits_acc, order, 0.0, 1.0, too_many, nullptr).token == -1);
        CHECK(be.VerifyTreeDraftRow(logits_acc, short_order, 0.0, 1.0, kids_acc, nullptr).token == -1);
        CHECK(be.VerifyTreeDraftRow({}, order, 0.0, 1.0, kids_acc, nullptr).token == -1);
        CHECK(be.VerifyTreeDraftRow(logits_acc, order, std::numeric_limits<double>::quiet_NaN(), 1.0, kids_acc, nullptr).token == -1);
        CHECK(be.VerifyTreeDraftRow(logits_acc, order, 0.0, 0.0, kids_acc, nullptr).token == -1);
        CHECK(be.VerifyTreeDraftRow(logits_acc, order, 1.0, 1.0, kids_acc, nullptr).token == -1);
        CHECK(be.VerifyTreeDraftRow(nan_logits, order, 0.0, 1.0, kids_acc, nullptr).token == -1);

        const auto t1 = be.GetTreeDraftVerifyDiagnostics();
        CHECK(t1.calls == 9u);
#if defined(SONDER_CPLM_TREE2_PROTOTYPE) && defined(SONDER_LLAMACPP_HAS_KV_UNIFIED)
        CHECK(d_acc.accepted);
        CHECK(d_acc.token == 1);
        CHECK_FALSE(d_rej.accepted);
        CHECK(d_rej.token == 2);
        CHECK(t1.accepted_draws == 1u);
        CHECK(t1.resampled_draws == 1u);
        CHECK(t1.invalid_fallbacks == 7u);
        CHECK(t1.total_attempts == static_cast<std::uint64_t>(d_acc.attempts + d_rej.attempts));
#else
        CHECK(d_acc.token == -1);
        CHECK(d_rej.token == -1);
        CHECK(t1.accepted_draws == 0u);
        CHECK(t1.resampled_draws == 0u);
        CHECK(t1.invalid_fallbacks == 9u);
        CHECK(t1.total_attempts == 0u);
#endif
        CHECK(t1.calls == t1.accepted_draws + t1.resampled_draws + t1.invalid_fallbacks);
    }

    // Per-path FusedQ8LmHeadDiagnostics conservation across both paths.
#if defined(SONDER_WAVE15I)
    if (HasRoutedMoeAvx2Support()) {
        constexpr int kVocab = 16;
        constexpr int kBlocks = 64;
        constexpr int kEmbd = kBlocks * 32;
        std::vector<std::uint8_t> head_w(static_cast<std::size_t>(kVocab * kBlocks) * 34u, 0u);
        std::vector<Q8LmHeadActBlock> acts(static_cast<std::size_t>(kBlocks));
        for (int v = 0; v < kVocab; ++v) {
            for (int b = 0; b < kBlocks; ++b) {
                const std::size_t bi = static_cast<std::size_t>(v * kBlocks + b);
                head_w[bi * 34u] = 0x00u;
                head_w[bi * 34u + 1u] = 0x3Cu;
                std::memset(&head_w[bi * 34u + 2u], (v == 7 ? 3 : (v == 3 ? 2 : 1)), 32u);
            }
        }
        for (int b = 0; b < kBlocks; ++b) {
            acts[static_cast<std::size_t>(b)].d = 0.01F;
            std::memset(acts[static_cast<std::size_t>(b)].code, 1, 32u);
        }
        REQUIRE(be.BindOwnedQ8LmHead(
            head_w.data(), static_cast<std::size_t>(kVocab * kBlocks),
            acts.data(), acts.size(), kVocab, kEmbd, 2));

        const auto d0 = be.GetFusedQ8LmHeadDiagnostics();
        std::array<Q8LmHeadTopKItem, 4> topk{};
        REQUIRE(be.SampleOwnedQ8LmHeadTopK(acts, 0.0F, 4, 42u, topk) == 4);
        CHECK(be.SampleOwnedQ8LmHeadTopK(acts, -1.0F, 4, 1u, topk) == -1);
        int chosen = -1;
        REQUIRE(be.TrySampleOwnedQ8LmHeadWave15i(acts, 8, 0.8F, 0.05F, true, 77u, true, chosen));
        CHECK_FALSE(be.TrySampleOwnedQ8LmHeadWave15i(acts, 8, 0.8F, 0.05F, true, 77u, false, chosen));
        const auto d1 = be.GetFusedQ8LmHeadDiagnostics();

        CHECK(d1.topk_gumbel_calls == d0.topk_gumbel_calls + 2u);
        CHECK(d1.topk_gumbel_hits == d0.topk_gumbel_hits + 1u);
        CHECK(d1.topk_gumbel_fallbacks == d0.topk_gumbel_fallbacks + 1u);
        CHECK(d1.wave15i_calls == d0.wave15i_calls + 2u);
        CHECK(d1.wave15i_hits == d0.wave15i_hits + 1u);
        CHECK(d1.wave15i_fallbacks == d0.wave15i_fallbacks + 1u);
        CHECK(d1.topk_gumbel_calls == d1.topk_gumbel_hits + d1.topk_gumbel_fallbacks);
        CHECK(d1.wave15i_calls == d1.wave15i_hits + d1.wave15i_fallbacks);
        CHECK(d1.calls == d0.calls + 4u);
        CHECK(d1.hits == d0.hits + 2u);
        CHECK(d1.fallbacks == d0.fallbacks + 2u);
    }
#endif
}

TEST_CASE("wave15s: Wave-15 C++ AST orphans PredictRestoreMs active_soft_leases cap and ActiveSlotCount") {
    // 1. RestoreCostGate::PredictRestoreMs after ObserveRestore -> RadixEntryMetrics.
    {
        RestoreCostGateConfig gcfg{};
        gcfg.default_ms_per_mib_restore = 2.0;
        gcfg.ewma_alpha = 1.0;
        gcfg.min_sample_bytes = 1024u;
        RadixCachePolicy pol{};
        pol.restore_cost_gate = gcfg;
        RadixPrefixCache cache(4u * 1024u * 1024u, pol);

        const std::vector<Token> p{1, 2, 3, 4};
        RadixCacheEntry e;
        e.state_blob.assign(1024u * 1024u, 0x33u);  // 1 MiB
        e.session_key = "s1";
        REQUIRE(cache.Insert(p, std::move(e), "sc"));

        const auto m_before = cache.InspectEntry(p, "sc");
        REQUIRE(m_before.has_value());
        CHECK(m_before->predicted_restore_ms == doctest::Approx(2.0));

        cache.ObserveRestore(p, 1024u * 1024u, 7.5);
        const auto m_after = cache.InspectEntry(p, "sc");
        REQUIRE(m_after.has_value());
        CHECK(m_after->predicted_restore_ms == doctest::Approx(7.5));
        CHECK(cache.restore_cost_gate().PredictRestoreMs(2u * 1024u * 1024u) == doctest::Approx(15.0));

        // 2 & 3. active_soft_leases and session_soft_lease_cap_bytes.
        CHECK(cache.active_soft_leases() == 1u);
        CHECK(cache.session_soft_lease_cap_bytes() == 2u * 1024u * 1024u);
    }

    // 4. PrefixCoalescer::ActiveSlotCount + LlamaCppBackend::GetPrefixCoalescerStats.
    {
        PrefixCoalescerConfig cfg{};
        cfg.enabled = true;
        cfg.architecture = si::ModelArchitecture::attention_only;
        cfg.min_coalesce_prefix_tokens = 4u;
        cfg.max_followers_per_producer = 4u;
        cfg.max_coalesce_wait_ms = 5000u;
        PrefixCoalescer c(cfg);
        const std::vector<Token> p{1, 2, 3, 4, 5, 6, 7, 8};
        CHECK(c.ActiveSlotCount() == 0u);
        CHECK(c.OnAdmit(0u, p, 0u, 0u, "scope-a").role == CoalesceRole::kIndependent);
        CHECK(c.ActiveSlotCount() == 1u);
        CHECK(c.ActiveGroupCount() == 0u);
        CHECK(c.OnAdmit(1u, p, 0u, 1u, "scope-a").role == CoalesceRole::kHeldFollower);
        CHECK(c.ActiveSlotCount() == 2u);
        CHECK(c.ActiveGroupCount() == 1u);
        (void)c.OnSlotRemoved(1u);
        CHECK(c.ActiveSlotCount() == 1u);
        CHECK(c.ActiveGroupCount() == 0u);

        LlamaCppBackend be;
        const auto st = be.GetPrefixCoalescerStats();
        CHECK(st.active_slots == 0u);
        CHECK(st.active_groups == 0u);
    }
}

TEST_CASE("wave15s: /healthz exposes Wave-15S telemetry and kv-prefix inspect stays closed 11 keys") {
    const std::string gguf_path = WriteTinyLlamaGguf("healthz_and_inspect.gguf");
    const ScopedFileRemove cleanup{gguf_path};

    si::LlamaCppBackendOptions bopts;
    bopts.gpu_layers = 0;
    bopts.use_mmap = false;
    auto core = si::make_llamacpp_backend(bopts);
    REQUIRE(core != nullptr);

    srv::ServerOptions sopts;
    sopts.host = "127.0.0.1";
    sopts.port = 0;
    sopts.token = "w15s-secret-token";
    sopts.backend_instance = core;
    sopts.models = {gguf_path};
    sopts.device = "cpu:0";
    sopts.scheduler = srv::SchedulerPolicy::off;

    srv::Server server(sopts);
    const auto st = server.start();
    REQUIRE_MESSAGE(st.ok(), st.message());
    const std::uint16_t port = server.port();

    // Check /v1/sonder/health exposes new diagnostics keys without breaking existing ones.
    const HttpReply hz = HttpGet(port, "/v1/sonder/health", sopts.token);
    REQUIRE(hz.status == 200);
    const auto hz_parsed = json::parse(hz.body);
    REQUIRE(hz_parsed.ok());
    REQUIRE(hz_parsed.value().is_object());
    const auto& hz_obj = hz_parsed.value().as_object();
    const auto* diag_v = hz_obj.find("diagnostics");
    REQUIRE(diag_v != nullptr);
    REQUIRE(diag_v->is_object());
    const auto& diag = diag_v->as_object();

    const auto* pc_v = diag.find("prefix_coalescer");
    REQUIRE(pc_v != nullptr);
    REQUIRE(pc_v->is_object());
    const auto& pc = pc_v->as_object();
    CHECK(pc.find("coalescer_active_groups") != nullptr);
    CHECK(pc.find("active_slots") != nullptr);

    const auto* fq8_v = diag.find("fused_q8_lm_head");
    REQUIRE(fq8_v != nullptr);
    REQUIRE(fq8_v->is_object());
    const auto& fq8 = fq8_v->as_object();
    CHECK(fq8.find("calls") != nullptr);
    CHECK(fq8.find("hits") != nullptr);
    CHECK(fq8.find("fallbacks") != nullptr);
    CHECK(fq8.find("topk_gumbel_calls") != nullptr);
    CHECK(fq8.find("topk_gumbel_hits") != nullptr);
    CHECK(fq8.find("topk_gumbel_fallbacks") != nullptr);
    CHECK(fq8.find("wave15i_calls") != nullptr);
    CHECK(fq8.find("wave15i_hits") != nullptr);
    CHECK(fq8.find("wave15i_fallbacks") != nullptr);

    const auto* tdv_v = diag.find("tree_draft_verify");
    REQUIRE(tdv_v != nullptr);
    REQUIRE(tdv_v->is_object());
    const auto& tdv = tdv_v->as_object();
    CHECK(tdv.find("calls") != nullptr);
    CHECK(tdv.find("invalid_fallbacks") != nullptr);
    CHECK(tdv.find("accepted_draws") != nullptr);
    CHECK(tdv.find("resampled_draws") != nullptr);
    CHECK(tdv.find("total_attempts") != nullptr);

    const auto* rsl_v = diag.find("radix_soft_leases");
    REQUIRE(rsl_v != nullptr);
    REQUIRE(rsl_v->is_object());
    const auto& rsl = rsl_v->as_object();
    CHECK(rsl.find("soft_lease_renewals_ok") != nullptr);
    CHECK(rsl.find("soft_lease_renewals_missed") != nullptr);
    CHECK(rsl.find("pinned_entries") != nullptr);
    CHECK(rsl.find("hint_pinned_entries") != nullptr);
    CHECK(rsl.find("active_leases") != nullptr);
    CHECK(rsl.find("session_soft_lease_cap_bytes") != nullptr);

#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
    // Regression: POST /v1/sonder/kv-prefix/inspect MUST remain strictly 11 keys.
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

    // Propagated C++ metric carries predicted_restore_ms > 0.
    const auto cpp_m = si::inspect_llamacpp_kv_prefix_hint(
        *core, model_id, {p_hex, s_hex, model_id, "tok-v1", "chat-v1"});
    REQUIRE(cpp_m.has_value());
    CHECK(cpp_m->predicted_restore_ms > 0.0);

    // Wire HTTP JSON receipt stays strictly at its closed 11-key schema.
    const std::string inspect_req =
        "{\"schema\":\"sonder.runtime.kv_prefix_inspect/1\","
        "\"principal_sha256\":\"" + p_hex + "\","
        "\"scope_sha256\":\"" + s_hex + "\"}";
    const HttpReply ir = HttpPost(port, "/v1/sonder/kv-prefix/inspect", inspect_req, sopts.token);
    REQUIRE(ir.status == 200);
    const auto ir_parsed = json::parse(ir.body);
    REQUIRE(ir_parsed.ok());
    REQUIRE(ir_parsed.value().is_object());
    const auto& ir_obj = ir_parsed.value().as_object();
    CHECK(ir_obj.size() == 11u);
    CHECK(ir_obj.find("schema")->as_string() == "sonder.inference.kv_prefix_inspect_receipt/1");
    CHECK(ir_obj.find("found")->as_bool());
    CHECK(ir_obj.find("predicted_restore_ms") == nullptr);
#endif

    server.stop();
}
