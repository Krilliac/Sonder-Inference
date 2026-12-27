// Wave-15T CTest verification suite covering:
//   1) KvPrefixHintReceiver::RollbackUnpreemptedAccept clearing l2_session_key,
//      l2_cache_scope, and has_l2_link while preserving retryability.
//   2) KvPrefixHintReceiver::RegisterResidentFromL2 bumping accept_seq so a stale
//      RollbackUnpreemptedAccept(auth, old_seq) is a strict no-op preserving the
//      new L2 link, plus floor != binding.generation rejection on revoked rows.
//   3) End-to-end LlamaCppBackend L2 insert -> RegisterKvPrefixResidentFromL2 ->
//      ApplyKvPrefixHintJson L2 soft-lease refresh and GetRadixSessionBytes /
//      KvPrefixHintInspectMetrics::session_total_bytes.
//   4) Non-zero backend PrefixCoalescer active_slots, active_groups, and
//      RoleOf-derived producer_slots / held_follower_slots transitions 0 -> >=2 -> 0.
//   5) CplmHead::q8_projection_bytes non-zero when enabled, 0 when disabled/unloaded.
//   6) HTTP /v1/sonder/health exposes Wave-15T fields while
//      POST /v1/sonder/kv-prefix/inspect remains strictly at its closed 11-key schema.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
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
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include "cplm_sidecar.hpp"
#include "ggml.h"
#include "gguf.h"
#include "ocsr14_unpack.hpp"
#include "prefix_coalescer.hpp"
#include "radix_cache.hpp"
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
    const std::string fname = "sonder_w15t_" +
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
    gguf_set_val_str(ctx.get(), "general.name", "w15t-tiny-llama");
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

std::vector<float> MakeRandVec(std::size_t n, std::mt19937& rng, float scale = 0.25F) {
    std::normal_distribution<float> dist(0.0F, scale);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

CplmHead BuildSynthCplmHead(std::size_t dc, std::size_t d, std::size_t v, bool ind, std::uint32_t seed) {
    std::mt19937 rng(seed);
    CplmConfig cfg{};
    cfg.dim = dc;
    cfg.hidden_size = d;
    cfg.vocab_size = v;
    cfg.use_induction = ind;
    cfg.rope_theta = 10000.0;
    cfg.rms_norm_eps = 1.0e-6F;
    cfg.bos_token_id = 1;

    CplmWeights w{};
    w.q_sym_proj = MakeRandVec(dc * d, rng);
    w.k_sym_proj = MakeRandVec(dc * d, rng);
    w.q_sym_norm.assign(dc, 1.0F);
    w.k_sym_norm.assign(dc, 1.0F);
    w.w_copy_sym = MakeRandVec(d, rng, 0.1F);
    w.copy_sym_bias = 1.0F;
    w.k_sym_sink = MakeRandVec(dc, rng, 0.2F);
    w.sink_sym_bias = 1.0F;
    if (ind) {
        w.q_ind_proj = MakeRandVec(dc * d, rng);
        w.k_ind_proj = w.q_ind_proj;
        w.q_ind_norm.assign(dc, 1.0F);
        w.k_ind_norm.assign(dc, 1.0F);
        w.w_copy_ind = MakeRandVec(d, rng, 0.1F);
        w.copy_ind_bias = 1.5F;
        w.k_ind_sink = MakeRandVec(dc, rng, 0.2F);
        w.sink_ind_bias = 3.2F;
        w.sink_ind_len_scale = 1.0F;
        w.ssmax_ind = 0.35F;
        w.sfx_weights[0] = 3.2F;
        w.sfx_weights[1] = 3.6F;
        w.sfx_weights[2] = 4.0F;
        w.raw_recency = -1.0F;
    }
    CplmHead head;
    std::string err;
    REQUIRE_MESSAGE(CplmHead::BuildFromWeights(cfg, std::move(w), head, err), err);
    return head;
}

}  // namespace

TEST_CASE("wave15t: RollbackUnpreemptedAccept clears L2 strings and RegisterResidentFromL2 guards floor and accept_seq") {
    std::atomic<std::uint64_t> now{1000u};
    kv_hint::KvPrefixHintReceiver rx(65536u, [&]() { return now.load(); });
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

    // 1. RollbackUnpreemptedAccept clears l2_session_key, l2_cache_scope, and has_l2_link,
    //    while keeping the hint cleanly retryable.
    REQUIRE(rx.Authorize(b));
    RadixCacheEntry e1;
    e1.state_blob.assign(64u, 0x11u);
    REQUIRE(rx.StoreResident(b, std::move(e1)));
    REQUIRE(rx.RegisterResidentFromL2(b.tokens, "stale-sess", "stale-scope", 64u));

    const std::string hint1 = MakeCanonicalHintJson(p_hex, s_hex, cal_hex, pfx_hex, 64u, 1u, 1u, 5000u);
    kv_hint::LinkedHintTarget linked1{};
    REQUIRE(rx.ApplyKvPrefixHintJson(b.owner, hint1, &linked1) == kv_hint::Result::accepted);
    CHECK(linked1.session_key == "stale-sess");
    CHECK(linked1.cache_scope == "stale-scope");
    CHECK(linked1.accept_seq > 0u);

    rx.RollbackUnpreemptedAccept(b.owner, linked1.accept_seq);
    CHECK(rx.Cache().active_soft_leases() == 0u);
    CHECK(rx.PendingL2RevokeCount() == 0u);

    std::size_t l1_bytes = 0u;
    std::string l2_sess_out = "should-clear";
    const auto insp_after_rb = rx.Inspect(b.owner, &l1_bytes, &l2_sess_out);
    REQUIRE(insp_after_rb.has_value());
    CHECK(l1_bytes == 16u);  // RegisterResidentFromL2 stores a <=16B marker for unconsumed rows.
    CHECK(l2_sess_out.empty());

    // Retry succeeds cleanly with no residual L2 link.
    kv_hint::LinkedHintTarget linked_retry{};
    REQUIRE(rx.ApplyKvPrefixHintJson(b.owner, hint1, &linked_retry) == kv_hint::Result::accepted);
    CHECK(linked_retry.session_key.empty());
    CHECK(linked_retry.cache_scope.empty());
    CHECK(linked_retry.accept_seq == 0u);

    // 2. RegisterResidentFromL2 bumps accept_seq so a stale RollbackUnpreemptedAccept
    //    cannot wipe out the newly linked L2 session/scope.
    b.revision = 2u;
    REQUIRE(rx.Authorize(b));
    RadixCacheEntry e2;
    e2.state_blob.assign(64u, 0x22u);
    REQUIRE(rx.StoreResident(b, std::move(e2)));
    REQUIRE(rx.RegisterResidentFromL2(b.tokens, "l2-sess-old", "l2-scope-old", 64u));

    const std::string hint2 = MakeCanonicalHintJson(p_hex, s_hex, cal_hex, pfx_hex, 64u, 1u, 2u, 5000u);
    kv_hint::LinkedHintTarget linked2{};
    REQUIRE(rx.ApplyKvPrefixHintJson(b.owner, hint2, &linked2) == kv_hint::Result::accepted);
    const std::uint64_t stale_seq = linked2.accept_seq;
    REQUIRE(stale_seq > 0u);

    // Concurrent re-link via RegisterResidentFromL2 bumps accept_seq past stale_seq.
    REQUIRE(rx.RegisterResidentFromL2(b.tokens, "l2-sess-new", "l2-scope-new", 64u));

    // Stale rollback must be a strict no-op and preserve the new L2 link.
    rx.RollbackUnpreemptedAccept(b.owner, stale_seq);
    CHECK(rx.Cache().active_soft_leases() == 1u);

    std::string l2_sess_preserved;
    REQUIRE(rx.Inspect(b.owner, &l1_bytes, &l2_sess_preserved).has_value());
    CHECK(l2_sess_preserved == "l2-sess-new");

    // 3. RegisterResidentFromL2 refuses empty session_key without clobbering existing L2 link,
    //    refuses to overwrite while needs_l2_revoke is un-drained, and succeeds once drained.
    rx.OnMemoryPressure(true);
    CHECK(rx.PendingL2RevokeCount() == 1u);
    CHECK_FALSE(rx.RegisterResidentFromL2(b.tokens, "", "empty-sk-scope", 64u));
    CHECK(rx.PendingL2RevokeCount() == 1u);
    CHECK_FALSE(rx.RegisterResidentFromL2(b.tokens, "overwrite-before-drain", "sc", 64u));
    kv_hint::LinkedHintTarget rev{};
    REQUIRE(rx.PopPendingL2Revoke(rev));
    CHECK(rev.session_key == "l2-sess-new");
    CHECK(rev.cache_scope == "l2-scope-new");
    CHECK(rx.PendingL2RevokeCount() == 0u);
    REQUIRE(rx.RegisterResidentFromL2(b.tokens, "l2-sess-after-drain", "l2-scope-after-drain", 64u));
    rx.OnMemoryPressure(false);

    // 4. require_scope_match=true blocks cross-scope hijacking on identical prefix tokens.
    CHECK_FALSE(rx.RegisterResidentFromL2(
        b.tokens, "hijack-sess", "wrong-scope", 64u, /*require_scope_match=*/true));
    std::string l2_sess_after_hijack;
    REQUIRE(rx.Inspect(b.owner, &l1_bytes, &l2_sess_after_hijack).has_value());
    CHECK(l2_sess_after_hijack == "l2-sess-after-drain");
    REQUIRE(rx.RegisterResidentFromL2(
        b.tokens, "scoped-sess", s_hex, 64u, /*require_scope_match=*/true));
    std::string l2_sess_scoped;
    REQUIRE(rx.Inspect(b.owner, &l1_bytes, &l2_sess_scoped).has_value());
    CHECK(l2_sess_scoped == "scoped-sess");

    // 5. Duplicate identical RegisterResidentFromL2 is a no-op on accept_seq so rollback still matches.
    b.revision = 3u;
    REQUIRE(rx.Authorize(b));
    RadixCacheEntry e3;
    e3.state_blob.assign(64u, 0x33u);
    REQUIRE(rx.StoreResident(b, std::move(e3)));
    REQUIRE(rx.RegisterResidentFromL2(b.tokens, "dup-sess", s_hex, 64u, /*require_scope_match=*/true));
    const std::string hint3 = MakeCanonicalHintJson(p_hex, s_hex, cal_hex, pfx_hex, 64u, 1u, 3u, 5000u);
    kv_hint::LinkedHintTarget linked3{};
    REQUIRE(rx.ApplyKvPrefixHintJson(b.owner, hint3, &linked3) == kv_hint::Result::accepted);
    REQUIRE(rx.RegisterResidentFromL2(b.tokens, "dup-sess", s_hex, 64u, /*require_scope_match=*/true));
    rx.RollbackUnpreemptedAccept(b.owner, linked3.accept_seq);
    CHECK(rx.Cache().active_soft_leases() == 0u);
    std::string l2_sess_dup_rb = "nonempty";
    REQUIRE(rx.Inspect(b.owner, &l1_bytes, &l2_sess_dup_rb).has_value());
    CHECK(l2_sess_dup_rb.empty());

    // 6. RegisterResidentFromL2 rejects revoked rows (floor != binding.generation).
    REQUIRE(rx.RevokeKvPrefixGeneration(b.owner, 2u));
    CHECK_FALSE(rx.RegisterResidentFromL2(b.tokens, "l2-sess-revoked", "l2-scope-revoked", 64u));
}

TEST_CASE("wave15t: backend L2 link refreshes soft lease and exposes Radix session_bytes") {
    std::atomic<std::uint64_t> now{10'000u};
    LlamaCppBackend be;
    be.SetRadixCacheClock([&]() { return now.load(); });

    CHECK(be.GetRadixSessionBytes("nonexistent") == 0u);

#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
    const std::string p_hex(64u, '1');
    const std::string s_hex(64u, '2');
    const std::string cal_hex(64u, '3');
    const std::string pfx_hex(64u, '4');
    const KvPrefixHintIdentity auth{p_hex, s_hex, "m", "t", "c"};
    const std::array<Token, 4> toks{10, 11, 12, 13};
    REQUIRE(be.AuthorizeKvPrefixHintScope(auth, cal_hex, pfx_hex, 128u, 1u, 1u, 1u, 1u, toks));

    bool verified = false;
    be.WithPinnedRadixEntryForTest("l2-scope", toks, 128u, [&] {
        verified = true;
        CHECK(be.GetRadixSessionBytes("test-pin-sess") == 128u);
        REQUIRE(be.RegisterKvPrefixResidentFromL2(toks, "test-pin-sess", "l2-scope", 128u));
        CHECK(be.GetRadixSoftLeaseDiagnostics().active_leases == 0u);

        const std::string hint = MakeCanonicalHintJson(p_hex, s_hex, cal_hex, pfx_hex, 128u, 1u, 1u, 15'000u);
        REQUIRE(be.ApplyKvPrefixHintJson(auth, hint) == KvPrefixHintOutcome::kAccepted);
        CHECK(be.GetRadixSoftLeaseDiagnostics().active_leases == 1u);

        const auto m_owner = be.InspectKvPrefixHint(auth);
        REQUIRE(m_owner.has_value());
        CHECK(m_owner->soft_lease_active);
        CHECK(m_owner->session_total_bytes == 128u);

        const auto m_scope = be.InspectKvPrefixHintByPrincipalScope(p_hex, s_hex, "m", "t", "c");
        REQUIRE(m_scope.has_value());
        CHECK(m_scope->session_total_bytes == 128u);

        // Cross-scope L2 registration with require_scope_match=true is rejected.
        CHECK_FALSE(be.RegisterKvPrefixResidentFromL2(
            toks, "other-sess", "wrong-scope", 128u, /*require_scope_match=*/true));

        // After preemption creates a pending L2 revoke, RegisterKvPrefixResidentFromL2
        // drains it synchronously before re-linking.
        be.NotifyKvPrefixHintForegroundStart();
        REQUIRE(be.GetPendingL2HintRevokeCount() == 1u);
        REQUIRE(be.RegisterKvPrefixResidentFromL2(
            toks, "test-pin-sess", s_hex, 128u, /*require_scope_match=*/true));
        CHECK(be.GetPendingL2HintRevokeCount() == 0u);
        be.NotifyKvPrefixHintForegroundEnd();
    });
    REQUIRE(verified);
#endif
}

TEST_CASE("wave15t: non-zero backend active_slots and RoleOf producer/follower breakdown") {
    // 1. Direct PrefixCoalescer RoleOf-derived counts.
    PrefixCoalescerConfig cfg{};
    cfg.enabled = true;
    cfg.architecture = si::ModelArchitecture::attention_only;
    cfg.min_coalesce_prefix_tokens = 4u;
    cfg.max_followers_per_producer = 4u;
    cfg.max_coalesce_wait_ms = 5000u;
    PrefixCoalescer c(cfg);
    const std::vector<Token> prefix{1, 2, 3, 4, 5, 6, 7, 8};

    CHECK(c.ActiveSlotCount() == 0u);
    CHECK(c.ProducerSlotCount() == 0u);
    CHECK(c.HeldFollowerCount() == 0u);
    CHECK(c.OnAdmit(0u, prefix, 0u, 0u, "sc").role == CoalesceRole::kIndependent);
    CHECK(c.RoleOf(0u) == CoalesceRole::kIndependent);
    CHECK(c.ProducerSlotCount() == 0u);
    CHECK(c.HeldFollowerCount() == 0u);

    CHECK(c.OnAdmit(1u, prefix, 0u, 1u, "sc").role == CoalesceRole::kHeldFollower);
    CHECK(c.RoleOf(0u) == CoalesceRole::kProducer);
    CHECK(c.RoleOf(1u) == CoalesceRole::kHeldFollower);
    CHECK(c.ProducerSlotCount() == 1u);
    CHECK(c.HeldFollowerCount() == 1u);
    CHECK(c.ActiveSlotCount() == 2u);

    (void)c.OnSlotRemoved(1u);
    CHECK(c.RoleOf(0u) == CoalesceRole::kIndependent);
    CHECK(c.ProducerSlotCount() == 0u);
    CHECK(c.HeldFollowerCount() == 0u);

    // 2. Backend SyncCoalescerStats() -> GetPrefixCoalescerStats() 0 -> 3 -> 0 transition.
    LlamaCppBackend be;
    const auto idle = be.GetPrefixCoalescerStats();
    CHECK(idle.active_slots == 0u);
    CHECK(idle.active_groups == 0u);
    CHECK(idle.producer_slots == 0u);
    CHECK(idle.held_follower_slots == 0u);

    bool ran_group = false;
    be.WithCoalescerGroupForTest("scope-15t", prefix, 2u, [&] {
        ran_group = true;
        const auto active = be.GetPrefixCoalescerStats();
        CHECK(active.active_slots == 3u);
        CHECK(active.active_groups == 1u);
        CHECK(active.producer_slots == 1u);
        CHECK(active.held_follower_slots == 2u);

        std::array<ModelBackendStatsSnapshot, 1> snaps{};
        snaps[0].prefix_coalescer_stats = active;
        const auto agg = AggregateModelBackendStats(snaps);
        CHECK(agg.prefix_coalescer_stats.active_slots == 3u);
        CHECK(agg.prefix_coalescer_stats.producer_slots == 1u);
        CHECK(agg.prefix_coalescer_stats.held_follower_slots == 2u);
    });
    REQUIRE(ran_group);

    const auto after = be.GetPrefixCoalescerStats();
    CHECK(after.active_slots == 0u);
    CHECK(after.active_groups == 0u);
    CHECK(after.producer_slots == 0u);
    CHECK(after.held_follower_slots == 0u);
}

TEST_CASE("wave15t: CplmHead q8_projection_bytes reflects Q8 toggle and idle backend reports zero") {
    LlamaCppBackend be;
    CHECK(be.GetCplmDiagnostics().q8_projection_bytes == 0u);

    CplmHead head = BuildSynthCplmHead(/*dc=*/16u, /*d=*/64u, /*v=*/32u, /*ind=*/true, /*seed=*/15u);
    CHECK_FALSE(head.use_q8_projections());
    CHECK(head.q8_projection_bytes() == 0u);

    bool scale_rejected = false;
    REQUIRE(head.SetUseQ8Projections(true, &scale_rejected));
    CHECK_FALSE(scale_rejected);
    CHECK(head.use_q8_projections());
    // 4 matrices * (16 / 8) * (64 / 32) = 16 tiles of CplmQ8ProjTile8.
    CHECK(head.q8_projection_bytes() == 16u * sizeof(CplmQ8ProjTile8));
    CHECK(head.q8_projection_bytes() > 0u);

    REQUIRE(head.SetUseQ8Projections(false));
    CHECK_FALSE(head.use_q8_projections());
    CHECK(head.q8_projection_bytes() == 0u);
}

TEST_CASE("wave15t: /v1/sonder/health exposes Wave-15T diagnostics and inspect stays closed 11 keys") {
    const std::string gguf_path = WriteTinyLlamaGguf("health_and_inspect_15t.gguf");
    const ScopedFileRemove cleanup{gguf_path};

    si::LlamaCppBackendOptions bopts;
    bopts.gpu_layers = 0;
    bopts.use_mmap = false;
    auto core = si::make_llamacpp_backend(bopts);
    REQUIRE(core != nullptr);

    srv::ServerOptions sopts;
    sopts.host = "127.0.0.1";
    sopts.port = 0;
    sopts.token = "w15t-secret-token";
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
    const auto* diag_v = hz_parsed.value().as_object().find("diagnostics");
    REQUIRE(diag_v != nullptr);
    REQUIRE(diag_v->is_object());
    const auto& diag = diag_v->as_object();

    const auto* pc_v = diag.find("prefix_coalescer");
    REQUIRE(pc_v != nullptr);
    REQUIRE(pc_v->is_object());
    const auto& pc = pc_v->as_object();
    CHECK(pc.find("active_slots") != nullptr);
    CHECK(pc.find("producer_slots") != nullptr);
    CHECK(pc.find("held_follower_slots") != nullptr);

    const auto* backends_v = hz_parsed.value().as_object().find("backends");
    REQUIRE(backends_v != nullptr);
    REQUIRE(backends_v->is_array());
    const json::Object* rt_cplm = nullptr;
    for (const auto& bv : backends_v->as_array()) {
        if (!bv.is_object()) continue;
        const auto* name_v = bv.as_object().find("name");
        if (name_v == nullptr || name_v->as_string() != "llamacpp") continue;
        const auto* rt_v = bv.as_object().find("runtime");
        if (rt_v != nullptr && rt_v->is_object()) {
            const auto* rtd_v = rt_v->as_object().find("diagnostics");
            if (rtd_v != nullptr && rtd_v->is_object()) {
                const auto* c_v = rtd_v->as_object().find("cplm");
                if (c_v != nullptr && c_v->is_object()) {
                    rt_cplm = &c_v->as_object();
                }
            }
        }
    }
    REQUIRE(rt_cplm != nullptr);
    const auto* q8_bytes_v = rt_cplm->find("q8_projection_bytes");
    REQUIRE(q8_bytes_v != nullptr);
    CHECK(q8_bytes_v->as_int() == 0);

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

    const auto cpp_m = si::inspect_llamacpp_kv_prefix_hint(
        *core, model_id, {p_hex, s_hex, model_id, "tok-v1", "chat-v1"});
    REQUIRE(cpp_m.has_value());
    CHECK(cpp_m->session_total_bytes == 64u);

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
    const auto* ir_schema = ir_obj.find("schema");
    const auto* ir_found = ir_obj.find("found");
    REQUIRE(ir_schema != nullptr);
    REQUIRE(ir_found != nullptr);
    CHECK(ir_schema->as_string() == "sonder.inference.kv_prefix_inspect_receipt/1");
    CHECK(ir_found->as_bool());
    CHECK(ir_obj.find("session_total_bytes") == nullptr);
#endif

    server.stop();
}
