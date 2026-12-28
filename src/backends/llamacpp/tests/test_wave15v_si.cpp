// Wave-15V CTest verification suite covering:
//   1) Deterministic two-thread mid-drain barrier proof using
//      LlamaCppBackend::SetMidDrainL2RevokeHookForTest (pausing inside
//      DrainPendingL2HintRevokesLocked between PopPendingL2Revoke and
//      radix_control_mu) proving concurrent RegisterKvPrefixResidentFromL2
//      blocks on kv_hint_l2_drain_mu and completes strictly after
//      RevokeHintSoftLease with fresh Gen-2 soft_lease_active == true.
//   2) All 4 wired Wave-18 C++ orphans:
//        - CplmCsrLexTable::resident_payload_bytes (via CplmHead::LexicalResidentBytes)
//        - PrefixCoalescer::ProducerOf & PrefixCoalescer::TargetSharedLen
//          (via SuggestedProducerPublishBoundary)
//        - CplmSession::pointer_key_bytes (FP32 vs Q8_0, CplmDiagnostics::max_pointer_key_bytes,
//          AggregateModelBackendStats max aggregation, and /v1/sonder/health JSON).
//   3) Closed 11-key HTTP POST /v1/sonder/kv-prefix/inspect receipt invariance
//      and ScopedWsa WSAStartup failure guard.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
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

#include "cplm_sidecar.hpp"
#include "ggml.h"
#include "gguf.h"
#include "ocsr14_unpack.hpp"
#include "prefix_coalescer.hpp"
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

static_assert(noexcept(std::declval<LlamaCppBackend&>().SetMidDrainL2RevokeHookForTest(nullptr, nullptr)));

struct ScopedFileRemove {
    std::string path;
    ~ScopedFileRemove() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

std::string MakeTempTinyGgufPath(const std::string& suffix) {
    static std::atomic<unsigned> seq{0};
    const std::string fname = "sonder_w15v_" +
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
    gguf_set_val_str(ctx.get(), "general.name", "w15v-tiny-llama");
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

std::vector<float> MakeRandVec(std::size_t n, std::mt19937& rng, float scale = 0.25F) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

CplmHead BuildSynthCplmHead(std::size_t dc, std::size_t d, std::size_t v,
                            bool ind, std::uint32_t seed,
                            bool with_lex = false) {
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
    if (with_lex) {
        cfg.use_uncertainty_gate = true;
        cfg.use_support_tilt = true;
        cfg.use_novel_lexical_mem = true;
        cfg.lexical_top_k = 3u;
        w.router_gate_prior.assign(10u * 2u, 0.0F);
        w.router_gate_fc1_w.assign(16u * 10u, 0.0F);
        w.router_gate_fc1_b.assign(16u, 0.0F);
        w.router_gate_fc2_w.assign(2u * 16u, 0.0F);
        w.support_tilt_w.assign(kCplmSupportTiltFeatures, 0.0F);
        w.support_tilt_b = 0.0F;
        w.novel_lex_gate_w.assign(kCplmNovelLexGateFeatures, 0.1F);
        w.novel_lex_gate_b = 1.5F;
        w.lex_uni_keys = {4};
        w.lex_uni_ids = {5, 6, static_cast<std::int32_t>(v)};
        w.lex_uni_cnts = {3.0F, 1.0F, 0.0F};
        w.lex_bi_keys = {(std::int64_t{3} << 32) | 4};
        w.lex_bi_ids = {7, 8, static_cast<std::int32_t>(v)};
        w.lex_bi_cnts = {4.0F, 2.0F, 0.0F};
    }
    CplmHead head;
    std::string err;
    REQUIRE_MESSAGE(CplmHead::BuildFromWeights(cfg, std::move(w), head, err), err);
    return head;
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

struct MidDrainBarrierState {
    std::mutex mu;
    std::condition_variable cv;
    bool entered_mid_drain = false;
    bool release_mid_drain = false;
    std::atomic<int> hook_calls{0};
    std::atomic<std::uint64_t> event_seq{0};
    std::atomic<std::uint64_t> hook_released_seq{0};
    std::atomic<std::uint64_t> relink_finished_seq{0};
};

void MidDrainHookCallback(void* ctx) noexcept {
    if (ctx == nullptr) return;
    auto* st = static_cast<MidDrainBarrierState*>(ctx);
    st->hook_calls.fetch_add(1, std::memory_order_acq_rel);
    std::unique_lock<std::mutex> lk(st->mu);
    st->entered_mid_drain = true;
    st->cv.notify_all();
    st->cv.wait(lk, [&] { return st->release_mid_drain; });
    st->hook_released_seq.store(
        st->event_seq.fetch_add(1u, std::memory_order_acq_rel) + 1u,
        std::memory_order_release);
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

TEST_CASE("wave15v: deterministic mid-drain barrier serializes RegisterKvPrefixResidentFromL2 behind RevokeHintSoftLease") {
#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
    std::atomic<std::uint64_t> now{20'000u};
    LlamaCppBackend be;
    be.SetRadixCacheClock([&]() { return now.load(std::memory_order_acquire); });

    const std::string p_hex(64u, 'e');
    const std::string s_hex(64u, 'f');
    const std::string cal_hex(64u, '1');
    const std::string pfx_hex(64u, '2');
    const KvPrefixHintIdentity auth{p_hex, s_hex, "m", "t", "c"};
    const std::array<Token, 4> toks{40, 41, 42, 43};

    REQUIRE(be.AuthorizeKvPrefixHintScope(auth, cal_hex, pfx_hex, 128u, 1u, 1u, 1u, 1u, toks));

    bool barrier_ran = false;
    be.WithPinnedRadixEntryForTest(s_hex, toks, 128u, [&] {
        REQUIRE(be.RegisterKvPrefixResidentFromL2(toks, "test-pin-sess", s_hex, 128u, /*require_scope_match=*/true));
        const std::string hint1 = MakeCanonicalHintJson(p_hex, s_hex, cal_hex, pfx_hex, 128u, 1u, 1u, 10'000u);
        REQUIRE(be.ApplyKvPrefixHintJson(auth, hint1) == KvPrefixHintOutcome::kAccepted);
        REQUIRE(be.GetRadixSoftLeaseDiagnostics().active_leases == 1u);

        MidDrainBarrierState state;
        struct MidDrainHookResetGuard {
            LlamaCppBackend& backend;
            ~MidDrainHookResetGuard() noexcept {
                backend.SetMidDrainL2RevokeHookForTest(nullptr, nullptr);
            }
        } hook_guard{be};

        be.SetMidDrainL2RevokeHookForTest(&MidDrainHookCallback, &state);

        std::atomic<bool> revoke_ok{false};
        std::atomic<bool> relink_started{false};
        std::atomic<bool> relink_finished{false};
        std::atomic<bool> relink_ok{false};

        std::thread t_revoke;
        std::thread t_relink;
        struct ThreadJoinGuard {
            MidDrainBarrierState& st;
            std::thread& a;
            std::thread& b;
            ~ThreadJoinGuard() noexcept {
                {
                    std::lock_guard<std::mutex> lk(st.mu);
                    st.release_mid_drain = true;
                }
                st.cv.notify_all();
                if (a.joinable()) a.join();
                if (b.joinable()) b.join();
            }
        } join_guard{state, t_revoke, t_relink};

        // Thread A triggers RevokeKvPrefixHintByPrincipalScope -> drains L2 revoke -> pauses in hook.
        t_revoke = std::thread([&] {
            const bool ok = be.RevokeKvPrefixHintByPrincipalScope(p_hex, s_hex, 2u);
            revoke_ok.store(ok, std::memory_order_release);
        });

        {
            std::unique_lock<std::mutex> lk(state.mu);
            REQUIRE(state.cv.wait_for(lk, std::chrono::seconds(5), [&] {
                return state.entered_mid_drain;
            }));
        }

        // Proof 1: PopPendingL2Revoke already popped the row & cleared needs_l2_revoke = false,
        // while RevokeHintSoftLease has NOT executed yet (Gen-1 lease still active).
        CHECK(be.GetPendingL2HintRevokeCount() == 0u);
        CHECK(be.GetRadixSoftLeaseDiagnostics().active_leases == 1u);

        // Proof 2: kv_hint_receiver.mu_ is NOT held inside the mid-drain hook, so Gen-2
        // authorization succeeds immediately while Thread A stays paused.
        REQUIRE(be.AuthorizeKvPrefixHintScope(auth, cal_hex, pfx_hex, 128u, 1u, 1u, 2u, 2u, toks));

        // Thread B calls RegisterKvPrefixResidentFromL2 (DrainAndRegisterResidentFromL2).
        t_relink = std::thread([&] {
            relink_started.store(true, std::memory_order_release);
            const bool ok = be.RegisterKvPrefixResidentFromL2(
                toks, "test-pin-sess", s_hex, 128u, /*require_scope_match=*/true);
            relink_ok.store(ok, std::memory_order_release);
            state.relink_finished_seq.store(
                state.event_seq.fetch_add(1u, std::memory_order_acq_rel) + 1u,
                std::memory_order_release);
            relink_finished.store(true, std::memory_order_release);
        });

        const auto wait_start = std::chrono::steady_clock::now();
        while (!relink_started.load(std::memory_order_acquire) &&
               (std::chrono::steady_clock::now() - wait_start) < std::chrono::seconds(5)) {
            std::this_thread::yield();
        }
        REQUIRE(relink_started.load(std::memory_order_acquire));

        // Proof 3: Thread B remains strictly blocked on kv_hint_l2_drain_mu while Thread A holds
        // the mid-drain latch.
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
        CHECK_FALSE(relink_finished.load(std::memory_order_acquire));

        // Release Thread A and join both threads cleanly.
        {
            std::lock_guard<std::mutex> lk(state.mu);
            state.release_mid_drain = true;
        }
        state.cv.notify_all();
        t_revoke.join();
        t_relink.join();

        REQUIRE(revoke_ok.load(std::memory_order_acquire));
        REQUIRE(relink_ok.load(std::memory_order_acquire));
        REQUIRE(relink_finished.load(std::memory_order_acquire));
        CHECK(state.hook_calls.load(std::memory_order_acquire) == 1);
        const std::uint64_t released_seq = state.hook_released_seq.load(std::memory_order_acquire);
        const std::uint64_t finished_seq = state.relink_finished_seq.load(std::memory_order_acquire);
        CHECK(released_seq > 0u);
        CHECK(finished_seq > released_seq);

        // Thread A's RevokeHintSoftLease retired Gen 1 cleanly before Thread B relinked Gen 2.
        CHECK(be.GetPendingL2HintRevokeCount() == 0u);
        CHECK(be.GetRadixSoftLeaseDiagnostics().active_leases == 0u);

        // Proof 4: Applying Gen-2 hint succeeds with active_leases == 1 and zero stale clobber.
        const std::string hint2 = MakeCanonicalHintJson(p_hex, s_hex, cal_hex, pfx_hex, 128u, 2u, 2u, 10'000u);
        REQUIRE(be.ApplyKvPrefixHintJson(auth, hint2) == KvPrefixHintOutcome::kAccepted);
        CHECK(be.GetRadixSoftLeaseDiagnostics().active_leases == 1u);

        const auto inspected = be.InspectKvPrefixHint(auth);
        REQUIRE(inspected.has_value());
        CHECK(inspected->soft_lease_active);
        CHECK(inspected->session_total_bytes == 128u);

        // Clearing the hook restores zero-invocation behavior on subsequent revokes.
        be.SetMidDrainL2RevokeHookForTest(nullptr, nullptr);
        REQUIRE(be.RevokeKvPrefixHintByPrincipalScope(p_hex, s_hex, 3u));
        CHECK(state.hook_calls.load(std::memory_order_acquire) == 1);
        CHECK(be.GetRadixSoftLeaseDiagnostics().active_leases == 0u);
        barrier_ran = true;
    });
    REQUIRE(barrier_ran);
#else
    LlamaCppBackend be;
    be.SetMidDrainL2RevokeHookForTest(nullptr, nullptr);
    CHECK(true);
#endif
}

TEST_CASE("wave15v: wired Wave-18 C++ orphans (resident_payload_bytes, ProducerOf, TargetSharedLen, pointer_key_bytes)") {
    // 1. CplmCsrLexTable::resident_payload_bytes wired into CplmHead::LexicalResidentBytes.
    const CplmCsrLexTable empty_tbl{};
    CHECK(empty_tbl.resident_payload_bytes() == 0u);

    const CplmHead lex_head = BuildSynthCplmHead(
        /*dc=*/16u, /*d=*/64u, /*v=*/32u, /*ind=*/true, /*seed=*/21u, /*with_lex=*/true);
    const std::size_t expected_csr_bytes =
        lex_head.weights().lex_uni_csr.resident_payload_bytes() +
        lex_head.weights().lex_bi_csr.resident_payload_bytes() +
        lex_head.weights().lex_skip_csr.resident_payload_bytes();
    CHECK(expected_csr_bytes > 0u);
    CHECK(expected_csr_bytes ==
          lex_head.weights().lex_uni_csr.resident_bytes() +
          lex_head.weights().lex_bi_csr.resident_bytes() +
          lex_head.weights().lex_skip_csr.resident_bytes());
    CHECK(lex_head.LexicalResidentBytes() >= expected_csr_bytes);

    // 2. PrefixCoalescer::ProducerOf and TargetSharedLen wired into SuggestedProducerPublishBoundary.
    PrefixCoalescerConfig ccfg{};
    ccfg.enabled = true;
    ccfg.architecture = si::ModelArchitecture::attention_only;
    ccfg.min_coalesce_prefix_tokens = 4u;
    ccfg.max_followers_per_producer = 4u;
    ccfg.max_coalesce_wait_ms = 5000u;
    PrefixCoalescer coalescer(ccfg);

    const std::vector<Token> prod_toks{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    const std::vector<Token> fol_long{1, 2, 3, 4, 5, 6, 7, 8, 99};   // shared = 8
    const std::vector<Token> fol_short{1, 2, 3, 4, 5, 98};           // shared = 5

    CHECK(coalescer.OnAdmit(0u, prod_toks, 0u, 0u, "sc").role == CoalesceRole::kIndependent);
    CHECK_FALSE(coalescer.SuggestedProducerPublishBoundary(0u).has_value());
    CHECK_FALSE(coalescer.ProducerOf(0u).has_value());
    CHECK(coalescer.TargetSharedLen(0u) == 0u);

    CHECK(coalescer.OnAdmit(1u, fol_long, 0u, 1u, "sc").role == CoalesceRole::kHeldFollower);
    CHECK(coalescer.ProducerOf(1u) == std::optional<std::size_t>(0u));
    CHECK(coalescer.TargetSharedLen(1u) == 8u);
    CHECK(coalescer.SuggestedProducerPublishBoundary(0u) == std::optional<std::size_t>(8u));

    CHECK(coalescer.OnAdmit(2u, fol_short, 0u, 2u, "sc").role == CoalesceRole::kHeldFollower);
    CHECK(coalescer.ProducerOf(2u) == std::optional<std::size_t>(0u));
    CHECK(coalescer.TargetSharedLen(2u) == 5u);
    CHECK(coalescer.SuggestedProducerPublishBoundary(0u) == std::optional<std::size_t>(5u));

    // Removing the shorter follower moves earliest publish boundary back to 8.
    (void)coalescer.OnSlotRemoved(2u);
    CHECK_FALSE(coalescer.ProducerOf(2u).has_value());
    CHECK(coalescer.TargetSharedLen(2u) == 0u);
    CHECK(coalescer.SuggestedProducerPublishBoundary(0u) == std::optional<std::size_t>(8u));

    (void)coalescer.OnSlotRemoved(1u);
    CHECK_FALSE(coalescer.SuggestedProducerPublishBoundary(0u).has_value());
    CHECK_FALSE(coalescer.SuggestedProducerPublishBoundary(99u).has_value());

    // 3. CplmSession::pointer_key_bytes across FP32 vs Q8_0 + CplmDiagnostics::max_pointer_key_bytes.
    LlamaCppBackend idle_be;
    CHECK(idle_be.GetCplmDiagnostics().max_pointer_key_bytes == 0u);

    CplmHead head_fp = BuildSynthCplmHead(/*dc=*/64u, /*d=*/64u, /*v=*/32u, /*ind=*/true, /*seed=*/33u);
    CplmHead head_q8 = BuildSynthCplmHead(/*dc=*/64u, /*d=*/64u, /*v=*/32u, /*ind=*/true, /*seed=*/33u);
    CplmSession sess_fp;
    CplmSession sess_q8;
    sess_fp.Init(&head_fp);
    sess_q8.Init(&head_q8);
    REQUIRE(sess_q8.SetUseQ8PointerKeys(true));
    CHECK(sess_fp.pointer_key_bytes() == 0u);
    CHECK(sess_q8.pointer_key_bytes() == 0u);

    CplmWorkspace ws_fp;
    CplmWorkspace ws_q8;
    ws_fp.EnsureVocab(32u);
    ws_fp.EnsureDim(64u);
    ws_q8.EnsureVocab(32u);
    ws_q8.EnsureDim(64u);

    std::mt19937 rng(42u);
    const std::vector<float> h = MakeRandVec(64u, rng, 0.3F);
    const std::vector<float> base_logits = MakeRandVec(32u, rng, 1.0F);
    std::vector<float> lp(32u);
    CplmScoreResult res{};
    std::string err;

    const std::array<std::int32_t, 4> seq{5, 6, 7, 8};
    for (const std::int32_t tok : seq) {
        REQUIRE_MESSAGE(head_fp.Score(sess_fp, ws_fp, h.data(), tok, base_logits.data(), nullptr,
                                      0.0F, lp.data(), res, /*commit_to_session=*/true, &err), err);
        REQUIRE_MESSAGE(head_q8.Score(sess_q8, ws_q8, h.data(), tok, base_logits.data(), nullptr,
                                      0.0F, lp.data(), res, /*commit_to_session=*/true, &err), err);
    }
    CHECK(sess_fp.pointer_key_bytes() == seq.size() * 2u * 64u * sizeof(float));
    CHECK(sess_q8.pointer_key_bytes() == seq.size() * 2u * 2u * sizeof(CplmPointerBlockQ8_0));
    CHECK(sess_q8.pointer_key_bytes() < sess_fp.pointer_key_bytes());

    // AggregateModelBackendStats takes max (not sum) in either snapshot order.
    ModelBackendStatsSnapshot s_small{};
    s_small.cplm.max_pointer_key_bytes = 288u;
    ModelBackendStatsSnapshot s_large{};
    s_large.cplm.max_pointer_key_bytes = 2048u;
    const std::array<ModelBackendStatsSnapshot, 2> order_ab{s_small, s_large};
    const std::array<ModelBackendStatsSnapshot, 2> order_ba{s_large, s_small};
    CHECK(AggregateModelBackendStats(order_ab).cplm.max_pointer_key_bytes == 2048u);
    CHECK(AggregateModelBackendStats(order_ba).cplm.max_pointer_key_bytes == 2048u);
}

TEST_CASE("wave15v: /v1/sonder/health exposes cplm.max_pointer_key_bytes and inspect remains closed 11 keys") {
    const std::string gguf_path = WriteTinyLlamaGguf("health_inspect_15v.gguf");
    const ScopedFileRemove cleanup{gguf_path};

    si::LlamaCppBackendOptions bopts;
    bopts.gpu_layers = 0;
    bopts.use_mmap = false;
    auto core = si::make_llamacpp_backend(bopts);
    REQUIRE(core != nullptr);

    srv::ServerOptions sopts;
    sopts.host = "127.0.0.1";
    sopts.port = 0;
    sopts.token = "w15v-secret-token";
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

    const json::Object* rt_cplm = nullptr;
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
                const auto* c_v = rtd_v->as_object().find("cplm");
                if (c_v != nullptr && c_v->is_object()) {
                    rt_cplm = &c_v->as_object();
                }
            }
        }
    }
    REQUIRE(rt_cplm != nullptr);
    const auto* ptr_key_v = rt_cplm->find("max_pointer_key_bytes");
    REQUIRE(ptr_key_v != nullptr);
    CHECK(ptr_key_v->as_int() == 0);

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
    CHECK(ir_obj.find("max_pointer_key_bytes") == nullptr);
#endif

    server.stop();
}
