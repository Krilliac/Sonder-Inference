// Wave-15R CTest verification suite covering:
//   1) Live HTTP Server tests for POST /v1/sonder/kv-prefix/inspect &
//      POST /v1/sonder/w2-repack/plan (401 auth, 411 missing Content-Length,
//      413 >4096B body, 400 strict JSON/duplicate/unknown/bad-type/hex/NaN,
//      200 closed 11-key & 12-key receipts with dft_state_blob_bytes,
//      mtp_pending_h_len, pinned_entries, training_active=true forcing
//      CPU_CCD1_AVX2, and blocks=1024 pq2_0 4096 groups routing IGPU_RDNA2_AUX
//      only when training_active=false && igpu_available=true).
//   2) Wave-15Q R3 polish: ClearHostPrefixCaches() and synchronous
//      ResetSuffixMatcher() epoch accounting parity, plus
//      effective_max_pending_requests == 0 exclusive-admin read without hang.
//   3) All 4 Wave-14 C++ AST orphans via real production callers:
//      - RadixPrefixCache::SetClock (KvPrefixHintReceiver::SetClock &
//        LlamaCppBackend::SetRadixCacheClock)
//      - SampleFusedQ8HeadGumbel (LlamaCppBackend::SampleOwnedQ8LmHeadTopK)
//      - TryWave15iHead (LlamaCppBackend::TrySampleOwnedQ8LmHeadWave15i)
//      - VerifyRow (TreeDriver::VerifySpeculativeRow &
//        LlamaCppBackend::VerifyTreeDraftRow)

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
#include <map>
#include <memory>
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
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include "cplm_tree_driver.hpp"
#include "ggml.h"
#include "gguf.h"
#include "ocsr14_unpack.hpp"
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
    const std::string fname = "sonder_w15r_" +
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
    gguf_set_val_str(ctx.get(), "general.name", "w15r-tiny-llama");
    gguf_set_val_u32(ctx.get(), "llama.context_length", 128u);
    gguf_set_val_u32(ctx.get(), "llama.embedding_length", static_cast<std::uint32_t>(kEmbd));
    gguf_set_val_u32(ctx.get(), "llama.block_count", 1u);
    gguf_set_val_u32(ctx.get(), "llama.feed_forward_length", static_cast<std::uint32_t>(kFf));
    gguf_set_val_u32(ctx.get(), "llama.attention.head_count", static_cast<std::uint32_t>(kHead));
    gguf_set_val_u32(ctx.get(), "llama.attention.head_count_kv", static_cast<std::uint32_t>(kHeadKv));
    gguf_set_val_f32(ctx.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5f);

    gguf_set_val_str(ctx.get(), "tokenizer.ggml.model", "gpt2");
    const char* tokens[kVocab] = {
        "<|endoftext|>", "T", "h", "e", "\xC4\xA0", "c", "a", "p", "i",
        "t",             "l", "o", "f", "F",        "r", "n", "s", "Th",
    };
    gguf_set_arr_str(ctx.get(), "tokenizer.ggml.tokens", tokens, kVocab);
    std::int32_t token_types[kVocab];
    token_types[0] = 3;
    for (std::int64_t i = 1; i < kVocab; ++i) token_types[i] = 1;
    gguf_set_arr_data(ctx.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, token_types, kVocab);
    const char* merges[1] = {"T h"};
    gguf_set_arr_str(ctx.get(), "tokenizer.ggml.merges", merges, 1);
    gguf_set_val_u32(ctx.get(), "tokenizer.ggml.eos_token_id", 0u);

    ggml_init_params gparams{std::size_t{4} << 20, nullptr, /*no_alloc=*/false};
    std::unique_ptr<ggml_context, GgmlDeleter> gctx(ggml_init(gparams));
    REQUIRE(gctx != nullptr);

    auto add_1d = [&](const char* tname, std::int64_t n0) -> ggml_tensor* {
        ggml_tensor* t = ggml_new_tensor_1d(gctx.get(), GGML_TYPE_F32, n0);
        REQUIRE(t != nullptr);
        ggml_set_name(t, tname);
        ggml_set_zero(t);
        gguf_add_tensor(ctx.get(), t);
        return t;
    };
    auto add_2d = [&](const char* tname, std::int64_t n0, std::int64_t n1) -> ggml_tensor* {
        ggml_tensor* t = ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, n0, n1);
        REQUIRE(t != nullptr);
        ggml_set_name(t, tname);
        ggml_set_zero(t);
        gguf_add_tensor(ctx.get(), t);
        return t;
    };

    ggml_tensor* tok_embd = add_2d("token_embd.weight", kEmbd, kVocab);
    ggml_tensor* out_norm = add_1d("output_norm.weight", kEmbd);
    ggml_tensor* out_w = add_2d("output.weight", kEmbd, kVocab);

    add_1d("blk.0.attn_norm.weight", kEmbd);
    add_2d("blk.0.attn_q.weight", kEmbd, kEmbd);
    add_2d("blk.0.attn_k.weight", kEmbd, kEmbd);
    add_2d("blk.0.attn_v.weight", kEmbd, kEmbd);
    add_2d("blk.0.attn_output.weight", kEmbd, kEmbd);
    add_1d("blk.0.ffn_norm.weight", kEmbd);
    add_2d("blk.0.ffn_gate.weight", kEmbd, kFf);
    add_2d("blk.0.ffn_down.weight", kFf, kEmbd);
    add_2d("blk.0.ffn_up.weight", kEmbd, kFf);

    auto* emb_f = static_cast<float*>(tok_embd->data);
    auto* norm_f = static_cast<float*>(out_norm->data);
    auto* out_f = static_cast<float*>(out_w->data);
    for (std::int64_t i = 0; i < kEmbd; ++i) norm_f[i] = 1.0f;
    for (std::int64_t t = 0; t < kVocab; ++t) {
        emb_f[t * kEmbd + t] = 1.0f;
        const std::int64_t next_tok = (t % (kVocab - 1)) + 1;
        out_f[next_tok * kEmbd + t] = 1.0f;
    }

    const std::string path = MakeTempTinyGgufPath(suffix);
    REQUIRE(gguf_write_to_file(ctx.get(), path.c_str(), /*only_meta=*/false));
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

    [[nodiscard]] json::Value parsed() const {
        auto v = json::parse(body);
        REQUIRE_MESSAGE(v.ok(), "invalid JSON body: " << body);
        return v.value();
    }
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

HttpReply HttpPost(std::uint16_t port,
                   std::string_view path,
                   const std::string& body,
                   const std::string& bearer_token = {},
                   bool include_content_length = true) {
    std::string req = "POST " + std::string(path) + " HTTP/1.1\r\n"
                      "Host: 127.0.0.1:" + std::to_string(port) + "\r\n"
                      "Content-Type: application/json\r\n"
                      "Connection: close\r\n";
    if (!bearer_token.empty()) {
        req += "Authorization: Bearer " + bearer_token + "\r\n";
    }
    if (include_content_length) {
        req += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    }
    req += "\r\n";
    req += body;
    return SendRawHttp(port, req);
}

}  // namespace

TEST_CASE("wave15r: live HTTP POST /v1/sonder/kv-prefix/inspect & /v1/sonder/w2-repack/plan") {
    const std::string gguf_path = WriteTinyLlamaGguf("http_routes.gguf");
    const ScopedFileRemove cleanup{gguf_path};

    si::LlamaCppBackendOptions bopts;
    bopts.gpu_layers = 0;
    bopts.use_mmap = false;
    auto core = si::make_llamacpp_backend(bopts);
    REQUIRE(core != nullptr);

    srv::ServerOptions sopts;
    sopts.host = "127.0.0.1";
    sopts.port = 0;
    sopts.token = "w15r-secret-token";
    sopts.backend_instance = core;
    sopts.models = {gguf_path};
    sopts.device = "cpu:0";
    sopts.scheduler = srv::SchedulerPolicy::off;

    srv::Server server(sopts);
    const auto st = server.start();
    REQUIRE_MESSAGE(st.ok(), st.message());
    const std::uint16_t port = server.port();

    const std::string p_hex(64u, 'a');
    const std::string s_hex(64u, 'b');
    const std::string cal_hex(64u, 'c');
    const std::string pfx_hex(64u, 'd');
    const std::string inspect_ok =
        "{\"schema\":\"sonder.runtime.kv_prefix_inspect/1\","
        "\"principal_sha256\":\"" + p_hex + "\","
        "\"scope_sha256\":\"" + s_hex + "\"}";

    // Auth & framing gates on both routes.
    CHECK(HttpPost(port, "/v1/sonder/kv-prefix/inspect", inspect_ok).status == 401);
    CHECK(HttpPost(port, "/v1/sonder/kv-prefix/inspect", inspect_ok, "wrong-token").status == 401);
    CHECK(HttpPost(port, "/v1/sonder/kv-prefix/inspect", inspect_ok, sopts.token, false).status == 411);
    CHECK(HttpPost(port, "/v1/sonder/kv-prefix/inspect", std::string(4097u, 'x'), sopts.token).status == 413);

    const std::string plan_base =
        "{\"schema\":\"sonder.runtime.w2_repack_plan_request/1\","
        "\"format\":\"pq2_0\",\"blocks\":1024,\"training_active\":true}";
    CHECK(HttpPost(port, "/v1/sonder/w2-repack/plan", plan_base).status == 401);
    CHECK(HttpPost(port, "/v1/sonder/w2-repack/plan", plan_base, "wrong-token").status == 401);
    CHECK(HttpPost(port, "/v1/sonder/w2-repack/plan", plan_base, sopts.token, false).status == 411);
    CHECK(HttpPost(port, "/v1/sonder/w2-repack/plan", std::string(4097u, 'x'), sopts.token).status == 413);

    // Strict JSON validation rejections (400) for inspect.
    CHECK(HttpPost(port, "/v1/sonder/kv-prefix/inspect",
                   "{\"schema\":\"sonder.runtime.kv_prefix_inspect/1\",\"principal_sha256\":\"" + p_hex +
                       "\",\"scope_sha256\":\"" + s_hex + "\",\"extra\":1}",
                   sopts.token).status == 400);
    CHECK(HttpPost(port, "/v1/sonder/kv-prefix/inspect",
                   "{\"schema\":\"sonder.runtime.kv_prefix_inspect/1\",\"principal_sha256\":\"" + p_hex +
                       "\",\"principal_sha256\":\"" + p_hex + "\",\"scope_sha256\":\"" + s_hex + "\"}",
                   sopts.token).status == 400);
    CHECK(HttpPost(port, "/v1/sonder/kv-prefix/inspect",
                   "{\"schema\":\"sonder.runtime.kv_prefix_inspect/1\",\"principal_sha256\":\"" +
                       std::string(64u, 'A') + "\",\"scope_sha256\":\"" + s_hex + "\"}",
                   sopts.token).status == 400);
    CHECK(HttpPost(port, "/v1/sonder/kv-prefix/inspect",
                   "{\"schema\":\"sonder.runtime.kv_prefix_inspect/1\",\"principal_sha256\":\"" + p_hex +
                       "\",\"scope_sha256\":\"" + s_hex + "\",\"model_id\":\"bad\\u0007name\"}",
                   sopts.token).status == 400);
    CHECK(HttpPost(port, "/v1/sonder/kv-prefix/inspect",
                   "{\"schema\":\"sonder.runtime.kv_prefix_inspect/1\",\"principal_sha256\":\"" + p_hex +
                       "\",\"scope_sha256\":\"" + s_hex + "\",\"tokenizer\":\"" + std::string(129u, 't') + "\"}",
                   sopts.token).status == 400);

    // Miss receipt (200, closed 11 keys, found=false, all numeric fields 0).
    {
        const HttpReply r = HttpPost(port, "/v1/sonder/kv-prefix/inspect", inspect_ok, sopts.token);
        REQUIRE_MESSAGE(r.status == 200, r.body);
        const auto obj = r.parsed().as_object();
        CHECK(obj.size() == 11u);
        CHECK(obj.find("ok")->as_bool());
        CHECK(obj.find("schema")->as_string() == "sonder.inference.kv_prefix_inspect_receipt/1");
        REQUIRE(obj.find("found") != nullptr);
        CHECK_FALSE(obj.find("found")->as_bool());
        CHECK(obj.find("payload_bytes")->as_uint() == 0u);
        CHECK(obj.find("dft_state_blob_bytes")->as_uint() == 0u);
        CHECK(obj.find("mtp_pending_h_len")->as_uint() == 0u);
        CHECK(obj.find("token_count")->as_uint() == 0u);
        CHECK(obj.find("reuse_count")->as_uint() == 0u);
        CHECK_FALSE(obj.find("soft_lease_active")->as_bool());
        CHECK(obj.find("pin_count")->as_uint() == 0u);
        CHECK(obj.find("pinned_entries")->as_uint() == 0u);
    }

    // Authorize + publish a resident prefix with 48B dft_state_blob & 4-float mtp_pending_h.
    const std::string model_id = std::filesystem::path(gguf_path).filename().string();
    si::LlamaCppVerifiedPrefixBinding binding{};
    binding.principal = p_hex;
    binding.scope = s_hex;
    binding.model = model_id;
    binding.tokenizer = "tok-v1";
    binding.chat_template = "tpl-v1";
    binding.calibration_sha256 = cal_hex;
    binding.prefix_sha256 = pfx_hex;
    binding.shared_bytes = 128u;
    binding.selection_epoch = 1u;
    binding.policy_epoch = 1u;
    binding.revision = 1u;
    binding.generation = 1u;
    binding.tokens = {1, 2, 3, 4};
    binding.dft_state_blob.assign(48u, 0x5Au);
    binding.mtp_pending_h = {0.25F, -0.5F, 1.0F, 2.0F};
    std::vector<std::uint8_t> state_blob(100u, 0x11u);

#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
    REQUIRE(si::authorize_llamacpp_kv_prefix_hint(*core, model_id, binding));
    REQUIRE(si::publish_llamacpp_verified_foreground_prefix(*core, model_id, binding, state_blob, 2.5));

    // Hit receipt (200, closed 11 keys, exact dft_state_blob_bytes & mtp_pending_h_len).
    {
        const std::string inspect_filtered =
            "{\"schema\":\"sonder.runtime.kv_prefix_inspect/1\","
            "\"principal_sha256\":\"" + p_hex + "\","
            "\"scope_sha256\":\"" + s_hex + "\","
            "\"model_id\":\"" + model_id + "\","
            "\"tokenizer\":\"tok-v1\","
            "\"chat_template\":\"tpl-v1\"}";
        const HttpReply r = HttpPost(port, "/v1/sonder/kv-prefix/inspect", inspect_filtered, sopts.token);
        REQUIRE_MESSAGE(r.status == 200, r.body);
        const auto obj = r.parsed().as_object();
        CHECK(obj.size() == 11u);
        CHECK(obj.find("ok")->as_bool());
        CHECK(obj.find("schema")->as_string() == "sonder.inference.kv_prefix_inspect_receipt/1");
        CHECK(obj.find("found")->as_bool());
        CHECK(obj.find("payload_bytes")->as_uint() == 164u);  // 100 + 48 + 4*4
        CHECK(obj.find("dft_state_blob_bytes")->as_uint() == 48u);
        CHECK(obj.find("mtp_pending_h_len")->as_uint() == 4u);
        CHECK(obj.find("token_count")->as_uint() == 4u);
        CHECK(obj.find("reuse_count")->as_uint() == 0u);
        CHECK_FALSE(obj.find("soft_lease_active")->as_bool());
        CHECK(obj.find("pin_count")->as_uint() == 0u);
        CHECK(obj.find("pinned_entries")->as_uint() == 0u);

        // Wrong tokenizer filter returns found=false.
        const std::string wrong_tok =
            "{\"schema\":\"sonder.runtime.kv_prefix_inspect/1\","
            "\"principal_sha256\":\"" + p_hex + "\","
            "\"scope_sha256\":\"" + s_hex + "\","
            "\"tokenizer\":\"tok-v2\"}";
        const HttpReply rm = HttpPost(port, "/v1/sonder/kv-prefix/inspect", wrong_tok, sopts.token);
        REQUIRE_MESSAGE(rm.status == 200, rm.body);
        CHECK_FALSE(rm.parsed().as_object().find("found")->as_bool());
    }
#else
    CHECK_FALSE(si::authorize_llamacpp_kv_prefix_hint(*core, model_id, binding));
    CHECK_FALSE(si::publish_llamacpp_verified_foreground_prefix(*core, model_id, binding, state_blob, 2.5));
    {
        const std::string inspect_filtered =
            "{\"schema\":\"sonder.runtime.kv_prefix_inspect/1\","
            "\"principal_sha256\":\"" + p_hex + "\","
            "\"scope_sha256\":\"" + s_hex + "\","
            "\"model_id\":\"" + model_id + "\","
            "\"tokenizer\":\"tok-v1\","
            "\"chat_template\":\"tpl-v1\"}";
        const HttpReply r = HttpPost(port, "/v1/sonder/kv-prefix/inspect", inspect_filtered, sopts.token);
        REQUIRE_MESSAGE(r.status == 200, r.body);
        const auto obj = r.parsed().as_object();
        CHECK(obj.size() == 11u);
        REQUIRE(obj.find("found") != nullptr);
        CHECK_FALSE(obj.find("found")->as_bool());
    }
#endif

    // Strict validation rejections (400) for w2-repack/plan.
    CHECK(HttpPost(port, "/v1/sonder/w2-repack/plan",
                   "{\"schema\":\"sonder.runtime.w2_repack_plan_request/1\",\"format\":\"pq2_0\",\"blocks\":true,\"training_active\":true}",
                   sopts.token).status == 400);
    CHECK(HttpPost(port, "/v1/sonder/w2-repack/plan",
                   "{\"schema\":\"sonder.runtime.w2_repack_plan_request/1\",\"format\":\"pq2_0\",\"blocks\":1024.0,\"training_active\":true}",
                   sopts.token).status == 400);
    CHECK(HttpPost(port, "/v1/sonder/w2-repack/plan",
                   "{\"schema\":\"sonder.runtime.w2_repack_plan_request/1\",\"format\":\"pq2_0\",\"blocks\":16777217,\"training_active\":true}",
                   sopts.token).status == 400);
    CHECK(HttpPost(port, "/v1/sonder/w2-repack/plan",
                   "{\"schema\":\"sonder.runtime.w2_repack_plan_request/1\",\"format\":\"pq2_0\",\"blocks\":1024,\"training_active\":true,\"ccd1_us_per_group\":NaN}",
                   sopts.token).status == 400);
    CHECK(HttpPost(port, "/v1/sonder/w2-repack/plan",
                   "{\"schema\":\"sonder.runtime.w2_repack_plan_request/1\",\"format\":\"pq2_0\",\"blocks\":1024,\"training_active\":true,\"ccd1_us_per_group\":0.0}",
                   sopts.token).status == 400);
    CHECK(HttpPost(port, "/v1/sonder/w2-repack/plan",
                   "{\"schema\":\"sonder.runtime.w2_repack_plan_request/1\",\"format\":\"pq2_0\",\"blocks\":1024,\"training_active\":true,\"blocks\":1024}",
                   sopts.token).status == 400);
    CHECK(HttpPost(port, "/v1/sonder/w2-repack/plan",
                   "{\"schema\":\"sonder.runtime.w2_repack_plan_request/1\",\"format\":\"q8_0\",\"blocks\":1024,\"training_active\":true}",
                   sopts.token).status == 400);

    // training_active=true forces CPU_CCD1_AVX2 even when igpu_available=true.
    {
        const std::string body =
            "{\"schema\":\"sonder.runtime.w2_repack_plan_request/1\","
            "\"format\":\"pq2_0\",\"blocks\":1024,\"training_active\":true,\"igpu_available\":true}";
        const HttpReply r = HttpPost(port, "/v1/sonder/w2-repack/plan", body, sopts.token);
        REQUIRE_MESSAGE(r.status == 200, r.body);
        const auto obj = r.parsed().as_object();
        CHECK(obj.size() == 12u);
        CHECK(obj.find("ok")->as_bool());
        CHECK(obj.find("schema")->as_string() == "sonder.inference.w2_repack_plan_receipt/1");
        CHECK(obj.find("format")->as_string() == "pq2_0");
        CHECK(obj.find("blocks")->as_uint() == 1024u);
        CHECK(obj.find("had32_groups")->as_uint() == 4096u);
        CHECK(obj.find("execution_tier")->as_string() == "CPU_CCD1_AVX2");
        CHECK(obj.find("meets_2048_floor")->as_bool());
        CHECK(obj.find("igpu_isolated_verified")->as_bool());
        CHECK(obj.find("training_active")->as_bool());
        CHECK(obj.find("estimated_ccd1_us")->as_double() == doctest::Approx(617.30816).epsilon(1e-6));
        CHECK(obj.find("estimated_igpu_us")->as_double() == doctest::Approx(143.75168).epsilon(1e-6));
        CHECK(obj.find("reason")->as_string() == "training_active_zero_vram");
    }

    // blocks=1024 pq2_0 (4096 groups) routes IGPU_RDNA2_AUX only when training_active=false && igpu_available=true.
    {
        const std::string body =
            "{\"schema\":\"sonder.runtime.w2_repack_plan_request/1\","
            "\"format\":\"pq2_0\",\"blocks\":1024,\"training_active\":false,\"igpu_available\":true}";
        const HttpReply r = HttpPost(port, "/v1/sonder/w2-repack/plan", body, sopts.token);
        REQUIRE_MESSAGE(r.status == 200, r.body);
        const auto obj = r.parsed().as_object();
        CHECK(obj.size() == 12u);
        CHECK(obj.find("execution_tier")->as_string() == "IGPU_RDNA2_AUX");
        CHECK(obj.find("reason")->as_string() == "igpu_crossover_win");
        CHECK_FALSE(obj.find("training_active")->as_bool());
    }

    // training_active=false && igpu_available=false stays CPU_CCD1_AVX2.
    {
        const std::string body =
            "{\"schema\":\"sonder.runtime.w2_repack_plan_request/1\","
            "\"format\":\"pq2_0\",\"blocks\":1024,\"training_active\":false,\"igpu_available\":false}";
        const HttpReply r = HttpPost(port, "/v1/sonder/w2-repack/plan", body, sopts.token);
        REQUIRE_MESSAGE(r.status == 200, r.body);
        const auto obj = r.parsed().as_object();
        CHECK(obj.find("execution_tier")->as_string() == "CPU_CCD1_AVX2");
        CHECK(obj.find("reason")->as_string() == "igpu_unavailable_or_unisolated");
    }

    // q4_0 default ccd1_us_per_group = 0.40463, had32_groups = blocks.
    {
        const std::string body =
            "{\"schema\":\"sonder.runtime.w2_repack_plan_request/1\","
            "\"format\":\"q4_0\",\"blocks\":1024,\"training_active\":false,\"igpu_available\":true}";
        const HttpReply r = HttpPost(port, "/v1/sonder/w2-repack/plan", body, sopts.token);
        REQUIRE_MESSAGE(r.status == 200, r.body);
        const auto obj = r.parsed().as_object();
        CHECK(obj.find("had32_groups")->as_uint() == 1024u);
        CHECK_FALSE(obj.find("meets_2048_floor")->as_bool());
        CHECK(obj.find("execution_tier")->as_string() == "CPU_CCD1_AVX2");
        CHECK(obj.find("estimated_ccd1_us")->as_double() == doctest::Approx(1024.0 * 0.40463).epsilon(1e-6));
        CHECK(obj.find("reason")->as_string() == "below_2048_group_floor");
    }

    server.stop();
}

TEST_CASE("wave15r: epoch accounting parity and bounded exclusive-admin read (max_pending == 0)") {
    const std::string gguf_path = WriteTinyLlamaGguf("epoch_parity.gguf");
    const ScopedFileRemove cleanup{gguf_path};

    LlamaCppBackend be;
    LoadOptions opts;
    opts.model_path = gguf_path;
    opts.n_ctx = 64;
    opts.n_batch = 16;
    opts.n_slots = 1;
    opts.n_gpu_layers = 0;
    opts.use_mmap = false;
    opts.spec_type = "suffix";
    REQUIRE(be.Load(opts).ok());

    GenerateRequest seed_req;
    seed_req.prompt = {5, 6, 7, 8, 9, 10};
    seed_req.max_new_tokens = 2;
    seed_req.sampling.temperature = 0.0F;
    REQUIRE(be.Generate(seed_req, [](const TokenEvent&) { return true; }).status.ok());
    const std::array<Token, 4> query{5, 6, 7, 8};
    REQUIRE(be.SuffixSessionRingSizeForTest() > 0u);
    REQUIRE(be.HasSuffixDraftForTest(query));

    // Synchronous ResetSuffixMatcher increments completed epoch count and clears ring.
    const std::uint64_t ep0 = be.SuffixResetCompletedEpochsForTest();
    be.ResetSuffixMatcher();
    CHECK(be.SuffixResetCompletedEpochsForTest() == ep0 + 1u);
    CHECK(be.SuffixSessionRingSizeForTest() == 0u);
    CHECK_FALSE(be.HasSuffixDraftForTest(query));

    // ClearHostPrefixCaches increments completed epoch count and clears ring.
    REQUIRE(be.Generate(seed_req, [](const TokenEvent&) { return true; }).status.ok());
    REQUIRE(be.SuffixSessionRingSizeForTest() > 0u);
    const std::uint64_t ep1 = be.SuffixResetCompletedEpochsForTest();
    be.ClearHostPrefixCachesForTest();
    CHECK(be.SuffixResetCompletedEpochsForTest() == ep1 + 1u);
    CHECK(be.SuffixSessionRingSizeForTest() == 0u);

    // effective_max_pending_requests == 0 must never livelock exclusive-admin reads
    // even on the queued batch-worker path (n_slots = 2 -> batch_worker_running == true).
    {
        LlamaCppBackend be2;
        LoadOptions opts2;
        opts2.model_path = gguf_path;
        opts2.n_ctx = 64;
        opts2.n_batch = 16;
        opts2.n_slots = 2;
        opts2.n_gpu_layers = 0;
        opts2.use_mmap = false;
        opts2.spec_type = "suffix";
        REQUIRE(be2.Load(opts2).ok());
        REQUIRE(be2.Generate(seed_req, [](const TokenEvent&) { return true; }).status.ok());
        be2.SetMaxPendingRequestsForTest(0u);
        std::atomic<bool> finished{false};
        std::size_t ring_sz = 0u;
        bool has_draft = false;
        std::thread reader([&] {
            ring_sz = be2.SuffixSessionRingSizeForTest();
            has_draft = be2.HasSuffixDraftForTest(query);
            finished.store(true, std::memory_order_release);
        });
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (!finished.load(std::memory_order_acquire) && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        REQUIRE(finished.load(std::memory_order_acquire));
        reader.join();
        CHECK(ring_sz > 0u);
        CHECK(has_draft);

        // ClearHostPrefixCachesForTest also executes cleanly on the batch-worker path.
        const std::uint64_t ep2 = be2.SuffixResetCompletedEpochsForTest();
        be2.ClearHostPrefixCachesForTest();
        CHECK(be2.SuffixResetCompletedEpochsForTest() == ep2 + 1u);
        CHECK(be2.SuffixSessionRingSizeForTest() == 0u);
    }
}

TEST_CASE("wave15r: Wave-14 AST orphan #1 SetClock via KvPrefixHintReceiver & LlamaCppBackend") {
    std::atomic<std::uint64_t> fake_now{1000u};
    kv_hint::KvPrefixHintReceiver rx(1024u * 1024u, [&]() { return fake_now.load(); });
    const std::string p_hex(64u, '1');
    const std::string s_hex(64u, '2');
    const std::string cal_hex(64u, '3');
    const std::string pfx_hex(64u, '4');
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
    RadixCacheEntry entry;
    entry.state_blob.assign(32u, 7u);
    entry.dft_state_blob.assign(12u, 3u);
    entry.mtp_pending_h = {1.0F, 2.0F, 3.0F};
    REQUIRE(rx.StoreResident(b, std::move(entry)));

    // Trigger clock regression -> Tick() returns false (clock_failed_ = true).
    REQUIRE(rx.Tick());
    fake_now.store(500u);
    CHECK_FALSE(rx.Tick());

    // SetClock resets last_now_ = 0 and clock_failed_ = false, restoring liveness.
    std::atomic<std::uint64_t> new_now{2000u};
    rx.SetClock([&]() { return new_now.load(); });
    CHECK(rx.Tick());
    const auto m = rx.InspectByPrincipalScope(p_hex, s_hex, "m", "t", "c");
    REQUIRE(m.has_value());
    CHECK(m->dft_state_blob_bytes == 12u);
    CHECK(m->mtp_pending_h_len == 3u);
    CHECK_FALSE(rx.InspectByPrincipalScope("bad", s_hex).has_value());
    CHECK_FALSE(rx.InspectByPrincipalScope(p_hex, s_hex, "wrong-model").has_value());

    // LlamaCppBackend::SetRadixCacheClock updates both L2 radix_cache and L1 kv_hint_receiver.
    std::atomic<std::uint64_t> be_now{5000u};
    std::atomic<std::uint64_t> lower_now{100u};
    LlamaCppBackend be;
    be.SetRadixCacheClock([&]() { return be_now.load(); });
    KvPrefixHintIdentity auth{p_hex, s_hex, "m", "t", "c"};
    const std::array<Token, 4> toks{1, 2, 3, 4};
    KvPrefixHintBinding vb{auth, cal_hex, pfx_hex, 64u, 1u, 1u, 1u, 1u, {1, 2, 3, 4}};
    const std::array<std::uint8_t, 16> blob{};
    const std::array<std::uint8_t, 8> dft{};
    const std::array<float, 2> mtp{0.5F, -0.5F};
    const std::string hint = MakeCanonicalHintJson(p_hex, s_hex, cal_hex, pfx_hex, 64u, 1u, 1u, 500u);
    const std::string hint2 = MakeCanonicalHintJson(p_hex, s_hex, cal_hex, pfx_hex, 64u, 1u, 2u, 1000u);
#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
    REQUIRE(be.AuthorizeKvPrefixHintScope(auth, cal_hex, pfx_hex, 64u, 1u, 1u, 1u, 1u, toks));
    REQUIRE(be.PublishVerifiedForegroundPrefix(vb, blob, 1.0, dft, mtp));
    CHECK(be.ApplyKvPrefixHintJson(auth, hint) == KvPrefixHintOutcome::kAccepted);
    auto insp_active = be.InspectKvPrefixHintByPrincipalScope(p_hex, s_hex, "m", "t", "c");
    REQUIRE(insp_active.has_value());
    CHECK(insp_active->soft_lease_active);
    CHECK(insp_active->soft_lease_expires_ms == 5500u);
    CHECK(insp_active->dft_state_blob_bytes == 8u);
    CHECK(insp_active->mtp_pending_h_len == 2u);
    be_now.store(5600u);
    CHECK(be.TickKvPrefixHints());
    auto insp_expired = be.InspectKvPrefixHint(auth);
    REQUIRE(insp_expired.has_value());
    CHECK_FALSE(insp_expired->soft_lease_active);

    // Swapping to a lower clock epoch via SetClock must preempt active leases from the higher epoch.
    REQUIRE(be.AuthorizeKvPrefixHintScope(auth, cal_hex, pfx_hex, 64u, 1u, 1u, 2u, 1u, toks));
    CHECK(be.ApplyKvPrefixHintJson(auth, hint2) == KvPrefixHintOutcome::kAccepted);
    auto insp_rearmed = be.InspectKvPrefixHint(auth);
    REQUIRE(insp_rearmed.has_value());
    CHECK(insp_rearmed->soft_lease_active);
    be.SetRadixCacheClock([&]() { return lower_now.load(); });
    auto insp_preempted = be.InspectKvPrefixHint(auth);
    REQUIRE(insp_preempted.has_value());
    CHECK_FALSE(insp_preempted->soft_lease_active);
#else
    CHECK_FALSE(be.AuthorizeKvPrefixHintScope(auth, cal_hex, pfx_hex, 64u, 1u, 1u, 1u, 1u, toks));
    CHECK_FALSE(be.PublishVerifiedForegroundPrefix(vb, blob, 1.0, dft, mtp));
    CHECK(be.ApplyKvPrefixHintJson(auth, hint) == KvPrefixHintOutcome::kDenied);
    CHECK(be.ApplyKvPrefixHintJson(auth, hint2) == KvPrefixHintOutcome::kDenied);
    CHECK_FALSE(be.InspectKvPrefixHintByPrincipalScope(p_hex, s_hex, "m", "t", "c").has_value());
    be.SetRadixCacheClock([&]() { return lower_now.load(); });
    CHECK_FALSE(be.InspectKvPrefixHint(auth).has_value());
#endif
}

TEST_CASE("wave15r: Wave-14 AST orphans #2 & #3 SampleOwnedQ8LmHeadTopK & TrySampleOwnedQ8LmHeadWave15i") {
#if defined(SONDER_WAVE15I)
    if (!HasRoutedMoeAvx2Support()) {
        return;
    }
    LlamaCppBackend be;
    constexpr int kVocab = 16;
    constexpr int kBlocks = 64;
    constexpr int kEmbd = kBlocks * 32;
    std::vector<std::uint8_t> head_w(static_cast<std::size_t>(kVocab * kBlocks) * 34u, 0u);
    std::vector<Q8LmHeadActBlock> acts(static_cast<std::size_t>(kBlocks));
    for (int v = 0; v < kVocab; ++v) {
        for (int b = 0; b < kBlocks; ++b) {
            const std::size_t bi = static_cast<std::size_t>(v * kBlocks + b);
            head_w[bi * 34u] = 0x00u;
            head_w[bi * 34u + 1u] = 0x3Cu;  // fp16 1.0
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

    // SampleOwnedQ8LmHeadTopK greedy + stochastic + invalid fallback.
    const auto d0 = be.GetFusedQ8LmHeadDiagnostics();
    std::array<Q8LmHeadTopKItem, 4> topk{};
    REQUIRE(be.SampleOwnedQ8LmHeadTopK(acts, 0.0F, 4, 42u, topk) == 4);
    CHECK(topk[0].id == 7);
    CHECK(topk[1].id == 3);
    REQUIRE(be.SampleOwnedQ8LmHeadTopK(acts, 0.8F, 4, 1234u, topk) == 4);
    CHECK(topk[0].id >= 0);
    CHECK(topk[0].id < kVocab);
    CHECK(be.SampleOwnedQ8LmHeadTopK(acts, std::numeric_limits<float>::quiet_NaN(), 4, 1u, topk) == -1);
    const auto d1 = be.GetFusedQ8LmHeadDiagnostics();
    CHECK(d1.calls == d0.calls + 3u);
    CHECK(d1.hits == d0.hits + 2u);
    CHECK(d1.fallbacks == d0.fallbacks + 1u);

    // TrySampleOwnedQ8LmHeadWave15i valid both stage orders + rejection on constrained/invalid.
    int chosen = -1;
    REQUIRE(be.TrySampleOwnedQ8LmHeadWave15i(acts, 8, 0.8F, 0.05F, true, 99u, true, chosen));
    CHECK(chosen >= 0);
    CHECK(chosen < kVocab);
    REQUIRE(be.TrySampleOwnedQ8LmHeadWave15i(acts, 8, 0.8F, 0.05F, false, 99u, true, chosen));
    CHECK(chosen >= 0);
    CHECK(chosen < kVocab);
    CHECK_FALSE(be.TrySampleOwnedQ8LmHeadWave15i(acts, 8, 0.8F, 0.05F, true, 99u, false, chosen));
    CHECK_FALSE(be.TrySampleOwnedQ8LmHeadWave15i(acts, 8, 0.8F, 1.5F, true, 99u, true, chosen));
    const auto d2 = be.GetFusedQ8LmHeadDiagnostics();
    CHECK(d2.calls == d1.calls + 4u);
    CHECK(d2.hits == d1.hits + 2u);
    CHECK(d2.fallbacks == d1.fallbacks + 2u);
#endif
}

TEST_CASE("wave15r: Wave-14 AST orphan #4 VerifyRow via TreeDriver & LlamaCppBackend") {
    // Direct TreeDriver::VerifySpeculativeRow checks.
    tree_spec::TreeDriver drv{16u};
    {
        std::array<double, 4> logits{0.1, 3.0, 0.2, 0.1};
        std::array<tree_spec::Id, 4> order{};
        const std::array<tree_spec::Proposal, 2> kids{{{1, 0.8}, {2, 0.2}}};
        const auto d_acc = drv.VerifySpeculativeRow(logits, order, 0.0, 1.0, kids, []() { return 0.1; });
        CHECK(d_acc.accepted);
        CHECK(d_acc.token == 1);

        std::array<double, 4> logits_bad{0.1, std::numeric_limits<double>::quiet_NaN(), 0.2, 0.1};
        const auto d_nan = drv.VerifySpeculativeRow(logits_bad, order, 0.0, 1.0, kids, []() { return 0.1; });
        CHECK(d_nan.token == -1);
        CHECK_FALSE(d_nan.accepted);
    }

    // Production LlamaCppBackend::VerifyTreeDraftRow checks.
    LlamaCppBackend be;
    {
        std::array<double, 4> logits{0.1, 0.2, 4.0, 0.1};
        std::array<Token, 4> order{};
        const std::array<TreeDraftProposal, 2> kids{{{0, 0.5}, {3, 0.5}}};
        const auto d_rej = be.VerifyTreeDraftRow(logits, order, 0.0, 1.0, kids, nullptr);
        CHECK_FALSE(d_rej.accepted);
        CHECK(d_rej.token == 2);

        std::array<double, 4> logits_s{1.0, 1.5, 0.5, 0.2};
        const std::array<TreeDraftProposal, 2> kids_s{{{0, 0.5}, {1, 0.5}}};
        std::size_t idx = 0u;
        const std::array<double, 7> us{0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7};
        const auto d_st = be.VerifyTreeDraftRow(
            logits_s, order, 1.0, 1.0, kids_s, [&]() { return us[idx++ % us.size()]; });
        CHECK(d_st.token >= 0);
        CHECK(d_st.token < 4);

        // Guard rejection on out-of-range proposal token and >3 kids.
        const std::array<TreeDraftProposal, 1> bad_kid{{{9, 1.0}}};
        CHECK(be.VerifyTreeDraftRow(logits, order, 0.0, 1.0, bad_kid, nullptr).token == -1);
        const std::array<TreeDraftProposal, 4> too_many{{{0, 0.25}, {1, 0.25}, {2, 0.25}, {3, 0.25}}};
        CHECK(be.VerifyTreeDraftRow(logits, order, 0.0, 1.0, too_many, nullptr).token == -1);
    }
}
