// Wave-15Y CTest verification suite covering:
//   1) Additive prompt-injected tool posture on GET /v1/models data[].sonder:
//        - Default llamacpp (native_tools = false): server_prompt_injected_tools == true,
//          tool_calling_posture.mode == "server_prompt_injected", backend_native_tools == false,
//          structured_grammar == true, alongside configured_ctx / fitted_ctx.
//        - Native-tool llamacpp (native_tools = true): server_prompt_injected_tools == false,
//          tool_calling_posture.mode == "backend_native", backend_native_tools == true.
//        - Non-structured mock backend: structured_grammar == false,
//          server_prompt_injected_tools == true.
//   2) Closed schema invariance:
//        - Top-level GET /v1/models sonder metadata remains exact 3 keys.
//        - GET /v1/sonder/identity backend_identity remains exact 9 keys with zero paths.
//        - POST /v1/sonder/kv-prefix/inspect remains exact 11 keys under SONDER_WAVE15M.
//   3) Wired Wave-21 C++ AST orphans on ConcurrentSpecCostGate (brief referred to
//      it as ConcurrentSpecRegressionGuard):
//        - plain_ms_per_tok_ema(), spec_ms_per_tok_ema(), plain_samples(), spec_samples()
//        - wired via ConcurrentSpecCostGate::Snapshot() called in ObserveSpecStep()
//        across plain steps, speculative steps, regression cooldown trip, low-acceptance
//        backoff trip, reset/recovery, and SpecController / planner integration.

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

#include "sonder/backends/llamacpp/llamacpp_backend.h"
#include "sonder/inference/backend.hpp"
#include "sonder/inference/backends/llamacpp.hpp"
#include "sonder/inference/json.hpp"
#include "sonder/inference/server.hpp"
#include "spec_controller.hpp"
#include "speculation_transition.hpp"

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
                base / ("sonder-w15y-" + std::to_string(pid) + "-" +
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
    KvStr(hdr, "general.name", "wave15y synthetic llama");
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

    std::uint32_t rng = 1525u;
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

class NonStructuredMockBackend final : public si::Backend {
public:
    class Model final : public si::BackendModel {
    public:
        si::ModelDescriptor desc;
        Model() {
            desc.name = "mock-plain";
            desc.backend = "mock-plain";
            desc.context_length = 128u;
        }
        const si::ModelDescriptor& descriptor() const override { return desc; }
        si::Result<si::GenerateStats> generate(const si::GenerateRequest&,
                                               const si::CancellationToken&,
                                               const si::TokenCallback& on_token) override {
            si::TokenChunk chunk;
            chunk.text = "ok";
            chunk.index = 0u;
            if (on_token) (void)on_token(chunk);
            si::GenerateStats st;
            st.prompt_tokens = 1u;
            st.completion_tokens = 1u;
            st.chunks = 1u;
            st.token_counts_from_backend = true;
            st.stop_reason = si::StopReason::end_of_sequence;
            return st;
        }
    };

    std::shared_ptr<Model> model = std::make_shared<Model>();

    std::string name() const override { return "mock-plain"; }
    std::string description() const override { return "non-structured mock backend"; }
    si::BackendCapabilities capabilities() const override {
        return si::BackendCapabilities{}.add(si::Capability::streaming);
    }
    si::Result<std::string> probe() override { return std::string("mock-plain-1"); }
    si::Result<std::vector<si::ModelDescriptor>> list_models() override {
        return std::vector<si::ModelDescriptor>{model->descriptor()};
    }
    si::Result<std::shared_ptr<si::BackendModel>> load_model(const si::ModelLoadOptions&) override {
        return std::static_pointer_cast<si::BackendModel>(model);
    }
};

void CheckToolCallingPosture(const json::Object& s_ext,
                             bool expected_backend_native,
                             bool expected_structured_grammar) {
    const bool expected_server_prompt_injected = !expected_backend_native;
    const std::string expected_mode = expected_backend_native ? "backend_native" : "server_prompt_injected";

    REQUIRE(s_ext.find("tool_calling") != nullptr);
    CHECK(s_ext.find("tool_calling")->as_bool());
    REQUIRE(s_ext.find("prompt_injected_tools_ready") != nullptr);
    CHECK(s_ext.find("prompt_injected_tools_ready")->as_bool());
    REQUIRE(s_ext.find("server_prompt_injected_tools") != nullptr);
    CHECK(s_ext.find("server_prompt_injected_tools")->as_bool() == expected_server_prompt_injected);

    const auto* posture_v = s_ext.find("tool_calling_posture");
    REQUIRE((posture_v != nullptr && posture_v->is_object()));
    const json::Object& posture = posture_v->as_object();
    CHECK(posture.size() == 5u);
    REQUIRE(posture.find("mode") != nullptr);
    CHECK(posture.find("mode")->as_string() == expected_mode);
    REQUIRE(posture.find("native_tools") != nullptr);
    CHECK(posture.find("native_tools")->as_bool());
    REQUIRE(posture.find("backend_native_tools") != nullptr);
    CHECK(posture.find("backend_native_tools")->as_bool() == expected_backend_native);
    REQUIRE(posture.find("server_prompt_injected_tools") != nullptr);
    CHECK(posture.find("server_prompt_injected_tools")->as_bool() == expected_server_prompt_injected);
    REQUIRE(posture.find("structured_grammar") != nullptr);
    CHECK(posture.find("structured_grammar")->as_bool() == expected_structured_grammar);
}

}  // namespace

TEST_CASE("wave15y: GET /v1/models tool_calling_posture and closed schema invariance") {
    TempDir tmp;
    const auto gguf_path_fs = WriteSyntheticLlamaGguf(tmp, "llama_w15y.gguf");
    const std::string gguf_path = PathToUtf8(gguf_path_fs);
    const std::string served_id = gguf_path_fs.filename().string();

    // 1. Default llamacpp (native_tools = false): prompt-injected posture + structured grammar.
    {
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
        sopts.token = "w15y-secret-token";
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

        // Lazy GET /v1/models check.
        {
            const HttpReply models = HttpGet(port, "/v1/models", sopts.token);
            REQUIRE(models.status == 200);
            const auto m_doc = json::parse(models.body);
            REQUIRE(m_doc.ok());
            const json::Object& root = m_doc.value().as_object();
            const auto* meta_v = root.find("sonder");
            REQUIRE((meta_v != nullptr && meta_v->is_object()));
            CHECK(meta_v->as_object().size() == 3u);

            const auto& arr = root.find("data")->as_array();
            REQUIRE(arr.size() == 1u);
            const json::Object& s_ext = arr[0].find("sonder")->as_object();
            CHECK(s_ext.find("configured_ctx")->as_uint() == 64u);
            CHECK_FALSE(s_ext.find("resident")->as_bool());
            CheckToolCallingPosture(s_ext, /*expected_backend_native=*/false,
                                    /*expected_structured_grammar=*/true);
        }

        // Load model via 1-token completion, then verify resident GET /v1/models + closed schemas.
        {
            const std::string comp_req =
                "{\"model\":\"" + served_id + "\",\"prompt\":\"a\",\"max_tokens\":1}";
            const HttpReply cr = HttpPost(port, "/v1/completions", comp_req, sopts.token);
            REQUIRE_MESSAGE(cr.status == 200, cr.body);

            const auto rt = core->runtime_status();
            REQUIRE(rt.has_value());
            REQUIRE(rt->context.fitted_ctx.has_value());
            const std::uint64_t live_fitted = *rt->context.fitted_ctx;

            const HttpReply models = HttpGet(port, "/v1/models", sopts.token);
            REQUIRE(models.status == 200);
            const auto m_doc = json::parse(models.body);
            REQUIRE(m_doc.ok());
            const auto& arr = m_doc.value().as_object().find("data")->as_array();
            REQUIRE(arr.size() == 1u);
            const json::Object& s_ext = arr[0].find("sonder")->as_object();
            CHECK(s_ext.find("configured_ctx")->as_uint() == 64u);
            CHECK(s_ext.find("fitted_ctx")->as_uint() == live_fitted);
            CHECK(s_ext.find("resident")->as_bool());
            CheckToolCallingPosture(s_ext, /*expected_backend_native=*/false,
                                    /*expected_structured_grammar=*/true);

            // Closed 9-key backend_identity & zero filesystem paths.
            const HttpReply id_res = HttpGet(port, "/v1/sonder/identity", sopts.token);
            REQUIRE(id_res.status == 200);
            const auto id_doc = json::parse(id_res.body);
            REQUIRE(id_doc.ok());
            const json::Object& id_obj = id_doc.value().as_object();
            const auto* bi = id_obj.find("backend_identity");
            REQUIRE((bi != nullptr && bi->is_object()));
            CHECK(bi->as_object().size() == 9u);
            const std::string bi_dump = bi->dump();
            CHECK(bi_dump.find('/') == std::string::npos);
            CHECK(bi_dump.find('\\') == std::string::npos);
        }

#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
        // Closed 11-key POST /v1/sonder/kv-prefix/inspect receipt invariance.
        {
            const std::string p_hex(64u, '1');
            const std::string s_hex(64u, '2');
            const std::string cal_hex(64u, '3');
            const std::string pfx_hex(64u, '4');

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
            const std::vector<std::uint8_t> blob(64u, 0x3Cu);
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
            CHECK(ir_obj.find("schema")->as_string() == "sonder.inference.kv_prefix_inspect_receipt/1");
            REQUIRE(ir_obj.find("found") != nullptr);
            CHECK(ir_obj.find("found")->as_bool());
            CHECK(ir_obj.find("tool_calling") == nullptr);
            CHECK(ir_obj.find("prompt_injected_tools_ready") == nullptr);
            CHECK(ir_obj.find("server_prompt_injected_tools") == nullptr);
            CHECK(ir_obj.find("tool_calling_posture") == nullptr);
        }
#endif

        server.stop();
    }

    // 2. Native-tool llamacpp (native_tools = true -> Capability::tool_calling).
    {
        si::LlamaCppBackendOptions bopts;
        bopts.model_dirs = {PathToUtf8(tmp.path())};
        bopts.gpu_layers = 0;
        bopts.threads = 2;
        bopts.context_length = 64;
        bopts.batch_size = 16;
        bopts.ubatch_size = 16;
        bopts.use_mmap = false;
        bopts.native_tools = true;
        auto core = si::make_llamacpp_backend(bopts);
        REQUIRE(core != nullptr);
        REQUIRE(core->capabilities().has(si::Capability::tool_calling));

        srv::ServerOptions sopts;
        sopts.host = "127.0.0.1";
        sopts.port = 0;
        sopts.token = "w15y-native-token";
        sopts.backend.backend = "llamacpp";
        sopts.backend.model_dirs = {PathToUtf8(tmp.path())};
        sopts.backend_instance = core;
        sopts.models = {served_id};
        sopts.device = "cpu:0";
        sopts.lazy_models = true;

        srv::Server server(sopts);
        const auto st = server.start();
        REQUIRE_MESSAGE(st.ok(), st.message());

        const HttpReply models = HttpGet(server.port(), "/v1/models", sopts.token);
        REQUIRE(models.status == 200);
        const auto m_doc = json::parse(models.body);
        REQUIRE(m_doc.ok());
        const auto& arr = m_doc.value().as_object().find("data")->as_array();
        REQUIRE(arr.size() == 1u);
        const json::Object& s_ext = arr[0].find("sonder")->as_object();
        CheckToolCallingPosture(s_ext, /*expected_backend_native=*/true,
                                /*expected_structured_grammar=*/true);

        server.stop();
    }

    // 3. Non-structured mock backend (neither tool_calling nor structured_output).
    {
        auto mock = std::make_shared<NonStructuredMockBackend>();
        REQUIRE_FALSE(mock->capabilities().has(si::Capability::tool_calling));
        REQUIRE_FALSE(mock->capabilities().has(si::Capability::structured_output));

        srv::ServerOptions sopts;
        sopts.host = "127.0.0.1";
        sopts.port = 0;
        sopts.token = "w15y-mock-token";
        sopts.backend.backend = "mock-plain";
        sopts.backend_instance = mock;
        sopts.models = {"mock-plain"};
        sopts.device = "cpu:0";
        sopts.lazy_models = false;

        srv::Server server(sopts);
        const auto st = server.start();
        REQUIRE_MESSAGE(st.ok(), st.message());

        const HttpReply models = HttpGet(server.port(), "/v1/models", sopts.token);
        REQUIRE(models.status == 200);
        const auto m_doc = json::parse(models.body);
        REQUIRE(m_doc.ok());
        const auto& arr = m_doc.value().as_object().find("data")->as_array();
        REQUIRE(arr.size() == 1u);
        const json::Object& s_ext = arr[0].find("sonder")->as_object();
        CheckToolCallingPosture(s_ext, /*expected_backend_native=*/false,
                                /*expected_structured_grammar=*/false);

        server.stop();
    }
}

TEST_CASE("wave15y: ConcurrentSpecCostGate wired Wave-21 getters and controller integration") {
    ConcurrentSpecPolicy policy;
    policy.enabled = true;
    policy.max_concurrent_slots = 4u;
    policy.max_aggregate_draft_tokens = 16;
    policy.max_per_slot_draft_tokens = 8;
    policy.min_cost_samples = 2u;
    policy.verify_regression_ratio = 1.05;
    policy.min_acceptance_floor = 0.25;
    policy.low_acceptance_streak_limit = 2u;
    policy.regression_cooldown_steps = 4u;

    ConcurrentSpecCostGate gate;
    CHECK(gate.plain_samples() == 0u);
    CHECK(gate.spec_samples() == 0u);
    CHECK(gate.plain_ms_per_tok_ema() == 0.0);
    CHECK(gate.spec_ms_per_tok_ema() == 0.0);
    CHECK_FALSE(gate.IsRegressed());
    {
        const ConcurrentSpecCostSnapshot s0 = gate.Snapshot();
        CHECK(s0.plain_samples == 0u);
        CHECK(s0.spec_samples == 0u);
        CHECK(s0.plain_ms_per_tok_ema == 0.0);
        CHECK(s0.spec_ms_per_tok_ema == 0.0);
        CHECK(s0.cooldown_remaining == 0u);
        CHECK(s0.regression_trips == 0u);
        CHECK_FALSE(s0.regressed);
    }

    // Non-finite and non-positive inputs are ignored without corrupting EMAs or sample counts.
    gate.ObservePlainStep(std::numeric_limits<double>::quiet_NaN(), 4u);
    gate.ObservePlainStep(std::numeric_limits<double>::infinity(), 4u);
    gate.ObservePlainStep(-5.0, 4u);
    gate.ObservePlainStep(10.0, 0u);
    CHECK(gate.plain_samples() == 0u);
    CHECK(gate.plain_ms_per_tok_ema() == 0.0);

    // Record plain decode steps (EMA alpha = 0.25).
    gate.ObservePlainStep(20.0, 2u);  // 10.0 ms/tok
    CHECK(gate.plain_samples() == 1u);
    CHECK(gate.plain_ms_per_tok_ema() == doctest::Approx(10.0));

    gate.ObservePlainStep(24.0, 2u);  // 12.0 ms/tok -> EMA = 0.75 * 10 + 0.25 * 12 = 10.5
    CHECK(gate.plain_samples() == 2u);
    CHECK(gate.plain_ms_per_tok_ema() == doctest::Approx(10.5));

    // Ignore non-finite speculative step timing while preserving accepted/drafted handling.
    CHECK_FALSE(gate.ObserveSpecStep(std::numeric_limits<double>::quiet_NaN(), 4u, 4u, 4u, policy));
    CHECK(gate.spec_samples() == 0u);
    CHECK(gate.spec_ms_per_tok_ema() == 0.0);

    // Record healthy speculative steps (faster than plain baseline).
    CHECK_FALSE(gate.ObserveSpecStep(32.0, 4u, 4u, 3u, policy));  // 8.0 ms/tok
    CHECK(gate.spec_samples() == 1u);
    CHECK(gate.spec_ms_per_tok_ema() == doctest::Approx(8.0));
    CHECK_FALSE(gate.ObserveSpecStep(36.0, 4u, 4u, 3u, policy));  // 9.0 ms/tok -> EMA = 8.25
    CHECK(gate.spec_samples() == 2u);
    CHECK(gate.spec_ms_per_tok_ema() == doctest::Approx(8.25));
    CHECK_FALSE(gate.IsRegressed());

    const ConcurrentSpecCostSnapshot healthy = gate.Snapshot();
    CHECK(healthy.plain_samples == gate.plain_samples());
    CHECK(healthy.spec_samples == gate.spec_samples());
    CHECK(healthy.plain_ms_per_tok_ema == doctest::Approx(gate.plain_ms_per_tok_ema()));
    CHECK(healthy.spec_ms_per_tok_ema == doctest::Approx(gate.spec_ms_per_tok_ema()));
    CHECK_FALSE(healthy.regressed);

    // Verify planner allows concurrent speculation while healthy.
    std::vector<ConcurrentSpecSlotInput> slots(2u);
    for (std::size_t i = 0; i < slots.size(); ++i) {
        slots[i].slot_index = i;
        slots[i].seq_id = static_cast<std::int32_t>(i);
        slots[i].base_pos = 16;
        slots[i].eligible_for_spec = true;
        slots[i].max_draft_for_slot = 4;
        slots[i].proposed_draft_count = 4u;
    }
    std::size_t rr_cursor = 0u;
    const ConcurrentSpecBatchPlan ok_plan = PlanConcurrentLinearSpeculation(
        slots, policy, /*step_token_budget=*/32, /*step_output_budget=*/16,
        /*per_seq_output_budget=*/8, si::ModelArchitecture::attention_only,
        /*hybrid_rs_cap=*/0, gate.IsRegressed(), rr_cursor);
    CHECK(ok_plan.use_concurrent_spec);
    CHECK(ok_plan.fallback_reason == ConcurrentSpecFallbackReason::kNone);

    // Trip cost-regression cooldown via ObserveSpecStep() calling Snapshot() -> 4 getters.
    CHECK(gate.ObserveSpecStep(60.0, 2u, 4u, 3u, policy));  // 30.0 ms/tok -> EMA = 13.6875 > 10.5 * 1.05
    CHECK(gate.spec_samples() == 3u);
    CHECK(gate.spec_ms_per_tok_ema() == doctest::Approx(13.6875));
    CHECK(gate.IsRegressed());
    CHECK(gate.regression_trips() == 1u);
    CHECK(gate.cooldown_remaining() == 4u);

    const ConcurrentSpecCostSnapshot tripped = gate.Snapshot();
    CHECK(tripped.regressed);
    CHECK(tripped.regression_trips == 1u);
    CHECK(tripped.cooldown_remaining == 4u);
    CHECK(tripped.plain_samples == 2u);
    CHECK(tripped.spec_samples == 3u);
    CHECK(tripped.plain_ms_per_tok_ema == doctest::Approx(10.5));
    CHECK(tripped.spec_ms_per_tok_ema == doctest::Approx(13.6875));

    // Planner falls back immediately when regressed.
    const ConcurrentSpecBatchPlan regressed_plan = PlanConcurrentLinearSpeculation(
        slots, policy, /*step_token_budget=*/32, /*step_output_budget=*/16,
        /*per_seq_output_budget=*/8, si::ModelArchitecture::attention_only,
        /*hybrid_rs_cap=*/0, gate.IsRegressed(), rr_cursor);
    CHECK_FALSE(regressed_plan.use_concurrent_spec);
    CHECK(regressed_plan.fallback_reason == ConcurrentSpecFallbackReason::kVerifyCostRegressed);

    // Drain cooldown with plain steps; EMAs and sample counts remain tracked.
    for (int i = 0; i < 4; ++i) {
        gate.NotePlainStepInCooldown();
    }
    CHECK_FALSE(gate.IsRegressed());
    CHECK(gate.cooldown_remaining() == 0u);
    CHECK(gate.plain_samples() == 2u);
    CHECK(gate.spec_samples() == 3u);

    // Fast speculative steps with low acceptance trigger streak backoff (4 -> 8).
    CHECK_FALSE(gate.ObserveSpecStep(2.0, 2u, 4u, 0u, policy));  // EMA = 0.75 * 13.6875 + 0.25 * 1.0 = 10.515625
    CHECK(gate.spec_samples() == 4u);
    CHECK(gate.ObserveSpecStep(2.0, 2u, 4u, 0u, policy));  // streak 2 -> trips cooldown = 8
    CHECK(gate.IsRegressed());
    CHECK(gate.regression_trips() == 2u);
    CHECK(gate.cooldown_remaining() == 8u);
    CHECK(gate.spec_samples() == 5u);
    CHECK(std::isfinite(gate.spec_ms_per_tok_ema()));
    CHECK(gate.spec_ms_per_tok_ema() < gate.plain_ms_per_tok_ema());

    // Controller integration: AdviseSpecSlots + SpecController decision + FinishSpecRequest.
    SpecControllerConfig ccfg;
    ccfg.base.mode = SpecStrategy::kSuffix;
    ccfg.base.n_max = 4;
    ccfg.max_spec_slots = policy.max_concurrent_slots;
    REQUIRE(ccfg.Validate().empty());
    const SpecSlotAdvice advice = AdviseSpecSlots(6u, ccfg.base.n_max, 32u, ccfg.max_spec_slots);
    CHECK(advice.n_parallel == policy.max_concurrent_slots);
    CHECK(advice.reduced_slots);

    SpecController controller(ccfg, []() { return static_cast<std::int64_t>(1'000); });
    SpecRequestContext rctx;
    rctx.route = "wave15y-route";
    rctx.task = SpecTaskClass::kCode;
    rctx.caps.architecture = si::ModelArchitecture::attention_only;
    const SpecDecision dec = controller.Decide(rctx);
    CHECK(dec.mode == SpecStrategy::kSuffix);
    CHECK(dec.n_max == 4);
    const SlotSpecCapability cap = BuildSlotSpecCapability(dec, rctx.caps, /*suffix_available=*/true);
    CHECK(cap.configured_mode == SlotSpecMode::kSuffix);
    CHECK(cap.configured_draft_max == 4);
    FinishSpecRequest(controller, dec, rctx.route, rctx.task, 8, 6, /*failed_or_cancelled=*/false);
    const SpecRouteStats stats = controller.Stats(rctx.route, rctx.task, dec.mode);
    CHECK(stats.total_drafted == 8u);
    CHECK(stats.total_accepted == 6u);

    // Reset clears all 4 Wave-21 getters and Snapshot() cleanly back to zero.
    gate.Reset();
    CHECK(gate.plain_samples() == 0u);
    CHECK(gate.spec_samples() == 0u);
    CHECK(gate.plain_ms_per_tok_ema() == 0.0);
    CHECK(gate.spec_ms_per_tok_ema() == 0.0);
    CHECK(gate.cooldown_remaining() == 0u);
    CHECK(gate.regression_trips() == 0u);
    CHECK_FALSE(gate.IsRegressed());
    const ConcurrentSpecCostSnapshot after_reset = gate.Snapshot();
    CHECK(after_reset.plain_samples == 0u);
    CHECK(after_reset.spec_samples == 0u);
    CHECK(after_reset.plain_ms_per_tok_ema == 0.0);
    CHECK(after_reset.spec_ms_per_tok_ema == 0.0);
    CHECK_FALSE(after_reset.regressed);
}
