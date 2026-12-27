// Wave-15W CTest verification suite covering:
//   1) Deliverable A: CplmDiagnostics::resident_payload_bytes, saturating
//      AggregateModelBackendStats aggregation (alongside max_pointer_key_bytes),
//      LlamaCppBackend::GetCplmDiagnostics(), and /v1/sonder/health JSON parity.
//   2) Deliverable B: Coupled-scale Q4_0 CPU MoE SwiGLU direct execution &
//      reference FP32 SwiGLU parity, live execution-counter accounting across
//      repeated Generate calls, AggregateModelBackendStats aggregation, and
//      loopback HTTP GET /v1/sonder/health + closed 11-key
//      POST /v1/sonder/kv-prefix/inspect parity.
//   3) Deliverable C: All 4 wired Wave-19 C++ AST orphans:
//        - CplmSession::current_doc_id
//        - DeclarationSymbolRing::entry_at
//        - PrefixCoalescer::FollowersOf (non-noexcept OnProducerProgress path;
//          SuggestedProducerPublishBoundary remains noexcept)
//        - ToolGrammarPreflightError::has_error (in error/result to_status())

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <type_traits>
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
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include "cplm_sidecar.hpp"
#include "ggml.h"
#include "prefix_coalescer.hpp"
#include "routed_moe_swiglu.hpp"
#include "sonder/backends/llamacpp/llamacpp_backend.h"
#include "sonder/inference/backend.hpp"
#include "sonder/inference/backends/llamacpp.hpp"
#include "sonder/inference/json.hpp"
#include "sonder/inference/server.hpp"
#include "tool_grammar_preflight.hpp"

namespace {

using namespace sonder::backends::llamacpp;
namespace si = sonder::inference;
namespace sid = sonder::inference::llamacpp_detail;
namespace srv = sonder::inference::server;
namespace json = sonder::inference::json;

static_assert(noexcept(std::declval<const PrefixCoalescer&>().SuggestedProducerPublishBoundary(0u)));
static_assert(noexcept(std::declval<const LlamaCppBackend&>().GetCplmDiagnostics()));
static_assert(noexcept(std::declval<const CplmSession&>().current_doc_id()));
static_assert(noexcept(std::declval<const DeclarationSymbolRing&>().entry_at(0u)));
static_assert(noexcept(std::declval<const sid::ToolGrammarPreflightError&>().has_error()));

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
                base / ("sonder-w15w-" + std::to_string(pid) + "-" +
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
    std::uint32_t ggml_type;  // 0 = F32, 2 = Q4_0
};

std::filesystem::path WriteSyntheticGlm4MoeGguf(const TempDir& dir, const std::string& filename,
                                                bool mark_had32_metadata, std::uint64_t hidden = 128u,
                                                std::uint32_t seed = 1523u) {
    constexpr std::uint64_t kAlign = 32u;
    constexpr std::uint64_t kDim = 2048u;
    constexpr std::uint64_t kVocab = 320u;
    constexpr std::uint64_t kExperts = 4u;

    std::vector<std::string> tokens;
    std::vector<std::int32_t> types;
    tokens.reserve(kVocab);
    types.reserve(kVocab);
    tokens.emplace_back("<unk>"); types.push_back(2);
    tokens.emplace_back("<s>");   types.push_back(3);
    tokens.emplace_back("</s>");  types.push_back(3);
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

    std::vector<TensorSpec> tensors = {
        {"token_embd.weight", {kDim, kVocab}, 2u},
        {"output_norm.weight", {kDim}, 0u},
        {"output.weight", {kDim, kVocab}, 2u},
        {"blk.0.attn_norm.weight", {kDim}, 0u},
        {"blk.0.attn_q.weight", {kDim, kDim}, 2u},
        {"blk.0.attn_k.weight", {kDim, 512u}, 2u},
        {"blk.0.attn_v.weight", {kDim, 512u}, 2u},
        {"blk.0.attn_output.weight", {kDim, kDim}, 2u},
        {"blk.0.post_attention_norm.weight", {kDim}, 0u},
        {"blk.0.ffn_gate_inp.weight", {kDim, kExperts}, 0u},
        {"blk.0.exp_probs_b.bias", {kExperts}, 0u},
        {"blk.0.ffn_gate_exps.weight", {kDim, hidden, kExperts}, 2u},
        {"blk.0.ffn_down_exps.weight", {hidden, kDim, kExperts}, 2u},
        {"blk.0.ffn_up_exps.weight", {kDim, hidden, kExperts}, 2u},
        {"blk.0.ffn_gate_shexp.weight", {kDim, hidden}, 2u},
        {"blk.0.ffn_down_shexp.weight", {hidden, kDim}, 2u},
        {"blk.0.ffn_up_shexp.weight", {kDim, hidden}, 2u},
    };

    const std::uint64_t kv_count = mark_had32_metadata ? 35u : 34u;
    std::vector<std::uint8_t> hdr;
    hdr.reserve(16384);
    hdr.push_back('G'); hdr.push_back('G'); hdr.push_back('U'); hdr.push_back('F');
    PushU32(hdr, 3u);
    PushU64(hdr, static_cast<std::uint64_t>(tensors.size()));
    PushU64(hdr, kv_count);

    KvStr(hdr, "general.architecture", "glm4moe");
    KvStr(hdr, "general.name", "wave15w synthetic glm4moe");
    KvU32(hdr, "general.alignment", static_cast<std::uint32_t>(kAlign));
    KvU32(hdr, "general.file_type", 2u);
    KvU32(hdr, "general.quantization_version", 2u);
    KvU32(hdr, "glm4moe.context_length", 256u);
    KvU32(hdr, "glm4moe.embedding_length", static_cast<std::uint32_t>(kDim));
    KvU32(hdr, "glm4moe.block_count", 1u);
    KvU32(hdr, "glm4moe.feed_forward_length", static_cast<std::uint32_t>(hidden * 2u));
    KvU32(hdr, "glm4moe.expert_feed_forward_length", static_cast<std::uint32_t>(hidden));
    KvU32(hdr, "glm4moe.attention.head_count", 16u);
    KvU32(hdr, "glm4moe.attention.head_count_kv", 4u);
    KvU32(hdr, "glm4moe.attention.key_length", 128u);
    KvU32(hdr, "glm4moe.attention.value_length", 128u);
    KvF32(hdr, "glm4moe.attention.layer_norm_rms_epsilon", 1.0e-5F);
    KvU32(hdr, "glm4moe.rope.dimension_count", 128u);
    KvF32(hdr, "glm4moe.rope.freq_base", 10000.0F);
    KvU32(hdr, "glm4moe.expert_count", static_cast<std::uint32_t>(kExperts));
    KvU32(hdr, "glm4moe.expert_used_count", 2u);
    KvU32(hdr, "glm4moe.expert_shared_count", 1u);
    KvU32(hdr, "glm4moe.leading_dense_block_count", 0u);
    KvBool(hdr, "glm4moe.expert_weights_norm", true);
    KvF32(hdr, "glm4moe.expert_weights_scale", 1.0F);
    KvU32(hdr, "glm4moe.expert_gating_func", 1u);
    if (mark_had32_metadata) {
        KvBool(hdr, "sonder.moe.down_had32", true);
    }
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

    auto align_up = [](std::uint64_t x) -> std::uint64_t {
        return (x + kAlign - 1u) / kAlign * kAlign;
    };

    std::uint64_t offset = 0u;
    for (const auto& t : tensors) {
        PushStr(hdr, t.name);
        PushU32(hdr, static_cast<std::uint32_t>(t.shape.size()));
        for (std::uint64_t d : t.shape) PushU64(hdr, d);
        PushU32(hdr, t.ggml_type);
        PushU64(hdr, offset);
        std::uint64_t elems = 1u;
        for (std::uint64_t d : t.shape) elems *= d;
        const std::uint64_t nbytes = (t.ggml_type == 0u) ? elems * 4u : (elems / 32u) * 18u;
        offset = align_up(offset + nbytes);
    }
    while (hdr.size() % kAlign != 0u) hdr.push_back(0u);

    const std::filesystem::path path = dir.file(filename);
    std::ofstream out(path, std::ios::binary);
    REQUIRE(out.good());
    out.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));

    std::uint32_t rng = seed;
    auto next_u32 = [&]() -> std::uint32_t {
        rng = rng * 1664525u + 1013904223u;
        return rng;
    };
    auto next_f32 = [&](float scale) -> float {
        const float u = static_cast<float>(next_u32() & 0xFFFFu) / 32768.0F - 1.0F;
        return u * scale;
    };

    std::vector<std::uint8_t> buf;
    for (const auto& t : tensors) {
        std::uint64_t elems = 1u;
        for (std::uint64_t d : t.shape) elems *= d;
        const std::uint64_t nbytes = (t.ggml_type == 0u) ? elems * 4u : (elems / 32u) * 18u;
        const std::uint64_t padded = align_up(nbytes);
        buf.assign(static_cast<std::size_t>(padded), 0u);
        if (t.name.find("norm") != std::string::npos) {
            for (std::uint64_t i = 0; i < elems; ++i) {
                const float v = 1.0F;
                std::memcpy(buf.data() + i * 4u, &v, 4u);
            }
        } else if (t.name.find("bias") != std::string::npos) {
            // Keep zero bias for CPU MoE eligibility.
        } else if (t.ggml_type == 0u) {
            for (std::uint64_t i = 0; i < elems; ++i) {
                const float v = next_f32(0.05F);
                std::memcpy(buf.data() + i * 4u, &v, 4u);
            }
        } else {
            const std::uint64_t nblk = elems / 32u;
            for (std::uint64_t b = 0; b < nblk; ++b) {
                const std::uint16_t d16 = ggml_fp32_to_fp16(0.015F + 0.005F * static_cast<float>(next_u32() & 7u));
                std::memcpy(buf.data() + b * 18u, &d16, 2u);
                for (std::uint64_t j = 0; j < 16u; ++j) {
                    const auto lo = static_cast<std::uint8_t>((next_u32() % 13u) + 1u);
                    const auto hi = static_cast<std::uint8_t>((next_u32() % 13u) + 1u);
                    buf[b * 18u + 2u + j] = static_cast<std::uint8_t>(lo | (hi << 4u));
                }
            }
        }
        out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    }
    REQUIRE(out.good());
    return path;
}

std::vector<float> MakeRandVec(std::size_t n, std::mt19937& rng, float scale = 0.25F) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

CplmHead BuildSynthCplmHead(std::size_t dc, std::size_t d, std::size_t v,
                            bool ind, std::uint32_t seed, bool with_lex = false) {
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

TEST_CASE("wave15w: coupled-scale Q4_0 CPU MoE SwiGLU parity, execution counters, and aggregation") {
    // 1. Direct synthetic block-32 Q4_0 gate/up/down execution vs FP32/FP64 reference SwiGLU.
    constexpr int D = 64;
    constexpr int H = 64;
    constexpr int E = 4;
    constexpr int M = 4;

    std::mt19937 rng(1523u);
    std::normal_distribution<float> nd(0.0F, 0.15F);
    std::vector<std::vector<float>> gates(E), ups(E), downs(E);
    std::vector<const float*> gate_ptrs(E), up_ptrs(E), down_ptrs(E);
    for (int e = 0; e < E; ++e) {
        const auto ei = static_cast<std::size_t>(e);
        gates[ei].resize(static_cast<std::size_t>(H * D));
        ups[ei].resize(static_cast<std::size_t>(H * D));
        downs[ei].resize(static_cast<std::size_t>(D * H));
        for (float& v : gates[ei]) v = nd(rng);
        for (float& v : ups[ei]) v = nd(rng);
        for (float& v : downs[ei]) v = nd(rng);
        gate_ptrs[ei] = gates[ei].data();
        up_ptrs[ei] = ups[ei].data();
        down_ptrs[ei] = downs[ei].data();
    }

    std::vector<float> calib_x(static_cast<std::size_t>(kRoutedMoeCal * D));
    for (float& v : calib_x) v = nd(rng) * 3.0F;
    std::vector<float> route_sq(static_cast<std::size_t>(E * kRoutedMoeCal), 0.0F);
    for (int t = 0; t < kRoutedMoeCal; ++t) {
        route_sq[static_cast<std::size_t>(t)] = 1.0F;
        route_sq[static_cast<std::size_t>((1 + (t % 3)) * kRoutedMoeCal + t)] = 0.64F;
        route_sq[static_cast<std::size_t>((1 + ((t + 1) % 3)) * kRoutedMoeCal + t)] = 0.36F;
    }

    RoutedMoeLayerPacked layer_b3;
    std::string err;
    REQUIRE_MESSAGE(PackRoutedMoeLayerRtn(D, H, E, gate_ptrs, up_ptrs, down_ptrs, layer_b3, &err, true), err);
    RoutedMoeFitResult fit{};
    REQUIRE_MESSAGE(FitRoutedMoeLayerCoupledScales(layer_b3, gate_ptrs, up_ptrs, calib_x.data(),
                                                   route_sq.data(), fit, &err, true), err);
    CHECK(fit.changed > 0);
    CHECK(fit.after <= fit.before);

    std::vector<float> x_eval(static_cast<std::size_t>(M * D));
    for (float& v : x_eval) v = nd(rng) * 3.0F;
    std::vector<RoutedMoeTokenRoute> routes(M);
    for (int t = 0; t < M; ++t) {
        const auto ti = static_cast<std::size_t>(t);
        routes[ti].shared_weight = 1.0F;
        routes[ti].routed_ids = {1 + (t % 3), 1 + ((t + 1) % 3)};
        routes[ti].routed_weights = {0.6F, 0.4F};
    }

    RoutedMoeWorkspace ws;
    std::vector<float> y_avx(static_cast<std::size_t>(M * D), 0.0F);
    std::vector<float> y_sca(static_cast<std::size_t>(M * D), 0.0F);
    REQUIRE_MESSAGE(EvaluateRoutedMoeLayerFused(layer_b3, x_eval.data(), routes, ws, y_avx.data(), nullptr, 1, &err, true), err);
    REQUIRE_MESSAGE(EvaluateRoutedMoeLayerFused(layer_b3, x_eval.data(), routes, ws, y_sca.data(), nullptr, 1, &err, false), err);
    CHECK(std::memcmp(y_avx.data(), y_sca.data(), y_avx.size() * sizeof(float)) == 0);

    // Compare against unquantized FP64 SwiGLU reference.
    auto eval_expert_ref = [&](int e, const float* x, std::vector<double>& y_acc, double w_route) {
        const auto ei = static_cast<std::size_t>(e);
        std::vector<double> h(static_cast<std::size_t>(H), 0.0);
        for (int r = 0; r < H; ++r) {
            double g = 0.0;
            double u = 0.0;
            for (int c = 0; c < D; ++c) {
                const double xv = static_cast<double>(x[c]);
                g += static_cast<double>(gates[ei][static_cast<std::size_t>(r * D + c)]) * xv;
                u += static_cast<double>(ups[ei][static_cast<std::size_t>(r * D + c)]) * xv;
            }
            h[static_cast<std::size_t>(r)] = (g / (1.0 + std::exp(-g))) * u;
        }
        for (int d = 0; d < D; ++d) {
            double acc = 0.0;
            for (int r = 0; r < H; ++r) {
                acc += static_cast<double>(downs[ei][static_cast<std::size_t>(d * H + r)]) *
                       h[static_cast<std::size_t>(r)];
            }
            y_acc[static_cast<std::size_t>(d)] += w_route * acc;
        }
    };

    double dot = 0.0;
    double norm_q = 0.0;
    double norm_ref = 0.0;
    for (int t = 0; t < M; ++t) {
        std::vector<double> ref(static_cast<std::size_t>(D), 0.0);
        const float* xt = x_eval.data() + static_cast<std::size_t>(t * D);
        eval_expert_ref(0, xt, ref, static_cast<double>(routes[static_cast<std::size_t>(t)].shared_weight));
        for (std::size_t i = 0u; i < routes[static_cast<std::size_t>(t)].routed_ids.size(); ++i) {
            eval_expert_ref(routes[static_cast<std::size_t>(t)].routed_ids[i], xt, ref,
                            static_cast<double>(routes[static_cast<std::size_t>(t)].routed_weights[i]));
        }
        for (int d = 0; d < D; ++d) {
            const double qv = static_cast<double>(y_avx[static_cast<std::size_t>(t * D + d)]);
            const double rv = ref[static_cast<std::size_t>(d)];
            CHECK(std::isfinite(qv));
            dot += qv * rv;
            norm_q += qv * qv;
            norm_ref += rv * rv;
        }
    }
    const double cosine = dot / std::sqrt(norm_q * norm_ref);
    INFO("coupled-scale Q4_0 MoE SwiGLU vs FP64 ref cosine=" << cosine);
    CHECK(cosine > 0.90);

    // 2. Live LlamaCppBackend counter accounting on synthetic glm4moe GGUF.
    if (HasRoutedMoeAvx2Support()) {
        TempDir tmp;
        const auto gguf = WriteSyntheticGlm4MoeGguf(tmp, "glm4moe_w15w_ctr.gguf", /*mark_had32_metadata=*/true);

        LlamaCppBackend be;
        LoadOptions opts;
        opts.model_path = PathToUtf8(gguf);
        opts.n_ctx = 64;
        opts.n_batch = 16;
        opts.n_ubatch = 16;
        opts.n_threads = 2;
        opts.n_gpu_layers = 0;
        opts.use_mmap = false;
        opts.enable_fused_q4_cpu_moe_swiglu = true;
        opts.cpu_moe_down_encoding = CpuMoeDownEncoding::kAuto;
        REQUIRE(be.Load(opts).ok());

        const auto d0 = be.GetFusedQ4CpuMoeDiagnostics();
        CHECK(d0.requested);
        CHECK(d0.effective);
        CHECK(d0.executed == 0u);
        CHECK(d0.down_had32);
        CHECK(d0.down_encoding == "already_had32_rotated");
        CHECK(d0.resident_bytes > 0u);
        CHECK(d0.fallback_reason.empty());

        GenerateRequest req;
        req.prompt = {1, 5, 6, 7};
        req.max_new_tokens = 2;
        req.sampling.temperature = 0.0F;

        REQUIRE(be.Generate(req, {}).status.ok());
        const auto d1 = be.GetFusedQ4CpuMoeDiagnostics();
        CHECK(d1.effective);
        CHECK(d1.executed > 0u);
        CHECK(d1.resident_bytes == d0.resident_bytes);

        REQUIRE(be.Generate(req, {}).status.ok());
        const auto d2 = be.GetFusedQ4CpuMoeDiagnostics();
        CHECK(d2.executed > d1.executed);
        CHECK(d2.down_had32);
        CHECK(d2.down_encoding == "already_had32_rotated");
        CHECK(d2.resident_bytes == d0.resident_bytes);
        CHECK(d2.fallback_reason.empty());
    }

    // 3. Multi-model AggregateModelBackendStats order-independence and saturation.
    ModelBackendStatsSnapshot s_a{};
    s_a.fused_q4_moe.requested = true;
    s_a.fused_q4_moe.effective = true;
    s_a.fused_q4_moe.executed = 7u;
    s_a.fused_q4_moe.resident_bytes = 4096u;
    s_a.fused_q4_moe.down_had32 = true;
    s_a.fused_q4_moe.down_encoding = "b5_had32";
    s_a.cplm.max_pointer_key_bytes = 288u;
    s_a.cplm.resident_payload_bytes = 1024u;

    ModelBackendStatsSnapshot s_b{};
    s_b.fused_q4_moe.requested = false;
    s_b.fused_q4_moe.effective = false;
    s_b.fused_q4_moe.executed = 11u;
    s_b.fused_q4_moe.resident_bytes = 8192u;
    s_b.cplm.max_pointer_key_bytes = 2048u;
    s_b.cplm.resident_payload_bytes = 3072u;

    const std::array<ModelBackendStatsSnapshot, 2> ab{s_a, s_b};
    const std::array<ModelBackendStatsSnapshot, 2> ba{s_b, s_a};
    const auto agg_ab = AggregateModelBackendStats(ab);
    const auto agg_ba = AggregateModelBackendStats(ba);
    CHECK(agg_ab.fused_q4_moe.executed == 18u);
    CHECK(agg_ba.fused_q4_moe.executed == 18u);
    CHECK(agg_ab.fused_q4_moe.resident_bytes == 12288u);
    CHECK(agg_ba.fused_q4_moe.resident_bytes == 12288u);
    CHECK(agg_ab.cplm.max_pointer_key_bytes == 2048u);
    CHECK(agg_ba.cplm.max_pointer_key_bytes == 2048u);
    CHECK(agg_ab.cplm.resident_payload_bytes == 4096u);
    CHECK(agg_ba.cplm.resident_payload_bytes == 4096u);

    ModelBackendStatsSnapshot s_hi{};
    s_hi.cplm.resident_payload_bytes = std::numeric_limits<std::uint64_t>::max() - 10u;
    ModelBackendStatsSnapshot s_add{};
    s_add.cplm.resident_payload_bytes = 100u;
    const std::array<ModelBackendStatsSnapshot, 2> sat_ab{s_hi, s_add};
    const std::array<ModelBackendStatsSnapshot, 2> sat_ba{s_add, s_hi};
    CHECK(AggregateModelBackendStats(sat_ab).cplm.resident_payload_bytes ==
          std::numeric_limits<std::uint64_t>::max());
    CHECK(AggregateModelBackendStats(sat_ba).cplm.resident_payload_bytes ==
          std::numeric_limits<std::uint64_t>::max());
}

TEST_CASE("wave15w: wired Wave-19 C++ AST orphans (current_doc_id, entry_at, FollowersOf, has_error)") {
    // 1. CplmSession::current_doc_id wired into CplmSession::Append.
    const CplmHead head = BuildSynthCplmHead(/*dc=*/16u, /*d=*/32u, /*v=*/24u, /*ind=*/false, /*seed=*/19u);
    CplmSession sess;
    sess.Init(&head);
    CHECK(sess.current_doc_id() == 0);
    std::mt19937 rng(7u);
    const std::vector<float> h = MakeRandVec(32u, rng, 0.2F);
    std::string err;
    REQUIRE_MESSAGE(sess.Append(head, h.data(), /*token_id=*/4, nullptr, nullptr, &err), err);
    CHECK(sess.current_doc_id() == 1);
    REQUIRE_MESSAGE(sess.Append(head, h.data(), /*token_id=*/5, nullptr, nullptr, &err), err);
    CHECK(sess.current_doc_id() == 1);
    REQUIRE_MESSAGE(sess.Append(head, h.data(), /*token_id=*/1 /*BOS*/, nullptr, nullptr, &err), err);
    CHECK(sess.current_doc_id() == 2);
    sess.Truncate(2u);
    CHECK(sess.current_doc_id() == 1);
    sess.Reset();
    CHECK(sess.current_doc_id() == 0);

    // 2. DeclarationSymbolRing::entry_at wired into DeclarationSymbolRing::Query.
    DeclarationRingConfig dcfg{};
    dcfg.file_sep_id = 15;
    dcfg.clear_ids = {1};
    dcfg.max_chain = 4;
    dcfg.max_entries = 64;
    DeclarationSymbolRing ring;
    ring.Configure(dcfg);
    // Push 70 distinct declarations so head_ wraps past kMaxEntries (64).
    for (int i = 0; i < 70; ++i) {
        ring.Consume(/*token_id=*/20, /*is_keyword_token=*/true);
        ring.Consume(/*token_id=*/100 + i, /*is_keyword_token=*/false);
        ring.Consume(/*token_id=*/200 + i, /*is_keyword_token=*/false);
        ring.Boundary();
    }
    REQUIRE(ring.entry_count() == DeclarationSymbolRing::kMaxEntries);
    CHECK(ring.entry_at(0u).pieces[0] == 106);
    CHECK(ring.entry_at(0u).pieces[1] == 206);
    CHECK(ring.entry_at(ring.entry_count() - 1u).pieces[0] == 169);
    CHECK(ring.entry_at(ring.entry_count() - 1u).pieces[1] == 269);
    const DeclarationRingQuery q_evicted = ring.Query(100);
    CHECK_FALSE(q_evicted.decl_cue_hit);
    const DeclarationRingQuery q_live = ring.Query(169);
    CHECK(q_live.decl_cue_hit);
    CHECK(q_live.top_token_id == 269);

    // 3. PrefixCoalescer::FollowersOf wired into non-noexcept OnProducerProgress.
    PrefixCoalescerConfig ccfg{};
    ccfg.enabled = true;
    ccfg.architecture = si::ModelArchitecture::attention_only;
    ccfg.min_coalesce_prefix_tokens = 4u;
    ccfg.max_followers_per_producer = 4u;
    ccfg.max_coalesce_wait_ms = 5000u;
    PrefixCoalescer coalescer(ccfg);

    const std::vector<Token> prod_toks{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    const std::vector<Token> fol_short{1, 2, 3, 4, 5, 98};         // shared = 5
    const std::vector<Token> fol_long{1, 2, 3, 4, 5, 6, 7, 8, 99}; // shared = 8

    CHECK(coalescer.OnAdmit(0u, prod_toks, 0u, 0u, "sc").role == CoalesceRole::kIndependent);
    CHECK(coalescer.FollowersOf(0u).empty());
    CHECK(coalescer.OnAdmit(1u, fol_short, 0u, 1u, "sc").role == CoalesceRole::kHeldFollower);
    CHECK(coalescer.OnAdmit(2u, fol_long, 0u, 2u, "sc").role == CoalesceRole::kHeldFollower);
    CHECK(coalescer.FollowersOf(0u) == std::vector<std::size_t>({1u, 2u}));

    const auto released_mid = coalescer.OnProducerProgress(0u, 6u);
    REQUIRE(released_mid.size() == 1u);
    CHECK(released_mid[0].follower_slot == 1u);
    CHECK(released_mid[0].clone_prefix_len == 5u);
    CHECK(coalescer.FollowersOf(0u) == std::vector<std::size_t>({2u}));

    const auto released_end = coalescer.OnProducerProgress(0u, prod_toks.size());
    REQUIRE(released_end.size() == 1u);
    CHECK(released_end[0].follower_slot == 2u);
    CHECK(released_end[0].clone_prefix_len == 8u);
    CHECK(coalescer.FollowersOf(0u).empty());

    // 4. ToolGrammarPreflightError::has_error wired into error/result to_status().
    sid::ToolGrammarPreflightError err_ok{};
    CHECK_FALSE(err_ok.has_error());
    CHECK(err_ok.to_status().ok());

    sid::ToolGrammarPreflightError err_fail{};
    err_fail.kind = sid::ToolGrammarPreflightErrorKind::compile_failed;
    err_fail.message = "bad schema";
    CHECK(err_fail.has_error());
    CHECK(err_fail.to_status().code() == si::ErrorCode::invalid_argument);
    CHECK(err_fail.to_status().message() == "bad schema");

    sid::ToolGrammarPreflightResult res_inconsistent{};
    res_inconsistent.ok = true;
    res_inconsistent.error = err_fail;
    CHECK_FALSE(res_inconsistent.to_status().ok());
    CHECK(res_inconsistent.to_status().code() == si::ErrorCode::invalid_argument);

    sid::ToolGrammarPreflightResult res_ok{};
    res_ok.ok = true;
    CHECK(res_ok.to_status().ok());
}

TEST_CASE("wave15w: loopback /v1/sonder/health CPLM + Q4 MoE JSON parity and closed 11-key inspect receipt") {
    // Also verify idle GetCplmDiagnostics() exposes zero resident_payload_bytes.
    LlamaCppBackend idle_be;
    CHECK(idle_be.GetCplmDiagnostics().resident_payload_bytes == 0u);
    CHECK(idle_be.GetCplmDiagnostics().max_pointer_key_bytes == 0u);

    const CplmHead lex_head = BuildSynthCplmHead(
        /*dc=*/16u, /*d=*/64u, /*v=*/32u, /*ind=*/true, /*seed=*/29u, /*with_lex=*/true);
    CHECK(lex_head.LexicalResidentBytes() > 0u);

    TempDir tmp;
    const auto gguf_path_fs = WriteSyntheticGlm4MoeGguf(tmp, "glm4moe_w15w_health.gguf", /*mark_had32_metadata=*/true);
    const std::string gguf_path = PathToUtf8(gguf_path_fs);

    si::LlamaCppBackendOptions bopts;
    bopts.model_dirs = {PathToUtf8(tmp.path())};
    bopts.gpu_layers = 0;
    bopts.threads = 2;
    bopts.context_length = 64;
    bopts.batch_size = 16;
    bopts.ubatch_size = 16;
    bopts.use_mmap = false;
    bopts.enable_fused_q4_cpu_moe_swiglu = true;
    bopts.cpu_moe_down_encoding = "auto";
    auto core = si::make_llamacpp_backend(bopts);
    REQUIRE(core != nullptr);

    srv::ServerOptions sopts;
    sopts.host = "127.0.0.1";
    sopts.port = 0;
    sopts.token = "w15w-secret-token";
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

    const auto* backends_v = hz_parsed.value().as_object().find("backends");
    REQUIRE(backends_v != nullptr);
    REQUIRE(backends_v->is_array());
    REQUIRE_FALSE(backends_v->as_array().empty());
    const json::Object& be0 = backends_v->as_array()[0].as_object();
    REQUIRE(be0.find("name") != nullptr);
    CHECK(be0.find("name")->as_string() == "llamacpp");
    const auto* rt_v = be0.find("runtime");
    REQUIRE(rt_v != nullptr);
    REQUIRE(rt_v->is_object());
    const auto* rtd_v = rt_v->as_object().find("diagnostics");
    REQUIRE(rtd_v != nullptr);
    REQUIRE(rtd_v->is_object());

    const auto* cplm_v = rtd_v->as_object().find("cplm");
    REQUIRE(cplm_v != nullptr);
    REQUIRE(cplm_v->is_object());
    const json::Object& cplm_obj = cplm_v->as_object();
    for (const char* key : {"q8_projection_bytes", "max_pointer_key_bytes", "resident_payload_bytes"}) {
        const auto* fv = cplm_obj.find(key);
        REQUIRE_MESSAGE(fv != nullptr, key);
        CHECK_MESSAGE(fv->is_integer(), key);
        CHECK_MESSAGE(fv->as_int(-1) >= 0, key);
    }

    const auto* moe_v = rtd_v->as_object().find("fused_q4_cpu_moe_swiglu");
    REQUIRE(moe_v != nullptr);
    REQUIRE(moe_v->is_object());
    const json::Object& moe_obj = moe_v->as_object();
    const auto* req_v = moe_obj.find("requested");
    const auto* eff_v = moe_obj.find("effective");
    const auto* exe_v = moe_obj.find("executed");
    const auto* fb_v = moe_obj.find("fallback_reason");
    const auto* h32_v = moe_obj.find("down_had32");
    const auto* enc_v = moe_obj.find("down_encoding");
    const auto* res_v = moe_obj.find("resident_bytes");
    REQUIRE(req_v != nullptr);
    REQUIRE(eff_v != nullptr);
    REQUIRE(exe_v != nullptr);
    REQUIRE(fb_v != nullptr);
    REQUIRE(h32_v != nullptr);
    REQUIRE(enc_v != nullptr);
    REQUIRE(res_v != nullptr);
    CHECK(req_v->is_bool());
    CHECK(eff_v->is_bool());
    CHECK(exe_v->is_integer());
    CHECK(exe_v->as_int(-1) >= 0);
    CHECK(fb_v->is_string());
    CHECK(h32_v->is_bool());
    CHECK(enc_v->is_string());
    CHECK(res_v->is_integer());
    CHECK(res_v->as_int(-1) >= 0);

#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
    const std::string p_hex(64u, '1');
    const std::string s_hex(64u, '2');
    const std::string cal_hex(64u, '3');
    const std::string pfx_hex(64u, '4');
    const std::string model_id = gguf_path_fs.filename().string();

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
    const std::vector<std::uint8_t> blob(64u, 0xA5u);
    REQUIRE(si::publish_llamacpp_verified_foreground_prefix(*core, model_id, bind, blob, 1.25));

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
    CHECK(ir_obj.find("resident_payload_bytes") == nullptr);
    CHECK(ir_obj.find("max_pointer_key_bytes") == nullptr);
    CHECK(ir_obj.find("q8_projection_bytes") == nullptr);
    CHECK(ir_obj.find("fused_q4_cpu_moe_swiglu") == nullptr);
    CHECK(ir_obj.find("resident_bytes") == nullptr);
    CHECK(ir_obj.find("down_encoding") == nullptr);
#endif

    server.stop();
}
