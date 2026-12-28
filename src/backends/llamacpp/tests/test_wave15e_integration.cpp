// Wave-15E integration tests:
//   (1) wave19/lane03 (W16.02): Served GLM4MoE fused Q4 CPU MoE execution via
//       `LoadOptions::enable_fused_q4_cpu_moe_swiglu` across 1T/2T/4T + auto-thread (0)
//       (100% greedy token parity, logit cosine >= 0.99999 on direct llama_decode,
//       `executed` increments only on completed `cpu_moe::Evaluate` calls, and clean fallback
//       reasons on f32_gate / nonzero_bias / sigmoid / vocab_only / moe_cache_mib).
//   (2) wave19/lane08 (W19-N04): Compact sliding-window (`SWA`) rollback check & rejection
//       counters, monotonic aggregation across slots/models, reset on new context load, and
//       inactive default diagnostics.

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
#include <numeric>
#include <span>
#include <string>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

#include "ggml-cpu.h"
#include "ggml.h"
#include "llama.h"
#include "llama_batch_compat.hpp"
#include "live_cpu_moe.hpp"
#include "routed_moe_swiglu.hpp"
#include "shared_prefix_gqa_decode.hpp"
#include "sonder/backends/llamacpp/llamacpp_backend.h"
#include "sonder/inference/backends/llamacpp.hpp"
#include "sonder/inference/swa_policy.hpp"

namespace {

using namespace sonder::backends::llamacpp;
namespace si = sonder::inference;

std::string PathToUtf8(const std::filesystem::path& p) {
    const std::u8string u = p.u8string();
    return std::string(u.begin(), u.end());
}

class TempDir {
public:
    TempDir() {
        static std::atomic<std::uint64_t> seq{0};
#ifdef _WIN32
        const auto pid = static_cast<std::uint64_t>(_getpid());
#else
        const auto pid = static_cast<std::uint64_t>(getpid());
#endif
        const auto base = std::filesystem::temp_directory_path();
        for (int attempt = 0; attempt < 1024; ++attempt) {
            const auto ticks = static_cast<std::uint64_t>(
                std::chrono::steady_clock::now().time_since_epoch().count());
            const auto candidate =
                base / ("sonder-test-wave15e-" + std::to_string(pid) + "-" +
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
    [[nodiscard]] std::filesystem::path file(const std::string& name) const { return dir_ / name; }

private:
    std::filesystem::path dir_;
};

// Minimal binary GGUF v3 writer matching wave19/lane03 fixture.py (synthetic GLM4MoE, D=2048, E=4, k=2, 1 shared).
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

std::uint16_t Fp32ToFp16(float f) noexcept { return ggml_fp32_to_fp16(f); }

enum class MoeVariant { kQ4, kF32Gate, kNonzeroBias, kSigmoid };

struct TensorSpec {
    std::string name;
    std::vector<std::uint64_t> shape;  // ggml ne[0], ne[1], ...
    std::uint32_t ggml_type;           // 0 = F32, 2 = Q4_0
};

std::filesystem::path WriteSyntheticGlm4MoeGguf(const TempDir& dir, const std::string& filename,
                                                MoeVariant variant, std::uint64_t hidden = 128u,
                                                std::uint32_t seed = 1903u) {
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
        {"blk.0.ffn_gate_exps.weight", {kDim, hidden, kExperts}, variant == MoeVariant::kF32Gate ? 0u : 2u},
        {"blk.0.ffn_down_exps.weight", {hidden, kDim, kExperts}, 2u},
        {"blk.0.ffn_up_exps.weight", {kDim, hidden, kExperts}, 2u},
        {"blk.0.ffn_gate_shexp.weight", {kDim, hidden}, 2u},
        {"blk.0.ffn_down_shexp.weight", {hidden, kDim}, 2u},
        {"blk.0.ffn_up_shexp.weight", {kDim, hidden}, 2u},
    };

    std::vector<std::uint8_t> hdr;
    hdr.reserve(16384);
    hdr.push_back('G'); hdr.push_back('G'); hdr.push_back('U'); hdr.push_back('F');
    PushU32(hdr, 3u);
    PushU64(hdr, static_cast<std::uint64_t>(tensors.size()));
    PushU64(hdr, 34u);

    KvStr(hdr, "general.architecture", "glm4moe");
    KvStr(hdr, "general.name", "wave15e synthetic glm4moe");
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
    KvU32(hdr, "glm4moe.expert_gating_func", variant == MoeVariant::kSigmoid ? 2u : 1u);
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
        std::uint64_t elems = 1u;
        for (std::uint64_t d : t.shape) elems *= d;
        const std::uint64_t bytes = (t.ggml_type == 0u) ? (elems * 4u) : ((elems / 32u) * 18u);
        PushStr(hdr, t.name);
        PushU32(hdr, static_cast<std::uint32_t>(t.shape.size()));
        for (std::uint64_t d : t.shape) PushU64(hdr, d);
        PushU32(hdr, t.ggml_type);
        PushU64(hdr, offset);
        offset = align_up(offset + bytes);
    }
    const std::size_t pad = static_cast<std::size_t>(align_up(hdr.size()) - hdr.size());
    hdr.insert(hdr.end(), pad, 0u);

    const std::filesystem::path out_path = dir.file(filename);
    std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
    REQUIRE(ofs.is_open());
    ofs.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));

    std::vector<std::uint8_t> row_buf;
    std::vector<float> f32_row;
    std::uint64_t cur_offset = 0u;
    for (std::size_t ti = 0; ti < tensors.size(); ++ti) {
        const auto& t = tensors[ti];
        const std::uint64_t width = t.shape[0];
        std::uint64_t rows = 1u;
        for (std::size_t i = 1; i < t.shape.size(); ++i) rows *= t.shape[i];
        std::uint64_t written = 0u;

        if (t.name.find("norm.weight") != std::string::npos) {
            f32_row.assign(static_cast<std::size_t>(width), 1.0F);
            ofs.write(reinterpret_cast<const char*>(f32_row.data()),
                      static_cast<std::streamsize>(f32_row.size() * sizeof(float)));
            written = f32_row.size() * sizeof(float);
        } else if (t.name == "blk.0.ffn_gate_inp.weight") {
            f32_row.resize(static_cast<std::size_t>(width));
            for (std::uint64_t r = 0; r < rows; ++r) {
                for (std::uint64_t j = 0; j < width; ++j) {
                    const int v = static_cast<int>((j * 17u + r * 29u + seed) % 97u) - 48;
                    f32_row[static_cast<std::size_t>(j)] = static_cast<float>(v) / 8192.0F;
                }
                ofs.write(reinterpret_cast<const char*>(f32_row.data()),
                          static_cast<std::streamsize>(f32_row.size() * sizeof(float)));
                written += f32_row.size() * sizeof(float);
            }
        } else if (t.name == "blk.0.exp_probs_b.bias") {
            f32_row.assign(static_cast<std::size_t>(width), 0.0F);
            if (variant == MoeVariant::kNonzeroBias) f32_row[0] = 0.125F;
            ofs.write(reinterpret_cast<const char*>(f32_row.data()),
                      static_cast<std::streamsize>(f32_row.size() * sizeof(float)));
            written = f32_row.size() * sizeof(float);
        } else {
            const float scale = 1.0F / (t.name == "token_embd.weight" ? 64.0F : 256.0F);
            const std::uint16_t d_f16 = Fp32ToFp16(scale);
            const float d_eff = ggml_fp16_to_fp32(d_f16);
            const std::uint64_t n_blocks = width / 32u;
            if (t.ggml_type == 2u) {
                row_buf.resize(static_cast<std::size_t>(n_blocks * 18u));
            } else {
                f32_row.resize(static_cast<std::size_t>(width));
            }
            for (std::uint64_t r = 0; r < rows; ++r) {
                std::uint32_t st = static_cast<std::uint32_t>(
                    seed ^ (static_cast<std::uint32_t>(ti + 1u) * 0x9E3779B9u) ^
                    (static_cast<std::uint32_t>(r + 1u) * 0x85EBCA6Bu));
                if (st == 0u) st = 1u;
                for (std::uint64_t b = 0; b < n_blocks; ++b) {
                    std::uint8_t codes[16];
                    for (int j = 0; j < 16; ++j) {
                        st ^= st << 13u;
                        st ^= st >> 17u;
                        st ^= st << 5u;
                        codes[j] = static_cast<std::uint8_t>(st & 0xFFu);
                    }
                    if (t.ggml_type == 2u) {
                        std::uint8_t* dst = row_buf.data() + static_cast<std::size_t>(b * 18u);
                        dst[0] = static_cast<std::uint8_t>(d_f16 & 0xFFu);
                        dst[1] = static_cast<std::uint8_t>((d_f16 >> 8u) & 0xFFu);
                        std::memcpy(dst + 2, codes, 16);
                    } else {
                        for (int j = 0; j < 16; ++j) {
                            f32_row[static_cast<std::size_t>(b * 32u + j)] =
                                static_cast<float>(static_cast<int>(codes[j] & 15u) - 8) * d_eff;
                            f32_row[static_cast<std::size_t>(b * 32u + j + 16)] =
                                static_cast<float>(static_cast<int>(codes[j] >> 4u) - 8) * d_eff;
                        }
                    }
                }
                if (t.ggml_type == 2u) {
                    ofs.write(reinterpret_cast<const char*>(row_buf.data()),
                              static_cast<std::streamsize>(row_buf.size()));
                    written += row_buf.size();
                } else {
                    ofs.write(reinterpret_cast<const char*>(f32_row.data()),
                              static_cast<std::streamsize>(f32_row.size() * sizeof(float)));
                    written += f32_row.size() * sizeof(float);
                }
            }
        }
        cur_offset += written;
        const std::uint64_t next_off = align_up(cur_offset);
        if (next_off > cur_offset) {
            std::vector<char> zeros(static_cast<std::size_t>(next_off - cur_offset), 0);
            ofs.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
            cur_offset = next_off;
        }
    }
    ofs.flush();
    REQUIRE(ofs.good());
    return out_path;
}

double Cosine(std::span<const float> a, std::span<const float> b) {
    REQUIRE(a.size() == b.size());
    double aa = 0.0, bb = 0.0, ab = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        aa += static_cast<double>(a[i]) * a[i];
        bb += static_cast<double>(b[i]) * b[i];
        ab += static_cast<double>(a[i]) * b[i];
    }
    REQUIRE(aa > 0.0);
    REQUIRE(bb > 0.0);
    return ab / std::sqrt(aa * bb);
}

}  // namespace

TEST_CASE("wave15e lane03: served GLM4MoE fused Q4 CPU MoE parity, counters, and negative controls") {
    ggml_cpu_init();
    if (!HasRoutedMoeAvx2Support()) {
        MESSAGE("Skipping AVX2 GLM4MoE live execution checks on non-AVX2 CPU");
        return;
    }

    TempDir tmp;
    const auto q4_path = WriteSyntheticGlm4MoeGguf(tmp, "glm4moe_q4.gguf", MoeVariant::kQ4);
    const std::vector<Token> prompt = {1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13};
    std::vector<Token> ref_tokens;

    for (std::int32_t threads : {1, 2, 4}) {
        LlamaCppBackend stock_be;
        LoadOptions stock_opts;
        stock_opts.model_path = PathToUtf8(q4_path);
        stock_opts.n_ctx = 128;
        stock_opts.n_batch = 64;
        stock_opts.n_ubatch = 64;
        stock_opts.n_gpu_layers = 0;
        stock_opts.n_threads = threads;
        stock_opts.use_mmap = false;
        stock_opts.prefix_cache = false;
        stock_opts.enable_fused_q4_cpu_moe_swiglu = false;
        REQUIRE(stock_be.Load(stock_opts).ok());
        const auto sd = stock_be.GetFusedQ4CpuMoeDiagnostics();
        CHECK_FALSE(sd.requested);
        CHECK_FALSE(sd.effective);
        CHECK(sd.executed == 0u);
        CHECK(sd.fallback_reason == "disabled");

        GenerateRequest req;
        req.prompt = prompt;
        req.max_new_tokens = 8;
        req.sampling.temperature = 0.0F;
        std::vector<Token> stock_toks;
        GenerateResult stock_res = stock_be.Generate(req, [&](const TokenEvent& ev) {
            stock_toks.push_back(ev.token);
            return true;
        });
        REQUIRE(stock_res.status.ok());
        REQUIRE(stock_toks.size() == 8u);
        CHECK(stock_be.GetFusedQ4CpuMoeDiagnostics().executed == 0u);
        if (ref_tokens.empty()) ref_tokens = stock_toks;
        CHECK(stock_toks == ref_tokens);
        stock_be.Unload();

        LlamaCppBackend fused_be;
        LoadOptions fused_opts = stock_opts;
        fused_opts.enable_fused_q4_cpu_moe_swiglu = true;
        REQUIRE(fused_be.Load(fused_opts).ok());
        const auto fd0 = fused_be.GetFusedQ4CpuMoeDiagnostics();
        CHECK(fd0.requested);
        CHECK(fd0.effective);
        CHECK(fd0.fallback_reason.empty());
        CHECK(fd0.executed == 0u);

        std::vector<Token> fused_toks;
        GenerateResult fused_res = fused_be.Generate(req, [&](const TokenEvent& ev) {
            fused_toks.push_back(ev.token);
            return true;
        });
        REQUIRE(fused_res.status.ok());
        CHECK(fused_toks == ref_tokens);
        CHECK(fused_be.GetFusedQ4CpuMoeDiagnostics().executed == 8u);

        std::vector<Token> fused_toks2;
        GenerateResult fused_res2 = fused_be.Generate(req, [&](const TokenEvent& ev) {
            fused_toks2.push_back(ev.token);
            return true;
        });
        REQUIRE(fused_res2.status.ok());
        CHECK(fused_toks2 == ref_tokens);
        CHECK(fused_be.GetFusedQ4CpuMoeDiagnostics().executed == 16u);

        fused_be.Unload();
        CHECK(fused_be.GetFusedQ4CpuMoeDiagnostics().executed == 0u);
    }

    // Auto-thread (n_threads = 0) load resolves llama_n_threads(ctx) and still executes cleanly.
    {
        LlamaCppBackend auto_be;
        LoadOptions auto_opts;
        auto_opts.model_path = PathToUtf8(q4_path);
        auto_opts.n_ctx = 128;
        auto_opts.n_batch = 64;
        auto_opts.n_ubatch = 64;
        auto_opts.n_gpu_layers = 0;
        auto_opts.n_threads = 0;
        auto_opts.use_mmap = false;
        auto_opts.prefix_cache = false;
        auto_opts.enable_fused_q4_cpu_moe_swiglu = true;
        REQUIRE(auto_be.Load(auto_opts).ok());
        CHECK(auto_be.GetFusedQ4CpuMoeDiagnostics().effective);
        GenerateRequest req;
        req.prompt = prompt;
        req.max_new_tokens = 4;
        req.sampling.temperature = 0.0F;
        std::vector<Token> auto_toks;
        REQUIRE(auto_be.Generate(req, [&](const TokenEvent& ev) {
            auto_toks.push_back(ev.token);
            return true;
        }).status.ok());
        CHECK(auto_be.GetFusedQ4CpuMoeDiagnostics().executed == 4u);
        REQUIRE(auto_toks.size() == 4u);
        for (std::size_t i = 0; i < 4u; ++i) CHECK(auto_toks[i] == ref_tokens[i]);
        auto_be.Unload();
    }

    // Direct llama_decode logit cosine check (stock native Q4_0 vs fused InstallCpuMoe).
    {
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        mp.load_mode = LLAMA_LOAD_MODE_NONE;
        mp.use_extra_bufts = false;
        llama_model* model = llama_model_load_from_file(PathToUtf8(q4_path).c_str(), mp);
        REQUIRE(model != nullptr);
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 128;
        cp.n_batch = 64;
        cp.n_ubatch = 64;
        cp.n_threads = 2;
        cp.n_threads_batch = 2;
        llama_context* ctx = llama_init_from_model(model, cp);
        REQUIRE(ctx != nullptr);
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
        REQUIRE(n_vocab == 320);

        std::vector<Token> toks = prompt;
        llama_batch batch = llama_compat::BatchGetOne(toks.data(), static_cast<int32_t>(toks.size()));
        REQUIRE(llama_compat::Decode(ctx, batch) == 0);
        const float* stock_ptr = llama_get_logits_ith(ctx, static_cast<int32_t>(toks.size() - 1));
        REQUIRE(stock_ptr != nullptr);
        std::vector<float> stock_logits(stock_ptr, stock_ptr + n_vocab);

        llama_memory_clear(llama_get_memory(ctx), true);
        std::atomic<std::uint64_t> counter{0};
        std::string reason;
        auto moe = InstallCpuMoe(ctx, 2, counter, reason);
        REQUIRE(moe != nullptr);
        CHECK(reason.empty());
        REQUIRE(llama_compat::Decode(ctx, batch) == 0);
        CHECK(counter.load() == 1u);
        const float* fused_ptr = llama_get_logits_ith(ctx, static_cast<int32_t>(toks.size() - 1));
        REQUIRE(fused_ptr != nullptr);
        std::vector<float> fused_logits(fused_ptr, fused_ptr + n_vocab);

        const double cos = Cosine(stock_logits, fused_logits);
        CHECK(cos >= 0.99999);
        const auto stock_arg = std::max_element(stock_logits.begin(), stock_logits.end()) - stock_logits.begin();
        const auto fused_arg = std::max_element(fused_logits.begin(), fused_logits.end()) - fused_logits.begin();
        CHECK(stock_arg == fused_arg);

        llama_free(ctx);
        moe.reset();
        llama_model_free(model);
    }

    // Negative controls: unsupported dtype, bias, routing, vocab_only, moe_cache_mib.
    struct NegCase {
        MoeVariant variant;
        const char* file;
        const char* expected_reason;
    };
    const NegCase negs[] = {
        {MoeVariant::kF32Gate, "glm4moe_f32_gate.gguf", "expected_q4_0_experts"},
        {MoeVariant::kNonzeroBias, "glm4moe_bias.gguf", "unsupported_expert_bias"},
        {MoeVariant::kSigmoid, "glm4moe_sigmoid.gguf", "unsupported_architecture_or_routing"},
    };
    for (const auto& nc : negs) {
        const auto path = WriteSyntheticGlm4MoeGguf(tmp, nc.file, nc.variant);
        LoadOptions base_opts;
        base_opts.model_path = PathToUtf8(path);
        base_opts.n_ctx = 128;
        base_opts.n_batch = 64;
        base_opts.n_ubatch = 64;
        base_opts.n_gpu_layers = 0;
        base_opts.n_threads = 2;
        base_opts.use_mmap = false;
        base_opts.prefix_cache = false;

        LlamaCppBackend off_be;
        REQUIRE(off_be.Load(base_opts).ok());
        std::vector<Token> off_toks;
        GenerateRequest req;
        req.prompt = prompt;
        req.max_new_tokens = 4;
        req.sampling.temperature = 0.0F;
        REQUIRE(off_be.Generate(req, [&](const TokenEvent& ev) {
            off_toks.push_back(ev.token);
            return true;
        }).status.ok());
        off_be.Unload();

        LlamaCppBackend on_be;
        base_opts.enable_fused_q4_cpu_moe_swiglu = true;
        REQUIRE(on_be.Load(base_opts).ok());
        const auto diag = on_be.GetFusedQ4CpuMoeDiagnostics();
        CHECK(diag.requested);
        CHECK_FALSE(diag.effective);
        CHECK(diag.executed == 0u);
        CHECK(diag.fallback_reason == nc.expected_reason);
        std::vector<Token> on_toks;
        REQUIRE(on_be.Generate(req, [&](const TokenEvent& ev) {
            on_toks.push_back(ev.token);
            return true;
        }).status.ok());
        CHECK(on_toks == off_toks);
        CHECK(on_be.GetFusedQ4CpuMoeDiagnostics().executed == 0u);
        on_be.Unload();
    }

    // vocab_only negative control
    {
        LlamaCppBackend be;
        LoadOptions opts;
        opts.model_path = PathToUtf8(q4_path);
        opts.n_gpu_layers = 0;
        opts.vocab_only = true;
        opts.use_mmap = false;
        opts.enable_fused_q4_cpu_moe_swiglu = true;
        REQUIRE(be.Load(opts).ok());
        const auto d = be.GetFusedQ4CpuMoeDiagnostics();
        CHECK(d.requested);
        CHECK_FALSE(d.effective);
        CHECK(d.executed == 0u);
        CHECK(d.fallback_reason == "vocab_only");
        be.Unload();
    }

    // moe_cache_mib negative control
    {
        LlamaCppBackend be;
        LoadOptions opts;
        opts.model_path = PathToUtf8(q4_path);
        opts.n_ctx = 128;
        opts.n_batch = 64;
        opts.n_ubatch = 64;
        opts.n_gpu_layers = 0;
        opts.n_threads = 2;
        opts.use_mmap = false;
        opts.moe_cache_mib = 16;
        opts.enable_fused_q4_cpu_moe_swiglu = true;
        const Status st = be.Load(opts);
        if (!st.ok()) {
            // CPU-only llama.cpp builds refuse constructing llama_moe_cache without a GPU backend.
            MESSAGE("moe_cache_mib refused on CPU-only load as expected: " << st.message);
            CHECK_FALSE(be.GetFusedQ4CpuMoeDiagnostics().effective);
            CHECK(be.GetFusedQ4CpuMoeDiagnostics().executed == 0u);
        } else {
            const auto d = be.GetFusedQ4CpuMoeDiagnostics();
            CHECK(d.requested);
            CHECK_FALSE(d.effective);
            CHECK(d.executed == 0u);
            CHECK(d.fallback_reason == "moe_cache_active");
            be.Unload();
        }
    }
}

TEST_CASE("wave15e lane08 W19-N04: SWA rollback counters, aggregation, reset, and status JSON omission") {
    // 1. Retained vs evicted rollback targets on SwaRollbackGuard.
    si::SwaRollbackGuard g;
    g.Configure(si::SwaKvMode::CompactIfQualified, /*sliding_window=*/16, /*extra_retained_slack=*/4,
                /*architecture_qualified=*/true);
    CHECK(g.compact_active());
    CHECK(g.rollback_checks() == 0u);
    CHECK(g.rollback_rejections() == 0u);

    g.OnAdvance(10);
    CHECK(g.CheckAndApplyRollback(6));  // retained
    CHECK(g.rollback_checks() == 1u);
    CHECK(g.rollback_rejections() == 0u);

    // Advance past capacity (16 + 4 = 20) -> oldest_retained_row = 12, min_retained_pos = 28.
    g.OnAdvance(32);
    CHECK(g.CheckAndApplyRollback(28));   // exact boundary retained
    CHECK_FALSE(g.CheckAndApplyRollback(10));  // evicted -> rejected and Reset()
    CHECK(g.rollback_checks() == 3u);
    CHECK(g.rollback_rejections() == 1u);
    // Counters remain monotonic across Reset(), clear only on ResetCounters().
    g.Reset();
    CHECK(g.rollback_checks() == 3u);
    CHECK(g.rollback_rejections() == 1u);
    g.ResetCounters();
    CHECK(g.rollback_checks() == 0u);
    CHECK(g.rollback_rejections() == 0u);

    // 2. AggregateModelBackendStats omits inactive snapshots and sums active ones.
    std::vector<ModelBackendStatsSnapshot> snaps(2);
    snaps[0].swa_rollback = {false, 5u, 2u};
    snaps[1].swa_rollback = {false, 3u, 1u};
    const auto agg_off = AggregateModelBackendStats(snaps);
    CHECK_FALSE(agg_off.swa_rollback.compact_active);
    CHECK(agg_off.swa_rollback.rollback_checks == 0u);
    CHECK(agg_off.swa_rollback.rollback_rejections == 0u);

    snaps[0].swa_rollback = {true, 5u, 2u};
    snaps[1].swa_rollback = {true, 3u, 1u};
    const auto agg_on = AggregateModelBackendStats(snaps);
    CHECK(agg_on.swa_rollback.compact_active);
    CHECK(agg_on.swa_rollback.rollback_checks == 8u);
    CHECK(agg_on.swa_rollback.rollback_rejections == 3u);

    // 3. Backend diagnostics report compact_active=false when unloaded or non-compact.
    LlamaCppBackend be;
    const auto unloaded = be.GetSwaRollbackDiagnostics();
    CHECK_FALSE(unloaded.compact_active);
    CHECK(unloaded.rollback_checks == 0u);
    CHECK(unloaded.rollback_rejections == 0u);
}
