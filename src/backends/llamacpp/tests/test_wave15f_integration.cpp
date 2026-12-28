// Wave-15F integration tests:
//   (1) CPU MoE 8-thread scaling: served GLM4MoE `n_threads = 8` greedy parity == `1T/2T/4T`
//       and `executed` counter verification.
//   (2) `LlamaCppBackend::SaveSlot` / `RestoreSlot` (`SNDRSLOT` persistence): save, magic check,
//       traversal rejection, tamper checksum rejection, reload + restore, and continuation parity.
//   (3) `RadixPrefixCache::PurgeExpiredSoftLeases`: expired soft leases reaped without `SetMaxBytes`.
//   (4) Live `make_llamacpp_backend()` `runtime_status()->diagnostics` JSON `"swa_rollback"`
//       emission when `SwaKvMode::CompactIfQualified` is active on a real synthetic `gemma2` SWA
//       GGUF vs omission when `SwaKvMode::Full`.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

#include "ggml-cpu.h"
#include "ggml.h"
#include "radix_cache.hpp"
#include "routed_moe_swiglu.hpp"
#include "slot_store.hpp"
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
                base / ("sonder-test-wave15f-" + std::to_string(pid) + "-" +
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

void BuildSmallVocab(std::vector<std::string>& tokens, std::vector<std::int32_t>& types,
                     std::vector<float>& scores, std::uint64_t vocab_size) {
    tokens.clear();
    types.clear();
    tokens.emplace_back("<unk>"); types.push_back(2);
    tokens.emplace_back("<s>");   types.push_back(3);
    tokens.emplace_back("</s>");  types.push_back(3);
    for (int i = 0; i < 256; ++i) {
        char buf[16];
        std::snprintf(buf, sizeof(buf), "<0x%02X>", i);
        tokens.emplace_back(buf);
        types.push_back(6);
    }
    while (tokens.size() < vocab_size) {
        tokens.emplace_back(1, static_cast<char>(32 + static_cast<int>(tokens.size() % 61u)));
        types.push_back(1);
    }
    scores.assign(static_cast<std::size_t>(vocab_size), 0.0F);
}

std::filesystem::path WriteSyntheticGlm4MoeGguf(const TempDir& dir, const std::string& filename,
                                                std::uint64_t hidden = 128u, std::uint32_t seed = 1506u) {
    constexpr std::uint64_t kAlign = 32u;
    constexpr std::uint64_t kDim = 2048u;
    constexpr std::uint64_t kVocab = 320u;
    constexpr std::uint64_t kExperts = 4u;

    std::vector<std::string> tokens;
    std::vector<std::int32_t> types;
    std::vector<float> scores;
    BuildSmallVocab(tokens, types, scores, kVocab);

    const std::vector<TensorSpec> tensors = {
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

    std::vector<std::uint8_t> hdr;
    hdr.reserve(16384);
    hdr.push_back('G'); hdr.push_back('G'); hdr.push_back('U'); hdr.push_back('F');
    PushU32(hdr, 3u);
    PushU64(hdr, static_cast<std::uint64_t>(tensors.size()));
    PushU64(hdr, 34u);
    KvStr(hdr, "general.architecture", "glm4moe");
    KvStr(hdr, "general.name", "wave15f synthetic glm4moe");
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
            ofs.write(reinterpret_cast<const char*>(f32_row.data()),
                      static_cast<std::streamsize>(f32_row.size() * sizeof(float)));
            written = f32_row.size() * sizeof(float);
        } else {
            const float scale = 1.0F / (t.name == "token_embd.weight" ? 64.0F : 256.0F);
            const std::uint16_t d_f16 = ggml_fp32_to_fp16(scale);
            const std::uint64_t n_blocks = width / 32u;
            row_buf.resize(static_cast<std::size_t>(n_blocks * 18u));
            for (std::uint64_t r = 0; r < rows; ++r) {
                std::uint32_t st = static_cast<std::uint32_t>(
                    seed ^ (static_cast<std::uint32_t>(ti + 1u) * 0x9E3779B9u) ^
                    (static_cast<std::uint32_t>(r + 1u) * 0x85EBCA6Bu));
                if (st == 0u) st = 1u;
                for (std::uint64_t b = 0; b < n_blocks; ++b) {
                    std::uint8_t* dst = row_buf.data() + static_cast<std::size_t>(b * 18u);
                    dst[0] = static_cast<std::uint8_t>(d_f16 & 0xFFu);
                    dst[1] = static_cast<std::uint8_t>((d_f16 >> 8u) & 0xFFu);
                    for (int j = 0; j < 16; ++j) {
                        st ^= st << 13u;
                        st ^= st >> 17u;
                        st ^= st << 5u;
                        dst[2 + j] = static_cast<std::uint8_t>(st & 0xFFu);
                    }
                }
                ofs.write(reinterpret_cast<const char*>(row_buf.data()),
                          static_cast<std::streamsize>(row_buf.size()));
                written += row_buf.size();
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

std::filesystem::path WriteSyntheticGemma2SwaGguf(const TempDir& dir, const std::string& filename) {
    constexpr std::uint64_t kAlign = 32u;
    constexpr std::uint64_t kDim = 32u;
    constexpr std::uint64_t kFf = 64u;
    constexpr std::uint64_t kVocab = 320u;

    std::vector<std::string> tokens;
    std::vector<std::int32_t> types;
    std::vector<float> scores;
    BuildSmallVocab(tokens, types, scores, kVocab);

    const std::vector<TensorSpec> tensors = {
        {"token_embd.weight", {kDim, kVocab}, 0u},
        {"output_norm.weight", {kDim}, 0u},
        {"blk.0.attn_norm.weight", {kDim}, 0u},
        {"blk.0.attn_q.weight", {kDim, kDim}, 0u},
        {"blk.0.attn_k.weight", {kDim, kDim}, 0u},
        {"blk.0.attn_v.weight", {kDim, kDim}, 0u},
        {"blk.0.attn_output.weight", {kDim, kDim}, 0u},
        {"blk.0.post_attention_norm.weight", {kDim}, 0u},
        {"blk.0.ffn_norm.weight", {kDim}, 0u},
        {"blk.0.ffn_gate.weight", {kDim, kFf}, 0u},
        {"blk.0.ffn_up.weight", {kDim, kFf}, 0u},
        {"blk.0.ffn_down.weight", {kFf, kDim}, 0u},
        {"blk.0.post_ffw_norm.weight", {kDim}, 0u},
    };

    std::vector<std::uint8_t> hdr;
    hdr.reserve(16384);
    hdr.push_back('G'); hdr.push_back('G'); hdr.push_back('U'); hdr.push_back('F');
    PushU32(hdr, 3u);
    PushU64(hdr, static_cast<std::uint64_t>(tensors.size()));
    PushU64(hdr, 28u);
    KvStr(hdr, "general.architecture", "gemma2");
    KvStr(hdr, "general.name", "wave15f synthetic gemma2 swa");
    KvU32(hdr, "general.alignment", static_cast<std::uint32_t>(kAlign));
    KvU32(hdr, "general.file_type", 0u);
    KvU32(hdr, "gemma2.context_length", 128u);
    KvU32(hdr, "gemma2.embedding_length", static_cast<std::uint32_t>(kDim));
    KvU32(hdr, "gemma2.block_count", 1u);
    KvU32(hdr, "gemma2.feed_forward_length", static_cast<std::uint32_t>(kFf));
    KvU32(hdr, "gemma2.attention.head_count", 2u);
    KvU32(hdr, "gemma2.attention.head_count_kv", 2u);
    KvU32(hdr, "gemma2.attention.key_length", 16u);
    KvU32(hdr, "gemma2.attention.value_length", 16u);
    KvU32(hdr, "gemma2.attention.sliding_window", 16u);
    KvF32(hdr, "gemma2.attention.layer_norm_rms_epsilon", 1.0e-5F);
    KvF32(hdr, "gemma2.attn_logit_softcapping", 50.0F);
    KvF32(hdr, "gemma2.final_logit_softcapping", 30.0F);
    KvU32(hdr, "gemma2.rope.dimension_count", 16u);
    KvF32(hdr, "gemma2.rope.freq_base", 10000.0F);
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
        const std::uint64_t bytes = elems * 4u;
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

    std::uint64_t cur_offset = 0u;
    std::uint32_t st = 0x15F02u;
    std::vector<float> buf;
    for (const auto& t : tensors) {
        std::uint64_t elems = 1u;
        for (std::uint64_t d : t.shape) elems *= d;
        buf.resize(static_cast<std::size_t>(elems));
        if (t.name.find("norm.weight") != std::string::npos) {
            std::fill(buf.begin(), buf.end(), 1.0F);
        } else {
            for (auto& v : buf) {
                st = st * 1664525u + 1013904223u;
                v = (static_cast<float>(st >> 8u) * 0x1p-23f - 1.0F) * 0.05F;
            }
        }
        const std::uint64_t bytes = elems * 4u;
        ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(bytes));
        cur_offset += bytes;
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

}  // namespace

TEST_CASE("wave15f (1): served GLM4MoE 8-thread parity matches 1T/2T/4T") {
    ggml_cpu_init();
    if (!HasRoutedMoeAvx2Support()) {
        MESSAGE("Skipping AVX2 GLM4MoE 8T check on non-AVX2 CPU");
        return;
    }

    TempDir tmp;
    const auto q4_path = WriteSyntheticGlm4MoeGguf(tmp, "glm4moe_8t.gguf");
    const std::vector<Token> prompt = {1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13};
    std::vector<Token> ref_tokens;

    for (std::int32_t threads : {1, 2, 4, 8}) {
        LlamaCppBackend be;
        LoadOptions opts;
        opts.model_path = PathToUtf8(q4_path);
        opts.n_ctx = 128;
        opts.n_batch = 64;
        opts.n_ubatch = 64;
        opts.n_gpu_layers = 0;
        opts.n_threads = threads;
        opts.use_mmap = false;
        opts.prefix_cache = false;
        opts.enable_fused_q4_cpu_moe_swiglu = true;
        REQUIRE(be.Load(opts).ok());
        const auto d0 = be.GetFusedQ4CpuMoeDiagnostics();
        CHECK(d0.requested);
        CHECK(d0.effective);
        CHECK(d0.fallback_reason.empty());

        GenerateRequest req;
        req.prompt = prompt;
        req.max_new_tokens = 8;
        req.sampling.temperature = 0.0F;
        std::vector<Token> toks;
        const GenerateResult res = be.Generate(req, [&](const TokenEvent& ev) {
            toks.push_back(ev.token);
            return true;
        });
        REQUIRE(res.status.ok());
        REQUIRE(toks.size() == 8u);
        CHECK(be.GetFusedQ4CpuMoeDiagnostics().executed == 8u);
        if (ref_tokens.empty()) ref_tokens = toks;
        CHECK(toks == ref_tokens);
        be.Unload();
    }
}

TEST_CASE("wave15f (2): SaveSlot and RestoreSlot round-trip, traversal refusal, and tamper rejection") {
    ggml_cpu_init();
    TempDir tmp;
    const auto model_path = WriteSyntheticGemma2SwaGguf(tmp, "gemma2_slot.gguf");
    const std::string root = PathToUtf8(tmp.path());

    LoadOptions opts;
    opts.model_path = PathToUtf8(model_path);
    opts.n_ctx = 128;
    opts.n_batch = 64;
    opts.n_ubatch = 64;
    opts.n_gpu_layers = 0;
    opts.n_threads = 2;
    opts.use_mmap = false;
    opts.prefix_cache = true;
    opts.swa_kv_mode = si::SwaKvMode::Full;

    const std::vector<Token> prompt = {1, 4, 5, 6, 7, 8, 9, 10};
    std::vector<Token> expected_cont;
    {
        LlamaCppBackend be;
        REQUIRE(be.Load(opts).ok());
        GenerateRequest req;
        req.prompt = prompt;
        req.max_new_tokens = 4;
        req.sampling.temperature = 0.0F;
        REQUIRE(be.Generate(req, [&](const TokenEvent& ev) {
            expected_cont.push_back(ev.token);
            return true;
        }).status.ok());
        REQUIRE(expected_cont.size() == 4u);

        // Traversal rejected on both save and restore.
        CHECK_FALSE(be.SaveSlot(0, root, "../escape.sndr").ok());
        CHECK_FALSE(be.RestoreSlot(0, root, "../escape.sndr").ok());

        // Save valid slot 0 file.
        REQUIRE(be.SaveSlot(0, root, "slot0.sndr").ok());
        const auto saved_path = tmp.file("slot0.sndr");
        std::ifstream ifs(saved_path, std::ios::binary);
        REQUIRE(ifs.is_open());
        std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(ifs)), {});
        ifs.close();
        REQUIRE(bytes.size() > kSlotFileHeaderBytes);
        CHECK(std::equal(kSlotFileMagic.begin(), kSlotFileMagic.end(), bytes.begin()));

        // Tamper 1 payload byte -> RestoreSlot must reject checksum mismatch.
        bytes.back() ^= 0x5Au;
        {
            std::ofstream ofs(tmp.file("slot0_bad.sndr"), std::ios::binary | std::ios::trunc);
            REQUIRE(ofs.is_open());
            ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
            ofs.flush();
            REQUIRE(ofs.good());
        }
        CHECK_FALSE(be.RestoreSlot(0, root, "slot0_bad.sndr").ok());
        be.Unload();
    }

    // Multi-slot (n_slots = 2) routes SaveSlot/RestoreSlot through BatchWorkerLoop exclusively.
    {
        LoadOptions multi_opts = opts;
        multi_opts.n_slots = 2;
        multi_opts.n_ctx = 256;
        LlamaCppBackend be;
        REQUIRE(be.Load(multi_opts).ok());
        GenerateRequest req;
        req.prompt = prompt;
        req.max_new_tokens = 4;
        req.sampling.temperature = 0.0F;
        std::vector<Token> cont;
        REQUIRE(be.Generate(req, [&](const TokenEvent& ev) {
            cont.push_back(ev.token);
            return true;
        }).status.ok());
        CHECK(cont == expected_cont);
        REQUIRE(be.SaveSlot(0, root, "multi_slot0.sndr").ok());
        REQUIRE(be.RestoreSlot(0, root, "multi_slot0.sndr").ok());
        std::vector<Token> cont2;
        REQUIRE(be.Generate(req, [&](const TokenEvent& ev) {
            cont2.push_back(ev.token);
            return true;
        }).status.ok());
        CHECK(cont2 == expected_cont);
        be.Unload();
    }

    // Reload fresh backend, restore slot 0, and verify exact continuation parity.
    {
        LlamaCppBackend be;
        REQUIRE(be.Load(opts).ok());
        REQUIRE(be.RestoreSlot(0, root, "slot0.sndr").ok());
        GenerateRequest req;
        req.prompt = prompt;
        req.max_new_tokens = 4;
        req.sampling.temperature = 0.0F;
        std::vector<Token> restored_cont;
        REQUIRE(be.Generate(req, [&](const TokenEvent& ev) {
            restored_cont.push_back(ev.token);
            return true;
        }).status.ok());
        CHECK(restored_cont == expected_cont);
        be.Unload();
    }
}

TEST_CASE("wave15f (3): PurgeExpiredSoftLeases reaps expired entries without SetMaxBytes") {
    std::uint64_t now_ms = 1000u;
    RadixPrefixCache cache(1024u * 1024u);
    cache.SetClock([&]() noexcept { return now_ms; });

    RadixCacheEntry e;
    e.state_blob.assign(128u, 7u);
    e.session_key = "sess-a";
    e.request_soft_lease = true;
    const std::vector<Token> key = {1, 2, 3, 4, 5, 6, 7, 8};
    REQUIRE(cache.Insert(key, std::move(e)));
    CHECK(cache.used_bytes() == 128u);
    CHECK(cache.active_soft_leases() == 1u);
    CHECK(cache.soft_leases_expired() == 0u);
    CHECK(cache.PurgeExpiredSoftLeases() == 0u);

    // Advance clock past soft-lease TTL (default 10 minutes = 600s; use 1 hour to be unambiguous).
    // PurgeExpiredSoftLeases revokes the expired soft lease (keeping cached bytes evictable until
    // memory pressure/eviction reclaims them).
    now_ms += 3600u * 1000u;
    CHECK(cache.PurgeExpiredSoftLeases() == 1u);
    CHECK(cache.active_soft_leases() == 0u);
    CHECK(cache.soft_leases_expired() == 1u);
    CHECK(cache.PurgeExpiredSoftLeases() == 0u);
    CHECK(cache.used_bytes() == 128u);
}

TEST_CASE("wave15f (4): live LlamaCppCoreBackend status JSON swa_rollback emission vs omission") {
    ggml_cpu_init();
    TempDir tmp;
    const auto swa_path = WriteSyntheticGemma2SwaGguf(tmp, "gemma2_swa.gguf");

    auto check_mode = [&](si::SwaKvMode mode, bool expect_present) {
        si::LlamaCppBackendOptions bopts;
        bopts.context_length = 128;
        bopts.batch_size = 64;
        bopts.ubatch_size = 64;
        bopts.threads = 2;
        bopts.use_mmap = false;
        bopts.prefix_cache = true;
        bopts.swa_kv_mode = mode;
        auto be = si::make_llamacpp_backend(bopts);
        REQUIRE(be != nullptr);

        si::ModelLoadOptions lo;
        lo.model = PathToUtf8(swa_path);
        lo.device_id = "cpu:0";
        auto model = be->load_model(lo);
        REQUIRE(model.ok());

        const auto st = be->runtime_status();
        REQUIRE(st.has_value());
        REQUIRE(st->diagnostics.has_value());
        const auto* swa = st->diagnostics->find("swa_rollback");
        if (expect_present) {
            REQUIRE(swa != nullptr);
            REQUIRE(swa->is_object());
            CHECK(swa->find("rollback_checks") != nullptr);
            CHECK(swa->find("rollback_rejections") != nullptr);
        } else {
            CHECK(swa == nullptr);
        }
    };

    check_mode(si::SwaKvMode::Full, false);
    check_mode(si::SwaKvMode::CompactIfQualified, true);
}
