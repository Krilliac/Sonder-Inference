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
#include <span>
#include <string>
#include <string_view>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

#include "adaptive_moe_routing.hpp"
#include "ggml-cpu.h"
#include "ggml.h"
#include "live_cpu_moe.hpp"
#include "net/http_client.hpp"
#include "routed_cpu_moe.hpp"
#include "routed_moe_swiglu.hpp"
#include "routed_predispatch.hpp"
#include "sonder/backends/llamacpp/llamacpp_backend.h"
#include "sonder/inference/backends/llamacpp.hpp"
#include "sonder/inference/json.hpp"
#if defined(SONDER_HAS_SERVER)
#include "sonder/inference/server.hpp"
#endif

namespace {

using namespace sonder::backends::llamacpp;
namespace am = sonder::backends::llamacpp::adaptive_moe;
namespace cm = sonder::backends::llamacpp::cpu_moe;
namespace pd = sonder::backends::llamacpp::predispatch;
namespace si = sonder::inference;
namespace json = sonder::inference::json;
namespace net = sonder::inference::net;
#if defined(SONDER_HAS_SERVER)
namespace srv = sonder::inference::server;
#endif

struct XorShift32 {
    std::uint32_t s = 3302u;
    std::uint32_t Next() noexcept {
        s ^= s << 13u;
        s ^= s >> 17u;
        s ^= s << 5u;
        return s;
    }
    float Uniform(float scale = 1.0F) noexcept {
        return (static_cast<float>(Next() & 65535u) / 32768.0F - 1.0F) * scale;
    }
    void Fill(std::vector<float>& dst, float scale = 1.0F) noexcept {
        for (float& v : dst) v = Uniform(scale);
    }
};

std::string PathToUtf8(const std::filesystem::path& p) {
    const std::u8string u = p.u8string();
    return std::string(reinterpret_cast<const char*>(u.data()), u.size());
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
                base / ("sonder-test-si01-" + std::to_string(pid) + "-" +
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
                                                bool f32_gate = false, std::uint64_t experts = 4u,
                                                std::uint64_t hidden = 128u, std::uint32_t seed = 3301u) {
    constexpr std::uint64_t kAlign = 32u;
    constexpr std::uint64_t kDim = 2048u;
    constexpr std::uint64_t kVocab = 320u;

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
        {"blk.0.ffn_gate_inp.weight", {kDim, experts}, 0u},
        {"blk.0.exp_probs_b.bias", {experts}, 0u},
        {"blk.0.ffn_gate_exps.weight", {kDim, hidden, experts}, f32_gate ? 0u : 2u},
        {"blk.0.ffn_down_exps.weight", {hidden, kDim, experts}, 2u},
        {"blk.0.ffn_up_exps.weight", {kDim, hidden, experts}, 2u},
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
    KvStr(hdr, "general.name", "si01 synthetic glm4moe");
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
    KvU32(hdr, "glm4moe.expert_count", static_cast<std::uint32_t>(experts));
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
        const std::uint64_t row_width = t.shape[0];
        std::uint64_t rows = 1u;
        for (std::size_t i = 1; i < t.shape.size(); ++i) rows *= t.shape[i];
        std::uint64_t written = 0u;

        if (t.name.find("norm.weight") != std::string::npos) {
            f32_row.assign(static_cast<std::size_t>(row_width), 1.0F);
            ofs.write(reinterpret_cast<const char*>(f32_row.data()),
                      static_cast<std::streamsize>(f32_row.size() * sizeof(float)));
            written = f32_row.size() * sizeof(float);
        } else if (t.name == "blk.0.ffn_gate_inp.weight") {
            f32_row.resize(static_cast<std::size_t>(row_width));
            for (std::uint64_t r = 0; r < rows; ++r) {
                for (std::uint64_t j = 0; j < row_width; ++j) {
                    const int v = static_cast<int>((j * 17u + r * 29u + seed) % 97u) - 48;
                    f32_row[static_cast<std::size_t>(j)] = static_cast<float>(v) / 2048.0F;
                }
                ofs.write(reinterpret_cast<const char*>(f32_row.data()),
                          static_cast<std::streamsize>(f32_row.size() * sizeof(float)));
                written += f32_row.size() * sizeof(float);
            }
        } else if (t.name == "blk.0.exp_probs_b.bias") {
            f32_row.assign(static_cast<std::size_t>(row_width), 0.0F);
            ofs.write(reinterpret_cast<const char*>(f32_row.data()),
                      static_cast<std::streamsize>(f32_row.size() * sizeof(float)));
            written = f32_row.size() * sizeof(float);
        } else {
            const float scale = 1.0F / (t.name == "token_embd.weight" ? 64.0F : 256.0F);
            const std::uint16_t d_f16 = ggml_fp32_to_fp16(scale);
            const float d_eff = ggml_fp16_to_fp32(d_f16);
            const std::uint64_t n_blocks = row_width / 32u;
            if (t.ggml_type == 2u) {
                row_buf.resize(static_cast<std::size_t>(n_blocks * 18u));
            } else {
                f32_row.resize(static_cast<std::size_t>(row_width));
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

struct ObserverCapture {
    int calls = 0;
    int last_layer_id = -1;
    std::vector<int> ids;
};

void CaptureObserver(void* ctx, int layer_id, const int* expert_ids, int count) {
    auto* cap = static_cast<ObserverCapture*>(ctx);
    ++cap->calls;
    cap->last_layer_id = layer_id;
    cap->ids.insert(cap->ids.end(), expert_ids, expert_ids + count);
}

// Independent single-token adaptive execution oracle using the same Q4 pair/down microkernels.
void ReferenceEvaluateAdaptive(const cm::Layer& l, int m, const float* x, float* y,
                               std::vector<int>& expected_observer_ids,
                               am::Counters& expected_counters) {
    constexpr int kSlots = 1 + am::kMaxSelected;
    const auto& bank = *l.bank;
    const int h_blocks = bank.ffn_dim / 32;
    const auto pair = bank.down_had32 ? sonder_routed_moe_pair_had32_avx2 : sonder_routed_moe_pair_avx2;

    RoutedMoeWorkspace ws;
    ws.Ensure(static_cast<std::size_t>(m), kSlots, pd::width, bank.ffn_dim);
    std::array<am::Selection, 8> routes{};

    for (int tok = 0; tok < m; ++tok) {
        pd::Route r{};
        auto* x_q8 = ws.x_q8.data() + static_cast<std::size_t>(tok * pd::blocks);
        REQUIRE(pd::Fused(l.router, x + static_cast<std::size_t>(tok * pd::width),
                          l.gamma, l.epsilon, 2, x_q8, r));
        REQUIRE(am::SelectLogits(
            std::span<const float>(r.logits, static_cast<std::size_t>(l.router.experts)),
            l.adaptive_policy, routes[static_cast<std::size_t>(tok)]));
        const auto& sel = routes[static_cast<std::size_t>(tok)];
        for (int k = 0; k < sel.count; ++k) {
            expected_observer_ids.push_back(1 + sel.ids[static_cast<std::size_t>(k)]);
        }
        for (int slot = 0; slot <= sel.count; ++slot) {
            const int id = slot ? (1 + sel.ids[static_cast<std::size_t>(slot - 1)]) : 0;
            for (int tile = 0; tile < h_blocks; ++tile) {
                pair(bank.experts[static_cast<std::size_t>(id)].gate_up.data() + tile * 4 * pd::blocks,
                     x_q8, pd::blocks,
                     ws.h_q8.data() + static_cast<std::size_t>((tok * kSlots + slot) * h_blocks + tile));
            }
        }
        for (int panel = 0; panel < pd::width / 8; ++panel) {
            float* dst = y + static_cast<std::size_t>(tok * pd::width + panel * 8);
            for (int slot = 0; slot <= sel.count; ++slot) {
                const int id = slot ? (1 + sel.ids[static_cast<std::size_t>(slot - 1)]) : 0;
                const float w = slot ? sel.weights[static_cast<std::size_t>(slot - 1)] : l.shared_weight;
                sonder_routed_moe_down_avx2(
                    bank.experts[static_cast<std::size_t>(id)].down.data() + panel * h_blocks,
                    ws.h_q8.data() + static_cast<std::size_t>((tok * kSlots + slot) * h_blocks),
                    h_blocks, dst, w, slot != 0);
            }
        }
    }
    expected_counters.ObserveBatch(
        std::span<const am::Selection>(routes.data(), static_cast<std::size_t>(m)));
}

}  // namespace

TEST_CASE("adaptive_top_p_cpu_moe: cpu_moe Layer adaptive k=1..4 parity, observer, counters, and fail-closed") {
    if (!HasRoutedMoeAvx2Support()) {
        return;
    }

    constexpr int kDim = pd::width;
    constexpr int kFfn = 128;
    constexpr int kRouted = 8;
    constexpr int kExperts = 1 + kRouted;

    XorShift32 rng{3302u};
    std::vector<float> input(8 * kDim);
    rng.Fill(input, 1.0F);

    std::vector<std::vector<float>> gates(kExperts), ups(kExperts), downs(kExperts);
    std::vector<const float*> gp(kExperts), up_p(kExperts), dp(kExperts);
    for (int e = 0; e < kExperts; ++e) {
        gates[static_cast<std::size_t>(e)].resize(static_cast<std::size_t>(kFfn) * kDim);
        ups[static_cast<std::size_t>(e)].resize(static_cast<std::size_t>(kFfn) * kDim);
        downs[static_cast<std::size_t>(e)].resize(static_cast<std::size_t>(kDim) * kFfn);
        rng.Fill(gates[static_cast<std::size_t>(e)], 0.03F);
        rng.Fill(ups[static_cast<std::size_t>(e)], 0.03F);
        rng.Fill(downs[static_cast<std::size_t>(e)], 0.04F);
        gp[static_cast<std::size_t>(e)] = gates[static_cast<std::size_t>(e)].data();
        up_p[static_cast<std::size_t>(e)] = ups[static_cast<std::size_t>(e)].data();
        dp[static_cast<std::size_t>(e)] = downs[static_cast<std::size_t>(e)].data();
    }

    std::vector<float> cal(static_cast<std::size_t>(kRoutedMoeCal) * kDim);
    std::vector<float> r2(static_cast<std::size_t>(kExperts) * kRoutedMoeCal, 1.0F);
    rng.Fill(cal, 1.0F);

    std::vector<float> rows(static_cast<std::size_t>(kRouted) * kDim);
    std::vector<float> gamma(kDim);
    rng.Fill(rows, 0.25F);
    for (float& g : gamma) g = 1.0F + rng.Uniform(0.1F);

    RoutedMoeTeam one(1), two(2), four(4);
    cm::Scratch scratch;

    for (bool had32 : {false, true}) {
        RoutedMoeLayerPacked bank;
        RoutedMoeFitResult fit_gu{}, fit_dn{};
        if (!had32) {
            REQUIRE(PackRoutedMoeLayerRtn(kDim, kFfn, kExperts, gp, up_p, dp, bank));
            REQUIRE(FitRoutedMoeLayerCoupledScales(bank, gp, up_p, cal.data(), r2.data(), fit_gu));
        } else {
            REQUIRE(PackRoutedMoeLayerB5Had32(kDim, kFfn, kExperts, gp, up_p, dp,
                                              cal.data(), r2.data(), bank, fit_gu, fit_dn, true));
        }
        cm::Layer base_layer{};
        REQUIRE(cm::Prepare(base_layer, bank, rows, gamma, 1e-5F, 0.85F));
        CHECK_FALSE(base_layer.adaptive_enabled);

        // Default fixed top-2 execution stays bitwise identical across copies.
        std::vector<float> fixed_a(8 * kDim), fixed_b(8 * kDim);
        REQUIRE(cm::Evaluate(base_layer, 8, input.data(), fixed_a.data(), scratch, one));
        REQUIRE(cm::Evaluate(base_layer, 8, input.data(), fixed_b.data(), scratch, two));
        CHECK(std::memcmp(fixed_a.data(), fixed_b.data(), fixed_a.size() * sizeof(float)) == 0);

        for (am::Policy pol : {am::Policy{0.20F, 1, 4},
                               am::Policy{0.75F, 1, 4},
                               am::Policy{0.99F, 1, 4},
                               am::Policy{0.90F, 1, 1},
                               am::Policy{0.95F, 2, 3}}) {
            for (int m : {1, 2, 4, 8}) {
                am::Counters counters;
                ObserverCapture cap{};
                cm::Layer layer = base_layer;
                layer.layer_id = 3;
                layer.adaptive_enabled = true;
                layer.adaptive_policy = pol;
                layer.adaptive_counters = &counters;
                layer.route_observer = &CaptureObserver;
                layer.route_observer_ctx = &cap;

                std::vector<float> ref(static_cast<std::size_t>(m) * kDim, 0.0F);
                std::vector<int> ref_obs;
                am::Counters ref_counters;
                ReferenceEvaluateAdaptive(layer, m, input.data(), ref.data(), ref_obs, ref_counters);

                std::vector<float> got1(static_cast<std::size_t>(m) * kDim, 0.0F);
                cm::Phase prof{};
                REQUIRE(cm::Evaluate(layer, m, input.data(), got1.data(), scratch, one, cm::Path::Fused, &prof));
                CHECK(std::memcmp(ref.data(), got1.data(), got1.size() * sizeof(float)) == 0);
                CHECK(cap.calls == 1);
                CHECK(cap.last_layer_id == 3);
                CHECK(cap.ids == ref_obs);
                CHECK(cap.ids.size() <= 32u);

                const am::Snapshot snap = counters.Read();
                const am::Snapshot rsnap = ref_counters.Read();
                CHECK(snap.tokens == rsnap.tokens);
                CHECK(snap.active_experts == rsnap.active_experts);
                CHECK(snap.one_expert_fast_path_hits == rsnap.one_expert_fast_path_hits);
                CHECK(snap.deep_blend_hits == rsnap.deep_blend_hits);
                CHECK(snap.threshold_shortfall_hits == rsnap.threshold_shortfall_hits);

                // Multi-thread (2T, 4T) and prefetch path (T1, T0) bitwise determinism.
                layer.adaptive_counters = nullptr;
                layer.route_observer = nullptr;
                for (RoutedMoeTeam* team : {&two, &four}) {
                    for (cm::Path path : {cm::Path::Fused, cm::Path::T1, cm::Path::T0}) {
                        std::vector<float> got_mt(static_cast<std::size_t>(m) * kDim, 0.0F);
                        REQUIRE(cm::Evaluate(layer, m, input.data(), got_mt.data(), scratch, *team, path));
                        CHECK(std::memcmp(ref.data(), got_mt.data(), got_mt.size() * sizeof(float)) == 0);
                    }
                }
            }
        }

        // Invalid adaptive policy fails closed without recording counters.
        am::Counters err_counters;
        std::vector<float> dummy(kDim, 0.0F);
        for (am::Policy bad_pol : {am::Policy{0.0F, 1, 4},
                                   am::Policy{1.05F, 1, 4},
                                   am::Policy{0.75F, 0, 4},
                                   am::Policy{0.75F, 3, 2},
                                   am::Policy{0.75F, 1, 5}}) {
            cm::Layer bad = base_layer;
            bad.adaptive_enabled = true;
            bad.adaptive_policy = bad_pol;
            bad.adaptive_counters = &err_counters;
            CHECK_FALSE(cm::Evaluate(bad, 1, input.data(), dummy.data(), scratch, one));
        }
        CHECK(err_counters.Read().tokens == 0u);
    }
}

TEST_CASE("adaptive_top_p_cpu_moe: served GLM4MoE opt-in load, fixed top-2 default, telemetry, and fallbacks") {
    ggml_cpu_init();

    // 1. Option validation (CPU-arch independent).
    {
        LoadOptions lo;
        CHECK(ValidateContextOptions(lo).ok());
        lo.moe_adaptive_top_p = 0.75F;
        lo.moe_adaptive_max_k = 4;
        CHECK(ValidateContextOptions(lo).ok());
        lo.moe_adaptive_top_p = -0.01F;
        CHECK(ValidateContextOptions(lo).code == ErrorCode::kInvalidArgument);
        lo.moe_adaptive_top_p = 1.01F;
        CHECK(ValidateContextOptions(lo).code == ErrorCode::kInvalidArgument);
        lo.moe_adaptive_top_p = std::numeric_limits<float>::quiet_NaN();
        CHECK(ValidateContextOptions(lo).code == ErrorCode::kInvalidArgument);
        lo.moe_adaptive_top_p = 0.75F;
        lo.moe_adaptive_max_k = -1;
        CHECK(ValidateContextOptions(lo).code == ErrorCode::kInvalidArgument);
        lo.moe_adaptive_max_k = 5;
        CHECK(ValidateContextOptions(lo).code == ErrorCode::kInvalidArgument);

        si::LlamaCppBackendOptions bo;
        CHECK(si::validate_llamacpp_options(bo).ok());
        bo.moe_adaptive_top_p = 0.85F;
        bo.moe_adaptive_max_k = 3;
        CHECK(si::validate_llamacpp_options(bo).ok());
        bo.moe_adaptive_top_p = 1.5F;
        CHECK(si::validate_llamacpp_options(bo).code() == si::ErrorCode::invalid_argument);
        bo.moe_adaptive_top_p = 0.75F;
        bo.moe_adaptive_max_k = 6;
        CHECK(si::validate_llamacpp_options(bo).code() == si::ErrorCode::invalid_argument);
    }

    // 2. Commutative multi-model snapshot aggregation.
    {
        ModelBackendStatsSnapshot s_a{};
        s_a.adaptive_cpu_moe.requested = true;
        s_a.adaptive_cpu_moe.effective = true;
        s_a.adaptive_cpu_moe.top_p = 0.75F;
        s_a.adaptive_cpu_moe.max_k = 4;
        s_a.adaptive_cpu_moe.tokens = 10u;
        s_a.adaptive_cpu_moe.active_experts = 25u;
        s_a.adaptive_cpu_moe.k1_hits = 3u;
        s_a.adaptive_cpu_moe.k3_4_hits = 5u;
        s_a.adaptive_cpu_moe.shortfall_hits = 2u;

        ModelBackendStatsSnapshot s_b{};
        s_b.adaptive_cpu_moe.requested = false;
        s_b.adaptive_cpu_moe.effective = false;
        s_b.adaptive_cpu_moe.fallback_reason = "disabled";

        const std::array<ModelBackendStatsSnapshot, 2> ab{s_a, s_b};
        const std::array<ModelBackendStatsSnapshot, 2> ba{s_b, s_a};
        const auto agg_ab = AggregateModelBackendStats(ab);
        const auto agg_ba = AggregateModelBackendStats(ba);
        CHECK(agg_ab.adaptive_cpu_moe.requested);
        CHECK(agg_ab.adaptive_cpu_moe.effective);
        CHECK(agg_ab.adaptive_cpu_moe.tokens == 10u);
        CHECK(agg_ab.adaptive_cpu_moe.active_experts == 25u);
        CHECK(agg_ab.adaptive_cpu_moe.mean_active_k == doctest::Approx(2.5));
        CHECK(agg_ab.adaptive_cpu_moe.k1_hits == 3u);
        CHECK(agg_ab.adaptive_cpu_moe.k3_4_hits == 5u);
        CHECK(agg_ab.adaptive_cpu_moe.shortfall_hits == 2u);
        CHECK(agg_ab.adaptive_cpu_moe.fallback_reason.empty());
        CHECK(agg_ba.adaptive_cpu_moe.effective == agg_ab.adaptive_cpu_moe.effective);
        CHECK(agg_ba.adaptive_cpu_moe.mean_active_k == doctest::Approx(agg_ab.adaptive_cpu_moe.mean_active_k));
        CHECK(agg_ba.adaptive_cpu_moe.fallback_reason == agg_ab.adaptive_cpu_moe.fallback_reason);
    }

    if (!HasRoutedMoeAvx2Support()) {
        MESSAGE("Skipping AVX2 GLM4MoE live execution checks on non-AVX2 CPU");
        return;
    }

    TempDir tmp;
    const auto q4_path = WriteSyntheticGlm4MoeGguf(tmp, "glm4moe_si01_q4.gguf", /*f32_gate=*/false, /*experts=*/4u);
    const auto q4_e3_path = WriteSyntheticGlm4MoeGguf(tmp, "glm4moe_si01_e3.gguf", /*f32_gate=*/false, /*experts=*/3u);
    const auto f32_path = WriteSyntheticGlm4MoeGguf(tmp, "glm4moe_si01_f32.gguf", /*f32_gate=*/true, /*experts=*/4u);
    const std::vector<Token> prompt = {1, 3, 4, 5, 6, 7, 8, 9};

    GenerateRequest req;
    req.prompt = prompt;
    req.max_new_tokens = 6;
    req.sampling.temperature = 0.0F;

    LoadOptions base_opts;
    base_opts.model_path = PathToUtf8(q4_path);
    base_opts.n_ctx = 128;
    base_opts.n_batch = 64;
    base_opts.n_ubatch = 64;
    base_opts.n_gpu_layers = 0;
    base_opts.n_threads = 2;
    base_opts.use_mmap = false;
    base_opts.prefix_cache = false;

    // 3. Stock vs default fixed top-2 (moe_adaptive_top_p == 0.0F) preserves 100% greedy parity.
    std::vector<Token> stock_toks;
    {
        LlamaCppBackend stock_be;
        REQUIRE(stock_be.Load(base_opts).ok());
        REQUIRE(stock_be.Generate(req, [&](const TokenEvent& ev) {
            stock_toks.push_back(ev.token);
            return true;
        }).status.ok());
        CHECK_FALSE(stock_be.GetAdaptiveCpuMoeDiagnostics().requested);
        CHECK_FALSE(stock_be.GetAdaptiveCpuMoeDiagnostics().effective);
        CHECK(stock_be.GetAdaptiveCpuMoeDiagnostics().fallback_reason == "disabled");
        stock_be.Unload();
    }
    {
        LlamaCppBackend fixed_be;
        LoadOptions fixed_opts = base_opts;
        fixed_opts.enable_fused_q4_cpu_moe_swiglu = true;
        REQUIRE(fixed_be.Load(fixed_opts).ok());
        const auto ad = fixed_be.GetAdaptiveCpuMoeDiagnostics();
        CHECK_FALSE(ad.requested);
        CHECK_FALSE(ad.effective);
        CHECK(ad.tokens == 0u);
        CHECK(ad.fallback_reason == "disabled");

        std::vector<Token> fixed_toks;
        REQUIRE(fixed_be.Generate(req, [&](const TokenEvent& ev) {
            fixed_toks.push_back(ev.token);
            return true;
        }).status.ok());
        CHECK(fixed_toks == stock_toks);
        CHECK(fixed_be.GetFusedQ4CpuMoeDiagnostics().executed > 0u);
        CHECK(fixed_be.GetAdaptiveCpuMoeDiagnostics().tokens == 0u);
        fixed_be.Unload();
    }

    // 4. Opt-in adaptive Top-P (k=1 cap vs k=3 shortfall vs default max_k=4 + 3-expert clamping).
    {
        LlamaCppBackend k1_be;
        LoadOptions k1_opts = base_opts;
        k1_opts.enable_fused_q4_cpu_moe_swiglu = true;
        k1_opts.moe_adaptive_top_p = 0.75F;
        k1_opts.moe_adaptive_max_k = 1;
        REQUIRE(k1_be.Load(k1_opts).ok());
        std::vector<Token> toks;
        REQUIRE(k1_be.Generate(req, [&](const TokenEvent& ev) {
            toks.push_back(ev.token);
            return true;
        }).status.ok());
        REQUIRE(toks.size() == 6u);
        const auto ad = k1_be.GetAdaptiveCpuMoeDiagnostics();
        CHECK(ad.requested);
        CHECK(ad.effective);
        CHECK(ad.top_p == doctest::Approx(0.75F));
        CHECK(ad.min_k == 1);
        CHECK(ad.max_k == 1);
        CHECK(ad.fallback_reason.empty());
        // 1 tail-prompt m=1 step + 5 decode m=1 steps = 6 evaluated token rows.
        CHECK(k1_be.GetFusedQ4CpuMoeDiagnostics().executed == 6u);
        CHECK(ad.tokens == 6u);
        CHECK(ad.active_experts == 6u);
        CHECK(ad.k1_hits == 6u);
        CHECK(ad.k3_4_hits == 0u);
        CHECK(ad.mean_active_k == doctest::Approx(1.0));
        k1_be.Unload();
        CHECK(k1_be.GetAdaptiveCpuMoeDiagnostics().tokens == 0u);
        CHECK_FALSE(k1_be.GetAdaptiveCpuMoeDiagnostics().effective);
    }
    {
        LlamaCppBackend sf_be;
        LoadOptions sf_opts = base_opts;
        sf_opts.enable_fused_q4_cpu_moe_swiglu = true;
        sf_opts.moe_adaptive_top_p = 1.0F;
        sf_opts.moe_adaptive_max_k = 3;
        REQUIRE(sf_be.Load(sf_opts).ok());
        std::vector<Token> toks;
        REQUIRE(sf_be.Generate(req, [&](const TokenEvent& ev) {
            toks.push_back(ev.token);
            return true;
        }).status.ok());
        const auto ad = sf_be.GetAdaptiveCpuMoeDiagnostics();
        CHECK(ad.effective);
        CHECK(ad.max_k == 3);
        CHECK(sf_be.GetFusedQ4CpuMoeDiagnostics().executed == 6u);
        CHECK(ad.tokens == 6u);
        CHECK(ad.k3_4_hits == 6u);
        CHECK(ad.shortfall_hits == 6u);
        CHECK(ad.mean_active_k == doctest::Approx(3.0));
        sf_be.Unload();
    }
    {
        // 3-routed-expert model with default max_k (0 -> 4) clamps layer max_k cleanly to 3.
        LlamaCppBackend e3_be;
        LoadOptions e3_opts = base_opts;
        e3_opts.model_path = PathToUtf8(q4_e3_path);
        e3_opts.enable_fused_q4_cpu_moe_swiglu = true;
        e3_opts.moe_adaptive_top_p = 0.75F;
        e3_opts.moe_adaptive_max_k = 0;
        REQUIRE(e3_be.Load(e3_opts).ok());
        const auto ad0 = e3_be.GetAdaptiveCpuMoeDiagnostics();
        CHECK(ad0.effective);
        CHECK(ad0.max_k == 3);
        std::vector<Token> toks;
        REQUIRE(e3_be.Generate(req, [&](const TokenEvent& ev) {
            toks.push_back(ev.token);
            return true;
        }).status.ok());
        CHECK(e3_be.GetFusedQ4CpuMoeDiagnostics().executed == 6u);
        CHECK(e3_be.GetAdaptiveCpuMoeDiagnostics().tokens == 6u);
        e3_be.Unload();
    }

    // 5. Negative controls & fallback diagnostics.
    {
        // Adaptive requested while fused Q4 CPU MoE is disabled -> fused_q4_cpu_moe_disabled.
        LlamaCppBackend no_fused_be;
        LoadOptions opts = base_opts;
        opts.enable_fused_q4_cpu_moe_swiglu = false;
        opts.moe_adaptive_top_p = 0.75F;
        REQUIRE(no_fused_be.Load(opts).ok());
        const auto ad = no_fused_be.GetAdaptiveCpuMoeDiagnostics();
        CHECK(ad.requested);
        CHECK_FALSE(ad.effective);
        CHECK(ad.fallback_reason == "fused_q4_cpu_moe_disabled");
        no_fused_be.Unload();

        // vocab_only fallback.
        LlamaCppBackend vocab_be;
        LoadOptions vopts = base_opts;
        vopts.vocab_only = true;
        vopts.enable_fused_q4_cpu_moe_swiglu = true;
        vopts.moe_adaptive_top_p = 0.75F;
        REQUIRE(vocab_be.Load(vopts).ok());
        const auto vd = vocab_be.GetAdaptiveCpuMoeDiagnostics();
        CHECK(vd.requested);
        CHECK_FALSE(vd.effective);
        CHECK(vd.fallback_reason == "vocab_only");
        vocab_be.Unload();

        // Unsupported F32 expert gate fallback.
        LlamaCppBackend f32_be;
        LoadOptions fopts = base_opts;
        fopts.model_path = PathToUtf8(f32_path);
        fopts.enable_fused_q4_cpu_moe_swiglu = true;
        fopts.moe_adaptive_top_p = 0.75F;
        REQUIRE(f32_be.Load(fopts).ok());
        const auto fd = f32_be.GetAdaptiveCpuMoeDiagnostics();
        CHECK(fd.requested);
        CHECK_FALSE(fd.effective);
        CHECK(fd.fallback_reason == "expected_q4_0_experts");
        f32_be.Unload();
    }

    // 6. Core backend adapter + loopback /v1/sonder/health telemetry export & closed-schema preservation.
    {
        si::LlamaCppBackendOptions bopts;
        bopts.model_dirs = {PathToUtf8(tmp.path())};
        bopts.gpu_layers = 0;
        bopts.threads = 2;
        bopts.context_length = 128;
        bopts.batch_size = 64;
        bopts.ubatch_size = 64;
        bopts.use_mmap = false;
        bopts.prefix_cache = false;
        bopts.enable_fused_q4_cpu_moe_swiglu = true;
        bopts.moe_adaptive_top_p = 0.75F;
        bopts.moe_adaptive_max_k = 4;

        auto core = si::make_llamacpp_backend(bopts);
        REQUIRE(core != nullptr);
        si::ModelLoadOptions mlo;
        mlo.model = "glm4moe_si01_q4.gguf";
        auto loaded = core->load_model(mlo);
        REQUIRE_MESSAGE(loaded.ok(), loaded.status().message());
        auto model = loaded.value();

        si::GenerateRequest gin;
        gin.prompt = "hello";
        gin.sampling.max_tokens = 4;
        gin.sampling.temperature = 0.0F;
        auto gen_res = model->generate(gin, {}, {});
        REQUIRE_MESSAGE(gen_res.ok(), gen_res.status().message());

        const auto rt = core->runtime_status();
        REQUIRE(rt.has_value());
        REQUIRE(rt->diagnostics.has_value());
        const auto* fused_v = rt->diagnostics->find("fused_q4_cpu_moe_swiglu");
        REQUIRE(fused_v != nullptr);
        CHECK(fused_v->as_object().size() == 7u);

        const auto* ad_v = rt->diagnostics->find("adaptive_top_p_cpu_moe");
        REQUIRE(ad_v != nullptr);
        REQUIRE(ad_v->is_object());
        const auto& ad_obj = ad_v->as_object();
        REQUIRE(ad_obj.find("requested") != nullptr);
        REQUIRE(ad_obj.find("effective") != nullptr);
        REQUIRE(ad_obj.find("top_p") != nullptr);
        REQUIRE(ad_obj.find("max_k") != nullptr);
        REQUIRE(ad_obj.find("tokens") != nullptr);
        REQUIRE(ad_obj.find("mean_active_k") != nullptr);
        REQUIRE(ad_obj.find("k1_hits") != nullptr);
        REQUIRE(ad_obj.find("k3_4_hits") != nullptr);
        REQUIRE(ad_obj.find("shortfall_hits") != nullptr);
        CHECK(ad_obj.find("requested")->as_bool());
        CHECK(ad_obj.find("effective")->as_bool());
        CHECK(ad_obj.find("top_p")->as_double() == doctest::Approx(0.75));
        CHECK(ad_obj.find("max_k")->as_int() == 4);
        CHECK(ad_obj.find("tokens")->as_uint() > 0u);
        CHECK(ad_obj.find("mean_active_k")->as_double() >= 1.0);
        CHECK(ad_obj.find("mean_active_k")->as_double() <= 4.0);

#if defined(SONDER_HAS_SERVER)
        srv::ServerOptions sopts;
        sopts.host = "127.0.0.1";
        sopts.port = 0;
        sopts.token = "si01-health-token";
        sopts.backend_instance = core;
        sopts.models = {"glm4moe_si01_q4.gguf"};
        sopts.device = "cpu:0";
        sopts.scheduler = srv::SchedulerPolicy::off;

        srv::Server server(sopts);
        const auto st = server.start();
        REQUIRE_MESSAGE(st.ok(), st.message());

        net::HttpRequest hreq;
        hreq.method = "GET";
        hreq.host = "127.0.0.1";
        hreq.port = server.port();
        hreq.target = "/v1/sonder/health";
        hreq.headers = {{"Authorization", "Bearer " + sopts.token}};
        std::string body;
        const auto hres = net::http_request_buffered(hreq, body);
        server.stop();
        REQUIRE_MESSAGE(hres.ok(), hres.status().message());
        CHECK(hres.value().status == 200);

        const auto parsed = json::parse(body);
        REQUIRE(parsed.ok());
        const auto* top_diag = parsed.value().as_object().find("diagnostics");
        REQUIRE(top_diag != nullptr);
        REQUIRE(top_diag->is_object());
        const auto* top_ad = top_diag->as_object().find("adaptive_top_p_cpu_moe");
        REQUIRE(top_ad != nullptr);
        REQUIRE(top_ad->is_object());
        CHECK(top_ad->as_object().find("effective")->as_bool());
        CHECK(top_ad->as_object().find("mean_active_k")->as_double() >= 1.0);
        CHECK(top_ad->as_object().find("k1_hits") != nullptr);
        CHECK(top_ad->as_object().find("k3_4_hits") != nullptr);
        CHECK(top_ad->as_object().find("shortfall_hits") != nullptr);
#endif
    }
}
