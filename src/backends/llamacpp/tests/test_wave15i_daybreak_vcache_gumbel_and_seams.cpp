// Wave-15I comprehensive CPU-only regression & integration tests:
//   - Daybreak SI-01: Scalar Q4_0 leading -inf mask followed by finite suffix matches AVX2
//   - (SI-02, SI-03, SI-06 production helpers are tested directly in src/server/tests/test_server_wave15i.cpp)
//   - (SI-04, SI-05 live backend/adapter tests are in test_wave15g_integration.cpp)
//   - Wave-15I B=2..4 Had32 (w21_b5) & row-major Q4_0 (w21_q4) 0-bit parity + cpu_moe::Evaluate Had32 M=2..4 parity
//   - Wave-15H A1_atanh Gumbel-Max + Top-4 (w21_head_gumbel / SampleFusedQ8HeadGumbel) + 1T==2T==4T determinism
//   - Wave-21 Lane03 TryWave15iHead stage-order, min_p pruning, FP32 fallback & guard rejection
//   - Win32 asymmetric 96 MiB 3D V-Cache RelationCache topology parser (synthetic, unaligned 48B core, live read-only)
//   - Lane07 richgate_sha256 validation (incl. orphan rejection) + CplmHead richgate_active/schema/sha256 diagnostics
//   - Lane08 VulkanIgpuPin identity matcher contract
//   - Orphan #2 CplmStatsWorker owned opt-in live scoring + stats_worker_calls() parity + reload reset
//   - Orphan #9 Ocsr14Decoder4T owned opt-in reuse across .ocsr14 sidecar loads + tamper fail-closed + recovery

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <string_view>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "cplm_sidecar.hpp"
#include "ggml.h"
#include "ocsr14_unpack.hpp"
#include "routed_cpu_moe.hpp"
#include "routed_moe_swiglu.hpp"
#include "shared_prefix_gqa_decode.hpp"
#include "sonder/inference/vulkan_igpu_pin.hpp"
#include "vcache_topology.hpp"

#if defined(SONDER_WAVE15I)
#include "wave15i_head.hpp"
#include "wave21.hpp"
#endif

namespace {

using namespace sonder::backends::llamacpp;
namespace si = sonder::inference;

struct Lcg {
    std::uint32_t s;
    explicit Lcg(std::uint32_t seed) : s(seed) {}
    std::uint32_t NextU32() {
        s = s * 1664525u + 1013904223u;
        return s;
    }
    float NextSigned() {
        return static_cast<float>(static_cast<std::int32_t>(NextU32() >> 8) - 8388608) / 8388608.0F;
    }
};

void AppendLe16(std::vector<std::uint8_t>& out, std::uint16_t v) {
    out.push_back(static_cast<std::uint8_t>(v & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFu));
}

void AppendLe32(std::vector<std::uint8_t>& out, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<std::uint8_t>((v >> (i * 8)) & 0xFFu));
}

void AppendLe64(std::vector<std::uint8_t>& out, std::uint64_t v) {
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<std::uint8_t>((v >> (i * 8)) & 0xFFu));
}

void AppendLeU16Vec(std::vector<std::uint8_t>& out, const std::vector<std::uint16_t>& v) {
    for (std::uint16_t x : v) AppendLe16(out, x);
}

void AppendLeI16Vec(std::vector<std::uint8_t>& out, const std::vector<std::int16_t>& v) {
    for (std::int16_t x : v) AppendLe16(out, std::bit_cast<std::uint16_t>(x));
}

void AppendLeU32Vec(std::vector<std::uint8_t>& out, const std::vector<std::uint32_t>& v) {
    for (std::uint32_t x : v) AppendLe32(out, x);
}

enum class EncForm { Direct, Mapped, High };

std::vector<std::uint8_t> EncodeAnsFrame(const std::vector<std::uint16_t>& vals, EncForm form) {
    constexpr std::uint32_t kMinState = 1u << 16;
    const std::size_t n = vals.size();
    std::array<std::uint16_t, 256> lut{};
    for (std::uint32_t i = 0; i < 256; ++i) lut[i] = static_cast<std::uint16_t>(i);
    std::vector<std::uint8_t> syms;
    std::vector<std::uint8_t> extra;
    if (form == EncForm::High) {
        extra.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            extra[i] = static_cast<std::uint8_t>(vals[i] & 0xFFu);
            syms.push_back(static_cast<std::uint8_t>(vals[i] >> 8));
        }
    } else if (form == EncForm::Mapped) {
        std::vector<std::uint32_t> hist(65536u, 0u);
        for (std::uint16_t v : vals) ++hist[v];
        std::vector<std::uint16_t> order(65536u);
        std::iota(order.begin(), order.end(), static_cast<std::uint16_t>(0));
        std::stable_sort(order.begin(), order.end(), [&](std::uint16_t a, std::uint16_t b) {
            return hist[a] > hist[b];
        });
        std::vector<std::uint8_t> remap(65536u, 255u);
        for (std::uint32_t i = 0; i < 255u; ++i) {
            lut[i] = order[i];
            remap[order[i]] = static_cast<std::uint8_t>(i);
        }
        for (std::uint16_t v : vals) {
            const std::uint8_t s = remap[v];
            syms.push_back(s);
            if (s == 255u) AppendLe16(extra, v);
        }
    } else {
        for (std::uint16_t v : vals) {
            if (v < 255u) syms.push_back(static_cast<std::uint8_t>(v));
            else {
                syms.push_back(255u);
                AppendLe16(extra, v);
            }
        }
    }
    while ((syms.size() & 63u) != 0u) syms.push_back(0u);
    std::array<std::uint32_t, 256> raw_cnt{};
    for (std::uint8_t s : syms) ++raw_cnt[s];
    std::array<std::uint16_t, 256> freq{};
    const std::uint32_t total = static_cast<std::uint32_t>(syms.size());
    std::uint32_t sum_f = 0u;
    if (total == 0u) {
        freq[0] = 4096u;
        sum_f = 4096u;
    } else {
        int largest_s = 0;
        for (std::uint32_t s = 0; s < 256u; ++s) {
            if (raw_cnt[s] > 0u) {
                const std::uint32_t f = std::max<std::uint32_t>(
                    1u, static_cast<std::uint32_t>((static_cast<std::uint64_t>(raw_cnt[s]) * 4096ULL) / total));
                freq[s] = static_cast<std::uint16_t>(f);
                sum_f += f;
                if (raw_cnt[s] > raw_cnt[static_cast<std::size_t>(largest_s)]) largest_s = static_cast<int>(s);
            }
        }
        if (sum_f < 4096u) {
            freq[static_cast<std::size_t>(largest_s)] =
                static_cast<std::uint16_t>(freq[static_cast<std::size_t>(largest_s)] + (4096u - sum_f));
        } else {
            while (sum_f > 4096u) {
                for (std::uint32_t s = 0; s < 256u && sum_f > 4096u; ++s) {
                    if (freq[s] > 1u) { --freq[s]; --sum_f; }
                }
            }
        }
    }
    std::array<std::uint32_t, 256> cum{};
    std::uint32_t acc = 0u;
    for (std::uint32_t s = 0; s < 256u; ++s) { cum[s] = acc; acc += freq[s]; }
    std::array<std::uint32_t, 64> states{};
    states.fill(kMinState);
    std::vector<std::uint16_t> words_rev;
    for (std::size_t i = syms.size(); i > 0u; --i) {
        const std::size_t idx = i - 1u;
        const std::size_t lane = idx & 63u;
        const std::uint8_t s = syms[idx];
        const std::uint32_t f = freq[s];
        const std::uint32_t c = cum[s];
        std::uint32_t x = states[lane];
        if (static_cast<std::uint64_t>(x) >= (static_cast<std::uint64_t>(f) << 20)) {
            words_rev.push_back(static_cast<std::uint16_t>(x & 0xFFFFu));
            x >>= 16;
        }
        states[lane] = ((x / f) << 12) + c + (x % f);
    }
    std::reverse(words_rev.begin(), words_rev.end());
    std::vector<std::uint8_t> out;
    AppendLe32(out, static_cast<std::uint32_t>(words_rev.size() * 2u));
    AppendLe32(out, static_cast<std::uint32_t>(extra.size()));
    for (std::uint16_t f : freq) AppendLe16(out, f);
    for (std::uint16_t l : lut) AppendLe16(out, l);
    for (std::uint32_t st : states) AppendLe32(out, st);
    for (std::uint16_t w : words_rev) AppendLe16(out, w);
    out.insert(out.end(), extra.begin(), extra.end());
    return out;
}

std::vector<std::uint8_t> BuildMiniOcsr14Blob(std::uint16_t target_tok, std::uint16_t code_val,
                                              std::uint64_t* out_raw_bytes,
                                              std::string* out_tok_sha,
                                              std::string* out_payload_sha) {
    constexpr std::uint32_t kV = kOcsr14VocabSize;
    Ocsr14UnpackedGroup gbi, gsk, gun;
    gbi.is_uni = false;
    gbi.prev_offsets.assign(kV + 1u, 0u);
    for (std::uint32_t b = 11u; b <= kV; ++b) gbi.prev_offsets[b] = 1u;
    gbi.keys = {20u}; gbi.rows = 1u; gbi.indptr = {0u, 1u}; gbi.ids = {target_tok}; gbi.codes = {code_val}; gbi.nnz = 1u;
    gsk = gbi;
    gun.is_uni = true; gun.keys = {20u}; gun.rows = 1u; gun.indptr = {0u, 1u}; gun.ids = {target_tok}; gun.codes = {500u}; gun.nnz = 1u;
    std::vector<std::uint16_t> sip = {0u, 1u}, smem = {20u};
    std::vector<std::int16_t> sof(kV, -1); sof[20] = 0;

    std::vector<std::uint8_t> raw;
    AppendLeU32Vec(raw, gbi.indptr); AppendLeU32Vec(raw, gbi.prev_offsets);
    AppendLeU32Vec(raw, gsk.indptr); AppendLeU32Vec(raw, gsk.prev_offsets);
    AppendLeU32Vec(raw, gun.indptr);
    AppendLeU16Vec(raw, gbi.keys); AppendLeU16Vec(raw, gbi.ids); AppendLeU16Vec(raw, gbi.codes);
    AppendLeU16Vec(raw, gsk.keys); AppendLeU16Vec(raw, gsk.ids); AppendLeU16Vec(raw, gsk.codes);
    AppendLeU16Vec(raw, gun.ids); AppendLeU16Vec(raw, gun.keys); AppendLeU16Vec(raw, gun.codes);
    AppendLeU16Vec(raw, sip); AppendLeU16Vec(raw, smem); AppendLeI16Vec(raw, sof);
    const auto psha = Ocsr14Sha256(raw.data(), raw.size());
    std::array<std::uint8_t, 32> tok_sha{};
    tok_sha.fill(0x4Fu);

    std::vector<std::uint8_t> blob;
    blob.insert(blob.end(), {'O', 'C', 'S', 'R', '1', '4', 0x00u, 0x01u});
    AppendLe32(blob, kOcsr14ModeAns);
    AppendLe32(blob, 1u); AppendLe32(blob, 1u);
    AppendLe32(blob, 1u); AppendLe32(blob, 1u);
    AppendLe32(blob, 1u); AppendLe32(blob, 1u);
    AppendLe32(blob, 1u); AppendLe32(blob, 1u);
    blob.insert(blob.end(), tok_sha.begin(), tok_sha.end());
    blob.insert(blob.end(), psha.begin(), psha.end());

    auto enc_one = [&](const Ocsr14UnpackedGroup& g) {
        if (!g.is_uni) {
            std::vector<std::uint16_t> cnt(kV, 0u);
            cnt[10] = 1u;
            auto f = EncodeAnsFrame(cnt, EncForm::Direct);
            blob.insert(blob.end(), f.begin(), f.end());
        }
        auto fkd = EncodeAnsFrame({20u}, g.is_uni ? EncForm::Direct : EncForm::High);
        blob.insert(blob.end(), fkd.begin(), fkd.end());
        auto fl = EncodeAnsFrame({1u}, EncForm::Direct);
        blob.insert(blob.end(), fl.begin(), fl.end());
        auto fr = EncodeAnsFrame({static_cast<std::uint16_t>(kV + target_tok)}, g.is_uni ? EncForm::Mapped : EncForm::Direct);
        blob.insert(blob.end(), fr.begin(), fr.end());
        if (g.is_uni) {
            auto fd = EncodeAnsFrame({static_cast<std::uint16_t>(0u - 500u)}, EncForm::High);
            blob.insert(blob.end(), fd.begin(), fd.end());
        } else {
            auto fw = EncodeAnsFrame({code_val}, EncForm::Mapped);
            blob.insert(blob.end(), fw.begin(), fw.end());
            auto fd = EncodeAnsFrame({}, EncForm::Mapped);
            blob.insert(blob.end(), fd.begin(), fd.end());
        }
    };
    enc_one(gbi); enc_one(gsk); enc_one(gun);
    AppendLeU16Vec(blob, sip); AppendLeU16Vec(blob, smem); AppendLeI16Vec(blob, sof);

    if (out_raw_bytes) *out_raw_bytes = static_cast<std::uint64_t>(raw.size());
    if (out_tok_sha) *out_tok_sha = Ocsr14BytesToHex(tok_sha.data(), tok_sha.size());
    if (out_payload_sha) *out_payload_sha = Ocsr14BytesToHex(psha.data(), psha.size());
    return blob;
}

std::vector<std::uint8_t> BuildRansSafetensors(std::size_t d, std::size_t dc,
                                               const std::vector<std::uint8_t>& blob,
                                               const std::string& receipt_json_opt) {
    struct Entry { std::string name; std::string dtype; std::vector<std::uint64_t> shape; std::vector<std::uint8_t> data; };
    std::vector<Entry> entries;
    auto push_f32 = [&](std::string name, std::vector<std::uint64_t> shape, std::size_t n, float val) {
        std::vector<std::uint8_t> bytes(n * sizeof(float));
        for (std::size_t i = 0; i < n; ++i) std::memcpy(bytes.data() + i * 4u, &val, 4u);
        entries.push_back({std::move(name), "F32", std::move(shape), std::move(bytes)});
    };
    push_f32("cplm_head.q_sym_proj.weight", {dc, d}, dc * d, 0.01F);
    push_f32("cplm_head.k_sym_proj.weight", {dc, d}, dc * d, 0.01F);
    push_f32("cplm_head.q_sym_norm.weight", {dc}, dc, 1.0F);
    push_f32("cplm_head.k_sym_norm.weight", {dc}, dc, 1.0F);
    push_f32("cplm_head.w_copy_sym", {d}, d, 0.01F);
    push_f32("cplm_head.copy_sym_bias", {1u}, 1u, 0.0F);
    push_f32("cplm_head.k_sym_sink", {dc}, dc, 0.01F);
    push_f32("cplm_head.sink_sym_bias", {1u}, 1u, 0.0F);
    push_f32("cplm_head.q_ind_proj.weight", {dc, d}, dc * d, 0.01F);
    push_f32("cplm_head.k_ind_proj.weight", {dc, d}, dc * d, 0.01F);
    push_f32("cplm_head.q_ind_norm.weight", {dc}, dc, 1.0F);
    push_f32("cplm_head.k_ind_norm.weight", {dc}, dc, 1.0F);
    push_f32("cplm_head.w_copy_ind", {d}, d, 0.01F);
    push_f32("cplm_head.copy_ind_bias", {1u}, 1u, 0.0F);
    push_f32("cplm_head.k_ind_sink", {dc}, dc, 0.01F);
    push_f32("cplm_head.sink_ind_bias", {1u}, 1u, 0.0F);
    push_f32("cplm_head.sink_ind_len_scale", {1u}, 1u, 0.0F);
    push_f32("cplm_head.ssmax_ind", {1u}, 1u, 0.0F);
    push_f32("cplm_head.sfx_weights", {3u}, 3u, 0.0F);
    push_f32("cplm_head.raw_recency", {1u}, 1u, 0.0F);
    push_f32("cplm_head.router_gate_prior", {10u, 2u}, 20u, 0.0F);
    push_f32("cplm_head.router_gate_fc1.weight", {16u, 10u}, 160u, 0.0F);
    push_f32("cplm_head.router_gate_fc1.bias", {16u}, 16u, 0.0F);
    push_f32("cplm_head.router_gate_fc2.weight", {2u, 16u}, 32u, 0.0F);
    push_f32("cplm_head.novel_lex_gate_proj.weight", {1u, 15u}, 15u, 0.0F);
    push_f32("cplm_head.novel_lex_gate_proj.bias", {1u}, 1u, 0.0F);
    push_f32("cplm_head.raw_beta_skip", {1u}, 1u, 0.0F);
    entries.push_back({"cplm_head.lex_rans_v1_blob", "U8", {blob.size()}, blob});

    const auto bsha = Ocsr14Sha256(blob.data(), blob.size());
    const std::string bsha_hex = Ocsr14BytesToHex(bsha.data(), bsha.size());

    std::string meta = "{\"orrery_cplm_dim\":\"" + std::to_string(dc) + "\""
                       ",\"orrery_cplm_use_induction\":\"1\""
                       ",\"orrery_cplm_use_uncertainty_gate\":\"1\""
                       ",\"orrery_cplm_use_novel_lexical_mem\":\"1\""
                       ",\"orrery_cplm_use_mkn_backoff\":\"1\""
                       ",\"orrery_cplm_use_skip_bigram\":\"1\""
                       ",\"orrery_cplm_lex_format\":\"rans_v1\""
                       ",\"orrery_bos_token_id\":\"15\""
                       ",\"orrery_cplm_lex_rans_blob_sha256\":\"" + bsha_hex + "\"";
    if (!receipt_json_opt.empty()) {
        std::string esc;
        for (char c : receipt_json_opt) {
            if (c == '"' || c == '\\') esc.push_back('\\');
            esc.push_back(c);
        }
        meta += ",\"orrery_cplm_lex_receipt_json\":\"" + esc + "\"";
    }
    meta += "}";

    std::string hdr = "{\"__metadata__\":" + meta;
    std::uint64_t off = 0u;
    std::vector<std::uint8_t> payload;
    for (const auto& e : entries) {
        hdr += ",\"" + e.name + "\":{\"dtype\":\"" + e.dtype + "\",\"shape\":[";
        for (std::size_t i = 0; i < e.shape.size(); ++i) {
            if (i > 0u) hdr.push_back(',');
            hdr += std::to_string(e.shape[i]);
        }
        const std::uint64_t end = off + e.data.size();
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(end) + "]}";
        off = end;
        payload.insert(payload.end(), e.data.begin(), e.data.end());
    }
    hdr.push_back('}');
    std::vector<std::uint8_t> out;
    AppendLe64(out, static_cast<std::uint64_t>(hdr.size()));
    out.insert(out.end(), hdr.begin(), hdr.end());
    out.insert(out.end(), payload.begin(), payload.end());
    return out;
}

}  // namespace

TEST_CASE("wave15i SI-01: scalar Q4_0 leading -inf mask followed by finite suffix matches AVX2") {
    constexpr int kTotalCells = 8;
    constexpr std::uint64_t kRowBytes = 4u * 18u;
    constexpr std::uint64_t kKvStride1 = static_cast<std::uint64_t>(kGgmlQ8NumHkv) * kRowBytes;
    constexpr std::uint64_t kKvStride2 = kRowBytes;

    std::vector<std::uint8_t> k_buf(static_cast<std::size_t>(kTotalCells) * kKvStride1, 0u);
    std::vector<std::uint8_t> v_buf(static_cast<std::size_t>(kTotalCells) * kKvStride1, 0u);
    std::vector<float> q_buf(static_cast<std::size_t>(kGgmlQ8NumHq * kGgmlQ8HeadDim), 0.25F);
    const auto q4_from = ggml_get_type_traits(GGML_TYPE_Q4_0)->from_float_ref;
    std::vector<float> tile(kGgmlQ8HeadDim, 0.0F);

    // Cell 0 produces exact -inf logit (block 0: fp16 -inf 0xFC00, nibbles 0x99 -> code +1;
    // blocks 1..3: scale 0, nibbles 0x88 -> code 0), cell 1 is strictly finite.
    for (int h = 0; h < kGgmlQ8NumHkv; ++h) {
        std::uint8_t* k0 = k_buf.data() + 0u * kKvStride1 + h * kKvStride2;
        const std::uint16_t neg_inf_h = 0xFC00u;
        std::memcpy(k0, &neg_inf_h, 2u);
        std::memset(k0 + 2u, 0x99, 16u);
        for (int b = 1; b < 4; ++b) {
            std::memset(k0 + static_cast<std::size_t>(b) * 18u, 0, 2u);
            std::memset(k0 + static_cast<std::size_t>(b) * 18u + 2u, 0x88, 16u);
        }
        std::fill(tile.begin(), tile.end(), 0.5F);
        q4_from(tile.data(), v_buf.data() + 0u * kKvStride1 + h * kKvStride2, kGgmlQ8HeadDim);

        std::fill(tile.begin(), tile.end(), 0.25F);
        q4_from(tile.data(), k_buf.data() + 1u * kKvStride1 + h * kKvStride2, kGgmlQ8HeadDim);
        std::fill(tile.begin(), tile.end(), 1.25F);
        q4_from(tile.data(), v_buf.data() + 1u * kKvStride1 + h * kKvStride2, kGgmlQ8HeadDim);
    }

    std::int32_t prefix_ids[1] = {0};
    std::int32_t suffix_ids[1] = {1};
    std::vector<float> out_scalar(static_cast<std::size_t>(kGgmlQ8NumHq * kGgmlQ8HeadDim), 0.0F);
    std::vector<float> out_avx(out_scalar.size(), 0.0F);
    auto ws = std::make_unique<GgmlQ4SharedPrefixWorkspace>();

    GgmlQ4SharedPrefixBatch batch{};
    batch.n_agents = 1;
    batch.query = q_buf.data();
    batch.scale = 1.0F / std::sqrt(static_cast<float>(kGgmlQ8HeadDim));
    batch.k = {k_buf.data(), k_buf.size(), kKvStride1, kKvStride2, k_buf.size(), kTotalCells, 1};
    batch.v = {v_buf.data(), v_buf.size(), kKvStride1, kKvStride2, v_buf.size(), kTotalCells, 1};
    batch.prefix = {prefix_ids, 1};
    batch.suffix[0] = {suffix_ids, 1};

    batch.output = out_scalar.data();
    REQUIRE(ExecuteSharedPrefixGqaDecodeGgmlQ4_0(batch, *ws, nullptr, 1, /*allow_avx2=*/false));
    for (float y : out_scalar) {
        CHECK(std::isfinite(y));
        CHECK(y > 0.5F);
    }
    batch.output = out_avx.data();
    REQUIRE(ExecuteSharedPrefixGqaDecodeGgmlQ4_0(batch, *ws, nullptr, 1, /*allow_avx2=*/true));
    for (std::size_t i = 0; i < out_scalar.size(); ++i) {
        CHECK(out_scalar[i] == doctest::Approx(out_avx[i]).epsilon(1e-5F));
    }
}

TEST_CASE("wave15i Lane08: VulkanIgpuPin identity matcher contract") {
    using Pin = si::VulkanIgpuPin;
    const Pin::DeviceUuid uuid{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    const Pin::PciBdf bdf{0u, 0x0Au, 0u, 0u};
    const Pin pin{0x1586u, uuid, bdf};

    const Pin::Observed good{0x1002u, 0x1586u, true, uuid, bdf};
    CHECK(pin.matches_isolated_set(std::span<const Pin::Observed>(&good, 1)));

    // Empty / multi-device / wrong vendor / discrete / zero uuid / bad bdf must fail closed.
    CHECK_FALSE(pin.matches_isolated_set({}));
    const Pin::Observed two[2]{good, good};
    CHECK_FALSE(pin.matches_isolated_set(two));
    Pin::Observed bad_vendor = good; bad_vendor.vendor_id = 0x10DEu;
    CHECK_FALSE(pin.matches_isolated_set(std::span<const Pin::Observed>(&bad_vendor, 1)));
    Pin::Observed discrete = good; discrete.integrated = false;
    CHECK_FALSE(pin.matches_isolated_set(std::span<const Pin::Observed>(&discrete, 1)));
    Pin::Observed bad_bdf = good; bad_bdf.bdf = Pin::PciBdf{0u, 0x0Bu, 0u, 0u};
    CHECK_FALSE(pin.matches_isolated_set(std::span<const Pin::Observed>(&bad_bdf, 1)));
    Pin::Observed missing_bdf = good; missing_bdf.bdf.reset();
    CHECK_FALSE(pin.matches_isolated_set(std::span<const Pin::Observed>(&missing_bdf, 1)));
    Pin zero_uuid_pin{0x1586u, {}, bdf};
    CHECK_FALSE(zero_uuid_pin.matches_isolated_set(std::span<const Pin::Observed>(&good, 1)));
}

TEST_CASE("wave15i V-Cache topology: synthetic asymmetric/symmetric L3 buffers & live read-only query") {
#ifdef _WIN32
    auto make_cache_rec = [](std::uint16_t group, std::uint64_t mask, std::uint8_t level, std::uint32_t bytes) {
        std::vector<std::uint8_t> buf(sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX), 0u);
        auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data());
        info->Relationship = RelationCache;
        info->Size = static_cast<DWORD>(buf.size());
        info->Cache.Level = level;
        info->Cache.Associativity = 16;
        info->Cache.LineSize = 64;
        info->Cache.CacheSize = bytes;
        info->Cache.Type = CacheUnified;
        info->Cache.GroupMask.Group = group;
        info->Cache.GroupMask.Mask = static_cast<KAFFINITY>(mask);
        return buf;
    };
    auto make_core_rec = [](std::uint16_t group, std::uint64_t mask) {
        std::vector<std::uint8_t> buf(sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX), 0u);
        auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data());
        info->Relationship = RelationProcessorCore;
        info->Size = static_cast<DWORD>(buf.size());
        info->Processor.GroupCount = 1;
        info->Processor.GroupMask[0].Group = group;
        info->Processor.GroupMask[0].Mask = static_cast<KAFFINITY>(mask);
        return buf;
    };

    std::vector<std::uint8_t> cbuf, pbuf;
    auto c0 = make_cache_rec(0, 0xFFFull, 3, 96u * 1024u * 1024u);
    auto c1 = make_cache_rec(0, 0xFFF000ull, 3, 32u * 1024u * 1024u);
    cbuf.insert(cbuf.end(), c0.begin(), c0.end());
    cbuf.insert(cbuf.end(), c1.begin(), c1.end());
    for (int i = 0; i < 12; ++i) {
        auto cr = make_core_rec(0, std::uint64_t{3} << (i * 2));  // 2 SMT threads per core
        pbuf.insert(pbuf.end(), cr.begin(), cr.end());
    }

    const auto asym = ParseL3TopologyBuffers(cbuf.data(), cbuf.size(), pbuf.data(), pbuf.size());
    REQUIRE(asym.l3_domains.size() == 2u);
    CHECK(asym.asymmetric_vcache);
    CHECK(asym.vcache_domain_index == 0u);
    CHECK(asym.vcache_physical_core_cpus == std::vector<std::uint16_t>{0, 2, 4, 6, 8, 10});

    VcachePinConfig off_cfg{};
    CHECK(SelectVcacheWorkerCpus(asym, off_cfg, 4u).empty());
    VcachePinConfig on_cfg{true};
    std::uint16_t grp = 99;
    const auto picked = SelectVcacheWorkerCpus(asym, on_cfg, 4u, &grp);
    CHECK(grp == 0u);
    CHECK(picked == std::vector<std::uint16_t>{0, 2, 4, 6});

    // Symmetric 32 MiB + 32 MiB must NOT flag asymmetric_vcache.
    std::vector<std::uint8_t> sym_cbuf;
    auto s0 = make_cache_rec(0, 0xFFFull, 3, 32u * 1024u * 1024u);
    auto s1 = make_cache_rec(0, 0xFFF000ull, 3, 32u * 1024u * 1024u);
    sym_cbuf.insert(sym_cbuf.end(), s0.begin(), s0.end());
    sym_cbuf.insert(sym_cbuf.end(), s1.begin(), s1.end());
    const auto sym = ParseL3TopologyBuffers(sym_cbuf.data(), sym_cbuf.size(), pbuf.data(), pbuf.size());
    CHECK_FALSE(sym.asymmetric_vcache);

    // Compact 48-byte single-group RelationProcessorCore record in an unaligned buffer (buf + 1).
    constexpr std::size_t kProcOff = offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Processor);
    constexpr std::size_t kCompactCoreSz = kProcOff + sizeof(PROCESSOR_RELATIONSHIP);
    std::vector<std::uint8_t> unaligned_core(1u + kCompactCoreSz, 0u);
    {
        LOGICAL_PROCESSOR_RELATIONSHIP rel = RelationProcessorCore;
        DWORD sz = static_cast<DWORD>(kCompactCoreSz);
        PROCESSOR_RELATIONSHIP proc{};
        proc.GroupCount = 1;
        proc.GroupMask[0].Group = 0;
        proc.GroupMask[0].Mask = static_cast<KAFFINITY>(0x03ull);
        std::memcpy(unaligned_core.data() + 1u, &rel, sizeof(rel));
        std::memcpy(unaligned_core.data() + 1u + offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Size), &sz, sizeof(sz));
        std::memcpy(unaligned_core.data() + 1u + kProcOff, &proc, sizeof(proc));
    }
    const auto compact_asym = ParseL3TopologyBuffers(cbuf.data(), cbuf.size(),
                                                     unaligned_core.data() + 1u, kCompactCoreSz);
    REQUIRE(compact_asym.asymmetric_vcache);
    CHECK(compact_asym.vcache_physical_core_cpus == std::vector<std::uint16_t>{0});

    // Live host read-only query (zero GPU, zero affinity mutation).
    const auto live = QueryVcacheTopology();
    CHECK(!live.l3_domains.empty());
    if (live.asymmetric_vcache) {
        CHECK(live.max_l3_bytes > kVcacheThresholdBytes);
        CHECK(!live.vcache_physical_core_cpus.empty());
    }
#endif
}

#if defined(SONDER_WAVE15I)
TEST_CASE("wave15i B=2..4 w21_b5 & w21_q4 0-bit parity + cpu_moe::Evaluate Had32 parity") {
    if (!HasRoutedMoeAvx2Support()) return;
    Lcg rng{0x1510u};
    constexpr int kBlocks = 4;
    constexpr int kPanels = 8;
    constexpr int kRows = 16;

    // 1. Standalone w21_q4 row-major Q4_0 x Q8_0 B=2,3,4 vs B=1 (exact 0-bit parity).
    std::vector<Q4> q4w(static_cast<std::size_t>(kRows * kBlocks));
    for (auto& blk : q4w) {
        blk.d = 0x3800u;  // 0.5 in fp16
        for (auto& byte : blk.q) byte = static_cast<unsigned char>(rng.NextU32() & 0xFFu);
    }
    std::vector<std::vector<Act>> acts(4, std::vector<Act>(kBlocks));
    for (int b = 0; b < 4; ++b) {
        for (int k = 0; k < kBlocks; ++k) {
            acts[b][k].d = 0.05F + 0.01F * static_cast<float>(b + k);
            for (auto& c : acts[b][k].code) {
                c = static_cast<std::int8_t>(static_cast<int>(rng.NextU32() % 255u) - 127);
            }
        }
    }
    std::vector<std::vector<float>> ref_y(4, std::vector<float>(kRows, 0.0F));
    for (int b = 0; b < 4; ++b) {
        const Act* xp[1] = {acts[b].data()};
        float* yp[1] = {ref_y[b].data()};
        w21_q4(1, q4w.data(), xp, yp, kBlocks, kRows);
    }
    for (int batch : {2, 3, 4}) {
        std::vector<std::vector<float>> got(batch, std::vector<float>(kRows, 0.0F));
        const Act* xp[4]{};
        float* yp[4]{};
        for (int b = 0; b < batch; ++b) { xp[b] = acts[b].data(); yp[b] = got[b].data(); }
        w21_q4(batch, q4w.data(), xp, yp, kBlocks, kRows);
        for (int b = 0; b < batch; ++b) {
            CHECK(std::memcmp(got[b].data(), ref_y[b].data(), kRows * sizeof(float)) == 0);
        }
    }

    // 2. Standalone w21_b5 144B Had32 panels B=2,3,4 vs B=1 & RoutedMoeDownProjectMix (0-bit parity).
    std::vector<Panel> panels(static_cast<std::size_t>(kPanels * kBlocks));
    for (auto& p : panels) {
        for (int r = 0; r < 8; ++r) {
            p.d[r] = static_cast<std::uint16_t>(0x3400u + (rng.NextU32() & 0x03FFu));
            for (auto& byte : p.row[r].byte) byte = static_cast<std::uint8_t>(rng.NextU32() & 0xFFu);
        }
    }
    const float routes[4] = {0.7F, -0.3F, 1.1F, 0.25F};
    std::vector<std::vector<float>> b5_ref(4, std::vector<float>(kPanels * 8, 1.5F));
    for (int b = 0; b < 4; ++b) {
        for (int p = 0; p < kPanels; ++p) {
            RoutedMoeDownProjectMix(panels.data() + p * kBlocks, acts[b].data(), kBlocks,
                                    b5_ref[b].data() + p * 8, routes[b], /*add=*/true, /*allow_avx2=*/true);
        }
    }
    for (int batch : {2, 3, 4}) {
        std::vector<std::vector<float>> got(batch, std::vector<float>(kPanels * 8, 1.5F));
        const Act* xp[4]{};
        float* yp[4]{};
        for (int b = 0; b < batch; ++b) { xp[b] = acts[b].data(); yp[b] = got[b].data(); }
        w21_b5(batch, panels.data(), xp, yp, kBlocks, kPanels, routes, /*add=*/1);
        for (int b = 0; b < batch; ++b) {
            CHECK(std::memcmp(got[b].data(), b5_ref[b].data(), kPanels * 8 * sizeof(float)) == 0);
        }
    }

    // 3. Real cpu_moe::Evaluate M=2,3,4 vs M=1 Had32 0-bit parity with mixed winning experts.
    {
        namespace cm = sonder::backends::llamacpp::cpu_moe;
        constexpr int kW = sonder::backends::llamacpp::predispatch::width;
        constexpr int kFfn = 64;
        constexpr int kExp = 5;  // 1 shared + 4 routed
        RoutedMoeLayerPacked bank{};
        bank.dim = kW;
        bank.ffn_dim = kFfn;
        bank.num_experts = kExp;
        bank.down_had32 = true;
        bank.experts.resize(kExp);
        for (int e = 0; e < kExp; ++e) {
            bank.experts[e].gate_up.resize(static_cast<std::size_t>((kFfn / 8) * (kW / 32)));
            bank.experts[e].down.resize(static_cast<std::size_t>((kW / 8) * (kFfn / 32)));
            for (auto& pr : bank.experts[e].gate_up) {
                for (int r = 0; r < 8; ++r) {
                    pr.gd[r] = 0x3000u;
                    pr.ud[r] = 0x3000u;
                }
                for (auto& st : pr.stripe) {
                    for (int r = 0; r < 8; ++r) {
                        for (int b = 0; b < 4; ++b) {
                            st.g[r][b] = static_cast<std::uint8_t>(rng.NextU32() & 0xFFu);
                            st.u[r][b] = static_cast<std::uint8_t>(rng.NextU32() & 0xFFu);
                        }
                    }
                }
            }
            for (auto& pn : bank.experts[e].down) {
                for (int r = 0; r < 8; ++r) {
                    pn.d[r] = 0x3000u;
                    for (auto& byte : pn.row[r].byte) byte = static_cast<std::uint8_t>(rng.NextU32() & 0xFFu);
                }
            }
        }
        std::vector<float> r_rows(static_cast<std::size_t>((kExp - 1) * kW));
        for (float& v : r_rows) v = 0.05F * rng.NextSigned();
        std::vector<float> gamma(kW, 1.0F);
        cm::Layer layer{};
        REQUIRE(cm::Prepare(layer, bank, r_rows, gamma, 1e-5F, 0.5F));

        std::vector<float> x_all(static_cast<std::size_t>(4 * kW));
        for (float& v : x_all) v = 0.5F * rng.NextSigned();
        RoutedMoeTeam t1(1), t2(2), t4(4);
        cm::Scratch sc_ref, sc_got;
        std::vector<float> y_ref(static_cast<std::size_t>(4 * kW), 0.0F);
        for (int tok = 0; tok < 4; ++tok) {
            REQUIRE(cm::Evaluate(layer, 1, x_all.data() + tok * kW, y_ref.data() + tok * kW, sc_ref, t1));
        }
        for (int m : {2, 3, 4}) {
            std::vector<float> y2(static_cast<std::size_t>(m * kW), 0.0F);
            std::vector<float> y4(static_cast<std::size_t>(m * kW), 0.0F);
            REQUIRE(cm::Evaluate(layer, m, x_all.data(), y2.data(), sc_got, t2));
            REQUIRE(cm::Evaluate(layer, m, x_all.data(), y4.data(), sc_got, t4));
            CHECK(std::memcmp(y2.data(), y_ref.data(), static_cast<std::size_t>(m * kW) * sizeof(float)) == 0);
            CHECK(std::memcmp(y4.data(), y_ref.data(), static_cast<std::size_t>(m * kW) * sizeof(float)) == 0);
        }
    }
}

TEST_CASE("wave15i A1_atanh Gumbel-Max / Top-4 & TryWave15iHead contracts") {
    if (!HasRoutedMoeAvx2Support()) return;
    constexpr int kVocab = 32;
    constexpr int kBlocks = 64;
    Lcg rng{0x15F0u};

    std::vector<Q8> weights(static_cast<std::size_t>(kVocab * kBlocks));
    for (int r = 0; r < kVocab; ++r) {
        const float target_scale = 0.002F * static_cast<float>(kVocab - r);  // decreasing Zipf logits
        for (int k = 0; k < kBlocks; ++k) {
            weights[static_cast<std::size_t>(r * kBlocks + k)].d =
                ggml_fp32_to_fp16(target_scale);
            for (auto& q : weights[static_cast<std::size_t>(r * kBlocks + k)].q) {
                q = static_cast<signed char>(10 + static_cast<int>(rng.NextU32() % 20u));
            }
        }
    }
    std::vector<Act> act(kBlocks);
    for (auto& b : act) {
        b.d = 0.05F;
        for (auto& c : b.code) c = 8;
    }

    RoutedMoeTeam team(2);
    // Greedy T == 0 must match materialized w21_head exact top-4.
    std::vector<float> logits(kVocab, 0.0F);
    w21_head(weights.data(), act.data(), kBlocks, 0, kVocab / 8, logits.data(), nullptr, 1);
    std::vector<std::pair<float, int>> expected;
    for (int i = 0; i < kVocab; ++i) expected.emplace_back(logits[i], i);
    std::sort(expected.begin(), expected.end(), [](const auto& a, const auto& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    });

    Item21 top4[4]{};
    const int n_top4 = SampleFusedQ8HeadGumbel(weights, act, kVocab, kBlocks, 0.0F, 4, 42u, team, top4, 4);
    REQUIRE(n_top4 == 4);
    for (int i = 0; i < 4; ++i) {
        CHECK(top4[i].id == expected[i].second);
        CHECK(top4[i].z == expected[i].first);
    }

    // Stochastic T = 0.8 distribution sanity check (Zipf: lower IDs sampled far more often).
    std::vector<int> counts(kVocab, 0);
    for (int d = 0; d < 4096; ++d) {
        Item21 winner{};
        REQUIRE(SampleFusedQ8HeadGumbel(weights, act, kVocab, kBlocks, 0.8F, 1,
                                        1000u + static_cast<std::uint64_t>(d), team, &winner, 1) == 1);
        REQUIRE(winner.id >= 0);
        REQUIRE(winner.id < kVocab);
        ++counts[static_cast<std::size_t>(winner.id)];
    }
    CHECK(counts[0] > counts[kVocab - 1]);

    // Per-tile seeding ensures exact thread-count determinism (1T == 2T == 4T).
    {
        RoutedMoeTeam t1(1), t4(4);
        Item21 r1[4]{}, r2[4]{}, r4[4]{};
        REQUIRE(SampleFusedQ8HeadGumbel(weights, act, kVocab, kBlocks, 0.8F, 4, 9999u, t1, r1, 4) == 4);
        REQUIRE(SampleFusedQ8HeadGumbel(weights, act, kVocab, kBlocks, 0.8F, 4, 9999u, team, r2, 4) == 4);
        REQUIRE(SampleFusedQ8HeadGumbel(weights, act, kVocab, kBlocks, 0.8F, 4, 9999u, t4, r4, 4) == 4);
        for (int i = 0; i < 4; ++i) {
            CHECK(r1[i].id == r2[i].id);
            CHECK(r1[i].id == r4[i].id);
            CHECK(r1[i].z == r2[i].z);
            CHECK(r1[i].z == r4[i].z);
        }
    }

    // Reject -128 symmetric activation code.
    std::vector<Act> bad_act = act;
    bad_act[0].code[0] = -128;
    Item21 dummy{};
    CHECK(SampleFusedQ8HeadGumbel(weights, bad_act, kVocab, kBlocks, 0.8F, 1, 7u, team, &dummy, 1) == -1);

    // TryWave15iHead: valid MinP->Temp and Temp->MinP stage orders + guard rejections.
    using S = sonder::inference::sampling::StageKind;
    sonder::inference::sampling::SamplerConfig cfg{};
    cfg.greedy = false;
    cfg.temperature = 0.9F;
    cfg.top_k = 8;
    cfg.min_p = 0.05F;
    cfg.min_keep = 1;
    cfg.top_p = 1.0F;
    cfg.typical_p = 1.0F;
    cfg.repeat_penalty = 1.0F;
    cfg.frequency_penalty = 0.0F;
    cfg.presence_penalty = 0.0F;
    cfg.stage_order = {S::Penalties, S::TopK, S::TypicalP, S::TopP, S::MinP, S::Temperature};
    State21 rng21{};
    w21_seed(&rng21, 0x210315u);
    int chosen = -1;
    REQUIRE(TryWave15iHead(weights, act, kVocab, cfg, true, team, rng21, chosen));
    CHECK(chosen >= 0);
    CHECK(chosen < kVocab);

    cfg.stage_order = {S::Penalties, S::TopK, S::TypicalP, S::TopP, S::Temperature, S::MinP};
    chosen = -1;
    REQUIRE(TryWave15iHead(weights, act, kVocab, cfg, true, team, rng21, chosen));
    CHECK(chosen >= 0);
    CHECK(chosen < kVocab);

    CHECK_FALSE(TryWave15iHead(weights, act, kVocab, cfg, false, team, rng21, chosen));
    cfg.top_p = 0.95F;
    CHECK_FALSE(TryWave15iHead(weights, act, kVocab, cfg, true, team, rng21, chosen));
}
#endif

TEST_CASE("wave15i Lane07 richgate_sha256 & Orphans #2 (CplmStatsWorker) / #9 (Ocsr14Decoder4T)") {
    // 1. richgate_sha256 validation
    ContextualRichgate6F gate;
    std::string err;
    const std::string valid_lower(64u, 'a');
    const std::string valid_upper(64u, 'F');
    const std::string valid_body =
        "\"contextual_richgate_6f\":{\"schema_version\":\"contextual_richgate_6f_v1\","
        "\"param_bytes\":128,\"weights\":[0,0,0,0,0,0],\"feature_mean\":[0,0,0,0,0],"
        "\"feature_std\":[1,1,1,1,1]}";

    // Omitting richgate_sha256 stays 100% compatible.
    REQUIRE_MESSAGE(ParseContextualRichgate6FFromReceiptJson("{" + valid_body + "}", gate, err), err);
    CHECK(gate.enabled);
    CHECK(gate.richgate_sha256.empty());

    REQUIRE_MESSAGE(ParseContextualRichgate6FFromReceiptJson(
        "{\"richgate_sha256\":\"" + valid_lower + "\"," + valid_body + "}", gate, err), err);
    CHECK(gate.richgate_sha256 == valid_lower);

    REQUIRE_MESSAGE(ParseContextualRichgate6FFromReceiptJson(
        "{\"richgate_sha256\":\"" + valid_upper + "\"," + valid_body + "}", gate, err), err);
    CHECK(gate.richgate_sha256 == std::string(64u, 'f'));

    for (const char* bad : {
             "{\"richgate_sha256\":\"abc\"}",
             "{\"richgate_sha256\":123}",
             "{\"richgate_sha256\":null}",
             "{\"richgate_sha256\":\"gggggggggggggggggggggggggggggggggggggggggggggggggggggggggggggggg\"}",
             "{\"richgate_sha256\":\"sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"}",
             "{\"richgate_sha256\":\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"}",
             "{\"richgate_sha256\":\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\",\"contextual_richgate_6f\":null}",
         }) {
        CHECK_FALSE(ParseContextualRichgate6FFromReceiptJson(bad, gate, err));
    }

    // 2. Orphan #9: Ocsr14Decoder4T reuse across repeated .ocsr14 sidecar loads + diagnostics
    std::uint64_t raw1 = 0, raw2 = 0;
    std::string tsha1, psha1, tsha2, psha2;
    const auto blob1 = BuildMiniOcsr14Blob(30u, 1200u, &raw1, &tsha1, &psha1);
    const auto blob2 = BuildMiniOcsr14Blob(31u, 1400u, &raw2, &tsha2, &psha2);
    const auto st1 = BuildRansSafetensors(16u, 8u, blob1, "{\"richgate_sha256\":\"" + valid_lower + "\"," + valid_body + "}");
    const auto st2 = BuildRansSafetensors(16u, 8u, blob2, "");

    CplmHead head;
    head.SetUseParallelOcsr14Decoder(true);
    REQUIRE_MESSAGE(CplmHead::LoadFromMemory(st1.data(), st1.size(), 16u, kOcsr14VocabSize, head, err), err);
    CHECK(head.ocsr14_decoder_calls() == 1u);
    CHECK(head.richgate_active());
    CHECK(head.richgate_schema() == "contextual_richgate_6f_v1");
    CHECK(head.richgate_sha256() == valid_lower);

    REQUIRE_MESSAGE(CplmHead::LoadFromMemory(st2.data(), st2.size(), 16u, kOcsr14VocabSize, head, err), err);
    CHECK(head.ocsr14_decoder_calls() == 2u);
    CHECK_FALSE(head.richgate_active());
    CHECK(head.richgate_schema().empty());

    // Tampered blob must fail closed WITHOUT incrementing counter, and decoder must recover cleanly.
    auto bad_blob = blob2;
    bad_blob.back() ^= 0xFFu;
    const auto st_bad = BuildRansSafetensors(16u, 8u, bad_blob, "");
    CHECK_FALSE(CplmHead::LoadFromMemory(st_bad.data(), st_bad.size(), 16u, kOcsr14VocabSize, head, err));
    CHECK(head.ocsr14_decoder_calls() == 2u);
    REQUIRE_MESSAGE(CplmHead::LoadFromMemory(st1.data(), st1.size(), 16u, kOcsr14VocabSize, head, err), err);
    CHECK(head.ocsr14_decoder_calls() == 3u);
    head.ResetOcsr14Decoder();

    // 3. Orphan #2: CplmStatsWorker owned opt-in live scoring + bit-exact parity vs serial
    CplmConfig cfg{};
    cfg.dim = 8u;
    cfg.hidden_size = 16u;
    cfg.vocab_size = 64u;
    cfg.use_induction = true;
    cfg.use_stats_worker = false;
    CplmWeights w{};
    w.q_sym_proj.assign(cfg.dim * cfg.hidden_size, 0.05F);
    w.k_sym_proj.assign(cfg.dim * cfg.hidden_size, 0.04F);
    w.q_sym_norm.assign(cfg.dim, 1.0F);
    w.k_sym_norm.assign(cfg.dim, 1.0F);
    w.w_copy_sym.assign(cfg.hidden_size, 0.02F);
    w.k_sym_sink.assign(cfg.dim, 0.03F);
    w.q_ind_proj.assign(cfg.dim * cfg.hidden_size, 0.03F);
    w.k_ind_proj.assign(cfg.dim * cfg.hidden_size, 0.02F);
    w.q_ind_norm.assign(cfg.dim, 1.0F);
    w.k_ind_norm.assign(cfg.dim, 1.0F);
    w.w_copy_ind.assign(cfg.hidden_size, 0.01F);
    w.k_ind_sink.assign(cfg.dim, 0.02F);

    CplmHead h_serial, h_worker;
    REQUIRE_MESSAGE(CplmHead::BuildFromWeights(cfg, w, h_serial, err), err);
    cfg.use_stats_worker = true;
    REQUIRE_MESSAGE(CplmHead::BuildFromWeights(cfg, w, h_worker, err), err);
    CHECK(h_worker.use_stats_worker());

    CplmSession s_ser, s_wrk;
    s_ser.Init(&h_serial);
    s_wrk.Init(&h_worker);
    CplmWorkspace ws_ser, ws_wrk;
    std::vector<float> h_vec(cfg.hidden_size, 0.1F);
    std::vector<float> logits(cfg.vocab_size, 0.0F);
    for (std::size_t i = 0; i < cfg.vocab_size; ++i) logits[i] = -0.05F * static_cast<float>(i);
    std::vector<float> lp_ser(cfg.vocab_size, 0.0F), lp_wrk(cfg.vocab_size, 0.0F);
    CplmScoreResult r_ser{}, r_wrk{};

    REQUIRE(h_serial.Score(s_ser, ws_ser, h_vec.data(), 5, logits.data(), nullptr, 0.0F, lp_ser.data(), r_ser, true, &err));
    REQUIRE(h_worker.Score(s_wrk, ws_wrk, h_vec.data(), 5, logits.data(), nullptr, 0.0F, lp_wrk.data(), r_wrk, true, &err));
    CHECK(h_worker.stats_worker_calls() == 1u);
    CHECK(std::memcmp(lp_ser.data(), lp_wrk.data(), cfg.vocab_size * sizeof(float)) == 0);

    REQUIRE(h_serial.Score(s_ser, ws_ser, h_vec.data(), 7, logits.data(), nullptr, 0.0F, lp_ser.data(), r_ser, false, &err));
    REQUIRE(h_worker.Score(s_wrk, ws_wrk, h_vec.data(), 7, logits.data(), nullptr, 0.0F, lp_wrk.data(), r_wrk, false, &err));
    CHECK(h_worker.stats_worker_calls() == 2u);
    CHECK(std::memcmp(lp_ser.data(), lp_wrk.data(), cfg.vocab_size * sizeof(float)) == 0);

    REQUIRE(h_serial.ScoreLast(s_ser, ws_ser, h_vec.data(), logits.data(), nullptr, 0.0F, lp_ser.data(), r_ser, &err));
    REQUIRE(h_worker.ScoreLast(s_wrk, ws_wrk, h_vec.data(), logits.data(), nullptr, 0.0F, lp_wrk.data(), r_wrk, &err));
    CHECK(h_worker.stats_worker_calls() == 3u);
    CHECK(std::memcmp(lp_ser.data(), lp_wrk.data(), cfg.vocab_size * sizeof(float)) == 0);

    h_worker.SetUseStatsWorker(false);
    CHECK_FALSE(h_worker.use_stats_worker());
    h_worker.ResetStatsWorker();
    REQUIRE(h_worker.ScoreLast(s_wrk, ws_wrk, h_vec.data(), logits.data(), nullptr, 0.0F, lp_wrk.data(), r_wrk, &err));
    CHECK(h_worker.stats_worker_calls() == 3u);

    // Reloading with cfg.use_stats_worker = false deterministically disables worker.
    cfg.use_stats_worker = true;
    REQUIRE_MESSAGE(CplmHead::BuildFromWeights(cfg, w, h_worker, err), err);
    CHECK(h_worker.use_stats_worker());
    cfg.use_stats_worker = false;
    REQUIRE_MESSAGE(CplmHead::BuildFromWeights(cfg, w, h_worker, err), err);
    CHECK_FALSE(h_worker.use_stats_worker());
}
