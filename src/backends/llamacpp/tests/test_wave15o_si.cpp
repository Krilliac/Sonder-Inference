// Wave-15O CTest verification suite covering Groups A, B, and C:
//   - Group A: Live LlamaCppBackend CalibrateW2RepackPq2 / CalibrateW2RepackQ4,
//              SelectBackgroundNonVcacheGroupCpus CCD1 pinning, |x| > 4096 / NaN /
//              Inf / misaligned / overlap fail-closed guards, exact Had32 group
//              counting (blocks*4 vs blocks), scalar-oracle byte parity, and
//              "w2_repack" health diagnostics JSON serialization + aggregation.
//   - Group B: Opt-in live wave15n_lazy_tree2 policy dispatch (ordinary/root/preview,
//              uncalibrated cost fallback, W15K configure+resolve, telemetry counters,
//              and cplm health JSON) + full golden deployable .cplm.safetensors
//              companion load & score verification (rans_v1/OCSR14, mkn_u16_v1,
//              (1,14) dense_v1, 112 B 10f_noc3, 160 B 12f_decl, 128 B 2x16 draft gate,
//              96 B 2x12 budget controller, 1,056 B 2x66x2 lazy pregate, and tamper/
//              deployable-contract rejections).
//   - Group C: All 4 net-new Wave-11 SI AST orphans through real production entry points:
//              1) KvPrefixHintReceiver::RevokeKvPrefixGeneration
//              2) KvPrefixHintReceiver::StoreResident
//              3) SpeculativeVerifier::reset_distribution_observations
//              4) NormalizeChatMessagesForLlamaCpp

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <numeric>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "cplm_sidecar.hpp"
#include "llamacpp_internal.hpp"
#include "ocsr14_unpack.hpp"
#include "routed_moe_swiglu.hpp"
#include "sonder/backends/llamacpp/llamacpp_backend.h"
#include "sonder/inference/backends/llamacpp.hpp"
#include "sonder/inference/json.hpp"
#include "vcache_topology.hpp"

#if defined(SONDER_WAVE15K)
#include "sonder_w2_repack_avx2.h"
#include "wave15k_head.h"
#include "wave15n_lazy_tree2.hpp"
#endif

namespace {

using namespace sonder::backends::llamacpp;
namespace si = sonder::inference;
namespace ld = sonder::inference::llamacpp_detail;

std::string Sha256Hex(std::string_view s) {
    const auto d = Ocsr14Sha256(reinterpret_cast<const std::uint8_t*>(s.data()), s.size());
    return Ocsr14BytesToHex(d.data(), d.size());
}

std::string Base64Encode(const std::vector<std::uint8_t>& bytes) {
    static constexpr char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((bytes.size() + 2u) / 3u) * 4u);
    std::size_t i = 0u;
    while (i + 3u <= bytes.size()) {
        const std::uint32_t v = (static_cast<std::uint32_t>(bytes[i]) << 16u) |
                                (static_cast<std::uint32_t>(bytes[i + 1u]) << 8u) |
                                static_cast<std::uint32_t>(bytes[i + 2u]);
        out.push_back(kTab[(v >> 18u) & 0x3Fu]);
        out.push_back(kTab[(v >> 12u) & 0x3Fu]);
        out.push_back(kTab[(v >> 6u) & 0x3Fu]);
        out.push_back(kTab[v & 0x3Fu]);
        i += 3u;
    }
    if (i < bytes.size()) {
        const std::uint32_t v = (static_cast<std::uint32_t>(bytes[i]) << 16u) |
                                (i + 1u < bytes.size() ? static_cast<std::uint32_t>(bytes[i + 1u]) << 8u : 0u);
        out.push_back(kTab[(v >> 18u) & 0x3Fu]);
        out.push_back(kTab[(v >> 12u) & 0x3Fu]);
        out.push_back(i + 1u < bytes.size() ? kTab[(v >> 6u) & 0x3Fu] : '=');
        out.push_back('=');
    }
    return out;
}

std::string EscapeJson(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 32u);
    for (char c : s) {
        if (c == '"' || c == '\\') out.push_back('\\');
        out.push_back(c);
    }
    return out;
}

std::string FmtDouble(double v) {
    char b[64]{};
    const auto r = std::to_chars(b, b + sizeof(b), v);
    return std::string(b, static_cast<std::size_t>(r.ptr - b));
}

std::pair<std::string, std::string> PackF32Payload(const float* data, std::size_t n) {
    std::vector<std::uint8_t> raw(n * 4u);
    for (std::size_t i = 0u; i < n; ++i) {
        const std::uint32_t bits = std::bit_cast<std::uint32_t>(data[i]);
        raw[i * 4u + 0u] = static_cast<std::uint8_t>(bits & 0xFFu);
        raw[i * 4u + 1u] = static_cast<std::uint8_t>((bits >> 8u) & 0xFFu);
        raw[i * 4u + 2u] = static_cast<std::uint8_t>((bits >> 16u) & 0xFFu);
        raw[i * 4u + 3u] = static_cast<std::uint8_t>((bits >> 24u) & 0xFFu);
    }
    const auto d = Ocsr14Sha256(raw.data(), raw.size());
    return {Base64Encode(raw), Ocsr14BytesToHex(d.data(), d.size())};
}

std::string FormatFloatMirror2x12(const std::array<float, 24>& w) {
    auto fmt_row = [&](std::size_t off) {
        std::string s = "[";
        for (std::size_t i = 0u; i < 12u; ++i) {
            if (i > 0u) s.push_back(',');
            char buf[64]{};
            std::snprintf(buf, sizeof(buf), "%.9g", static_cast<double>(w[off + i]));
            s += buf;
        }
        s.push_back(']');
        return s;
    };
    return "[" + fmt_row(0u) + "," + fmt_row(12u) + "]";
}

std::string FormatFloatArray(const std::vector<float>& vals) {
    std::string s = "[";
    for (std::size_t i = 0u; i < vals.size(); ++i) {
        if (i > 0u) s.push_back(',');
        char buf[64]{};
        std::snprintf(buf, sizeof(buf), "%.9g", static_cast<double>(vals[i]));
        s += buf;
    }
    s.push_back(']');
    return s;
}

void AppendLe16(std::vector<std::uint8_t>& out, std::uint16_t v) {
    out.push_back(static_cast<std::uint8_t>(v & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((v >> 8u) & 0xFFu));
}

void AppendLe32(std::vector<std::uint8_t>& out, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<std::uint8_t>((v >> (i * 8)) & 0xFFu));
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
            if (v < 255u) {
                syms.push_back(static_cast<std::uint8_t>(v));
            } else {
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
                                              std::uint64_t* out_raw_bytes = nullptr,
                                              std::string* out_tok_sha = nullptr,
                                              std::string* out_payload_sha = nullptr) {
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

std::string MakeCanonicalLazyPreGateInner(double root_us, double preview_us,
                                         const std::array<float, 2 * 66 * 2>& survival_vals,
                                         std::string* out_inner_sha = nullptr,
                                         bool tamper_payload_sha = false) {
    const auto [b64, psha] = PackF32Payload(survival_vals.data(), survival_vals.size());
    const double rc = (2712.690 - 2272.650 + root_us) / 2000.0;
    const double cc = (4193.158 - 2712.690 + preview_us) / 2000.0;
    std::string used_psha = psha;
    if (tamper_payload_sha) {
        used_psha[0] = (used_psha[0] == '0') ? '1' : '0';
    }
    const std::string inner =
        "{\"child_cut\":[" + FmtDouble(cc) + "," + FmtDouble(cc) + "]"
        ",\"gain_us\":[2000,2000],\"greedy_dynamic_opt_in\":false,\"greedy_fixed_budget\":2"
        ",\"modes\":[\"greedy\",\"T0.8\"],\"param_bytes\":1056,\"payload_b64\":\"" + b64 +
        "\",\"payload_sha256\":\"" + used_psha + "\",\"preview_us\":" + FmtDouble(preview_us) +
        ",\"price_profile\":[2272.65,2712.69,3441.018,4193.158],\"pseudo_count\":4"
        ",\"root_cut\":[" + FmtDouble(rc) + "," + FmtDouble(rc) + "],\"root_us\":" + FmtDouble(root_us) +
        ",\"schema_version\":\"cplm_tree2_lazy_pregate_v1\",\"slots\":66}";
    if (out_inner_sha) *out_inner_sha = Sha256Hex(inner);
    return inner;
}

std::string MakeCanonicalTree2DraftGateInner(std::string* out_sha = nullptr) {
    std::array<float, 32> w{};
    w[0] = 0.25F;
    w[16] = 0.125F;
    const auto [b64, psha] = PackF32Payload(w.data(), w.size());
    std::vector<float> ptr_w(w.begin(), w.begin() + 16);
    std::vector<float> lex_w(w.begin() + 16, w.end());
    const std::string inner =
        "{\"expert_order\":[\"pointer\",\"lexical\"],"
        "\"feature_names\":[\"bias\",\"length/32\",\"distinct_successors/32\",\"ind_hit\","
        "\"ind_fraction\",\"ptr_top\",\"ptr_next\",\"lex_hit\",\"lex_top\",\"lex_next\","
        "\"bi_hit\",\"skip_hit\",\"log1p_bi\",\"log1p_skip_half\",\"log(.001+ptr_top)\","
        "\"log(.001+lex_top)\"],"
        "\"param_bytes\":128,"
        "\"payload_b64\":\"" + b64 + "\","
        "\"payload_sha256\":\"" + psha + "\","
        "\"schema_version\":\"cplm_tree2_draft_gate_2x16_v1\","
        "\"target_schema\":\"contextual_richgate_10f_noc3_v1\","
        "\"weights_f32\":[" + FormatFloatArray(ptr_w) + "," + FormatFloatArray(lex_w) + "]}";
    if (out_sha) *out_sha = Sha256Hex(inner);
    return inner;
}

std::string MakeCanonicalBudgetCtrlInner(std::string* out_sha = nullptr) {
    std::array<float, 24> bw{};
    bw[0] = 0.5F;
    bw[12] = -0.25F;
    const auto [b64, psha] = PackF32Payload(bw.data(), bw.size());
    const std::string inner =
        "{\"greedy_dynamic_opt_in\":false,\"greedy_fixed_budget\":2,"
        "\"param_bytes\":96,\"payload_b64\":\"" + b64 + "\",\"payload_sha256\":\"" + psha + "\","
        "\"price_profile\":[1,1.31,1.627,1.962],"
        "\"schema_version\":\"cplm_tree2_budget_controller_v1\","
        "\"weights_f32\":" + FormatFloatMirror2x12(bw) + "}";
    if (out_sha) *out_sha = Sha256Hex(inner);
    return inner;
}

std::string MakeCanonical12fDeclInner(std::string* out_sha = nullptr) {
    std::array<float, 40> raw{};
    raw[0] = -1.5F;
    for (std::size_t i = 0; i < 9; ++i) raw[19u + i] = 1.0F;  // feature_std = 1
    raw[28] = 0.5F;  // residual bias
    raw[39] = 1.0F;  // decl_cue weight
    const auto [b64, psha] = PackF32Payload(raw.data(), raw.size());
    std::vector<float> l6(raw.begin(), raw.begin() + 10);
    std::vector<float> mean(raw.begin() + 10, raw.begin() + 19);
    std::vector<float> stdev(raw.begin() + 19, raw.begin() + 28);
    std::vector<float> res(raw.begin() + 28, raw.begin() + 40);
    const std::string inner =
        "{\"feature_mean\":" + FormatFloatArray(mean) +
        ",\"feature_names\":[\"intercept\",\"base_novel_entropy\",\"log1p_lex_max_prob\","
        "\"has_bigram_hit\",\"has_skip_hit\",\"pointer_seen_mass\","
        "\"log1p_bigram_mass\",\"log1p_skip_mass\",\"bigram_skip_agreement\","
        "\"base_top1_prob\",\"decl_cue_hit\",\"decl_top_prob\"]"
        ",\"feature_std\":" + FormatFloatArray(stdev) +
        ",\"l6_weights\":" + FormatFloatArray(l6) +
        ",\"param_bytes\":160,\"payload_b64\":\"" + b64 + "\",\"payload_sha256\":\"" + psha +
        "\",\"residual_weights\":" + FormatFloatArray(res) +
        ",\"ring_config\":{\"clear_ids\":[1,2,14],\"file_sep_id\":15,"
        "\"keywords\":[\"def\",\"class\",\"fn\",\"function\",\"interface\",\"type\",\"struct\",\"import\",\"from\",\"#include\"],"
        "\"max_chain\":12,\"max_entries\":64},"
        "\"schema_version\":\"contextual_richgate_12f_decl_v1\"}";
    if (out_sha) *out_sha = Sha256Hex(inner);
    return inner;
}

std::vector<std::uint8_t> BuildSafetensorsBytes(
    const std::string& meta_json,
    const std::vector<std::tuple<std::string, std::string, std::vector<std::uint64_t>, std::vector<std::uint8_t>>>& entries) {
    std::string hdr = "{\"__metadata__\":" + meta_json;
    std::uint64_t off = 0u;
    std::vector<std::uint8_t> payload;
    for (const auto& [name, dtype, shape, data] : entries) {
        hdr += ",\"" + name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":[";
        for (std::size_t i = 0; i < shape.size(); ++i) {
            if (i > 0u) hdr.push_back(',');
            hdr += std::to_string(shape[i]);
        }
        const std::uint64_t end = off + data.size();
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(end) + "]}";
        off = end;
        payload.insert(payload.end(), data.begin(), data.end());
    }
    hdr.push_back('}');
    std::vector<std::uint8_t> out(8u + hdr.size() + payload.size());
    const std::uint64_t hlen = hdr.size();
    for (int i = 0; i < 8; ++i) {
        out[static_cast<std::size_t>(i)] = static_cast<std::uint8_t>((hlen >> (8 * i)) & 0xFFu);
    }
    std::memcpy(out.data() + 8u, hdr.data(), hdr.size());
    if (!payload.empty()) {
        std::memcpy(out.data() + 8u + hdr.size(), payload.data(), payload.size());
    }
    return out;
}

std::vector<std::uint8_t> F32Bytes(std::size_t n, float val) {
    std::vector<std::uint8_t> b(n * 4u);
    for (std::size_t i = 0; i < n; ++i) std::memcpy(b.data() + i * 4u, &val, 4u);
    return b;
}

std::vector<std::uint8_t> BuildDeployableRansSafetensors(
    std::size_t d, std::size_t dc,
    const std::vector<std::uint8_t>& blob,
    const std::string& receipt_json,
    std::string_view companion_kind = "deployable",
    std::string_view lex_vocab_size = "32768",
    std::string_view lex_score_encoding = "mkn_u16_v1",
    bool omit_companion_kind = false,
    bool omit_vocab_size = false,
    bool omit_score_encoding = false) {
    using Entry = std::tuple<std::string, std::string, std::vector<std::uint64_t>, std::vector<std::uint8_t>>;
    std::vector<Entry> entries = {
        {"cplm_head.q_sym_proj.weight", "F32", {dc, d}, F32Bytes(dc * d, 0.01F)},
        {"cplm_head.k_sym_proj.weight", "F32", {dc, d}, F32Bytes(dc * d, 0.01F)},
        {"cplm_head.q_sym_norm.weight", "F32", {dc}, F32Bytes(dc, 1.0F)},
        {"cplm_head.k_sym_norm.weight", "F32", {dc}, F32Bytes(dc, 1.0F)},
        {"cplm_head.w_copy_sym", "F32", {d}, F32Bytes(d, 0.01F)},
        {"cplm_head.copy_sym_bias", "F32", {1u}, F32Bytes(1u, 0.0F)},
        {"cplm_head.k_sym_sink", "F32", {dc}, F32Bytes(dc, 0.01F)},
        {"cplm_head.sink_sym_bias", "F32", {1u}, F32Bytes(1u, 0.0F)},
        {"cplm_head.q_ind_proj.weight", "F32", {dc, d}, F32Bytes(dc * d, 0.01F)},
        {"cplm_head.k_ind_proj.weight", "F32", {dc, d}, F32Bytes(dc * d, 0.01F)},
        {"cplm_head.q_ind_norm.weight", "F32", {dc}, F32Bytes(dc, 1.0F)},
        {"cplm_head.k_ind_norm.weight", "F32", {dc}, F32Bytes(dc, 1.0F)},
        {"cplm_head.w_copy_ind", "F32", {d}, F32Bytes(d, 0.01F)},
        {"cplm_head.copy_ind_bias", "F32", {1u}, F32Bytes(1u, 0.0F)},
        {"cplm_head.k_ind_sink", "F32", {dc}, F32Bytes(dc, 0.01F)},
        {"cplm_head.sink_ind_bias", "F32", {1u}, F32Bytes(1u, 0.0F)},
        {"cplm_head.sink_ind_len_scale", "F32", {1u}, F32Bytes(1u, 0.0F)},
        {"cplm_head.ssmax_ind", "F32", {1u}, F32Bytes(1u, 0.0F)},
        {"cplm_head.sfx_weights", "F32", {3u}, F32Bytes(3u, 0.0F)},
        {"cplm_head.raw_recency", "F32", {1u}, F32Bytes(1u, 0.0F)},
        {"cplm_head.router_gate_prior", "F32", {10u, 2u}, F32Bytes(20u, 0.0F)},
        {"cplm_head.router_gate_fc1.weight", "F32", {16u, 10u}, F32Bytes(160u, 0.0F)},
        {"cplm_head.router_gate_fc1.bias", "F32", {16u}, F32Bytes(16u, 0.0F)},
        {"cplm_head.router_gate_fc2.weight", "F32", {2u, 16u}, F32Bytes(32u, 0.0F)},
        {"cplm_head.novel_lex_gate_proj.weight", "F32", {1u, 15u}, F32Bytes(15u, 0.0F)},
        {"cplm_head.novel_lex_gate_proj.bias", "F32", {1u}, F32Bytes(1u, 0.0F)},
        {"cplm_head.raw_beta_skip", "F32", {1u}, F32Bytes(1u, 0.0F)},
        {"cplm_head.lex_rans_v1_blob", "U8", {blob.size()}, blob},
    };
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
    if (!omit_companion_kind) {
        meta += ",\"cplm_companion_kind\":\"" + std::string(companion_kind) + "\"";
    }
    if (!omit_vocab_size) {
        meta += ",\"orrery_cplm_lex_vocab_size\":\"" + std::string(lex_vocab_size) + "\"";
    }
    if (!omit_score_encoding) {
        meta += ",\"orrery_cplm_lex_score_encoding\":\"" + std::string(lex_score_encoding) + "\"";
    }
    if (!receipt_json.empty()) {
        meta += ",\"orrery_cplm_lex_receipt_json\":\"" + EscapeJson(receipt_json) + "\"";
    }
    meta += "}";
    return BuildSafetensorsBytes(meta, entries);
}

std::vector<std::uint8_t> BuildDeployableDense14Safetensors(
    std::size_t d, std::size_t dc, std::size_t v, const std::string& receipt_json) {
    using Entry = std::tuple<std::string, std::string, std::vector<std::uint64_t>, std::vector<std::uint8_t>>;
    std::vector<std::uint8_t> uni_k(8u), bi_k(8u), lex_id(4u);
    const std::int64_t uk = 31;
    const std::int64_t bk = (static_cast<std::int64_t>(20) << 32) | 31;
    const std::int32_t lid = 32;
    std::memcpy(uni_k.data(), &uk, 8u);
    std::memcpy(bi_k.data(), &bk, 8u);
    std::memcpy(lex_id.data(), &lid, 4u);
    std::vector<Entry> entries = {
        {"cplm_head.q_sym_proj.weight", "F32", {dc, d}, F32Bytes(dc * d, 0.01F)},
        {"cplm_head.k_sym_proj.weight", "F32", {dc, d}, F32Bytes(dc * d, 0.01F)},
        {"cplm_head.q_sym_norm.weight", "F32", {dc}, F32Bytes(dc, 1.0F)},
        {"cplm_head.k_sym_norm.weight", "F32", {dc}, F32Bytes(dc, 1.0F)},
        {"cplm_head.w_copy_sym", "F32", {d}, F32Bytes(d, 0.01F)},
        {"cplm_head.copy_sym_bias", "F32", {1u}, F32Bytes(1u, 0.0F)},
        {"cplm_head.k_sym_sink", "F32", {dc}, F32Bytes(dc, 0.01F)},
        {"cplm_head.sink_sym_bias", "F32", {1u}, F32Bytes(1u, 0.0F)},
        {"cplm_head.q_ind_proj.weight", "F32", {dc, d}, F32Bytes(dc * d, 0.01F)},
        {"cplm_head.k_ind_proj.weight", "F32", {dc, d}, F32Bytes(dc * d, 0.01F)},
        {"cplm_head.q_ind_norm.weight", "F32", {dc}, F32Bytes(dc, 1.0F)},
        {"cplm_head.k_ind_norm.weight", "F32", {dc}, F32Bytes(dc, 1.0F)},
        {"cplm_head.w_copy_ind", "F32", {d}, F32Bytes(d, 0.01F)},
        {"cplm_head.copy_ind_bias", "F32", {1u}, F32Bytes(1u, 0.0F)},
        {"cplm_head.k_ind_sink", "F32", {dc}, F32Bytes(dc, 0.01F)},
        {"cplm_head.sink_ind_bias", "F32", {1u}, F32Bytes(1u, 0.0F)},
        {"cplm_head.sink_ind_len_scale", "F32", {1u}, F32Bytes(1u, 0.0F)},
        {"cplm_head.ssmax_ind", "F32", {1u}, F32Bytes(1u, 0.0F)},
        {"cplm_head.sfx_weights", "F32", {3u}, F32Bytes(3u, 0.0F)},
        {"cplm_head.raw_recency", "F32", {1u}, F32Bytes(1u, 0.0F)},
        {"cplm_head.router_gate_prior", "F32", {10u, 2u}, F32Bytes(20u, 0.0F)},
        {"cplm_head.router_gate_fc1.weight", "F32", {16u, 10u}, F32Bytes(160u, 0.0F)},
        {"cplm_head.router_gate_fc1.bias", "F32", {16u}, F32Bytes(16u, 0.0F)},
        {"cplm_head.router_gate_fc2.weight", "F32", {2u, 16u}, F32Bytes(32u, 0.0F)},
        {"cplm_head.novel_lex_gate_proj.weight", "F32", {1u, 14u}, F32Bytes(14u, 0.0F)},
        {"cplm_head.novel_lex_gate_proj.bias", "F32", {1u}, F32Bytes(1u, -1.0F)},
        {"cplm_head.lex_uni_keys", "I64", {1u}, uni_k},
        {"cplm_head.lex_bi_keys", "I64", {1u}, bi_k},
        {"cplm_head.lex_uni_ids", "I32", {1u, 1u}, lex_id},
        {"cplm_head.lex_uni_cnts", "F32", {1u, 1u}, F32Bytes(1u, 1.0F)},
        {"cplm_head.lex_bi_ids", "I32", {1u, 1u}, lex_id},
        {"cplm_head.lex_bi_cnts", "F32", {1u, 1u}, F32Bytes(1u, 1.0F)},
    };
    const std::string meta =
        "{\"cplm_companion_kind\":\"deployable\""
        ",\"orrery_cplm_dim\":\"" + std::to_string(dc) + "\""
        ",\"orrery_cplm_hidden_size\":\"" + std::to_string(d) + "\""
        ",\"orrery_cplm_vocab_size\":\"" + std::to_string(v) + "\""
        ",\"orrery_cplm_use_induction\":\"1\""
        ",\"orrery_cplm_use_pmi_prior\":\"0\""
        ",\"orrery_cplm_use_uncertainty_gate\":\"1\""
        ",\"orrery_cplm_use_support_tilt\":\"0\""
        ",\"orrery_cplm_use_novel_lexical_mem\":\"1\""
        ",\"orrery_cplm_lexical_top_k\":\"1\""
        ",\"orrery_cplm_lex_format\":\"dense_v1\""
        ",\"orrery_cplm_bos_token_id\":\"15\""
        ",\"orrery_cplm_lex_receipt_json\":\"" + EscapeJson(receipt_json) + "\"}";
    return BuildSafetensorsBytes(meta, entries);
}

#if defined(SONDER_WAVE15K)
void ScalarHad32(const float* in, float* out) noexcept {
    float buf[32];
    for (int i = 0; i < 32; ++i) buf[i] = in[i];
    const int strides[] = {8, 16, 1, 2, 4};
    for (int stride : strides) {
        for (int i = 0; i < 32; i += 2 * stride) {
            for (int j = 0; j < stride; ++j) {
                const float a = buf[i + j];
                const float b = buf[i + j + stride];
                buf[i + j] = a + b;
                buf[i + j + stride] = a - b;
            }
        }
    }
    constexpr float kNorm = 0.1767766952966369F;
    for (int i = 0; i < 32; ++i) out[i] = buf[i] * kNorm;
}

std::uint16_t ScalarEncodeGridScale(int c) noexcept {
    const float d = static_cast<float>(c) * 0.0625F;
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(d);
    const std::uint32_t exp = ((bits >> 23u) & 0xFFu) - 112u;
    const std::uint32_t mant = (bits >> 13u) & 0x3FFu;
    return static_cast<std::uint16_t>((exp << 10u) | mant);
}
#endif

std::string MakeCanonicalHintJson(
    const std::string& p_hex, const std::string& s_hex,
    const std::string& cal_sha, const std::string& pfx_sha,
    std::uint64_t bytes, std::uint64_t gen, std::uint64_t rev, std::uint64_t ttl_ms = 1000u) {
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

}  // namespace

TEST_CASE("wave15o Group A: CalibrateW2RepackPq2/Q4 CCD1 pinning, guards, group counts & JSON") {
#if defined(SONDER_WAVE15K)
    if (!HasRoutedMoeAvx2Support()) return;
    LlamaCppBackend be;

    // 2 PQ2_0 wire blocks (256 floats -> 68 bytes, 2*4 = 8 Had32 groups).
    std::vector<float> pq_in(2u * W2_PQ2_ELEMENTS, 0.0F);
    for (std::size_t i = 0u; i < pq_in.size(); ++i) {
        pq_in[i] = static_cast<float>(static_cast<int>(i % 19u) - 9) * 0.25F;
    }
    std::vector<std::uint8_t> pq_out(2u * W2_PQ2_BYTES, 0xCCu);

    // Fail-closed validation checks MUST reject BEFORE incrementing calls.
    {
        std::vector<float> too_big(W2_PQ2_ELEMENTS, 4096.5F);
        CHECK(be.CalibrateW2RepackPq2(too_big, pq_out, false).code == ErrorCode::kInvalidArgument);
        std::vector<float> nan_in(W2_PQ2_ELEMENTS, std::numeric_limits<float>::quiet_NaN());
        CHECK(be.CalibrateW2RepackPq2(nan_in, pq_out, false).code == ErrorCode::kInvalidArgument);
        std::vector<float> inf_in(W2_PQ2_ELEMENTS, std::numeric_limits<float>::infinity());
        CHECK(be.CalibrateW2RepackPq2(inf_in, pq_out, false).code == ErrorCode::kInvalidArgument);
        std::vector<float> misalign(W2_PQ2_ELEMENTS - 1u, 1.0F);
        CHECK(be.CalibrateW2RepackPq2(misalign, pq_out, false).code == ErrorCode::kInvalidArgument);
        std::vector<std::uint8_t> short_out(W2_PQ2_BYTES - 1u, 0u);
        CHECK(be.CalibrateW2RepackPq2(std::span<const float>(pq_in).first(W2_PQ2_ELEMENTS), short_out, false).code ==
              ErrorCode::kInvalidArgument);
        // Overlapping input/output buffer rejected fail-closed.
        std::vector<float> overlap(W2_PQ2_ELEMENTS, 0.5F);
        auto overlap_bytes = std::span<std::uint8_t>(reinterpret_cast<std::uint8_t*>(overlap.data()),
                                                     overlap.size() * sizeof(float));
        CHECK(be.CalibrateW2RepackPq2(overlap, overlap_bytes, false).code == ErrorCode::kInvalidArgument);
        CHECK(be.GetW2RepackDiagnostics().calls == 0u);
    }

    const auto topo = QueryVcacheTopology();
    const bool expect_ccd1_pin = !SelectBackgroundNonVcacheGroupCpus(topo, VcachePinConfig{true}, 1u).empty();

    REQUIRE(be.CalibrateW2RepackPq2(pq_in, pq_out, /*pin_background_ccd1=*/true).ok());
    auto diag = be.GetW2RepackDiagnostics();
    CHECK(diag.calls == 1u);
    CHECK(diag.pq2_groups == 8u);   // 2 blocks * 4 Had32 groups per PQ2_0 block
    CHECK(diag.q4_groups == 0u);
    CHECK(diag.ccd1_pinned == expect_ccd1_pin);

    // Scalar oracle parity for both PQ2_0 blocks.
    for (std::size_t blk = 0u; blk < 2u; ++blk) {
        std::array<float, 128> tr{};
        for (std::size_t g = 0u; g < 4u; ++g) {
            ScalarHad32(pq_in.data() + blk * 128u + g * 32u, tr.data() + g * 32u);
        }
        int best_c = 1;
        double best_err = std::numeric_limits<double>::infinity();
        for (int c = 1; c <= 32; ++c) {
            const double d = static_cast<double>(c) * 0.0625;
            double err = 0.0;
            for (int i = 0; i < 128; ++i) {
                const double q = std::clamp(std::nearbyint(static_cast<double>(tr[static_cast<std::size_t>(i)]) / d), -1.0, 2.0);
                const double diff = static_cast<double>(tr[static_cast<std::size_t>(i)]) - q * d;
                err += diff * diff;
            }
            if (err < best_err) { best_err = err; best_c = c; }
        }
        const std::uint8_t* bo = pq_out.data() + blk * W2_PQ2_BYTES;
        const std::uint16_t got_bits = static_cast<std::uint16_t>(bo[0]) | (static_cast<std::uint16_t>(bo[1]) << 8u);
        CHECK(got_bits == ScalarEncodeGridScale(best_c));
        const double d = static_cast<double>(best_c) * 0.0625;
        for (int i = 0; i < 128; i += 4) {
            int q[4]{};
            for (int k = 0; k < 4; ++k) {
                q[k] = static_cast<int>(std::clamp(std::nearbyint(static_cast<double>(tr[static_cast<std::size_t>(i + k)]) / d), -1.0, 2.0)) + 1;
            }
            CHECK(bo[2 + i / 4] == static_cast<std::uint8_t>(q[0] | (q[1] << 2) | (q[2] << 4) | (q[3] << 6)));
        }
    }

    // 3 Q4_0 wire blocks (96 floats -> 54 bytes, 3*1 = 3 Had32 groups), unpinned.
    std::vector<float> q4_in(3u * W2_Q4_ELEMENTS, 0.0F);
    for (std::size_t i = 0u; i < q4_in.size(); ++i) {
        q4_in[i] = static_cast<float>(static_cast<int>(i % 13u) - 6) * 0.5F;
    }
    std::vector<std::uint8_t> q4_out(3u * W2_Q4_BYTES, 0xCCu);
    // Q4_0 fail-closed validation checks MUST reject BEFORE incrementing calls.
    {
        const std::uint64_t calls_before = be.GetW2RepackDiagnostics().calls;
        std::vector<float> q4_too_big(W2_Q4_ELEMENTS, -4096.25F);
        CHECK(be.CalibrateW2RepackQ4(q4_too_big, q4_out, false).code == ErrorCode::kInvalidArgument);
        std::vector<float> q4_nan(W2_Q4_ELEMENTS, std::numeric_limits<float>::quiet_NaN());
        CHECK(be.CalibrateW2RepackQ4(q4_nan, q4_out, false).code == ErrorCode::kInvalidArgument);
        std::vector<float> q4_inf(W2_Q4_ELEMENTS, -std::numeric_limits<float>::infinity());
        CHECK(be.CalibrateW2RepackQ4(q4_inf, q4_out, false).code == ErrorCode::kInvalidArgument);
        std::vector<float> q4_misalign(W2_Q4_ELEMENTS - 1u, 1.0F);
        CHECK(be.CalibrateW2RepackQ4(q4_misalign, q4_out, false).code == ErrorCode::kInvalidArgument);
        std::vector<std::uint8_t> q4_short(W2_Q4_BYTES - 1u, 0u);
        CHECK(be.CalibrateW2RepackQ4(std::span<const float>(q4_in).first(W2_Q4_ELEMENTS), q4_short, false).code ==
              ErrorCode::kInvalidArgument);
        std::vector<float> q4_overlap(W2_Q4_ELEMENTS, 0.5F);
        auto q4_overlap_bytes = std::span<std::uint8_t>(reinterpret_cast<std::uint8_t*>(q4_overlap.data()),
                                                        q4_overlap.size() * sizeof(float));
        CHECK(be.CalibrateW2RepackQ4(q4_overlap, q4_overlap_bytes, false).code == ErrorCode::kInvalidArgument);
        CHECK(be.GetW2RepackDiagnostics().calls == calls_before);
    }
    REQUIRE(be.CalibrateW2RepackQ4(q4_in, q4_out, /*pin_background_ccd1=*/false).ok());
    diag = be.GetW2RepackDiagnostics();
    CHECK(diag.calls == 2u);
    CHECK(diag.pq2_groups == 8u);
    CHECK(diag.q4_groups == 3u);    // 3 blocks * 1 Had32 group per Q4_0 block
    CHECK_FALSE(diag.ccd1_pinned);

    // Scalar oracle parity for all 3 Q4_0 blocks.
    for (std::size_t blk = 0u; blk < 3u; ++blk) {
        std::array<float, 32> tr{};
        ScalarHad32(q4_in.data() + blk * 32u, tr.data());
        int best_c = 1;
        double best_err = std::numeric_limits<double>::infinity();
        for (int c = 1; c <= 32; ++c) {
            const double d = static_cast<double>(c) * 0.0625;
            double err = 0.0;
            for (int i = 0; i < 32; ++i) {
                const double q = std::clamp(std::nearbyint(static_cast<double>(tr[static_cast<std::size_t>(i)]) / d), -8.0, 7.0);
                const double diff = static_cast<double>(tr[static_cast<std::size_t>(i)]) - q * d;
                err += diff * diff;
            }
            if (err < best_err) { best_err = err; best_c = c; }
        }
        const std::uint8_t* bo = q4_out.data() + blk * W2_Q4_BYTES;
        const std::uint16_t got_bits = static_cast<std::uint16_t>(bo[0]) | (static_cast<std::uint16_t>(bo[1]) << 8u);
        CHECK(got_bits == ScalarEncodeGridScale(best_c));
        const double d = static_cast<double>(best_c) * 0.0625;
        for (int j = 0; j < 16; ++j) {
            const int lo = static_cast<int>(std::clamp(std::nearbyint(static_cast<double>(tr[static_cast<std::size_t>(j)]) / d), -8.0, 7.0)) + 8;
            const int hi = static_cast<int>(std::clamp(std::nearbyint(static_cast<double>(tr[static_cast<std::size_t>(j + 16)]) / d), -8.0, 7.0)) + 8;
            CHECK(bo[2 + j] == static_cast<std::uint8_t>(lo | (hi << 4)));
        }
    }

    // Verify health diagnostics JSON serializer and multi-backend aggregation.
    const std::string wr_json = ld::BuildW2RepackDiagnosticsJsonForTest(2u, 8u, 3u, true, 47u);
    auto parsed = si::json::parse(wr_json);
    REQUIRE(parsed.ok());
    const auto& obj = parsed.value().as_object();
    REQUIRE(obj.find("calls") != nullptr);
    REQUIRE(obj.find("pq2_groups") != nullptr);
    REQUIRE(obj.find("q4_groups") != nullptr);
    REQUIRE(obj.find("groups") != nullptr);
    REQUIRE(obj.find("ccd1_pinned") != nullptr);
    REQUIRE(obj.find("last_elapsed_us") != nullptr);
    CHECK(obj.find("calls")->as_uint() == 2u);
    CHECK(obj.find("pq2_groups")->as_uint() == 8u);
    CHECK(obj.find("q4_groups")->as_uint() == 3u);
    CHECK(obj.find("groups")->as_uint() == 11u);
    CHECK(obj.find("ccd1_pinned")->as_bool() == true);
    CHECK(obj.find("last_elapsed_us")->as_uint() == 47u);

    ModelBackendStatsSnapshot s1{};
    s1.w2_repack = {1u, 4u, 0u, true, 25u};
    ModelBackendStatsSnapshot s2{};
    s2.w2_repack = {0u, 0u, 0u, false, 0u};  // idle backend must not clobber pinned/elapsed
    const std::array<ModelBackendStatsSnapshot, 2> snaps{s1, s2};
    const auto agg = AggregateModelBackendStats(snaps);
    CHECK(agg.w2_repack.calls == 1u);
    CHECK(agg.w2_repack.pq2_groups == 4u);
    CHECK(agg.w2_repack.ccd1_pinned == true);
    CHECK(agg.w2_repack.last_elapsed_us == 25u);
#endif
}

TEST_CASE("wave15o Group B: opt-in live wave15n_lazy_tree2 dispatch, W15K resolve & JSON") {
#if defined(SONDER_WAVE15K)
    if (!HasRoutedMoeAvx2Support()) return;
    LlamaCppBackend be;
    CHECK_FALSE(be.IsWave15nLazyTree2Enabled());

    const std::vector<std::int32_t> hist{10, 20};
    Wave15nLazyEvalRequest req{};
    req.history = hist;
    req.uni_decile = 5;
    req.bi_decile = 0;  // bucket(hist, 5, 0) = 5 + 22 = 27
    req.vocab = 32;
    req.blocks = 1;
    req.remaining = 4;
    req.temperature = 0.8F;
    req.head_batch_costs = {100.0, 125.0, 160.0, 200.0};
    req.preview_cost = 5.0;
    req.root_cut = 0.2;
    req.child_cut = 0.5;
    req.schema = kCplmTree2LazyPreGateSchema;
    req.sha256 = std::string(64u, 'e');
    // Slot 27 -> ordinary (0.1, 0.05)
    req.survival_pairs[27u * 2u + 0u] = 0.1F;
    req.survival_pairs[27u * 2u + 1u] = 0.05F;

    // Default OFF -> no-op.
    bool root_called = false;
    bool preview_called = false;
    auto off_res = be.EvaluateWave15nLazyTree2(
        req,
        [&](Wave15nLazyDraft&) { root_called = true; },
        [&](Wave15nLazyDraft&) { preview_called = true; });
    CHECK_FALSE(off_res.used_lazy_policy);
    CHECK_FALSE(root_called);
    CHECK_FALSE(preview_called);
    CHECK(be.GetTree2LazyDiagnostics().calls == 0u);

    // Enable opt-in live wave15n_lazy_tree2 path.
    be.SetWave15nLazyTree2Enabled(true);
    CHECK(be.IsWave15nLazyTree2Enabled());
    // Flag enabled without loaded pregate or valid evals MUST report active == false.
    CHECK_FALSE(be.GetTree2LazyDiagnostics().active);

    // 1) ordinary -> B=1, neither callback called.
    auto r_ord = be.EvaluateWave15nLazyTree2(
        req,
        [&](Wave15nLazyDraft&) { root_called = true; },
        [&](Wave15nLazyDraft&) { preview_called = true; });
    CHECK(r_ord.used_lazy_policy);
    CHECK_FALSE(r_ord.fallback_uncalibrated);
    CHECK(r_ord.selected_budget == 1);
    CHECK_FALSE(root_called);
    CHECK_FALSE(preview_called);

    // 2) root -> B=2, only root callback called.
    req.survival_pairs[27u * 2u + 0u] = 0.8F;
    req.survival_pairs[27u * 2u + 1u] = 0.3F;
    auto r_root = be.EvaluateWave15nLazyTree2(
        req,
        [&](Wave15nLazyDraft& d) {
            root_called = true;
            d.primary = 3;
            d.sibling = 7;
            d.first_weight = 0.7;
            d.second_weight = 0.2;
        },
        [&](Wave15nLazyDraft&) { preview_called = true; });
    CHECK(r_root.selected_budget == 2);
    CHECK(root_called);
    CHECK_FALSE(preview_called);

    // 3) preview + W15K configure + w15k_run + w15k_merge + resolve!
    std::array<W15KWeight, 32> w{};
    for (int v = 0; v < 32; ++v) {
        w[static_cast<std::size_t>(v)].d = 0x3C00;
        std::fill_n(w[static_cast<std::size_t>(v)].q, 32, static_cast<std::int8_t>(v % 3));
    }
    std::array<W15KAct, 4> acts{};
    for (auto& a : acts) {
        a.d = 0.0625F;
        std::fill_n(a.code, 32, std::int8_t{1});
    }
    req.survival_pairs[27u * 2u + 0u] = 0.9F;
    req.survival_pairs[27u * 2u + 1u] = 0.8F;
    req.w15k_weights = w.data();
    req.w15k_weight_count = w.size();
    req.w15k_acts = acts.data();
    req.w15k_act_count = acts.size();
    req.accept_uniforms.fill(0.5);
    root_called = false;
    preview_called = false;
    auto r_prev = be.EvaluateWave15nLazyTree2(
        req,
        [&](Wave15nLazyDraft& d) {
            root_called = true;
            d.primary = 3;
            d.sibling = 19;
            d.first_weight = 0.6;
            d.second_weight = 0.3;
        },
        [&](Wave15nLazyDraft& d) {
            preview_called = true;
            d.child = 7;
            d.prob_primary = 0.7;
            d.prob_sibling = 0.2;
            d.prob_child_given_primary = 0.8;
        });
    CHECK(root_called);
    CHECK(preview_called);
    CHECK(r_prev.selected_budget >= 2);
    CHECK(r_prev.selected_budget <= 4);
    CHECK(r_prev.configured_ok);
    CHECK(r_prev.resolved_ok);
    CHECK(r_prev.emitted_count >= 1);
    CHECK(r_prev.emitted_tokens[0] >= 0);
    CHECK(r_prev.emitted_tokens[0] < 32);

    // 4) Uncalibrated / non-monotonic costs -> fail closed to B=1 fallback without clobbering metadata.
    req.head_batch_costs = {100.0, 180.0, 150.0, 200.0};
    req.schema = "bad_schema_should_not_stick";
    req.sha256 = std::string(64u, 'f');
    auto r_bad = be.EvaluateWave15nLazyTree2(req, nullptr, nullptr);
    CHECK(r_bad.fallback_uncalibrated);
    CHECK(r_bad.selected_budget == 1);

    const auto diag = be.GetTree2LazyDiagnostics();
    CHECK(diag.active);
    CHECK(diag.calls == 4u);
    CHECK(diag.ordinary_b1 == 1u);
    CHECK(diag.root_b2 == 1u);
    CHECK(diag.preview_evals == 1u);
    CHECK(diag.fallback_uncalibrated == 1u);
    CHECK(diag.schema == kCplmTree2LazyPreGateSchema);
    CHECK(diag.sha256 == std::string(64u, 'e'));

    // R1 routing regression: verify ExtractWave15nPreviewProbs routes lexical primary & child winners.
    {
        Tree2DraftProposal prop{};
        prop.root_id = {42, 7};
        prop.confidence = {0.35, 0.88};  // [pointer, lexical]
        prop.routed_lexical_primary = true;
        prop.has_child_features = true;
        prop.child_routed_lexical_primary = true;
        prop.child_pointer_prob = 0.0;
        prop.child_lexical_prob = 0.79;
        const auto routed = ExtractWave15nPreviewProbs(prop);
        CHECK(routed.primary == doctest::Approx(0.88).epsilon(1e-12));
        CHECK(routed.sibling == doctest::Approx(0.12).epsilon(1e-12));  // clamped to 1.0 - p0
        CHECK(routed.child_given_primary == doctest::Approx(0.79).epsilon(1e-12));

        wave15n::Policy pol{};
        pol.gate.root_cut = 0.2;
        pol.gate.child_cut = 0.5;
        pol.cost = {100.0, 110.0, 115.0, 120.0};
        pol.preview_cost = 5.0;
        // Routed child prob 0.79 selects B=4 (vs unrouted child_pointer_prob=0.0 which could never beat B=3).
        CHECK(pol.preview(routed.primary, routed.sibling, routed.child_given_primary) == 4);
        CHECK(pol.preview(routed.primary, routed.sibling, 0.0) < 4);

        // Single-expert lexical-only root candidate (root_id={42, -1}, conf={0.0, 0.88}).
        Tree2DraftProposal lex_only{};
        lex_only.root_id = {42, -1};
        lex_only.confidence = {0.0, 0.88};
        lex_only.routed_lexical_primary = true;
        const auto lo = ExtractWave15nPreviewProbs(lex_only);
        CHECK(lo.primary == doctest::Approx(0.88).epsilon(1e-12));
        CHECK(lo.sibling == 0.0);
        CHECK(lo.child_given_primary == 0.0);
    }

    const std::string lz_json = ld::BuildCplmTree2LazyDiagnosticsJsonForTest(
        true, true, std::string(kCplmTree2LazyPreGateSchema), std::string(64u, 'e'),
        diag.calls, diag.ordinary_b1, diag.root_b2, diag.preview_evals, diag.fallback_uncalibrated);
    CHECK(lz_json.find("\"tree2_lazy_active\":true") != std::string::npos);
    CHECK(lz_json.find("\"tree2_lazy_schema\":\"cplm_tree2_lazy_pregate_v1\"") != std::string::npos);
    CHECK(lz_json.find("\"tree2_lazy_sha256\":\"" + std::string(64u, 'e') + "\"") != std::string::npos);
    CHECK(lz_json.find("\"lazy_tree2\":{\"calls\":4,\"ordinary_b1\":1,\"root_b2\":1,\"preview_evals\":1,\"greedy_fixed_b3_plus\":0,\"fallback_uncalibrated\":1}") !=
          std::string::npos);
#endif
}

TEST_CASE("wave15o Group B: golden deployable .cplm.safetensors companion load & tamper rejections") {
    constexpr std::size_t kD = 16u;
    constexpr std::size_t kDc = 8u;
    constexpr std::size_t kV = kOcsr14VocabSize;

    const auto blob = BuildMiniOcsr14Blob(/*target_tok=*/42u, /*code_val=*/30730u);

    std::array<float, 2 * 66 * 2> surv{};
    surv[0] = 0.9F;
    surv[1] = 0.8F;
    std::string lp_sha;
    const std::string lp_inner = MakeCanonicalLazyPreGateInner(0.75, 20.0, surv, &lp_sha);
    std::string t2_sha;
    const std::string t2_inner = MakeCanonicalTree2DraftGateInner(&t2_sha);
    std::string bc_sha;
    const std::string bc_inner = MakeCanonicalBudgetCtrlInner(&bc_sha);
    const std::string rg10_inner =
        "{\"feature_mean\":[0,0,0,0,0,0,0,0,0],"
        "\"feature_std\":[1,1,1,1,1,1,1,1,1],"
        "\"param_bytes\":112,"
        "\"schema_version\":\"contextual_richgate_10f_noc3_v1\","
        "\"weights\":[0,0,0,0,0,0,0,0,0,0]}";
    const std::string rg10_sha = Sha256Hex(rg10_inner);

    const std::string full_env =
        "{\"contextual_richgate_10f_noc3\":" + rg10_inner +
        ",\"contextual_richgate_6f\":null"
        ",\"cplm_tree2_budget_controller\":" + bc_inner +
        ",\"richgate_10f_noc3_sha256\":\"" + rg10_sha + "\""
        ",\"schema_version\":\"orrery_cplm_lex_activation_v1\""
        ",\"tree2_budget_sha256\":\"" + bc_sha + "\""
        ",\"tree2_draft_gate\":" + t2_inner +
        ",\"tree2_draft_sha256\":\"" + t2_sha + "\""
        ",\"tree2_lazy_pregate\":" + lp_inner +
        ",\"tree2_lazy_pregate_sha256\":\"" + lp_sha + "\"}";

    // Variant 1: full deployable rans_v1 + mkn_u16_v1 + OCSR14 + 10f_noc3 + 2x16 + 2x12 + 1,056 B lazy pregate.
    CplmHead rans_head;
    std::string err;
    const auto sf_rans = BuildDeployableRansSafetensors(kD, kDc, blob, full_env);
    REQUIRE_MESSAGE(CplmHead::LoadFromMemory(sf_rans.data(), sf_rans.size(), kD, kV, rans_head, err), err);
    CHECK(rans_head.lex_format() == "rans_v1");
    CHECK(rans_head.richgate_schema() == "contextual_richgate_10f_noc3_v1");
    CHECK(rans_head.tree2_draft_active());
    CHECK(rans_head.tree2_budget_active());
    CHECK(rans_head.tree2_lazy_pregate_active());
    CHECK(rans_head.tree2_lazy_pregate_schema() == kCplmTree2LazyPreGateSchema);
    CHECK(rans_head.tree2_lazy_pregate_sha256() == lp_sha);
    int uni_dec = 0, bi_dec = 0;
    rans_head.ComputeTree2LazyDeciles(10, 20, uni_dec, bi_dec);
    CHECK(uni_dec >= 1);
    CHECK(bi_dec >= 1);

    // Variant 2: deployable dense_v1 + (1,14) novel_lex_gate_proj + 160 B 12f_decl + 1,056 B lazy pregate.
    std::string d12_sha;
    const std::string d12_inner = MakeCanonical12fDeclInner(&d12_sha);
    const std::string decl_env =
        "{\"contextual_richgate_12f_decl\":" + d12_inner +
        ",\"richgate_12f_decl_sha256\":\"" + d12_sha + "\""
        ",\"schema_version\":\"orrery_cplm_lex_activation_v1\""
        ",\"tree2_lazy_pregate\":" + lp_inner +
        ",\"tree2_lazy_pregate_sha256\":\"" + lp_sha + "\"}";
    CplmHead decl_head;
    const auto sf_decl = BuildDeployableDense14Safetensors(kD, kDc, 64u, decl_env);
    REQUIRE_MESSAGE(CplmHead::LoadFromMemory(sf_decl.data(), sf_decl.size(), kD, 64u, decl_head, err), err);
    CHECK(decl_head.richgate_schema() == "contextual_richgate_12f_decl_v1");
    CHECK(decl_head.tree2_lazy_pregate_active());

    // Fail-closed deployable-contract & digest-tamper rejections:
    CplmHead bad;
    // (a) Invalid cplm_companion_kind.
    const auto bad_kind = BuildDeployableRansSafetensors(kD, kDc, blob, full_env, "receipt_only");
    CHECK_FALSE(CplmHead::LoadFromMemory(bad_kind.data(), bad_kind.size(), kD, kV, bad, err));
    // (b) Missing orrery_cplm_lex_vocab_size on deployable rans_v1.
    const auto miss_v = BuildDeployableRansSafetensors(kD, kDc, blob, full_env, "deployable", "32768", "mkn_u16_v1", false, true, false);
    CHECK_FALSE(CplmHead::LoadFromMemory(miss_v.data(), miss_v.size(), kD, kV, bad, err));
    // (c) Wrong/zero orrery_cplm_lex_vocab_size.
    const auto zero_v = BuildDeployableRansSafetensors(kD, kDc, blob, full_env, "deployable", "0");
    CHECK_FALSE(CplmHead::LoadFromMemory(zero_v.data(), zero_v.size(), kD, kV, bad, err));
    // (d) Missing explicit orrery_cplm_lex_score_encoding on deployable rans_v1.
    const auto miss_enc = BuildDeployableRansSafetensors(kD, kDc, blob, full_env, "deployable", "32768", "mkn_u16_v1", false, false, true);
    CHECK_FALSE(CplmHead::LoadFromMemory(miss_enc.data(), miss_enc.size(), kD, kV, bad, err));
    // (e) Tampered inner payload_sha256 on 1,056 B lazy pregate.
    std::string bad_lp_sha;
    const std::string bad_lp_inner = MakeCanonicalLazyPreGateInner(0.75, 20.0, surv, &bad_lp_sha, /*tamper_payload_sha=*/true);
    const std::string bad_lp_env =
        "{\"schema_version\":\"orrery_cplm_lex_activation_v1\",\"tree2_lazy_pregate\":" +
        bad_lp_inner + ",\"tree2_lazy_pregate_sha256\":\"" + bad_lp_sha + "\"}";
    const auto sf_bad_inner = BuildDeployableDense14Safetensors(kD, kDc, 64u, bad_lp_env);
    CHECK_FALSE(CplmHead::LoadFromMemory(sf_bad_inner.data(), sf_bad_inner.size(), kD, 64u, bad, err));
    // (f) Tampered outer tree2_lazy_pregate_sha256.
    std::string forged_lp_sha = lp_sha;
    forged_lp_sha[0] = (forged_lp_sha[0] == 'a') ? 'b' : 'a';
    const std::string forged_lp_env =
        "{\"schema_version\":\"orrery_cplm_lex_activation_v1\",\"tree2_lazy_pregate\":" +
        lp_inner + ",\"tree2_lazy_pregate_sha256\":\"" + forged_lp_sha + "\"}";
    const auto sf_bad_outer = BuildDeployableDense14Safetensors(kD, kDc, 64u, forged_lp_env);
    CHECK_FALSE(CplmHead::LoadFromMemory(sf_bad_outer.data(), sf_bad_outer.size(), kD, 64u, bad, err));
    // (g) Mutual exclusion: 10f_noc3 + 12f_decl together rejected.
    const std::string both_rg_env =
        "{\"contextual_richgate_10f_noc3\":" + rg10_inner +
        ",\"contextual_richgate_12f_decl\":" + d12_inner +
        ",\"richgate_10f_noc3_sha256\":\"" + rg10_sha + "\""
        ",\"richgate_12f_decl_sha256\":\"" + d12_sha + "\""
        ",\"schema_version\":\"orrery_cplm_lex_activation_v1\"}";
    const auto sf_both_rg = BuildDeployableDense14Safetensors(kD, kDc, 64u, both_rg_env);
    CHECK_FALSE(CplmHead::LoadFromMemory(sf_both_rg.data(), sf_both_rg.size(), kD, 64u, bad, err));

    // (h) Non-monotonic price_profile in tree2_lazy_pregate rejected at load time.
    {
        const auto [b64, psha] = PackF32Payload(surv.data(), surv.size());
        const double rc = (2712.690 - 2272.650 + 0.75) / 2000.0;
        const double cc = (4193.158 - 3000.0 + 20.0) / 2000.0;
        const std::string nonmono_inner =
            "{\"child_cut\":[" + FmtDouble(cc) + "," + FmtDouble(cc) + "]"
            ",\"gain_us\":[2000,2000],\"greedy_dynamic_opt_in\":false,\"greedy_fixed_budget\":2"
            ",\"modes\":[\"greedy\",\"T0.8\"],\"param_bytes\":1056,\"payload_b64\":\"" + b64 +
            "\",\"payload_sha256\":\"" + psha + "\",\"preview_us\":20"
            ",\"price_profile\":[2272.65,3000.0,2712.69,4193.158],\"pseudo_count\":4"
            ",\"root_cut\":[" + FmtDouble(rc) + "," + FmtDouble(rc) + "],\"root_us\":0.75"
            ",\"schema_version\":\"cplm_tree2_lazy_pregate_v1\",\"slots\":66}";
        const std::string nonmono_sha = Sha256Hex(nonmono_inner);
        const std::string nonmono_env =
            "{\"schema_version\":\"orrery_cplm_lex_activation_v1\",\"tree2_lazy_pregate\":" +
            nonmono_inner + ",\"tree2_lazy_pregate_sha256\":\"" + nonmono_sha + "\"}";
        const auto sf_nonmono = BuildDeployableDense14Safetensors(kD, kDc, 64u, nonmono_env);
        CHECK_FALSE(CplmHead::LoadFromMemory(sf_nonmono.data(), sf_nonmono.size(), kD, 64u, bad, err));
    }

    // (i) Unconditional synthetic deployable (1,21) novel_lex_gate_proj + (1,14) morph_gate_proj
    //     under mkn=1, skip=1, rich=1, morph=1, vocab=32768 (zero external file dependency).
    {
        using Entry = std::tuple<std::string, std::string, std::vector<std::uint64_t>, std::vector<std::uint8_t>>;
        const auto bsha = Ocsr14Sha256(blob.data(), blob.size());
        const std::string bsha_hex = Ocsr14BytesToHex(bsha.data(), bsha.size());
        std::vector<Entry> e21 = {
            {"cplm_head.q_sym_proj.weight", "F32", {kDc, kD}, F32Bytes(kDc * kD, 0.01F)},
            {"cplm_head.k_sym_proj.weight", "F32", {kDc, kD}, F32Bytes(kDc * kD, 0.01F)},
            {"cplm_head.q_sym_norm.weight", "F32", {kDc}, F32Bytes(kDc, 1.0F)},
            {"cplm_head.k_sym_norm.weight", "F32", {kDc}, F32Bytes(kDc, 1.0F)},
            {"cplm_head.w_copy_sym", "F32", {kD}, F32Bytes(kD, 0.01F)},
            {"cplm_head.copy_sym_bias", "F32", {1u}, F32Bytes(1u, 0.0F)},
            {"cplm_head.k_sym_sink", "F32", {kDc}, F32Bytes(kDc, 0.01F)},
            {"cplm_head.sink_sym_bias", "F32", {1u}, F32Bytes(1u, 0.0F)},
            {"cplm_head.q_ind_proj.weight", "F32", {kDc, kD}, F32Bytes(kDc * kD, 0.01F)},
            {"cplm_head.k_ind_proj.weight", "F32", {kDc, kD}, F32Bytes(kDc * kD, 0.01F)},
            {"cplm_head.q_ind_norm.weight", "F32", {kDc}, F32Bytes(kDc, 1.0F)},
            {"cplm_head.k_ind_norm.weight", "F32", {kDc}, F32Bytes(kDc, 1.0F)},
            {"cplm_head.w_copy_ind", "F32", {kD}, F32Bytes(kD, 0.01F)},
            {"cplm_head.copy_ind_bias", "F32", {1u}, F32Bytes(1u, 0.0F)},
            {"cplm_head.k_ind_sink", "F32", {kDc}, F32Bytes(kDc, 0.01F)},
            {"cplm_head.sink_ind_bias", "F32", {1u}, F32Bytes(1u, 0.0F)},
            {"cplm_head.sink_ind_len_scale", "F32", {1u}, F32Bytes(1u, 0.0F)},
            {"cplm_head.ssmax_ind", "F32", {1u}, F32Bytes(1u, 0.0F)},
            {"cplm_head.sfx_weights", "F32", {3u}, F32Bytes(3u, 0.0F)},
            {"cplm_head.raw_recency", "F32", {1u}, F32Bytes(1u, 0.0F)},
            {"cplm_head.router_gate_prior", "F32", {10u, 2u}, F32Bytes(20u, 0.0F)},
            {"cplm_head.router_gate_fc1.weight", "F32", {16u, 10u}, F32Bytes(160u, 0.0F)},
            {"cplm_head.router_gate_fc1.bias", "F32", {16u}, F32Bytes(16u, 0.0F)},
            {"cplm_head.router_gate_fc2.weight", "F32", {2u, 16u}, F32Bytes(32u, 0.0F)},
            {"cplm_head.novel_lex_gate_proj.weight", "F32", {1u, 21u}, F32Bytes(21u, 0.0F)},
            {"cplm_head.novel_lex_gate_proj.bias", "F32", {1u}, F32Bytes(1u, 0.0F)},
            {"cplm_head.morph_gate_proj.weight", "F32", {1u, 14u}, F32Bytes(14u, 0.0F)},
            {"cplm_head.morph_gate_proj.bias", "F32", {1u}, F32Bytes(1u, 0.0F)},
            {"cplm_head.raw_beta_skip", "F32", {1u}, F32Bytes(1u, 0.0F)},
            {"cplm_head.lex_rans_v1_blob", "U8", {blob.size()}, blob},
        };
        const std::string meta21 =
            "{\"cplm_companion_kind\":\"deployable\""
            ",\"orrery_cplm_dim\":\"" + std::to_string(kDc) + "\""
            ",\"orrery_cplm_use_induction\":\"1\""
            ",\"orrery_cplm_use_uncertainty_gate\":\"1\""
            ",\"orrery_cplm_use_novel_lexical_mem\":\"1\""
            ",\"orrery_cplm_use_dirichlet_backoff\":\"0\""
            ",\"orrery_cplm_use_mkn_backoff\":\"1\""
            ",\"orrery_cplm_use_skip_bigram\":\"1\""
            ",\"orrery_cplm_use_rich_lex_gate\":\"1\""
            ",\"orrery_cplm_use_subword_morphology\":\"1\""
            ",\"orrery_cplm_lex_format\":\"rans_v1\""
            ",\"orrery_bos_token_id\":\"15\""
            ",\"orrery_cplm_lex_score_encoding\":\"mkn_u16_v1\""
            ",\"orrery_cplm_lex_vocab_size\":\"32768\""
            ",\"orrery_cplm_lex_rans_blob_sha256\":\"" + bsha_hex + "\""
            ",\"orrery_cplm_lex_receipt_json\":\"" + EscapeJson(full_env) + "\"}";
        const auto sf21 = BuildSafetensorsBytes(meta21, e21);
        CplmHead h21;
        REQUIRE_MESSAGE(CplmHead::LoadFromMemory(sf21.data(), sf21.size(), kD, kV, h21, err), err);
        CHECK(h21.weights().novel_lex_gate_w.size() == 21u);
        CHECK(h21.weights().morph_gate_w.size() == 14u);
        CHECK(h21.tree2_lazy_pregate_active());
    }

    // Optional cross-repo golden artifact check (set SONDER_GOLDEN_DEPLOYABLE_CPLM).
    if (const char* env_path = std::getenv("SONDER_GOLDEN_DEPLOYABLE_CPLM");
        env_path != nullptr && env_path[0] != '\0') {
        const std::filesystem::path gpath(env_path);
        REQUIRE(std::filesystem::is_regular_file(gpath));
        CplmHead ghead;
        std::string gerr;
        REQUIRE_MESSAGE(CplmHead::LoadFromSafetensors(gpath, 128u, 32768u, ghead, gerr), gerr);
        CHECK(ghead.lex_format() == "rans_v1");
        CHECK(ghead.richgate_schema() == "contextual_richgate_10f_noc3_v1");
        CHECK(ghead.tree2_draft_active());
        CHECK(ghead.tree2_budget_active());
        CHECK(ghead.tree2_lazy_pregate_active());
        CHECK(ghead.tree2_lazy_pregate_schema() == kCplmTree2LazyPreGateSchema);
        CHECK(ghead.weights().novel_lex_gate_w.size() == 21u);
        CHECK(ghead.weights().morph_gate_w.size() == 14u);
    }
}

TEST_CASE("wave15o Group C: all 4 Wave-11 SI AST orphans through real production entry points") {
    // Orphans #1 & #2: RevokeKvPrefixGeneration + StoreResident via LlamaCppBackend.
    {
        LlamaCppBackend be;
        const std::string p_hex(64u, 'a');
        const std::string s_hex(64u, 'b');
        const std::string cal_sha(64u, 'c');
        const std::string pfx_sha(64u, 'd');
        const KvPrefixHintIdentity auth{p_hex, s_hex, "m1", "t1", "c1"};
        const std::vector<Token> tokens{10, 20, 30, 40};
        const std::uint64_t bytes = 4096u;
        KvPrefixHintBinding binding{auth, cal_sha, pfx_sha, bytes, 1u, 1u, 1u, 1u, tokens};
        const std::vector<std::uint8_t> blob(64u, 0x5Au);
        const std::string hint_g1 = MakeCanonicalHintJson(p_hex, s_hex, cal_sha, pfx_sha, bytes, 1u, 1u, 1000u);
        const std::string bad_revoke =
            "{\"minimum_generation\":2,\"principal_sha256\":\"" + std::string(64u, 'f') +
            "\",\"schema\":\"sonder.runtime.kv_prefix_revoke/1\",\"scope_sha256\":\"" + s_hex + "\"}";
        const std::string ok_revoke =
            "{\"minimum_generation\":2,\"principal_sha256\":\"" + p_hex +
            "\",\"schema\":\"sonder.runtime.kv_prefix_revoke/1\",\"scope_sha256\":\"" + s_hex + "\"}";
#if defined(SONDER_WAVE15M) && SONDER_WAVE15M
        REQUIRE(be.AuthorizeKvPrefixHintScope(auth, cal_sha, pfx_sha, bytes, 1u, 1u, 1u, 1u, tokens));

        // Empty blob, mismatched binding, and negative/NaN estimated_recompute_ms rejected fail-closed.
        CHECK_FALSE(be.PublishVerifiedForegroundPrefix(binding, {}));
        CHECK_FALSE(be.PublishVerifiedForegroundPrefix(binding, blob, -0.5));
        CHECK_FALSE(be.PublishVerifiedForegroundPrefix(binding, blob, std::numeric_limits<double>::quiet_NaN()));
        KvPrefixHintBinding bad_binding = binding;
        bad_binding.generation = 2u;
        CHECK_FALSE(be.PublishVerifiedForegroundPrefix(bad_binding, blob));
        // Valid StoreResident succeeds with request_soft_lease=false.
        REQUIRE(be.PublishVerifiedForegroundPrefix(binding, blob, 1.25));

        CHECK(be.ApplyKvPrefixHintJson(auth, hint_g1) == KvPrefixHintOutcome::kAccepted);
        // Consumed binding cannot overwrite resident entry via StoreResident.
        CHECK_FALSE(be.PublishVerifiedForegroundPrefix(binding, blob));

        // Revocation JSON validation: wrong principal/scope/schema/floor rejected.
        CHECK_FALSE(be.RevokeKvPrefixHintJson(auth, bad_revoke));
        CHECK_FALSE(be.RevokeKvPrefixHintGeneration(auth, 0u));
        CHECK(be.RevokeKvPrefixHintGeneration(auth, 1u));

        // Valid revocation advances floor to 2 and revokes active lease.
        CHECK(be.RevokeKvPrefixHintJson(auth, ok_revoke));
        // Stale gen=1 hint is now denied after floor bumped to 2.
        CHECK(be.ApplyKvPrefixHintJson(auth, hint_g1) == KvPrefixHintOutcome::kDenied);
        CHECK_FALSE(be.RevokeKvPrefixHintGeneration(auth, 1u));
#else
        CHECK_FALSE(be.AuthorizeKvPrefixHintScope(auth, cal_sha, pfx_sha, bytes, 1u, 1u, 1u, 1u, tokens));
        CHECK_FALSE(be.PublishVerifiedForegroundPrefix(binding, blob, 1.25));
        CHECK(be.ApplyKvPrefixHintJson(auth, hint_g1) == KvPrefixHintOutcome::kDenied);
        CHECK_FALSE(be.RevokeKvPrefixHintJson(auth, bad_revoke));
        CHECK_FALSE(be.RevokeKvPrefixHintJson(auth, ok_revoke));
        CHECK_FALSE(be.RevokeKvPrefixHintGeneration(auth, 1u));
#endif

        // Core Backend wrapper `revoke_llamacpp_kv_prefix_hint_json` fails closed cleanly with no active runtime.
        auto core_be = si::make_llamacpp_backend();
        REQUIRE(core_be != nullptr);
        const si::LlamaCppKvPrefixHintIdentity core_auth{p_hex, s_hex, "m1", "t1", "c1"};
        CHECK_FALSE(si::revoke_llamacpp_kv_prefix_hint_json(*core_be, core_auth, ok_revoke));
    }

    // Orphan #3: SpeculativeVerifier::reset_distribution_observations via ResetSpeculativeDistributionWindow.
    {
        LlamaCppBackend be;
        const std::array<double, 2> p{0.8, 0.2};
        const std::array<double, 2> q{0.3, 0.7};
        REQUIRE(be.ObserveProposalDistribution(p, q, 1));
        REQUIRE(be.ObserveProposalDistribution(p, q, 0));
        auto before = be.GetSpeculativeDistributionDiagnostics();
        CHECK(before.sample_count == 2u);
        CHECK(before.mean_tv_distance == doctest::Approx(0.5).epsilon(1e-9));
        CHECK(before.observed_accept_rate == doctest::Approx(0.5).epsilon(1e-9));

        be.ResetSpeculativeDistributionWindow();
        auto after = be.GetSpeculativeDistributionDiagnostics();
        CHECK(after.sample_count == 0u);
        CHECK(after.mean_tv_distance == 0.0);
        CHECK(after.mean_expected_acceptance == 0.0);
        CHECK(after.finite);
    }

    // Orphan #4: NormalizeChatMessagesForLlamaCpp wired into BuildDirectChatPromptPlan.
    {
        auto render_chatml = [](const std::vector<ChatTurn>& turns, bool add_assistant) -> si::Result<std::string> {
            std::string out;
            for (const auto& t : turns) {
                out += "<|im_start|>" + t.role + "\n" + t.content + "<|im_end|>\n";
            }
            if (add_assistant) out += "<|im_start|>assistant\n";
            return out;
        };

        // Ordinary chat stays byte-for-byte unchanged.
        si::ChatRequest plain_req;
        plain_req.messages.push_back(si::ChatMessage{"user", "hello"});
        plain_req.messages.push_back(si::ChatMessage{"assistant", "hi"});
        plain_req.messages.push_back(si::ChatMessage{"user", "bye"});
        const auto plain_plan = ld::BuildDirectChatPromptPlan(plain_req, render_chatml);
        REQUIRE(plain_plan.status.ok());
        std::string plain_joined;
        for (const auto& s : plain_plan.segments) plain_joined += s.text;
        CHECK(plain_joined ==
              "<|im_start|>user\nhello<|im_end|>\n"
              "<|im_start|>assistant\nhi<|im_end|>\n"
              "<|im_start|>user\nbye<|im_end|>\n"
              "<|im_start|>assistant\n");

        // Assistant tool_calls + role=="tool" correlation metadata normalized cleanly.
        si::ChatRequest tool_req;
        tool_req.messages.push_back(si::ChatMessage{"user", "check weather"});
        si::ChatMessage asst{"assistant", "calling"};
        asst.tool_calls.push_back(si::ToolCall{"call_1", "get_weather", "{\"city\":\"NYC\"}"});
        tool_req.messages.push_back(asst);
        si::ChatMessage tres{"tool", "sunny"};
        tres.tool_call_id = "call_1";
        tres.name = "get_weather";
        tool_req.messages.push_back(tres);
        const auto tool_plan = ld::BuildDirectChatPromptPlan(tool_req, render_chatml);
        REQUIRE(tool_plan.status.ok());
        std::string tool_joined;
        for (const auto& s : tool_plan.segments) tool_joined += s.text;
        CHECK(tool_joined.find("<tool_call>") != std::string::npos);
        CHECK(tool_joined.find("</tool_call>") != std::string::npos);
        CHECK(tool_joined.find("<tool_response>") != std::string::npos);
        CHECK(tool_joined.find("call_1") != std::string::npos);

        // Template dropping raw "tool" role triggers coerce_tool_role_to_user=true retry.
        auto drop_tool_role = [](const std::vector<ChatTurn>& turns, bool add_assistant) -> si::Result<std::string> {
            std::string out;
            for (const auto& t : turns) {
                if (t.role == "tool") continue;
                out += "<|im_start|>" + t.role + "\n" + t.content + "<|im_end|>\n";
            }
            if (add_assistant) out += "<|im_start|>assistant\n";
            return out;
        };
        const auto retry_plan = ld::BuildDirectChatPromptPlan(tool_req, drop_tool_role);
        REQUIRE(retry_plan.status.ok());
        std::string retry_joined;
        for (const auto& s : retry_plan.segments) retry_joined += s.text;
        CHECK(retry_joined.find("<|im_start|>user\n<tool_response>") != std::string::npos);
    }
}
