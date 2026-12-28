// Wave-15J Round-2 integration & regression tests:
//   - Daybreak SI-01: verify_pq2_to_q2_gguf rejects stock Q2_0-only GGUFs (pq2_tensor_count == 0)
//     while accepting real PQ2_0 -> Q2_0 conversion.
//   - Daybreak SI-02: StrictReceiptJsonParser AND outer StrictJsonParser enforce strict RFC 3629 UTF-8
//     (including exact boundary codepoints U+0080, U+07FF/overlong E0, U+D7FF, U+D800, U+10FFFF, >U+10FFFF).
//   - Batch scheduler hardening: EvaluatePhysicalPreemptionCost saturates overflowing +Inf costs.
//   - Wave-22 lane03: SONDER_WAVE15J pure-C17 AVX2 RoutedMoePair + Down full-layer B=2..4 grouping
//     (0-bit-diff parity vs sequential m=1 across nt={1,2,4,8}, swapped winner ranks, Had32/native, -128..127).
//   - Wave-22 lane04 & cross-repo Orrery envelope:
//       * exact Orrery `build_cplm_lex_activation_envelope` JSON bundling `contextual_richgate_10f_noc3`
//         (`contextual_richgate_6f: null`, `richgate_10f_noc3_sha256`) + `tree2_draft_gate`
//         (`expert_order`, canonical 16 `feature_names`, `weights_f32`, `payload_b64`, `payload_sha256`,
//         `tree2_draft_sha256`), loaded via `CplmHead::LoadFromMemory`
//       * 1-bit flip in `payload_b64`, orphan `richgate_10f_noc3_sha256`, `weights` vs `weights_f32`
//         mismatch, missing `expert_order`, wrong `feature_names`, non-finite weights all fail closed
//       * `depth == 0` off-by-one abstention, zero-weight CSR slot protection, pointer vs lexical routing
//         switch, EOG/sep stop, empty-support abstention, immutable snapshot, T=0.8 disabled-by-default.
//   - Wave-6 Orphan #2: ProbeGgufKvRotationSupportWithReason exact support & non-default reasons +
//     LlamaCppBackend::Load ModelInfo propagation.
//   - Wave-6 Orphan #12: persistent `TelemetrySink` / `StatsToFields` full 12-field uint64 JSON round-trip
//     (including > 2^53 precision) + exact `EmitPrefixCheckpoint` contract.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include "batch_scheduler.hpp"
#include "cplm_sidecar.hpp"
#include "cplm_tree_driver.hpp"
#include "kv_policy.hpp"
#include "ocsr14_unpack.hpp"
#include "prefix_checkpoints.hpp"
#include "routed_cpu_moe.hpp"
#include "routed_moe_swiglu.hpp"
#include "routed_moe_swiglu_avx2_internal.hpp"
#if defined(SONDER_WAVE15J)
#include "routed_moe_batch.h"
#endif
#include "sonder/backends/llamacpp/llamacpp_backend.h"
#include "sonder/inference/json.hpp"
#include "sonder/inference/pq2_reblock.hpp"

namespace {

using namespace sonder::backends::llamacpp;
namespace si = sonder::inference;
namespace cm = sonder::backends::llamacpp::cpu_moe;
namespace ts = sonder::backends::llamacpp::tree_spec;

void AppendU32(std::vector<std::uint8_t>& out, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<std::uint8_t>((v >> (i * 8)) & 0xFFu));
}
void AppendU64(std::vector<std::uint8_t>& out, std::uint64_t v) {
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<std::uint8_t>((v >> (i * 8)) & 0xFFu));
}
void AppendGgufStr(std::vector<std::uint8_t>& out, std::string_view s) {
    AppendU64(out, s.size());
    out.insert(out.end(), s.begin(), s.end());
}
void AppendKvStr(std::vector<std::uint8_t>& out, std::string_view k, std::string_view v) {
    AppendGgufStr(out, k);
    AppendU32(out, 8u);
    AppendGgufStr(out, v);
}
void AppendKvU32(std::vector<std::uint8_t>& out, std::string_view k, std::uint32_t v) {
    AppendGgufStr(out, k);
    AppendU32(out, 4u);
    AppendU32(out, v);
}

std::vector<std::uint8_t> BuildSingleTensorGguf(std::uint32_t tensor_type,
                                                std::uint64_t dim0,
                                                const std::vector<std::uint8_t>& payload) {
    std::vector<std::uint8_t> buf;
    buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
    AppendU32(buf, 3u);
    AppendU64(buf, 1u);
    AppendU64(buf, 0u);
    AppendGgufStr(buf, "w.weight");
    AppendU32(buf, 1u);
    AppendU64(buf, dim0);
    AppendU32(buf, tensor_type);
    AppendU64(buf, 0u);
    while ((buf.size() % 32u) != 0u) buf.push_back(0u);
    buf.insert(buf.end(), payload.begin(), payload.end());
    return buf;
}

std::vector<std::uint8_t> BuildKvProbeGguf(std::string_view arch,
                                           std::uint32_t head_count,
                                           std::uint32_t key_length,
                                           bool include_head_count = true,
                                           bool include_key_length = true) {
    std::vector<std::uint8_t> buf;
    buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
    const std::uint64_t kv_count = 1u + (include_head_count ? 1u : 0u) + (include_key_length ? 1u : 0u);
    AppendU32(buf, 3u);
    AppendU64(buf, 0u);
    AppendU64(buf, kv_count);
    AppendKvStr(buf, "general.architecture", arch);
    const std::string pfx(arch);
    if (include_head_count) AppendKvU32(buf, pfx + ".attention.head_count", head_count);
    if (include_key_length) AppendKvU32(buf, pfx + ".attention.key_length", key_length);
    while ((buf.size() % 32u) != 0u) buf.push_back(0u);
    return buf;
}

struct TempDir {
    std::filesystem::path dir;
    explicit TempDir(const char* name) : dir(std::filesystem::temp_directory_path() / name) {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir, ec);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
    void Write(const char* file, const std::vector<std::uint8_t>& bytes) const {
        std::ofstream ofs(dir / file, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }
};

struct XorShift32 {
    std::uint32_t s = 0x15F02026u;
    std::uint32_t Next() noexcept {
        s ^= s << 13u;
        s ^= s >> 17u;
        s ^= s << 5u;
        return s;
    }
};

struct ScopedEnvVar {
    const char* name;
    bool had_prev = false;
    std::string prev;
    ScopedEnvVar(const char* k, const char* v) : name(k) {
        if (const char* old = std::getenv(k); old != nullptr) {
            had_prev = true;
            prev = old;
        }
#if defined(_WIN32)
        _putenv_s(k, v ? v : "");
#else
        if (v) setenv(k, v, 1);
        else unsetenv(k);
#endif
    }
    ~ScopedEnvVar() {
#if defined(_WIN32)
        _putenv_s(name, had_prev ? prev.c_str() : "");
#else
        if (had_prev) setenv(name, prev.c_str(), 1);
        else unsetenv(name);
#endif
    }
};

std::string PathToUtf8(const std::filesystem::path& p) {
    const auto u = p.u8string();
    return std::string(u.begin(), u.end());
}

std::string Base64Encode(const std::vector<std::uint8_t>& bytes) {
    static constexpr char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((bytes.size() + 2u) / 3u) * 4u);
    for (std::size_t i = 0u; i < bytes.size(); i += 3u) {
        const std::uint32_t b0 = bytes[i];
        const bool has1 = (i + 1u < bytes.size());
        const bool has2 = (i + 2u < bytes.size());
        const std::uint32_t b1 = has1 ? bytes[i + 1u] : 0u;
        const std::uint32_t b2 = has2 ? bytes[i + 2u] : 0u;
        const std::uint32_t tr = (b0 << 16u) | (b1 << 8u) | b2;
        out.push_back(kTab[(tr >> 18u) & 0x3Fu]);
        out.push_back(kTab[(tr >> 12u) & 0x3Fu]);
        out.push_back(has1 ? kTab[(tr >> 6u) & 0x3Fu] : '=');
        out.push_back(has2 ? kTab[tr & 0x3Fu] : '=');
    }
    return out;
}

std::pair<std::string, std::string> PackTree2Payload(const std::array<float, 16>& ptr_w,
                                                     const std::array<float, 16>& lex_w) {
    std::vector<std::uint8_t> raw;
    raw.reserve(128u);
    for (const auto* row : {&ptr_w, &lex_w}) {
        for (float f : *row) {
            const std::uint32_t bits = std::bit_cast<std::uint32_t>(f);
            AppendU32(raw, bits);
        }
    }
    const auto sha = Ocsr14Sha256(raw.data(), raw.size());
    return {Base64Encode(raw), Ocsr14BytesToHex(sha.data(), sha.size())};
}

std::string FmtFloatRow(const float* data, std::size_t n) {
    std::string s = "[";
    for (std::size_t i = 0u; i < n; ++i) {
        if (i) s += ",";
        char buf[32]{};
        std::snprintf(buf, sizeof(buf), "%.9g", static_cast<double>(data[i]));
        s += buf;
    }
    return s + "]";
}

std::string MakeOrreryTree2GateObject(const std::array<float, 16>& ptr_w,
                                      const std::array<float, 16>& lex_w,
                                      const std::string& b64,
                                      const std::string& psha,
                                      const std::string& weights_key = "weights_f32") {
    return "{\"schema_version\":\"cplm_tree2_draft_gate_2x16_v1\",\"param_bytes\":128,"
           "\"expert_order\":[\"pointer\",\"lexical\"],"
           "\"feature_names\":[\"bias\",\"length/32\",\"distinct_successors/32\",\"ind_hit\","
           "\"ind_fraction\",\"ptr_top\",\"ptr_next\",\"lex_hit\",\"lex_top\",\"lex_next\","
           "\"bi_hit\",\"skip_hit\",\"log1p_bi\",\"log1p_skip_half\",\"log(.001+ptr_top)\","
           "\"log(.001+lex_top)\"],"
           "\"" + weights_key + "\":[" + FmtFloatRow(ptr_w.data(), 16u) + "," +
           FmtFloatRow(lex_w.data(), 16u) + "],"
           "\"payload_b64\":\"" + b64 + "\","
           "\"payload_sha256\":\"" + psha + "\"}";
}

std::string EscapeJsonString(std::string_view s) {
    std::string esc;
    esc.reserve(s.size() + 32u);
    for (char c : s) {
        if (c == '"' || c == '\\') esc.push_back('\\');
        esc.push_back(c);
    }
    return esc;
}

std::vector<std::uint8_t> BuildDenseCplmSafetensors(std::size_t d,
                                                    std::size_t dc,
                                                    std::size_t v,
                                                    const std::string& receipt_json,
                                                    const std::string& extra_raw_meta = {}) {
    struct Entry {
        std::string name;
        std::string dtype;
        std::vector<std::size_t> shape;
        std::vector<std::uint8_t> data;
    };
    std::vector<Entry> entries;
    auto push_f32 = [&](std::string name, std::vector<std::size_t> shape, std::size_t n, float val) {
        std::vector<std::uint8_t> bytes(n * sizeof(float));
        for (std::size_t i = 0u; i < n; ++i) std::memcpy(bytes.data() + i * 4u, &val, 4u);
        entries.push_back({std::move(name), "F32", std::move(shape), std::move(bytes)});
    };
    auto push_i64 = [&](std::string name, std::vector<std::size_t> shape, std::int64_t val) {
        std::vector<std::uint8_t> bytes(8u);
        std::memcpy(bytes.data(), &val, 8u);
        entries.push_back({std::move(name), "I64", std::move(shape), std::move(bytes)});
    };
    auto push_i32 = [&](std::string name, std::vector<std::size_t> shape, std::int32_t val) {
        std::vector<std::uint8_t> bytes(4u);
        std::memcpy(bytes.data(), &val, 4u);
        entries.push_back({std::move(name), "I32", std::move(shape), std::move(bytes)});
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
    push_f32("cplm_head.novel_lex_gate_proj.weight", {1u, kCplmNovelLexGateFeatures}, kCplmNovelLexGateFeatures, 0.0F);
    push_f32("cplm_head.novel_lex_gate_proj.bias", {1u}, 1u, 0.0F);
    push_i64("cplm_head.lex_uni_keys", {1u}, 20);
    push_i32("cplm_head.lex_uni_ids", {1u, 1u}, 40);
    push_f32("cplm_head.lex_uni_cnts", {1u, 1u}, 1u, 5.0F);
    push_i64("cplm_head.lex_bi_keys", {1u}, (static_cast<std::int64_t>(10) << 32) | 20);
    push_i32("cplm_head.lex_bi_ids", {1u, 1u}, 40);
    push_f32("cplm_head.lex_bi_cnts", {1u, 1u}, 1u, 3.0F);

    std::string meta = "{\"orrery_cplm_dim\":\"" + std::to_string(dc) + "\""
                       ",\"orrery_cplm_use_induction\":\"1\""
                       ",\"orrery_cplm_use_uncertainty_gate\":\"1\""
                       ",\"orrery_cplm_use_novel_lexical_mem\":\"1\""
                       ",\"orrery_cplm_lexical_top_k\":\"1\""
                       ",\"orrery_cplm_lex_format\":\"dense_v1\""
                       ",\"orrery_cplm_vocab_size\":\"" + std::to_string(v) + "\"";
    if (!receipt_json.empty()) {
        meta += ",\"orrery_cplm_lex_receipt_json\":\"" + EscapeJsonString(receipt_json) + "\"";
    }
    if (!extra_raw_meta.empty()) {
        meta += "," + extra_raw_meta;
    }
    meta += "}";

    std::string hdr = "{\"__metadata__\":" + meta;
    std::uint64_t off = 0u;
    std::vector<std::uint8_t> payload;
    for (const auto& e : entries) {
        hdr += ",\"" + e.name + "\":{\"dtype\":\"" + e.dtype + "\",\"shape\":[";
        for (std::size_t i = 0u; i < e.shape.size(); ++i) {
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
    AppendU64(out, static_cast<std::uint64_t>(hdr.size()));
    out.insert(out.end(), hdr.begin(), hdr.end());
    out.insert(out.end(), payload.begin(), payload.end());
    return out;
}

}  // namespace

TEST_CASE("wave15j SI-01 verify_pq2_to_q2_gguf rejects stock Q2-only GGUF") {
    TempDir tmp("si_wave15j_si01");
    tmp.Write("stock_q2.gguf", BuildSingleTensorGguf(42u, 64u, std::vector<std::uint8_t>(18u, 0u)));
    const si::Status same_st = si::verify_pq2_to_q2_gguf(tmp.dir / "stock_q2.gguf", tmp.dir / "stock_q2.gguf");
    CHECK_FALSE(same_st.ok());
    CHECK(same_st.code() == si::ErrorCode::invalid_argument);
    CHECK(same_st.message().find("PQ2_0") != std::string::npos);

    std::vector<std::uint8_t> pq2_payload(34u, 0u);
    pq2_payload[0] = 0x00u;
    pq2_payload[1] = 0x3Cu;
    tmp.Write("src_pq2.gguf", BuildSingleTensorGguf(142u, 128u, pq2_payload));
    const si::Status conv_st = si::reblock_pq2_to_q2_gguf(tmp.dir / "src_pq2.gguf", tmp.dir / "out_q2.gguf");
    REQUIRE_MESSAGE(conv_st.ok(), conv_st.to_string());
    const si::Status ver_st = si::verify_pq2_to_q2_gguf(tmp.dir / "src_pq2.gguf", tmp.dir / "out_q2.gguf");
    CHECK_MESSAGE(ver_st.ok(), ver_st.to_string());
}

TEST_CASE("wave15j SI-02 StrictReceiptJsonParser & outer StrictJsonParser RFC 3629 UTF-8 boundaries") {
    ContextualRichgate6F gate;
    std::string err;
    auto wrap = [](const std::string& raw) { return std::string("{\"note\":\"") + raw + "\"}"; };

    const std::vector<std::string> invalid_raw = {
        std::string(1, static_cast<char>(0x80)),                                       // lone continuation
        std::string({static_cast<char>(0xC1)}),                                        // invalid lead 0xC1
        std::string({static_cast<char>(0xC0), static_cast<char>(0xAF)}),               // overlong 2-byte
        std::string({static_cast<char>(0xE0), static_cast<char>(0x9F), static_cast<char>(0x80)}), // overlong 3-byte boundary
        std::string({static_cast<char>(0xED), static_cast<char>(0xA0), static_cast<char>(0x80)}), // raw UTF-8 surrogate U+D800
        std::string({static_cast<char>(0xF0), static_cast<char>(0x80), static_cast<char>(0x80), static_cast<char>(0xAF)}), // overlong 4-byte
        std::string({static_cast<char>(0xF4), static_cast<char>(0x90), static_cast<char>(0x80), static_cast<char>(0x80)}), // > U+10FFFF boundary
        std::string({static_cast<char>(0xF5), static_cast<char>(0x80), static_cast<char>(0x80), static_cast<char>(0x80)}), // invalid lead 0xF5
        std::string({static_cast<char>(0xC3)}),                                        // truncated 2-byte
        std::string({static_cast<char>(0xE2), static_cast<char>(0x82)}),               // truncated 3-byte
        std::string({static_cast<char>(0xF0), static_cast<char>(0x9F), static_cast<char>(0x98)}), // truncated 4-byte
    };
    for (const auto& bad : invalid_raw) {
        // Inner receipt parser rejects.
        CHECK_FALSE(ParseContextualRichgate6FFromReceiptJson(wrap(bad), gate, err));
        Tree2DraftGate dg;
        CHECK_FALSE(ParseTree2DraftGateFromReceiptJson(wrap(bad), dg, err));
        // Outer safetensors header parser also rejects with UTF-8 error!
        const auto bad_st = BuildDenseCplmSafetensors(16u, 8u, 64u, "", "\"note\":\"" + bad + "\"");
        CplmHead h;
        CHECK_FALSE(CplmHead::LoadFromMemory(bad_st.data(), bad_st.size(), 16u, 64u, h, err));
        CHECK(err.find("UTF-8") != std::string::npos);
    }

    // Valid RFC 3629 boundary sequences: U+0080, U+D7FF, U+10FFFF, and escaped surrogate pair.
    const std::vector<std::string> valid_raw = {
        std::string({static_cast<char>(0xC2), static_cast<char>(0x80)}),                                       // U+0080
        std::string({static_cast<char>(0xED), static_cast<char>(0x9F), static_cast<char>(0xBF)}),              // U+D7FF
        std::string({static_cast<char>(0xF4), static_cast<char>(0x8F), static_cast<char>(0xBF), static_cast<char>(0xBF)}), // U+10FFFF
        "caf\xC3\xA9 \xE2\x82\xAC \xF0\x9F\x98\x80 \\uD83D\\uDE00",
    };
    for (const auto& ok_s : valid_raw) {
        CHECK_MESSAGE(ParseContextualRichgate6FFromReceiptJson(wrap(ok_s), gate, err), err);
    }
    const auto ok_st = BuildDenseCplmSafetensors(16u, 8u, 64u, "", "\"note\":\"" + valid_raw[1] + valid_raw[2] + "\"");
    CplmHead ok_h;
    CHECK_MESSAGE(CplmHead::LoadFromMemory(ok_st.data(), ok_st.size(), 16u, 64u, ok_h, err), err);
}

TEST_CASE("wave15j EvaluatePhysicalPreemptionCost finite saturation on tiny prefill rate") {
    PhysicalPreemptionCostParams params;
    params.prefill_tokens_per_sec = 1e-300;
    const auto choice = EvaluatePhysicalPreemptionCost(256u, true, 0u, params);
    CHECK(std::isfinite(choice.recompute_cost_us));
    CHECK(choice.recompute_cost_us == std::numeric_limits<double>::max());
    CHECK(std::isfinite(choice.spill_restore_cost_us));
    CHECK(choice.policy == PhysicalPreemptionPolicy::kSpillToCheckpoint);
    CHECK(std::isfinite(EffectivePhysicalPreemptionCostUs(choice)));
    CHECK(EffectivePhysicalPreemptionCostUs(choice) == choice.spill_restore_cost_us);

    params.spill_bytes_per_sec = 1e-300;
    params.restore_bytes_per_sec = 1e-300;
    const auto both_inf = EvaluatePhysicalPreemptionCost(256u, true, 0u, params);
    CHECK(std::isfinite(both_inf.recompute_cost_us));
    CHECK(std::isfinite(both_inf.spill_restore_cost_us));
    CHECK(both_inf.policy == PhysicalPreemptionPolicy::kRecompute);
}

#if defined(SONDER_WAVE15J)
TEST_CASE("wave15j lane03 RoutedMoePair + Down grouped B=2..4 bitwise parity vs sequential m=1") {
    if (!HasRoutedMoeAvx2Support()) {
        MESSAGE("Skipping AVX2 MoE batch parity check: host lacks AVX2/F16C/FMA");
        return;
    }

    // 1. Direct C17 leaf check with extreme -128..127 activations and tiny scales.
    {
        constexpr int kBlocks = 4;
        constexpr int kPanels = 16;
        XorShift32 rng;
        std::vector<RoutedMoePair> w_pair(4u * kBlocks);
        std::vector<RoutedMoePanel> w_down(static_cast<std::size_t>(kPanels) * kBlocks);
        for (auto& p : w_pair) {
            for (int r = 0; r < 8; ++r) {
                p.gd[r] = 0x0001u;
                p.ud[r] = 0x3400u;
            }
            for (auto& st : p.stripe) {
                for (int r = 0; r < 8; ++r) {
                    for (int b = 0; b < 4; ++b) {
                        st.g[r][b] = static_cast<std::uint8_t>(rng.Next() & 0xFFu);
                        st.u[r][b] = static_cast<std::uint8_t>(rng.Next() & 0xFFu);
                    }
                }
            }
        }
        for (auto& p : w_down) {
            for (int r = 0; r < 8; ++r) p.d[r] = 0x3800u;
            for (auto& row : p.row) {
                for (auto& byte : row.byte) byte = static_cast<std::uint8_t>(rng.Next() & 0xFFu);
            }
        }
        std::vector<RoutedMoeQ8> xs[4];
        JInput prep[4]{};
        const JInput* prep_ptrs[4]{};
        for (int b = 0; b < 4; ++b) {
            xs[b].resize(kBlocks);
            for (int k = 0; k < kBlocks; ++k) {
                xs[b][k].d = (b == 0) ? 1.0e-38F : 0.05F;
                for (int j = 0; j < 32; ++j) {
                    xs[b][k].code[j] = (b == 1 && j == 0) ? static_cast<std::int8_t>(-128)
                                     : (b == 2 && j == 31) ? static_cast<std::int8_t>(127)
                                                           : static_cast<std::int8_t>(static_cast<int>(rng.Next() % 255u) - 127);
                }
            }
            sonder_moe_prepare_j(&prep[b], xs[b].data(), kBlocks);
            prep_ptrs[b] = &prep[b];
        }
        for (int had32 : {0, 1}) {
            RoutedMoeQ8 out_j[4]{}, out_ref[4]{};
            RoutedMoeQ8* out_ptrs[4]{&out_j[0], &out_j[1], &out_j[2], &out_j[3]};
            sonder_moe_pair_j(4, w_pair.data(), prep_ptrs, kBlocks, out_ptrs, had32);
            for (int b = 0; b < 4; ++b) {
                if (had32) sonder_routed_moe_pair_had32_avx2(w_pair.data(), xs[b].data(), kBlocks, &out_ref[b]);
                else sonder_routed_moe_pair_avx2(w_pair.data(), xs[b].data(), kBlocks, &out_ref[b]);
                CHECK(std::memcmp(&out_j[b], &out_ref[b], sizeof(RoutedMoeQ8)) == 0);
            }
        }
        float route[4]{0.625F, -0.375F, 0.25F, 0.5F};
        std::vector<float> dy_j[4], dy_ref[4];
        const RoutedMoeQ8* din[4]{};
        float* dout[4]{};
        for (int b = 0; b < 4; ++b) {
            dy_j[b].assign(kPanels * 8, 0.0F);
            dy_ref[b].assign(kPanels * 8, 0.0F);
            din[b] = xs[b].data();
            dout[b] = dy_j[b].data();
        }
        sonder_moe_down_j(4, w_down.data(), din, kBlocks, kPanels, route, dout);
        for (int b = 0; b < 4; ++b) {
            for (int r = 0; r < kPanels; ++r) {
                sonder_routed_moe_down_avx2(w_down.data() + static_cast<std::size_t>(r) * kBlocks,
                                            xs[b].data(), kBlocks, dy_ref[b].data() + r * 8,
                                            route[b], false);
            }
            CHECK(std::memcmp(dy_j[b].data(), dy_ref[b].data(), dy_j[b].size() * sizeof(float)) == 0);
        }
    }

    // 2. Full-layer cpu_moe::Evaluate parity across m in {2,3,4}, nt in {1,2,4,8}, native & had32.
    constexpr int kExperts = 4;
    constexpr int kFfn = 64;
    constexpr int kDim = predispatch::width;
    XorShift32 rng;
    for (bool had32 : {false, true}) {
        RoutedMoeLayerPacked bank;
        bank.dim = kDim;
        bank.ffn_dim = kFfn;
        bank.num_experts = kExperts;
        bank.down_had32 = had32;
        bank.experts.resize(kExperts);
        for (auto& ex : bank.experts) {
            ex.gate_up.resize(static_cast<std::size_t>(kFfn / 32) * 4u * predispatch::blocks);
            ex.down.resize(static_cast<std::size_t>(kDim / 8) * (kFfn / 32));
            for (auto& p : ex.gate_up) {
                for (int r = 0; r < 8; ++r) { p.gd[r] = 0x2C00u; p.ud[r] = 0x2C00u; }
                for (auto& st : p.stripe) {
                    for (int r = 0; r < 8; ++r) {
                        for (int b = 0; b < 4; ++b) {
                            st.g[r][b] = static_cast<std::uint8_t>(rng.Next() & 0xFFu);
                            st.u[r][b] = static_cast<std::uint8_t>(rng.Next() & 0xFFu);
                        }
                    }
                }
            }
            for (auto& p : ex.down) {
                for (int r = 0; r < 8; ++r) p.d[r] = 0x2C00u;
                for (auto& row : p.row) {
                    for (auto& byte : row.byte) byte = static_cast<std::uint8_t>(rng.Next() & 0xFFu);
                }
            }
        }
        std::vector<float> rows((kExperts - 1) * kDim, 0.0F);
        rows[0 * kDim + 0] = 2.0F;
        rows[1 * kDim + 1] = 2.0F;
        rows[2 * kDim + 2] = 2.0F;
        std::vector<float> gamma(kDim, 1.0F);
        cm::Layer layer;
        REQUIRE(cm::Prepare(layer, bank, rows, gamma, 1e-5F, 0.625F));

        std::vector<float> x(4u * kDim);
        for (float& v : x) v = (static_cast<float>(rng.Next() & 65535u) / 32768.0F - 1.0F) * 0.5F;
        x[0 * kDim + 0] = 10.0F; x[0 * kDim + 1] = 5.0F;  x[0 * kDim + 2] = 1.0F;
        x[1 * kDim + 0] = 5.0F;  x[1 * kDim + 1] = 10.0F; x[1 * kDim + 2] = 1.0F;
        x[2 * kDim + 0] = 1.0F;  x[2 * kDim + 1] = 10.0F; x[2 * kDim + 2] = 5.0F;
        x[3 * kDim + 0] = 5.0F;  x[3 * kDim + 1] = 1.0F;  x[3 * kDim + 2] = 10.0F;

        cm::Scratch ref_s, grp_s;
        RoutedMoeTeam team1(1);
        std::vector<float> y_ref(4u * kDim, 0.0F);
        for (int t = 0; t < 4; ++t) {
            REQUIRE(cm::Evaluate(layer, 1, x.data() + t * kDim, y_ref.data() + t * kDim, ref_s, team1, cm::Path::Fused));
        }

        for (int m : {2, 3, 4}) {
            for (int nt : {1, 2, 4, 8}) {
                RoutedMoeTeam team(nt);
                std::vector<float> y_grp(static_cast<std::size_t>(m) * kDim, -1.0F);
                REQUIRE(cm::Evaluate(layer, m, x.data(), y_grp.data(), grp_s, team, cm::Path::Fused));
                CHECK(std::memcmp(y_grp.data(), y_ref.data(), y_grp.size() * sizeof(float)) == 0);
            }
        }
    }
}
#endif

TEST_CASE("wave15j cross-repo Orrery 10f_noc3 + D2_routed envelope, crypto payload_sha256, depth=0 & CSR guard") {
    std::array<float, 16> ptr_w{};
    std::array<float, 16> lex_w{};
    ptr_w[0] = 2.0F;
    lex_w[0] = -2.0F;
    const auto [b64, psha] = PackTree2Payload(ptr_w, lex_w);
    const std::string t2_gate_json =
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
        "\"weights_f32\":[" + FmtFloatRow(ptr_w.data(), 16u) + "," + FmtFloatRow(lex_w.data(), 16u) + "]}";
    const auto t2_digest = Ocsr14Sha256(
        reinterpret_cast<const std::uint8_t*>(t2_gate_json.data()), t2_gate_json.size());
    const std::string t2_sha = Ocsr14BytesToHex(t2_digest.data(), t2_digest.size());
    const std::string rg_sha(64u, 'e');

    // Exact Orrery envelope bundling contextual_richgate_10f_noc3 (6f=null) + tree2_draft_gate.
    const std::string rg10_json =
        "\"contextual_richgate_6f\":null,"
        "\"richgate_10f_noc3_sha256\":\"" + rg_sha + "\","
        "\"contextual_richgate_10f_noc3\":{"
            "\"schema_version\":\"contextual_richgate_10f_noc3_v1\","
            "\"param_bytes\":112,"
            "\"feature_names\":[\"intercept\",\"base_novel_entropy\",\"log1p_lex_max_prob\","
                "\"has_bigram_hit\",\"has_skip_hit\",\"pointer_seen_mass\","
                "\"log1p_bigram_mass\",\"log1p_skip_mass\",\"bigram_skip_agreement\",\"base_top1_prob\"],"
            "\"weights\":[0.5,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9],"
            "\"feature_mean\":[0,0,0,0,0,0,0,0,0],"
            "\"feature_std\":[1,1,1,1,1,1,1,1,1]}";
    const std::string envelope =
        "{\"schema_version\":\"orrery_cplm_lex_activation_v1\"," + rg10_json + ","
        "\"tree2_draft_sha256\":\"" + t2_sha + "\","
        "\"tree2_draft_gate\":" + t2_gate_json + "}";

    std::string err;
    const auto st_env = BuildDenseCplmSafetensors(16u, 8u, 64u, envelope);
    CplmHead env_head;
    REQUIRE_MESSAGE(CplmHead::LoadFromMemory(st_env.data(), st_env.size(), 16u, 64u, env_head, err), err);
    CHECK(env_head.richgate_active());
    CHECK(env_head.richgate_schema() == "contextual_richgate_10f_noc3_v1");
    CHECK(env_head.richgate_sha256() == rg_sha);
    CHECK(env_head.tree2_draft_active());
    CHECK(env_head.tree2_draft_schema() == "cplm_tree2_draft_gate_2x16_v1");
    CHECK(env_head.tree2_draft_sha256() == t2_sha);

    // 1-bit flip in payload_b64 must fail closed at both parser and LoadFromMemory!
    std::string bad_b64 = b64;
    bad_b64[0] = (bad_b64[0] == 'A') ? 'B' : 'A';
    const std::string tampered_env =
        "{\"schema_version\":\"orrery_cplm_lex_activation_v1\"," + rg10_json + ","
        "\"tree2_draft_sha256\":\"" + t2_sha + "\","
        "\"tree2_draft_gate\":" + MakeOrreryTree2GateObject(ptr_w, lex_w, bad_b64, psha) + "}";
    Tree2DraftGate dg;
    CHECK_FALSE(ParseTree2DraftGateFromReceiptJson(tampered_env, dg, err));
    const auto st_bad = BuildDenseCplmSafetensors(16u, 8u, 64u, tampered_env);
    CplmHead bad_head;
    CHECK_FALSE(CplmHead::LoadFromMemory(st_bad.data(), st_bad.size(), 16u, 64u, bad_head, err));
    CHECK(err.find("payload_sha256") != std::string::npos);

    // Orphan richgate_10f_noc3_sha256, orphan tree2_draft_sha256, weights vs weights_f32 mismatch,
    // missing expert_order, wrong feature_names all fail closed.
    ContextualRichgate10FNoc3 rg10;
    CHECK_FALSE(ParseContextualRichgate10FNoc3FromReceiptJson(
        "{\"richgate_10f_noc3_sha256\":\"" + rg_sha + "\",\"contextual_richgate_10f_noc3\":null}", rg10, err));
    CHECK_FALSE(ParseTree2DraftGateFromReceiptJson(
        "{\"tree2_draft_sha256\":\"" + t2_sha + "\"}", dg, err));
    // tree2_draft_sha256 without payload_b64 + payload_sha256 fails closed.
    const std::string no_payload_obj =
        "{\"tree2_draft_sha256\":\"" + t2_sha + "\",\"tree2_draft_gate\":{"
        "\"schema_version\":\"cplm_tree2_draft_gate_2x16_v1\",\"param_bytes\":128,"
        "\"expert_order\":[\"pointer\",\"lexical\"],"
        "\"feature_names\":[\"bias\",\"length/32\",\"distinct_successors/32\",\"ind_hit\","
        "\"ind_fraction\",\"ptr_top\",\"ptr_next\",\"lex_hit\",\"lex_top\",\"lex_next\","
        "\"bi_hit\",\"skip_hit\",\"log1p_bi\",\"log1p_skip_half\",\"log(.001+ptr_top)\","
        "\"log(.001+lex_top)\"],"
        "\"weights_f32\":[" + FmtFloatRow(ptr_w.data(), 16u) + "," + FmtFloatRow(lex_w.data(), 16u) + "]}}";
    CHECK_FALSE(ParseTree2DraftGateFromReceiptJson(no_payload_obj, dg, err));
    // Missing expert_order fails closed.
    const std::string no_eo_obj =
        "{\"tree2_draft_gate\":{\"schema_version\":\"cplm_tree2_draft_gate_2x16_v1\",\"param_bytes\":128,"
        "\"feature_names\":[\"bias\",\"length/32\",\"distinct_successors/32\",\"ind_hit\","
        "\"ind_fraction\",\"ptr_top\",\"ptr_next\",\"lex_hit\",\"lex_top\",\"lex_next\","
        "\"bi_hit\",\"skip_hit\",\"log1p_bi\",\"log1p_skip_half\",\"log(.001+ptr_top)\","
        "\"log(.001+lex_top)\"],"
        "\"weights_f32\":[" + FmtFloatRow(ptr_w.data(), 16u) + "," + FmtFloatRow(lex_w.data(), 16u) + "]}}";
    CHECK_FALSE(ParseTree2DraftGateFromReceiptJson(no_eo_obj, dg, err));
    // Legacy `weights` alias works when equal and fails when disagreeing with `weights_f32`.
    REQUIRE_MESSAGE(ParseTree2DraftGateFromReceiptJson(
        "{\"tree2_draft_gate\":" + MakeOrreryTree2GateObject(ptr_w, lex_w, b64, psha, "weights") + "}", dg, err), err);
    auto ptr_w2 = ptr_w;
    ptr_w2[0] = 3.0F;
    const std::string mismatch_obj =
        "{\"tree2_draft_gate\":{\"schema_version\":\"cplm_tree2_draft_gate_2x16_v1\",\"param_bytes\":128,"
        "\"expert_order\":[\"pointer\",\"lexical\"],"
        "\"feature_names\":[\"bias\",\"length/32\",\"distinct_successors/32\",\"ind_hit\","
        "\"ind_fraction\",\"ptr_top\",\"ptr_next\",\"lex_hit\",\"lex_top\",\"lex_next\","
        "\"bi_hit\",\"skip_hit\",\"log1p_bi\",\"log1p_skip_half\",\"log(.001+ptr_top)\","
        "\"log(.001+lex_top)\"],"
        "\"weights_f32\":[" + FmtFloatRow(ptr_w.data(), 16u) + "," + FmtFloatRow(lex_w.data(), 16u) + "],"
        "\"weights\":[" + FmtFloatRow(ptr_w2.data(), 16u) + "," + FmtFloatRow(lex_w.data(), 16u) + "]}}";
    CHECK_FALSE(ParseTree2DraftGateFromReceiptJson(mismatch_obj, dg, err));

    // Verify 10f_noc3 evaluator parity matches sigmoid(dot).
    const float alpha_10f = EvaluateContextualRichgate10FNoc3(
        env_head.contextual_richgate_10f_noc3(), 0.0F, 0.0F, false, false, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F);
    CHECK(alpha_10f == doctest::Approx(1.0F / (1.0F + std::exp(-0.5F))));

    // Build minimal head with zero-weight CSR entries preceding a valid entry + routing switch + depth==0 test.
    auto make_head = [&](bool lex_wins) -> CplmHead {
        CplmConfig cfg{};
        cfg.dim = 8u;
        cfg.hidden_size = 16u;
        cfg.vocab_size = 64u;
        cfg.bos_token_id = 15;
        CplmWeights w{};
        w.q_sym_proj.assign(cfg.dim * cfg.hidden_size, 0.01F);
        w.k_sym_proj.assign(cfg.dim * cfg.hidden_size, 0.01F);
        w.q_sym_norm.assign(cfg.dim, 1.0F);
        w.k_sym_norm.assign(cfg.dim, 1.0F);
        w.w_copy_sym.assign(cfg.hidden_size, 0.01F);
        w.k_sym_sink.assign(cfg.dim, 0.01F);
        w.lex_uni_csr.rows = 2u;
        w.lex_uni_csr.nnz = 3u;
        w.lex_uni_csr.compact_u16_vocab = true;
        w.lex_uni_csr.cnts_is_u16 = true;
        w.lex_uni_csr.keys_uni_u16 = {20u, 40u};
        w.lex_uni_csr.indptr = {0u, 2u, 3u};
        w.lex_uni_csr.ids_u16 = {50u, 40u, 41u};   // token 50 has zero weight!
        w.lex_uni_csr.cnts_u16 = {0u, 10u, 10u};
        w.tree2_draft_gate.enabled = true;
        w.tree2_draft_gate.weights[0][0] = lex_wins ? -2.0F : 2.0F;
        w.tree2_draft_gate.weights[1][0] = lex_wins ? 2.0F : -2.0F;
        w.tree2_draft_gate.sha256 = t2_sha;
        CplmHead h;
        REQUIRE_MESSAGE(CplmHead::BuildFromWeights(cfg, std::move(w), h, err), err);
        return h;
    };

    const std::int32_t prefix[] = {20, 30, 20};
    CplmHead h_ptr = make_head(false);
    CplmHead h_lex = make_head(true);
    Tree2DraftProposal p_ptr{}, p_lex{};
    REQUIRE(h_ptr.ProposeTree2RoutedDraft(prefix, 1, 2, 15, p_ptr));
    REQUIRE(h_lex.ProposeTree2RoutedDraft(prefix, 1, 2, 15, p_lex));
    CHECK_FALSE(p_ptr.routed_lexical_primary);
    CHECK(p_ptr.root_id[0] == 30);
    CHECK(p_ptr.root_id[1] == 40);
    CHECK(p_lex.routed_lexical_primary);
    CHECK(p_lex.root_id[0] == 40);
    CHECK(p_lex.child_id[0] == 41);

    // depth == 0 and max_nodes < 2 abstain cleanly; B=4 (2,1), B=3 (1,1), T=0.8 disabled.
    CplmSession session;
    session.Init(&h_lex);
    std::vector<float> h_vec(16u, 0.1F);
    REQUIRE(session.Append(h_lex, h_vec.data(), 20));
    REQUIRE(session.Append(h_lex, h_vec.data(), 30));
    const std::size_t size_before = session.size();
    ts::Stops stops{15, 2};
    ts::Draft d{};
    CHECK_FALSE(ts::ProposeTree2Routed(h_lex, session, 20, stops, 0, 1, 0.0F, d));
    CHECK_FALSE(ts::ProposeTree2Routed(h_lex, session, 20, stops, 0, 3, 0.0F, d));
    CHECK_FALSE(ts::ProposeTree2Routed(h_lex, session, 20, stops, 2, 1, 0.0F, d));
    CHECK_FALSE(ts::ProposeTree2Routed(h_lex, session, 20, stops, 2, 3, 0.8F, d));
    REQUIRE(ts::ProposeTree2Routed(h_lex, session, 20, stops, 2, 3, 0.0F, d));
    CHECK(d.a.len == 2);
    CHECK(d.b.len == 1);
    CHECK(d.Nodes() == 3);
    REQUIRE(ts::ProposeTree2Routed(h_lex, session, 20, stops, 1, 2, 0.0F, d));
    CHECK(d.a.len == 1);
    CHECK(d.b.len == 1);
    CHECK(d.Nodes() == 2);
    CHECK(session.size() == size_before);
}

TEST_CASE("wave15j Orphans #2 (ProbeGgufKvRotationSupportWithReason) & #12 (StatsToFields JSON round-trip)") {
    TempDir tmp("si_wave15j_orphan2");
    tmp.Write("rot_ok.gguf", BuildKvProbeGguf("qwen3", 8u, 64u));
    tmp.Write("rot_bad.gguf", BuildKvProbeGguf("qwen3", 8u, 80u));
    tmp.Write("rot_unk.gguf", BuildKvProbeGguf("qwen3", 0u, 0u, false, false));

    {
        ScopedEnvVar env("LLAMA_ATTN_ROT_DISABLE", "0");
        const auto ok = ProbeGgufKvRotationSupportWithReason(PathToUtf8(tmp.dir / "rot_ok.gguf"));
        CHECK(ok.support == KvRotationSupport::kSupported);
        CHECK(ok.reason == "supported");
        const auto bad = ProbeGgufKvRotationSupportWithReason(PathToUtf8(tmp.dir / "rot_bad.gguf"));
        CHECK(bad.support == KvRotationSupport::kUnsupported);
        CHECK(bad.reason == "head_dim_not_multiple_of_64");
        const auto unk = ProbeGgufKvRotationSupportWithReason(PathToUtf8(tmp.dir / "rot_unk.gguf"));
        CHECK(unk.support == KvRotationSupport::kUnknown);
        CHECK(unk.reason == "head_metadata_inconclusive");
        const auto missing = ProbeGgufKvRotationSupportWithReason(PathToUtf8(tmp.dir / "does_not_exist.gguf"));
        CHECK(missing.support == KvRotationSupport::kUnknown);
        CHECK(missing.reason == "metadata_unavailable");

        // Vocab-only load propagates exact probe result onto ModelInfo.
        const std::string vocab_path = std::string(SONDER_LLAMACPP_VOCAB_DIR) + "/ggml-vocab-llama-spm.gguf";
        const auto expected_vocab = ProbeGgufKvRotationSupportWithReason(vocab_path);
        LlamaCppBackend be;
        LoadOptions opts;
        opts.model_path = vocab_path;
        opts.vocab_only = true;
        REQUIRE(be.Load(opts).ok());
        const ModelInfo info = be.GetModelInfo();
        CHECK(info.kv_rotation_support == std::string(ToString(expected_vocab.support)));
        CHECK(info.kv_rotation_reason == expected_vocab.reason);
        CHECK(!info.kv_rotation_reason.empty());
        be.Unload();
    }
    {
        ScopedEnvVar env("LLAMA_ATTN_ROT_DISABLE", "1");
        const auto dis = ProbeGgufKvRotationSupportWithReason(PathToUtf8(tmp.dir / "rot_ok.gguf"));
        CHECK(dis.support == KvRotationSupport::kUnsupported);
        CHECK(dis.reason == "disabled_by_env:LLAMA_ATTN_ROT_DISABLE");
    }

    // Orphan #12: exercise real LlamaCppBackend SetTelemetrySink + EmitPrefixCheckpoint -> JSON round-trip.
    {
        LlamaCppBackend be;
        std::vector<TelemetryEvent> captured;
        be.SetTelemetrySink([&](const TelemetryEvent& ev) {
            captured.push_back(ev);
        });
        be.EmitPrefixCheckpointForTest("captured", 1024u, 2.5);
        REQUIRE(captured.size() == 1u);
        const TelemetryEvent& ev = captured[0];
        CHECK(ev.kind == TelemetryKind::kPrefixCheckpoint);
        CHECK(ev.tokens == 1024);
        CHECK(ev.detail.find("captured") == 0u);
        REQUIRE(ev.fields.size() == 12u);

        si::json::Object cp_fields;
        for (const auto& [k, v] : ev.fields) cp_fields.set(k, v);
        const std::string wire = si::json::Value(si::json::Object{
            {"tokens", static_cast<std::int64_t>(ev.tokens)},
            {"elapsed_ms", ev.elapsed_ms},
            {"detail", ev.detail},
            {"fields", std::move(cp_fields)}}).dump();
        const auto parsed_res = si::json::parse(wire);
        REQUIRE_MESSAGE(parsed_res.ok(), parsed_res.status().to_string());
        const si::json::Value* fields_v = parsed_res.value().find("fields");
        REQUIRE(fields_v != nullptr);
        static constexpr std::array<const char*, 12> kExpectedKeys = {
            "prefix_checkpoint.checkpoints_planned",
            "prefix_checkpoint.checkpoints_captured",
            "prefix_checkpoint.captured_bytes",
            "prefix_checkpoint.slot_hits",
            "prefix_checkpoint.host_hits",
            "prefix_checkpoint.misses",
            "prefix_checkpoint.restored_tokens",
            "prefix_checkpoint.host_puts",
            "prefix_checkpoint.host_evictions",
            "prefix_checkpoint.host_rejected",
            "prefix_checkpoint.host_bytes",
            "prefix_checkpoint.host_entries",
        };
        for (const char* key : kExpectedKeys) {
            REQUIRE_MESSAGE(fields_v->find(key) != nullptr, key);
            CHECK(fields_v->find(key)->as_uint() == 0u);
        }
        be.SetTelemetrySink({});
    }

    // Also verify full uint64 (> 2^53) precision through StatsToFields -> JSON round-trip.
    PrefixCheckpointStats snap;
    snap.checkpoints_planned = 11u;
    snap.checkpoints_captured = 9u;
    snap.captured_bytes = 9007199254740995ULL;
    snap.slot_hits = 4u;
    snap.host_hits = 2u;
    snap.misses = 3u;
    snap.restored_tokens = 2048u;
    snap.host_puts = 5u;
    snap.host_evictions = 1u;
    snap.host_rejected = 7u;
    snap.host_bytes = 65536u;
    snap.host_entries = 4u;
    const auto hi_fields = StatsToFields(snap);
    REQUIRE(hi_fields.size() == 12u);
    si::json::Object hi_obj;
    for (const auto& [k, v] : hi_fields) hi_obj.set(k, v);
    const auto hi_parsed = si::json::parse(si::json::Value(std::move(hi_obj)).dump());
    REQUIRE_MESSAGE(hi_parsed.ok(), hi_parsed.status().to_string());
    CHECK(hi_parsed.value().find("prefix_checkpoint.captured_bytes")->as_uint() == 9007199254740995ULL);
    CHECK(hi_parsed.value().find("prefix_checkpoint.host_rejected")->as_uint() == 7u);
    CHECK(hi_parsed.value().find("prefix_checkpoint.host_entries")->as_uint() == 4u);
}
