// Wave-15L CTest unit & integration suite:
//   (A) SONDER_WAVE15L PQ2_0 x Q8_0 grouped B=1..4 RoutedMoePair & RoutedMoeDown (+ Had32, -128, guards, diagnostics)
//   (B) Seam 1 outer tree2_draft_sha256 & target_schema hardening, 96 B cplm_tree2_budget_controller_v1,
//       SelectTree2SpeculativeBudget B=1..4 (incl. B=1 abstention & T=0.8 SequentialResidual),
//       and zero-mmap .cplm.safetensors companion parity
//   (C) All 4 Wave-8 AST orphans: RadixPrefixCache::ErasePrefix, RadixPrefixCache::InspectEntry,
//       expected_stochastic_rejection_acceptance, and total_variation_distance.

#include <doctest/doctest.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include "cplm_sidecar.hpp"
#include "cplm_tree_driver.hpp"
#include "ocsr14_unpack.hpp"
#include "radix_cache.hpp"
#include "routed_cpu_moe.hpp"
#include "sonder/backends/llamacpp/llamacpp_backend.h"
#include "sonder/inference/backends/llamacpp.hpp"
#include "sonder/inference/speculative_verifier.hpp"

#if defined(SONDER_WAVE15L)
#include "sonder_pq2_routed_group.h"
#include "sonder_pq2_routed_moe.h"
#endif

namespace {

using namespace sonder::backends::llamacpp;
namespace si = sonder::inference;
namespace ts = sonder::backends::llamacpp::tree_spec;

void AppendU32(std::vector<std::uint8_t>& out, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) {
        out.push_back(static_cast<std::uint8_t>((v >> (i * 8)) & 0xFFu));
    }
}

void AppendU64(std::vector<std::uint8_t>& out, std::uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        out.push_back(static_cast<std::uint8_t>((v >> (i * 8)) & 0xFFu));
    }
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

std::string Sha256Hex(std::string_view s) {
    const auto d = Ocsr14Sha256(reinterpret_cast<const std::uint8_t*>(s.data()), s.size());
    return Ocsr14BytesToHex(d.data(), d.size());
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

std::string EscapeJson(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 32u);
    for (char c : s) {
        if (c == '"' || c == '\\') out.push_back('\\');
        out.push_back(c);
    }
    return out;
}

std::pair<std::string, std::string> PackF32Payload(const float* data, std::size_t count) {
    std::vector<std::uint8_t> raw;
    raw.reserve(count * 4u);
    for (std::size_t i = 0u; i < count; ++i) {
        AppendU32(raw, std::bit_cast<std::uint32_t>(data[i]));
    }
    const auto sha = Ocsr14Sha256(raw.data(), raw.size());
    return {Base64Encode(raw), Ocsr14BytesToHex(sha.data(), sha.size())};
}

std::string MakeCanonicalTree2Gate(const std::array<float, 16>& ptr_w,
                                   const std::array<float, 16>& lex_w,
                                   const std::string& b64,
                                   const std::string& psha,
                                   std::string_view target_schema = "contextual_richgate_10f_noc3_v1") {
    std::string s = "{\"expert_order\":[\"pointer\",\"lexical\"],"
                    "\"feature_names\":[\"bias\",\"length/32\",\"distinct_successors/32\",\"ind_hit\","
                    "\"ind_fraction\",\"ptr_top\",\"ptr_next\",\"lex_hit\",\"lex_top\",\"lex_next\","
                    "\"bi_hit\",\"skip_hit\",\"log1p_bi\",\"log1p_skip_half\",\"log(.001+ptr_top)\","
                    "\"log(.001+lex_top)\"],"
                    "\"param_bytes\":128,"
                    "\"payload_b64\":\"" + b64 + "\","
                    "\"payload_sha256\":\"" + psha + "\","
                    "\"schema_version\":\"cplm_tree2_draft_gate_2x16_v1\",";
    if (!target_schema.empty()) {
        s += "\"target_schema\":\"" + std::string(target_schema) + "\",";
    }
    s += "\"weights_f32\":[" + FmtFloatRow(ptr_w.data(), 16u) + "," +
         FmtFloatRow(lex_w.data(), 16u) + "]}";
    return s;
}

std::string MakeCanonicalBudgetController(const std::array<float, 24>& w,
                                          const std::string& b64,
                                          const std::string& psha,
                                          bool dynamic_greedy = false,
                                          std::string_view prices_json = "{\"b1\":1.0,\"b2\":1.31,\"b3\":1.627,\"b4\":1.962}") {
    return "{\"dynamic_greedy\":" + std::string(dynamic_greedy ? "true" : "false") + ","
           "\"param_bytes\":96,"
           "\"payload_b64\":\"" + b64 + "\","
           "\"payload_sha256\":\"" + psha + "\","
           "\"price_profile\":" + std::string(prices_json) + ","
           "\"schema_version\":\"cplm_tree2_budget_controller_v1\","
           "\"weights_f32\":" + FmtFloatRow(w.data(), 24u) + "}";
}

std::vector<std::uint8_t> BuildDenseCplmSafetensors(std::size_t d,
                                                    std::size_t dc,
                                                    std::size_t v,
                                                    const std::string& lex_receipt_json,
                                                    const std::string& extra_meta_kv = {}) {
    struct Entry {
        std::string name;
        std::vector<std::uint64_t> shape;
        std::vector<float> values;
    };
    std::vector<Entry> tensors;
    auto add_f32 = [&](std::string name, std::vector<std::uint64_t> shape, float val) {
        std::size_t count = 1u;
        for (auto dim : shape) count *= static_cast<std::size_t>(dim);
        tensors.push_back({std::move(name), std::move(shape), std::vector<float>(count, val)});
    };
    add_f32("cplm_head.q_sym_proj.weight", {dc, d}, 0.01F);
    add_f32("cplm_head.k_sym_proj.weight", {dc, d}, 0.01F);
    add_f32("cplm_head.q_sym_norm.weight", {dc}, 1.0F);
    add_f32("cplm_head.k_sym_norm.weight", {dc}, 1.0F);
    add_f32("cplm_head.w_copy_sym", {d}, 0.01F);
    add_f32("cplm_head.copy_sym_bias", {1}, 0.0F);
    add_f32("cplm_head.k_sym_sink", {dc}, 0.01F);
    add_f32("cplm_head.sink_sym_bias", {1}, 0.0F);
    add_f32("cplm_head.q_ind_proj.weight", {dc, d}, 0.01F);
    add_f32("cplm_head.k_ind_proj.weight", {dc, d}, 0.01F);
    add_f32("cplm_head.q_ind_norm.weight", {dc}, 1.0F);
    add_f32("cplm_head.k_ind_norm.weight", {dc}, 1.0F);
    add_f32("cplm_head.w_copy_ind", {d}, 0.01F);
    add_f32("cplm_head.copy_ind_bias", {1}, 0.0F);
    add_f32("cplm_head.k_ind_sink", {dc}, 0.01F);
    add_f32("cplm_head.sink_ind_bias", {1}, 0.0F);
    add_f32("cplm_head.sink_ind_len_scale", {1}, 0.0F);
    add_f32("cplm_head.ssmax_ind", {1}, 0.0F);
    add_f32("cplm_head.sfx_weights", {3}, 0.0F);
    add_f32("cplm_head.raw_recency", {1}, 0.0F);
    add_f32("cplm_head.router_gate_prior", {10, 2}, 0.0F);
    add_f32("cplm_head.router_gate_fc1.weight", {16, 10}, 0.0F);
    add_f32("cplm_head.router_gate_fc1.bias", {16}, 0.0F);
    add_f32("cplm_head.router_gate_fc2.weight", {2, 16}, 0.0F);
    add_f32("cplm_head.novel_lex_gate_proj.weight", {1, 14}, 0.0F);
    add_f32("cplm_head.novel_lex_gate_proj.bias", {1}, -1.0F);

    std::string meta = "\"orrery_cplm_dim\":\"" + std::to_string(dc) + "\","
                       "\"orrery_cplm_hidden_size\":\"" + std::to_string(d) + "\","
                       "\"orrery_cplm_vocab_size\":\"" + std::to_string(v) + "\","
                       "\"orrery_cplm_use_induction\":\"1\","
                       "\"orrery_cplm_use_pmi_prior\":\"0\","
                       "\"orrery_cplm_use_uncertainty_gate\":\"1\","
                       "\"orrery_cplm_use_support_tilt\":\"0\","
                       "\"orrery_cplm_use_novel_lexical_mem\":\"1\","
                       "\"orrery_cplm_lexical_top_k\":\"1\","
                       "\"orrery_cplm_lex_format\":\"dense_v1\","
                       "\"orrery_cplm_bos_token_id\":\"15\"";
    if (!lex_receipt_json.empty()) {
        meta += ",\"orrery_cplm_lex_receipt_json\":\"" + EscapeJson(lex_receipt_json) + "\"";
    }
    if (!extra_meta_kv.empty()) {
        meta += "," + extra_meta_kv;
    }

    // Build payload + header offsets.
    std::vector<std::uint8_t> payload;
    std::string header = "{\"__metadata__\":{" + meta + "}";
    for (const auto& t : tensors) {
        const std::uint64_t begin = payload.size();
        for (float f : t.values) {
            AppendU32(payload, std::bit_cast<std::uint32_t>(f));
        }
        const std::uint64_t end = payload.size();
        header += ",\"" + t.name + "\":{\"dtype\":\"F32\",\"shape\":[";
        for (std::size_t i = 0; i < t.shape.size(); ++i) {
            if (i) header += ",";
            header += std::to_string(t.shape[i]);
        }
        header += "],\"data_offsets\":[" + std::to_string(begin) + "," + std::to_string(end) + "]}";
    }
    // Add lexical tensors matching dense_v1 (uni 20 -> 40, bi (10,20) -> 40).
    auto add_raw = [&](const char* name, const char* dtype, const char* shape, const void* ptr, std::size_t bytes) {
        const std::uint64_t begin = payload.size();
        const auto* b = static_cast<const std::uint8_t*>(ptr);
        payload.insert(payload.end(), b, b + bytes);
        const std::uint64_t end = payload.size();
        header += ",\"" + std::string(name) + "\":{\"dtype\":\"" + dtype + "\",\"shape\":" + shape +
                  ",\"data_offsets\":[" + std::to_string(begin) + "," + std::to_string(end) + "]}";
    };
    const std::int64_t uni_k = 20;
    const std::int64_t bi_k = (static_cast<std::int64_t>(10) << 32) | 20;
    const std::int32_t lex_id = 40;
    const float uni_c = 5.0F;
    const float bi_c = 3.0F;
    add_raw("cplm_head.lex_uni_keys", "I64", "[1]", &uni_k, sizeof(uni_k));
    add_raw("cplm_head.lex_bi_keys", "I64", "[1]", &bi_k, sizeof(bi_k));
    add_raw("cplm_head.lex_uni_ids", "I32", "[1,1]", &lex_id, sizeof(lex_id));
    add_raw("cplm_head.lex_uni_cnts", "F32", "[1,1]", &uni_c, sizeof(uni_c));
    add_raw("cplm_head.lex_bi_ids", "I32", "[1,1]", &lex_id, sizeof(lex_id));
    add_raw("cplm_head.lex_bi_cnts", "F32", "[1,1]", &bi_c, sizeof(bi_c));
    header += "}";
    while ((header.size() % 8u) != 0u) header.push_back(' ');

    std::vector<std::uint8_t> file;
    AppendU64(file, header.size());
    file.insert(file.end(), header.begin(), header.end());
    file.insert(file.end(), payload.begin(), payload.end());
    return file;
}

#if defined(SONDER_WAVE15L)
std::uint16_t FloatToHalfBits(float val) {
    // Simple exact helper for small representable values (0.5, 0.25, -0.5, 1.0, etc.).
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(val);
    const std::uint16_t sign = static_cast<std::uint16_t>((bits >> 16u) & 0x8000u);
    const int exp = static_cast<int>((bits >> 23u) & 0xFFu) - 127 + 15;
    const std::uint32_t mant = bits & 0x7FFFFFu;
    if (exp <= 0) return sign;
    if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7C00u);
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint16_t>(exp) << 10u) |
                                      static_cast<std::uint16_t>(mant >> 13u));
}

void FillPq2Bank(std::vector<std::uint8_t>& bank, int experts, int width, int ffn, std::uint32_t seed) {
    std::mt19937 rng(seed);
    const std::size_t matrix_bytes = static_cast<std::size_t>(width / 128) * static_cast<std::size_t>(ffn) * 34u;
    bank.resize(static_cast<std::size_t>(experts) * 3u * matrix_bytes);
    const std::array<uint16_t, 4> scales = {
        FloatToHalfBits(0.25F), FloatToHalfBits(-0.5F),
        FloatToHalfBits(0.5F), FloatToHalfBits(0.125F),
    };
    for (std::size_t off = 0u; off < bank.size(); off += 34u) {
        const std::uint16_t h = scales[rng() & 3u];
        bank[off] = static_cast<std::uint8_t>(h & 0xFFu);
        bank[off + 1u] = static_cast<std::uint8_t>((h >> 8u) & 0xFFu);
        for (std::size_t j = 2u; j < 34u; ++j) {
            bank[off + j] = static_cast<std::uint8_t>(rng() & 0xFFu);
        }
    }
}
#endif

}  // namespace

#if defined(SONDER_WAVE15L)
TEST_CASE("wave15l Part A: PQ2_0 x Q8_0 grouped B=1..4 bit-exactness, Had32, -128 extreme & guards") {
    constexpr int kExperts = 4;
    constexpr int kWidth = 128;
    constexpr int kFfn = 128;
    constexpr int kSlots = 3;
    std::vector<std::uint8_t> bank;
    FillPq2Bank(bank, kExperts, kWidth, kFfn, 0x1512BEEFu);

    std::mt19937 rng(0xC0FFEEu);
    std::vector<JQ8> x(4u * (kWidth / 32));
    for (std::size_t b = 0u; b < x.size(); ++b) {
        x[b].d = 0.03125F * static_cast<float>((b % 5u) + 1u);
        for (int j = 0; j < 32; ++j) {
            x[b].code[j] = static_cast<int8_t>(static_cast<int>(rng() % 256u) - 128);
        }
    }
    // Deliberately inject -128 extremes into block 0.
    for (int j = 0; j < 32; ++j) {
        x[0].code[j] = -128;
    }

    const std::array<int, 4> kModes = {
        0,
        static_cast<int>(SONDER_PQ2_HAD32),
        static_cast<int>(SONDER_PQ2_WAVE15J),
        static_cast<int>(SONDER_PQ2_HAD32) | static_cast<int>(SONDER_PQ2_WAVE15J),
    };
    for (int mode : kModes) {
        SonderPQ2Routes plan{};
        plan.batch = 4;
        plan.slots = kSlots;
        plan.experts = kExperts;
        plan.width = kWidth;
        plan.ffn = kFfn;
        plan.mode = mode;
        // Repeated IDs across opposite winner ranks to prove slot-order reduction!
        plan.id[0][0] = 0; plan.id[0][1] = 1; plan.id[0][2] = 2;
        plan.id[1][0] = 0; plan.id[1][1] = 2; plan.id[1][2] = 1;
        plan.id[2][0] = 0; plan.id[2][1] = 1; plan.id[2][2] = 3;
        plan.id[3][0] = 0; plan.id[3][1] = 3; plan.id[3][2] = 1;
        for (int t = 0; t < 4; ++t) {
            plan.weight[t][0] = 0.5F;
            plan.weight[t][1] = 0.375F + 0.0625F * static_cast<float>(t);
            plan.weight[t][2] = 0.25F - 0.03125F * static_cast<float>(t);
        }

        std::vector<JQ8> h_grp(4u * kSlots * (kFfn / 32));
        std::vector<float> y_grp(4u * kWidth, 0.0F);
        REQUIRE(sonder_pq2_routed_l(&plan, bank.data(), bank.size(),
                                    x.data(), x.size(),
                                    h_grp.data(), h_grp.size(),
                                    y_grp.data(), y_grp.size()) == 1);

        // Compare bit-for-bit against separate B=1 calls per token.
        for (int t = 0; t < 4; ++t) {
            SonderPQ2Routes single = plan;
            single.batch = 1;
            for (int r = 0; r < kSlots; ++r) {
                single.id[0][r] = plan.id[t][r];
                single.weight[0][r] = plan.weight[t][r];
            }
            std::vector<JQ8> h_one(kSlots * (kFfn / 32));
            std::vector<float> y_one(kWidth, -99.0F);
            REQUIRE(sonder_pq2_routed_l(&single, bank.data(), bank.size(),
                                        x.data() + static_cast<std::size_t>(t) * (kWidth / 32),
                                        kWidth / 32, h_one.data(), h_one.size(),
                                        y_one.data(), y_one.size()) == 1);
            CHECK(std::memcmp(y_grp.data() + static_cast<std::size_t>(t) * kWidth,
                              y_one.data(), kWidth * sizeof(float)) == 0);
            CHECK(std::memcmp(h_grp.data() + static_cast<std::size_t>(t) * kSlots * (kFfn / 32),
                              h_one.data(), h_one.size() * sizeof(JQ8)) == 0);
        }
    }

    // Explicit -128 signed widening check on sonder_pq2_down_l (level +2 * -128 = -256).
    {
        std::vector<std::uint8_t> one_row(34u, 0xFFu);  // code 3 -> level +2 on all 128 cols
        const std::uint16_t h1 = FloatToHalfBits(1.0F);
        one_row[0] = static_cast<std::uint8_t>(h1 & 0xFFu);
        one_row[1] = static_cast<std::uint8_t>((h1 >> 8u) & 0xFFu);
        std::array<JQ8, 4> in{};
        for (auto& blk : in) {
            blk.d = 1.0F;
            std::memset(blk.code, -128, 32u);
        }
        const JQ8* in_ptr[1] = {in.data()};
        float out_val = 0.0F;
        float* out_ptr[1] = {&out_val};
        const float route = 1.0F;
        REQUIRE(sonder_pq2_down_l(1, one_row.data(), in_ptr, 128, 1, &route, out_ptr, 0) == 1);
        CHECK(out_val == doctest::Approx(128.0F * 2.0F * -128.0F));
    }

    // Guards: short spans, duplicate IDs, invalid dimensions, NaN route weight, invalid mode.
    SonderPQ2Routes bad{};
    bad.batch = 1; bad.slots = 2; bad.experts = 4; bad.width = 128; bad.ffn = 128; bad.mode = 0;
    bad.id[0][0] = 0; bad.id[0][1] = 1; bad.weight[0][0] = 0.5F; bad.weight[0][1] = 0.5F;
    std::vector<JQ8> h_bad(2u * 4u);
    std::vector<float> y_bad(128u);
    CHECK(sonder_pq2_routed_l(&bad, bank.data(), bank.size() - 1u, x.data(), 4u, h_bad.data(), h_bad.size(), y_bad.data(), y_bad.size()) == 0);
    bad.id[0][1] = 0;  // duplicate
    CHECK(sonder_pq2_routed_l(&bad, bank.data(), bank.size(), x.data(), 4u, h_bad.data(), h_bad.size(), y_bad.data(), y_bad.size()) == 0);
    bad.id[0][1] = 1;
    bad.weight[0][1] = std::numeric_limits<float>::quiet_NaN();
    CHECK(sonder_pq2_routed_l(&bad, bank.data(), bank.size(), x.data(), 4u, h_bad.data(), h_bad.size(), y_bad.data(), y_bad.size()) == 0);
    bad.weight[0][1] = 0.5F;
    bad.width = 96;  // not multiple of 128
    CHECK(sonder_pq2_routed_l(&bad, bank.data(), bank.size(), x.data(), 4u, h_bad.data(), h_bad.size(), y_bad.data(), y_bad.size()) == 0);
    bad.width = 128;
    bad.mode = 4;
    CHECK(sonder_pq2_routed_l(&bad, bank.data(), bank.size(), x.data(), 4u, h_bad.data(), h_bad.size(), y_bad.data(), y_bad.size()) == 0);
    CHECK(sonder_pq2_pair_l(0, bank.data(), bank.data(), nullptr, 128, nullptr, 0) == 0);

    // Production wrapper cpu_moe::EvaluatePq2Routed dispatches sonder_pq2_routed_l cleanly.
    cpu_moe::Pq2Layer layer{};
    layer.bank = bank.data();
    layer.bank_bytes = bank.size();
    layer.experts = kExperts;
    layer.width = kWidth;
    layer.ffn = kFfn;
    int ids[4][3] = {{0, 1, 2}};
    float weights[4][3] = {{0.5F, 0.25F, 0.25F}};
    std::vector<RoutedMoeQ8> h_prod(kSlots * (kFfn / 32));
    std::vector<float> y_prod(kWidth, 0.0F);
    REQUIRE(cpu_moe::EvaluatePq2Routed(layer, 1, kSlots, ids, weights,
                                       x.data(), 4u, h_prod.data(), h_prod.size(),
                                       y_prod.data(), y_prod.size()));

    // Round-2: BindPq2RoutedBank rejects wrong bank_bytes & invalid width; ExecutePq2RoutedMoe stays fail-closed when unbound.
    LlamaCppBackend pq2_be;
    CHECK_FALSE(pq2_be.BindPq2RoutedBank(bank.data(), bank.size() - 1u, kExperts, kWidth, kFfn));
    CHECK_FALSE(pq2_be.BindPq2RoutedBank(bank.data(), bank.size(), kExperts, 96, kFfn));
    CHECK_FALSE(pq2_be.BindPq2RoutedBank(bank.data(), bank.size(), kExperts, kWidth, kFfn));
    CHECK(pq2_be.GetPq2RoutedCpuMoeDiagnostics().executed == 0u);
    CHECK_FALSE(pq2_be.ExecutePq2RoutedMoe(1, kSlots, ids, weights, x.data(), 4u, h_prod.data(), h_prod.size(), y_prod.data(), y_prod.size()));
    CHECK(pq2_be.GetPq2RoutedCpuMoeDiagnostics().executed == 0u);
}
#endif

TEST_CASE("wave15l Part A diagnostics: Q4_0 default, PQ2_0 opt-in V-Cache capacity tier eligibility") {
    const auto disabled = EvaluatePq2RoutedCpuMoeEligibility(false, true, true, true, true, true);
    CHECK_FALSE(disabled.effective);
    CHECK(disabled.compiled);
    CHECK(disabled.fallback_reason == "disabled");

    const auto no_bank = EvaluatePq2RoutedCpuMoeEligibility(true, true, true, true, false, true);
    CHECK_FALSE(no_bank.effective);
    CHECK(no_bank.fallback_reason == "no_pq2_bank_loaded");

    const auto gpu = EvaluatePq2RoutedCpuMoeEligibility(true, true, false, true, true, true);
    CHECK_FALSE(gpu.effective);
    CHECK(gpu.fallback_reason == "gpu_offload_active");

    const auto ok = EvaluatePq2RoutedCpuMoeEligibility(true, true, true, true, true, true, true, 83871744u);
    CHECK(ok.effective);
    CHECK(ok.down_had32);
    CHECK(ok.resident_bytes == 83871744u);
    CHECK(ok.encoding == "pq2_0_q8_0");
    CHECK(ok.fallback_reason.empty());

    LlamaCppBackend be;
    const auto diag = be.GetPq2RoutedCpuMoeDiagnostics();
#if defined(SONDER_WAVE15L)
    CHECK(diag.compiled);
#else
    CHECK_FALSE(diag.compiled);
#endif
    CHECK_FALSE(diag.effective);
    CHECK(diag.executed == 0u);
}

TEST_CASE("wave15l Part B: Seam 1 outer tree2_draft_sha256 & target_schema hardening") {
    std::array<float, 16> ptr_w{}, lex_w{};
    ptr_w[0] = 2.0F;
    lex_w[0] = -1.5F;
    std::array<float, 32> flat{};
    std::copy(ptr_w.begin(), ptr_w.end(), flat.begin());
    std::copy(lex_w.begin(), lex_w.end(), flat.begin() + 16);
    const auto [b64, psha] = PackF32Payload(flat.data(), flat.size());

    Tree2DraftGate dg;
    std::string err;

    // All 4 closed known target_schema values accepted when canonical outer digest matches.
    for (std::string_view schema : {
             "contextual_richgate_6f_v1",
             "contextual_richgate_10f_noc3_v1",
             "contextual_richgate_12f_decl_v1",
             "legacy_cplm_richgate_v1"}) {
        const std::string t2_obj = MakeCanonicalTree2Gate(ptr_w, lex_w, b64, psha, schema);
        const std::string t2_sha = Sha256Hex(t2_obj);
        const std::string env =
            "{\"schema_version\":\"orrery_cplm_lex_activation_v1\","
            "\"tree2_draft_sha256\":\"" + t2_sha + "\","
            "\"tree2_draft_gate\":" + t2_obj + "}";
        REQUIRE_MESSAGE(ParseTree2DraftGateFromReceiptJson(env, dg, err), err);
        CHECK(dg.enabled);
        CHECK(dg.sha256 == t2_sha);
    }

    // Reordered keys + extra whitespace still match canonical SHA-256!
    const std::string canon_obj = MakeCanonicalTree2Gate(ptr_w, lex_w, b64, psha, "contextual_richgate_10f_noc3_v1");
    const std::string canon_sha = Sha256Hex(canon_obj);
    const std::string reordered =
        "{\"schema_version\": \"orrery_cplm_lex_activation_v1\", "
        "\"tree2_draft_sha256\": \"" + canon_sha + "\", "
        "\"tree2_draft_gate\": { "
        "\"weights_f32\": [" + FmtFloatRow(ptr_w.data(), 16u) + ", " + FmtFloatRow(lex_w.data(), 16u) + "], "
        "\"schema_version\": \"cplm_tree2_draft_gate_2x16_v1\", "
        "\"target_schema\": \"contextual_richgate_10f_noc3_v1\", "
        "\"param_bytes\": 128, "
        "\"payload_b64\": \"" + b64 + "\", "
        "\"payload_sha256\": \"" + psha + "\", "
        "\"expert_order\": [\"pointer\", \"lexical\"], "
        "\"feature_names\": [\"bias\",\"length/32\",\"distinct_successors/32\",\"ind_hit\","
        "\"ind_fraction\",\"ptr_top\",\"ptr_next\",\"lex_hit\",\"lex_top\",\"lex_next\","
        "\"bi_hit\",\"skip_hit\",\"log1p_bi\",\"log1p_skip_half\",\"log(.001+ptr_top)\","
        "\"log(.001+lex_top)\"] } }";
    REQUIRE_MESSAGE(ParseTree2DraftGateFromReceiptJson(reordered, dg, err), err);

    // Forged/stale outer tree2_draft_sha256 MUST fail closed.
    const std::string forged_sha(64u, '0');
    const std::string forged_env =
        "{\"schema_version\":\"orrery_cplm_lex_activation_v1\","
        "\"tree2_draft_sha256\":\"" + forged_sha + "\","
        "\"tree2_draft_gate\":" + canon_obj + "}";
    CHECK_FALSE(ParseTree2DraftGateFromReceiptJson(forged_env, dg, err));
    CHECK(err.find("canonical SHA-256") != std::string::npos);

    // Missing outer tree2_draft_sha256 inside producer activation envelope MUST fail closed.
    const std::string missing_outer =
        "{\"schema_version\":\"orrery_cplm_lex_activation_v1\","
        "\"tree2_draft_gate\":" + canon_obj + "}";
    CHECK_FALSE(ParseTree2DraftGateFromReceiptJson(missing_outer, dg, err));
    CHECK(err.find("tree2_draft_sha256") != std::string::npos);

    // Unknown target_schema MUST fail closed.
    const std::string bad_schema_obj = MakeCanonicalTree2Gate(ptr_w, lex_w, b64, psha, "unknown_future_schema_v99");
    const std::string bad_schema_env =
        "{\"schema_version\":\"orrery_cplm_lex_activation_v1\","
        "\"tree2_draft_sha256\":\"" + Sha256Hex(bad_schema_obj) + "\","
        "\"tree2_draft_gate\":" + bad_schema_obj + "}";
    CHECK_FALSE(ParseTree2DraftGateFromReceiptJson(bad_schema_env, dg, err));
    CHECK(err.find("target_schema") != std::string::npos);

    // Round-1: canonical float normalization (1.00 -> 1.0, 1E+5 -> 100000.0, 1e-5 -> 1e-05, -0.0 -> -0.0, subnormal 1e-320).
    auto norm_ptr = ptr_w;
    norm_ptr[0] = 1.0F;
    norm_ptr[1] = 1.0e5F;
    norm_ptr[2] = 1.0e-5F;
    norm_ptr[3] = -0.0F;
    std::array<float, 32> norm_flat{};
    std::copy(norm_ptr.begin(), norm_ptr.end(), norm_flat.begin());
    std::copy(lex_w.begin(), lex_w.end(), norm_flat.begin() + 16);
    const auto [nb64, npsha] = PackF32Payload(norm_flat.data(), norm_flat.size());
    const std::string norm_canon = MakeCanonicalTree2Gate(norm_ptr, lex_w, nb64, npsha, "contextual_richgate_10f_noc3_v1");
    // Replace canonical tokens with non-canonical equivalents (1.00, 1E+5, 1e-5) — must still match canonical digest!
    const std::string norm_sha = Sha256Hex(
        "{\"expert_order\":[\"pointer\",\"lexical\"],"
        "\"feature_names\":[\"bias\",\"length/32\",\"distinct_successors/32\",\"ind_hit\","
        "\"ind_fraction\",\"ptr_top\",\"ptr_next\",\"lex_hit\",\"lex_top\",\"lex_next\","
        "\"bi_hit\",\"skip_hit\",\"log1p_bi\",\"log1p_skip_half\",\"log(.001+ptr_top)\","
        "\"log(.001+lex_top)\"],"
        "\"param_bytes\":128,"
        "\"payload_b64\":\"" + nb64 + "\","
        "\"payload_sha256\":\"" + npsha + "\","
        "\"schema_version\":\"cplm_tree2_draft_gate_2x16_v1\","
        "\"subnormal_probe\":[1e-320,-1e-320],"
        "\"target_schema\":\"contextual_richgate_10f_noc3_v1\","
        "\"weights_f32\":[[1.0,100000.0,1e-05,-0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],"
        + FmtFloatRow(lex_w.data(), 16u) + "]}");
    const std::string noncanon_row =
        "[[1.00,1E+5,1e-5,-0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0]," + FmtFloatRow(lex_w.data(), 16u) + "]";
    const std::string noncanon_env =
        "{\"schema_version\":\"orrery_cplm_lex_activation_v1\","
        "\"tree2_draft_sha256\":\"" + norm_sha + "\","
        "\"tree2_draft_gate\":{\"expert_order\":[\"pointer\",\"lexical\"],"
        "\"feature_names\":[\"bias\",\"length/32\",\"distinct_successors/32\",\"ind_hit\","
        "\"ind_fraction\",\"ptr_top\",\"ptr_next\",\"lex_hit\",\"lex_top\",\"lex_next\","
        "\"bi_hit\",\"skip_hit\",\"log1p_bi\",\"log1p_skip_half\",\"log(.001+ptr_top)\","
        "\"log(.001+lex_top)\"],"
        "\"param_bytes\":128,\"payload_b64\":\"" + nb64 + "\",\"payload_sha256\":\"" + npsha + "\","
        "\"schema_version\":\"cplm_tree2_draft_gate_2x16_v1\","
        "\"subnormal_probe\":[1.0e-320,-1.0E-320],"
        "\"target_schema\":\"contextual_richgate_10f_noc3_v1\","
        "\"weights_f32\":" + noncanon_row + "}}";
    (void)norm_canon;
    REQUIRE_MESSAGE(ParseTree2DraftGateFromReceiptJson(noncanon_env, dg, err), err);
    CHECK(dg.enabled);
}

TEST_CASE("wave15l Part B: 96 B budget controller validation, B=1..4 decisions & zero-mmap safetensors parity") {
    std::array<float, 24> bw{};
    // Greedy half [0..11]: high confidence
    bw[0] = 3.0F;
    bw[9] = 1.0F;
    // Stochastic half [12..23]: bias drives confidence low for abstention test, or overridden via feats
    bw[12] = -2.0F;
    bw[15] = 8.0F;   // primary_top_score boosts primary acceptance `a`
    bw[21] = -2.0F;
    bw[22] = 6.0F;   // secondary_conf boosts sibling `b`
    const auto [bc_b64, bc_psha] = PackF32Payload(bw.data(), bw.size());
    const std::string bc_obj = MakeCanonicalBudgetController(bw, bc_b64, bc_psha, /*dynamic_greedy=*/false);
    const std::string bc_sha = Sha256Hex(bc_obj);

    Tree2BudgetController bc{};
    std::string err;
    const std::string bc_env =
        "{\"schema_version\":\"orrery_cplm_lex_activation_v1\","
        "\"tree2_budget_sha256\":\"" + bc_sha + "\","
        "\"cplm_tree2_budget_controller\":" + bc_obj + "}";
    REQUIRE_MESSAGE(ParseTree2BudgetControllerFromReceiptJson(bc_env, bc, err), err);
    CHECK(bc.enabled);
    CHECK(bc.sha256 == bc_sha);
    CHECK(bc.payload_sha256 == bc_psha);

    // Array price_profile form accepted too.
    Tree2BudgetController bc_arr{};
    const std::string bc_arr_obj = MakeCanonicalBudgetController(bw, bc_b64, bc_psha, false, "[1.0,1.31,1.627,1.962]");
    REQUIRE_MESSAGE(ParseTree2BudgetControllerFromReceiptJson(
        "{\"cplm_tree2_budget_controller\":" + bc_arr_obj + "}", bc_arr, err), err);
    CHECK(bc_arr.enabled);

    // Reject forged outer sha, wrong param_bytes, tampered payload, non-positive price, orphan sha.
    Tree2BudgetController bad_bc{};
    CHECK_FALSE(ParseTree2BudgetControllerFromReceiptJson(
        "{\"tree2_budget_sha256\":\"" + std::string(64u, 'f') + "\",\"cplm_tree2_budget_controller\":" + bc_obj + "}", bad_bc, err));
    CHECK_FALSE(bad_bc.enabled);
    CHECK_FALSE(ParseTree2BudgetControllerFromReceiptJson(
        "{\"tree2_budget_sha256\":\"" + bc_sha + "\"}", bad_bc, err));
    const std::string bad_price = MakeCanonicalBudgetController(bw, bc_b64, bc_psha, false, "[1.0,0.0,1.6,1.9]");
    CHECK_FALSE(ParseTree2BudgetControllerFromReceiptJson(
        "{\"cplm_tree2_budget_controller\":" + bad_price + "}", bad_bc, err));
    std::string bad_b64 = bc_b64;
    bad_b64[0] = (bad_b64[0] == 'A') ? 'B' : 'A';
    CHECK_FALSE(ParseTree2BudgetControllerFromReceiptJson(
        "{\"cplm_tree2_budget_controller\":" + MakeCanonicalBudgetController(bw, bad_b64, bc_psha) + "}", bad_bc, err));

    // Round-1: `"tree2_budget_controller"` alias accepted; dual keys rejected; missing outer sha in activation envelope rejected; extra price_profile key rejected.
    Tree2BudgetController alias_bc{};
    REQUIRE_MESSAGE(ParseTree2BudgetControllerFromReceiptJson(
        "{\"schema_version\":\"orrery_cplm_lex_activation_v1\","
        "\"tree2_budget_sha256\":\"" + bc_sha + "\","
        "\"tree2_budget_controller\":" + bc_obj + "}", alias_bc, err), err);
    CHECK(alias_bc.enabled);
    CHECK_FALSE(ParseTree2BudgetControllerFromReceiptJson(
        "{\"cplm_tree2_budget_controller\":" + bc_obj + ",\"tree2_budget_controller\":" + bc_obj + "}", bad_bc, err));
    CHECK_FALSE(ParseTree2BudgetControllerFromReceiptJson(
        "{\"schema_version\":\"orrery_cplm_lex_activation_v1\",\"cplm_tree2_budget_controller\":" + bc_obj + "}", bad_bc, err));
    const std::string extra_price_obj = MakeCanonicalBudgetController(
        bw, bc_b64, bc_psha, false, "{\"b1\":1.0,\"b2\":1.31,\"b3\":1.627,\"b4\":1.962,\"extra\":2.0}");
    CHECK_FALSE(ParseTree2BudgetControllerFromReceiptJson(
        "{\"cplm_tree2_budget_controller\":" + extra_price_obj + "}", bad_bc, err));
    // Uppercase B1..B4 price_profile accepted.
    const std::string upper_price_obj = MakeCanonicalBudgetController(
        bw, bc_b64, bc_psha, false, "{\"B1\":1.0,\"B2\":1.31,\"B3\":1.627,\"B4\":1.962}");
    Tree2BudgetController upper_bc{};
    REQUIRE_MESSAGE(ParseTree2BudgetControllerFromReceiptJson(
        "{\"cplm_tree2_budget_controller\":" + upper_price_obj + "}", upper_bc, err), err);
    CHECK(upper_bc.enabled);

    // Greedy default uses B=2!
    Tree2BudgetFeatures f{};
    f.has_primary = true;
    f.has_sibling = true;
    f.has_child = true;
    f.primary_top_score = 0.0;
    CHECK(SelectTree2SpeculativeBudget(bc, f, 0.0F, 32, 32, 4, 1) == 2);

    // Stochastic T=0.8: low primary_top_score -> B=1 deliberate abstention!
    CHECK(SelectTree2SpeculativeBudget(bc, f, 0.8F, 32, 32, 4, 1) == 1);
    // Stochastic T=0.8: high primary_top_score -> B >= 2!
    f.primary_top_score = 1.0;
    const int b_hi = SelectTree2SpeculativeBudget(bc, f, 0.8F, 32, 32, 4, 1);
    CHECK(b_hi >= 2);
    // Clamp when scratch_seqs == 0 (max B=2) and remaining_max_tokens == 1 (max B=1).
    CHECK(SelectTree2SpeculativeBudget(bc, f, 0.8F, 32, 32, 4, 0) <= 2);
    CHECK(SelectTree2SpeculativeBudget(bc, f, 0.8F, 1, 32, 4, 1) == 1);
    // B=4 achievable when primary + sibling + child all have high confidence.
    f.secondary_conf = 1.0;
    bw[12] = 6.0F; bw[21] = 6.0F;
    bc.weights = bw;
    CHECK(SelectTree2SpeculativeBudget(bc, f, 0.8F, 32, 32, 4, 1) == 4);

    // Zero-mmap .cplm.safetensors companion loading with 10f_noc3 + TREE2 + 96 B budget controller.
    std::array<float, 16> ptr_w{}, lex_w{};
    ptr_w[0] = 3.0F; lex_w[0] = -3.0F;
    std::array<float, 32> t2_flat{};
    std::copy(ptr_w.begin(), ptr_w.end(), t2_flat.begin());
    std::copy(lex_w.begin(), lex_w.end(), t2_flat.begin() + 16);
    const auto [t2_b64, t2_psha] = PackF32Payload(t2_flat.data(), t2_flat.size());
    const std::string t2_obj = MakeCanonicalTree2Gate(ptr_w, lex_w, t2_b64, t2_psha, "contextual_richgate_10f_noc3_v1");
    const std::string t2_sha = Sha256Hex(t2_obj);
    const std::string rg_sha(64u, 'a');
    const std::string full_env =
        "{\"schema_version\":\"orrery_cplm_lex_activation_v1\","
        "\"contextual_richgate_6f\":null,"
        "\"richgate_10f_noc3_sha256\":\"" + rg_sha + "\","
        "\"contextual_richgate_10f_noc3\":{"
            "\"schema_version\":\"contextual_richgate_10f_noc3_v1\","
            "\"param_bytes\":112,"
            "\"weights\":[0.5,0,0,0,0,0,0,0,0,0],"
            "\"feature_mean\":[0,0,0,0,0,0,0,0,0],"
            "\"feature_std\":[1,1,1,1,1,1,1,1,1]},"
        "\"tree2_draft_sha256\":\"" + t2_sha + "\","
        "\"tree2_draft_gate\":" + t2_obj + ","
        "\"tree2_budget_sha256\":\"" + bc_sha + "\","
        "\"cplm_tree2_budget_controller\":" + bc_obj + "}";
    const std::string extra_meta =
        "\"orrery_cplm_tree2_draft_receipt_json\":\"" + EscapeJson(t2_obj) + "\","
        "\"orrery_cplm_tree2_draft_sha256\":\"" + t2_sha + "\"";
    const auto sf_bytes = BuildDenseCplmSafetensors(16u, 8u, 64u, full_env, extra_meta);

    const std::filesystem::path tmp_path =
        std::filesystem::temp_directory_path() / "sonder_wave15l_companion.cplm.safetensors";
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        REQUIRE(ofs.is_open());
        ofs.write(reinterpret_cast<const char*>(sf_bytes.data()), static_cast<std::streamsize>(sf_bytes.size()));
    }
    CplmHead head;
    const bool loaded = CplmHead::LoadFromSafetensors(tmp_path, 16u, 64u, head, err);
    std::error_code rm_ec;
    std::filesystem::remove(tmp_path, rm_ec);
    REQUIRE_MESSAGE(loaded, err);
    CHECK(head.richgate_active());
    CHECK(head.tree2_draft_active());
    CHECK(head.tree2_budget_active());
    CHECK(head.tree2_budget_sha256() == bc_sha);

    // Round-1: Forged standalone `orrery_cplm_tree2_draft_sha256` on bare receipt MUST fail closed!
    const std::string forged_meta =
        "\"orrery_cplm_tree2_draft_receipt_json\":\"" + EscapeJson(t2_obj) + "\","
        "\"orrery_cplm_tree2_draft_sha256\":\"" + std::string(64u, '9') + "\"";
    const auto sf_forged = BuildDenseCplmSafetensors(16u, 8u, 64u, "", forged_meta);
    CplmHead forged_head;
    CHECK_FALSE(CplmHead::LoadFromMemory(sf_forged.data(), sf_forged.size(), 16u, 64u, forged_head, err));

    // Round-2: Embedded vs standalone with IDENTICAL weights_f32 but conflicting target_schema (no header sha256) MUST fail closed!
    const std::string conflict_t2_obj = MakeCanonicalTree2Gate(ptr_w, lex_w, t2_b64, t2_psha, "contextual_richgate_6f_v1");
    const std::string conflict_meta =
        "\"orrery_cplm_tree2_draft_receipt_json\":\"" + EscapeJson(conflict_t2_obj) + "\"";
    const auto sf_conflict = BuildDenseCplmSafetensors(16u, 8u, 64u, full_env, conflict_meta);
    CplmHead conflict_head;
    CHECK_FALSE(CplmHead::LoadFromMemory(sf_conflict.data(), sf_conflict.size(), 16u, 64u, conflict_head, err));

    // Exercise ProposeTree2Routed B=1 abstention vs B=2/3/4 at T=0.8.
    CplmSession sess;
    sess.Init(&head);
    std::vector<float> h_zero(16u, 0.0F);
    REQUIRE(sess.Append(head, h_zero.data(), 10));
    REQUIRE(sess.Append(head, h_zero.data(), 20));
    REQUIRE(sess.Append(head, h_zero.data(), 10));

    ts::Draft draft{};
    bool abstained = false;
    const ts::Stops stop{2, 15};
    // Inactive budget controller rejects T > 0.
    CHECK_FALSE(ts::ProposeTree2Routed(head, sess, 20, stop, 2, 3, 0.8F, false, 4, draft, &abstained));
    CHECK_FALSE(abstained);
    // Active budget controller with B=1 sets deliberate abstention without error.
    CHECK_FALSE(ts::ProposeTree2Routed(head, sess, 20, stop, 2, 3, 0.8F, true, 1, draft, &abstained));
    CHECK(abstained);
    CHECK(draft.Nodes() == 0);
    // Active budget controller with B=2 proposes exactly 1 primary node.
    REQUIRE(ts::ProposeTree2Routed(head, sess, 20, stop, 2, 3, 0.8F, true, 2, draft, &abstained));
    CHECK_FALSE(abstained);
    CHECK(draft.Nodes() == 1);
    CHECK(draft.b.len == 0);
    // Round-1: B=3 (2 sibling roots) and B=4 (2 sibling roots + 1 primary child) via single-preview BuildTree2DraftFromProposal.
    Tree2DraftProposal synth{};
    synth.root_id = {40, 41};
    synth.root_weight = {0.7, 0.3};
    synth.child_id = {42, -1};
    synth.confidence = {0.8, 0.6};
    REQUIRE(ts::BuildTree2DraftFromProposal(synth, 20, stop, 2, 3, 0.8F, true, 3, draft, &abstained));
    CHECK(draft.Nodes() == 2);
    CHECK(draft.a.len == 1);
    CHECK(draft.b.len == 1);
    REQUIRE(ts::BuildTree2DraftFromProposal(synth, 20, stop, 2, 3, 0.8F, true, 4, draft, &abstained));
    CHECK(draft.Nodes() == 3);
    CHECK(draft.a.len == 2);
    CHECK(draft.b.len == 1);
    // dynamic_greedy=true lets greedy T=0 pick B != 2 when weights/features dictate.
    bc.dynamic_greedy = true;
    bc.weights[0] = -10.0F;  // low primary conf, sibling bias=+1.0 -> picks B=3 (sibling rescue)
    CHECK(SelectTree2SpeculativeBudget(bc, f, 0.0F, 32, 32, 4, 1) == 3);
    bc.weights[9] = -10.0F;  // low primary + low sibling conf -> picks B=1 abstention
    CHECK(SelectTree2SpeculativeBudget(bc, f, 0.0F, 32, 32, 4, 1) == 1);
    // Helper mapping check.
    CHECK(ts::Tree2DraftNodesForBudget(1) == 0);
    CHECK(ts::Tree2DraftNodesForBudget(2) == 1);
    CHECK(ts::Tree2DraftNodesForBudget(3) == 2);
    CHECK(ts::Tree2DraftNodesForBudget(4) == 3);
    CHECK(ts::IsTree2BudgetAbstention(true, 1));
    CHECK_FALSE(ts::IsTree2BudgetAbstention(false, 1));
}

TEST_CASE("wave15l Part C: Rank #2 ErasePrefix & Rank #6 InspectEntry pinned retirement, edge split & JSON redaction") {
    RadixPrefixCache cache(/*max_bytes=*/8192u);
    const std::uint64_t rev0 = cache.revision();
    auto put = [&](std::string_view scope, std::string_view sid, std::initializer_list<Token> toks, std::size_t bytes) {
        RadixCacheEntry e{};
        e.state_blob.assign(bytes, 0xABu);
        e.session_key = std::string(sid);
        e.request_soft_lease = true;
        e.soft_lease_ttl_ms = 60000u;
        e.estimated_recompute_ms = 12.5;
        std::vector<Token> v(toks);
        REQUIRE(cache.Insert(v, std::move(e), scope));
    };

    put("model_a", "secret_session_alpha", {1, 2, 3, 4, 5}, 100u);
    put("model_a", "secret_session_beta", {1, 2, 3, 6, 7}, 150u);
    put("model_b", "secret_session_gamma", {1, 2, 3, 4, 5}, 200u);
    CHECK(cache.revision() > rev0);

    // InspectEntryWithRevision returns exact closed metrics; mutating cache afterward doesn't affect copy.
    std::uint64_t snap_rev = 0u;
    const std::vector<Token> key_a{1, 2, 3, 4, 5};
    auto pin_a = cache.LookupAndPin(key_a, 5u, /*allow_trim=*/false, "secret_session_alpha", "model_a");
    REQUIRE(pin_a.matched_tokens() == 5u);
    const auto m = cache.InspectEntryWithRevision(key_a, "model_a", snap_rev);
    REQUIRE(m.has_value());
    CHECK(m->payload_bytes == 100u);
    CHECK(m->token_count == 5u);
    CHECK(m->pin_count == 1u);
    CHECK(m->soft_lease_active);
    CHECK(snap_rev == cache.revision());

    // FormatCachedPrefixExplanationJson omits raw session IDs and token IDs.
    CachedPrefixExplanation exp{};
    exp.present = true;
    exp.cache_revision = snap_rev;
    exp.bytes = m->payload_bytes;
    exp.token_count = m->token_count;
    exp.hit_count = m->reuse_count;
    exp.cost_estimate = m->recompute_ms;
    exp.lease_active = m->soft_lease_active;
    exp.pinned = (m->pin_count > 0u);
    exp.eviction_score = m->value_score;
    const std::string json = FormatCachedPrefixExplanationJson(exp);
    CHECK(json.find("\"present\":true") != std::string::npos);
    CHECK(json.find("\"pinned\":true") != std::string::npos);
    CHECK(json.find("secret_session_alpha") == std::string::npos);

    // Prefix ending inside compressed edge {1, 2} invalidates both model_a branches, leaves model_b intact.
    const std::vector<Token> empty{};
    CHECK(cache.ErasePrefixWithRevision(empty, "model_a").erased_count == 0u);
    const std::vector<Token> mid_edge{1, 2};
    const auto erase_res = cache.ErasePrefixWithRevision(mid_edge, "model_a");
    CHECK(erase_res.erased_count == 2u);
    CHECK(erase_res.revision == cache.revision());
    CHECK(erase_res.retained_bytes == cache.retained_bytes());
    CHECK_FALSE(cache.InspectEntry(key_a, "model_a").has_value());
    CHECK(cache.InspectEntry(key_a, "model_b").has_value());
    // Pinned entry stays charged in used_bytes until RAII handle releases!
    CHECK(cache.used_bytes() == 300u);  // 200 (model_b) + 100 (retired pinned model_a)
    pin_a = RadixPrefixCache::PinnedLookup{};
    CHECK(cache.used_bytes() == 200u);

    // Backend wrapper safe behavior on unloaded instance + public core backend helpers.
    LlamaCppBackend be;
    const auto erased = be.EraseCachedPrefix("model_a", mid_edge);
    CHECK(erased.invalidated_entries == 0u);
    const auto explained = be.InspectCachedPrefix("model_a", key_a);
    CHECK_FALSE(explained.present);

    auto core = si::make_llamacpp_backend({});
    REQUIRE(core != nullptr);
    const auto core_erased = si::invalidate_llamacpp_prefix(*core, "model_a", mid_edge);
    CHECK(core_erased.invalidated_entries == 0u);
    const std::string core_json = si::explain_llamacpp_prefix_json(*core, "model_a", key_a);
    CHECK(core_json.find("\"present\":false") != std::string::npos);
}

TEST_CASE("wave15l Part C: Ranks #10 & #14 expected_stochastic_rejection_acceptance & total_variation_distance") {
    si::SpeculativeVerifierConfig cfg{};
    cfg.mode = si::SpeculativeVerificationMode::StochasticRejection;
    cfg.observe_distributions = true;
    cfg.observation_window_size = 4u;
    si::SpeculativeVerifier verifier(cfg);

    // Equal distributions: acceptance == 1, TV == 0.
    const std::vector<double> p_eq = {0.25, 0.5, 0.25};
    REQUIRE(verifier.observe_proposal_distribution(p_eq, p_eq));
    auto d = verifier.distribution_diagnostics();
    CHECK(d.sample_count == 1u);
    CHECK(d.mean_expected_acceptance == doctest::Approx(1.0));
    CHECK(d.mean_tv_distance == doctest::Approx(0.0));
    CHECK(d.finite);

    // Disjoint distributions: acceptance == 0, TV == 1.
    const std::vector<double> p_d1 = {1.0, 0.0, 0.0};
    const std::vector<double> p_d2 = {0.0, 1.0, 0.0};
    verifier.reset_distribution_observations();
    REQUIRE(verifier.observe_proposal_distribution(p_d1, p_d2));
    d = verifier.distribution_diagnostics();
    CHECK(d.mean_expected_acceptance == doctest::Approx(0.0));
    CHECK(d.mean_tv_distance == doctest::Approx(1.0));

    // Partial overlap (unnormalized inputs): A_reject == 1 - TV.
    const std::vector<double> p_part = {2.0, 2.0, 0.0};   // [0.5, 0.5, 0.0]
    const std::vector<double> q_part = {1.0, 0.0, 3.0};   // [0.25, 0.0, 0.75]
    verifier.reset_distribution_observations();
    REQUIRE(verifier.observe_proposal_distribution(p_part, q_part));
    d = verifier.distribution_diagnostics();
    CHECK(d.mean_expected_acceptance == doctest::Approx(0.25));
    CHECK(d.mean_tv_distance == doctest::Approx(0.75));
    CHECK(d.mean_expected_acceptance + d.mean_tv_distance == doctest::Approx(1.0));

    // Malformed inputs rejected without mutating aggregates.
    const std::vector<double> empty_d{};
    const std::vector<double> short_d = {1.0, 0.0};
    const std::vector<double> neg_d = {-0.1, 1.1};
    const std::vector<double> zero_d = {0.0, 0.0};
    const std::vector<double> nan_d = {std::numeric_limits<double>::quiet_NaN(), 1.0};
    const std::vector<double> half_d = {0.5, 0.5};
    CHECK_FALSE(verifier.observe_proposal_distribution(empty_d, empty_d));
    CHECK_FALSE(verifier.observe_proposal_distribution(p_eq, short_d));
    CHECK_FALSE(verifier.observe_proposal_distribution(neg_d, half_d));
    CHECK_FALSE(verifier.observe_proposal_distribution(zero_d, half_d));
    CHECK_FALSE(verifier.observe_proposal_distribution(nan_d, half_d));
    CHECK(verifier.distribution_diagnostics().sample_count == 1u);

    // Redacted JSON contains only closed numeric summary fields.
    const std::string j = verifier.format_distribution_diagnostics_json();
    CHECK(j.find("\"sample_count\":1") != std::string::npos);
    CHECK(j.find("\"mean_expected_acceptance\"") != std::string::npos);
    CHECK(j.find("\"mean_tv_distance\"") != std::string::npos);
    CHECK(j.find("probs") == std::string::npos);
    CHECK(j.find("token_id") == std::string::npos);

    // Window cap holds at 4.
    for (int i = 0; i < 6; ++i) {
        REQUIRE(verifier.observe_proposal_distribution(p_eq, p_eq));
    }
    CHECK(verifier.distribution_diagnostics().sample_count == 4u);

    // Backend facade delegates cleanly (including windowed accepted_outcome & JSON).
    LlamaCppBackend be;
    CHECK(be.ObserveProposalDistribution(p_eq, p_eq, 1));
    CHECK(be.ObserveProposalDistribution(p_d1, p_d2, 0));
    const auto bd = be.GetSpeculativeDistributionDiagnostics();
    CHECK(bd.sample_count == 2u);
    CHECK(bd.mean_expected_acceptance == doctest::Approx(0.5));
    CHECK(bd.mean_tv_distance == doctest::Approx(0.5));
    CHECK(bd.observed_accept_rate == doctest::Approx(0.5));
    CHECK(be.FormatSpeculativeDistributionDiagnosticsJson().find("\"sample_count\":2") != std::string::npos);
}
