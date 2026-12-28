#include "shared_prefix_gqa_decode.hpp"
#include "prefix_checkpoints.hpp"
#include "prefix_coalescer.hpp"
#include "radix_cache.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace sonder::backends::llamacpp {
namespace {

[[nodiscard]] std::vector<std::uint16_t> MakeRandomBf16(std::size_t count, std::uint32_t seed, float stddev = 0.65F) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0F, stddev);
    std::vector<std::uint16_t> out(count);
    for (std::size_t i = 0; i < count; ++i) {
        out[i] = Fp32ToBf16Rne(dist(rng));
    }
    return out;
}

[[nodiscard]] float MaxAbsDiff(std::span<const float> a, std::span<const float> b) {
    REQUIRE(a.size() == b.size());
    float m = 0.0F;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return std::numeric_limits<float>::infinity();
        }
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

[[nodiscard]] double Rmse(std::span<const float> a, std::span<const float> b) {
    REQUIRE(a.size() == b.size());
    if (a.empty()) return 0.0;
    double acc = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        acc += d * d;
    }
    return std::sqrt(acc / static_cast<double>(a.size()));
}

[[nodiscard]] double CosineSimilarity(std::span<const float> a, std::span<const float> b) {
    REQUIRE(a.size() == b.size());
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double va = static_cast<double>(a[i]);
        const double vb = static_cast<double>(b[i]);
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

[[nodiscard]] std::vector<Token> MakeTokenSeq(std::size_t shared_len, Token shared_base,
                                              std::size_t suffix_len, Token suffix_base) {
    std::vector<Token> v;
    v.reserve(shared_len + suffix_len);
    for (std::size_t i = 0; i < shared_len; ++i) {
        v.push_back(static_cast<Token>(shared_base + static_cast<Token>(i)));
    }
    for (std::size_t i = 0; i < suffix_len; ++i) {
        v.push_back(static_cast<Token>(suffix_base + static_cast<Token>(i)));
    }
    return v;
}

}  // namespace

TEST_CASE("llamacpp shared-prefix gqa: BF16 online-softmax fusion exact parity across N=1 4 8 16 and AVX2 vs scalar") {
    GqaDecodeThreadPool pool(4);

    for (const std::size_t n_agents : {std::size_t{1}, std::size_t{4}, std::size_t{8}, std::size_t{16}}) {
        SharedPrefixGqaGeometry geom;
        geom.num_agents = n_agents;
        geom.num_q_heads = 16;
        geom.num_kv_heads = 4;
        geom.head_dim = 128;
        geom.shared_len = 384;
        geom.tile_tokens = 128;

        const auto q = MakeRandomBf16(n_agents * geom.num_q_heads * geom.head_dim,
                                      static_cast<std::uint32_t>(100 + n_agents));
        const auto k_sh = MakeRandomBf16(geom.num_kv_heads * geom.shared_len * geom.head_dim, 201u);
        const auto v_sh = MakeRandomBf16(geom.num_kv_heads * geom.shared_len * geom.head_dim, 202u);

        std::vector<std::size_t> suf_lens(n_agents, 64u);
        std::vector<std::vector<std::uint16_t>> k_suf_vecs(n_agents);
        std::vector<std::vector<std::uint16_t>> v_suf_vecs(n_agents);
        std::vector<const std::uint16_t*> k_suf_ptrs(n_agents);
        std::vector<const std::uint16_t*> v_suf_ptrs(n_agents);
        for (std::size_t i = 0; i < n_agents; ++i) {
            k_suf_vecs[i] = MakeRandomBf16(geom.num_kv_heads * suf_lens[i] * geom.head_dim,
                                           static_cast<std::uint32_t>(300 + i * 2));
            v_suf_vecs[i] = MakeRandomBf16(geom.num_kv_heads * suf_lens[i] * geom.head_dim,
                                           static_cast<std::uint32_t>(301 + i * 2));
            k_suf_ptrs[i] = k_suf_vecs[i].data();
            v_suf_ptrs[i] = v_suf_vecs[i].data();
        }

        const std::size_t out_elems = n_agents * geom.num_q_heads * geom.head_dim;
        std::vector<std::uint16_t> out_base_bf16(out_elems);
        std::vector<float> out_base_fp32(out_elems);
        std::vector<std::uint16_t> out_fused_avx2_bf16(out_elems);
        std::vector<float> out_fused_avx2_fp32(out_elems);
        std::vector<std::uint16_t> out_fused_scalar_bf16(out_elems);
        std::vector<float> out_fused_scalar_fp32(out_elems);

        REQUIRE(ExecuteUncoalescedGqaDecodeBf16(geom, q.data(), k_sh.data(), v_sh.data(), k_suf_ptrs, v_suf_ptrs,
                                                suf_lens, out_base_bf16.data(), out_base_fp32.data(), /*pool=*/nullptr,
                                                /*allow_avx2=*/false));
        REQUIRE(ExecuteSharedPrefixGqaDecodeBf16(geom, q.data(), k_sh.data(), v_sh.data(), k_suf_ptrs, v_suf_ptrs,
                                                 suf_lens, out_fused_scalar_bf16.data(), out_fused_scalar_fp32.data(),
                                                 /*pool=*/nullptr, /*allow_avx2=*/false));
        REQUIRE(ExecuteSharedPrefixGqaDecodeBf16(geom, q.data(), k_sh.data(), v_sh.data(), k_suf_ptrs, v_suf_ptrs,
                                                 suf_lens, out_fused_avx2_bf16.data(), out_fused_avx2_fp32.data(),
                                                 &pool, /*allow_avx2=*/true));

        CHECK(MaxAbsDiff(out_base_fp32, out_fused_scalar_fp32) < 1e-6F);
        CHECK(MaxAbsDiff(out_base_fp32, out_fused_avx2_fp32) < 1e-5F);
        CHECK(out_base_bf16 == out_fused_scalar_bf16);

        const std::size_t bytes_base = ComputeUncoalescedKvBytesBf16(geom, suf_lens);
        const std::size_t bytes_fused = ComputeFusedKvBytesBf16(geom, suf_lens);
        if (n_agents == 1u) {
            CHECK(bytes_base == bytes_fused);
        } else {
            CHECK(bytes_fused < bytes_base);
        }
    }
}

TEST_CASE("llamacpp shared-prefix gqa: adversarial boundaries shared_len=0 suffix_len=0 unaligned tiles and GQA ratios") {
    // 1. Fail-closed invalid inputs
    {
        SharedPrefixGqaGeometry bad;
        bad.num_agents = 2;
        bad.num_q_heads = 7;   // not divisible by 4
        bad.num_kv_heads = 4;
        bad.head_dim = 128;
        bad.shared_len = 64;
        std::vector<std::uint16_t> dummy(2 * 7 * 128, 0);
        std::vector<const std::uint16_t*> null_ptrs(2, nullptr);
        std::vector<std::size_t> zero_suf(2, 0u);
        CHECK_FALSE(ExecuteSharedPrefixGqaDecodeBf16(bad, dummy.data(), dummy.data(), dummy.data(), null_ptrs,
                                                     null_ptrs, zero_suf, dummy.data()));

        bad.num_q_heads = 8;
        bad.shared_len = 0;  // 0 shared AND 0 suffix -> invalid empty attention span
        CHECK_FALSE(ExecuteSharedPrefixGqaDecodeBf16(bad, dummy.data(), nullptr, nullptr, null_ptrs, null_ptrs,
                                                     zero_suf, dummy.data()));
    }

    // 2. Pure suffix (`shared_len == 0`) & pure shared (`suffix_len == 0`) & mixed heterogeneous suffixes + unaligned dim
    struct BoundaryCase {
        std::size_t n_agents;
        std::size_t h_q;
        std::size_t h_kv;
        std::size_t dim;
        std::size_t shared_len;
        std::size_t tile_tokens;
        std::vector<std::size_t> suf_lens;
    };

    const std::vector<BoundaryCase> cases = {
        {3, 8, 4, 44, 0, 32, {1, 37, 129}},              // shared_len=0, M=6, unaligned dim=44 (AVX2 tail)
        {5, 4, 4, 64, 257, 64, {0, 0, 0, 0, 0}},         // MHA (G=1, M=5), suffix_len=0, tile boundary 256+1
        {4, 16, 1, 128, 513, 128, {0, 1, 63, 259}},      // MQA (G=16), mixed zero/odd/multi-tile suffixes
        {3, 6, 2, 96, 17, 16, {19, 0, 41}},              // G=3, M=9 (4+4+1 query tail), small prime lengths
    };

    for (std::size_t ci = 0; ci < cases.size(); ++ci) {
        const auto& tc = cases[ci];
        SharedPrefixGqaGeometry geom{tc.n_agents, tc.h_q, tc.h_kv, tc.dim, tc.shared_len, tc.tile_tokens};
        const auto q = MakeRandomBf16(tc.n_agents * tc.h_q * tc.dim, static_cast<std::uint32_t>(500 + ci));
        const auto k_sh = MakeRandomBf16(std::max<std::size_t>(1u, tc.h_kv * tc.shared_len * tc.dim),
                                         static_cast<std::uint32_t>(600 + ci));
        const auto v_sh = MakeRandomBf16(std::max<std::size_t>(1u, tc.h_kv * tc.shared_len * tc.dim),
                                         static_cast<std::uint32_t>(700 + ci));

        std::vector<std::vector<std::uint16_t>> ks(tc.n_agents);
        std::vector<std::vector<std::uint16_t>> vs(tc.n_agents);
        std::vector<const std::uint16_t*> kp(tc.n_agents, nullptr);
        std::vector<const std::uint16_t*> vp(tc.n_agents, nullptr);
        for (std::size_t i = 0; i < tc.n_agents; ++i) {
            if (tc.suf_lens[i] > 0u) {
                ks[i] = MakeRandomBf16(tc.h_kv * tc.suf_lens[i] * tc.dim,
                                       static_cast<std::uint32_t>(800 + ci * 16 + i));
                vs[i] = MakeRandomBf16(tc.h_kv * tc.suf_lens[i] * tc.dim,
                                       static_cast<std::uint32_t>(900 + ci * 16 + i));
                kp[i] = ks[i].data();
                vp[i] = vs[i].data();
            }
        }

        const std::size_t out_n = tc.n_agents * tc.h_q * tc.dim;
        std::vector<float> ref_f(out_n, 0.0F);
        std::vector<float> fus_f(out_n, 0.0F);
        REQUIRE(ExecuteUncoalescedGqaDecodeBf16(geom, q.data(), tc.shared_len > 0u ? k_sh.data() : nullptr,
                                                tc.shared_len > 0u ? v_sh.data() : nullptr, kp, vp, tc.suf_lens,
                                                /*out_bf16=*/nullptr, ref_f.data()));
        REQUIRE(ExecuteSharedPrefixGqaDecodeBf16(geom, q.data(), tc.shared_len > 0u ? k_sh.data() : nullptr,
                                                 tc.shared_len > 0u ? v_sh.data() : nullptr, kp, vp, tc.suf_lens,
                                                 /*out_bf16=*/nullptr, fus_f.data()));
        CHECK(MaxAbsDiff(ref_f, fus_f) < 1e-5F);
    }
}

TEST_CASE("llamacpp shared-prefix gqa: FWHT-32 orthogonality and KVarN-Q8_0 outlier suppression vs plain Q8_0") {
    // 1. Verify normalized FWHT-32 involution (H * H = I) and inner-product invariance
    {
        std::mt19937 rng(424242);
        std::normal_distribution<float> dist(0.0F, 2.5F);
        std::vector<float> x(128);
        std::vector<float> y(128);
        for (std::size_t i = 0; i < 128; ++i) {
            x[i] = dist(rng);
            y[i] = dist(rng);
        }
        double dot_orig = 0.0;
        for (std::size_t i = 0; i < 128; ++i) dot_orig += static_cast<double>(x[i]) * static_cast<double>(y[i]);

        std::vector<float> hx = x;
        std::vector<float> hy = y;
        ApplyNormalizedFwht32InPlace(hx.data(), 128);
        ApplyNormalizedFwht32InPlace(hy.data(), 128);

        double dot_rot = 0.0;
        for (std::size_t i = 0; i < 128; ++i) dot_rot += static_cast<double>(hx[i]) * static_cast<double>(hy[i]);
        CHECK(std::fabs(dot_orig - dot_rot) < 1e-4);

        ApplyNormalizedFwht32InPlace(hx.data(), 128);
        CHECK(MaxAbsDiff(x, hx) < 1e-5F);
    }

    // 2. Realistic RoPE / attention-sink channel outliers: verify KVarN-Q8_0 crushes quantization error vs plain Q8_0
    SharedPrefixGqaGeometry geom;
    geom.num_agents = 8;
    geom.num_q_heads = 16;
    geom.num_kv_heads = 4;
    geom.head_dim = 128;
    geom.shared_len = 512;
    geom.tile_tokens = 128;

    auto q = MakeRandomBf16(geom.num_agents * geom.num_q_heads * geom.head_dim, 1101u, 0.5F);
    auto k_sh = MakeRandomBf16(geom.num_kv_heads * geom.shared_len * geom.head_dim, 1102u, 0.35F);
    auto v_sh = MakeRandomBf16(geom.num_kv_heads * geom.shared_len * geom.head_dim, 1103u, 0.35F);

    // Inject strong massive-activation outlier channels (channels 0 and 64 at +-16.0)
    for (std::size_t h = 0; h < geom.num_kv_heads; ++h) {
        for (std::size_t t = 0; t < geom.shared_len; ++t) {
            const float sign = ((t + h) % 2u == 0u) ? 1.0F : -1.0F;
            k_sh[(h * geom.shared_len + t) * geom.head_dim + 0u] = Fp32ToBf16Rne(16.0F * sign);
            k_sh[(h * geom.shared_len + t) * geom.head_dim + 64u] = Fp32ToBf16Rne(-14.0F * sign);
            v_sh[(h * geom.shared_len + t) * geom.head_dim + 3u] = Fp32ToBf16Rne(15.0F * sign);
            v_sh[(h * geom.shared_len + t) * geom.head_dim + 97u] = Fp32ToBf16Rne(-12.5F * sign);
        }
    }

    std::vector<std::size_t> suf_lens(geom.num_agents, 32u);
    std::vector<std::vector<std::uint16_t>> ks(geom.num_agents);
    std::vector<std::vector<std::uint16_t>> vs(geom.num_agents);
    std::vector<const std::uint16_t*> kp(geom.num_agents);
    std::vector<const std::uint16_t*> vp(geom.num_agents);
    for (std::size_t i = 0; i < geom.num_agents; ++i) {
        ks[i] = MakeRandomBf16(geom.num_kv_heads * suf_lens[i] * geom.head_dim, static_cast<std::uint32_t>(1200 + i));
        vs[i] = MakeRandomBf16(geom.num_kv_heads * suf_lens[i] * geom.head_dim, static_cast<std::uint32_t>(1300 + i));
        kp[i] = ks[i].data();
        vp[i] = vs[i].data();
    }

    const std::size_t num_blocks = geom.num_kv_heads * geom.shared_len * (geom.head_dim / 32u);
    std::vector<SharedKvBlockQ8_0> k_q8_plain(num_blocks);
    std::vector<SharedKvBlockQ8_0> v_q8_plain(num_blocks);
    std::vector<SharedKvBlockQ8_0> k_q8_kvarn(num_blocks);
    std::vector<SharedKvBlockQ8_0> v_q8_kvarn(num_blocks);

    QuantizeSharedKvBf16ToQ8_0(k_sh.data(), geom.num_kv_heads, geom.shared_len, geom.head_dim, k_q8_plain.data(),
                               /*apply_hadamard32=*/false);
    QuantizeSharedKvBf16ToQ8_0(v_sh.data(), geom.num_kv_heads, geom.shared_len, geom.head_dim, v_q8_plain.data(),
                               /*apply_hadamard32=*/false);
    QuantizeSharedKvBf16ToQ8_0(k_sh.data(), geom.num_kv_heads, geom.shared_len, geom.head_dim, k_q8_kvarn.data(),
                               /*apply_hadamard32=*/true);
    QuantizeSharedKvBf16ToQ8_0(v_sh.data(), geom.num_kv_heads, geom.shared_len, geom.head_dim, v_q8_kvarn.data(),
                               /*apply_hadamard32=*/true);

    const std::size_t out_n = geom.num_agents * geom.num_q_heads * geom.head_dim;
    std::vector<float> out_bf16_ref(out_n);
    std::vector<float> out_q8_plain(out_n);
    std::vector<float> out_q8_kvarn_avx2(out_n);
    std::vector<float> out_q8_kvarn_scalar(out_n);

    REQUIRE(ExecuteSharedPrefixGqaDecodeBf16(geom, q.data(), k_sh.data(), v_sh.data(), kp, vp, suf_lens,
                                             nullptr, out_bf16_ref.data()));
    REQUIRE(ExecuteSharedPrefixGqaDecodeQ8_0(geom, q.data(), k_q8_plain.data(), v_q8_plain.data(), kp, vp, suf_lens,
                                             nullptr, out_q8_plain.data(), /*hadamard32_rotated=*/false));
    REQUIRE(ExecuteSharedPrefixGqaDecodeQ8_0(geom, q.data(), k_q8_kvarn.data(), v_q8_kvarn.data(), kp, vp, suf_lens,
                                             nullptr, out_q8_kvarn_avx2.data(), /*hadamard32_rotated=*/true,
                                             /*pool=*/nullptr, /*allow_avx2=*/true));
    REQUIRE(ExecuteSharedPrefixGqaDecodeQ8_0(geom, q.data(), k_q8_kvarn.data(), v_q8_kvarn.data(), kp, vp, suf_lens,
                                             nullptr, out_q8_kvarn_scalar.data(), /*hadamard32_rotated=*/true,
                                             /*pool=*/nullptr, /*allow_avx2=*/false));

    CHECK(MaxAbsDiff(out_q8_kvarn_avx2, out_q8_kvarn_scalar) < 1e-5F);

    const double rmse_plain = Rmse(out_bf16_ref, out_q8_plain);
    const double rmse_kvarn = Rmse(out_bf16_ref, out_q8_kvarn_avx2);
    const double cos_kvarn = CosineSimilarity(out_bf16_ref, out_q8_kvarn_avx2);

    CHECK(rmse_kvarn * 2.5 < rmse_plain);
    CHECK(cos_kvarn > 0.9998);
}

TEST_CASE("llamacpp shared-prefix gqa: SharedPrefixDecodePlanner pairs with PrefixCoalescer and backend telemetry") {
    PrefixCoalescerConfig pre_cfg;
    pre_cfg.enabled = true;
    pre_cfg.architecture = sonder::inference::ModelArchitecture::attention_only;
    pre_cfg.min_coalesce_prefix_tokens = 64;
    pre_cfg.max_followers_per_producer = 8;
    PrefixCoalescer pre(pre_cfg);

    SharedPrefixDecodePlannerConfig dec_cfg;
    dec_cfg.enabled = true;
    dec_cfg.architecture = sonder::inference::ModelArchitecture::attention_only;
    dec_cfg.min_shared_prefix_tokens = 64;
    dec_cfg.kv_bytes_per_token = 40960u;  // 20L x 4 KV heads x 128D x 2 (K+V) x 2B BF16 = 40 KiB/tok
    SharedPrefixDecodePlanner dec(dec_cfg);

    // 4 agents in family A sharing 512-token ctx_pack + 2 agents in family B sharing 256-token prompt + 1 independent
    const auto p0 = MakeTokenSeq(512, 1000, 32, 9000);
    const auto p1 = MakeTokenSeq(512, 1000, 48, 9100);
    const auto p2 = MakeTokenSeq(512, 1000, 16, 9200);
    const auto p3 = MakeTokenSeq(512, 1000, 64, 9300);
    const auto b0 = MakeTokenSeq(256, 5000, 20, 9400);
    const auto b1 = MakeTokenSeq(256, 5000, 24, 9500);
    const auto solo = MakeTokenSeq(32, 8000, 40, 9600);

    // Cold admission through PrefixCoalescer -> producer publishes -> followers clone and transition to decode
    CHECK(pre.OnAdmit(0, p0, 0, 0).role == CoalesceRole::kIndependent);
    CHECK(pre.OnAdmit(2, p1, 0, 1).role == CoalesceRole::kHeldFollower);
    CHECK(pre.OnAdmit(5, p2, 0, 2).role == CoalesceRole::kHeldFollower);
    CHECK(pre.OnAdmit(7, p3, 0, 3).role == CoalesceRole::kHeldFollower);
    const auto rel = pre.OnProducerProgress(0, p0.size());
    CHECK(rel.size() == 3u);

    // Interleaved decode items + 1 concurrent prefill item (slot 11)
    std::vector<PlannedBatchItem> items = {
        PlannedBatchItem{0, 0, false, 0, 1, static_cast<std::int64_t>(p0.size()), true},
        PlannedBatchItem{1, 1, false, 0, 1, static_cast<std::int64_t>(b0.size()), true},
        PlannedBatchItem{2, 2, false, 0, 1, static_cast<std::int64_t>(p1.size()), true},
        PlannedBatchItem{3, 3, false, 0, 1, static_cast<std::int64_t>(solo.size()), true},
        PlannedBatchItem{4, 4, false, 0, 1, static_cast<std::int64_t>(b1.size()), true},
        PlannedBatchItem{5, 5, false, 0, 1, static_cast<std::int64_t>(p2.size()), true},
        PlannedBatchItem{7, 7, false, 0, 1, static_cast<std::int64_t>(p3.size()), true},
        PlannedBatchItem{11, 11, true, 0, 128, 0, false},
    };
    const std::vector<DecodeSlotPrefixView> views = {
        {0, p0, p0.size()},
        {1, b0, b0.size()},
        {2, p1, p1.size()},
        {3, solo, solo.size()},
        {4, b1, b1.size()},
        {5, p2, p2.size()},
        {7, p3, p3.size()},
    };

    const SharedPrefixDecodeStepPlan step = dec.PlanStep(views, items);
    CHECK(step.fused_groups == 2u);
    CHECK(step.fused_agents == 6u);
    // Family A saves 3 * 512 = 1536 KV reads, Family B saves 1 * 256 = 256 KV reads -> 1792 total saved!
    CHECK(step.kv_token_reads_saved == (3u * 512u + 1u * 256u));

    // Verify Family A slots {0, 2, 5, 7} and Family B slots {1, 4} are packed contiguously, prefill slot 11 preserved at tail
    REQUIRE(items.size() == 8u);
    CHECK(items[0].slot_index == 0u);
    CHECK(items[1].slot_index == 2u);
    CHECK(items[2].slot_index == 5u);
    CHECK(items[3].slot_index == 7u);
    CHECK(items[4].slot_index == 1u);
    CHECK(items[5].slot_index == 4u);
    CHECK(items[6].slot_index == 3u);
    CHECK(items[7].is_prefill);
    CHECK(items[7].slot_index == 11u);

    dec.CommitStep(step, /*kernel_executed=*/false);
    const SharedPrefixDecodeStats st = dec.stats();
    CHECK(st.fused_decode_steps == 1u);
    CHECK(st.fused_decode_groups == 2u);
    CHECK(st.active_coalesced_agents == 6u);
    CHECK(st.peak_coalesced_agents == 6u);
    CHECK(st.cumulative_coalesced_agent_steps == 6u);
    CHECK(st.kv_token_reads_saved == 1792u);
    CHECK(st.executed_kv_token_reads_saved == 0u);
    CHECK(st.planned_saved_kv_bytes == 1792u * 40960u);
    CHECK(st.executed_saved_kv_bytes == 0u);

    // Second step with only 2 coalesced agents (Family B) executed through fused kernel:
    // `active_coalesced_agents` must reflect instantaneous 2 (not cumulative 8!), while
    // `cumulative_coalesced_agent_steps` accumulates to 8 and `executed_saved_kv_bytes` increments.
    {
        std::vector<PlannedBatchItem> step2_items = {
            PlannedBatchItem{1, 1, false, 0, 1, static_cast<std::int64_t>(b0.size()), true},
            PlannedBatchItem{4, 4, false, 0, 1, static_cast<std::int64_t>(b1.size()), true},
        };
        const std::vector<DecodeSlotPrefixView> step2_views = {
            {1, b0, b0.size()},
            {4, b1, b1.size()},
        };
        const SharedPrefixDecodeStepPlan step2 = dec.PlanStep(step2_views, step2_items);
        REQUIRE(step2.fused_groups == 1u);
        REQUIRE(step2.fused_agents == 2u);
        REQUIRE(step2.kv_token_reads_saved == 256u);
        dec.CommitStep(step2, /*kernel_executed=*/true);
        const SharedPrefixDecodeStats st2 = dec.stats();
        CHECK(st2.fused_decode_steps == 2u);
        CHECK(st2.active_coalesced_agents == 2u);
        CHECK(st2.peak_coalesced_agents == 6u);
        CHECK(st2.cumulative_coalesced_agent_steps == 8u);
        CHECK(st2.kv_token_reads_saved == 2048u);
        CHECK(st2.executed_kv_token_reads_saved == 256u);
        CHECK(st2.planned_saved_kv_bytes == 2048u * 40960u);
        CHECK(st2.executed_saved_kv_bytes == 256u * 40960u);

        dec.ClearActiveStep();
        CHECK(dec.stats().active_coalesced_agents == 0u);
        CHECK(dec.stats().peak_coalesced_agents == 6u);
        CHECK(dec.stats().cumulative_coalesced_agent_steps == 8u);
    }

    // Hybrid and recurrent models without checkpoint bypass cleanly
    SharedPrefixDecodePlannerConfig hyb_cfg = dec_cfg;
    hyb_cfg.architecture = sonder::inference::ModelArchitecture::hybrid;
    hyb_cfg.has_valid_checkpoint = false;
    SharedPrefixDecodePlanner hyb_dec(hyb_cfg);
    CHECK_FALSE(hyb_dec.IsEnabled());
    CHECK(hyb_dec.PlanStep(views, items).fused_groups == 0u);

    // Backend zero-init check
    LlamaCppBackend be;
    const SharedPrefixDecodeStats init_be = be.GetSharedPrefixDecodeStats();
    CHECK(init_be.fused_decode_steps == 0u);
    CHECK(init_be.fused_decode_groups == 0u);
    CHECK(init_be.active_coalesced_agents == 0u);
    CHECK(init_be.peak_coalesced_agents == 0u);
    CHECK(init_be.cumulative_coalesced_agent_steps == 0u);
    CHECK(init_be.kv_token_reads_saved == 0u);
    CHECK(init_be.executed_kv_token_reads_saved == 0u);
    CHECK(init_be.planned_saved_kv_bytes == 0u);
    CHECK(init_be.executed_saved_kv_bytes == 0u);

    // Physical unified-KV lineage enforcement: disjoint cold cells with identical tokens must NOT claim savings,
    // while `llama_memory_seq_cp`-linked siblings cap `shared_prefix_len` to `physical_shared_kv_len`.
    {
        std::vector<PlannedBatchItem> phys_items = {
            PlannedBatchItem{0, 0, false, 0, 1, static_cast<std::int64_t>(p0.size()), true},
            PlannedBatchItem{2, 2, false, 0, 1, static_cast<std::int64_t>(p1.size()), true},
            PlannedBatchItem{5, 5, false, 0, 1, static_cast<std::int64_t>(p2.size()), true},
        };
        const std::vector<DecodeSlotPrefixView> disjoint_views = {
            {0, p0, p0.size(), /*require_physical_kv_sharing=*/true, /*physical_kv_lineage=*/0u, 0u},
            {2, p1, p1.size(), /*require_physical_kv_sharing=*/true, /*physical_kv_lineage=*/0u, 0u},
            {5, p2, p2.size(), /*require_physical_kv_sharing=*/true, /*physical_kv_lineage=*/99u, 512u},
        };
        const auto disjoint_plan = dec.PlanStep(disjoint_views, phys_items);
        CHECK(disjoint_plan.fused_groups == 0u);
        CHECK(disjoint_plan.kv_token_reads_saved == 0u);

        const std::vector<DecodeSlotPrefixView> linked_views = {
            {0, p0, p0.size(), /*require_physical_kv_sharing=*/true, /*physical_kv_lineage=*/7u, 384u},
            {2, p1, p1.size(), /*require_physical_kv_sharing=*/true, /*physical_kv_lineage=*/7u, 384u},
            {5, p2, p2.size(), /*require_physical_kv_sharing=*/true, /*physical_kv_lineage=*/8u, 512u},
        };
        const auto linked_plan = dec.PlanStep(linked_views, phys_items);
        CHECK(linked_plan.fused_groups == 1u);
        CHECK(linked_plan.fused_agents == 2u);
        CHECK(linked_plan.kv_token_reads_saved == 384u);
    }
}

TEST_CASE("llamacpp shared-prefix gqa: extreme >110 logit jump FP32 underflow NaN -inf overflow and threadpool safety") {
    // 1. Sharp >110.0F prefix-to-suffix logit jump (`exp(m_old - m_new) == 0.0F` in FP32) vs FP64 textbook softmax!
    // Exercises 8-query AVX2 microkernel (`M = 12 = 8 + 4`), 4-query AVX2 (`G = 4`), 1-query tail, and scalar!
    {
        SharedPrefixGqaGeometry geom;
        geom.num_agents = 3;
        geom.num_q_heads = 5;   // G = 5 -> M = 15 (8-query AVX2 + 4-query AVX2 + 3 single-query tails)
        geom.num_kv_heads = 1;
        geom.head_dim = 64;
        geom.shared_len = 48;   // 3 tiles of 16 tokens
        geom.tile_tokens = 16;

        // Query components all +4.0F (`scale = 1/8`).
        // Prefix keys: tile 0 at -1.5F (score = 64 * 4 * -1.5 / 8 = -48.0F, V = +77.0F),
        //              tile 1..2 at -2.0F (score = -64.0F, V = +99.0F).
        // Suffix key:  +2.5F (score = 64 * 4 * +2.5 / 8 = +80.0F -> jump = +128.0F > 88.73F, V = -3.25F).
        // Textbook FP64 softmax puts `exp(-128) ~ 2.6e-56` on prefix -> exact output MUST be `-3.25F`
        // (whereas skipping `o_acc` zeroing on `a == 0.0F` corrupts output to `+77.0F - 3.25F = +73.75F`!).
        std::vector<std::uint16_t> q(geom.num_agents * geom.num_q_heads * geom.head_dim, Fp32ToBf16Rne(4.0F));
        std::vector<std::uint16_t> k_sh(geom.shared_len * geom.head_dim);
        std::vector<std::uint16_t> v_sh(geom.shared_len * geom.head_dim);
        for (std::size_t t = 0; t < geom.shared_len; ++t) {
            const float kv = (t < 16u) ? -1.5F : -2.0F;
            const float vv = (t < 16u) ? 77.0F : 99.0F;
            for (std::size_t d = 0; d < geom.head_dim; ++d) {
                k_sh[t * geom.head_dim + d] = Fp32ToBf16Rne(kv);
                v_sh[t * geom.head_dim + d] = Fp32ToBf16Rne(vv);
            }
        }

        std::vector<std::size_t> suf_lens(geom.num_agents, 4u);
        std::vector<std::uint16_t> k_suf_one(4u * geom.head_dim, Fp32ToBf16Rne(-2.0F));
        std::vector<std::uint16_t> v_suf_one(4u * geom.head_dim, Fp32ToBf16Rne(55.0F));
        // Token 2 of suffix has the +80.0F dominant peak with V = -3.25F
        for (std::size_t d = 0; d < geom.head_dim; ++d) {
            k_suf_one[2u * geom.head_dim + d] = Fp32ToBf16Rne(2.5F);
            v_suf_one[2u * geom.head_dim + d] = Fp32ToBf16Rne(-3.25F);
        }
        std::vector<const std::uint16_t*> kp(geom.num_agents, k_suf_one.data());
        std::vector<const std::uint16_t*> vp(geom.num_agents, v_suf_one.data());

        // Compute textbook FP64 softmax reference across full 52 tokens
        const double scale64 = 1.0 / std::sqrt(static_cast<double>(geom.head_dim));
        std::vector<double> scores64(geom.shared_len + 4u);
        for (std::size_t t = 0; t < geom.shared_len; ++t) {
            double s = 0.0;
            for (std::size_t d = 0; d < geom.head_dim; ++d) {
                s += 4.0 * static_cast<double>(Bf16ToFp32(k_sh[t * geom.head_dim + d]));
            }
            scores64[t] = s * scale64;
        }
        for (std::size_t t = 0; t < 4u; ++t) {
            double s = 0.0;
            for (std::size_t d = 0; d < geom.head_dim; ++d) {
                s += 4.0 * static_cast<double>(Bf16ToFp32(k_suf_one[t * geom.head_dim + d]));
            }
            scores64[geom.shared_len + t] = s * scale64;
        }
        const double max64 = *std::max_element(scores64.begin(), scores64.end());
        double sum64 = 0.0;
        double out_d0_64 = 0.0;
        for (std::size_t t = 0; t < scores64.size(); ++t) {
            const double w = std::exp(scores64[t] - max64);
            sum64 += w;
            const double vv = (t < geom.shared_len)
                                  ? static_cast<double>(Bf16ToFp32(v_sh[t * geom.head_dim]))
                                  : static_cast<double>(Bf16ToFp32(v_suf_one[(t - geom.shared_len) * geom.head_dim]));
            out_d0_64 += w * vv;
        }
        const float expected_val = static_cast<float>(out_d0_64 / sum64);
        CHECK(std::fabs(expected_val - (-3.25F)) < 1e-6F);

        const std::size_t out_n = geom.num_agents * geom.num_q_heads * geom.head_dim;
        std::vector<float> out_avx2(out_n, 0.0F);
        std::vector<float> out_scalar(out_n, 0.0F);
        REQUIRE(ExecuteSharedPrefixGqaDecodeBf16(geom, q.data(), k_sh.data(), v_sh.data(), kp, vp, suf_lens,
                                                 nullptr, out_avx2.data(), nullptr, /*allow_avx2=*/true));
        REQUIRE(ExecuteSharedPrefixGqaDecodeBf16(geom, q.data(), k_sh.data(), v_sh.data(), kp, vp, suf_lens,
                                                 nullptr, out_scalar.data(), nullptr, /*allow_avx2=*/false));
        for (std::size_t i = 0; i < out_n; ++i) {
            CHECK(std::fabs(out_avx2[i] - expected_val) < 1e-5F);
            CHECK(std::fabs(out_scalar[i] - expected_val) < 1e-5F);
        }

        // Verify Q8_0 shared prefix under the same >110 logit jump as well
        std::vector<SharedKvBlockQ8_0> k_q8(geom.shared_len * (geom.head_dim / 32u));
        std::vector<SharedKvBlockQ8_0> v_q8(geom.shared_len * (geom.head_dim / 32u));
        QuantizeSharedKvBf16ToQ8_0(k_sh.data(), 1u, geom.shared_len, geom.head_dim, k_q8.data(), false);
        QuantizeSharedKvBf16ToQ8_0(v_sh.data(), 1u, geom.shared_len, geom.head_dim, v_q8.data(), false);
        std::vector<float> out_q8_avx2(out_n, 0.0F);
        std::vector<float> out_q8_scalar(out_n, 0.0F);
        REQUIRE(ExecuteSharedPrefixGqaDecodeQ8_0(geom, q.data(), k_q8.data(), v_q8.data(), kp, vp, suf_lens,
                                                 nullptr, out_q8_avx2.data(), false, nullptr, /*allow_avx2=*/true));
        REQUIRE(ExecuteSharedPrefixGqaDecodeQ8_0(geom, q.data(), k_q8.data(), v_q8.data(), kp, vp, suf_lens,
                                                 nullptr, out_q8_scalar.data(), false, nullptr, /*allow_avx2=*/false));
        for (std::size_t i = 0; i < out_n; ++i) {
            CHECK(std::fabs(out_q8_avx2[i] - expected_val) < 1e-5F);
            CHECK(std::fabs(out_q8_scalar[i] - expected_val) < 1e-5F);
        }
    }

    // 2. NaN propagation parity between AVX2 (`allow_avx2=true`) and Scalar (`allow_avx2=false`) + Q8_0 NaN safety
    {
        SharedPrefixGqaGeometry geom{2u, 8u, 1u, 32u, 20u, 16u};  // M = 16 -> exercises 8-query AVX2 microkernel
        auto q = MakeRandomBf16(2u * 8u * 32u, 9101u);
        auto k_sh = MakeRandomBf16(20u * 32u, 9102u);
        auto v_sh = MakeRandomBf16(20u * 32u, 9103u);
        // Inject NaN into token 1 of shared K (followed by finite tokens 2..19 so sticky NaN max is exercised!)
        k_sh[1u * 32u + 0u] = Fp32ToBf16Rne(std::numeric_limits<float>::quiet_NaN());

        std::vector<std::size_t> zero_suf(2u, 0u);
        std::vector<const std::uint16_t*> null_p(2u, nullptr);
        std::vector<float> out_avx2(2u * 8u * 32u, 0.0F);
        std::vector<float> out_scalar(2u * 8u * 32u, 0.0F);
        REQUIRE(ExecuteSharedPrefixGqaDecodeBf16(geom, q.data(), k_sh.data(), v_sh.data(), null_p, null_p, zero_suf,
                                                 nullptr, out_avx2.data(), nullptr, /*allow_avx2=*/true));
        REQUIRE(ExecuteSharedPrefixGqaDecodeBf16(geom, q.data(), k_sh.data(), v_sh.data(), null_p, null_p, zero_suf,
                                                 nullptr, out_scalar.data(), nullptr, /*allow_avx2=*/false));
        for (std::size_t i = 0; i < out_avx2.size(); ++i) {
            CHECK(std::isnan(out_avx2[i]));
            CHECK(std::isnan(out_scalar[i]));
        }

        // QuantizeSharedKvBf16ToQ8_0 with NaN/Inf must not invoke UB and must propagate NaN cleanly
        std::vector<SharedKvBlockQ8_0> k_q8(20u);
        std::vector<SharedKvBlockQ8_0> v_q8(20u);
        QuantizeSharedKvBf16ToQ8_0(k_sh.data(), 1u, 20u, 32u, k_q8.data(), /*apply_hadamard32=*/true);
        QuantizeSharedKvBf16ToQ8_0(v_sh.data(), 1u, 20u, 32u, v_q8.data(), /*apply_hadamard32=*/true);
        std::fill(out_avx2.begin(), out_avx2.end(), 0.0F);
        REQUIRE(ExecuteSharedPrefixGqaDecodeQ8_0(geom, q.data(), k_q8.data(), v_q8.data(), null_p, null_p, zero_suf,
                                                 nullptr, out_avx2.data(), true, nullptr, /*allow_avx2=*/true));
        CHECK(std::isnan(out_avx2[0]));
    }

    // 3. Checked `size_t` overflow fails closed (`false` / `0u`) and `GqaDecodeThreadPool` drains throwing tasks
    {
        SharedPrefixGqaGeometry huge;
        huge.num_agents = 4;
        huge.num_q_heads = 16;
        huge.num_kv_heads = 4;
        huge.head_dim = 128;
        huge.shared_len = std::numeric_limits<std::size_t>::max() / 64u;
        std::uint16_t dummy = 0;
        std::vector<const std::uint16_t*> null_p(4u, nullptr);
        std::vector<std::size_t> s_lens(4u, 0u);
        CHECK_FALSE(ExecuteSharedPrefixGqaDecodeBf16(huge, &dummy, &dummy, &dummy, null_p, null_p, s_lens, &dummy));
        CHECK(ComputeUncoalescedKvBytesBf16(huge, s_lens) == 0u);

        GqaDecodeThreadPool pool(3);
        CHECK_THROWS(pool.ParallelFor(8u, [](std::size_t idx) {
            if (idx == 2u) throw std::runtime_error("test worker throw");
        }));
        // Pool remains healthy after draining a throwing ParallelFor
        std::atomic<std::size_t> sum{0};
        pool.ParallelFor(8u, [&](std::size_t idx) { sum.fetch_add(idx + 1u, std::memory_order_relaxed); });
        CHECK(sum.load() == 36u);
    }
}

TEST_CASE("llamacpp shared-prefix gqa: Avx2Fwht32 Avx2QuantizeBlockQ8_0 Query16 microkernel and lineage reset") {
    // 1. Bit-accurate 4-YMM `Avx2Fwht32InPlace` vs scalar (`allow_avx2=false`) across 1024 blocks + subnormals/NaN/Inf
    {
        std::mt19937 rng(20261225u);
        std::uniform_real_distribution<float> dist(-32.0F, 32.0F);
        constexpr std::size_t kVecs = 256u;
        constexpr std::size_t kDim = 128u;  // 4 blocks of 32 = 1024 blocks total
        std::vector<float> x_avx2(kVecs * kDim);
        for (float& v : x_avx2) {
            v = dist(rng);
        }
        // Inject subnormals and extreme finite dynamic range into block 0
        x_avx2[0] = std::numeric_limits<float>::denorm_min();
        x_avx2[1] = -std::numeric_limits<float>::denorm_min() * 17.0F;
        x_avx2[2] = 65504.0F;
        x_avx2[3] = -65504.0F;
        x_avx2[4] = -0.0F;

        std::vector<float> x_scalar = x_avx2;
        ApplyNormalizedFwht32InPlace(x_avx2.data(), x_avx2.size(), /*allow_avx2=*/true);
        ApplyNormalizedFwht32InPlace(x_scalar.data(), x_scalar.size(), /*allow_avx2=*/false);
        CHECK(MaxAbsDiff(x_avx2, x_scalar) < 1e-6F);
        for (std::size_t i = 0; i < x_avx2.size(); ++i) {
            CHECK(std::bit_cast<std::uint32_t>(x_avx2[i]) == std::bit_cast<std::uint32_t>(x_scalar[i]));
        }

        // Verify involution `H * H = I` on AVX2 FWHT-32
        std::vector<float> roundtrip = x_avx2;
        ApplyNormalizedFwht32InPlace(roundtrip.data(), roundtrip.size(), /*allow_avx2=*/true);
        // Re-create original input for round-trip check
        std::mt19937 rng2(20261225u);
        std::vector<float> orig(kVecs * kDim);
        for (float& v : orig) v = dist(rng2);
        orig[0] = std::numeric_limits<float>::denorm_min();
        orig[1] = -std::numeric_limits<float>::denorm_min() * 17.0F;
        orig[2] = 65504.0F;
        orig[3] = -65504.0F;
        orig[4] = -0.0F;
        CHECK(MaxAbsDiff(roundtrip, orig) < 1e-2F);

        // NaN and +/-Inf propagation parity
        std::vector<float> nonfin_avx2(64u, 1.25F);
        nonfin_avx2[7] = std::numeric_limits<float>::quiet_NaN();
        nonfin_avx2[35] = -std::numeric_limits<float>::infinity();
        std::vector<float> nonfin_scalar = nonfin_avx2;
        ApplyNormalizedFwht32InPlace(nonfin_avx2.data(), nonfin_avx2.size(), /*allow_avx2=*/true);
        ApplyNormalizedFwht32InPlace(nonfin_scalar.data(), nonfin_scalar.size(), /*allow_avx2=*/false);
        for (std::size_t j = 0; j < 32u; ++j) {
            CHECK(std::isnan(nonfin_avx2[j]));
            CHECK(std::isnan(nonfin_scalar[j]));
        }
        for (std::size_t j = 32u; j < 64u; ++j) {
            CHECK(std::isinf(nonfin_avx2[j]));
            CHECK(nonfin_avx2[j] == nonfin_scalar[j]);
        }
    }

    // 2. `Avx2QuantizeRowBf16ToQ8_0` exact block parity vs scalar (`allow_avx2=false`) + NaN/Inf/subnormal safety
    {
        constexpr std::size_t kHkv = 2u;
        constexpr std::size_t kLen = 128u;
        constexpr std::size_t kDim = 128u;
        auto src = MakeRandomBf16(kHkv * kLen * kDim, 8801u);

        // Edge blocks: all-zero, BF16 subnormal (`scale_eff` tiny -> `1/scale_eff` overflows FP32),
        // exact half-way rounding ties, quiet NaN, +Inf, and -Inf!
        std::fill(src.begin() + 0u, src.begin() + 32u, std::uint16_t{0x0000u});
        std::fill(src.begin() + 32u, src.begin() + 64u, std::uint16_t{0x0001u});  // tiny BF16 subnormal
        src[33u] = std::uint16_t{0x8001u};                                        // negative BF16 subnormal
        src[34u] = std::uint16_t{0x0000u};                                        // zero * (+Inf inv_scale)
        src[64u + 5u] = Fp32ToBf16Rne(std::numeric_limits<float>::quiet_NaN());
        src[96u + 19u] = Fp32ToBf16Rne(std::numeric_limits<float>::infinity());
        src[128u + 31u] = Fp32ToBf16Rne(-std::numeric_limits<float>::infinity());

        const std::size_t n_blocks = kHkv * kLen * (kDim / 32u);
        for (const bool had : {false, true}) {
            std::vector<SharedKvBlockQ8_0> q_avx2(n_blocks);
            std::vector<SharedKvBlockQ8_0> q_scalar(n_blocks);
            QuantizeSharedKvBf16ToQ8_0(src.data(), kHkv, kLen, kDim, q_avx2.data(), had, /*allow_avx2=*/true);
            QuantizeSharedKvBf16ToQ8_0(src.data(), kHkv, kLen, kDim, q_scalar.data(), had, /*allow_avx2=*/false);

            for (std::size_t b = 0; b < n_blocks; ++b) {
                CHECK(q_avx2[b].d_bf16 == q_scalar[b].d_bf16);
                for (std::size_t j = 0; j < 32u; ++j) {
                    CHECK(q_avx2[b].qs[j] == q_scalar[b].qs[j]);
                }
            }
            // Verify NaN/Inf blocks poisoned `d_bf16` to NaN and zeroed `qs`
            if (!had) {
                CHECK(std::isnan(Bf16ToFp32(q_avx2[2].d_bf16)));
                CHECK(std::isnan(Bf16ToFp32(q_avx2[3].d_bf16)));
                CHECK(std::isnan(Bf16ToFp32(q_avx2[4].d_bf16)));
                for (std::size_t j = 0; j < 32u; ++j) {
                    CHECK(q_avx2[2].qs[j] == 0);
                    CHECK(q_avx2[3].qs[j] == 0);
                    CHECK(q_avx2[4].qs[j] == 0);
                }
            }
        }
    }

    // 3. `Query16Prepacked` + `Query8Prepacked` + `Batch4x2` + `1`-query tail (`M = 31 = 16 + 8 + 4 + 3`)
    //    exact parity + >110 logit jump FP32 underflow across non-multiple-of-8 `dim` (BF16) & `KVarN-Q8_0`
    {
        SharedPrefixGqaGeometry geom{1u, 31u, 1u, 128u, 77u, 32u};  // M = 31, non-multiple tile lengths (32, 32, 13)
        auto q = MakeRandomBf16(31u * 128u, 9911u);
        auto k_sh = MakeRandomBf16(77u * 128u, 9912u);
        auto v_sh = MakeRandomBf16(77u * 128u, 9913u);
        auto k_suf = MakeRandomBf16(19u * 128u, 9914u);
        auto v_suf = MakeRandomBf16(19u * 128u, 9915u);
        // Inject a sharp >115 logit jump on query 0..15 in suffix token 7 to test `Query16Prepacked` underflow zeroing
        for (std::size_t d = 0; d < 128u; ++d) {
            q[0u * 128u + d] = Fp32ToBf16Rne(4.0F);
            q[9u * 128u + d] = Fp32ToBf16Rne(4.0F);
            q[19u * 128u + d] = Fp32ToBf16Rne(4.0F);
            k_suf[7u * 128u + d] = Fp32ToBf16Rne(3.0F);
        }
        std::vector<const std::uint16_t*> kp{k_suf.data()};
        std::vector<const std::uint16_t*> vp{v_suf.data()};
        std::vector<std::size_t> sl{19u};

        std::vector<float> f_avx2(31u * 128u), f_scalar(31u * 128u);
        std::vector<std::uint16_t> b_avx2(31u * 128u), b_scalar(31u * 128u);
        REQUIRE(ExecuteSharedPrefixGqaDecodeBf16(geom, q.data(), k_sh.data(), v_sh.data(), kp, vp, sl,
                                                 b_avx2.data(), f_avx2.data(), nullptr, /*allow_avx2=*/true));
        REQUIRE(ExecuteSharedPrefixGqaDecodeBf16(geom, q.data(), k_sh.data(), v_sh.data(), kp, vp, sl,
                                                 b_scalar.data(), f_scalar.data(), nullptr, /*allow_avx2=*/false));
        CHECK(MaxAbsDiff(f_avx2, f_scalar) < 1e-4F);

        std::vector<SharedKvBlockQ8_0> k_q8(77u * 4u), v_q8(77u * 4u);
        QuantizeSharedKvBf16ToQ8_0(k_sh.data(), 1u, 77u, 128u, k_q8.data(), /*apply_hadamard32=*/true);
        QuantizeSharedKvBf16ToQ8_0(v_sh.data(), 1u, 77u, 128u, v_q8.data(), /*apply_hadamard32=*/true);
        std::vector<float> fq_avx2(31u * 128u), fq_scalar(31u * 128u);
        REQUIRE(ExecuteSharedPrefixGqaDecodeQ8_0(geom, q.data(), k_q8.data(), v_q8.data(), kp, vp, sl,
                                                 nullptr, fq_avx2.data(), true, nullptr, /*allow_avx2=*/true));
        REQUIRE(ExecuteSharedPrefixGqaDecodeQ8_0(geom, q.data(), k_q8.data(), v_q8.data(), kp, vp, sl,
                                                 nullptr, fq_scalar.data(), true, nullptr, /*allow_avx2=*/false));
        CHECK(MaxAbsDiff(fq_avx2, fq_scalar) < 1e-4F);
    }

    // 4. `SlotSharedKvLineageTable` clears touched slot (or all slots) after `exclusive_task` completion
    {
        SlotSharedKvLineageTable tbl;
        tbl.Resize(4u);
        tbl.LinkClone(0u, 1u, 256u);
        tbl.LinkClone(0u, 2u, 256u);
        CHECK(tbl.lineage(0u) != 0u);
        CHECK(tbl.lineage(0u) == tbl.lineage(1u));
        CHECK(tbl.lineage(0u) == tbl.lineage(2u));

        // Single-slot exclusive task (`capture_at_tokens` + `!reset_context`) overwrote slot 0 only;
        // slot 1 trimmed to 192 tokens, slot 2 intact at 300 tokens.
        const std::vector<std::size_t> surviving{256u, 192u, 300u, 0u};
        tbl.OnExclusiveTaskCompleted(/*touched_slot=*/0u, /*wiped_all_slots=*/false, surviving);
        CHECK(tbl.lineage(0u) == 0u);
        CHECK(tbl.shared_len(0u) == 0u);
        CHECK(tbl.lineage(1u) == tbl.lineage(2u));
        CHECK(tbl.shared_len(1u) == 192u);
        CHECK(tbl.shared_len(2u) == 256u);

        // Whole-context exclusive task (`ResetAllSlots`) clears every slot's lineage.
        tbl.OnExclusiveTaskCompleted(/*touched_slot=*/0u, /*wiped_all_slots=*/true, surviving);
        for (std::size_t s = 0; s < 4u; ++s) {
            CHECK(tbl.lineage(s) == 0u);
            CHECK(tbl.shared_len(s) == 0u);
        }
    }
}

TEST_CASE("llamacpp shared-prefix gqa: Wave-8B S2 S4 S5 S6 and Daybreak #6 hardening regressions") {
    // 1. S5a: Per-lane `_CMP_UNORD_Q` on `Q = 2^64, K = [2^63, 2^63, -2^63, -2^63]` (`scores = [+2^127, +2^127, -2^127, -2^127]`)
    //    Summing 4 or 8 lanes previously overflowed `(+2^127 + +2^127) + (-2^127 + -2^127) = +Inf + (-Inf) = NaN`.
    //    Test across `D = 1` (`scale = 1.0`), `M = 16` (`Query16Prepacked`), and `M = 8` (`Query8Prepacked` 8-tok + 4-tok loops).
    for (const std::size_t m_queries : {std::size_t{16}, std::size_t{8}, std::size_t{4}, std::size_t{1}}) {
        SharedPrefixGqaGeometry geom{1u, m_queries, 1u, /*head_dim=*/1u, /*shared_len=*/12u, /*tile_tokens=*/16u};
        const std::uint16_t q_val = Fp32ToBf16Rne(std::ldexp(1.0F, 64));
        const std::uint16_t k_pos = Fp32ToBf16Rne(std::ldexp(1.0F, 63));
        const std::uint16_t k_neg = Fp32ToBf16Rne(-std::ldexp(1.0F, 63));
        std::vector<std::uint16_t> q(m_queries, q_val);
        // 12 tokens = 8-token unrolled loop (2 positive, 6 negative) + 4-token loop (2 positive, 2 negative)
        // -> 4 tokens at `+2^127` with V = [10, 30, 50, 70] (mean = 40.0) and 8 tokens at `-2^127` with V = -999.0!
        std::vector<std::uint16_t> k_sh(12u, k_neg);
        std::vector<std::uint16_t> v_sh(12u, Fp32ToBf16Rne(-999.0F));
        k_sh[0] = k_pos; v_sh[0] = Fp32ToBf16Rne(10.0F);
        k_sh[1] = k_pos; v_sh[1] = Fp32ToBf16Rne(30.0F);
        k_sh[8] = k_pos; v_sh[8] = Fp32ToBf16Rne(50.0F);
        k_sh[9] = k_pos; v_sh[9] = Fp32ToBf16Rne(70.0F);

        std::vector<const std::uint16_t*> null_p{nullptr};
        std::vector<std::size_t> zero_s{0u};
        std::vector<float> out_avx2(m_queries, 0.0F);
        std::vector<float> out_scalar(m_queries, 0.0F);
        REQUIRE(ExecuteSharedPrefixGqaDecodeBf16(geom, q.data(), k_sh.data(), v_sh.data(), null_p, null_p, zero_s,
                                                 nullptr, out_avx2.data(), nullptr, /*allow_avx2=*/true));
        REQUIRE(ExecuteSharedPrefixGqaDecodeBf16(geom, q.data(), k_sh.data(), v_sh.data(), null_p, null_p, zero_s,
                                                 nullptr, out_scalar.data(), nullptr, /*allow_avx2=*/false));
        for (std::size_t r = 0; r < m_queries; ++r) {
            CHECK(std::isfinite(out_avx2[r]));
            CHECK(std::fabs(out_avx2[r] - 40.0F) < 1e-4F);
            CHECK(std::fabs(out_scalar[r] - 40.0F) < 1e-4F);
        }
    }

    // 2. S5b: Gradual-underflow subnormal `exp(-88)` with extreme value `V = 2^126` (`scores = [0, -88], V = [0, 2^126]`)
    //    FP64 oracle: `exp(-88) * 2^126 / (1 + exp(-88)) = 0.5150747...` (previously flushed to `0.0` at `-87.3365F`!).
    //    Test both within a single tile AND across a 2-tile rescale boundary (`m_prev = -88 -> m_new = 0`).
    {
        const double oracle64 =
            (std::exp(-88.0) * std::ldexp(1.0, 126)) / (1.0 + std::exp(-88.0));
        REQUIRE(oracle64 > 0.514);
        REQUIRE(oracle64 < 0.516);

        for (const std::size_t m_queries : {std::size_t{16}, std::size_t{8}, std::size_t{4}, std::size_t{1}}) {
            // Single-tile `[0, -88]` (`D = 1, Q = 1.0, K = [0.0, -88.0], V = [0.0, 2^126]`)
            SharedPrefixGqaGeometry geom1{1u, m_queries, 1u, 1u, 2u, 16u};
            std::vector<std::uint16_t> q(m_queries, Fp32ToBf16Rne(1.0F));
            std::vector<std::uint16_t> k1{Fp32ToBf16Rne(0.0F), Fp32ToBf16Rne(-88.0F)};
            std::vector<std::uint16_t> v1{Fp32ToBf16Rne(0.0F), Fp32ToBf16Rne(std::ldexp(1.0F, 126))};
            std::vector<const std::uint16_t*> null_p{nullptr};
            std::vector<std::size_t> zero_s{0u};
            std::vector<float> out_avx2(m_queries, 0.0F);
            REQUIRE(ExecuteSharedPrefixGqaDecodeBf16(geom1, q.data(), k1.data(), v1.data(), null_p, null_p, zero_s,
                                                     nullptr, out_avx2.data(), nullptr, /*allow_avx2=*/true));
            for (std::size_t r = 0; r < m_queries; ++r) {
                CHECK(std::fabs(static_cast<double>(out_avx2[r]) - oracle64) < 1e-4);
            }

            // Cross-tile rescale: shared prefix has `score = -88, V = 2^126`, suffix has `score = 0, V = 0`!
            SharedPrefixGqaGeometry geom2{1u, m_queries, 1u, 1u, 1u, 16u};
            std::vector<std::uint16_t> k_pre{Fp32ToBf16Rne(-88.0F)};
            std::vector<std::uint16_t> v_pre{Fp32ToBf16Rne(std::ldexp(1.0F, 126))};
            std::vector<std::uint16_t> k_suf{Fp32ToBf16Rne(0.0F)};
            std::vector<std::uint16_t> v_suf{Fp32ToBf16Rne(0.0F)};
            std::vector<const std::uint16_t*> kp{k_suf.data()};
            std::vector<const std::uint16_t*> vp{v_suf.data()};
            std::vector<std::size_t> one_s{1u};
            std::fill(out_avx2.begin(), out_avx2.end(), 0.0F);
            REQUIRE(ExecuteSharedPrefixGqaDecodeBf16(geom2, q.data(), k_pre.data(), v_pre.data(), kp, vp, one_s,
                                                     nullptr, out_avx2.data(), nullptr, /*allow_avx2=*/true));
            for (std::size_t r = 0; r < m_queries; ++r) {
                CHECK(std::fabs(static_cast<double>(out_avx2[r]) - oracle64) < 1e-4);
            }
        }
    }

    // 3. S6: `GqaDecodeThreadPool` partial constructor failure joins already-spawned workers without `std::terminate`
    {
        std::size_t spawn_attempts = 0;
        CHECK_THROWS_AS(
            GqaDecodeThreadPool(4u, [&](std::size_t worker_idx) {
                ++spawn_attempts;
                if (worker_idx == 2u) {
                    throw std::runtime_error("simulated worker spawn failure");
                }
            }),
            std::runtime_error);
        CHECK(spawn_attempts == 3u);
    }

    // 4. S4 + S5c: `SlotSharedKvLineageTable::LinkClone` conservative common-ancestor `min` bound + `Resize(0)` reset
    {
        SlotSharedKvLineageTable tbl;
        tbl.Resize(4u);
        tbl.LinkClone(0u, 1u, 256u);
        REQUIRE(tbl.lineage(0u) != 0u);
        CHECK(tbl.lineage(0u) == tbl.lineage(1u));
        CHECK(tbl.shared_len(0u) == 256u);
        CHECK(tbl.shared_len(1u) == 256u);

        // Slot 0 decodes 64 private tokens (to 320) and clones `[0, 320)` to slot 2 while slot 1 still shares `[0, 256)`:
        // neither slot 0 nor slot 2 may report > 256 shared physical tokens across that lineage!
        tbl.LinkClone(0u, 2u, 320u);
        CHECK(tbl.lineage(2u) == tbl.lineage(0u));
        CHECK(tbl.shared_len(0u) == 256u);
        CHECK(tbl.shared_len(1u) == 256u);
        CHECK(tbl.shared_len(2u) == 256u);

        // Once peers 1 and 2 are invalidated, slot 0 is the sole survivor -> next clone mints fresh 400-token lineage.
        tbl.ClearSlot(1u);
        tbl.ClearSlot(2u);
        tbl.LinkClone(0u, 3u, 400u);
        CHECK(tbl.lineage(0u) == tbl.lineage(3u));
        CHECK(tbl.shared_len(0u) == 400u);
        CHECK(tbl.shared_len(3u) == 400u);

        tbl.Resize(0u);
        CHECK(tbl.size() == 0u);
        CHECK(tbl.lineage(0u) == 0u);
    }

    // 5. S2: `RecoverBatchStepFromKvFull` retries decode-only (after idle eviction) BEFORE preempting active slots
    {
        PlannedBatchStep mixed;
        mixed.items = {
            PlannedBatchItem{0u, 0, /*is_prefill=*/true, 0u, 128, 0, false},
            PlannedBatchItem{1u, 1, /*is_prefill=*/false, 0u, 1, 512, true},
            PlannedBatchItem{2u, 2, /*is_prefill=*/false, 0u, 1, 512, true},
        };
        mixed.total_tokens = 130;
        mixed.total_outputs = 2;
        mixed.prefill_slots = 1;
        mixed.decode_slots = 2;

        std::vector<std::string> trace;
        int idle_left = 1;
        std::size_t preemptions = 0;
        PlannedBatchStep plan = mixed;
        const std::int32_t rc = RecoverBatchStepFromKvFull(
            /*rc=*/1, plan,
            [&]() -> bool {
                if (idle_left > 0) {
                    --idle_left;
                    trace.emplace_back("evict_idle");
                    return true;
                }
                return false;
            },
            [&](PlannedBatchStep& step, bool mutated) -> std::int32_t {
                if (!mutated) {
                    trace.emplace_back("retry_mixed");
                    return 1;  // still full with 128-token prefill chunk
                }
                if (step.prefill_slots == 0 && step.decode_slots == 2) {
                    trace.emplace_back("retry_decode_only");
                    return 0;  // 2 decode tokens fit without preempting anyone!
                }
                trace.emplace_back("retry_after_preempt");
                return 0;
            },
            [&](std::size_t& out_victim) -> bool {
                ++preemptions;
                trace.emplace_back("preempt_active");
                out_victim = 0u;
                return true;
            });
        CHECK(rc == 0);
        CHECK(preemptions == 0u);
        REQUIRE(trace.size() == 3u);
        CHECK(trace[0] == "evict_idle");
        CHECK(trace[1] == "retry_mixed");
        CHECK(trace[2] == "retry_decode_only");
        CHECK(plan.prefill_slots == 0u);
        CHECK(plan.decode_slots == 2u);
    }

    // 6. Daybreak #6: Cross-tenant `cache_scope` isolation across all 5 prefix-sharing tiers
    {
        const std::vector<Token> secret_prompt = MakeTokenSeq(128u, 4200, 8u, 9900);
        PrefixSlotMeta slot_a;
        slot_a.id = 0;
        slot_a.tokens = secret_prompt;
        slot_a.session_key = "shared-sess";
        slot_a.cache_scope = "scope:tenant_alpha";
        slot_a.last_used = 10u;
        const std::vector<PrefixSlotMeta> slots{slot_a};
        const std::vector<std::uint8_t> busy{0u};

        // Cross-tenant probe with identical prompt AND identical session_key gets 0 matched tokens!
        const SlotSelection cross_sel = SelectPrefixSlot(slots, secret_prompt, "shared-sess", "scope:tenant_beta");
        CHECK(cross_sel.matched_prefix == 0u);
        const SlotSelection anon_sel = SelectPrefixSlot(slots, secret_prompt, "shared-sess", "");
        CHECK(anon_sel.matched_prefix == 0u);
        const auto cross_avail =
            SelectAvailablePrefixSlot(slots, busy, secret_prompt, "shared-sess", "scope:tenant_beta");
        REQUIRE(cross_avail.has_value());
        CHECK(cross_avail->matched_prefix == 0u);

        // Same-tenant lookup continues sharing normally.
        const SlotSelection same_sel = SelectPrefixSlot(slots, secret_prompt, "shared-sess", "scope:tenant_alpha");
        CHECK(same_sel.matched_prefix == secret_prompt.size() - 1u);

        // Cold `PrefixCoalescer` never coalesces across distinct tenant scopes.
        PrefixCoalescerConfig ccfg;
        ccfg.min_coalesce_prefix_tokens = 32u;
        PrefixCoalescer coal(ccfg);
        CHECK(coal.OnAdmit(0u, secret_prompt, 0u, 0u, "scope:tenant_alpha").role == CoalesceRole::kIndependent);
        CHECK(coal.OnAdmit(1u, secret_prompt, 0u, 1u, "scope:tenant_beta").role == CoalesceRole::kIndependent);
        CHECK(coal.OnAdmit(2u, secret_prompt, 0u, 2u, "scope:tenant_alpha").role == CoalesceRole::kHeldFollower);
        CHECK(coal.CheckInvariants());

        // L2 `RadixPrefixCache` isolates trees per `cache_scope` while enforcing global byte cap & invariants.
        RadixPrefixCache radix(1024u * 1024u);
        RadixCacheEntry entry_a;
        entry_a.state_blob.assign(512u, std::uint8_t{0xABu});
        entry_a.session_key = "shared-sess";
        REQUIRE(radix.Insert(std::span<const Token>(secret_prompt.data(), 128u), entry_a, "scope:tenant_alpha"));
        CHECK(radix.CheckInvariants());
        CHECK_FALSE(radix.LookupAndPin(secret_prompt, 128u, true, "shared-sess", "scope:tenant_beta").found());
        CHECK_FALSE(radix.LookupAndPin(secret_prompt, 128u, true, "shared-sess", "").found());
        {
            auto hit_a = radix.LookupAndPin(secret_prompt, 128u, true, "shared-sess", "scope:tenant_alpha");
            CHECK(hit_a.found());
            CHECK(hit_a.matched_tokens() == 128u);
        }
        CHECK(radix.CheckInvariants());

        // `CheckpointHostTier` isolates checkpoints per `cache_scope`.
        CheckpointHostTier ckpt_tier(1024u * 1024u, 16u);
        REQUIRE(ckpt_tier.Put(std::span<const Token>(secret_prompt.data(), 96u),
                              std::vector<std::uint8_t>(256u, 0xCDu), {}, "scope:tenant_alpha"));
        CHECK_FALSE(ckpt_tier.Lookup(secret_prompt, 128u, "scope:tenant_beta").has_value());
        CHECK_FALSE(ckpt_tier.Lookup(secret_prompt, 128u, "").has_value());
        const auto ckpt_hit = ckpt_tier.Lookup(secret_prompt, 128u, "scope:tenant_alpha");
        REQUIRE(ckpt_hit.has_value());
        CHECK(ckpt_hit->n_tokens == 96u);
    }
}

TEST_CASE("llamacpp shared-prefix gqa: 20-layer Orrery 3x1 16Q-4KV equal-dispatch multi-agent decode benchmark") {
    constexpr std::size_t kLayers = 20;
    constexpr std::size_t kHq = 16;
    constexpr std::size_t kHkv = 4;
    constexpr std::size_t kDim = 128;
    constexpr std::size_t kSharedLen = 4096;
    constexpr std::size_t kSuffixLen = 64;

    const char* env_iters = std::getenv("SONDER_BENCH_ITERS");
    const int iters = (env_iters != nullptr && std::atoi(env_iters) > 0) ? std::atoi(env_iters) : 3;
    const bool print_bench = (std::getenv("SONDER_PRINT_GQA_BENCH") != nullptr);

    GqaDecodeThreadPool pool(4);

    std::vector<std::vector<std::uint16_t>> k_sh(kLayers);
    std::vector<std::vector<std::uint16_t>> v_sh(kLayers);
    std::vector<std::vector<SharedKvBlockQ8_0>> k_q8_kvarn(kLayers);
    std::vector<std::vector<SharedKvBlockQ8_0>> v_q8_kvarn(kLayers);
    const std::size_t blocks_per_layer = kHkv * kSharedLen * (kDim / 32u);

    for (std::size_t l = 0; l < kLayers; ++l) {
        k_sh[l] = MakeRandomBf16(kHkv * kSharedLen * kDim, static_cast<std::uint32_t>(2000 + l * 2));
        v_sh[l] = MakeRandomBf16(kHkv * kSharedLen * kDim, static_cast<std::uint32_t>(2001 + l * 2));
        k_q8_kvarn[l].resize(blocks_per_layer);
        v_q8_kvarn[l].resize(blocks_per_layer);
        QuantizeSharedKvBf16ToQ8_0(k_sh[l].data(), kHkv, kSharedLen, kDim, k_q8_kvarn[l].data(),
                                   /*apply_hadamard32=*/true);
        QuantizeSharedKvBf16ToQ8_0(v_sh[l].data(), kHkv, kSharedLen, kDim, v_q8_kvarn[l].data(),
                                   /*apply_hadamard32=*/true);
    }

    // For real DRAM-bandwidth distinct-slot simulation (`print_bench`), allocate a `288 MiB` ring of
    // 36 single-layer `8 MiB` KV slices (`36 * 8 MiB = 288 MiB` >> 96 MiB 3D V-Cache L3). To preserve
    // exact per-layer mathematical identity against `k_sh[l]`/`v_sh[l]` across all 20 layers while
    // busting L3 across `(layer, agent)`, allocate `kRingReplicas` distinct physical copies per layer
    // when `print_bench` is enabled (`2 * 20 * 8 MiB = 320 MiB` total > 3.3x L3 capacity; `1` copy in
    // fast default CTest mode).
    const std::size_t num_ring_replicas = print_bench ? 2u : 1u;
    std::vector<std::vector<std::vector<std::uint16_t>>> k_ring(
        num_ring_replicas, std::vector<std::vector<std::uint16_t>>(kLayers));
    std::vector<std::vector<std::vector<std::uint16_t>>> v_ring(
        num_ring_replicas, std::vector<std::vector<std::uint16_t>>(kLayers));
    for (std::size_t rep = 0; rep < num_ring_replicas; ++rep) {
        for (std::size_t l = 0; l < kLayers; ++l) {
            k_ring[rep][l] = k_sh[l];
            v_ring[rep][l] = v_sh[l];
        }
    }

    if (print_bench) {
        std::printf(
            "[CPP-GQA-BENCH-CFG] model=Orrery-3.05B-3x1 layers=%zu H_q=%zu H_kv=%zu D=%zu prefix=%zu suffix=%zu "
            "dispatch_mode=equal_1_per_layer(20_dispatches) iters=%d avx2=%d\n",
            kLayers, kHq, kHkv, kDim, kSharedLen, kSuffixLen, iters, HasSharedPrefixAvx2FmaSupport() ? 1 : 0);

        auto measure_quant_median_ms = [&](bool use_avx2_quant) -> double {
            QuantizeSharedKvBf16ToQ8_0(k_sh[0].data(), kHkv, kSharedLen, kDim, k_q8_kvarn[0].data(),
                                       /*apply_hadamard32=*/true, use_avx2_quant);
            std::vector<double> q_samples;
            q_samples.reserve(static_cast<std::size_t>(iters));
            for (int it = 0; it < iters; ++it) {
                const auto t0 = std::chrono::steady_clock::now();
                for (std::size_t l = 0; l < kLayers; ++l) {
                    QuantizeSharedKvBf16ToQ8_0(k_sh[l].data(), kHkv, kSharedLen, kDim, k_q8_kvarn[l].data(),
                                               /*apply_hadamard32=*/true, use_avx2_quant);
                    QuantizeSharedKvBf16ToQ8_0(v_sh[l].data(), kHkv, kSharedLen, kDim, v_q8_kvarn[l].data(),
                                               /*apply_hadamard32=*/true, use_avx2_quant);
                }
                const auto t1 = std::chrono::steady_clock::now();
                q_samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            }
            std::sort(q_samples.begin(), q_samples.end());
            return q_samples[q_samples.size() / 2u];
        };

        const double quant_bf16_mib =
            static_cast<double>(kLayers * 2u * kHkv * kSharedLen * kDim * sizeof(std::uint16_t)) / (1024.0 * 1024.0);
        const double quant_q8_mib =
            static_cast<double>(kLayers * 2u * blocks_per_layer * sizeof(SharedKvBlockQ8_0)) / (1024.0 * 1024.0);
        const double ms_quant_scalar = measure_quant_median_ms(/*use_avx2_quant=*/false);
        const double ms_quant_avx2 = measure_quant_median_ms(/*use_avx2_quant=*/true);
        const double mbs_scalar = quant_bf16_mib * 1000.0 / ms_quant_scalar;
        const double mbs_avx2 = quant_bf16_mib * 1000.0 / ms_quant_avx2;
        std::printf(
            "[CPP-GQA-QUANT-BENCH] QuantizeSharedKvBf16ToQ8_0(Had32) 20L K+V (%.2f MiB BF16 -> %.2f MiB Q8_0) "
            "| scalar=%.3f ms (%.1f MiB/s) | avx2=%.3f ms (%.1f MiB/s, %.2fx speedup)\n",
            quant_bf16_mib, quant_q8_mib, ms_quant_scalar, mbs_scalar, ms_quant_avx2, mbs_avx2,
            ms_quant_scalar / ms_quant_avx2);
        std::fflush(stdout);
    }

    for (const std::size_t n_agents : {std::size_t{1}, std::size_t{4}, std::size_t{8}, std::size_t{16}}) {
        SharedPrefixGqaGeometry geom{n_agents, kHq, kHkv, kDim, kSharedLen, /*tile_tokens=*/256};
        std::vector<std::size_t> suf_lens(n_agents, kSuffixLen);

        std::vector<std::vector<std::uint16_t>> qs(kLayers);
        std::vector<std::vector<std::vector<std::uint16_t>>> ks(kLayers, std::vector<std::vector<std::uint16_t>>(n_agents));
        std::vector<std::vector<std::vector<std::uint16_t>>> vs(kLayers, std::vector<std::vector<std::uint16_t>>(n_agents));
        std::vector<std::vector<const std::uint16_t*>> kp(kLayers, std::vector<const std::uint16_t*>(n_agents));
        std::vector<std::vector<const std::uint16_t*>> vp(kLayers, std::vector<const std::uint16_t*>(n_agents));
        std::vector<std::vector<const std::uint16_t*>> k_dram_ptrs(kLayers, std::vector<const std::uint16_t*>(n_agents));
        std::vector<std::vector<const std::uint16_t*>> v_dram_ptrs(kLayers, std::vector<const std::uint16_t*>(n_agents));

        for (std::size_t l = 0; l < kLayers; ++l) {
            qs[l] = MakeRandomBf16(n_agents * kHq * kDim, static_cast<std::uint32_t>(3000 + n_agents * 64 + l));
            for (std::size_t a = 0; a < n_agents; ++a) {
                ks[l][a] = MakeRandomBf16(kHkv * kSuffixLen * kDim,
                                          static_cast<std::uint32_t>(4000 + l * 32 + a));
                vs[l][a] = MakeRandomBf16(kHkv * kSuffixLen * kDim,
                                          static_cast<std::uint32_t>(5000 + l * 32 + a));
                kp[l][a] = ks[l][a].data();
                vp[l][a] = vs[l][a].data();
                const std::size_t rep = (l + a) % num_ring_replicas;
                k_dram_ptrs[l][a] = k_ring[rep][l].data();
                v_dram_ptrs[l][a] = v_ring[rep][l].data();
            }
        }

        const std::size_t out_n = n_agents * kHq * kDim;
        std::vector<std::vector<std::uint16_t>> out_b_dram(kLayers, std::vector<std::uint16_t>(out_n));
        std::vector<std::vector<std::uint16_t>> out_b_seqcp(kLayers, std::vector<std::uint16_t>(out_n));
        std::vector<std::vector<std::uint16_t>> out_b_fused(kLayers, std::vector<std::uint16_t>(out_n));
        std::vector<std::vector<std::uint16_t>> out_b_kvarn(kLayers, std::vector<std::uint16_t>(out_n));
        std::vector<float> out_f_dram(out_n);
        std::vector<float> out_f_seqcp(out_n);
        std::vector<float> out_f_fused(out_n);
        std::vector<float> out_f_kvarn(out_n);

        // Full 20-layer warmup + all-20-layer output validation & return-value checks (`REQUIRE`).
        float bf16_max_abs_err = 0.0F;
        float kvarn_max_abs_err = 0.0F;
        double kvarn_min_cos_sim = 1.0;
        for (std::size_t l = 0; l < kLayers; ++l) {
            REQUIRE(ExecuteUncoalescedGqaDecodePerAgentBf16(
                geom, qs[l].data(), k_dram_ptrs[l], v_dram_ptrs[l], kp[l], vp[l], suf_lens, out_b_dram[l].data(),
                out_f_dram.data(), &pool));
            REQUIRE(ExecuteUncoalescedGqaDecodeBf16(geom, qs[l].data(), k_sh[l].data(), v_sh[l].data(), kp[l], vp[l],
                                                    suf_lens, out_b_seqcp[l].data(), out_f_seqcp.data(), &pool));
            REQUIRE(ExecuteSharedPrefixGqaDecodeBf16(geom, qs[l].data(), k_sh[l].data(), v_sh[l].data(), kp[l], vp[l],
                                                     suf_lens, out_b_fused[l].data(), out_f_fused.data(), &pool));
            REQUIRE(ExecuteSharedPrefixGqaDecodeQ8_0(geom, qs[l].data(), k_q8_kvarn[l].data(), v_q8_kvarn[l].data(),
                                                     kp[l], vp[l], suf_lens, out_b_kvarn[l].data(), out_f_kvarn.data(),
                                                     /*hadamard32_rotated=*/true, &pool));
            CHECK(MaxAbsDiff(out_f_dram, out_f_seqcp) < 1e-6F);
            CHECK(out_b_dram[l] == out_b_seqcp[l]);
            bf16_max_abs_err = std::max(bf16_max_abs_err, MaxAbsDiff(out_f_seqcp, out_f_fused));
            kvarn_max_abs_err = std::max(kvarn_max_abs_err, MaxAbsDiff(out_f_seqcp, out_f_kvarn));
            kvarn_min_cos_sim = std::min(kvarn_min_cos_sim, CosineSimilarity(out_f_seqcp, out_f_kvarn));
        }
        CHECK(bf16_max_abs_err < 1e-5F);
        CHECK(kvarn_min_cos_sim > 0.9999);

        auto measure_median_ms = [&](auto&& step_fn) -> double {
            std::vector<double> samples;
            samples.reserve(static_cast<std::size_t>(iters));
            for (int it = 0; it < iters; ++it) {
                const auto t0 = std::chrono::steady_clock::now();
                step_fn();
                const auto t1 = std::chrono::steady_clock::now();
                samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            }
            std::sort(samples.begin(), samples.end());
            return samples[samples.size() / 2u];
        };

        // 1. Equal-dispatch (1 pool dispatch/layer = 20 dispatches) distinct-slot DRAM-ring BF16 baseline.
        const double ms_base_dram = measure_median_ms([&]() {
            for (std::size_t l = 0; l < kLayers; ++l) {
                REQUIRE(ExecuteUncoalescedGqaDecodePerAgentBf16(
                    geom, qs[l].data(), k_dram_ptrs[l], v_dram_ptrs[l], kp[l], vp[l], suf_lens,
                    out_b_dram[l].data(), nullptr, &pool));
            }
        });
        // 2. Equal-dispatch (1 pool dispatch/layer = 20 dispatches) shared-pointer (`seq_cp`) BF16 baseline.
        const double ms_base_seqcp = measure_median_ms([&]() {
            for (std::size_t l = 0; l < kLayers; ++l) {
                REQUIRE(ExecuteUncoalescedGqaDecodeBf16(geom, qs[l].data(), k_sh[l].data(), v_sh[l].data(), kp[l],
                                                        vp[l], suf_lens, out_b_seqcp[l].data(), nullptr, &pool));
            }
        });
        // 3. Equal-dispatch (1 pool dispatch/layer = 20 dispatches) single-read fused BF16 kernel.
        const double ms_fused_bf16 = measure_median_ms([&]() {
            for (std::size_t l = 0; l < kLayers; ++l) {
                REQUIRE(ExecuteSharedPrefixGqaDecodeBf16(geom, qs[l].data(), k_sh[l].data(), v_sh[l].data(), kp[l],
                                                         vp[l], suf_lens, out_b_fused[l].data(), nullptr, &pool));
            }
        });
        // 4. Equal-dispatch (1 pool dispatch/layer = 20 dispatches) single-read fused KVarN-Q8_0 kernel.
        const double ms_fused_kvarn = measure_median_ms([&]() {
            for (std::size_t l = 0; l < kLayers; ++l) {
                REQUIRE(ExecuteSharedPrefixGqaDecodeQ8_0(geom, qs[l].data(), k_q8_kvarn[l].data(),
                                                         v_q8_kvarn[l].data(), kp[l], vp[l], suf_lens,
                                                         out_b_kvarn[l].data(), nullptr,
                                                         /*hadamard32_rotated=*/true, &pool));
            }
        });

        // Re-verify all 20 layers' BF16 outputs after timed benchmark iterations.
        for (std::size_t l = 0; l < kLayers; ++l) {
            CHECK(out_b_dram[l] == out_b_seqcp[l]);
        }

        const double mib_base =
            static_cast<double>(kLayers * ComputeUncoalescedKvBytesBf16(geom, suf_lens)) / (1024.0 * 1024.0);
        const double mib_bf16 =
            static_cast<double>(kLayers * ComputeFusedKvBytesBf16(geom, suf_lens)) / (1024.0 * 1024.0);
        const double mib_q8 =
            static_cast<double>(kLayers * ComputeFusedKvBytesQ8_0(geom, suf_lens)) / (1024.0 * 1024.0);

        if (print_bench) {
            std::printf(
                "[CPP-GQA-BENCH] N=%2zu | avx2=%d | base_dram=%.3f ms (%.1f tok/s, %.2f MiB) "
                "| base_seqcp=%.3f ms (%.1f tok/s, %.2f MiB) "
                "| fused_bf16=%.3f ms (%.2fx dram, %.2fx seqcp, %.1f tok/s, %.2f MiB [%.2fx less], max_abs_err=%.2e) "
                "| fused_kvarn_q8=%.3f ms (%.2fx dram, %.2fx seqcp, %.1f tok/s, %.2f MiB [%.2fx less], cos_sim=%.6f, max_abs_err=%.2e)\n",
                n_agents, HasSharedPrefixAvx2FmaSupport() ? 1 : 0,
                ms_base_dram, static_cast<double>(n_agents) * 1000.0 / ms_base_dram, mib_base,
                ms_base_seqcp, static_cast<double>(n_agents) * 1000.0 / ms_base_seqcp, mib_base,
                ms_fused_bf16, ms_base_dram / ms_fused_bf16, ms_base_seqcp / ms_fused_bf16,
                static_cast<double>(n_agents) * 1000.0 / ms_fused_bf16,
                mib_bf16, mib_base / mib_bf16, bf16_max_abs_err,
                ms_fused_kvarn, ms_base_dram / ms_fused_kvarn, ms_base_seqcp / ms_fused_kvarn,
                static_cast<double>(n_agents) * 1000.0 / ms_fused_kvarn,
                mib_q8, mib_base / mib_q8, kvarn_min_cos_sim, kvarn_max_abs_err);
            std::fflush(stdout);
        }
    }
}

TEST_CASE("shared_prefix_gqa_custom4d: ggml_custom_4d hook parity, lineage gating, and N=1,4,8 benchmark") {
    const bool print_bench = (std::getenv("SONDER_PRINT_GQA_BENCH") != nullptr);
    constexpr std::size_t kHq = 16;
    constexpr std::size_t kHkv = 4;
    constexpr std::size_t kDim = 64;
    const std::size_t kSharedLen = print_bench ? 1024u : 64u;
    const std::size_t kSuffixLen = print_bench ? 32u : 8u;
    const std::size_t kLayers = print_bench ? 8u : 1u;

    std::mt19937 rng(20261226);
    std::normal_distribution<float> nd(0.0F, 0.35F);
    auto make_bf16 = [&](std::size_t n) {
        std::vector<std::uint16_t> out(n);
        for (auto& x : out) x = Fp32ToBf16Rne(nd(rng));
        return out;
    };

    const std::vector<std::size_t> agent_counts =
        print_bench ? std::vector<std::size_t>{1u, 4u, 8u} : std::vector<std::size_t>{1u, 4u};
    GqaDecodeThreadPool pool(print_bench ? 4u : 1u);

    for (std::size_t n_agents : agent_counts) {
        SharedPrefixGqaGeometry geom;
        geom.num_agents = n_agents;
        geom.num_q_heads = kHq;
        geom.num_kv_heads = kHkv;
        geom.head_dim = kDim;
        geom.shared_len = kSharedLen;
        geom.tile_tokens = 256u;

        std::vector<std::vector<std::uint16_t>> qs(kLayers), k_sh(kLayers), v_sh(kLayers);
        std::vector<std::vector<std::vector<std::uint16_t>>> k_suf(kLayers), v_suf(kLayers);
        std::vector<std::vector<const std::uint16_t*>> kp(kLayers), vp(kLayers);
        std::vector<std::size_t> suf_lens(n_agents, kSuffixLen);
        std::vector<std::vector<std::uint16_t>> out_base(kLayers), out_hook(kLayers);
        std::vector<std::vector<float>> out_base_f32(kLayers), out_hook_f32(kLayers);

        for (std::size_t l = 0; l < kLayers; ++l) {
            qs[l] = make_bf16(n_agents * kHq * kDim);
            k_sh[l] = make_bf16(kHkv * kSharedLen * kDim);
            v_sh[l] = make_bf16(kHkv * kSharedLen * kDim);
            k_suf[l].resize(n_agents);
            v_suf[l].resize(n_agents);
            kp[l].resize(n_agents);
            vp[l].resize(n_agents);
            for (std::size_t a = 0; a < n_agents; ++a) {
                k_suf[l][a] = make_bf16(kHkv * kSuffixLen * kDim);
                v_suf[l][a] = make_bf16(kHkv * kSuffixLen * kDim);
                kp[l][a] = k_suf[l][a].data();
                vp[l][a] = v_suf[l][a].data();
            }
            out_base[l].assign(n_agents * kHq * kDim, 0u);
            out_hook[l].assign(n_agents * kHq * kDim, 0u);
            out_base_f32[l].assign(n_agents * kHq * kDim, 0.0F);
            out_hook_f32[l].assign(n_agents * kHq * kDim, 0.0F);
        }

        // Build verified seq_cp lineage table for all N agents.
        SlotSharedKvLineageTable lineage;
        lineage.Resize(n_agents);
        std::vector<std::size_t> slot_ids(n_agents);
        for (std::size_t a = 0; a < n_agents; ++a) slot_ids[a] = a;
        if (n_agents >= 2u) {
            for (std::size_t a = 1; a < n_agents; ++a) {
                lineage.LinkClone(0u, a, kSharedLen);
            }
        }

        // 1. Hook disabled -> executed_saved_kv_bytes MUST stay 0 (honesty rule).
        {
            const auto off_res = ExecuteSharedPrefixGqaCustom4dGraph(
                geom, qs[0].data(), k_sh[0].data(), v_sh[0].data(),
                kp[0], vp[0], suf_lens, out_base[0].data(), out_base_f32[0].data(),
                n_agents >= 2u ? &lineage : nullptr,
                n_agents >= 2u ? std::span<const std::size_t>(slot_ids) : std::span<const std::size_t>{},
                /*enable_hook=*/false, /*allow_avx2=*/true, &pool);
            REQUIRE(off_res.ok);
            CHECK_FALSE(off_res.hook_executed);
            CHECK(off_res.executed_saved_kv_bytes == 0u);
            if (n_agents >= 2u) {
                CHECK(off_res.planned_saved_kv_bytes > 0u);
            } else {
                CHECK(off_res.planned_saved_kv_bytes == 0u);
            }
        }

        // 2. Unverified / disjoint lineage -> hook fails closed (executed_saved_kv_bytes == 0).
        if (n_agents >= 2u) {
            SlotSharedKvLineageTable empty_lineage;
            empty_lineage.Resize(n_agents);
            const auto bad_res = ExecuteSharedPrefixGqaCustom4dGraph(
                geom, qs[0].data(), k_sh[0].data(), v_sh[0].data(),
                kp[0], vp[0], suf_lens, out_hook[0].data(), out_hook_f32[0].data(),
                &empty_lineage, slot_ids,
                /*enable_hook=*/true, /*allow_avx2=*/true, &pool);
            REQUIRE(bad_res.ok);
            CHECK_FALSE(bad_res.hook_executed);
            CHECK(bad_res.planned_saved_kv_bytes == 0u);
            CHECK(bad_res.executed_saved_kv_bytes == 0u);
        }

        // 3. Verified seq_cp lineage with hook enabled -> real ggml_custom_4d execution!
        const auto on_res = ExecuteSharedPrefixGqaCustom4dGraph(
            geom, qs[0].data(), k_sh[0].data(), v_sh[0].data(),
            kp[0], vp[0], suf_lens, out_hook[0].data(), out_hook_f32[0].data(),
            n_agents >= 2u ? &lineage : nullptr,
            n_agents >= 2u ? std::span<const std::size_t>(slot_ids) : std::span<const std::size_t>{},
            /*enable_hook=*/true, /*allow_avx2=*/true, &pool);
        REQUIRE(on_res.ok);
        CHECK(on_res.hook_executed);
        CHECK(on_res.executed_saved_kv_bytes == on_res.planned_saved_kv_bytes);
        if (n_agents >= 2u) {
            CHECK(on_res.executed_saved_kv_bytes > 0u);
        }

        // Exact cosine similarity and max_abs_err vs uncoalesced BF16 baseline.
        double dot = 0.0, na = 0.0, nb = 0.0;
        float max_abs_err = 0.0F;
        for (std::size_t i = 0; i < out_base_f32[0].size(); ++i) {
            const double a = static_cast<double>(out_base_f32[0][i]);
            const double b = static_cast<double>(out_hook_f32[0][i]);
            dot += a * b;
            na += a * a;
            nb += b * b;
            max_abs_err = std::max(max_abs_err, std::abs(out_base_f32[0][i] - out_hook_f32[0][i]));
        }
        const double cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
        CHECK(cos_sim > 0.99999);
        CHECK(max_abs_err <= 2.0e-2F);

        if (print_bench) {
            const int iters = 15;
            auto bench_median_ms = [&](auto&& fn) {
                fn();
                std::vector<double> ts;
                ts.reserve(iters);
                for (int it = 0; it < iters; ++it) {
                    const auto t0 = std::chrono::steady_clock::now();
                    fn();
                    const auto t1 = std::chrono::steady_clock::now();
                    ts.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                }
                std::sort(ts.begin(), ts.end());
                return ts[ts.size() / 2u];
            };
            const double ms_base = bench_median_ms([&]() {
                for (std::size_t l = 0; l < kLayers; ++l) {
                    REQUIRE(ExecuteSharedPrefixGqaCustom4dGraph(
                        geom, qs[l].data(), k_sh[l].data(), v_sh[l].data(),
                        kp[l], vp[l], suf_lens, out_base[l].data(), nullptr,
                        n_agents >= 2u ? &lineage : nullptr,
                        n_agents >= 2u ? std::span<const std::size_t>(slot_ids) : std::span<const std::size_t>{},
                        /*enable_hook=*/false, /*allow_avx2=*/true, &pool).ok);
                }
            });
            const double ms_hook = bench_median_ms([&]() {
                for (std::size_t l = 0; l < kLayers; ++l) {
                    REQUIRE(ExecuteSharedPrefixGqaCustom4dGraph(
                        geom, qs[l].data(), k_sh[l].data(), v_sh[l].data(),
                        kp[l], vp[l], suf_lens, out_hook[l].data(), nullptr,
                        n_agents >= 2u ? &lineage : nullptr,
                        n_agents >= 2u ? std::span<const std::size_t>(slot_ids) : std::span<const std::size_t>{},
                        /*enable_hook=*/true, /*allow_avx2=*/true, &pool).ok);
                }
            });
            std::printf(
                "[AB13-CUSTOM4D-BENCH] N=%zu L=%zu S=%zu suf=%zu | base_ms=%.3f hook_ms=%.3f speedup=%.2fx "
                "| base_tok_s=%.1f hook_tok_s=%.1f | planned_saved_bytes=%llu executed_saved_bytes=%llu "
                "| cos_sim=%.7f max_abs_err=%.2e\n",
                n_agents, kLayers, kSharedLen, kSuffixLen,
                ms_base, ms_hook, ms_base / ms_hook,
                static_cast<double>(n_agents) * 1000.0 / ms_base,
                static_cast<double>(n_agents) * 1000.0 / ms_hook,
                static_cast<unsigned long long>(on_res.planned_saved_kv_bytes * kLayers),
                static_cast<unsigned long long>(on_res.executed_saved_kv_bytes * kLayers),
                cos_sim, max_abs_err);
            std::fflush(stdout);
        }
    }
}

TEST_CASE("llamacpp shared-prefix gqa: Wave-12 2D Split-K determinism, uneven tiles, Q8_0/Had32 and S=1 preservation") {
    // 1. Verify MakeSplitKPlan S=1 fallback rules and exact PartitionSplitK coverage.
    {
        SplitKPlan p{};
        REQUIRE(MakeSplitKPlan({4, 16, 4, 128, 511, 256}, 12, true, p));
        CHECK(p.splits == 1u);
        REQUIRE(MakeSplitKPlan({4, 16, 4, 128, 2048, 256}, 4, true, p));
        CHECK(p.splits == 1u);
        REQUIRE(MakeSplitKPlan({4, 16, 4, 128, 2048, 256}, 8, true, p));
        CHECK(p.splits == 2u);
        CHECK(p.tasks == 8u);
        REQUIRE(MakeSplitKPlan({4, 16, 4, 128, 2048, 256}, 12, true, p));
        CHECK(p.splits == 3u);
        CHECK(p.tasks == 12u);
        REQUIRE(MakeSplitKPlan({2, 16, 2, 128, 2048, 256}, 16, true, p));
        CHECK(p.splits == 8u);
        CHECK(p.tasks == 16u);

        // Verify disjoint contiguous full coverage for uneven shared lengths.
        for (const std::size_t sh : {std::size_t{0}, std::size_t{15}, std::size_t{256}, std::size_t{512},
                                     std::size_t{1031}, std::size_t{1811}, std::size_t{2048}}) {
            for (const std::size_t hkv : {std::size_t{2}, std::size_t{4}}) {
                for (const std::size_t nt : {std::size_t{1}, std::size_t{2}, std::size_t{4},
                                             std::size_t{8}, std::size_t{12}, std::size_t{16}}) {
                    REQUIRE(MakeSplitKPlan({4, hkv * 4u, hkv, 64, sh, 256}, nt, true, p));
                    std::size_t cursor = 0u;
                    for (std::size_t s = 0u; s < p.splits; ++s) {
                        const SplitKRange r = PartitionSplitK(p, s);
                        CHECK(r.begin == cursor);
                        cursor += r.count;
                    }
                    CHECK(cursor == sh);
                }
            }
        }
        // Overflow / invalid fail-closed.
        CHECK_FALSE(MakeSplitKPlan({4, 16, 4, 128, std::numeric_limits<std::size_t>::max(), 256}, 8, true, p));
        CHECK_FALSE(MakeSplitKPlan({4, 15, 4, 128, 1024, 256}, 8, true, p));
        CHECK_FALSE(MakeSplitKPlan({4, 16, 4, 128, 1024, 256}, 0, true, p));
    }

    // 2. Exhaustive Hkv=2 & Hkv=4 x threads={1,2,4,8,12,16} x uneven shared_len x mixed zero suffixes.
    struct SplitKCase {
        std::size_t n_agents;
        std::size_t h_q;
        std::size_t h_kv;
        std::size_t dim;
        std::size_t shared_len;
        std::size_t tile_tokens;
        std::vector<std::size_t> suf_lens;
    };
    const std::vector<SplitKCase> cases = {
        {4, 8, 2, 64, 1811, 256, {0, 7, 13, 0}},
        {3, 12, 4, 128, 1031, 256, {0, 1, 9}},
        {2, 4, 2, 32, 15, 256, {1, 5}},
        {3, 12, 4, 64, 0, 256, {1, 3, 7}},
        {8, 16, 4, 128, 2048, 256, {4, 0, 4, 0, 4, 0, 4, 0}},
        {4, 8, 2, 128, 1024, 256, {0, 0, 0, 0}},
    };

    GqaDecodeThreadPool pool1(1);
    GqaDecodeThreadPool pool2(2);
    GqaDecodeThreadPool pool4(4);
    GqaDecodeThreadPool pool8(8);
    GqaDecodeThreadPool pool12(12);
    GqaDecodeThreadPool pool16(16);
    GqaDecodeThreadPool* pools[] = {&pool1, &pool2, &pool4, &pool8, &pool12, &pool16};

    for (std::size_t ci = 0; ci < cases.size(); ++ci) {
        const auto& tc = cases[ci];
        SharedPrefixGqaGeometry geom{tc.n_agents, tc.h_q, tc.h_kv, tc.dim, tc.shared_len, tc.tile_tokens};
        const auto q = MakeRandomBf16(tc.n_agents * tc.h_q * tc.dim, static_cast<std::uint32_t>(12000 + ci * 17));
        const auto k_sh = MakeRandomBf16(std::max<std::size_t>(1u, tc.h_kv * tc.shared_len * tc.dim),
                                         static_cast<std::uint32_t>(12100 + ci * 17));
        const auto v_sh = MakeRandomBf16(std::max<std::size_t>(1u, tc.h_kv * tc.shared_len * tc.dim),
                                         static_cast<std::uint32_t>(12200 + ci * 17));

        std::vector<std::vector<std::uint16_t>> ks(tc.n_agents), vs(tc.n_agents);
        std::vector<const std::uint16_t*> kp(tc.n_agents, nullptr), vp(tc.n_agents, nullptr);
        for (std::size_t a = 0; a < tc.n_agents; ++a) {
            if (tc.suf_lens[a] > 0u) {
                ks[a] = MakeRandomBf16(tc.h_kv * tc.suf_lens[a] * tc.dim, static_cast<std::uint32_t>(12300 + ci * 32 + a));
                vs[a] = MakeRandomBf16(tc.h_kv * tc.suf_lens[a] * tc.dim, static_cast<std::uint32_t>(12400 + ci * 32 + a));
                kp[a] = ks[a].data();
                vp[a] = vs[a].data();
            }
        }

        const std::size_t out_n = tc.n_agents * tc.h_q * tc.dim;
        const std::uint16_t* k_ptr = (tc.shared_len > 0u) ? k_sh.data() : nullptr;
        const std::uint16_t* v_ptr = (tc.shared_len > 0u) ? v_sh.data() : nullptr;

        // Reference S=1 unsplit scalar and AVX2 outputs (both fp32 and bf16-only paths).
        std::vector<float> ref_bf16_s1(out_n, 0.0F);
        std::vector<std::uint16_t> ref_bf16_pack(out_n, 0u);
        REQUIRE(ExecuteSharedPrefixGqaDecodeBf16(geom, q.data(), k_ptr, v_ptr, kp, vp, tc.suf_lens,
                                                 ref_bf16_pack.data(), ref_bf16_s1.data(), &pool1, /*allow_avx2=*/false));

        std::vector<SharedKvBlockQ8_0> k_q8, v_q8, k_q8_had, v_q8_had;
        if (tc.shared_len > 0u) {
            const std::size_t nblk = tc.h_kv * tc.shared_len * (tc.dim / 32u);
            k_q8.resize(nblk);
            v_q8.resize(nblk);
            k_q8_had.resize(nblk);
            v_q8_had.resize(nblk);
            QuantizeSharedKvBf16ToQ8_0(k_ptr, tc.h_kv, tc.shared_len, tc.dim, k_q8.data(), false, true);
            QuantizeSharedKvBf16ToQ8_0(v_ptr, tc.h_kv, tc.shared_len, tc.dim, v_q8.data(), false, true);
            QuantizeSharedKvBf16ToQ8_0(k_ptr, tc.h_kv, tc.shared_len, tc.dim, k_q8_had.data(), true, true);
            QuantizeSharedKvBf16ToQ8_0(v_ptr, tc.h_kv, tc.shared_len, tc.dim, v_q8_had.data(), true, true);
        }

        std::vector<float> ref_q8_s1(out_n, 0.0F), ref_had_s1(out_n, 0.0F);
        REQUIRE(ExecuteSharedPrefixGqaDecodeQ8_0(geom, q.data(), k_q8.empty() ? nullptr : k_q8.data(),
                                                 v_q8.empty() ? nullptr : v_q8.data(), kp, vp, tc.suf_lens,
                                                 nullptr, ref_q8_s1.data(), false, &pool1, true));
        REQUIRE(ExecuteSharedPrefixGqaDecodeQ8_0(geom, q.data(), k_q8_had.empty() ? nullptr : k_q8_had.data(),
                                                 v_q8_had.empty() ? nullptr : v_q8_had.data(), kp, vp, tc.suf_lens,
                                                 nullptr, ref_had_s1.data(), true, &pool1, true));

        std::vector<float> prev_bf16_8;
        std::vector<float> prev_bf16_12;
        std::vector<float> prev_had_8;

        for (GqaDecodeThreadPool* pool : pools) {
            std::vector<float> got_sc(out_n, 0.0F);
            std::vector<float> got_avx(out_n, 0.0F);
            std::vector<std::uint16_t> got_bf16_only(out_n, 0u);
            std::vector<float> got_q8(out_n, 0.0F);
            std::vector<float> got_had(out_n, 0.0F);

            REQUIRE(ExecuteSharedPrefixGqaDecodeBf16(geom, q.data(), k_ptr, v_ptr, kp, vp, tc.suf_lens,
                                                     nullptr, got_sc.data(), pool, /*allow_avx2=*/false));
            REQUIRE(ExecuteSharedPrefixGqaDecodeBf16(geom, q.data(), k_ptr, v_ptr, kp, vp, tc.suf_lens,
                                                     nullptr, got_avx.data(), pool, /*allow_avx2=*/true));
            REQUIRE(ExecuteSharedPrefixGqaDecodeBf16(geom, q.data(), k_ptr, v_ptr, kp, vp, tc.suf_lens,
                                                     got_bf16_only.data(), nullptr, pool, /*allow_avx2=*/false));
            REQUIRE(ExecuteSharedPrefixGqaDecodeQ8_0(geom, q.data(), k_q8.empty() ? nullptr : k_q8.data(),
                                                     v_q8.empty() ? nullptr : v_q8.data(), kp, vp, tc.suf_lens,
                                                     nullptr, got_q8.data(), false, pool, true));
            REQUIRE(ExecuteSharedPrefixGqaDecodeQ8_0(geom, q.data(), k_q8_had.empty() ? nullptr : k_q8_had.data(),
                                                     v_q8_had.empty() ? nullptr : v_q8_had.data(), kp, vp, tc.suf_lens,
                                                     nullptr, got_had.data(), true, pool, true));

            CHECK(MaxAbsDiff(ref_bf16_s1, got_sc) <= 1.5e-6F);
            CHECK(MaxAbsDiff(ref_bf16_s1, got_avx) <= 1.0e-5F);
            CHECK(MaxAbsDiff(ref_q8_s1, got_q8) <= 1.5e-5F);
            CHECK(MaxAbsDiff(ref_had_s1, got_had) <= 1.5e-5F);

            // Verify bf16-only (non-borrowed arena path) matches borrowed fp32 pack bit-for-bit.
            for (std::size_t i = 0; i < out_n; ++i) {
                CHECK(got_bf16_only[i] == Fp32ToBf16Rne(got_sc[i]));
            }

            if (pool->num_threads() == 8u) {
                prev_bf16_8 = got_avx;
                prev_had_8 = got_had;
                for (int rep = 0; rep < 5; ++rep) {
                    std::vector<float> again(out_n, 0.0F);
                    std::vector<float> again_h(out_n, 0.0F);
                    REQUIRE(ExecuteSharedPrefixGqaDecodeBf16(geom, q.data(), k_ptr, v_ptr, kp, vp, tc.suf_lens,
                                                             nullptr, again.data(), pool, true));
                    REQUIRE(ExecuteSharedPrefixGqaDecodeQ8_0(geom, q.data(), k_q8_had.empty() ? nullptr : k_q8_had.data(),
                                                             v_q8_had.empty() ? nullptr : v_q8_had.data(), kp, vp, tc.suf_lens,
                                                             nullptr, again_h.data(), true, pool, true));
                    for (std::size_t i = 0; i < out_n; ++i) {
                        CHECK(std::bit_cast<std::uint32_t>(again[i]) == std::bit_cast<std::uint32_t>(prev_bf16_8[i]));
                        CHECK(std::bit_cast<std::uint32_t>(again_h[i]) == std::bit_cast<std::uint32_t>(prev_had_8[i]));
                    }
                }
            }
            if (pool->num_threads() == 12u) {
                prev_bf16_12 = got_avx;
                for (int rep = 0; rep < 5; ++rep) {
                    std::vector<float> again(out_n, 0.0F);
                    REQUIRE(ExecuteSharedPrefixGqaDecodeBf16(geom, q.data(), k_ptr, v_ptr, kp, vp, tc.suf_lens,
                                                             nullptr, again.data(), pool, true));
                    for (std::size_t i = 0; i < out_n; ++i) {
                        CHECK(std::bit_cast<std::uint32_t>(again[i]) == std::bit_cast<std::uint32_t>(prev_bf16_12[i]));
                    }
                }
            }
        }
    }

    // 3. NaN propagation across Split-K boundary (NaN inside split 1 of 2).
    {
        SharedPrefixGqaGeometry geom{4u, 16u, 4u, 64u, 1024u, 256u};
        auto q = MakeRandomBf16(4u * 16u * 64u, 13001u);
        auto k_sh = MakeRandomBf16(4u * 1024u * 64u, 13002u);
        auto v_sh = MakeRandomBf16(4u * 1024u * 64u, 13003u);
        k_sh[(1u * 1024u + 600u) * 64u + 3u] = Fp32ToBf16Rne(std::numeric_limits<float>::quiet_NaN());
        std::vector<const std::uint16_t*> np(4u, nullptr);
        std::vector<std::size_t> zs(4u, 0u);
        std::vector<float> out(4u * 16u * 64u, 0.0F);
        REQUIRE(ExecuteSharedPrefixGqaDecodeBf16(geom, q.data(), k_sh.data(), v_sh.data(), np, np, zs,
                                                 nullptr, out.data(), &pool8, true));
        // Head 1 (q heads 4..7) must contain NaN across all agents; head 0 remains finite.
        for (std::size_t a = 0; a < 4u; ++a) {
            CHECK(std::isnan(out[(a * 16u + 4u) * 64u]));
            CHECK(std::isfinite(out[(a * 16u + 0u) * 64u]));
        }
    }
}

TEST_CASE("shared_prefix_gqa_decode: Wave-13A FIR-Had32-Q4_0 orthogonality, SSE, KL, and Split-K parity") {
    constexpr std::size_t kDim = 128u;

    // 1. Structural & logical K+V byte accounting (20L x 4KV x 4096 x 128D, N=16, 64-tok suffix).
    REQUIRE(sizeof(SharedKvBlockQ4_0) == 18u);
    {
        SharedPrefixGqaGeometry geom{16u, 16u, 4u, 128u, 4096u, 256u};
        std::vector<std::size_t> suf_lens(16u, 64u);
        const std::size_t uncoal_20 = 20u * ComputeUncoalescedKvBytesBf16(geom, suf_lens);
        const std::size_t fused_q4_20 = 20u * ComputeFusedKvBytesQ4_0(geom, suf_lens);
        const std::size_t prefix_q4_20 = 20u * 4u * 4096u * 4u * 2u * sizeof(SharedKvBlockQ4_0);
        CHECK(prefix_q4_20 == 45u * 1024u * 1024u);  // 45 MiB logical K+V
        CHECK(uncoal_20 == 2600u * 1024u * 1024u);   // 2600 MiB
        CHECK(fused_q4_20 == 85u * 1024u * 1024u);   // 85 MiB (45 prefix + 40 suffix)
        const double ratio = static_cast<double>(uncoal_20) / static_cast<double>(fused_q4_20);
        CHECK(ratio == doctest::Approx(30.588235).epsilon(1e-4));
    }

    // 2. Orthogonality ||T^T T x - x||_2 < 1e-5 and AVX2 == scalar transform parity.
    {
        std::mt19937 rng(13401u);
        std::normal_distribution<float> dist(0.0F, 1.5F);
        float max_rt = 0.0F;
        float max_avx_diff = 0.0F;
        for (int trial = 0; trial < 32; ++trial) {
            alignas(32) float x[kDim], y_avx[kDim], y_scl[kDim], rt[kDim];
            for (std::size_t i = 0; i < kDim; ++i) x[i] = dist(rng);
            ApplyFirHad32Transform128(x, y_avx, /*inverse=*/false, /*use_fir_interleave=*/true, true);
            ApplyFirHad32Transform128(x, y_scl, /*inverse=*/false, /*use_fir_interleave=*/true, false);
            ApplyFirHad32Transform128(y_avx, rt, /*inverse=*/true, /*use_fir_interleave=*/true, true);
            double norm2 = 0.0;
            for (std::size_t i = 0; i < kDim; ++i) {
                const double d = static_cast<double>(rt[i]) - x[i];
                norm2 += d * d;
                max_avx_diff = std::max(max_avx_diff, std::fabs(y_avx[i] - y_scl[i]));
            }
            max_rt = std::max(max_rt, static_cast<float>(std::sqrt(norm2)));
        }
        CHECK(max_rt < 1e-5F);
        CHECK(max_avx_diff < 1e-5F);
    }

    // 3. Blockwise adaptive SSE (alpha=0) <= fixed alpha=1.0 SSE & exact AVX2 == scalar pack parity.
    {
        std::mt19937 rng(13402u);
        std::student_t_distribution<float> td(5.0F);
        constexpr std::size_t kRows = 256u;
        std::vector<std::uint16_t> bf(kRows * kDim);
        for (std::size_t i = 0; i < bf.size(); ++i) bf[i] = Fp32ToBf16Rne(td(rng));
        std::vector<SharedKvBlockQ4_0> q4_fixed_avx(kRows * 4u);
        std::vector<SharedKvBlockQ4_0> q4_adapt_avx(kRows * 4u);
        std::vector<SharedKvBlockQ4_0> q4_adapt_scl(kRows * 4u);
        QuantizeSharedKvBf16ToQ4_0(bf.data(), 1u, kRows, kDim, q4_fixed_avx.data(), true, true, 1.0F, true);
        QuantizeSharedKvBf16ToQ4_0(bf.data(), 1u, kRows, kDim, q4_adapt_avx.data(), true, true, 0.0F, true);
        QuantizeSharedKvBf16ToQ4_0(bf.data(), 1u, kRows, kDim, q4_adapt_scl.data(), true, true, 0.0F, false);

        for (std::size_t b = 0; b < q4_adapt_avx.size(); ++b) {
            CHECK(q4_adapt_avx[b].d_f16 == q4_adapt_scl[b].d_f16);
            CHECK(std::memcmp(q4_adapt_avx[b].qs, q4_adapt_scl[b].qs, 16u) == 0);
        }

        auto block_sse = [&](const SharedKvBlockQ4_0& blk, const float* ref32) {
            const float d = Fp16ToFp32(blk.d_f16);
            double sse = 0.0;
            for (std::size_t j = 0; j < 16u; ++j) {
                const float lo = static_cast<float>(static_cast<int>(blk.qs[j] & 0x0Fu) - 8) * d;
                const float hi = static_cast<float>(static_cast<int>(blk.qs[j] >> 4u) - 8) * d;
                const double e0 = static_cast<double>(lo) - ref32[j];
                const double e1 = static_cast<double>(hi) - ref32[j + 16u];
                sse += e0 * e0 + e1 * e1;
            }
            return sse;
        };
        double tot_fixed = 0.0;
        double tot_adapt = 0.0;
        for (std::size_t r = 0; r < kRows; ++r) {
            float in[kDim], tx[kDim];
            for (std::size_t d = 0; d < kDim; ++d) in[d] = Bf16ToFp32(bf[r * kDim + d]);
            ApplyFirHad32Transform128(in, tx, false, true, false);
            for (std::size_t b = 0; b < 4u; ++b) {
                const double sf = block_sse(q4_fixed_avx[r * 4u + b], tx + b * 32u);
                const double sa = block_sse(q4_adapt_avx[r * 4u + b], tx + b * 32u);
                CHECK(sa <= sf + 1e-6);
                tot_fixed += sf;
                tot_adapt += sa;
            }
        }
        CHECK(tot_adapt < tot_fixed);
    }

    // 4. >=30% lower mean softmax KL than plain Had32-Q4_0 on anisotropic RoPE synthetic data.
    // Use sequenced portable float draws (rather than STL-specific student_t_distribution /
    // uniform_real_distribution) so MSVC STL, libstdc++, and libc++ test identical inputs.
    {
        std::mt19937 rng(13404u);
        auto draw_u01 = [&]() noexcept -> float {
            return (static_cast<float>(rng() >> 8u) + 0.5F) * (1.0F / 16777216.0F);
        };
        auto draw_norm = [&]() noexcept -> float {
            constexpr float kTwoPi = 6.283185307179586F;
            const float u1 = draw_u01();
            const float u2 = draw_u01();
            return std::sqrt(-2.0F * std::log(u1)) * std::cos(kTwoPi * u2);
        };
        auto draw_t5 = [&]() noexcept -> float {
            const float z = draw_norm();
            float chi2 = 0.0F;
            for (int k = 0; k < 5; ++k) {
                const float g = draw_norm();
                chi2 += g * g;
            }
            return z / std::sqrt(chi2 * 0.2F);
        };
        constexpr std::size_t kLen = 512u;
        constexpr std::size_t kQ = 128u;
        std::vector<float> k_fp(kLen * kDim), q_fp(kQ * kDim);
        std::vector<std::uint16_t> k_bf(kLen * kDim);

        auto apply_rope = [&](float* x, std::size_t pos) {
            for (std::size_t i = 0; i < 64u; ++i) {
                const float inv_f = std::pow(10000.0F, -static_cast<float>(2u * i) / 128.0F);
                const float ang = static_cast<float>(pos) * inv_f;
                const float c = std::cos(ang);
                const float s = std::sin(ang);
                const float a = x[i];
                const float b = x[i + 64u];
                x[i] = a * c - b * s;
                x[i + 64u] = b * c + a * s;
            }
        };
        for (std::size_t t = 0; t < kLen; ++t) {
            float* row = k_fp.data() + t * kDim;
            const float burst = (draw_u01() < 0.015F) ? 4.0F : 1.0F;
            const float bos = (t < 4u) ? 5.0F : 1.0F;
            for (std::size_t i = 0; i < 64u; ++i) {
                const float aniso = 1.0F + 4.0F * std::exp(-static_cast<float>(i) / 10.0F);
                row[i] = draw_t5() * aniso * burst * bos * 0.4F;
                row[i + 64u] = draw_t5() * aniso * burst * bos * 0.4F;
            }
            apply_rope(row, t);
            for (std::size_t d = 0; d < kDim; ++d) k_bf[t * kDim + d] = Fp32ToBf16Rne(row[d]);
        }
        for (std::size_t q = 0; q < kQ; ++q) {
            float* row = q_fp.data() + q * kDim;
            for (std::size_t i = 0; i < 64u; ++i) {
                const float aniso = 1.0F + 3.0F * std::exp(-static_cast<float>(i) / 10.0F);
                row[i] = draw_t5() * aniso * 0.4F;
                row[i + 64u] = draw_t5() * aniso * 0.4F;
            }
            apply_rope(row, kLen + q);
        }

        std::vector<SharedKvBlockQ4_0> k_plain(kLen * 4u);
        std::vector<SharedKvBlockQ4_0> k_fir(kLen * 4u);
        QuantizeSharedKvBf16ToQ4_0(k_bf.data(), 1u, kLen, kDim, k_plain.data(), true, false, 1.0F, true);
        QuantizeSharedKvBf16ToQ4_0(k_bf.data(), 1u, kLen, kDim, k_fir.data(), true, true, 0.0F, true);

        auto decode_rows = [&](const std::vector<SharedKvBlockQ4_0>& blks, bool fir) {
            std::vector<float> out(kLen * kDim);
            for (std::size_t r = 0; r < kLen; ++r) {
                float tx[kDim];
                for (std::size_t b = 0; b < 4u; ++b) {
                    const auto& blk = blks[r * 4u + b];
                    const float d = Fp16ToFp32(blk.d_f16);
                    for (std::size_t j = 0; j < 16u; ++j) {
                        tx[b * 32u + j] = static_cast<float>(static_cast<int>(blk.qs[j] & 0x0Fu) - 8) * d;
                        tx[b * 32u + j + 16u] = static_cast<float>(static_cast<int>(blk.qs[j] >> 4u) - 8) * d;
                    }
                }
                ApplyFirHad32Transform128(tx, out.data() + r * kDim, true, fir, false);
            }
            return out;
        };
        const auto dec_plain = decode_rows(k_plain, false);
        const auto dec_fir = decode_rows(k_fir, true);
        const double scale = 1.0 / std::sqrt(static_cast<double>(kDim));

        auto mean_kl = [&](const std::vector<float>& dec) {
            double total_kl = 0.0;
            std::vector<double> s_ref(kLen), s_hat(kLen), p(kLen);
            for (std::size_t q = 0; q < kQ; ++q) {
                double m_ref = -1e300;
                double m_hat = -1e300;
                for (std::size_t t = 0; t < kLen; ++t) {
                    double dr = 0.0;
                    double dh = 0.0;
                    for (std::size_t d = 0; d < kDim; ++d) {
                        const double qv = q_fp[q * kDim + d];
                        dr += qv * Bf16ToFp32(k_bf[t * kDim + d]);
                        dh += qv * dec[t * kDim + d];
                    }
                    s_ref[t] = dr * scale;
                    s_hat[t] = dh * scale;
                    m_ref = std::max(m_ref, s_ref[t]);
                    m_hat = std::max(m_hat, s_hat[t]);
                }
                double z_ref = 0.0;
                double z_hat = 0.0;
                for (std::size_t t = 0; t < kLen; ++t) {
                    p[t] = std::exp(s_ref[t] - m_ref);
                    z_ref += p[t];
                    z_hat += std::exp(s_hat[t] - m_hat);
                }
                const double log_z_ref = m_ref + std::log(z_ref);
                const double log_z_hat = m_hat + std::log(z_hat);
                for (std::size_t t = 0; t < kLen; ++t) {
                    const double pt = p[t] / z_ref;
                    total_kl += pt * ((s_ref[t] - log_z_ref) - (s_hat[t] - log_z_hat));
                }
            }
            return total_kl / static_cast<double>(kQ);
        };
        const double kl_plain = mean_kl(dec_plain);
        const double kl_fir = mean_kl(dec_fir);
        const double reduction = 1.0 - (kl_fir / std::max(kl_plain, 1e-12));
        MESSAGE("FIR-Had32-Q4_0 KL=" << kl_fir << " vs Had32-Q4_0 KL=" << kl_plain << " reduction=" << (reduction * 100.0) << "%");
        CHECK(reduction >= 0.30);
    }

    // 5. 1T vs 4T Split-K equivalence and AVX2 vs scalar equivalence (with private BF16 suffix!).
    {
        SharedPrefixGqaGeometry geom{8u, 16u, 4u, kDim, 1024u, 256u};
        const auto q = MakeRandomBf16(geom.num_agents * geom.num_q_heads * kDim, 13404u);
        const auto k_bf = MakeRandomBf16(geom.num_kv_heads * geom.shared_len * kDim, 13405u);
        const auto v_bf = MakeRandomBf16(geom.num_kv_heads * geom.shared_len * kDim, 13406u);
        std::vector<SharedKvBlockQ4_0> k_q4(geom.num_kv_heads * geom.shared_len * 4u);
        std::vector<SharedKvBlockQ4_0> v_q4(geom.num_kv_heads * geom.shared_len * 4u);
        QuantizeSharedKvBf16ToQ4_0(k_bf.data(), geom.num_kv_heads, geom.shared_len, kDim, k_q4.data(), true, true, 0.0F, true);
        QuantizeSharedKvBf16ToQ4_0(v_bf.data(), geom.num_kv_heads, geom.shared_len, kDim, v_q4.data(), true, true, 0.0F, true);

        std::vector<std::vector<std::uint16_t>> ks(geom.num_agents);
        std::vector<std::vector<std::uint16_t>> vs(geom.num_agents);
        std::vector<const std::uint16_t*> kp(geom.num_agents);
        std::vector<const std::uint16_t*> vp(geom.num_agents);
        std::vector<std::size_t> suf_lens(geom.num_agents, 19u);
        for (std::size_t a = 0; a < geom.num_agents; ++a) {
            ks[a] = MakeRandomBf16(geom.num_kv_heads * suf_lens[a] * kDim, static_cast<std::uint32_t>(13500u + a));
            vs[a] = MakeRandomBf16(geom.num_kv_heads * suf_lens[a] * kDim, static_cast<std::uint32_t>(13600u + a));
            kp[a] = ks[a].data();
            vp[a] = vs[a].data();
        }

        const std::size_t out_n = geom.num_agents * geom.num_q_heads * kDim;
        std::vector<float> out_1t_avx(out_n), out_1t_scl(out_n), out_4t_avx(out_n), out_8t_splitk(out_n);
        GqaDecodeThreadPool pool4(4u);
        GqaDecodeThreadPool pool8(8u);  // 8 threads > 4 KV heads triggers Split-K!
        REQUIRE(ExecuteSharedPrefixGqaDecodeQ4_0(geom, q.data(), k_q4.data(), v_q4.data(), kp, vp, suf_lens,
                                                 nullptr, out_1t_avx.data(), true, true, nullptr, true));
        REQUIRE(ExecuteSharedPrefixGqaDecodeQ4_0(geom, q.data(), k_q4.data(), v_q4.data(), kp, vp, suf_lens,
                                                 nullptr, out_1t_scl.data(), true, true, nullptr, false));
        REQUIRE(ExecuteSharedPrefixGqaDecodeQ4_0(geom, q.data(), k_q4.data(), v_q4.data(), kp, vp, suf_lens,
                                                 nullptr, out_4t_avx.data(), true, true, &pool4, true));
        REQUIRE(ExecuteSharedPrefixGqaDecodeQ4_0(geom, q.data(), k_q4.data(), v_q4.data(), kp, vp, suf_lens,
                                                 nullptr, out_8t_splitk.data(), true, true, &pool8, true));
        for (std::size_t i = 0; i < out_n; ++i) {
            CHECK(out_1t_avx[i] == doctest::Approx(out_1t_scl[i]).epsilon(1e-4));
            CHECK(out_4t_avx[i] == doctest::Approx(out_1t_avx[i]).epsilon(1e-5));
            CHECK(out_8t_splitk[i] == doctest::Approx(out_1t_avx[i]).epsilon(1e-4));
        }
    }

    // 6. Round-2 regression: FP16 scale overflow on |x| in (524032, 595491] (alpha=1.0 -> +/-Inf -> 0*Inf=NaN)
    //    plus alpha range & ComputeFusedKvBytesQ4_0 dim guards.
    {
        std::vector<std::uint16_t> bf_big(32u, Fp32ToBf16Rne(1.0F));
        bf_big[0] = Fp32ToBf16Rne(560000.0F);
        SharedKvBlockQ4_0 blk_avx{};
        SharedKvBlockQ4_0 blk_scl{};
        // Plain Q4_0 (no Hadamard) keeps x[0] = 560000.0F directly in the block extremum.
        QuantizeSharedKvBf16ToQ4_0(bf_big.data(), 1u, 1u, 32u, &blk_avx,
                                   /*apply_hadamard32=*/false, /*use_fir_interleave=*/false, 0.0F, true);
        QuantizeSharedKvBf16ToQ4_0(bf_big.data(), 1u, 1u, 32u, &blk_scl,
                                   /*apply_hadamard32=*/false, /*use_fir_interleave=*/false, 0.0F, false);
        CHECK(blk_avx.d_f16 == blk_scl.d_f16);
        CHECK(std::memcmp(blk_avx.qs, blk_scl.qs, 16u) == 0);
        // Scale must be strictly finite (alpha=0.88 gives -61600 <= 65504, avoiding Inf/NaN!).
        const float d_avx = Fp16ToFp32(blk_avx.d_f16);
        CHECK(std::isfinite(d_avx));
        CHECK(std::fabs(d_avx) < 65504.0F);
        for (std::size_t j = 0; j < 16u; ++j) {
            const float lo = static_cast<float>(static_cast<int>(blk_avx.qs[j] & 0x0Fu) - 8) * d_avx;
            const float hi = static_cast<float>(static_cast<int>(blk_avx.qs[j] >> 4u) - 8) * d_avx;
            CHECK(std::isfinite(lo));
            CHECK(std::isfinite(hi));
        }

        // All-3-overflow extreme finite input (|x| = 1e6F) must clamp to finite +/-65504.0F (zero Inf/NaN).
        std::vector<std::uint16_t> bf_huge(32u, Fp32ToBf16Rne(0.0F));
        bf_huge[0] = Fp32ToBf16Rne(1000000.0F);
        SharedKvBlockQ4_0 blk_h_avx{};
        SharedKvBlockQ4_0 blk_h_scl{};
        QuantizeSharedKvBf16ToQ4_0(bf_huge.data(), 1u, 1u, 32u, &blk_h_avx, false, false, 0.0F, true);
        QuantizeSharedKvBf16ToQ4_0(bf_huge.data(), 1u, 1u, 32u, &blk_h_scl, false, false, 0.0F, false);
        CHECK(std::isfinite(Fp16ToFp32(blk_h_avx.d_f16)));
        CHECK(blk_h_avx.d_f16 == blk_h_scl.d_f16);
        CHECK(std::fabs(Fp16ToFp32(blk_h_avx.d_f16)) == doctest::Approx(65504.0F));

        // Invalid alpha guard leaves sentinel block untouched.
        SharedKvBlockQ4_0 sentinel{};
        sentinel.d_f16 = 0x1234u;
        QuantizeSharedKvBf16ToQ4_0(bf_big.data(), 1u, 1u, 32u, &sentinel, false, false, -0.1F, true);
        CHECK(sentinel.d_f16 == 0x1234u);
        QuantizeSharedKvBf16ToQ4_0(bf_big.data(), 1u, 1u, 32u, &sentinel, false, false, 1.5F, true);
        CHECK(sentinel.d_f16 == 0x1234u);
        QuantizeSharedKvBf16ToQ4_0(bf_big.data(), 1u, 1u, 32u, &sentinel, false, false,
                                   std::numeric_limits<float>::quiet_NaN(), true);
        CHECK(sentinel.d_f16 == 0x1234u);

        // ComputeFusedKvBytesQ4_0 rejects head_dim == 0 or not divisible by 32.
        std::vector<std::size_t> suf1(1u, 4u);
        CHECK(ComputeFusedKvBytesQ4_0(SharedPrefixGqaGeometry{1u, 1u, 1u, 0u, 16u, 16u}, suf1) == 0u);
        CHECK(ComputeFusedKvBytesQ4_0(SharedPrefixGqaGeometry{1u, 1u, 1u, 48u, 16u, 16u}, suf1) == 0u);
    }
}

}  // namespace sonder::backends::llamacpp
