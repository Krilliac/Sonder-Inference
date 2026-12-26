#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "routed_moe_swiglu.hpp"

namespace lc = sonder::backends::llamacpp;

namespace {

struct XorShift32 {
    std::uint32_t state = 0x491ec4a7u;
    float uniform() noexcept {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return static_cast<float>(state >> 8) * 0x1p-24F;
    }
    float draw() noexcept { return 2.0F * (uniform() + uniform() + uniform() - 1.5F); }
};

double ComputeMaxUlpExp2(float x, float got) {
    const double ref = std::exp2(static_cast<double>(x));
    const double exp_floor = (ref <= 0.0) ? -126.0 : std::max(-126.0, std::floor(std::log2(ref)));
    const double ulp = std::ldexp(1.0, static_cast<int>(exp_floor) - 23);
    return std::fabs(static_cast<double>(got) - ref) / ulp;
}

}  // namespace

TEST_CASE("routed_moe_swiglu: exp2 ULP bound, underflow safety, NaN propagation, and scalar==AVX2 bit-exactness") {
    const bool has_avx2 = lc::HasRoutedMoeAvx2Support();
    REQUIRE(has_avx2);  // Expected on x64 AVX2/FMA/F16C test hosts

    // Check sampled points across [-150, 0] including subnormal transition around -126 and exact integers.
    double max_ulp = 0.0;
    float worst_x = 0.0F;
    std::vector<float> xs;
    xs.reserve(8 * 2048);
    for (int i = 0; i < 8 * 2048; ++i) {
        const float x = -150.0F * static_cast<float>(i) / static_cast<float>(8 * 2048 - 1);
        xs.push_back(x);
    }
    // Add critical boundary values.
    xs[0] = 0.0F;
    xs[1] = -0.49823278188705444F;
    xs[2] = -125.999F;
    xs[3] = -126.0F;
    xs[4] = -126.5F;
    xs[5] = -140.0F;
    xs[6] = -149.0F;
    xs[7] = -150.0F;

    for (std::size_t off = 0; off < xs.size(); off += 8) {
        float y_avx[8]{};
        float y_sca[8]{};
        lc::RoutedMoeExp2Neg8(xs.data() + off, y_avx, true);
        lc::RoutedMoeExp2Neg8(xs.data() + off, y_sca, false);
        for (int j = 0; j < 8; ++j) {
            CHECK(std::bit_cast<std::uint32_t>(y_avx[j]) == std::bit_cast<std::uint32_t>(y_sca[j]));
            CHECK(std::isfinite(y_avx[j]));
            const double ulp = ComputeMaxUlpExp2(xs[off + static_cast<std::size_t>(j)], y_avx[j]);
            if (ulp > max_ulp) {
                max_ulp = ulp;
                worst_x = xs[off + static_cast<std::size_t>(j)];
            }
        }
    }
    INFO("max_ulp=" << max_ulp << " at x=" << worst_x);
    CHECK(max_ulp < 1.06);

    // NaN propagation + extreme SwiGLU inputs.
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float g[8] = {qnan, 1.0F, -200.0F, 200.0F, 0.0F, -0.0F, -12.5F, 12.5F};
    const float u[8] = {1.0F, qnan, 3.0F, 3.0F, 5.0F, -5.0F, -2.0F, 2.0F};
    float h_avx[8]{};
    float h_sca[8]{};
    lc::RoutedMoeSwiGluProduct8(g, u, h_avx, true);
    lc::RoutedMoeSwiGluProduct8(g, u, h_sca, false);
    CHECK(std::isnan(h_avx[0]));
    CHECK(std::isnan(h_sca[0]));
    CHECK(std::isnan(h_avx[1]));
    CHECK(std::isnan(h_sca[1]));
    for (int j = 2; j < 8; ++j) {
        CHECK(std::bit_cast<std::uint32_t>(h_avx[j]) == std::bit_cast<std::uint32_t>(h_sca[j]));
    }
    CHECK(h_avx[2] == 0.0F);
    CHECK(h_avx[3] == doctest::Approx(600.0F));
    CHECK(h_avx[4] == 0.0F);
    CHECK(h_avx[5] == 0.0F);
}

TEST_CASE("routed_moe_swiglu: Q8 edge cases (zeros, ties, subnormal scales, extreme signs)") {
    auto check_case = [](const float (&in)[32]) {
        lc::RoutedMoeQ8 q_avx{};
        lc::RoutedMoeQ8 q_sca{};
        lc::RoutedMoeQuantizeQ8(in, &q_avx, true);
        lc::RoutedMoeQuantizeQ8(in, &q_sca, false);
        CHECK(std::bit_cast<std::uint32_t>(q_avx.d) == std::bit_cast<std::uint32_t>(q_sca.d));
        CHECK(std::memcmp(q_avx.code, q_sca.code, 32) == 0);
        for (int i = 0; i < 32; ++i) {
            CHECK(q_avx.code[i] >= -127);
            CHECK(q_avx.code[i] <= 127);
        }
    };

    float zeros[32]{};
    check_case(zeros);

    float tiny[32]{};
    for (int i = 0; i < 32; ++i) {
        tiny[i] = (i % 2 == 0) ? 1.0e-37F : -1.0e-37F;
    }
    check_case(tiny);

    float ties[32]{};
    for (int i = 0; i < 32; ++i) {
        ties[i] = static_cast<float>(i - 16) * 0.5F;
    }
    ties[0] = -127.0F;
    ties[31] = 127.0F;
    check_case(ties);
}

TEST_CASE("routed_moe_swiglu: B3 coupled-scale MSE reduction, scalar==AVX2 bit-exactness, and 1T==4T parity") {
    constexpr int D = 64;
    constexpr int H = 96;
    constexpr int E = 4;
    constexpr int M = 8;

    XorShift32 rng;
    std::vector<std::vector<float>> gates(E), ups(E), downs(E);
    std::vector<const float*> gate_ptrs(E), up_ptrs(E), down_ptrs(E);
    const float inv_d = 1.0F / std::sqrt(static_cast<float>(D));
    const float inv_h = 1.0F / std::sqrt(static_cast<float>(H));
    for (int e = 0; e < E; ++e) {
        gates[static_cast<std::size_t>(e)].resize(H * D);
        ups[static_cast<std::size_t>(e)].resize(H * D);
        downs[static_cast<std::size_t>(e)].resize(D * H);
        for (float& v : gates[static_cast<std::size_t>(e)]) v = rng.draw() * inv_d;
        for (float& v : ups[static_cast<std::size_t>(e)]) v = rng.draw() * inv_d;
        for (float& v : downs[static_cast<std::size_t>(e)]) v = rng.draw() * inv_h;
        gate_ptrs[static_cast<std::size_t>(e)] = gates[static_cast<std::size_t>(e)].data();
        up_ptrs[static_cast<std::size_t>(e)] = ups[static_cast<std::size_t>(e)].data();
        down_ptrs[static_cast<std::size_t>(e)] = downs[static_cast<std::size_t>(e)].data();
    }

    // Correlated latent-factor calibration & held-out inputs.
    std::vector<float> factor_map(8 * D);
    for (float& v : factor_map) v = rng.draw();
    auto gen_tokens = [&](int count) {
        std::vector<float> x(static_cast<std::size_t>(count * D), 0.0F);
        for (int t = 0; t < count; ++t) {
            float z[8];
            for (float& zv : z) zv = rng.draw();
            for (int d = 0; d < D; ++d) {
                float s = 0.0F;
                for (int f = 0; f < 8; ++f) s += z[f] * factor_map[static_cast<std::size_t>(f * D + d)];
                x[static_cast<std::size_t>(t * D + d)] = 0.35F * s + 0.34F * rng.draw();
            }
        }
        return x;
    };
    const std::vector<float> calib_x = gen_tokens(lc::kRoutedMoeCal);
    const std::vector<float> heldout_x = gen_tokens(M);

    std::vector<float> route_sq(E * lc::kRoutedMoeCal, 0.0F);
    for (int t = 0; t < lc::kRoutedMoeCal; ++t) {
        route_sq[static_cast<std::size_t>(0 * lc::kRoutedMoeCal + t)] = 1.0F;
        const int e1 = 1 + (t % 3);
        const int e2 = 1 + ((t + 1) % 3);
        route_sq[static_cast<std::size_t>(e1 * lc::kRoutedMoeCal + t)] = 0.64F;
        route_sq[static_cast<std::size_t>(e2 * lc::kRoutedMoeCal + t)] = 0.36F;
    }

    lc::RoutedMoeLayerPacked layer_rtn_avx;
    lc::RoutedMoeLayerPacked layer_rtn_sca;
    std::string err;
    REQUIRE(lc::PackRoutedMoeLayerRtn(D, H, E, gate_ptrs, up_ptrs, down_ptrs, layer_rtn_avx, &err, true));
    REQUIRE(lc::PackRoutedMoeLayerRtn(D, H, E, gate_ptrs, up_ptrs, down_ptrs, layer_rtn_sca, &err, false));

    for (int e = 0; e < E; ++e) {
        const auto ei = static_cast<std::size_t>(e);
        REQUIRE(std::memcmp(layer_rtn_avx.experts[ei].gate_up.data(),
                            layer_rtn_sca.experts[ei].gate_up.data(),
                            layer_rtn_avx.experts[ei].gate_up.size() * sizeof(lc::RoutedMoePair)) == 0);
        REQUIRE(std::memcmp(layer_rtn_avx.experts[ei].down.data(),
                            layer_rtn_sca.experts[ei].down.data(),
                            layer_rtn_avx.experts[ei].down.size() * sizeof(lc::RoutedMoePanel)) == 0);
    }

    lc::RoutedMoeLayerPacked layer_b3_avx = layer_rtn_avx;
    lc::RoutedMoeLayerPacked layer_b3_sca = layer_rtn_sca;
    lc::RoutedMoeFitResult fit_avx{};
    lc::RoutedMoeFitResult fit_sca{};
    REQUIRE(lc::FitRoutedMoeLayerCoupledScales(layer_b3_avx, gate_ptrs, up_ptrs, calib_x.data(),
                                               route_sq.data(), fit_avx, &err, true));
    REQUIRE(lc::FitRoutedMoeLayerCoupledScales(layer_b3_sca, gate_ptrs, up_ptrs, calib_x.data(),
                                               route_sq.data(), fit_sca, &err, false));
    CHECK(fit_avx.changed > 0);
    CHECK(fit_avx.after < fit_avx.before);
    CHECK(fit_avx.changed == fit_sca.changed);
    for (int e = 0; e < E; ++e) {
        const auto ei = static_cast<std::size_t>(e);
        CHECK(std::memcmp(layer_b3_avx.experts[ei].gate_up.data(),
                          layer_b3_sca.experts[ei].gate_up.data(),
                          layer_b3_avx.experts[ei].gate_up.size() * sizeof(lc::RoutedMoePair)) == 0);
    }

    // Measure calibration/product MSE vs FP64 reference before and after B3.
    auto product_mse = [&](const lc::RoutedMoeLayerPacked& layer, const std::vector<float>& xs) {
        const int n_tok = static_cast<int>(xs.size()) / D;
        const int nb_d = D / 32;
        double se = 0.0;
        std::size_t count = 0u;
        std::vector<lc::RoutedMoeQ8> xq(static_cast<std::size_t>(nb_d));
        std::vector<float> got_h(H);
        for (int t = 0; t < n_tok; ++t) {
            for (int b = 0; b < nb_d; ++b) {
                lc::RoutedMoeQuantizeQ8(xs.data() + static_cast<std::size_t>(t * D + b * 32), &xq[static_cast<std::size_t>(b)], true);
            }
            for (int e = 0; e < E; ++e) {
                const auto ei = static_cast<std::size_t>(e);
                for (int tile = 0; tile < H / 32; ++tile) {
                    lc::RoutedMoeFusedPairProbe(
                        layer.experts[ei].gate_up.data() + static_cast<std::size_t>(tile * 4 * nb_d),
                        xq.data(), nb_d, got_h.data() + static_cast<std::size_t>(tile * 32), true);
                }
                for (int r = 0; r < H; ++r) {
                    double gd = 0.0;
                    double ud = 0.0;
                    for (int c = 0; c < D; ++c) {
                        const double xv = xs[static_cast<std::size_t>(t * D + c)];
                        gd += static_cast<double>(gates[ei][static_cast<std::size_t>(r * D + c)]) * xv;
                        ud += static_cast<double>(ups[ei][static_cast<std::size_t>(r * D + c)]) * xv;
                    }
                    const double ref = (gd / (1.0 + std::exp(-gd))) * ud;
                    const double diff = static_cast<double>(got_h[static_cast<std::size_t>(r)]) - ref;
                    se += diff * diff;
                    ++count;
                }
            }
        }
        return se / static_cast<double>(count);
    };
    const double mse_b2_cal = product_mse(layer_rtn_avx, calib_x);
    const double mse_b3_cal = product_mse(layer_b3_avx, calib_x);
    INFO("cal product MSE: B2=" << mse_b2_cal << " B3=" << mse_b3_cal);
    CHECK(mse_b3_cal < mse_b2_cal);

    // Evaluate fused layer: AVX2 1T == AVX2 4T == Scalar 1T (0 bit diff).
    std::vector<lc::RoutedMoeTokenRoute> routes(M);
    for (int t = 0; t < M; ++t) {
        routes[static_cast<std::size_t>(t)].shared_weight = 1.0F;
        const int e1 = 1 + (t % 3);
        const int e2 = 1 + ((t + 1) % 3);
        routes[static_cast<std::size_t>(t)].routed_ids = {std::min(e1, e2), std::max(e1, e2)};
        routes[static_cast<std::size_t>(t)].routed_weights = {0.6F, 0.4F};
    }
    lc::RoutedMoeWorkspace ws;
    lc::RoutedMoeTeam team(4);
    std::vector<float> y_1t(M * D, 0.0F);
    std::vector<float> y_2t(M * D, 0.0F);
    std::vector<float> y_4t(M * D, 0.0F);
    std::vector<float> y_sca(M * D, 0.0F);
    REQUIRE(lc::EvaluateRoutedMoeLayerFused(layer_b3_avx, heldout_x.data(), routes, ws, y_1t.data(), nullptr, 1, &err, true));
    REQUIRE(lc::EvaluateRoutedMoeLayerFused(layer_b3_avx, heldout_x.data(), routes, ws, y_2t.data(), &team, 2, &err, true));
    REQUIRE(lc::EvaluateRoutedMoeLayerFused(layer_b3_avx, heldout_x.data(), routes, ws, y_4t.data(), &team, 4, &err, true));
    REQUIRE(lc::EvaluateRoutedMoeLayerFused(layer_b3_avx, heldout_x.data(), routes, ws, y_sca.data(), nullptr, 1, &err, false));
    CHECK(std::memcmp(y_1t.data(), y_2t.data(), y_1t.size() * sizeof(float)) == 0);
    CHECK(std::memcmp(y_1t.data(), y_4t.data(), y_1t.size() * sizeof(float)) == 0);
    CHECK(std::memcmp(y_1t.data(), y_sca.data(), y_1t.size() * sizeof(float)) == 0);

    // Verify ScopedForceRoutedMoeScalarForTest also forces scalar path cleanly.
    {
        lc::ScopedForceRoutedMoeScalarForTest guard(true);
        CHECK_FALSE(lc::HasRoutedMoeAvx2Support());
    }
    CHECK(lc::HasRoutedMoeAvx2Support());
}
