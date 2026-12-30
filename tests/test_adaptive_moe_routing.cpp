#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <vector>

#include "adaptive_moe_routing.hpp"

namespace {

namespace am = sonder::backends::llamacpp::adaptive_moe;

struct ReferenceSelection {
    std::vector<int> ids;
    std::vector<double> weights;
    double mass = 0.0;
    bool threshold_met = false;
};

ReferenceSelection ReferenceOracle(std::span<const float> values, float p, int min_k = 1,
                                   int max_k = 4, bool from_logits = true) {
    std::vector<double> unnorm(values.size(), 0.0);
    if (from_logits) {
        const float peak = *std::max_element(values.begin(), values.end());
        for (std::size_t i = 0; i < values.size(); ++i) {
            unnorm[i] = std::exp(static_cast<double>(values[i] - peak));
        }
    } else {
        for (std::size_t i = 0; i < values.size(); ++i) {
            unnorm[i] = static_cast<double>(values[i]);
        }
    }
    const double total = std::accumulate(unnorm.begin(), unnorm.end(), 0.0);
    std::vector<double> probs(values.size(), 0.0);
    for (std::size_t i = 0; i < values.size(); ++i) {
        probs[i] = unnorm[i] / total;
    }
    std::vector<int> order(values.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return probs[static_cast<std::size_t>(a)] > probs[static_cast<std::size_t>(b)];
    });

    ReferenceSelection out;
    const int limit = std::min(max_k, static_cast<int>(values.size()));
    for (int i = 0; i < limit; ++i) {
        const int id = order[static_cast<std::size_t>(i)];
        out.ids.push_back(id);
        out.mass += probs[static_cast<std::size_t>(id)];
        if (static_cast<int>(out.ids.size()) >= min_k && out.mass >= static_cast<double>(p)) {
            break;
        }
    }
    if (static_cast<int>(out.ids.size()) == static_cast<int>(values.size())) {
        out.mass = 1.0;
    }
    out.threshold_met = out.mass >= static_cast<double>(p);
    for (int id : out.ids) {
        const double prob = probs[static_cast<std::size_t>(id)];
        out.weights.push_back(out.ids.size() == 1u ? prob : (prob / out.mass));
    }
    return out;
}

void CheckParity(const am::Selection& got, const ReferenceSelection& expected) {
    REQUIRE(got.count == static_cast<int>(expected.ids.size()));
    for (int i = 0; i < am::kMaxSelected; ++i) {
        if (i < got.count) {
            CHECK(got.ids[static_cast<std::size_t>(i)] == expected.ids[static_cast<std::size_t>(i)]);
            CHECK(got.weights[static_cast<std::size_t>(i)] ==
                  doctest::Approx(expected.weights[static_cast<std::size_t>(i)]).epsilon(2e-6));
        } else {
            CHECK(got.ids[static_cast<std::size_t>(i)] == -1);
            CHECK(got.weights[static_cast<std::size_t>(i)] == 0.0F);
        }
    }
    CHECK(got.selected_mass == doctest::Approx(expected.mass).epsilon(2e-6));
    CHECK(got.threshold_met == expected.threshold_met);
}

}  // namespace

TEST_CASE("adaptive_moe_routing: Wave-31 hand distributions, ties, bounds, and p=1 full mass") {
    const std::array<std::array<float, 8>, 3> rows{{
        {{0.80F, 0.12F, 0.03F, 0.02F, 0.01F, 0.01F, 0.005F, 0.005F}},
        {{0.40F, 0.20F, 0.16F, 0.10F, 0.05F, 0.04F, 0.03F, 0.02F}},
        {{0.125F, 0.125F, 0.125F, 0.125F, 0.125F, 0.125F, 0.125F, 0.125F}},
    }};
    struct SweepCase {
        float p;
        std::array<int, 3> counts;
    };
    for (const SweepCase& tc : {SweepCase{0.75F, {1, 3, 4}},
                                SweepCase{0.85F, {2, 4, 4}},
                                SweepCase{0.90F, {2, 4, 4}}}) {
        for (std::size_t r = 0; r < rows.size(); ++r) {
            std::array<float, 8> logits{};
            for (std::size_t i = 0; i < 8u; ++i) {
                logits[i] = std::log(rows[r][i]);
            }
            am::Selection out{};
            REQUIRE(am::SelectLogits(logits, am::Policy{tc.p, 1, 4}, out));
            CHECK(out.count == tc.counts[r]);
            CheckParity(out, ReferenceOracle(logits, tc.p, 1, 4, /*from_logits=*/true));
        }
    }

    // Exact threshold boundary and ascending low-ID tie order.
    {
        const std::array<float, 4> probs{0.5F, 0.25F, 0.125F, 0.125F};
        am::Selection out{};
        REQUIRE(am::SelectProbabilities(probs, am::Policy{0.75F, 1, 4}, out));
        CHECK(out.count == 2);
        CHECK(out.ids == std::array<int, 4>{0, 1, -1, -1});
        CHECK(out.selected_mass == doctest::Approx(0.75F));
        CHECK(out.threshold_met);

        const std::array<float, 8> tied_logits{};
        REQUIRE(am::SelectLogits(tied_logits, am::Policy{0.30F, 1, 4}, out));
        CHECK(out.ids == std::array<int, 4>{0, 1, 2, -1});
        CheckParity(out, ReferenceOracle(tied_logits, 0.30F, 1, 4, /*from_logits=*/true));
    }

    // min_k / max_k clamping and 4-expert cap shortfall.
    {
        const std::array<float, 4> high{0.94F, 0.02F, 0.02F, 0.02F};
        const std::array<float, 4> uniform4{0.25F, 0.25F, 0.25F, 0.25F};
        am::Selection out{};
        REQUIRE(am::SelectProbabilities(high, am::Policy{0.90F, 2, 3}, out));
        CHECK(out.count == 2);
        CheckParity(out, ReferenceOracle(high, 0.90F, 2, 3, /*from_logits=*/false));

        REQUIRE(am::SelectProbabilities(uniform4, am::Policy{0.90F, 2, 3}, out));
        CHECK(out.count == 3);
        CHECK_FALSE(out.threshold_met);
        CheckParity(out, ReferenceOracle(uniform4, 0.90F, 2, 3, /*from_logits=*/false));

        const std::array<float, 8> uniform8{0.125F, 0.125F, 0.125F, 0.125F,
                                            0.125F, 0.125F, 0.125F, 0.125F};
        REQUIRE(am::SelectProbabilities(uniform8, am::Policy{0.90F, 1, 4}, out));
        CHECK(out.count == 4);
        CHECK(out.selected_mass == doctest::Approx(0.5F));
        CHECK_FALSE(out.threshold_met);
    }

    // p=1 with all candidates selected reports full mass despite FP32 rounding.
    {
        const std::array<float, 4> probs{1.0F, 1.0F, 1.0F, 9.0F};
        am::Selection out{};
        REQUIRE(am::SelectProbabilities(probs, am::Policy{1.0F, 1, 4}, out));
        CHECK(out.count == 4);
        CHECK(out.ids == std::array<int, 4>{3, 0, 1, 2});
        CHECK(out.selected_mass == 1.0F);
        CHECK(out.threshold_met);
        const float wsum = out.weights[0] + out.weights[1] + out.weights[2] + out.weights[3];
        CHECK(wsum == doctest::Approx(1.0F));
    }

    // Raw k=1 router probability vs renormalized k>=2 blend.
    {
        const std::array<float, 3> p1{0.80F, 0.12F, 0.08F};
        am::Selection one{};
        REQUIRE(am::SelectProbabilities(p1, am::Policy{0.75F, 1, 3}, one));
        CHECK(one.count == 1);
        CHECK(one.weights[0] == doctest::Approx(0.80F));

        const std::array<float, 3> p2{0.50F, 0.30F, 0.20F};
        am::Selection two{};
        REQUIRE(am::SelectProbabilities(p2, am::Policy{0.75F, 1, 3}, two));
        CHECK(two.count == 2);
        CHECK((two.weights[0] + two.weights[1]) == doctest::Approx(1.0F));
    }
}

TEST_CASE("adaptive_moe_routing: random logit sweep, invalid inputs, and relaxed atomic counters") {
    std::uint32_t state = 271828u;
    auto next_logit = [&]() noexcept -> float {
        state ^= state << 13u;
        state ^= state >> 17u;
        state ^= state << 5u;
        return (static_cast<float>(state & 65535u) / 65535.0F) * 10.0F - 5.0F;
    };

    for (int experts : {1, 3, 4, 8, 16}) {
        const int max_k = std::min(4, experts);
        for (float p : {0.50F, 0.75F, 0.85F, 0.90F, 1.0F}) {
            for (int trial = 0; trial < 6; ++trial) {
                std::vector<float> logits(static_cast<std::size_t>(experts));
                for (float& v : logits) v = next_logit();
                am::Selection got{};
                REQUIRE(am::SelectLogits(logits, am::Policy{p, 1, max_k}, got));
                CheckParity(got, ReferenceOracle(logits, p, 1, max_k, /*from_logits=*/true));
            }
        }
    }

    // Invalid input rejection cases.
    {
        am::Selection out{};
        const std::array<float, 4> ok4{1.0F, 2.0F, 3.0F, 4.0F};
        CHECK_FALSE(am::SelectLogits(std::span<const float>{}, am::Policy{0.75F, 1, 4}, out));
        CHECK_FALSE(am::SelectLogits(ok4, am::Policy{0.0F, 1, 4}, out));
        CHECK_FALSE(am::SelectLogits(ok4, am::Policy{-0.1F, 1, 4}, out));
        CHECK_FALSE(am::SelectLogits(ok4, am::Policy{1.01F, 1, 4}, out));
        CHECK_FALSE(am::SelectLogits(ok4, am::Policy{0.75F, 0, 4}, out));
        CHECK_FALSE(am::SelectLogits(ok4, am::Policy{0.75F, 3, 2}, out));
        CHECK_FALSE(am::SelectLogits(ok4, am::Policy{0.75F, 1, 5}, out));
        const std::array<float, 3> ok3{1.0F, 2.0F, 3.0F};
        CHECK_FALSE(am::SelectLogits(ok3, am::Policy{0.75F, 1, 4}, out));

        std::array<float, 4> nan_v = ok4;
        nan_v[0] = std::numeric_limits<float>::quiet_NaN();
        CHECK_FALSE(am::SelectLogits(nan_v, am::Policy{0.75F, 1, 4}, out));

        std::array<float, 4> inf_v = ok4;
        inf_v[1] = std::numeric_limits<float>::infinity();
        CHECK_FALSE(am::SelectLogits(inf_v, am::Policy{0.75F, 1, 4}, out));

        const std::array<float, 4> neg_p{0.4F, -0.1F, 0.4F, 0.3F};
        CHECK_FALSE(am::SelectProbabilities(neg_p, am::Policy{0.75F, 1, 4}, out));

        const std::array<float, 4> zero_p{};
        CHECK_FALSE(am::SelectProbabilities(zero_p, am::Policy{0.75F, 1, 4}, out));

        const std::array<float, 17> too_many{};
        CHECK_FALSE(am::SelectProbabilities(too_many, am::Policy{0.75F, 1, 4}, out));
    }

    // Counters and Snapshot semantics.
    {
        am::Counters counters;
        const am::Snapshot before = counters.Read();
        CHECK(before.tokens == 0u);
        CHECK(before.MeanActiveExpertsPerToken() == 0.0);

        const std::array<std::array<float, 8>, 4> rows{{
            {{0.90F, 0.05F, 0.03F, 0.02F, 0.0F, 0.0F, 0.0F, 0.0F}},
            {{0.50F, 0.30F, 0.10F, 0.10F, 0.0F, 0.0F, 0.0F, 0.0F}},
            {{0.40F, 0.30F, 0.20F, 0.10F, 0.0F, 0.0F, 0.0F, 0.0F}},
            {{0.125F, 0.125F, 0.125F, 0.125F, 0.125F, 0.125F, 0.125F, 0.125F}},
        }};
        const std::array<am::Policy, 4> policies{{
            {0.75F, 1, 4},
            {0.75F, 1, 4},
            {0.80F, 1, 4},
            {0.75F, 1, 4},
        }};
        std::array<am::Selection, 4> selected{};
        for (std::size_t i = 0; i < 4u; ++i) {
            const std::size_t n = (i == 3u) ? 8u : 4u;
            REQUIRE(am::SelectProbabilities(std::span<const float>(rows[i].data(), n),
                                            policies[i], selected[i]));
        }
        counters.ObserveBatch(selected);
        const am::Snapshot after = counters.Read();
        CHECK(after.tokens == 4u);
        CHECK(after.active_experts == 10u);
        CHECK(after.one_expert_fast_path_hits == 1u);
        CHECK(after.deep_blend_hits == 2u);
        CHECK(after.threshold_shortfall_hits == 1u);
        CHECK(after.MeanActiveExpertsPerToken() == doctest::Approx(2.5));

        // Malformed route batch (count == 0) is rejected without corrupting counters.
        std::array<am::Selection, 1> invalid_batch{};
        counters.ObserveBatch(invalid_batch);
        CHECK(counters.Read().tokens == 4u);
    }
}
