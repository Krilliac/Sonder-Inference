// Penalty-history seeding window (stdlib-only). The llama.cpp wiring is checked in
// src/backends/llamacpp/tests/test_llamacpp_util.cpp against a real penalties sampler.
#include <cstdint>
#include <vector>

#include "backends/llamacpp/sampler_seed.hpp"
#include <doctest/doctest.h>

using namespace sonder::backends::llamacpp;

TEST_CASE("sampler seed: the trailing repeat_last_n prompt tokens are accepted, oldest first") {
    const std::vector<std::int32_t> prompt{1, 2, 3, 4, 5, 6};
    std::vector<std::int32_t> seen;
    CHECK(SeedPenaltyHistory(prompt, 3, 4096, [&](std::int32_t t) {
        seen.push_back(t);
        return true;
    }));
    CHECK(seen == std::vector<std::int32_t>{4, 5, 6});
}

TEST_CASE("sampler seed: negative repeat_last_n uses the context window and short prompts pass whole") {
    const std::vector<std::int32_t> prompt{7, 8, 9};
    std::vector<std::int32_t> seen;
    CHECK(SeedPenaltyHistory(prompt, -1, 4096, [&](std::int32_t t) {
        seen.push_back(t);
        return true;
    }));
    CHECK(seen == prompt);
    seen.clear();
    CHECK(SeedPenaltyHistory(prompt, -1, 2, [&](std::int32_t t) {
        seen.push_back(t);
        return true;
    }));
    CHECK(seen == std::vector<std::int32_t>{8, 9});
}

TEST_CASE("sampler seed: empty window accepts nothing and a failing accept stops the walk") {
    const std::vector<std::int32_t> prompt{1, 2, 3};
    int calls = 0;
    CHECK(SeedPenaltyHistory(prompt, 0, 4096, [&](std::int32_t) {
        ++calls;
        return true;
    }));
    CHECK(calls == 0);
    CHECK_FALSE(SeedPenaltyHistory(prompt, 3, 4096, [&](std::int32_t) {
        ++calls;
        return false;
    }));
    CHECK(calls == 1);
}

TEST_CASE("sampler seed: PenaltiesActive matches the BuildSampler predicate") {
    CHECK_FALSE(PenaltiesActive(1.0F, 0.0F, 0.0F, 64, 4096));
    CHECK(PenaltiesActive(1.3F, 0.0F, 0.0F, 64, 4096));
    CHECK(PenaltiesActive(1.0F, 0.5F, 0.0F, -1, 4096));
    CHECK_FALSE(PenaltiesActive(1.3F, 0.0F, 0.0F, 0, 4096));
    CHECK_FALSE(PenaltiesActive(1.3F, 0.0F, 0.0F, -1, 0));
}
