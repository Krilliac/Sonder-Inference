// Tests for the offline MoE expert cache simulator (bench/README.md "MoE expert
// cache: trace capture and offline simulator"). Every trace here is synthetic
// and small enough to follow by hand; no model, GPU or engine is involved.
#include <doctest/doctest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "sonder/inference/moe_cache_sim.hpp"

using namespace sonder::inference;

namespace {

constexpr std::uint64_t kMiB = 1024ull * 1024ull;

// One group on one device whose experts are 1 MiB each with alignment 1, so a
// cache of N MiB holds N - 1 experts (the engine keeps one spare slot), and
// N - 1 - n_expert_used when CPU slots are allocated.
bench::MoeCacheTrace make_trace(std::uint32_t n_layer, std::uint32_t n_expert, std::uint32_t n_expert_used) {
    bench::MoeCacheTrace t;
    t.n_layer = n_layer;
    t.n_expert_used = n_expert_used;
    bench::MoeTraceGroup g;
    g.device = 0;
    g.n_expert = n_expert;
    for (std::uint32_t il = 0; il < n_layer; ++il) g.layers.push_back(il);
    g.split = 1.0;
    g.split_sum = 1.0;
    g.host_bytes = static_cast<std::uint64_t>(n_layer) * n_expert * kMiB;
    g.device_host_bytes = g.host_bytes;
    g.alignment = 1;
    g.tensor_expert_bytes = {kMiB};
    t.groups.push_back(g);
    return t;
}

// Three hot experts (0, 1, 2) used every cycle, and one cold expert per cycle
// that is never used again: `cycles` x [0, 1, 2, cold], one token per lookup.
bench::MoeCacheTrace cold_intruder_trace(std::int32_t cycles) {
    bench::MoeCacheTrace t = make_trace(1, 64, 1);
    for (std::int32_t c = 0; c < cycles; ++c) {
        t.add_record(0, 1, {0});
        t.add_record(0, 1, {1});
        t.add_record(0, 1, {2});
        t.add_record(0, 1, {3 + c});
    }
    return t;
}

// Only the three hot experts: nothing is uploaded after the first cycle.
bench::MoeCacheTrace hot_only_trace(std::int32_t cycles) {
    bench::MoeCacheTrace t = make_trace(1, 64, 1);
    for (std::int32_t c = 0; c < cycles; ++c) {
        t.add_record(0, 1, {0});
        t.add_record(0, 1, {1});
        t.add_record(0, 1, {2});
    }
    return t;
}

bench::MoeSimResult run_stock(const bench::MoeCacheTrace& t, std::uint64_t cache_mib, double share = 0.0,
                              std::uint64_t skip_tokens = 0) {
    bench::MoeSimConfig cfg;
    cfg.cache_mib = cache_mib;
    cfg.cpu_share = share;
    cfg.skip_tokens = skip_tokens;
    auto res = bench::simulate_moe_cache(t, cfg);
    REQUIRE_MESSAGE(res.ok(), res.status().message());
    return res.value();
}

bench::MoeSimResult run_adaptive(const bench::MoeCacheTrace& t, std::uint64_t cache_mib, double margin = 0.5,
                                 double min_crf = 1.5) {
    bench::MoeSimConfig cfg;
    cfg.cache_mib = cache_mib;
    cfg.policy = bench::MoeSimPolicy::adaptive;
    cfg.admission.margin = margin;
    cfg.admission.min_crf = min_crf;
    auto res = bench::simulate_moe_cache(t, cfg);
    REQUIRE_MESSAGE(res.ok(), res.status().message());
    return res.value();
}

class TempDir {
public:
    TempDir() {
        static std::atomic<std::uint64_t> seq{0};
        const auto ticks = static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
        dir_ = std::filesystem::temp_directory_path() /
               ("sonder-test-moe-sim-" + std::to_string(ticks) + "-" + std::to_string(seq.fetch_add(1)));
        std::filesystem::create_directories(dir_);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(dir_, ec);
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;

    [[nodiscard]] std::string write(const std::string& name, const std::string& bytes) const {
        const std::filesystem::path path = dir_ / name;
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        REQUIRE(out);
        out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        REQUIRE(out);
        return path.generic_string();
    }
    [[nodiscard]] std::string missing(const std::string& name) const { return (dir_ / name).generic_string(); }

private:
    std::filesystem::path dir_;
};

std::size_t count_of(const std::string& text, const std::string& needle) {
    std::size_t n = 0;
    for (std::size_t pos = text.find(needle); pos != std::string::npos; pos = text.find(needle, pos + 1)) n++;
    return n;
}

}  // namespace

TEST_SUITE("moe_cache_sim") {
TEST_CASE("trace bytes follow the engine's MCT1 layout and round-trip") {
    bench::MoeCacheTrace t;
    t.n_layer = 2;
    t.n_expert_used = 2;
    bench::MoeTraceGroup g;
    g.device = 1;
    g.n_expert = 4;
    g.layers = {1};
    g.split = 1.0;
    g.split_sum = 2.0;
    g.host_bytes = 0x1000;
    g.device_host_bytes = 0x2000;
    g.alignment = 32;
    g.tensor_expert_bytes = {0x300, 0x100};
    t.groups.push_back(g);
    t.add_record(1, 2, {3, 0});

    // Written out by hand from the format comment in llama-moe-cache.cpp: "MCT1", u32 n_layer,
    // n_expert_used, n_group; per group u32 device, n_expert, n_layers, the layers, f64 split,
    // split_sum, u64 group host bytes, device host bytes, alignment, u32 n_tensors, u64 bytes of one
    // expert per tensor; then per lookup i32 layer, experts per token, n_ids, the ids.
    const unsigned char expected[] = {
        'M', 'C', 'T', '1',
        2, 0, 0, 0,   2, 0, 0, 0,   1, 0, 0, 0,
        1, 0, 0, 0,   4, 0, 0, 0,   1, 0, 0, 0,   1, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0xF0, 0x3F,              // 1.0
        0, 0, 0, 0, 0, 0, 0x00, 0x40,              // 2.0
        0x00, 0x10, 0, 0, 0, 0, 0, 0,
        0x00, 0x20, 0, 0, 0, 0, 0, 0,
        32, 0, 0, 0, 0, 0, 0, 0,
        2, 0, 0, 0,
        0x00, 0x03, 0, 0, 0, 0, 0, 0,
        0x00, 0x01, 0, 0, 0, 0, 0, 0,
        1, 0, 0, 0,   2, 0, 0, 0,   2, 0, 0, 0,   3, 0, 0, 0,   0, 0, 0, 0,
    };
    const std::string bytes = bench::serialize_moe_cache_trace(t);
    CHECK(bytes == std::string(reinterpret_cast<const char*>(expected), sizeof(expected)));
    CHECK(bytes.substr(0, 4) == bench::kMoeCacheTraceMagic);

    auto parsed = bench::parse_moe_cache_trace(bytes);
    REQUIRE_MESSAGE(parsed.ok(), parsed.status().message());
    CHECK(parsed->n_layer == 2u);
    CHECK(parsed->n_expert_used == 2u);
    REQUIRE(parsed->groups.size() == 1u);
    CHECK(parsed->groups[0].device == 1u);
    CHECK(parsed->groups[0].n_expert == 4u);
    CHECK(parsed->groups[0].layers == std::vector<std::uint32_t>{1u});
    CHECK(parsed->groups[0].split == 1.0);
    CHECK(parsed->groups[0].split_sum == 2.0);
    CHECK(parsed->groups[0].host_bytes == 0x1000u);
    CHECK(parsed->groups[0].device_host_bytes == 0x2000u);
    CHECK(parsed->groups[0].alignment == 32u);
    CHECK(parsed->groups[0].tensor_expert_bytes == std::vector<std::uint64_t>{0x300u, 0x100u});
    CHECK(parsed->groups[0].expert_bytes() == 0x400u);
    REQUIRE(parsed->records.size() == 1u);
    CHECK(parsed->records[0].layer == 1);
    CHECK(parsed->records[0].n_used == 2);
    const auto ids = parsed->ids_of(parsed->records[0]);
    REQUIRE(ids.size() == 2u);
    CHECK(ids[0] == 3);
    CHECK(ids[1] == 0);
}

TEST_CASE("a file that is not a complete, consistent MCT1 trace is refused") {
    const std::string good = bench::serialize_moe_cache_trace(cold_intruder_trace(2));
    REQUIRE(bench::parse_moe_cache_trace(good).ok());

    const auto error_of = [](const std::string& bytes) {
        auto parsed = bench::parse_moe_cache_trace(bytes);
        REQUIRE_FALSE(parsed.ok());
        return parsed.status().message();
    };
    CHECK(error_of("").find("MCT1") != std::string::npos);
    CHECK(error_of("MCT").find("MCT1") != std::string::npos);
    CHECK(error_of("MCT2" + good.substr(4)).find("MCT1") != std::string::npos);
    CHECK(error_of("{\"not\":\"a trace\"}").find("MCT1") != std::string::npos);
    // Cut inside the header, inside a record head and inside a record's ids.
    CHECK(error_of(good.substr(0, 10)).find("truncated") != std::string::npos);
    CHECK(error_of(good.substr(0, good.size() - 6)).find("truncated") != std::string::npos);
    CHECK(error_of(good.substr(0, good.size() - 2)).find("truncated") != std::string::npos);

    // Structurally complete but inconsistent traces.
    {
        bench::MoeCacheTrace t = make_trace(1, 8, 1);
        t.add_record(0, 1, {8});  // expert id == n_expert
        CHECK(error_of(bench::serialize_moe_cache_trace(t)).find("expert id 8") != std::string::npos);
        CHECK_FALSE(bench::validate_moe_cache_trace(t).ok());
    }
    {
        bench::MoeCacheTrace t = make_trace(1, 8, 1);
        t.add_record(0, 1, {-1});
        CHECK(error_of(bench::serialize_moe_cache_trace(t)).find("expert id -1") != std::string::npos);
    }
    {
        bench::MoeCacheTrace t = make_trace(2, 8, 2);
        t.groups[0].layers = {0};  // layer 1 is not traced
        t.add_record(1, 2, {0, 1});
        CHECK(error_of(bench::serialize_moe_cache_trace(t)).find("not a traced layer") != std::string::npos);
    }
    {
        bench::MoeCacheTrace t = make_trace(1, 8, 2);
        t.add_record(0, 2, {0, 1, 2});  // 3 ids for 2 experts per token
        CHECK(error_of(bench::serialize_moe_cache_trace(t)).find("not a multiple") != std::string::npos);
    }
    {
        bench::MoeCacheTrace t = make_trace(1, 8, 1);
        t.add_record(0, 2, {0, 1});  // more experts per token than the model routes
        CHECK(error_of(bench::serialize_moe_cache_trace(t)).find("experts per token") != std::string::npos);
    }
    {
        bench::MoeCacheTrace t = make_trace(2, 8, 1);
        t.groups.push_back(t.groups[0]);  // every layer in two groups
        CHECK(error_of(bench::serialize_moe_cache_trace(t)).find("two groups") != std::string::npos);
    }
    {
        bench::MoeCacheTrace t = make_trace(1, 8, 1);
        t.groups[0].tensor_expert_bytes = {0};
        CHECK(error_of(bench::serialize_moe_cache_trace(t)).find("expert size") != std::string::npos);
    }
    {
        bench::MoeCacheTrace t = make_trace(1, 8, 1);
        t.groups.clear();
        CHECK(error_of(bench::serialize_moe_cache_trace(t)).find("no layer group") != std::string::npos);
    }
}

TEST_CASE("slot count follows the engine's budget, with and without CPU slots") {
    const bench::MoeCacheTrace t = cold_intruder_trace(1);
    // 1 MiB experts: stock keeps one spare slot, so N MiB hold N - 1 experts.
    CHECK(run_stock(t, 5).group_slots == std::vector<std::uint32_t>{4u});
    CHECK(run_stock(t, 2).group_slots == std::vector<std::uint32_t>{1u});
    // A CPU share or the adaptive rule also reserves n_expert_used (here 1) zero slots.
    CHECK(run_stock(t, 5, 0.5).group_slots == std::vector<std::uint32_t>{3u});
    CHECK(run_adaptive(t, 5).group_slots == std::vector<std::uint32_t>{3u});
    // The whole layer fits: never more slots than experts.
    CHECK(run_stock(t, 1000).group_slots == std::vector<std::uint32_t>{64u});

    // Alignment pads each tensor's bank: 1 MiB experts in a buffer that grows in 4 MiB steps.
    {
        bench::MoeCacheTrace padded = make_trace(1, 8, 1);
        padded.groups[0].tensor_expert_bytes = {kMiB};
        padded.groups[0].alignment = 4 * kMiB;
        padded.add_record(0, 1, {0});
        // (n + 1) MiB padded to a multiple of 4 MiB must fit in 8 MiB: n = 7.
        CHECK(run_stock(padded, 8).group_slots == std::vector<std::uint32_t>{7u});
        // 7 MiB cannot hold the 8 MiB step: back to the 4 MiB step, n = 3.
        CHECK(run_stock(padded, 7).group_slots == std::vector<std::uint32_t>{3u});
    }

    // The budget is this device's share of the cache, then this group's share of the device.
    {
        bench::MoeCacheTrace shared = cold_intruder_trace(1);
        shared.groups[0].split_sum = 2.0;                                       // half the cache
        shared.groups[0].device_host_bytes = 2 * shared.groups[0].host_bytes;   // half the device
        // 20 MiB / 2 / 2 = 5 MiB.
        CHECK(run_stock(shared, 20).group_slots == std::vector<std::uint32_t>{4u});
    }

    // A cache that cannot hold the experts of one token is an error, as in the engine.
    bench::MoeSimConfig cfg;
    cfg.cache_mib = 1;
    auto too_small = bench::simulate_moe_cache(t, cfg);
    REQUIRE_FALSE(too_small.ok());
    CHECK(too_small.status().message().find("too small") != std::string::npos);
    cfg.cache_mib = 0;
    CHECK_FALSE(bench::simulate_moe_cache(t, cfg).ok());
    cfg.cache_mib = 5;
    cfg.cpu_share = 1.5;
    CHECK_FALSE(bench::simulate_moe_cache(t, cfg).ok());
    cfg.cpu_share = 0.0;
    cfg.policy = bench::MoeSimPolicy::adaptive;
    cfg.admission.min_crf = 0.5;
    CHECK_FALSE(bench::simulate_moe_cache(t, cfg).ok());
}

TEST_CASE("stock replay: every miss is uploaded and the least recently used slot is evicted") {
    // Two slots, experts 0 1 0 1 2 0: 0 and 1 fill the cache and hit once each; 2 evicts 0 (the
    // older of two same-class residents); 0 then misses and evicts 1.
    bench::MoeCacheTrace t = make_trace(1, 8, 1);
    for (const std::int32_t e : {0, 1, 0, 1, 2, 0}) t.add_record(0, 1, {e});
    const bench::MoeSimResult r = run_stock(t, 3);
    CHECK(r.group_slots == std::vector<std::uint32_t>{2u});
    CHECK(r.tokens == 6u);
    CHECK(r.lookups == 6u);
    CHECK(r.hits == 2u);
    CHECK(r.misses == 4u);
    CHECK(r.hits_small == 2u);
    CHECK(r.misses_small == 4u);
    CHECK(r.uploads == 4u);
    CHECK(r.uploaded_bytes == 4u * kMiB);
    CHECK(r.cpu_misses == 0u);
    CHECK(r.uncached_lookups == 0u);
    REQUIRE(r.hit_rate_small().has_value());
    CHECK(*r.hit_rate_small() == doctest::Approx(2.0 / 6.0));
    CHECK(r.uploaded_bytes_per_token() == doctest::Approx(4.0 * static_cast<double>(kMiB) / 6.0));
    CHECK(r.cpu_misses_per_token() == 0.0);

    // 1 0 after that: 1 was evicted by the last lookup, 0 is still cached.
    t.add_record(0, 1, {1});
    t.add_record(0, 1, {0});
    const bench::MoeSimResult more = run_stock(t, 3);
    CHECK(more.hits == 3u);
    CHECK(more.misses == 5u);
}

TEST_CASE("stock replay keeps frequently used experts over one-off experts (frequency classes)") {
    // Four slots: the three hot experts plus one slot the cold experts pass through. A hot expert
    // is never the victim, because its frequency class discounts its age.
    const bench::MoeCacheTrace t = cold_intruder_trace(40);
    const bench::MoeSimResult r = run_stock(t, 5);
    CHECK(r.tokens == 160u);
    CHECK(r.hits == 117u);       // 39 cycles x 3 hot experts
    CHECK(r.misses == 43u);      // 3 first uses + 40 cold experts
    CHECK(r.uploads == 43u);
    CHECK(r.cpu_misses == 0u);
    CHECK(r.uploaded_bytes == 43u * kMiB);
}

TEST_CASE("skipped tokens warm the cache but are not counted") {
    const bench::MoeCacheTrace t = cold_intruder_trace(40);
    const bench::MoeSimResult r = run_stock(t, 5, 0.0, 4);  // the first cycle
    CHECK(r.tokens == 156u);
    CHECK(r.lookups == 156u);
    CHECK(r.hits == 117u);
    CHECK(r.misses == 39u);
    CHECK(r.uploads == 39u);

    const bench::MoeSimResult none = run_stock(t, 5, 0.0, 1000);
    CHECK(none.tokens == 0u);
    CHECK(none.lookups == 0u);
    CHECK_FALSE(none.hit_rate_small().has_value());
    CHECK(none.uploaded_bytes_per_token() == 0.0);
}

TEST_CASE("stock replay with a CPU share leaves misses to the CPU once the cache is full") {
    const bench::MoeCacheTrace t = cold_intruder_trace(40);
    // Share 1.0, three slots (one zero slot is reserved): the hot experts fill the cache while it
    // has room, then every cold miss is computed on the CPU.
    const bench::MoeSimResult all_cpu = run_stock(t, 5, 1.0);
    CHECK(all_cpu.group_slots == std::vector<std::uint32_t>{3u});
    CHECK(all_cpu.hits == 117u);
    CHECK(all_cpu.uploads == 3u);
    CHECK(all_cpu.cpu_misses == 40u);
    CHECK(all_cpu.misses == 43u);
    CHECK(all_cpu.cpu_misses_per_token() == doctest::Approx(0.25));

    // Share 0.5: the engine's 16-bit carry sends every second miss of a layer to the CPU once
    // the three slots are full (each lookup here has at most one miss).
    const bench::MoeSimResult half = run_stock(t, 5, 0.5);
    CHECK(half.misses > 43u);  // uploaded cold experts now evict hot ones
    CHECK(half.cpu_misses == (half.misses - 3u) / 2u);
    CHECK(half.uploads + half.cpu_misses == half.misses);
}

TEST_CASE("admission rule: empty victim, no CPU slot, then margin and minimum CRF") {
    const bench::MoeAdmissionParams params{0.5, 1.5};
    bench::MoeAdmissionInput in;
    in.cpu_slot_free = true;

    // Rule 1: an unused slot is always filled, whatever the miss looks like.
    in.victim_empty = true;
    in.miss_crf = 1.0F;
    in.victim_crf = 100.0F;
    CHECK(bench::moe_admit_upload(in, params));

    // Rule 2: no CPU slot for this miss, so it must be uploaded.
    in.victim_empty = false;
    in.cpu_slot_free = false;
    CHECK(bench::moe_admit_upload(in, params));

    // Rules 4 and 5: both conditions are inclusive at the boundary.
    in.cpu_slot_free = true;
    in.victim_crf = 2.0F;
    in.miss_crf = 3.0F;  // exactly (1 + 0.5) x 2
    CHECK(bench::moe_admit_upload(in, params));
    in.miss_crf = 2.99F;
    CHECK_FALSE(bench::moe_admit_upload(in, params));
    in.victim_crf = 0.5F;
    in.miss_crf = 1.5F;  // exactly min_crf
    CHECK(bench::moe_admit_upload(in, params));
    in.miss_crf = 1.49F;  // beats the victim by far, but was not used twice within a half-life
    CHECK_FALSE(bench::moe_admit_upload(in, params));

    // Margin 0 and min-crf 1 still refuse a miss colder than the victim.
    const bench::MoeAdmissionParams loose{0.0, 1.0};
    in.victim_crf = 1.25F;
    in.miss_crf = 1.0F;
    CHECK_FALSE(bench::moe_admit_upload(in, loose));
    in.miss_crf = 1.25F;
    CHECK(bench::moe_admit_upload(in, loose));
}

TEST_CASE("adaptive replay computes one-off misses on the CPU and uploads only what stays hot") {
    const bench::MoeCacheTrace t = cold_intruder_trace(40);
    const bench::MoeSimResult stock = run_stock(t, 5);
    const bench::MoeSimResult adaptive = run_adaptive(t, 5);
    CHECK(adaptive.group_slots == std::vector<std::uint32_t>{3u});
    CHECK(adaptive.tokens == 160u);
    CHECK(adaptive.hits == 117u);
    CHECK(adaptive.uploads == 3u);       // the three hot experts fill the empty slots
    CHECK(adaptive.cpu_misses == 40u);   // each cold expert has CRF 1 < 1.5
    CHECK(adaptive.misses == 43u);
    CHECK(adaptive.uploaded_bytes == 3u * kMiB);
    CHECK(adaptive.cpu_misses_per_token() == doctest::Approx(0.25));
    // Same hit rate as stock with 93% fewer uploaded bytes: this is what the P0 gate looks for.
    CHECK(bench::moe_setting_passes_gate(stock, adaptive));
}

TEST_CASE("adaptive replay admits a newcomer once it is used twice within a half-life") {
    // Two slots hold 0 and 1 (used once). Expert 2 then arrives four times: its first use has
    // CRF 1 (CPU), its second about 1.99, which is >= 1.5 and >= 1.5 x the victim's decayed 0.98.
    bench::MoeCacheTrace t = make_trace(1, 8, 1);
    for (const std::int32_t e : {0, 1, 2, 2, 2, 2}) t.add_record(0, 1, {e});
    const bench::MoeSimResult r = run_adaptive(t, 4);
    CHECK(r.group_slots == std::vector<std::uint32_t>{2u});
    CHECK(r.uploads == 3u);
    CHECK(r.cpu_misses == 1u);
    CHECK(r.hits == 2u);

    // A larger minimum CRF holds it off for one more use (third use: about 2.98).
    const bench::MoeSimResult strict = run_adaptive(t, 4, 0.5, 2.5);
    CHECK(strict.uploads == 3u);
    CHECK(strict.cpu_misses == 2u);
    CHECK(strict.hits == 1u);
}

TEST_CASE("adaptive replay uploads a cold miss when no CPU slot is left for its tokens") {
    // Two experts per token, so two zero slots. Six slots are filled by three tokens. Then one
    // lookup of three tokens selects (10 11) (11 12) (12 10): 10 takes zero slot 0, 11 shares a
    // token with 10 and takes slot 1, and 12 shares tokens with both, so it must be uploaded.
    bench::MoeCacheTrace t = make_trace(1, 16, 2);
    t.add_record(0, 2, {0, 1});
    t.add_record(0, 2, {2, 3});
    t.add_record(0, 2, {4, 5});
    t.add_record(0, 2, {10, 11, 11, 12, 12, 10});
    const bench::MoeSimResult r = run_adaptive(t, 9);
    CHECK(r.group_slots == std::vector<std::uint32_t>{6u});
    CHECK(r.tokens == 6u);
    CHECK(r.hits == 0u);
    CHECK(r.uploads == 7u);
    CHECK(r.cpu_misses == 2u);
}

TEST_CASE("lookups the simulated cache cannot serve are reported, not counted as hits or misses") {
    // 33 tokens in one lookup is above the engine's 32-token limit for the cache.
    bench::MoeCacheTrace t = make_trace(1, 8, 1);
    t.add_record(0, 1, {0});
    t.add_record(0, 1, std::vector<std::int32_t>(33, 1));
    // Three tokens selecting three experts need three slots; a 3 MiB cache has two.
    t.add_record(0, 1, {2, 3, 4});
    const bench::MoeSimResult r = run_stock(t, 3);
    CHECK(r.tokens == 37u);
    CHECK(r.lookups == 1u);
    CHECK(r.uncached_lookups == 2u);
    CHECK(r.uncached_experts == 4u);
    CHECK(r.hits + r.misses == 1u);

    // Lookups of 9 to 32 tokens are served but fall outside the engine's "ubatch <= 8" class.
    bench::MoeCacheTrace big = make_trace(1, 8, 1);
    big.add_record(0, 1, {0});
    big.add_record(0, 1, std::vector<std::int32_t>(9, 0));
    const bench::MoeSimResult rb = run_stock(big, 9);  // 8 slots: nine tokens may select 8 experts
    CHECK(rb.lookups == 2u);
    CHECK(rb.hits == 1u);
    CHECK(rb.misses == 1u);
    CHECK(rb.hits_small == 0u);
    CHECK(rb.misses_small == 1u);
}

TEST_CASE("layers of one group share the slots and separate groups have their own") {
    // One group over two layers: expert 0 of layer 0 and expert 0 of layer 1 are different experts.
    bench::MoeCacheTrace t = make_trace(2, 8, 1);
    for (int i = 0; i < 3; ++i) {
        t.add_record(0, 1, {0});
        t.add_record(1, 1, {0});
    }
    const bench::MoeSimResult r = run_stock(t, 3);
    CHECK(r.tokens == 3u);  // counted at the lowest traced layer
    CHECK(r.lookups == 6u);
    CHECK(r.uploads == 2u);
    CHECK(r.hits == 4u);

    // Two groups: the cache is split by each group's share of the device's host experts.
    bench::MoeCacheTrace two = make_trace(2, 8, 1);
    two.groups[0].layers = {0};
    two.groups[0].host_bytes = 8 * kMiB;
    two.groups[0].device_host_bytes = 16 * kMiB;
    bench::MoeTraceGroup second = two.groups[0];
    second.layers = {1};
    two.groups.push_back(second);
    two.add_record(0, 1, {0});
    two.add_record(1, 1, {0});
    const bench::MoeSimResult split = run_stock(two, 10);  // 5 MiB each
    CHECK(split.group_slots == std::vector<std::uint32_t>{4u, 4u});
    CHECK(split.uploads == 2u);
}

TEST_CASE("oracle: Belady's rule with the option not to admit") {
    // Two slots, experts 0 1 2 cycling three times. Stock evicts on every miss and never hits.
    // The oracle keeps 0 and 1 and leaves 2 out, because 2 is always the next use farthest away.
    bench::MoeCacheTrace t = make_trace(1, 8, 1);
    for (int i = 0; i < 3; ++i) {
        for (const std::int32_t e : {0, 1, 2}) t.add_record(0, 1, {e});
    }
    const bench::MoeSimResult stock = run_stock(t, 3);
    CHECK(stock.hits == 0u);
    CHECK(stock.uploads == 9u);

    auto oracle = bench::simulate_moe_cache_oracle(t, 3);
    REQUIRE_MESSAGE(oracle.ok(), oracle.status().message());
    CHECK(oracle->group_slots == std::vector<std::uint32_t>{2u});
    CHECK(oracle->tokens == 9u);
    CHECK(oracle->hits == 4u);
    CHECK(oracle->misses == 5u);
    CHECK(oracle->uploads == 2u);
    CHECK(oracle->cpu_misses == 3u);
    REQUIRE(oracle->hit_rate_small().has_value());
    CHECK(*oracle->hit_rate_small() == doctest::Approx(4.0 / 9.0));

    // It evicts when the newcomer is needed sooner: 0 1 2 2 2 with two slots admits 2 over 0 or 1.
    bench::MoeCacheTrace swap = make_trace(1, 8, 1);
    for (const std::int32_t e : {0, 1, 2, 2, 2}) swap.add_record(0, 1, {e});
    auto swapped = bench::simulate_moe_cache_oracle(swap, 3);
    REQUIRE(swapped.ok());
    CHECK(swapped->uploads == 3u);
    CHECK(swapped->hits == 2u);
    CHECK(swapped->cpu_misses == 0u);

    // A look-ahead of one token cannot see that 2 returns two tokens later: 0 1 2 0 2 2.
    bench::MoeCacheTrace far = make_trace(1, 8, 1);
    for (const std::int32_t e : {0, 1, 2, 0, 2, 2}) far.add_record(0, 1, {e});
    auto full = bench::simulate_moe_cache_oracle(far, 3);
    auto near = bench::simulate_moe_cache_oracle(far, 3, 0, 1);
    REQUIRE(full.ok());
    REQUIRE(near.ok());
    CHECK(full->hits == 3u);   // 2 replaces 1 at once: hits on 0, 2, 2
    CHECK(near->hits == 2u);   // 2 is admitted one use later: hits on 0 and the last 2

    CHECK_FALSE(bench::simulate_moe_cache_oracle(t, 0).ok());
    CHECK_FALSE(bench::simulate_moe_cache_oracle(t, 1).ok());
}

TEST_CASE("oracle hit rate is not below stock or adaptive on a mixed synthetic trace") {
    // Deterministic pseudo-random routing with a skew: 3 layers, 4 of 32 experts per token.
    bench::MoeCacheTrace t = make_trace(3, 32, 4);
    std::uint64_t state = 0x9e3779b97f4a7c15ULL;
    const auto next = [&state]() {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<std::uint32_t>(state >> 40);
    };
    for (int token = 0; token < 400; ++token) {
        for (std::int32_t il = 0; il < 3; ++il) {
            std::vector<std::int32_t> ids;
            while (ids.size() < 4) {
                // Half of the picks come from 6 hot experts, the rest from all 32.
                const std::uint32_t r = next();
                const auto e = static_cast<std::int32_t>((r & 1U) != 0 ? (r >> 1) % 6U : (r >> 1) % 32U);
                bool dup = false;
                for (const std::int32_t have : ids) dup = dup || have == e;
                if (!dup) ids.push_back(e);
            }
            t.add_record(il, 4, ids);
        }
    }
    const std::uint64_t cache_mib = 30;
    const bench::MoeSimResult stock = run_stock(t, cache_mib);
    const bench::MoeSimResult adaptive = run_adaptive(t, cache_mib);
    auto oracle = bench::simulate_moe_cache_oracle(t, cache_mib);
    REQUIRE(oracle.ok());
    CHECK(stock.tokens == 400u);
    CHECK(stock.lookups == 1200u);
    CHECK(stock.hits + stock.misses == 4800u);
    CHECK(adaptive.hits + adaptive.misses == 4800u);
    CHECK(oracle->hits + oracle->misses == 4800u);
    CHECK(stock.misses > 0u);
    CHECK(oracle->hits >= stock.hits);
    CHECK(oracle->hits >= adaptive.hits);
    CHECK(oracle->uploads <= stock.uploads);
    // Every miss is either uploaded or computed on the CPU.
    CHECK(adaptive.uploads + adaptive.cpu_misses == adaptive.misses);
    CHECK(stock.uploads == stock.misses);
}

TEST_CASE("routing locality: adjacent-token reuse and segment coverage") {
    // Four tokens of two experts each in one layer: (0 1) (0 1) (0 2) (3 4).
    bench::MoeCacheTrace t = make_trace(1, 8, 2);
    t.add_record(0, 2, {0, 1});
    t.add_record(0, 2, {0, 1, 0, 2});  // two tokens in one lookup
    t.add_record(0, 2, {3, 4});

    bench::MoeLocalityConfig cfg;
    cfg.segment_tokens = 4;
    auto loc = bench::measure_moe_routing_locality(t, cfg);
    REQUIRE_MESSAGE(loc.ok(), loc.status().message());
    // Reuse from the previous token: 2 of 2, 1 of 2, 0 of 2.
    CHECK(loc->adjacent_selections == 6u);
    REQUIRE(loc->adjacent_reuse.has_value());
    CHECK(*loc->adjacent_reuse == doctest::Approx(0.5));
    // One segment of 4 tokens, 8 selections: counts 3 2 1 1 1; the best 4 experts cover 7.
    CHECK(loc->segments == 1u);
    CHECK(loc->segment_tokens == 4u);
    CHECK(loc->segment_set_size == 4u);
    REQUIRE(loc->segment_coverage.has_value());
    CHECK(*loc->segment_coverage == doctest::Approx(7.0 / 8.0));

    // Segments of 3 tokens: the first three tokens use three experts (all covered); the fourth
    // token does not complete a segment and is left out.
    cfg.segment_tokens = 3;
    loc = bench::measure_moe_routing_locality(t, cfg);
    REQUIRE(loc.ok());
    CHECK(loc->segments == 1u);
    CHECK(*loc->segment_coverage == doctest::Approx(1.0));

    // Skipping the first token removes the (0 1) -> (0 1) pair: 1 of 2, then 0 of 2.
    cfg.skip_tokens = 1;
    cfg.segment_tokens = 16;
    loc = bench::measure_moe_routing_locality(t, cfg);
    REQUIRE(loc.ok());
    CHECK(loc->adjacent_selections == 4u);
    CHECK(*loc->adjacent_reuse == doctest::Approx(0.25));
    CHECK(loc->segments == 0u);
    CHECK_FALSE(loc->segment_coverage.has_value());

    // Layers are measured separately: a second layer with constant routing adds full reuse.
    bench::MoeCacheTrace two = make_trace(2, 8, 2);
    for (int i = 0; i < 3; ++i) {
        two.add_record(0, 2, {i, i + 3});
        two.add_record(1, 2, {6, 7});
    }
    auto both = bench::measure_moe_routing_locality(two);
    REQUIRE(both.ok());
    CHECK(both->adjacent_selections == 8u);
    CHECK(*both->adjacent_reuse == doctest::Approx(0.5));  // 0 of 4 in layer 0, 4 of 4 in layer 1

    // One token has no neighbour and no complete segment.
    bench::MoeCacheTrace one = make_trace(1, 8, 2);
    one.add_record(0, 2, {0, 1});
    auto single = bench::measure_moe_routing_locality(one);
    REQUIRE(single.ok());
    CHECK_FALSE(single->adjacent_reuse.has_value());
    CHECK_FALSE(single->segment_coverage.has_value());

    cfg.segment_tokens = 1;
    CHECK_FALSE(bench::measure_moe_routing_locality(t, cfg).ok());
}

TEST_CASE("gate: at least 20% fewer uploaded bytes at an equal or higher hit rate") {
    bench::MoeSimResult stock;
    stock.tokens = 10;
    stock.hits_small = 60;
    stock.misses_small = 40;
    stock.uploaded_bytes = 1000;

    bench::MoeSimResult cand = stock;
    cand.uploaded_bytes = 800;  // exactly 20%
    CHECK(bench::moe_setting_passes_gate(stock, cand));
    cand.uploaded_bytes = 801;
    CHECK_FALSE(bench::moe_setting_passes_gate(stock, cand));
    cand.uploaded_bytes = 0;
    CHECK(bench::moe_setting_passes_gate(stock, cand));

    cand.uploaded_bytes = 500;
    cand.hits_small = 59;  // lower hit rate
    cand.misses_small = 41;
    CHECK_FALSE(bench::moe_setting_passes_gate(stock, cand));
    cand.hits_small = 61;
    cand.misses_small = 39;
    CHECK(bench::moe_setting_passes_gate(stock, cand));
    // Equal rate on a different lookup count (CPU slots can change what the cache serves).
    cand.hits_small = 30;
    cand.misses_small = 20;
    CHECK(bench::moe_setting_passes_gate(stock, cand));

    // The 20% is rounded against the candidate: 79.2 of 99 bytes is not reached by 80.
    stock.uploaded_bytes = 99;
    cand = stock;
    cand.uploaded_bytes = 80;
    CHECK_FALSE(bench::moe_setting_passes_gate(stock, cand));
    cand.uploaded_bytes = 79;
    CHECK(bench::moe_setting_passes_gate(stock, cand));

    // Nothing to cut, nothing measured, or a different token count: no pass.
    bench::MoeSimResult idle = stock;
    idle.uploaded_bytes = 0;
    CHECK_FALSE(bench::moe_setting_passes_gate(idle, idle));
    bench::MoeSimResult unmeasured = stock;
    unmeasured.hits_small = 0;
    unmeasured.misses_small = 0;
    cand = stock;
    cand.uploaded_bytes = 0;
    CHECK_FALSE(bench::moe_setting_passes_gate(unmeasured, cand));
    CHECK_FALSE(bench::moe_setting_passes_gate(stock, unmeasured));
    cand.tokens = 11;
    CHECK_FALSE(bench::moe_setting_passes_gate(stock, cand));
}

TEST_CASE("analysis sweeps margin x min-crf and the verdict needs one setting to pass on two traces") {
    bench::MoeAnalysisConfig cfg;
    cfg.cache_mib = 5;
    cfg.fixed_share = 1.0;

    auto win_a = bench::analyze_moe_cache_trace("code", cold_intruder_trace(40), cfg);
    auto win_b = bench::analyze_moe_cache_trace("prose", cold_intruder_trace(30), cfg);
    auto flat = bench::analyze_moe_cache_trace("mixed", hot_only_trace(40), cfg);
    REQUIRE_MESSAGE(win_a.ok(), win_a.status().message());
    REQUIRE_MESSAGE(win_b.ok(), win_b.status().message());
    REQUIRE_MESSAGE(flat.ok(), flat.status().message());

    // 4 margins x 3 minimum CRFs, margin-major.
    REQUIRE(win_a->sweep.size() == 12u);
    CHECK(win_a->sweep[0].admission.margin == 0.0);
    CHECK(win_a->sweep[0].admission.min_crf == 1.0);
    CHECK(win_a->sweep[1].admission.min_crf == 1.5);
    CHECK(win_a->sweep[2].admission.min_crf == 2.0);
    CHECK(win_a->sweep[3].admission.margin == 0.25);
    CHECK(win_a->sweep[11].admission.margin == 1.0);
    CHECK(win_a->sweep[11].admission.min_crf == 2.0);
    CHECK(win_a->name == "code");
    CHECK(win_a->n_layer == 1u);
    CHECK(win_a->n_expert_used == 1u);
    CHECK(win_a->max_n_expert == 64u);
    CHECK(win_a->stock.uploads == 43u);
    REQUIRE(win_a->fixed_share.has_value());
    CHECK(win_a->fixed_share->cpu_misses == 40u);
    CHECK(win_a->oracle.tokens == 160u);
    CHECK(win_a->locality.adjacent_selections == 159u);

    // The default setting (margin 0.5, min-crf 1.5) is sweep row 7 and passes on the intruder
    // traces; nothing passes when stock has nothing to cut.
    CHECK(win_a->sweep[7].admission.margin == 0.5);
    CHECK(win_a->sweep[7].admission.min_crf == 1.5);
    CHECK(win_a->sweep[7].passes_gate);
    CHECK(win_a->sweep[7].result.uploads == 3u);
    CHECK(win_b->sweep[7].passes_gate);
    for (const bench::MoeSweepRow& row : flat->sweep) CHECK_FALSE(row.passes_gate);
    CHECK(flat->stock.uploads == 3u);

    // Two of three prompt classes pass with the same setting: GO.
    {
        const std::vector<bench::MoeTraceReport> reports{win_a.value(), win_b.value(), flat.value()};
        const bench::MoeVerdict v = bench::moe_p0_verdict(reports);
        CHECK(v.decision == bench::MoeGoNoGo::go);
        CHECK(v.traces == 3u);
        CHECK(v.best_passes == 2u);
        REQUIRE(v.best.has_value());
        CHECK(win_a->sweep[0].passes_gate == false);  // margin 0, min-crf 1 lets cold experts in early
        CHECK(v.reason.find("on 2 of 3 traces") != std::string::npos);

        const std::string text = bench::render_moe_cache_sim_report(reports, v);
        CHECK(text.find("Verdict (design 7.1): GO: ") != std::string::npos);
        CHECK(count_of(text, "Trace: ") == 3u);
        CHECK(count_of(text, "adaptive margin ") == 36u);
        CHECK(count_of(text, "oracle (Belady)") == 3u);
        CHECK(count_of(text, "routing locality: adjacent-token reuse ") == 3u);
        CHECK(count_of(text, "stock, CPU share 1.00") == 3u);
        CHECK(text.find("upload MiB/tok") != std::string::npos);
        CHECK(text.find("CPU miss/tok") != std::string::npos);
        CHECK(text.find("hit rate") != std::string::npos);
        CHECK(text.find("stock uploads nothing") == std::string::npos);
    }
    // One of three: NO-GO.
    {
        const std::vector<bench::MoeTraceReport> reports{win_a.value(), flat.value(), flat.value()};
        const bench::MoeVerdict v = bench::moe_p0_verdict(reports);
        CHECK(v.decision == bench::MoeGoNoGo::no_go);
        CHECK(v.best_passes == 1u);
        CHECK(v.reason.find("best: 1 of 3") != std::string::npos);
        CHECK(bench::render_moe_cache_sim_report(reports, v).find("Verdict (design 7.1): NO-GO: ") !=
              std::string::npos);
    }
    // Nothing passes anywhere: NO-GO with no best setting.
    {
        const std::vector<bench::MoeTraceReport> reports{flat.value(), flat.value(), flat.value()};
        const bench::MoeVerdict v = bench::moe_p0_verdict(reports);
        CHECK(v.decision == bench::MoeGoNoGo::no_go);
        CHECK(v.best_passes == 0u);
        CHECK_FALSE(v.best.has_value());
    }
    // A single trace cannot decide, even when it passes.
    {
        const std::vector<bench::MoeTraceReport> reports{win_a.value()};
        const bench::MoeVerdict v = bench::moe_p0_verdict(reports);
        CHECK(v.decision == bench::MoeGoNoGo::insufficient);
        CHECK(v.best_passes == 1u);
        CHECK(bench::render_moe_cache_sim_report(reports, v).find("Verdict (design 7.1): INSUFFICIENT: ") !=
              std::string::npos);
    }
    {
        const bench::MoeVerdict v = bench::moe_p0_verdict({});
        CHECK(v.decision == bench::MoeGoNoGo::insufficient);
        CHECK(v.traces == 0u);
    }
    // Two traces that both pass decide GO, and the reason says the design asks for three.
    {
        const std::vector<bench::MoeTraceReport> reports{win_a.value(), win_b.value()};
        const bench::MoeVerdict v = bench::moe_p0_verdict(reports);
        CHECK(v.decision == bench::MoeGoNoGo::go);
        CHECK(v.reason.find("3 prompt classes; 2 traces given") != std::string::npos);
    }
    // Two traces, one passing: the third prompt class could still make it two of three, so the
    // gate is not decided (a NO-GO here would be premature).
    {
        const std::vector<bench::MoeTraceReport> reports{win_a.value(), flat.value()};
        const bench::MoeVerdict v = bench::moe_p0_verdict(reports);
        CHECK(v.decision == bench::MoeGoNoGo::insufficient);
        CHECK(v.traces == 2u);
        CHECK(v.best_passes == 1u);
        CHECK(v.reason.find("on 1 of 2 traces; 1 more prompt class could still bring it to 2") !=
              std::string::npos);
        CHECK(bench::render_moe_cache_sim_report(reports, v).find("Verdict (design 7.1): INSUFFICIENT: ") !=
              std::string::npos);
    }
    // Two traces, none passing: no third class can reach two of three, so NO-GO stands.
    {
        const std::vector<bench::MoeTraceReport> reports{flat.value(), flat.value()};
        const bench::MoeVerdict v = bench::moe_p0_verdict(reports);
        CHECK(v.decision == bench::MoeGoNoGo::no_go);
        CHECK(v.best_passes == 0u);
        CHECK(v.reason.find("3 prompt classes; 2 traces given") != std::string::npos);
    }

    // A trace with nothing left to count is an error, not an empty report.
    bench::MoeAnalysisConfig skip_all = cfg;
    skip_all.skip_tokens = 100000;
    auto empty = bench::analyze_moe_cache_trace("empty", cold_intruder_trace(4), skip_all);
    REQUIRE_FALSE(empty.ok());
    CHECK(empty.status().message().find("no token left") != std::string::npos);
}

TEST_CASE("sonder-moe-cache-sim command line reads trace files and prints the verdict") {
    const TempDir dir;
    const std::string code = dir.write("code.mct", bench::serialize_moe_cache_trace(cold_intruder_trace(40)));
    const std::string prose = dir.write("prose.mct", bench::serialize_moe_cache_trace(cold_intruder_trace(30)));
    const std::string mixed = dir.write("mixed.mct", bench::serialize_moe_cache_trace(hot_only_trace(40)));
    const std::string junk = dir.write("junk.mct", "this is not a trace");

    // The files on disk are engine-format traces.
    {
        auto loaded = bench::load_moe_cache_trace(code);
        REQUIRE_MESSAGE(loaded.ok(), loaded.status().message());
        CHECK(loaded->records.size() == 160u);
    }

    const auto run = [](const std::vector<std::string>& args, std::string& out, std::string& err) {
        std::ostringstream o;
        std::ostringstream e;
        const int rc = bench::run_moe_cache_sim_cli(args, o, e);
        out = o.str();
        err = e.str();
        return rc;
    };
    std::string out;
    std::string err;

    CHECK(run({"--cache-mib", "5", code, prose, mixed}, out, err) == 0);
    CHECK(err.empty());
    CHECK(out.find("cache 5 MiB") != std::string::npos);
    CHECK(count_of(out, "Trace: ") == 3u);
    CHECK(count_of(out, "adaptive margin ") == 36u);
    CHECK(count_of(out, "oracle (Belady)") == 3u);
    CHECK(out.find("stock, CPU share") == std::string::npos);
    CHECK(out.find("Verdict (design 7.1): GO: ") != std::string::npos);
    CHECK(out.find("stock uploads nothing") == std::string::npos);

    // A NO-GO is a completed analysis: exit 0, verdict in the text.
    CHECK(run({"--cache-mib", "5", "--fixed-share", "0.5", "--skip-tokens", "4", "--segment-tokens", "8",
               "--oracle-lookahead", "64", code, mixed, mixed},
              out, err) == 0);
    CHECK(out.find("Verdict (design 7.1): NO-GO: ") != std::string::npos);
    CHECK(count_of(out, "stock, CPU share 0.50") == 3u);
    CHECK(out.find("tokens counted 156") != std::string::npos);
    CHECK(out.find("(8 tokens, best 2 experts") != std::string::npos);
    // After the first cycle the hot-only trace uploads nothing more.
    CHECK(count_of(out, "stock uploads nothing") == 2u);

    CHECK(run({"--cache-mib", "5", code}, out, err) == 0);
    CHECK(out.find("Verdict (design 7.1): INSUFFICIENT: ") != std::string::npos);

    CHECK(run({"--help"}, out, err) == 0);
    CHECK(out.find("usage: sonder-moe-cache-sim") != std::string::npos);
    CHECK(out.find("LLAMA_MOE_CACHE_TRACE") != std::string::npos);

    // Usage errors: exit 2 and nothing on stdout.
    for (const std::vector<std::string>& bad : std::vector<std::vector<std::string>>{
             {},
             {code},
             {"--cache-mib", "5"},
             {"--cache-mib", "0", code},
             {"--cache-mib", "262145", code},
             {"--cache-mib", "5x", code},
             {"--cache-mib"},
             {"--cache-mib", "5", "--fixed-share", "1.5", code},
             {"--cache-mib", "5", "--fixed-share", "abc", code},
             {"--cache-mib", "5", "--segment-tokens", "1", code},
             {"--cache-mib", "5", "--skip-tokens", "-1", code},
             {"--cache-mib", "5", "--frobnicate", "1", code}}) {
        CAPTURE(bad.size());
        CHECK(run(bad, out, err) == 2);
        CHECK(out.empty());
        CHECK(err.find("error: ") != std::string::npos);
    }

    // Unreadable or malformed traces: exit 1, the file named, no partial report.
    CHECK(run({"--cache-mib", "5", code, dir.missing("absent.mct")}, out, err) == 1);
    CHECK(out.empty());
    CHECK(err.find("cannot open MoE cache trace") != std::string::npos);
    CHECK(run({"--cache-mib", "5", junk, code}, out, err) == 1);
    CHECK(out.empty());
    CHECK(err.find("junk.mct") != std::string::npos);
    CHECK(err.find("MCT1") != std::string::npos);
    // A cache too small for one token of this trace.
    CHECK(run({"--cache-mib", "1", code, prose}, out, err) == 1);
    CHECK(err.find("too small") != std::string::npos);
}
}
