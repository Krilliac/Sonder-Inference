// Offline simulator for the engine's MoE expert cache: see moe_cache_sim.hpp.
//
// The trace reader, the slot budget and ClassLru::plan_stock mirror llama.cpp
// v1.0.0 (scripts/moe-cache-tune.py and src/llama-moe-cache.cpp; MIT,
// Copyright (c) 2023-2026 The ggml authors). The arithmetic keeps the engine's
// types (float CRF, int64 clocks) so a replay with the capture's own cache
// size and share makes the same decisions as the run that wrote the trace.
#include "sonder/inference/moe_cache_sim.hpp"

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <ostream>
#include <set>
#include <utility>

namespace sonder::inference::bench {

namespace {

constexpr std::int64_t kMaxBatch = 32;            // llama_moe_cache::impl::max_batch
constexpr std::int64_t kSmallBatchTokens = 8;     // the engine's "ubatch <= 8" statistics class
constexpr std::uint32_t kMaxZeroSlots = 64;       // CPU (zero) slots per group, at most
constexpr std::uint64_t kMaxCacheMib = 262144;    // same ceiling as --moe-cache-mib
constexpr std::uint64_t kMaxAlignment = std::uint64_t{1} << 30;
constexpr std::uint64_t kMaxTensorExpertBytes = std::uint64_t{1} << 34;
constexpr std::uint64_t kNever = std::numeric_limits<std::uint64_t>::max();

Status bad(std::string message) { return Status(ErrorCode::invalid_argument, std::move(message)); }

std::uint64_t saturating_add(std::uint64_t a, std::uint64_t b) noexcept {
    return a > std::numeric_limits<std::uint64_t>::max() - b ? std::numeric_limits<std::uint64_t>::max() : a + b;
}

std::uint64_t saturating_mul(std::uint64_t a, std::uint64_t b) noexcept {
    if (a == 0 || b == 0) return 0;
    return a > std::numeric_limits<std::uint64_t>::max() / b ? std::numeric_limits<std::uint64_t>::max() : a * b;
}

// ---------------------------------------------------------------------------
// Little-endian reader and writer (the engine writes host order on little
// endian hosts; decoding byte by byte keeps this portable).

class Reader {
public:
    explicit Reader(std::string_view data) : data_(data) {}

    [[nodiscard]] std::size_t pos() const noexcept { return pos_; }
    [[nodiscard]] std::size_t remaining() const noexcept { return data_.size() - pos_; }
    void skip(std::size_t n) noexcept { pos_ += n; }

    [[nodiscard]] bool u32(std::uint32_t& out) noexcept {
        if (remaining() < 4) return false;
        std::uint32_t v = 0;
        for (std::size_t i = 0; i < 4; ++i) {
            v |= static_cast<std::uint32_t>(static_cast<unsigned char>(data_[pos_ + i])) << (8 * i);
        }
        pos_ += 4;
        out = v;
        return true;
    }
    [[nodiscard]] bool i32(std::int32_t& out) noexcept {
        std::uint32_t v = 0;
        if (!u32(v)) return false;
        out = static_cast<std::int32_t>(v);
        return true;
    }
    [[nodiscard]] bool u64(std::uint64_t& out) noexcept {
        if (remaining() < 8) return false;
        std::uint64_t v = 0;
        for (std::size_t i = 0; i < 8; ++i) {
            v |= static_cast<std::uint64_t>(static_cast<unsigned char>(data_[pos_ + i])) << (8 * i);
        }
        pos_ += 8;
        out = v;
        return true;
    }
    [[nodiscard]] bool f64(double& out) noexcept {
        std::uint64_t v = 0;
        if (!u64(v)) return false;
        out = std::bit_cast<double>(v);
        return true;
    }

private:
    std::string_view data_;
    std::size_t pos_ = 0;
};

void put_u32(std::string& out, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<char>((v >> (8 * i)) & 0xFFU));
}
void put_u64(std::string& out, std::uint64_t v) {
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<char>((v >> (8 * i)) & 0xFFU));
}

// Layer -> index of its group, -1 when the layer is not traced.
std::vector<std::int32_t> group_of_layers(const MoeCacheTrace& trace) {
    std::vector<std::int32_t> out(trace.n_layer, -1);
    for (std::size_t ig = 0; ig < trace.groups.size(); ++ig) {
        for (const std::uint32_t il : trace.groups[ig].layers) out[il] = static_cast<std::int32_t>(ig);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Slot budget, as the engine's constructor computes it

std::uint64_t pad_to(std::uint64_t x, std::uint64_t alignment) noexcept {
    return (x + alignment - 1) / alignment * alignment;
}

std::uint64_t alloc_bytes(const MoeTraceGroup& g, std::uint64_t n_slots, std::uint32_t n_zero) noexcept {
    std::uint64_t total = 0;
    for (const std::uint64_t nb2 : g.tensor_expert_bytes) {
        // validate_moe_cache_trace bounds every factor, so this cannot overflow.
        total += pad_to(nb2 * (n_slots + n_zero + 1), g.alignment);
    }
    return total;
}

std::uint32_t slots_of(const MoeTraceGroup& g, std::uint64_t cache_mib, std::uint32_t n_zero,
                       std::uint32_t n_expert_used) noexcept {
    const double size = static_cast<double>(cache_mib) * 1024.0 * 1024.0;
    const double budget_d = size * g.split / g.split_sum * static_cast<double>(g.host_bytes) /
                            static_cast<double>(g.device_host_bytes);
    if (!(budget_d > 0.0)) return 0;
    const std::uint64_t budget =
        budget_d >= 9.0e18 ? std::uint64_t{9000000000000000000ULL} : static_cast<std::uint64_t>(budget_d);
    if (alloc_bytes(g, 0, n_zero) > budget) return 0;
    std::uint64_t lo = 0;
    std::uint64_t hi = static_cast<std::uint64_t>(g.layers.size()) * g.n_expert;
    while (lo < hi) {
        const std::uint64_t mid = (lo + hi + 1) / 2;
        if (alloc_bytes(g, mid, n_zero) <= budget) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    return lo >= n_expert_used ? static_cast<std::uint32_t>(lo) : 0U;
}

// ---------------------------------------------------------------------------
// ClassLRU: one LRU list per frequency class over the experts of a group of
// layers (moe_cache_lru in the engine).
//
// CRF = uses of an expert, decayed with a half-life of 128 layer tokens and
// kept across evictions; class = floor(log2(CRF)), at most 7; the victim is an
// unused slot, or the least recently used slot of each class list that the
// current lookup does not select, with the largest age / 2^class.

struct PlanCounts {
    std::uint32_t hits = 0;
    std::uint32_t uploads = 0;
    std::uint32_t cpu = 0;
};

class ClassLru {
public:
    static constexpr int kClasses = 8;
    static constexpr float kCrfHalfLife = 128.0F;  // tokens

    ClassLru(std::uint32_t n_layer, std::uint32_t n_expert, std::uint32_t n_slots)
        : n_expert_(static_cast<std::int32_t>(n_expert)), n_slots_(static_cast<std::int32_t>(n_slots)) {
        const std::size_t n_keys = static_cast<std::size_t>(n_layer) * n_expert;
        slot_of_.assign(n_keys, n_slots_);
        key_of_.assign(n_slots, -1);
        prev_.resize(n_slots);
        next_.resize(n_slots);
        for (std::int32_t s = 0; s < n_slots_; ++s) {
            prev_[static_cast<std::size_t>(s)] = s - 1;
            next_[static_cast<std::size_t>(s)] = s + 1 < n_slots_ ? s + 1 : -1;
        }
        std::fill(std::begin(head_), std::end(head_), -1);
        std::fill(std::begin(tail_), std::end(tail_), -1);
        head_[0] = n_slots_ > 0 ? 0 : -1;
        tail_[0] = n_slots_ - 1;
        list_of_.assign(n_slots, 0);
        crf_.assign(n_keys, 0.0F);
        last_use_.assign(n_keys, -1);
        clock_.assign(n_layer, 0);
        seen_.assign(n_expert, 0);
    }

    [[nodiscard]] std::int32_t n_slots() const noexcept { return n_slots_; }
    [[nodiscard]] bool full() const noexcept { return n_filled_ == n_slots_; }

    // The engine's plan(): n_cpu(n) of the n misses, those with the lowest
    // CRF, are left to the CPU; a miss with no free zero slot for all of its
    // tokens is uploaded instead. Returns false when the ids select more
    // distinct experts than there are slots, or no victim exists.
    template <typename F>
    [[nodiscard]] bool plan_stock(std::int32_t il, std::span<const std::int32_t> ids, std::int32_t n_used,
                                  std::int32_t n_zero, F&& n_cpu, PlanCounts& counts) {
        if (!begin_plan(il, ids, counts)) return false;
        const std::int64_t n_tokens = static_cast<std::int64_t>(ids.size()) / n_used;

        const std::size_t n_c = std::min<std::size_t>(n_cpu(misses_.size()), misses_.size());
        if (n_c > 0) {
            // All misses are used at the same clock, so their CRF compare without decay.
            std::sort(misses_.begin(), misses_.end(), [&](std::int32_t a, std::int32_t b) {
                const float crf_a = crf_[key(il, a)];
                const float crf_b = crf_[key(il, b)];
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });
            token_zero_.assign(static_cast<std::size_t>(n_tokens), 0);
            std::size_t n_keep = n_c;
            for (std::size_t i = 0; i < n_keep;) {
                const std::int32_t e = misses_[i];
                const std::int32_t z = free_zero_slot(ids, n_used, e);
                if (z >= n_zero) {
                    std::swap(misses_[i], misses_[--n_keep]);
                    continue;
                }
                take_zero_slot(ids, n_used, e, z);
                counts.cpu++;
                i++;
            }
            misses_.erase(misses_.begin(), misses_.begin() + static_cast<std::ptrdiff_t>(n_keep));
        }

        std::sort(misses_.begin(), misses_.end());
        for (const std::int32_t e : misses_) {
            const std::int32_t s = victim(il);
            if (s < 0) return false;
            fill(il, e, s);
            counts.uploads++;
        }
        clock_[static_cast<std::size_t>(il)] += n_tokens;
        return true;
    }

    // The proposed admission rule: each miss, hottest first, asks
    // moe_admit_upload with the victim it would evict.
    [[nodiscard]] bool plan_adaptive(std::int32_t il, std::span<const std::int32_t> ids, std::int32_t n_used,
                                     std::int32_t n_zero, const MoeAdmissionParams& params, PlanCounts& counts) {
        if (!begin_plan(il, ids, counts)) return false;
        const std::int64_t n_tokens = static_cast<std::int64_t>(ids.size()) / n_used;

        std::sort(misses_.begin(), misses_.end(), [&](std::int32_t a, std::int32_t b) {
            const float crf_a = crf_[key(il, a)];
            const float crf_b = crf_[key(il, b)];
            return crf_a != crf_b ? crf_a > crf_b : a < b;
        });
        token_zero_.assign(static_cast<std::size_t>(n_tokens), 0);
        for (const std::int32_t e : misses_) {
            const std::int32_t s = victim(il);
            if (s < 0) return false;
            const std::int32_t victim_key = key_of_[static_cast<std::size_t>(s)];
            const std::int32_t z = free_zero_slot(ids, n_used, e);

            MoeAdmissionInput in;
            in.miss_crf = crf_[key(il, e)];
            in.victim_empty = victim_key < 0;
            in.victim_crf = victim_key < 0 ? 0.0F : decayed_crf(victim_key / n_expert_, victim_key);
            in.cpu_slot_free = z < n_zero;
            if (moe_admit_upload(in, params)) {
                fill(il, e, s);
                counts.uploads++;
            } else {
                take_zero_slot(ids, n_used, e, z);
                counts.cpu++;
            }
        }
        clock_[static_cast<std::size_t>(il)] += n_tokens;
        return true;
    }

private:
    [[nodiscard]] std::size_t key(std::int32_t il, std::int32_t e) const noexcept {
        return static_cast<std::size_t>(il) * static_cast<std::size_t>(n_expert_) + static_cast<std::size_t>(e);
    }

    // Marks the selected experts, counts their use, promotes the hits and
    // leaves the misses in misses_.
    [[nodiscard]] bool begin_plan(std::int32_t il, std::span<const std::int32_t> ids, PlanCounts& counts) {
        counts = {};
        if (++seen_gen_ == 0) {
            std::fill(seen_.begin(), seen_.end(), 0U);
            seen_gen_ = 1;
        }
        uniq_.clear();
        for (const std::int32_t e : ids) {
            auto& mark = seen_[static_cast<std::size_t>(e)];
            if (mark != seen_gen_) {
                mark = seen_gen_;
                uniq_.push_back(e);
            }
        }
        if (uniq_.size() > static_cast<std::size_t>(n_slots_)) return false;

        misses_.clear();
        for (const std::int32_t e : uniq_) {
            const std::size_t k = key(il, e);
            use(il, k);
            if (slot_of_[k] < n_slots_) {
                move(slot_of_[k], class_of(k));
                counts.hits++;
            } else {
                misses_.push_back(e);
            }
        }
        return true;
    }

    // Moves slot s to the most recently used end of list c.
    void move(std::int32_t s, int c) noexcept {
        const auto si = static_cast<std::size_t>(s);
        const int from = list_of_[si];
        if (from == c && s == tail_[from]) return;
        if (prev_[si] >= 0) {
            next_[static_cast<std::size_t>(prev_[si])] = next_[si];
        } else {
            head_[from] = next_[si];
        }
        if (next_[si] >= 0) {
            prev_[static_cast<std::size_t>(next_[si])] = prev_[si];
        } else {
            tail_[from] = prev_[si];
        }
        prev_[si] = tail_[c];
        next_[si] = -1;
        if (tail_[c] >= 0) {
            next_[static_cast<std::size_t>(tail_[c])] = s;
        } else {
            head_[c] = s;
        }
        tail_[c] = s;
        list_of_[si] = static_cast<std::int8_t>(c);
    }

    // For a key after use(): its CRF is >= 1, so log2 is >= 0 and the cast is the floor.
    [[nodiscard]] int class_of(std::size_t k) const noexcept {
        return std::min(kClasses - 1, static_cast<int>(std::log2(crf_[k])));
    }

    // The CRF of a key, decayed by the time since its last use; 0 before the first use.
    [[nodiscard]] float decayed_crf(std::int32_t il, std::size_t k) const noexcept {
        const std::int64_t age = clock_[static_cast<std::size_t>(il)] - last_use_[k];
        return crf_[k] * std::exp2(static_cast<float>(-age) / kCrfHalfLife);
    }
    [[nodiscard]] float decayed_crf(std::int32_t il, std::int32_t k) const noexcept {
        return decayed_crf(il, static_cast<std::size_t>(k));
    }

    void use(std::int32_t il, std::size_t k) noexcept {
        crf_[k] = decayed_crf(il, k) + 1.0F;
        last_use_[k] = clock_[static_cast<std::size_t>(il)];
    }

    // The experts selected by this plan must not be evicted, nor the slots it filled already.
    [[nodiscard]] bool is_selected(std::int32_t il, std::int32_t k) const noexcept {
        if (k < 0) return false;
        if (k / n_expert_ != il) return false;
        return seen_[static_cast<std::size_t>(k % n_expert_)] == seen_gen_;
    }

    [[nodiscard]] std::int32_t victim(std::int32_t il) const noexcept {
        std::int32_t res = -1;
        double res_score = -1.0;
        for (int c = 0; c < kClasses; ++c) {
            std::int32_t s = head_[c];
            while (s >= 0 && is_selected(il, key_of_[static_cast<std::size_t>(s)])) {
                s = next_[static_cast<std::size_t>(s)];
            }
            if (s < 0) continue;
            const std::int32_t k = key_of_[static_cast<std::size_t>(s)];
            if (k < 0) return s;  // unused slot
            const std::int64_t age =
                clock_[static_cast<std::size_t>(k / n_expert_)] - last_use_[static_cast<std::size_t>(k)];
            const double score = std::ldexp(static_cast<double>(age), -c);  // age / 2^class
            if (score > res_score) {
                res = s;
                res_score = score;
            }
        }
        return res;
    }

    void fill(std::int32_t il, std::int32_t e, std::int32_t s) noexcept {
        const auto si = static_cast<std::size_t>(s);
        if (key_of_[si] >= 0) {
            slot_of_[static_cast<std::size_t>(key_of_[si])] = n_slots_;
        } else {
            n_filled_++;
        }
        const std::size_t k = key(il, e);
        key_of_[si] = static_cast<std::int32_t>(k);
        slot_of_[k] = s;
        move(s, class_of(k));
    }

    // The first zero slot none of the tokens that select e uses yet (64 when none is left).
    [[nodiscard]] std::int32_t free_zero_slot(std::span<const std::int32_t> ids, std::int32_t n_used,
                                              std::int32_t e) const noexcept {
        std::uint64_t used = 0;
        const auto n = static_cast<std::size_t>(n_used);
        for (std::size_t it = 0; it < token_zero_.size(); ++it) {
            for (std::size_t k = 0; k < n; ++k) {
                if (ids[it * n + k] == e) used |= token_zero_[it];
            }
        }
        std::int32_t z = 0;
        while (z < 64 && ((used >> z) & 1U) != 0) z++;
        return z;
    }

    void take_zero_slot(std::span<const std::int32_t> ids, std::int32_t n_used, std::int32_t e,
                        std::int32_t z) noexcept {
        const auto n = static_cast<std::size_t>(n_used);
        for (std::size_t it = 0; it < token_zero_.size(); ++it) {
            for (std::size_t k = 0; k < n; ++k) {
                if (ids[it * n + k] == e) token_zero_[it] |= std::uint64_t{1} << z;
            }
        }
    }

    std::int32_t n_expert_ = 0;
    std::int32_t n_slots_ = 0;
    std::vector<std::int32_t> slot_of_;  // [n_layer*n_expert] slot of the expert, n_slots when not cached
    std::vector<std::int32_t> key_of_;   // [n_slots] key of the expert in the slot, -1 if empty
    std::vector<std::int32_t> prev_;     // [n_slots] -1 at the ends
    std::vector<std::int32_t> next_;
    std::int32_t head_[kClasses] = {};
    std::int32_t tail_[kClasses] = {};
    std::vector<std::int8_t> list_of_;   // [n_slots] class list of the slot
    std::int32_t n_filled_ = 0;
    std::vector<float> crf_;                 // [n_layer*n_expert]
    std::vector<std::int64_t> last_use_;     // [n_layer*n_expert] layer clock at the last use
    std::vector<std::int64_t> clock_;        // [n_layer] tokens seen by the layer
    std::vector<std::uint32_t> seen_;        // [n_expert] == seen_gen_ if selected by the current plan
    std::uint32_t seen_gen_ = 0;
    std::vector<std::int32_t> uniq_;
    std::vector<std::int32_t> misses_;
    std::vector<std::uint64_t> token_zero_;  // [n_tokens] zero slots used by each token
};

// ---------------------------------------------------------------------------
// Shared replay bookkeeping

// Per record: whether it is counted (after skip_tokens), and the token total.
// Tokens are counted at the lowest traced layer, as upstream's tuner does.
struct Counting {
    std::vector<char> counted;
    std::uint64_t tokens = 0;
};

Counting count_records(const MoeCacheTrace& trace, std::uint64_t skip_tokens) {
    Counting out;
    out.counted.assign(trace.records.size(), 0);
    if (trace.records.empty()) return out;
    std::int32_t first = trace.records.front().layer;
    for (const MoeTraceRecord& r : trace.records) first = std::min(first, r.layer);
    std::uint64_t seen = 0;
    for (std::size_t i = 0; i < trace.records.size(); ++i) {
        const MoeTraceRecord& r = trace.records[i];
        const std::uint64_t n_tokens = r.n_ids / static_cast<std::uint32_t>(r.n_used);
        if (r.layer == first) {
            seen += n_tokens;
            if (seen > skip_tokens) out.tokens += n_tokens;
        }
        out.counted[i] = seen > skip_tokens ? 1 : 0;
    }
    return out;
}

// The engine serves a lookup from the cache only for small batches that select
// no more experts than the group has slots (get_slot_map). The engine's bound is
// n_tokens * n_expert_used, the model's maximum per token; r.n_ids is n_tokens *
// r.n_used, the count this record routed. The two are equal for every model the
// pinned engine caches (each MoE layer routes n_expert_used experts); a record
// with a smaller n_used would be bounded here by what it really selected.
bool cache_serves(const MoeTraceRecord& r, const MoeTraceGroup& g, std::uint32_t n_slots) noexcept {
    if (n_slots == 0) return false;
    const std::int64_t n_tokens = static_cast<std::int64_t>(r.n_ids) / r.n_used;
    if (n_tokens > kMaxBatch) return false;
    const std::int64_t selected = std::min<std::int64_t>(static_cast<std::int64_t>(r.n_ids), g.n_expert);
    return selected <= static_cast<std::int64_t>(n_slots);
}

std::uint64_t distinct_count(std::span<const std::int32_t> ids, std::vector<std::int32_t>& scratch) {
    scratch.assign(ids.begin(), ids.end());
    std::sort(scratch.begin(), scratch.end());
    return static_cast<std::uint64_t>(std::unique(scratch.begin(), scratch.end()) - scratch.begin());
}

Status check_cache_mib(std::uint64_t cache_mib) {
    if (cache_mib == 0 || cache_mib > kMaxCacheMib) {
        return bad("cache size must be from 1 to " + std::to_string(kMaxCacheMib) + " MiB");
    }
    return {};
}

void add_counts(MoeSimResult& out, const MoeTraceRecord& r, const MoeTraceGroup& g, std::uint32_t n_expert_used,
                const PlanCounts& counts) {
    out.lookups++;
    const std::uint64_t misses = static_cast<std::uint64_t>(counts.uploads) + counts.cpu;
    out.hits += counts.hits;
    out.misses += misses;
    if (static_cast<std::uint64_t>(r.n_ids) <= static_cast<std::uint64_t>(kSmallBatchTokens) * n_expert_used) {
        out.hits_small += counts.hits;
        out.misses_small += misses;
    }
    out.uploads += counts.uploads;
    out.uploaded_bytes = saturating_add(out.uploaded_bytes, saturating_mul(counts.uploads, g.expert_bytes()));
    out.cpu_misses += counts.cpu;
}

std::string fmt(const char* format, double value) {
    char buf[64];
    std::snprintf(buf, sizeof buf, format, value);
    return buf;
}

std::string percent(std::optional<double> ratio) {
    return ratio ? fmt("%.2f%%", *ratio * 100.0) : std::string("n/a");
}

std::string pad_right(std::string text, std::size_t width) {
    if (text.size() < width) text.append(width - text.size(), ' ');
    return text;
}

std::string pad_left(const std::string& text, std::size_t width) {
    return text.size() < width ? std::string(width - text.size(), ' ') + text : text;
}

}  // namespace

// ---------------------------------------------------------------------------
// Trace

std::uint64_t MoeTraceGroup::expert_bytes() const noexcept {
    std::uint64_t total = 0;
    for (const std::uint64_t nb2 : tensor_expert_bytes) total = saturating_add(total, nb2);
    return total;
}

void MoeCacheTrace::add_record(std::int32_t layer, std::int32_t n_used, const std::vector<std::int32_t>& record_ids) {
    MoeTraceRecord r;
    r.layer = layer;
    r.n_used = n_used;
    r.first_id = ids.size();
    r.n_ids = static_cast<std::uint32_t>(record_ids.size());
    ids.insert(ids.end(), record_ids.begin(), record_ids.end());
    records.push_back(r);
}

std::span<const std::int32_t> MoeCacheTrace::ids_of(const MoeTraceRecord& record) const noexcept {
    return std::span<const std::int32_t>(ids).subspan(static_cast<std::size_t>(record.first_id), record.n_ids);
}

Status validate_moe_cache_trace(const MoeCacheTrace& trace) {
    if (trace.n_layer == 0 || trace.n_layer > kMaxMoeTraceLayers) {
        return bad("MoE cache trace: layer count " + std::to_string(trace.n_layer) + " is out of range");
    }
    if (trace.n_expert_used == 0 || trace.n_expert_used > kMaxMoeTraceExperts) {
        return bad("MoE cache trace: experts per token " + std::to_string(trace.n_expert_used) +
                   " is out of range");
    }
    if (trace.groups.empty()) return bad("MoE cache trace: no layer group (no layer was cached)");
    if (trace.groups.size() > trace.n_layer) return bad("MoE cache trace: more groups than layers");

    std::vector<std::int32_t> group_of(trace.n_layer, -1);
    for (std::size_t ig = 0; ig < trace.groups.size(); ++ig) {
        const MoeTraceGroup& g = trace.groups[ig];
        const std::string where = "MoE cache trace: group " + std::to_string(ig);
        if (g.n_expert == 0 || g.n_expert > kMaxMoeTraceExperts ||
            static_cast<std::uint64_t>(trace.n_layer) * g.n_expert > kMaxMoeTraceLayerExperts) {
            return bad(where + ": expert count " + std::to_string(g.n_expert) + " is out of range");
        }
        if (g.layers.empty()) return bad(where + " has no layer");
        for (const std::uint32_t il : g.layers) {
            if (il >= trace.n_layer) return bad(where + ": layer " + std::to_string(il) + " is out of range");
            if (group_of[il] >= 0) return bad(where + ": layer " + std::to_string(il) + " is in two groups");
            group_of[il] = static_cast<std::int32_t>(ig);
        }
        if (!std::isfinite(g.split) || g.split < 0.0 || !std::isfinite(g.split_sum) || !(g.split_sum > 0.0) ||
            g.split > g.split_sum) {
            return bad(where + ": the budget split is not a share of a positive sum");
        }
        if (g.host_bytes == 0 || g.device_host_bytes < g.host_bytes) {
            return bad(where + ": host expert bytes are inconsistent");
        }
        if (g.alignment == 0 || g.alignment > kMaxAlignment) return bad(where + ": alignment is out of range");
        if (g.tensor_expert_bytes.empty() || g.tensor_expert_bytes.size() > kMaxMoeTraceTensors) {
            return bad(where + ": expert tensor count is out of range");
        }
        for (const std::uint64_t nb2 : g.tensor_expert_bytes) {
            if (nb2 == 0 || nb2 > kMaxTensorExpertBytes) return bad(where + ": expert size is out of range");
        }
    }

    for (std::size_t i = 0; i < trace.records.size(); ++i) {
        const MoeTraceRecord& r = trace.records[i];
        const std::string where = "MoE cache trace: record " + std::to_string(i);
        if (r.layer < 0 || static_cast<std::uint32_t>(r.layer) >= trace.n_layer ||
            group_of[static_cast<std::size_t>(r.layer)] < 0) {
            return bad(where + ": layer " + std::to_string(r.layer) + " is not a traced layer");
        }
        const MoeTraceGroup& g = trace.groups[static_cast<std::size_t>(group_of[static_cast<std::size_t>(r.layer)])];
        if (r.n_used <= 0 || static_cast<std::uint32_t>(r.n_used) > g.n_expert ||
            static_cast<std::uint32_t>(r.n_used) > trace.n_expert_used) {
            return bad(where + ": experts per token " + std::to_string(r.n_used) + " is out of range");
        }
        if (r.n_ids == 0 || r.n_ids % static_cast<std::uint32_t>(r.n_used) != 0) {
            return bad(where + ": " + std::to_string(r.n_ids) + " ids is not a multiple of " +
                       std::to_string(r.n_used) + " experts per token");
        }
        if (r.first_id > trace.ids.size() || r.n_ids > trace.ids.size() - r.first_id) {
            return bad(where + ": ids are out of range");
        }
        for (const std::int32_t e : trace.ids_of(r)) {
            if (e < 0 || static_cast<std::uint32_t>(e) >= g.n_expert) {
                return bad(where + ": expert id " + std::to_string(e) + " is out of range");
            }
        }
    }
    return {};
}

Result<MoeCacheTrace> parse_moe_cache_trace(std::string_view bytes) {
    if (bytes.size() < kMoeCacheTraceMagic.size() ||
        bytes.substr(0, kMoeCacheTraceMagic.size()) != kMoeCacheTraceMagic) {
        return bad("not a MoE cache trace (it does not start with MCT1)");
    }
    Reader in(bytes);
    in.skip(kMoeCacheTraceMagic.size());
    const auto truncated = [&in]() {
        return bad("MoE cache trace is truncated at byte " + std::to_string(in.pos()) +
                   " (the engine finishes the file when the model is unloaded; stop the server cleanly)");
    };

    MoeCacheTrace trace;
    std::uint32_t n_group = 0;
    if (!in.u32(trace.n_layer) || !in.u32(trace.n_expert_used) || !in.u32(n_group)) return truncated();
    if (trace.n_layer > kMaxMoeTraceLayers || n_group > trace.n_layer) {
        return bad("MoE cache trace: layer or group count is out of range");
    }
    trace.groups.reserve(n_group);
    for (std::uint32_t ig = 0; ig < n_group; ++ig) {
        MoeTraceGroup g;
        std::uint32_t n_layers = 0;
        if (!in.u32(g.device) || !in.u32(g.n_expert) || !in.u32(n_layers)) return truncated();
        if (n_layers > trace.n_layer) return bad("MoE cache trace: a group has more layers than the model");
        g.layers.resize(n_layers);
        for (std::uint32_t& il : g.layers) {
            if (!in.u32(il)) return truncated();
        }
        std::uint32_t n_tensors = 0;
        if (!in.f64(g.split) || !in.f64(g.split_sum) || !in.u64(g.host_bytes) || !in.u64(g.device_host_bytes) ||
            !in.u64(g.alignment) || !in.u32(n_tensors)) {
            return truncated();
        }
        if (n_tensors > kMaxMoeTraceTensors) return bad("MoE cache trace: expert tensor count is out of range");
        g.tensor_expert_bytes.resize(n_tensors);
        for (std::uint64_t& nb2 : g.tensor_expert_bytes) {
            if (!in.u64(nb2)) return truncated();
        }
        trace.groups.push_back(std::move(g));
    }

    trace.ids.reserve(in.remaining() / 4);
    while (in.remaining() > 0) {
        MoeTraceRecord r;
        std::int32_t n_ids = 0;
        if (!in.i32(r.layer) || !in.i32(r.n_used) || !in.i32(n_ids)) return truncated();
        if (n_ids < 0) return bad("MoE cache trace: a record has a negative id count");
        if (in.remaining() / 4 < static_cast<std::size_t>(n_ids)) return truncated();
        r.first_id = trace.ids.size();
        r.n_ids = static_cast<std::uint32_t>(n_ids);
        for (std::int32_t i = 0; i < n_ids; ++i) {
            std::int32_t e = 0;
            if (!in.i32(e)) return truncated();
            trace.ids.push_back(e);
        }
        trace.records.push_back(r);
    }

    if (Status st = validate_moe_cache_trace(trace); !st.ok()) return st;
    return trace;
}

Result<MoeCacheTrace> load_moe_cache_trace(const std::string& path) {
    const std::u8string u8(path.begin(), path.end());
    std::ifstream in(std::filesystem::path(u8), std::ios::binary);
    if (!in) return Status(ErrorCode::io_error, "cannot open MoE cache trace: " + path);
    in.seekg(0, std::ios::end);
    const std::streamoff size = in.tellg();
    if (size > static_cast<std::streamoff>(kMaxMoeTraceFileBytes)) {
        return bad("MoE cache trace is too large (over 1 GiB): " + path);
    }
    in.clear();
    in.seekg(0, std::ios::beg);
    std::string bytes;
    if (size > 0) bytes.reserve(static_cast<std::size_t>(size));
    char buf[64 * 1024];
    while (in.read(buf, sizeof(buf)) || in.gcount() > 0) {
        bytes.append(buf, static_cast<std::size_t>(in.gcount()));
        if (bytes.size() > kMaxMoeTraceFileBytes) return bad("MoE cache trace is too large (over 1 GiB): " + path);
    }
    auto parsed = parse_moe_cache_trace(bytes);
    if (!parsed.ok()) return Status(parsed.status().code(), path + ": " + parsed.status().message());
    return parsed;
}

std::string serialize_moe_cache_trace(const MoeCacheTrace& trace) {
    std::string out(kMoeCacheTraceMagic);
    put_u32(out, trace.n_layer);
    put_u32(out, trace.n_expert_used);
    put_u32(out, static_cast<std::uint32_t>(trace.groups.size()));
    for (const MoeTraceGroup& g : trace.groups) {
        put_u32(out, g.device);
        put_u32(out, g.n_expert);
        put_u32(out, static_cast<std::uint32_t>(g.layers.size()));
        for (const std::uint32_t il : g.layers) put_u32(out, il);
        put_u64(out, std::bit_cast<std::uint64_t>(g.split));
        put_u64(out, std::bit_cast<std::uint64_t>(g.split_sum));
        put_u64(out, g.host_bytes);
        put_u64(out, g.device_host_bytes);
        put_u64(out, g.alignment);
        put_u32(out, static_cast<std::uint32_t>(g.tensor_expert_bytes.size()));
        for (const std::uint64_t nb2 : g.tensor_expert_bytes) put_u64(out, nb2);
    }
    for (const MoeTraceRecord& r : trace.records) {
        put_u32(out, static_cast<std::uint32_t>(r.layer));
        put_u32(out, static_cast<std::uint32_t>(r.n_used));
        put_u32(out, r.n_ids);
        for (const std::int32_t e : trace.ids_of(r)) put_u32(out, static_cast<std::uint32_t>(e));
    }
    return out;
}

// ---------------------------------------------------------------------------
// Admission rule

bool moe_admit_upload(const MoeAdmissionInput& in, const MoeAdmissionParams& params) noexcept {
    if (in.victim_empty) return true;    // the cache fills as fast as stock
    if (!in.cpu_slot_free) return true;  // the CPU cannot take this miss
    const double miss = static_cast<double>(in.miss_crf);
    return miss >= params.min_crf && miss >= (1.0 + params.margin) * static_cast<double>(in.victim_crf);
}

// ---------------------------------------------------------------------------
// Replay

std::optional<double> MoeSimResult::hit_rate_small() const noexcept {
    const std::uint64_t n = hits_small + misses_small;
    if (n == 0) return std::nullopt;
    return static_cast<double>(hits_small) / static_cast<double>(n);
}

std::optional<double> MoeSimResult::hit_rate() const noexcept {
    const std::uint64_t n = hits + misses;
    if (n == 0) return std::nullopt;
    return static_cast<double>(hits) / static_cast<double>(n);
}

double MoeSimResult::uploaded_bytes_per_token() const noexcept {
    return tokens == 0 ? 0.0 : static_cast<double>(uploaded_bytes) / static_cast<double>(tokens);
}

double MoeSimResult::cpu_misses_per_token() const noexcept {
    return tokens == 0 ? 0.0 : static_cast<double>(cpu_misses) / static_cast<double>(tokens);
}

Result<MoeSimResult> simulate_moe_cache(const MoeCacheTrace& trace, const MoeSimConfig& config) {
    if (Status st = validate_moe_cache_trace(trace); !st.ok()) return st;
    if (Status st = check_cache_mib(config.cache_mib); !st.ok()) return st;
    const bool adaptive = config.policy == MoeSimPolicy::adaptive;
    if (!adaptive && (!std::isfinite(config.cpu_share) || config.cpu_share < 0.0 || config.cpu_share > 1.0)) {
        return bad("CPU share must be from 0.0 to 1.0");
    }
    if (adaptive && (!std::isfinite(config.admission.margin) || config.admission.margin < 0.0 ||
                     !std::isfinite(config.admission.min_crf) || config.admission.min_crf < 1.0)) {
        return bad("admission margin must be >= 0 and minimum CRF must be >= 1");
    }

    // The engine keeps the share as a float and applies it in 1/65536 steps
    // with a per-layer carry, so the share is right on average.
    const float share = adaptive ? 0.0F : static_cast<float>(config.cpu_share);
    const auto share_q = static_cast<std::uint32_t>(std::lround(share * 65536.0F));
    const std::uint32_t n_zero =
        adaptive || share > 0.0F ? std::min(trace.n_expert_used, kMaxZeroSlots) : 0U;

    MoeSimResult out;
    std::vector<std::optional<ClassLru>> caches;
    caches.reserve(trace.groups.size());
    bool any_cached = false;
    for (const MoeTraceGroup& g : trace.groups) {
        const std::uint32_t n = slots_of(g, config.cache_mib, n_zero, trace.n_expert_used);
        out.group_slots.push_back(n);
        if (n > 0) {
            caches.emplace_back(std::in_place, trace.n_layer, g.n_expert, n);
            any_cached = true;
        } else {
            caches.emplace_back();
        }
    }
    if (!any_cached) {
        return bad("a " + std::to_string(config.cache_mib) +
                   " MiB MoE cache is too small to hold the experts of one token for this trace");
    }

    const std::vector<std::int32_t> group_of = group_of_layers(trace);
    const Counting counting = count_records(trace, config.skip_tokens);
    out.tokens = counting.tokens;
    std::vector<std::uint32_t> carry(trace.n_layer, 0);
    std::vector<std::int32_t> scratch;

    for (std::size_t i = 0; i < trace.records.size(); ++i) {
        const MoeTraceRecord& r = trace.records[i];
        const auto ig = static_cast<std::size_t>(group_of[static_cast<std::size_t>(r.layer)]);
        const MoeTraceGroup& g = trace.groups[ig];
        const std::span<const std::int32_t> ids = trace.ids_of(r);
        const bool counted = counting.counted[i] != 0;
        if (!cache_serves(r, g, out.group_slots[ig])) {
            if (counted) {
                out.uncached_lookups++;
                out.uncached_experts += distinct_count(ids, scratch);
            }
            continue;
        }
        ClassLru& cache = *caches[ig];
        PlanCounts counts;
        bool planned = false;
        if (adaptive) {
            planned = cache.plan_adaptive(r.layer, ids, r.n_used, static_cast<std::int32_t>(n_zero),
                                          config.admission, counts);
        } else {
            // The share applies once the cache is full.
            const std::uint32_t q = cache.full() ? share_q : 0U;
            auto n_cpu = [&](std::size_t n_miss) {
                const std::uint64_t acc =
                    static_cast<std::uint64_t>(n_miss) * q + carry[static_cast<std::size_t>(r.layer)];
                carry[static_cast<std::size_t>(r.layer)] = static_cast<std::uint32_t>(acc & 0xFFFFU);
                return static_cast<std::size_t>(acc >> 16);
            };
            planned = cache.plan_stock(r.layer, ids, r.n_used, static_cast<std::int32_t>(n_zero), n_cpu, counts);
        }
        if (!planned) {
            return Status(ErrorCode::internal,
                          "MoE cache replay found no slot for a lookup in layer " + std::to_string(r.layer));
        }
        if (counted) add_counts(out, r, g, trace.n_expert_used, counts);
    }
    return out;
}

Result<MoeSimResult> simulate_moe_cache_oracle(const MoeCacheTrace& trace, std::uint64_t cache_mib,
                                               std::uint64_t skip_tokens, std::uint64_t lookahead_tokens) {
    if (Status st = validate_moe_cache_trace(trace); !st.ok()) return st;
    if (Status st = check_cache_mib(cache_mib); !st.ok()) return st;

    MoeSimResult out;
    bool any_cached = false;
    for (const MoeTraceGroup& g : trace.groups) {
        out.group_slots.push_back(slots_of(g, cache_mib, 0, trace.n_expert_used));
        any_cached = any_cached || out.group_slots.back() > 0;
    }
    if (!any_cached) {
        return bad("a " + std::to_string(cache_mib) +
                   " MiB MoE cache is too small to hold the experts of one token for this trace");
    }

    const std::vector<std::int32_t> group_of = group_of_layers(trace);
    const Counting counting = count_records(trace, skip_tokens);
    out.tokens = counting.tokens;
    std::vector<std::int32_t> scratch;

    for (std::size_t ig = 0; ig < trace.groups.size(); ++ig) {
        const MoeTraceGroup& g = trace.groups[ig];
        const std::uint32_t n_slots = out.group_slots[ig];

        // The group's lookups the cache serves, with the distinct experts of
        // each as keys (layer * n_expert + expert).
        std::vector<std::size_t> lookups;       // record index
        std::vector<std::size_t> first_key;     // offset into keys, one past the end at the back
        std::vector<std::uint32_t> keys;
        for (std::size_t i = 0; i < trace.records.size(); ++i) {
            const MoeTraceRecord& r = trace.records[i];
            if (static_cast<std::size_t>(group_of[static_cast<std::size_t>(r.layer)]) != ig) continue;
            const std::span<const std::int32_t> ids = trace.ids_of(r);
            if (!cache_serves(r, g, n_slots)) {
                if (counting.counted[i] != 0) {
                    out.uncached_lookups++;
                    out.uncached_experts += distinct_count(ids, scratch);
                }
                continue;
            }
            lookups.push_back(i);
            first_key.push_back(keys.size());
            const std::uint64_t n = distinct_count(ids, scratch);
            for (std::uint64_t k = 0; k < n; ++k) {
                keys.push_back(static_cast<std::uint32_t>(r.layer) * g.n_expert +
                               static_cast<std::uint32_t>(scratch[static_cast<std::size_t>(k)]));
            }
        }
        first_key.push_back(keys.size());
        if (lookups.empty()) continue;

        // next_use[i]: the index of the next lookup that selects keys[i].
        const std::size_t n_keys = static_cast<std::size_t>(trace.n_layer) * g.n_expert;
        std::vector<std::uint64_t> next_seen(n_keys, kNever);
        std::vector<std::uint64_t> next_use(keys.size(), kNever);
        for (std::size_t j = lookups.size(); j-- > 0;) {
            for (std::size_t i = first_key[j]; i < first_key[j + 1]; ++i) {
                next_use[i] = next_seen[keys[i]];
                next_seen[keys[i]] = j;
            }
        }

        const std::uint64_t horizon = saturating_mul(lookahead_tokens, g.layers.size());  // 0: unlimited
        std::set<std::pair<std::uint64_t, std::uint32_t>> residents;  // (next use, key)
        std::vector<std::uint64_t> resident_next(n_keys, 0);
        std::vector<char> resident(n_keys, 0);
        std::vector<std::uint64_t> selected_at(n_keys, kNever);
        std::vector<std::pair<std::uint64_t, std::uint32_t>> misses;

        for (std::size_t j = 0; j < lookups.size(); ++j) {
            const MoeTraceRecord& r = trace.records[lookups[j]];
            PlanCounts counts;
            misses.clear();
            for (std::size_t i = first_key[j]; i < first_key[j + 1]; ++i) {
                const std::uint32_t k = keys[i];
                std::uint64_t next = next_use[i];
                if (horizon > 0 && next != kNever && next - j > horizon) next = kNever;
                selected_at[k] = j;
                if (resident[k] != 0) {
                    residents.erase({resident_next[k], k});
                    residents.insert({next, k});
                    resident_next[k] = next;
                    counts.hits++;
                } else {
                    misses.emplace_back(next, k);
                }
            }
            // The misses used soonest are worth the most.
            std::sort(misses.begin(), misses.end());
            for (const auto& [next, k] : misses) {
                bool admit = residents.size() < n_slots;
                if (!admit) {
                    // The resident used farthest in the future that this lookup does not select.
                    auto it = residents.rbegin();
                    while (it != residents.rend() && selected_at[it->second] == j) ++it;
                    if (it != residents.rend() && it->first > next) {
                        resident[it->second] = 0;
                        residents.erase(std::next(it).base());
                        admit = true;
                    }
                }
                if (admit) {
                    residents.insert({next, k});
                    resident_next[k] = next;
                    resident[k] = 1;
                    counts.uploads++;
                } else {
                    counts.cpu++;
                }
            }
            if (counting.counted[lookups[j]] != 0) add_counts(out, r, g, trace.n_expert_used, counts);
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Routing locality

Result<MoeRoutingLocality> measure_moe_routing_locality(const MoeCacheTrace& trace,
                                                        const MoeLocalityConfig& config) {
    if (Status st = validate_moe_cache_trace(trace); !st.ok()) return st;
    if (config.segment_tokens < 2 || config.segment_tokens > 65536) {
        return bad("segment length must be from 2 to 65536 tokens");
    }

    struct LayerState {
        std::vector<std::int32_t> previous;    // the previous token's experts
        std::vector<std::uint32_t> counts;     // [n_expert] selections in the open segment
        std::vector<std::int32_t> touched;     // experts with a non-zero count
        std::uint32_t segment_tokens = 0;
        std::uint64_t segment_selections = 0;
    };

    const std::vector<std::int32_t> group_of = group_of_layers(trace);
    const Counting counting = count_records(trace, config.skip_tokens);
    std::vector<LayerState> layers(trace.n_layer);
    std::uint32_t max_n_expert = 0;
    for (const MoeTraceGroup& g : trace.groups) max_n_expert = std::max(max_n_expert, g.n_expert);

    MoeRoutingLocality out;
    out.segment_tokens = config.segment_tokens;
    out.segment_set_size = static_cast<std::uint32_t>(
        std::min<std::uint64_t>(std::uint64_t{2} * trace.n_expert_used, max_n_expert));
    std::uint64_t reused = 0;
    std::uint64_t covered = 0;
    std::uint64_t segment_selections = 0;
    std::vector<std::uint32_t> top;

    for (std::size_t i = 0; i < trace.records.size(); ++i) {
        if (counting.counted[i] == 0) continue;
        const MoeTraceRecord& r = trace.records[i];
        const MoeTraceGroup& g = trace.groups[static_cast<std::size_t>(group_of[static_cast<std::size_t>(r.layer)])];
        LayerState& layer = layers[static_cast<std::size_t>(r.layer)];
        if (layer.counts.empty()) layer.counts.assign(g.n_expert, 0);
        const std::span<const std::int32_t> ids = trace.ids_of(r);
        const auto n_used = static_cast<std::size_t>(r.n_used);
        const std::size_t set_size =
            static_cast<std::size_t>(std::min<std::uint64_t>(std::uint64_t{2} * trace.n_expert_used, g.n_expert));

        for (std::size_t first = 0; first < ids.size(); first += n_used) {
            const std::span<const std::int32_t> token = ids.subspan(first, n_used);
            if (!layer.previous.empty()) {
                for (const std::int32_t e : token) {
                    if (std::find(layer.previous.begin(), layer.previous.end(), e) != layer.previous.end()) reused++;
                }
                out.adjacent_selections += token.size();
            }
            layer.previous.assign(token.begin(), token.end());

            for (const std::int32_t e : token) {
                if (layer.counts[static_cast<std::size_t>(e)]++ == 0) layer.touched.push_back(e);
            }
            layer.segment_selections += token.size();
            if (++layer.segment_tokens < config.segment_tokens) continue;

            top.clear();
            for (const std::int32_t e : layer.touched) {
                top.push_back(layer.counts[static_cast<std::size_t>(e)]);
                layer.counts[static_cast<std::size_t>(e)] = 0;
            }
            if (top.size() > set_size) {
                std::nth_element(top.begin(), top.begin() + static_cast<std::ptrdiff_t>(set_size), top.end(),
                                 std::greater<>());
                top.resize(set_size);
            }
            for (const std::uint32_t c : top) covered += c;
            segment_selections += layer.segment_selections;
            out.segments++;
            layer.touched.clear();
            layer.segment_tokens = 0;
            layer.segment_selections = 0;
        }
    }

    if (out.adjacent_selections > 0) {
        out.adjacent_reuse = static_cast<double>(reused) / static_cast<double>(out.adjacent_selections);
    }
    if (segment_selections > 0) {
        out.segment_coverage = static_cast<double>(covered) / static_cast<double>(segment_selections);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Sweep and verdict

bool moe_setting_passes_gate(const MoeSimResult& stock, const MoeSimResult& candidate) noexcept {
    if (stock.tokens == 0 || stock.tokens != candidate.tokens || stock.uploaded_bytes == 0) return false;
    const std::uint64_t stock_n = stock.hits_small + stock.misses_small;
    const std::uint64_t cand_n = candidate.hits_small + candidate.misses_small;
    if (stock_n == 0 || cand_n == 0) return false;

    // Uploaded bytes cut by at least kMoeGateUploadCutPercent (same token
    // count on both sides, so the totals compare directly; no overflow).
    const std::uint64_t whole = stock.uploaded_bytes / 100;
    const std::uint64_t rest = stock.uploaded_bytes % 100;
    const std::uint64_t cut = whole * kMoeGateUploadCutPercent + (rest * kMoeGateUploadCutPercent + 99) / 100;
    if (candidate.uploaded_bytes > stock.uploaded_bytes - cut) return false;

    // Hit rate equal or higher, compared exactly (counts stay far below 2^32).
    return saturating_mul(candidate.hits_small, stock_n) >= saturating_mul(stock.hits_small, cand_n);
}

Result<MoeTraceReport> analyze_moe_cache_trace(std::string name, const MoeCacheTrace& trace,
                                               const MoeAnalysisConfig& config) {
    MoeTraceReport report;
    report.name = std::move(name);
    report.n_layer = trace.n_layer;
    report.n_expert_used = trace.n_expert_used;
    for (const MoeTraceGroup& g : trace.groups) report.max_n_expert = std::max(report.max_n_expert, g.n_expert);

    MoeSimConfig sim;
    sim.cache_mib = config.cache_mib;
    sim.skip_tokens = config.skip_tokens;
    auto stock = simulate_moe_cache(trace, sim);
    if (!stock.ok()) return stock.status();
    report.stock = std::move(stock).value();
    if (report.stock.tokens == 0) {
        return bad("the trace has no token left to count after skipping " + std::to_string(config.skip_tokens));
    }

    if (config.fixed_share) {
        MoeSimConfig fixed = sim;
        fixed.cpu_share = *config.fixed_share;
        auto res = simulate_moe_cache(trace, fixed);
        if (!res.ok()) return res.status();
        report.fixed_share = std::move(res).value();
        report.fixed_share_value = *config.fixed_share;
    }

    for (const double margin : kMoeSweepMargins) {
        for (const double min_crf : kMoeSweepMinCrfs) {
            MoeSimConfig adaptive = sim;
            adaptive.policy = MoeSimPolicy::adaptive;
            adaptive.admission.margin = margin;
            adaptive.admission.min_crf = min_crf;
            auto res = simulate_moe_cache(trace, adaptive);
            if (!res.ok()) return res.status();
            MoeSweepRow row;
            row.admission = adaptive.admission;
            row.result = std::move(res).value();
            row.passes_gate = moe_setting_passes_gate(report.stock, row.result);
            report.sweep.push_back(std::move(row));
        }
    }

    auto oracle =
        simulate_moe_cache_oracle(trace, config.cache_mib, config.skip_tokens, config.oracle_lookahead_tokens);
    if (!oracle.ok()) return oracle.status();
    report.oracle = std::move(oracle).value();

    MoeLocalityConfig locality;
    locality.skip_tokens = config.skip_tokens;
    locality.segment_tokens = config.segment_tokens;
    auto measured = measure_moe_routing_locality(trace, locality);
    if (!measured.ok()) return measured.status();
    report.locality = std::move(measured).value();
    return report;
}

const char* to_string(MoeGoNoGo decision) noexcept {
    switch (decision) {
        case MoeGoNoGo::go:
            return "GO";
        case MoeGoNoGo::no_go:
            return "NO-GO";
        case MoeGoNoGo::insufficient:
            return "INSUFFICIENT";
    }
    return "INSUFFICIENT";
}

MoeVerdict moe_p0_verdict(std::span<const MoeTraceReport> reports) {
    MoeVerdict verdict;
    verdict.traces = reports.size();

    std::size_t n_settings = 0;
    for (const MoeTraceReport& r : reports) n_settings = std::max(n_settings, r.sweep.size());
    for (std::size_t s = 0; s < n_settings; ++s) {
        std::size_t passes = 0;
        const MoeAdmissionParams* params = nullptr;
        for (const MoeTraceReport& r : reports) {
            if (s >= r.sweep.size()) continue;
            params = &r.sweep[s].admission;
            if (r.sweep[s].passes_gate) passes++;
        }
        if (params != nullptr && passes > verdict.best_passes) {
            verdict.best_passes = passes;
            verdict.best = *params;
        }
    }

    const std::string cut = std::to_string(kMoeGateUploadCutPercent);
    const std::string of = std::to_string(verdict.best_passes) + " of " + std::to_string(verdict.traces);
    if (verdict.traces < kMoeGateMinTraces) {
        verdict.decision = MoeGoNoGo::insufficient;
        verdict.reason = "the gate needs traces of at least " + std::to_string(kMoeGateMinTraces) +
                         " prompt classes (the design asks for " + std::to_string(kMoeGatePromptClasses) +
                         "); " + std::to_string(verdict.traces) + " given";
        return verdict;
    }
    // Classes the design asks for that were not given. A setting that already
    // passes on kMoeGateMinTraces traces keeps passing whatever they hold, so GO
    // stands on fewer traces; NO-GO does not while they could still lift the best
    // setting to the minimum.
    const std::size_t missing =
        verdict.traces < kMoeGatePromptClasses ? kMoeGatePromptClasses - verdict.traces : 0;
    if (verdict.best_passes >= kMoeGateMinTraces) {
        verdict.decision = MoeGoNoGo::go;
        verdict.reason = "margin " + fmt("%.2f", verdict.best->margin) + ", min-crf " +
                         fmt("%.1f", verdict.best->min_crf) + " cuts uploaded bytes per token by at least " + cut +
                         "% at an equal or higher hit rate than stock on " + of + " traces";
    } else if (verdict.best_passes + missing >= kMoeGateMinTraces) {
        verdict.decision = MoeGoNoGo::insufficient;
        verdict.reason = "the best setting cuts uploaded bytes per token by at least " + cut +
                         "% at an equal or higher hit rate than stock on " + of + " traces; " +
                         std::to_string(missing) + " more prompt class" + (missing == 1 ? "" : "es") +
                         " could still bring it to " + std::to_string(kMoeGateMinTraces) +
                         ", so the gate cannot be decided";
    } else {
        verdict.decision = MoeGoNoGo::no_go;
        verdict.reason = "no setting cuts uploaded bytes per token by at least " + cut +
                         "% at an equal or higher hit rate than stock on " + std::to_string(kMoeGateMinTraces) +
                         " traces (best: " + of + "); ship observability and stop";
    }
    if (verdict.traces != kMoeGatePromptClasses) {
        verdict.reason += " (the design's gate is defined for " + std::to_string(kMoeGatePromptClasses) +
                          " prompt classes; " + std::to_string(verdict.traces) + " traces given)";
    }
    return verdict;
}

std::string render_moe_cache_sim_report(std::span<const MoeTraceReport> reports, const MoeVerdict& verdict) {
    constexpr double kMiB = 1024.0 * 1024.0;
    std::string out;
    const auto row = [&out](const std::string& label, const MoeSimResult& r, const MoeSimResult* stock,
                            const char* gate) {
        std::string cut = "-";
        if (stock != nullptr && stock->uploaded_bytes > 0) {
            cut = fmt("%+.1f%%", (static_cast<double>(r.uploaded_bytes) / static_cast<double>(stock->uploaded_bytes) -
                                  1.0) * 100.0);
        }
        out += "  " + pad_right(label, 34) + pad_left(percent(r.hit_rate_small()), 9) +
               pad_left(fmt("%.3f", r.uploaded_bytes_per_token() / kMiB), 16) +
               pad_left(fmt("%.3f", r.cpu_misses_per_token()), 14) + pad_left(cut, 17) + "  " + gate + "\n";
    };

    for (const MoeTraceReport& r : reports) {
        out += "Trace: " + r.name + "\n";
        out += "  layers " + std::to_string(r.n_layer) + ", experts per token " + std::to_string(r.n_expert_used) +
               ", experts per layer up to " + std::to_string(r.max_n_expert) + "\n";
        out += "  cache slots per group, stock:";
        for (const std::uint32_t n : r.stock.group_slots) out += " " + std::to_string(n);
        out += "; with CPU slots:";
        if (r.sweep.empty()) {
            out += " n/a";
        } else {
            for (const std::uint32_t n : r.sweep.front().result.group_slots) out += " " + std::to_string(n);
        }
        out += "\n";
        out += "  tokens counted " + std::to_string(r.stock.tokens) + ", cache lookups " +
               std::to_string(r.stock.lookups) + ", lookups this cache size cannot serve " +
               std::to_string(r.stock.uncached_lookups) + "\n";
        out += "  routing locality: adjacent-token reuse " + percent(r.locality.adjacent_reuse) +
               "; segment coverage " + percent(r.locality.segment_coverage) + " (" +
               std::to_string(r.locality.segment_tokens) + " tokens, best " +
               std::to_string(r.locality.segment_set_size) + " experts, " + std::to_string(r.locality.segments) +
               " segments)\n";
        out += "  " + pad_right("policy", 34) + pad_left("hit rate", 9) + pad_left("upload MiB/tok", 16) +
               pad_left("CPU miss/tok", 14) + pad_left("upload vs stock", 17) + "  gate\n";
        row("stock (every miss uploaded)", r.stock, nullptr, "-");
        if (r.fixed_share) {
            row("stock, CPU share " + fmt("%.2f", r.fixed_share_value), *r.fixed_share, &r.stock, "-");
        }
        for (const MoeSweepRow& s : r.sweep) {
            row("adaptive margin " + fmt("%.2f", s.admission.margin) + " min-crf " +
                    fmt("%.1f", s.admission.min_crf),
                s.result, &r.stock, s.passes_gate ? "pass" : "fail");
        }
        row("oracle (Belady)", r.oracle, &r.stock, "-");
        const std::optional<double> stock_rate = r.stock.hit_rate_small();
        const std::optional<double> oracle_rate = r.oracle.hit_rate_small();
        if (stock_rate && oracle_rate) {
            out += "  oracle hit rate is " + fmt("%+.2f", (*oracle_rate - *stock_rate) * 100.0) +
                   " points from stock: the most any admission policy can gain at this cache size\n";
        }
        if (r.stock.uploaded_bytes == 0) {
            out += "  stock uploads nothing after the skipped tokens: the cache holds every expert used, "
                   "so no setting can pass the gate on this trace\n";
        }
        out += "\n";
    }
    out += "Hit rate: distinct experts per layer per lookup of at most 8 tokens (the engine's basis).\n";
    out += "Verdict (design 7.1): ";
    out += to_string(verdict.decision);
    out += ": " + verdict.reason + "\n";
    return out;
}

// ---------------------------------------------------------------------------
// Command line

std::string render_moe_cache_sim_help() {
    return "usage: sonder-moe-cache-sim --cache-mib N [options] <trace> [<trace> ...]\n"
           "\n"
           "Replays MoE expert cache routing traces (written by the engine when\n"
           "LLAMA_MOE_CACHE_TRACE names a file) through a copy of the cache logic and\n"
           "compares stock admission with the adaptive rule for margin {0, 0.25, 0.5, 1.0}\n"
           "x min-crf {1, 1.5, 2}. Give one trace per prompt class (code, prose, mixed).\n"
           "\n"
           "  --cache-mib N          cache size to simulate, the run's --moe-cache-mib (1..262144)\n"
           "  --skip-tokens N        tokens replayed for cache state but not counted (default 0)\n"
           "  --fixed-share F        also replay stock with this --moe-cache-cpu-share (0..1)\n"
           "  --oracle-lookahead N   limit the oracle to about N tokens of look-ahead (default 0: all)\n"
           "  --segment-tokens N     segment length of the locality figure (default 16, 2..65536)\n"
           "  --help                 this text\n"
           "\n"
           "Exit codes: 0 analysis printed (whatever the verdict), 1 a trace could not be\n"
           "read or replayed, 2 usage error.\n";
}

int run_moe_cache_sim_cli(const std::vector<std::string>& args, std::ostream& out, std::ostream& err) {
    const auto usage_error = [&err](const std::string& message) {
        err << "error: " << message << "\n(see 'sonder-moe-cache-sim --help')\n";
        return 2;
    };
    const auto parse_u64 = [](const std::string& text, std::uint64_t& value) {
        if (text.empty() || text.size() > 19 || text.find_first_not_of("0123456789") != std::string::npos) {
            return false;
        }
        value = std::strtoull(text.c_str(), nullptr, 10);
        return true;
    };

    MoeAnalysisConfig config;
    bool have_cache = false;
    std::vector<std::string> paths;
    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string& arg = args[i];
        if (arg == "--help" || arg == "-h") {
            out << render_moe_cache_sim_help();
            return 0;
        }
        if (arg.rfind("--", 0) != 0) {
            paths.push_back(arg);
            continue;
        }
        if (arg != "--cache-mib" && arg != "--skip-tokens" && arg != "--fixed-share" &&
            arg != "--oracle-lookahead" && arg != "--segment-tokens") {
            return usage_error("unknown option '" + arg + "'");
        }
        if (i + 1 >= args.size()) return usage_error(arg + " needs a value");
        const std::string& value = args[++i];
        if (arg == "--fixed-share") {
            errno = 0;
            char* end = nullptr;
            const double share = std::strtod(value.c_str(), &end);
            if (value.empty() || end != value.c_str() + value.size() || errno != 0 || !std::isfinite(share) ||
                share < 0.0 || share > 1.0) {
                return usage_error("--fixed-share must be a number from 0.0 to 1.0");
            }
            config.fixed_share = share;
            continue;
        }
        std::uint64_t n = 0;
        if (!parse_u64(value, n)) return usage_error(arg + " must be a non-negative integer");
        if (arg == "--cache-mib") {
            if (n == 0 || n > kMaxCacheMib) return usage_error("--cache-mib must be from 1 to 262144");
            config.cache_mib = n;
            have_cache = true;
        } else if (arg == "--skip-tokens") {
            config.skip_tokens = n;
        } else if (arg == "--oracle-lookahead") {
            config.oracle_lookahead_tokens = n;
        } else {
            if (n < 2 || n > 65536) return usage_error("--segment-tokens must be from 2 to 65536");
            config.segment_tokens = static_cast<std::uint32_t>(n);
        }
    }
    if (!have_cache) return usage_error("--cache-mib is required");
    if (paths.empty()) return usage_error("no trace file given");

    std::vector<MoeTraceReport> reports;
    for (const std::string& path : paths) {
        auto trace = load_moe_cache_trace(path);
        if (!trace.ok()) {
            err << "error: " << trace.status().message() << "\n";
            return 1;
        }
        auto report = analyze_moe_cache_trace(path, trace.value(), config);
        if (!report.ok()) {
            err << "error: " << path << ": " << report.status().message() << "\n";
            return 1;
        }
        reports.push_back(std::move(report).value());
    }
    const MoeVerdict verdict = moe_p0_verdict(reports);
    out << "MoE expert cache simulation, cache " << config.cache_mib << " MiB\n\n"
        << render_moe_cache_sim_report(reports, verdict);
    return 0;
}

}  // namespace sonder::inference::bench
