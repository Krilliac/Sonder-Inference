#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "../../common/sha256.hpp"
#include "radix_cache.hpp"
#include "si_hint_wire.hpp"

namespace sonder::backends::llamacpp::kv_hint {

inline bool Digest(std::string_view input, std::array<char, 64>& out) noexcept {
    sonder::inference::detail::Sha256 sha;
    sha.update(input);
    std::size_t i = 0;
    constexpr char kHex[] = "0123456789abcdef";
    for (const auto b : sha.finish()) {
        out[i++] = kHex[b >> 4];
        out[i++] = kHex[b & 15];
    }
    return true;
}

// Supplied by the authenticated host, never constructed from a hint.
struct Identity {
    std::string principal, scope, model, tokenizer, chat_template;
    bool operator==(const Identity&) const = default;
};

// Trusted current authorization plus the SI checkpoint index's exact sequence.
struct Binding {
    Identity owner;
    std::string calibration, prefix;
    std::uint64_t bytes{}, selection{}, policy{}, revision{}, generation{};
    std::vector<Token> tokens;
    bool operator==(const Binding&) const = default;
};

enum class Result { accepted, duplicate, denied, miss, busy };

// Native `sonder.runtime.kv_prefix_hint/1` receiver owning a bounded RadixPrefixCache.
// Uses lease-only `RevokeHintSoftLease` on preemption/generation bump so resident
// checkpoints and unrelated foreground leases remain untouched, and transparent
// scope lookup so cache misses perform zero C++ heap allocations.
struct LinkedHintTarget {
    std::vector<Token> tokens;
    std::string session_key;
    std::string cache_scope;
    std::uint64_t ttl_ms = 0;
    std::uint64_t accept_seq = 0;
};

class KvPrefixHintReceiver {
    struct Row {
        Binding binding;
        std::string key;
        std::string l2_session_key;
        std::string l2_cache_scope;
        bool has_l2_link = false;
        bool needs_l2_revoke = false;
        bool consumed = false;
        std::array<char, 64> last_id{};
        std::uint64_t deadline = 0;
        std::uint64_t floor = 0;
        std::uint64_t accept_seq = 0;
    };

    mutable std::mutex mu_;
    RadixPrefixCache cache_;
    std::array<Row, 64> rows_{};
    std::size_t count_ = 0;
    const std::uint64_t slots_;
    std::uint64_t last_now_ = 0;
    std::size_t streams_ = 0;
    bool pressure_ = false;
    bool clock_failed_ = false;

    Row* Find(std::string_view scope) noexcept {
        for (std::size_t i = 0; i < count_; ++i) {
            if (rows_[i].binding.owner.scope == scope) return &rows_[i];
        }
        return nullptr;
    }

    const Row* Find(std::string_view scope) const noexcept {
        for (std::size_t i = 0; i < count_; ++i) {
            if (rows_[i].binding.owner.scope == scope) return &rows_[i];
        }
        return nullptr;
    }

    void RevokeLease(Row& r) noexcept {
        ++r.accept_seq;
        if (r.deadline != 0) {
            (void)cache_.RevokeHintSoftLease(r.binding.tokens, r.key, r.key);
            r.deadline = 0;
            if (r.has_l2_link) {
                r.needs_l2_revoke = true;
            }
        }
    }

    void Preempt() noexcept {
        for (std::size_t i = 0; i < count_; ++i) {
            RevokeLease(rows_[i]);
        }
    }

    bool TickLocked() noexcept {
        if (clock_failed_) return false;
        const auto now = cache_.NowMs();
        if (now < last_now_) {
            clock_failed_ = true;
            Preempt();
            return false;
        }
        last_now_ = now;
        cache_.PurgeExpiredSoftLeases();
        for (std::size_t i = 0; i < count_; ++i) {
            auto& r = rows_[i];
            if (r.deadline != 0 && now >= r.deadline) {
                r.deadline = 0;
                ++r.accept_seq;
                if (r.has_l2_link) {
                    r.needs_l2_revoke = true;
                }
            }
        }
        return true;
    }

public:
    explicit KvPrefixHintReceiver(std::size_t bytes, RadixClockMsFn clock = {},
                                  std::uint64_t slots = 8)
        : cache_(bytes, {}, std::move(clock)), slots_(slots) {
        if (!slots || slots > 64) {
            throw std::invalid_argument("slot count");
        }
    }

    // Control plane only. Untrusted JSON cannot advance authorization or floors.
    bool Authorize(Binding b) {
        using wire_detail::IsHex;
        const auto& id = b.owner;
        if (!IsHex(id.principal) || !IsHex(id.scope) || !IsHex(b.calibration) ||
            !IsHex(b.prefix) || id.model.empty() || id.tokenizer.empty() ||
            id.chat_template.empty() || !b.bytes || b.bytes > 1'000'000 ||
            !b.revision || !b.generation || b.tokens.empty() || b.tokens.size() > 250'000) {
            return false;
        }
        std::lock_guard<std::mutex> lock(mu_);
        Row* r = Find(id.scope);
        if (!r) {
            if (count_ == rows_.size()) return false;
            r = &rows_[count_];
            r->key = "hint-" + std::to_string(count_++);
            r->floor = b.generation;
        } else {
            const auto& old = r->binding;
            if (id != old.owner || b.generation != r->floor ||
                b.selection < old.selection || b.policy < old.policy ||
                (b.generation == old.generation && b.revision <= old.revision)) {
                return false;
            }
            (void)cache_.RevokeHintSoftLease(old.tokens, r->key, r->key);
        }
        r->binding = std::move(b);
        r->l2_session_key.clear();
        r->l2_cache_scope.clear();
        r->has_l2_link = false;
        r->needs_l2_revoke = false;
        r->consumed = false;
        r->deadline = 0;
        ++r->accept_seq;
        return true;
    }

    // Registers an already-inserted L2 Radix checkpoint with any matching authorized row.
    // Returns true if a matching authorized row was synced.
    // When `require_scope_match` is true, requires `!cache_scope.empty() && r.binding.owner.scope == cache_scope`
    // so one tenant/scope's L2 snapshot cannot hijack another tenant/scope's row sharing identical tokens.
    bool RegisterResidentFromL2(std::span<const Token> tokens, std::string_view session_key,
                                std::string_view cache_scope, std::size_t bytes,
                                bool require_scope_match = false) noexcept {
        if (tokens.empty() || session_key.empty() || bytes == 0u) return false;
        try {
            std::lock_guard<std::mutex> lock(mu_);
            bool synced = false;
            for (std::size_t i = 0; i < count_; ++i) {
                auto& r = rows_[i];
                if (r.floor != r.binding.generation) {
                    continue;
                }
                if (r.needs_l2_revoke) {
                    continue;
                }
                if (require_scope_match &&
                    (cache_scope.empty() || r.binding.owner.scope != cache_scope)) {
                    continue;
                }
                if (r.binding.tokens.size() != tokens.size() ||
                    !std::equal(tokens.begin(), tokens.end(), r.binding.tokens.begin())) {
                    continue;
                }
                std::string next_sk(session_key);
                std::string next_cs(cache_scope);
                const bool link_changed = !r.has_l2_link ||
                                          r.l2_session_key != next_sk ||
                                          r.l2_cache_scope != next_cs;
                r.l2_session_key = std::move(next_sk);
                r.l2_cache_scope = std::move(next_cs);
                r.has_l2_link = true;
                if (link_changed) {
                    // Advance accept_seq only when the L2 link state actually changed so any
                    // in-flight RollbackUnpreemptedAccept from before this link sees a stale
                    // sequence, while duplicate no-op registrations leave rollback sequences intact.
                    ++r.accept_seq;
                }
                if (!r.consumed) {
                    RadixCacheEntry marker;
                    marker.state_blob.assign(std::min<std::size_t>(bytes, 16u), 1u);
                    marker.session_key = r.key;
                    marker.request_soft_lease = false;
                    (void)cache_.Insert(r.binding.tokens, std::move(marker), r.key);
                }
                synced = true;
            }
            return synced;
        } catch (...) {
            return false;
        }
    }

    // Finds an authorized, unconsumed foreground binding matching `(cache_scope, tokens)`
    // and copies it out so callers release `mu_` before touching L2 caches or calling
    // `PublishVerifiedForegroundPrefix` / `StoreResident`.
    [[nodiscard]] bool TryFindUnconsumedForegroundBinding(std::string_view cache_scope,
                                                          std::span<const Token> tokens,
                                                          Binding& out_binding) const noexcept {
        if (tokens.empty()) return false;
        try {
            std::lock_guard<std::mutex> lock(mu_);
            for (std::size_t i = 0; i < count_; ++i) {
                const auto& r = rows_[i];
                if (r.consumed || r.floor != r.binding.generation) continue;
                if (r.binding.owner.scope != cache_scope) continue;
                if (r.binding.tokens.size() != tokens.size() ||
                    !std::equal(tokens.begin(), tokens.end(), r.binding.tokens.begin())) {
                    continue;
                }
                out_binding = r.binding;
                return true;
            }
            return false;
        } catch (...) {
            return false;
        }
    }

    // Foreground checkpoint publication boundary; opts out of automatic soft lease.
    bool StoreResident(const Binding& verified, RadixCacheEntry entry) {
        std::lock_guard<std::mutex> lock(mu_);
        auto* r = Find(verified.owner.scope);
        if (!r || r->binding != verified || r->floor != verified.generation || r->consumed) {
            return false;
        }
        entry.session_key = r->key;
        entry.request_soft_lease = false;
        return cache_.Insert(verified.tokens, std::move(entry), r->key);
    }

    // Zero heap allocations on cache misses (transparent scope lookup + stack buffers).
    Result ApplyKvPrefixHintJson(const Identity& auth, std::string_view json,
                                 LinkedHintTarget* out_linked = nullptr) {
        if (out_linked != nullptr) {
            out_linked->tokens.clear();
            out_linked->session_key.clear();
            out_linked->cache_scope.clear();
            out_linked->ttl_ms = 0;
            out_linked->accept_seq = 0;
        }
        Hint h;
        if (!ParseCanonical(json, h) || h.principal_sha256 != auth.principal ||
            h.scope_sha256 != auth.scope || !ValidIdentity(h, slots_, Digest)) {
            return Result::denied;
        }
        std::lock_guard<std::mutex> lock(mu_);
        Row* r = Find(auth.scope);
        if (!r || auth != r->binding.owner) {
            return Result::denied;
        }
        const auto& b = r->binding;
        if (h.generation != r->floor || h.generation != b.generation ||
            h.revision != b.revision || h.selection_epoch != b.selection ||
            h.policy_epoch != b.policy || h.calibration_sha256 != b.calibration ||
            h.prefix_sha256 != b.prefix || h.shared_byte_len != b.bytes) {
            return Result::denied;
        }
        if (!TickLocked() || pressure_ || streams_ != 0 ||
            h.ttl_ms > std::numeric_limits<std::uint64_t>::max() - last_now_) {
            return Result::busy;
        }
        // Revision dedup never extends TTL or rearms an expired/preempted revision.
        if (r->consumed) {
            return std::string_view(r->last_id.data(), r->last_id.size()) == h.hint_id
                ? Result::duplicate
                : Result::denied;
        }
        // Always pin-existing-only via RefreshSoftLease: 0 disk restores, 0 decode tokens.
        if (!cache_.RefreshSoftLease(b.tokens, r->key, h.ttl_ms, r->key)) {
            return Result::miss;
        }
        const auto metrics = cache_.InspectEntry(b.tokens, r->key);
        if (!metrics || !metrics->soft_lease_active) {
            cache_.PurgeExpiredSoftLeases();
            return Result::busy;
        }
        // Commit revision dedup ONLY after the lease is verified active so `Result::busy` remains retryable.
        r->consumed = true;
        std::memcpy(r->last_id.data(), h.hint_id.data(), r->last_id.size());
        r->deadline = metrics->soft_lease_expires_ms;
        ++r->accept_seq;
        if (out_linked != nullptr && r->has_l2_link) {
            out_linked->tokens = b.tokens;
            out_linked->session_key = r->l2_session_key;
            out_linked->cache_scope = r->l2_cache_scope;
            out_linked->ttl_ms = h.ttl_ms;
            out_linked->accept_seq = r->accept_seq;
        }
        return Result::accepted;
    }

    // Rolls back an L1 acceptance ONLY if no intervening Authorize/Preempt/Revoke/Expiration
    // bumped `accept_seq`, so an epoch-mismatch `kBusy` remains cleanly retryable without
    // ever clearing a genuinely preempted or revoked row.
    void RollbackUnpreemptedAccept(const Identity& auth, std::uint64_t accept_seq) noexcept {
        if (accept_seq == 0u) return;
        std::lock_guard<std::mutex> lock(mu_);
        Row* r = Find(auth.scope);
        if (!r || r->binding.owner != auth || r->accept_seq != accept_seq || !r->consumed) {
            return;
        }
        (void)cache_.RevokeHintSoftLease(r->binding.tokens, r->key, r->key);
        r->deadline = 0;
        r->l2_session_key.clear();
        r->l2_cache_scope.clear();
        r->has_l2_link = false;
        r->needs_l2_revoke = false;
        r->consumed = false;
        r->last_id.fill('\0');
        ++r->accept_seq;
    }

    bool RevokeKvPrefixGeneration(const Identity& auth, std::uint64_t minimum) {
        std::lock_guard<std::mutex> lock(mu_);
        auto* r = Find(auth.scope);
        if (!r || auth != r->binding.owner || minimum < r->floor ||
            minimum > wire_detail::kMaxInteger) {
            return false;
        }
        if (minimum > r->floor) {
            r->floor = minimum;
            RevokeLease(*r);
        }
        return true;
    }

    // Revocation-only entrypoint for `sonder.runtime.kv_prefix_revoke/1`, which carries
    // `(principal_sha256, scope_sha256, minimum_generation)` without model/tokenizer fields.
    // Strictly disarms active soft leases and advances `floor`; never grants access.
    bool RevokeKvPrefixByPrincipalScope(std::string_view principal,
                                        std::string_view scope,
                                        std::uint64_t minimum) noexcept {
        if (minimum < 1u || minimum > wire_detail::kMaxInteger ||
            !wire_detail::IsHex(principal) || !wire_detail::IsHex(scope)) {
            return false;
        }
        try {
            std::lock_guard<std::mutex> lock(mu_);
            auto* r = Find(scope);
            if (!r || r->binding.owner.principal != principal || minimum < r->floor) {
                return false;
            }
            if (minimum > r->floor) {
                r->floor = minimum;
                RevokeLease(*r);
            }
            return true;
        } catch (...) {
            return false;
        }
    }

    void OnForegroundRequestStart() noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        ++streams_;
        Preempt();
    }

    void OnForegroundRequestEnd() {
        std::lock_guard<std::mutex> lock(mu_);
        if (!streams_) {
            throw std::logic_error("unbalanced foreground admission");
        }
        --streams_;
    }

    void OnForegroundRequestEndNoexcept() noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        if (streams_ > 0u) {
            --streams_;
        }
    }

    void OnMemoryPressure(bool active) noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        pressure_ = active;
        if (active) {
            Preempt();
        }
    }

    // Drains one pending L2 soft-lease revocation produced by Preempt()/RevokeLease()
    // so the backend can forward `RadixPrefixCache::RevokeHintSoftLease` outside `mu_`.
    bool PopPendingL2Revoke(LinkedHintTarget& out) noexcept {
        try {
            std::lock_guard<std::mutex> lock(mu_);
            for (std::size_t i = 0; i < count_; ++i) {
                auto& r = rows_[i];
                if (r.needs_l2_revoke && r.has_l2_link) {
                    out.tokens = r.binding.tokens;
                    out.session_key = r.l2_session_key;
                    out.cache_scope = r.l2_cache_scope;
                    out.ttl_ms = 0;
                    r.needs_l2_revoke = false;
                    return true;
                }
            }
            return false;
        } catch (...) {
            return false;
        }
    }

    bool Tick() noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        return TickLocked();
    }

    void SetClock(RadixClockMsFn clock) {
        std::lock_guard<std::mutex> lock(mu_);
        // Preempt active leases from the prior clock epoch before swapping clocks
        // so higher-epoch deadlines cannot outlive a lower-epoch replacement clock.
        Preempt();
        cache_.SetClock(std::move(clock));
        last_now_ = 0;
        clock_failed_ = false;
    }

    [[nodiscard]] std::optional<RadixEntryMetrics> Inspect(
        const Identity& auth,
        std::size_t* out_session_bytes = nullptr,
        std::string* out_l2_session_key = nullptr) const {
        if (out_session_bytes != nullptr) *out_session_bytes = 0u;
        if (out_l2_session_key != nullptr) out_l2_session_key->clear();
        std::lock_guard<std::mutex> lock(mu_);
        const auto* r = Find(auth.scope);
        if (!r || r->binding.owner != auth) return std::nullopt;
        auto metrics = cache_.InspectEntry(r->binding.tokens, r->key);
        if (metrics.has_value()) {
            if (out_session_bytes != nullptr) {
                *out_session_bytes = cache_.session_bytes(r->key);
            }
            if (out_l2_session_key != nullptr && r->has_l2_link) {
                *out_l2_session_key = r->l2_session_key;
            }
        }
        return metrics;
    }

    [[nodiscard]] std::optional<RadixEntryMetrics> InspectByPrincipalScope(
        std::string_view principal,
        std::string_view scope,
        std::string_view model_filter = {},
        std::string_view tokenizer_filter = {},
        std::string_view chat_template_filter = {},
        std::size_t* out_session_bytes = nullptr,
        std::string* out_l2_session_key = nullptr) const {
        if (out_session_bytes != nullptr) *out_session_bytes = 0u;
        if (out_l2_session_key != nullptr) out_l2_session_key->clear();
        if (!wire_detail::IsHex(principal) || !wire_detail::IsHex(scope)) {
            return std::nullopt;
        }
        std::lock_guard<std::mutex> lock(mu_);
        const auto* r = Find(scope);
        if (!r || r->binding.owner.principal != principal) {
            return std::nullopt;
        }
        if (!model_filter.empty() && r->binding.owner.model != model_filter) {
            return std::nullopt;
        }
        if (!tokenizer_filter.empty() && r->binding.owner.tokenizer != tokenizer_filter) {
            return std::nullopt;
        }
        if (!chat_template_filter.empty() && r->binding.owner.chat_template != chat_template_filter) {
            return std::nullopt;
        }
        auto metrics = cache_.InspectEntry(r->binding.tokens, r->key);
        if (metrics.has_value()) {
            if (out_session_bytes != nullptr) {
                *out_session_bytes = cache_.session_bytes(r->key);
            }
            if (out_l2_session_key != nullptr && r->has_l2_link) {
                *out_l2_session_key = r->l2_session_key;
            }
        }
        return metrics;
    }

    [[nodiscard]] std::size_t PendingL2RevokeCount() const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        std::size_t pending = 0;
        for (std::size_t i = 0; i < count_; ++i) {
            if (rows_[i].needs_l2_revoke && rows_[i].has_l2_link) {
                ++pending;
            }
        }
        return pending;
    }

    [[nodiscard]] const RadixPrefixCache& Cache() const noexcept { return cache_; }
    [[nodiscard]] RadixPrefixCache& Cache() noexcept { return cache_; }
};

}  // namespace sonder::backends::llamacpp::kv_hint
