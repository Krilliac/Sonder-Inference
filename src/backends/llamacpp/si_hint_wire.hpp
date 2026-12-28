#pragma once

#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <system_error>

namespace sonder::backends::llamacpp::kv_hint {

// Values borrow the complete, immutable input JSON buffer. The caller owns that
// buffer and must keep it alive while using a Hint. Copy/move preserve these views.
// No thread affinity or shared state. Concurrent use requires an immutable buffer.
struct Hint {
    std::string_view principal_sha256;
    std::string_view scope_sha256;
    std::string_view prefix_sha256;
    std::uint64_t shared_byte_len = 0;
    std::uint64_t estimated_shared_tokens = 0;
    std::uint64_t slot_hint = 0;
    std::uint64_t ttl_ms = 0;
    std::uint64_t selection_epoch = 0;
    std::uint64_t policy_epoch = 0;
    std::uint64_t revision = 0;
    std::string_view calibration_sha256;
    std::uint64_t generation = 0;
    std::string_view hint_id;
};

namespace wire_detail {
inline constexpr std::string_view kSchema = "sonder.runtime.kv_prefix_hint/1";
inline constexpr std::uint64_t kMaxInteger = (std::uint64_t{1} << 63) - 1;

inline bool IsHex(std::string_view value) noexcept {
    if (value.size() != 64) return false;
    for (const char c : value) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

inline bool ValidFields(const Hint& h) noexcept {
    return IsHex(h.principal_sha256) && IsHex(h.scope_sha256)
        && IsHex(h.prefix_sha256) && IsHex(h.calibration_sha256)
        && IsHex(h.hint_id) && h.shared_byte_len >= 1
        && h.shared_byte_len <= 1'000'000
        && h.estimated_shared_tokens == (h.shared_byte_len + 3) / 4
        && h.slot_hint < 64 && h.ttl_ms >= 1 && h.ttl_ms <= 15'000
        && h.selection_epoch <= kMaxInteger && h.policy_epoch <= kMaxInteger
        && h.revision >= 1 && h.revision <= kMaxInteger
        && h.generation >= 1 && h.generation <= kMaxInteger;
}

// A bounded cursor over the caller's bytes. Every load follows a size check.
class Cursor {
public:
    explicit Cursor(std::string_view input) noexcept : remaining_(input) {}

    bool Take(std::string_view text) noexcept {
        if (!remaining_.starts_with(text)) return false;
        remaining_.remove_prefix(text.size());
        return true;
    }

    bool Digest(std::string_view& value) noexcept {
        if (!Take("\"") || remaining_.size() < 65) return false;
        const auto candidate = remaining_.substr(0, 64);
        if (!IsHex(candidate) || remaining_[64] != '"') return false;
        value = candidate;
        remaining_.remove_prefix(65);
        return true;
    }

    bool Number(std::uint64_t& value) noexcept {
        if (remaining_.empty() || remaining_[0] < '0' || remaining_[0] > '9') return false;
        const bool zero = remaining_[0] == '0';
        std::size_t count = 0;
        std::uint64_t parsed = 0;
        while (count < remaining_.size()) {
            const char c = remaining_[count];
            if (c < '0' || c > '9') break;
            const auto digit = static_cast<std::uint64_t>(c - '0');
            if (parsed > (kMaxInteger - digit) / 10) return false;
            parsed = parsed * 10 + digit;
            ++count;
        }
        if (zero && count != 1) return false;
        value = parsed;
        remaining_.remove_prefix(count);
        return true;
    }

    bool Empty() const noexcept { return remaining_.empty(); }

private:
    std::string_view remaining_;
};

// Owns fixed stack storage. Strings appended here are previously validated hex
// or the constant schema, so no escaping is needed. No allocations or SIMD.
class JsonBuffer {
public:
    bool Raw(std::string_view text) noexcept {
        if (text.size() > storage_.size() - size_) return false;
        if (!text.empty()) std::memcpy(storage_.data() + size_, text.data(), text.size());
        size_ += text.size();
        return true;
    }

    bool Quoted(std::string_view text) noexcept {
        return Raw("\"") && Raw(text) && Raw("\"");
    }

    bool Number(std::uint64_t value) noexcept {
        const auto result = std::to_chars(storage_.data() + size_,
                                          storage_.data() + storage_.size(), value);
        if (result.ec != std::errc{}) return false;
        size_ = static_cast<std::size_t>(result.ptr - storage_.data());
        return true;
    }

    std::string_view View() const noexcept { return {storage_.data(), size_}; }

private:
    std::array<char, 1024> storage_{};
    std::size_t size_ = 0;
};
}  // namespace wire_detail

// Accepts exact Python json.dumps(sort_keys=True, separators=(",", ":"))
// for `sonder.runtime.kv_prefix_hint/1`. Unknown/duplicate fields, whitespace,
// escapes, noncanonical numbers and trailing bytes fail closed. Allocation free.
inline bool ParseCanonical(std::string_view input, Hint& output) noexcept {
    if (input.size() > 2048) return false;
    wire_detail::Cursor c(input);
    Hint h;
    if (!(c.Take("{\"calibration_sha256\":") && c.Digest(h.calibration_sha256)
        && c.Take(",\"estimated_shared_tokens\":") && c.Number(h.estimated_shared_tokens)
        && c.Take(",\"generation\":") && c.Number(h.generation)
        && c.Take(",\"hint_id\":") && c.Digest(h.hint_id)
        && c.Take(",\"mode\":\"pin_existing_only\",\"policy_epoch\":") && c.Number(h.policy_epoch)
        && c.Take(",\"prefix_sha256\":") && c.Digest(h.prefix_sha256)
        && c.Take(",\"principal_sha256\":") && c.Digest(h.principal_sha256)
        && c.Take(",\"revision\":") && c.Number(h.revision)
        && c.Take(",\"schema\":\"sonder.runtime.kv_prefix_hint/1\",\"scope_sha256\":")
        && c.Digest(h.scope_sha256)
        && c.Take(",\"selection_epoch\":") && c.Number(h.selection_epoch)
        && c.Take(",\"shared_byte_len\":") && c.Number(h.shared_byte_len)
        && c.Take(",\"slot_hint\":") && c.Number(h.slot_hint)
        && c.Take(",\"ttl_ms\":") && c.Number(h.ttl_ms)
        && c.Take("}") && c.Empty() && wire_detail::ValidFields(h))) return false;
    output = h;
    return true;
}

struct RevokeHint {
    std::string_view principal_sha256;
    std::string_view scope_sha256;
    std::uint64_t minimum_generation = 0;
};

// Accepts exact sorted-keys canonical JSON for `sonder.runtime.kv_prefix_revoke/1`:
// {"minimum_generation":<uint64>,"principal_sha256":"<64hex>","schema":"sonder.runtime.kv_prefix_revoke/1","scope_sha256":"<64hex>"}
// Allocation free; fails closed on whitespace, unknown fields, overflow, or invalid hex.
inline bool ParseCanonicalRevoke(std::string_view input, RevokeHint& output) noexcept {
    if (input.size() > 512) return false;
    wire_detail::Cursor c(input);
    RevokeHint r;
    if (!(c.Take("{\"minimum_generation\":") && c.Number(r.minimum_generation)
        && c.Take(",\"principal_sha256\":") && c.Digest(r.principal_sha256)
        && c.Take(",\"schema\":\"sonder.runtime.kv_prefix_revoke/1\",\"scope_sha256\":")
        && c.Digest(r.scope_sha256)
        && c.Take("}") && c.Empty()
        && wire_detail::IsHex(r.principal_sha256) && wire_detail::IsHex(r.scope_sha256)
        && r.minimum_generation >= 1 && r.minimum_generation <= wire_detail::kMaxInteger)) return false;
    output = r;
    return true;
}

template <class Hash>
inline bool ValidIdentity(const Hint& h, std::uint64_t slot_count, Hash&& hash) noexcept {
    using namespace wire_detail;
    if (!ValidFields(h) || slot_count == 0 || slot_count > 64) return false;
    JsonBuffer pair;
    if (!(pair.Raw("[") && pair.Quoted(h.scope_sha256) && pair.Raw(",")
          && pair.Quoted(h.prefix_sha256) && pair.Raw("]"))) return false;
    std::array<char, 64> digest{};
    if (!hash(pair.View(), digest) || !IsHex({digest.data(), digest.size()})) return false;
    std::uint64_t slot_seed = 0;
    for (std::size_t i = 0; i < 8; ++i) {
        const char c = digest[i];
        const auto digit = static_cast<std::uint64_t>(c <= '9' ? c - '0' : c - 'a' + 10);
        slot_seed = slot_seed * 16 + digit;
    }
    if (h.slot_hint != slot_seed % slot_count) return false;
    JsonBuffer metadata;
    if (!(metadata.Raw("[") && metadata.Quoted(kSchema) && metadata.Raw(",")
        && metadata.Quoted(h.principal_sha256) && metadata.Raw(",")
        && metadata.Quoted(h.scope_sha256) && metadata.Raw(",")
        && metadata.Quoted(h.prefix_sha256) && metadata.Raw(",")
        && metadata.Number(h.shared_byte_len) && metadata.Raw(",")
        && metadata.Number(h.estimated_shared_tokens) && metadata.Raw(",")
        && metadata.Number(h.selection_epoch) && metadata.Raw(",")
        && metadata.Number(h.policy_epoch) && metadata.Raw(",")
        && metadata.Number(h.revision) && metadata.Raw(",")
        && metadata.Quoted(h.calibration_sha256) && metadata.Raw(",")
        && metadata.Number(h.ttl_ms) && metadata.Raw(",")
        && metadata.Number(h.slot_hint) && metadata.Raw(",")
        && metadata.Number(h.generation) && metadata.Raw("]"))) return false;
    return hash(metadata.View(), digest) && IsHex({digest.data(), digest.size()})
        && std::string_view(digest.data(), digest.size()) == h.hint_id;
}

}  // namespace sonder::backends::llamacpp::kv_hint
