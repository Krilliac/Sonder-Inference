#include "sonder/inference/igpu_lease_verifier.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "common/sha256.hpp"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <bcrypt.h>
#endif

namespace sonder::inference {

namespace {

constexpr std::uint64_t kMaxSafeInteger = 9007199254740991ULL;  // 2^53 - 1
constexpr std::size_t kMaxJsonBytes = 8192u;
constexpr std::size_t kMaxBundleBytes = 32768u;
constexpr std::uint64_t kMaxTtlMs = 30000ULL;
constexpr std::uint64_t kMaxClockSkewMs = 1000ULL;

struct Value {
    char kind = 0;  // 's', 'b', 'n'
    std::string text;
    std::uint64_t number = 0;
    bool boolean = false;
};

using Object = std::map<std::string, Value>;

void secure_zero(void* ptr, std::size_t len) noexcept {
    if (ptr == nullptr || len == 0u) return;
#ifdef _WIN32
    SecureZeroMemory(ptr, len);
#else
    volatile unsigned char* p = static_cast<volatile unsigned char*>(ptr);
    for (std::size_t i = 0u; i < len; ++i) p[i] = 0u;
#endif
}

bool read_string(std::string_view input, std::size_t& offset, std::string& result) {
    if (offset >= input.size() || input[offset++] != '"') return false;
    result.clear();
    while (offset < input.size() && input[offset] != '"') {
        const unsigned char byte = static_cast<unsigned char>(input[offset++]);
        if (byte < 32u || byte > 126u || byte == '\\' || result.size() == 128u) return false;
        result.push_back(static_cast<char>(byte));
    }
    if (offset >= input.size() || result.empty()) return false;
    ++offset;
    return true;
}

std::string canonical_json(const Object& object) {
    std::string result = "{";
    for (const auto& item : object) {
        if (result.size() != 1u) result += ',';
        result += '"' + item.first + "\":";
        const Value& value = item.second;
        if (value.kind == 's') {
            result += '"' + value.text + '"';
        } else if (value.kind == 'b') {
            result += value.boolean ? "true" : "false";
        } else {
            result += std::to_string(value.number);
        }
    }
    result += '}';
    return result;
}

bool parse_strict_canonical_object(std::string_view input, Object& object) {
    object.clear();
    if (input.empty() || input.size() > kMaxJsonBytes || input[0] != '{') return false;
    std::size_t offset = 1u;
    while (offset < input.size() && input[offset] != '}') {
        std::string key;
        if (!read_string(input, offset, key) || offset >= input.size() || input[offset++] != ':') return false;
        if (offset >= input.size()) return false;
        Value value;
        if (input[offset] == '"') {
            value.kind = 's';
            if (!read_string(input, offset, value.text)) return false;
        } else if (input.compare(offset, 4u, "true") == 0) {
            value.kind = 'b';
            value.boolean = true;
            offset += 4u;
        } else if (input.compare(offset, 5u, "false") == 0) {
            value.kind = 'b';
            value.boolean = false;
            offset += 5u;
        } else {
            value.kind = 'n';
            const std::size_t start = offset;
            while (offset < input.size() && input[offset] >= '0' && input[offset] <= '9') {
                const unsigned digit = static_cast<unsigned>(input[offset++] - '0');
                if (value.number > (kMaxSafeInteger - digit) / 10ULL) return false;
                value.number = value.number * 10ULL + digit;
            }
            if (offset == start || (offset - start > 1u && input[start] == '0')) return false;
        }
        if (!object.emplace(key, value).second || offset >= input.size()) return false;
        if (input[offset] == ',') {
            ++offset;
            if (offset >= input.size() || input[offset] == '}') return false;
        } else if (input[offset] != '}') {
            return false;
        }
    }
    return offset + 1u == input.size() && input[offset] == '}' && canonical_json(object) == input;
}

bool match_schema(const Object& object, const char* strings, const char* booleans, const char* numbers) {
    Object expected;
    const std::pair<const char*, char> groups[] = {
        {strings, 's'},
        {booleans, 'b'},
        {numbers, 'n'},
    };
    for (const auto& item : groups) {
        std::string list(item.first);
        std::size_t start = 0u;
        while (start < list.size()) {
            const std::size_t end = list.find(' ', start);
            const std::string key = list.substr(start, end == std::string::npos ? end : end - start);
            Value v;
            v.kind = item.second;
            expected.emplace(key, v);
            if (end == std::string::npos) break;
            start = end + 1u;
        }
    }
    if (object.size() != expected.size()) return false;
    for (const auto& item : expected) {
        const auto found = object.find(item.first);
        if (found == object.end() || found->second.kind != item.second.kind) return false;
    }
    return true;
}

bool is_lower_hex(std::string_view text, std::size_t count) {
    return text.size() == count && std::all_of(text.begin(), text.end(), [](char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
    });
}

bool is_nonzero_lower_hex(std::string_view text, std::size_t count) {
    return is_lower_hex(text, count) && std::any_of(text.begin(), text.end(), [](char c) { return c != '0'; });
}

bool is_valid_bdf(std::string_view text) {
    if (text.size() != 12u || text[4] != ':' || text[7] != ':' || text[10] != '.') return false;
    return is_lower_hex(text.substr(0u, 4u), 4u) &&
           is_lower_hex(text.substr(5u, 2u), 2u) &&
           is_lower_hex(text.substr(8u, 2u), 2u) &&
           (text[8] == '0' || text[8] == '1') &&
           text[11] >= '0' && text[11] <= '7';
}

const std::string& get_str(const Object& obj, const std::string& name) { return obj.at(name).text; }
std::uint64_t get_num(const Object& obj, const std::string& name) { return obj.at(name).number; }
bool get_bool(const Object& obj, const std::string& name) { return obj.at(name).boolean; }

bool values_equal(const Value& a, const Value& b) {
    return a.kind == b.kind && a.text == b.text && a.number == b.number && a.boolean == b.boolean;
}

bool constant_time_equal_hex64(std::string_view first, std::string_view second) {
    if (first.size() != 64u || second.size() != 64u) return false;
    volatile unsigned diff = 0u;
    for (std::size_t i = 0u; i < 64u; ++i) {
        diff = diff | static_cast<unsigned>(
            static_cast<unsigned char>(first[i]) ^ static_cast<unsigned char>(second[i]));
    }
    return diff == 0u;
}

std::string bytes_to_hex(std::span<const std::uint8_t> bytes) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(bytes.size() * 2u);
    for (const std::uint8_t b : bytes) {
        out.push_back(kHex[b >> 4u]);
        out.push_back(kHex[b & 0x0Fu]);
    }
    return out;
}

bool hex_to_bytes(std::string_view hex, std::vector<std::uint8_t>& out) {
    if ((hex.size() % 2u) != 0u || !is_lower_hex(hex, hex.size())) return false;
    out.clear();
    out.reserve(hex.size() / 2u);
    const auto nib = [](char c) -> std::uint8_t {
        return static_cast<std::uint8_t>(c <= '9' ? (c - '0') : (c - 'a' + 10));
    };
    for (std::size_t i = 0u; i < hex.size(); i += 2u) {
        out.push_back(static_cast<std::uint8_t>((nib(hex[i]) << 4u) | nib(hex[i + 1u])));
    }
    return true;
}

bool compute_sha256_raw(std::span<const std::uint8_t> data, std::array<std::uint8_t, 32>& out) {
    std::string_view view(reinterpret_cast<const char*>(data.data()), data.size());
    const std::string hex = detail::sha256_hex(view);
    std::vector<std::uint8_t> parsed;
    if (!hex_to_bytes(hex, parsed) || parsed.size() != 32u) return false;
    std::memcpy(out.data(), parsed.data(), 32u);
    return true;
}

IgpuLeaseVerifyResult fail(const char* reason) {
    return IgpuLeaseVerifyResult{false, reason};
}

IgpuLeaseVerifyResult pass() {
    return IgpuLeaseVerifyResult{true, "ok"};
}

struct NestedValue {
    enum class Kind { String, Bool, Number, Object } kind = Kind::String;
    std::string text;
    std::uint64_t number = 0;
    bool boolean = false;
    std::map<std::string, NestedValue> obj;
};

std::string canonical_nested(const NestedValue& v) {
    if (v.kind == NestedValue::Kind::String) return '"' + v.text + '"';
    if (v.kind == NestedValue::Kind::Bool) return v.boolean ? "true" : "false";
    if (v.kind == NestedValue::Kind::Number) return std::to_string(v.number);
    std::string out = "{";
    bool first = true;
    for (const auto& [k, val] : v.obj) {
        if (!first) out.push_back(',');
        first = false;
        out.push_back('"');
        out += k;
        out += "\":";
        out += canonical_nested(val);
    }
    out.push_back('}');
    return out;
}

bool parse_nested_value(std::string_view input, std::size_t& offset, int depth, NestedValue& out) {
    if (depth > 2 || offset >= input.size()) return false;
    const char ch = input[offset];
    if (ch == '"') {
        out.kind = NestedValue::Kind::String;
        return read_string(input, offset, out.text);
    }
    if (input.compare(offset, 4u, "true") == 0) {
        out.kind = NestedValue::Kind::Bool;
        out.boolean = true;
        offset += 4u;
        return true;
    }
    if (input.compare(offset, 5u, "false") == 0) {
        out.kind = NestedValue::Kind::Bool;
        out.boolean = false;
        offset += 5u;
        return true;
    }
    if (ch == '{') {
        out.kind = NestedValue::Kind::Object;
        ++offset;
        while (offset < input.size() && input[offset] != '}') {
            std::string key;
            if (!read_string(input, offset, key) || offset >= input.size() || input[offset++] != ':') return false;
            NestedValue child;
            if (!parse_nested_value(input, offset, depth + 1, child)) return false;
            if (!out.obj.emplace(std::move(key), std::move(child)).second || offset >= input.size()) return false;
            if (input[offset] == ',') {
                ++offset;
                if (offset >= input.size() || input[offset] == '}') return false;
            } else if (input[offset] != '}') {
                return false;
            }
        }
        if (offset >= input.size() || input[offset] != '}') return false;
        ++offset;
        return true;
    }
    out.kind = NestedValue::Kind::Number;
    const std::size_t start = offset;
    out.number = 0;
    while (offset < input.size() && input[offset] >= '0' && input[offset] <= '9') {
        const unsigned digit = static_cast<unsigned>(input[offset++] - '0');
        if (out.number > (kMaxSafeInteger - digit) / 10ULL) return false;
        out.number = out.number * 10ULL + digit;
    }
    return offset != start && !(offset - start > 1u && input[start] == '0');
}

}  // namespace

bool IgpuLeaseVerifier::compute_hmac_sha256_hex(
    std::span<const std::uint8_t> key,
    std::string_view message,
    std::string& out_hex) {
    out_hex.clear();
#ifdef _WIN32
    BCRYPT_ALG_HANDLE provider = nullptr;
    BCRYPT_HASH_HANDLE hash = nullptr;
    if (BCryptOpenAlgorithmProvider(&provider, BCRYPT_SHA256_ALGORITHM, nullptr, BCRYPT_ALG_HANDLE_HMAC_FLAG) < 0) {
        return false;
    }
    DWORD object_bytes = 0u;
    DWORD copied = 0u;
    bool ok = BCryptGetProperty(
        provider, BCRYPT_OBJECT_LENGTH,
        reinterpret_cast<PUCHAR>(&object_bytes), sizeof(object_bytes), &copied, 0u) >= 0;
    std::vector<unsigned char> storage(object_bytes);
    std::array<std::uint8_t, 32> output{};
    if (ok) {
        ok = BCryptCreateHash(
            provider, &hash, storage.data(), object_bytes,
            const_cast<PUCHAR>(key.data()), static_cast<ULONG>(key.size()), 0u) >= 0;
    }
    if (ok && !message.empty()) {
        ok = BCryptHashData(
            hash, reinterpret_cast<PUCHAR>(const_cast<char*>(message.data())),
            static_cast<ULONG>(message.size()), 0u) >= 0;
    }
    if (ok) {
        ok = BCryptFinishHash(hash, output.data(), static_cast<ULONG>(output.size()), 0u) >= 0;
    }
    if (hash != nullptr) BCryptDestroyHash(hash);
    BCryptCloseAlgorithmProvider(provider, 0u);
    if (!ok) {
        secure_zero(output.data(), output.size());
        return false;
    }
    out_hex = bytes_to_hex(output);
    secure_zero(output.data(), output.size());
    return true;
#else
    // Portable RFC-2104 HMAC-SHA256 fallback using sonder::inference SHA-256.
    constexpr std::size_t kBlockSize = 64u;
    std::array<std::uint8_t, kBlockSize> key_block{};
    if (key.size() > kBlockSize) {
        std::array<std::uint8_t, 32> hashed_key{};
        if (!compute_sha256_raw(key, hashed_key)) return false;
        std::memcpy(key_block.data(), hashed_key.data(), hashed_key.size());
        secure_zero(hashed_key.data(), hashed_key.size());
    } else if (!key.empty()) {
        std::memcpy(key_block.data(), key.data(), key.size());
    }
    std::vector<std::uint8_t> inner;
    inner.resize(kBlockSize + message.size());
    std::array<std::uint8_t, kBlockSize> opad{};
    for (std::size_t i = 0u; i < kBlockSize; ++i) {
        inner[i] = static_cast<std::uint8_t>(key_block[i] ^ 0x36u);
        opad[i] = static_cast<std::uint8_t>(key_block[i] ^ 0x5Cu);
    }
    if (!message.empty()) {
        std::memcpy(inner.data() + kBlockSize, message.data(), message.size());
    }
    std::array<std::uint8_t, 32> inner_hash{};
    const bool inner_ok = compute_sha256_raw(inner, inner_hash);
    secure_zero(inner.data(), inner.size());
    secure_zero(key_block.data(), key_block.size());
    if (!inner_ok) {
        secure_zero(opad.data(), opad.size());
        return false;
    }
    std::array<std::uint8_t, kBlockSize + 32u> outer{};
    std::memcpy(outer.data(), opad.data(), kBlockSize);
    std::memcpy(outer.data() + kBlockSize, inner_hash.data(), inner_hash.size());
    secure_zero(opad.data(), opad.size());
    secure_zero(inner_hash.data(), inner_hash.size());
    std::array<std::uint8_t, 32> outer_hash{};
    const bool outer_ok = compute_sha256_raw(outer, outer_hash);
    secure_zero(outer.data(), outer.size());
    if (!outer_ok) return false;
    out_hex = bytes_to_hex(outer_hash);
    secure_zero(outer_hash.data(), outer_hash.size());
    return true;
#endif
}

IgpuLeaseVerifyResult IgpuLeaseVerifier::verify(
    std::string_view raw_token,
    std::string_view trusted_context_json,
    std::span<const std::uint8_t> key) const {
    if (key.size() != 32u) return fail("invalid_key_length");
    Object token;
    Object context;
    if (!parse_strict_canonical_object(raw_token, token)) return fail("noncanonical_token");
    if (!parse_strict_canonical_object(trusted_context_json, context)) return fail("noncanonical_context");
    if (!match_schema(
            token,
            "adapter_uuid broker_session device_policy evidence_sha256 gate_receipt_sha256 icd_sha256 luid mac nonce pci_bdf protocol state worker_sha256",
            "integrated live_startup_authorized require_igpu_isolation six_gates_passed training_lease_free",
            "device_id expires_mono_ms expires_wall_ms isolated_adapter_count issued_mono_ms issued_wall_ms kfd_holders lease_epoch uma_budget_mib vendor_id")) {
        return fail("invalid_token_schema");
    }
    if (!match_schema(
            context,
            "adapter_uuid broker_session evidence_sha256 gate_receipt_sha256 icd_sha256 luid nonce observed_adapter_uuid observed_luid observed_pci_bdf pci_bdf worker_sha256",
            "exclusive_lease_held observed_integrated training_lease_free",
            "device_id kfd_holders lease_epoch now_mono_ms now_wall_ms observed_adapter_count observed_device_id observed_vendor_id uma_available_mib uma_budget_mib uma_reserve_mib")) {
        return fail("invalid_context_schema");
    }

    const std::string tag = get_str(token, "mac");
    token.erase("mac");
    if (!is_lower_hex(tag, 64u)) return fail("malformed_mac");
    std::string expected_mac;
    const std::string signed_message = "sonder.igpu.lease/1\n" + canonical_json(token);
    if (!compute_hmac_sha256_hex(key, signed_message, expected_mac)) return fail("hmac_provider_error");
    if (!constant_time_equal_hex64(tag, expected_mac)) return fail("invalid_mac");

    if (get_str(token, "protocol") != "sonder.igpu.lease/1") return fail("invalid_protocol");
    const std::string& state = get_str(token, "state");
    if (state == "READY_DRY_RUN") return fail("dry_run_state_rejected");
    if (state != "READY_LIVE") return fail("state_not_ready_live");
    if (get_str(token, "device_policy") != "igpu-only") return fail("policy_not_igpu_only");

    for (const char* name : {
             "integrated", "live_startup_authorized", "require_igpu_isolation",
             "six_gates_passed", "training_lease_free"}) {
        if (!get_bool(token, name)) return fail("token_gate_false");
    }
    if (!get_bool(context, "exclusive_lease_held") || !get_bool(context, "training_lease_free")) {
        return fail("lease_not_exclusive_free");
    }
    if (get_num(token, "kfd_holders") != 0ULL || get_num(context, "kfd_holders") != 0ULL) {
        return fail("kfd_holders_nonzero");
    }

    for (const char* name : {
             "adapter_uuid", "broker_session", "device_id", "evidence_sha256",
             "gate_receipt_sha256", "icd_sha256", "lease_epoch", "luid",
             "nonce", "pci_bdf", "uma_budget_mib", "worker_sha256"}) {
        if (!values_equal(token.at(name), context.at(name))) return fail("context_claim_mismatch");
    }
    for (const char* name : {"evidence_sha256", "gate_receipt_sha256", "icd_sha256", "worker_sha256"}) {
        if (!is_lower_hex(get_str(token, name), 64u)) return fail("invalid_digest");
    }
    for (const char* name : {"adapter_uuid", "broker_session", "nonce"}) {
        if (!is_nonzero_lower_hex(get_str(token, name), 32u)) return fail("invalid_identifier");
    }
    if (!is_nonzero_lower_hex(get_str(token, "luid"), 16u)) return fail("invalid_luid");
    if (!is_valid_bdf(get_str(token, "pci_bdf"))) return fail("invalid_pci_bdf");
    if (get_num(token, "lease_epoch") == 0ULL ||
        get_num(token, "device_id") == 0ULL ||
        get_num(token, "device_id") > 65535ULL) {
        return fail("invalid_device_or_epoch");
    }
    if (get_num(token, "vendor_id") != 0x1002ULL || get_num(token, "isolated_adapter_count") != 1ULL) {
        return fail("invalid_vendor_or_singleton");
    }
    if (get_num(context, "observed_adapter_count") != 1ULL ||
        get_num(context, "observed_vendor_id") != 0x1002ULL ||
        !get_bool(context, "observed_integrated")) {
        return fail("observed_adapter_not_singleton_igpu");
    }
    // Mirror VulkanIgpuPin singleton check plus Windows LUID binding.
    for (const char* name : {"adapter_uuid", "device_id", "pci_bdf", "luid"}) {
        if (!values_equal(token.at(name), context.at(std::string("observed_") + name))) {
            return fail("observed_pin_mismatch");
        }
    }
    const std::uint64_t uma_budget = get_num(token, "uma_budget_mib");
    const std::uint64_t uma_reserve = get_num(context, "uma_reserve_mib");
    const std::uint64_t uma_available = get_num(context, "uma_available_mib");
    if (uma_budget == 0ULL || uma_available < uma_budget || uma_available - uma_budget < uma_reserve) {
        return fail("insufficient_uma_budget");
    }

    std::uint64_t ages[2]{};
    std::uint64_t ttls[2]{};
    unsigned idx = 0u;
    for (const char* clk : {"wall", "mono"}) {
        const std::uint64_t issued = get_num(token, std::string("issued_") + clk + "_ms");
        const std::uint64_t expires = get_num(token, std::string("expires_") + clk + "_ms");
        const std::uint64_t now = get_num(context, std::string("now_") + clk + "_ms");
        if (expires <= issued || expires - issued > kMaxTtlMs) return fail("invalid_ttl");
        if (now < issued || now >= expires) return fail("expired_or_not_yet_valid");
        ages[idx] = now - issued;
        ttls[idx] = expires - issued;
        ++idx;
    }
    if (ttls[0] != ttls[1]) return fail("ttl_mismatch");
    const std::uint64_t skew = ages[0] > ages[1] ? ages[0] - ages[1] : ages[1] - ages[0];
    if (skew > kMaxClockSkewMs) return fail("clock_skew_exceeded");
    return pass();
}

IgpuLeaseVerifyResult IgpuLeaseVerifier::canary_receipt_allows_live(
    std::string_view receipt_json,
    std::string_view trusted_receipt_sha256) const {
    if (!is_lower_hex(trusted_receipt_sha256, 64u)) return fail("invalid_trusted_receipt_digest");
    if (receipt_json.empty() || receipt_json.size() > kMaxJsonBytes || receipt_json[0] != '{') {
        return fail("noncanonical_receipt");
    }
    NestedValue root;
    std::size_t offset = 0u;
    if (!parse_nested_value(receipt_json, offset, 0, root) || offset != receipt_json.size() ||
        root.kind != NestedValue::Kind::Object) {
        return fail("noncanonical_receipt");
    }
    const std::string canon = canonical_nested(root);
    if (canon != receipt_json) return fail("noncanonical_receipt");
    const std::string actual_sha = detail::sha256_hex(canon);
    if (!constant_time_equal_hex64(actual_sha, trusted_receipt_sha256)) return fail("receipt_digest_mismatch");

    const auto state_it = root.obj.find("state");
    if (state_it == root.obj.end() || state_it->second.kind != NestedValue::Kind::String) {
        return fail("missing_receipt_state");
    }
    if (state_it->second.text == "READY_DRY_RUN") return fail("dry_run_receipt_rejected");
    if (state_it->second.text != "READY_LIVE") return fail("receipt_state_not_live");

    const auto dry_it = root.obj.find("dry_run");
    if (dry_it == root.obj.end() || dry_it->second.kind != NestedValue::Kind::Bool || dry_it->second.boolean) {
        return fail("receipt_dry_run_true");
    }
    const auto auth_it = root.obj.find("live_start_authorized");
    if (auth_it == root.obj.end() || auth_it->second.kind != NestedValue::Kind::Bool || !auth_it->second.boolean) {
        return fail("receipt_live_not_authorized");
    }
    const auto fresh_it = root.obj.find("evidence_fresh");
    if (fresh_it == root.obj.end() || fresh_it->second.kind != NestedValue::Kind::Bool || !fresh_it->second.boolean) {
        return fail("receipt_evidence_stale");
    }
    const auto gates_it = root.obj.find("gates");
    if (gates_it == root.obj.end() || gates_it->second.kind != NestedValue::Kind::Object) {
        return fail("receipt_gates_missing");
    }
    static constexpr std::array<const char*, 6> kRequiredGates = {
        "cpu_parity_cosine",
        "luid_pci_bdf_singleton_match",
        "training_lease_free",
        "uma_budget_headroom",
        "vulkan_icd_sha256_pinned",
        "zero_kfd_holders",
    };
    const auto& gates = gates_it->second.obj;
    if (gates.size() != kRequiredGates.size()) {
        return fail("receipt_gates_schema_mismatch");
    }
    for (const char* gate_name : kRequiredGates) {
        const auto git = gates.find(gate_name);
        if (git == gates.end() || git->second.kind != NestedValue::Kind::Bool || !git->second.boolean) {
            return fail("receipt_gates_failed");
        }
    }
    return pass();
}

IgpuLeaseVerifyResult IgpuLeaseVerifier::verify_live_admission(
    std::string_view raw_token,
    std::string_view trusted_context_json,
    std::span<const std::uint8_t> key,
    std::string_view receipt_json) const {
    IgpuLeaseVerifyResult res = verify(raw_token, trusted_context_json, key);
    if (!res.ok) return res;
    Object context;
    if (!parse_strict_canonical_object(trusted_context_json, context)) return fail("noncanonical_context");
    const std::string trusted_sha = get_str(context, "gate_receipt_sha256");
    return canary_receipt_allows_live(receipt_json, trusted_sha);
}

IgpuLeaseVerifyResult IgpuLeaseVerifier::verify_file(const std::filesystem::path&) const {
    return fail("trusted_admission_provider_required");
}

IgpuLeaseVerifyResult IgpuLeaseVerifier::verify_file(
    const std::filesystem::path& lease_file,
    std::span<const std::uint8_t> trusted_key,
    std::string_view trusted_context_json,
    const IgpuLeaseClockReader& read_current_clocks) const {
    if (trusted_key.size() != 32u) return fail("invalid_key_length");
    if (!read_current_clocks) return fail("trusted_clock_required");
    Object context;
    if (!parse_strict_canonical_object(trusted_context_json, context)) {
        return fail("noncanonical_context");
    }
    auto wall = context.find("now_wall_ms");
    auto mono = context.find("now_mono_ms");
    if (wall == context.end() || mono == context.end() ||
        wall->second.kind != 'n' || mono->second.kind != 'n') {
        return fail("invalid_context_schema");
    }
    if (lease_file.empty()) return fail("missing_lease_file");
    std::error_code ec;
    if (!std::filesystem::exists(lease_file, ec) || ec ||
        !std::filesystem::is_regular_file(lease_file, ec) || ec) {
        return fail("lease_file_not_found");
    }
    const auto size = std::filesystem::file_size(lease_file, ec);
    if (ec || size == 0u || size > kMaxBundleBytes) return fail("lease_file_size_invalid");

    std::ifstream in(lease_file, std::ios::binary);
    if (!in) return fail("lease_file_unreadable");
    std::string content(static_cast<std::size_t>(size), '\0');
    in.read(content.data(), static_cast<std::streamsize>(size));
    if (!in) return fail("lease_file_read_failed");

    std::vector<std::string> lines;
    std::string current;
    for (char c : content) {
        if (c == '\r') continue;
        if (c == '\n') {
            if (!current.empty()) lines.push_back(std::move(current));
            current.clear();
        } else {
            current.push_back(c);
        }
    }
    if (!current.empty()) lines.push_back(std::move(current));
    if (lines.size() != 2u) {
        for (auto& l : lines) secure_zero(l.data(), l.size());
        secure_zero(content.data(), content.size());
        return fail("lease_bundle_invalid_line_count");
    }

    std::uint64_t now_wall_ms = 0u;
    std::uint64_t now_mono_ms = 0u;
    bool clocks_ok = false;
    try {
        clocks_ok = read_current_clocks(now_wall_ms, now_mono_ms);
    } catch (...) {
        clocks_ok = false;
    }
    IgpuLeaseVerifyResult res = fail("trusted_clock_unavailable");
    if (clocks_ok && now_wall_ms <= kMaxSafeInteger && now_mono_ms <= kMaxSafeInteger) {
        wall->second.number = now_wall_ms;
        mono->second.number = now_mono_ms;
        res = verify_live_admission(lines[0], canonical_json(context), trusted_key, lines[1]);
    }
    for (auto& l : lines) secure_zero(l.data(), l.size());
    secure_zero(content.data(), content.size());
    return res;
}

}  // namespace sonder::inference
