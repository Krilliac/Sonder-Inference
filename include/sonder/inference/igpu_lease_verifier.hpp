// Pure-CPU C++20 verifier for the `sonder.igpu.lease/1` HMAC-SHA256 startup lease.
// Fails closed on missing keys, non-canonical JSON, clock skew > 1000 ms, TTL outside
// [1, 30000] ms, non-singleton/mismatched VulkanIgpuPin + LUID, kfd_holders != 0,
// training_lease_free != true, live_startup_authorized != true, and READY_DRY_RUN.
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace sonder::inference {

struct IgpuLeaseVerifyResult {
    bool ok = false;
    std::string reason;  // bounded static category; never echoes key or raw token
};

// The caller owns this synchronous clock provider and all referenced state.
// It runs once on the calling thread per file verification. Return false if
// current clocks cannot be read. Monotonic milliseconds MUST use the issuer's
// epoch; a different clock domain must fail closed instead of being guessed.
using IgpuLeaseClockReader = std::function<bool(std::uint64_t& now_wall_ms,
                                              std::uint64_t& now_mono_ms)>;

class IgpuLeaseVerifier {
public:
    // Verifies canonical ASCII JSON `raw_token` against independently trusted
    // `trusted_context_json` and a 32-byte HMAC-SHA256 `key`. Zero GPU calls.
    [[nodiscard]] IgpuLeaseVerifyResult verify(
        std::string_view raw_token,
        std::string_view trusted_context_json,
        std::span<const std::uint8_t> key) const;

    // Verifies a raw canary receipt JSON matches `trusted_receipt_sha256` and
    // explicitly authorizes live startup (rejecting READY_DRY_RUN fail-closed).
    [[nodiscard]] IgpuLeaseVerifyResult canary_receipt_allows_live(
        std::string_view receipt_json,
        std::string_view trusted_receipt_sha256) const;

    // Composed check: verifies the HMAC lease AND validates the bound receipt.
    [[nodiscard]] IgpuLeaseVerifyResult verify_live_admission(
        std::string_view raw_token,
        std::string_view trusted_context_json,
        std::span<const std::uint8_t> key,
        std::string_view receipt_json) const;

    // Retained for ABI/source migration: a self-contained file cannot establish
    // an independent trust root. Always rejects without reading the file.
    [[nodiscard]] IgpuLeaseVerifyResult verify_file(const std::filesystem::path& lease_file) const;

    // Reads exactly two nonempty lines: token_json then receipt_json. The key
    // and authoritative context must originate outside this untrusted file.
    // Context now_* values are replaced by read_current_clocks on every call.
    // Inputs are borrowed for the synchronous call; no key copy is retained.
    // Allocations are bounded by the existing JSON/bundle caps; no GPU calls.
    [[nodiscard]] IgpuLeaseVerifyResult verify_file(
        const std::filesystem::path& lease_file,
        std::span<const std::uint8_t> trusted_key,
        std::string_view trusted_context_json,
        const IgpuLeaseClockReader& read_current_clocks) const;

    // Exposes exact RFC-2104 / BCrypt HMAC-SHA256 hex digest for parity testing.
    [[nodiscard]] static bool compute_hmac_sha256_hex(
        std::span<const std::uint8_t> key,
        std::string_view message,
        std::string& out_hex);
};

}  // namespace sonder::inference
