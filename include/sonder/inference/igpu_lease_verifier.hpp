// Pure-CPU C++17 verifier for the `sonder.igpu.lease/1` HMAC-SHA256 startup lease.
// Fails closed on missing keys, non-canonical JSON, clock skew > 1000 ms, TTL outside
// [1, 30000] ms, non-singleton/mismatched VulkanIgpuPin + LUID, kfd_holders != 0,
// training_lease_free != true, live_startup_authorized != true, and READY_DRY_RUN.
#pragma once

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace sonder::inference {

struct IgpuLeaseVerifyResult {
    bool ok = false;
    std::string reason;  // bounded static category; never echoes key or raw token
};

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

    // Reads a bounded bundle file (3-line or tab-delimited: key_hex \n context_json \n token_json [\n receipt_json])
    // and fails closed on any missing/invalid/expired/READY_DRY_RUN input.
    [[nodiscard]] IgpuLeaseVerifyResult verify_file(const std::filesystem::path& lease_file) const;

    // Exposes exact RFC-2104 / BCrypt HMAC-SHA256 hex digest for parity testing.
    [[nodiscard]] static bool compute_hmac_sha256_hex(
        std::span<const std::uint8_t> key,
        std::string_view message,
        std::string& out_hex);
};

}  // namespace sonder::inference
