// Wave-15C portable C++20 + runtime-AVX2 `OCSR14\x00\x01` (mode=5, C2 rANS) unpacker.
// Zero AVX-512 requirement; fail-closed validation of header, frame bounds, rANS states,
// SHA-256 payload digest, CSR monotonicity, and stem partition invariants.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace sonder::backends::llamacpp {

inline constexpr std::size_t kOcsr14HeaderBytes = 108u;
inline constexpr std::size_t kOcsr14MaxBytes = 16u * 1024u * 1024u;  // 16 MiB file/output cap
inline constexpr std::uint32_t kOcsr14VocabSize = 32768u;
inline constexpr std::uint32_t kOcsr14SepToken = 15u;
inline constexpr std::uint32_t kOcsr14ModeAns = 5u;

struct Ocsr14Header {
    std::uint32_t mode = 0u;
    std::uint32_t flags = 0u;
    std::uint32_t bi_rows = 0u;
    std::uint32_t bi_nnz = 0u;
    std::uint32_t skip_rows = 0u;
    std::uint32_t skip_nnz = 0u;
    std::uint32_t uni_rows = 0u;
    std::uint32_t uni_nnz = 0u;
    std::uint32_t stems = 0u;
    std::uint32_t members = 0u;
    std::array<std::uint8_t, 32> tokenizer_sha256{};
    std::array<std::uint8_t, 32> payload_sha256{};
};

struct Ocsr14UnpackedGroup {
    std::uint32_t rows = 0u;
    std::uint32_t nnz = 0u;
    bool is_uni = false;
    std::vector<std::uint32_t> indptr;        // [rows + 1]
    std::vector<std::uint32_t> prev_offsets;  // [V + 1] (empty for uni)
    std::vector<std::uint16_t> keys;          // [rows] (cur_keys for bi/skip, keys for uni)
    std::vector<std::uint16_t> ids;           // [nnz]
    std::vector<std::uint16_t> codes;         // [nnz] (MKN log2_weights)
};

struct Ocsr14Unpacked {
    Ocsr14Header header{};
    Ocsr14UnpackedGroup bi{};
    Ocsr14UnpackedGroup skip{};
    Ocsr14UnpackedGroup uni{};
    std::vector<std::uint16_t> stem_indptr;      // [stems + 1]
    std::vector<std::uint16_t> stem_members;     // [members]
    std::vector<std::int16_t> stem_of_tok;       // [V]
};

// FIPS 180-4 SHA-256 helpers (raw 32-byte digest and lowercase hex string).
[[nodiscard]] std::array<std::uint8_t, 32> Ocsr14Sha256(const std::uint8_t* data, std::size_t size) noexcept;
[[nodiscard]] std::string Ocsr14BytesToHex(const std::uint8_t* data, std::size_t size);
[[nodiscard]] bool Ocsr14ParseHexSha256(std::string_view hex, std::array<std::uint8_t, 32>& out) noexcept;

// Unpacks and fully validates an OCSR14 mode=5 (C2 rANS) blob.
// Fail-closed: returns false with a diagnostic message in `err_out` and clears `out` on any error.
// If `expected_blob_sha256` is non-null, verifies SHA-256(blob) before publication.
// The input must remain immutable throughout the call. Disabling AVX2 selects scalar 1T.
bool UnpackOcsr14Ans(const std::uint8_t* blob,
                      std::size_t blob_size,
                      Ocsr14Unpacked& out,
                      std::string& err_out,
                      bool allow_avx2 = true,
                      const std::array<std::uint8_t, 32>* expected_blob_sha256 = nullptr);

// Same contract, with no helper threads even when AVX2 is available.
bool UnpackOcsr14Ans1T(const std::uint8_t* blob,
                      std::size_t blob_size,
                      Ocsr14Unpacked& out,
                      std::string& err_out,
                      bool allow_avx2 = true,
                      const std::array<std::uint8_t, 32>* expected_blob_sha256 = nullptr);

// Optional repeated-load API. Owns three sleeping workers. Use one instance per
// caller, with no concurrent calls on the same instance. Destroy before unloading
// the backend. Worker startup can throw std::system_error or std::bad_alloc.
class Ocsr14Decoder4T {
public:
    Ocsr14Decoder4T();
    ~Ocsr14Decoder4T();
    Ocsr14Decoder4T(const Ocsr14Decoder4T&)=delete;
    Ocsr14Decoder4T& operator=(const Ocsr14Decoder4T&)=delete;

    bool unpack(const std::uint8_t* blob, std::size_t size, Ocsr14Unpacked& out,
                std::string& error, const std::array<std::uint8_t,32>* receipt=nullptr);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace sonder::backends::llamacpp
