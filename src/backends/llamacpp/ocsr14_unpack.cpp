// Wave-14 lane01 portable C++20 + runtime-AVX2 `OCSR14\x00\x01` (mode=5, C2 rANS) unpacker.
#include "ocsr14_unpack.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <limits>

#include "ocsr14_unpack_avx2_internal.hpp"

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86)) && !defined(_M_ARM64) && !defined(_M_ARM64EC)
#include <intrin.h>
#define SONDER_OCSR14_X86_MSVC 1
#else
#define SONDER_OCSR14_X86_MSVC 0
#endif

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
#include <cpuid.h>
#define SONDER_OCSR14_X86_GCC 1
#else
#define SONDER_OCSR14_X86_GCC 0
#endif

namespace sonder::backends::llamacpp::detail {

const Ocsr14Avx2Constants g_ocsr14_avx2_constants = {
    {4095u, 4095u, 4095u, 4095u, 4095u, 4095u, 4095u, 4095u},
    {1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u},
};

}  // namespace sonder::backends::llamacpp::detail

namespace sonder::backends::llamacpp {

namespace {

constexpr std::uint32_t kMinState = 65536u;
constexpr std::uint32_t kScale = 4096u;
constexpr std::uint32_t kMaxNonUniRows = 800000u;
constexpr std::uint32_t kMaxNnz = 1600000u;
constexpr std::size_t kFrameFixedBytes = 1288u;

constexpr std::uint8_t kOcsr14Magic[8] = {'O', 'C', 'S', 'R', '1', '4', 0x00u, 0x01u};

[[nodiscard]] inline std::uint16_t ReadLe16(const std::uint8_t* p) noexcept {
    return static_cast<std::uint16_t>(static_cast<std::uint32_t>(p[0]) |
                                      (static_cast<std::uint32_t>(p[1]) << 8));
}

[[nodiscard]] inline std::uint32_t ReadLe32(const std::uint8_t* p) noexcept {
    return static_cast<std::uint32_t>(p[0]) |
           (static_cast<std::uint32_t>(p[1]) << 8) |
           (static_cast<std::uint32_t>(p[2]) << 16) |
           (static_cast<std::uint32_t>(p[3]) << 24);
}

[[nodiscard]] inline std::int16_t ReadLeI16(const std::uint8_t* p) noexcept {
    return std::bit_cast<std::int16_t>(ReadLe16(p));
}

[[nodiscard]] bool ProbeAvx2Support() noexcept {
#if SONDER_OCSR14_X86_MSVC
    int r[4]{};
    __cpuid(r, 0);
    if (r[0] < 7) return false;
    __cpuidex(r, 1, 0);
    constexpr int kReq1 = (1 << 26) | (1 << 27) | (1 << 28);  // XSAVE | OSXSAVE | AVX
    if ((r[2] & kReq1) != kReq1) return false;
    if ((_xgetbv(0) & 6ULL) != 6ULL) return false;
    __cpuidex(r, 7, 0);
    return (r[1] & (1 << 5)) != 0;
#elif SONDER_OCSR14_X86_GCC
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(0, &eax, &ebx, &ecx, &edx) || eax < 7u) return false;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) return false;
    constexpr unsigned int kReq1 = (1u << 26) | (1u << 27) | (1u << 28);
    if ((ecx & kReq1) != kReq1) return false;
    unsigned int lo = 0, hi = 0;
    __asm__ __volatile__("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    if ((lo & 6u) != 6u) return false;
    if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) return false;
    return (ebx & (1u << 5)) != 0u;
#else
    return false;
#endif
}

// Self-contained FIPS 180-4 SHA-256 so `sonder_backend_llamacpp` has zero external crypto deps.
class PortableSha256 {
public:
    void Update(const std::uint8_t* data, std::size_t size) noexcept {
        if (data == nullptr || size == 0u) return;
        total_bytes_ += static_cast<std::uint64_t>(size);
        std::size_t off = 0u;
        if (buf_len_ > 0u) {
            const std::size_t take = std::min(64u - buf_len_, size);
            std::memcpy(buf_.data() + buf_len_, data, take);
            buf_len_ += take;
            off += take;
            if (buf_len_ == 64u) {
                Compress(buf_.data());
                buf_len_ = 0u;
            }
        }
        while (off + 64u <= size) {
            Compress(data + off);
            off += 64u;
        }
        if (off < size) {
            buf_len_ = size - off;
            std::memcpy(buf_.data(), data + off, buf_len_);
        }
    }

    void UpdateU16Vec(const std::vector<std::uint16_t>& v) noexcept {
        if (v.empty()) return;
        if constexpr (std::endian::native == std::endian::little) {
            Update(reinterpret_cast<const std::uint8_t*>(v.data()), v.size() * 2u);
        } else {
            for (const std::uint16_t x : v) {
                const std::uint8_t b[2] = {static_cast<std::uint8_t>(x & 0xFFu),
                                           static_cast<std::uint8_t>(x >> 8)};
                Update(b, 2u);
            }
        }
    }

    void UpdateI16Vec(const std::vector<std::int16_t>& v) noexcept {
        if (v.empty()) return;
        if constexpr (std::endian::native == std::endian::little) {
            Update(reinterpret_cast<const std::uint8_t*>(v.data()), v.size() * 2u);
        } else {
            for (const std::int16_t sx : v) {
                const std::uint16_t x = std::bit_cast<std::uint16_t>(sx);
                const std::uint8_t b[2] = {static_cast<std::uint8_t>(x & 0xFFu),
                                           static_cast<std::uint8_t>(x >> 8)};
                Update(b, 2u);
            }
        }
    }

    void UpdateU32Vec(const std::vector<std::uint32_t>& v) noexcept {
        if (v.empty()) return;
        if constexpr (std::endian::native == std::endian::little) {
            Update(reinterpret_cast<const std::uint8_t*>(v.data()), v.size() * 4u);
        } else {
            for (const std::uint32_t x : v) {
                const std::uint8_t b[4] = {static_cast<std::uint8_t>(x & 0xFFu),
                                           static_cast<std::uint8_t>((x >> 8) & 0xFFu),
                                           static_cast<std::uint8_t>((x >> 16) & 0xFFu),
                                           static_cast<std::uint8_t>((x >> 24) & 0xFFu)};
                Update(b, 4u);
            }
        }
    }

    [[nodiscard]] std::array<std::uint8_t, 32> Finish() noexcept {
        const std::uint64_t bit_len = total_bytes_ * 8ULL;
        const std::uint8_t pad = 0x80u;
        Update(&pad, 1u);
        std::uint8_t zero = 0u;
        while (buf_len_ != 56u) {
            Update(&zero, 1u);
        }
        std::uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) {
            len_be[i] = static_cast<std::uint8_t>((bit_len >> ((7 - i) * 8)) & 0xFFu);
        }
        Update(len_be, 8u);
        std::array<std::uint8_t, 32> out{};
        for (std::size_t i = 0u; i < 8u; ++i) {
            out[i * 4u + 0u] = static_cast<std::uint8_t>((h_[i] >> 24) & 0xFFu);
            out[i * 4u + 1u] = static_cast<std::uint8_t>((h_[i] >> 16) & 0xFFu);
            out[i * 4u + 2u] = static_cast<std::uint8_t>((h_[i] >> 8) & 0xFFu);
            out[i * 4u + 3u] = static_cast<std::uint8_t>(h_[i] & 0xFFu);
        }
        return out;
    }

private:
    static constexpr std::uint32_t kK[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

    static constexpr std::uint32_t Rotr(std::uint32_t x, int n) noexcept {
        return (x >> n) | (x << (32 - n));
    }

    void Compress(const std::uint8_t* p) noexcept {
        std::uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<std::uint32_t>(p[i * 4 + 0]) << 24) |
                   (static_cast<std::uint32_t>(p[i * 4 + 1]) << 16) |
                   (static_cast<std::uint32_t>(p[i * 4 + 2]) << 8) |
                   static_cast<std::uint32_t>(p[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const std::uint32_t s0 = Rotr(w[i - 15], 7) ^ Rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const std::uint32_t s1 = Rotr(w[i - 2], 17) ^ Rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        std::uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        std::uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            const std::uint32_t s1 = Rotr(e, 6) ^ Rotr(e, 11) ^ Rotr(e, 25);
            const std::uint32_t ch = (e & f) ^ ((~e) & g);
            const std::uint32_t t1 = h + s1 + ch + kK[i] + w[i];
            const std::uint32_t s0 = Rotr(a, 2) ^ Rotr(a, 13) ^ Rotr(a, 22);
            const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const std::uint32_t t2 = s0 + maj;
            h = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
        h_[0] += a;
        h_[1] += b;
        h_[2] += c;
        h_[3] += d;
        h_[4] += e;
        h_[5] += f;
        h_[6] += g;
        h_[7] += h;
    }

    std::array<std::uint32_t, 8> h_{
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    std::array<std::uint8_t, 64> buf_{};
    std::size_t buf_len_ = 0u;
    std::uint64_t total_bytes_ = 0ULL;
};

enum class FrameForm : int { Direct = 0, Mapped = 1, High = 2 };

struct ByteCursor {
    const std::uint8_t* ptr = nullptr;
    const std::uint8_t* end = nullptr;

    [[nodiscard]] std::size_t Remaining() const noexcept {
        return static_cast<std::size_t>(end - ptr);
    }

    bool Take(std::size_t n, const std::uint8_t*& out) noexcept {
        if (n > Remaining()) return false;
        out = ptr;
        ptr += n;
        return true;
    }
};

bool DecodeAnsFrameScalar(FrameForm form,
                          std::uint32_t n,
                          const std::uint32_t* decode_table,
                          const std::uint32_t* lut,
                          const std::uint32_t* init_states,
                          const std::uint8_t* renorm,
                          std::size_t renorm_bytes,
                          const std::uint8_t* literals,
                          std::size_t literal_bytes,
                          std::uint16_t* out_buf) noexcept {
    if ((renorm_bytes & 1u) != 0u) return false;
    if (form == FrameForm::High && literal_bytes != static_cast<std::size_t>(n)) return false;

    std::uint32_t state[64];
    for (std::size_t k = 0u; k < 64u; ++k) {
        if (init_states[k] < kMinState) return false;
        state[k] = init_states[k];
    }

    const std::uint8_t* ip = renorm;
    const std::uint8_t* const ip_end = renorm + renorm_bytes;
    const std::uint8_t* ep = literals;
    const std::uint8_t* const ep_end = literals + literal_bytes;

    for (std::uint32_t i = 0u; i < n; i += 64u) {
        for (std::size_t k = 0u; k < 64u; ++k) {
            const std::uint32_t st = state[k];
            const std::uint32_t t = decode_table[st & 4095u];
            const std::uint32_t f = 1u + ((t >> 12) & 4095u);
            const std::uint32_t rem = t & 4095u;
            std::uint32_t x = (st >> 12) * f + rem;
            if (x < kMinState) {
                if (ip_end - ip < 2) return false;
                x = (x << 16) | static_cast<std::uint32_t>(ReadLe16(ip));
                ip += 2;
            }
            state[k] = x;

            const std::uint32_t s = t >> 24;
            std::uint16_t val = 0u;
            if (form == FrameForm::High) {
                const std::uint32_t pos = i + static_cast<std::uint32_t>(k);
                const std::uint32_t low = (pos < n) ? static_cast<std::uint32_t>(literals[pos]) : 0u;
                val = static_cast<std::uint16_t>(low | (s << 8));
            } else if (s == 255u) {
                if (ep_end - ep < 2) return false;
                val = ReadLe16(ep);
                ep += 2;
            } else if (form == FrameForm::Mapped) {
                val = static_cast<std::uint16_t>(lut[s]);
            } else {
                val = static_cast<std::uint16_t>(s);
            }
            out_buf[i + k] = val;
        }
    }

    if (ip != ip_end) return false;
    if (form != FrameForm::High && ep != ep_end) return false;
    for (std::size_t k = 0u; k < 64u; ++k) {
        if (state[k] != kMinState) return false;
    }
    return true;
}

bool DecodeAnsFrame(ByteCursor& cur,
                    std::uint32_t n,
                    FrameForm form,
                    std::vector<std::uint16_t>& out_buf,
                    bool use_avx2,
                    const char* label,
                    std::string& err_out) {
    const std::uint8_t* hdr = nullptr;
    if (!cur.Take(kFrameFixedBytes, hdr)) {
        err_out = std::string("OCSR14 truncated frame header for ") + label;
        return false;
    }
    const std::uint32_t m = ReadLe32(hdr);
    const std::uint32_t e = ReadLe32(hdr + 4u);
    const std::uint64_t padded = (static_cast<std::uint64_t>(n) + 63ULL) & ~63ULL;
    if ((m & 1u) != 0u || static_cast<std::uint64_t>(m) > 2ULL * padded ||
        static_cast<std::uint64_t>(e) > 2ULL * static_cast<std::uint64_t>(n)) {
        err_out = std::string("OCSR14 invalid frame plane bounds for ") + label;
        return false;
    }
    if (form == FrameForm::High && e != n) {
        err_out = std::string("OCSR14 high-byte frame literal size mismatch for ") + label;
        return false;
    }

    const std::uint8_t* renorm = nullptr;
    const std::uint8_t* literals = nullptr;
    if (!cur.Take(m, renorm) || !cur.Take(e, literals)) {
        err_out = std::string("OCSR14 truncated frame payload for ") + label;
        return false;
    }

    alignas(32) std::uint32_t decode_table[kScale];
    alignas(32) std::uint32_t lut[256];
    alignas(32) std::uint32_t init_states[64];

    const std::uint8_t* freq_ptr = hdr + 8u;
    const std::uint8_t* lut_ptr = hdr + 520u;
    const std::uint8_t* st_ptr = hdr + 1032u;

    std::uint32_t sum = 0u;
    for (std::uint32_t s = 0u; s < 256u; ++s) {
        const std::uint32_t f = ReadLe16(freq_ptr + s * 2u);
        if (f > kScale || sum > kScale - f) {
            err_out = std::string("OCSR14 rANS frequency sum overflow for ") + label;
            return false;
        }
        lut[s] = ReadLe16(lut_ptr + s * 2u);
        for (std::uint32_t j = 0u; j < f; ++j) {
            decode_table[sum++] = (s << 24) | ((f - 1u) << 12) | j;
        }
    }
    if (sum != kScale) {
        err_out = std::string("OCSR14 rANS frequency sum != 4096 for ") + label;
        return false;
    }
    for (std::size_t k = 0u; k < 64u; ++k) {
        init_states[k] = ReadLe32(st_ptr + k * 4u);
        if (init_states[k] < kMinState) {
            err_out = std::string("OCSR14 rANS initial state below 65536 for ") + label;
            return false;
        }
    }

    out_buf.resize(static_cast<std::size_t>(padded));
    const bool ok = use_avx2
                        ? (detail::Avx2Ocsr14DecodeFrame(static_cast<int>(form), n, decode_table, lut,
                                                         init_states, renorm, m, literals, e, out_buf.data()) != 0)
                        : DecodeAnsFrameScalar(form, n, decode_table, lut, init_states,
                                               renorm, m, literals, e, out_buf.data());
    if (!ok) {
        err_out = std::string("OCSR14 rANS decode/final-state validation failed for ") + label;
        return false;
    }
    out_buf.resize(n);
    return true;
}

bool ValidateAndBuildGroup(const Ocsr14UnpackedGroup* bi_ref,
                           Ocsr14UnpackedGroup& g,
                           ByteCursor& cur,
                           bool use_avx2,
                           const char* name,
                           std::string& err_out) {
    std::vector<std::uint16_t> counts_buf;
    std::vector<std::uint16_t> kd_buf;
    std::vector<std::uint16_t> len_buf;
    std::vector<std::uint16_t> ranks_buf;
    std::vector<std::uint16_t> last_buf;
    std::vector<std::uint16_t> diff_buf;

    if (!g.is_uni) {
        if (!DecodeAnsFrame(cur, kOcsr14VocabSize, FrameForm::Direct, counts_buf, use_avx2, "counts", err_out)) {
            return false;
        }
    }
    if (!DecodeAnsFrame(cur, g.rows, g.is_uni ? FrameForm::Direct : FrameForm::High, kd_buf, use_avx2, "kd", err_out) ||
        !DecodeAnsFrame(cur, g.rows, FrameForm::Direct, len_buf, use_avx2, "lengths", err_out) ||
        !DecodeAnsFrame(cur, g.nnz, g.is_uni ? FrameForm::Mapped : FrameForm::Direct, ranks_buf, use_avx2, "ranks", err_out)) {
        return false;
    }
    if (g.is_uni) {
        if (!DecodeAnsFrame(cur, g.nnz, FrameForm::High, diff_buf, use_avx2, "uni.diff", err_out)) {
            return false;
        }
    } else {
        if (!DecodeAnsFrame(cur, g.rows, FrameForm::Mapped, last_buf, use_avx2, "last", err_out) ||
            !DecodeAnsFrame(cur, g.nnz - g.rows, FrameForm::Mapped, diff_buf, use_avx2, "diff", err_out)) {
            return false;
        }
    }

    // Reconstruct prev_offsets (for bi/skip) and keys with strict monotonicity.
    if (!g.is_uni) {
        g.prev_offsets.resize(static_cast<std::size_t>(kOcsr14VocabSize) + 1u);
        g.prev_offsets[0] = 0u;
        std::uint64_t sum = 0ULL;
        for (std::uint32_t b = 0u; b < kOcsr14VocabSize; ++b) {
            const std::uint32_t c = counts_buf[b];
            if (c >= kOcsr14VocabSize || sum + c > g.rows) {
                err_out = std::string("OCSR14 invalid bucket count in ") + name;
                return false;
            }
            sum += c;
            g.prev_offsets[b + 1u] = static_cast<std::uint32_t>(sum);
        }
        if (sum != g.rows) {
            err_out = std::string("OCSR14 bucket counts do not sum to rows in ") + name;
            return false;
        }
    }

    g.keys.resize(g.rows);
    const std::uint32_t buckets = g.is_uni ? 1u : kOcsr14VocabSize;
    for (std::uint32_t b = 0u; b < buckets; ++b) {
        const std::uint32_t lo = g.is_uni ? 0u : g.prev_offsets[b];
        const std::uint32_t hi = g.is_uni ? g.rows : g.prev_offsets[b + 1u];
        std::uint32_t val = 0u;
        for (std::uint32_t j = lo; j < hi; ++j) {
            const std::uint32_t d = kd_buf[j];
            if (j > lo && d == 0u) {
                err_out = std::string("OCSR14 non-strict key order in ") + name;
                return false;
            }
            val = (val + d) & 0xFFFFu;
            if (val >= kOcsr14VocabSize || (!g.is_uni && val == kOcsr14SepToken)) {
                err_out = std::string("OCSR14 key out of range or separator in ") + name;
                return false;
            }
            if (j > lo && val <= g.keys[j - 1u]) {
                err_out = std::string("OCSR14 key wrap/order violation in ") + name;
                return false;
            }
            g.keys[j] = static_cast<std::uint16_t>(val);
        }
    }

    // Reconstruct row indptr.
    g.indptr.resize(static_cast<std::size_t>(g.rows) + 1u);
    g.indptr[0] = 0u;
    std::uint64_t nnz_sum = 0ULL;
    for (std::uint32_t r = 0u; r < g.rows; ++r) {
        const std::uint32_t l = len_buf[r];
        if (l < 1u || l > 32u || nnz_sum + l > g.nnz) {
            err_out = std::string("OCSR14 row length out of [1, 32] in ") + name;
            return false;
        }
        nnz_sum += l;
        g.indptr[r + 1u] = static_cast<std::uint32_t>(nnz_sum);
    }
    if (nnz_sum != g.nnz) {
        err_out = std::string("OCSR14 row lengths do not sum to nnz in ") + name;
        return false;
    }

    // Resolve candidate IDs from bigram dictionary ranks and restore MKN log2_weights.
    const Ocsr14UnpackedGroup& bi = (bi_ref != nullptr) ? *bi_ref : g;
    g.ids.resize(g.nnz);
    g.codes.resize(g.nnz);
    std::uint16_t uni_carry = 0u;
    std::uint32_t diff_pos = 0u;

    for (std::uint32_t r = 0u; r < g.rows; ++r) {
        const std::uint32_t lo = g.indptr[r];
        const std::uint32_t hi = g.indptr[r + 1u];
        const std::uint32_t cur_tok = g.keys[r];
        const std::uint32_t bi_lo = bi.prev_offsets[cur_tok];
        const std::uint32_t bi_hi = bi.prev_offsets[cur_tok + 1u];
        const std::uint32_t bi_len = bi_hi - bi_lo;
        const std::uint16_t last_code = g.is_uni ? 0u : last_buf[r];

        for (std::uint32_t i = lo; i < hi; ++i) {
            const std::uint32_t rk = ranks_buf[i];
            std::uint32_t cid = 0u;
            if (rk < kOcsr14VocabSize) {
                if (rk >= bi_len) {
                    err_out = std::string("OCSR14 dictionary rank out of bucket bounds in ") + name;
                    return false;
                }
                cid = bi.keys[bi_lo + rk];
            } else {
                cid = rk - kOcsr14VocabSize;
            }
            if (cid >= kOcsr14VocabSize || cid == kOcsr14SepToken) {
                err_out = std::string("OCSR14 decoded candidate ID invalid in ") + name;
                return false;
            }
            g.ids[i] = static_cast<std::uint16_t>(cid);

            std::uint16_t code = 0u;
            if (g.is_uni) {
                uni_carry = static_cast<std::uint16_t>(uni_carry - diff_buf[i]);
                code = uni_carry;
            } else if (i + 1u == hi) {
                code = last_code;
            } else {
                if (diff_pos >= diff_buf.size()) {
                    err_out = std::string("OCSR14 weight diff underflow in ") + name;
                    return false;
                }
                code = static_cast<std::uint16_t>(last_code + diff_buf[diff_pos++]);
            }
            if (code == 0u) {
                err_out = std::string("OCSR14 reserved zero MKN code in ") + name;
                return false;
            }
            g.codes[i] = code;
        }
    }
    if (!g.is_uni && diff_pos != diff_buf.size()) {
        err_out = std::string("OCSR14 unused weight diff entries in ") + name;
        return false;
    }
    return true;
}

}  // namespace

std::array<std::uint8_t, 32> Ocsr14Sha256(const std::uint8_t* data, std::size_t size) noexcept {
    PortableSha256 sha;
    sha.Update(data, size);
    return sha.Finish();
}

std::string Ocsr14BytesToHex(const std::uint8_t* data, std::size_t size) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.resize(size * 2u);
    for (std::size_t i = 0u; i < size; ++i) {
        out[i * 2u + 0u] = kHex[(data[i] >> 4) & 0x0Fu];
        out[i * 2u + 1u] = kHex[data[i] & 0x0Fu];
    }
    return out;
}

bool Ocsr14ParseHexSha256(std::string_view hex, std::array<std::uint8_t, 32>& out) noexcept {
    if (hex.size() != 64u) return false;
    auto nibble = [](char c) noexcept -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    for (std::size_t i = 0u; i < 32u; ++i) {
        const int hi = nibble(hex[i * 2u + 0u]);
        const int lo = nibble(hex[i * 2u + 1u]);
        if (hi < 0 || lo < 0) return false;
        out[i] = static_cast<std::uint8_t>((hi << 4) | lo);
    }
    return true;
}

bool UnpackOcsr14Ans(const std::uint8_t* blob,
                      std::size_t blob_size,
                      Ocsr14Unpacked& out,
                      std::string& err_out,
                      bool allow_avx2,
                      const std::array<std::uint8_t, 32>* expected_blob_sha256) {
    out = {};
    if (blob == nullptr || blob_size < kOcsr14HeaderBytes || blob_size > kOcsr14MaxBytes) {
        err_out = "OCSR14 blob null or outside [108, 16 MiB] size bounds";
        return false;
    }

    if (expected_blob_sha256 != nullptr) {
        const auto actual = Ocsr14Sha256(blob, blob_size);
        if (actual != *expected_blob_sha256) {
            err_out = "OCSR14 blob SHA-256 does not match receipt";
            return false;
        }
    }

    if (std::memcmp(blob, kOcsr14Magic, sizeof(kOcsr14Magic)) != 0) {
        err_out = "OCSR14 bad magic header";
        return false;
    }

    const std::uint32_t raw_flags = ReadLe32(blob + 8u);
    const std::uint32_t mode = raw_flags & 0xFFu;
    const std::uint32_t upper_flags = raw_flags >> 8;
    if (mode != kOcsr14ModeAns || upper_flags != 0u) {
        err_out = "OCSR14 unsupported mode or non-zero flags (expected mode=5, flags=0)";
        return false;
    }

    Ocsr14Header h{};
    h.mode = mode;
    h.flags = upper_flags;
    h.bi_rows = ReadLe32(blob + 12u);
    h.bi_nnz = ReadLe32(blob + 16u);
    h.skip_rows = ReadLe32(blob + 20u);
    h.skip_nnz = ReadLe32(blob + 24u);
    h.uni_rows = ReadLe32(blob + 28u);
    h.uni_nnz = ReadLe32(blob + 32u);
    h.stems = ReadLe32(blob + 36u);
    h.members = ReadLe32(blob + 40u);
    std::memcpy(h.tokenizer_sha256.data(), blob + 44u, 32u);
    std::memcpy(h.payload_sha256.data(), blob + 76u, 32u);

    auto check_group_dims = [&](std::uint32_t r, std::uint32_t n, bool is_uni) -> bool {
        const std::uint32_t max_r = is_uni ? kOcsr14VocabSize : kMaxNonUniRows;
        return r >= 1u && r <= max_r && n >= r &&
               static_cast<std::uint64_t>(n) <= 32ULL * static_cast<std::uint64_t>(r) &&
               n <= kMaxNnz;
    };
    if (!check_group_dims(h.bi_rows, h.bi_nnz, false) ||
        !check_group_dims(h.skip_rows, h.skip_nnz, false) ||
        !check_group_dims(h.uni_rows, h.uni_nnz, true)) {
        err_out = "OCSR14 CSR group dimensions out of bounds";
        return false;
    }
    if (h.stems == 0u || h.stems > h.members || h.members >= kOcsr14VocabSize) {
        err_out = "OCSR14 stem partition dimensions out of bounds";
        return false;
    }

    // Overflow-safe check of decoded payload byte size <= 16 MiB.
    const std::uint64_t stem_bytes =
        2ULL * (static_cast<std::uint64_t>(h.stems) + 1ULL + h.members + kOcsr14VocabSize);
    const std::uint64_t raw_bytes =
        stem_bytes + 8ULL * (static_cast<std::uint64_t>(kOcsr14VocabSize) + 1ULL) +
        (6ULL * h.bi_rows + 4ULL * h.bi_nnz + 4ULL) +
        (6ULL * h.skip_rows + 4ULL * h.skip_nnz + 4ULL) +
        (6ULL * h.uni_rows + 4ULL * h.uni_nnz + 4ULL);
    if (raw_bytes > kOcsr14MaxBytes) {
        err_out = "OCSR14 decoded payload exceeds 16 MiB expansion cap";
        return false;
    }

    static const bool kAvx2Supported = ProbeAvx2Support();
    const bool use_avx2 = allow_avx2 && kAvx2Supported;

    Ocsr14Unpacked tmp{};
    tmp.header = h;
    tmp.bi.rows = h.bi_rows;
    tmp.bi.nnz = h.bi_nnz;
    tmp.bi.is_uni = false;
    tmp.skip.rows = h.skip_rows;
    tmp.skip.nnz = h.skip_nnz;
    tmp.skip.is_uni = false;
    tmp.uni.rows = h.uni_rows;
    tmp.uni.nnz = h.uni_nnz;
    tmp.uni.is_uni = true;

    ByteCursor cur{blob + kOcsr14HeaderBytes, blob + blob_size};
    if (!ValidateAndBuildGroup(nullptr, tmp.bi, cur, use_avx2, "bi", err_out) ||
        !ValidateAndBuildGroup(&tmp.bi, tmp.skip, cur, use_avx2, "skip", err_out) ||
        !ValidateAndBuildGroup(&tmp.bi, tmp.uni, cur, use_avx2, "uni", err_out)) {
        return false;
    }

    if (cur.Remaining() != static_cast<std::size_t>(stem_bytes)) {
        err_out = "OCSR14 trailing or missing bytes in stem tail";
        return false;
    }

    const std::uint8_t* tail = cur.ptr;
    const std::size_t n_ip = static_cast<std::size_t>(h.stems) + 1u;
    const std::size_t n_mem = static_cast<std::size_t>(h.members);
    tmp.stem_indptr.resize(n_ip);
    tmp.stem_members.resize(n_mem);
    tmp.stem_of_tok.resize(kOcsr14VocabSize);

    for (std::size_t i = 0u; i < n_ip; ++i) {
        tmp.stem_indptr[i] = ReadLe16(tail + i * 2u);
    }
    const std::uint8_t* mem_p = tail + n_ip * 2u;
    for (std::size_t i = 0u; i < n_mem; ++i) {
        tmp.stem_members[i] = ReadLe16(mem_p + i * 2u);
    }
    const std::uint8_t* sof_p = mem_p + n_mem * 2u;
    for (std::size_t i = 0u; i < kOcsr14VocabSize; ++i) {
        tmp.stem_of_tok[i] = ReadLeI16(sof_p + i * 2u);
    }

    // Validate stem partition forward and reverse consistency.
    if (tmp.stem_indptr.front() != 0u || tmp.stem_indptr.back() != h.members) {
        err_out = "OCSR14 stem_indptr endpoints invalid";
        return false;
    }
    if (tmp.stem_of_tok[kOcsr14SepToken] != -1) {
        err_out = "OCSR14 stem_of_tok[SEP] must be -1";
        return false;
    }
    std::size_t eligible = 0u;
    for (std::size_t t = 0u; t < kOcsr14VocabSize; ++t) {
        const std::int16_t s = tmp.stem_of_tok[t];
        if (s < -1 || s >= static_cast<std::int16_t>(h.stems)) {
            err_out = "OCSR14 stem_of_tok entry out of bounds";
            return false;
        }
        if (s >= 0) ++eligible;
    }
    if (eligible != n_mem) {
        err_out = "OCSR14 stem_members count does not match eligible tokens";
        return false;
    }
    for (std::uint32_t s = 0u; s < h.stems; ++s) {
        const std::uint16_t lo = tmp.stem_indptr[s];
        const std::uint16_t hi = tmp.stem_indptr[s + 1u];
        if (lo >= hi || hi > h.members) {
            err_out = "OCSR14 stem_indptr empty or non-monotonic";
            return false;
        }
        for (std::uint16_t j = lo; j < hi; ++j) {
            const std::uint16_t tok = tmp.stem_members[j];
            if (tok >= kOcsr14VocabSize || tmp.stem_of_tok[tok] != static_cast<std::int16_t>(s)) {
                err_out = "OCSR14 stem_members inverse LUT mismatch";
                return false;
            }
            if (j > lo && tok <= tmp.stem_members[j - 1u]) {
                err_out = "OCSR14 stem_members not strictly sorted within class";
                return false;
            }
        }
    }

    // Verify canonical raw payload SHA-256 (exact order matching `csrv2_compact_codec.py:layout`).
    PortableSha256 sha;
    sha.UpdateU32Vec(tmp.bi.indptr);
    sha.UpdateU32Vec(tmp.bi.prev_offsets);
    sha.UpdateU32Vec(tmp.skip.indptr);
    sha.UpdateU32Vec(tmp.skip.prev_offsets);
    sha.UpdateU32Vec(tmp.uni.indptr);
    sha.UpdateU16Vec(tmp.bi.keys);
    sha.UpdateU16Vec(tmp.bi.ids);
    sha.UpdateU16Vec(tmp.bi.codes);
    sha.UpdateU16Vec(tmp.skip.keys);
    sha.UpdateU16Vec(tmp.skip.ids);
    sha.UpdateU16Vec(tmp.skip.codes);
    sha.UpdateU16Vec(tmp.uni.ids);
    sha.UpdateU16Vec(tmp.uni.keys);
    sha.UpdateU16Vec(tmp.uni.codes);
    sha.UpdateU16Vec(tmp.stem_indptr);
    sha.UpdateU16Vec(tmp.stem_members);
    sha.UpdateI16Vec(tmp.stem_of_tok);
    const auto got_digest = sha.Finish();
    if (got_digest != h.payload_sha256) {
        err_out = "OCSR14 decoded payload SHA-256 mismatch";
        return false;
    }

    out = std::move(tmp);
    return true;
}

}  // namespace sonder::backends::llamacpp
