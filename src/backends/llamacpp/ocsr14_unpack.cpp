// OCSR14 v1 mode 5. The caller and up to three workers share one invocation.
#include "ocsr14_unpack.hpp"
#include "ocsr14_unpack_avx2_internal.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstring>
#include <limits>
#include <semaphore>
#include <thread>
#include <utility>

#if defined(_WIN32) && !defined(SONDER_OCSR14_PORTABLE_SHA)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <bcrypt.h>
#if defined(_MSC_VER)
#pragma comment(lib, "bcrypt.lib")
#endif
#define OCSR14_CNG 1
#else
#define OCSR14_CNG 0
#endif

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

void PublishOcsr14Prefix(void* context, std::uint32_t count) noexcept {
    auto& done=*static_cast<std::atomic<std::uint32_t>*>(context);
    std::uint32_t prior=done.load(std::memory_order_relaxed);
    // Never overwrite a cancellation from another thread.
    if (prior!=0xffffffffu && done.compare_exchange_strong(prior,count,std::memory_order_release))
        done.notify_all();
}

constinit const Ocsr14Avx2Constants g_ocsr14_avx2_constants = []() constexpr {
    Ocsr14Avx2Constants c{};
    for (unsigned i=0; i<8; ++i) {
        c.mask4095[i]=4095;
        c.one[i]=1;
        c.escape[i]=255;
        c.min_state[i]=65536;
        c.vocab[i]=32768;
        c.sep[i]=15;
        c.row_max[i]=32;
    }
    for (unsigned m=0; m<256; ++m) {
        unsigned consumed=0;
        for (unsigned j=0; j<8; ++j) {
            const bool set=(m & (1u<<j))!=0;
            for (unsigned b=0; b<2; ++b) {
                const auto k=static_cast<std::uint8_t>(2*consumed+b);
                c.rows[m][2*j+b]=k;
                c.expand[m][2*j+b]=set ? k : std::uint8_t{128};
            }
            if (set) ++consumed;
        }
        c.count[m]=static_cast<std::uint8_t>(consumed);
    }
    return c;
}();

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

// Self-contained FIPS 180-4 fallback for non-Windows targets.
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

using Digest = std::array<std::uint8_t,32>;
using U8 = std::uint8_t;
using U16 = std::uint16_t;
using U32 = std::uint32_t;

bool BlobHash(const U8* data, std::size_t size, Digest& value) noexcept {
#if OCSR14_CNG
    if (size<=std::numeric_limits<ULONG>::max()) {
        return BCryptHash(BCRYPT_SHA256_ALG_HANDLE,nullptr,0,const_cast<PUCHAR>(data),
                          static_cast<ULONG>(size),value.data(),32)==0;
    }
#endif
    PortableSha256 sha;
    sha.Update(data,size);
    value=sha.Finish();
    return true;
}

// One SHA-256 context in canonical little-endian tensor order. The provider
// chooses CPU instructions. A CNG error aborts validation.
class PayloadHash {
public:
#if OCSR14_CNG
    PayloadHash() noexcept {
        ok_=BCryptCreateHash(BCRYPT_SHA256_ALG_HANDLE,&hash_,nullptr,0,nullptr,0,0)==0;
        if (!ok_) hash_=nullptr;
    }
    ~PayloadHash() { if (hash_) BCryptDestroyHash(hash_); }
    PayloadHash(const PayloadHash&)=delete;
    PayloadHash& operator=(const PayloadHash&)=delete;
    template<class T> void range(const T* data, std::size_t n) noexcept {
        if (ok_ && n) {
            if (n > static_cast<std::size_t>((std::numeric_limits<ULONG>::max)()) / sizeof(T)) {
                ok_=false;
                return;
            }
            ok_=BCryptHashData(hash_,reinterpret_cast<PUCHAR>(const_cast<T*>(data)),
                               static_cast<ULONG>(n*sizeof(T)),0)==0;
        }
    }
    template<class T> void add(const std::vector<T>& v) noexcept { range(v.data(),v.size()); }
    bool matches(const Digest& expected) noexcept {
        Digest value{};
        return ok_ && BCryptFinishHash(hash_,value.data(),32,0)==0 && value==expected;
    }
private:
    BCRYPT_HASH_HANDLE hash_=nullptr;
    bool ok_=false;
#else
    void add(const std::vector<U32>& v) noexcept { sha_.UpdateU32Vec(v); }
    void add(const std::vector<U16>& v) noexcept { sha_.UpdateU16Vec(v); }
    void add(const std::vector<std::int16_t>& v) noexcept { sha_.UpdateI16Vec(v); }
    bool matches(const Digest& expected) noexcept { return sha_.Finish()==expected; }
private:
    PortableSha256 sha_;
#endif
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

struct Frame {
    FrameForm form{};
    U32 n{},m{},e{};
    const U8 *hdr{}, *renorm{}, *literals{};
    std::vector<U16> data;

    bool parse(ByteCursor& cur, U32 count, FrameForm type) noexcept {
        n=count;
        form=type;
        if (!cur.Take(kFrameFixedBytes,hdr)) return false;
        m=ReadLe32(hdr);
        e=ReadLe32(hdr+4);
        const U32 padded=(n+63u)&~63u;
        return !(m&1u) && m<=2u*padded && e<=2u*n &&
               (form==FrameForm::High ? e==n : (e&1u)==0) &&
               cur.Take(m,renorm) && cur.Take(e,literals);
    }
    bool decode(bool simd, const detail::PrefixStream* stream=nullptr) {
        alignas(32) U32 table[kScale],lut[256],states[64];
        U32 sum=0;
        for (U32 s=0; s<256; ++s) {
            const U32 f=ReadLe16(hdr+8+2*s);
            if (f>kScale-sum) return false;
            lut[s]=ReadLe16(hdr+520+2*s);
            for (U32 j=0; j<f; ++j) table[sum++]=(s<<24)|((f-1u)<<12)|j;
        }
        if (sum!=kScale) return false;
        for (U32 k=0; k<64; ++k) states[k]=ReadLe32(hdr+1032+4*k);
        data.resize(((n+63u)&~63u)+8u);
        if (simd) return detail::Avx2Ocsr14DecodeFrame(static_cast<int>(form),n,table,lut,states,
                                                      renorm,m,literals,e,data.data(),stream)!=0;
        return DecodeAnsFrameScalar(form,n,table,lut,states,renorm,m,literals,e,data.data());
    }

    bool prefix(std::vector<U32>& out, U32 expected, bool lengths, bool simd) const {
        out.resize(n+1u);
        if (simd) return detail::Avx2Prefix(data.data(),n,out.data(),expected,lengths);
        U32 sum=0;
        out[0]=0;
        for (U32 i=0; i<n; ++i) {
            const U32 x=data[i];
            if (lengths ? (x<1 || x>32) : x>=kOcsr14VocabSize) return false;
            out[i+1]=sum+=x;
        }
        return sum==expected;
    }
};

struct Group {
    Frame counts,kd,lengths,ranks,last,diff;
    std::vector<U8> ends;
    Ocsr14UnpackedGroup* g{};

    bool parse(ByteCursor& cur, Ocsr14UnpackedGroup& group) noexcept {
        g=&group;
        const bool uni=g->is_uni;
        const auto r=g->rows, n=g->nnz;
        using enum FrameForm;
        return (uni || counts.parse(cur,kOcsr14VocabSize,Direct)) &&
               kd.parse(cur,r,uni ? Direct : High) && lengths.parse(cur,r,Direct) &&
               ranks.parse(cur,n,uni ? Mapped : Direct) &&
               (uni || last.parse(cur,r,Mapped)) && diff.parse(cur,uni ? n : n-r,uni ? High : Mapped);
    }
    bool rows(bool simd) {
        return lengths.decode(simd) && lengths.prefix(g->indptr,g->nnz,true,simd);
    }
    void mark_ends() {
        ends.assign(g->nnz,0);
        for (U32 r=1; r<=g->rows; ++r) ends[g->indptr[r]-1]=255;
    }
    bool offsets(bool simd) {
        return counts.decode(simd) && counts.prefix(g->prev_offsets,g->rows,false,simd);
    }
    bool keys(bool simd, std::vector<U32>* dictionary=nullptr) {
        if (!kd.decode(simd)) return false;
        const bool uni=g->is_uni;
        const U32 buckets=uni ? 1u : kOcsr14VocabSize;
        U32 invalid=0;
        for (U32 b=0; b<buckets; ++b) {
            const U32 lo=uni ? 0 : g->prev_offsets[b];
            const U32 hi=uni ? g->rows : g->prev_offsets[b+1];
            U32 val=0;
            for (U32 j=lo; j<hi; ++j) {
                const U32 d=kd.data[j];
                val+=d;
                invalid|=val;
                invalid|=static_cast<U32>((j!=lo && d==0) || (!uni && val==kOcsr14SepToken))<<15;
                kd.data[j]=static_cast<U16>(val);
            }
        }
        if (invalid>=kOcsr14VocabSize) return false;
        g->keys.assign(kd.data.begin(),kd.data.begin()+g->rows);
        if (dictionary) dictionary->assign(g->keys.begin(),g->keys.end());
        return true;
    }
    bool decode_ranks(bool simd) {
        g->ids.resize(g->nnz);
        if (!g->is_uni) g->codes.resize(g->nnz);
        return ranks.decode(simd);
    }
    bool uni_codes(bool simd) {
        if (!diff.decode(simd)) return false;
        g->codes.resize(g->nnz);
        U16 carry=0;
        for (U32 j=0; j<g->nnz; ++j) {
            carry=static_cast<U16>(carry-diff.data[j]);
            if (!carry) return false;
            g->codes[j]=carry;
        }
        return true;
    }

    bool finish(const Ocsr14UnpackedGroup& bi, const std::vector<U32>& dictionary,
                U32 first, U32 stop, bool simd) const noexcept {
        const auto& ptr=g->indptr;
        const auto row_at=[&](U32 i) {
            return static_cast<U32>(std::upper_bound(ptr.begin(),ptr.end(),i)-ptr.begin()-1);
        };
        U32 i=first;
        if (simd && first+8<=stop) {
            const detail::RankJob job{ends.data(),kd.data.data(),ranks.data.data(),
                g->is_uni ? nullptr : last.data.data(),diff.data.data(),bi.prev_offsets.data(),
                dictionary.data(),g->ids.data(),g->codes.data()};
            i=stop&~7u;
            if (!detail::Avx2Ranks(job,first,i,row_at(first))) return false;
        }
        if (i==stop) return true;
        for (U32 row=row_at(i); i<stop; ++row) {
            const U32 key=g->keys[row];
            const U32 base=bi.prev_offsets[key];
            const U32 limit=bi.prev_offsets[key+1];
            const U32 hi=ptr[row+1];
            for (; i<hi && i<stop; ++i) {
                const U32 rank=ranks.data[i];
                if (rank<kOcsr14VocabSize && base+rank>=limit) return false;
                const U32 id=rank<kOcsr14VocabSize ? bi.keys[base+rank] : rank-kOcsr14VocabSize;
                if (id==kOcsr14SepToken) return false;
                g->ids[i]=static_cast<U16>(id);
                if (!g->is_uni) {
                    const U16 delta=i+1==hi ? U16{0} : diff.data[i-row];
                    g->codes[i]=static_cast<U16>(last.data[row]+delta);
                    if (!g->codes[i]) return false;
                }
            }
        }
        return true;
    }
};
struct Scratch {
    Group bi,skip,uni;
    std::vector<U32> dictionary;
};

bool ValidateStems(Ocsr14Unpacked& tmp, const U8* tail, std::string& err_out) {
    const auto& h=tmp.header;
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

    return true;
}

// Every ready bit is published with release semantics. Only the caller touches
// the payload hash. An error releases all waits, including partial thread start.
struct Work {
    Scratch& s;
    Ocsr14Unpacked& out;
    const U8* blob;
    std::size_t size;
    const U8* tail;
    const Digest* receipt;
    bool simd;
    enum : unsigned {
        BiPrev=1, BiKeys=2, SkipRows=4, SkipPrev=8, UniRows=16, BiRows=32,
        AllFrames=64, BiDone=128, SkipDone=256, UniDone=512, Failed=1024, BiFrames=2048, BiHead=4096, SkipKeys=8192
    };
    // Waiters observe all earlier releases through the chain of atomic ORs.
    std::atomic<unsigned> ready{0};
    std::atomic<U32> prefix_size{0};
    std::atomic<unsigned> next{0}, arrived{0}, bi_ready{0};
    std::atomic<unsigned> head_tiles{0};
    std::atomic<unsigned> tile[3]{};
    std::atomic<unsigned> finished[3]{};
    static constexpr U32 block=32768;
    static constexpr unsigned tasks=17;
    static U32 blocks(U32 n) noexcept { return (n+block-1)/block; }

    U32 head_blocks() const noexcept { return (blocks(out.bi.nnz)+3)/4; }

    void signal(unsigned flag) noexcept {
        if (flag==Failed) {
            prefix_size.store(0xffffffffu,std::memory_order_release);
            prefix_size.notify_all();
        }
        ready.fetch_or(flag,std::memory_order_release);
        ready.notify_all();
    }
    bool wait(unsigned flag) const noexcept {
        for (;;) {
            const auto flags=ready.load(std::memory_order_acquire);
            if (flags&Failed) return false;
            if (flags&flag) return true;
            ready.wait(flags,std::memory_order_relaxed);
        }
    }
    bool finish_tiles(unsigned index) noexcept {
        Group* groups[]={&s.bi,&s.skip,&s.uni};
        const Group& group=*groups[index];
        const U32 n=group.g->nnz;
        for (;;) {
            const U32 t=tile[index].fetch_add(1,std::memory_order_relaxed);
            if (t>=blocks(n)) return true;
            if (!group.finish(out.bi,s.dictionary,t*block,std::min(n,(t+1)*block),simd)) return false;
            // Only publish the first contiguous quarter after EVERY tile in
            // that range completed. Later workers write disjoint elements.
            if (index==0 && t<head_blocks() &&
                head_tiles.fetch_add(1,std::memory_order_acq_rel)+1==head_blocks())
                signal(BiHead);
            if (finished[index].fetch_add(1,std::memory_order_acq_rel)+1==blocks(n))
                signal(BiDone<<index);
        }
    }

    // Start IDs for the first group as soon as its five prerequisites
    // complete. This overlaps the bigram gathers with the other groups.
    bool task(unsigned i) {
        switch (i) {
        case 0:
            if (!s.bi.offsets(simd)) return false;
            signal(BiPrev);
            if (!s.bi.keys(simd,&s.dictionary)) return false;
            signal(BiKeys);
            break;
        case 1:
            if (!s.bi.decode_ranks(simd)) return false;
            break;
        case 2:
            if (!s.skip.rows(simd)) return false;
            signal(SkipRows);
            if (!s.skip.offsets(simd)) return false;
            signal(SkipPrev);
            s.skip.mark_ends();
            return true;
        case 3:
            if (!s.uni.rows(simd)) return false;
            signal(UniRows);
            s.uni.mark_ends();
            return s.uni.keys(simd);
        case 4:
            if (!s.bi.last.decode(simd)) return false;
            break;
        case 5:
            if (!s.bi.diff.decode(simd)) return false;
            break;
        case 6: {
            if (!receipt) return true;
            Digest hash{};
            return BlobHash(blob,size,hash) && hash==*receipt;
        }
        case 7:
            if (!wait(BiRows)) return false;
            s.bi.mark_ends();
            break;
        case 8:
        case 9: return wait(BiFrames) && finish_tiles(0);
        case 10:
            if (!wait(SkipPrev) || !s.skip.keys(simd)) return false;
            signal(SkipKeys);
            return true;
        case 11: return s.skip.decode_ranks(simd);
        case 12: return s.skip.last.decode(simd);
        case 13: return s.uni.decode_ranks(simd);
        case 14: return s.uni.uni_codes(simd);
        case 15: return s.skip.diff.decode(simd);
        default: {
            std::string error;
            return ValidateStems(out,tail,error);
        }
        }
        if (bi_ready.fetch_add(1,std::memory_order_acq_rel)==4) signal(BiFrames);
        return true;
    }

    bool phase_two() noexcept {
        return finish_tiles(1) && finish_tiles(2);
    }

    bool first_rows() {
#if OCSR14_CNG
        if (simd && !s.bi.lengths.e) {
            out.bi.indptr.resize(out.bi.rows+1);
            const detail::PrefixStream stream{out.bi.indptr.data(),out.bi.nnz,&prefix_size};
            return s.bi.lengths.decode(true,&stream);
        }
#endif
        if (!s.bi.rows(simd)) return false;
        detail::PublishOcsr14Prefix(&prefix_size,out.bi.rows+1);
        return true;
    }
    void worker(bool first) noexcept {
        try {
            if (first) {
                if (!first_rows()) { signal(Failed); return; }
                signal(BiRows);
            }
            for (;;) {
                const unsigned i=next.fetch_add(1,std::memory_order_relaxed);
                if (i>=tasks) break;
                if (ready.load(std::memory_order_relaxed)&Failed) return;
                if (!task(i)) { signal(Failed); return; }
            }
            if (arrived.fetch_add(1,std::memory_order_acq_rel)==2) signal(AllFrames);
            if (wait(AllFrames) && !phase_two()) signal(Failed);
        } catch (...) {
            signal(Failed);
        }
    }
    bool payload() const noexcept {
        PayloadHash sha;
#if OCSR14_CNG
        U32 hashed=0;
        while (hashed<=out.bi.rows) {
            const U32 done=prefix_size.load(std::memory_order_acquire);
            if (done==0xffffffffu) return false;
            if (done==hashed) { prefix_size.wait(done,std::memory_order_relaxed); continue; }
            sha.range(out.bi.indptr.data()+hashed,done-hashed);
            hashed=done;
        }
#else
        if (!wait(BiRows)) return false;
        sha.add(out.bi.indptr);
#endif
        if (!wait(BiPrev)) return false;
        sha.add(out.bi.prev_offsets);
        if (!wait(SkipRows)) return false;
        sha.add(out.skip.indptr);
        if (!wait(SkipPrev)) return false;
        sha.add(out.skip.prev_offsets);
        if (!wait(UniRows)) return false;
        sha.add(out.uni.indptr);
        if (!wait(BiKeys)) return false;
        sha.add(out.bi.keys);
#if OCSR14_CNG
        if (!wait(BiHead)) return false;
        const U32 head=std::min(out.bi.nnz,head_blocks()*block);
        sha.range(out.bi.ids.data(),head);
        if (!wait(BiDone)) return false;
        sha.range(out.bi.ids.data()+head,out.bi.nnz-head);
#else
        if (!wait(BiDone)) return false;
        sha.add(out.bi.ids);
#endif
        sha.add(out.bi.codes);
        if (!wait(SkipKeys)) return false;
        sha.add(out.skip.keys);
        if (!wait(SkipDone)) return false;
        sha.add(out.skip.ids);
        sha.add(out.skip.codes);
        if (!wait(UniDone)) return false;
        sha.add(out.uni.ids);
        sha.add(out.uni.keys);
        sha.add(out.uni.codes);
        sha.add(out.stem_indptr);
        sha.add(out.stem_members);
        sha.add(out.stem_of_tok);
        return sha.matches(out.header.payload_sha256);
    }
    bool run(bool parallel) {
        if (!parallel) {
            if (!first_rows()) return false;
            signal(BiRows);
            for (unsigned i=0; i<tasks; ++i) if (!task(i)) return false;
            signal(AllFrames);
            return phase_two() && payload();
        }
        // No global pool, no work after the lifetime of the input or output.
        bool ok=false;
        {
            std::jthread workers[3];
            try {
                for (unsigned i=0; i<3; ++i) workers[i]=std::jthread([this,i]{ worker(i==0); });
                ok=payload();
            } catch (...) {
                signal(Failed);
                throw;
            }
        }
        return ok && !(ready.load(std::memory_order_acquire)&Failed);
    }
};

// One outstanding invocation per owner. Releasing start publishes the job,
// and acquiring done keeps its stack and all input buffers alive through exit.
struct WorkerSlot {
    std::binary_semaphore start{0}, done{0};
    Work* item=nullptr;
    bool first=false;
    std::thread thread{[this] {
        for (;;) {
            start.acquire();
            if (!item) return;
            item->worker(first);
            done.release();
        }
    }};
    ~WorkerSlot() {
        item=nullptr;
        start.release();
        thread.join();
    }
};

struct WorkerTeam {
    WorkerSlot slots[3];
    bool run(Work& job) noexcept {
        for (auto& slot: slots) {
            slot.item=&job;
            slot.first=(&slot==slots);
            slot.start.release();
        }
        const bool ok=job.payload();
        for (auto& slot: slots) slot.done.acquire();
        return ok && !(job.ready.load(std::memory_order_acquire)&Work::Failed);
    }
};

}  // namespace

struct Ocsr14Decoder4T::Impl : WorkerTeam {
    Scratch scratch;
};

std::array<std::uint8_t, 32> Ocsr14Sha256(const std::uint8_t* data, std::size_t size) noexcept {
    Digest value{};
    if (data && BlobHash(data,size,value)) return value;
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

static bool UnpackImpl(const std::uint8_t* blob,
                      std::size_t blob_size,
                      Ocsr14Unpacked& out,
                      std::string& err_out,
                      bool allow_avx2,
                      const std::array<std::uint8_t, 32>* expected_blob_sha256, bool parallel,
                      WorkerTeam* team=nullptr,
                      Scratch* reusable_scratch=nullptr) try {
    Ocsr14Unpacked tmp=std::move(out);
    err_out.clear();
    out = {};
    if (blob == nullptr || blob_size < kOcsr14HeaderBytes || blob_size > kOcsr14MaxBytes) {
        err_out = "OCSR14 blob null or outside [108, 16 MiB] size bounds";
        return false;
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

    // Reuse caller-owned decoder team scratch on repeated loads; keep one-shot scratch local
    // so transient callers do not pin 20+ MiB in thread-local storage after return.
    tmp.uni.prev_offsets.clear();
    Scratch local_scratch;
    Scratch& scratch = reusable_scratch ? *reusable_scratch : local_scratch;
    ByteCursor cur{blob+kOcsr14HeaderBytes,blob+blob_size};
    if (!scratch.bi.parse(cur,tmp.bi) || !scratch.skip.parse(cur,tmp.skip) ||
        !scratch.uni.parse(cur,tmp.uni) || cur.Remaining()!=stem_bytes) {
        err_out="OCSR14 invalid frame bounds or stem tail length";
        return false;
    }
    Work job{scratch,tmp,blob,blob_size,cur.ptr,expected_blob_sha256,use_avx2};
    if (!(team ? team->run(job) : job.run(parallel))) {
        err_out="OCSR14 frame, CSR, stem or SHA-256 validation failed";
        return false;
    }
    out=std::move(tmp);
    return true;
} catch (const std::exception&) {
    out={};
    err_out="OCSR14 allocation or worker startup failed";
    return false;
}

bool UnpackOcsr14Ans(const U8* blob, std::size_t size, Ocsr14Unpacked& out, std::string& error,
                     bool allow_avx2, const Digest* receipt) {
    return UnpackImpl(blob,size,out,error,allow_avx2,receipt,allow_avx2);
}

bool UnpackOcsr14Ans1T(const U8* blob, std::size_t size, Ocsr14Unpacked& out, std::string& error,
                       bool allow_avx2, const Digest* receipt) {
    return UnpackImpl(blob,size,out,error,allow_avx2,receipt,false);
}

Ocsr14Decoder4T::Ocsr14Decoder4T() : impl_(std::make_unique<Impl>()) {}
Ocsr14Decoder4T::~Ocsr14Decoder4T()=default;

bool Ocsr14Decoder4T::unpack(const U8* blob, std::size_t size, Ocsr14Unpacked& out,
                             std::string& error, const Digest* receipt) {
    return UnpackImpl(blob,size,out,error,true,receipt,true,impl_.get(),&impl_->scratch);
}

}  // namespace sonder::backends::llamacpp
