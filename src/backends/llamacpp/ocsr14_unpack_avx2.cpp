// No CRT/STL headers beyond the POD interface and compiler intrinsics.
// MSVC: /arch:AVX2 /Gy- /GF- /Zc:inline on this translation unit only.
#include "ocsr14_unpack_avx2_internal.hpp"

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
#include <immintrin.h>
#define TARGET __attribute__((target("avx2")))
#define LOCAL static inline TARGET __attribute__((always_inline))
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86)) && !defined(_M_ARM64EC)
#include <immintrin.h>
#define TARGET
#define LOCAL static __forceinline
#endif

namespace sonder::backends::llamacpp::detail {
using U8 = std::uint8_t;
using U16 = std::uint16_t;
using U32 = std::uint32_t;
#ifdef TARGET
namespace {
LOCAL __m256i vec(const U32* p) noexcept {
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
}
LOCAL __m128i half(const void* p) noexcept {
    return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
}
LOCAL __m128i narrow(__m256i x) noexcept {
    return _mm_packus_epi32(_mm256_castsi256_si128(x), _mm256_extracti128_si256(x,1));
}
LOCAL unsigned bits(__m256i x) noexcept {
    return static_cast<unsigned>(_mm256_movemask_ps(_mm256_castsi256_ps(x)));
}

// A full load is legal only when the plane itself has 16 bytes left.
// At the end, copy at most the remaining bytes. Consumption is checked
// before advancing, even if no lane in the current batch needs a word.
LOCAL bool expand(const U8*& p, const U8* end, unsigned mask, __m128i& v) noexcept {
    const auto& c = g_ocsr14_avx2_constants;
    const unsigned take = 2u*c.count[mask];
    const auto left = static_cast<std::size_t>(end-p);
    __m128i words;
    if (left >= 16u) {
        words = half(p);
    } else {
        if (take > left) return false;
        alignas(16) U8 tail[16]{};
        const volatile U8* src=p;  // Keep this bounded copy inline even with /O2.
        for (unsigned i=0; i<take; ++i) tail[i]=src[i];
        words = half(tail);
    }
    p += take;
    v = _mm_shuffle_epi8(words,half(c.expand[mask]));
    return true;
}

LOCAL bool prefix(const U16* in, U32 n, U32* out, U32 expected, bool lengths,
                  U32 initial, bool final) noexcept;

template<int Form, bool Escapes>
LOCAL bool decode(U32 n, const U32* table, const U32* lut, const U32* init,
                  const U8* ip, std::size_t m, const U8* ep, std::size_t e, U16* out, const PrefixStream* stream=nullptr) noexcept {
    const auto& c = g_ocsr14_avx2_constants;
    const __m256i mask = vec(c.mask4095);
    const __m256i one = vec(c.one);
    const __m256i zero = _mm256_setzero_si256();
    const U8* const iend = ip+m;
    const U8* const eend = ep+e;
    __m256i state[8];
    for (unsigned j=0; j<8; ++j) {
        state[j]=vec(init+j*8);
        if (bits(_mm256_cmpeq_epi32(_mm256_srli_epi32(state[j],16),zero))) return false;
    }
    U32 emitted=0;
    for (U32 i=0; i<n; i+=64) {
        for (unsigned j=0; j<8; ++j) {
            const U32 pos=i+8*j;
            const auto st=state[j];
            const auto t=_mm256_i32gather_epi32(reinterpret_cast<const int*>(table),
                                                _mm256_and_si256(st,mask),4);
            const auto f=_mm256_add_epi32(one,_mm256_and_si256(_mm256_srli_epi32(t,12),mask));
            const auto x=_mm256_add_epi32(_mm256_mullo_epi32(_mm256_srli_epi32(st,12),f),
                                           _mm256_and_si256(t,mask));
            const auto refill=_mm256_cmpeq_epi32(_mm256_srli_epi32(x,16),zero);
            __m128i extra;
            if (!expand(ip,iend,bits(refill),extra)) return false;
            const auto shifted=_mm256_blendv_epi8(x,_mm256_slli_epi32(x,16),refill);
            state[j]=_mm256_or_si256(shifted,_mm256_cvtepu16_epi32(extra));

            const auto sym=_mm256_srli_epi32(t,24);
            __m128i result;
            if constexpr (Form==2) {
                __m128i lo=_mm_setzero_si128();
                if (pos+8<=n) {
                    lo=_mm_loadl_epi64(reinterpret_cast<const __m128i*>(ep+pos));
                } else if (pos<n) {
                    U8 tail[8]{};
                    const volatile U8* src=ep+pos;
                    for (U32 k=0; k<n-pos; ++k) tail[k]=src[k];
                    lo=_mm_loadl_epi64(reinterpret_cast<const __m128i*>(tail));
                }
                result=_mm_or_si128(_mm_slli_epi16(narrow(sym),8),_mm_cvtepu8_epi16(lo));
            } else {
                const auto escapes=_mm256_cmpeq_epi32(sym,vec(c.escape));
                if constexpr (Form==1) {
                    result=narrow(_mm256_i32gather_epi32(reinterpret_cast<const int*>(lut),sym,4));
                } else {
                    result=narrow(sym);
                }
                if constexpr (Escapes) {
                    __m128i literals;
                    if (!expand(ep,eend,bits(escapes),literals)) return false;
                    const auto select=_mm_packs_epi32(_mm256_castsi256_si128(escapes),
                                                       _mm256_extracti128_si256(escapes,1));
                    result=_mm_blendv_epi8(result,literals,select);
                } else if (bits(escapes)) {
                    return false;
                }
            }
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out+pos),result);
        }
        if constexpr (Form==0 && !Escapes) {
            if (stream && (((i+64)&16383u)==0 || i+64>=n)) {
                const U32 stop=i+64<n ? i+64 : n;
                const U32 initial=emitted ? stream->out[emitted] : 0;
                if (!prefix(out+emitted,stop-emitted,stream->out+emitted,stream->expected,
                            true,initial,stop==n)) return false;
                emitted=stop;
                PublishOcsr14Prefix(stream->context,stop+1);
            }
        }
    }
    if (ip!=iend || (Form!=2 && ep!=eend)) return false;
    for (const auto st: state) {
        if (bits(_mm256_cmpeq_epi32(st,vec(c.min_state)))!=255u) return false;
    }
    return true;
}
}  // namespace

TARGET int Avx2Ocsr14DecodeFrame(int form, U32 n, const U32* table, const U32* lut, const U32* init,
                                  const U8* ip, std::size_t m, const U8* ep, std::size_t e, U16* out, const PrefixStream* stream) noexcept {
    if (!table || !init || (!out && n) || (!ip && m) || (!ep && e) || (m&1u) ||
        form<0 || form>2 || (form==1 && !lut) || (form==2 && e!=n) || n>1600000u) return 0;
    const U8 empty=0;
    if (!ip) ip=&empty;
    if (!ep) ep=&empty;
    if (form==2) return decode<2,false>(n,table,lut,init,ip,m,ep,e,out);
    if (form==1) return decode<1,true>(n,table,lut,init,ip,m,ep,e,out);
    if (e) return decode<0,true>(n,table,lut,init,ip,m,ep,e,out);
    return decode<0,false>(n,table,lut,init,ip,m,ep,e,out,stream);
}

namespace {
LOCAL bool prefix(const U16* in, U32 n, U32* out, U32 expected, bool lengths,
                  U32 initial, bool final) noexcept {
    const auto& c=g_ocsr14_avx2_constants;
    const auto zero=_mm256_setzero_si256();
    const auto min=lengths ? vec(c.one) : zero;
    const auto max=lengths ? vec(c.row_max) : _mm256_sub_epi32(vec(c.vocab),vec(c.one));
    __m256i carry=_mm256_set1_epi32(static_cast<int>(initial)), bad=zero;
    if (!initial) out[0]=0;
    U32 i=0;
    for (; i+8<=n; i+=8) {
        auto a=_mm256_cvtepu16_epi32(half(in+i));
        bad=_mm256_or_si256(bad,_mm256_or_si256(_mm256_cmpgt_epi32(min,a),_mm256_cmpgt_epi32(a,max)));
        a=_mm256_add_epi32(a,_mm256_slli_si256(a,4));
        a=_mm256_add_epi32(a,_mm256_slli_si256(a,8));
        const auto totals=_mm256_shuffle_epi32(a,255);
        a=_mm256_add_epi32(a,_mm256_permute2x128_si256(totals,totals,0x08));
        a=_mm256_add_epi32(a,carry);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out+i+1),a);
        carry=_mm256_permute2x128_si256(_mm256_shuffle_epi32(a,255),a,0x11);
    }
    if (bits(bad)) return false;
    U32 sum=out[i];
    for (; i<n; ++i) {
        const U32 x=in[i];
        if (lengths ? (x<1 || x>32) : x>=32768) return false;
        out[i+1]=sum+=x;
    }
    return final ? sum==expected : sum<=expected;
}
}  // namespace

TARGET bool Avx2Prefix(const U16* in, U32 n, U32* out, U32 expected, bool lengths) noexcept {
    return prefix(in,n,out,expected,lengths,0,true);
}

TARGET bool Avx2Ranks(const RankJob& a, U32 first, U32 stop, U32 row) noexcept {
    const auto& c=g_ocsr14_avx2_constants;
    const auto zero=_mm256_setzero_si256();
    const auto vocab=vec(c.vocab);
    for (U32 i=first; i<stop; i+=8) {
        const auto endings=_mm_loadl_epi64(reinterpret_cast<const __m128i*>(a.ends+i));
        const unsigned end_mask=static_cast<unsigned>(_mm_movemask_epi8(endings));
        const auto ctl=half(c.rows[end_mask]);
        const auto keys=_mm256_cvtepu16_epi32(_mm_shuffle_epi8(half(a.keys+row),ctl));
        const auto ranks=_mm256_cvtepu16_epi32(half(a.ranks+i));
        const auto base=_mm256_i32gather_epi32(reinterpret_cast<const int*>(a.prev),keys,4);
        const auto end=_mm256_i32gather_epi32(reinterpret_cast<const int*>(a.prev+1),keys,4);
        const auto hit=_mm256_cmpgt_epi32(vocab,ranks);
        const auto index=_mm256_add_epi32(base,ranks);
        if (bits(_mm256_andnot_si256(_mm256_cmpgt_epi32(end,index),hit))) return false;
        const auto id=_mm256_mask_i32gather_epi32(_mm256_sub_epi32(ranks,vocab),
                         reinterpret_cast<const int*>(a.dictionary),index,hit,4);
        if (bits(_mm256_cmpeq_epi32(id,vec(c.sep)))) return false;
        _mm_storeu_si128(reinterpret_cast<__m128i*>(a.ids+i),narrow(id));
        if (a.last) {
            const auto last=_mm_shuffle_epi8(half(a.last+row),ctl);
            const auto diff=_mm_shuffle_epi8(half(a.diff+(i-row)),half(c.expand[end_mask^255]));
            const auto code=_mm_add_epi16(last,diff);
            if (_mm_movemask_epi8(_mm_cmpeq_epi16(code,_mm256_castsi256_si128(zero)))) return false;
            _mm_storeu_si128(reinterpret_cast<__m128i*>(a.codes+i),code);
        }
        row+=c.count[end_mask];
    }
    return true;
}
#else
int Avx2Ocsr14DecodeFrame(int,U32,const U32*,const U32*,const U32*,const U8*,std::size_t,
                          const U8*,std::size_t,U16*,const PrefixStream*) noexcept { return 0; }
bool Avx2Prefix(const U16*,U32,U32*,U32,bool) noexcept { return false; }
bool Avx2Ranks(const RankJob&,U32,U32,U32) noexcept { return false; }
#endif
}  // namespace sonder::backends::llamacpp::detail
