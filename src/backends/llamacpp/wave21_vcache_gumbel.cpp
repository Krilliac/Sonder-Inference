// Isolated x64 AVX2/FMA/F16C leaves. Compile separately from constants21.cpp.
// Tile reduction and centered atanh log2 follow Wave-15H.
// Zero STL headers, zero COMDATs, zero writable globals.
#include "wave21.hpp"
#include <immintrin.h>
#include "micro.inl"

#if defined(_MSC_VER)
#define W21_INLINE static __forceinline
#else
#define W21_INLINE static inline __attribute__((always_inline))
#endif

W21_INLINE bool better21(Item21 a, Item21 b) noexcept {
    return a.z > b.z || (a.z == b.z && a.id < b.id);
}
W21_INLINE void offer21(Top21& h, Item21 v, int k) noexcept {
    // Worst retained entry at the root. Order is total even on the flat head.
    if (h.n < k) {
        int i = h.n++;
        while (i && better21(h.a[(i-1)/2],v)) {
            h.a[i] = h.a[(i-1)/2];
            i = (i-1)/2;
        }
        h.a[i] = v;
    } else if (better21(v,h.a[0])) {
        int i=0;
        for (int c=1; c<k; c=2*i+1) {
            if (c+1<k && better21(h.a[c],h.a[c+1])) ++c;
            if (!better21(v,h.a[c])) break;
            h.a[i]=h.a[c];
            i=c;
        }
        h.a[i]=v;
    }
}
W21_INLINE void offer8_21(Top8_21& h, Item21 v, int k) noexcept {
    if (h.n < k) {
        int i = h.n++;
        while (i && better21(h.a[(i-1)/2],v)) {
            h.a[i] = h.a[(i-1)/2];
            i = (i-1)/2;
        }
        h.a[i] = v;
    } else if (better21(v,h.a[0])) {
        int i=0;
        for (int c=1; c<k; c=2*i+1) {
            if (c+1<k && better21(h.a[c],h.a[c+1])) ++c;
            if (!better21(v,h.a[c])) break;
            h.a[i]=h.a[c];
            i=c;
        }
        h.a[i]=v;
    }
}
W21_INLINE void tile21(Top21& h, __m256 z, int first, int k) noexcept {
    const __m256i em = _mm256_set1_epi32(math21.exp);
    const __m256i e = _mm256_and_si256(_mm256_castps_si256(z),em);
    if (_mm256_movemask_epi8(_mm256_cmpeq_epi32(e,em))) {
        h.invalid=1;
        return;
    }
    // Each worker sees strictly increasing token IDs. Equal newcomers lose.
    if (h.n==k && !_mm256_movemask_ps(_mm256_cmp_ps(z,_mm256_set1_ps(h.a[0].z),_CMP_GT_OQ))) return;
    float local[8];
    _mm256_storeu_ps(local,z);
    for (int i=0;i<8;++i) offer21(h,{local[i],first+i},k);
}
W21_INLINE void tile8_21(Top8_21& h, __m256 s, int first, int k) noexcept {
    const __m256i em = _mm256_set1_epi32(math21.exp);
    const __m256i e = _mm256_and_si256(_mm256_castps_si256(s),em);
    if (_mm256_movemask_epi8(_mm256_cmpeq_epi32(e,em))) {
        h.invalid=1;
        return;
    }
    if (h.n==k && !_mm256_movemask_ps(_mm256_cmp_ps(s,_mm256_set1_ps(h.a[0].z),_CMP_GT_OQ))) return;
    float local[8];
    _mm256_storeu_ps(local,s);
    for (int i=0;i<8;++i) offer8_21(h,{local[i],first+i},k);
}
extern "C" void w21_collect(const float* z, int begin, int end, Top21* h, int k) noexcept {
    h->n=h->invalid=0;
    int j=begin;
    for (; end-j>=8;j+=8) tile21(*h,_mm256_loadu_ps(z+j),j,k);
    for (;j<end;++j) {
        if ((_mm_cvtsi128_si32(_mm_castps_si128(_mm_set_ss(z[j]))) & math21.exp)==math21.exp)
            h->invalid=1;
        else offer21(*h,{z[j],j},k);
    }
}
extern "C" int w21_merge(const Top21* heaps,int nt,int k,double logCut,Item21* out) noexcept {
    Top21 total;
    total.n=0;
    for(int t=0;t<nt;++t) {
        if (heaps[t].invalid) return -1;
        for(int j=0;j<heaps[t].n;++j) offer21(total,heaps[t].a[j],k);
    }
    // Canonicalize before assigning RNG lanes, independent of thread partition.
    for(int j=0;j<total.n;++j) {
        const Item21 v=total.a[j];
        int i=j;
        while(i && better21(v,out[i-1])) { out[i]=out[i-1]; --i; }
        out[i]=v;
    }
    int left=total.n;
    while(left>1 && double(out[left-1].z)-double(out[0].z)<logCut) --left;
    return left;
}
extern "C" int w21_merge_top8(const Top8_21* parts, int nt, int k, Item21* out) noexcept {
    if (!parts || !out || nt <= 0 || k < 1 || k > 8) return -1;
    Top8_21 total;
    total.n = 0;
    total.invalid = 0;
    for (int t = 0; t < nt; ++t) {
        if (parts[t].invalid) return -1;
        for (int j = 0; j < parts[t].n; ++j) offer8_21(total, parts[t].a[j], k);
    }
    for (int j = 0; j < total.n; ++j) {
        const Item21 v = total.a[j];
        int i = j;
        while (i && better21(v, out[i - 1])) {
            out[i] = out[i - 1];
            --i;
        }
        out[i] = v;
    }
    return total.n;
}
W21_INLINE __m256 mac21(__m256 a, const Q8& row, __m256i x, float dx) noexcept {
    const __m256i w=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(row.q));
    const __m256i pairs=_mm256_maddubs_epi16(_mm256_abs_epi8(w),_mm256_sign_epi8(x,w));
    const __m256i quads=_mm256_madd_epi16(pairs,_mm256_set1_epi32(math21.ones));
    const float d=_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(row.d)));
    return _mm256_fmadd_ps(_mm256_cvtepi32_ps(quads),_mm256_set1_ps(d*dx),a);
}
W21_INLINE __m256 dot8_q8_21(const Q8* p, const Act* x, int blocks) noexcept {
    __m256 a=_mm256_setzero_ps(),b=a,c=a,d=a,e=a,f=a,g=a,h=a;
    for(int j=0;j<blocks;++j,++p) {
        const __m256i v=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[j].code));
        const float dx=x[j].d;
        a=mac21(a,p[0],v,dx);        b=mac21(b,p[blocks],v,dx);
        c=mac21(c,p[2*blocks],v,dx); d=mac21(d,p[3*blocks],v,dx);
        e=mac21(e,p[4*blocks],v,dx); f=mac21(f,p[5*blocks],v,dx);
        g=mac21(g,p[6*blocks],v,dx); h=mac21(h,p[7*blocks],v,dx);
    }
    const __m256 lo=_mm256_hadd_ps(_mm256_hadd_ps(a,b),_mm256_hadd_ps(c,d));
    const __m256 hi=_mm256_hadd_ps(_mm256_hadd_ps(e,f),_mm256_hadd_ps(g,h));
    return _mm256_set_m128(
        _mm_add_ps(_mm256_castps256_ps128(hi),_mm256_extractf128_ps(hi,1)),
        _mm_add_ps(_mm256_castps256_ps128(lo),_mm256_extractf128_ps(lo,1)));
}
extern "C" void w21_head(const Q8* w,const Act* x,int blocks,int firstTile,int endTile,
                          float* logits,Top21* heap,int k) noexcept {
    // Append to a caller-zeroed heap. Successive chunks must be in ascending ID order.
    for (int tile=firstTile;tile<endTile;++tile) {
        const Q8* p=w+static_cast<U64>(tile)*8*blocks;
        const __m256 z=dot8_q8_21(p,x,blocks);
        if(heap) tile21(*heap,z,tile*8,k);
        else _mm256_storeu_ps(logits+tile*8,z);
    }
}

extern "C" void w21_seed(State21* rng,U64 seed) noexcept {
    for(int i=0;i<8;++i) for (int j=0;j<4;++j) {
        U64 v=(seed+=0x9e3779b97f4a7c15ULL);
        v=(v^(v>>30))*0xbf58476d1ce4e5b9ULL;
        v=(v^(v>>27))*0x94d049bb133111ebULL;
        rng->s[i][j]=v^(v>>31);
    }
}
W21_INLINE __m256i rand21(U64 s[][4]) noexcept {
    auto* r=reinterpret_cast<__m256i*>(s);
    __m256i a=r[0],b=r[1],c=r[2],d=r[3];
    const __m256i u=_mm256_add_epi64(a,d);
    const __m256i value=_mm256_add_epi64(a,_mm256_or_si256(_mm256_slli_epi64(u,23),_mm256_srli_epi64(u,41)));
    const __m256i shift=_mm256_slli_epi64(b,17);
    c=_mm256_xor_si256(c,a);
    d=_mm256_xor_si256(d,b);
    r[1]=_mm256_xor_si256(b,c);
    r[0]=_mm256_xor_si256(a,d);
    r[2]=_mm256_xor_si256(c,shift);
    r[3]=_mm256_or_si256(_mm256_slli_epi64(d,45),_mm256_srli_epi64(d,19));
    return _mm256_srli_epi64(value,41);
}
W21_INLINE __m256 log21(__m256 x) noexcept {
    const Math21& m=math21;
    const __m256i bits=_mm256_add_epi32(_mm256_castps_si256(x),_mm256_set1_epi32(m.delta));
    const __m256 e=_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_srli_epi32(bits,23),_mm256_set1_epi32(m.bias)));
    const __m256 f=_mm256_castsi256_ps(_mm256_add_epi32(
        _mm256_and_si256(bits,_mm256_set1_epi32(m.mant)),_mm256_set1_epi32(m.base)));
    const __m256 one=_mm256_set1_ps(m.one);
    const __m256 s=_mm256_div_ps(_mm256_sub_ps(f,one),_mm256_add_ps(f,one));
    const __m256 s2=_mm256_mul_ps(s,s);
    __m256 p=_mm256_fmadd_ps(_mm256_set1_ps(m.c7),s2,_mm256_set1_ps(m.c5));
    p=_mm256_fmadd_ps(p,s2,_mm256_set1_ps(m.c3));
    p=_mm256_fmadd_ps(p,s2,_mm256_set1_ps(m.c1));
    return _mm256_fmadd_ps(p,s,e);
}
// Unfiltered / TREE2 online Top-k (1 <= k <= 8) fused Q8_0 x Q8_0 lm_head + A1_atanh Gumbel-Max.
// Zero logits[V] buffer allocation or writeback; exact greedy branch when t == 0.0f.
extern "C" void w21_head_gumbel(const Q8* w, const Act* x, int blocks, int firstTile, int endTile,
                                float t, State21* rng, Top8_21* out, int k) noexcept {
    if (!out) return;
    const int t_bits = _mm_cvtsi128_si32(_mm_castps_si128(_mm_set_ss(t)));
    if (!w || !x || blocks < 0 || firstTile > endTile || k < 1 || k > 8 ||
        !(t >= 0.0f) || ((t_bits & math21.exp) == math21.exp) || (t > 0.0f && !rng)) {
        out->invalid = 1;
        return;
    }
    const __m256 vscale = _mm256_set1_ps(t * math21.ln2);
    const __m256 vhalf = _mm256_set1_ps(math21.half);
    const __m256 vinv = _mm256_set1_ps(math21.inv);
    for (int tile = firstTile; tile < endTile; ++tile) {
        const Q8* p = w + static_cast<U64>(tile) * 8 * blocks;
        const __m256 z = dot8_q8_21(p, x, blocks);
        const __m256i em = _mm256_set1_epi32(math21.exp);
        const __m256i ez = _mm256_and_si256(_mm256_castps_si256(z), em);
        if (_mm256_movemask_epi8(_mm256_cmpeq_epi32(ez, em))) {
            out->invalid = 1;
            return;
        }
        __m256 s = z;
        if (t > 0.0f) {
            const __m256i a = rand21(rng->s);
            const __m256i b = rand21(rng->s + 4);
            const __m256i mant = _mm256_blend_epi32(a, _mm256_slli_epi64(b, 32), 0xaa);
            const __m256 u = _mm256_mul_ps(_mm256_add_ps(_mm256_cvtepi32_ps(mant), vhalf), vinv);
            const __m256 e = _mm256_sub_ps(_mm256_setzero_ps(), log21(u));
            s = _mm256_fnmadd_ps(vscale, log21(e), z);
        }
        tile8_21(*out, s, tile * 8, k);
        if (out->invalid) return;
    }
}
extern "C" int w21_draw(const Item21* sorted,int n,double t,State21* rng) noexcept {
    if (n<=0) return -1;
    if (n==1 || t==0) return sorted[0].id;
    double best=0;
    int winner=-1;
    for(int i=0;i<n;i+=8) {
        const __m256i a=rand21(rng->s);
        const __m256i b=rand21(rng->s+4);
        const __m256i mant=_mm256_blend_epi32(a,_mm256_slli_epi64(b,32),0xaa);
        const __m256 u=_mm256_mul_ps(_mm256_add_ps(_mm256_cvtepi32_ps(mant),
            _mm256_set1_ps(math21.half)),_mm256_set1_ps(math21.inv));
        const __m256 l=log21(_mm256_sub_ps(_mm256_setzero_ps(),log21(u)));
        float noise[8];
        _mm256_storeu_ps(noise,l);
        for (int j=0;j<8 && i+j<n;++j) {
            const Item21 v=sorted[i+j];
            const double score=(double(v.z)-sorted[0].z)-t*math21.ln2*noise[j];
            if (winner<0 || score>best || (score==best && v.id<winner)) {
                best=score;
                winner=v.id;
            }
        }
    }
    return winner;
}
extern "C" U64 w21_stream(const void* data,int units128) noexcept {
    const auto* p=static_cast<const __m256i*>(data);
    __m256i a=_mm256_setzero_si256(),b=a,c=a,d=a;
    for(int j=0;j<units128;++j,p+=4) {
        a=_mm256_xor_si256(a,_mm256_loadu_si256(p));
        b=_mm256_xor_si256(b,_mm256_loadu_si256(p+1));
        c=_mm256_xor_si256(c,_mm256_loadu_si256(p+2));
        d=_mm256_xor_si256(d,_mm256_loadu_si256(p+3));
    }
    a=_mm256_xor_si256(_mm256_xor_si256(a,b),_mm256_xor_si256(c,d));
    const __m128i sum=_mm_xor_si128(_mm256_castsi256_si128(a),_mm256_extracti128_si256(a,1));
    return _mm_cvtsi128_si64(sum)^_mm_extract_epi64(sum,1);
}
