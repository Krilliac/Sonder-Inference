// Shared pure tile operations. Keep the SI block order and the exact two
// VHADDPS levels *before* adding the low and high halves.
#include "wave15k_head.h"
#include "wave15k_math.h"
#include <immintrin.h>
#include <string.h>
#include <math.h>
#define KINLINE static __forceinline
_Static_assert(sizeof(W15KWeight)==34 && sizeof(W15KAct)==36, "Q8 layout");

KINLINE float half_at(const unsigned char *p) {
    uint16_t h;
    memcpy(&h,p,2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h)));
}
KINLINE float scale_at(const unsigned char *p) {
    float d;
    memcpy(&d,p,4);
    return d;
}
KINLINE __m256i codes(const unsigned char *p) {
    return _mm256_loadu_si256((const __m256i *)p);
}
KINLINE __m256 step(__m256 a, __m256i w, float dw, __m256i x, float dx) {
    // |w| <= 128, |x| <= 127. Even a pair of worst-case products fits i16.
    const __m256i pairs=_mm256_maddubs_epi16(_mm256_abs_epi8(w),_mm256_sign_epi8(x,w));
    const __m256i dot=_mm256_madd_epi16(pairs,_mm256_set1_epi32(w15k_math.ones));
    return _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot),_mm256_set1_ps(dw*dx),a);
}
KINLINE __m128 fold4(__m256 a, __m256 b, __m256 c, __m256 d) {
    const __m256 t=_mm256_hadd_ps(_mm256_hadd_ps(a,b),_mm256_hadd_ps(c,d));
    return _mm_add_ps(_mm256_castps256_ps128(t),_mm256_extractf128_ps(t,1));
}
KINLINE __m256 dot1(const unsigned char *w,const unsigned char *x,int blocks) {
    __m256 a=_mm256_setzero_ps(),b=a,c=a,d=a,e=a,f=a,g=a,h=a;
    const size_t stride=(size_t)blocks*34;
    for(int j=0;j<blocks;++j,w+=34,x+=36) {
        const __m256i v=codes(x+4);
        const float dx=scale_at(x);
#define KONE(A,R) A=step(A,codes(w+(R)*stride+2),half_at(w+(R)*stride),v,dx)
        KONE(a,0); KONE(b,1); KONE(c,2); KONE(d,3);
        KONE(e,4); KONE(f,5); KONE(g,6); KONE(h,7);
#undef KONE
    }
    return _mm256_set_m128(fold4(e,f,g,h),fold4(a,b,c,d));
}

// A single weight row across B independent accumulators avoids 2x4 spills
// on MSVC. Fold across the batch, then transpose two 4-token groups.
KINLINE void dot_many(int B,const unsigned char *w,const unsigned char *x,
                      int blocks,__m256 z[4]) {
    const size_t xs=(size_t)blocks*36;
    __m128 rows[8];
    for(int i=0;i<8;++i) {
        const unsigned char *v=x;
        __m256 a0=_mm256_setzero_ps(),a1=a0,a2=a0,a3=a0;
        for(int j=0;j<blocks;++j,w+=34,v+=36) {
            const __m256i u=codes(w+2);
            const float du=half_at(w);
#define KROW(N) a##N=step(a##N,u,du,codes(v+(N)*xs+4),scale_at(v+(N)*xs))
            KROW(0); KROW(1);
            if(B>=3) KROW(2);
            if(B==4) KROW(3);
#undef KROW
        }
        rows[i]=fold4(a0,a1,a2,a3);
    }
    _MM_TRANSPOSE4_PS(rows[0],rows[1],rows[2],rows[3]);
    _MM_TRANSPOSE4_PS(rows[4],rows[5],rows[6],rows[7]);
    for(int b=0;b<B;++b) z[b]=_mm256_set_m128(rows[4+b],rows[b]);
}

KINLINE void project8(int B,const unsigned char *w,const unsigned char *x,
                      int blocks,__m256 z[4]) {
    switch(B) {
    case 1: z[0]=dot1(w,x,blocks); break;
    case 2: dot_many(2,w,x,blocks,z); break;
    case 3: dot_many(3,w,x,blocks,z); break;
    default: dot_many(4,w,x,blocks,z); break;
    }
}

KINLINE int better(W15KItem a,W15KItem b) {
    return a.z>b.z || (a.z==b.z && a.id<b.id);
}
KINLINE void offer(W15KResult *h,W15KItem v,int k) {
    if(h->n<k) {
        int i=h->n++;
        while(i && better(h->top[(i-1)/2],v)) {
            h->top[i]=h->top[(i-1)/2]; i=(i-1)/2;
        }
        h->top[i]=v;
    } else if(k && better(v,h->top[0])) {
        int i=0;
        for(int c=1;c<k;c=2*i+1) {
            if(c+1<k && better(h->top[c],h->top[c+1])) ++c;
            if(!better(v,h->top[c])) break;
            h->top[i]=h->top[c]; i=c;
        }
        h->top[i]=v;
    }
}

KINLINE uint64_t mix64(uint64_t u) {
    u=(u^(u>>30))*0xbf58476d1ce4e5b9ULL;
    u=(u^(u>>27))*0x94d049bb133111ebULL;
    return u^(u>>31);
}
// Wave-15I restarts xoshiro256++ for every tile. Only s0 and s3
// participate in its first output, so skip seeding the other two words.
KINLINE __m256i first4(uint64_t seed) {
    const uint64_t step64=0x9e3779b97f4a7c15ULL;
    uint64_t a[4],d[4];
    for(int i=0;i<4;++i) {
        seed+=step64;
        a[i]=mix64(seed);
        d[i]=mix64(seed+12*step64);
    }
    const __m256i v=_mm256_loadu_si256((const __m256i *)a);
    const __m256i u=_mm256_add_epi64(v,_mm256_loadu_si256((const __m256i *)d));
    const __m256i rot=_mm256_or_si256(_mm256_slli_epi64(u,23),_mm256_srli_epi64(u,41));
    return _mm256_srli_epi64(_mm256_add_epi64(v,rot),41);
}
KINLINE __m256 centered_log2(__m256 x) {
    const W15KMath *m=&w15k_math;
    const __m256i bits=_mm256_add_epi32(_mm256_castps_si256(x),_mm256_set1_epi32(m->delta));
    const __m256 e=_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_srli_epi32(bits,23),_mm256_set1_epi32(m->bias)));
    const __m256 f=_mm256_castsi256_ps(_mm256_add_epi32(_mm256_and_si256(bits,
        _mm256_set1_epi32(m->mant)),_mm256_set1_epi32(m->base)));
    const __m256 one=_mm256_set1_ps(m->one);
    const __m256 s=_mm256_div_ps(_mm256_sub_ps(f,one),_mm256_add_ps(f,one));
    const __m256 ss=_mm256_mul_ps(s,s);
    __m256 p=_mm256_fmadd_ps(_mm256_set1_ps(m->c7),ss,_mm256_set1_ps(m->c5));
    p=_mm256_fmadd_ps(p,ss,_mm256_set1_ps(m->c3));
    p=_mm256_fmadd_ps(p,ss,_mm256_set1_ps(m->c1));
    return _mm256_fmadd_ps(p,s,e);
}
KINLINE __m256 perturb(__m256 z,float t,uint64_t seed,int tile,__m256 *log2_noise) {
    seed^=(uint64_t)(tile+1)*0xD2B74407B1CE6E93ULL;
    const __m256i a=first4(seed), b=first4(seed+16*0x9e3779b97f4a7c15ULL);
    const __m256i q=_mm256_blend_epi32(a,_mm256_slli_epi64(b,32),0xaa);
    const __m256 u=_mm256_mul_ps(_mm256_add_ps(_mm256_cvtepi32_ps(q),
        _mm256_set1_ps(w15k_math.half)),_mm256_set1_ps(w15k_math.inv));
    const __m256 e=_mm256_sub_ps(_mm256_setzero_ps(),centered_log2(u));
    const __m256 noise=centered_log2(e);
    *log2_noise=noise;
    return _mm256_fnmadd_ps(_mm256_set1_ps(t*w15k_math.ln2),noise,z);
}
KINLINE int invalid8(__m256 z) {
    const __m256i em=_mm256_set1_epi32(w15k_math.exp);
    return _mm256_movemask_epi8(_mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(z),em),em));
}
KINLINE int beats(__m256 z,float threshold) {
    return _mm256_movemask_ps(_mm256_cmp_ps(z,_mm256_set1_ps(threshold),_CMP_GT_OQ));
}
KINLINE void take_best(W15KItem *best,__m256 z,int first,int init) {
    if(!init && !beats(z,best->z)) return;
    float a[8];
    _mm256_storeu_ps(a,z);
    if(init) { best->z=a[0]; best->id=first; }
    for(int j=0;j<8;++j) if(a[j]>best->z) { best->z=a[j]; best->id=first+j; }
}
// Compare differences before adding noise to an absolute FP32 logit.
// Double arithmetic keeps every positive FP32 temperature (including
// subnormals) effective for equal logits. These caller-owned terms are
// immutable after publication and require no allocation or shared state.
KINLINE int sample_better(float logit,float log2_noise,int id,
                          float best_logit,float best_noise,int best_id,float temperature) {
    const double delta=((double)logit-(double)best_logit)-
        (double)temperature*(double)w15k_math.ln2*
        ((double)log2_noise-(double)best_noise);
    return delta>0 || (delta==0 && id<best_id);
}
KINLINE void take_sample(W15KResult *h,__m256 z,__m256 log2_noise,
                          __m256 shifted,int first,int init,float temperature,
                          unsigned excluded,int has_drafts) {
    float logits[8],noise[8],scores[8];
    _mm256_storeu_ps(logits,z);
    _mm256_storeu_ps(noise,log2_noise);
    _mm256_storeu_ps(scores,shifted);
    for(int j=0;j<8;++j) {
        // A rejection only changes weights at proposal IDs. Keep an
        // independent-of-acceptance draw over their complement in this pass.
        if(has_drafts && !(excluded & (1u<<j))) {
            if(h->outside.id<0 || sample_better(logits[j],noise[j],first+j,
               h->outside_logit,h->outside_log2,h->outside.id,temperature)) {
                h->outside.z=scores[j]; h->outside.id=first+j;
                h->outside_logit=logits[j]; h->outside_log2=noise[j];
            }
        }
        if((init && j==0) || sample_better(logits[j],noise[j],first+j,
            h->sample_logit,h->sample_log2,h->sample.id,temperature)) {
            h->sample.z=scores[j]; h->sample.id=first+j;
            h->sample_logit=logits[j]; h->sample_log2=noise[j];
        }
    }
}
KINLINE double divisor(const W15KPlan *p) {
    return p->temperature>0 ? (double)p->temperature : (double)w15k_math.one;
}
KINLINE int consume8(const W15KPlan *p,int b,W15KResult *h,__m256 z,int tile,int init) {
    const int first=8*tile;
    const W15KRow *r=&p->row[b];
    if(invalid8(z)) return 0;
    const float old=h->greedy.z;
    take_best(&h->greedy,z,first,init);
    unsigned excluded=0;
    if(init) { h->outside.id=-1; h->outside_mass=0.0; }
    if(p->temperature>0) {
        for(int i=0;i<r->count;++i) {
            const unsigned j=(unsigned)(r->id[i]-first);
            if(j<8u) excluded|=1u<<j;
        }
        __m256 log2_noise;
        const __m256 s=perturb(z,p->temperature,r->seed,tile,&log2_noise);
        if(invalid8(s) || invalid8(log2_noise)) return 0;
        take_sample(h,z,log2_noise,s,first,init,p->temperature,excluded,r->count);
    } else {
        h->sample=h->greedy;
        h->sample_logit=h->greedy.z; h->sample_log2=0;
    }
    for(int i=0;i<r->count;++i) {
        const int j=r->id[i]-first;
        if((unsigned)j<8u) {
            h->draft[i]=_mm_cvtss_f32(_mm256_castps256_ps128(
                _mm256_permutevar8x32_ps(z,_mm256_set1_epi32(j))));
            h->mask|=1<<i;
        }
    }
    // Increasing IDs: new ties cannot displace a full heap's worst item.
    const int insert=p->k && (h->n<p->k || beats(z,h->top[0].z));
    if(insert || p->lse) {
        float a[8];
        _mm256_storeu_ps(a,z);
        if(insert) for(int j=0;j<8;++j) {
            W15KItem v={a[j],first+j};
            offer(h,v,p->k);
        }
        if(p->lse) {
            const double t=divisor(p), m=h->greedy.z;
            if(!init && old<m) {
                const double scale=exp(((double)old-m)/t);
                h->mass*=scale;
                h->outside_mass*=scale;
            }
            for(int j=0;j<8;++j) {
                const double v=exp(((double)a[j]-m)/t);
                h->mass+=v;
                if(r->count && p->temperature>0 && !(excluded & (1u<<j))) h->outside_mass+=v;
            }
        }
    }
    return 1;
}
