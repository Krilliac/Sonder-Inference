// Wave 15K. Compile as C17, /arch:AVX2 /fp:precise /Gy- /GF- /Zc:inline.
// The only intermediate logits are one 8-token tile per active batch row.
#include "wave15k_tile.inl"

KINLINE int finite_f32(float x) {
    return (_mm_cvtsi128_si32(_mm_castps_si128(_mm_set_ss(x))) & w15k_math.exp)!=w15k_math.exp;
}
KINLINE int symmetric(const unsigned char *code) {
    const __m256i x=codes(code);
    // abs(-128) is the only byte with the sign bit still set.
    return !_mm256_movemask_epi8(_mm256_abs_epi8(x));
}
int w15k_expand(const W15KWeight *packed,W15KAct *out,size_t count) {
    if(!packed || !out || count>SIZE_MAX/sizeof(*out)) return 0;
    for(size_t i=0;i<count;++i) {
        const float d=half_at((const unsigned char *)(packed+i));
        if(!finite_f32(d) || !symmetric((const unsigned char *)packed[i].q)) return 0;
        out[i].d=d;
        memcpy(out[i].code,packed[i].q,32);
    }
    return 1;
}
KINLINE int shape(const W15KPlan *p) {
    if(!p || p->vocab<8 || p->vocab%8 || p->blocks<1 || p->batch<1 || p->batch>4 ||
       p->k<0 || p->k>64 || p->k>p->vocab || (unsigned)p->lse>1u ||
       !finite_f32(p->temperature) || p->temperature<0 ||
       (size_t)p->vocab>SIZE_MAX/34/(size_t)p->blocks) return 0;
    for(int b=0;b<p->batch;++b) {
        const W15KRow *r=&p->row[b];
        if((unsigned)r->count>4u) return 0;
        for(int i=0;i<r->count;++i) if((unsigned)r->id[i]>=(unsigned)p->vocab) return 0;
    }
    return 1;
}
int w15k_validate(const W15KPlan *p,const void *weights,size_t nw,const void *acts,size_t nx) {
    if(!shape(p) || !weights || !acts || nw!=(size_t)p->vocab*p->blocks ||
       nx!=(size_t)p->batch*p->blocks) return 0;
    for(size_t i=0;i<nx;++i) {
        const unsigned char *x=(const unsigned char *)acts+i*36;
        if(!finite_f32(scale_at(x)) || !symmetric(x+4)) return 0;
    }
    return 1;
}

int w15k_run(const W15KPlan *p,const void *weights,const void *acts,
             int first_tile,int end_tile,W15KPart *part) {
    if(!shape(p) || !weights || !acts || !part || first_tile<0 ||
       first_tile>end_tile || end_tile>p->vocab/8) return 0;
    if(part->begin==part->end) part->begin=first_tile;
    else if(part->end!=first_tile) return 0;
    part->end=end_tile;
    const size_t stride=(size_t)p->blocks*34*8;
    for(int tile=first_tile;tile<end_tile;++tile) {
        __m256 z[4];
        project8(p->batch,(const unsigned char *)weights+stride*tile,
                 (const unsigned char *)acts,p->blocks,z);
        for(int b=0;b<p->batch;++b)
            if(!consume8(p,b,&part->row[b],z[b],tile,tile==part->begin)) return 0;
    }
    return 1;
}
int w15k_merge(const W15KPlan *p,const W15KPart *parts,int nt,W15KResult *out) {
    if(!shape(p) || !parts || !out || nt<1) return 0;
    int cursor=0;
    for(int t=0;t<nt;++t) {
        if(parts[t].begin!=cursor || parts[t].end<cursor || parts[t].end>p->vocab/8) return 0;
        cursor=parts[t].end;
    }
    if(cursor!=p->vocab/8) return 0;
    for(int b=0;b<p->batch;++b) {
        W15KResult *h=&out[b];
        memset(h,0,sizeof(*h));
        h->outside.id=-1;
        for(int t=0;t<nt;++t) {
            const W15KPart *part=&parts[t];
            if(part->begin==part->end) continue;
            const W15KResult *v=&part->row[b];
            const int count=8*(part->end-part->begin);
            if(v->n!=(count<p->k?count:p->k) || (h->mask & v->mask)) return 0;
            if(!part->begin || better(v->greedy,h->greedy)) h->greedy=v->greedy;
            if(!part->begin || sample_better(v->sample_logit,v->sample_log2,
                                           v->sample.id,h->sample_logit,h->sample_log2,
                                           h->sample.id,p->temperature)) {
                h->sample=v->sample;
                h->sample_logit=v->sample_logit; h->sample_log2=v->sample_log2;
            }
            if(v->outside.id>=0 && (h->outside.id<0 ||
                sample_better(v->outside_logit,v->outside_log2,v->outside.id,
                    h->outside_logit,h->outside_log2,h->outside.id,p->temperature))) {
                h->outside=v->outside;
                h->outside_logit=v->outside_logit; h->outside_log2=v->outside_log2;
            }
            for(int i=0;i<v->n;++i) offer(h,v->top[i],p->k);
            for(int i=0;i<p->row[b].count;++i)
                if(v->mask & (1<<i)) h->draft[i]=v->draft[i];
            h->mask|=v->mask;
        }
        if(h->mask!=(1<<p->row[b].count)-1 || h->n!=p->k) return 0;
        h->greedy_slot=-1;
        for(int i=0;i<p->row[b].count;++i) if(p->row[b].id[i]==h->greedy.id) {
            h->greedy_slot=i;
            break;
        }
        for(int i=1;i<h->n;++i) {
            const W15KItem v=h->top[i];
            int j=i;
            while(j && better(v,h->top[j-1])) { h->top[j]=h->top[j-1]; --j; }
            h->top[j]=v;
        }
        if(p->lse) {
            const double temp=divisor(p), m=h->greedy.z;
            for(int t=0;t<nt;++t) if(parts[t].begin!=parts[t].end) {
                const W15KResult *v=&parts[t].row[b];
                const double scale=exp(((double)v->greedy.z-m)/temp);
                h->mass+=v->mass*scale;
                h->outside_mass+=v->outside_mass*scale;
            }
            const double log_mass=log(h->mass);
            h->logsumexp=m/temp+log_mass;
            for(int i=0;i<p->row[b].count;++i)
                h->draft_logprob[i]=((double)h->draft[i]-m)/temp-log_mass;
        }
    }
    return 1;
}
