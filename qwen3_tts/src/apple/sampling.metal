// Stable ordering and the CPU sampler's float32 softmax/top-p policy. Metal
// does not expose float64, so the final uniform product and probability
// subtraction use IEEE round-to-nearest binary64 significands in integers.
// This keeps the existing 53-bit random draw instead of reducing its precision.
struct D64 {ulong significand;int exponent;};
inline D64 uniform_product(ulong bits,float total) {
    ulong a=(bits&0xfffffffffffffUL)|0x10000000000000UL;
    uint tb=as_type<uint>(total);ulong b=(tb&0x7fffffU)|0x800000U;
    ulong low=(a&0xffffffffUL)*b,high=(a>>32)*b;
    ulong old=low;low+=(high<<32);high=(high>>32)+ulong(low<old);
    uint length=128-clz(high),shift=length-53;
    ulong sig=(low>>shift)|(high<<(64-shift)),tail=low&((1UL<<shift)-1),mid=1UL<<(shift-1);
    if(tail>mid||(tail==mid&&(sig&1)))sig++;
    int exponent=int((bits>>52)&0x7ff)-1023+int(tb>>23)-127+int(length)-76;
    if(sig==0x20000000000000UL){sig>>=1;exponent++;}
    return {sig,exponent};
}
inline bool subtract_probability(thread D64 &value,float probability) {
    uint bits=as_type<uint>(probability);if((bits&0x7fffffffU)==0)return value.significand==0;
    ulong sig=bits&0x7fffffU;int exponent=int(bits>>23)-127;
    if((bits>>23)==0){exponent=-126;while(sig<0x800000UL){sig<<=1;exponent--;}}else{sig|=0x800000UL;}
    sig<<=29;
    if(value.exponent<exponent||(value.exponent==exponent&&value.significand<=sig))return true;
    uint shift=uint(value.exponent-exponent);ulong b=sig<<3;
    if(shift>=64)b=1;else if(shift)b=(b>>shift)|ulong((b&((1UL<<shift)-1))!=0);
    ulong difference=(value.significand<<3)-b;
    while(difference<0x80000000000000UL){difference<<=1;value.exponent--;}
    sig=difference>>3;uint tail=uint(difference&7);
    if(tail>4||(tail==4&&(sig&1)))sig++;
    if(sig==0x20000000000000UL){sig>>=1;value.exponent++;}
    value.significand=sig;return false;
}
inline uint order_key(float x) {uint b=as_type<uint>(x);return b&0x80000000U?~b:b|0x80000000U;}
kernel void sample_greedy(device const float *logits[[buffer(0)]],device uint *output[[buffer(1)]],constant P &p[[buffer(8)]],uint lane[[thread_index_in_simdgroup]],uint lanes[[threads_per_simdgroup]]) {
    uint key=0,id=0xffffffffU;bool invalid=false;
    for(uint i=lane;i<p.u[0];i+=lanes) {float v=logits[i];if(isnan(v)||v==INFINITY)invalid=true;if(!isfinite(v))continue;uint k=order_key(v);if(k>key||(k==key&&i<id)){key=k;id=i;}}
    uint best=simd_max(key);id=simd_min(key==best?id:0xffffffffU);invalid=simd_any(invalid);
    if(lane==0)output[p.u[1]]=invalid?0xffffffffU:id;
}
kernel void sample_sort(device const float *logits[[buffer(0)]],device float *sorted[[buffer(1)]],device uint *ranked[[buffer(2)]],constant P &p[[buffer(8)]],uint tid[[thread_index_in_threadgroup]]) {
    threadgroup uint keys[4096],ids[4096];uint capacity=p.u[8];
    for(uint i=tid;i<capacity;i+=256){bool valid=i<p.u[0]&&isfinite(logits[i]);keys[i]=valid?order_key(logits[i]):0;ids[i]=i;}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint k=2;k<=capacity;k<<=1)for(uint j=k>>1;j;j>>=1) {
        for(uint i=tid;i<capacity;i+=256) {uint other=i^j;if(other>i){uint a=keys[i],b=keys[other],ai=ids[i],bi=ids[other];bool greater=b>a||(b==a&&bi<ai);bool less=a>b||(a==b&&ai<bi);if((i&k)?less:greater){keys[i]=b;keys[other]=a;ids[i]=bi;ids[other]=ai;}}}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(uint i=tid;i<p.u[0];i+=256){ranked[i]=ids[i];sorted[i]=keys[i]?logits[ids[i]]:-INFINITY;}
}
kernel void sample_rank(device const float *logits[[buffer(0)]],device float *sorted[[buffer(1)]],device uint *ids[[buffer(2)]],constant P &p[[buffer(8)]],uint i[[thread_position_in_grid]]) {
    if(i>=p.u[0]||!isfinite(logits[i]))return;uint rank=0,key=order_key(logits[i]);
    for(uint j=0;j<p.u[0];j++)if(isfinite(logits[j])) {uint k=order_key(logits[j]);rank+=uint(k>key||(k==key&&j<i));}
    sorted[rank]=logits[i];ids[rank]=i;
}
kernel void sample_choose(device const float *logits[[buffer(0)]],device const float *sorted[[buffer(1)]],device const uint *ranked[[buffer(2)]],device float *probabilities[[buffer(3)]],device uint *output[[buffer(4)]],constant P &p[[buffer(8)]],uint lane[[thread_index_in_simdgroup]],uint lanes[[threads_per_simdgroup]]) {
    // Validate the vocabulary in parallel. Keep the probability sums in
    // rank order on lane zero so the random draw is unchanged.
    uint count=0;bool invalid=false;
    for(uint i=lane;i<p.u[0];i+=lanes) {
        float v=logits[i];
        invalid=invalid||isnan(v)||v==INFINITY;
        count+=uint(isfinite(v));
    }
    count=simd_sum(count);invalid=simd_any(invalid);
    if(lane!=0)return;
    if(invalid||count==0){output[p.u[3]]=0xffffffffU;return;}
    if(!p.u[2]){output[p.u[3]]=ranked[0];return;}
    if(p.u[1]&&count>p.u[1]) {float threshold=sorted[p.u[1]-1];uint retain=p.u[1];while(retain<count&&sorted[retain]>=threshold)retain++;count=retain;}
    float maximum=sorted[0]/p.f[0],sum=0;
    for(uint i=0;i<count;i++){float v=exp(sorted[i]/p.f[0]-maximum);probabilities[i]=v;sum+=v;}
    for(uint i=0;i<count;i++)probabilities[i]/=sum;
    if(p.f[1]<1){float low=0;for(uint i=count-1;i>0;i--){if(low+probabilities[i]<=1-p.f[1]){low+=probabilities[i];count=i;}else break;}}
    float total=0;for(uint i=0;i<count;i++)total+=probabilities[i];
    ulong uniform_bits=ulong(p.u[16])|(ulong(p.u[17])<<32);
    if(uniform_bits==0){output[p.u[3]]=ranked[0];return;}
    D64 target=uniform_product(uniform_bits,total);
    for(uint i=0;i<count;i++)if(subtract_probability(target,probabilities[i])){output[p.u[3]]=ranked[i];return;}
    output[p.u[3]]=ranked[count-1];
}
kernel void gather_weight(device const uchar *w[[buffer(0)]],device const uint *ids[[buffer(1)]],device float *out[[buffer(2)]],constant P &p[[buffer(8)]],uint i[[thread_position_in_grid]]) {
    if(i>=p.u[0])return;uint id=ids[p.u[1]];out[i]=id<p.u[3]?weight_at(w,id*p.u[0]+i,p.u[2]):NAN;
}
