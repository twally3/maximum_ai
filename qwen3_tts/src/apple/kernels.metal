#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)
// BF16 storage is decoded exactly into float32; there is no quantization or
// FP16 conversion. All activations, reductions, and results remain float32.
struct P { uint u[32]; float f[16]; };
inline float gaussian_erf(float x) {
    float a=abs(x);if(a>=4.5f)return copysign(1.0f,x);
    uint center=uint(a+0.5f);float delta=a-float(center),v=erf_coefficients[center][16];
    for(int n=15;n>=0;n--)v=v*delta+erf_coefficients[center][n];
    return copysign(v,x);
}
inline float exp_minus_one(float x) {
    if(abs(x)>=0.1f)return exp(x)-1;
    return x*(1+x*(0.5f+x*(1.0f/6+x*(1.0f/24+x*(1.0f/120+x*(1.0f/720+x/5040))))));
}
inline float weight_at(device const uchar *w,uint i,uint type) {
    if (type==1) return as_type<float>(uint(((device const ushort*)w)[i])<<16);
    if (type==2) return float(as_type<half>(((device const ushort*)w)[i]));
    return ((device const float*)w)[i];
}
kernel void cast_weight(device const uchar *w[[buffer(0)]],device float *out[[buffer(1)]],constant P &p[[buffer(8)]],uint i[[thread_position_in_grid]]) {
    if(i<p.u[0]) out[i]=weight_at(w,i,p.u[1]);
}
kernel void gemv(device const float *x[[buffer(0)]],device const uchar *w[[buffer(1)]],device float *y[[buffer(2)]],constant P &p[[buffer(8)]],uint2 t[[thread_position_in_grid]],uint lane[[thread_index_in_simdgroup]],uint lanes[[threads_per_simdgroup]]) {
    uint row=t.y, n=p.u[1], k=p.u[2];
    if(row>=p.u[0]*n) return;
    // Adjacent SIMD groups consume the same weight row for different inputs.
    // This shares weight traffic through GPU caches for small inference batches.
    uint out=row/p.u[0], batch=row%p.u[0];
    float sum=0;
    if(k%4==0) {
        float4 accum=0;
        for(uint j=lane*4;j<k;j+=lanes*4) {
            float4 a=((device const float4*)x)[(batch*k+j)/4],b;
            uint index=(out*k+j)/4;
            if(p.u[3]==1)b=as_type<float4>(uint4(((device const ushort4*)w)[index])<<16);
            else if(p.u[3]==2)b=float4(((device const half4*)w)[index]);
            else b=((device const float4*)w)[index];
            accum+=a*b;
        }
        sum=((accum.x+accum.y)+accum.z)+accum.w;
    } else {for(uint j=lane;j<k;j+=lanes) sum+=x[batch*k+j]*weight_at(w,out*k+j,p.u[3]);}
    sum=simd_sum(sum);
    if(lane==0) y[batch*n+out]=sum;
}
// One BF16 weight row per SIMD group for single-token inference.
// The caller checks that the row spans a whole number of unrolled steps.
kernel void gemv_bf16(device const float4 *x[[buffer(0)]],
                      device const ushort4 *w[[buffer(1)]],
                      device float *y[[buffer(2)]],
                      constant P &p[[buffer(8)]],
                      uint2 t[[thread_position_in_grid]],
                      uint lane[[thread_index_in_simdgroup]],
                      uint lanes[[threads_per_simdgroup]]) {
    uint row=t.y, width=p.u[2]/4;
    if(row>=p.u[1])return;
    float4 accum=0;
    for(uint j=lane;j<width;j+=4*lanes) {
        #pragma unroll
        for(uint i=0;i<4;i++) {
            uint index=j+i*lanes;
            float4 b=as_type<float4>(uint4(w[row*width+index])<<16);
            accum+=x[index]*b;
        }
    }
    float sum=simd_sum(((accum.x+accum.y)+accum.z)+accum.w);
    if(lane==0)y[row]=sum;
}
kernel void binary(device const float *a[[buffer(0)]],device const float *b[[buffer(1)]],device float *out[[buffer(2)]],constant P &p[[buffer(8)]],uint i[[thread_position_in_grid]]) {
    if(i>=p.u[0])return;
    float x=a[i],y=b[i%p.u[1]];
    out[i]=p.u[2]==0 ? x+y : (p.u[2]==1 ? x*y : x-y);
}
kernel void channel_scale(device const float *a[[buffer(0)]],device const uchar *w[[buffer(1)]],device float *out[[buffer(2)]],constant P &p[[buffer(8)]],uint i[[thread_position_in_grid]]) {
    if(i<p.u[0])out[i]=a[i]*weight_at(w,i%p.u[1],p.u[2]);
}
kernel void bias_add(device float *a[[buffer(0)]],device const uchar *w[[buffer(1)]],constant P &p[[buffer(8)]],uint i[[thread_position_in_grid]]) {
    if(i<p.u[0])a[i]+=weight_at(w,i%p.u[1],p.u[2]);
}
kernel void unary(device const float *a[[buffer(0)]],device float *out[[buffer(1)]],constant P &p[[buffer(8)]],uint i[[thread_position_in_grid]]) {
    if(i>=p.u[0])return;
    float x=a[i];
    switch(p.u[1]) {
      case 0:x=x/(1+exp(-x));break;
      case 1:x=x*(0.5f*(1+gaussian_erf(x*M_SQRT1_2_F)));break;
      case 2:x=max(x,0.0f);break;
      case 3:x=x<0 ? exp_minus_one(x) : x;break;
      case 4:x=tanh(x);break;
      case 5:x=1/(1+exp(-x));break;
      case 6:x=clamp(x,-1.0f,1.0f);break;
    }
    out[i]=x;
}
kernel void copy_values(device const uint *a[[buffer(0)]],device uint *b[[buffer(1)]],constant P &p[[buffer(8)]],uint i[[thread_position_in_grid]]) {
    if(i<p.u[0])b[p.u[2]+i]=a[p.u[1]+i];
}
kernel void fill_zero(device float *a[[buffer(0)]],constant P &p[[buffer(8)]],uint i[[thread_position_in_grid]]) {
    if(i<p.u[0])a[i]=0;
}
kernel void normalize(device const float *x[[buffer(0)]],device const uchar *w[[buffer(1)]],device const uchar *bias[[buffer(2)]],device float *y[[buffer(3)]],constant P &p[[buffer(8)]],uint2 t[[thread_position_in_grid]],uint lane[[thread_index_in_simdgroup]],uint lanes[[threads_per_simdgroup]]) {
    uint row=t.y,cols=p.u[1];if(row>=p.u[0])return;
    float mean=0;
    if(p.u[4]) {for(uint i=lane;i<cols;i+=lanes)mean+=x[row*cols+i];mean=simd_sum(mean)/cols;}
    float sum=0;for(uint i=lane;i<cols;i+=lanes){float v=x[row*cols+i]-mean;sum+=v*v;}
    float inv=1.0f/sqrt(simd_sum(sum)/cols+p.f[0]);
    for(uint i=lane;i<cols;i+=lanes) {
        float v=x[row*cols+i];
        y[row*cols+i]=p.u[4] ? (v-mean)*inv*weight_at(w,i,p.u[2])+weight_at(bias,i,p.u[3]) : v*(inv*weight_at(w,i,p.u[2]));
    }
}
kernel void rotary(device const float *x[[buffer(0)]],device const float *angles[[buffer(1)]],device float *y[[buffer(2)]],constant P &p[[buffer(8)]],uint i[[thread_position_in_grid]]) {
    if(i>=p.u[0])return;uint dim=p.u[2],split=dim/2,part=i%dim,index=part%split,t=i/p.u[1];
    uint base=i-part;float a=x[base+index],b=x[base+index+split];
    float s=angles[(t*split+index)*2],c=angles[(t*split+index)*2+1];
    y[i]=part<split ? a*c-b*s : b*c+a*s;
}
kernel void attention_scores(device const float *q[[buffer(0)]],device const float *k[[buffer(1)]],device float *scores[[buffer(2)]],constant P &p[[buffer(8)]],uint3 t[[thread_position_in_grid]],uint lane[[thread_index_in_simdgroup]],uint lanes[[threads_per_simdgroup]]) {
    uint len=p.u[4],qh=t.z,token=qh/p.u[1],head=qh%p.u[1],dim=p.u[3];
    // Reuse each query load across four adjacent keys. Each component
    // follows the same lane reduction as an individual dot product.
    uint s=t.y*4;
    if(qh>=p.u[0]*p.u[1]||s>=len)return;
    uint end=p.u[5]+token+1,start=p.u[6] && end>p.u[6] ? end-p.u[6] : 0;
    uint kv=head/(p.u[1]/p.u[2]);
    if(s>=start && s+4<=end) {
        float4 sum=0;
        for(uint d=lane;d<dim;d+=lanes) {
            uint base=(s*p.u[2]+kv)*dim+d, stride=p.u[2]*dim;
            sum+=q[qh*dim+d]*float4(k[base],k[base+stride],k[base+2*stride],k[base+3*stride]);
        }
        sum=simd_sum(sum)/sqrt(float(dim));
        if(lane==0) for(uint i=0;i<4;i++) scores[qh*len+s+i]=sum[i];
        return;
    }
    // The last group or a group straddling the causal/window mask.
    for(uint i=s;i<min(s+4,len);i++) {
        if(i<start || i>=end){if(lane==0)scores[qh*len+i]=-INFINITY;continue;}
        float sum=0;
        for(uint d=lane;d<dim;d+=lanes)sum+=q[qh*dim+d]*k[(i*p.u[2]+kv)*dim+d];
        sum=simd_sum(sum);if(lane==0)scores[qh*len+i]=sum/sqrt(float(dim));
    }
}
kernel void attention_softmax(device float *scores[[buffer(0)]],constant P &p[[buffer(8)]],uint2 t[[thread_position_in_grid]],uint lane[[thread_index_in_simdgroup]],uint lanes[[threads_per_simdgroup]]) {
    uint qh=t.y,len=p.u[4];if(qh>=p.u[0]*p.u[1])return;
    float maximum=-INFINITY;for(uint s=lane;s<len;s+=lanes)maximum=max(maximum,scores[qh*len+s]);maximum=simd_max(maximum);
    float sum=0;for(uint s=lane;s<len;s+=lanes){float v=exp(scores[qh*len+s]-maximum);scores[qh*len+s]=v;sum+=v;}sum=simd_sum(sum);
    for(uint s=lane;s<len;s+=lanes)scores[qh*len+s]/=sum;
}
kernel void attention_values(device const float *scores[[buffer(0)]],device const float *v[[buffer(1)]],device float *out[[buffer(2)]],constant P &p[[buffer(8)]],uint2 t[[thread_position_in_grid]]) {
    uint d=t.x,qh=t.y,dim=p.u[3],len=p.u[4],kv=(qh%p.u[1])/(p.u[1]/p.u[2]);if(d>=dim||qh>=p.u[0]*p.u[1])return;
    uint end=p.u[5]+qh/p.u[1]+1,start=p.u[6] && end>p.u[6] ? end-p.u[6] : 0;
    float sum=0;
    // Masked scores are zero. Unroll the valid range in sequence order.
    uint s=start;
    for(;s+8<=end;s+=8) {
        #pragma unroll
        for(uint i=0;i<8;i++)sum+=scores[qh*len+s+i]*v[((s+i)*p.u[2]+kv)*dim+d];
    }
    for(;s<end;s++)sum+=scores[qh*len+s]*v[(s*p.u[2]+kv)*dim+d];
    out[qh*dim+d]=sum;
}
kernel void conv_direct(device const float *x[[buffer(0)]],device const uchar *w[[buffer(1)]],device const uchar *bias[[buffer(2)]],device float *y[[buffer(3)]],constant P &p[[buffer(8)]],uint2 t[[thread_position_in_grid]]) {
    uint o=t.x,time=t.y,input=p.u[4],taps=p.u[5];if(o>=p.u[1]||time>=p.u[0])return;
    uint group=o/(p.u[1]/p.u[9]);bool depthwise=p.u[9]==p.u[3]&&input==1&&p.u[1]==p.u[3];float b=p.u[12]?weight_at(bias,o,p.u[11]):0,sum=depthwise?b:0;
    for(uint c=0;c<input;c++)for(uint k=0;k<taps;k++) {
        int s=int(time*p.u[6]+k*p.u[7])-int(p.u[8]);
        if(s>=0&&uint(s)<p.u[2])sum+=x[uint(s)*p.u[3]+group*input+c]*weight_at(w,(o*input+c)*taps+k,p.u[10]);
    }
    y[time*p.u[1]+o]=depthwise?sum:sum+b;
}
kernel void im2col(device const float *x[[buffer(0)]],device float *columns[[buffer(1)]],constant P &p[[buffer(8)]],uint i[[thread_position_in_grid]]) {
    uint width=p.u[4]*p.u[5];if(i>=p.u[15]*width)return;
    uint t=i/width+p.u[14],c=i%width/p.u[5],k=i%p.u[5];int s=int(t*p.u[6]+k*p.u[7])-int(p.u[8]);
    columns[i]=s>=0&&uint(s)<p.u[2]?x[uint(s)*p.u[3]+p.u[13]*p.u[4]+c]:0;
}
kernel void conv_store(device const float *values[[buffer(0)]],device float *out[[buffer(1)]],constant P &p[[buffer(8)]],uint i[[thread_position_in_grid]]) {
    uint width=p.u[1]/p.u[9];if(i>=p.u[15]*width)return;
    out[(i/width+p.u[14])*p.u[1]+p.u[13]*width+i%width]=values[i];
}
kernel void pack_transpose(device const uchar *w[[buffer(0)]],device float *out[[buffer(1)]],constant P &p[[buffer(8)]],uint i[[thread_position_in_grid]]) {
    if(i>=p.u[0])return;uint input=p.u[1],output=p.u[2],taps=p.u[3];
    uint c=i%input,o=(i/input)%output,k=(i/(input*output))%taps,g=i/(input*output*taps);
    out[i]=weight_at(w,((g*input+c)*output+o)*taps+k,p.u[4]);
}
kernel void extract_channels(device const float *x[[buffer(0)]],device float *out[[buffer(1)]],constant P &p[[buffer(8)]],uint i[[thread_position_in_grid]]) {
    if(i<p.u[0]*p.u[1])out[i]=x[(i/p.u[1])*p.u[2]+p.u[3]+i%p.u[1]];
}
kernel void insert_channels(device const float *x[[buffer(0)]],device float *out[[buffer(1)]],constant P &p[[buffer(8)]],uint i[[thread_position_in_grid]]) {
    if(i<p.u[0]*p.u[1])out[(i/p.u[1])*p.u[2]+p.u[3]+i%p.u[1]]=x[((i/p.u[1])%p.u[4])*p.u[1]+i%p.u[1]];
}
kernel void pad_rows(device const float *x[[buffer(0)]],device float *out[[buffer(1)]],constant P &p[[buffer(8)]],uint i[[thread_position_in_grid]]) {
    if(i>=p.u[0]*p.u[1])return;int t=int(i/p.u[1])-int(p.u[3]);
    if(t<0)t=p.u[4]?-t:0;else if(uint(t)>=p.u[2])t=p.u[4]?int(2*p.u[2]-2)-t:int(p.u[2]-1);
    out[i]=x[uint(t)*p.u[1]+i%p.u[1]];
}
kernel void temporal_statistics(device const float *x[[buffer(0)]],device const float *weights[[buffer(1)]],device float *out[[buffer(2)]],constant P &p[[buffer(8)]],uint c[[thread_position_in_grid]]) {
    if(c>=p.u[1])return;float mean=0;for(uint t=0;t<p.u[0];t++)mean+=x[t*p.u[1]+c]*(p.u[2]?weights[t*p.u[1]+c]:1.0f/float(p.u[0]));out[c]=mean;
    if(p.u[3]){float variance=0;for(uint t=0;t<p.u[0];t++){float d=x[t*p.u[1]+c]-mean;variance+=(d*d)*(p.u[2]?weights[t*p.u[1]+c]:1.0f/float(p.u[0]));}out[p.u[1]+c]=sqrt(max(variance,1e-12f));}
}
kernel void temporal_softmax(device const float *x[[buffer(0)]],device float *out[[buffer(1)]],constant P &p[[buffer(8)]],uint c[[thread_position_in_grid]]) {
    if(c>=p.u[1])return;float maximum=-INFINITY;for(uint t=0;t<p.u[0];t++)maximum=max(maximum,x[t*p.u[1]+c]);
    float sum=0;for(uint t=0;t<p.u[0];t++){float v=exp(x[t*p.u[1]+c]-maximum);out[t*p.u[1]+c]=v;sum+=v;}
    for(uint t=0;t<p.u[0];t++)out[t*p.u[1]+c]/=sum;
}
kernel void transpose_store(device const float *x[[buffer(0)]],device float *out[[buffer(1)]],constant P &p[[buffer(8)]],uint i[[thread_position_in_grid]]) {
    if(i>=p.u[0]*p.u[1])return;uint t=i/p.u[1],c=i%p.u[1];int s=int(t*p.u[4]+p.u[5])-int(p.u[6]);
    if(s>=0&&uint(s)<p.u[2])out[uint(s)*p.u[3]+p.u[7]+c]+=x[i];
}
kernel void snake_beta(device const float *x[[buffer(0)]],device const uchar *alpha[[buffer(1)]],device const uchar *beta[[buffer(2)]],device float *out[[buffer(3)]],constant P &p[[buffer(8)]],uint i[[thread_position_in_grid]]) {
    if(i>=p.u[0])return;uint c=i%p.u[1];float s=sin(x[i]*exp(weight_at(alpha,c,p.u[2])));out[i]=x[i]+s*s/(exp(weight_at(beta,c,p.u[3]))+1e-9f);
}
kernel void codebook_norms(device const float *table[[buffer(0)]],device float *out[[buffer(1)]],constant P &p[[buffer(8)]],uint i[[thread_position_in_grid]]) {
    if(i>=p.u[1])return;float sum=0;for(uint c=0;c<p.u[2];c++){float v=table[i*p.u[2]+c];sum+=v*v;}out[i]=sum;
}
kernel void codebook_pick(device const float *dots[[buffer(0)]],device const float *norms[[buffer(1)]],device uint *ids[[buffer(2)]],constant P &p[[buffer(8)]],uint i[[thread_position_in_grid]]) {
    if(i>=p.u[0])return;float best=INFINITY;uint id=0;for(uint j=0;j<p.u[1];j++){float d=norms[j]-2*dots[i*p.u[1]+j];if(d<best){best=d;id=j;}}ids[i*p.u[3]+p.u[4]]=id;
}
kernel void codebook_subtract(device const float *x[[buffer(0)]],device const float *table[[buffer(1)]],device const uint *ids[[buffer(2)]],device float *out[[buffer(3)]],constant P &p[[buffer(8)]],uint i[[thread_position_in_grid]]) {
    if(i<p.u[0]*p.u[2])out[i]=x[i]-table[ids[(i/p.u[2])*p.u[3]+p.u[4]]*p.u[2]+i%p.u[2]];
}
kernel void codebook_gather(device const float *table[[buffer(0)]],device const uint *ids[[buffer(1)]],device float *out[[buffer(2)]],constant P &p[[buffer(8)]],uint i[[thread_position_in_grid]]) {
    if(i<p.u[0]*p.u[1])out[i]=table[ids[i/p.u[1]]*p.u[1]+i%p.u[1]];
}
kernel void gather_embedding(device const uchar *w[[buffer(0)]],device const uint *ids[[buffer(1)]],device float *out[[buffer(2)]],constant P &p[[buffer(8)]],uint i[[thread_position_in_grid]]) {
    if(i<p.u[0]*p.u[1])out[i]=weight_at(w,ids[i/p.u[1]]*p.u[1]+i%p.u[1],p.u[2]);
}
