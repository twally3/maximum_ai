#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
typedef bfloat B;
#define PARAM constant uint *p [[buffer(0)]]
#define IN(x,n) device const B *x [[buffer(n)]]
#define OUT(x,n) device B *x [[buffer(n)]]
#define ID uint i [[thread_position_in_grid]]

kernel void copy_rows(PARAM, IN(a,1), OUT(y,2), ID) {
    if(i<p[0]) y[p[2]+i]=a[p[1]+i];
}
kernel void split3(PARAM,IN(a,1),OUT(q,2),OUT(k,3),OUT(v,4),ID){
    if(i>=p[0])return;
    uint j=i/p[1]*3*p[1]+i%p[1];
    q[i]=a[j];k[i]=a[j+p[1]];v[i]=a[j+2*p[1]];
}
inline float silu(float x) {return x/(1.f+exp(-x));}
kernel void element(PARAM,IN(a,1),IN(b,2),IN(c,3),OUT(y,4),ID){
    if(i>=p[0])return;
    float x=a[i];
    switch(p[1]){
        case 0: x+=float(b[i]);break;
        case 1: x=silu(x);break;
        case 2: x=0.5f*x*(1.f+tanh(clamp(0.7978845608f*x*(1.f+0.044715f*x*x),-10.f,10.f)));break;
        case 3: x=silu(x)*float(b[i]);break;
    }
    y[i]=B(x);
}
// A SIMD group owns one normalization row.
kernel void norm_rows(PARAM,IN(x,1),IN(w,2),IN(b,3),OUT(y,4),
    uint i [[thread_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
    uint row=i/32,d=p[1],mode=p[2],o=row*d;
    if(row>=p[0])return;
    bool centered=mode==1||mode==5;
    float mean=0,ss=0;
    if(centered){
        for(uint j=lane;j<d;j+=32)mean+=float(x[o+j]);
        mean=simd_sum(mean)/d;
    }
    for(uint j=lane;j<d;j+=32){float v=float(x[o+j])-mean;ss+=v*v;}
    float r=rsqrt(max(simd_sum(ss)/d,1.e-30f)+(mode>=4?1.e-5f:1.e-6f));
    for(uint j=lane;j<d;j+=32){
        float v=(float(x[o+j])-mean)*r;
        v*=float(w[p[3]+j]);
        if(centered)v+=float(b[j]);

        y[o+j]=B(v);
    }
}
kernel void rotate_pairs(PARAM,IN(x,1),device const float2 *cs [[buffer(2)]],OUT(y,3),ID){
    if(i>=p[0])return;
    uint h=p[1]/2, j=i%h, base=i/h*2*h;
    uint a=base+(p[3]?2*j:j), b=a+(p[3]?1:h);
    float2 f=cs[i/p[2]*h+j];
    float l=x[a],r=x[b];
    y[a]=B(l*f.x-r*f.y);y[b]=B(l*f.y+r*f.x);
}



// One SIMD group normalizes and rotates a 128-wide Q or K head, preserving
// the BF16 rounding point between RMSNorm and the rotary multiplication.
kernel void norm_rope(PARAM,IN(x,1),IN(w,2),device const float2 *cs [[buffer(3)]],
                      OUT(y,4),uint i [[thread_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
    uint head=i/32;
    if(head>=p[0])return;
    uint o=head*128;
    float a[2],b[2],ss=0;
    for(uint j=0;j<2;j++){
        uint pair=lane+j*32;
        uint l=p[2]?pair*2:pair, r=l+(p[2]?1:64);
        a[j]=x[o+l]; b[j]=x[o+r];
        ss+=a[j]*a[j]+b[j]*b[j];
    }
    float inv=rsqrt(simd_sum(ss)/128.f+1.e-6f);
    for(uint j=0;j<2;j++){
        uint pair=lane+j*32;
        uint l=p[2]?pair*2:pair, r=l+(p[2]?1:64);
        float left=B(a[j]*inv*float(w[l])), right=B(b[j]*inv*float(w[r]));
        float2 f=cs[head/p[1]*64+pair];
        y[o+l]=B(left*f.x-right*f.y);
        y[o+r]=B(left*f.y+right*f.x);
    }
}

// Read gate and value from the two halves of a single projection row.
kernel void packed_swiglu(PARAM,IN(x,1),OUT(y,2),ID) {
    if(i>=p[0])return;
    uint base=i+i/p[1]*p[1];
    y[i]=B(float(x[base])*silu(float(x[base+p[1]])));
}

// H3 rotates only the first three quarters of each attention head.
kernel void partial_rope(PARAM,IN(x,1),device const float2 *cs [[buffer(2)]],OUT(y,3),ID){
    if(i>=p[0])return;
    uint d=p[1],base=i/(d/2)*d,j=i%(d/2),h=d*3/8;
    if(j>=h){
        uint a=base+h+j;
        y[a]=x[a];y[a+d/8]=x[a+d/8];return;
    }
    // A pair of independent video tiles shares the same position table.
    uint pos=i/p[2];
    float2 f=cs[(pos>=p[3]?pos-p[3]:pos)*h+j];
    float a=x[base+j],b=x[base+j+h];
    y[base+j]=B(a*f.x-b*f.y); y[base+j+h]=B(a*f.y+b*f.x);
}
// Index the per-step table without materializing sequence-length modulations.
kernel void modulation(PARAM,IN(x,1),IN(res,2),IN(table,3),device const uint *rows [[buffer(4)]],OUT(y,5),ID){
    if(i>=p[0])return;
    uint d=p[1], col=i%d, j=p[2]+col;
    if(p[3])j+=rows[i/d]*p[3];
    float v=x[i];
    if(p[4]) v=float(res[i])+v*float(table[j]);
    else v=v*(1.f+float(table[j+d]))+float(table[j]);
    y[i]=B(v);
}

// Channels-last im2col in checkpoint [channel,time,y,x] order. The first
// causal frame can omit the two all-zero planes of every 3-D filter.
kernel void voxels(PARAM,IN(x,1),OUT(y,2),ID){
    if(i>=p[0])return;
    int h=p[1],w=p[2],c=p[3],s=p[4],st=p[5],kt=p[6];
    int j=i/(c*kt*9)+p[7],t=j/(h/s)/(w/s)*st+(i/9)%kt-kt+1;
    int a=j/(w/s)%(h/s)*s+i/3%3-(s==1),b=j%(w/s)*s+i%3-(s==1);
    a=min(abs(a),2*h-2-a);b=min(abs(b),2*w-2-b);
    y[i]=t<0?B(0):x[((t*h+a)*w+b)*c+(i/(kt*9))%c];
}
kernel void final_plane(PARAM,IN(x,1),OUT(y,2),ID){
    if(i<p[0])y[i]=x[i/9*27+18+i%9];
}
kernel void group_silu(PARAM,IN(x,1),IN(w,2),IN(b,3),OUT(y,4),
  uint group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){
    uint width=p[0],count=p[1]*width, base=group/32*count*32+group%32*width;
    threadgroup float2 partial[256];
    float2 acc=0;
    for(uint j=lane;j<count;j+=256){
        float v=x[base+j/width*32*width+j%width];
        acc+=float2(v,v*v);
    }
    partial[lane]=acc;
    for(uint size=128;size;size/=2){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(lane<size)partial[lane]+=partial[lane+size];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 stats=partial[0]/float(count);
    float inv=rsqrt(max(stats.y-stats.x*stats.x,0.f)+1e-6f);
    for(uint j=lane;j<count;j+=256){
        uint idx=base+j/width*32*width+j%width,k=idx%(width*32);
        y[idx]=B(silu((float(x[idx])-stats.x)*inv*float(w[k])+float(b[k])));
    }
}

// Per-row L1 drift and reference magnitude. Only the two sums per target
// token need to cross the synchronization point for a cache decision.
kernel void row_drift(PARAM,IN(x,1),IN(ref,2),device float2 *stats [[buffer(3)]],
                      ID,uint lane [[thread_index_in_simdgroup]]){
    uint row=i/32;
    if(row>=p[0])return;
    uint start=(p[1]+row)*p[2];
    float2 sum=0;
    for(uint j=lane;j<p[2];j+=32){
        float a=x[start+j],b=ref[start+j];
        sum+=abs(float2(a-b,b));
    }
    sum=simd_sum(sum);
    if(!lane)stats[row]=sum;
}

// Reapply the previous middle-block residual, taking the difference in
// float to avoid rounding the cached activations a second time.
kernel void reuse_residual(PARAM,IN(x,1),IN(prev,2),IN(out,3),OUT(y,4),ID){
    if(i<p[0])y[i]=B(float(out[i])+(float(x[i])-float(prev[i])));
}

// Transpose a group of heads from [token,head,128] to [head,token,128]
// for SDPA and reverse the transpose when writing the result.
kernel void gather_heads(PARAM, IN(q,1), IN(k,2), IN(v,3), OUT(a,4),OUT(b,5),OUT(c,6),ID){
    if(i>=p[0])return;
    uint head=i/(128*p[1]),row=(i/128)%p[1];
    uint j=row*p[2]+(head+p[3])*128+i%128;
    a[i]=q[j];b[i]=k[j];c[i]=v[j];
}
kernel void scatter_heads(PARAM,IN(x,1),OUT(y,2),ID){
    if(i>=p[0])return;
    uint head=i/(128*p[1]),row=(i/128)%p[1];
    y[row*p[2]+(head+p[3])*128+i%128]=x[i];
}

kernel void widen_rows(PARAM,IN(x,1),device float *y [[buffer(2)]], ID) {
    if(i < p[0])y[i]=float(x[p[1]+i]);
}
kernel void narrow_rows(PARAM,device const float *x [[buffer(1)]],OUT(y,2), ID) {
    if(i < p[0])y[p[1]+i]=B(x[i]);
}

// out is a freshly computed projection. Each thread owns one output element.
kernel void add_lora(PARAM, IN(delta,1), OUT(out,2), ID) {
    if(i<p[0]) out[i]=B(float(out[i])+as_type<float>(p[1])*float(delta[i]));
}
