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
        case 4: x+=tanh(clamp(float(c[p[3]+i%p[2]]),-10.f,10.f))*float(b[i]);break;
        case 5: x+=as_type<float>(p[3])*float(b[i]);break;
        case 6: x+=as_type<float>(p[3])*(x-float(b[i]));break;
    }
    y[i]=B(x);
}
// A SIMD group owns one normalization row.
kernel void norm_rows(PARAM,IN(x,1),IN(w,2),IN(b,3),OUT(y,4),
    uint i [[thread_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
    uint row=i/32,d=p[1],mode=p[2],o=row*d;
    if(row>=p[0])return;
    bool centered=mode==1||mode==2;
    float mean=0,ss=0;
    if(centered){
        for(uint j=lane;j<d;j+=32)mean+=float(x[o+j]);
        mean=simd_sum(mean)/d;
    }
    for(uint j=lane;j<d;j+=32){float v=float(x[o+j])-mean;ss+=v*v;}
    float r=rsqrt(max(simd_sum(ss)/d,1.e-30f)+(mode>=4?0.f:1.e-6f));
    for(uint j=lane;j<d;j+=32){
        float v=(float(x[o+j])-mean)*r;
        v*=float(w[p[3]+j])+float(mode==2||mode==3);
        if(mode==1)v+=float(b[j]);
        if(mode==5)v=silu(v);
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



// NHWC image VAE. For the first (only) frame, temporal downsampling
// averages a zero-padded frame and temporal upsampling keeps the last one.
kernel void resample(PARAM,IN(x,1),OUT(y,2),ID){
    if(i>=p[0])return;
    uint c=i%p[2], u=i/p[2]%p[1], v=i/p[2]/p[1];
    uint cin=p[3],ft=p[4];
    if(p[5]==0){
        uint group=cin*4*ft/p[2];
        float sum=0;
        for(uint j=0;j<group;j++){
            uint z=c*group+j;
            if(z/4%ft==ft-1){
                uint src=((v*2+(z/2)%2)*p[1]*2+u*2+z%2)*cin+z/(4*ft);
                sum+=float(x[src]);
            }
        }
        y[i]=B(sum/group);
    }else{
        uint repeats=p[2]*4*ft/cin;
        uint src_c=(((c*ft+ft-1)*2+v%2)*2+u%2)/repeats;
        y[i]=x[(v/2*(p[1]/2)+u/2)*cin+src_c];
    }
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

// Transpose one checkpoint matrix directly into a column range of a combined
// [input, output] buffer. Each 32x32 tile coalesces both reads and writes.
kernel void pack_weight(PARAM, IN(src,1), OUT(dst,2),
                       uint2 tile [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup B block[32][33];
    uint x=tid%32, y=tid/32;
    uint i=tile.x*32, o=tile.y*32;
    for (uint j=y;j<32;j+=8)
        block[j][x]=src[(o+j)*p[0]+i+x];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j=y;j<32;j+=8)
        dst[(i+j)*p[1]+p[2]+o+x]=block[x][j];
}

// Read gate and value from the two halves of a single projection row.
kernel void packed_swiglu(PARAM,IN(x,1),OUT(y,2),ID) {
    if(i>=p[0])return;
    uint base=i+i/p[1]*p[1];
    y[i]=B(silu(float(x[base]))*float(x[base+p[1]]));
}

// One SIMD group handles one head. Write K/V after the cached prefix so
// dense attention doesn't need to concatenate the full target a second time.
kernel void unpack_qkv(PARAM,IN(x,1),IN(qw,2),IN(kw,3),
                       device const float2 *cs [[buffer(4)]],
                       OUT(q,5),OUT(k,6),OUT(v,7),
                       uint i [[thread_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    uint head=i/32;
    if(head>=p[0]) return;
    uint row=head/p[1], off=head*128, d=p[1]*128;
    uint src=p[3]+off+row*2*d, kv=off+p[2]*d;
    float2 qa[2],ka[2];
    // Match norm_rope reduction order. dot() changes BF16 rounding.
    float qs=0,ks=0;
    for(uint j=0;j<2;j++){
        uint l=(lane+j*32)*2;
        qa[j]=float2(x[src+l],x[src+l+1]);
        ka[j]=float2(x[src+d+l],x[src+d+l+1]);
        qs+=qa[j].x*qa[j].x+qa[j].y*qa[j].y;
        ks+=ka[j].x*ka[j].x+ka[j].y*ka[j].y;
        v[kv+l]=x[src+2*d+l];
        v[kv+l+1]=x[src+2*d+l+1];
    }
    float qr=rsqrt(simd_sum(qs)/128.f+1.e-6f);
    float kr=rsqrt(simd_sum(ks)/128.f+1.e-6f);
    for(uint j=0;j<2;j++){
        uint l=(lane+j*32)*2;
        float2 f=cs[row*64+l/2];
        float2 a=float2(bfloat2(qa[j]*qr*float2(qw[l],qw[l+1])));
        float2 b=float2(bfloat2(ka[j]*kr*float2(kw[l],kw[l+1])));
        q[off+l]=B(a.x*f.x-a.y*f.y);
        q[off+l+1]=B(a.x*f.y+a.y*f.x);
        k[kv+l]=B(b.x*f.x-b.y*f.y);
        k[kv+l+1]=B(b.x*f.y+b.y*f.x);
    }
}
