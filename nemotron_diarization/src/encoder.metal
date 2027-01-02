#include <metal_stdlib>
using namespace metal;

// One SIMD group computes the statistics of a complete row.
kernel void norm512(device const float *x, device float *y,
                    constant float *scale, constant float *bias,
                    uint i [[thread_position_in_grid]]) {
    uint start = (i/32)*512 + i%32;
    float sum = 0;
    for (uint j=start; j<start+512; j+=32) sum += x[j];
    float mean = simd_sum(sum)/512;
    float var = 0;
    for (uint j=start; j<start+512; j+=32) {
        float d = x[j]-mean;
        var += d*d;
    }
    float inv = rsqrt(simd_sum(var)/512 + 1e-5f);
    for (uint j=start; j<start+512; j+=32)
        y[j] = (x[j]-mean)*inv*scale[j%512]+bias[j%512];
}

kernel void residual(device float *x, device const float *branch,
                     constant float *bias, uint i [[thread_position_in_grid]]) {
    x[i] += branch[i] + bias[i%512];
}

// Split the joint projection, rotate half-head pairs and pack heads for MPS.
kernel void pack_qkv(device const float *x, device const float2 *angles,
                     device float *q, device float *k, device float *v,
                     constant uint &rows, uint i [[thread_position_in_grid]]) {
    uint t=i/256, h=(i/32)%8, d=i%32;
    uint src=t*1536+h*64+d, dst=(h*rows+t)*64+d;
    float2 sc=angles[t*32+d];
    q[dst]    = x[src]*sc.y - x[src+32]*sc.x;
    q[dst+32] = x[src]*sc.x + x[src+32]*sc.y;
    k[dst]    = x[src+512]*sc.y - x[src+544]*sc.x;
    k[dst+32] = x[src+512]*sc.x + x[src+544]*sc.y;
    v[dst]    = x[src+1024];
    v[dst+32] = x[src+1056];
}

kernel void normalize_scores(device float *scores, constant uint &rows,
                             uint i [[thread_position_in_grid]]) {
    uint stride=(rows+15)&~15u, lane=i%32;
    device float *row=scores+(i/32)*stride;
    float m=-INFINITY;
    for (uint j=lane; j<rows; j+=32) m=max(m,row[j]);
    m=simd_max(m);
    float sum=0;
    for (uint j=lane; j<rows; j+=32) {
        float value=exp((row[j]-m)*0.125f);
        row[j]=value;
        sum+=value;
    }
    float inv=1.f/simd_sum(sum);
    for (uint j=lane; j<rows; j+=32) row[j]*=inv;
}

kernel void unpack(device const float *x, device float *out, constant uint &rows,
                   uint i [[thread_position_in_grid]]) {
    out[i]=x[(((i/64)%8)*rows+i/512)*64+i%64];
}

// Abramowitz and Stegun 7.1.26, max absolute error in erf below 1.5e-7.
kernel void activate(device float *hidden, device const float *bias,
                     uint i [[thread_position_in_grid]]) {
    float x=hidden[i]+bias[i%2048];
    float a=abs(x)*0.70710678118f;
    float t=1.f/(1.f+0.3275911f*a);
    float p=((((1.061405429f*t-1.453152027f)*t+1.421413741f)*t-0.284496736f)*t+0.254829592f)*t;
    hidden[i]=x*0.5f*(1.f+copysign(1.f-p*exp(-a*a),x));
}
