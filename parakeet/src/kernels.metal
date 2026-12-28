#include <metal_stdlib>
using namespace metal;

// 256 threads per row, two-pass variance, epsilon inside the square root.
kernel void norm(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                 device const float *b [[buffer(2)]], device float *y [[buffer(3)]],
                 constant uint *p [[buffer(4)]], uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    const uint d = p[0]; threadgroup float partial[256]; float s = 0;
    for (uint c = lane; c < d; c += 256) s += x[row*d+c];
    partial[lane] = s; threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint n = 128; n; n >>= 1) { if (lane < n) partial[lane] += partial[lane+n]; threadgroup_barrier(mem_flags::mem_threadgroup); }
    float mean = partial[0] / d; s = 0;
    for (uint c = lane; c < d; c += 256) { float v = x[row*d+c]-mean; s += v*v; }
    threadgroup_barrier(mem_flags::mem_threadgroup); partial[lane] = s; threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint n = 128; n; n >>= 1) { if (lane < n) partial[lane] += partial[lane+n]; threadgroup_barrier(mem_flags::mem_threadgroup); }
    float inv = rsqrt(partial[0]/d + 1e-5f);
    for (uint c = lane; c < d; c += 256) y[row*d+c] = (x[row*d+c]-mean)*inv*w[c]+b[c];
}
kernel void activation(device float *x [[buffer(0)]], device const float *bias [[buffer(1)]],
                       constant uint *p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= p[0]) return;
    float v = x[i] + (p[2] ? bias[i%p[1]] : 0.0f);
    if (p[3] == 1) v = v/(1.0f+exp(-v));
    if (p[3] == 2) v = max(v, 0.0f);
    if (p[3] == 3) v = float(half(v));
    x[i] = v;
}
kernel void residual(device float *x [[buffer(0)]], device const float *y [[buffer(1)]],
                     constant uint *p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < p[0]) x[i] += y[i]*as_type<float>(p[1]);
}
kernel void glu(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                constant uint *p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= p[0]) return; uint d = p[1], r = i/d, c = i%d;
    float v = x[r*2*d+c]/(1.0f+exp(-x[r*2*d+d+c]));
    y[i] = p[2] ? float(half(v)) : v;
}
kernel void depthwise(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                      device const float *bias [[buffer(2)]], device const float *scale [[buffer(3)]],
                      device const float *shift [[buffer(4)]], device float *y [[buffer(5)]],
                      constant uint *p [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    uint d = p[1], t = p[2], width = p[3]; if (i >= p[0]) return;
    uint c = i%d, r = i/d; float v = 0.0f;
    for (uint j = 0; j < width; j++) { int it = int(r+j)-int(width/2); if (it >= 0 && it < int(t)) v += x[it*d+c]*w[c*width+j]; }
    v += p[4] ? bias[c] : 0.0f;
    v = v*scale[c]+shift[c]; y[i] = v/(1.0f+exp(-v));
}
kernel void queries(device const float *qkv [[buffer(0)]], device const float *u [[buffer(1)]],
                    device const float *v [[buffer(2)]], device float *qu [[buffer(3)]], device float *qv [[buffer(4)]],
                    constant uint *p [[buffer(5)]], uint i [[thread_position_in_grid]]) {
    if (i >= p[0]) return; uint d = p[1], r = i/d, c = i%d; float q = qkv[r*3*d+c]; qu[i]=q+u[c]; qv[i]=q+v[c];
}
kernel void relative_softmax(device float *ac [[buffer(0)]], device const float *bd [[buffer(1)]],
                             constant uint *p [[buffer(2)]], uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    uint t=p[0], astride=p[1], bstride=p[2]; float scale=as_type<float>(p[3]); int left=as_type<int>(p[4]), right=as_type<int>(p[5]);
    threadgroup float partial[256]; float maximum=-INFINITY;
    for (uint col=lane; col<t; col+=256) {
        float v=(ac[row*astride+col]+bd[row*bstride+t-1-row+col])*scale;
        if ((left>=0 && int(col)+left<int(row)) || (right>=0 && int(col)>int(row)+right)) v=-INFINITY;
        ac[row*astride+col]=v; maximum=max(maximum,v);
    }
    partial[lane]=maximum; threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint n=128; n; n>>=1) { if(lane<n) partial[lane]=max(partial[lane],partial[lane+n]); threadgroup_barrier(mem_flags::mem_threadgroup); }
    maximum=partial[0]; float sum=0;
    for(uint col=lane; col<t; col+=256) { float v=exp(ac[row*astride+col]-maximum); ac[row*astride+col]=v; sum+=v; }
    threadgroup_barrier(mem_flags::mem_threadgroup); partial[lane]=sum; threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint n=128; n; n>>=1) { if(lane<n) partial[lane]+=partial[lane+n]; threadgroup_barrier(mem_flags::mem_threadgroup); }
    sum=partial[0]; for(uint col=lane; col<t; col+=256) ac[row*astride+col]/=sum;
}
kernel void conv2d(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]], device const float *bias [[buffer(2)]],
                   device float *y [[buffer(3)]], constant uint *p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    uint ot=p[0], of=p[1], t=p[2], f=p[3], ci=p[4], co=p[5], ks=p[6], stride=p[7]; bool dw=p[8], relu=p[9];
    if(i>=ot*of*co) return; uint c=i%co, pos=i/co, a=pos/of, b=pos%of; float v=0.0f;
    for(uint kt=0; kt<ks; kt++) for(uint kf=0; kf<ks; kf++) {
        int it=int(a*stride+kt)-int(ks/2), iff=int(b*stride+kf)-int(ks/2);
        if(it<0 || it>=int(t) || iff<0 || iff>=int(f)) continue;
        if(dw) v+=x[(it*f+iff)*ci+c]*w[(c*ks+kt)*ks+kf];
        else for(uint ic=0; ic<ci; ic++) v+=x[(it*f+iff)*ci+ic]*w[((c*ci+ic)*ks+kt)*ks+kf];
    }
    v+=bias[c]; y[i]=relu?max(v,0.0f):v;
}
kernel void flatten(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                    constant uint *p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if(i>=p[0]) return; uint f=p[1], c=p[2], b=i%f, ch=(i/f)%c, t=i/(f*c); y[i]=x[(t*f+b)*c+ch];
}
