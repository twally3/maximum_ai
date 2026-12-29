#include <metal_stdlib>
using namespace metal;
struct Params {
    uint n, d, t, f, c, k, left, valid, right, mode, prompt, prompts;
    float scale;
};

kernel void matvec(device const float *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
                   device float *y [[buffer(2)]], constant Params &p [[buffer(3)]],
                   uint2 group [[threadgroup_position_in_grid]],
                   uint lane [[thread_index_in_simdgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]],
                   uint width [[threads_per_simdgroup]]) {
    uint row = group.x * (256 / width) + sg;
    uint frame = group.y;
    if (row >= p.f)
        return;
    float sum = 0;
    if (p.mode == 1) {
        uint blocks = p.d / 32;
        for (uint c = lane; c < p.d; c += width) {
            uint block = c / 32;
            uint off = (row * blocks + block) * 34;
            ushort bits = ushort(w[off]) | (ushort(w[off + 1]) << 8);
            float scale = float(as_type<half>(bits));
            float weight = float(as_type<char>(w[off + 2 + c % 32]));
            sum += x[frame * p.d + c] * weight * scale;
        }
    } else {
        device const float *weights = reinterpret_cast<device const float *>(w);
        for (uint c = lane; c < p.d; c += width)
            sum += x[frame * p.d + c] * weights[row * p.d + c];
    }
    sum = simd_sum(sum);
    if (lane == 0)
        y[frame * p.f + row] = sum;
}

kernel void unary(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                  constant Params &p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n)
        return;
    float a = x[i];
    y[i] = p.mode == 0 ? a / (1.f + exp(-a)) : max(a, 0.f);
}

kernel void bias(device float *x [[buffer(0)]], device const float *b [[buffer(1)]],
                 constant Params &p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < p.n)
        x[i] += b[i % p.d];
}

kernel void residual(device const float *x [[buffer(0)]], device const float *y [[buffer(1)]],
                     device float *z [[buffer(2)]], constant Params &p [[buffer(3)]],
                     uint i [[thread_position_in_grid]]) {
    if (i < p.n)
        z[i] = x[i] + p.scale * y[i];
}

kernel void layernorm(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                      device const float *b [[buffer(2)]], device float *y [[buffer(3)]],
                      constant Params &p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float a[256];
    float s = 0;
    for (uint c = tid; c < p.d; c += 256)
        s += x[row * p.d + c];
    a[tid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 128; r; r >>= 1) {
        if (tid < r)
            a[tid] += a[tid + r];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = a[0] / p.d;
    s = 0;
    for (uint c = tid; c < p.d; c += 256) {
        float v = x[row * p.d + c] - mean;
        s += v * v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    a[tid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 128; r; r >>= 1) {
        if (tid < r)
            a[tid] += a[tid + r];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = rsqrt(a[0] / p.d + 1e-5f);
    for (uint c = tid; c < p.d; c += 256)
        y[row * p.d + c] = (x[row * p.d + c] - mean) * inv * w[c] + b[c];
}

kernel void glu(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                constant Params &p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < p.n) {
        uint t = i / p.d, c = i % p.d;
        y[i] = x[t * 2 * p.d + c] / (1.f + exp(-x[t * 2 * p.d + p.d + c]));
    }
}

kernel void depthwise(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                      device float *y [[buffer(2)]], constant Params &p [[buffer(3)]],
                      uint i [[thread_position_in_grid]]) {
    if (i < p.n) {
        uint t = i / p.d, c = i % p.d;
        float s = 0;
        for (uint k = 0; k < p.k; k++)
            s += x[(t + k) * p.d + c] * w[c * p.k + k];
        y[i] = s;
    }
}

kernel void conv2d(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                   device const float *b [[buffer(2)]], device float *y [[buffer(3)]],
                   constant Params &p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n)
        return;
    uint out_f = p.f / 2 + 1;
    uint c = i % p.d;
    uint f = (i / p.d) % out_f;
    uint t = i / (p.d * out_f);
    float s = b[c];
    for (uint dt = 0; dt < 3; dt++)
        for (uint df = 0; df < 3; df++) {
            int it = int(t * 2 + dt) - 2, iff = int(f * 2 + df) - 2;
            if (it < 0 || iff < 0 || it >= int(p.t) || iff >= int(p.f))
                continue;
            uint base = (uint(it) * p.f + uint(iff)) * p.c;
            if (p.mode == 1)
                s += x[base + c] * w[c * 9 + dt * 3 + df];
            else
                for (uint ic = 0; ic < p.c; ic++)
                    s += x[base + ic] * w[((c * p.c + ic) * 3 + dt) * 3 + df];
        }
    y[i] = s;
}

kernel void flatten(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                    constant Params &p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < p.n) {
        uint f = i % p.f, c = (i / p.f) % p.c, t = i / (p.f * p.c);
        y[i] = x[(t * p.f + f) * p.c + c];
    }
}

kernel void concatenate(device const float *a [[buffer(0)]], device const float *b [[buffer(1)]],
                        device float *y [[buffer(2)]], constant Params &p [[buffer(3)]],
                        uint i [[thread_position_in_grid]]) {
    if (i < p.n)
        y[i] = i < p.left ? a[i] : b[i - p.left];
}

kernel void copy_slice(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                       constant Params &p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < p.n)
        y[i] = x[i + p.left];
}

kernel void scores(device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
                   device const float *pe [[buffer(2)]], device const float *u [[buffer(3)]],
                   device const float *v [[buffer(4)]], device float *y [[buffer(5)]],
                   constant Params &p [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n)
        return;
    uint slot = i % p.f, h = (i / p.f) % 8, t = i / (p.f * 8), j = slot;
    bool allowed;
    if (p.mode == 1)
        allowed = j >= p.left - p.valid;
    else {
        uint chunk = p.right + 1, qc = t / chunk, lc = p.valid / chunk;
        uint first = qc > lc ? (qc - lc) * chunk : 0;
        j = first + slot;
        allowed = j < min((qc + 1) * chunk, p.t);
    }
    if (!allowed) {
        y[i] = -INFINITY;
        return;
    }
    uint pi = p.k + j - p.left - t;
    float s = 0;
    for (uint c = h * 128; c < (h + 1) * 128; c++) {
        float qq = q[t * p.d + c];
        s += (qq + u[c]) * k[j * p.d + c] + (qq + v[c]) * pe[pi * p.d + c];
    }
    y[i] = s * 0.08838834764831844f;
}

kernel void softmax(device float *x [[buffer(0)]], constant Params &p [[buffer(1)]],
                    uint row [[thread_position_in_grid]]) {
    if (row >= p.n)
        return;
    uint n = p.f;
    float m = -INFINITY;
    for (uint i = 0; i < n; i++)
        m = max(m, x[row * n + i]);
    float s = 0;
    for (uint i = 0; i < n; i++) {
        float a = exp(x[row * n + i] - m);
        x[row * n + i] = a;
        s += a;
    }
    for (uint i = 0; i < n; i++)
        x[row * n + i] /= s;
}

kernel void context(device const float *scores [[buffer(0)]], device const float *v [[buffer(1)]],
                    device float *y [[buffer(2)]], constant Params &p [[buffer(3)]],
                    uint i [[thread_position_in_grid]]) {
    if (i < p.n) {
        uint t = i / p.d, c = i % p.d, h = c / 128, first = 0, count = p.f;
        if (p.mode == 0) {
            uint chunk = p.right + 1, qc = t / chunk, lc = p.valid / chunk;
            first = qc > lc ? (qc - lc) * chunk : 0;
            count = min(count, min((qc + 1) * chunk, p.t) - first);
        }
        float s = 0;
        for (uint j = 0; j < count; j++)
            s += scores[(t * 8 + h) * p.f + j] * v[(first + j) * p.d + c];
        y[i] = s;
    }
}

kernel void prompt(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                   constant Params &p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < p.n) {
        uint c = i % (p.d + p.prompts), t = i / (p.d + p.prompts);
        y[i] = c < p.d ? x[t * p.d + c] : float(c == p.d + p.prompt);
    }
}
