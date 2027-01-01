#include <metal_stdlib>
using namespace metal;
#define P constant uint *p [[buffer(0)]]
#define IN(x, n) device const float *x [[buffer(n)]]
#define OUT(x, n) device float *x [[buffer(n)]]
#define ID uint i [[thread_position_in_grid]]
inline float gelu(float x) {
    // Normal CDF approximation, maximum absolute error below 8e-8.
    float t = 1.f / (1.f + 0.2316419f * abs(x));
    float v = t * (0.31938153f + t * (-0.356563782f +
                                      t * (1.781477937f + t * (-1.821255978f + t * 1.330274429f))));
    float tail = 0.39894228f * exp(-0.5f * x * x) * v;
    return x * (x < 0 ? tail : 1.f - tail);
}
kernel void point(P, IN(x, 1), IN(b, 2), OUT(y, 3), ID) {
    uint c = p[0], j = i % c;
    if (p[1] == 2) {
        uint a = i + i / c * c;
        y[i] = (x[a] + b[j]) / (1.f + exp(-x[a + c] - b[j + c]));
    } else {
        float v = x[i] + b[j];
        y[i] = p[1] ? gelu(v) : v;
    }
}
kernel void residual(P, IN(x, 1), IN(y, 2), IN(scale, 3), OUT(z, 4), ID) {
    z[i] = x[i] + y[i] * scale[i % p[0]];
}
kernel void add(P, IN(x, 1), IN(y, 2), OUT(z, 3), ID) { z[i] = x[i] + y[i]; }
kernel void frequency(P, IN(x, 1), IN(e, 2), OUT(y, 3), ID) {
    y[i] = x[i] + 2.f * e[i / (p[0] * 48) * 48 + i % 48];
}
// Gather [frequency, time, channel] patches in the order of the packed weights.
kernel void patches(P, IN(x, 1), OUT(y, 2), ID) {
    uint f = p[0], t = p[1], c = p[2], h = p[3], w = p[4], s = p[5], d = p[6];
    uint a = i / c, r = a / (w * h), nt = (t + (w == 8 ? 3 : 0)) / (w == 8 ? 4 : 1);
    int u = int(r / nt * (h == 8 ? s : 1) + (a / w) % h) - int(h == 8 ? 2 : h / 2);
    int v = int(r % nt * (w == 8 ? s : 1) + (a % w) * d) - int(w == 8 ? 2 : w / 2 * d);
    y[i] = uint(u) < f && uint(v) < t ? x[(u * t + v) * c + i % c] : 0.f;
}
kernel void upsample(P, IN(x, 1), IN(b, 2), OUT(y, 3), ID) {
    uint step = p[0], size = p[1], c = p[2], row = i / c, j = row / step + 2,
         offset = (j % 4) * c + i % c;
    int a = int(j / 4);
    float v = b[i % c];
    if (a < size)
        v += x[(a * step + row % step) * 8 * c + offset];
    if (a > 0)
        v += x[((a - 1) * step + row % step) * 8 * c + offset + 4 * c];
    y[i] = p[3] ? gelu(v) : v;
}
// Parallel partial sums keep the time branch's single large group distributed.
kernel void moments(P, IN(x, 1), OUT(out, 2), ID, uint lane [[thread_index_in_simdgroup]]) {
    uint part = i / 32, g = part / p[1], n = p[0];
    float2 s = 0;
    for (uint a = (part % p[1]) * 32 + lane; a < n; a += 32 * p[1]) {
        float v = x[g * n + a];
        s += float2(v, v * v);
    }
    s = simd_sum(s);
    if (!lane) {
        out[part * 2] = s.x;
        out[part * 2 + 1] = s.y;
    }
}
kernel void stats(P, IN(x, 1), OUT(out, 2), ID, uint lane [[thread_index_in_simdgroup]]) {
    uint g = i / 32;
    float2 s = 0;
    for (uint j = lane; j < p[1]; j += 32)
        s += float2(x[(g * p[1] + j) * 2], x[(g * p[1] + j) * 2 + 1]);
    s = simd_sum(s) / float(p[0]);
    if (!lane) {
        out[2 * g] = s.x;
        out[2 * g + 1] = rsqrt(max(s.y - s.x * s.x, 0.f) + 1e-5f);
    }
}
kernel void norm(P, IN(x, 1), IN(w, 2), IN(b, 3), IN(stats, 4), OUT(out, 5), ID) {
    uint j = i % p[0], a = i / p[1] * 2;
    float v = (x[i] - stats[a]) * stats[a + 1] * w[j] + b[j];
    out[i] = p[2] ? gelu(v) : v;
}
kernel void glu(P, IN(x, 1), OUT(y, 2), ID) {
    uint c = p[0], a = i + i / c * c;
    y[i] = x[a] / (1.f + exp(-x[a + c]));
}
kernel void pack_heads(P, IN(x, 1), OUT(y, 2), ID) {
    uint d = p[0], t = p[1];
    y[i] = x[(i / d % t * 8 + i / (d * t)) * d + i % d];
}
