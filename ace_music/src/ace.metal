#include <metal_stdlib>
using namespace metal;
typedef bfloat B;
#define P constant uint *p [[buffer(0)]]
#define IN(x, i) device const B *x [[buffer(i)]]
#define OUT(x, i) device B *x [[buffer(i)]]
#define ID uint id [[thread_position_in_grid]]
#define LANE uint lane [[thread_index_in_simdgroup]]
inline float sigmoid(float x) { return 1.f / (1.f + exp(-x)); }
inline float silu(float x) { return x * sigmoid(x); }

kernel void copy_words(P, IN(x, 1), OUT(y, 2), ID) { y[id + p[1]] = x[id + p[0]]; }
kernel void add(P, OUT(x, 1), IN(y, 2), ID) { x[id] = B(float(x[id]) + float(y[id])); }
kernel void activate(P, OUT(x, 1), IN(up, 2), ID) {
    x[id] = B(silu(float(x[id])) * (p[0] ? float(up[id]) : 1.f));
}

// Official MLX affine groups contain 64 values, least significant bits first.
inline float unpack(device const B *w, device const B *s, device const B *b, uint i, uint bits) {
    if (bits == 16)
        return float(w[i]);
    uint byte = ((device const uchar *)w)[bits == 4 ? i / 2 : i];
    uint v = bits == 4 ? (byte >> ((i & 1) * 4)) & 15 : byte;
    return float(v) * float(s[i / 64]) + float(b[i / 64]);
}
kernel void lookup(P, device const uint *ids [[buffer(1)]], IN(w, 2), OUT(y, 3), IN(s, 4), IN(b, 5), ID) {
    y[id] = B(unpack(w, s, b, min(ids[p[2] + id / p[0]], p[3] - 1) * p[0] + id % p[0], p[1]));
}
#define LINEAR P, IN(x, 1), IN(w, 2), OUT(y, 3), IN(bias, 4), IN(sc, 5), IN(z, 6), ID, LANE
kernel void gemv(LINEAR) {
    uint row = id / 32, k = p[1], base = (row + p[5]) * k;
    x += p[6] * k;
    float sum = 0;
    for (uint i = lane; i < k; i += 32)
        sum += float(x[i]) * unpack(w, sc, z, base + i, p[3]);
    sum = simd_sum(sum);
    if (!lane)
        y[row] = B(sum + (p[4] ? float(bias[row]) : 0.f));
}

// Lane coordinates in Apple's 8x8 SIMD matrix fragments.
inline uint mr(uint l) { return (l / 4 & 4) + (l / 2 & 1) + (l / 4 & 1) * 2; }
inline uint mc(uint l) { return (l / 4 & 2) * 2 + (l & 1) * 2; }
kernel void gemm(LINEAR) {
    uint m = p[0], k = p[1], n = p[2], tile = id / 32, cols = (n + 31) / 32;
    uint r = tile / cols * 32, c = tile % cols * 32, row = mr(lane), col = mc(lane);
    simdgroup_float8x8 acc[4][4];

#pragma clang loop unroll(full)
    for (int i = 0; i < 4; i++)
#pragma clang loop unroll(full)
        for (int j = 0; j < 4; j++)
            acc[i][j].thread_elements().xy = float2(0);
    for (uint d = 0; d < k; d += 8) {
        simdgroup_half8x8 a[4], b[4];

#pragma clang loop unroll(full)
        for (uint j = 0; j < 4; j++) {
            uint ix = (min(m - 1, r + row + j * 8) + p[6]) * k + d + col;
            a[j].thread_elements().xy = half2(*(device const bfloat2 *)(x + ix));
            uint out = min(n - 2, c + col + j * 8);
            if (p[7]) {
                b[j].thread_elements().xy = half2(*(device const bfloat2 *)(w + (d + row) * n + out));
            } else {
                uint wi = (p[5] + out) * k + d + row;
                b[j].thread_elements().xy = half2(unpack(w, sc, z, wi, p[3]), unpack(w, sc, z, wi + k, p[3]));
            }
        }

#pragma clang loop unroll(full)
        for (int i = 0; i < 4; i++)
#pragma clang loop unroll(full)
            for (int j = 0; j < 4; j++)
                simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
    }

#pragma clang loop unroll(full)
    for (uint i = 0; i < 4; i++)
#pragma clang loop unroll(full)
        for (uint j = 0; j < 4; j++) {
            uint t = r + i * 8 + row, h = c + j * 8 + col;
            if (t < m && h < n) {
                float2 v = acc[i][j].thread_elements().xy;
                if (p[4])
                    v += float2(*(device const bfloat2 *)(bias + h));
                *(device bfloat2 *)(y + t * n + h) = bfloat2(v);
            }
        }
}

kernel void rms(P, IN(x, 1), IN(w, 2), OUT(y, 3), ID, LANE) {
    uint k = p[0], base = id / 32 * k;
    float sum = 0;
    for (uint i = lane; i < k; i += 32) {
        float v = float(x[base + i]);
        sum += v * v;
    }
    float factor = rsqrt(simd_sum(sum) / k + 1e-6f);
    for (uint i = lane; i < k; i += 32)
        y[base + i] = B(float(x[base + i]) * factor * (float(w[i]) + p[1]));
}
kernel void rms_token(P, IN(x, 1), IN(w, 2), OUT(y, 3), ID, LANE) {
    const uint k = 2048, base = id / 32 * k;
    float sum = 0;
#pragma clang loop unroll(full)
    for (uint i = lane * 4; i < k; i += 128) {
        float4 v = float4(*(device const bfloat4 *)(x + base + i));
        sum += dot(v, v);
    }
    float factor = rsqrt(simd_sum(sum) / k + 1e-6f);
#pragma clang loop unroll(full)
    for (uint i = lane * 4; i < k; i += 128) {
        float4 v = float4(*(device const bfloat4 *)(x + base + i));
        float4 weight = float4(*(device const bfloat4 *)(w + i));
        *(device bfloat4 *)(y + base + i) = bfloat4(v * factor * (weight + float(p[1])));
    }
}
kernel void inject(P, OUT(x, 1), OUT(write, 2), IN(decay, 3), IN(scale, 4), IN(initial, 5), ID, LANE) {
    uint row = id / 32;
    uint pos = p[1 + row / p[5]] + row % p[5];
    float a = 0, b = 0;
    for (uint j = lane; j < 2048; j += 32) {
        uint i = row * 2048 + j;
        if (p[0])
            write[i] = B(float(write[i]) * float(scale[j]));
        B old = p[0] ? initial[pos * 2048 + j] : x[i];
        x[i] = B(float(old) * float(decay[j]));
        a += float(x[i]) * float(write[i]);
        b += float(write[i]) * float(write[i]);
    }
    float coef = simd_sum(a) / (simd_sum(b) + 1e-6f);
    for (uint j = lane; j < 2048; j += 32) {
        uint i = row * 2048 + j;
        float anchor = float(write[i]);
        x[i] = B(float(B(float(x[i]) - coef * anchor)) + anchor);
    }
}

// Each song keeps its own cache. A SIMD group selects a single binding,
// so retiring a finished song never moves the remaining recurrent states.
#define SONG(s, a, b, c, d) ((s) == 0 ? (a) : (s) == 1 ? (b) : (s) == 2 ? (c) : (d))

// Convolve in scan order. State holds the previous three raw projections.
kernel void causal_conv(P, IN(x, 1), IN(w, 2), OUT(y, 3), OUT(h0, 4), OUT(h1, 5), OUT(h2, 6), OUT(h3, 7),
                        ID) {
    uint stride = p[0] * 6144, song = id / stride;
    device B *prev = SONG(song, h0, h1, h2, h3);
    x += song * stride;
    y += song * stride;
    id %= stride;
    uint t = id / 6144, j = id % 6144;
    float sum = 0;
    for (uint d = 0; d < 4; d++) {
        int u = int(t) + (p[1] ? 3 - int(d) : int(d) - 3);
        float v = 0;
        if (u >= 0 && u < int(p[0]))
            v = float(x[u * 6144 + j]);
        else if (p[2] && u < 0)
            v = float(prev[(u + 3) * 6144 + j]);
        sum += v * float(w[j * 4 + d]);
    }
    // Append the unfiltered block after the three committed columns.
    if (p[4])
        prev[18432 + id] = x[id];
    y[id] = B(silu(float(B(sum))));
}
kernel void history(P, IN(x, 1), OUT(prev, 2), ID) {
    B a = prev[id + 6144], b = prev[id + 12288];
    uint n = p[0];
    prev[id] = n >= 3 ? x[(n - 3) * 6144 + id] : (n == 2 ? b : a);
    prev[id + 6144] = n >= 2 ? x[(n - 2) * 6144 + id] : b;
    prev[id + 12288] = x[(n - 1) * 6144 + id];
}
kernel void gdn_prep(P, IN(qkv, 1), IN(a, 2), IN(b, 3), IN(log_a, 4), IN(dt, 5),
                     device float4 *params [[buffer(6)]], ID, LANE) {
    uint h = id / 32, i = (h / 16) * 6144 + (h % 16) * 128 + lane * 4;
    float4 q = float4(*(device const bfloat4 *)(qkv + i)),
           k = float4(*(device const bfloat4 *)(qkv + i + 2048));
    float nq = rsqrt(simd_sum(dot(q, q)) + 1e-6f) * rsqrt(128.f), nk = rsqrt(simd_sum(dot(k, k)) + 1e-6f);
    if (!lane) {
        float u = float(a[h]) + float(dt[h % 16]);
        float step = max(u, 0.f) + log(1.f + exp(-abs(u)));
        params[h] = float4(nq, nk, exp(-exp(float(log_a[h % 16])) * step), sigmoid(float(b[h])));
    }
}
// One SIMD group owns a row of the 128x128 delta-rule state for the entire scan.
kernel void gdn(P, IN(qkv, 1), device const float4 *params [[buffer(2)]], device float4 *s0 [[buffer(3)]],
                OUT(y, 4), device float4 *s1 [[buffer(5)]], device float4 *s2 [[buffer(6)]],
                device float4 *s3 [[buffer(7)]], ID, LANE) {
    uint song = id / 65536;
    id %= 65536;
    device float4 *state = SONG(song, s0, s1, s2, s3);
    uint accepted = p[5 + song], bank = p[9 + song];
    qkv += song * p[0] * 6144;
    params += song * p[0] * 16;
    y += song * p[0] * 2048;
    uint row = id / 32, head = row / 128;
    float4 s = p[2] ? state[id] : float4(0);
    // Apply the previous accepted prefix before scanning this block.
    // Two banks keep other SIMD groups' reads disjoint from new writes.
    for (uint j = 1; j < accepted; j++) {
        device const float *update = (device const float *)(state + 65536) + (j + 9 * (1 - bank)) * 4112;
        s *= update[4096 + head];
        s += *(device const float4 *)(update + head * 128 + lane * 4) * update[2048 + row];
    }

    for (uint t = 0; t < p[0]; t++) {
        uint pos = p[1] ? p[0] - 1 - t : t, base = pos * 6144 + head * 128 + lane * 4;
        float4 f = params[pos * 16 + head];
        float4 q = float4(*(device const bfloat4 *)(qkv + base)) * f.x;
        float4 k = float4(*(device const bfloat4 *)(qkv + base + 2048)) * f.y;
        s *= f.z;
        float delta = (float(qkv[pos * 6144 + 4096 + row]) - simd_sum(dot(s, k))) * f.w;
        s += k * delta;
        // The anchor always commits, including on a first-token rejection.
        if (p[4] && !t)
            state[id] = s;
        else if (p[4]) {
            device float *update = (device float *)(state + 65536) + (t + 9 * bank) * 4112;
            if (!lane)
                update[2048 + row] = delta;
            if (!(row % 128)) {
                *(device float4 *)(update + head * 128 + lane * 4) = k;
                if (!lane)
                    update[4096 + head] = f.z;
            }
        }
        float v = simd_sum(dot(s, q));
        if (!lane)
            y[pos * 2048 + row] = B(v);
    }
    if (p[3] && !p[4])
        state[id] = s;
}
kernel void gated_norm(P, OUT(x, 1), IN(w, 2), IN(z, 3), ID, LANE) {
    uint i = id * 4;
    float4 v = float4(*(device bfloat4 *)(x + i));
    float inv = rsqrt(simd_sum(dot(v, v)) / 128.f + 1e-6f);

#pragma clang loop unroll(full)
    for (uint j = 0; j < 4; j++)
        x[i + j] = B(v[j] * inv * float(w[(i + j) % 128]) * silu(float(z[i + j])));
}

// Full attention uses 8 query and 2 KV heads. Rotate only the first quarter.
kernel void rope(P, IN(x, 1), IN(w, 2), OUT(y0, 3), OUT(y1, 4), OUT(y2, 5), OUT(y3, 6), ID, LANE) {
    uint h = id / 32, song = h / p[2] / p[1], pos = p[4 + song], src = h * p[0];
    device B *y = SONG(song, y0, y1, y2, y3);
    uint dst = (p[2] == 2 ? (h % (p[2] * p[1]) + pos * p[2]) : h) * 256;
    float sum = 0;
    for (uint j = lane; j < 256; j += 32) {
        float v = float(x[src + j]);
        sum += v * v;
    }
    float inv = rsqrt(simd_sum(sum) / 256.f + 1e-6f);
    float angle = float(h / p[2] % p[1] + pos) * pow(1.e7f, -float(lane) / 32.f);
    float a = float(B(float(x[src + lane]) * inv * (float(w[lane]) + p[3])));
    float b = float(B(float(x[src + lane + 32]) * inv * (float(w[lane + 32]) + p[3])));
    y[dst + lane] = B(a * cos(angle) - b * sin(angle));
    y[dst + lane + 32] = B(a * sin(angle) + b * cos(angle));
    for (uint j = lane + 64; j < 256; j += 32)
        y[dst + j] = B(float(x[src + j]) * inv * (float(w[j]) + p[3]));
}
kernel void attention(P, IN(q, 1), IN(k, 2), IN(v, 3), IN(gate, 4), OUT(y, 5), ID, LANE) {
    uint h = id / 32, base = h * 256 + lane * 4, kv = h % 8 / 4 * 256 + lane * 4;
    uint end = p[1] ? p[0] : h / 8 + 1 + p[2];
    float4 a = float4(0), b = float4(0);
    float4 q1 = float4(*(device const bfloat4 *)(q + base)),
           q2 = float4(*(device const bfloat4 *)(q + base + 128));
    float peak = -INFINITY, total = 0;
    for (uint i = 0; i < end; i++, kv += 512) {
        float4 k1 = float4(*(device const bfloat4 *)(k + kv)),
               k2 = float4(*(device const bfloat4 *)(k + kv + 128));
        float score = simd_sum(dot(q1, k1) + dot(q2, k2)) * (1.44269504f / 16.f);
        float top = max(peak, score), old = exp2(peak - top), weight = exp2(score - top);
        a = a * old + weight * float4(*(device const bfloat4 *)(v + kv));
        b = b * old + weight * float4(*(device const bfloat4 *)(v + kv + 128));
        total = total * old + weight;
        peak = top;
    }

#pragma clang loop unroll(full)
    for (uint j = 0; j < 4; j++) {
        uint g = h * 512 + 256 + lane * 4 + j;
        y[base + j] = B(a[j] / total * (p[3] ? 1.f : sigmoid(float(gate[g]))));
        y[base + 128 + j] = B(b[j] / total * (p[3] ? 1.f : sigmoid(float(gate[g + 128]))));
    }
}
kernel void refine(P, OUT(x, 1), IN(query, 2), IN(k, 3), IN(v, 4), device const float *scale [[buffer(5)]],
                   ID, LANE) {
    uint d = p[0], h = id / 32, head = h % (2048 / d), t = p[1] + h / (2048 / d);
    uint base = head * d + lane, src = t * p[2] + base;
    float a[8] = {0}, peak = -INFINITY, total = 0;
    for (uint i = 0; i < 16; i++) {
        float s = 0;
        for (uint j = 0; j < d / 32; j++)
            s += float(query[src + j * 32]) * float(k[i * 2048 + base + j * 32]);
        s = simd_sum(s) * rsqrt(float(d));
        float top = max(peak, s), old = exp(peak - top), weight = exp(s - top);
        for (uint j = 0; j < d / 32; j++)
            a[j] = a[j] * old + weight * float(v[i * 2048 + base + j * 32]);
        total = total * old + weight;
        peak = top;
    }
    for (uint j = 0; j < d / 32; j++) {
        uint i = t * 2048 + base + j * 32;
        x[i] = B(float(x[i]) + a[j] / total * scale[0]);
    }
}

// Store 32 output channels for each group of eight input features in
// fragment order, so every SIMD load accesses a contiguous 128 bytes.
kernel void pack(P, IN(w, 1), IN(sc, 2), IN(z, 3), device half2 *out [[buffer(4)]], ID, LANE) {
    uint k = p[0], n = p[1], d = (id / 128) % (k / 8) * 8 + mr(lane),
         c = (id / (k * 16)) * 32 + (id / 32 % 4) * 8 + mc(lane);
    if (p[3])
        out[id] = half2(*(device const bfloat2 *)(w + d * n + c));
    else
        out[id] = half2(unpack(w, sc, z, c * k + d, p[2]), unpack(w, sc, z, (c + 1) * k + d, p[2]));
}
template <int Rows, bool Split>
inline void packed_product(constant uint *p, device const B *x, device const half2 *w, device B *y,
                           device const B *bias, uint id, uint lane) {
    uint m = p[0], k = p[1], n = p[2], parts = Split ? p[3] : 1, tile = id / 32 / parts,
         part = id / 32 % parts;
    uint start = part * (k / parts), end = start + k / parts;
    if (Split) {
        uint blocks = (m + 31) / 32;
        tile = tile % blocks * (n / 32) + tile / blocks;
    }
    w += start * 16;
    uint r = tile / (n / 32) * (Rows * 8) + mr(lane), c = tile % (n / 32) * 32, col = mc(lane);
    uint row[Rows];

#pragma clang loop unroll(full)
    for (uint i = 0; i < Rows; i++)
        row[i] = (min(m - 1, r + i * 8) + p[6]) * k + col;
    w += c * k / 2 + lane;
    simdgroup_float8x8 acc[Rows][4];

#pragma clang loop unroll(full)
    for (int i = 0; i < Rows; i++)
#pragma clang loop unroll(full)
        for (int j = 0; j < 4; j++)
            acc[i][j].thread_elements().xy = float2(0);
    for (uint d = start; d < end; d += 8, w += 128) {
        simdgroup_half8x8 a[Rows], b[4];

#pragma clang loop unroll(full)
        for (uint j = 0; j < 4; j++) {
            if (j < Rows)
                a[j].thread_elements().xy = half2(*(device const bfloat2 *)(x + row[j] + d));
            b[j].thread_elements().xy = w[j * 32];
        }

#pragma clang loop unroll(full)
        for (int i = 0; i < Rows; i++)
#pragma clang loop unroll(full)
            for (int j = 0; j < 4; j++)
                simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
    }

#pragma clang loop unroll(full)
    for (uint i = 0; i < Rows; i++)
#pragma clang loop unroll(full)
        for (uint j = 0; j < 4; j++) {
            uint t = r + i * 8, h = c + j * 8 + col;
            if (t < m) {
                float2 v = acc[i][j].thread_elements().xy;
                if (p[4])
                    v += float2(*(device const bfloat2 *)(bias + h));
                if (Split)
                    *(device float2 *)((device float *)y + (part * m + t) * n + h) = v;
                else
                    *(device bfloat2 *)(y + t * n + h) = bfloat2(v);
            }
        }
}

kernel void split_mm(P, IN(x, 1), device const half2 *w [[buffer(2)]], OUT(y, 3), IN(bias, 4), ID, LANE) {
    packed_product<4, true>(p, x, w, y, bias, id, lane);
}
kernel void packed_mm(P, IN(x, 1), device const half2 *w [[buffer(2)]], OUT(y, 3), IN(bias, 4), ID, LANE) {
    packed_product<4, false>(p, x, w, y, bias, id, lane);
}
kernel void packed_short(P, IN(x, 1), device const half2 *w [[buffer(2)]], OUT(y, 3), IN(bias, 4), ID, LANE) {
    packed_product<2, false>(p, x, w, y, bias, id, lane);
}

kernel void conditioning(P, IN(target, 1), IN(src, 2), IN(mask, 3), IN(time, 4), OUT(x, 5), ID) {
    uint i = id / 2048, j = id % 2048;
    uint mark = i % 5 == 0 ? i / 5 + 1 : 0;
    x[i * 8192 + j] = target[id];
    x[i * 8192 + 2048 + j] = src[id];
    x[i * 8192 + 4096 + j] = mask[(i < p[0] ? 2048 : 0) + j];
    x[i * 8192 + 6144 + j] = time[mark * 2048 + j];
}

// Spectral decoder. Feature maps are NHWC with stereo folded into batch
// after the shared pre-split block. The convolution weights are OHWI.
#define H(x, i) device const half *x [[buffer(i)]]
#define Y(x, i) device half *x [[buffer(i)]]
kernel void narrow(P, device const float *x [[buffer(1)]], Y(y, 2), ID) { y[id] = half(x[id]); }
kernel void pack_conv(P, device const float *x [[buffer(1)]], device half2 *w [[buffer(2)]], ID, LANE) {
    uint k = p[0], d = id / 128 % (k / 8) * 8 + mr(lane),
         c = id / (k * 16) * 32 + (id / 32 % 4) * 8 + mc(lane);
    w[id] = half2(x[c * k + d], x[(c + 1) * k + d]);
}
kernel void snake(P, H(x, 1), H(a, 2), H(b, 3), Y(y, 4), ID) {
    uint j = (id / p[0]) % p[1];
    float v = float(x[id]), s = sin(v * float(a[j]));
    y[id] = half(v + s * s * float(b[j]));
}
kernel void layout_audio(P, H(x, 1), Y(y, 2), ID) {
    if (!p[0])
        y[id] = x[id / 8192 * 8192 + (id % 1024) * 8 + id / 1024 % 8];
    else
        y[id] = x[(id / 1024 % p[0]) * 2048 + (id / 1024 / p[0]) * 1024 + id % 1024];
}
kernel void conv(P, H(x, 1), device const half2 *w [[buffer(2)]], H(bias, 3), Y(y, 4), H(skip, 5), ID, LANE) {
    uint time = p[0], freq = p[1], cin = p[2], cout = p[3], kt = p[4], kf = p[5], st = p[6], sf = p[7];
    uint pixels = p[8], tile = id / 32, blocks = cout / 32;
    uint c = tile % blocks * 32, block = tile / blocks, phase = block / ((pixels + 31) / 32);
    uint r = block % ((pixels + 31) / 32) * 32 + mr(lane), col = mc(lane);
    uint pt = phase / sf, pf = phase % sf;
    uint a = pt + (kt - st) / 2, b = pf + (kf - sf) / 2;
    simdgroup_float8x8 acc[4][4];
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; i++)
#pragma clang loop unroll(full)
        for (int j = 0; j < 4; j++)
            acc[i][j].thread_elements().xy = float2(0);
    w += c * kt * kf * cin / 2 + lane;
    for (uint u = 0; u < kt / st; u++)
        for (uint v = 0; v < kf / sf; v++) {
            int dt = p[9] ? int(a / st) - int(u) : int(u) - int(a);
            int df = p[9] ? int(b / sf) - int(v) : int(v) - int(b);
            uint tap = p[9] ? (u * st + a % st) * kf + v * sf + b % sf : u * kf + v;
            device const half2 *weight = w + tap * cin * 16;
            uint ix[4];
            bool valid[4];
#pragma clang loop unroll(full)
            for (uint i = 0; i < 4; i++) {
                uint pos = r + i * 8;
                valid[i] =
                    pos < pixels && uint(pos / freq % time + dt) < time && uint(pos % freq + df) < freq;
                ix[i] = (pos + dt * freq + df) * cin + col;
            }
            for (uint d = 0; d < cin; d += 8, weight += 128) {
                simdgroup_half8x8 left[4], right[4];
#pragma clang loop unroll(full)
                for (uint j = 0; j < 4; j++) {
                    left[j].thread_elements().xy =
                        valid[j] ? *(device const half2 *)(x + ix[j] + d) : half2(0);
                    right[j].thread_elements().xy = weight[j * 32];
                }
#pragma clang loop unroll(full)
                for (int i = 0; i < 4; i++)
#pragma clang loop unroll(full)
                    for (int j = 0; j < 4; j++)
                        simdgroup_multiply_accumulate(acc[i][j], left[i], right[j], acc[i][j]);
            }
        }
#pragma clang loop unroll(full)
    for (uint i = 0; i < 4; i++) {
        uint pos = r + i * 8;
        if (pos >= pixels)
            continue;
        uint dst = ((pos / freq * st + pt) * freq + pos % freq) * sf + pf;
#pragma clang loop unroll(full)
        for (uint j = 0; j < 4; j++) {
            uint h = c + j * 8 + col;
            float2 v = acc[i][j].thread_elements().xy + float2(*(device const half2 *)(bias + h));
            if (p[10])
                v += float2(*(device const half2 *)(skip + pos * cout + h));
            *(device half2 *)(y + dst * cout + h) = half2(v);
        }
    }
}
kernel void low_bins(P, H(x, 1), Y(y, 2), ID) { y[id] = x[(id / p[0]) * p[1] + id % p[0]]; }
kernel void spectrum(P, H(x, 1), H(w, 2), H(bias, 3), Y(y, 4), ID, LANE) {
    uint pos = id / 32, time = p[0], t = pos / p[2] % time, f = pos % p[2];
    float a = 0, b = 0;
    for (int u = -3; u <= 3; u++) {
        if (uint(t + u) >= time)
            continue;
        for (int v = -3; v <= 3; v++) {
            if (uint(f + v) >= p[1])
                continue;
            uint ix = ((pos / p[2] + u) * p[1] + f + v) * 128 + lane * 4,
                 wi = ((u + 3) * 7 + v + 3) * 128 + lane * 4;
            float4 value = float4(*(device const half4 *)(x + ix));
            a += dot(value, float4(*(device const half4 *)(w + wi)));
            b += dot(value, float4(*(device const half4 *)(w + wi + 49 * 128)));
        }
    }
    a = simd_sum(a);
    b = simd_sum(b);
    if (!lane) {
        y[pos * 2] = half(a + float(bias[0]));
        y[pos * 2 + 1] = half(b + float(bias[1]));
    }
}

// Long contexts split each head across SIMD groups, combining the local
// softmax numerators with their own maxima before the output gate.
kernel void attention_parts(P, IN(q, 1), IN(k0, 2), IN(v0, 3), device float *parts [[buffer(4)]],
                            IN(k1buf, 5), IN(v1buf, 6), IN(k2buf, 7), IN(v2buf, 8), IN(k3buf, 9),
                            IN(v3buf, 10), ID, LANE) {
    uint part = id / 32, h = part / p[1], base = h * 256 + lane * 4, kv = h % 8 / 4 * 256 + lane * 4;
    float4 a = float4(0), b = float4(0);
    float4 q1 = float4(*(device const bfloat4 *)(q + base)),
           q2 = float4(*(device const bfloat4 *)(q + base + 128));
    float peak = -INFINITY, total = 0;
    uint song = h / 8 / p[0];
    device const B *k = SONG(song, k0, k1buf, k2buf, k3buf);
    device const B *v = SONG(song, v0, v1buf, v2buf, v3buf);
    uint end = p[3 + song] + (p[2] ? p[0] : h / 8 % p[0] + 1);
    for (uint i = part % p[1]; i < end; i += p[1]) {
        uint j = kv + i * 512;
        float4 k1 = float4(*(device const bfloat4 *)(k + j)),
               k2 = float4(*(device const bfloat4 *)(k + j + 128));
        float score = simd_sum(dot(q1, k1) + dot(q2, k2)) * (1.44269504f / 16.f);
        float top = max(peak, score), old = exp2(peak - top), weight = exp2(score - top);
        a = a * old + weight * float4(*(device const bfloat4 *)(v + j));
        b = b * old + weight * float4(*(device const bfloat4 *)(v + j + 128));
        total = total * old + weight;
        peak = top;
    }
    parts += part * 260;
    *(device float4 *)(parts + lane * 4) = a;
    *(device float4 *)(parts + 128 + lane * 4) = b;
    if (!lane) {
        parts[256] = peak;
        parts[257] = total;
    }
}
kernel void attention_reduce(P, device const float *parts [[buffer(1)]], IN(gate, 2), OUT(y, 3), ID) {
    uint h = id / 256;
    parts += h * p[0] * 260;
    float peak = -INFINITY, total = 0, value = 0;
#pragma clang loop unroll(full)
    for (uint i = 0; i < 16; i++)
        peak = max(peak, parts[260 * i + 256]);
#pragma clang loop unroll(full)
    for (uint i = 0; i < 16; i++) {
        float weight = exp2(parts[260 * i + 256] - peak);
        value += weight * parts[260 * i + id % 256];
        total += weight * parts[260 * i + 257];
    }
    y[id] = B(value / total * (p[1] ? 1.f : sigmoid(float(gate[h * 512 + 256 + id % 256]))));
}

// Group size 64 and widths 2048 / 6144 allow a loop with no tails.
// Read 16 nibbles per lane as two words, retaining FP32 accumulation.
inline float q4_dot(device const B *x, device const B *w, device const B *sc, device const B *z, uint base,
                    uint k, uint lane) {
    float sum = 0;
    for (uint i = lane * 16; i < k; i += 16 * 32) {
        ushort4 u = *(device const ushort4 *)((device const uchar *)w + (base + i) / 2);
        float scale = float(sc[(base + i) / 64]), offset = float(z[(base + i) / 64]);
        float a = 0, b = 0;
#pragma clang loop unroll(full)
        for (uint j = 0; j < 4; j++) {
            float4 vec = float4(*(device const bfloat4 *)(x + i + j * 4));
            a += dot(vec, float4(ushort4(u[j]) & ushort4(15, 240, 3840, 61440)) *
                              float4(1, 1.f / 16, 1.f / 256, 1.f / 4096));
            b += dot(vec, float4(1));
        }
        sum += a * scale + b * offset;
    }
    return simd_sum(sum);
}

kernel void q4_mv(LINEAR) {
    uint row = id / 32, k = p[1];
    float sum = q4_dot(x + p[6] * k, w, sc, z, (row + p[5]) * k, k, lane);
    if (!lane)
        y[row] = B(sum);
}

// Gate and up projections share an input. The SiLU product never needs
// a second output buffer or a separate dispatch in single-token decoding.
kernel void q4_mlp(P, IN(x, 1), IN(w, 2), IN(sc, 3), IN(z, 4), IN(up, 5), IN(us, 6), IN(uz, 7), OUT(out, 8),
                   ID, LANE) {
    uint base = id / 32 * 2048;
    float a = q4_dot(x, w, sc, z, base, 2048, lane);
    float b = q4_dot(x, up, us, uz, base, 2048, lane);
    if (!lane)
        out[id / 32] = B(silu(float(B(a))) * float(B(b)));
}

// The recurrent layer's four projections share the normalized input.
kernel void q4_delta(P, IN(x, 1), IN(q, 2), IN(qs, 3), IN(qz, 4), IN(z, 5), IN(zs, 6), IN(zz, 7), IN(a, 8),
                     IN(as_, 9), IN(az, 10), IN(b, 11), IN(bs, 12), IN(bz, 13), OUT(conv, 14), OUT(gate, 15),
                     OUT(decay, 16), OUT(beta, 17), IN(w, 18), OUT(prev, 19), ID, LANE) {
    uint row = id / 32;
    if (row < 6144) {
        float value = q4_dot(x, q, qs, qz, row * 2048, 2048, lane);
        if (!lane) {
            B v = B(value);
            bfloat4 h = bfloat4(prev[row], prev[row + 6144], prev[row + 12288], v);
            float y = dot(float4(h), float4(*(device const bfloat4 *)(w + row * 4)));
            conv[row] = B(silu(float(B(y))));
            prev[row] = h.y;
            prev[row + 6144] = h.z;
            prev[row + 12288] = h.w;
        }
    } else if (row < 8192) {
        float v = q4_dot(x, z, zs, zz, (row - 6144) * 2048, 2048, lane);
        if (!lane)
            gate[row - 6144] = B(v);
    } else if (row < 8208) {
        float v = q4_dot(x, a, as_, az, (row - 8192) * 2048, 2048, lane);
        if (!lane)
            decay[row - 8192] = B(v);
    } else {
        float v = q4_dot(x, b, bs, bz, (row - 8208) * 2048, 2048, lane);
        if (!lane)
            beta[row - 8208] = B(v);
    }
}

kernel void q4_residual(P, IN(x, 1), IN(w, 2), IN(sc, 3), IN(z, 4), OUT(y, 5), ID, LANE) {
    uint row = id / 32;
    float sum = q4_dot(x, w, sc, z, row * p[0], p[0], lane);
    if (!lane)
        y[row] = B(float(y[row]) + float(B(sum)));
}

kernel void lora(P, IN(x, 1), IN(w, 2), OUT(y, 3), ID, LANE) {
    uint i = id / 32, row = i / p[1], out = i % p[1];
    float sum = 0;
    for (uint j = lane; j < p[0]; j += 32)
        sum += float(x[row * p[0] + j]) * float(w[out * p[0] + j]);
    sum = simd_sum(sum);
    if (!lane)
        y[i] = B(sum + (p[2] ? float(y[i]) : 0.f));
}

kernel void sum_mm(P, device const float4 *in [[buffer(1)]], device bfloat4 *y [[buffer(2)]], ID) {
    float4 v = 0;
    for (uint i = 0; i < p[0]; i++)
        v += in[i * p[1] + id];
    y[id] = bfloat4(v);
}

// Hissyfilter feature maps run in time, frequency, channel order.
kernel void hiss_norm(P, H(x, 1), H(weight, 2), H(bias, 3), Y(y, 4), ID, LANE) {
    uint base = id / 32 * 48;
    float2 v = lane < 24 ? float2(*(device const half2 *)(x + base + lane * 2)) : float2(0);
    float mean = simd_sum(v.x + v.y) / 48;
    v = lane < 24 ? v - mean : float2(0);
    float inv = rsqrt(simd_sum(dot(v, v)) / 48 + 1e-5f);
    if (lane < 24) {
        float2 w = float2(*(device const half2 *)(weight + lane * 2));
        float2 b = float2(*(device const half2 *)(bias + lane * 2));
        *(device half2 *)(y + base + lane * 2) = half2(v * inv * w + b);
    }
}

// A group writes 32 cells and 24 channels. The packed filter strides
// match the SIMD fragment layout, including the 6 and 4 channel ends.
kernel void hiss_conv(P, H(x, 1), device const half2 *w [[buffer(2)]], H(bias, 3), Y(y, 4), ID, LANE) {
    uint cells = p[0], cin = p[1], cout = p[2], size = p[3], cols = (cout + 23) / 24;
    uint tile = id / 32, row = tile / cols * 32 + mr(lane), block = tile % cols, c = block * 24 + mc(lane);
    simdgroup_float8x8 acc[4][3];
    for (uint i = 0; i < 4; i++)
        for (uint j = 0; j < 3; j++)
            acc[i][j].thread_elements().xy = float2(0);
    w += block * size * size * cin * 12 + lane;
    for (uint d = 0; d < size * size; d++) {
        int df = (int(d / size) - int(size / 2)) * int(p[4]),
            dt = (int(d % size) - int(size / 2)) * int(p[5]);
        int off[4];
        for (uint i = 0; i < 4; i++) {
            uint pos = row + 8 * i;
            int src = int(pos) + dt * 2049 + df;
            off[i] = (uint(src) < cells && uint(int(pos % 2049) + df) < 2049) ? src * int(cin) : -1;
        }
        for (uint k = 0; k < cin; k += 8, w += 96) {
            simdgroup_half8x8 a[4], b[3];
            for (uint i = 0; i < 4; i++)
                a[i].thread_elements().xy =
                    off[i] < 0 ? half2(0) : *(device const half2 *)(x + off[i] + k + mc(lane));
            for (uint j = 0; j < 3; j++)
                b[j].thread_elements().xy = w[j * 32];
            for (uint i = 0; i < 4; i++)
                for (uint j = 0; j < 3; j++)
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
    }
    for (uint i = 0; i < 4; i++)
        for (uint j = 0; j < 3; j++) {
            uint pos = row + i * 8, channel = c + j * 8;
            if (pos < cells && channel < cout) {
                uint index = pos * cout + channel;
                half2 v = half2(acc[i][j].thread_elements().xy) + *(device const half2 *)(bias + channel);
                if (p[6] == 1) {
                    float2 f = float2(v);
                    v = half2(f * 0.5f * (1.f + tanh(0.79788456f * (f + 0.044715f * f * f * f))));
                }
                if (p[6] == 2)
                    v += *(device half2 *)(y + index);
                *(device half2 *)(y + index) = v;
            }
        }
}

// DSpark reads the residual stream after five logical layer visits.
kernel void draft_tap(P, IN(x, 1), OUT(features, 2), ID) {
    features[((p[0] + id / 2048) * 5 + p[1]) * 2048 + id % 2048] = x[id + p[2]];
}
// Each thread copies one column of the accepted history. Load all
// three values before overwriting any of the overlapping source rows.
kernel void draft_history(P, OUT(history, 1), ID) {
    uint src = p[0] * 6144 + id;
    B a = history[src], b = history[src + 6144], c = history[src + 12288];
    history[id] = a;
    history[id + 6144] = b;
    history[id + 12288] = c;
}

// The draft uses full 256-dimensional rotary embeddings and no attention gate.
kernel void draft_rope(P, IN(x, 1), IN(norm, 2), OUT(y0, 3), OUT(y1, 4), OUT(y2, 5), OUT(y3, 6), ID, LANE) {
    uint head = id / 32, base = head * 256, song = head / p[2] / p[1], pos = p[4 + song];
    device B *out = SONG(song, y0, y1, y2, y3);
    float square = 0;
    for (uint i = lane; i < 256; i += 32) {
        float a = float(x[base + i]);
        square += a * a;
    }
    float inv = rsqrt(simd_sum(square) / 256 + 1e-6f);
    for (uint i = lane; i < 128; i += 32) {
        float a = float(B(float(x[base + i]) * inv * float(norm[i])));
        float b = float(B(float(x[base + i + 128]) * inv * float(norm[i + 128])));
        float angle = float(pos + head / p[2] % p[1]) * pow(1.e7f, -float(i) / 128);
        uint dest = (p[2] == 2 ? (head % (p[2] * p[1]) + pos * p[2]) * 256 : base) + i;
        out[dest] = B(a * cos(angle) - b * sin(angle));
        out[dest + 128] = B(a * sin(angle) + b * cos(angle));
    }
}

// Only 16 output gates per row. A full matrix tile leaves almost the
// entire device idle, so reduce each gate with a separate SIMD group.
kernel void gate_rows(LINEAR) {
    uint row = id / 32, k = p[1], n = p[2];
    float sum = q4_dot(x + (p[6] + row / n) * k, w, sc, z, (p[5] + row % n) * k, k, lane);
    if (!lane)
        y[row] = B(sum);
}

kernel void tiny_mm(P, IN(x, 1), device const half2 *w [[buffer(2)]], OUT(y, 3), IN(bias, 4), ID, LANE) {
    packed_product<1, true>(p, x, w, y, bias, id, lane);
}

// Group-wise affine quantization used on the BF16 DSpark checkpoint.
// Orient the grid from the larger endpoint, keeping zero representable.
kernel void draft_quantize(P, IN(x, 1), device uchar *q [[buffer(2)]], OUT(sc, 3), OUT(z, 4), ID, LANE) {
    uint group = id / 32;
    float2 v = float2(*(device const bfloat2 *)(x + id * 2));
    float lo = simd_min(min(v.x, v.y)), hi = simd_max(max(v.x, v.y));
    float levels = p[0] == 4 ? 15.f : 255.f;
    bool lower = abs(lo) > abs(hi);
    float edge = lower ? lo : hi;
    float scale = max((hi - lo) / levels, 1.e-7f) * (lower ? 1.f : -1.f);
    float zero = rint(edge / scale);
    float bias = zero == 0 ? 0.f : edge;
    if (zero != 0)
        scale = edge / zero;
    if (!lane) {
        sc[group] = B(scale);
        z[group] = B(bias);
    }
    uchar2 pair = uchar2(clamp(rint((v - bias) / scale), 0.f, levels));
    if (p[0] == 4)
        q[id] = pair.x | (pair.y << 4);
    else
        *(device uchar2 *)(q + id * 2) = pair;
}

// One upper bound per block of vocabulary entries. The host examines only
// blocks which can still contain a top-k score after applying penalties.
// Music's short vocabulary needs more than 1024 independent maxima
// for a large top-k. Four independent reductions share one SIMD group.
kernel void peaks8(P, IN(x, 1), OUT(out, 2), ID, LANE) {
    uint block = id / 8, j = block % p[1] * 8 + lane % 8;
    float v = j < p[0] ? float(x[block / p[1] * p[0] + j]) : -INFINITY;
    if (j < p[0] && !isfinite(v))
        v = INFINITY;
    v = max(v, simd_shuffle_xor(v, 4));
    v = max(v, simd_shuffle_xor(v, 2));
    v = max(v, simd_shuffle_xor(v, 1));
    if (lane % 8 == 0)
        out[block] = B(v);
}
kernel void peaks(P, IN(x, 1), OUT(out, 2), ID, LANE) {
    uint i = id / 32, first = i % p[1] * p[2] + lane, n = p[0];
    float best = -INFINITY;
    for (uint j = first; j < min(n, first + p[2]); j += 32) {
        float value = float(x[i / p[1] * n + j]);
        best = isfinite(value) ? max(best, value) : INFINITY;
    }
    best = simd_max(best);
    if (!lane)
        out[i] = B(best);
}

// Split the 128-feature step between rows of the weight and activation
// fragments. Each pair spans sixteen columns of a single affine group.
template <uint Bits, uint Groups, bool Last = false, bool Batch = false>
inline void simd_dot(constant uint *p, device const B *x, device const B *w, device const B *sc,
                     device const B *z, device B *y, uint id, uint lane, threadgroup float2 *scratch) {
    uint f = mr(lane), t = mc(lane), g = id / 32 % Groups, k = p[1], n = p[2], m = p[0];
    uint r = id / (32 * Groups) * 8 + f;
    if (Batch) {
        uint stride = ((n + 7) / 8) * 8, start = (r / stride) * 16;
        r %= stride;
        m = min(m - start, 16u);
        x += start * k;
        y += start * n;
    }
    uint weight = (p[5] + min(n - 1, r)) * k + t * 16;
    uint l = (min(m - 1, t) + p[6]) * k + f * 16, h = (min(m - 1, t + 1) + p[6]) * k + f * 16;
    // A full block needs one more output for the anchor. Reuse the
    // dequantized weights for that row instead of reading them again.
    simdgroup_float8x8 sum, extra;
    if (Last || Batch)
        extra.thread_elements().xy = float2(0);
    sum.thread_elements().xy = float2(0);
    for (uint d = g * 128; d < k; d += 128 * Groups) {
        uint wi = weight + d;
        float scale = float(sc[wi / 64]), zero = float(z[wi / 64]);
        device const uint4 *src = (device const uint4 *)((device const uchar *)w + wi * (Bits / 4) / 2);
        uint4 q = src[0], other;
        if (Bits == 8)
            other = src[1];
#pragma clang loop unroll(full)
        for (uint u = 0; u < 4; u++) {
            float4 left = float4(*(device const bfloat4 *)(x + l + d + u * 4));
            float4 right = float4(*(device const bfloat4 *)(x + h + d + u * 4));
            float4 last, right2;
            if (Batch) {
                last = float4(
                    *(device const bfloat4 *)(x + (p[6] + min(m - 1, t + 8)) * k + f * 16 + d + u * 4));
                right2 = float4(
                    *(device const bfloat4 *)(x + (p[6] + min(m - 1, t + 9)) * k + f * 16 + d + u * 4));
            }
            if (Last)
                last = float4(*(device const bfloat4 *)(x + (p[6] + 8) * k + f * 16 + d + u * 4));
            uint2 raw = Bits == 4 ? uint2(q[u / 2], q[u / 2 + 2]) >> ((u & 1) * 16) : uint2(q[u], other[u]);
#pragma clang loop unroll(full)
            for (uint j = 0; j < 4; j++) {
                simdgroup_float8x8 a, b;
                a.thread_elements().xy = float2((raw >> (Bits * j)) & ((1u << Bits) - 1)) * scale + zero;
                b.thread_elements().xy = float2(left[j], right[j]);
                simdgroup_multiply_accumulate(sum, a, b, sum);
                if (Last || Batch) {
                    b.thread_elements().xy = Last ? float2(last[j]) : float2(last[j], right2[j]);
                    simdgroup_multiply_accumulate(extra, a, b, extra);
                }
            }
        }
    }
    scratch[g * 32 + lane] = sum.thread_elements().xy;
    if (Batch)
        scratch[(Groups + g) * 32 + lane] = extra.thread_elements().xy;
    if (Last && !t)
        scratch[Groups * 32 + g * 8 + f] = extra.thread_elements().xy;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (g < (Batch ? 2u : 1u) && r < n) {
        if (Batch) {
            scratch += g * Groups * 32;
            t += g * 8;
        }
        float2 val = 0;
        for (uint i = 0; i < Groups; i++)
            val += scratch[i * 32 + lane];
        if (Last && !t) {
            float v = 0;
            for (uint i = 0; i < Groups; i++)
                v += scratch[Groups * 32 + i * 8 + f].x;
            y[8 * n + r] = B(v);
        }
        if (t < m)
            y[t * n + r] = B(val.x);
        if (t + 1 < m)
            y[(t + 1) * n + r] = B(val.y);
    }
}
kernel void batch_window(LINEAR) {
    threadgroup float2 shared[8 * 64];
    if (p[3] == 4)
        simd_dot<4, 8, false, true>(p, x, w, sc, z, y, id, lane, shared);
    else
        simd_dot<8, 8, false, true>(p, x, w, sc, z, y, id, lane, shared);
}
kernel void window4(LINEAR) {
    threadgroup float2 shared[8 * 32];
    simd_dot<4, 8>(p, x, w, sc, z, y, id, lane, shared);
}
kernel void window8(LINEAR) {
    threadgroup float2 shared[8 * 32];
    simd_dot<8, 8>(p, x, w, sc, z, y, id, lane, shared);
}
kernel void window9(LINEAR) {
    threadgroup float2 shared[8 * 40];
    if (p[3] == 4)
        simd_dot<4, 8, true>(p, x, w, sc, z, y, id, lane, shared);
    else
        simd_dot<8, 8, true>(p, x, w, sc, z, y, id, lane, shared);
}
inline float vector_dot(device const B *x, device const B *w, device const B *sc, device const B *z,
                        uint base, uint d, uint bits) {
    float4 a = float4(*(device const bfloat4 *)(x + d)), b = float4(*(device const bfloat4 *)(x + d + 4));
    if (bits == 8) {
        float scale = float(sc[(base + d) / 64]), biasv = float(z[(base + d) / 64]);
        device const uchar4 *packed = (device const uchar4 *)((device const uchar *)w + base + d);
        return scale * (dot(a, float4(packed[0])) + dot(b, float4(packed[1]))) +
               biasv * dot(a + b, float4(1));
    } else {
        device const bfloat4 *v = (device const bfloat4 *)(w + base + d);
        return dot(a, float4(v[0])) + dot(b, float4(v[1]));
    }
}
kernel void vector_rows(LINEAR) {
    uint r = id / 32, k = p[1], n = p[2], base = (p[5] + r % n) * k;
    x += (p[6] + r / n) * k;
    float sum = 0;
    for (uint d = lane * 8; d < k; d += 256)
        sum += vector_dot(x, w, sc, z, base, d, p[3]);
    sum = simd_sum(sum);
    if (!lane)
        y[r] = B(sum);
}
// Share BF16 weights between adjacent groups of eight activations.
template <uint Tiles>
inline void bf_window(constant uint *p, device const B *x, device const B *w, device B *y, uint id, uint lane,
                      threadgroup float2 *sums) {
    const uint parts = 8, row = mr(lane), col = mc(lane), k = p[1], n = p[2], m = p[0];
    uint stride = ((n + 15) / 16) * 16, block = id / (32 * parts) * 16;
    const uint first = block % stride + row, part = id / 32 % parts;
    uint start = block / stride * (8 * Tiles);
    simdgroup_float8x8 acc[2 * Tiles];
    for (uint i = 0; i < 2 * Tiles; i++)
        acc[i].thread_elements().xy = float2(0);
#pragma clang loop unroll_count(2)
    for (uint off = part * 32; off < k; off += 32 * parts) {
        float4 l[Tiles], r[Tiles];
#pragma clang loop unroll(full)
        for (uint tile = 0; tile < Tiles; tile++) {
            uint index = start + tile * 8 + col;
            l[tile] = float4(*(device const bfloat4 *)(x + (p[6] + min(index, m - 1)) * k + off + row * 4));
            r[tile] =
                float4(*(device const bfloat4 *)(x + (p[6] + min(index + 1, m - 1)) * k + off + row * 4));
        }
#pragma clang loop unroll(full)
        for (uint i = 0; i < 2; i++) {
            device const bfloat4 *v =
                (device const bfloat4 *)(w + (p[5] + min(first + 8 * i, n - 1)) * k + off + col * 4);
            float4 u = float4(v[0]), t = float4(v[1]);
#pragma clang loop unroll(full)
            for (uint j = 0; j < 4; j++) {
                simdgroup_float8x8 weights, values;
                weights.thread_elements().xy = float2(u[j], t[j]);
#pragma clang loop unroll(full)
                for (uint z = 0; z < Tiles; z++) {
                    values.thread_elements().xy = float2(l[z][j], r[z][j]);
                    simdgroup_multiply_accumulate(acc[i + z * 2], weights, values, acc[i + z * 2]);
                }
            }
        }
    }
    for (uint i = 0; i < 2 * Tiles; i++)
        sums[(part * 2 * Tiles + i) * 32 + lane] = acc[i].thread_elements().xy;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part < 2 * Tiles) {
        float2 v = 0;
        for (uint i = 0; i < parts; i++)
            v += sums[(i * 2 * Tiles + part) * 32 + lane];
        uint c = first + 8 * (part % 2), r = start + col + 8 * (part / 2);
        if (c < n && r < m)
            y[r * n + c] = B(v.x);
        if (c < n && r + 1 < m)
            y[(r + 1) * n + c] = B(v.y);
    }
}
kernel void window16(LINEAR) {
    threadgroup float2 sums[8 * 64];
    bf_window<1>(p, x, w, y, id, lane, sums);
}
kernel void batch_bf(LINEAR) {
    threadgroup float2 sums[8 * 128];
    bf_window<2>(p, x, w, y, id, lane, sums);
}

// The Markov head chooses each new proposal using the preceding
// sampled id. Keep the whole chain on the serial Metal queue.
// A text row of the Markov head depends only on its preceding token.
// Cache the rounded projection, before adding logits or applying penalties.
// Check the full token on every hit. Zero denotes a never-written slot.
inline uint markov_slot(uint token, uint shift) { return (token * 2654435769u) >> shift; }
kernel void markov_fill(P, device const uint *tokens [[buffer(1)]], device const uint *keys [[buffer(2)]],
                        OUT(cache, 3), IN(x, 4), IN(w, 5), IN(sc, 6), IN(z, 7), ID, LANE) {
    uint token = tokens[p[0]], slot = markov_slot(token, p[3]);
    if (keys[slot] == token + 1)
        return;
    // Each SIMD group checks the key once for sixteen output channels.
    uint first = id / 32 * 16;
    for (uint row = first; row < min(p[1], first + 16); ++row) {
        float sum = simd_sum(vector_dot(x, w, sc, z, row * 256, lane * 8, p[2]));
        if (!lane)
            cache[slot * p[1] + row] = B(sum);
    }
}
// The serial queue finishes the entire fill before publishing its key.
kernel void markov_add(P, device const uint *tokens [[buffer(1)]], device uint *keys [[buffer(2)]],
                       IN(cache, 3), IN(head, 4), device float2 *out [[buffer(5)]], ID) {
    uint token = tokens[p[0]], slot = markov_slot(token, p[3]);
    if (!id)
        keys[slot] = token + 1;
    out[id] = float2(float(B(float(head[p[2] + id]) + float(cache[slot * p[1] + id]))), id);
}
kernel void combine_draft(P, IN(head, 1), IN(markov, 2), device float2 *out [[buffer(3)]], ID) {
    float score = float(B(float(head[p[0] + id]) + float(markov[id])));
    if (p[2] && id < 33 && (p[1] || (id != 0 && id != 2)))
        score = -INFINITY;
    out[id] = float2(score, id);
}
kernel void repeat_draft(P, device const uint *ids [[buffer(1)]], device float2 *scores [[buffer(2)]], ID) {
    uint token = ids[p[0] + id + uint(p[0] + id >= p[3])];
    float penalty = as_type<float>(p[2]);
    for (uint i = 0; i < id; i++)
        if (ids[p[0] + i + uint(p[0] + i >= p[3])] == token)
            return;
    if (token < p[4] || token >= p[4] + p[5])
        return;
    float v = scores[token - p[4]].x;
    for (uint i = 0; i < p[1]; i++) {
        if (ids[p[0] + i + uint(p[0] + i >= p[3])] != token)
            continue;

        v = v < 0.f ? v * penalty : v / penalty;
    }
    scores[token - p[4]].x = v;
}
// Sort 1024 scores locally, with the lower id winning ties. A discarded
// element has at least K better candidates in its own group, so merging
// just the prefixes gives the exact global top K (K = 32, 128 or 256).
kernel void rank_draft(P, device const float2 *src [[buffer(1)]], device float2 *dst [[buffer(2)]], ID,
                       uint i [[thread_index_in_threadgroup]]) {
    threadgroup float2 shared[1024];
    float2 v = id < p[0] ? src[id] : float2(-INFINITY, INFINITY);
#pragma clang loop unroll(full)
    for (uint size = 2; size <= 1024; size *= 2) {
#pragma clang loop unroll(full)
        for (uint d = size / 2; d; d /= 2) {
            float2 other;
            if (d >= 32) {
                shared[i] = v;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                other = shared[i ^ d];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else
                other = simd_shuffle_xor(v, d);
            bool swap = other.x > v.x || (other.x == v.x && other.y < v.y);
            if (swap != (((i & size) != 0) ^ ((i & d) != 0)))
                v = other;
        }
    }
    if (i < p[1])
        dst[id / 1024 * p[1] + i] = v;
}
inline bool higher(float2 a, float2 b) { return a.x > b.x || (a.x == b.x && a.y < b.y); }
// Merge two descending runs. Pairing opposite ends discards exactly the
// lower half, then a bitonic merge orders the remaining 32 candidates.
inline float2 merge32(float2 a, float2 b, uint lane) {
    b = simd_shuffle_xor(b, 31);
    if (higher(b, a))
        a = b;
#pragma clang loop unroll(full)
    for (uint d = 16; d; d /= 2) {
        b = simd_shuffle_xor(a, d);
        if (higher(b, a) != bool(lane & d))
            a = b;
    }
    return a;
}
// Each of four SIMD groups reduces eight runs locally. Only the four
// winning prefixes need threadgroup memory and a barrier.
kernel void rank32(P, device const float2 *src [[buffer(1)]], device float2 *dst [[buffer(2)]], ID, LANE) {
    threadgroup float2 partial[128];
    uint at = (id / 128) * 1024 + (id % 128);
    float2 best = float2(-INFINITY, INFINITY);
#pragma clang loop unroll(full)
    for (uint j = 0; j < 8; j++, at += 128) {
        float2 v = at < p[0] ? src[at] : float2(-INFINITY, INFINITY);
#pragma clang loop unroll(full)
        for (uint size = 2; size <= 32; size *= 2) {
#pragma clang loop unroll(full)
            for (uint d = size / 2; d; d /= 2) {
                float2 other = simd_shuffle_xor(v, d);
                if (higher(other, v) != (bool(lane & size) ^ bool(lane & d)))
                    v = other;
            }
        }
        best = j ? merge32(best, v, lane) : v;
    }
    partial[id % 128] = best;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (id % 128 < 32) {
        float2 x = merge32(best, partial[32 + lane], lane);
        float2 y = merge32(partial[64 + lane], partial[96 + lane], lane);
        dst[id / 128 * 32 + lane] = merge32(x, y, lane);
    }
}
// For K above 256, preserve all 1024 sorted entries from each group.
// Each output finds the partition of its predecessors in two sorted runs.
kernel void merge_draft(P, device const float2 *src [[buffer(1)]], device float2 *dst [[buffer(2)]], ID) {
    uint block = id / 1024 * 2, rank = id % 1024;
    src += block * 1024;
    if (block + 1 >= p[0]) {
        dst[id] = src[rank];
        return;
    }
    uint lo = 0, hi = rank;
    while (lo < hi) {
        uint mid = (lo + hi) / 2;
        if (higher(src[mid], src[1024 + rank - mid - 1]))
            lo = mid + 1;
        else
            hi = mid;
    }
    float2 a = src[lo], b = src[1024 + rank - lo];
    dst[id] = higher(a, b) ? a : b;
}
template <uint Width>
inline void choose(constant uint *p, device const float2 *ranked, device uint *ids,
                   device float2 *distributions, uint id) {
    float temp = as_type<float>(p[2]), nucleus = as_type<float>(p[3]), draw = as_type<float>(p[4]);
    float v[Width / 32], sum = 0;
    for (uint i = 0; i < Width / 32; i++) {
        uint at = id + 32 * i;
        float f = at < p[0] ? exp((ranked[at].x - ranked[0].x) / temp) : 0.f;
        v[i] = sum + simd_prefix_inclusive_sum(f);
        sum = simd_broadcast(v[i], 31);
    }
    uint keep = p[0] - 1;
    for (uint i = 0; i < Width / 32; i++) {
        if (v[i] >= sum * nucleus)
            keep = min(keep, id + 32 * i);
    }
    keep = simd_min(keep);
    float cut = simd_broadcast(v[keep / 32], keep % 32) * draw;
    uint selected = keep;
    for (uint i = 0; i < Width / 32; i++) {
        uint index = id + 32 * i;
        if (v[i] >= cut)
            selected = min(selected, index);
        distributions[p[5] * Width + index] = index <= keep ? float2(v[i], ranked[index].y) : float2(0);
    }
    selected = simd_min(selected);
    if (id == 0)
        ids[p[1]] = p[6] + uint(ranked[selected].y);
}
kernel void choose_draft(P, device const float2 *ranked [[buffer(1)]], device uint *ids [[buffer(2)]],
                         device float2 *distributions [[buffer(3)]], ID) {
    if (p[0] <= 32)
        choose<32>(p, ranked, ids, distributions, id);
    else if (p[0] <= 128)
        choose<128>(p, ranked, ids, distributions, id);
    else
        choose<256>(p, ranked, ids, distributions, id);
}
kernel void choose_wide(P, device const float2 *ranked [[buffer(1)]], device uint *ids [[buffer(2)]],
                        device float2 *distributions [[buffer(3)]], ID) {
    choose<1024>(p, ranked, ids, distributions, id);
}

// An anchor plus a single proposal fills just two columns of a
// matrix tile. Share one unpack across both dot products instead.
kernel void q4_pair(LINEAR) {
    uint row = id / 32, k = p[1], base = (row + p[5]) * k;
    x += p[6] * k;
    float2 sum = 0;
    for (uint i = lane * 16; i < k; i += 512) {
        ushort4 u = *(device const ushort4 *)((device const uchar *)w + (base + i) / 2);
        float scale = float(sc[(base + i) / 64]), offset = float(z[(base + i) / 64]);
        float2 a = 0, b = 0;
#pragma clang loop unroll(full)
        for (uint j = 0; j < 4; j++) {
            float4 wv = float4(ushort4(u[j]) & ushort4(15, 240, 3840, 61440)) *
                        float4(1, 1.f / 16, 1.f / 256, 1.f / 4096);
            float4 v = float4(*(device const bfloat4 *)(x + i + 4 * j));
            float4 t = float4(*(device const bfloat4 *)(x + i + 4 * j + k));
            a += float2(dot(v, wv), dot(t, wv));
            b += float2(dot(v, float4(1)), dot(t, float4(1)));
        }
        sum += a * scale + b * offset;
    }
    sum = simd_sum(sum);
    if (!lane) {
        y[row] = B(sum.x);
        y[row + p[2]] = B(sum.y);
    }
}
