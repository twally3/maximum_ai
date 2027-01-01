#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
#define P constant uint *p [[buffer(0)]]
#define IN(x, n) device const float *x [[buffer(n)]]
#define OUT(x, n) device float *x [[buffer(n)]]
#define ID uint i [[thread_position_in_grid]]
#define LANE uint lane [[thread_index_in_simdgroup]]
kernel void pack(P, device const uchar *w [[buffer(1)]], device half *y [[buffer(2)]], ID) {
    if (p[0] == 8) {
        uint j = i / 32;
        y[i] = ((device const half *)w)[j * 17] * half(char(w[j * 34 + 2 + i % 32]));
    } else if (p[0] == 30)
        y[i] = half(as_type<float>(uint(((device const ushort *)w)[i]) << 16));
    else
        y[i] = half(((device const float *)w)[i]);
}
kernel void cast16(P, IN(x, 1), device half *y [[buffer(2)]], ID) { y[i] = half(x[i]); }
// Exact streaming softmax for 128-wide attention. Store K-transpose and V in
// the native lane order of an 8x8 SIMD matrix. One cache line supplies a
// complete matrix, including when the sequence is much longer than L2.
// Rows beyond the last token are zeroed and masked in the final tile.
kernel void tile_kv(P, IN(k, 1), IN(v, 2), device half *tk [[buffer(3)]],
                    device half *tv [[buffer(4)]], uint gid [[thread_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]]) {
    uint tile = gid / 32 % (p[2] * 16), head = gid / 32 / (p[2] * 16);
    uint row = (lane / 4 & 4) + (lane / 2 & 1) + (lane / 4 & 1) * 2;
    uint col = (lane / 4 & 2) * 2 + (lane & 1) * 2;
    uint base = (tile / 16) * 8, d = (tile % 16) * 8 + head * 128, stride = p[1] * 128;
    uint i = (head * p[2] * 16 + tile) * 64 + lane * 2;
    uint a = base + col, b = base + row;
    tk[i] = a < p[0] ? half(k[a * stride + d + row]) : half(0);
    tk[i + 1] = a + 1 < p[0] ? half(k[(a + 1) * stride + d + row]) : half(0);
    tv[i] = b < p[0] ? half(v[b * stride + d + col]) : half(0);
    tv[i + 1] = b < p[0] ? half(v[b * stride + d + col + 1]) : half(0);
}

// Each SIMD group streams 16-key tiles for eight query rows. Per-row limits
// cover causal text and fully visible audio rows.
// The 8x8 matrix fragment on Apple GPUs distributes each row across four lanes.
template <int D, bool Tiled, bool Masked>
inline void attend(device const float *q, device const float *k, device const float *v,
                   device float *out, constant uint *p, uint2 group, uint lane) {
    uint head = group.y, start = group.x * 8;
    if (start >= p[0])
        return;
    uint qstride = p[1] * D, kstride = p[2] * D;
    uint kvhead = head / (p[1] / p[2]);
    uint row = (lane / 4 & 4) + (lane / 2 & 1) + (lane / 4 & 1) * 2;
    uint col = (lane / 4 & 2) * 2 + (lane & 1) * 2;
    uint idx = min(start + row, p[0] - 1);
    uint end = Masked ? idx + 1 : p[3], tile_end = Masked ? simd_max(end) : p[3];
    uint base = Tiled ? kvhead * p[4] * 16 * 32 + lane : 0;
    simdgroup_float8x8 acc[D / 8];
    simdgroup_half8x8 query[D / 8];
    for (int j = 0; j < D / 8; j++) {
        query[j].thread_elements().xy =
            half2(*((device const float2 *)(q + idx * qstride + head * D + j * 8 + col)));
        acc[j].thread_elements().xy = float2(0);
    }
    float peak = -INFINITY, denom = 0;
    for (uint t = 0; t < tile_end; t += 16) {
        simdgroup_float8x8 score[2];
        for (int m = 0; m < 2; m++)
            score[m].thread_elements().xy = float2(0);
        for (int j = 0; j < D / 8; j++) {
            for (int m = 0; m < 2; m++) {
                simdgroup_half8x8 key;
                if (Tiled) {
                    key.thread_elements().xy = ((device const half2 *)k)[base + (16 * m + j) * 32];
                } else {
                    uint r = min(t + m * 8 + col, p[3] - 1);
                    uint r2 = min(t + m * 8 + col + 1, p[3] - 1);
                    uint a = kvhead * D + j * 8 + row;
                    key.thread_elements().xy =
                        half2(half(k[r * kstride + a]), half(k[r2 * kstride + a]));
                }
                simdgroup_multiply_accumulate(score[m], query[j], key, score[m]);
            }
        }
        float top = peak;
        for (int m = 0; m < 2; m++) {
            float2 s = score[m].thread_elements().xy * (1.44269504f * rsqrt(float(D)));
            // Identical zero-padded conditioning rows share a key and value.
            if (p[5] > 1 && t + 16 >= end)
                s += select(float2(0), float2(log2(float(p[5]))),
                            uint2(t + m * 8 + col) + uint2(0, 1) == end - 1);
            if (Masked || t + 16 > p[3])
                s = select(float2(-INFINITY), s, uint2(t + m * 8 + col) + uint2(0, 1) < end);
            score[m].thread_elements().xy = s;
            top = max(top, max(s.x, s.y));
        }
        top = max(top, simd_shuffle_xor(top, 1));
        top = max(top, simd_shuffle_xor(top, 8));
        float rescale = exp2(peak - top);
        peak = top;
        float sum = 0;
        simdgroup_half8x8 probs[2];
        for (int m = 0; m < 2; m++) {
            float2 e = exp2(score[m].thread_elements().xy - top);
            sum += e.x + e.y;
            probs[m].thread_elements().xy = half2(e);
        }
        sum += simd_shuffle_xor(sum, 1);
        sum += simd_shuffle_xor(sum, 8);
        denom = denom * rescale + sum;
        for (int j = 0; j < D / 8; j++) {
            acc[j].thread_elements().xy *= rescale;
            for (int m = 0; m < 2; m++) {
                simdgroup_half8x8 val;
                if (Tiled) {
                    val.thread_elements().xy = ((device const half2 *)v)[base + (16 * m + j) * 32];
                } else {
                    uint r = min(t + m * 8 + row, p[3] - 1);
                    val.thread_elements().xy = half2(
                        *((device const float2 *)(v + r * kstride + kvhead * D + j * 8 + col)));
                }
                simdgroup_multiply_accumulate(acc[j], probs[m], val, acc[j]);
            }
        }
        if (Tiled)
            base += 2 * 16 * 32;
    }
    if (start + row < p[0]) {
        for (int j = 0; j < D / 8; j++)
            *((device float2 *)(out + idx * qstride + head * D + j * 8 + col)) =
                float2(acc[j].thread_elements().xy / denom);
    }
}

kernel void attend_text(P, IN(q, 1), IN(k, 2), IN(v, 3), OUT(y, 4), ID, LANE) {
    attend<128, false, true>(q, k, v, y, p, uint2(i / 32 % p[6], i / 32 / p[6]), lane);
}
kernel void attend_audio(P, IN(q, 1), IN(k, 2), IN(v, 3), OUT(y, 4), ID, LANE) {
    attend<128, true, false>(q, k, v, y, p, uint2(i / 32 % p[6], i / 32 / p[6]), lane);
}
kernel void norm(P, IN(x, 1), IN(w, 2), IN(b, 3), OUT(y, 4), ID, LANE) {
    uint d = p[0], base = i / 32 * d, kind = p[1], offset = p[2];
    float2 s = 0;
    for (uint j = lane; j < d; j += 32) {
        float a = x[base + j];
        s += float2(a, a * a);
    }
    s = simd_sum(s) / float(d);
    float mean = kind ? s.x : 0.f, scale = rsqrt(max(s.y - mean * mean, 0.f) + 1e-6f);
    for (uint j = lane; j < d; j += 32) {
        float a = (x[base + j] - mean) * scale;
        if (!kind)
            y[base + j] = a * w[j];
        else
            ((device half *)y)[base + j] =
                half(kind == 1 ? a * w[j] + b[j] : a * (1.f + w[offset + d + j]) + w[offset + j]);
    }
}
kernel void apply_rope(P, IN(x, 1), IN(f, 2), OUT(y, 3), ID) {
    uint j = i % 64, r = i / 64, a = r * 128 + (p[1] ? j : j * 2), b = a + (p[1] ? 64 : 1);
    uint z = r / p[0] * 128 + j * 2;
    y[a] = x[a] * f[z] - x[b] * f[z + 1];
    y[b] = x[b] * f[z] + x[a] * f[z + 1];
}
kernel void add(P, IN(x, 1), IN(b, 2), OUT(y, 3), ID) { y[i] = x[i] + b[i % p[0]]; }
kernel void residual(P, IN(x, 1), IN(v, 2), IN(b, 3), IN(g, 4), OUT(y, 5), ID) {
    uint j = i % p[0];
    y[i] = x[i] + (v[i] + b[j]) * (p[1] ? g[p[1] + j] : 1.f);
}
kernel void activate(P, IN(x, 1), IN(b, 2), OUT(y, 3), ID) {
    float a = x[i] + (p[1] == 2 ? 0.f : b[i % p[0]]);
    // Avoid overflow in fast tanh once the result saturates.
    if (p[1] == 1)
        ((device half *)y)[i] = half(
            .5f * a * (1.f + tanh(clamp(.79788456f * a * (1.f + .044715f * a * a), -10.f, 10.f))));
    else
        y[i] = p[1] == 2 ? a / (1.f + exp(-a)) * b[i] : p[1] == 3 ? a / (1.f + exp(-a)) : a;
}
kernel void update(P, IN(x, 1), IN(a, 2), IN(b, 3), OUT(y, 4), ID) {
    y[i] = x[i] + as_type<float>(p[0]) * (b[i] + as_type<float>(p[1]) * (a[i] - b[i]));
}
kernel void pad_context(P, IN(x, 1), OUT(y, 2), ID) { y[i] = i < p[0] ? x[i] : 0.f; }
kernel void patches(P, IN(x, 1), OUT(y, 2), ID) {
    uint c = p[1], j = i / c, a = j / 7 + j % 7 * p[2] - 3 * p[2];
    y[i] = a < p[0] ? x[a * c + i % c] : 0.f;
}
kernel void snake(P, IN(x, 1), IN(a, 2), OUT(y, 3), ID) {
    float b = a[i % p[0]], s = sin(b * x[i]);
    y[i] = x[i] + s * s / (b + 1e-9f);
}
kernel void overlap(P, IN(x, 1), IN(b, 2), OUT(y, 3), ID) {
    uint c = p[0], stride = p[1] * c, pos = i + (p[1] + 1) / 2 * c, a = pos + pos / stride * stride;
    y[i] = b[i % c] + (a < p[2] ? x[a] : 0.f) + (a >= stride ? x[a - stride] : 0.f);
}
