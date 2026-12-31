// Online softmax, one 16-row query fragment per warp. Keep Q and the
// FP32 numerator in registers. Four warps share each 32-row K/V tile.
// Row pitches are padded to limit bank conflicts on matrix loads.
using U = unsigned;
constexpr U warp_mask = 0xffffffff;

__device__ inline void mma(float *out, U a, U b, U c, U d, U e, U f) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(out[0]), "+f"(out[1]), "+f"(out[2]), "+f"(out[3])
        : "r"(a), "r"(b), "r"(c), "r"(d), "r"(e), "r"(f));
}

__device__ inline U pair(float a, float b) {
    return __bfloat16_as_ushort(B(a)) | (U(__bfloat16_as_ushort(B(b))) << 16);
}

template<int D, int Pitch>
__device__ inline void stage(B *tile, const B *src, int stride, int left) {
    // The 72-wide vision heads are zero-extended to 80 for MMA.
    constexpr int width = (D + 15) / 16 * 16;
    for (int i = threadIdx.x; i < 32 * width / 8; i += 128) {
        int row = i / (width / 8), col = i * 8 % width;
        U address = __cvta_generic_to_shared(tile + row * Pitch + col);
        bool valid = row < left && col < D;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
            :: "r"(address), "l"(valid ? src + row * stride + col : src), "r"(valid ? 16 : 0));
    }
}

template<int D, bool Masked>
__global__ void attention(const B *q, const B *k, const B *v, B *out,
                          const U *limits, int n, int m, int heads, int kv_heads) {
    constexpr int width = (D + 15) / 16 * 16, pitch = width + 8;
    __shared__ __align__(16) B kv[2][2][32 * pitch];
    int lane = threadIdx.x % 32, row = lane / 4, col = lane % 4 * 2;
    int first = blockIdx.x * 64 + threadIdx.x / 32 * 16;
    int h = blockIdx.y, batch = blockIdx.z, kh = h / (heads / kv_heads);
    int qs = heads * D, ks = kv_heads * D;
    q += batch * n * qs + h * D;
    out += batch * n * qs + h * D;
    k += batch * m * ks + kh * D;
    v += batch * m * ks + kh * D;
    int end[2] = {m, m};
    int stop = m;
    if constexpr (Masked) {
        // All warps participate in staging, even for the final partial tile.
        __shared__ int ends[4];
        end[0] = min(m, int(limits[min(n - 1, first + row)]));
        end[1] = min(m, int(limits[min(n - 1, first + row + 8)]));
        int last = __reduce_max_sync(warp_mask, max(end[0], end[1]));
        if (!lane) ends[threadIdx.x / 32] = last;
        __syncthreads();
        stop = max(max(ends[0], ends[1]), max(ends[2], ends[3]));
    }

    stage<D,pitch>(kv[0][0], k, ks, m);
    stage<D,pitch>(kv[0][1], v, ks, m);
    asm volatile("cp.async.commit_group;");
    U query[width / 16][4];
    float accum[width / 8][4] = {};
    #pragma unroll
    for (int i = 0; i < width / 16; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int r = min(first + row + (j & 1) * 8, n - 1);
            int c = i * 16 + (j / 2) * 8 + col;
            query[i][j] = c < D ? *reinterpret_cast<const U *>(q + r * qs + c) : 0;
        }
    }

    float peak[2] = {-INFINITY, -INFINITY}, sum[2] = {};
    const float scale = 1.44269504089f / sqrtf(float(D));
    for (int t = 0; t < stop; t += 32) {
        int page = (t / 32) & 1;
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (t + 32 < stop) {
            stage<D,pitch>(kv[1-page][0], k + (t+32)*ks, ks, m-t-32);
            stage<D,pitch>(kv[1-page][1], v + (t+32)*ks, ks, m-t-32);
            asm volatile("cp.async.commit_group;");
        }
        float scores[4][4] = {};
        #pragma unroll
        for (int i = 0; i < width / 16; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; j += 2) {
                // One x4 load supplies both adjacent MMA fragments.
                const B *key = kv[page][0] + (j*8 + lane%8 + lane/16*8)*pitch + i*16 + (lane/8%2)*8;
                U a, b, c, d;
                asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(U(__cvta_generic_to_shared(key))) : "memory");
                const U *p = query[i];
                mma(scores[j], p[0], p[1], p[2], p[3], a, b);
                mma(scores[j+1], p[0], p[1], p[2], p[3], c, d);
            }
        }

        // Only the last tile of a dense DiT head can be partial. Both
        // softmax rows in the lane share the same key bounds.
        constexpr bool dense = D == 128 && !Masked;
        if (dense && t + 32 > m) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                #pragma unroll
                for (int l = 0; l < 2; ++l) {
                    if (t + j*8 + col + l >= m) scores[j][l] = scores[j][l+2] = -INFINITY;
                }
            }
        }
        // Each group of four lanes shares two independent softmax rows.
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            float top = peak[r];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                #pragma unroll
                for (int l = 0; l < 2; ++l) {
                    float &s = scores[j][2*r+l];
                    s = s * scale;
                    if (!dense && (Masked || t + 32 > m) && t + j*8 + col + l >= end[r]) s = -INFINITY;
                    top = fmaxf(top, s);
                }
            }
            top = fmaxf(top, __shfl_xor_sync(warp_mask, top, 1));
            top = fmaxf(top, __shfl_xor_sync(warp_mask, top, 2));
            // With long sequences most tiles do not raise the running
            // maximum. Skip the identity rescale uniformly across the warp.
            bool changed = !dense || __any_sync(warp_mask, peak[r] != top);
            float rescale = changed ? exp2f(peak[r] - top) : 1.f;
            peak[r] = top;
            sum[r] *= rescale;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                #pragma unroll
                for (int l = 0; l < 2; ++l) {
                    float &s = scores[j][2*r+l];
                    s = exp2f(s - top);
                    sum[r] += s;
                }
            }
            if (changed) {
                #pragma unroll
                for (int i = 0; i < width / 8; ++i) {
                    accum[i][2*r] *= rescale;
                    accum[i][2*r+1] *= rescale;
                }
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; j += 2) {
            U a[4];
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                float *s = scores[j+l/2] + (l%2)*2;
                a[l] = pair(s[0], s[1]);
            }
            #pragma unroll
            for (int i = 0; i < width / 8; i += 2) {
                const B *value = kv[page][1] + (j*8 + lane%16)*pitch + (i+lane/16)*8;
                U b, c, d, e;
                asm("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(b), "=r"(c), "=r"(d), "=r"(e) : "r"(U(__cvta_generic_to_shared(value))) : "memory");
                mma(accum[i], a[0], a[1], a[2], a[3], b, c);
                mma(accum[i+1], a[0], a[1], a[2], a[3], d, e);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        float s = sum[r];
        s += __shfl_xor_sync(warp_mask, s, 1);
        s += __shfl_xor_sync(warp_mask, s, 2);
        int idx = first + row + 8*r;
        if (idx < n) {
            float inv = s > 0 ? 1.f / s : 0.f;
            #pragma unroll
            for (int i = 0; i < D/8; ++i) {
                *reinterpret_cast<U *>(out + idx*qs + i*8 + col) =
                    pair(accum[i][2*r]*inv, accum[i][2*r+1]*inv);
            }
        }
    }
}
