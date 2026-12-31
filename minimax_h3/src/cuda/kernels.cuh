// The same contiguous BF16 layouts and parameter order as gpu.rs.
struct Args {
    B *x, *y, *z, *w, *out, *rows, *dest;
    U p[8];
};

__device__ inline float warp_sum(float v) {
    #pragma unroll
    for (int d = 16; d; d /= 2) v += __shfl_xor_sync(warp_mask, v, d);
    return v;
}
__device__ inline float silu(float x) { return x / (1.f + __expf(-x)); }

__global__ void norm_rows(Args a) {
    U row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= a.p[0]) return;
    U d = a.p[1], mode = a.p[2], lane = threadIdx.x % 32;
    bool centered = mode == 1 || mode == 5;
    float mean = 0, ss = 0;
    const B *x = a.x + row*d;
    if (centered) {
        for (U i = lane; i < d; i += 32) mean += float(x[i]);
        mean = warp_sum(mean) / d;
    }
    for (U i = lane; i < d; i += 32) {
        float v = float(x[i]) - mean;
        ss += v*v;
    }
    float inv = rsqrtf(warp_sum(ss)/d + (mode >= 4 ? 1.e-5f : 1.e-6f));
    for (U i = lane; i < d; i += 32) {
        float v = (float(x[i])-mean) * inv * float(a.y[a.p[3]+i]);
        a.w[row*d+i] = B(centered ? v + float(a.z[i]) : v);
    }
}

__global__ void norm_rope(Args a) {
    U head = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (head >= a.p[0]) return;
    U lane = threadIdx.x % 32, base = head*128;
    float ss = 0;
    float vals[4];
    #pragma unroll
    for (int i=0; i<4; ++i) {
        vals[i] = a.x[base + lane*4 + i];
        ss += vals[i]*vals[i];
    }
    float inv = rsqrtf(warp_sum(ss)/128.f + 1.e-6f);
    #pragma unroll
    for (int j=0; j<2; ++j) {
        U pair = lane + 32*j, l = a.p[2] ? 2*pair : pair, r = l + (a.p[2] ? 1 : 64);
        float x = B(float(a.x[base+l])*inv*float(a.y[l]));
        float y = B(float(a.x[base+r])*inv*float(a.y[r]));
        float2 cs = reinterpret_cast<float2 *>(a.z)[head/a.p[1]*64+pair];
        a.w[base+l] = B(x*cs.x - y*cs.y);
        a.w[base+r] = B(x*cs.y + y*cs.x);
    }
}

__global__ void row_drift(Args a) {
    U row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= a.p[0]) return;
    U lane = threadIdx.x%32, base = (a.p[1]+row)*a.p[2];
    float drift = 0, norm = 0;
    for (U i=lane; i<a.p[2]; i+=32) {
        float v = a.y[base+i];
        drift += fabsf(float(a.x[base+i]) - v);
        norm += fabsf(v);
    }
    float2 stats = make_float2(warp_sum(drift), warp_sum(norm));
    if (!lane) reinterpret_cast<float2 *>(a.z)[row] = stats;
}

__global__ void group_silu(Args a) {
    U width = a.p[0], count = width*a.p[1], group = blockIdx.x;
    U base = group/32*count*32 + group%32*width;
    __shared__ float2 partial[8];
    float sum=0, sq=0;
    for (U j=threadIdx.x; j<count; j+=256) {
        float v = a.x[base+j/width*32*width+j%width];
        sum += v;
        sq += v*v;
    }
    float2 s = make_float2(warp_sum(sum), warp_sum(sq));
    if (threadIdx.x%32 == 0) partial[threadIdx.x/32] = s;
    __syncthreads();
    s = threadIdx.x%32 < 8 ? partial[threadIdx.x%32] : make_float2(0,0);
    float mean = warp_sum(s.x)/count;
    float inv = rsqrtf(fmaxf(warp_sum(s.y)/count-mean*mean, 0.f)+1.e-6f);
    for (U j=threadIdx.x; j<count; j+=256) {
        U i = base+j/width*32*width+j%width, c = i%(width*32);
        a.w[i] = B(silu((float(a.x[i])-mean)*inv*float(a.y[c])+float(a.z[c])));
    }
}

// One lane per input column, one warp per contiguous 32-column span.
// Preserve the exact BF16 min/max words and pack two codes per word.
template<bool Pack>
__global__ void quantize(Args a) {
    U i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=a.p[0]) return;
    U d=a.p[1], row=i/d, col=i%d;
    B *raw = (Pack ? a.x : a.y) + row*32*d+col;
    B *q = (Pack ? a.y : a.x) + row*18*d+col;
    float lo, scale;
    float values[32];
    if constexpr (Pack) {
        lo = INFINITY;
        float hi = -INFINITY;
        #pragma unroll
        for (int j=0; j<32; ++j) {
            values[j] = raw[j*d];
            lo = fminf(values[j],lo);
            hi = fmaxf(values[j],hi);
        }
        q[0]=B(lo);
        q[d]=B(hi);
        scale = hi > lo ? 255.f/(hi-lo) : 0.f;
    } else {
        lo = q[0];
        scale = (float(q[d])-lo)/255.f;
    }
    #pragma unroll
    for (int j=0; j<16; ++j) {
        if constexpr (Pack) {
            U l = min(255u,__float2uint_rn((values[2*j]-lo)*scale));
            U h = min(255u,__float2uint_rn((values[2*j+1]-lo)*scale));
            q[(2+j)*d]=__ushort_as_bfloat16(l|(h<<8));
        } else {
            U bits = __bfloat16_as_ushort(q[(2+j)*d]);
            raw[2*j*d]=B(lo+scale*(bits&255));
            raw[(2*j+1)*d]=B(lo+scale*(bits>>8));
        }
    }
}

enum Op { split3, element, packed_swiglu, rotate_pairs, partial_rope, modulation,
          voxels, final_plane, reuse_residual, add_lora, bias };

template<Op op>
__global__ void map_kernel(Args a) {
    U i=blockIdx.x*blockDim.x+threadIdx.x;
    const U *p=a.p;
    if (i>=p[0]) return;
    U d=p[1];
    if constexpr (op==split3) {
        U j=i/d*3*d+i%d;
        a.y[i]=a.x[j];
        a.z[i]=a.x[j+d];
        a.w[i]=a.x[j+2*d];
    } else if constexpr (op==element) {
        float v=a.x[i];
        if (d==0) v+=float(a.y[i]);
        if (d==1) v=silu(v);
        if (d==2) v=0.5f*v*(1.f+tanhf(0.7978845608f*v*(1.f+0.044715f*v*v)));
        if (d==3) v=silu(v)*float(a.y[i]);
        a.w[i]=B(v);
    } else if constexpr (op==packed_swiglu) {
        U j=i+i/d*d;
        a.y[i]=B(float(a.x[j])*silu(a.x[j+d]));
    } else if constexpr (op==rotate_pairs || op==partial_rope) {
        U h=op==partial_rope ? d*3/8 : d/2, j=i%(d/2), base=i/(d/2)*d;
        if (j>=h) {
            U k=base+h+j;
            a.z[k]=a.x[k];
            a.z[k+d/8]=a.x[k+d/8];
            return;
        }
        bool adjacent=op==rotate_pairs && p[3];
        U l=base+(adjacent ? 2*j : j), r=l+(adjacent ? 1 : h), pos=i/p[2];
        if (op==partial_rope && pos>=p[3]) pos%=p[3];
        float2 cs=reinterpret_cast<float2 *>(a.y)[pos*h+j];
        float x=a.x[l], y=a.x[r];
        a.z[l]=B(x*cs.x-y*cs.y);
        a.z[r]=B(x*cs.y+y*cs.x);
    } else if constexpr (op==modulation) {
        U j=p[2]+i%d;
        if (p[3]) j+=reinterpret_cast<U *>(a.w)[i/d]*p[3];
        float v=a.x[i], t=a.z[j];
        a.out[i]=B(p[4] ? float(a.y[i])+v*t : v*(1.f+float(a.z[j+d]))+t);
    } else if constexpr (op==voxels) {
        int h=p[1], w=p[2], c=p[3], s=p[4], st=p[5], kt=p[6];
        int j=i/(c*kt*9)+p[7], t=j/(h/s)/(w/s)*st+int(i/9)%kt-kt+1;
        int y=j/(w/s)%(h/s)*s+int(i/3)%3-(s==1), x=j%(w/s)*s+int(i)%3-(s==1);
        y=min(abs(y),2*h-2-y);
        x=min(abs(x),2*w-2-x);
        a.y[i]=t<0 ? B(0.f) : a.x[((t*h+y)*w+x)*c+(i/(kt*9))%c];
    } else if constexpr (op==final_plane) {
        a.y[i]=a.x[i/9*27+18+i%9];
    } else if constexpr (op==reuse_residual) {
        a.w[i]=B(float(a.z[i])+(float(a.x[i])-float(a.y[i])));
    } else if constexpr (op==add_lora) {
        a.y[i]=B(float(a.y[i])+__uint_as_float(d)*float(a.x[i]));
    } else if constexpr (op==bias) {
        a.y[i]=B(float(a.y[i])+float(a.x[i%d]));
    }
}

// Decode the 4 x 16 x 16 channel-major patches. The final five register
// tokens are padding between tiles and are never sampled.
__device__ inline float pixel(const B *src, U h, U w, U t, U x, U y, U c) {
    U frame = t + (t < 17 ? 3 : 6);
    U row = (frame/4*h + y/16)*w + x/16;
    return float(src[((row*3+c)*4+frame%4)*256 + y%16*16+x%16]);
}
__device__ inline float blend(float left, float right, U pos, U span) {
    float f = float(pos)/float(span);
    // Match the separate FP32 rounding steps in the host assembler.
    return __fmul_rn(left,1.f-f)+__fmul_rn(right,f);
}
__global__ void stitch(Args a) {
    U p = blockIdx.x*blockDim.x+threadIdx.x;
    U area=a.p[0], width=a.p[1], h=a.p[2], w=a.p[3], cols=a.p[4];
    if (p>=area) return;
    const U *coords=reinterpret_cast<const U*>(a.y);
    U sx=coords[p%width], sy=coords[width+p/width];
    U x=sx&255, y=sy&255, dx=(sx>>8)&255, dy=(sy>>8)&255;
    U stride=(h*w*7+5)*3072;
    const B *src=a.x+((sy>>16)*cols+(sx>>16))*stride;
    float *tail=reinterpret_cast<float*>(a.z);
    const float mean[]={0.485f,0.456f,0.406f}, stddev[]={0.229f,0.224f,0.225f};
    for (U t=0; t<22; ++t) {
        U color=0xff000000;
        #pragma unroll
        for (U c=0; c<3; ++c) {
            float v=pixel(src,h,w,t,x,y,c);
            if (y<dy) v=blend(pixel(src-cols*stride,h,w,t,x,y+h*16-dy,c),v,y,dy);
            if (x<dx) v=blend(pixel(src-stride,h,w,t,x+w*16-dx,y,c),v,x,dx);
            if (t<5 && a.p[5]) v=blend(tail[(t*3+c)*area+p],v,t,5);
            if (t>=17) tail[((t-17)*3+c)*area+p]=v;
            if (!isfinite(v)) atomicExch(reinterpret_cast<U*>(a.out),1u);
            float val=(__fmul_rn(v,stddev[c])+mean[c])*255.f;
            color |= U(fmaxf(0.f,fminf(255.f,roundf(val)))) << (16-8*c);
        }
        reinterpret_cast<U*>(a.w)[t*area+p]=color;
    }
}

// Preserve the same reduction order and intermediate BF16 rounding as
// norm_rows followed by partial_rope. A warp owns one complete head.
template<int D>
__global__ void head_rope(Args a) {
    U head=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if (head>=a.p[0]) return;
    U lane=threadIdx.x%32, base=head*D;
    float ss=0;
    #pragma unroll
    for (U j=lane; j<D; j+=32) {
        float v=a.x[base+j];
        ss+=v*v;
    }
    float inv=rsqrtf(warp_sum(ss)/D+1.e-5f);
    U pos=(head/a.p[1])%a.p[2];
    constexpr U half=3*D/8;
    auto norm = [&](U i){return B(float(a.x[base+i])*inv*float(a.y[i]));};
    #pragma unroll
    for (U i=lane;i<D/2;i+=32) {
        if (i<half) {
            float2 cs = reinterpret_cast<float2*>(a.z)[pos*half+i];
            float x=norm(i), y=norm(i+half);
            a.w[base+i]=B(x*cs.x-y*cs.y);
            a.w[base+i+half]=B(x*cs.y+y*cs.x);
        } else {
            U j=i+half;
            a.w[base+j]=norm(j);
            a.w[base+j+D/8]=norm(j+D/8);
        }
    }
}

// Keep one complete joint-block row in the warp. Each lane reuses its
// 168 BF16 inputs after the reduction without rereading global memory.
__global__ void adaptive_norm(Args a) {
    constexpr U d = 5376;
    U row=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if (row>=a.p[0]) return;
    U lane=threadIdx.x%32;
    const B *x=a.x+row*d;
    const B *table=a.z+a.p[2]+reinterpret_cast<const U*>(a.w)[row]*a.p[3];
    B values[d/32];
    float ss=0;
    #pragma unroll
    for (U j=0;j<d/32;++j) {
        values[j]=x[lane+32*j];
        float v=values[j];
        ss+=v*v;
    }
    float inv=rsqrtf(warp_sum(ss)/d+1.e-5f);
    #pragma unroll
    for (U j=0;j<d/32;++j) {
        U i=lane+32*j;
        float v=B(float(values[j])*inv*float(a.y[i]));
        a.out[row*d+i]=B(v*(1.f+float(table[d+i]))+float(table[i]));
    }
}

// One CTA applies a 64 x 64 tile (64 x 128 for a full rotary head). Four warps
// share the same weight tile and each computes sixteen complete rows.
// XOR the 16-byte columns to avoid bank conflicts with power-of-two ranks.
enum class Finish { Add, Gate, Residual, Rotary };
template<int Rank, Finish Mode = Finish::Add>
__global__ void lora_up(Args arg) {
    constexpr bool Gate = Mode == Finish::Gate;
    constexpr int width = Mode == Finish::Rotary ? 128 : 64;
    constexpr int chunks = Rank / 8;
    __shared__ __align__(16) B tiles[64+width][Rank];
    int m = arg.p[0], n = arg.p[1];
    float scale = __uint_as_float(arg.p[2]);
    int start = blockIdx.x / (n/width) * 64, col = blockIdx.x % (n/width) * width;
    // SwiGLU needs corresponding columns from both halves of the
    // projection. Load two 32-column slices instead of one group of 64.
    if constexpr (Gate) col /= 2;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    #pragma unroll
    for (int i = threadIdx.x; i < (64+width)*chunks; i += 128) {
        int row = i/chunks, off = i%chunks*8;
        int feature = col + row - 64;
        if constexpr (Gate) {
            if (row >= 96) feature += n/2 - 32;
        }
        const B *src = row < 64 ? arg.x + min(m-1,start+row)*Rank
                                : arg.y + feature*Rank;
        U addr = __cvta_generic_to_shared(&tiles[row][off ^ (row%8*8)]);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(addr), "l"(src+off));
    }
    asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    float sums[width/8][4] = {};
    #pragma unroll
    for (int i = 0; i < Rank; i += 16) {
        int off = (i+lane/16*8) ^ (lane%8*8);
        U left = __cvta_generic_to_shared(&tiles[warp*16+lane%16][off]);
        U a, b, c, d;
        asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(left) : "memory");
        #pragma unroll
        for (int j = 0; j < width/8; j += 2) {
            int row = 64 + j*8 + lane%8 + lane/16*8;
            U right = __cvta_generic_to_shared(&tiles[row][(i+lane/8%2*8) ^ (lane%8*8)]);
            U e, f, g, h;
            asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                : "=r"(e), "=r"(f), "=r"(g), "=r"(h) : "r"(right) : "memory");
            mma(sums[j], a, b, c, d, e, f);
            mma(sums[j+1], a, b, c, d, g, h);
        }
    }
    // Preserve the BF16 rounding that cuBLAS performed before add_lora.
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        int row = start + warp*16 + lane/4 + r*8;
        if (row >= m) continue;
        if constexpr (Mode == Finish::Rotary) {
            // Each lane owns two adjacent features every eight columns.
            // For a 128-wide head, the matching rotary partner is six
            // fragments away, so no intermediate global write is needed.
            int c = lane%4*2;
            float vals[16][2];
            float partial[4][2] = {};
            #pragma unroll
            for (int j=0; j<16; ++j) {
                auto old = *reinterpret_cast<__nv_bfloat162 *>(arg.z + row*n + col + j*8 + c);
                vals[j][0] = B(float(old.x) + scale*float(B(sums[j][2*r])));
                vals[j][1] = B(float(old.y) + scale*float(B(sums[j][2*r+1])));
                #pragma unroll
                for (int t=0; t<2; ++t) partial[j%4][t] += vals[j][t]*vals[j][t];
            }
            // Reproduce head_rope's reduction over offsets 16,8,4,2,1.
            // A partial final warp still contains complete four-lane rows.
            U mask = 0xfu << (lane & ~3);
            float ss[2];
            #pragma unroll
            for (int t=0; t<2; ++t) {
                float v = (partial[0][t] + partial[2][t]) + (partial[1][t] + partial[3][t]);
                v += __shfl_xor_sync(mask,v,2);
                v += __shfl_xor_sync(mask,v,1);
                ss[t] = v;
            }
            float inv = rsqrtf((ss[0]+ss[1])/128.f + 1.e-5f);
            #pragma unroll
            for (int j=0; j<16; ++j) {
                auto weight = *reinterpret_cast<__nv_bfloat162 *>(arg.w+j*8+c);
                vals[j][0]=B(vals[j][0]*inv*float(weight.x));
                vals[j][1]=B(vals[j][1]*inv*float(weight.y));
            }
            #pragma unroll
            for (int j=0; j<6; ++j) {
                #pragma unroll
                for (int t=0; t<2; ++t) {
                    float2 cs = reinterpret_cast<float2 *>(arg.out)[row*48+j*8+c+t];
                    float x=vals[j][t], y=vals[j+6][t];
                    vals[j][t]=x*cs.x-y*cs.y;
                    vals[j+6][t]=x*cs.y+y*cs.x;
                }
            }
            #pragma unroll
            for (int j=0; j<16; ++j)
                *reinterpret_cast<U *>(arg.z + row*n + col + j*8+c)=pair(vals[j][0],vals[j][1]);
        } else {
            #pragma unroll
            for (int j = 0; j < (Gate ? 4 : 8); ++j) {
                int x = col + j*8 + lane%4*2;
                B *y = arg.z + row*n + x;
                auto old = *reinterpret_cast<__nv_bfloat162 *>(y);
                float left = float(B(float(old.x) + scale*float(B(sums[j][2*r]))));
                float right = float(B(float(old.y) + scale*float(B(sums[j][2*r+1]))));
                if constexpr (Gate) {
                    auto gate = *reinterpret_cast<__nv_bfloat162 *>(y + n/2);
                    float l = B(float(gate.x) + scale*float(B(sums[j+4][2*r])));
                    float rgt = B(float(gate.y) + scale*float(B(sums[j+4][2*r+1])));
                    *reinterpret_cast<U *>(arg.w + row*(n/2) + x) =
                        pair(left*silu(l), right*silu(rgt));
                } else if constexpr (Mode == Finish::Residual) {
                    U start = arg.p[3] + reinterpret_cast<const U *>(arg.rows)[row]*arg.p[4];
                    auto skip = *reinterpret_cast<__nv_bfloat162 *>(arg.w + row*n + x);
                    auto gate = *reinterpret_cast<__nv_bfloat162 *>(arg.out + start + x);
                    *reinterpret_cast<U *>(arg.dest + row*n + x) =
                        pair(float(skip.x)+left*float(gate.x), float(skip.y)+right*float(gate.y));
                } else {
                    *reinterpret_cast<U *>(y) = pair(left, right);
                }
            }
        }
    }
}
