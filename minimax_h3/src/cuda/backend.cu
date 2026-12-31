#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <nvjpeg.h>
#include <cstdio>
#include <cstring>
#include <cstdint>

using B = __nv_bfloat16;
#include "attention.cuh"
#include "kernels.cuh"

static bool check(cudaError_t error) {
    if (error == cudaSuccess) return true;
    fprintf(stderr, "H3 CUDA: %s\n", cudaGetErrorString(error));
    return false;
}
static bool check(cublasStatus_t error) {
    if (error == CUBLAS_STATUS_SUCCESS) return true;
    fprintf(stderr, "H3 cuBLAS: %s\n", cublasGetStatusString(error));
    return false;
}

extern "C" bool h3_cuda_info(size_t *available, size_t *total) {
    int device, major, pools;
    if (!check(cudaGetDevice(&device)) ||
        !check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device)) ||
        !check(cudaDeviceGetAttribute(&pools, cudaDevAttrMemoryPoolsSupported, device))) return false;
    return major >= 8 && pools && check(cudaMemGetInfo(available, total));
}

// The audio worker has its own stream and BLAS handle. All temporary
// compute and recycling on a worker are ordered by its compute stream.
// Fresh uploads can overlap unrelated work on the transfer stream.
struct Context {
    cublasHandle_t handle = nullptr;
    cudaStream_t stream = nullptr;
    cudaStream_t transfer = nullptr;
    float *scratch = nullptr;
    size_t capacity = 0;
    bool reserve(size_t count) {
        if (count <= capacity) return true;
        if (scratch && !check(cudaFreeAsync(scratch,stream))) return false;
        scratch = nullptr;
        capacity = 0;
        if (!check(cudaMallocAsync(&scratch,count*sizeof(float),stream))) return false;
        capacity = count;
        return true;
    }
    bool start() {
        if (handle) return true;
        if (!check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking)) ||
            !check(cudaStreamCreateWithFlags(&transfer,cudaStreamNonBlocking)) ||
            !check(cublasCreate(&handle)) || !check(cublasSetStream(handle,stream))) {
            close();
            return false;
        }
        return true;
    }
    void close() {
        if (scratch) check(cudaFreeAsync(scratch,stream));
        scratch = nullptr;
        capacity = 0;
        if (handle) cublasDestroy(handle);
        if (stream) cudaStreamDestroy(stream);
        if (transfer) cudaStreamDestroy(transfer);
        transfer = nullptr;
        handle = nullptr;
        stream = nullptr;
    }
    ~Context() { close(); }
};
static thread_local Context ctx;

// Two staging slots let file reads overlap the preceding H2D and kernels.
// The event protects the CPU's next write without draining the compute queue.
struct Slot {
    void *ptr = nullptr;
    size_t capacity = 0;
    cudaEvent_t ready = nullptr;
    cudaEvent_t issued = nullptr;
    B *packed = nullptr;
    size_t packed_capacity = 0;

    // Only streamed matrices reuse this allocation. Its last consumer
    // is the expansion kernel, never the subsequent matrix multiplication.
    void release_packed() {
        if (packed) check(cudaFreeAsync(packed,ctx.stream));
        packed = nullptr;
        packed_capacity = 0;
    }
    bool begin_copy() {
        if (!issued && !check(cudaEventCreateWithFlags(&issued,cudaEventDisableTiming))) return false;
        return check(cudaStreamWaitEvent(ctx.transfer,issued));
    }
    bool copy(B *dest, const void *src, size_t bytes) {
        return check(cudaMemcpyAsync(dest,src,bytes,cudaMemcpyHostToDevice,ctx.transfer)) &&
            check(cudaEventRecord(ready,ctx.transfer)) &&
            check(cudaStreamWaitEvent(ctx.stream,ready));
    }

    void *acquire(size_t bytes) {
        if (!ready && !check(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming))) return nullptr;
        if (!check(cudaEventSynchronize(ready))) return nullptr;
        if (capacity < bytes) {
            if (ptr) cudaFreeHost(ptr);
            capacity = 0;
            ptr = nullptr;
            if (!check(cudaMallocHost(&ptr,bytes))) return nullptr;
            // File-backed uploads can reuse this initialized scratch without
            // touching every cache line once more before pread.
            memset(ptr,0,bytes);
            capacity = bytes;
        }
        return ptr;
    }
    void close() {
        release_packed();
        if (ptr) cudaFreeHost(ptr);
        if (ready) cudaEventDestroy(ready);
        if (issued) cudaEventDestroy(issued);
        *this = {};
    }
};
static thread_local Slot slots[2];
static thread_local int slot;
extern "C" void *h3_stage(size_t bytes) {
    slot ^= 1;
    return slots[slot].acquire(bytes);
}
// Allocate on the stream that first writes the new buffer. Its wait on
// issued bounds how far allocations can run ahead of compute. The reverse
// wait makes every later use (including cudaFreeAsync) safe on ctx.stream.
extern "C" B *h3_upload_new(size_t bytes) {
    Slot &s = slots[slot];
    B *ptr = nullptr;
    if (bytes > s.capacity || !s.begin_copy() || !check(cudaMallocAsync(&ptr,bytes,ctx.transfer))) return nullptr;
    if (!s.copy(ptr,s.ptr,bytes) ||
        !check(cudaEventRecord(s.issued,ctx.stream))) {
        check(cudaStreamSynchronize(ctx.transfer));
        check(cudaFreeAsync(ptr,ctx.transfer));
        return nullptr;
    }
    return ptr;
}
// Long-lived packed weights can be read directly by the DMA engine.
// Host pinning is optional. Fall back to pageable RAM on allocation failure.
extern "C" B *h3_host_cache(size_t bytes) {
    B *data = nullptr;
    cudaError_t status = cudaMallocHost(&data,bytes);
    if (status == cudaErrorMemoryAllocation) {
        cudaGetLastError();
        return nullptr;
    }
    if (!check(status)) return nullptr;
    memset(data,0,bytes);
    return data;
}
extern "C" void h3_host_release(B *data) {
    check(cudaStreamSynchronize(ctx.transfer));
    check(cudaFreeHost(data));
}

// Keep the two spill slots bounded independently of the CUDA memory pool.
extern "C" bool h3_expand_upload(B *dest, U groups, U d, const void *source) {
    if (source) slot ^= 1;
    Slot &s = slots[slot];
    size_t bytes = size_t(groups)*36;
    if (source) {
        if (!s.ready && !check(cudaEventCreateWithFlags(&s.ready,cudaEventDisableTiming))) return false;
        // No CPU write to this slot. Queue the dependency on the GPU.
        if (!check(cudaStreamWaitEvent(ctx.transfer,s.ready))) return false;
    } else {
        if (bytes > s.capacity) return false;
        source = s.ptr;
    }
    if (!s.begin_copy()) return false;
    if (s.packed_capacity < bytes) {
        if (s.packed && !check(cudaFreeAsync(s.packed,ctx.transfer))) return false;
        s.packed = nullptr;
        s.packed_capacity = 0;
        if (!check(cudaMallocAsync(&s.packed,bytes,ctx.transfer))) return false;
        s.packed_capacity = bytes;
    }
    if (!s.copy(s.packed,source,bytes)) {
        check(cudaStreamSynchronize(ctx.transfer));
        return false;
    }
    Args a{};
    a.x = s.packed;
    a.y = dest;
    a.p[0] = groups;
    a.p[1] = d;
    quantize<false><<<(groups+255)/256,256,0,ctx.stream>>>(a);
    return check(cudaPeekAtLastError()) && check(cudaEventRecord(s.issued,ctx.stream));
}
extern "C" void h3_clear_spill() {
    for (auto &s : slots) s.release_packed();
}

// Updating an existing allocation must follow prior uses on the compute stream.
extern "C" bool h3_upload(B *dest, size_t offset, size_t bytes) {
    Slot &s = slots[slot];
    return bytes <= s.capacity &&
        check(cudaMemcpyAsync(dest+offset,s.ptr,bytes,cudaMemcpyHostToDevice,ctx.stream)) &&
        check(cudaEventRecord(s.ready,ctx.stream));
}
extern "C" bool h3_read(B *dest, const B *src, size_t bytes) {
    return check(cudaMemcpyAsync(dest,src,bytes,cudaMemcpyDeviceToHost,ctx.stream)) &&
        check(cudaStreamSynchronize(ctx.stream));
}
extern "C" bool h3_gpu_start() {
    size_t available,total;
    return h3_cuda_info(&available,&total) && ctx.start();
}
extern "C" void h3_cuda_stop() {
    for (auto &s : slots) s.close();
    ctx.close();
}
extern "C" bool h3_gpu_submit(bool sync) {
    return check(cudaGetLastError()) && (!sync || check(cudaStreamSynchronize(ctx.stream)));
}
extern "C" size_t h3_gpu_bytes() {
    size_t available=0,total=0;
    return check(cudaMemGetInfo(&available,&total)) ? total-available : 0;
}
extern "C" B *h3_gpu_alloc(size_t bytes) {
    B *ptr = nullptr;
    return check(cudaMallocAsync(&ptr,bytes,ctx.stream)) ? ptr : nullptr;
}
extern "C" void h3_release_obj(void *ptr) {
    check(cudaFreeAsync(ptr,ctx.stream));
}

extern "C" bool h3_cuda_run(const char *name, B **buffers, size_t count,
                             const U *params, size_t bytes, size_t groups, size_t threads) {
    Args a{};
    if (count>7 || bytes>sizeof(a.p)) return false;
    B **fields[] = {&a.x,&a.y,&a.z,&a.w,&a.out,&a.rows,&a.dest};
    for (int i=0;i<count;i++) *fields[i]=buffers[i];
    memcpy(a.p,params,bytes);
    if (!strcmp(name,"copy_rows"))
        return check(cudaMemcpyAsync(a.y+a.p[2],a.x+a.p[1],a.p[0]*sizeof(B),cudaMemcpyDeviceToDevice,ctx.stream));
    #define LAUNCH(label, fn) if (!strcmp(name,#label)) { \
        fn<<<groups,threads,0,ctx.stream>>>(a); return check(cudaPeekAtLastError()); }
    LAUNCH(norm_rows, norm_rows)
    LAUNCH(norm_rope, norm_rope)
    LAUNCH(head_rope64, head_rope<64>)
    LAUNCH(head_rope128, head_rope<128>)
    if (a.p[1] == 5376) { LAUNCH(adaptive_norm, adaptive_norm) }
    LAUNCH(group_silu, group_silu)
    LAUNCH(row_drift, row_drift)
    LAUNCH(stitch, stitch)
    LAUNCH(compress8, quantize<true>)
    LAUNCH(expand8, quantize<false>)
    LAUNCH(lora_up64, lora_up<64>)
    LAUNCH(lora_up128, lora_up<128>)
    LAUNCH(lora_gate64, (lora_up<64,Finish::Gate>))
    LAUNCH(lora_gate128, (lora_up<128,Finish::Gate>))
    LAUNCH(lora_rotary64, (lora_up<64,Finish::Rotary>))
    LAUNCH(lora_rotary128, (lora_up<128,Finish::Rotary>))
    LAUNCH(lora_residual64, (lora_up<64,Finish::Residual>))
    LAUNCH(lora_residual128, (lora_up<128,Finish::Residual>))
    #define MAP(op) LAUNCH(op, map_kernel<op>)
    MAP(element)
    MAP(split3)
    MAP(packed_swiglu)
    MAP(rotate_pairs)
    MAP(partial_rope)
    MAP(modulation)
    MAP(voxels)
    MAP(final_plane)
    MAP(reuse_residual)
    MAP(add_lora)
    #undef MAP
    #undef LAUNCH
    return false;
}

extern "C" bool h3_cuda_attention(const B *q, const B *k, const B *v, B *out,
                                   const U *limits, int n, int m, int h, int g, int d, int batch) {
    dim3 grid((n+63)/64,h,batch);
    #define ATTEND(width,masked) attention<width,masked><<<grid,128,0,ctx.stream>>>(q,k,v,out,limits,n,m,h,g)
    if (d==128 && limits) ATTEND(128,true);
    else if (d==128) ATTEND(128,false);
    else if (d==72 && limits) ATTEND(72,true);
    else if (d==72) ATTEND(72,false);
    else if (d==64 && !limits) ATTEND(64,false);
    else return false;
    #undef ATTEND
    return check(cudaPeekAtLastError());
}

// Row-major X W^T is the column-major product W^T X with dimensions N,M,K.
extern "C" bool h3_cuda_linear(const B *x, const B *w, const B *b, B *y, int m, int n, int k) {
    const float one=1, zero=0;
    if (!check(cublasGemmEx(ctx.handle,CUBLAS_OP_T,CUBLAS_OP_N,n,m,k,
        &one,w,CUDA_R_16BF,k,x,CUDA_R_16BF,k,&zero,y,CUDA_R_16BF,n,
        CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT))) return false;
    if (b) {
        Args a{};
        a.x=const_cast<B *>(b);
        a.y=y;
        a.p[0]=m*n;
        a.p[1]=n;
        map_kernel<bias><<<(a.p[0]+255)/256,256,0,ctx.stream>>>(a);
    }
    return check(cudaPeekAtLastError());
}

// Host-facing FP32 projections for audio, timesteps and velocity heads.
extern "C" bool h3_sgemm(const float *x,const float *w,float *y,int m,int n,int k) {
    if (!ctx.start()) return false;
    size_t a=size_t(m)*k, b=size_t(n)*k, c=size_t(m)*n;
    if (!ctx.reserve(a+b+c)) return false;
    float *p=ctx.scratch;
    const float one=1, zero=0;
    bool ok=check(cudaMemcpyAsync(p,x,a*4,cudaMemcpyHostToDevice,ctx.stream)) &&
        check(cudaMemcpyAsync(p+a,w,b*4,cudaMemcpyHostToDevice,ctx.stream)) &&
        check(cublasSgemm(ctx.handle,CUBLAS_OP_T,CUBLAS_OP_N,n,m,k,&one,p+a,k,p,k,&zero,p+a+b,n)) &&
        check(cudaMemcpyAsync(y,p+a+b,c*4,cudaMemcpyDeviceToHost,ctx.stream));
    return check(cudaStreamSynchronize(ctx.stream)) && ok;
}

// Decode into the same padded BGR rows as a top-down 24-bit DIB. nvJPEG
// ships with the CUDA Toolkit and works before the inference queue starts.
extern "C" bool h3_jpeg(const unsigned char *src, size_t len, int *width,
                        int *height, unsigned char *dest, size_t capacity) {
    nvjpegHandle_t handle = nullptr;
    nvjpegJpegState_t state = nullptr;
    nvjpegChromaSubsampling_t subsampling;
    nvjpegImage_t image{};
    int components, w[NVJPEG_MAX_COMPONENT], h[NVJPEG_MAX_COMPONENT];
    if (nvjpegCreateSimple(&handle) != NVJPEG_STATUS_SUCCESS) return false;
    bool ok = nvjpegGetImageInfo(handle, src, len, &components, &subsampling, w, h)
                  == NVJPEG_STATUS_SUCCESS &&
              w[0] > 0 && h[0] > 0 && w[0] <= 32768 && h[0] <= 32768;
    if (ok && !dest) {
        *width = w[0];
        *height = h[0];
    } else if (ok) {
        image.pitch[0] = (w[0]*3 + 3) & ~3;
        size_t bytes = image.pitch[0]*h[0];
        ok = *width == w[0] && *height == h[0] && capacity == bytes &&
             nvjpegJpegStateCreate(handle, &state) == NVJPEG_STATUS_SUCCESS &&
             check(cudaMalloc(&image.channel[0], bytes)) &&
             nvjpegDecode(handle, state, src, len, NVJPEG_OUTPUT_BGRI, &image, nullptr)
                 == NVJPEG_STATUS_SUCCESS &&
             check(cudaMemcpy(dest, image.channel[0], bytes, cudaMemcpyDeviceToHost));
    }
    if (image.channel[0]) cudaFree(image.channel[0]);
    if (state) nvjpegJpegStateDestroy(state);
    nvjpegDestroy(handle);
    return ok;
}

// Preserve FP32 arithmetic at the diffusion boundaries. Only the narrow
// latents and velocities cross PCIe. The hidden state stays on the GPU.
__global__ void widen(const B *src, float *dst, int len) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < len) dst[i] = float(src[i]);
}
template<class T>
__global__ void add_bias(const float *src, const float *bias, T *dst, int len, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < len) dst[i] = T(src[i] + bias[i % n]);
}
extern "C" bool h3_cuda_project(bool input, const void *x, const float *w,
                                const float *bias, void *y, size_t offset,
                                int m, int n, int k) {
    if (!ctx.reserve(size_t(m) * (input ? n : k))) return false;
    const float *src = static_cast<const float *>(x);
    float *dst = static_cast<float *>(y);
    if (input) {
        dst = ctx.scratch;
    } else {
        widen<<<(m*k+255)/256,256,0,ctx.stream>>>(static_cast<const B *>(x),ctx.scratch,m*k);
        src = ctx.scratch;
    }
    const float one = 1, zero = 0;
    if (!check(cublasSgemm(ctx.handle,CUBLAS_OP_T,CUBLAS_OP_N,n,m,k,
                           &one,w,k,src,k,&zero,dst,n))) return false;
    if (input) {
        add_bias<<<(m*n+255)/256,256,0,ctx.stream>>>(dst,bias,static_cast<B *>(y)+offset,m*n,n);
    } else {
        add_bias<<<(m*n+255)/256,256,0,ctx.stream>>>(dst,bias,dst,m*n,n);
    }
    return check(cudaPeekAtLastError());
}
