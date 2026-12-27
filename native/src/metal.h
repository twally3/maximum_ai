// Internal Objective-C interface for model-specific Metal kernels.
#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

// The shared queue is nil when MPS is unavailable. Hold the shared lock from
// encoding through completion when using scratch buffers or cached MPS kernels.
// The encoding helpers below never acquire it, so a model can batch operations.
id<MTLCommandQueue> maximum_metal_queue(void);
NSLock *maximum_metal_lock(void);
MTLResourceOptions maximum_metal_host_storage(void);
id<MTLLibrary> maximum_metal_library(const char *source);
id<MTLComputePipelineState> maximum_metal_pipeline(id<MTLLibrary> library, NSString *name);
void maximum_metal_dispatch(id<MTLComputeCommandEncoder> encoder,
    id<MTLComputePipelineState> pipeline, size_t count);

// The caller owns each reusable slot. Distinct operations in a command buffer
// must use distinct slots for data that is live at the same time.
id<MTLBuffer> maximum_metal_buffer(id<MTLBuffer> __strong *slot, size_t length,
    MTLResourceOptions options);
MPSMatrix *maximum_metal_view(id<MTLBuffer> data, size_t rows, size_t cols, size_t stride);
MPSMatrix *maximum_metal_matrix(const float *data, size_t rows, size_t cols,
    size_t stride, BOOL copy, id<MTLBuffer> __strong *slot);
MPSMatrixMultiplication *maximum_metal_kernel(size_t m, size_t n, size_t k, BOOL transpose, float beta);
BOOL maximum_metal_finish(id<MTLCommandBuffer> command, MPSMatrix *result,
    float *output, size_t rows, size_t cols, size_t stride);

// Matches the shader layout in attention.metal. Queries and output are
// row-major. Keys and values are packed by KV head.
typedef struct {
    uint32_t rows, keys, heads, kv_heads, dim, groups, start, tile, score_stride;
    int32_t causal;
    float scale;
} AttentionShape;

BOOL maximum_metal_encode_attention(id<MTLCommandBuffer> command, id<MTLBuffer> q,
    id<MTLBuffer> pk, id<MTLBuffer> pv, id<MTLBuffer> out, AttentionShape shape);
