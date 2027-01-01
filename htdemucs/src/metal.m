#import "metal.h"
#import "shader.inc"

// Only access the native matrix and attention caches inside a locked pass.
@interface HTContext : NSObject
@property(strong) id<MTLCommandBuffer> cmd;
@property(strong) NSMutableDictionary *kernels;
@end
@implementation HTContext
@end

void *ht_create(void) {
    @autoreleasepool {
        id<MTLLibrary> lib = maximum_metal_library(shader_source);
        if (!lib)
            return NULL;
        HTContext *c = [HTContext new];
        c.kernels = [NSMutableDictionary new];
        for (NSString *name in lib.functionNames) {
            id<MTLComputePipelineState> pipe = maximum_metal_pipeline(lib, name);
            if (!pipe)
                return NULL;
            c.kernels[name] = pipe;
        }
        return (__bridge_retained void *)c;
    }
}
void *ht_alloc(size_t bytes, const void *data) {
    @autoreleasepool {
        id<MTLDevice> device = maximum_metal_queue().device;
        id<MTLBuffer> b = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (b && data)
            memcpy(b.contents, data, bytes);
        return (__bridge_retained void *)b;
    }
}
void ht_free(void *ptr) { CFRelease(ptr); }
void ht_copy(id<MTLBuffer> b, void *dest, size_t bytes) { memcpy(dest, b.contents, bytes); }
void ht_begin(HTContext *c) {
    @autoreleasepool {
        [maximum_metal_lock() lock];
        c.cmd = [maximum_metal_queue() commandBuffer];
    }
}
bool ht_finish(HTContext *c, bool commit) {
    @autoreleasepool {
        if (commit) {
            [c.cmd commit];
            [c.cmd waitUntilCompleted];
        }
        bool ok = c.cmd.status == MTLCommandBufferStatusCompleted;
        c.cmd = nil;
        [maximum_metal_lock() unlock];
        return ok;
    }
}
bool ht_kernel(HTContext *c, const char *name, size_t count, const uint32_t *p, size_t np,
               void *const *buffers, size_t nb) {
    @autoreleasepool {
        id<MTLComputePipelineState> pipe = c.kernels[@(name)];
        if (!pipe)
            return false;
        id<MTLComputeCommandEncoder> e = [c.cmd computeCommandEncoder];
        if (!e)
            return false;
        [e setBytes:p length:np * 4 atIndex:0];
        for (size_t i = 0; i < nb; i++)
            [e setBuffer:(__bridge id<MTLBuffer>)buffers[i] offset:0 atIndex:i + 1];
        maximum_metal_dispatch(e, pipe, count);
        [e endEncoding];
        return true;
    }
}
void ht_linear(HTContext *c, id<MTLBuffer> x, id<MTLBuffer> w, id<MTLBuffer> y, size_t m, size_t k,
               size_t n) {
    @autoreleasepool {
        [maximum_metal_kernel(m, n, k, YES, 0)
            encodeToCommandBuffer:c.cmd
                       leftMatrix:maximum_metal_view(x, m, k, k)
                      rightMatrix:maximum_metal_view(w, n, k, k)
                     resultMatrix:maximum_metal_view(y, m, n, n)];
    }
}
bool ht_attention(HTContext *c, id<MTLBuffer> q, id<MTLBuffer> k, id<MTLBuffer> v, id<MTLBuffer> y,
                  uint32_t rows, uint32_t keys, uint32_t d) {
    @autoreleasepool {
        AttentionShape shape = {
            rows, keys, 8, 8, d, 1, 0, MIN(rows, 256), (keys + 15) & ~15u, -1, 1.f / sqrtf(d)};
        return maximum_metal_encode_attention(c.cmd, q, k, v, y, shape);
    }
}
