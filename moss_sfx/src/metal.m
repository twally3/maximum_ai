#import "metal.h"
#import "shader.inc"

// Only access the native matrix and attention caches inside a locked pass.
@interface MossContext : NSObject
@property(strong) id<MTLCommandBuffer> cmd;
@property(strong) NSMutableDictionary *kernels;
@end
@implementation MossContext
@end

void *ms_create(void) {
    @autoreleasepool {
        NSError *error = nil;
        id<MTLLibrary> lib = [maximum_metal_queue().device newLibraryWithSource:@(shader_source)
                                                                        options:nil
                                                                          error:&error];
        if (!lib)
            NSLog(@"MOSS shader: %@", error);
        if (!lib)
            return NULL;
        MossContext *c = [MossContext new];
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
void *ms_alloc(size_t bytes, const void *data) {
    @autoreleasepool {
        id<MTLDevice> device = maximum_metal_queue().device;
        id<MTLBuffer> b = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (b && data)
            memcpy(b.contents, data, bytes);
        return (__bridge_retained void *)b;
    }
}
void ms_free(void *ptr) { CFRelease(ptr); }
void ms_copy(id<MTLBuffer> b, void *dest, size_t bytes) { memcpy(dest, b.contents, bytes); }
void ms_begin(MossContext *c) {
    @autoreleasepool {
        [maximum_metal_lock() lock];
        c.cmd = [maximum_metal_queue() commandBuffer];
    }
}
bool ms_finish(MossContext *c, bool commit) {
    @autoreleasepool {
        if (commit) {
            [c.cmd commit];
            [c.cmd waitUntilCompleted];
        }
        bool ok = c.cmd.status == MTLCommandBufferStatusCompleted;
        if (commit && !ok)
            NSLog(@"%@", c.cmd.error);
        c.cmd = nil;
        [maximum_metal_lock() unlock];
        return ok;
    }
}
bool ms_kernel(MossContext *c, const char *name, size_t count, const uint32_t *p, size_t np,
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

static MPSMatrix *view(id<MTLBuffer> b, size_t rows, size_t cols, bool fp16) {
    if (!fp16)
        return maximum_metal_view(b, rows, cols, cols);
    return [[MPSMatrix alloc]
        initWithBuffer:b
            descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:rows
                                                             columns:cols
                                                            rowBytes:cols * 2
                                                            dataType:MPSDataTypeFloat16]];
}
void ms_linear(MossContext *c, id<MTLBuffer> x, id<MTLBuffer> w, id<MTLBuffer> y, size_t m,
               size_t k, size_t n, bool fp16) {
    @autoreleasepool {
        [maximum_metal_kernel(m, n, k, YES, 0) encodeToCommandBuffer:c.cmd
                                                          leftMatrix:view(x, m, k, fp16)
                                                         rightMatrix:view(w, n, k, fp16)
                                                        resultMatrix:view(y, m, n, false)];
    }
}
