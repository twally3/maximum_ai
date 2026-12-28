#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <string.h>

// The Rust side owns tensor lifetimes and serializes this context. Command
// buffers retain resources until execution finishes. Buffers may be recycled
// after their last encoded use, with barriers between dependent dispatches.
@interface QMetal : NSObject
@property(nonatomic,strong) id<MTLDevice> device;
@property(nonatomic,strong) id<MTLCommandQueue> queue;
@property(nonatomic,strong) id<MTLLibrary> library;
@property(nonatomic,strong) id<MTLCommandBuffer> command;
@property(nonatomic,strong) id<MTLComputeCommandEncoder> encoder;
@property(nonatomic,strong) NSMutableDictionary *pipelines;
@property(nonatomic,strong) NSMutableDictionary *matmuls;
@property(nonatomic,strong) NSString *error;
@property(nonatomic,strong) NSMutableArray *pending;
@property(nonatomic) unsigned operations;
@end
@implementation QMetal
@end

static void endCompute(QMetal *c) {
    if (c.encoder) { [c.encoder endEncoding]; c.encoder=nil; }
}
static id<MTLCommandBuffer> command(QMetal *c) {
    if (!c.command) c.command=[c.queue commandBuffer];
    return c.command;
}
static id<MTLComputeCommandEncoder> compute(QMetal *c) {
    if (!c.encoder) c.encoder=[command(c) computeCommandEncoder];
    return c.encoder;
}
static void submit(QMetal *c) {
    if (!c.command) return;
    endCompute(c);
    id<MTLCommandBuffer> cmd=c.command;
    c.command=nil;c.operations=0;
    [cmd commit];[c.pending addObject:cmd];
}
static int finish(QMetal *c) {
    submit(c);
    for (id<MTLCommandBuffer> cmd in c.pending) {
        [cmd waitUntilCompleted];
        if (cmd.status==MTLCommandBufferStatusError) {
            c.error=cmd.error.localizedDescription;[c.pending removeAllObjects];return 0;
        }
    }
    [c.pending removeAllObjects];
    return 1;
}
void *qt_metal_create(const char *source, char *error, size_t errorSize) {
    @autoreleasepool {
        QMetal *c=[QMetal new];
        // Prefer the dedicated AMD GPU to an Intel integrated GPU. Apple
        // silicon normally exposes a single unified-memory device.
        for (id<MTLDevice> d in MTLCopyAllDevices()) {
            if (!MPSSupportsMTLDevice(d)) continue;
            if (![d supportsFamily:MTLGPUFamilyMac2] && ![d supportsFamily:MTLGPUFamilyApple4]) continue;
            if (!c.device || (c.device.lowPower && !d.lowPower)) c.device=d;
        }
        if (!c.device) {
            snprintf(error,errorSize,"No Metal compute device is available"); return NULL;
        }
        MTLCompileOptions *options=[MTLCompileOptions new];
        options.fastMathEnabled=NO;
        options.languageVersion=MTLLanguageVersion2_3;
        NSError *e=nil;
        c.library=[c.device newLibraryWithSource:[NSString stringWithUTF8String:source] options:options error:&e];
        if (!c.library) {
            snprintf(error,errorSize,"%s",e.localizedDescription.UTF8String); return NULL;
        }
        c.queue=[c.device newCommandQueue];
        c.pipelines=[NSMutableDictionary new]; c.matmuls=[NSMutableDictionary new];c.pending=[NSMutableArray new];
        // Compile before execution so missing/unsupported kernels cannot
        // cause a partly-executed inference followed by a silent CPU fallback.
        for (NSString *name in c.library.functionNames) {
            id<MTLFunction> f=[c.library newFunctionWithName:name];
            id<MTLComputePipelineState> p=[c.device newComputePipelineStateWithFunction:f error:&e];
            if (!p) { snprintf(error,errorSize,"%s: %s",name.UTF8String,e.localizedDescription.UTF8String); return NULL; }
            c.pipelines[name]=p;
        }
        return (__bridge_retained void*)c;
    }
}
const char *qt_metal_name(void *ctx) { return ((__bridge QMetal*)ctx).device.name.UTF8String; }
const char *qt_metal_error(void *ctx) { return ((__bridge QMetal*)ctx).error.UTF8String; }
void *qt_metal_buffer(void *ctx, const void *bytes, size_t length) {
    @autoreleasepool {
        QMetal *c=(__bridge QMetal*)ctx;
        if(length>c.device.maxBufferLength) {c.error=@"Tensor exceeds the Metal device's maximum buffer length";return NULL;}
        if(bytes && length && c.device.hasUnifiedMemory) {
            id<MTLBuffer> shared=[c.device newBufferWithBytes:bytes length:length options:MTLResourceStorageModeShared];
            if(!shared) {c.error=@"Metal unified memory upload failed";return NULL;}
            return (__bridge_retained void*)shared;
        }
        id<MTLBuffer> b=[c.device newBufferWithLength:MAX(length,4) options:MTLResourceStorageModePrivate];
        if (!b) { c.error=@"Metal buffer allocation failed"; return NULL; }
        if (bytes && length) {
            MTLResourceOptions mode=c.device.hasUnifiedMemory ? MTLResourceStorageModeShared : MTLResourceStorageModeManaged;
            id<MTLBuffer> upload=[c.device newBufferWithBytes:bytes length:length options:mode];
            if (!upload) { c.error=@"Metal upload allocation failed"; return NULL; }
            if (!c.device.hasUnifiedMemory) [upload didModifyRange:NSMakeRange(0,length)];
            endCompute(c);
            id<MTLBlitCommandEncoder> blit=[command(c) blitCommandEncoder];
            [blit copyFromBuffer:upload sourceOffset:0 toBuffer:b destinationOffset:0 size:length];
            [blit endEncoding];
        }
        return (__bridge_retained void*)b;
    }
}
void qt_metal_release(void *buffer) { if (buffer) CFRelease(buffer); }
int qt_metal_read(void *ctx, void *buffer, size_t offset, void *bytes, size_t length) {
    @autoreleasepool {
        QMetal *c=(__bridge QMetal*)ctx;
        MTLResourceOptions mode=c.device.hasUnifiedMemory ? MTLResourceStorageModeShared : MTLResourceStorageModeManaged;
        id<MTLBuffer> download=[c.device newBufferWithLength:MAX(length,4) options:mode];
        if (!download) { c.error=@"Metal readback allocation failed"; return 0; }
        endCompute(c);
        id<MTLBlitCommandEncoder> blit=[command(c) blitCommandEncoder];
        [blit copyFromBuffer:(__bridge id<MTLBuffer>)buffer sourceOffset:offset toBuffer:download destinationOffset:0 size:length];
        if (!c.device.hasUnifiedMemory) [blit synchronizeResource:download];
        [blit endEncoding];
        if (!finish(c)) return 0;
        memcpy(bytes,download.contents,length); return 1;
    }
}
int qt_metal_run(void *ctx,const char *name,const void *params,size_t paramSize,void *const *buffers,const size_t *offsets,size_t count,size_t gx,size_t gy,size_t gz,size_t tx,size_t ty,size_t tz) {
    @autoreleasepool {
        QMetal *c=(__bridge QMetal*)ctx;
        id<MTLComputePipelineState> p=c.pipelines[[NSString stringWithUTF8String:name]];
        if (!p) { c.error=@"Unknown Metal kernel"; return 0; }
        if (tx*ty*tz>p.maxTotalThreadsPerThreadgroup) { c.error=@"Metal threadgroup exceeds device limit"; return 0; }
        id<MTLComputeCommandEncoder> encoder=compute(c);
        [encoder setComputePipelineState:p];
        for (size_t i=0;i<count;i++) [encoder setBuffer:(__bridge id<MTLBuffer>)buffers[i] offset:offsets[i] atIndex:i];
        [encoder setBytes:params length:paramSize atIndex:8];
        // Use threadgroups, available on AMD and Apple GPUs. Kernels guard
        // out-of-range work items in the final partially filled group.
        [encoder dispatchThreadgroups:MTLSizeMake((gx+tx-1)/tx,(gy+ty-1)/ty,(gz+tz-1)/tz) threadsPerThreadgroup:MTLSizeMake(tx,ty,tz)];
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        if (++c.operations>=128) submit(c);
        return 1;
    }
}
int qt_metal_gemm(void *ctx,void *input,size_t inputOffset,void *weight,size_t weightOffset,void *output,size_t outputOffset,size_t m,size_t n,size_t k) {
    @autoreleasepool {
        QMetal *c=(__bridge QMetal*)ctx;
        endCompute(c);
        NSString *key=[NSString stringWithFormat:@"%zu/%zu/%zu",m,n,k];
        MPSMatrixMultiplication *op=c.matmuls[key];
        if (!op) {
            op=[[MPSMatrixMultiplication alloc] initWithDevice:c.device transposeLeft:NO transposeRight:YES resultRows:m resultColumns:n interiorColumns:k alpha:1 beta:0];
            c.matmuls[key]=op;
        }
        MPSMatrixDescriptor *xd=[MPSMatrixDescriptor matrixDescriptorWithRows:m columns:k rowBytes:k*4 dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor *wd=[MPSMatrixDescriptor matrixDescriptorWithRows:n columns:k rowBytes:k*4 dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor *yd=[MPSMatrixDescriptor matrixDescriptorWithRows:m columns:n rowBytes:n*4 dataType:MPSDataTypeFloat32];
        MPSMatrix *x=[[MPSMatrix alloc] initWithBuffer:(__bridge id<MTLBuffer>)input offset:inputOffset descriptor:xd];
        MPSMatrix *w=[[MPSMatrix alloc] initWithBuffer:(__bridge id<MTLBuffer>)weight offset:weightOffset descriptor:wd];
        MPSMatrix *y=[[MPSMatrix alloc] initWithBuffer:(__bridge id<MTLBuffer>)output offset:outputOffset descriptor:yd];
        [op encodeToCommandBuffer:command(c) leftMatrix:x rightMatrix:w resultMatrix:y];
        if (++c.operations>=128) submit(c);
        return 1;
    }
}
unsigned qt_metal_width(void *ctx, const char *name) {
    QMetal *c=(__bridge QMetal*)ctx;
    return (unsigned)[c.pipelines[@(name)] threadExecutionWidth];
}
