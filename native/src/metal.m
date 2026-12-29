// Shared Apple device, matrix operations and tiled attention.
#import "metal.h"
#include "shader.inc"
#include <string.h>
#include <mach/mach.h>
#include <sys/sysctl.h>

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static NSLock *lock;
static NSMutableDictionary<NSString *, MPSMatrixMultiplication *> *kernels;
static id<MTLBuffer> gemmLeft, gemmRight, gemmResult;
static id<MTLBuffer> queryInput, keyInput, valueInput, attentionResult;
static id<MTLBuffer> packedQueries, packedKeys, packedValues, tileScores, tileProduct;

static void initialize(void) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        device = MTLCreateSystemDefaultDevice();
        if (device && MPSSupportsMTLDevice(device)) {
            queue = [device newCommandQueue];
            lock = [NSLock new]; kernels = [NSMutableDictionary new];
        } else { device = nil; }
    });
}
int maximum_metal_available(void) { initialize(); return queue != nil; }
const char *maximum_metal_name(void) { initialize(); return device ? device.name.UTF8String : "CPU"; }

// Snapshot only. The working set recommendation is for Metal resources,
// whereas available memory is a system-wide estimate including file cache.
struct maximum_memory {
    uint64_t physical, recommended, available;
    int32_t pressure;
    bool unified;
};
bool maximum_metal_memory(struct maximum_memory *out) {
    initialize();
    if (!device) return false;
    out->physical = NSProcessInfo.processInfo.physicalMemory;
    out->recommended = device.recommendedMaxWorkingSetSize;
    out->unified = device.hasUnifiedMemory;
    size_t n = sizeof(out->pressure);
    if (sysctlbyname("kern.memorystatus_vm_pressure_level", &out->pressure, &n, NULL, 0))
        out->pressure = 0;
    vm_statistics64_data_t vm;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    mach_port_t host = mach_host_self();
    kern_return_t status = host_statistics64(host, HOST_VM_INFO64, (host_info64_t)&vm, &count);
    mach_port_deallocate(mach_task_self(), host);
    if (status == KERN_SUCCESS)
        out->available = ((uint64_t)vm.free_count + vm.external_page_count - vm.speculative_count) * vm_page_size;
    return true;
}

id<MTLCommandQueue> maximum_metal_queue(void) { initialize(); return queue; }
NSLock *maximum_metal_lock(void) { initialize(); return lock; }

id<MTLLibrary> maximum_metal_library(const char *source) {
    MTLCompileOptions *options = [MTLCompileOptions new];
    options.fastMathEnabled = NO;
    options.languageVersion = MTLLanguageVersion2_2;
    NSError *error = nil;
    id<MTLLibrary> library = [device newLibraryWithSource:[NSString stringWithUTF8String:source]
        options:options error:&error];
    if (!library)
        fprintf(stderr, "Metal shader compilation failed: %s\n", error.localizedDescription.UTF8String);
    return library;
}

id<MTLComputePipelineState> maximum_metal_pipeline(id<MTLLibrary> library, NSString *name) {
    id<MTLFunction> function = [library newFunctionWithName:name];
    if (!function) {
        fprintf(stderr, "Missing Metal function: %s\n", name.UTF8String);
        return nil;
    }
    NSError *error = nil;
    id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:function error:&error];
    if (!pipeline)
        fprintf(stderr, "Metal pipeline %s failed: %s\n", name.UTF8String, error.localizedDescription.UTF8String);
    return pipeline;
}

MTLResourceOptions maximum_metal_host_storage(void) {
    return device.hasUnifiedMemory ? MTLResourceStorageModeShared : MTLResourceStorageModeManaged;
}
id<MTLBuffer> maximum_metal_buffer(id<MTLBuffer> __strong *slot, size_t length, MTLResourceOptions options) {
    if (length > device.maxBufferLength) return nil;
    id<MTLBuffer> old = *slot;
    if (!old || old.length < length || old.storageMode != (options & MTLResourceStorageModeMask)>>MTLResourceStorageModeShift) {
        size_t capacity = MIN(device.maxBufferLength, (length + length/8 + 65535) & ~(size_t)65535);
        old = [device newBufferWithLength:capacity options:options];
        *slot = old;
    }
    return old;
}
MPSMatrix *maximum_metal_view(id<MTLBuffer> data, size_t rows, size_t cols, size_t stride) {
    if (!data) return nil;
    MPSMatrixDescriptor *descriptor = [MPSMatrixDescriptor matrixDescriptorWithRows:rows
        columns:cols rowBytes:stride*sizeof(float) dataType:MPSDataTypeFloat32];
    return [[MPSMatrix alloc] initWithBuffer:data descriptor:descriptor];
}
MPSMatrix *maximum_metal_matrix(const float *data, size_t rows, size_t cols,
                         size_t stride, BOOL copy, id<MTLBuffer> __strong *slot) {
    size_t packed = (cols + 15) & ~(size_t)15;
    id<MTLBuffer> storage = maximum_metal_buffer(slot, rows*packed*sizeof(float), maximum_metal_host_storage());
    if (!storage) return nil;
    if (copy) {
        float *target = storage.contents;
        for (size_t r=0;r<rows;++r) {
            memcpy(target+r*packed,data+r*stride,cols*sizeof(float));
            if (packed>cols) memset(target+r*packed+cols,0,(packed-cols)*sizeof(float));
        }
        if (storage.storageMode==MTLStorageModeManaged)
            [storage didModifyRange:NSMakeRange(0,rows*packed*sizeof(float))];
    }
    return maximum_metal_view(storage,rows,cols,packed);
}
MPSMatrixMultiplication *maximum_metal_kernel(size_t m,size_t n,size_t k,BOOL transpose,float beta) {
    NSString *key=[NSString stringWithFormat:@"%zu/%zu/%zu/%d/%g",m,n,k,transpose,beta];
    MPSMatrixMultiplication *op=kernels[key];
    if (!op) {
        op=[[MPSMatrixMultiplication alloc] initWithDevice:device transposeLeft:NO
            transposeRight:transpose resultRows:m resultColumns:n interiorColumns:k alpha:1 beta:beta];
        if (kernels.count>256) [kernels removeAllObjects];
        kernels[key]=op;
    }
    op.batchStart=0; op.batchSize=1;
    return op;
}
BOOL maximum_metal_finish(id<MTLCommandBuffer> command,MPSMatrix *result,float *c,size_t m,size_t n,size_t ldc) {
    if (result.data.storageMode==MTLStorageModeManaged) {
        id<MTLBlitCommandEncoder> blit=[command blitCommandEncoder];
        if (!blit) return NO;
        [blit synchronizeResource:result.data]; [blit endEncoding];
    }
    [command commit]; [command waitUntilCompleted];
    if (command.status!=MTLCommandBufferStatusCompleted) return NO;
    const float *source=result.data.contents;
    size_t stride=result.rowBytes/sizeof(float);
    for (size_t r=0;r<m;++r) memcpy(c+r*ldc,source+r*stride,n*sizeof(float));
    return YES;
}
int maximum_metal_gemm(const float *a,const float *b,float *c,
                   size_t m,size_t n,size_t k,int transpose_b,
                   size_t lda,size_t ldb,size_t ldc,float beta) {
    initialize(); if (!queue) return 0;
    @autoreleasepool {
        [lock lock];
        MPSMatrix *left=maximum_metal_matrix(a,m,k,lda,YES,&gemmLeft);
        MPSMatrix *right=maximum_metal_matrix(b,transpose_b?n:k,transpose_b?k:n,ldb,YES,&gemmRight);
        MPSMatrix *result=maximum_metal_matrix(c,m,n,ldc,beta!=0,&gemmResult);
        id<MTLCommandBuffer> command=[queue commandBuffer];
        BOOL ok=left&&right&&result&&command;
        if (ok) {
            [maximum_metal_kernel(m,n,k,transpose_b!=0,beta) encodeToCommandBuffer:command
                leftMatrix:left rightMatrix:right resultMatrix:result];
            ok=maximum_metal_finish(command,result,c,m,n,ldc);
        }
        [lock unlock]; return ok;
    }
}

static id<MTLComputePipelineState> packQ, packKV, softmax, unpack;

static BOOL attentionInitialize(void) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        id<MTLLibrary> library = maximum_metal_library(shader_source);
        if (!library) return;
        packQ = maximum_metal_pipeline(library, @"pack_queries");
        packKV = maximum_metal_pipeline(library, @"pack_keys_values");
        softmax = maximum_metal_pipeline(library, @"attention_softmax");
        unpack = maximum_metal_pipeline(library, @"unpack_attention");
    });
    return packQ && packKV && softmax && unpack && softmax.maxTotalThreadsPerThreadgroup >= 256;
}

static MPSMatrix *batchView(id<MTLBuffer> data,size_t rows,size_t cols,size_t stride,size_t batches) {
    if (!data) return nil;
    MPSMatrixDescriptor *descriptor=[MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:cols
        matrices:batches rowBytes:stride*sizeof(float) matrixBytes:rows*stride*sizeof(float)
        dataType:MPSDataTypeFloat32];
    return [[MPSMatrix alloc] initWithBuffer:data descriptor:descriptor];
}
void maximum_metal_dispatch(id<MTLComputeCommandEncoder> encoder,id<MTLComputePipelineState> pipeline,size_t count) {
    [encoder setComputePipelineState:pipeline];
    [encoder dispatchThreads:MTLSizeMake(count,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
}
BOOL maximum_metal_encode_attention(id<MTLCommandBuffer> command,id<MTLBuffer> q,
    id<MTLBuffer> pk,id<MTLBuffer> pv,id<MTLBuffer> out,AttentionShape shape) {
    if (!attentionInitialize()) return NO;
    size_t rows=shape.rows,keys=shape.keys,heads=shape.heads,kv=shape.kv_heads,dim=shape.dim;
    size_t groups=shape.groups,maxTile=MIN(rows,(size_t)256),stride=shape.score_stride;
    id<MTLBuffer> pq=maximum_metal_buffer(&packedQueries,heads*maxTile*dim*4,MTLResourceStorageModePrivate);
    id<MTLBuffer> scores=maximum_metal_buffer(&tileScores,heads*maxTile*stride*4,MTLResourceStorageModePrivate);
    id<MTLBuffer> product=maximum_metal_buffer(&tileProduct,heads*maxTile*dim*4,MTLResourceStorageModePrivate);
    if (!pq||!scores||!product) return NO;
    for (size_t start=0;start<rows;start+=maxTile) {
        size_t tile=MIN(maxTile,rows-start), packedRows=groups*tile;
        shape.start=(uint32_t)start;shape.tile=(uint32_t)tile;
        id<MTLComputeCommandEncoder> encoder=[command computeCommandEncoder];
        if (!encoder) { return NO; }
        [encoder setBuffer:q offset:0 atIndex:0]; [encoder setBuffer:pq offset:0 atIndex:1];
        [encoder setBytes:&shape length:sizeof(shape) atIndex:2];
        maximum_metal_dispatch(encoder,packQ,heads*tile*dim); [encoder endEncoding];
        MPSMatrix *query=batchView(pq,packedRows,dim,dim,kv);
        MPSMatrix *key=batchView(pk,keys,dim,dim,kv);
        MPSMatrix *score=batchView(scores,packedRows,keys,stride,kv);
        MPSMatrixMultiplication *dot=maximum_metal_kernel(packedRows,keys,dim,YES,0);
        dot.batchSize=kv;
        [dot encodeToCommandBuffer:command leftMatrix:query rightMatrix:key resultMatrix:score];
        encoder=[command computeCommandEncoder];
        if (!encoder) { return NO; }
        [encoder setComputePipelineState:softmax];
        [encoder setBuffer:scores offset:0 atIndex:0];
        [encoder setBytes:&shape length:sizeof(shape) atIndex:1];
        [encoder dispatchThreadgroups:MTLSizeMake(heads*tile,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        [encoder endEncoding];
        MPSMatrix *value=batchView(pv,keys,dim,dim,kv);
        MPSMatrix *weighted=batchView(product,packedRows,dim,dim,kv);
        MPSMatrixMultiplication *sum=maximum_metal_kernel(packedRows,dim,keys,NO,0);
        sum.batchSize=kv;
        [sum encodeToCommandBuffer:command leftMatrix:score rightMatrix:value resultMatrix:weighted];
        encoder=[command computeCommandEncoder];
        if (!encoder) { return NO; }
        [encoder setBuffer:product offset:0 atIndex:0]; [encoder setBuffer:out offset:0 atIndex:1];
        [encoder setBytes:&shape length:sizeof(shape) atIndex:2];
        maximum_metal_dispatch(encoder,unpack,heads*tile*dim); [encoder endEncoding];
    }
    return YES;
}
int maximum_metal_attention(const float *q,const float *k,const float *v,float *out,
                         size_t rows,size_t keys,size_t heads,size_t kv,size_t dim,
                         int64_t causal,float scale) {
    initialize(); if (!queue) return 0;
    @autoreleasepool {
        [lock lock];
        if (!attentionInitialize()) { [lock unlock];return 0; }
        size_t groups=heads/kv, maxTile=MIN(rows,(size_t)256), stride=(keys+15)&~(size_t)15;
        MPSMatrix *qs=maximum_metal_matrix(q,rows,heads*dim,heads*dim,YES,&queryInput);
        MPSMatrix *ks=maximum_metal_matrix(k,keys,kv*dim,kv*dim,YES,&keyInput);
        MPSMatrix *vs=maximum_metal_matrix(v,keys,kv*dim,kv*dim,YES,&valueInput);
        id<MTLBuffer> pk=maximum_metal_buffer(&packedKeys,kv*keys*dim*4,MTLResourceStorageModePrivate);
        id<MTLBuffer> pv=maximum_metal_buffer(&packedValues,kv*keys*dim*4,MTLResourceStorageModePrivate);
        MPSMatrix *result=maximum_metal_matrix(out,rows,heads*dim,heads*dim,NO,&attentionResult);
        id<MTLCommandBuffer> command=[queue commandBuffer];
        if (!qs||!ks||!vs||!pk||!pv||!result||!command) { [lock unlock];return 0; }
        AttentionShape shape={(uint32_t)rows,(uint32_t)keys,(uint32_t)heads,(uint32_t)kv,
            (uint32_t)dim,(uint32_t)groups,0,(uint32_t)maxTile,(uint32_t)stride,(int32_t)causal,scale};
        id<MTLComputeCommandEncoder> encoder=[command computeCommandEncoder];
        if (!encoder) { [lock unlock];return 0; }
        [encoder setBuffer:ks.data offset:0 atIndex:0]; [encoder setBuffer:vs.data offset:0 atIndex:1];
        [encoder setBuffer:pk offset:0 atIndex:2]; [encoder setBuffer:pv offset:0 atIndex:3];
        [encoder setBytes:&shape length:sizeof(shape) atIndex:4];
        maximum_metal_dispatch(encoder,packKV,kv*keys*dim); [encoder endEncoding];
        if (!maximum_metal_encode_attention(command,qs.data,pk,pv,result.data,shape)) { [lock unlock];return 0; }
        BOOL ok=maximum_metal_finish(command,result,out,rows,heads*dim,heads*dim);
        [lock unlock];return ok;
    }
}
