// Encode all 31 layers into one command buffer. Weight buffers live as long
// as the Rust model. The workspace lock protects scratch storage and MPS kernels.
#import "metal.h"
#include "shader.inc"

@interface DiarLayer : NSObject {
@public
    MPSMatrix *qkv, *out, *up, *down;
    id<MTLBuffer> scale1, bias1, scale2, bias2, outBias, upBias, downBias;
}
@end
@implementation DiarLayer
@end

static id<MTLComputePipelineState> norm, residual, pack, softmax, unpack, activate;
static BOOL initializePipelines(void) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        id<MTLLibrary> lib=maximum_metal_library(shader_source);
        if (!lib) return;
        norm=maximum_metal_pipeline(lib,@"norm512");
        residual=maximum_metal_pipeline(lib,@"residual");
        pack=maximum_metal_pipeline(lib,@"pack_qkv");
        softmax=maximum_metal_pipeline(lib,@"normalize_scores");
        unpack=maximum_metal_pipeline(lib,@"unpack");
        activate=maximum_metal_pipeline(lib,@"activate");
    });
    return norm.threadExecutionWidth==32 && softmax.threadExecutionWidth==32 &&
        residual && pack && unpack && activate;
}

static id<MTLBuffer> upload(const float *data, size_t count) {
    return [maximum_metal_queue().device newBufferWithBytes:data length:count*4
        options:maximum_metal_host_storage()];
}

// Pointer order matches network::gpu::Encoder::new.
void *diar_create(const float *const *p, size_t count) {
    @autoreleasepool {
        if (!maximum_metal_queue() || !initializePipelines()) return NULL;
        NSMutableArray *layers=[NSMutableArray new];
        for (size_t i=0; i<count; ++i,p+=13) {
            DiarLayer *l=[DiarLayer new];
            l->scale1=upload(p[0],512); l->bias1=upload(p[1],512);
            id<MTLBuffer> joined=[maximum_metal_queue().device newBufferWithLength:1536*512*4
                options:maximum_metal_host_storage()];
            if (!joined) return NULL;
            for (size_t j=0; j<3; ++j)
                memcpy((float *)joined.contents+j*512*512,p[2+j],512*512*4);
            if (joined.storageMode==MTLStorageModeManaged)
                [joined didModifyRange:NSMakeRange(0,joined.length)];
            l->qkv=maximum_metal_view(joined,1536,512,512);
            l->out=maximum_metal_view(upload(p[5],512*512),512,512,512);
            l->outBias=upload(p[6],512);
            l->scale2=upload(p[7],512); l->bias2=upload(p[8],512);
            l->up=maximum_metal_view(upload(p[9],512*2048),2048,512,512);
            l->upBias=upload(p[10],2048);
            l->down=maximum_metal_view(upload(p[11],512*2048),512,2048,2048);
            l->downBias=upload(p[12],512);
            if (!l->scale1 || !l->bias1 || !l->qkv || !l->out || !l->outBias ||
                !l->scale2 || !l->bias2 || !l->up || !l->upBias || !l->down || !l->downBias)
                return NULL;
            [layers addObject:l];
        }
        return (__bridge_retained void *)layers;
    }
}

void diar_destroy(void *handle) {
    @autoreleasepool { (void)CFBridgingRelease(handle); }
}

static BOOL dispatch(id<MTLCommandBuffer> cmd, id<MTLComputePipelineState> pipeline,
                     uint32_t rows, size_t threads, NSArray<id<MTLBuffer>> *buffers) {
    id<MTLComputeCommandEncoder> e=[cmd computeCommandEncoder];
    if (!e) return NO;
    NSUInteger index=0;
    for (id<MTLBuffer> b in buffers) [e setBuffer:b offset:0 atIndex:index++];
    if (pipeline==pack || pipeline==softmax || pipeline==unpack)
        [e setBytes:&rows length:sizeof(rows) atIndex:index];
    maximum_metal_dispatch(e,pipeline,threads);
    [e endEncoding];
    return YES;
}

static BOOL multiply(id<MTLCommandBuffer> cmd, MPSMatrix *a, MPSMatrix *b,
                     MPSMatrix *c, BOOL transpose, size_t batch) {
    MPSMatrixMultiplication *op=maximum_metal_kernel(a.rows,c.columns,a.columns,transpose,0);
    if (!op) return NO;
    op.batchSize=batch;
    [op encodeToCommandBuffer:cmd leftMatrix:a rightMatrix:b resultMatrix:c];
    return YES;
}

static MPSMatrix *heads(id<MTLBuffer> b, size_t rows, size_t cols, size_t stride) {
    MPSMatrixDescriptor *desc=[MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:cols
        matrices:8 rowBytes:stride*4 matrixBytes:rows*stride*4 dataType:MPSDataTypeFloat32];
    return [[MPSMatrix alloc] initWithBuffer:b descriptor:desc];
}

static BOOL encode(NSArray *layers, float *data, uint32_t n, const float *angles) {
    static id<MTLBuffer> input, temp, branch, wide, queries, keys, values, scores, position;
    size_t count=n*512, stride=(n+15)&~15u;
    MPSMatrix *x=maximum_metal_matrix(data,n,512,512,YES,&input);
    MPSMatrix *rope=maximum_metal_matrix(angles,n,64,64,YES,&position);
    if (!x || !rope) return NO;
    MTLResourceOptions priv=MTLResourceStorageModePrivate;
    if (!maximum_metal_buffer(&temp,count*4,priv) ||
        !maximum_metal_buffer(&branch,count*4,priv) ||
        !maximum_metal_buffer(&wide,count*16,priv) ||
        !maximum_metal_buffer(&queries,count*4,priv) ||
        !maximum_metal_buffer(&keys,count*4,priv) ||
        !maximum_metal_buffer(&values,count*4,priv) ||
        !maximum_metal_buffer(&scores,8*n*stride*4,priv)) return NO;
    MPSMatrix *normed=maximum_metal_view(temp,n,512,512);
    MPSMatrix *projected=maximum_metal_view(branch,n,512,512);
    MPSMatrix *joint=maximum_metal_view(wide,n,1536,1536);
    MPSMatrix *mlp=maximum_metal_view(wide,n,2048,2048);
    MPSMatrix *q=heads(queries,n,64,64), *k=heads(keys,n,64,64), *v=heads(values,n,64,64);
    MPSMatrix *s=heads(scores,n,n,stride), *context=heads(branch,n,64,64);
    id<MTLCommandBuffer> cmd=[maximum_metal_queue() commandBuffer];
    if (!cmd || !normed || !projected || !joint || !mlp || !q || !k || !v || !s || !context) return NO;
    for (DiarLayer *l in layers) {
        if (!dispatch(cmd,norm,n,n*32,@[input,temp,l->scale1,l->bias1]) ||
            !multiply(cmd,normed,l->qkv,joint,YES,1) ||
            !dispatch(cmd,pack,n,n*256,@[wide,position,queries,keys,values]) ||
            !multiply(cmd,q,k,s,YES,8) ||
            !dispatch(cmd,softmax,n,n*8*32,@[scores]) ||
            !multiply(cmd,s,v,context,NO,8) ||
            !dispatch(cmd,unpack,n,count,@[branch,temp]) ||
            !multiply(cmd,normed,l->out,projected,YES,1) ||
            !dispatch(cmd,residual,n,count,@[input,branch,l->outBias]) ||
            !dispatch(cmd,norm,n,n*32,@[input,temp,l->scale2,l->bias2]) ||
            !multiply(cmd,normed,l->up,mlp,YES,1) ||
            !dispatch(cmd,activate,n,count*4,@[wide,l->upBias]) ||
            !multiply(cmd,mlp,l->down,projected,YES,1) ||
            !dispatch(cmd,residual,n,count,@[input,branch,l->downBias])) return NO;
    }
    return maximum_metal_finish(cmd,x,data,n,512,512);
}

int diar_encode(void *handle, float *data, uint32_t n, const float *angles) {
    @autoreleasepool {
        NSLock *lock=maximum_metal_lock();
        [lock lock];
        BOOL ok=encode((__bridge NSArray *)handle,data,n,angles);
        [lock unlock];
        return ok;
    }
}
