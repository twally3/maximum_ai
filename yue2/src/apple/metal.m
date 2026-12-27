// YuE2 autoregressive and acoustic inference. The shared Metal lock also
// protects the mutable model caches and scratch buffers in this file.
#import "metal.h"
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#include "shader.inc"
#include <string.h>
#include <stdint.h>
#include <math.h>

@interface Yue2Context : NSObject
@property(nonatomic,strong) id<MTLBuffer> data;
@property(nonatomic) size_t length,capacity;
@end
@implementation Yue2Context
@end
static NSMutableDictionary<NSString *, Yue2Context *> *arContexts;
static size_t arContextBytes, arContextBudget;
static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static NSLock *lock;
static NSMutableDictionary<NSString *, MPSMatrix *> *weights;
// The seven layer weights need separate uploads until their command completes.
enum {
    Input, Output, CachedQuery, CachedResult, AttentionPartials, Shadow,
    FusedQuery, FusedProduct, PackedKeys, PackedValues,
    Hidden, Normalized, Query, Key, Value, Gamma, Gate, Up, Attended, Projected,
    Cosine, Sine, VectorInput, VectorOutput, VectorStaging, VectorSource,
    LinearStaging, LinearSource, LayerStaging, LayerSource = LayerStaging + 7,
    BufferCount = LayerSource + 7
};
static id<MTLBuffer> buffers[BufferCount];
static NSMutableDictionary<NSString *, id<MTLBuffer>> *prefixes;
static size_t prefixBytes, prefixBudget;
static NSMutableDictionary<NSString *, id<MTLBuffer>> *vectors;
static size_t vectorBytes, vectorBudget;
@class Yue2Attention;
static Yue2Attention *acousticAttention;
static BOOL vectorMode;
static size_t weightBytes, weightBudget;
static size_t defaultWeightBudget, defaultVectorBudget, maxWeightBudget, maxVectorBudget;
static uint64_t yue2_physical_memory(void) { return NSProcessInfo.processInfo.physicalMemory; }

static void initialize(void) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        queue = maximum_metal_queue();
        if (queue) {
            device = queue.device;
            lock = maximum_metal_lock();
            weights = [NSMutableDictionary new]; prefixes = [NSMutableDictionary new];
            vectors = [NSMutableDictionary new];arContexts=[NSMutableDictionary new];
            defaultVectorBudget=MIN(yue2_physical_memory()/4,device.recommendedMaxWorkingSetSize*3/4);
            prefixBudget = device.hasUnifiedMemory && yue2_physical_memory()>=((size_t)24<<30)
                ? MIN(yue2_physical_memory()/32,(size_t)1<<30)
                : MIN(device.hasUnifiedMemory ? yue2_physical_memory()/24
                    : device.recommendedMaxWorkingSetSize/10,(size_t)384<<20);
            // Growing AR KV caches must not share the small acoustic-prefix
            // budget. Bound them by system/GPU memory, retaining CPU fallback
            // when the complete active caches do not fit.
            arContextBudget = MIN(device.hasUnifiedMemory ? yue2_physical_memory()/16
                : device.recommendedMaxWorkingSetSize/8, (size_t)3<<30);
            arContextBudget = MIN(arContextBudget,device.recommendedMaxWorkingSetSize/4);
            // The 28 converted FP32 layers occupy 5.25 GiB and are reused
            // across all 64 acoustic evaluations. AR and NAR share this budget.
            size_t automatic = device.hasUnifiedMemory
                ? MIN(yue2_physical_memory()/12, (size_t)2<<30)
                : MIN(device.recommendedMaxWorkingSetSize/5, (size_t)768<<20);
            if (device.hasUnifiedMemory && yue2_physical_memory()>=((size_t)24<<30))
                automatic=MIN(yue2_physical_memory()/4,(size_t)6<<30);
            maxWeightBudget=MIN(yue2_physical_memory()/3,device.recommendedMaxWorkingSetSize/2);
            maxVectorBudget=MIN(yue2_physical_memory()/3,device.recommendedMaxWorkingSetSize*3/4);
            defaultWeightBudget=MIN(automatic,maxWeightBudget);
        }
    });
}

static size_t vectorLimit(size_t limit) {
    return limit == SIZE_MAX ? defaultVectorBudget : MIN(limit,maxVectorBudget);
}

// The weight stores are shared. Apply the caller's limit under the Metal lock
// before looking up entries, including when switching to a smaller budget.
static void applyCacheLimit(size_t limit) {
    weightBudget = limit == SIZE_MAX ? defaultWeightBudget : MIN(limit,maxWeightBudget);
    vectorBudget = vectorLimit(limit);
    if (weightBytes > weightBudget) { [weights removeAllObjects]; weightBytes = 0; }
    if (vectorBytes > vectorBudget) { [vectors removeAllObjects]; vectorBytes = 0; }
}

static id<MTLComputePipelineState> packBF16, unpackBF16, rms, rotary, point, merge;
static id<MTLComputePipelineState> weightConvert, weightVector, bf16Vector;
static id<MTLComputePipelineState> cachedAttention, cachedAttentionMerge, appendContext;

static void loadPipelines(void) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        id<MTLLibrary> library = maximum_metal_library(shader_source);
        if (!library) return;
        packBF16 = maximum_metal_pipeline(library, @"pack_bf16");
        unpackBF16 = maximum_metal_pipeline(library, @"unpack_bf16");
        rms = maximum_metal_pipeline(library, @"rms_norm");
        rotary = maximum_metal_pipeline(library, @"normalize_rotary");
        point = maximum_metal_pipeline(library, @"pointwise");
        merge = maximum_metal_pipeline(library, @"merge_keys_values");
        weightConvert = maximum_metal_pipeline(library, @"convert_weight");
        weightVector = maximum_metal_pipeline(library, @"weight_vector");
        bf16Vector = maximum_metal_pipeline(library, @"bf16_vector");
        cachedAttention = maximum_metal_pipeline(library, @"cached_attention");
        cachedAttentionMerge = maximum_metal_pipeline(library, @"cached_attention_merge");
        appendContext = maximum_metal_pipeline(library, @"append_context");
    });
}

static void clearWeights(void) {
    [weights removeAllObjects];
    [prefixes removeAllObjects];
    [vectors removeAllObjects];
    [arContexts removeAllObjects];
    weightBytes = prefixBytes = vectorBytes = arContextBytes = 0;
    vectorMode = NO;
}

void yue2_metal_clear_weights(void) {
    initialize();
    if (!queue) return;
    [lock lock];
    clearWeights();
    [lock unlock];
}

void yue2_metal_release_model(void) {
    initialize();
    if (!queue) return;
    [lock lock];
    clearWeights();
    acousticAttention = nil;
    for (size_t i = 0; i < BufferCount; ++i) buffers[i] = nil;
    [lock unlock];
}
void yue2_metal_release_cache(size_t cache) {
    initialize();if (!queue) return;
    @autoreleasepool {
        [lock lock];
        NSString *prefix=[NSString stringWithFormat:@"%zu/",cache];
        for (NSString *name in arContexts.allKeys) {
            if ([name hasPrefix:prefix]) {
                arContextBytes-=arContexts[name].data.length;
                [arContexts removeObjectForKey:name];
            }
        }
        for (NSString *name in prefixes.allKeys) {
            if ([name hasPrefix:prefix]) {
                prefixBytes-=prefixes[name].length;
                [prefixes removeObjectForKey:name];
            }
        }
        [lock unlock];
    }
}

typedef struct { uint32_t rows,cols,stride,dtype,bf16; } WeightShape;
static MPSMatrix *converted(const uint8_t *raw,int dtype,BOOL rounded,
                           size_t mapping,size_t n,size_t k,id<MTLCommandBuffer> command,
                           NSString **keyOut,BOOL *admit,size_t stagingSlot,size_t sourceSlot) {
    NSString *key=[NSString stringWithFormat:@"%zu/%p/%zu/%zu/%d/%d",mapping,raw,n,k,dtype,rounded];
    *keyOut=key;
    MPSMatrix *cached=weights[key];
    if (cached) { *admit=NO; return cached; }
    size_t stride=(k+15)&~(size_t)15, length=n*stride*sizeof(float);
    loadPipelines();
    if (!weightConvert) return nil;
    size_t rawLength=n*k*(dtype==1 ? 4 : 2);
    id<MTLBuffer> staging=maximum_metal_buffer(&buffers[stagingSlot],rawLength,maximum_metal_host_storage());
    id<MTLBuffer> source=maximum_metal_buffer(&buffers[sourceSlot],rawLength,MTLResourceStorageModePrivate);
    id<MTLBuffer> gpu=[device newBufferWithLength:length options:MTLResourceStorageModePrivate];
    if (!staging||!source||!gpu) return nil;
    memcpy(staging.contents,raw,rawLength);
    if (staging.storageMode==MTLStorageModeManaged) [staging didModifyRange:NSMakeRange(0,rawLength)];
    id<MTLBlitCommandEncoder> blit=[command blitCommandEncoder];
    if (!blit) return nil;
    [blit copyFromBuffer:staging sourceOffset:0 toBuffer:source destinationOffset:0 size:rawLength];
    [blit endEncoding];
    id<MTLComputeCommandEncoder> encoder=[command computeCommandEncoder];
    if (!encoder) return nil;
    WeightShape shape={(uint32_t)n,(uint32_t)k,(uint32_t)stride,(uint32_t)dtype,(uint32_t)rounded};
    [encoder setBuffer:source offset:0 atIndex:0];[encoder setBuffer:gpu offset:0 atIndex:1];
    [encoder setBytes:&shape length:sizeof(shape) atIndex:2];
    maximum_metal_dispatch(encoder,weightConvert,n*stride);[encoder endEncoding];
    *admit=length<=weightBudget-weightBytes;
    return maximum_metal_view(gpu,n,k,stride);
}
int yue2_metal_linear(const float *a,const uint8_t *raw,size_t mapping,
                      int dtype,int rounded,float *c,size_t m,size_t n,size_t k,size_t cacheLimit) {
    initialize(); if (!queue) return 0;
    @autoreleasepool {
        [lock lock];
        applyCacheLimit(cacheLimit);
        if (vectorMode) { [vectors removeAllObjects];vectorBytes=0;vectorMode=NO;[arContexts removeAllObjects];arContextBytes=0; }
        id<MTLCommandBuffer> command=[queue commandBuffer];
        if (!command) { [lock unlock];return 0; }
        MPSMatrix *left=maximum_metal_matrix(a,m,k,k,YES,&buffers[Input]);
        MPSMatrix *result=maximum_metal_matrix(c,m,n,n,NO,&buffers[Output]);
        NSString *key; BOOL admit=NO;
        MPSMatrix *right=left&&result ? converted(raw,dtype,rounded,mapping,n,k,command,&key,&admit,LinearStaging,LinearSource) : nil;
        BOOL ok=left&&right&&result;
        if (ok) {
            [maximum_metal_kernel(m,n,k,YES,0) encodeToCommandBuffer:command
                leftMatrix:left rightMatrix:right resultMatrix:result];
            ok=maximum_metal_finish(command,result,c,m,n,n);
            if (ok&&admit) {weights[key]=right;weightBytes+=right.data.length;}
        }
        [lock unlock];return ok;
    }
}

typedef struct {
    const uint8_t *raw; size_t mapping,rows,cols; int32_t dtype,rounded;
} GpuWeight;
typedef struct {
    GpuWeight weights[7]; const float *norms[4]; const float *key,*value;
} GpuLayer;
typedef struct { uint32_t rows,cols; float eps; } NormShape;
typedef struct { uint32_t rows,heads,dim; float eps; } HeadShape;
typedef struct { uint32_t count,mode; } PointShape;
typedef struct { uint32_t rows,prefix,kv,dim,packed; } MergeShape;
static BOOL encodeNorm(id<MTLCommandBuffer> command,id<MTLBuffer> input,
    id<MTLBuffer> gamma,size_t offset,id<MTLBuffer> output,size_t rows,size_t cols,float eps) {
    id<MTLComputeCommandEncoder> encoder=[command computeCommandEncoder];
    if (!encoder) return NO;
    NormShape shape={(uint32_t)rows,(uint32_t)cols,eps};
    [encoder setBuffer:input offset:0 atIndex:0];[encoder setBuffer:gamma offset:offset atIndex:1];
    [encoder setBuffer:output offset:0 atIndex:2];[encoder setBytes:&shape length:sizeof(shape) atIndex:3];
    [encoder setComputePipelineState:rms];
    [encoder dispatchThreadgroups:MTLSizeMake(rows,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    [encoder endEncoding];return YES;
}
static BOOL encodeRotary(id<MTLCommandBuffer> command,id<MTLBuffer> input,
    id<MTLBuffer> gamma,size_t offset,id<MTLBuffer> cosine,id<MTLBuffer> sine,
    size_t rows,size_t heads,size_t dim,float eps) {
    id<MTLComputeCommandEncoder> encoder=[command computeCommandEncoder];
    if (!encoder) return NO;
    HeadShape shape={(uint32_t)rows,(uint32_t)heads,(uint32_t)dim,eps};
    [encoder setBuffer:input offset:0 atIndex:0];[encoder setBuffer:gamma offset:offset atIndex:1];
    [encoder setBuffer:cosine offset:0 atIndex:2];[encoder setBuffer:sine offset:0 atIndex:3];
    [encoder setBytes:&shape length:sizeof(shape) atIndex:4];
    [encoder setComputePipelineState:rotary];
    [encoder dispatchThreadgroups:MTLSizeMake(rows*heads,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    [encoder endEncoding];return YES;
}
static BOOL encodePoint(id<MTLCommandBuffer> command,id<MTLBuffer> a,id<MTLBuffer> b,
    size_t count,size_t mode) {
    id<MTLComputeCommandEncoder> encoder=[command computeCommandEncoder];
    if (!encoder) return NO;
    PointShape shape={(uint32_t)count,(uint32_t)mode};
    [encoder setBuffer:a offset:0 atIndex:0];[encoder setBuffer:b offset:0 atIndex:1];
    [encoder setBytes:&shape length:sizeof(shape) atIndex:2];
    maximum_metal_dispatch(encoder,point,count);[encoder endEncoding];return YES;
}
static void encodeLinear(id<MTLCommandBuffer> command,id<MTLBuffer> input,
    MPSMatrix *weight,id<MTLBuffer> output,size_t rows) {
    [maximum_metal_kernel(rows,weight.rows,weight.columns,YES,0) encodeToCommandBuffer:command
        leftMatrix:maximum_metal_view(input,rows,weight.columns,weight.columns) rightMatrix:weight
        resultMatrix:maximum_metal_view(output,rows,weight.rows,weight.rows)];
}
static id<MTLBuffer> prefixBuffer(const GpuLayer *layer,size_t visible,size_t width,
    size_t cache,size_t index) {
    NSString *key=[NSString stringWithFormat:@"%zu/%zu/%zu",cache,index,visible];
    id<MTLBuffer> data=prefixes[key];
    if (data) return data;
    size_t count=visible*width,length=MAX(count*4,(size_t)4);
    data=[device newBufferWithLength:length options:maximum_metal_host_storage()];
    if (!data) return nil;
    uint16_t *target=data.contents;
    for (size_t i=0;i<count;++i) {
        uint32_t k,v;memcpy(&k,layer->key+i,4);memcpy(&v,layer->value+i,4);
        target[i]=(uint16_t)(k>>16);target[count+i]=(uint16_t)(v>>16);
    }
    if (data.storageMode==MTLStorageModeManaged) [data didModifyRange:NSMakeRange(0,length)];
    if (length<=prefixBudget-prefixBytes) { prefixes[key]=data;prefixBytes+=length; }
    return data;
}
// Separate norm slices allow several layers to be queued without CPU writes
// racing a previous layer's reads.
static id<MTLBuffer> layerNorms(const GpuLayer *layers,size_t count,size_t hidden,size_t dim) {
    size_t width=hidden*2+dim*2;
    id<MTLBuffer> gamma=maximum_metal_buffer(&buffers[Gamma],count*width*4,maximum_metal_host_storage());
    if (!gamma) return nil;
    float *all=gamma.contents;
    for (size_t index=0;index<count;++index) {
        const GpuLayer *layer=layers+index;float *g=all+index*width;
        memcpy(g,layer->norms[0],hidden*4);memcpy(g+hidden,layer->norms[1],dim*4);
        memcpy(g+hidden+dim,layer->norms[2],dim*4);memcpy(g+hidden+dim*2,layer->norms[3],hidden*4);
    }
    if (gamma.storageMode==MTLStorageModeManaged) [gamma didModifyRange:NSMakeRange(0,count*width*4)];
    return gamma;
}
// One scaled dot product attention graph per acoustic chunk shape.
// Adjacent query heads sharing K/V are concatenated on the query axis.
// Each query still attends to the entire key sequence independently.
@interface Yue2Attention : NSObject
@property(nonatomic,strong) MPSGraph *graph;
@property(nonatomic,strong) MPSGraphTensor *q,*k,*v,*out;
@end
@implementation Yue2Attention
@end
static Yue2Attention *fastAttention(AttentionShape p) {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
    // Check availability without a dependency on Clang's availability
    // runtime, since Rust links this object directly.
    if (![NSProcessInfo.processInfo isOperatingSystemAtLeastVersion:(NSOperatingSystemVersion){15,0,0}]
        || ![device supportsFamily:MTLGPUFamilyApple9] || !packBF16 || !unpackBF16
        || p.dim!=128 || p.rows<256) return nil;
    @try {
        NSArray *qs=@[@1,@(p.kv_heads),@(p.groups*p.rows),@(p.dim)];
        NSArray *ks=@[@1,@(p.kv_heads),@(p.keys),@(p.dim)];
        if ([acousticAttention.q.shape isEqual:qs] && [acousticAttention.k.shape isEqual:ks])
            return acousticAttention;
        Yue2Attention *a=[Yue2Attention new];
        MPSGraph *g=[MPSGraph new];a.graph=g;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunguarded-availability-new"
        a.q=[g placeholderWithShape:qs dataType:MPSDataTypeBFloat16 name:@"q"];
        a.k=[g placeholderWithShape:ks dataType:MPSDataTypeBFloat16 name:@"k"];
        a.v=[g placeholderWithShape:ks dataType:MPSDataTypeBFloat16 name:@"v"];
        a.out=[g scaledDotProductAttentionWithQueryTensor:a.q keyTensor:a.k valueTensor:a.v scale:p.scale name:nil];
#pragma clang diagnostic pop
        if (!a.out) return nil;
        acousticAttention=a;
        return a;
    } @catch (NSException *error) {
        fprintf(stderr,"YuE2 attention graph unavailable: %s\n",error.reason.UTF8String);
    }
#endif
    return nil;
}
static MPSGraphTensorData *tensorData(id<MTLBuffer> buf, MPSGraphTensor *tensor) {
    return [[MPSGraphTensorData alloc] initWithMTLBuffer:buf shape:tensor.shape dataType:tensor.dataType];
}
static BOOL encodeFastAttention(MPSCommandBuffer *command,Yue2Attention *a,AttentionShape p,
    id<MTLBuffer> q,id<MTLBuffer> pk,id<MTLBuffer> pv,id<MTLBuffer> out) {
    size_t count=p.rows*p.heads*p.dim;
    HeadShape layout = {p.rows, p.heads, p.dim, 0};
    id<MTLBuffer> pq=maximum_metal_buffer(&buffers[FusedQuery],count*2,MTLResourceStorageModePrivate);
    id<MTLBuffer> product=maximum_metal_buffer(&buffers[FusedProduct],count*2,MTLResourceStorageModePrivate);
    if (!pq||!product) return NO;
    id<MTLComputeCommandEncoder> e=[command computeCommandEncoder];
    if (!e) return NO;
    [e setBuffer:q offset:0 atIndex:0];[e setBuffer:pq offset:0 atIndex:1];
    [e setBytes:&layout length:sizeof(layout) atIndex:2];
    maximum_metal_dispatch(e,packBF16,count);[e endEncoding];
    @try {
        [a.graph encodeToCommandBuffer:command
            feeds:@{a.q:tensorData(pq,a.q),a.k:tensorData(pk,a.k),a.v:tensorData(pv,a.v)}
            targetOperations:nil resultsDictionary:@{a.out:tensorData(product,a.out)}
            executionDescriptor:nil];
    } @catch (NSException *error) {
        fprintf(stderr,"YuE2 attention graph failed: %s\n",error.reason.UTF8String);
        return NO;
    }
    e=[command computeCommandEncoder];
    if (!e) return NO;
    [e setBuffer:product offset:0 atIndex:0];[e setBuffer:out offset:0 atIndex:1];
    [e setBytes:&layout length:sizeof(layout) atIndex:2];
    maximum_metal_dispatch(e,unpackBF16,count);[e endEncoding];
    return YES;
}
int yue2_metal_stack(const float *input,float *out,const GpuLayer *layers,size_t count,
    size_t rows,size_t hidden,size_t heads,size_t kv,size_t dim,size_t intermediate,
    size_t prefix,size_t cache,float eps,const float *cosine,const float *sine,int allowFused,size_t cacheLimit) {
    initialize();if (!queue) return 0;
    @autoreleasepool {
        [lock lock];
        applyCacheLimit(cacheLimit);
        loadPipelines();
        if (!rms||!rotary||!point||!merge) { [lock unlock];return 0; }
        size_t qwidth=heads*dim,kwidth=kv*dim,keys=prefix+rows;
        size_t tile=MIN(rows,(size_t)256),largestLayer=0;
        for (size_t index=0;index<count;++index) {
            size_t bytes=0;
            for (size_t j=0;j<7;++j) bytes+=layers[index].weights[j].rows*layers[index].weights[j].cols*4;
            largestLayer=MAX(largestLayer,bytes);
        }
        size_t working=rows*(3*hidden+2*qwidth+2*kwidth+2*intermediate)*4
            +keys*kwidth*8+heads*tile*dim*8+heads*tile*((keys+15)&~(size_t)15)*4
            +largestLayer*2+weightBudget+prefixBudget;
        if (working>device.recommendedMaxWorkingSetSize*4/5) { [lock unlock];return 0; }
        // These buffers survive every layer; only the final hidden state returns to the CPU.
        id<MTLBuffer> x=maximum_metal_buffer(&buffers[Hidden],rows*hidden*4,MTLResourceStorageModePrivate);
        id<MTLBuffer> norm=maximum_metal_buffer(&buffers[Normalized],rows*hidden*4,MTLResourceStorageModePrivate);
        id<MTLBuffer> q=maximum_metal_buffer(&buffers[Query],rows*qwidth*4,MTLResourceStorageModePrivate);
        id<MTLBuffer> k=maximum_metal_buffer(&buffers[Key],rows*kwidth*4,MTLResourceStorageModePrivate);
        id<MTLBuffer> v=maximum_metal_buffer(&buffers[Value],rows*kwidth*4,MTLResourceStorageModePrivate);
        id<MTLBuffer> gate=maximum_metal_buffer(&buffers[Gate],rows*intermediate*4,MTLResourceStorageModePrivate);
        id<MTLBuffer> up=maximum_metal_buffer(&buffers[Up],rows*intermediate*4,MTLResourceStorageModePrivate);
        id<MTLBuffer> attended=maximum_metal_buffer(&buffers[Attended],rows*qwidth*4,MTLResourceStorageModePrivate);
        id<MTLBuffer> projected=maximum_metal_buffer(&buffers[Projected],rows*hidden*4,MTLResourceStorageModePrivate);
        AttentionShape shape={(uint32_t)rows,(uint32_t)keys,(uint32_t)heads,(uint32_t)kv,
            (uint32_t)dim,(uint32_t)(heads/kv),0,0,(uint32_t)((keys+15)&~(size_t)15),-1,1.0f/sqrtf(dim)};
        Yue2Attention *fast=allowFused ? fastAttention(shape) : nil;
        size_t packedBytes=kv*keys*dim*(fast ? 2 : 4);
        id<MTLBuffer> pk=maximum_metal_buffer(&buffers[PackedKeys],packedBytes,MTLResourceStorageModePrivate);
        id<MTLBuffer> pv=maximum_metal_buffer(&buffers[PackedValues],packedBytes,MTLResourceStorageModePrivate);
        MPSMatrix *cos=maximum_metal_matrix(cosine,rows,dim/2,dim/2,YES,&buffers[Cosine]);
        MPSMatrix *sin=maximum_metal_matrix(sine,rows,dim/2,dim/2,YES,&buffers[Sine]);
        MPSMatrix *initial=maximum_metal_matrix(input,rows,hidden,hidden,YES,&buffers[Input]);
        if (!x||!norm||!q||!k||!v||!gate||!up||!attended||!projected||!pk||!pv||!cos||!sin||!initial) {
            [lock unlock];return 0;
        }
        id<MTLBuffer> gamma=layerNorms(layers,count,hidden,dim);
        if (!gamma) { [lock unlock];return 0; }
        id<MTLCommandBuffer> batch=nil;
        for (size_t index=0;index<count;++index) {
            @autoreleasepool {
                const GpuLayer *layer=layers+index;
                if (!batch) batch=fast ? [MPSCommandBuffer commandBufferFromCommandQueue:queue] : [queue commandBuffer];
                id<MTLCommandBuffer> command=batch;
                if (!command) { [lock unlock];return 0; }
                BOOL staged=NO;
                MPSMatrix *w[7];NSString *names[7];BOOL admit[7];
                for (size_t j=0;j<7;++j) {
                    const GpuWeight *spec=&layer->weights[j];admit[j]=NO;
                    NSString *name=nil;
                    w[j]=converted(spec->raw,spec->dtype,spec->rounded,spec->mapping,
                        spec->rows,spec->cols,command,&name,&admit[j],LayerStaging+j,LayerSource+j);
                    names[j]=name;
                    if (!w[j]) { [lock unlock];return 0; }
                    if (!weights[name]) staged=YES;
                }
                size_t gammaOffset=index*(hidden*2+dim*2)*4;
                id<MTLBuffer> base=prefixBuffer(layer,prefix,kwidth,cache,index);
                if (!base) { [lock unlock];return 0; }
                if (index==0) {
                    id<MTLBlitCommandEncoder> blit=[command blitCommandEncoder];
                    if (!blit) { [lock unlock];return 0; }
                    [blit copyFromBuffer:initial.data sourceOffset:0 toBuffer:x destinationOffset:0 size:rows*hidden*4];
                    [blit endEncoding];
                }
                if (!encodeNorm(command,x,gamma,gammaOffset,norm,rows,hidden,eps)) { [lock unlock];return 0; }
                encodeLinear(command,norm,w[0],q,rows);encodeLinear(command,norm,w[1],k,rows);
                encodeLinear(command,norm,w[2],v,rows);
                if (!encodeRotary(command,q,gamma,gammaOffset+hidden*4,cos.data,sin.data,rows,heads,dim,eps)
                    ||!encodeRotary(command,k,gamma,gammaOffset+(hidden+dim)*4,cos.data,sin.data,rows,kv,dim,eps)) {
                    [lock unlock];return 0;
                }
                id<MTLComputeCommandEncoder> encoder=[command computeCommandEncoder];
                if (!encoder) { [lock unlock];return 0; }
                MergeShape mergeShape={(uint32_t)rows,(uint32_t)prefix,(uint32_t)kv,(uint32_t)dim,fast!=nil};
                [encoder setBuffer:base offset:0 atIndex:0];[encoder setBuffer:k offset:0 atIndex:1];
                [encoder setBuffer:v offset:0 atIndex:2];[encoder setBuffer:pk offset:0 atIndex:3];
                [encoder setBuffer:pv offset:0 atIndex:4];[encoder setBytes:&mergeShape length:sizeof(mergeShape) atIndex:5];
                maximum_metal_dispatch(encoder,merge,kv*keys*dim);[encoder endEncoding];
                BOOL attendedOK=fast ? encodeFastAttention((MPSCommandBuffer *)command,fast,shape,q,pk,pv,attended)
                    : maximum_metal_encode_attention(command,q,pk,pv,attended,shape);
                if (!attendedOK) { [lock unlock];return 0; }
                encodeLinear(command,attended,w[3],projected,rows);
                if (!encodePoint(command,x,projected,rows*hidden,2)
                    ||!encodeNorm(command,x,gamma,gammaOffset+(hidden+dim*2)*4,norm,rows,hidden,eps)) { [lock unlock];return 0; }
                encodeLinear(command,norm,w[4],gate,rows);encodeLinear(command,norm,w[5],up,rows);
                if (!encodePoint(command,gate,up,rows*intermediate,1)) { [lock unlock];return 0; }
                encodeLinear(command,gate,w[6],projected,rows);
                if (!encodePoint(command,x,projected,rows*hidden,2)) { [lock unlock];return 0; }
                // Flush before reusing any upload slots, and bound the number
                // of outstanding attention tiles even with fully cached weights.
                if (!staged && (index+1)%4 && index+1<count) continue;
                [command commit];[command waitUntilCompleted];
                batch=nil;
                if (command.status!=MTLCommandBufferStatusCompleted) { [lock unlock];return 0; }
                for (size_t j=0;j<7;++j) {
                    if (admit[j] && w[j].data.length<=weightBudget-weightBytes) {
                        weights[names[j]]=w[j];weightBytes+=w[j].data.length;
                    }
                }
            }
        }
        MPSMatrix *result=maximum_metal_matrix(out,rows,hidden,hidden,NO,&buffers[Output]);
        id<MTLCommandBuffer> command=[queue commandBuffer];
        id<MTLBlitCommandEncoder> blit=result&&command ? [command blitCommandEncoder] : nil;
        BOOL ok=blit!=nil;
        if (ok) {
            [blit copyFromBuffer:x sourceOffset:0 toBuffer:result.data destinationOffset:0 size:rows*hidden*4];
            [blit endEncoding];ok=maximum_metal_finish(command,result,out,rows,hidden,hidden);
        }
        [lock unlock];return ok ? (fast ? 2 : 1) : 0;
    }
}

// Raw BF16 weights halve memory traffic for bandwidth-bound token decoding.
int yue2_metal_vector_default(size_t limit) {
    initialize();return queue && vectorLimit(limit)>=((size_t)2<<30);
}
typedef struct { uint32_t rows,cols,dtype,bf16; } VectorShape;
static void dispatchVector(id<MTLComputeCommandEncoder> encoder,VectorShape shape) {
    BOOL packed=shape.dtype==0 && shape.cols%128==0 && bf16Vector.threadExecutionWidth==32;
    [encoder setBytes:&shape length:sizeof(shape) atIndex:3];
    [encoder setComputePipelineState:packed ? bf16Vector : weightVector];
    size_t groups=packed ? (shape.rows+3)/4 : shape.rows;
    [encoder dispatchThreadgroups:MTLSizeMake(groups,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
}
int yue2_metal_vector(const float *input,const uint8_t *raw,size_t mapping,int dtype,
    int rounded,int priority,float *out,size_t rows,size_t cols,size_t cacheLimit) {
    initialize();if (!queue) return 0;
    @autoreleasepool {
        [lock lock];
        applyCacheLimit(cacheLimit);
        loadPipelines();
        if (!weightVector) { [lock unlock];return 0; }
        if (!vectorMode) {
            [weights removeAllObjects];weightBytes=0;vectorMode=YES;
        }
        NSString *name=[NSString stringWithFormat:@"%zu/%p/%zu/%zu/%d",mapping,raw,rows,cols,dtype];
        size_t length=rows*cols*(dtype==1 ? 4 : 2);
        id<MTLBuffer> weight=vectors[name];BOOL admit=NO;
        id<MTLCommandBuffer> command=[queue commandBuffer];
        MPSMatrix *x=maximum_metal_matrix(input,1,cols,cols,YES,&buffers[VectorInput]);
        MPSMatrix *result=maximum_metal_matrix(out,1,rows,rows,NO,&buffers[VectorOutput]);
        if (!command||!x||!result) { [lock unlock];return 0; }
        // Protect transformer weights on small caches. On larger ones,
        // waiting for a half-full cache would stream the vocabulary forever.
        if (!weight) admit=length<=vectorBudget-vectorBytes
            && (priority!=2 || vectorBytes>=vectorBudget/2 || vectorBudget-length>=((size_t)3<<30));
        // A large uncached vocabulary streams bounded panels, avoiding two
        // complete GPU copies alongside the protected transformer weights.
        size_t panel=(!weight&&!admit) ? MAX((size_t)1,((size_t)128<<20)/(cols*(dtype==1 ? 4 : 2))) : rows;
        BOOL ok=YES;
        for (size_t start=0;start<rows;start+=panel) {
            size_t tile=MIN(panel,rows-start),bytes=tile*cols*(dtype==1 ? 4 : 2);
            id<MTLBuffer> active=weight;
            if (!active) {
                id<MTLBuffer> staging=maximum_metal_buffer(&buffers[VectorStaging],bytes,maximum_metal_host_storage());
                active=admit ? [device newBufferWithLength:bytes options:MTLResourceStorageModePrivate]
                    : maximum_metal_buffer(&buffers[VectorSource],bytes,MTLResourceStorageModePrivate);
                if (!staging||!active) { [lock unlock];return 0; }
                memcpy(staging.contents,raw+start*cols*(dtype==1 ? 4 : 2),bytes);
                if (staging.storageMode==MTLStorageModeManaged) [staging didModifyRange:NSMakeRange(0,bytes)];
                id<MTLBlitCommandEncoder> blit=[command blitCommandEncoder];
                if (!blit) { [lock unlock];return 0; }
                [blit copyFromBuffer:staging sourceOffset:0 toBuffer:active destinationOffset:0 size:bytes];
                [blit endEncoding];
                if (admit) weight=active;
            }
            id<MTLComputeCommandEncoder> encoder=[command computeCommandEncoder];
            if (!encoder) { [lock unlock];return 0; }
            VectorShape shape={(uint32_t)tile,(uint32_t)cols,(uint32_t)dtype,(uint32_t)rounded};
            [encoder setBuffer:active offset:0 atIndex:0];[encoder setBuffer:x.data offset:0 atIndex:1];
            [encoder setBuffer:result.data offset:start*4 atIndex:2];
            dispatchVector(encoder,shape);
            [encoder endEncoding];
            if (start+tile==rows) ok=maximum_metal_finish(command,result,out,1,rows,rows);
            else {
                [command commit];[command waitUntilCompleted];
                ok=command.status==MTLCommandBufferStatusCompleted;
                command=[queue commandBuffer];
                ok=ok&&command!=nil;
            }
            if (!ok) break;
        }
        if (ok&&admit) { vectors[name]=weight;vectorBytes+=weight.length; }
        [lock unlock];return ok;
    }
}

typedef struct { uint32_t keys,capacity,heads,kv,dim,groups;float scale; } CachedAttentionShape;
static BOOL encodeCachedAttention(id<MTLCommandBuffer> command,id<MTLBuffer> query,
    id<MTLBuffer> context,id<MTLBuffer> output,CachedAttentionShape shape) {
    BOOL split=shape.keys>256;
    if (!cachedAttention || (split&&!cachedAttentionMerge)) return NO;
    size_t parts=(shape.keys+255)/256;
    id<MTLBuffer> partials=split ? maximum_metal_buffer(&buffers[AttentionPartials],shape.heads*parts*(shape.dim+2)*4,MTLResourceStorageModePrivate) : nil;
    if (split&&!partials) return NO;
    id<MTLComputeCommandEncoder> encoder=[command computeCommandEncoder];
    if (!encoder) return NO;
    [encoder setBuffer:query offset:0 atIndex:0];[encoder setBuffer:context offset:0 atIndex:1];
    [encoder setBuffer:split ? partials : output offset:0 atIndex:2];
    [encoder setBytes:&shape length:sizeof(shape) atIndex:3];
    [encoder setComputePipelineState:cachedAttention];
    [encoder dispatchThreadgroups:MTLSizeMake(shape.heads,parts,1)
        threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    [encoder endEncoding];
    if (split) {
        encoder=[command computeCommandEncoder];
        if (!encoder) return NO;
        [encoder setBuffer:partials offset:0 atIndex:0];[encoder setBuffer:output offset:0 atIndex:1];
        [encoder setBytes:&shape length:sizeof(shape) atIndex:2];
        [encoder setComputePipelineState:cachedAttentionMerge];
        [encoder dispatchThreadgroups:MTLSizeMake(shape.heads,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        [encoder endEncoding];
    }
    return YES;
}
static Yue2Context *contextEntry(const float *k,const float *v,size_t keys,
    size_t kv,size_t dim,size_t cache,size_t layer,size_t extra) {
        NSString *name=[NSString stringWithFormat:@"%zu/%zu",cache,layer];
        Yue2Context *entry=arContexts[name];
        if (!entry || entry.capacity<keys+extra || entry.length>keys) {
            size_t capacity=(keys+extra+127)&~(size_t)127,length=capacity*kv*dim*4;
            size_t previous=entry ? entry.data.length : 0;
            if (length>arContextBudget-arContextBytes+previous) {
                if (entry) { [arContexts removeObjectForKey:name];arContextBytes-=previous; }
                return nil;
            }
            id<MTLBuffer> data=[device newBufferWithLength:length options:maximum_metal_host_storage()];
            if (!data) { return nil; }
            entry=[Yue2Context new];entry.data=data;entry.capacity=capacity;entry.length=0;
            arContexts[name]=entry;arContextBytes=arContextBytes-previous+length;
        }
        uint16_t *target=entry.data.contents;
        size_t begin=entry.length,width=kv*dim;
        for (size_t head=0;head<kv;++head) {
            size_t offset=head*entry.capacity*dim;
            for (size_t row=begin;row<keys;++row) {
                for (size_t d=0;d<dim;++d) {
                    uint32_t kb,vb;size_t source=row*width+head*dim+d;
                    memcpy(&kb,k+source,4);memcpy(&vb,v+source,4);
                    target[offset+row*dim+d]=(uint16_t)(kb>>16);
                    target[kv*entry.capacity*dim+offset+row*dim+d]=(uint16_t)(vb>>16);
                }
            }
            if (entry.data.storageMode==MTLStorageModeManaged && keys>begin) {
                [entry.data didModifyRange:NSMakeRange((offset+begin*dim)*2,(keys-begin)*dim*2)];
                [entry.data didModifyRange:NSMakeRange((kv*entry.capacity*dim+offset+begin*dim)*2,(keys-begin)*dim*2)];
            }
        }
        entry.length=keys;
    return entry;
}
int yue2_metal_cached_attention(const float *q,const float *k,const float *v,float *out,
    size_t keys,size_t heads,size_t kv,size_t dim,size_t cache,size_t layer) {
    initialize();if (!queue||keys==0||keys>24576||dim==0||dim>256||kv==0||heads==0||heads%kv!=0) return 0;
    @autoreleasepool {
        [lock lock];
        loadPipelines();
        if (!cachedAttention) { [lock unlock];return 0; }
        Yue2Context *entry=contextEntry(k,v,keys,kv,dim,cache,layer,0);
        if (!entry) { [lock unlock];return 0; }
        MPSMatrix *query=maximum_metal_matrix(q,1,heads*dim,heads*dim,YES,&buffers[CachedQuery]);
        MPSMatrix *result=maximum_metal_matrix(out,1,heads*dim,heads*dim,NO,&buffers[CachedResult]);
        id<MTLCommandBuffer> command=[queue commandBuffer];
        if (!query||!result||!command) { [lock unlock];return 0; }
        CachedAttentionShape shape={(uint32_t)keys,(uint32_t)entry.capacity,(uint32_t)heads,
            (uint32_t)kv,(uint32_t)dim,(uint32_t)(heads/kv),1.0f/sqrtf(dim)};
        BOOL ok=encodeCachedAttention(command,query.data,entry.data,result.data,shape)
            &&maximum_metal_finish(command,result,out,1,heads*dim,heads*dim);
        [lock unlock];return ok;
    }
}

static id<MTLBuffer> rawVectorWeight(const GpuWeight *w,id<MTLCommandBuffer> command,
    size_t slot,NSString **nameOut,BOOL *admit) {
    NSString *name=[NSString stringWithFormat:@"%zu/%p/%zu/%zu/%d",w->mapping,w->raw,w->rows,w->cols,w->dtype];
    *nameOut=name;*admit=NO;
    id<MTLBuffer> data=vectors[name];
    if (data) return data;
    size_t length=w->rows*w->cols*(w->dtype==1 ? 4 : 2);
    *admit=length<=vectorBudget-vectorBytes;
    data=[device newBufferWithLength:length options:MTLResourceStorageModePrivate];
    id<MTLBuffer> staging=maximum_metal_buffer(&buffers[slot],length,maximum_metal_host_storage());
    if (!data||!staging) return nil;
    memcpy(staging.contents,w->raw,length);
    if (staging.storageMode==MTLStorageModeManaged) [staging didModifyRange:NSMakeRange(0,length)];
    id<MTLBlitCommandEncoder> blit=[command blitCommandEncoder];
    if (!blit) return nil;
    [blit copyFromBuffer:staging sourceOffset:0 toBuffer:data destinationOffset:0 size:length];
    [blit endEncoding];return data;
}
static BOOL encodeVector(id<MTLCommandBuffer> command,id<MTLBuffer> input,
    id<MTLBuffer> weight,const GpuWeight *w,id<MTLBuffer> output) {
    id<MTLComputeCommandEncoder> encoder=[command computeCommandEncoder];
    if (!encoder) return NO;
    VectorShape shape={(uint32_t)w->rows,(uint32_t)w->cols,(uint32_t)w->dtype,(uint32_t)w->rounded};
    [encoder setBuffer:weight offset:0 atIndex:0];[encoder setBuffer:input offset:0 atIndex:1];
    [encoder setBuffer:output offset:0 atIndex:2];
    dispatchVector(encoder,shape);
    [encoder endEncoding];return YES;
}
int yue2_metal_ar_stack(const float *input,float *out,float *shadow,const GpuLayer *layers,
    size_t count,size_t hidden,size_t heads,size_t kv,size_t dim,size_t intermediate,
    size_t prefix,size_t reserved,size_t cache,float eps,const float *cosine,const float *sine,size_t cacheLimit) {
    initialize();if (!queue||!count||!kv||!dim||prefix>=24576||reserved<=prefix||reserved>24576) return 0;
    @autoreleasepool {
        [lock lock];
        applyCacheLimit(cacheLimit);
        loadPipelines();
        if (!rms||!rotary||!point||!cachedAttention||!appendContext||!weightVector) {
            [lock unlock];return 0;
        }
        size_t existing=0;
        for (size_t index=0;index<count;++index) {
            Yue2Context *entry=arContexts[[NSString stringWithFormat:@"%zu/%zu",cache,index]];
            existing+=entry ? entry.data.length : 0;
        }
        // Reserve once for the request when possible. Repacking every 128
        // tokens otherwise copies the entire growing history repeatedly.
        size_t available=(arContextBudget-arContextBytes+existing)/(kv*dim*4*count);
        size_t capacity=MIN((reserved+127)&~(size_t)127,available&~(size_t)127);
        if (capacity<=prefix) { [lock unlock];return 0; }
        if (!vectorMode) { [weights removeAllObjects];weightBytes=0;vectorMode=YES; }
        size_t qwidth=heads*dim,kwidth=kv*dim;
        id<MTLBuffer> x=maximum_metal_buffer(&buffers[Hidden],hidden*4,MTLResourceStorageModePrivate);
        id<MTLBuffer> norm=maximum_metal_buffer(&buffers[Normalized],hidden*4,MTLResourceStorageModePrivate);
        id<MTLBuffer> q=maximum_metal_buffer(&buffers[Query],qwidth*4,MTLResourceStorageModePrivate);
        id<MTLBuffer> k=maximum_metal_buffer(&buffers[Key],kwidth*4,MTLResourceStorageModePrivate);
        id<MTLBuffer> v=maximum_metal_buffer(&buffers[Value],kwidth*4,MTLResourceStorageModePrivate);
        id<MTLBuffer> gate=maximum_metal_buffer(&buffers[Gate],intermediate*4,MTLResourceStorageModePrivate);
        id<MTLBuffer> up=maximum_metal_buffer(&buffers[Up],intermediate*4,MTLResourceStorageModePrivate);
        id<MTLBuffer> attended=maximum_metal_buffer(&buffers[Attended],qwidth*4,MTLResourceStorageModePrivate);
        id<MTLBuffer> projected=maximum_metal_buffer(&buffers[Projected],hidden*4,MTLResourceStorageModePrivate);
        MPSMatrix *cos=maximum_metal_matrix(cosine,1,dim/2,dim/2,YES,&buffers[Cosine]);
        MPSMatrix *sin=maximum_metal_matrix(sine,1,dim/2,dim/2,YES,&buffers[Sine]);
        MPSMatrix *initial=maximum_metal_matrix(input,1,hidden,hidden,YES,&buffers[Input]);
        MPSMatrix *saved=maximum_metal_matrix(shadow,1,count*2*kwidth,count*2*kwidth,NO,&buffers[Shadow]);
        if (!x||!norm||!q||!k||!v||!gate||!up||!attended||!projected||!cos||!sin||!initial||!saved) {
            [lock unlock];return 0;
        }
        BOOL cachedLayers[count];
        for (size_t index=0;index<count;++index) {
            cachedLayers[index]=YES;
            for (size_t j=0;j<7;++j) {
                const GpuWeight *w=&layers[index].weights[j];
                NSString *name=[NSString stringWithFormat:@"%zu/%p/%zu/%zu/%d",w->mapping,w->raw,w->rows,w->cols,w->dtype];
                if (!vectors[name]) cachedLayers[index]=NO;
            }
        }
        // Cached layer runs need no weight staging, so submit them together.
        size_t gammaWidth=hidden*2+dim*2;
        id<MTLBuffer> gamma=layerNorms(layers,count,hidden,dim);
        if (!gamma) { [lock unlock];return 0; }
        BOOL ok=YES;
        id<MTLCommandBuffer> command=nil;
        for (size_t index=0;index<count&&ok;++index) {
            @autoreleasepool {
                const GpuLayer *layer=layers+index;
                Yue2Context *entry=contextEntry(layer->key,layer->value,prefix,kv,dim,cache,index,capacity-prefix);
                if (!command) command=[queue commandBuffer];
                if (!entry||!command) { ok=NO;break; }
                id<MTLBuffer> w[7];NSString *names[7];BOOL admit[7];
                for (size_t j=0;j<7;++j) {
                    NSString *name=nil;
                    w[j]=rawVectorWeight(&layer->weights[j],command,LayerStaging+j,&name,&admit[j]);names[j]=name;
                    if (!w[j]) { ok=NO;break; }
                }
                if (!ok) break;
                size_t gammaOffset=index*gammaWidth*4;
                if (index==0) {
                    id<MTLBlitCommandEncoder> blit=[command blitCommandEncoder];
                    if (!blit) { ok=NO;break; }
                    [blit copyFromBuffer:initial.data sourceOffset:0 toBuffer:x destinationOffset:0 size:hidden*4];
                    [blit endEncoding];
                }
                ok=encodeNorm(command,x,gamma,gammaOffset,norm,1,hidden,eps)
                    &&encodeVector(command,norm,w[0],&layer->weights[0],q)
                    &&encodeVector(command,norm,w[1],&layer->weights[1],k)
                    &&encodeVector(command,norm,w[2],&layer->weights[2],v)
                    &&encodeRotary(command,q,gamma,gammaOffset+hidden*4,cos.data,sin.data,1,heads,dim,eps)
                    &&encodeRotary(command,k,gamma,gammaOffset+(hidden+dim)*4,cos.data,sin.data,1,kv,dim,eps);
                if (!ok) break;
                id<MTLComputeCommandEncoder> encoder=[command computeCommandEncoder];
                if (!encoder) { ok=NO;break; }
                struct { uint32_t position,capacity,kv,dim,layer; } append={
                    (uint32_t)prefix,(uint32_t)entry.capacity,(uint32_t)kv,(uint32_t)dim,(uint32_t)index};
                [encoder setBuffer:k offset:0 atIndex:0];[encoder setBuffer:v offset:0 atIndex:1];
                [encoder setBuffer:entry.data offset:0 atIndex:2];[encoder setBuffer:saved.data offset:0 atIndex:3];
                [encoder setBytes:&append length:sizeof(append) atIndex:4];
                maximum_metal_dispatch(encoder,appendContext,kwidth);[encoder endEncoding];
                CachedAttentionShape shape={(uint32_t)(prefix+1),(uint32_t)entry.capacity,(uint32_t)heads,
                    (uint32_t)kv,(uint32_t)dim,(uint32_t)(heads/kv),1.0f/sqrtf(dim)};
                ok=encodeCachedAttention(command,q,entry.data,attended,shape)
                    &&encodeVector(command,attended,w[3],&layer->weights[3],projected)
                    &&encodePoint(command,x,projected,hidden,2)
                    &&encodeNorm(command,x,gamma,gammaOffset+(hidden+dim*2)*4,norm,1,hidden,eps)
                    &&encodeVector(command,norm,w[4],&layer->weights[4],gate)
                    &&encodeVector(command,norm,w[5],&layer->weights[5],up)
                    &&encodePoint(command,gate,up,intermediate,1)
                    &&encodeVector(command,gate,w[6],&layer->weights[6],projected)
                    &&encodePoint(command,x,projected,hidden,2);
                if (!ok) break;
                entry.length=prefix+1;
                if (!cachedLayers[index] || index+1==count || !cachedLayers[index+1]) {
                    [command commit];[command waitUntilCompleted];ok=command.status==MTLCommandBufferStatusCompleted;
                    command=nil;
                    if (!ok) break;
                    for (size_t j=0;j<7;++j) {
                        if (admit[j]&&w[j].length<=vectorBudget-vectorBytes) {vectors[names[j]]=w[j];vectorBytes+=w[j].length;}
                    }
                }
            }
        }
        if (ok) {
            MPSMatrix *result=maximum_metal_matrix(out,1,hidden,hidden,NO,&buffers[Output]);
            id<MTLCommandBuffer> command=[queue commandBuffer];
            id<MTLBlitCommandEncoder> blit=result&&command ? [command blitCommandEncoder] : nil;
            ok=blit!=nil;
            if (ok) {
                [blit copyFromBuffer:x sourceOffset:0 toBuffer:result.data destinationOffset:0 size:hidden*4];
                if (saved.data.storageMode==MTLStorageModeManaged) [blit synchronizeResource:saved.data];
                [blit endEncoding];ok=maximum_metal_finish(command,result,out,1,hidden,hidden);
                if (ok) {
                    memcpy(shadow,saved.data.contents,count*2*kwidth*4);
                    // Managed CPU and GPU copies must agree before a later CPU
                    // append touches a neighbouring part of the same page.
                    for (size_t index=0;index<count&&!device.hasUnifiedMemory;++index) {
                        Yue2Context *entry=arContexts[[NSString stringWithFormat:@"%zu/%zu",cache,index]];
                        uint16_t *target=entry.data.contents;
                        for (size_t head=0;head<kv;++head) {
                            size_t offset=head*entry.capacity*dim+prefix*dim;
                            for (size_t d=0;d<dim;++d) {
                                uint32_t kb,vb;size_t source=index*2*kwidth+head*dim+d;
                                memcpy(&kb,shadow+source,4);memcpy(&vb,shadow+source+kwidth,4);
                                target[offset+d]=(uint16_t)(kb>>16);
                                target[kv*entry.capacity*dim+offset+d]=(uint16_t)(vb>>16);
                            }
                            if (entry.data.storageMode==MTLStorageModeManaged) {
                                [entry.data didModifyRange:NSMakeRange(offset*2,dim*2)];
                                [entry.data didModifyRange:NSMakeRange((kv*entry.capacity*dim+offset)*2,dim*2)];
                            }
                        }
                    }
                }
            }
        }
        // CPU fallback will recompute this token, so discard any partially
        // appended GPU context before it observes a different rounding path.
        if (!ok) { [arContexts removeAllObjects];arContextBytes=0; }
        [lock unlock];return ok;
    }
}
