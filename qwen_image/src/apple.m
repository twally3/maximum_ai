// Narrow bindings for Apple's Objective-C APIs. The CLI owns one serial Metal queue.
#import <Foundation/Foundation.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#import <ImageIO/ImageIO.h>

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static MPSCommandBuffer *commands, *pending;
static id<MTLLibrary> library;
static NSMutableDictionary *pipelines;
static NSCache *graphs;

bool gpu_start(const char *source) {
    @autoreleasepool {
        device = MTLCreateSystemDefaultDevice();
        if (!device || !MPSSupportsMTLDevice(device)) return false;
        queue = [device newCommandQueue];
        if (!queue) return false;
        pipelines = [NSMutableDictionary new];
        graphs = [NSCache new];
        graphs.countLimit = 128; // Bound shape variants in long-lived sessions.
        NSError *err = nil;
        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion3_2;
        library = [device newLibraryWithSource:@(source) options:opts error:&err];
        if (!library) NSLog(@"%@",err);
        return library != nil;
    }
}
static MPSCommandBuffer *batch(void) {
    if (!commands) commands = [MPSCommandBuffer commandBufferFromCommandQueue:queue];
    return commands;
}
// Keep at most one batch in flight while Rust encodes the next layers.
// Dependencies, including recycled temporaries, stay on the same serial queue.
static bool finish_pending(void) {
    if (!pending) return true;
    [pending waitUntilCompleted];
    NSError *error = pending.error;
    if (error) NSLog(@"%@",error);
    pending = nil;
    return !error;
}
bool gpu_submit(bool sync) {
    @autoreleasepool {
        [commands commit];
        bool ok = finish_pending();
        pending = commands;
        commands = nil;
        return sync ? finish_pending() && ok : ok;
    }
}
void *gpu_alloc(size_t n) {
    return (__bridge_retained void *)[device newBufferWithLength:n options:MTLResourceStorageModeShared];
}
void *gpu_ptr(void *b) { @autoreleasepool { return [(__bridge id<MTLBuffer>)b contents]; } }
void release_obj(void *b) { CFRelease(b); }

void gpu_run(const char *name, void **buffers, size_t count, uint32_t *params, size_t bytes,
             size_t x, size_t y, size_t threads) {
    @autoreleasepool {
        NSString *key = @(name);
        id<MTLComputePipelineState> state = pipelines[key];
        if (!state) {
            NSError *error = nil;
            state = [device newComputePipelineStateWithFunction:[library newFunctionWithName:key] error:&error];
            if (!state) { NSLog(@"%@ %@",key,error); abort(); }
            pipelines[key] = state;
        }
        id<MTLComputeCommandEncoder> enc = [batch() computeCommandEncoder];
        [enc setComputePipelineState:state];
        [enc setBytes:params length:bytes atIndex:0];
        for (NSUInteger i=0;i<count;i++) [enc setBuffer:(__bridge id)buffers[i] offset:0 atIndex:i+1];
        [enc dispatchThreadgroups:MTLSizeMake(x,y,1) threadsPerThreadgroup:MTLSizeMake(threads,1,1)];
        [enc endEncoding];
    }
}

// Cache compiled graphs by operation and dimensions, never by weight identity.
void gpu_graph(int op, void **buffers, uint32_t *p) {
    @autoreleasepool {
        NSData *key = [NSData dataWithBytes:p length:6*sizeof(uint32_t)];
        NSString *tag = [NSString stringWithFormat:@"%d-%@",op,key];
        NSArray *plan = [graphs objectForKey:tag];
        if (!plan) {
            MPSGraph *g = [MPSGraph new];
            NSMutableArray *inputs = [NSMutableArray new];
            MPSGraphTensor *(^input)(NSArray *) = ^(NSArray *shape) {
                MPSGraphTensor *t = [g placeholderWithShape:shape dataType:MPSDataTypeBFloat16 name:nil];
                [inputs addObject:t];
                return t;
            };
            MPSGraphTensor *out;
            if (op == 0 || op == 4) {
                MPSGraphTensor *x=input(@[@(p[0]),@(p[1])]);
                MPSGraphTensor *w;
                if (op == 4) {
                    w=input(@[@(p[1]),@(p[2])]);
                } else {
                    w=input(@[@(p[2]),@(p[1])]);
                    w=[g transposeTensor:w dimension:0 withDimension:1 name:nil];
                }
                out=[g matrixMultiplicationWithPrimaryTensor:x secondaryTensor:w name:nil];
                if (p[3]) out=[g additionWithPrimaryTensor:out secondaryTensor:input(@[@(p[2])]) name:nil];
            } else if (op == 1) {
                int h=p[0], w=p[1], c=p[2], d=p[3], k=p[4], s=p[5];
                MPSGraphTensor *x=input(@[@1,@(h),@(w),@(c)]);
                MPSGraphTensor *weight=input(@[@(d),@(c),@(k),@(k)]);
                MPSGraphConvolution2DOpDescriptor *desc=[MPSGraphConvolution2DOpDescriptor
                    descriptorWithStrideInX:s strideInY:s dilationRateInX:1 dilationRateInY:1 groups:1
                    paddingLeft:s==2?0:k/2 paddingRight:k/2 paddingTop:s==2?0:k/2 paddingBottom:k/2
                    paddingStyle:MPSGraphPaddingStyleExplicit dataLayout:MPSGraphTensorNamedDataLayoutNHWC
                    weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];
                out=[g convolution2DWithSourceTensor:x weightsTensor:weight descriptor:desc name:nil];
                out=[g additionWithPrimaryTensor:out secondaryTensor:input(@[@(d)]) name:nil];
            } else if(op==3){
                NSArray *qs=@[@1,@(p[0]),@(p[2]),@(p[3])];
                NSArray *ks=@[@1,@(p[1]),@(p[2]),@(p[3])];
                MPSGraphTensor *q=[g transposeTensor:input(qs) dimension:1 withDimension:2 name:nil];
                MPSGraphTensor *k=[g transposeTensor:input(ks) dimension:1 withDimension:2 name:nil];
                MPSGraphTensor *v=[g transposeTensor:input(ks) dimension:1 withDimension:2 name:nil];
                out=[g scaledDotProductAttentionWithQueryTensor:q keyTensor:k valueTensor:v scale:1.0f/sqrtf(p[3]) name:nil];
                out=[g transposeTensor:out dimension:1 withDimension:2 name:nil];
            } else {
                // Single-head VAE bottleneck. Chunk queries to bound the score matrix.
                MPSGraphTensor *q=input(@[@1,@1,@(p[0]),@(p[1])]);
                MPSGraphTensor *k=input(q.shape), *v=input(q.shape);
                NSMutableArray *parts=[NSMutableArray new];
                for(int i=0;i<p[0];i+=1024){
                    MPSGraphTensor *slice=[g sliceTensor:q dimension:2 start:i length:MIN(1024,p[0]-i) name:nil];
                    [parts addObject:[g scaledDotProductAttentionWithQueryTensor:slice keyTensor:k valueTensor:v
                        scale:1.0f/sqrtf(p[1]) name:nil]];
                }
                out=[g concatTensors:parts dimension:2 name:nil];
            }
            plan = @[g,inputs,out];
            [graphs setObject:plan forKey:tag];
        }
        MPSGraph *g=plan[0];
        NSArray *inputs=plan[1];
        MPSGraphTensor *out=plan[2];
        NSMutableDictionary *feeds=[NSMutableDictionary new];
        for(int i=0;i<inputs.count;i++){
            MPSGraphTensor *t=inputs[i];
            feeds[t]=[[MPSGraphTensorData alloc] initWithMTLBuffer:(__bridge id)buffers[i] shape:t.shape dataType:t.dataType];
        }
        MPSGraphTensorData *result=[[MPSGraphTensorData alloc] initWithMTLBuffer:(__bridge id)buffers[inputs.count]
            shape:out.shape dataType:out.dataType];
        [g encodeToCommandBuffer:batch() feeds:feeds targetOperations:nil resultsDictionary:@{out:result} executionDescriptor:nil];
    }
}

bool image_load(const char *file, uint32_t *width, uint32_t *height, uint8_t *rgba) {
    @autoreleasepool {
        CGImageSourceRef src=CGImageSourceCreateWithURL((__bridge CFURLRef)[NSURL fileURLWithPath:@(file)],NULL);
        if (!src) return false;
        CGImageRef img=CGImageSourceCreateImageAtIndex(src,0,NULL);
        CFRelease(src);
        if(!img) return false;
        if(!rgba) {
            *width=(uint32_t)CGImageGetWidth(img);
            *height=(uint32_t)CGImageGetHeight(img);
        } else {
            CGColorSpaceRef cs=CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
            CGContextRef ctx=CGBitmapContextCreate(rgba,*width,*height,8,*width*4,cs,
                kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big);
            CGColorSpaceRelease(cs);
            if (!ctx) {CGImageRelease(img); return false;}
            CGContextSetInterpolationQuality(ctx,kCGInterpolationHigh);
            CGContextDrawImage(ctx,CGRectMake(0,0,*width,*height),img);
            CGContextRelease(ctx);
        }
        CGImageRelease(img);
        return true;
    }
}
bool image_save(const char *file, uint32_t width, uint32_t height, uint8_t *rgba) {
    @autoreleasepool {
        CGColorSpaceRef cs=CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        CGDataProviderRef data=CGDataProviderCreateWithData(NULL,rgba,width*height*4,NULL);
        CGImageRef img=CGImageCreate(width,height,8,32,width*4,cs,kCGImageAlphaLast|kCGBitmapByteOrder32Big,
            data,NULL,false,kCGRenderingIntentDefault);
        CGImageDestinationRef dst=CGImageDestinationCreateWithURL((__bridge CFURLRef)[NSURL fileURLWithPath:@(file)],CFSTR("public.png"),1,NULL);
        bool ok=false;
        if(dst && img) {CGImageDestinationAddImage(dst,img,NULL); ok=CGImageDestinationFinalize(dst);}
        if(dst) CFRelease(dst);
        CGImageRelease(img);
        CGDataProviderRelease(data);
        CGColorSpaceRelease(cs);
        return ok;
    }
}
size_t gpu_bytes(void) { return device.currentAllocatedSize; }

// A residency hint avoids faulting the same weight pages back in every step.
void *gpu_resident(void **buffers,size_t count){
    @autoreleasepool {
        MTLResidencySetDescriptor *desc = [MTLResidencySetDescriptor new];
        desc.initialCapacity = count;
        id<MTLResidencySet> set = [device newResidencySetWithDescriptor:desc error:nil];
        for(size_t i=0;i<count;i++) [set addAllocation:(__bridge id)buffers[i]];
        [set commit];
        if(device.currentAllocatedSize > device.recommendedMaxWorkingSetSize) return NULL;
        [set requestResidency];
        if (set) [queue addResidencySet:set];
        return (__bridge_retained void *)set;
    }
}
void gpu_unpin(void *ptr){
    id<MTLResidencySet> set=(__bridge_transfer id)ptr;
    if (set) [queue removeResidencySet:set];
    [set endResidency];
}
