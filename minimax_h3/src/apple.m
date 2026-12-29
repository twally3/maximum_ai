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

// Gate long sequences conservatively. A backend that materializes the full
// attention score matrix would need over 140 GiB at the native canvas.
static bool supports_long_sdpa(id<MTLDevice> gpu) {
    if ([NSProcessInfo.processInfo isOperatingSystemAtLeastVersion:(NSOperatingSystemVersion){27,0,0}]) return [gpu supportsFamily:MTLGPUFamilyApple9];
    return false;
}
bool h3_gpu_long_sdpa(void) { return supports_long_sdpa(device); }
// Preflight must not compile shaders or touch the active inference queue.
bool h3_default_long_sdpa(void) { return supports_long_sdpa(MTLCreateSystemDefaultDevice()); }

// Restrict the CPU/GPU balance to hardware measured with these BLAS kernels.
bool h3_gpu_split_projections(void) {
    if ([NSProcessInfo.processInfo isOperatingSystemAtLeastVersion:(NSOperatingSystemVersion){27,0,0}]) {
        return [device.name isEqualToString:@"Apple M3 Max"] &&
               NSProcessInfo.processInfo.physicalMemory >= (48ULL << 30);
    }
    return false;
}

bool h3_gpu_start(const char *source) {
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
bool h3_gpu_submit(bool sync) {
    @autoreleasepool {
        [commands commit];
        bool ok = finish_pending();
        pending = commands;
        commands = nil;
        return sync ? finish_pending() && ok : ok;
    }
}
void *h3_gpu_alloc(size_t n) {
    return (__bridge_retained void *)[device newBufferWithLength:n options:MTLResourceStorageModeShared];
}
void *h3_gpu_ptr(void *b) { @autoreleasepool { return [(__bridge id<MTLBuffer>)b contents]; } }
void h3_release_obj(void *b) { CFRelease(b); }

void h3_gpu_run(const char *name, void **buffers, size_t count, uint32_t *params, size_t bytes,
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
void h3_gpu_graph(int op, void **buffers, uint32_t *p) {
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
            if (op == 0) {
                MPSGraphTensor *x=input(@[@(p[0]),@(p[1])]);
                MPSGraphTensor *w=[g transposeTensor:input(@[@(p[2]),@(p[1])]) dimension:0 withDimension:1 name:nil];
                out=[g matrixMultiplicationWithPrimaryTensor:x secondaryTensor:w name:nil];
                if (p[3]) out=[g additionWithPrimaryTensor:out secondaryTensor:input(@[@(p[2])]) name:nil];
            } else if (op == 4) {
                NSArray *shape = @[@1,@(p[2]),@(p[0]),@(p[3])];
                MPSGraphTensor *q=input(shape), *k=input(shape), *v=input(shape);
                out=[g scaledDotProductAttentionWithQueryTensor:q keyTensor:k valueTensor:v scale:1.0f/sqrtf(p[3]) name:nil];
            } else {
                NSArray *qs=@[@(p[4]),@(p[0]),@(p[2]),@(p[3])];
                NSArray *ks=@[@(p[4]),@(p[1]),@(p[2]),@(p[3])];
                MPSGraphTensor *q=[g transposeTensor:input(qs) dimension:1 withDimension:2 name:nil];
                MPSGraphTensor *k=[g transposeTensor:input(ks) dimension:1 withDimension:2 name:nil];
                MPSGraphTensor *v=[g transposeTensor:input(ks) dimension:1 withDimension:2 name:nil];
                out=[g scaledDotProductAttentionWithQueryTensor:q keyTensor:k valueTensor:v scale:1.0f/sqrtf(p[3]) name:nil];
                out=[g transposeTensor:out dimension:1 withDimension:2 name:nil];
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

void *h3_pool_start(void) { extern void *objc_autoreleasePoolPush(void); return objc_autoreleasePoolPush(); }
void h3_pool_end(void *pool) { extern void objc_autoreleasePoolPop(void *); objc_autoreleasePoolPop(pool); }

bool h3_image_load(const char *file, uint32_t *width, uint32_t *height, uint8_t *rgba,uint32_t crop) {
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
            CGFloat w=*width,h=*height;
            if(crop){
                CGFloat scale=MAX(w/CGImageGetWidth(img),h/CGImageGetHeight(img));
                w=round(CGImageGetWidth(img)*scale); h=round(CGImageGetHeight(img)*scale);
            }
            CGContextDrawImage(ctx,CGRectMake(-floor((w-*width)/2),-floor((h-*height)/2),w,h),img);
            CGContextRelease(ctx);
        }
        CGImageRelease(img);
        return true;
    }
}
size_t h3_gpu_bytes(void) { return device.currentAllocatedSize; }

#import <AVFoundation/AVFoundation.h>
// Synchronous file APIs are used from the command-line worker only.
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
static AVURLAsset *local_asset(const char *file){
    return [AVURLAsset URLAssetWithURL:[NSURL fileURLWithPath:@(file)] options:nil];
}
int h3_read_sound(const char *file, float *samples, int capacity){
    @try { @autoreleasepool{
        AVURLAsset *asset=local_asset(file);
        AVAssetTrack *track=[asset tracksWithMediaType:AVMediaTypeAudio].firstObject;
        if(!track)return 0;
        NSError *error=nil;
        AVAssetReader *reader=[[AVAssetReader alloc]initWithAsset:asset error:&error];
        NSDictionary *settings=@{AVFormatIDKey:@(kAudioFormatLinearPCM), AVSampleRateKey:@32000,
            AVNumberOfChannelsKey:@2, AVLinearPCMBitDepthKey:@32,AVLinearPCMIsFloatKey:@YES,
            AVLinearPCMIsNonInterleaved:@NO, AVLinearPCMIsBigEndianKey:@NO};
        AVAssetReaderTrackOutput *out=[[AVAssetReaderTrackOutput alloc]initWithTrack:track outputSettings:settings];
        [reader addOutput:out];
        if(![reader startReading])return -1;
        int n=0;
        while(n<capacity){
            CMSampleBufferRef buf=[out copyNextSampleBuffer];
            if(!buf)break;
            CMBlockBufferRef block=CMSampleBufferGetDataBuffer(buf);
            size_t len=MIN((capacity-n)*sizeof(float),CMBlockBufferGetDataLength(block));
            OSStatus status=CMBlockBufferCopyDataBytes(block,0,len,samples+n);
            CFRelease(buf);
            if(status)return -1;
            n+=len/sizeof(float);
        }
        if(reader.error){NSLog(@"%@",reader.error);return -1;}
        return n;
    } } @catch(NSException *e){NSLog(@"%@",e);return -1;}
}
int h3_read_frames(const char *file, uint32_t *w, uint32_t *h, uint8_t *rgba,int limit){
    @try { @autoreleasepool{
        AVURLAsset *asset=local_asset(file);
        AVAssetTrack *track=[asset tracksWithMediaType:AVMediaTypeVideo].firstObject;
        if(!track)return -1;
        int count=MIN(limit,lround(CMTimeGetSeconds(track.timeRange.duration)*24));
        if(!rgba){
            CGSize size=CGSizeApplyAffineTransform(track.naturalSize,track.preferredTransform);
            *w=fabs(size.width);*h=fabs(size.height);
            return count;
        }
        AVAssetImageGenerator *gen=[[AVAssetImageGenerator alloc]initWithAsset:asset];
        gen.appliesPreferredTrackTransform=YES;
        gen.requestedTimeToleranceBefore=kCMTimeZero;
        gen.requestedTimeToleranceAfter=kCMTimeZero;
        CGColorSpaceRef cs=CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        for(int i=0;i<count;i++)@autoreleasepool{
            CGImageRef img=[gen copyCGImageAtTime:CMTimeMake(i,24) actualTime:NULL error:NULL];
            if(!img){CGColorSpaceRelease(cs);return -1;}
            CGContextRef ctx=CGBitmapContextCreate(rgba+(size_t)i*(*w)*(*h)*4,*w,*h,8,*w*4,cs,
                kCGImageAlphaPremultipliedLast|kCGBitmapByteOrder32Big);
            if(!ctx){CGImageRelease(img);CGColorSpaceRelease(cs);return -1;}
            CGContextSetInterpolationQuality(ctx,kCGInterpolationHigh);
            CGContextDrawImage(ctx,CGRectMake(0,0,*w,*h),img);
            CGContextRelease(ctx);
            CGImageRelease(img);
        }
        CGColorSpaceRelease(cs);
        return count;
    } } @catch(NSException *e){NSLog(@"%@",e);return -1;}
}
static bool append_sound(AVAssetWriterInput *input,const float *pcm,int start,int length){
    AudioStreamBasicDescription desc={32000,kAudioFormatLinearPCM,kAudioFormatFlagsNativeFloatPacked,8,1,8,2,32,0};
    CMAudioFormatDescriptionRef fmt=NULL;
    if(CMAudioFormatDescriptionCreate(NULL,&desc,0,NULL,0,NULL,NULL,&fmt))return false;
    CMBlockBufferRef block=NULL;
    CMSampleBufferRef buf=NULL;
    size_t bytes=length*8;
    OSStatus err=CMBlockBufferCreateWithMemoryBlock(NULL,NULL,bytes,NULL,NULL,0,bytes,0,&block);
    if(!err)err=CMBlockBufferReplaceDataBytes(pcm+2*start,block,0,bytes);
    if(!err)err=CMAudioSampleBufferCreateReadyWithPacketDescriptions(NULL,block,fmt,length,CMTimeMake(start,32000),NULL,&buf);
    bool ok=!err && [input appendSampleBuffer:buf];
    if(buf)CFRelease(buf);
    if(block)CFRelease(block);
    CFRelease(fmt);
    return ok;
}
bool h3_write_mp4(const char *file,int w,int h,const uint8_t *bgra,int frames,const float *pcm,int samples){
    @try { @autoreleasepool{
        NSError *error=nil;
        AVAssetWriter *writer=[[AVAssetWriter alloc]initWithURL:[NSURL fileURLWithPath:@(file)]
            fileType:AVFileTypeMPEG4 error:&error];
        if(!writer){NSLog(@"%@",error);return false;}
        AVAssetWriterInput *video=[AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeVideo
            outputSettings:@{AVVideoCodecKey:AVVideoCodecTypeH264,AVVideoWidthKey:@(w),AVVideoHeightKey:@(h),
            AVVideoCompressionPropertiesKey:@{AVVideoAverageBitRateKey:@(MAX(800000,w*h*12))}}];
        AVAssetWriterInput *audio=[AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeAudio
            outputSettings:@{AVFormatIDKey:@(kAudioFormatMPEG4AAC),AVNumberOfChannelsKey:@2,AVSampleRateKey:@32000,AVEncoderBitRateKey:@128000}];
        AVAssetWriterInputPixelBufferAdaptor *adaptor=[AVAssetWriterInputPixelBufferAdaptor
            assetWriterInputPixelBufferAdaptorWithAssetWriterInput:video sourcePixelBufferAttributes:@{
            (id)kCVPixelBufferPixelFormatTypeKey:@(kCVPixelFormatType_32BGRA),
            (id)kCVPixelBufferWidthKey:@(w),(id)kCVPixelBufferHeightKey:@(h)}];
        [writer addInput:video];[writer addInput:audio];
        if(![writer startWriting]){NSLog(@"%@",writer.error);return false;}
        [writer startSessionAtSourceTime:kCMTimeZero];
        int i=0,j=0,idle=0;
        while(i<frames || j<samples)@autoreleasepool{
            if(writer.error||idle>30000){NSLog(@"%@",writer.error);return false;}
            bool progress=false;
            if(i<frames && video.readyForMoreMediaData){
                CVPixelBufferRef pixel=NULL;
                if(CVPixelBufferPoolCreatePixelBuffer(NULL,adaptor.pixelBufferPool,&pixel))return false;
                CVPixelBufferLockBaseAddress(pixel,0);
                for(int r=0;r<h;r++)memcpy((uint8_t *)CVPixelBufferGetBaseAddress(pixel)+r*CVPixelBufferGetBytesPerRow(pixel),
                    bgra+((size_t)i*h+r)*w*4,w*4);
                CVPixelBufferUnlockBaseAddress(pixel,0);
                bool ok=[adaptor appendPixelBuffer:pixel withPresentationTime:CMTimeMake(i,24)];
                CVPixelBufferRelease(pixel);
                if(!ok)return false;
                if(++i==frames)[video markAsFinished];
                progress=true;
            }
            if(j<samples && audio.readyForMoreMediaData){
                int n=MIN(4096,samples-j);
                if(!append_sound(audio,pcm,j,n))return false;
                j+=n;
                if(j==samples)[audio markAsFinished];
                progress=true;
            }
            if(progress)idle=0;else{[NSThread sleepForTimeInterval:0.001];idle++;}
        }
        [writer endSessionAtSourceTime:CMTimeMake(frames,24)];
        dispatch_semaphore_t done=dispatch_semaphore_create(0);
        [writer finishWritingWithCompletionHandler:^{dispatch_semaphore_signal(done);}];
        dispatch_semaphore_wait(done,DISPATCH_TIME_FOREVER);
        if(writer.error)NSLog(@"%@",writer.error);
        return writer.status==AVAssetWriterStatusCompleted;
    } } @catch(NSException *e){NSLog(@"%@",e);return false;}
}
