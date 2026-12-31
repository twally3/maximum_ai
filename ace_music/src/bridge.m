#import <Metal/Metal.h>
#import <NaturalLanguage/NaturalLanguage.h>
#import "shader.inc"

// Restrict unplanned vocals to languages used to train the DiT. Return
// the two ASCII letters by value so no Objective-C object escapes the pool.
uint16_t ace_language(const uint8_t *utf8, size_t size) {
    @autoreleasepool {
        NSString *text = [[NSString alloc] initWithBytes:utf8 length:size encoding:NSUTF8StringEncoding];
        NSString *codes = @"en es pt ja fr ru ko de it tr id pl th hi sv vi ar he nl zh-Hans zh-Hant "
                           "nb uk el tl fi hu cs hr da ca ro ms fa sr pa bn af ta az sk sw zu lv te bg "
                           "lt kk is ur la";
        NLLanguageRecognizer *recognizer = [NLLanguageRecognizer new];
        recognizer.languageConstraints = [codes componentsSeparatedByString:@" "];
        [recognizer processString:text];
        NSString *language = recognizer.dominantLanguage;
        if (language.length < 2 || [language isEqualToString:NLLanguageUndetermined])
            return 0;
        return ([language characterAtIndex:0] << 8) | [language characterAtIndex:1];
    }
}

// One serial encoder per Rust session. Command buffers retain their resources
// until completion, including scratch recycled between dependent dispatches.
@interface AceDevice : NSObject {
  @public
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLCommandBuffer> command;
    id<MTLComputeCommandEncoder> encoder;
    NSMutableDictionary *kernels;
    NSMutableArray<id<MTLCommandBuffer>> *pending;
}
@end
@implementation AceDevice
@end

void *ace_create(void) {
    @autoreleasepool {
        AceDevice *s = [AceDevice new];
        s->device = MTLCreateSystemDefaultDevice();
        if (![s->device supportsFamily:MTLGPUFamilyApple7])
            return NULL;
        s->queue = [s->device newCommandQueue];
        if (!s->queue)
            return NULL;
        NSError *error = nil;
        id<MTLLibrary> lib = [s->device newLibraryWithSource:@(shader_source) options:nil error:&error];
        if (!lib) {
            NSLog(@"ACE shader: %@", error);
            return NULL;
        }
        s->pending = [NSMutableArray new];
        s->kernels = [NSMutableDictionary new];
        for (NSString *name in lib.functionNames) {
            id<MTLFunction> fn = [lib newFunctionWithName:name];
            id<MTLComputePipelineState> pipeline = [s->device newComputePipelineStateWithFunction:fn
                                                                                            error:&error];
            if (!pipeline) {
                NSLog(@"ACE pipeline: %@", error);
                return NULL;
            }
            s->kernels[name] = pipeline;
        }
        return (__bridge_retained void *)s;
    }
}
void ace_release(void *ptr) { CFRelease(ptr); }
void *ace_alloc(AceDevice *s, size_t size) {
    @autoreleasepool {
        id<MTLBuffer> b = [s->device newBufferWithLength:size options:MTLResourceStorageModeShared];
        return (__bridge_retained void *)b;
    }
}
void *ace_contents(id<MTLBuffer> b) { return b.contents; }
bool ace_run(AceDevice *s, const char *name, size_t count, size_t width, void **buffers, size_t n,
             const uint32_t *params, size_t bytes) {
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = s->kernels[@(name)];
        if (!pipeline || width > pipeline.maxTotalThreadsPerThreadgroup)
            return false;
        if (!s->encoder) {
            s->command = [s->queue commandBuffer];
            s->encoder = [s->command computeCommandEncoder];
            if (!s->encoder)
                return false;
        }
        [s->encoder setComputePipelineState:pipeline];
        [s->encoder setBytes:params length:bytes atIndex:0];
        for (size_t i = 0; i < n; ++i)
            [s->encoder setBuffer:(__bridge id<MTLBuffer>)buffers[i] offset:0 atIndex:i + 1];
        [s->encoder dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
        return true;
    }
}
void ace_commit(AceDevice *s) {
    if (s->command) {
        [s->encoder endEncoding];
        [s->command commit];
        [s->pending addObject:s->command];
        s->encoder = nil;
        s->command = nil;
    }
}
bool ace_wait(AceDevice *s) {
    @autoreleasepool {
        ace_commit(s);
        bool success = true;
        for (id<MTLCommandBuffer> command in s->pending) {
            [command waitUntilCompleted];
            if (command.error) {
                NSLog(@"ACE command: %@", command.error);
                success = false;
            }
        }
        [s->pending removeAllObjects];
        return success;
    }
}
