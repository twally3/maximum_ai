// Check one benchmark clip locally and save a 12-frame contact sheet.
#import <AVFoundation/AVFoundation.h>
#import <ImageIO/ImageIO.h>

int h3_read_sound(const char *file, float *samples, int capacity);

// Compare active pixel bytes only. Pixel buffers may use different row strides.
static bool same_frame(CVPixelBufferRef img, CMSampleBufferRef other, CMTime pts) {
    if (!other || CMTimeCompare(pts, CMSampleBufferGetPresentationTimeStamp(other))) return false;
    CVPixelBufferRef ref = CMSampleBufferGetImageBuffer(other);
    if (!ref || CVPixelBufferGetWidth(img) != CVPixelBufferGetWidth(ref) ||
        CVPixelBufferGetHeight(img) != CVPixelBufferGetHeight(ref) ||
        CVPixelBufferGetPixelFormatType(img) != CVPixelBufferGetPixelFormatType(ref) ||
        CVPixelBufferGetPlaneCount(ref) != 2 ||
        CVPixelBufferLockBaseAddress(ref, kCVPixelBufferLock_ReadOnly)) return false;
    bool equal = true;
    // In bi-planar 8-bit 4:2:0 each chroma row has width/2 interleaved pairs.
    for (int plane = 0; plane < 2 && equal; plane++) {
        const uint8_t *a = CVPixelBufferGetBaseAddressOfPlane(img, plane);
        const uint8_t *b = CVPixelBufferGetBaseAddressOfPlane(ref, plane);
        for (size_t y = 0; y < CVPixelBufferGetHeightOfPlane(img, plane); y++) {
            if (memcmp(a, b, CVPixelBufferGetWidth(img))) { equal = false; break; }
            a += CVPixelBufferGetBytesPerRowOfPlane(img, plane);
            b += CVPixelBufferGetBytesPerRowOfPlane(ref, plane);
        }
    }
    CVPixelBufferUnlockBaseAddress(ref, kCVPixelBufferLock_ReadOnly);
    return equal;
}

static bool sheet(AVAsset *asset, int frames, const char *file) {
    AVAssetImageGenerator *gen = [[AVAssetImageGenerator alloc] initWithAsset:asset];
    gen.requestedTimeToleranceBefore = gen.requestedTimeToleranceAfter = kCMTimeZero;
    CGColorSpaceRef space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGContextRef ctx = CGBitmapContextCreate(NULL, 1152, 864, 8, 0, space, (CGBitmapInfo)kCGImageAlphaNoneSkipLast);
    CGColorSpaceRelease(space);
    if (!ctx) return false;
    for (int i = 0; i < 12; i++) {
        CMTime time = CMTimeMake(lround(i * (frames-1) / 11.), 24);
        CGImageRef img = [gen copyCGImageAtTime:time actualTime:NULL error:NULL];
        if (!img) { CGContextRelease(ctx); return false; }
        CGFloat h = 384. * CGImageGetHeight(img) / CGImageGetWidth(img);
        CGContextDrawImage(ctx, CGRectMake(i%3*384, (3-i/3)*216+(216-h)/2, 384, h), img);
        CGImageRelease(img);
    }
    CGImageRef img = CGBitmapContextCreateImage(ctx);
    NSURL *url = [NSURL fileURLWithPath:@(file)];
    CGImageDestinationRef dest = CGImageDestinationCreateWithURL((__bridge CFURLRef)url, CFSTR("public.png"), 1, NULL);
    bool ok = false;
    if (dest) {
        CGImageDestinationAddImage(dest, img, NULL);
        ok = CGImageDestinationFinalize(dest);
        CFRelease(dest);
    }
    CGImageRelease(img);
    CGContextRelease(ctx);
    return ok;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 3 && argc != 4) { fprintf(stderr, "usage: inspect clip.mp4 sheet.png [reference.mp4]\n"); return 1; }
        // Match the generator's 17n + 5 rounding, including short diagnostics.
        const char *frames = getenv("H3_FRAMES");
        char *end;
        long requested = frames && *frames ? strtol(frames, &end, 10) : 120;
        if ((frames && *frames && *end) || requested < 22 || requested > 345) {
            fprintf(stderr, "H3_FRAMES must be between 22 and 345\n");
            return 1;
        }
        int expected = (int)((requested - 5 + 16) / 17 * 17 + 5);
        AVAsset *asset = [AVURLAsset URLAssetWithURL:[NSURL fileURLWithPath:@(argv[1])] options:nil];
        AVAssetTrack *v = [asset tracksWithMediaType:AVMediaTypeVideo].firstObject;
        AVAssetTrack *a = [asset tracksWithMediaType:AVMediaTypeAudio].firstObject;
        if (!v || !a) return 1;
        AVAssetReader *reader = [[AVAssetReader alloc] initWithAsset:asset error:NULL];
        NSDictionary *settings = @{(id)kCVPixelBufferPixelFormatTypeKey:@(kCVPixelFormatType_420YpCbCr8BiPlanarFullRange)};
        AVAssetReaderTrackOutput *out = [[AVAssetReaderTrackOutput alloc] initWithTrack:v outputSettings:settings];
        [reader addOutput:out];
        if (![reader startReading]) return 1;
        AVAssetReader *reference = nil;
        AVAssetReaderTrackOutput *ref = nil;
        if (argc == 4) {
            AVAsset *other = [AVURLAsset URLAssetWithURL:[NSURL fileURLWithPath:@(argv[3])] options:nil];
            AVAssetTrack *track = [other tracksWithMediaType:AVMediaTypeVideo].firstObject;
            if (!track) { fprintf(stderr, "Cannot read reference %s\n", argv[3]); return 1; }
            reference = [[AVAssetReader alloc] initWithAsset:other error:NULL];
            ref = [[AVAssetReaderTrackOutput alloc] initWithTrack:track outputSettings:settings];
            [reference addOutput:ref];
            if (![reference startReading]) return 1;
        }
        int w = v.naturalSize.width, h = v.naturalSize.height;
        uint8_t *prev = calloc(w, h);
        int n = 0, gaps = 0, duplicates = 0, worst = 0;
        double sum = 0, low = 256, high = 0;
        while (true) {
            CMSampleBufferRef buf = [out copyNextSampleBuffer];
            if (!buf) break;
            CMTime pts = CMSampleBufferGetPresentationTimeStamp(buf);
            if (CMTimeCompare(pts, CMTimeMake(n, 24))) gaps++;
            CVPixelBufferRef img = CMSampleBufferGetImageBuffer(buf);
            if (!img || CVPixelBufferGetWidth(img) != w || CVPixelBufferGetHeight(img) != h ||
                CVPixelBufferLockBaseAddress(img, kCVPixelBufferLock_ReadOnly)) return 1;
            if (ref) {
                CMSampleBufferRef other = [ref copyNextSampleBuffer];
                bool equal = same_frame(img, other, pts);
                if (other) CFRelease(other);
                if (!equal) {
                    CVPixelBufferUnlockBaseAddress(img, kCVPixelBufferLock_ReadOnly);
                    CFRelease(buf);
                    fprintf(stderr, "First video mismatch at frame %d\n", n);
                    return 1;
                }
            }
            const uint8_t *base = CVPixelBufferGetBaseAddressOfPlane(img, 0);
            size_t stride = CVPixelBufferGetBytesPerRowOfPlane(img, 0);
            uint64_t diff = 0;
            for (int y = 0; y < h; y++) {
                const uint8_t *row = base + y*stride;
                uint8_t *last = prev + y*w;
                for (int x = 0; x < w; x++) diff += abs(row[x] - last[x]);
                memcpy(last, row, w);
            }
            CVPixelBufferUnlockBaseAddress(img, kCVPixelBufferLock_ReadOnly);
            CFRelease(buf);
            if (n) {
                double delta = diff / ((double)w*h);
                if (!diff) duplicates++;
                if (delta > high) { high = delta; worst = n; }
                low = MIN(low, delta);
                sum += delta;
            }
            n++;
        }
        free(prev);
        if (reader.status != AVAssetReaderStatusCompleted || n < 2) { NSLog(@"%@", reader.error); return 1; }
        printf("%dx%d %.2f fps, %d frames, %d timestamp errors, %d adjacent luma duplicates\n",
               w, h, v.nominalFrameRate, n, gaps, duplicates);
        printf("Absolute luma change: mean %.3f, min %.3f, max %.3f at frame %d\n", sum/(n-1), low, high, worst);
        int capacity = 64000*(1+ceil(CMTimeGetSeconds(a.timeRange.duration)));
        float *pcm = calloc(capacity, sizeof(float));
        int count = h3_read_sound(argv[1], pcm, capacity);
        if (count <= 0 || count >= capacity) return 1;
        if (ref) {
            CMSampleBufferRef extra = [ref copyNextSampleBuffer];
            if (extra) { CFRelease(extra); fprintf(stderr, "Extra reference frames\n"); return 1; }
            if (reference.status != AVAssetReaderStatusCompleted) return 1;
            // AVFoundation may split the same PCM stream at different boundaries.
            float *other = calloc(capacity, sizeof(float));
            bool equal = h3_read_sound(argv[3], other, capacity) == count && !memcmp(pcm, other, count * sizeof(float));
            free(other);
            if (!equal) { fprintf(stderr, "Decoded audio differs\n"); return 1; }
            printf("All %d frames and %d PCM values match %s\n", n, count, argv[3]);
        }
        double power = 0, peak = 0;
        for (int i = 0; i < count; i++) {
            power += pcm[i]*pcm[i];
            peak = MAX(peak, fabs(pcm[i]));
        }
        free(pcm);
        printf("Stereo PCM %.4f s, RMS %.2f dBFS, peak %.2f dBFS\n",
               count/64000., 10*log10(power/count), 20*log10(peak));
        return !sheet(asset, n, argv[2]) || gaps || n != expected || !(power > 0);
    }
}
