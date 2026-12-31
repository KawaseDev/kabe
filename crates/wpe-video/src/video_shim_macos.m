#import <Foundation/Foundation.h>
#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Accelerate/Accelerate.h>

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <unistd.h>
#include <fcntl.h>

#define WPE_MAX_DMABUF_OBJECTS 4
#define WPE_MAX_DMABUF_PLANES 4

#define WPE_HW_NONE          0
#define WPE_HW_VAAPI         1
#define WPE_HW_NVDEC         2
#define WPE_HW_VIDEOTOOLBOX  3

typedef struct WpeVideoInfo {
    uint32_t width;
    uint32_t height;
    double fps;
    int32_t hw_accel;
    int32_t hw_backend;
    char codec_name[64];
} WpeVideoInfo;

typedef struct WpeFrameMeta {
    uint32_t width;
    uint32_t height;
    uint32_t out_width;
    uint32_t out_height;
    double pts_sec;
    double duration_sec;
    int32_t is_hw_vaapi;
    int32_t hw_backend;
} WpeFrameMeta;

typedef struct WpeDmaBufPlaneDesc {
    uint32_t object_index;
    uint32_t offset;
    uint32_t pitch;
    uint64_t modifier;
    uint32_t layer_drm_format;
} WpeDmaBufPlaneDesc;

typedef struct WpeDmaBufDesc {
    uint32_t width;
    uint32_t height;
    uint32_t surface_width;
    uint32_t surface_height;
    uint32_t fourcc;
    uint32_t num_objects;
    int32_t object_fds[WPE_MAX_DMABUF_OBJECTS];
    uint32_t object_sizes[WPE_MAX_DMABUF_OBJECTS];
    uint64_t object_modifiers[WPE_MAX_DMABUF_OBJECTS];
    uint32_t num_layers;
    uint32_t num_planes;
    WpeDmaBufPlaneDesc planes[WPE_MAX_DMABUF_PLANES];
} WpeDmaBufDesc;

typedef struct WpeVideoCtx {
    void *asset_ref;        /* CFBridgingRetain(AVURLAsset *) */
    void *track_ref;        /* CFBridgingRetain(AVAssetTrack *) */
    void *reader_ref;       /* CFBridgingRetain(AVAssetReader *) */
    void *output_ref;       /* CFBridgingRetain(AVAssetReaderTrackOutput *) */
    CMSampleBufferRef cur_sample;

    char *temp_file_path;   /* Non-NULL for in-memory videos; unlinked on close */

    uint32_t width;
    uint32_t height;
    uint32_t max_out_w;
    uint32_t max_out_h;
    double fps;
    double last_pts_sec;
    double last_duration_sec;
    char codec_name[64];

    /* Reusable scratch buffer for SIMD downscale before RGBA swizzle */
    uint8_t *scale_buf;
    size_t scale_buf_cap;
} WpeVideoCtx;

static void write_err(char *err_buf, size_t err_buf_len, const char *msg) {
    if (!err_buf || err_buf_len == 0) {
        return;
    }
    if (!msg) {
        err_buf[0] = '\0';
        return;
    }
    snprintf(err_buf, err_buf_len, "%s", msg);
}

static void compute_scaled_size(const WpeVideoCtx *ctx,
                                uint32_t src_w,
                                uint32_t src_h,
                                uint32_t *out_w,
                                uint32_t *out_h) {
    uint32_t dst_w = src_w;
    uint32_t dst_h = src_h;
    if (ctx && ctx->max_out_w > 0 && ctx->max_out_h > 0 &&
        (src_w > ctx->max_out_w || src_h > ctx->max_out_h)) {
        if ((uint64_t)ctx->max_out_w * (uint64_t)src_h <=
            (uint64_t)ctx->max_out_h * (uint64_t)src_w) {
            dst_w = ctx->max_out_w & ~1u;
            dst_h = (uint32_t)(((uint64_t)src_h * (uint64_t)ctx->max_out_w) / (uint64_t)src_w) & ~1u;
        } else {
            dst_h = ctx->max_out_h & ~1u;
            dst_w = (uint32_t)(((uint64_t)src_w * (uint64_t)ctx->max_out_h) / (uint64_t)src_h) & ~1u;
        }
        if (dst_w < 2) dst_w = 2;
        if (dst_h < 2) dst_h = 2;
    }
    *out_w = dst_w;
    *out_h = dst_h;
}

static void release_reader(WpeVideoCtx *ctx) {
    if (ctx->cur_sample) {
        CFRelease(ctx->cur_sample);
        ctx->cur_sample = NULL;
    }
    if (ctx->reader_ref) {
        AVAssetReader *reader = (__bridge_transfer AVAssetReader *)ctx->reader_ref;
        [reader cancelReading];
        ctx->reader_ref = NULL;
        (void)reader;
    }
    if (ctx->output_ref) {
        AVAssetReaderTrackOutput *out = (__bridge_transfer AVAssetReaderTrackOutput *)ctx->output_ref;
        ctx->output_ref = NULL;
        (void)out;
    }
}

static int start_reader(WpeVideoCtx *ctx, char *err_buf, size_t err_buf_len) {
    release_reader(ctx);

    AVURLAsset *asset = (__bridge AVURLAsset *)ctx->asset_ref;
    AVAssetTrack *track = (__bridge AVAssetTrack *)ctx->track_ref;
    if (!asset || !track) {
        write_err(err_buf, err_buf_len, "missing AVAsset or video track");
        return -1;
    }

    NSError *error = nil;
    AVAssetReader *reader = [[AVAssetReader alloc] initWithAsset:asset error:&error];
    if (!reader || error) {
        const char *desc = error ? [[error localizedDescription] UTF8String] : "AVAssetReader init failed";
        write_err(err_buf, err_buf_len, desc);
        return -1;
    }

    /* Request IOSurface-backed BGRA32 so VideoToolbox decodes & converts YUV->BGRA in hardware. */
    NSDictionary *settings = @{
        (id)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_32BGRA),
        (id)kCVPixelBufferIOSurfacePropertiesKey: @{}
    };
    AVAssetReaderTrackOutput *output =
        [[AVAssetReaderTrackOutput alloc] initWithTrack:track outputSettings:settings];
    output.alwaysCopiesSampleData = NO;

    if (![reader canAddOutput:output]) {
        write_err(err_buf, err_buf_len, "AVAssetReader cannot add video track output");
        return -1;
    }
    [reader addOutput:output];

    if (![reader startReading]) {
        const char *desc = reader.error
            ? [[reader.error localizedDescription] UTF8String]
            : "AVAssetReader startReading failed";
        write_err(err_buf, err_buf_len, desc);
        return -1;
    }

    ctx->reader_ref = (void *)CFBridgingRetain(reader);
    ctx->output_ref = (void *)CFBridgingRetain(output);
    return 0;
}

static void extract_codec_name(AVAssetTrack *track, char *out_name, size_t cap) {
    NSArray *descs = track.formatDescriptions;
    if (descs.count > 0) {
        CMFormatDescriptionRef fmt = (__bridge CMFormatDescriptionRef)descs[0];
        FourCharCode sub = CMFormatDescriptionGetMediaSubType(fmt);
        switch (sub) {
            case kCMVideoCodecType_H264:
                snprintf(out_name, cap, "h264");
                return;
            case kCMVideoCodecType_HEVC:
            case kCMVideoCodecType_HEVCWithAlpha:
                snprintf(out_name, cap, "hevc");
                return;
            case kCMVideoCodecType_VP9:
                snprintf(out_name, cap, "vp9");
                return;
            case kCMVideoCodecType_AV1:
                snprintf(out_name, cap, "av1");
                return;
            case kCMVideoCodecType_MPEG4Video:
                snprintf(out_name, cap, "mpeg4");
                return;
            default: {
                char fcc[5];
                fcc[0] = (char)((sub >> 24) & 0xFF);
                fcc[1] = (char)((sub >> 16) & 0xFF);
                fcc[2] = (char)((sub >> 8) & 0xFF);
                fcc[3] = (char)(sub & 0xFF);
                fcc[4] = '\0';
                snprintf(out_name, cap, "%s", fcc);
                return;
            }
        }
    }
    snprintf(out_name, cap, "videotoolbox");
}

static WpeVideoCtx *open_url_internal(NSURL *url,
                                      char *temp_path_owned,
                                      char *err_buf,
                                      size_t err_buf_len) {
    NSDictionary *opts = @{ AVURLAssetPreferPreciseDurationAndTimingKey: @NO };
    AVURLAsset *asset = [AVURLAsset URLAssetWithURL:url options:opts];
    if (!asset) {
        if (temp_path_owned) {
            unlink(temp_path_owned);
            free(temp_path_owned);
        }
        write_err(err_buf, err_buf_len, "failed to create AVURLAsset");
        return NULL;
    }

    NSArray<AVAssetTrack *> *videoTracks = [asset tracksWithMediaType:AVMediaTypeVideo];
    if (videoTracks.count == 0) {
        if (temp_path_owned) {
            unlink(temp_path_owned);
            free(temp_path_owned);
        }
        write_err(err_buf, err_buf_len, "no decodable video track found in media");
        return NULL;
    }

    AVAssetTrack *track = videoTracks[0];
    CGSize nat = track.naturalSize;
    if (nat.width <= 0 || nat.height <= 0) {
        if (temp_path_owned) {
            unlink(temp_path_owned);
            free(temp_path_owned);
        }
        write_err(err_buf, err_buf_len, "video track has zero dimensions");
        return NULL;
    }

    WpeVideoCtx *ctx = (WpeVideoCtx *)calloc(1, sizeof(WpeVideoCtx));
    if (!ctx) {
        if (temp_path_owned) {
            unlink(temp_path_owned);
            free(temp_path_owned);
        }
        write_err(err_buf, err_buf_len, "out of memory");
        return NULL;
    }

    ctx->asset_ref = (void *)CFBridgingRetain(asset);
    ctx->track_ref = (void *)CFBridgingRetain(track);
    ctx->temp_file_path = temp_path_owned;
    ctx->width = (uint32_t)llround(fabs(nat.width));
    ctx->height = (uint32_t)llround(fabs(nat.height));

    float nominal = track.nominalFrameRate;
    if (nominal > 0.5f && nominal <= 240.0f) {
        ctx->fps = (double)nominal;
    } else {
        CMTime minDur = track.minFrameDuration;
        if (CMTIME_IS_VALID(minDur) && minDur.value > 0 && minDur.timescale > 0) {
            double d = CMTimeGetSeconds(minDur);
            ctx->fps = (d > 0.001) ? (1.0 / d) : 30.0;
        } else {
            ctx->fps = 30.0;
        }
    }
    ctx->last_pts_sec = 0.0;
    ctx->last_duration_sec = (ctx->fps > 0.0) ? (1.0 / ctx->fps) : (1.0 / 30.0);
    extract_codec_name(track, ctx->codec_name, sizeof(ctx->codec_name));

    if (start_reader(ctx, err_buf, err_buf_len) != 0) {
        void wpe_vid_close(WpeVideoCtx *);
        wpe_vid_close(ctx);
        return NULL;
    }

    return ctx;
}

void wpe_vid_close(WpeVideoCtx *ctx) {
    if (!ctx) {
        return;
    }
    @autoreleasepool {
        release_reader(ctx);
        if (ctx->track_ref) {
            AVAssetTrack *t = (__bridge_transfer AVAssetTrack *)ctx->track_ref;
            ctx->track_ref = NULL;
            (void)t;
        }
        if (ctx->asset_ref) {
            AVURLAsset *a = (__bridge_transfer AVURLAsset *)ctx->asset_ref;
            ctx->asset_ref = NULL;
            (void)a;
        }
        if (ctx->temp_file_path) {
            unlink(ctx->temp_file_path);
            free(ctx->temp_file_path);
            ctx->temp_file_path = NULL;
        }
        if (ctx->scale_buf) {
            free(ctx->scale_buf);
            ctx->scale_buf = NULL;
            ctx->scale_buf_cap = 0;
        }
        free(ctx);
    }
}

WpeVideoCtx *wpe_vid_open_file(const char *path,
                               int32_t try_vaapi,
                               char *err_buf,
                               size_t err_buf_len) {
    (void)try_vaapi;
    if (!path || path[0] == '\0') {
        write_err(err_buf, err_buf_len, "empty file path");
        return NULL;
    }
    @autoreleasepool {
        NSString *nsPath = [NSString stringWithUTF8String:path];
        if (!nsPath) {
            write_err(err_buf, err_buf_len, "invalid UTF-8 file path");
            return NULL;
        }
        NSURL *url = [NSURL fileURLWithPath:nsPath];
        return open_url_internal(url, NULL, err_buf, err_buf_len);
    }
}

WpeVideoCtx *wpe_vid_open_memory(const uint8_t *data,
                                 size_t len,
                                 int32_t try_vaapi,
                                 char *err_buf,
                                 size_t err_buf_len) {
    (void)try_vaapi;
    if (!data || len == 0) {
        write_err(err_buf, err_buf_len, "empty memory buffer");
        return NULL;
    }
    @autoreleasepool {
        NSString *tmpDir = NSTemporaryDirectory();
        NSString *tmpl = [tmpDir stringByAppendingPathComponent:@"kabe_mem_XXXXXX.mp4"];
        const char *tmpl_c = [tmpl fileSystemRepresentation];
        size_t slen = strlen(tmpl_c);
        char *path_buf = (char *)malloc(slen + 1);
        if (!path_buf) {
            write_err(err_buf, err_buf_len, "out of memory");
            return NULL;
        }
        memcpy(path_buf, tmpl_c, slen + 1);

        int fd = mkstemps(path_buf, 4); /* keep ".mp4" suffix */
        if (fd < 0) {
            free(path_buf);
            write_err(err_buf, err_buf_len, "failed to create temp file for in-memory video");
            return NULL;
        }

        size_t written = 0;
        while (written < len) {
            ssize_t n = write(fd, data + written, len - written);
            if (n <= 0) {
                close(fd);
                unlink(path_buf);
                free(path_buf);
                write_err(err_buf, err_buf_len, "failed writing in-memory video bytes");
                return NULL;
            }
            written += (size_t)n;
        }
        close(fd);

        NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path_buf]];
        return open_url_internal(url, path_buf, err_buf, err_buf_len);
    }
}

int32_t wpe_vid_get_info(const WpeVideoCtx *ctx, WpeVideoInfo *out_info) {
    if (!ctx || !out_info) {
        return -1;
    }
    memset(out_info, 0, sizeof(*out_info));
    out_info->width = ctx->width;
    out_info->height = ctx->height;
    out_info->fps = ctx->fps;
    out_info->hw_accel = 1;
    out_info->hw_backend = WPE_HW_VIDEOTOOLBOX;
    snprintf(out_info->codec_name, sizeof(out_info->codec_name), "%s", ctx->codec_name);
    return 0;
}

void wpe_vid_set_max_output_size(WpeVideoCtx *ctx, uint32_t max_w, uint32_t max_h) {
    if (!ctx) {
        return;
    }
    ctx->max_out_w = max_w;
    ctx->max_out_h = max_h;
}

int32_t wpe_vid_decode_next(WpeVideoCtx *ctx,
                            WpeFrameMeta *out_meta,
                            char *err_buf,
                            size_t err_buf_len) {
    if (!ctx || !out_meta) {
        write_err(err_buf, err_buf_len, "invalid arguments");
        return -1;
    }
    @autoreleasepool {
        if (ctx->cur_sample) {
            CFRelease(ctx->cur_sample);
            ctx->cur_sample = NULL;
        }

        CMSampleBufferRef sample = NULL;
        for (int attempt = 0; attempt < 2; attempt++) {
            AVAssetReaderTrackOutput *output = (__bridge AVAssetReaderTrackOutput *)ctx->output_ref;
            if (!output) {
                if (start_reader(ctx, err_buf, err_buf_len) != 0) {
                    return -1;
                }
                output = (__bridge AVAssetReaderTrackOutput *)ctx->output_ref;
            }

            sample = [output copyNextSampleBuffer];
            if (sample) {
                break;
            }

            /* Reached EOF or error -> rewind seamlessly to t=0 */
            if (attempt == 0) {
                if (start_reader(ctx, err_buf, err_buf_len) != 0) {
                    return -1;
                }
            }
        }

        if (!sample) {
            write_err(err_buf, err_buf_len, "no sample buffer returned by AVAssetReader");
            return -1;
        }

        CVImageBufferRef img = CMSampleBufferGetImageBuffer(sample);
        if (!img) {
            CFRelease(sample);
            write_err(err_buf, err_buf_len, "CMSampleBuffer contained no CVImageBuffer");
            return -1;
        }

        uint32_t w = (uint32_t)CVPixelBufferGetWidth(img);
        uint32_t h = (uint32_t)CVPixelBufferGetHeight(img);
        if (w == 0 || h == 0) {
            CFRelease(sample);
            write_err(err_buf, err_buf_len, "decoded CVPixelBuffer has zero dimensions");
            return -1;
        }

        ctx->width = w;
        ctx->height = h;
        ctx->cur_sample = sample;

        CMTime pts = CMSampleBufferGetPresentationTimeStamp(sample);
        double pts_sec = CMTIME_IS_VALID(pts) ? CMTimeGetSeconds(pts) : ctx->last_pts_sec;
        CMTime dur = CMSampleBufferGetDuration(sample);
        double dur_sec = (CMTIME_IS_VALID(dur) && dur.value > 0)
            ? CMTimeGetSeconds(dur)
            : ((ctx->fps > 0.0) ? (1.0 / ctx->fps) : (1.0 / 30.0));
        if (!(dur_sec > 0.001 && dur_sec < 1.0)) {
            dur_sec = (ctx->fps > 0.0) ? (1.0 / ctx->fps) : (1.0 / 30.0);
        }

        ctx->last_pts_sec = pts_sec;
        ctx->last_duration_sec = dur_sec;

        uint32_t out_w = w;
        uint32_t out_h = h;
        compute_scaled_size(ctx, w, h, &out_w, &out_h);

        memset(out_meta, 0, sizeof(*out_meta));
        out_meta->width = w;
        out_meta->height = h;
        out_meta->out_width = out_w;
        out_meta->out_height = out_h;
        out_meta->pts_sec = pts_sec;
        out_meta->duration_sec = dur_sec;
        out_meta->is_hw_vaapi = 0;
        out_meta->hw_backend = WPE_HW_VIDEOTOOLBOX;
        return 0;
    }
}

int32_t wpe_vid_export_dmabuf(WpeVideoCtx *ctx,
                              WpeDmaBufDesc *out_desc,
                              char *err_buf,
                              size_t err_buf_len) {
    (void)ctx;
    (void)out_desc;
    write_err(err_buf, err_buf_len, "DMABUF export is Linux/VA-API only");
    return -1;
}

int32_t wpe_vid_get_rgba(WpeVideoCtx *ctx,
                         uint8_t *out_rgba_buf,
                         size_t out_buf_len,
                         char *err_buf,
                         size_t err_buf_len) {
    if (!ctx || !ctx->cur_sample || !out_rgba_buf) {
        write_err(err_buf, err_buf_len, "no decoded frame available");
        return -1;
    }

    CVPixelBufferRef pb = CMSampleBufferGetImageBuffer(ctx->cur_sample);
    if (!pb) {
        write_err(err_buf, err_buf_len, "missing CVPixelBuffer in sample");
        return -1;
    }

    uint32_t src_w = (uint32_t)CVPixelBufferGetWidth(pb);
    uint32_t src_h = (uint32_t)CVPixelBufferGetHeight(pb);
    uint32_t dst_w = src_w;
    uint32_t dst_h = src_h;
    compute_scaled_size(ctx, src_w, src_h, &dst_w, &dst_h);

    size_t needed = (size_t)dst_w * (size_t)dst_h * 4;
    if (out_buf_len < needed) {
        write_err(err_buf, err_buf_len, "RGBA output buffer too small");
        return -1;
    }

    if (CVPixelBufferLockBaseAddress(pb, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess) {
        write_err(err_buf, err_buf_len, "CVPixelBufferLockBaseAddress failed");
        return -1;
    }

    void *base = CVPixelBufferGetBaseAddress(pb);
    size_t src_stride = CVPixelBufferGetBytesPerRow(pb);
    if (!base) {
        CVPixelBufferUnlockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
        write_err(err_buf, err_buf_len, "CVPixelBuffer base address is NULL");
        return -1;
    }

    /* BGRA -> RGBA channel permutation map */
    static const uint8_t kPermuteBgraToRgba[4] = { 2, 1, 0, 3 };

    vImage_Buffer src_img = {
        .data = base,
        .height = src_h,
        .width = src_w,
        .rowBytes = src_stride
    };
    vImage_Buffer dst_img = {
        .data = out_rgba_buf,
        .height = dst_h,
        .width = dst_w,
        .rowBytes = (size_t)dst_w * 4
    };

    vImage_Error verr = kvImageNoError;
    if (dst_w != src_w || dst_h != src_h) {
        if (ctx->scale_buf_cap < needed) {
            uint8_t *nb = (uint8_t *)realloc(ctx->scale_buf, needed);
            if (!nb) {
                CVPixelBufferUnlockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
                write_err(err_buf, err_buf_len, "out of memory allocating scale scratch buffer");
                return -1;
            }
            ctx->scale_buf = nb;
            ctx->scale_buf_cap = needed;
        }
        vImage_Buffer mid_img = {
            .data = ctx->scale_buf,
            .height = dst_h,
            .width = dst_w,
            .rowBytes = (size_t)dst_w * 4
        };
        verr = vImageScale_ARGB8888(&src_img, &mid_img, NULL, kvImageNoFlags);
        if (verr == kvImageNoError) {
            verr = vImagePermuteChannels_ARGB8888(&mid_img, &dst_img, kPermuteBgraToRgba, kvImageNoFlags);
        }
    } else {
        verr = vImagePermuteChannels_ARGB8888(&src_img, &dst_img, kPermuteBgraToRgba, kvImageNoFlags);
    }

    CVPixelBufferUnlockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);

    if (verr != kvImageNoError) {
        snprintf(err_buf, err_buf_len, "Accelerate vImage conversion failed (err %ld)", (long)verr);
        return -1;
    }

    return 0;
}
