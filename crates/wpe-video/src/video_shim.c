#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <unistd.h>
#include <pthread.h>

#include <libavformat/avformat.h>
#include <libavformat/avio.h>
#include <libavcodec/avcodec.h>
#include <libavutil/avutil.h>
#include <libavutil/cpu.h>
#include <libavutil/error.h>
#include <libavutil/frame.h>
#include <libavutil/hwcontext.h>
#include <libavutil/hwcontext_vaapi.h>
#include <libavutil/imgutils.h>
#include <libavutil/log.h>
#include <libavutil/mem.h>
#include <libavutil/pixdesc.h>
#include <libavutil/pixfmt.h>
#include <libswscale/swscale.h>

#include <va/va.h>
#include <va/va_drmcommon.h>
#include <va/va_vpp.h>

#define WPE_AVIO_BUF_SIZE (64 * 1024)
#define WPE_MAX_DMABUF_OBJECTS 4
#define WPE_MAX_DMABUF_PLANES 4
#define WPE_VPP_RING_SIZE 3

#define WPE_HW_NONE  0
#define WPE_HW_VAAPI 1
#define WPE_HW_NVDEC 2

typedef struct WpeVideoInfo {
    uint32_t width;
    uint32_t height;
    double fps;
    int32_t hw_accel;
    int32_t hw_backend;
    char codec_name[64];
    double duration;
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

typedef struct WpeMemSource {
    const uint8_t *data;
    size_t size;
    size_t pos;
} WpeMemSource;

typedef struct WpeVideoCtx {
    AVFormatContext *fmt_ctx;
    AVIOContext *avio_ctx;
    WpeMemSource mem;

    int video_stream_idx;
    AVCodecContext *codec_ctx;
    AVBufferRef *hw_device_ctx;
    enum AVPixelFormat hw_pix_fmt;
    int hw_active;
    int hw_backend;

    AVPacket *pkt;
    AVFrame *frame;
    AVFrame *sw_frame;
    struct SwsContext *sws_ctx;

    int has_frame;
    int draining;
    double time_base;
    double fps;
    double last_pts_sec;
    double last_duration_sec;
    uint32_t width;
    uint32_t height;
    char codec_name[64];

    /* First frame is decoded on open, only then it is known if the hardware takes the stream */
    int primed;
    WpeFrameMeta primed_meta;
    AVFrame *yuv_frame;
    struct SwsContext *yuv_sws_ctx;

    /* VA-API hardware VPP (NV12/YUV -> BGRX/XRGB8888) for zero-copy Wayland RGB DMABUF */
    VADisplay vpp_dpy;
    VAConfigID vpp_cfg;
    VAContextID vpp_ctx;
    VASurfaceID vpp_surfaces[WPE_VPP_RING_SIZE];
    uint32_t vpp_w;
    uint32_t vpp_h;
    uint32_t vpp_ring_idx;
    int vpp_ready;
    int vpp_failed;
    uint32_t max_out_w;
    uint32_t max_out_h;
} WpeVideoCtx;

static pthread_once_t g_ffmpeg_log_once = PTHREAD_ONCE_INIT;

static void init_ffmpeg_logging(void) {
    av_log_set_level(AV_LOG_ERROR);
}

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

static void write_av_err(char *err_buf, size_t err_buf_len, const char *prefix, int av_err) {
    if (!err_buf || err_buf_len == 0) {
        return;
    }
    char avbuf[128];
    av_strerror(av_err, avbuf, sizeof(avbuf));
    snprintf(err_buf, err_buf_len, "%s: %s (code %d)", prefix, avbuf, av_err);
}

static int mem_read_packet(void *opaque, uint8_t *buf, int buf_size) {
    WpeMemSource *mem = (WpeMemSource *)opaque;
    if (!mem || buf_size <= 0) {
        return AVERROR(EINVAL);
    }
    if (mem->pos >= mem->size) {
        return AVERROR_EOF;
    }
    size_t avail = mem->size - mem->pos;
    size_t to_read = (size_t)buf_size < avail ? (size_t)buf_size : avail;
    memcpy(buf, mem->data + mem->pos, to_read);
    mem->pos += to_read;
    return (int)to_read;
}

static int64_t mem_seek(void *opaque, int64_t offset, int whence) {
    WpeMemSource *mem = (WpeMemSource *)opaque;
    if (!mem) {
        return AVERROR(EINVAL);
    }
    if (whence == AVSEEK_SIZE) {
        return (int64_t)mem->size;
    }
    int64_t new_pos = 0;
    int base = whence & ~AVSEEK_FORCE;
    switch (base) {
        case SEEK_SET:
            new_pos = offset;
            break;
        case SEEK_CUR:
            new_pos = (int64_t)mem->pos + offset;
            break;
        case SEEK_END:
            new_pos = (int64_t)mem->size + offset;
            break;
        default:
            return AVERROR(EINVAL);
    }
    if (new_pos < 0 || (size_t)new_pos > mem->size) {
        return AVERROR(EINVAL);
    }
    mem->pos = (size_t)new_pos;
    return new_pos;
}

static enum AVPixelFormat wpe_get_hw_format(AVCodecContext *avctx,
                                            const enum AVPixelFormat *pix_fmts) {
    WpeVideoCtx *ctx = (WpeVideoCtx *)avctx->opaque;
    if (ctx && ctx->hw_pix_fmt != AV_PIX_FMT_NONE) {
        for (const enum AVPixelFormat *p = pix_fmts; *p != AV_PIX_FMT_NONE; p++) {
            if (*p == ctx->hw_pix_fmt) {
                ctx->hw_active = 1;
                return *p;
            }
        }
    }

    // Hardware format unavailable for this stream/profile; fall back to software.
    if (ctx) {
        ctx->hw_active = 0;
        ctx->hw_backend = WPE_HW_NONE;
    }
    for (const enum AVPixelFormat *p = pix_fmts; *p != AV_PIX_FMT_NONE; p++) {
        const AVPixFmtDescriptor *desc = av_pix_fmt_desc_get(*p);
        if (desc && !(desc->flags & AV_PIX_FMT_FLAG_HWACCEL)) {
            return *p;
        }
    }
    return avcodec_default_get_format(avctx, pix_fmts);
}

static int str_contains_ci(const char *haystack, const char *needle) {
    if (!haystack || !needle || needle[0] == '\0') {
        return 0;
    }
    size_t nlen = strlen(needle);
    for (const char *p = haystack; *p != '\0'; p++) {
        size_t i = 0;
        while (i < nlen && p[i] != '\0') {
            char a = p[i];
            char b = needle[i];
            if (a >= 'A' && a <= 'Z') a = (char)(a - 'A' + 'a');
            if (b >= 'A' && b <= 'Z') b = (char)(b - 'A' + 'a');
            if (a != b) break;
            i++;
        }
        if (i == nlen) {
            return 1;
        }
    }
    return 0;
}

static int try_init_vaapi_device(WpeVideoCtx *ctx, int allow_nvidia_vaapi) {
    const char *env_dev = getenv("WPE_DRM_DEVICE");
    const char *candidates[4];
    int count = 0;
    if (env_dev && env_dev[0] != '\0') {
        candidates[count++] = env_dev;
    }
    candidates[count++] = "/dev/dri/renderD128";
    candidates[count++] = "/dev/dri/renderD129";
    candidates[count++] = NULL;

    int prev_log = av_log_get_level();
    av_log_set_level(AV_LOG_QUIET);
    for (int i = 0; i < count; i++) {
        if (candidates[i] != NULL && access(candidates[i], R_OK) != 0) {
            continue;
        }
        int ret = av_hwdevice_ctx_create(&ctx->hw_device_ctx,
                                         AV_HWDEVICE_TYPE_VAAPI,
                                         candidates[i],
                                         NULL,
                                         0);
        if (ret == 0 && ctx->hw_device_ctx != NULL) {
            if (!allow_nvidia_vaapi && ctx->hw_device_ctx->data) {
                AVHWDeviceContext *dev_ctx = (AVHWDeviceContext *)ctx->hw_device_ctx->data;
                if (dev_ctx->hwctx) {
                    AVVAAPIDeviceContext *va_dev = (AVVAAPIDeviceContext *)dev_ctx->hwctx;
                    const char *vendor = va_dev->display ? vaQueryVendorString(va_dev->display) : NULL;
                    // Skip nvidia-vaapi-driver in auto mode (it lacks VA-API VPP) so we use
                    // native FFmpeg NVDEC (AV_HWDEVICE_TYPE_CUDA) instead.
                    if (vendor && (str_contains_ci(vendor, "nvidia") || str_contains_ci(vendor, "nvdec"))) {
                        av_buffer_unref(&ctx->hw_device_ctx);
                        continue;
                    }
                }
            }
            av_log_set_level(prev_log);
            return 0;
        }
    }
    av_log_set_level(prev_log);
    return -1;
}

static int try_init_cuda_device(WpeVideoCtx *ctx) {
    const char *env_dev = getenv("WPE_CUDA_DEVICE");
    const char *dev = (env_dev && env_dev[0] != '\0') ? env_dev : NULL;
    int ret = av_hwdevice_ctx_create(&ctx->hw_device_ctx,
                                     AV_HWDEVICE_TYPE_CUDA,
                                     dev,
                                     NULL,
                                     0);
    if (ret == 0 && ctx->hw_device_ctx != NULL) {
        return 0;
    }
    return -1;
}

static int try_open_hw_backend(WpeVideoCtx *ctx,
                               const AVCodec *decoder,
                               AVStream *stream,
                               enum AVHWDeviceType dev_type,
                               int backend_id,
                               int allow_nvidia_vaapi) {
    enum AVPixelFormat hw_fmt = AV_PIX_FMT_NONE;
    for (int i = 0;; i++) {
        const AVCodecHWConfig *config = avcodec_get_hw_config(decoder, i);
        if (!config) {
            break;
        }
        if ((config->methods & AV_CODEC_HW_CONFIG_METHOD_HW_DEVICE_CTX) &&
            config->device_type == dev_type) {
            hw_fmt = config->pix_fmt;
            break;
        }
    }
    if (hw_fmt == AV_PIX_FMT_NONE) {
        return -1;
    }

    int init_rc = (dev_type == AV_HWDEVICE_TYPE_VAAPI)
                      ? try_init_vaapi_device(ctx, allow_nvidia_vaapi)
                      : try_init_cuda_device(ctx);
    if (init_rc != 0) {
        return -1;
    }

    ctx->codec_ctx = avcodec_alloc_context3(decoder);
    if (!ctx->codec_ctx) {
        av_buffer_unref(&ctx->hw_device_ctx);
        return -1;
    }

    if (avcodec_parameters_to_context(ctx->codec_ctx, stream->codecpar) < 0) {
        avcodec_free_context(&ctx->codec_ctx);
        av_buffer_unref(&ctx->hw_device_ctx);
        return -1;
    }

    ctx->hw_pix_fmt = hw_fmt;
    ctx->hw_active = 1;
    ctx->hw_backend = backend_id;
    ctx->codec_ctx->hw_device_ctx = av_buffer_ref(ctx->hw_device_ctx);
    ctx->codec_ctx->opaque = ctx;
    ctx->codec_ctx->get_format = wpe_get_hw_format;
    ctx->codec_ctx->extra_hw_frames = 4;
    // Plain Baseline is refused by the profile check because it allows FMO/ASO, which no encoder
    // uses and the H.264 parser rejects by itself. Everything else in it is Constrained Baseline.
    if (decoder->id == AV_CODEC_ID_H264 && stream->codecpar->profile == AV_PROFILE_H264_BASELINE) {
        ctx->codec_ctx->hwaccel_flags |= AV_HWACCEL_FLAG_ALLOW_PROFILE_MISMATCH;
    }

    if (avcodec_open2(ctx->codec_ctx, decoder, NULL) < 0) {
        avcodec_free_context(&ctx->codec_ctx);
        av_buffer_unref(&ctx->hw_device_ctx);
        ctx->hw_pix_fmt = AV_PIX_FMT_NONE;
        ctx->hw_active = 0;
        ctx->hw_backend = WPE_HW_NONE;
        return -1;
    }

    return 0;
}

static int open_codec_internal(WpeVideoCtx *ctx,
                               const AVCodec *decoder,
                               AVStream *stream,
                               int try_hwaccel,
                               char *err_buf,
                               size_t err_buf_len) {
    ctx->hw_pix_fmt = AV_PIX_FMT_NONE;
    ctx->hw_active = 0;
    ctx->hw_backend = WPE_HW_NONE;

    if (try_hwaccel) {
        const char *env_hw = getenv("WPE_HWACCEL");
        int want_vaapi = 1;
        int want_nvdec = 1;
        int allow_nvidia_vaapi = 0;

        if (env_hw && env_hw[0] != '\0') {
            if (str_contains_ci(env_hw, "none") ||
                str_contains_ci(env_hw, "soft") ||
                str_contains_ci(env_hw, "cpu") ||
                strcmp(env_hw, "0") == 0) {
                want_vaapi = 0;
                want_nvdec = 0;
            } else if (str_contains_ci(env_hw, "nvdec") || str_contains_ci(env_hw, "cuda")) {
                want_vaapi = 0;
                want_nvdec = 1;
            } else if (str_contains_ci(env_hw, "vaapi")) {
                want_vaapi = 1;
                want_nvdec = 0;
                allow_nvidia_vaapi = 1;
            }
        }

        if (want_vaapi &&
            try_open_hw_backend(ctx, decoder, stream, AV_HWDEVICE_TYPE_VAAPI, WPE_HW_VAAPI, allow_nvidia_vaapi) == 0) {
            return 0;
        }
        if (want_nvdec &&
            try_open_hw_backend(ctx, decoder, stream, AV_HWDEVICE_TYPE_CUDA, WPE_HW_NVDEC, 0) == 0) {
            return 0;
        }
    }

    // Multithreaded software CPU fallback.
    ctx->codec_ctx = avcodec_alloc_context3(decoder);
    if (!ctx->codec_ctx) {
        write_err(err_buf, err_buf_len, "avcodec_alloc_context3 failed");
        return -1;
    }

    int ret = avcodec_parameters_to_context(ctx->codec_ctx, stream->codecpar);
    if (ret < 0) {
        write_av_err(err_buf, err_buf_len, "avcodec_parameters_to_context failed", ret);
        return -1;
    }

    int cpus = av_cpu_count();
    ctx->codec_ctx->thread_count = cpus < 8 ? cpus : 8;
    ret = avcodec_open2(ctx->codec_ctx, decoder, NULL);
    if (ret < 0) {
        write_av_err(err_buf, err_buf_len, "avcodec_open2 failed", ret);
        return -1;
    }

    return 0;
}

static int seek_to_start(WpeVideoCtx *ctx);
static int decode_frame(WpeVideoCtx *ctx, WpeFrameMeta *out_meta, char *err_buf, size_t err_buf_len);

static int finalize_open(WpeVideoCtx *ctx, int try_vaapi, char *err_buf, size_t err_buf_len) {
    int ret = avformat_find_stream_info(ctx->fmt_ctx, NULL);
    if (ret < 0) {
        write_av_err(err_buf, err_buf_len, "avformat_find_stream_info failed", ret);
        return -1;
    }

    const AVCodec *decoder = NULL;
    int stream_idx = av_find_best_stream(ctx->fmt_ctx, AVMEDIA_TYPE_VIDEO, -1, -1, &decoder, 0);
    if (stream_idx < 0 || !decoder) {
        write_av_err(err_buf, err_buf_len, "no decodable video stream found", stream_idx);
        return -1;
    }

    ctx->video_stream_idx = stream_idx;
    AVStream *stream = ctx->fmt_ctx->streams[stream_idx];

    if (open_codec_internal(ctx, decoder, stream, try_vaapi, err_buf, err_buf_len) < 0) {
        return -1;
    }

    ctx->pkt = av_packet_alloc();
    ctx->frame = av_frame_alloc();
    ctx->sw_frame = av_frame_alloc();
    if (!ctx->pkt || !ctx->frame || !ctx->sw_frame) {
        write_err(err_buf, err_buf_len, "failed to allocate AVPacket/AVFrame");
        return -1;
    }

    ctx->time_base = (stream->time_base.den > 0) ? av_q2d(stream->time_base) : (1.0 / 1000.0);

    AVRational fr = av_guess_frame_rate(ctx->fmt_ctx, stream, NULL);
    if (fr.num > 0 && fr.den > 0) {
        ctx->fps = av_q2d(fr);
    } else if (stream->avg_frame_rate.num > 0 && stream->avg_frame_rate.den > 0) {
        ctx->fps = av_q2d(stream->avg_frame_rate);
    } else if (stream->r_frame_rate.num > 0 && stream->r_frame_rate.den > 0) {
        ctx->fps = av_q2d(stream->r_frame_rate);
    } else {
        ctx->fps = 30.0;
    }

    ctx->width = (uint32_t)(ctx->codec_ctx->width > 0 ? ctx->codec_ctx->width : stream->codecpar->width);
    ctx->height = (uint32_t)(ctx->codec_ctx->height > 0 ? ctx->codec_ctx->height : stream->codecpar->height);
    ctx->last_pts_sec = 0.0;
    ctx->last_duration_sec = (ctx->fps > 0.0) ? (1.0 / ctx->fps) : (1.0 / 30.0);

    const char *cname = decoder->name ? decoder->name : "unknown";
    snprintf(ctx->codec_name, sizeof(ctx->codec_name), "%s", cname);

    char prime_err[256];
    ctx->primed = decode_frame(ctx, &ctx->primed_meta, prime_err, sizeof(prime_err)) == 0;
    if (ctx->hw_device_ctx && !ctx->hw_active) {
        // The hardware refused the stream. The context it was opened with decodes on one thread,
        // start over with a real software decoder.
        avcodec_free_context(&ctx->codec_ctx);
        av_buffer_unref(&ctx->hw_device_ctx);
        if (open_codec_internal(ctx, decoder, stream, 0, err_buf, err_buf_len) < 0) {
            return -1;
        }
        seek_to_start(ctx);
        ctx->primed = decode_frame(ctx, &ctx->primed_meta, prime_err, sizeof(prime_err)) == 0;
    }

    return 0;
}

static void vpp_destroy(WpeVideoCtx *ctx) {
    if (!ctx || !ctx->vpp_dpy) {
        return;
    }
    if (ctx->vpp_ctx != VA_INVALID_ID) {
        vaDestroyContext(ctx->vpp_dpy, ctx->vpp_ctx);
        ctx->vpp_ctx = VA_INVALID_ID;
    }
    int any_surf = 0;
    for (int i = 0; i < WPE_VPP_RING_SIZE; i++) {
        if (ctx->vpp_surfaces[i] != VA_INVALID_SURFACE) {
            any_surf = 1;
            break;
        }
    }
    if (any_surf) {
        vaDestroySurfaces(ctx->vpp_dpy, ctx->vpp_surfaces, WPE_VPP_RING_SIZE);
        for (int i = 0; i < WPE_VPP_RING_SIZE; i++) {
            ctx->vpp_surfaces[i] = VA_INVALID_SURFACE;
        }
    }
    if (ctx->vpp_cfg != VA_INVALID_ID) {
        vaDestroyConfig(ctx->vpp_dpy, ctx->vpp_cfg);
        ctx->vpp_cfg = VA_INVALID_ID;
    }
    ctx->vpp_dpy = NULL;
    ctx->vpp_ready = 0;
    ctx->vpp_w = 0;
    ctx->vpp_h = 0;
}

static int vpp_init(WpeVideoCtx *ctx, VADisplay va_dpy, uint32_t w, uint32_t h) {
    if (ctx->vpp_ready && ctx->vpp_dpy == va_dpy && ctx->vpp_w == w && ctx->vpp_h == h) {
        return 0;
    }
    vpp_destroy(ctx);
    ctx->vpp_cfg = VA_INVALID_ID;
    ctx->vpp_ctx = VA_INVALID_ID;
    for (int i = 0; i < WPE_VPP_RING_SIZE; i++) {
        ctx->vpp_surfaces[i] = VA_INVALID_SURFACE;
    }

    VAConfigID cfg = VA_INVALID_ID;
    VAStatus st = vaCreateConfig(va_dpy, VAProfileNone, VAEntrypointVideoProc, NULL, 0, &cfg);
    if (st != VA_STATUS_SUCCESS) {
        ctx->vpp_failed = 1;
        return -1;
    }

    VASurfaceAttrib attrs[2];
    memset(attrs, 0, sizeof(attrs));
    attrs[0].type = VASurfaceAttribPixelFormat;
    attrs[0].flags = VA_SURFACE_ATTRIB_SETTABLE;
    attrs[0].value.type = VAGenericValueTypeInteger;
    attrs[0].value.value.i = VA_FOURCC_BGRX;

    VASurfaceID surfs[WPE_VPP_RING_SIZE];
    for (int i = 0; i < WPE_VPP_RING_SIZE; i++) {
        surfs[i] = VA_INVALID_SURFACE;
    }
    st = vaCreateSurfaces(va_dpy, VA_RT_FORMAT_RGB32, w, h, surfs, WPE_VPP_RING_SIZE, attrs, 1);
    if (st != VA_STATUS_SUCCESS) {
        attrs[0].value.value.i = VA_FOURCC_BGRA;
        st = vaCreateSurfaces(va_dpy, VA_RT_FORMAT_RGB32, w, h, surfs, WPE_VPP_RING_SIZE, attrs, 1);
    }
    if (st != VA_STATUS_SUCCESS) {
        vaDestroyConfig(va_dpy, cfg);
        ctx->vpp_failed = 1;
        return -1;
    }

    VAContextID vctx = VA_INVALID_ID;
    st = vaCreateContext(va_dpy, cfg, (int)w, (int)h, VA_PROGRESSIVE, surfs, WPE_VPP_RING_SIZE, &vctx);
    if (st != VA_STATUS_SUCCESS) {
        vaDestroySurfaces(va_dpy, surfs, WPE_VPP_RING_SIZE);
        vaDestroyConfig(va_dpy, cfg);
        ctx->vpp_failed = 1;
        return -1;
    }

    ctx->vpp_dpy = va_dpy;
    ctx->vpp_cfg = cfg;
    ctx->vpp_ctx = vctx;
    for (int i = 0; i < WPE_VPP_RING_SIZE; i++) {
        ctx->vpp_surfaces[i] = surfs[i];
    }
    ctx->vpp_w = w;
    ctx->vpp_h = h;
    ctx->vpp_ring_idx = 0;
    ctx->vpp_ready = 1;
    return 0;
}

void wpe_vid_set_max_output_size(WpeVideoCtx *ctx, uint32_t max_w, uint32_t max_h) {
    if (!ctx) {
        return;
    }
    ctx->max_out_w = max_w;
    ctx->max_out_h = max_h;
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
        if (dst_w < 2) {
            dst_w = 2;
        }
        if (dst_h < 2) {
            dst_h = 2;
        }
    }
    *out_w = dst_w;
    *out_h = dst_h;
}

static int vpp_convert_to_rgb32(WpeVideoCtx *ctx,
                                VADisplay va_dpy,
                                VASurfaceID src_surf,
                                uint32_t src_w,
                                uint32_t src_h,
                                VASurfaceID *out_surf,
                                uint32_t *out_w,
                                uint32_t *out_h) {
    if (ctx->vpp_failed) {
        return -1;
    }

    uint32_t dst_w = src_w;
    uint32_t dst_h = src_h;
    compute_scaled_size(ctx, src_w, src_h, &dst_w, &dst_h);

    if (vpp_init(ctx, va_dpy, dst_w, dst_h) < 0) {
        return -1;
    }

    VASurfaceID dst = ctx->vpp_surfaces[ctx->vpp_ring_idx % WPE_VPP_RING_SIZE];
    ctx->vpp_ring_idx++;

    VARectangle src_region;
    src_region.x = 0;
    src_region.y = 0;
    src_region.width = (unsigned short)src_w;
    src_region.height = (unsigned short)src_h;

    VARectangle dst_region;
    dst_region.x = 0;
    dst_region.y = 0;
    dst_region.width = (unsigned short)dst_w;
    dst_region.height = (unsigned short)dst_h;

    VAProcPipelineParameterBuffer param;
    memset(&param, 0, sizeof(param));
    param.surface = src_surf;
    param.surface_region = &src_region;
    param.output_region = &dst_region;
    param.output_background_color = 0xFF000000u;
    param.filter_flags = VA_FILTER_SCALING_HQ;

    switch (ctx->frame->colorspace) {
        case AVCOL_SPC_BT470BG:
        case AVCOL_SPC_SMPTE170M:
            param.surface_color_standard = VAProcColorStandardBT601;
            break;
        case AVCOL_SPC_BT2020_NCL:
        case AVCOL_SPC_BT2020_CL:
            param.surface_color_standard = VAProcColorStandardBT2020;
            break;
        case AVCOL_SPC_BT709:
        default:
            param.surface_color_standard = (src_h >= 720) ? VAProcColorStandardBT709 : VAProcColorStandardBT601;
            break;
    }
    param.input_color_properties.color_range =
        (ctx->frame->color_range == AVCOL_RANGE_JPEG) ? VA_SOURCE_RANGE_FULL : VA_SOURCE_RANGE_REDUCED;
    param.output_color_standard = VAProcColorStandardNone;
    param.output_color_properties.color_range = VA_SOURCE_RANGE_FULL;

    VABufferID param_buf = VA_INVALID_ID;
    VAStatus st = vaCreateBuffer(va_dpy,
                                 ctx->vpp_ctx,
                                 VAProcPipelineParameterBufferType,
                                 sizeof(param),
                                 1,
                                 &param,
                                 &param_buf);
    if (st != VA_STATUS_SUCCESS) {
        ctx->vpp_failed = 1;
        return -1;
    }

    st = vaBeginPicture(va_dpy, ctx->vpp_ctx, dst);
    if (st == VA_STATUS_SUCCESS) {
        st = vaRenderPicture(va_dpy, ctx->vpp_ctx, &param_buf, 1);
    }
    if (st == VA_STATUS_SUCCESS) {
        st = vaEndPicture(va_dpy, ctx->vpp_ctx);
    }
    vaDestroyBuffer(va_dpy, param_buf);

    if (st != VA_STATUS_SUCCESS) {
        ctx->vpp_failed = 1;
        return -1;
    }

    st = vaSyncSurface(va_dpy, dst);
    if (st != VA_STATUS_SUCCESS) {
        ctx->vpp_failed = 1;
        return -1;
    }

    *out_surf = dst;
    *out_w = dst_w;
    *out_h = dst_h;
    return 0;
}

void wpe_vid_close(WpeVideoCtx *ctx) {
    if (!ctx) {
        return;
    }
    vpp_destroy(ctx);
    if (ctx->sws_ctx) {
        sws_freeContext(ctx->sws_ctx);
        ctx->sws_ctx = NULL;
    }
    if (ctx->yuv_sws_ctx) {
        sws_freeContext(ctx->yuv_sws_ctx);
        ctx->yuv_sws_ctx = NULL;
    }
    if (ctx->yuv_frame) {
        av_frame_free(&ctx->yuv_frame);
    }
    if (ctx->sw_frame) {
        av_frame_free(&ctx->sw_frame);
    }
    if (ctx->frame) {
        av_frame_free(&ctx->frame);
    }
    if (ctx->pkt) {
        av_packet_free(&ctx->pkt);
    }
    if (ctx->codec_ctx) {
        avcodec_free_context(&ctx->codec_ctx);
    }
    if (ctx->hw_device_ctx) {
        av_buffer_unref(&ctx->hw_device_ctx);
    }
    if (ctx->fmt_ctx) {
        avformat_close_input(&ctx->fmt_ctx);
    }
    if (ctx->avio_ctx) {
        av_freep(&ctx->avio_ctx->buffer);
        avio_context_free(&ctx->avio_ctx);
    }
    free(ctx);
}

WpeVideoCtx *wpe_vid_open_file(const char *path,
                               int32_t try_vaapi,
                               char *err_buf,
                               size_t err_buf_len) {
    pthread_once(&g_ffmpeg_log_once, init_ffmpeg_logging);

    if (!path || path[0] == '\0') {
        write_err(err_buf, err_buf_len, "empty file path");
        return NULL;
    }

    WpeVideoCtx *ctx = (WpeVideoCtx *)calloc(1, sizeof(WpeVideoCtx));
    if (!ctx) {
        write_err(err_buf, err_buf_len, "out of memory");
        return NULL;
    }
    ctx->video_stream_idx = -1;
    ctx->hw_pix_fmt = AV_PIX_FMT_NONE;

    int ret = avformat_open_input(&ctx->fmt_ctx, path, NULL, NULL);
    if (ret < 0) {
        write_av_err(err_buf, err_buf_len, "avformat_open_input failed", ret);
        wpe_vid_close(ctx);
        return NULL;
    }

    if (finalize_open(ctx, try_vaapi, err_buf, err_buf_len) < 0) {
        wpe_vid_close(ctx);
        return NULL;
    }

    return ctx;
}

/* Length from the container header alone, 0 when the header does not have it. */
double wpe_vid_header_duration(const char *path) {
    pthread_once(&g_ffmpeg_log_once, init_ffmpeg_logging);
    AVFormatContext *fmt = NULL;
    if (avformat_open_input(&fmt, path, NULL, NULL) < 0) {
        return 0.0;
    }
    double duration = 0.0;
    for (unsigned i = 0; i < fmt->nb_streams; i++) {
        AVStream *stream = fmt->streams[i];
        double length = stream->duration > 0 ? (double)stream->duration * av_q2d(stream->time_base) : 0.0;
        if (length > duration) {
            duration = length;
        }
    }
    avformat_close_input(&fmt);
    return duration;
}

WpeVideoCtx *wpe_vid_open_memory(const uint8_t *data,
                                 size_t len,
                                 int32_t try_vaapi,
                                 char *err_buf,
                                 size_t err_buf_len) {
    pthread_once(&g_ffmpeg_log_once, init_ffmpeg_logging);

    if (!data || len == 0) {
        write_err(err_buf, err_buf_len, "empty memory buffer");
        return NULL;
    }

    WpeVideoCtx *ctx = (WpeVideoCtx *)calloc(1, sizeof(WpeVideoCtx));
    if (!ctx) {
        write_err(err_buf, err_buf_len, "out of memory");
        return NULL;
    }
    ctx->video_stream_idx = -1;
    ctx->hw_pix_fmt = AV_PIX_FMT_NONE;
    ctx->mem.data = data;
    ctx->mem.size = len;
    ctx->mem.pos = 0;

    ctx->fmt_ctx = avformat_alloc_context();
    if (!ctx->fmt_ctx) {
        write_err(err_buf, err_buf_len, "avformat_alloc_context failed");
        wpe_vid_close(ctx);
        return NULL;
    }

    uint8_t *avio_buf = (uint8_t *)av_malloc(WPE_AVIO_BUF_SIZE);
    if (!avio_buf) {
        write_err(err_buf, err_buf_len, "av_malloc failed for AVIO buffer");
        wpe_vid_close(ctx);
        return NULL;
    }

    ctx->avio_ctx = avio_alloc_context(avio_buf,
                                       WPE_AVIO_BUF_SIZE,
                                       0,
                                       &ctx->mem,
                                       mem_read_packet,
                                       NULL,
                                       mem_seek);
    if (!ctx->avio_ctx) {
        av_free(avio_buf);
        write_err(err_buf, err_buf_len, "avio_alloc_context failed");
        wpe_vid_close(ctx);
        return NULL;
    }

    ctx->fmt_ctx->pb = ctx->avio_ctx;
    ctx->fmt_ctx->flags |= AVFMT_FLAG_CUSTOM_IO;

    int ret = avformat_open_input(&ctx->fmt_ctx, NULL, NULL, NULL);
    if (ret < 0) {
        write_av_err(err_buf, err_buf_len, "avformat_open_input (memory) failed", ret);
        wpe_vid_close(ctx);
        return NULL;
    }

    if (finalize_open(ctx, try_vaapi, err_buf, err_buf_len) < 0) {
        wpe_vid_close(ctx);
        return NULL;
    }

    return ctx;
}

int32_t wpe_vid_get_info(const WpeVideoCtx *ctx, WpeVideoInfo *out_info) {
    if (!ctx || !out_info) {
        return -1;
    }
    out_info->width = ctx->width;
    out_info->height = ctx->height;
    out_info->fps = ctx->fps;
    out_info->hw_accel = ctx->hw_active ? 1 : 0;
    out_info->hw_backend = ctx->hw_active ? ctx->hw_backend : WPE_HW_NONE;
    snprintf(out_info->codec_name, sizeof(out_info->codec_name), "%s", ctx->codec_name);
    int64_t duration = ctx->fmt_ctx->duration;
    out_info->duration = duration > 0 ? (double)duration / AV_TIME_BASE : 0.0;
    return 0;
}

static int seek_to(WpeVideoCtx *ctx, double seconds) {
    AVRational tb = ctx->fmt_ctx->streams[ctx->video_stream_idx]->time_base;
    int64_t ts = seconds > 0.0 ? (int64_t)(seconds / av_q2d(tb)) : 0;
    int ret = av_seek_frame(ctx->fmt_ctx, ctx->video_stream_idx, ts, AVSEEK_FLAG_BACKWARD);
    if (ret < 0) {
        ret = avformat_seek_file(ctx->fmt_ctx, -1, INT64_MIN, 0, INT64_MAX, 0);
    }
    if (ret < 0) {
        return ret;
    }
    avcodec_flush_buffers(ctx->codec_ctx);
    ctx->draining = 0;
    return 0;
}

static int seek_to_start(WpeVideoCtx *ctx) {
    return seek_to(ctx, 0.0);
}

// Continue at the keyframe at or before `seconds`.
int32_t wpe_vid_seek(WpeVideoCtx *ctx, double seconds) {
    return seek_to(ctx, seconds) < 0 ? -1 : 0;
}

int32_t wpe_vid_decode_next(WpeVideoCtx *ctx,
                            WpeFrameMeta *out_meta,
                            char *err_buf,
                            size_t err_buf_len) {
    if (!ctx || !out_meta) {
        write_err(err_buf, err_buf_len, "invalid argument");
        return -1;
    }
    if (ctx->primed) {
        ctx->primed = 0;
        *out_meta = ctx->primed_meta;
        // the output size cap is usually set after opening
        compute_scaled_size(ctx, ctx->width, ctx->height, &out_meta->out_width, &out_meta->out_height);
        return 0;
    }
    return decode_frame(ctx, out_meta, err_buf, err_buf_len);
}

static int decode_frame(WpeVideoCtx *ctx, WpeFrameMeta *out_meta, char *err_buf, size_t err_buf_len) {
    int loop_restarts = 0;

    for (;;) {
        av_frame_unref(ctx->frame);
        int ret = avcodec_receive_frame(ctx->codec_ctx, ctx->frame);
        if (ret == 0) {
            ctx->has_frame = 1;
            ctx->width = (uint32_t)ctx->frame->width;
            ctx->height = (uint32_t)ctx->frame->height;
            if (ctx->frame->format == AV_PIX_FMT_VAAPI) {
                ctx->hw_active = 1;
                ctx->hw_backend = WPE_HW_VAAPI;
            } else if (ctx->frame->format == AV_PIX_FMT_CUDA) {
                ctx->hw_active = 1;
                ctx->hw_backend = WPE_HW_NVDEC;
            } else {
                ctx->hw_active = 0;
                ctx->hw_backend = WPE_HW_NONE;
            }

            int64_t ts = ctx->frame->best_effort_timestamp;
            if (ts == AV_NOPTS_VALUE) {
                ts = ctx->frame->pts;
            }

            double duration_sec = (ctx->fps > 0.0) ? (1.0 / ctx->fps) : (1.0 / 30.0);
            if (ctx->frame->duration > 0) {
                duration_sec = (double)ctx->frame->duration * ctx->time_base;
            }

            double pts_sec = 0.0;
            if (ts != AV_NOPTS_VALUE) {
                pts_sec = (double)ts * ctx->time_base;
            } else {
                pts_sec = ctx->last_pts_sec + ctx->last_duration_sec;
            }

            ctx->last_pts_sec = pts_sec;
            ctx->last_duration_sec = duration_sec;

            uint32_t out_w = ctx->width;
            uint32_t out_h = ctx->height;
            compute_scaled_size(ctx, ctx->width, ctx->height, &out_w, &out_h);

            out_meta->width = ctx->width;
            out_meta->height = ctx->height;
            out_meta->out_width = out_w;
            out_meta->out_height = out_h;
            out_meta->pts_sec = pts_sec;
            out_meta->duration_sec = duration_sec;
            out_meta->is_hw_vaapi = (ctx->hw_backend == WPE_HW_VAAPI) ? 1 : 0;
            out_meta->hw_backend = ctx->hw_backend;
            return 0;
        }

        if (ret == AVERROR_EOF) {
            // Finished draining at end-of-stream; seamlessly loop to start.
            if (loop_restarts >= 2) {
                write_err(err_buf, err_buf_len, "video stream produced no frames after loop seek");
                return -1;
            }
            int sret = seek_to_start(ctx);
            if (sret < 0) {
                write_av_err(err_buf, err_buf_len, "failed to seek video to start for loop", sret);
                return -1;
            }
            loop_restarts++;
            continue;
        }

        if (ret != AVERROR(EAGAIN)) {
            write_av_err(err_buf, err_buf_len, "avcodec_receive_frame failed", ret);
            return -1;
        }

        if (ctx->draining) {
            // Unexpected EAGAIN while draining; loop back to start.
            if (loop_restarts >= 2) {
                write_err(err_buf, err_buf_len, "decoder stalled while draining");
                return -1;
            }
            int sret = seek_to_start(ctx);
            if (sret < 0) {
                write_av_err(err_buf, err_buf_len, "failed to seek video to start", sret);
                return -1;
            }
            loop_restarts++;
            continue;
        }

        // Read next packet belonging to the video stream.
        int read_ret = 0;
        for (;;) {
            av_packet_unref(ctx->pkt);
            read_ret = av_read_frame(ctx->fmt_ctx, ctx->pkt);
            if (read_ret < 0) {
                break;
            }
            if (ctx->pkt->stream_index == ctx->video_stream_idx) {
                break;
            }
        }

        if (read_ret == AVERROR_EOF) {
            // Enter drain phase so buffered B-frames are emitted before seeking.
            ctx->draining = 1;
            int send_ret = avcodec_send_packet(ctx->codec_ctx, NULL);
            if (send_ret < 0 && send_ret != AVERROR_EOF) {
                write_av_err(err_buf, err_buf_len, "avcodec_send_packet(flush) failed", send_ret);
                return -1;
            }
            continue;
        }

        if (read_ret < 0) {
            write_av_err(err_buf, err_buf_len, "av_read_frame failed", read_ret);
            return -1;
        }

        int send_ret = avcodec_send_packet(ctx->codec_ctx, ctx->pkt);
        av_packet_unref(ctx->pkt);
        if (send_ret < 0 && send_ret != AVERROR(EAGAIN)) {
            // Some streams have a corrupted packet near loop boundary; try recovering
            // only if not fatal, otherwise report error.
            write_av_err(err_buf, err_buf_len, "avcodec_send_packet failed", send_ret);
            return -1;
        }
    }
}

static uint32_t make_fourcc(char a, char b, char c, char d) {
    return (uint32_t)(uint8_t)a |
           ((uint32_t)(uint8_t)b << 8) |
           ((uint32_t)(uint8_t)c << 16) |
           ((uint32_t)(uint8_t)d << 24);
}

static uint32_t va_fourcc_to_drm_fourcc(uint32_t va_fourcc) {
    if (va_fourcc == make_fourcc('I', '4', '2', '0')) {
        return make_fourcc('Y', 'U', '1', '2');
    }
    if (va_fourcc == make_fourcc('Y', 'U', 'Y', '2')) {
        return make_fourcc('Y', 'U', 'Y', 'V');
    }
    if (va_fourcc == VA_FOURCC_BGRX) {
        return make_fourcc('X', 'R', '2', '4');
    }
    if (va_fourcc == VA_FOURCC_BGRA) {
        return make_fourcc('A', 'R', '2', '4');
    }
    if (va_fourcc == VA_FOURCC_RGBX) {
        return make_fourcc('X', 'B', '2', '4');
    }
    if (va_fourcc == VA_FOURCC_RGBA) {
        return make_fourcc('A', 'B', '2', '4');
    }
    return va_fourcc;
}

static void close_prime_fds(VADRMPRIMESurfaceDescriptor *desc) {
    if (!desc) {
        return;
    }
    uint32_t n = desc->num_objects <= WPE_MAX_DMABUF_OBJECTS
                     ? desc->num_objects
                     : WPE_MAX_DMABUF_OBJECTS;
    for (uint32_t i = 0; i < n; i++) {
        if (desc->objects[i].fd >= 0) {
            close(desc->objects[i].fd);
            desc->objects[i].fd = -1;
        }
    }
}

int32_t wpe_vid_export_dmabuf(WpeVideoCtx *ctx,
                              WpeDmaBufDesc *out_desc,
                              char *err_buf,
                              size_t err_buf_len) {
    if (!ctx || !out_desc) {
        write_err(err_buf, err_buf_len, "invalid argument");
        return -1;
    }
    memset(out_desc, 0, sizeof(*out_desc));
    for (int i = 0; i < WPE_MAX_DMABUF_OBJECTS; i++) {
        out_desc->object_fds[i] = -1;
    }

    if (!ctx->has_frame) {
        write_err(err_buf, err_buf_len, "no decoded frame available");
        return -1;
    }
    if (ctx->frame->format != AV_PIX_FMT_VAAPI) {
        write_err(err_buf, err_buf_len, "current frame is not a VA-API hardware surface");
        return -1;
    }

    VADisplay va_dpy = NULL;
    if (ctx->frame->hw_frames_ctx && ctx->frame->hw_frames_ctx->data) {
        AVHWFramesContext *frames_ctx = (AVHWFramesContext *)ctx->frame->hw_frames_ctx->data;
        if (frames_ctx->device_ctx && frames_ctx->device_ctx->hwctx) {
            AVVAAPIDeviceContext *va_dev = (AVVAAPIDeviceContext *)frames_ctx->device_ctx->hwctx;
            va_dpy = va_dev->display;
        }
    }
    if (!va_dpy && ctx->hw_device_ctx && ctx->hw_device_ctx->data) {
        AVHWDeviceContext *dev_ctx = (AVHWDeviceContext *)ctx->hw_device_ctx->data;
        if (dev_ctx->hwctx) {
            AVVAAPIDeviceContext *va_dev = (AVVAAPIDeviceContext *)dev_ctx->hwctx;
            va_dpy = va_dev->display;
        }
    }
    if (!va_dpy) {
        write_err(err_buf, err_buf_len, "failed to extract VADisplay from VA-API context");
        return -1;
    }

    VASurfaceID surf_id = (VASurfaceID)(uintptr_t)ctx->frame->data[3];
    if (surf_id == VA_INVALID_SURFACE) {
        write_err(err_buf, err_buf_len, "invalid VASurfaceID on frame");
        return -1;
    }

    VAStatus st = vaSyncSurface(va_dpy, surf_id);
    if (st != VA_STATUS_SUCCESS) {
        snprintf(err_buf, err_buf_len, "vaSyncSurface failed: %s (%d)", vaErrorStr(st), (int)st);
        return -1;
    }

    // Convert NV12/YUV -> native XRGB8888 (XR24) on GPU via VA-API VPP so Wayland
    // compositors (e.g. Hyprland) receive an RGB DMABUF directly instead of sampling
    // NV12 plane 0 as a single red R8 channel. If VPP is unavailable, fail DMABUF
    // export cleanly so the caller falls back to accurate RGBA conversion.
    uint32_t vis_w = (uint32_t)ctx->frame->width;
    uint32_t vis_h = (uint32_t)ctx->frame->height;
    uint32_t out_w = vis_w;
    uint32_t out_h = vis_h;
    VASurfaceID rgb_surf = VA_INVALID_SURFACE;
    if (vis_w == 0 || vis_h == 0 ||
        vpp_convert_to_rgb32(ctx, va_dpy, surf_id, vis_w, vis_h, &rgb_surf, &out_w, &out_h) != 0) {
        write_err(err_buf, err_buf_len, "VA-API VPP RGB32 conversion unavailable");
        return -1;
    }
    VASurfaceID export_surf = rgb_surf;

    VADRMPRIMESurfaceDescriptor prime;
    memset(&prime, 0, sizeof(prime));
    for (int i = 0; i < 4; i++) {
        prime.objects[i].fd = -1;
    }

    int used_composed = 1;
    st = vaExportSurfaceHandle(va_dpy,
                               export_surf,
                               VA_SURFACE_ATTRIB_MEM_TYPE_DRM_PRIME_2,
                               VA_EXPORT_SURFACE_READ_ONLY | VA_EXPORT_SURFACE_COMPOSED_LAYERS,
                               &prime);
    if (st != VA_STATUS_SUCCESS) {
        used_composed = 0;
        memset(&prime, 0, sizeof(prime));
        for (int i = 0; i < 4; i++) {
            prime.objects[i].fd = -1;
        }
        st = vaExportSurfaceHandle(va_dpy,
                                   export_surf,
                                   VA_SURFACE_ATTRIB_MEM_TYPE_DRM_PRIME_2,
                                   VA_EXPORT_SURFACE_READ_ONLY | VA_EXPORT_SURFACE_SEPARATE_LAYERS,
                                   &prime);
        if (st != VA_STATUS_SUCCESS) {
            snprintf(err_buf,
                     err_buf_len,
                     "vaExportSurfaceHandle failed: %s (%d)",
                     vaErrorStr(st),
                     (int)st);
            return -1;
        }
    }

    if (prime.num_objects == 0 || prime.num_objects > WPE_MAX_DMABUF_OBJECTS ||
        prime.num_layers == 0 || prime.num_layers > 4) {
        close_prime_fds(&prime);
        write_err(err_buf, err_buf_len, "unexpected DRM PRIME object/layer count");
        return -1;
    }

    // Use visible (or VPP-downscaled) video dimensions (not macroblock-aligned VA
    // surface dims) so Wayland/EGL crop cleanly without bottom/right alignment bars.
    out_desc->width = out_w;
    out_desc->height = out_h;
    out_desc->surface_width = prime.width;
    out_desc->surface_height = prime.height;
    out_desc->fourcc = (used_composed && prime.num_layers == 1 && prime.layers[0].drm_format != 0)
                           ? prime.layers[0].drm_format
                           : va_fourcc_to_drm_fourcc(prime.fourcc);

    out_desc->num_objects = prime.num_objects;
    for (uint32_t i = 0; i < prime.num_objects; i++) {
        if (prime.objects[i].fd < 0) {
            close_prime_fds(&prime);
            write_err(err_buf, err_buf_len, "vaExportSurfaceHandle returned invalid fd");
            return -1;
        }
        out_desc->object_fds[i] = prime.objects[i].fd;
        out_desc->object_sizes[i] = prime.objects[i].size;
        out_desc->object_modifiers[i] = prime.objects[i].drm_format_modifier;
    }

    out_desc->num_layers = prime.num_layers;
    uint32_t plane_count = 0;
    for (uint32_t l = 0; l < prime.num_layers; l++) {
        uint32_t lp = prime.layers[l].num_planes;
        for (uint32_t p = 0; p < lp && p < 4; p++) {
            if (plane_count >= WPE_MAX_DMABUF_PLANES) {
                break;
            }
            uint32_t obj_idx = prime.layers[l].object_index[p];
            if (obj_idx >= prime.num_objects) {
                close_prime_fds(&prime);
                write_err(err_buf, err_buf_len, "plane object_index out of range");
                return -1;
            }
            out_desc->planes[plane_count].object_index = obj_idx;
            out_desc->planes[plane_count].offset = prime.layers[l].offset[p];
            out_desc->planes[plane_count].pitch = prime.layers[l].pitch[p];
            out_desc->planes[plane_count].modifier = prime.objects[obj_idx].drm_format_modifier;
            out_desc->planes[plane_count].layer_drm_format = prime.layers[l].drm_format;
            plane_count++;
        }
    }

    if (plane_count == 0) {
        close_prime_fds(&prime);
        write_err(err_buf, err_buf_len, "exported DRM PRIME surface has 0 planes");
        return -1;
    }

    out_desc->num_planes = plane_count;
    return 0;
}

static enum AVPixelFormat normalize_sws_format(enum AVPixelFormat fmt, int *is_full_range) {
    *is_full_range = 0;
    switch (fmt) {
        case AV_PIX_FMT_YUVJ420P:
            *is_full_range = 1;
            return AV_PIX_FMT_YUV420P;
        case AV_PIX_FMT_YUVJ422P:
            *is_full_range = 1;
            return AV_PIX_FMT_YUV422P;
        case AV_PIX_FMT_YUVJ444P:
            *is_full_range = 1;
            return AV_PIX_FMT_YUV444P;
        case AV_PIX_FMT_YUVJ440P:
            *is_full_range = 1;
            return AV_PIX_FMT_YUV440P;
        default:
            return fmt;
    }
}

int32_t wpe_vid_get_rgba(WpeVideoCtx *ctx,
                         uint8_t *out_rgba_buf,
                         size_t out_buf_len,
                         char *err_buf,
                         size_t err_buf_len) {
    if (!ctx || !out_rgba_buf) {
        write_err(err_buf, err_buf_len, "invalid argument");
        return -1;
    }
    if (!ctx->has_frame) {
        write_err(err_buf, err_buf_len, "no decoded frame available");
        return -1;
    }

    AVFrame *src = ctx->frame;
    if (ctx->frame->hw_frames_ctx != NULL ||
        ctx->frame->format == AV_PIX_FMT_VAAPI ||
        ctx->frame->format == AV_PIX_FMT_CUDA) {
        av_frame_unref(ctx->sw_frame);
        int ret = av_hwframe_transfer_data(ctx->sw_frame, ctx->frame, 0);
        if (ret < 0) {
            write_av_err(err_buf, err_buf_len, "av_hwframe_transfer_data failed", ret);
            return -1;
        }
        ctx->sw_frame->colorspace = ctx->frame->colorspace;
        ctx->sw_frame->color_range = ctx->frame->color_range;
        src = ctx->sw_frame;
    }

    if (src->width <= 0 || src->height <= 0) {
        write_err(err_buf, err_buf_len, "invalid source frame dimensions");
        return -1;
    }

    uint32_t dst_w = (uint32_t)src->width;
    uint32_t dst_h = (uint32_t)src->height;
    compute_scaled_size(ctx, (uint32_t)src->width, (uint32_t)src->height, &dst_w, &dst_h);

    size_t required = (size_t)dst_w * (size_t)dst_h * 4;
    if (out_buf_len < required) {
        write_err(err_buf, err_buf_len, "output RGBA buffer too small");
        return -1;
    }

    int jpeg_full = 0;
    enum AVPixelFormat src_fmt = normalize_sws_format((enum AVPixelFormat)src->format, &jpeg_full);
    int sws_flags = (dst_w != (uint32_t)src->width || dst_h != (uint32_t)src->height)
                        ? SWS_FAST_BILINEAR
                        : SWS_BILINEAR;

    ctx->sws_ctx = sws_getCachedContext(ctx->sws_ctx,
                                        src->width,
                                        src->height,
                                        src_fmt,
                                        (int)dst_w,
                                        (int)dst_h,
                                        AV_PIX_FMT_RGBA,
                                        sws_flags,
                                        NULL,
                                        NULL,
                                        NULL);
    if (!ctx->sws_ctx) {
        write_err(err_buf, err_buf_len, "sws_getCachedContext failed");
        return -1;
    }

    int src_range = (jpeg_full || src->color_range == AVCOL_RANGE_JPEG) ? 1 : 0;
    int cs = SWS_CS_DEFAULT;
    switch (src->colorspace) {
        case AVCOL_SPC_BT709:
            cs = SWS_CS_ITU709;
            break;
        case AVCOL_SPC_BT470BG:
        case AVCOL_SPC_SMPTE170M:
            cs = SWS_CS_ITU601;
            break;
        case AVCOL_SPC_BT2020_NCL:
        case AVCOL_SPC_BT2020_CL:
            cs = SWS_CS_BT2020;
            break;
        default:
            cs = (src->height >= 720) ? SWS_CS_ITU709 : SWS_CS_ITU601;
            break;
    }
    const int *inv_table = sws_getCoefficients(cs);
    const int *table = sws_getCoefficients(SWS_CS_DEFAULT);
    sws_setColorspaceDetails(ctx->sws_ctx, inv_table, src_range, table, 1, 0, 1 << 16, 1 << 16);

    uint8_t *dst_data[4] = {out_rgba_buf, NULL, NULL, NULL};
    int dst_linesize[4] = {(int)dst_w * 4, 0, 0, 0};

    int out_h = sws_scale(ctx->sws_ctx,
                          (const uint8_t *const *)src->data,
                          src->linesize,
                          0,
                          src->height,
                          dst_data,
                          dst_linesize);
    if (out_h <= 0) {
        write_err(err_buf, err_buf_len, "sws_scale failed");
        return -1;
    }

    return 0;
}

/* Planes of the current frame without any conversion where possible, valid until the next call. */
typedef struct WpeYuvDesc {
    uint32_t width;
    uint32_t height;
    const uint8_t *data[3];
    int32_t stride[3];
    int32_t num_planes; /* 2 = NV12, 3 = I420 */
    int32_t full_range;
    int32_t matrix; /* 601, 709 or 2020 */
} WpeYuvDesc;

int32_t wpe_vid_get_yuv(WpeVideoCtx *ctx, WpeYuvDesc *out, char *err_buf, size_t err_buf_len) {
    if (!ctx || !out || !ctx->has_frame) {
        write_err(err_buf, err_buf_len, "no decoded frame available");
        return -1;
    }

    AVFrame *src = ctx->frame;
    if (src->hw_frames_ctx) {
        av_frame_unref(ctx->sw_frame);
        int ret = av_hwframe_transfer_data(ctx->sw_frame, src, 0);
        if (ret < 0) {
            write_av_err(err_buf, err_buf_len, "av_hwframe_transfer_data failed", ret);
            return -1;
        }
        src = ctx->sw_frame;
    }

    int full_range = ctx->frame->color_range == AVCOL_RANGE_JPEG;
    if (src->format != AV_PIX_FMT_YUV420P && src->format != AV_PIX_FMT_YUVJ420P && src->format != AV_PIX_FMT_NV12) {
        int jpeg_full = 0;
        enum AVPixelFormat src_fmt = normalize_sws_format((enum AVPixelFormat)src->format, &jpeg_full);
        full_range |= jpeg_full;
        if (!ctx->yuv_frame || ctx->yuv_frame->width != src->width || ctx->yuv_frame->height != src->height) {
            av_frame_free(&ctx->yuv_frame);
            ctx->yuv_frame = av_frame_alloc();
            if (!ctx->yuv_frame) {
                write_err(err_buf, err_buf_len, "out of memory");
                return -1;
            }
            ctx->yuv_frame->format = AV_PIX_FMT_YUV420P;
            ctx->yuv_frame->width = src->width;
            ctx->yuv_frame->height = src->height;
            if (av_frame_get_buffer(ctx->yuv_frame, 0) < 0) {
                av_frame_free(&ctx->yuv_frame);
                write_err(err_buf, err_buf_len, "out of memory");
                return -1;
            }
        }
        ctx->yuv_sws_ctx = sws_getCachedContext(ctx->yuv_sws_ctx, src->width, src->height, src_fmt,
                                                src->width, src->height, AV_PIX_FMT_YUV420P,
                                                SWS_FAST_BILINEAR, NULL, NULL, NULL);
        if (!ctx->yuv_sws_ctx) {
            write_err(err_buf, err_buf_len, "pixel format cannot be converted to YUV420P");
            return -1;
        }
        // keep the range and matrix of the source, the shader converts both
        const int *table = sws_getCoefficients(SWS_CS_DEFAULT);
        sws_setColorspaceDetails(ctx->yuv_sws_ctx, table, full_range, table, full_range, 0, 1 << 16, 1 << 16);
        sws_scale(ctx->yuv_sws_ctx, (const uint8_t *const *)src->data, src->linesize, 0, src->height,
                  ctx->yuv_frame->data, ctx->yuv_frame->linesize);
        src = ctx->yuv_frame;
    }

    out->width = (uint32_t)src->width;
    out->height = (uint32_t)src->height;
    out->num_planes = src->format == AV_PIX_FMT_NV12 ? 2 : 3;
    for (int i = 0; i < 3; i++) {
        out->data[i] = i < out->num_planes ? src->data[i] : NULL;
        out->stride[i] = i < out->num_planes ? src->linesize[i] : 0;
    }
    out->full_range = full_range || src->format == AV_PIX_FMT_YUVJ420P;
    switch (ctx->frame->colorspace) {
        case AVCOL_SPC_BT709:
            out->matrix = 709;
            break;
        case AVCOL_SPC_BT470BG:
        case AVCOL_SPC_SMPTE170M:
            out->matrix = 601;
            break;
        case AVCOL_SPC_BT2020_NCL:
        case AVCOL_SPC_BT2020_CL:
            out->matrix = 2020;
            break;
        default:
            out->matrix = src->height >= 720 ? 709 : 601;
            break;
    }
    return 0;
}
