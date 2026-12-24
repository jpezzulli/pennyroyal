#define _POSIX_C_SOURCE 200809L

#include <libavformat/avformat.h>
#include <libavcodec/avcodec.h>
#include <libavutil/avutil.h>
#include <libavutil/buffer.h>
#include <libavutil/dict.h>
#include <libavutil/error.h>
#include <libavutil/hwcontext.h>
#include <libavutil/pixdesc.h>
#include <libavutil/rational.h>
#include <libswscale/swscale.h>

#include <dlfcn.h>
#include <errno.h>
#include <limits.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define PENNY_STRINGIFY_INNER(x) #x
#define PENNY_STRINGIFY(x) PENNY_STRINGIFY_INNER(x)

#define PENNY_INPUT_LIMIT (64LL * 1024 * 1024)
#define PENNY_MAX_DIMENSION 16384
#define PENNY_MAX_PIXELS (64ULL * 1024 * 1024)
#define PENNY_MAX_RGB_BYTES (256ULL * 1024 * 1024)
#define PENNY_MAX_SOURCE_FRAMES 1000000ULL
#define PENNY_MAX_PACKETS_PER_PASS 2000000ULL
#define PENNY_MAX_SECONDS 120.0
#define PENNY_AVIO_BUFFER_SIZE (64 * 1024)
#define PENNY_MAX_PROBE_SIZE (4 * 1024 * 1024)
#define PENNY_MAX_STREAMS 32U

static const char pen_avutil_soname[] =
    "libavutil.so." PENNY_STRINGIFY(LIBAVUTIL_VERSION_MAJOR);
static const char pen_avcodec_soname[] =
    "libavcodec.so." PENNY_STRINGIFY(LIBAVCODEC_VERSION_MAJOR);
static const char pen_avformat_soname[] =
    "libavformat.so." PENNY_STRINGIFY(LIBAVFORMAT_VERSION_MAJOR);
static const char pen_swscale_soname[] =
    "libswscale.so." PENNY_STRINGIFY(LIBSWSCALE_VERSION_MAJOR);

typedef int (*PennyFrameCallback)(const uint8_t *rgb, int width, int height,
                                  uint64_t sample_index, uint64_t sample_count,
                                  double time_s, void *opaque);

#define PEN_API_FUNCTION(name) __typeof__(&name) name

typedef struct Api {
    void *avutil_handle;
    void *avcodec_handle;
    void *avformat_handle;
    void *swscale_handle;

    PEN_API_FUNCTION(av_malloc);
    PEN_API_FUNCTION(av_free);
    PEN_API_FUNCTION(av_strerror);
    PEN_API_FUNCTION(av_buffer_ref);
    PEN_API_FUNCTION(av_buffer_unref);
    PEN_API_FUNCTION(av_hwdevice_ctx_create);
    PEN_API_FUNCTION(av_hwframe_transfer_data);
    PEN_API_FUNCTION(av_pix_fmt_desc_get);
    PEN_API_FUNCTION(av_frame_alloc);
    PEN_API_FUNCTION(av_frame_free);
    PEN_API_FUNCTION(av_frame_unref);
    PEN_API_FUNCTION(av_dict_set);
    PEN_API_FUNCTION(av_dict_free);

    PEN_API_FUNCTION(av_codec_iterate);
    PEN_API_FUNCTION(av_codec_is_decoder);
    PEN_API_FUNCTION(avcodec_alloc_context3);
    PEN_API_FUNCTION(avcodec_parameters_to_context);
    PEN_API_FUNCTION(avcodec_open2);
    PEN_API_FUNCTION(avcodec_free_context);
    PEN_API_FUNCTION(avcodec_flush_buffers);
    PEN_API_FUNCTION(avcodec_send_packet);
    PEN_API_FUNCTION(avcodec_receive_frame);
    PEN_API_FUNCTION(av_packet_alloc);
    PEN_API_FUNCTION(av_packet_free);
    PEN_API_FUNCTION(av_packet_unref);
    PEN_API_FUNCTION(avcodec_get_hw_config);

    PEN_API_FUNCTION(av_probe_input_format);
    PEN_API_FUNCTION(avformat_alloc_context);
    PEN_API_FUNCTION(avformat_open_input);
    PEN_API_FUNCTION(avformat_find_stream_info);
    PEN_API_FUNCTION(av_read_frame);
    PEN_API_FUNCTION(avformat_close_input);
    PEN_API_FUNCTION(avformat_seek_file);
    PEN_API_FUNCTION(av_guess_frame_rate);
    PEN_API_FUNCTION(avio_alloc_context);
    PEN_API_FUNCTION(avio_context_free);
    PEN_API_FUNCTION(avio_seek);

    PEN_API_FUNCTION(sws_getContext);
    PEN_API_FUNCTION(sws_freeContext);
    PEN_API_FUNCTION(sws_scale);
    PEN_API_FUNCTION(sws_getCoefficients);
    PEN_API_FUNCTION(sws_setColorspaceDetails);
    PEN_API_FUNCTION(sws_getColorspaceDetails);
} Api;

#undef PEN_API_FUNCTION

static int pen_error(char *error, size_t error_size, const char *format, ...) {
    if (error != NULL && error_size != 0 && error[0] == '\0') {
        va_list args;
        va_start(args, format);
        vsnprintf(error, error_size, format, args);
        va_end(args);
    }
    return -1;
}

static int pen_av_error(Api *api, char *error, size_t error_size,
                        const char *operation, int code) {
    char message[128];
    if (api->av_strerror != NULL &&
        api->av_strerror(code, message, sizeof(message)) >= 0) {
        return pen_error(error, error_size, "%s: %s (%d)", operation, message, code);
    }
    return pen_error(error, error_size, "%s failed (%d)", operation, code);
}

static void pen_unload_api(Api *api) {
    if (api->avformat_handle != NULL) {
        dlclose(api->avformat_handle);
    }
    if (api->swscale_handle != NULL) {
        dlclose(api->swscale_handle);
    }
    if (api->avcodec_handle != NULL) {
        dlclose(api->avcodec_handle);
    }
    if (api->avutil_handle != NULL) {
        dlclose(api->avutil_handle);
    }
    memset(api, 0, sizeof(*api));
}

static int pen_load_api(Api *api, char *error, size_t error_size) {
    memset(api, 0, sizeof(*api));
#define PEN_LOAD_LIBRARY(handle, name)                                             \
    do {                                                                            \
        api->handle = dlopen(name, RTLD_NOW | RTLD_LOCAL);                         \
        if (api->handle == NULL) {                                                  \
            const char *message = dlerror();                                        \
            pen_error(error, error_size, "cannot load %s: %s", name,               \
                      message != NULL ? message : "unknown dynamic loader error");  \
            goto fail;                                                              \
        }                                                                           \
    } while (0)
#define PEN_LOAD_SYMBOL(handle, member, name)                                      \
    do {                                                                            \
        void *symbol = dlsym(api->handle, name);                                    \
        if (symbol == NULL) {                                                       \
            const char *message = dlerror();                                        \
            pen_error(error, error_size, "missing FFmpeg symbol %s: %s", name,      \
                      message != NULL ? message : "not found");                     \
            goto fail;                                                              \
        }                                                                           \
        memcpy(&api->member, &symbol, sizeof(symbol));                              \
    } while (0)

    PEN_LOAD_LIBRARY(avutil_handle, pen_avutil_soname);
    PEN_LOAD_LIBRARY(avcodec_handle, pen_avcodec_soname);
    PEN_LOAD_LIBRARY(swscale_handle, pen_swscale_soname);
    PEN_LOAD_LIBRARY(avformat_handle, pen_avformat_soname);

    PEN_LOAD_SYMBOL(avutil_handle, av_malloc, "av_malloc");
    PEN_LOAD_SYMBOL(avutil_handle, av_free, "av_free");
    PEN_LOAD_SYMBOL(avutil_handle, av_strerror, "av_strerror");
    PEN_LOAD_SYMBOL(avutil_handle, av_buffer_ref, "av_buffer_ref");
    PEN_LOAD_SYMBOL(avutil_handle, av_buffer_unref, "av_buffer_unref");
    PEN_LOAD_SYMBOL(avutil_handle, av_hwdevice_ctx_create, "av_hwdevice_ctx_create");
    PEN_LOAD_SYMBOL(avutil_handle, av_hwframe_transfer_data, "av_hwframe_transfer_data");
    PEN_LOAD_SYMBOL(avutil_handle, av_pix_fmt_desc_get, "av_pix_fmt_desc_get");
    PEN_LOAD_SYMBOL(avutil_handle, av_frame_alloc, "av_frame_alloc");
    PEN_LOAD_SYMBOL(avutil_handle, av_frame_free, "av_frame_free");
    PEN_LOAD_SYMBOL(avutil_handle, av_frame_unref, "av_frame_unref");
    PEN_LOAD_SYMBOL(avutil_handle, av_dict_set, "av_dict_set");
    PEN_LOAD_SYMBOL(avutil_handle, av_dict_free, "av_dict_free");

    PEN_LOAD_SYMBOL(avcodec_handle, av_codec_iterate, "av_codec_iterate");
    PEN_LOAD_SYMBOL(avcodec_handle, av_codec_is_decoder, "av_codec_is_decoder");
    PEN_LOAD_SYMBOL(avcodec_handle, avcodec_alloc_context3, "avcodec_alloc_context3");
    PEN_LOAD_SYMBOL(avcodec_handle, avcodec_parameters_to_context,
                    "avcodec_parameters_to_context");
    PEN_LOAD_SYMBOL(avcodec_handle, avcodec_open2, "avcodec_open2");
    PEN_LOAD_SYMBOL(avcodec_handle, avcodec_free_context, "avcodec_free_context");
    PEN_LOAD_SYMBOL(avcodec_handle, avcodec_flush_buffers, "avcodec_flush_buffers");
    PEN_LOAD_SYMBOL(avcodec_handle, avcodec_send_packet, "avcodec_send_packet");
    PEN_LOAD_SYMBOL(avcodec_handle, avcodec_receive_frame, "avcodec_receive_frame");
    PEN_LOAD_SYMBOL(avcodec_handle, av_packet_alloc, "av_packet_alloc");
    PEN_LOAD_SYMBOL(avcodec_handle, av_packet_free, "av_packet_free");
    PEN_LOAD_SYMBOL(avcodec_handle, av_packet_unref, "av_packet_unref");
    PEN_LOAD_SYMBOL(avcodec_handle, avcodec_get_hw_config, "avcodec_get_hw_config");

    PEN_LOAD_SYMBOL(avformat_handle, av_probe_input_format, "av_probe_input_format");
    PEN_LOAD_SYMBOL(avformat_handle, avformat_alloc_context, "avformat_alloc_context");
    PEN_LOAD_SYMBOL(avformat_handle, avformat_open_input, "avformat_open_input");
    PEN_LOAD_SYMBOL(avformat_handle, avformat_find_stream_info, "avformat_find_stream_info");
    PEN_LOAD_SYMBOL(avformat_handle, av_read_frame, "av_read_frame");
    PEN_LOAD_SYMBOL(avformat_handle, avformat_close_input, "avformat_close_input");
    PEN_LOAD_SYMBOL(avformat_handle, avformat_seek_file, "avformat_seek_file");
    PEN_LOAD_SYMBOL(avformat_handle, av_guess_frame_rate, "av_guess_frame_rate");
    PEN_LOAD_SYMBOL(avformat_handle, avio_alloc_context, "avio_alloc_context");
    PEN_LOAD_SYMBOL(avformat_handle, avio_context_free, "avio_context_free");
    PEN_LOAD_SYMBOL(avformat_handle, avio_seek, "avio_seek");

    PEN_LOAD_SYMBOL(swscale_handle, sws_getContext, "sws_getContext");
    PEN_LOAD_SYMBOL(swscale_handle, sws_freeContext, "sws_freeContext");
    PEN_LOAD_SYMBOL(swscale_handle, sws_scale, "sws_scale");
    PEN_LOAD_SYMBOL(swscale_handle, sws_getCoefficients, "sws_getCoefficients");
    PEN_LOAD_SYMBOL(swscale_handle, sws_setColorspaceDetails, "sws_setColorspaceDetails");
    PEN_LOAD_SYMBOL(swscale_handle, sws_getColorspaceDetails, "sws_getColorspaceDetails");
#undef PEN_LOAD_SYMBOL
#undef PEN_LOAD_LIBRARY
    return 0;

fail:
#undef PEN_LOAD_SYMBOL
#undef PEN_LOAD_LIBRARY
    pen_unload_api(api);
    return -1;
}

typedef struct MemoryInput {
    const uint8_t *data;
    int64_t size;
    int64_t position;
    int error;
    int (*interrupt)(void *opaque);
    void *interrupt_opaque;
} MemoryInput;

static int pen_memory_interrupt(MemoryInput *input) {
    return input->interrupt != NULL && input->interrupt(input->interrupt_opaque);
}

static int pen_memory_fail(MemoryInput *input, int error) {
    if (input->error == 0) {
        input->error = error;
    }
    return input->error;
}

static int pen_memory_read(void *opaque, uint8_t *buffer, int size) {
    MemoryInput *input = opaque;
    if (pen_memory_interrupt(input)) {
        return AVERROR_EXIT;
    }
    if (input->error != 0) {
        return input->error;
    }
    if (size < 0) {
        return pen_memory_fail(input, AVERROR(EINVAL));
    }
    if (input->position < 0 || input->position > input->size) {
        return pen_memory_fail(input, AVERROR(EINVAL));
    }
    if (input->position >= input->size) {
        return AVERROR_EOF;
    }
    int64_t remaining = input->size - input->position;
    if ((int64_t)size > remaining) {
        size = (int)remaining;
    }
    if (size == 0) {
        return 0;
    }
    memcpy(buffer, input->data + input->position, (size_t)size);
    input->position += size;
    return size;
}

static int64_t pen_memory_seek(void *opaque, int64_t offset, int whence) {
    MemoryInput *input = opaque;
    if (pen_memory_interrupt(input)) {
        return AVERROR_EXIT;
    }
    if (input->error != 0) {
        return input->error;
    }
    if (whence & AVSEEK_SIZE) {
        return input->size;
    }
    int base = whence & ~AVSEEK_FORCE;
    int64_t position;
    switch (base) {
    case SEEK_SET:
        position = 0;
        break;
    case SEEK_CUR:
        position = input->position;
        break;
    case SEEK_END:
        position = input->size;
        break;
    default:
        return pen_memory_fail(input, AVERROR(EINVAL));
    }
    if (offset >= 0) {
        if (offset > input->size || position > input->size - offset) {
            return pen_memory_fail(input, AVERROR(EINVAL));
        }
    } else {
        uint64_t magnitude = (uint64_t)(-(offset + 1)) + 1;
        if (magnitude > (uint64_t)position) {
            return pen_memory_fail(input, AVERROR(EINVAL));
        }
    }
    input->position = position + offset;
    return input->position;
}

typedef struct Work {
    struct timespec start;
    uint64_t packets;
    uint64_t frames;
} Work;

static int pen_work_init(Work *work, char *error, size_t error_size) {
    work->packets = 0;
    work->frames = 0;
    if (clock_gettime(CLOCK_MONOTONIC, &work->start) != 0) {
        return pen_error(error, error_size, "cannot read monotonic clock: %s",
                         strerror(errno));
    }
    return 0;
}

static void pen_work_reset_pass(Work *work) {
    work->packets = 0;
    work->frames = 0;
}

static int pen_work_check(Work *work, char *error, size_t error_size) {
    if (work->packets > PENNY_MAX_PACKETS_PER_PASS) {
        return pen_error(error, error_size, "video packet work limit exceeded");
    }
    if (work->frames > PENNY_MAX_SOURCE_FRAMES) {
        return pen_error(error, error_size, "video decoded frame limit exceeded");
    }
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) {
        return pen_error(error, error_size, "cannot read monotonic clock: %s",
                         strerror(errno));
    }
    double elapsed = (double)(now.tv_sec - work->start.tv_sec) +
                     (double)(now.tv_nsec - work->start.tv_nsec) / 1000000000.0;
    if (elapsed > PENNY_MAX_SECONDS) {
        return pen_error(error, error_size, "video decoding time limit exceeded");
    }
    return 0;
}

typedef struct GetFormatOpaque {
    enum AVPixelFormat format;
} GetFormatOpaque;

typedef struct Decoder {
    Api api;
    Work *work;
    int interrupted;
    MemoryInput input;
    uint8_t *input_copy;
    AVFormatContext *format;
    AVIOContext *avio;
    unsigned char *avio_buffer;
    AVCodecContext *codec;
    AVBufferRef *hw_device;
    AVPacket *packet;
    AVFrame *frame;
    AVFrame *sw_frame;
    struct SwsContext *sws;
    enum AVPixelFormat sws_format;
    int sws_color_space;
    int sws_color_range;
    uint8_t *rgb;
    int width;
    int height;
    enum AVPixelFormat frame_format;
    int have_frame_info;
    int video_index;
    int use_hardware;
    uint32_t device;
    uint64_t source_frames;
    uint64_t sample_count;
    double fps;
    PennyFrameCallback callback;
    void *callback_opaque;
    char *error;
    size_t error_size;
    GetFormatOpaque get_format_opaque;
} Decoder;

typedef struct Pass {
    Decoder *decoder;
    Work *work;
    uint64_t original_index;
    uint64_t next_sample;
    uint64_t previous_wanted;
    int have_previous;
    int emit;
} Pass;

static int pen_interrupt(void *opaque) {
    Decoder *decoder = opaque;
    if (decoder == NULL || decoder->work == NULL) {
        return 0;
    }
    if (pen_work_check(decoder->work, decoder->error, decoder->error_size) < 0) {
        decoder->interrupted = 1;
        return 1;
    }
    return 0;
}

static int pen_check_memory_eof(Decoder *decoder) {
    if (decoder->interrupted) {
        return -1;
    }
    if (decoder->input.error != 0 && decoder->input.error != AVERROR_EOF) {
        return pen_av_error(&decoder->api, decoder->error, decoder->error_size,
                            "memory input", decoder->input.error);
    }
    if (decoder->avio != NULL && decoder->avio->error != 0 &&
        decoder->avio->error != AVERROR_EOF) {
        return pen_av_error(&decoder->api, decoder->error, decoder->error_size,
                            "memory AVIO", decoder->avio->error);
    }
    return 0;
}

static enum AVPixelFormat pen_get_format(AVCodecContext *codec,
                                         const enum AVPixelFormat *formats) {
    GetFormatOpaque *opaque = codec->opaque;
    if (opaque == NULL || formats == NULL) {
        return AV_PIX_FMT_NONE;
    }
    for (const enum AVPixelFormat *format = formats;
         *format != AV_PIX_FMT_NONE; ++format) {
        if (*format == opaque->format) {
            return opaque->format;
        }
    }
    return AV_PIX_FMT_NONE;
}

static int pen_dimensions(int width, int height, uint64_t *pixels,
                          char *error, size_t error_size) {
    if (width <= 0 || height <= 0 || width > PENNY_MAX_DIMENSION ||
        height > PENNY_MAX_DIMENSION) {
        return pen_error(error, error_size,
                         "unsupported decoded dimensions %dx%d (limit %d)",
                         width, height, PENNY_MAX_DIMENSION);
    }
    *pixels = (uint64_t)width * (uint64_t)height;
    if (*pixels > PENNY_MAX_PIXELS || *pixels * 3 > PENNY_MAX_RGB_BYTES) {
        return pen_error(error, error_size,
                         "decoded frame %dx%d exceeds the pixel/output byte limit",
                         width, height);
    }
    return 0;
}

static int pen_verify_hardware_frame(Decoder *decoder, AVFrame *frame) {
    if (frame->format != AV_PIX_FMT_CUDA || frame->hw_frames_ctx == NULL ||
        frame->hw_frames_ctx->data == NULL) {
        return pen_error(decoder->error, decoder->error_size,
                         "NVDEC returned a frame without a verified CUDA pixel format");
    }
    AVHWFramesContext *frames =
        (AVHWFramesContext *)frame->hw_frames_ctx->data;
    if (frames->format != AV_PIX_FMT_CUDA || frames->device_ref == NULL ||
        frames->device_ref->data == NULL) {
        return pen_error(decoder->error, decoder->error_size,
                         "NVDEC returned inconsistent hardware frame metadata");
    }
    if (decoder->hw_device == NULL || decoder->hw_device->data == NULL ||
        frames->device_ref->data != decoder->hw_device->data) {
        return pen_error(decoder->error, decoder->error_size,
                         "NVDEC frame belongs to a different CUDA device");
    }
    AVHWDeviceContext *device = (AVHWDeviceContext *)frames->device_ref->data;
    if (device->type != AV_HWDEVICE_TYPE_CUDA) {
        return pen_error(decoder->error, decoder->error_size,
                         "NVDEC frame is attached to a non-CUDA device");
    }
    return 0;
}

static int pen_check_frame(Decoder *decoder, AVFrame *frame) {
    uint64_t pixels;
    if (pen_dimensions(frame->width, frame->height, &pixels,
                       decoder->error, decoder->error_size) < 0) {
        return -1;
    }
    if (!decoder->have_frame_info) {
        decoder->width = frame->width;
        decoder->height = frame->height;
        decoder->frame_format = (enum AVPixelFormat)frame->format;
        decoder->have_frame_info = 1;
    } else if (decoder->width != frame->width || decoder->height != frame->height) {
        return pen_error(decoder->error, decoder->error_size,
                         "video frame size changed from %dx%d to %dx%d",
                         decoder->width, decoder->height, frame->width, frame->height);
    } else if (decoder->frame_format != (enum AVPixelFormat)frame->format) {
        return pen_error(decoder->error, decoder->error_size,
                         "video pixel format changed during decoding");
    }

    const AVPixFmtDescriptor *descriptor =
        decoder->api.av_pix_fmt_desc_get((enum AVPixelFormat)frame->format);
    if (descriptor == NULL) {
        return pen_error(decoder->error, decoder->error_size,
                         "decoder returned an unknown pixel format %d", frame->format);
    }
    if (decoder->use_hardware) {
        if (pen_verify_hardware_frame(decoder, frame) < 0) {
            return -1;
        }
    } else if (descriptor->flags & AV_PIX_FMT_FLAG_HWACCEL) {
        return pen_error(decoder->error, decoder->error_size,
                         "CPU decoding returned a hardware pixel format");
    }
    return 0;
}

static int pen_sws_matrix(enum AVColorSpace colorspace) {
    switch (colorspace) {
    case AVCOL_SPC_BT709:
        return SWS_CS_ITU709;
    case AVCOL_SPC_FCC:
    case AVCOL_SPC_BT470BG:
    case AVCOL_SPC_SMPTE170M:
        return SWS_CS_ITU601;
    case AVCOL_SPC_SMPTE240M:
        return SWS_CS_SMPTE240M;
    case AVCOL_SPC_BT2020_NCL:
    case AVCOL_SPC_BT2020_CL:
#ifdef SWS_CS_BT2020
        return SWS_CS_BT2020;
#else
        return -1;
#endif
    default:
        return -1;
    }
}

static int pen_configure_colorspace(Api *api, struct SwsContext *sws,
                                    const AVFrame *frame, int is_rgb) {
    if (is_rgb) {
        return 0;
    }
    int matrix = pen_sws_matrix(frame->colorspace);
    int range_known = frame->color_range == AVCOL_RANGE_MPEG ||
                      frame->color_range == AVCOL_RANGE_JPEG;
    if (matrix < 0 && !range_known) {
        // A fresh context retains swscale's defaults for unspecified metadata.
        return 0;
    }

    int *inv_table, *table;
    int src_range, dst_range, brightness, contrast, saturation;
    if (api->sws_getColorspaceDetails(sws, &inv_table, &src_range, &table,
                                      &dst_range, &brightness, &contrast,
                                      &saturation) < 0) {
        return -1;
    }
    const int *source_coefficients = inv_table;
    if (matrix >= 0) {
        source_coefficients = api->sws_getCoefficients(matrix);
        if (source_coefficients == NULL) {
            return -1;
        }
    }
    if (range_known) {
        src_range = frame->color_range == AVCOL_RANGE_JPEG ? 1 : 0;
    }
    if (source_coefficients == NULL || table == NULL) {
        return -1;
    }
    return api->sws_setColorspaceDetails(sws, source_coefficients, src_range,
                                        table, dst_range, brightness, contrast,
                                        saturation) < 0
               ? -1
               : 0;
}

static int pen_emit_frame(Decoder *decoder, Pass *pass, AVFrame *frame) {
    Api *api = &decoder->api;
    AVFrame *source = frame;
    if (decoder->use_hardware) {
        if (decoder->sw_frame == NULL) {
            decoder->sw_frame = api->av_frame_alloc();
            if (decoder->sw_frame == NULL) {
                return pen_error(decoder->error, decoder->error_size,
                                 "cannot allocate software frame for NVDEC download");
            }
        }
        api->av_frame_unref(decoder->sw_frame);
        int ret = api->av_hwframe_transfer_data(decoder->sw_frame, frame, 0);
        if (ret < 0) {
            return pen_av_error(api, decoder->error, decoder->error_size,
                                "NVDEC frame download", ret);
        }
        source = decoder->sw_frame;
    }
    if (source->width != decoder->width || source->height != decoder->height ||
        source->data[0] == NULL) {
        return pen_error(decoder->error, decoder->error_size,
                         "decoded frame has invalid software image data");
    }
    const AVPixFmtDescriptor *descriptor =
        api->av_pix_fmt_desc_get((enum AVPixelFormat)source->format);
    if (descriptor == NULL || (descriptor->flags & AV_PIX_FMT_FLAG_HWACCEL)) {
        return pen_error(decoder->error, decoder->error_size,
                         "decoded image has an unsupported software pixel format");
    }

    if (decoder->rgb == NULL) {
        uint64_t pixels = (uint64_t)decoder->width * (uint64_t)decoder->height;
        if (pixels > SIZE_MAX / 3) {
            return pen_error(decoder->error, decoder->error_size,
                             "RGB output size overflow");
        }
        size_t rgb_size = (size_t)pixels * 3;
        if (rgb_size > PENNY_MAX_RGB_BYTES ||
            rgb_size > SIZE_MAX - AV_INPUT_BUFFER_PADDING_SIZE) {
            return pen_error(decoder->error, decoder->error_size,
                             "RGB output size exceeds the byte limit");
        }
        size_t allocation = rgb_size + AV_INPUT_BUFFER_PADDING_SIZE;
        decoder->rgb = api->av_malloc(allocation);
        if (decoder->rgb == NULL) {
            return pen_error(decoder->error, decoder->error_size,
                             "cannot allocate packed RGB output buffer");
        }
        memset(decoder->rgb + rgb_size, 0, AV_INPUT_BUFFER_PADDING_SIZE);
    }
    int is_rgb = (descriptor->flags & AV_PIX_FMT_FLAG_RGB) != 0;
    int color_space = is_rgb ? AVCOL_SPC_RGB : frame->colorspace;
    int color_range = is_rgb ? AVCOL_RANGE_UNSPECIFIED : frame->color_range;
    if (decoder->sws == NULL || decoder->sws_format != (enum AVPixelFormat)source->format ||
        decoder->sws_color_space != color_space ||
        decoder->sws_color_range != color_range) {
        if (decoder->sws != NULL) {
            api->sws_freeContext(decoder->sws);
            decoder->sws = NULL;
        }
        decoder->sws = api->sws_getContext(
            source->width, source->height, (enum AVPixelFormat)source->format,
            decoder->width, decoder->height, AV_PIX_FMT_RGB24, SWS_BILINEAR,
            NULL, NULL, NULL);
        if (decoder->sws == NULL) {
            return pen_error(decoder->error, decoder->error_size,
                             "swscale cannot convert pixel format %d to RGB24",
                             source->format);
        }
        decoder->sws_format = (enum AVPixelFormat)source->format;
        decoder->sws_color_space = color_space;
        decoder->sws_color_range = color_range;
        if (pen_configure_colorspace(api, decoder->sws, frame, is_rgb) < 0) {
            api->sws_freeContext(decoder->sws);
            decoder->sws = NULL;
            return pen_error(decoder->error, decoder->error_size,
                             "swscale color configuration failed");
        }
    }

    const uint8_t *source_data[AV_NUM_DATA_POINTERS];
    int source_stride[AV_NUM_DATA_POINTERS];
    for (int plane = 0; plane < AV_NUM_DATA_POINTERS; ++plane) {
        source_data[plane] = source->data[plane];
        source_stride[plane] = source->linesize[plane];
    }
    uint8_t *destination[4] = {decoder->rgb, NULL, NULL, NULL};
    int destination_stride[4] = {decoder->width * 3, 0, 0, 0};
    int ret = api->sws_scale(decoder->sws, source_data, source_stride,
                             0, source->height, destination, destination_stride);
    if (ret < 0) {
        return pen_av_error(api, decoder->error, decoder->error_size,
                            "swscale RGB conversion", ret);
    }
    if (ret != decoder->height) {
        return pen_error(decoder->error, decoder->error_size,
                         "swscale returned an incomplete RGB frame");
    }
    double time_s = (double)pass->original_index / decoder->fps;
    if (decoder->callback(decoder->rgb, decoder->width, decoder->height,
                          pass->next_sample, decoder->sample_count, time_s,
                          decoder->callback_opaque) != 0) {
        return pen_error(decoder->error, decoder->error_size,
                         "frame callback failed");
    }
    return 0;
}

static int pen_handle_frame(Decoder *decoder, Pass *pass, AVFrame *frame) {
    if (frame->flags & AV_FRAME_FLAG_CORRUPT) {
        return pen_error(decoder->error, decoder->error_size,
                         "decoder returned a corrupt video frame");
    }
    pass->work->frames++;
    if (pen_work_check(pass->work, decoder->error, decoder->error_size) < 0 ||
        pen_check_frame(decoder, frame) < 0) {
        return -1;
    }
    if (!pass->emit) {
        pass->original_index++;
        return 0;
    }
    if (pass->original_index >= decoder->source_frames) {
        return pen_error(decoder->error, decoder->error_size,
                         "video frame count changed between decode passes");
    }
    if (pass->next_sample < decoder->sample_count) {
        // Match np.linspace(dtype=int64): floating-point step/truncation,
        // with explicit endpoints to avoid rounding the final index.
        double step = (double)(decoder->source_frames - 1) /
                      (double)(decoder->sample_count - 1);
        uint64_t wanted;
        if (pass->next_sample == 0) {
            wanted = 0;
        } else if (pass->next_sample + 1 == decoder->sample_count) {
            wanted = decoder->source_frames - 1;
        } else {
            wanted = (uint64_t)((double)pass->next_sample * step);
        }
        if (pass->have_previous && wanted <= pass->previous_wanted) {
            return pen_error(decoder->error, decoder->error_size,
                             "video sampling indices are not increasing");
        }
        if (pass->original_index == wanted) {
            if (pen_emit_frame(decoder, pass, frame) < 0) {
                return -1;
            }
            pass->previous_wanted = wanted;
            pass->have_previous = 1;
            pass->next_sample++;
        } else if (pass->original_index > wanted) {
            return pen_error(decoder->error, decoder->error_size,
                             "video sampling sequence could not be produced");
        }
    }
    pass->original_index++;
    return 0;
}

static int pen_receive_available(Decoder *decoder, Pass *pass, int *eof) {
    Api *api = &decoder->api;
    for (;;) {
        int ret = api->avcodec_receive_frame(decoder->codec, decoder->frame);
        if (decoder->interrupted) {
            return -1;
        }
        if (ret == AVERROR(EAGAIN)) {
            return 0;
        }
        if (ret == AVERROR_EOF) {
            *eof = 1;
            return 0;
        }
        if (ret < 0) {
            return pen_av_error(api, decoder->error, decoder->error_size,
                                "avcodec_receive_frame", ret);
        }
        int handled = pen_handle_frame(decoder, pass, decoder->frame);
        api->av_frame_unref(decoder->frame);
        if (handled < 0) {
            return -1;
        }
    }
}

static int pen_run_pass(Decoder *decoder, int emit, Work *work,
                        uint64_t *frames_out) {
    Api *api = &decoder->api;
    Pass pass;
    memset(&pass, 0, sizeof(pass));
    pass.decoder = decoder;
    pass.work = work;
    pass.emit = emit;
    pen_work_reset_pass(work);

    for (;;) {
        work->packets++;
        if (pen_work_check(work, decoder->error, decoder->error_size) < 0) {
            return -1;
        }
        int ret = api->av_read_frame(decoder->format, decoder->packet);
        if (decoder->interrupted) {
            return -1;
        }
        if (ret == AVERROR_EOF) {
            if (pen_check_memory_eof(decoder) < 0) {
                return -1;
            }
            break;
        }
        if (ret < 0) {
            return pen_av_error(api, decoder->error, decoder->error_size,
                                "av_read_frame", ret);
        }
        if (decoder->packet->flags & AV_PKT_FLAG_CORRUPT) {
            api->av_packet_unref(decoder->packet);
            return pen_error(decoder->error, decoder->error_size,
                             "demuxer returned a corrupt video packet");
        }
        int failed = 0;
        int eof = 0;
        if (decoder->packet->stream_index == decoder->video_index) {
            ret = api->avcodec_send_packet(decoder->codec, decoder->packet);
            if (ret == AVERROR(EAGAIN)) {
                failed = pen_receive_available(decoder, &pass, &eof) < 0;
                if (!failed && eof) {
                    pen_error(decoder->error, decoder->error_size,
                              "decoder reached EOF before the input was drained");
                    failed = 1;
                }
                if (!failed) {
                    ret = api->avcodec_send_packet(decoder->codec, decoder->packet);
                }
            }
            if (!failed && ret < 0) {
                pen_av_error(api, decoder->error, decoder->error_size,
                             "avcodec_send_packet", ret);
                failed = 1;
            }
            if (!failed) {
                failed = pen_receive_available(decoder, &pass, &eof) < 0;
                if (!failed && eof) {
                    pen_error(decoder->error, decoder->error_size,
                              "decoder reached EOF before the input was drained");
                    failed = 1;
                }
            }
        }
        api->av_packet_unref(decoder->packet);
        if (failed) {
            return -1;
        }
    }

    int ret = api->avcodec_send_packet(decoder->codec, NULL);
    if (ret < 0 && ret != AVERROR_EOF) {
        return pen_av_error(api, decoder->error, decoder->error_size,
                            "avcodec_send_packet drain", ret);
    }
    for (;;) {
        ret = api->avcodec_receive_frame(decoder->codec, decoder->frame);
        if (decoder->interrupted) {
            return -1;
        }
        if (ret == AVERROR_EOF) {
            break;
        }
        if (ret == AVERROR(EAGAIN)) {
            return pen_error(decoder->error, decoder->error_size,
                             "decoder did not drain delayed frames");
        }
        if (ret < 0) {
            return pen_av_error(api, decoder->error, decoder->error_size,
                                "avcodec_receive_frame drain", ret);
        }
        int handled = pen_handle_frame(decoder, &pass, decoder->frame);
        api->av_frame_unref(decoder->frame);
        if (handled < 0) {
            return -1;
        }
    }
    if (emit && (pass.original_index != decoder->source_frames ||
                 pass.next_sample != decoder->sample_count)) {
        return pen_error(decoder->error, decoder->error_size,
                         "promised video sample sequence was not produced");
    }
    *frames_out = pass.original_index;
    return 0;
}

static int pen_has_token(const char *list, const char *token) {
    size_t length = strlen(token);
    const char *cursor = list;
    while (cursor != NULL && *cursor != '\0') {
        const char *end = strchr(cursor, ',');
        size_t item_length = end != NULL ? (size_t)(end - cursor) : strlen(cursor);
        if (item_length == length && memcmp(cursor, token, length) == 0) {
            return 1;
        }
        cursor = end != NULL ? end + 1 : NULL;
    }
    return 0;
}

static int pen_allowed_format(const AVInputFormat *format) {
    if (format == NULL || format->name == NULL) {
        return 0;
    }
    return (pen_has_token(format->name, "mov") &&
            pen_has_token(format->name, "mp4")) ||
           (pen_has_token(format->name, "matroska") &&
            pen_has_token(format->name, "webm"));
}

static int pen_select_video(Decoder *decoder) {
    for (unsigned int index = 0; index < decoder->format->nb_streams; ++index) {
        AVStream *stream = decoder->format->streams[index];
        if (stream->codecpar->codec_type == AVMEDIA_TYPE_VIDEO &&
            !(stream->disposition & AV_DISPOSITION_ATTACHED_PIC)) {
            if (index > (unsigned int)INT_MAX) {
                return pen_error(decoder->error, decoder->error_size,
                                 "too many video streams");
            }
            decoder->video_index = (int)index;
            return 0;
        }
    }
    return pen_error(decoder->error, decoder->error_size,
                     "input contains no selectable video stream");
}

static int pen_check_codecpar(Decoder *decoder, AVCodecParameters *parameters) {
    if (parameters == NULL || parameters->codec_id == AV_CODEC_ID_NONE) {
        return pen_error(decoder->error, decoder->error_size,
                         "video stream has no codec");
    }
    if ((parameters->width != 0 || parameters->height != 0) &&
        (parameters->width <= 0 || parameters->height <= 0)) {
        return pen_error(decoder->error, decoder->error_size,
                         "video stream has inconsistent dimensions");
    }
    if (parameters->width > 0 && parameters->height > 0) {
        uint64_t pixels;
        return pen_dimensions(parameters->width, parameters->height, &pixels,
                              decoder->error, decoder->error_size);
    }
    return 0;
}

static int pen_prepare_input(Decoder *decoder) {
    size_t input_size = (size_t)decoder->input.size;
    if (input_size > SIZE_MAX - AVPROBE_PADDING_SIZE) {
        return pen_error(decoder->error, decoder->error_size,
                         "video input size overflow");
    }
    decoder->input_copy = decoder->api.av_malloc(input_size + AVPROBE_PADDING_SIZE);
    if (decoder->input_copy == NULL) {
        return pen_error(decoder->error, decoder->error_size,
                         "cannot allocate padded video input");
    }
    memcpy(decoder->input_copy, decoder->input.data, input_size);
    memset(decoder->input_copy + input_size, 0, AVPROBE_PADDING_SIZE);
    decoder->input.data = decoder->input_copy;
    return 0;
}

static int pen_reject_io_open(AVFormatContext *format, AVIOContext **pb,
                              const char *url, int flags,
                              AVDictionary **options) {
    (void)format;
    (void)pb;
    (void)url;
    (void)flags;
    (void)options;
    return AVERROR(EPERM);
}

static int pen_probe_check(Decoder *decoder) {
    if (decoder->interrupted) {
        return -1;
    }
    if (decoder->work == NULL) {
        return 0;
    }
    return pen_work_check(decoder->work, decoder->error, decoder->error_size);
}

static int pen_check_stream_count(Decoder *decoder) {
    if (decoder->format->nb_streams > PENNY_MAX_STREAMS) {
        return pen_error(decoder->error, decoder->error_size,
                         "video contains too many streams");
    }
    return 0;
}

static int pen_stream_info_sufficient(Decoder *decoder) {
    AVStream *stream = decoder->format->streams[decoder->video_index];
    AVCodecParameters *parameters = stream->codecpar;
    return parameters->codec_id != AV_CODEC_ID_NONE &&
           parameters->width > 0 && parameters->height > 0 &&
           stream->avg_frame_rate.num > 0 && stream->avg_frame_rate.den > 0;
}

static void pen_free_probe_options(Api *api, AVDictionary **options,
                                   unsigned int stream_count) {
    for (unsigned int index = 0; index < stream_count; ++index) {
        api->av_dict_free(&options[index]);
    }
}

static int pen_find_stream_info_bounded(Decoder *decoder) {
    Api *api = &decoder->api;
    AVDictionary *options[PENNY_MAX_STREAMS] = {0};
    unsigned int stream_count = decoder->format->nb_streams;
    if (stream_count > PENNY_MAX_STREAMS) {
        return pen_error(decoder->error, decoder->error_size,
                         "video contains too many streams");
    }
    char max_pixels[32];
    snprintf(max_pixels, sizeof(max_pixels), "%u",
             (unsigned int)PENNY_MAX_PIXELS);
    for (unsigned int index = 0; index < stream_count; ++index) {
        if (api->av_dict_set(&options[index], "threads", "1", 0) < 0 ||
            api->av_dict_set(&options[index], "max_pixels", max_pixels, 0) < 0) {
            pen_free_probe_options(api, options, stream_count);
            return pen_error(decoder->error, decoder->error_size,
                             "cannot allocate probe options");
        }
    }
    int ret = api->avformat_find_stream_info(decoder->format, options);
    pen_free_probe_options(api, options, stream_count);
    if (pen_probe_check(decoder) < 0) {
        return -1;
    }
    if (ret < 0) {
        return pen_av_error(api, decoder->error, decoder->error_size,
                            "avformat_find_stream_info", ret);
    }
    return 0;
}

static int pen_open_input(Decoder *decoder) {
    Api *api = &decoder->api;
    if (pen_probe_check(decoder) < 0 || pen_prepare_input(decoder) < 0) {
        return -1;
    }
    AVProbeData probe;
    memset(&probe, 0, sizeof(probe));
    probe.buf = decoder->input_copy;
    probe.buf_size = (int)decoder->input.size;
    probe.filename = "";
    const AVInputFormat *input_format = api->av_probe_input_format(&probe, 1);
    if (pen_probe_check(decoder) < 0) {
        return -1;
    }
    if (!pen_allowed_format(input_format)) {
        return pen_error(decoder->error, decoder->error_size,
                         "unsupported video container (expected MP4/MOV or WebM/Matroska)");
    }

    decoder->format = api->avformat_alloc_context();
    if (decoder->format == NULL) {
        return pen_error(decoder->error, decoder->error_size,
                         "cannot allocate AVFormatContext");
    }
    decoder->format->probesize = PENNY_MAX_PROBE_SIZE;
    decoder->format->format_probesize = PENNY_MAX_PROBE_SIZE;
    decoder->format->max_streams = PENNY_MAX_STREAMS;
    decoder->format->max_analyze_duration = 2 * AV_TIME_BASE;
    decoder->format->error_recognition =
        AV_EF_CRCCHECK | AV_EF_BITSTREAM | AV_EF_BUFFER | AV_EF_EXPLODE;
    decoder->avio_buffer = api->av_malloc(PENNY_AVIO_BUFFER_SIZE);
    if (decoder->avio_buffer == NULL) {
        return pen_error(decoder->error, decoder->error_size,
                         "cannot allocate AVIO buffer");
    }
    decoder->avio = api->avio_alloc_context(
        decoder->avio_buffer, PENNY_AVIO_BUFFER_SIZE, 0, &decoder->input,
        pen_memory_read, NULL, pen_memory_seek);
    if (decoder->avio == NULL) {
        return pen_error(decoder->error, decoder->error_size,
                         "cannot allocate memory AVIO context");
    }
    decoder->avio_buffer = NULL; // The current avio->buffer is owned by cleanup.
    decoder->avio->seekable = AVIO_SEEKABLE_NORMAL;
    decoder->input.interrupt = pen_interrupt;
    decoder->input.interrupt_opaque = decoder;
    decoder->format->pb = decoder->avio;
    decoder->format->flags |= AVFMT_FLAG_CUSTOM_IO;
    decoder->format->interrupt_callback.callback = pen_interrupt;
    decoder->format->interrupt_callback.opaque = decoder;
    decoder->format->io_open = pen_reject_io_open;
    int ret = api->avformat_open_input(&decoder->format, NULL, input_format, NULL);
    if (pen_probe_check(decoder) < 0) {
        return -1;
    }
    if (ret < 0) {
        return pen_av_error(api, decoder->error, decoder->error_size,
                            "avformat_open_input", ret);
    }
    if (pen_check_stream_count(decoder) < 0 || pen_select_video(decoder) < 0 ||
        pen_check_codecpar(
            decoder, decoder->format->streams[decoder->video_index]->codecpar) < 0) {
        return -1;
    }
    if (!pen_stream_info_sufficient(decoder)) {
        if (pen_find_stream_info_bounded(decoder) < 0 ||
            pen_check_stream_count(decoder) < 0 || pen_select_video(decoder) < 0 ||
            pen_check_codecpar(
                decoder, decoder->format->streams[decoder->video_index]->codecpar) < 0) {
            return -1;
        }
    }
    return pen_probe_check(decoder);
}

static int pen_codec_supports_cuda(Api *api, const AVCodec *codec) {
    for (int index = 0;; ++index) {
        const AVCodecHWConfig *config = api->avcodec_get_hw_config(codec, index);
        if (config == NULL) {
            return 0;
        }
        if (config->device_type == AV_HWDEVICE_TYPE_CUDA &&
            config->pix_fmt == AV_PIX_FMT_CUDA &&
            (config->methods & AV_CODEC_HW_CONFIG_METHOD_HW_DEVICE_CTX)) {
            return 1;
        }
    }
}

static const AVCodec *pen_find_decoder(Decoder *decoder,
                                       enum AVCodecID codec_id) {
    void *iterator = NULL;
    const AVCodec *codec;
    while ((codec = decoder->api.av_codec_iterate(&iterator)) != NULL) {
        if (codec->id != codec_id || codec->type != AVMEDIA_TYPE_VIDEO ||
            !decoder->api.av_codec_is_decoder(codec)) {
            continue;
        }
        if (decoder->use_hardware) {
            if (pen_codec_supports_cuda(&decoder->api, codec)) {
                return codec;
            }
        } else if (!(codec->capabilities & AV_CODEC_CAP_HARDWARE)) {
            // A software decoder may also advertise hardware configs. Only
            // hardware-only decoders are excluded from the CPU path.
            return codec;
        }
    }
    return NULL;
}

static int pen_setup_decoder(Decoder *decoder) {
    Api *api = &decoder->api;
    if (pen_probe_check(decoder) < 0) {
        return -1;
    }
    AVStream *stream = decoder->format->streams[decoder->video_index];
    const AVCodec *codec = pen_find_decoder(decoder, stream->codecpar->codec_id);
    if (codec == NULL) {
        return pen_error(decoder->error, decoder->error_size,
                         decoder->use_hardware
                             ? "no matching NVDEC decoder for this video"
                             : "no software decoder for this video");
    }
    decoder->codec = api->avcodec_alloc_context3(codec);
    if (decoder->codec == NULL) {
        return pen_error(decoder->error, decoder->error_size,
                         "cannot allocate AVCodecContext");
    }
    int ret = api->avcodec_parameters_to_context(decoder->codec, stream->codecpar);
    if (ret < 0) {
        return pen_av_error(api, decoder->error, decoder->error_size,
                            "avcodec_parameters_to_context", ret);
    }
    decoder->codec->thread_count = 1;
    decoder->codec->thread_type = 0;
    decoder->codec->max_pixels = (int)PENNY_MAX_PIXELS;
    decoder->codec->err_recognition = decoder->format->error_recognition;
    if (decoder->use_hardware) {
        char device_name[32];
        snprintf(device_name, sizeof(device_name), "%u",
                 (unsigned int)decoder->device);
        ret = api->av_hwdevice_ctx_create(&decoder->hw_device, AV_HWDEVICE_TYPE_CUDA,
                                          device_name, NULL, 0);
        if (ret < 0) {
            return pen_av_error(api, decoder->error, decoder->error_size,
                                "av_hwdevice_ctx_create(CUDA)", ret);
        }
        decoder->get_format_opaque.format = AV_PIX_FMT_CUDA;
        decoder->codec->opaque = &decoder->get_format_opaque;
        decoder->codec->get_format = pen_get_format;
        decoder->codec->hw_device_ctx = api->av_buffer_ref(decoder->hw_device);
        if (decoder->codec->hw_device_ctx == NULL) {
            return pen_error(decoder->error, decoder->error_size,
                             "cannot reference CUDA hardware device");
        }
    }
    ret = api->avcodec_open2(decoder->codec, codec, NULL);
    if (pen_probe_check(decoder) < 0) {
        return -1;
    }
    if (ret < 0) {
        return pen_av_error(api, decoder->error, decoder->error_size,
                            "avcodec_open2", ret);
    }
    decoder->packet = api->av_packet_alloc();
    decoder->frame = api->av_frame_alloc();
    if (decoder->packet == NULL || decoder->frame == NULL) {
        return pen_error(decoder->error, decoder->error_size,
                         "cannot allocate decode packet/frame");
    }
    return 0;
}

static int pen_rational_fps(AVRational rational, double *fps) {
    if (rational.num <= 0 || rational.den <= 0) {
        return -1;
    }
    *fps = (double)rational.num / (double)rational.den;
    return *fps > 0.0 ? 0 : -1;
}

static int pen_source_fps(Decoder *decoder) {
    if (pen_probe_check(decoder) < 0) {
        return -1;
    }
    AVStream *stream = decoder->format->streams[decoder->video_index];
    if (pen_rational_fps(stream->avg_frame_rate, &decoder->fps) == 0) {
        return 0;
    }
    AVRational rational = decoder->api.av_guess_frame_rate(
        decoder->format, stream, NULL);
    if (pen_rational_fps(rational, &decoder->fps) == 0) {
        return pen_probe_check(decoder);
    }
    return pen_error(decoder->error, decoder->error_size,
                     "video has no positive source average frame rate");
}

static int pen_choose_samples(Decoder *decoder) {
    uint64_t frames = decoder->source_frames;
    if (frames < 2) {
        return pen_error(decoder->error, decoder->error_size,
                         "video must contain at least two decoded frames");
    }
    uint64_t maximum = frames < 768 ? frames : 768;
    maximum -= maximum % 2;
    double raw = ((double)frames / decoder->fps) * 2.0;
    if (raw != raw) {
        return pen_error(decoder->error, decoder->error_size,
                         "invalid video sampling calculation");
    }
    double selected = raw < 4.0 ? 4.0 : raw;
    if (selected > (double)maximum) {
        selected = (double)maximum;
    }
    if (selected > (double)frames) {
        selected = (double)frames;
    }
    uint64_t samples = (uint64_t)selected;
    samples -= samples % 2;
    if (samples < 2 || samples > frames) {
        return pen_error(decoder->error, decoder->error_size,
                         "video cannot produce the required even sample sequence");
    }
    decoder->sample_count = samples;
    return 0;
}

static int pen_rewind(Decoder *decoder) {
    Api *api = &decoder->api;
    if (pen_probe_check(decoder) < 0) {
        return -1;
    }
    if (api->avio_seek(decoder->avio, 0, SEEK_SET) < 0) {
        return pen_error(decoder->error, decoder->error_size,
                         "cannot reset memory AVIO for sampling pass");
    }
    int ret = api->avformat_seek_file(decoder->format, decoder->video_index,
                                      INT64_MIN, 0, 0, AVSEEK_FLAG_BACKWARD);
    if (pen_probe_check(decoder) < 0) {
        return -1;
    }
    if (ret < 0) {
        return pen_av_error(api, decoder->error, decoder->error_size,
                            "rewind for video sampling pass", ret);
    }
    api->avcodec_flush_buffers(decoder->codec);
    api->av_packet_unref(decoder->packet);
    api->av_frame_unref(decoder->frame);
    if (decoder->sw_frame != NULL) {
        api->av_frame_unref(decoder->sw_frame);
    }
    return 0;
}

static void pen_decoder_cleanup(Decoder *decoder) {
    Api *api = &decoder->api;
    if (decoder->sws != NULL) {
        api->sws_freeContext(decoder->sws);
    }
    if (decoder->rgb != NULL) {
        api->av_free(decoder->rgb);
    }
    if (decoder->sw_frame != NULL) {
        api->av_frame_free(&decoder->sw_frame);
    }
    if (decoder->frame != NULL) {
        api->av_frame_free(&decoder->frame);
    }
    if (decoder->packet != NULL) {
        api->av_packet_free(&decoder->packet);
    }
    if (decoder->codec != NULL) {
        api->avcodec_free_context(&decoder->codec);
    }
    if (decoder->hw_device != NULL) {
        api->av_buffer_unref(&decoder->hw_device);
    }
    if (decoder->format != NULL) {
        api->avformat_close_input(&decoder->format);
    }
    if (decoder->avio != NULL) {
        api->av_free(decoder->avio->buffer);
        decoder->avio->buffer = NULL;
        api->avio_context_free(&decoder->avio);
    } else if (decoder->avio_buffer != NULL) {
        api->av_free(decoder->avio_buffer);
        decoder->avio_buffer = NULL;
    }
    if (decoder->input_copy != NULL) {
        api->av_free(decoder->input_copy);
    }
    pen_unload_api(api);
}

int penny_video_decode(const uint8_t *data, int64_t size, int use_device,
                       uint32_t device, PennyFrameCallback callback, void *opaque,
                       char *error, size_t error_size) {
    Decoder decoder;
    memset(&decoder, 0, sizeof(decoder));
    decoder.video_index = -1;
    decoder.use_hardware = use_device != 0;
    decoder.device = device;
    decoder.callback = callback;
    decoder.callback_opaque = opaque;
    decoder.error = error;
    decoder.error_size = error_size;
    if (error != NULL && error_size != 0) {
        error[0] = '\0';
    }
    int result = -1;
    Work work;
    memset(&work, 0, sizeof(work));
    decoder.work = &work;

    if (data == NULL || size <= 0 || size > PENNY_INPUT_LIMIT || size > INT_MAX) {
        pen_error(error, error_size,
                  "video input must be nonempty and no larger than 64 MiB");
        goto done;
    }
    if (callback == NULL) {
        pen_error(error, error_size, "video frame callback is required");
        goto done;
    }
    decoder.input.data = data;
    decoder.input.size = size;
    if (pen_work_init(&work, error, error_size) < 0 ||
        pen_load_api(&decoder.api, error, error_size) < 0 ||
        pen_open_input(&decoder) < 0 || pen_setup_decoder(&decoder) < 0 ||
        pen_source_fps(&decoder) < 0) {
        goto done;
    }

    uint64_t counted = 0;
    if (pen_run_pass(&decoder, 0, &work, &counted) < 0) {
        goto done;
    }
    decoder.source_frames = counted;
    if (pen_choose_samples(&decoder) < 0 || pen_rewind(&decoder) < 0) {
        goto done;
    }
    uint64_t emitted = 0;
    if (pen_run_pass(&decoder, 1, &work, &emitted) < 0 ||
        emitted != counted) {
        if (emitted != counted && error != NULL && error_size != 0 && error[0] == '\0') {
            pen_error(error, error_size, "video frame count changed between decode passes");
        }
        goto done;
    }
    result = 0;

done:
    pen_decoder_cleanup(&decoder);
    return result;
}
