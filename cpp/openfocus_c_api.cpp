#include "openfocus_c_api.h"
#include "openfocus_c_api_internal.hpp"

#include "native_session.hpp"
#include "native_tiff_io.hpp"
#include "simd_dispatch.hpp"
#include "thread_scratch.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef OPENFOCUS_NATIVE_VERSION
#define OPENFOCUS_NATIVE_VERSION "0.0.0"
#endif

#define OF_STR_IMPL(x) #x
#define OF_STR(x) OF_STR_IMPL(x)
#define OF_C_API_VERSION_STRING \
    OF_STR(OF_C_API_VERSION_MAJOR) "." OF_STR(OF_C_API_VERSION_MINOR) "." OF_STR(OF_C_API_VERSION_PATCH)

struct of_cancel_token_t {
    std::atomic<bool> cancelled{false};
};

namespace openfocus {
namespace c_api_detail {

constexpr size_t kErrorBufferSize = 1024u;

struct ThreadErrorState {
    char message[kErrorBufferSize]{};
};

void clear_last_error() noexcept {
    try {
        openfocus::thread_scratch<ThreadErrorState>().message[0] = '\0';
    } catch (...) {
    }
}

void set_last_error(const char* text) noexcept {
    try {
        auto& state = openfocus::thread_scratch<ThreadErrorState>();
        if (text == nullptr) {
            state.message[0] = '\0';
            return;
        }
        const size_t len = std::strlen(text);
        const size_t copy_len = std::min(len, kErrorBufferSize - 1u);
        if (copy_len > 0u) {
            std::memcpy(state.message, text, copy_len);
        }
        state.message[copy_len] = '\0';
    } catch (...) {
    }
}

void set_last_error(const std::string& text) noexcept {
    set_last_error(text.c_str());
}

of_status_t translate_current_exception(bool runtime_is_io) noexcept {
    try {
        throw;
    } catch (const CancelledError& exc) {
        set_last_error(exc.what());
        return OF_STATUS_CANCELLED;
    } catch (const UnsupportedError& exc) {
        set_last_error(exc.what());
        return OF_STATUS_UNSUPPORTED;
    } catch (const IoError& exc) {
        set_last_error(exc.what());
        return OF_STATUS_IO_ERROR;
    } catch (const std::invalid_argument& exc) {
        set_last_error(exc.what());
        return OF_STATUS_INVALID_ARG;
    } catch (const std::bad_alloc&) {
        set_last_error("out of memory");
        return OF_STATUS_OUT_OF_MEMORY;
    } catch (const std::runtime_error& exc) {
        set_last_error(exc.what());
        return runtime_is_io ? OF_STATUS_IO_ERROR : OF_STATUS_INTERNAL;
    } catch (const std::exception& exc) {
        set_last_error(exc.what());
        return OF_STATUS_INTERNAL;
    } catch (...) {
        set_last_error("unexpected native failure");
        return OF_STATUS_INTERNAL;
    }
}

void fill_c_tiff_info(
    const openfocus::native_cli::TiffImageInfo& info,
    of_tiff_info_t* out_info
) noexcept {
    const bool streamable = openfocus::native_cli::is_streamable_tiff(info, nullptr);

    std::memset(out_info, 0, sizeof(of_tiff_info_t));
    out_info->struct_size = static_cast<uint32_t>(sizeof(of_tiff_info_t));
    out_info->width = info.width;
    out_info->height = info.height;
    out_info->rows_per_strip = info.rows_per_strip;
    out_info->strip_count = info.strip_offsets.size() > std::numeric_limits<uint32_t>::max()
        ? std::numeric_limits<uint32_t>::max()
        : static_cast<uint32_t>(info.strip_offsets.size());
    out_info->bits_per_sample = info.bits_per_sample;
    out_info->channels = info.samples_per_pixel;
    out_info->photometric = info.photometric;
    out_info->compression = info.compression;
    out_info->planar_config = info.planar_config;
    out_info->predictor = info.predictor;
    out_info->sample_format = info.sample_format;
    out_info->orientation = info.orientation;
    out_info->big_endian = info.big_endian ? 1u : 0u;
    out_info->is_bigtiff = info.is_bigtiff ? 1u : 0u;
    out_info->is_tiled = info.is_tiled ? 1u : 0u;
    out_info->multi_page = info.multi_page ? 1u : 0u;
    out_info->file_size = info.file_size;
    out_info->total_strip_bytes = info.total_strip_bytes;
    out_info->is_streamable = streamable ? 1u : 0u;
}

openfocus::session::FuseOptions parse_c_fuse_options(
    const of_fuse_options_t* opts,
    const char* api_name
) {
    constexpr uint32_t kFuseOptionsV10Size =
        static_cast<uint32_t>(offsetof(of_fuse_options_t, align_mode));
    constexpr uint32_t kFuseOptionsV15Size =
        static_cast<uint32_t>(offsetof(of_fuse_options_t, reverse_order));
    constexpr uint32_t kFuseOptionsV16Size =
        static_cast<uint32_t>(sizeof(of_fuse_options_t));

    of_fuse_options_t effective{};
    of_fuse_options_init_defaults(&effective);
    bool is_v10_caller = false;
    if (opts != nullptr) {
        if (opts->struct_size == kFuseOptionsV10Size) {
            is_v10_caller = true;
            std::memcpy(&effective, opts, kFuseOptionsV10Size);
            effective.struct_size = kFuseOptionsV16Size;
            effective.align_mode = OF_ALIGN_NONE;
            effective.reserved_v11 = 0u;
        } else if (opts->struct_size == kFuseOptionsV15Size) {
            std::memcpy(&effective, opts, kFuseOptionsV15Size);
            effective.struct_size = kFuseOptionsV16Size;
        } else if (opts->struct_size == kFuseOptionsV16Size) {
            effective = *opts;
        } else {
            throw std::invalid_argument(
                std::string(api_name)
                + ": invalid opts->struct_size; call of_fuse_options_init_defaults()");
        }
    }

    if (is_v10_caller && effective.flags != 0u) {
        throw UnsupportedError(std::string(api_name) + ": unsupported non-zero options flags");
    }
    if (effective.reserved_v11 != 0u) {
        throw UnsupportedError(std::string(api_name) + ": unsupported non-zero options flags");
    }

    openfocus::session::FuseOptions out{};
    out.method = effective.method;
    out.radius = effective.radius;
    out.feather = effective.feather;
    out.smoothing = effective.smoothing;
    out.num_threads = effective.num_threads;
    out.flags = effective.flags;
    out.align_mode = effective.align_mode;
    out.reverse_order = effective.reverse_order;
    out.base_frame_correct = effective.base_frame_correct;
    out.sharpen_output = effective.sharpen_output;
    out.sharpen_strength = effective.sharpen_strength;
    openfocus::session::validate_fuse_options(out);
    return out;
}

}  // namespace c_api_detail
}  // namespace openfocus

namespace {

using openfocus::c_api_detail::CancelledError;
using openfocus::c_api_detail::IoError;
using openfocus::c_api_detail::ThreadErrorState;
using openfocus::c_api_detail::UnsupportedError;
using openfocus::c_api_detail::clear_last_error;
using openfocus::c_api_detail::fill_c_tiff_info;
using openfocus::c_api_detail::parse_c_fuse_options;
using openfocus::c_api_detail::set_last_error;
using openfocus::c_api_detail::translate_current_exception;

bool token_is_cancelled(const of_cancel_token_t* token) noexcept {
    return token != nullptr && token->cancelled.load(std::memory_order_acquire);
}

void emit_progress(
    of_progress_fn progress,
    int current_frame,
    int total_frames,
    const char* stage,
    void* user_data
) {
    if (progress != nullptr) {
        progress(current_frame, total_frames, stage, user_data);
    }
}

}  // namespace

extern "C" {

OF_API const char* of_c_api_version(void) {
    return OF_C_API_VERSION_STRING;
}

OF_API const char* of_engine_version(void) {
    return OPENFOCUS_NATIVE_VERSION;
}

OF_API const char* of_simd_isa_name(void) {
    try {
        if (openfocus::simd::use_avx512()) {
            return "AVX-512";
        }
        if (openfocus::simd::use_avx2()) {
            return "AVX2";
        }
        if (openfocus::simd::use_neon()) {
            return "NEON";
        }
        return "Scalar";
    } catch (...) {
        return "Scalar";
    }
}

OF_API const char* of_last_error_message(void) {
    try {
        return openfocus::thread_scratch<ThreadErrorState>().message;
    } catch (...) {
        return "";
    }
}

OF_API of_cancel_token_t* of_cancel_token_create(void) {
    try {
        return new (std::nothrow) of_cancel_token_t{};
    } catch (...) {
        return nullptr;
    }
}

OF_API void of_cancel_token_cancel(of_cancel_token_t* token) {
    if (token != nullptr) {
        token->cancelled.store(true, std::memory_order_release);
    }
}

OF_API int of_cancel_token_is_cancelled(const of_cancel_token_t* token) {
    return token_is_cancelled(token) ? 1 : 0;
}

OF_API void of_cancel_token_destroy(of_cancel_token_t* token) {
    delete token;
}

OF_API of_status_t of_detect_tiff_calibration_um(const char* path, double* out_um_per_px) {
    clear_last_error();
    if (path == nullptr || path[0] == '\0') {
        set_last_error("of_detect_tiff_calibration_um: path must be a non-empty string");
        return OF_STATUS_INVALID_ARG;
    }
    if (out_um_per_px == nullptr) {
        set_last_error("of_detect_tiff_calibration_um: out_um_per_px must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    *out_um_per_px = 0.0;
    try {
        const auto calibration = openfocus::native_cli::detect_tiff_calibration(std::string(path));
        if (!calibration.found || !(calibration.um_per_pixel > 0.0)) {
            set_last_error("of_detect_tiff_calibration_um: no plausible TIFF calibration metadata");
            return OF_STATUS_NOT_FOUND;
        }
        *out_um_per_px = calibration.um_per_pixel;
        return OF_STATUS_OK;
    } catch (...) {
        return translate_current_exception(/*runtime_is_io=*/true);
    }
}

OF_API of_status_t of_inspect_tiff(const char* path, of_tiff_info_t* out_info) {
    clear_last_error();
    if (path == nullptr || path[0] == '\0') {
        set_last_error("of_inspect_tiff: path must be a non-empty string");
        return OF_STATUS_INVALID_ARG;
    }
    if (out_info == nullptr) {
        set_last_error("of_inspect_tiff: out_info must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    try {
        const auto info = openfocus::native_cli::inspect_tiff(std::string(path));
        fill_c_tiff_info(info, out_info);
        return OF_STATUS_OK;
    } catch (...) {
        return translate_current_exception(/*runtime_is_io=*/true);
    }
}

OF_API of_status_t of_tiff_source_pages(
    const char* path,
    int32_t* out_pages,
    int32_t capacity,
    int32_t* out_count
) {
    clear_last_error();
    if (path == nullptr || path[0] == '\0') {
        set_last_error("of_tiff_source_pages: path must be a non-empty string");
        return OF_STATUS_INVALID_ARG;
    }
    if (out_count == nullptr) {
        set_last_error("of_tiff_source_pages: out_count must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    *out_count = 0;
    if (capacity < 0 || (capacity > 0 && out_pages == nullptr)) {
        set_last_error("of_tiff_source_pages: capacity must be >= 0 and match out_pages");
        return OF_STATUS_INVALID_ARG;
    }
    try {
        const std::vector<uint32_t> pages =
            openfocus::native_cli::tiff_source_page_indices(std::string(path));
        if (pages.empty()) {
            set_last_error("of_tiff_source_pages: TIFF contains no source pages");
            return OF_STATUS_UNSUPPORTED;
        }
        if (pages.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
            set_last_error("of_tiff_source_pages: page count exceeds int32 range");
            return OF_STATUS_UNSUPPORTED;
        }
        *out_count = static_cast<int32_t>(pages.size());
        if (out_pages == nullptr || capacity == 0) {
            return OF_STATUS_OK;
        }
        if (static_cast<size_t>(capacity) < pages.size()) {
            set_last_error("of_tiff_source_pages: capacity is smaller than the page count");
            return OF_STATUS_INVALID_ARG;
        }
        for (size_t i = 0; i < pages.size(); ++i) {
            if (pages[i] > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
                set_last_error("of_tiff_source_pages: page index exceeds int32 range");
                return OF_STATUS_UNSUPPORTED;
            }
            out_pages[i] = static_cast<int32_t>(pages[i]);
        }
        return OF_STATUS_OK;
    } catch (...) {
        return translate_current_exception(/*runtime_is_io=*/true);
    }
}

OF_API void of_image_buffer_destroy(of_image_buffer_t* image) {
    if (image == nullptr) {
        return;
    }
    delete[] image->data;
    delete image;
}

OF_API of_status_t of_image_buffer_write_tiff(
    const of_image_buffer_t* image,
    const char* output_path
) {
    clear_last_error();
    if (image == nullptr || image->data == nullptr) {
        set_last_error("of_image_buffer_write_tiff: image and image->data must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    if (output_path == nullptr || output_path[0] == '\0') {
        set_last_error("of_image_buffer_write_tiff: output_path must be a non-empty string");
        return OF_STATUS_INVALID_ARG;
    }
    if (image->width == 0u || image->height == 0u) {
        set_last_error("of_image_buffer_write_tiff: image width and height must be positive");
        return OF_STATUS_INVALID_ARG;
    }
    if (image->channels != 3u) {
        set_last_error("of_image_buffer_write_tiff: only 3-channel RGB buffers are supported");
        return OF_STATUS_UNSUPPORTED;
    }
    if (image->bits_per_sample != 8u && image->bits_per_sample != 16u) {
        set_last_error("of_image_buffer_write_tiff: only 8-bit and 16-bit buffers are supported");
        return OF_STATUS_UNSUPPORTED;
    }

    try {
        const uint64_t itemsize = static_cast<uint64_t>(image->bits_per_sample / 8u);
        const uint64_t row_bytes64 = static_cast<uint64_t>(image->width) * 3u * itemsize;
        if (row_bytes64 > std::numeric_limits<size_t>::max()) {
            throw std::bad_alloc();
        }
        const size_t row_bytes = static_cast<size_t>(row_bytes64);
        if (image->row_stride_bytes < row_bytes) {
            throw std::invalid_argument(
                "of_image_buffer_write_tiff: row_stride_bytes is smaller than one packed RGB row");
        }

        const std::string sw_tag = std::string("OpenFocus ") + OPENFOCUS_NATIVE_VERSION;
        openfocus::native_cli::write_rgb_tiff_atomic(
            std::string(output_path),
            image->data,
            image->width,
            image->height,
            static_cast<uint16_t>(image->bits_per_sample),
            sw_tag,
            image->row_stride_bytes);
        return OF_STATUS_OK;
    } catch (...) {
        return translate_current_exception(/*runtime_is_io=*/true);
    }
}

OF_API of_status_t of_fuse_options_init_defaults(of_fuse_options_t* opts) {
    clear_last_error();
    if (opts == nullptr) {
        set_last_error("of_fuse_options_init_defaults: opts must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    std::memset(opts, 0, sizeof(of_fuse_options_t));
    opts->struct_size = static_cast<uint32_t>(sizeof(of_fuse_options_t));
    opts->method = OF_METHOD_B;
    opts->radius = 8;
    opts->feather = 3;
    opts->smoothing = 4.0;
    opts->num_threads = 0;
    opts->flags = 0u;
    opts->align_mode = OF_ALIGN_NONE;
    opts->reserved_v11 = 0u;
    opts->reverse_order = 0;
    opts->base_frame_correct = 0;
    opts->sharpen_output = 0;
    opts->sharpen_strength = 100;
    return OF_STATUS_OK;
}

OF_API of_status_t of_fuse_tiff_stack(
    const char* const* paths,
    int num_frames,
    const of_fuse_options_t* opts,
    of_cancel_token_t* cancel,
    of_progress_fn progress,
    void* user_data,
    of_image_buffer_t** out_image
) {
    clear_last_error();
    if (out_image == nullptr) {
        set_last_error("of_fuse_tiff_stack: out_image must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    *out_image = nullptr;

    if (paths == nullptr) {
        set_last_error("of_fuse_tiff_stack: paths must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    if (num_frames < 2 || num_frames > 65536) {
        set_last_error("of_fuse_tiff_stack: num_frames must be between 2 and 65536");
        return OF_STATUS_INVALID_ARG;
    }

    try {
        const openfocus::session::FuseOptions effective =
            parse_c_fuse_options(opts, "of_fuse_tiff_stack");

        for (int i = 0; i < num_frames; ++i) {
            if (paths[i] == nullptr || paths[i][0] == '\0') {
                throw std::invalid_argument("of_fuse_tiff_stack: frame path must be a non-empty string");
            }
        }

        if (token_is_cancelled(cancel)) {
            throw CancelledError();
        }

        const size_t count = static_cast<size_t>(num_frames);
        std::vector<openfocus::TiffFrameSpec> specs;
        specs.reserve(count);

        uint32_t width = 0u;
        uint32_t height = 0u;
        uint16_t bps = 0u;

        for (int i = 0; i < num_frames; ++i) {
            if (token_is_cancelled(cancel)) {
                throw CancelledError();
            }
            const std::string frame_path(paths[i]);
            openfocus::native_cli::TiffImageInfo info;
            try {
                info = openfocus::native_cli::inspect_tiff(frame_path);
            } catch (const std::runtime_error& exc) {
                throw IoError(exc.what());
            }

            std::string reason;
            if (!openfocus::native_cli::is_streamable_tiff(info, &reason)) {
                throw UnsupportedError("Unsupported TIFF '" + frame_path + "': " + reason);
            }

            auto spec = openfocus::native_cli::make_tiff_frame_spec(info, /*swap_rb=*/false);
            const uint32_t frame_width = openfocus::native_cli::tiff_oriented_width(info);
            const uint32_t frame_height = openfocus::native_cli::tiff_oriented_height(info);
            if (i == 0) {
                width = frame_width;
                height = frame_height;
                bps = info.bits_per_sample;
            } else if (frame_width != width || frame_height != height || info.bits_per_sample != bps) {
                throw std::invalid_argument(
                    "Frame '" + frame_path + "' (" + std::to_string(frame_width) + "x"
                    + std::to_string(frame_height) + ", " + std::to_string(info.bits_per_sample)
                    + "-bit) does not match first frame (" + std::to_string(width) + "x"
                    + std::to_string(height) + ", " + std::to_string(bps) + "-bit)");
            }
            specs.push_back(std::move(spec));
            emit_progress(progress, i + 1, num_frames, "inspect", user_data);
            if (token_is_cancelled(cancel)) {
                throw CancelledError();
            }
        }

        const auto cancel_cb = [cancel]() -> bool { return token_is_cancelled(cancel); };
        const auto progress_cb = [progress, user_data](int cur, int tot, const char* stg) {
            emit_progress(progress, cur, tot, stg, user_data);
        };

        auto out = openfocus::session::fuse_tiff_stack_specs(
            specs, width, height, bps, effective, cancel_cb, progress_cb);

        std::unique_ptr<of_image_buffer_t> result(new of_image_buffer_t{});
        result->width = out.width;
        result->height = out.height;
        result->channels = 3u;
        result->bits_per_sample = out.bits_per_sample;
        result->row_stride_bytes = out.row_stride_bytes;
        result->data = out.data.release();
        *out_image = result.release();
        return OF_STATUS_OK;
    } catch (...) {
        *out_image = nullptr;
        return translate_current_exception(/*runtime_is_io=*/true);
    }
}

}  // extern "C"
