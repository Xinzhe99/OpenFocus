#include "openfocus_c_api.h"
#include "openfocus_c_api_internal.hpp"

#include "gpu_opencl_runtime.hpp"
#include "native_session.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

struct of_session_t {
    openfocus::session::NativeSession impl;
};

namespace {

using openfocus::c_api_detail::clear_last_error;
using openfocus::c_api_detail::fill_c_tiff_info;
using openfocus::c_api_detail::parse_c_fuse_options;
using openfocus::c_api_detail::parse_c_viewport_spec;
using openfocus::c_api_detail::parse_c_wipe_spec;
using openfocus::c_api_detail::set_last_error;
using openfocus::c_api_detail::translate_current_exception;

void copy_cstr_bounded(char* dst, size_t dst_size, const std::string& src) noexcept {
    if (dst == nullptr || dst_size == 0u) {
        return;
    }
    const size_t copy_len = std::min(src.size(), dst_size - 1u);
    if (copy_len > 0u) {
        std::memcpy(dst, src.data(), copy_len);
    }
    dst[copy_len] = '\0';
}

void fill_c_fuse_options(
    const openfocus::session::FuseOptions& opts,
    of_fuse_options_t* out_opts
) noexcept {
    std::memset(out_opts, 0, sizeof(of_fuse_options_t));
    out_opts->struct_size = static_cast<uint32_t>(sizeof(of_fuse_options_t));
    out_opts->method = opts.method;
    out_opts->radius = opts.radius;
    out_opts->feather = opts.feather;
    out_opts->smoothing = opts.smoothing;
    out_opts->num_threads = opts.num_threads;
    out_opts->flags = opts.flags;
    out_opts->align_mode = opts.align_mode;
    out_opts->reserved_v11 = 0u;
    out_opts->reverse_order = opts.reverse_order;
    out_opts->base_frame_correct = opts.base_frame_correct;
    out_opts->sharpen_output = opts.sharpen_output;
    out_opts->sharpen_strength = opts.sharpen_strength;
}

void fill_render_state(
    const openfocus::session::RenderSnapshot& snap,
    of_session_render_state_t* out_state
) noexcept {
    std::memset(out_state, 0, sizeof(of_session_render_state_t));
    out_state->struct_size = static_cast<uint32_t>(sizeof(of_session_render_state_t));
    out_state->state = static_cast<int32_t>(snap.state);
    out_state->current_frame = snap.current_frame;
    out_state->total_frames = snap.total_frames;
    copy_cstr_bounded(out_state->stage, sizeof(out_state->stage), snap.stage);
    copy_cstr_bounded(out_state->last_error, sizeof(out_state->last_error), snap.last_error);
    out_state->elapsed_ms = snap.elapsed_ms;
}

void fill_c_tone_settings(
    const openfocus::session::ToneSettings& tones,
    of_tone_settings_t* out_settings
) noexcept {
    std::memset(out_settings, 0, sizeof(of_tone_settings_t));
    out_settings->struct_size = static_cast<uint32_t>(sizeof(of_tone_settings_t));
    out_settings->exposure = tones.exposure;
    out_settings->contrast = tones.contrast;
    out_settings->highlights = tones.highlights;
    out_settings->shadows = tones.shadows;
    out_settings->saturation = tones.saturation;
    out_settings->temperature = tones.temperature;
    out_settings->sharpen = tones.sharpen;
}

openfocus::session::ToneSettings parse_c_tone_settings(
    const of_tone_settings_t* settings,
    const char* api_name
) {
    if (settings == nullptr) {
        throw std::invalid_argument(std::string(api_name) + ": settings must not be NULL");
    }
    if (settings->struct_size != static_cast<uint32_t>(sizeof(of_tone_settings_t))) {
        throw std::invalid_argument(std::string(api_name) + ": settings->struct_size must equal sizeof(of_tone_settings_t)");
    }
    openfocus::session::ToneSettings tones{};
    tones.exposure = settings->exposure;
    tones.contrast = settings->contrast;
    tones.highlights = settings->highlights;
    tones.shadows = settings->shadows;
    tones.saturation = settings->saturation;
    tones.temperature = settings->temperature;
    tones.sharpen = settings->sharpen;
    return tones;
}

}  // namespace

extern "C" {

OF_API of_session_t* of_session_create(void) {
    try {
        return new (std::nothrow) of_session_t();
    } catch (...) {
        return nullptr;
    }
}

OF_API void of_session_destroy(of_session_t* session) {
    delete session;
}

OF_API of_status_t of_session_set_stack_paths(
    of_session_t* session,
    const char* const* paths,
    int32_t count
) {
    clear_last_error();
    if (session == nullptr) {
        set_last_error("of_session_set_stack_paths: session must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    if (count < 0) {
        set_last_error("of_session_set_stack_paths: count must be >= 0");
        return OF_STATUS_INVALID_ARG;
    }
    if (count > 0 && paths == nullptr) {
        set_last_error("of_session_set_stack_paths: paths must not be NULL when count > 0");
        return OF_STATUS_INVALID_ARG;
    }
    try {
        std::vector<std::string> raw;
        raw.reserve(static_cast<size_t>(count));
        for (int32_t i = 0; i < count; ++i) {
            if (paths[i] == nullptr || paths[i][0] == '\0') {
                throw std::invalid_argument(
                    "of_session_set_stack_paths: path entries must be non-empty strings");
            }
            raw.emplace_back(paths[i]);
        }
        session->impl.set_stack_paths(raw);
        return OF_STATUS_OK;
    } catch (...) {
        return translate_current_exception(/*runtime_is_io=*/true);
    }
}

OF_API of_status_t of_session_set_stack_tiff_pages(
    of_session_t* session,
    const char* const* paths,
    const int32_t* pages,
    int32_t count
) {
    clear_last_error();
    if (session == nullptr) {
        set_last_error("of_session_set_stack_tiff_pages: session must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    if (count < 0) {
        set_last_error("of_session_set_stack_tiff_pages: count must be >= 0");
        return OF_STATUS_INVALID_ARG;
    }
    if (count > 0 && (paths == nullptr || pages == nullptr)) {
        set_last_error("of_session_set_stack_tiff_pages: paths and pages must not be NULL when count > 0");
        return OF_STATUS_INVALID_ARG;
    }
    try {
        std::vector<std::string> rawPaths;
        std::vector<int32_t> rawPages;
        rawPaths.reserve(static_cast<size_t>(count));
        rawPages.reserve(static_cast<size_t>(count));
        for (int32_t i = 0; i < count; ++i) {
            if (paths[i] == nullptr || paths[i][0] == '\0') {
                throw std::invalid_argument(
                    "of_session_set_stack_tiff_pages: path entries must be non-empty strings");
            }
            if (pages[i] < 0) {
                throw std::invalid_argument(
                    "of_session_set_stack_tiff_pages: page indices must be >= 0");
            }
            rawPaths.emplace_back(paths[i]);
            rawPages.push_back(pages[i]);
        }
        session->impl.set_stack_pages(rawPaths, rawPages);
        return OF_STATUS_OK;
    } catch (...) {
        return translate_current_exception(/*runtime_is_io=*/true);
    }
}

OF_API of_status_t of_session_set_stack_rgb(
    of_session_t* session,
    int32_t count,
    const uint8_t* const* frames,
    const uint64_t* frame_bytes,
    uint32_t width,
    uint32_t height,
    uint16_t bits_per_sample,
    const char* const* source_paths
) {
    clear_last_error();
    if (session == nullptr) {
        set_last_error("of_session_set_stack_rgb: session must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    if (count < 0) {
        set_last_error("of_session_set_stack_rgb: count must be >= 0");
        return OF_STATUS_INVALID_ARG;
    }
    if (count == 0) {
        try {
            session->impl.set_stack_paths({});
            return OF_STATUS_OK;
        } catch (...) {
            return translate_current_exception(/*runtime_is_io=*/true);
        }
    }
    if (frames == nullptr || frame_bytes == nullptr) {
        set_last_error("of_session_set_stack_rgb: frames and frame_bytes must not be NULL when count > 0");
        return OF_STATUS_INVALID_ARG;
    }
    if (width == 0u || height == 0u || width > 65536u || height > 65536u) {
        set_last_error("of_session_set_stack_rgb: dimensions must be in 1..65536");
        return OF_STATUS_INVALID_ARG;
    }
    if (bits_per_sample != 8u && bits_per_sample != 16u) {
        set_last_error("of_session_set_stack_rgb: bits_per_sample must be 8 or 16");
        return OF_STATUS_INVALID_ARG;
    }
    const uint64_t itemsize = static_cast<uint64_t>(bits_per_sample / 8u);
    const uint64_t expected_bytes = static_cast<uint64_t>(width) * static_cast<uint64_t>(height) * 3u * itemsize;
    if (expected_bytes > (uint64_t{2} << 30)) {
        set_last_error("of_session_set_stack_rgb: frame exceeds 2 GiB in-memory limit");
        return OF_STATUS_INVALID_ARG;
    }
    try {
        std::vector<std::string> paths;
        if (source_paths != nullptr) {
            paths.reserve(static_cast<size_t>(count));
            for (int32_t i = 0; i < count; ++i) {
                if (source_paths[i] == nullptr || source_paths[i][0] == '\0') {
                    set_last_error(
                        "of_session_set_stack_rgb: source path entries must be non-empty strings");
                    return OF_STATUS_INVALID_ARG;
                }
                paths.emplace_back(source_paths[i]);
            }
        }
        std::vector<std::shared_ptr<const std::vector<uint8_t>>> copied;
        copied.reserve(static_cast<size_t>(count));
        for (int32_t i = 0; i < count; ++i) {
            if (frames[i] == nullptr) {
                set_last_error("of_session_set_stack_rgb: frame pointers must not be NULL");
                return OF_STATUS_INVALID_ARG;
            }
            if (frame_bytes[i] != expected_bytes) {
                set_last_error(
                    "of_session_set_stack_rgb: frame byte size does not match width/height/bits");
                return OF_STATUS_INVALID_ARG;
            }
            auto payload = std::make_shared<std::vector<uint8_t>>(static_cast<size_t>(expected_bytes));
            std::memcpy(payload->data(), frames[i], static_cast<size_t>(expected_bytes));
            copied.push_back(std::move(payload));
        }
        session->impl.set_stack_rgb_frames(copied, width, height, bits_per_sample, paths);
        return OF_STATUS_OK;
    } catch (...) {
        return translate_current_exception(/*runtime_is_io=*/true);
    }
}

OF_API int32_t of_session_frame_count(const of_session_t* session) {
    if (session == nullptr) {
        return 0;
    }
    const size_t n = session->impl.frame_count();
    if (n > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        return std::numeric_limits<int32_t>::max();
    }
    return static_cast<int32_t>(n);
}

OF_API of_status_t of_session_frame_info(
    const of_session_t* session,
    int32_t frame_index,
    of_tiff_info_t* out_info
) {
    clear_last_error();
    if (session == nullptr) {
        set_last_error("of_session_frame_info: session must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    if (out_info == nullptr) {
        set_last_error("of_session_frame_info: out_info must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    if (frame_index < 0) {
        set_last_error("of_session_frame_info: frame_index must be >= 0");
        return OF_STATUS_INVALID_ARG;
    }
    try {
        const auto info = session->impl.frame_info(static_cast<size_t>(frame_index));
        fill_c_tiff_info(info, out_info);
        if (openfocus::tiff_orientation_swaps_dimensions(info.orientation)) {
            std::swap(out_info->width, out_info->height);
        }
        return OF_STATUS_OK;
    } catch (...) {
        return translate_current_exception(/*runtime_is_io=*/false);
    }
}

OF_API of_status_t of_session_start_render(
    of_session_t* session,
    const of_fuse_options_t* opts
) {
    clear_last_error();
    if (session == nullptr) {
        set_last_error("of_session_start_render: session must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    try {
        const openfocus::session::FuseOptions effective =
            parse_c_fuse_options(opts, "of_session_start_render");
        session->impl.start_render_async(effective);
        return OF_STATUS_OK;
    } catch (...) {
        return translate_current_exception(/*runtime_is_io=*/false);
    }
}

OF_API of_status_t of_session_get_render_state(
    const of_session_t* session,
    of_session_render_state_t* out_state
) {
    clear_last_error();
    if (session == nullptr) {
        set_last_error("of_session_get_render_state: session must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    if (out_state == nullptr) {
        set_last_error("of_session_get_render_state: out_state must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    try {
        const auto snap = session->impl.get_render_state();
        fill_render_state(snap, out_state);
        return OF_STATUS_OK;
    } catch (...) {
        return translate_current_exception(/*runtime_is_io=*/false);
    }
}

OF_API void of_session_cancel_render(of_session_t* session) {
    if (session != nullptr) {
        session->impl.cancel_render();
    }
}

OF_API of_status_t of_session_wait_render(
    of_session_t* session,
    int32_t timeout_ms,
    of_session_render_state_t* out_state
) {
    clear_last_error();
    if (session == nullptr) {
        set_last_error("of_session_wait_render: session must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    try {
        const auto snap = session->impl.wait_render(timeout_ms);
        if (out_state != nullptr) {
            fill_render_state(snap, out_state);
        }
        return OF_STATUS_OK;
    } catch (...) {
        return translate_current_exception(/*runtime_is_io=*/false);
    }
}

OF_API of_status_t of_session_render_output_viewport_bgra(
    of_session_t* session,
    uint8_t* out_bgra,
    int32_t vw,
    int32_t vh,
    int64_t out_stride_bytes,
    const of_viewport_spec_t* vp,
    int32_t num_threads
) {
    clear_last_error();
    if (session == nullptr) {
        set_last_error("of_session_render_output_viewport_bgra: session must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    if (num_threads < 0) {
        set_last_error("of_session_render_output_viewport_bgra: num_threads must be >= 0");
        return OF_STATUS_INVALID_ARG;
    }
    try {
        const openfocus::canvas::ViewportSpec cpp_vp = parse_c_viewport_spec(vp);
        session->impl.render_output_viewport_bgra(
            out_bgra, vw, vh, out_stride_bytes, cpp_vp, num_threads);
        return OF_STATUS_OK;
    } catch (...) {
        return translate_current_exception(/*runtime_is_io=*/false);
    }
}

OF_API of_status_t of_session_render_source_viewport_bgra(
    of_session_t* session,
    int32_t frame_index,
    uint8_t* out_bgra,
    int32_t vw,
    int32_t vh,
    int64_t out_stride_bytes,
    const of_viewport_spec_t* vp,
    int32_t num_threads
) {
    clear_last_error();
    if (session == nullptr) {
        set_last_error("of_session_render_source_viewport_bgra: session must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    if (frame_index < 0) {
        set_last_error("of_session_render_source_viewport_bgra: frame_index must be >= 0");
        return OF_STATUS_INVALID_ARG;
    }
    if (num_threads < 0) {
        set_last_error("of_session_render_source_viewport_bgra: num_threads must be >= 0");
        return OF_STATUS_INVALID_ARG;
    }
    try {
        const openfocus::canvas::ViewportSpec cpp_vp = parse_c_viewport_spec(vp);
        session->impl.render_source_viewport_bgra(
            static_cast<size_t>(frame_index),
            out_bgra, vw, vh, out_stride_bytes, cpp_vp, num_threads);
        return OF_STATUS_OK;
    } catch (...) {
        return translate_current_exception(/*runtime_is_io=*/true);
    }
}

OF_API of_status_t of_session_render_wipe_viewport_bgra(
    of_session_t* session,
    int32_t frame_index,
    uint8_t* out_bgra,
    int32_t vw,
    int32_t vh,
    int64_t out_stride_bytes,
    const of_viewport_spec_t* vp,
    const of_wipe_spec_t* wipe,
    int32_t num_threads
) {
    clear_last_error();
    if (session == nullptr) {
        set_last_error("of_session_render_wipe_viewport_bgra: session must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    if (frame_index < 0) {
        set_last_error("of_session_render_wipe_viewport_bgra: frame_index must be >= 0");
        return OF_STATUS_INVALID_ARG;
    }
    if (num_threads < 0) {
        set_last_error("of_session_render_wipe_viewport_bgra: num_threads must be >= 0");
        return OF_STATUS_INVALID_ARG;
    }
    try {
        const openfocus::canvas::ViewportSpec cpp_vp = parse_c_viewport_spec(vp);
        const openfocus::canvas::WipeSpec cpp_wipe = parse_c_wipe_spec(wipe);
        session->impl.render_wipe_viewport_bgra(
            static_cast<size_t>(frame_index),
            out_bgra, vw, vh, out_stride_bytes, cpp_vp, cpp_wipe, num_threads);
        return OF_STATUS_OK;
    } catch (...) {
        return translate_current_exception(/*runtime_is_io=*/true);
    }
}

OF_API of_status_t of_session_export_output_tiff(
    const of_session_t* session,
    const char* output_path
) {
    clear_last_error();
    if (session == nullptr) {
        set_last_error("of_session_export_output_tiff: session must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    if (output_path == nullptr || output_path[0] == '\0') {
        set_last_error("of_session_export_output_tiff: output_path must be a non-empty string");
        return OF_STATUS_INVALID_ARG;
    }
    try {
        session->impl.export_output_tiff(std::string(output_path));
        return OF_STATUS_OK;
    } catch (...) {
        return translate_current_exception(/*runtime_is_io=*/true);
    }
}

OF_API of_status_t of_session_export_output_png(
    const of_session_t* session,
    const char* output_path
) {
    clear_last_error();
    if (session == nullptr) {
        set_last_error("of_session_export_output_png: session must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    if (output_path == nullptr || output_path[0] == '\0') {
        set_last_error("of_session_export_output_png: output_path must be a non-empty string");
        return OF_STATUS_INVALID_ARG;
    }
    try {
        session->impl.export_output_png(std::string(output_path));
        return OF_STATUS_OK;
    } catch (...) {
        return translate_current_exception(/*runtime_is_io=*/true);
    }
}

OF_API of_status_t of_session_export_output_region_tiff(
    const of_session_t* session,
    int32_t x,
    int32_t y,
    int32_t width,
    int32_t height,
    const char* output_path
) {
    clear_last_error();
    if (session == nullptr) {
        set_last_error("of_session_export_output_region_tiff: session must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    if (output_path == nullptr || output_path[0] == '\0') {
        set_last_error("of_session_export_output_region_tiff: output_path must be a non-empty string");
        return OF_STATUS_INVALID_ARG;
    }
    try {
        session->impl.export_output_region_tiff(
            std::string(output_path), x, y, width, height);
        return OF_STATUS_OK;
    } catch (...) {
        return translate_current_exception(/*runtime_is_io=*/true);
    }
}

OF_API of_status_t of_session_set_output_calibration_um(
    of_session_t* session,
    double um_per_px
) {
    clear_last_error();
    if (session == nullptr) {
        set_last_error("of_session_set_output_calibration_um: session must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    if (!std::isfinite(um_per_px) || um_per_px < 0.0
            || (um_per_px > 0.0 && (um_per_px < 1e-4 || um_per_px > 1e3))) {
        set_last_error("of_session_set_output_calibration_um: um_per_px must be 0 or within 1e-4..1e3");
        return OF_STATUS_INVALID_ARG;
    }
    try {
        session->impl.set_output_calibration_um(um_per_px);
        return OF_STATUS_OK;
    } catch (...) {
        return translate_current_exception(/*runtime_is_io=*/false);
    }
}

OF_API of_status_t of_session_get_output_calibration_um(
    const of_session_t* session,
    double* out_um_per_px
) {
    clear_last_error();
    if (session == nullptr) {
        set_last_error("of_session_get_output_calibration_um: session must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    if (out_um_per_px == nullptr) {
        set_last_error("of_session_get_output_calibration_um: out_um_per_px must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    try {
        *out_um_per_px = session->impl.output_calibration_um();
        return OF_STATUS_OK;
    } catch (...) {
        return translate_current_exception(/*runtime_is_io=*/false);
    }
}

OF_API of_status_t of_session_export_output_region_png(
    const of_session_t* session,
    int32_t x,
    int32_t y,
    int32_t width,
    int32_t height,
    const char* output_path
) {
    clear_last_error();
    if (session == nullptr) {
        set_last_error("of_session_export_output_region_png: session must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    if (output_path == nullptr || output_path[0] == '\0') {
        set_last_error("of_session_export_output_region_png: output_path must be a non-empty string");
        return OF_STATUS_INVALID_ARG;
    }
    try {
        session->impl.export_output_region_png(
            std::string(output_path), x, y, width, height);
        return OF_STATUS_OK;
    } catch (...) {
        return translate_current_exception(/*runtime_is_io=*/true);
    }
}

OF_API of_status_t of_session_save_project(
    const of_session_t* session,
    const char* output_path
) {
    clear_last_error();
    if (session == nullptr) {
        set_last_error("of_session_save_project: session must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    if (output_path == nullptr || output_path[0] == '\0') {
        set_last_error("of_session_save_project: output_path must be a non-empty string");
        return OF_STATUS_INVALID_ARG;
    }
    try {
        session->impl.save_project(std::string(output_path));
        return OF_STATUS_OK;
    } catch (...) {
        return translate_current_exception(/*runtime_is_io=*/true);
    }
}

OF_API of_status_t of_session_load_project(
    of_session_t* session,
    const char* input_path
) {
    clear_last_error();
    if (session == nullptr) {
        set_last_error("of_session_load_project: session must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    if (input_path == nullptr || input_path[0] == '\0') {
        set_last_error("of_session_load_project: input_path must be a non-empty string");
        return OF_STATUS_INVALID_ARG;
    }
    try {
        session->impl.load_project(std::string(input_path));
        return OF_STATUS_OK;
    } catch (...) {
        return translate_current_exception(/*runtime_is_io=*/true);
    }
}

OF_API of_status_t of_session_get_options(
    const of_session_t* session,
    of_fuse_options_t* out_opts
) {
    clear_last_error();
    if (session == nullptr) {
        set_last_error("of_session_get_options: session must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    if (out_opts == nullptr) {
        set_last_error("of_session_get_options: out_opts must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    try {
        fill_c_fuse_options(session->impl.project_options(), out_opts);
        return OF_STATUS_OK;
    } catch (...) {
        return translate_current_exception(/*runtime_is_io=*/false);
    }
}

OF_API of_status_t of_session_set_depth_capture(
    of_session_t* session,
    int32_t enabled
) {
    clear_last_error();
    if (session == nullptr) {
        set_last_error("of_session_set_depth_capture: session must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    try {
        session->impl.set_depth_capture(enabled != 0);
        return OF_STATUS_OK;
    } catch (...) {
        return translate_current_exception(/*runtime_is_io=*/false);
    }
}

OF_API of_status_t of_session_get_depth_capture(
    const of_session_t* session,
    int32_t* out_enabled
) {
    clear_last_error();
    if (session == nullptr) {
        set_last_error("of_session_get_depth_capture: session must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    if (out_enabled == nullptr) {
        set_last_error("of_session_get_depth_capture: out_enabled must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    try {
        *out_enabled = session->impl.depth_capture() ? 1 : 0;
        return OF_STATUS_OK;
    } catch (...) {
        return translate_current_exception(/*runtime_is_io=*/false);
    }
}

OF_API of_status_t of_session_get_depth_info(
    const of_session_t* session,
    of_depth_info_t* out_info
) {
    clear_last_error();
    if (session == nullptr) {
        set_last_error("of_session_get_depth_info: session must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    if (out_info == nullptr) {
        set_last_error("of_session_get_depth_info: out_info must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    try {
        const openfocus::session::DepthInfo info = session->impl.depth_info();
        std::memset(out_info, 0, sizeof(of_depth_info_t));
        out_info->struct_size = static_cast<uint32_t>(sizeof(of_depth_info_t));
        out_info->available = info.available ? 1 : 0;
        out_info->width = static_cast<int32_t>(info.width);
        out_info->height = static_cast<int32_t>(info.height);
        out_info->frame_count = static_cast<int32_t>(info.frame_count);
        return OF_STATUS_OK;
    } catch (...) {
        return translate_current_exception(/*runtime_is_io=*/false);
    }
}

OF_API of_status_t of_session_copy_depth_normalized(
    const of_session_t* session,
    float* out_values,
    int64_t count
) {
    clear_last_error();
    if (session == nullptr) {
        set_last_error("of_session_copy_depth_normalized: session must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    if (out_values == nullptr) {
        set_last_error("of_session_copy_depth_normalized: out_values must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    if (count < 0) {
        set_last_error("of_session_copy_depth_normalized: count must be >= 0");
        return OF_STATUS_INVALID_ARG;
    }
    try {
        session->impl.copy_depth_normalized(out_values, count);
        return OF_STATUS_OK;
    } catch (...) {
        return translate_current_exception(/*runtime_is_io=*/false);
    }
}

OF_API of_status_t of_session_render_depth_bgra(
    const of_session_t* session,
    uint8_t* out_bgra,
    int64_t out_stride_bytes,
    int32_t num_threads
) {
    clear_last_error();
    if (session == nullptr) {
        set_last_error("of_session_render_depth_bgra: session must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    if (out_bgra == nullptr) {
        set_last_error("of_session_render_depth_bgra: out_bgra must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    if (out_stride_bytes < 0) {
        set_last_error("of_session_render_depth_bgra: out_stride_bytes must be >= 0");
        return OF_STATUS_INVALID_ARG;
    }
    if (num_threads < 0) {
        set_last_error("of_session_render_depth_bgra: num_threads must be >= 0");
        return OF_STATUS_INVALID_ARG;
    }
    try {
        session->impl.render_depth_bgra(out_bgra, out_stride_bytes, num_threads);
        return OF_STATUS_OK;
    } catch (...) {
        return translate_current_exception(/*runtime_is_io=*/false);
    }
}

OF_API of_status_t of_session_export_depth_png(
    const of_session_t* session,
    const char* output_path
) {
    clear_last_error();
    if (session == nullptr) {
        set_last_error("of_session_export_depth_png: session must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    if (output_path == nullptr || output_path[0] == '\0') {
        set_last_error("of_session_export_depth_png: output_path must be a non-empty string");
        return OF_STATUS_INVALID_ARG;
    }
    try {
        session->impl.export_depth_png(std::string(output_path));
        return OF_STATUS_OK;
    } catch (...) {
        return translate_current_exception(/*runtime_is_io=*/true);
    }
}

OF_API of_status_t of_tone_settings_init_defaults(
    of_tone_settings_t* out_settings
) {
    clear_last_error();
    if (out_settings == nullptr) {
        set_last_error("of_tone_settings_init_defaults: out_settings must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    std::memset(out_settings, 0, sizeof(of_tone_settings_t));
    out_settings->struct_size = static_cast<uint32_t>(sizeof(of_tone_settings_t));
    return OF_STATUS_OK;
}

OF_API of_status_t of_session_set_tone_settings(
    of_session_t* session,
    const of_tone_settings_t* settings
) {
    clear_last_error();
    if (session == nullptr) {
        set_last_error("of_session_set_tone_settings: session must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    try {
        session->impl.set_tone_settings(
            parse_c_tone_settings(settings, "of_session_set_tone_settings"));
        return OF_STATUS_OK;
    } catch (...) {
        return translate_current_exception(/*runtime_is_io=*/false);
    }
}

OF_API of_status_t of_session_get_tone_settings(
    const of_session_t* session,
    of_tone_settings_t* out_settings
) {
    clear_last_error();
    if (session == nullptr) {
        set_last_error("of_session_get_tone_settings: session must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    if (out_settings == nullptr) {
        set_last_error("of_session_get_tone_settings: out_settings must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    try {
        fill_c_tone_settings(session->impl.tone_settings(), out_settings);
        return OF_STATUS_OK;
    } catch (...) {
        return translate_current_exception(/*runtime_is_io=*/false);
    }
}

OF_API int of_gpu_opencl_available(void) {
    try {
        return openfocus::of_gpu_opencl_available() ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

OF_API uint32_t of_gpu_device_count(void) {
    try {
        const std::size_t n = openfocus::of_gpu_device_count();
        if (n > static_cast<std::size_t>(std::numeric_limits<uint32_t>::max())) {
            return std::numeric_limits<uint32_t>::max();
        }
        return static_cast<uint32_t>(n);
    } catch (...) {
        return 0u;
    }
}

OF_API of_status_t of_gpu_get_device_info(
    uint32_t index,
    of_gpu_device_info_t* out_info
) {
    clear_last_error();
    if (out_info == nullptr) {
        set_last_error("of_gpu_get_device_info: out_info must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    try {
        openfocus::gpu::OpenClDeviceInfo dev{};
        if (!openfocus::of_gpu_get_device_info(static_cast<std::size_t>(index), dev)) {
            set_last_error("of_gpu_get_device_info: device index out of range");
            return OF_STATUS_INVALID_ARG;
        }
        std::memset(out_info, 0, sizeof(of_gpu_device_info_t));
        out_info->struct_size = static_cast<uint32_t>(sizeof(of_gpu_device_info_t));
        out_info->compute_units = dev.compute_units;
        out_info->global_mem_bytes = dev.global_mem_bytes;
        out_info->max_alloc_bytes = dev.max_alloc_bytes;
        copy_cstr_bounded(out_info->platform, sizeof(out_info->platform), dev.platform_name);
        copy_cstr_bounded(out_info->name, sizeof(out_info->name), dev.device_name);
        copy_cstr_bounded(out_info->vendor, sizeof(out_info->vendor), dev.vendor);
        out_info->has_fp64 = dev.fp64_supported ? 1u : 0u;
        out_info->is_gpu = (dev.device_type == openfocus::gpu::DeviceType::GPU) ? 1u : 0u;
        out_info->unified_memory = dev.host_unified_memory ? 1u : 0u;
        return OF_STATUS_OK;
    } catch (...) {
        return translate_current_exception(/*runtime_is_io=*/false);
    }
}

}  // extern "C"
