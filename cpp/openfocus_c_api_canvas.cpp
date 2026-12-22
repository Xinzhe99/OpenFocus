#include "openfocus_c_api.h"
#include "openfocus_c_api_internal.hpp"

#include "canvas_engine.hpp"

#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>

struct of_display_pyramid_t {
    openfocus::canvas::DisplayPyramid pyr;
};

namespace {

using openfocus::c_api_detail::clear_last_error;
using openfocus::c_api_detail::set_last_error;
using openfocus::c_api_detail::translate_current_exception;
using openfocus::c_api_detail::UnsupportedError;

openfocus::canvas::PixelFormat parse_pixel_format(int32_t fmt) {
    switch (fmt) {
        case OF_PIXEL_FORMAT_RGB: return openfocus::canvas::PixelFormat::RGB;
        case OF_PIXEL_FORMAT_BGR: return openfocus::canvas::PixelFormat::BGR;
        case OF_PIXEL_FORMAT_RGBA: return openfocus::canvas::PixelFormat::RGBA;
        case OF_PIXEL_FORMAT_BGRA: return openfocus::canvas::PixelFormat::BGRA;
        case OF_PIXEL_FORMAT_GRAY: return openfocus::canvas::PixelFormat::GRAY;
        default:
            throw std::invalid_argument("invalid of_pixel_format_t value");
    }
}

openfocus::canvas::InterpMode parse_interp_mode(int32_t interp) {
    switch (interp) {
        case OF_INTERP_AUTO: return openfocus::canvas::InterpMode::Auto;
        case OF_INTERP_NEAREST: return openfocus::canvas::InterpMode::Nearest;
        case OF_INTERP_BILINEAR: return openfocus::canvas::InterpMode::Bilinear;
        default:
            throw std::invalid_argument("invalid of_interp_mode_t value");
    }
}

openfocus::canvas::WipeOrientation parse_wipe_orientation(int32_t orientation) {
    switch (orientation) {
        case OF_WIPE_VERTICAL: return openfocus::canvas::WipeOrientation::Vertical;
        case OF_WIPE_HORIZONTAL: return openfocus::canvas::WipeOrientation::Horizontal;
        default:
            throw std::invalid_argument("invalid of_wipe_orientation_t value");
    }
}

openfocus::canvas::WipePeekSide parse_wipe_peek(int32_t peek) {
    switch (peek) {
        case OF_WIPE_PEEK_NONE: return openfocus::canvas::WipePeekSide::None;
        case OF_WIPE_PEEK_SHOW_A: return openfocus::canvas::WipePeekSide::ShowA;
        case OF_WIPE_PEEK_SHOW_B: return openfocus::canvas::WipePeekSide::ShowB;
        default:
            throw std::invalid_argument("invalid of_wipe_peek_side_t value");
    }
}

openfocus::canvas::MaskKind parse_mask_kind(int32_t mask_kind) {
    switch (mask_kind) {
        case OF_MASK_NONE: return openfocus::canvas::MaskKind::None;
        case OF_MASK_FLOAT32: return openfocus::canvas::MaskKind::Float32;
        case OF_MASK_UINT8: return openfocus::canvas::MaskKind::UInt8;
        case OF_MASK_BOOL8: return openfocus::canvas::MaskKind::Bool8;
        default:
            throw std::invalid_argument("invalid of_mask_kind_t value");
    }
}

openfocus::canvas::BgraColor to_cpp_color(of_bgra_color_t c) noexcept {
    return openfocus::canvas::BgraColor{c.b, c.g, c.r, c.a};
}

openfocus::canvas::DirtyRect to_cpp_rect(of_dirty_rect_t r) noexcept {
    return openfocus::canvas::DirtyRect{r.x0, r.y0, r.x1, r.y1};
}

of_dirty_rect_t to_c_rect(openfocus::canvas::DirtyRect r) noexcept {
    of_dirty_rect_t out;
    out.x0 = r.x0;
    out.y0 = r.y0;
    out.x1 = r.x1;
    out.y1 = r.y1;
    return out;
}

}  // namespace

namespace openfocus {
namespace c_api_detail {

openfocus::canvas::ViewportSpec parse_c_viewport_spec(const of_viewport_spec_t* vp) {
    if (vp == nullptr) {
        throw std::invalid_argument("vp must not be NULL");
    }
    if (vp->struct_size != static_cast<uint32_t>(sizeof(of_viewport_spec_t))) {
        throw std::invalid_argument("invalid vp->struct_size");
    }
    if (vp->reserved != 0u) {
        throw UnsupportedError("unsupported non-zero vp->reserved field");
    }
    if (!std::isfinite(vp->src_x) || !std::isfinite(vp->src_y) || !std::isfinite(vp->zoom) || vp->zoom <= 0.0) {
        throw std::invalid_argument("viewport src_x/src_y must be finite and zoom must be > 0");
    }
    openfocus::canvas::ViewportSpec spec{};
    spec.src_x = vp->src_x;
    spec.src_y = vp->src_y;
    spec.zoom = vp->zoom;
    spec.interp = parse_interp_mode(vp->interp);
    spec.bg_color = to_cpp_color(vp->bg_color);
    return spec;
}

openfocus::canvas::WipeSpec parse_c_wipe_spec(const of_wipe_spec_t* wipe) {
    if (wipe == nullptr) {
        throw std::invalid_argument("wipe must not be NULL");
    }
    if (wipe->struct_size != static_cast<uint32_t>(sizeof(of_wipe_spec_t))) {
        throw std::invalid_argument("invalid wipe->struct_size");
    }
    if (wipe->reserved != 0u) {
        throw UnsupportedError("unsupported non-zero wipe->reserved field");
    }
    if (!std::isfinite(wipe->split_pos)) {
        throw std::invalid_argument("wipe split_pos must be finite");
    }
    if (wipe->divider_thickness < 0) {
        throw std::invalid_argument("wipe divider_thickness must be >= 0");
    }
    openfocus::canvas::WipeSpec spec{};
    spec.split_pos = wipe->split_pos;
    spec.orientation = parse_wipe_orientation(wipe->orientation);
    spec.peek = parse_wipe_peek(wipe->peek);
    spec.divider_thickness = wipe->divider_thickness;
    spec.divider_color = to_cpp_color(wipe->divider_color);
    return spec;
}

}  // namespace c_api_detail
}  // namespace openfocus

namespace {

using openfocus::c_api_detail::parse_c_viewport_spec;
using openfocus::c_api_detail::parse_c_wipe_spec;

int64_t resolve_packed_stride(int64_t stride, int32_t width, int32_t channels) {
    if (stride == 0) {
        return static_cast<int64_t>(width) * static_cast<int64_t>(channels);
    }
    return stride;
}

void validate_brush_dab_spec(const of_brush_dab_spec_t* dab, int32_t width, int32_t height) {
    if (dab == nullptr) {
        throw std::invalid_argument("dab must not be NULL");
    }
    if (dab->struct_size != static_cast<uint32_t>(sizeof(of_brush_dab_spec_t))) {
        throw std::invalid_argument("invalid dab->struct_size");
    }
    if (dab->reserved != 0u) {
        throw UnsupportedError("unsupported non-zero dab->reserved field");
    }
    if (dab->num_threads < 0) {
        throw std::invalid_argument("dab->num_threads must be >= 0");
    }
    if (width <= 0 || height <= 0) {
        throw std::invalid_argument("brush dab width and height must be positive");
    }
    const openfocus::canvas::MaskKind mk = parse_mask_kind(dab->mask_kind);
    if (mk != openfocus::canvas::MaskKind::None && dab->mask_data == nullptr) {
        throw std::invalid_argument("dab->mask_data must not be NULL when mask_kind != OF_MASK_NONE");
    }
}

}  // namespace

extern "C" {

OF_API of_status_t of_canvas_pyramid_create_u8(
    const uint8_t* src,
    int32_t width,
    int32_t height,
    int64_t row_stride_bytes,
    int32_t format,
    int32_t min_dim,
    int32_t num_threads,
    of_display_pyramid_t** out_pyramid
) {
    clear_last_error();
    if (out_pyramid == nullptr) {
        set_last_error("of_canvas_pyramid_create_u8: out_pyramid must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    *out_pyramid = nullptr;
    if (num_threads < 0) {
        set_last_error("of_canvas_pyramid_create_u8: num_threads must be >= 0");
        return OF_STATUS_INVALID_ARG;
    }
    try {
        const openfocus::canvas::PixelFormat fmt = parse_pixel_format(format);
        const int32_t channels = openfocus::canvas::pixel_format_channels(fmt);
        const int64_t stride = resolve_packed_stride(row_stride_bytes, width, channels);
        const int32_t eff_min_dim = (min_dim == 0) ? 256 : min_dim;
        auto handle = std::make_unique<of_display_pyramid_t>();
        handle->pyr = openfocus::canvas::DisplayPyramid::build_u8(
            src, width, height, stride, fmt, eff_min_dim, num_threads);
        *out_pyramid = handle.release();
        return OF_STATUS_OK;
    } catch (...) {
        *out_pyramid = nullptr;
        return translate_current_exception(/*runtime_is_io=*/false);
    }
}

OF_API of_status_t of_canvas_pyramid_create_u16(
    const uint16_t* src,
    int32_t width,
    int32_t height,
    int64_t row_stride_elems,
    int32_t format,
    int32_t min_dim,
    int32_t num_threads,
    of_display_pyramid_t** out_pyramid
) {
    clear_last_error();
    if (out_pyramid == nullptr) {
        set_last_error("of_canvas_pyramid_create_u16: out_pyramid must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    *out_pyramid = nullptr;
    if (num_threads < 0) {
        set_last_error("of_canvas_pyramid_create_u16: num_threads must be >= 0");
        return OF_STATUS_INVALID_ARG;
    }
    try {
        const openfocus::canvas::PixelFormat fmt = parse_pixel_format(format);
        const int32_t channels = openfocus::canvas::pixel_format_channels(fmt);
        const int64_t stride = resolve_packed_stride(row_stride_elems, width, channels);
        const int32_t eff_min_dim = (min_dim == 0) ? 256 : min_dim;
        auto handle = std::make_unique<of_display_pyramid_t>();
        handle->pyr = openfocus::canvas::DisplayPyramid::build_u16(
            src, width, height, stride, fmt, eff_min_dim, num_threads);
        *out_pyramid = handle.release();
        return OF_STATUS_OK;
    } catch (...) {
        *out_pyramid = nullptr;
        return translate_current_exception(/*runtime_is_io=*/false);
    }
}

OF_API void of_canvas_pyramid_destroy(of_display_pyramid_t* pyramid) {
    delete pyramid;
}

OF_API size_t of_canvas_pyramid_memory_bytes(const of_display_pyramid_t* pyramid) {
    if (pyramid == nullptr) {
        return 0u;
    }
    return pyramid->pyr.memory_bytes();
}

OF_API of_status_t of_canvas_pyramid_dimensions(
    const of_display_pyramid_t* pyramid,
    int32_t* out_width,
    int32_t* out_height,
    int32_t* out_num_levels
) {
    clear_last_error();
    if (pyramid == nullptr) {
        set_last_error("of_canvas_pyramid_dimensions: pyramid must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    if (out_width != nullptr) {
        *out_width = pyramid->pyr.width();
    }
    if (out_height != nullptr) {
        *out_height = pyramid->pyr.height();
    }
    if (out_num_levels != nullptr) {
        *out_num_levels = pyramid->pyr.num_levels();
    }
    return OF_STATUS_OK;
}

OF_API of_status_t of_canvas_render_viewport_bgra(
    const of_display_pyramid_t* pyramid,
    uint8_t* out_bgra,
    int32_t vw,
    int32_t vh,
    int64_t out_stride_bytes,
    const of_viewport_spec_t* vp,
    int32_t num_threads
) {
    clear_last_error();
    if (pyramid == nullptr) {
        set_last_error("of_canvas_render_viewport_bgra: pyramid must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    if (num_threads < 0) {
        set_last_error("of_canvas_render_viewport_bgra: num_threads must be >= 0");
        return OF_STATUS_INVALID_ARG;
    }
    try {
        const openfocus::canvas::ViewportSpec cpp_vp = parse_c_viewport_spec(vp);
        openfocus::canvas::render_viewport_bgra(
            pyramid->pyr, out_bgra, vw, vh, out_stride_bytes, cpp_vp, num_threads);
        return OF_STATUS_OK;
    } catch (...) {
        return translate_current_exception(/*runtime_is_io=*/false);
    }
}

OF_API of_status_t of_canvas_render_wipe_viewport_bgra(
    const of_display_pyramid_t* pyr_a,
    const of_display_pyramid_t* pyr_b,
    uint8_t* out_bgra,
    int32_t vw,
    int32_t vh,
    int64_t out_stride_bytes,
    const of_viewport_spec_t* vp,
    const of_wipe_spec_t* wipe,
    int32_t num_threads
) {
    clear_last_error();
    if (pyr_a == nullptr || pyr_b == nullptr) {
        set_last_error("of_canvas_render_wipe_viewport_bgra: pyr_a and pyr_b must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    if (num_threads < 0) {
        set_last_error("of_canvas_render_wipe_viewport_bgra: num_threads must be >= 0");
        return OF_STATUS_INVALID_ARG;
    }
    try {
        const openfocus::canvas::ViewportSpec cpp_vp = parse_c_viewport_spec(vp);
        const openfocus::canvas::WipeSpec cpp_wipe = parse_c_wipe_spec(wipe);
        openfocus::canvas::render_wipe_viewport_bgra(
            pyr_a->pyr, pyr_b->pyr, out_bgra, vw, vh, out_stride_bytes,
            cpp_vp, cpp_wipe, num_threads);
        return OF_STATUS_OK;
    } catch (...) {
        return translate_current_exception(/*runtime_is_io=*/false);
    }
}

OF_API of_status_t of_canvas_update_dirty_rect_u8(
    of_display_pyramid_t* pyramid,
    const uint8_t* src,
    int32_t width,
    int32_t height,
    int64_t row_stride_bytes,
    int32_t format,
    of_dirty_rect_t rect,
    int32_t num_threads,
    of_dirty_rect_t* out_updated_rect
) {
    clear_last_error();
    if (pyramid == nullptr) {
        set_last_error("of_canvas_update_dirty_rect_u8: pyramid must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    if (num_threads < 0) {
        set_last_error("of_canvas_update_dirty_rect_u8: num_threads must be >= 0");
        return OF_STATUS_INVALID_ARG;
    }
    try {
        const openfocus::canvas::PixelFormat fmt = parse_pixel_format(format);
        const int32_t channels = openfocus::canvas::pixel_format_channels(fmt);
        const int64_t stride = resolve_packed_stride(row_stride_bytes, width, channels);
        const openfocus::canvas::DirtyRect updated = openfocus::canvas::update_dirty_rect_u8(
            pyramid->pyr, src, width, height, stride, fmt, to_cpp_rect(rect), num_threads);
        if (out_updated_rect != nullptr) {
            *out_updated_rect = to_c_rect(updated);
        }
        return OF_STATUS_OK;
    } catch (...) {
        return translate_current_exception(/*runtime_is_io=*/false);
    }
}

OF_API of_status_t of_canvas_update_dirty_rect_u16(
    of_display_pyramid_t* pyramid,
    const uint16_t* src,
    int32_t width,
    int32_t height,
    int64_t row_stride_elems,
    int32_t format,
    of_dirty_rect_t rect,
    int32_t num_threads,
    of_dirty_rect_t* out_updated_rect
) {
    clear_last_error();
    if (pyramid == nullptr) {
        set_last_error("of_canvas_update_dirty_rect_u16: pyramid must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    if (num_threads < 0) {
        set_last_error("of_canvas_update_dirty_rect_u16: num_threads must be >= 0");
        return OF_STATUS_INVALID_ARG;
    }
    try {
        const openfocus::canvas::PixelFormat fmt = parse_pixel_format(format);
        const int32_t channels = openfocus::canvas::pixel_format_channels(fmt);
        const int64_t stride = resolve_packed_stride(row_stride_elems, width, channels);
        const openfocus::canvas::DirtyRect updated = openfocus::canvas::update_dirty_rect_u16(
            pyramid->pyr, src, width, height, stride, fmt, to_cpp_rect(rect), num_threads);
        if (out_updated_rect != nullptr) {
            *out_updated_rect = to_c_rect(updated);
        }
        return OF_STATUS_OK;
    } catch (...) {
        return translate_current_exception(/*runtime_is_io=*/false);
    }
}

OF_API of_status_t of_canvas_composite_brush_dab_u8(
    uint8_t* canvas,
    const uint8_t* source,
    int32_t width,
    int32_t height,
    int32_t channels,
    int64_t canvas_row_stride_elems,
    int64_t source_row_stride_elems,
    const of_brush_dab_spec_t* dab,
    of_dirty_rect_t* out_dirty_rect
) {
    clear_last_error();
    try {
        validate_brush_dab_spec(dab, width, height);
        const openfocus::canvas::MaskKind mk = parse_mask_kind(dab->mask_kind);
        const int64_t c_stride = resolve_packed_stride(canvas_row_stride_elems, width, channels);
        const int64_t s_stride = resolve_packed_stride(source_row_stride_elems, width, channels);
        const int64_t m_stride = (mk != openfocus::canvas::MaskKind::None && dab->mask_row_stride_elems == 0)
            ? static_cast<int64_t>(width)
            : dab->mask_row_stride_elems;
        const openfocus::canvas::DirtyRect dirty = openfocus::canvas::composite_brush_dab_u8(
            canvas, source, width, height, channels, c_stride, s_stride,
            dab->cx, dab->cy, dab->radius, dab->hardness, dab->opacity,
            dab->mask_data, mk, m_stride, dab->offset_x, dab->offset_y, dab->num_threads);
        if (out_dirty_rect != nullptr) {
            *out_dirty_rect = to_c_rect(dirty);
        }
        return OF_STATUS_OK;
    } catch (...) {
        return translate_current_exception(/*runtime_is_io=*/false);
    }
}

OF_API of_status_t of_canvas_composite_brush_dab_u16(
    uint16_t* canvas,
    const uint16_t* source,
    int32_t width,
    int32_t height,
    int32_t channels,
    int64_t canvas_row_stride_elems,
    int64_t source_row_stride_elems,
    const of_brush_dab_spec_t* dab,
    of_dirty_rect_t* out_dirty_rect
) {
    clear_last_error();
    try {
        validate_brush_dab_spec(dab, width, height);
        const openfocus::canvas::MaskKind mk = parse_mask_kind(dab->mask_kind);
        const int64_t c_stride = resolve_packed_stride(canvas_row_stride_elems, width, channels);
        const int64_t s_stride = resolve_packed_stride(source_row_stride_elems, width, channels);
        const int64_t m_stride = (mk != openfocus::canvas::MaskKind::None && dab->mask_row_stride_elems == 0)
            ? static_cast<int64_t>(width)
            : dab->mask_row_stride_elems;
        const openfocus::canvas::DirtyRect dirty = openfocus::canvas::composite_brush_dab_u16(
            canvas, source, width, height, channels, c_stride, s_stride,
            dab->cx, dab->cy, dab->radius, dab->hardness, dab->opacity,
            dab->mask_data, mk, m_stride, dab->offset_x, dab->offset_y, dab->num_threads);
        if (out_dirty_rect != nullptr) {
            *out_dirty_rect = to_c_rect(dirty);
        }
        return OF_STATUS_OK;
    } catch (...) {
        return translate_current_exception(/*runtime_is_io=*/false);
    }
}

}  // extern "C"
