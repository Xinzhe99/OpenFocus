#include "canvas_engine_py.hpp"

#include "canvas_engine.hpp"

#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>

namespace openfocus {
namespace {

namespace nb = nanobind;

using ConstAnyCpuArray = nb::ndarray<nb::ro, nb::device::cpu>;
using MutableAnyCpuArray = nb::ndarray<nb::device::cpu>;
using OutBgraArray = nb::ndarray<uint8_t, nb::ndim<3>, nb::device::cpu>;

std::string to_lower_ascii(std::string s) {
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

canvas::PixelFormat parse_pixel_format(const std::string& name) {
    const std::string lower = to_lower_ascii(name);
    if (lower == "rgb") {
        return canvas::PixelFormat::RGB;
    }
    if (lower == "bgr") {
        return canvas::PixelFormat::BGR;
    }
    if (lower == "rgba") {
        return canvas::PixelFormat::RGBA;
    }
    if (lower == "bgra") {
        return canvas::PixelFormat::BGRA;
    }
    if (lower == "gray" || lower == "grey" || lower == "luma") {
        return canvas::PixelFormat::GRAY;
    }
    throw std::invalid_argument("Unsupported pixel_format: " + name);
}

canvas::InterpMode parse_interp_mode(const std::string& name) {
    const std::string lower = to_lower_ascii(name);
    if (lower == "auto") {
        return canvas::InterpMode::Auto;
    }
    if (lower == "nearest") {
        return canvas::InterpMode::Nearest;
    }
    if (lower == "bilinear") {
        return canvas::InterpMode::Bilinear;
    }
    throw std::invalid_argument("Unsupported interpolation mode: " + name);
}

canvas::WipeOrientation parse_wipe_orientation(const std::string& name) {
    const std::string lower = to_lower_ascii(name);
    if (lower == "vertical" || lower == "v") {
        return canvas::WipeOrientation::Vertical;
    }
    if (lower == "horizontal" || lower == "h") {
        return canvas::WipeOrientation::Horizontal;
    }
    throw std::invalid_argument("Unsupported wipe orientation: " + name);
}

canvas::WipePeekSide parse_wipe_peek(const std::string& name) {
    const std::string lower = to_lower_ascii(name);
    if (lower == "none" || lower.empty()) {
        return canvas::WipePeekSide::None;
    }
    if (lower == "a" || lower == "show_a") {
        return canvas::WipePeekSide::ShowA;
    }
    if (lower == "b" || lower == "show_b") {
        return canvas::WipePeekSide::ShowB;
    }
    throw std::invalid_argument("Unsupported wipe peek side: " + name);
}

canvas::BgraColor parse_bgra_tuple(const std::tuple<int, int, int, int>& t) {
    auto clamp_u8 = [](int v) -> uint8_t {
        return static_cast<uint8_t>(std::clamp(v, 0, 255));
    };
    return canvas::BgraColor{
        clamp_u8(std::get<0>(t)),
        clamp_u8(std::get<1>(t)),
        clamp_u8(std::get<2>(t)),
        clamp_u8(std::get<3>(t)),
    };
}

struct ImageBufferInfo {
    const void* data = nullptr;
    int32_t width = 0;
    int32_t height = 0;
    int32_t channels = 0;
    int64_t row_stride_elems = 0;
    bool is_u16 = false;
};

template <typename ArrayT>
ImageBufferInfo inspect_image_array(const ArrayT& arr, int32_t expected_channels) {
    const size_t ndim = arr.ndim();
    if (ndim != 2 && ndim != 3) {
        throw std::invalid_argument("Image array must be 2D (H, W) or 3D (H, W, C)");
    }
    const auto dt = arr.dtype();
    bool is_u16 = false;
    if (dt == nb::dtype<uint8_t>()) {
        is_u16 = false;
    } else if (dt == nb::dtype<uint16_t>()) {
        is_u16 = true;
    } else {
        throw std::invalid_argument("Image array must have dtype uint8 or uint16");
    }

    const int64_t h = static_cast<int64_t>(arr.shape(0));
    const int64_t w = static_cast<int64_t>(arr.shape(1));
    const int64_t c = (ndim == 3) ? static_cast<int64_t>(arr.shape(2)) : 1;
    if (expected_channels > 0 && c != expected_channels) {
        throw std::invalid_argument("Image channel count does not match pixel_format");
    }
    if (c != 1 && c != 3 && c != 4) {
        throw std::invalid_argument("Image must have 1, 3, or 4 channels");
    }
    if (h <= 0 || w <= 0) {
        throw std::invalid_argument("Image height and width must be positive");
    }

    int64_t row_stride = 0;
    if (ndim == 2) {
        if (w > 1 && arr.stride(1) != 1) {
            throw std::invalid_argument("2D image array must be contiguous along columns");
        }
        row_stride = (h > 1) ? static_cast<int64_t>(arr.stride(0)) : w;
    } else {
        if (c > 1 && arr.stride(2) != 1) {
            throw std::invalid_argument("3D image array must be contiguous along channels");
        }
        if (w > 1 && arr.stride(1) != c) {
            throw std::invalid_argument("3D image array must be pixel-contiguous along columns");
        }
        row_stride = (h > 1) ? static_cast<int64_t>(arr.stride(0)) : (w * c);
    }
    if (row_stride < w * c) {
        throw std::invalid_argument("Image array row stride must be >= width * channels");
    }

    ImageBufferInfo info{};
    info.data = arr.data();
    info.width = static_cast<int32_t>(w);
    info.height = static_cast<int32_t>(h);
    info.channels = static_cast<int32_t>(c);
    info.row_stride_elems = row_stride;
    info.is_u16 = is_u16;
    return info;
}

void inspect_out_bgra(
    const OutBgraArray& out_bgra,
    int32_t& vw,
    int32_t& vh,
    int64_t& out_stride_bytes
) {
    vh = static_cast<int32_t>(out_bgra.shape(0));
    vw = static_cast<int32_t>(out_bgra.shape(1));
    if (out_bgra.shape(2) != 4) {
        throw std::invalid_argument("out_bgra must have shape (vh, vw, 4)");
    }
    if (out_bgra.stride(2) != 1) {
        throw std::invalid_argument("out_bgra must be contiguous along channels");
    }
    if (vw > 1 && out_bgra.stride(1) != 4) {
        throw std::invalid_argument("out_bgra must be pixel-contiguous along columns");
    }
    out_stride_bytes = (vh > 1) ? static_cast<int64_t>(out_bgra.stride(0))
                                : (static_cast<int64_t>(vw) * 4);
    if (out_stride_bytes < static_cast<int64_t>(vw) * 4) {
        throw std::invalid_argument("out_bgra row stride must be >= vw * 4");
    }
}

canvas::DisplayPyramid build_pyramid_py(
    ConstAnyCpuArray image,
    const std::string& pixel_format,
    int32_t min_dim,
    int num_threads
) {
    const canvas::PixelFormat fmt = parse_pixel_format(pixel_format);
    const int32_t expected_ch = canvas::pixel_format_channels(fmt);
    const ImageBufferInfo info = inspect_image_array(image, expected_ch);

    nb::gil_scoped_release release;
    if (info.is_u16) {
        return canvas::DisplayPyramid::build_u16(
            static_cast<const uint16_t*>(info.data),
            info.width,
            info.height,
            info.row_stride_elems,
            fmt,
            min_dim,
            num_threads
        );
    }
    return canvas::DisplayPyramid::build_u8(
        static_cast<const uint8_t*>(info.data),
        info.width,
        info.height,
        info.row_stride_elems,
        fmt,
        min_dim,
        num_threads
    );
}

std::tuple<int32_t, int32_t> level_shape_py(const canvas::DisplayPyramid& self, int32_t level_idx) {
    const auto& lvl = self.level(level_idx);
    return {lvl.height, lvl.width};
}

nb::ndarray<nb::numpy, uint8_t, nb::ndim<3>> level_bgra_py(
    const canvas::DisplayPyramid& self,
    int32_t level_idx
) {
    const auto& lvl = self.level(level_idx);
    const size_t nbytes = lvl.bgra.size();
    uint8_t* heap_buf = new uint8_t[nbytes];
    if (nbytes > 0) {
        std::memcpy(heap_buf, lvl.bgra.data(), nbytes);
    }
    nb::capsule owner(heap_buf, [](void* p) noexcept { delete[] static_cast<uint8_t*>(p); });
    return nb::ndarray<nb::numpy, uint8_t, nb::ndim<3>>(
        heap_buf,
        {static_cast<size_t>(lvl.height), static_cast<size_t>(lvl.width), 4u},
        owner
    );
}

std::tuple<int32_t, int32_t, int32_t, int32_t> update_dirty_rect_py(
    canvas::DisplayPyramid& self,
    ConstAnyCpuArray source,
    int32_t x0,
    int32_t y0,
    int32_t x1,
    int32_t y1,
    const std::string& pixel_format,
    int num_threads
) {
    const canvas::PixelFormat fmt = parse_pixel_format(pixel_format);
    const int32_t expected_ch = canvas::pixel_format_channels(fmt);
    const ImageBufferInfo info = inspect_image_array(source, expected_ch);
    const canvas::DirtyRect rect{x0, y0, x1, y1};

    canvas::DirtyRect updated{};
    {
        nb::gil_scoped_release release;
        if (info.is_u16) {
            updated = canvas::update_dirty_rect_u16(
                self,
                static_cast<const uint16_t*>(info.data),
                info.width,
                info.height,
                info.row_stride_elems,
                fmt,
                rect,
                num_threads
            );
        } else {
            updated = canvas::update_dirty_rect_u8(
                self,
                static_cast<const uint8_t*>(info.data),
                info.width,
                info.height,
                info.row_stride_elems,
                fmt,
                rect,
                num_threads
            );
        }
    }
    return {updated.x0, updated.y0, updated.x1, updated.y1};
}

void render_viewport_bgra_py(
    const canvas::DisplayPyramid& pyr,
    OutBgraArray out_bgra,
    double src_x,
    double src_y,
    double zoom,
    const std::string& interp,
    const std::tuple<int, int, int, int>& bg_bgra,
    int num_threads
) {
    int32_t vw = 0;
    int32_t vh = 0;
    int64_t out_stride_bytes = 0;
    inspect_out_bgra(out_bgra, vw, vh, out_stride_bytes);

    canvas::ViewportSpec vp{};
    vp.src_x = src_x;
    vp.src_y = src_y;
    vp.zoom = zoom;
    vp.interp = parse_interp_mode(interp);
    vp.bg_color = parse_bgra_tuple(bg_bgra);

    uint8_t* dst = out_bgra.data();
    nb::gil_scoped_release release;
    canvas::render_viewport_bgra(pyr, dst, vw, vh, out_stride_bytes, vp, num_threads);
}

void render_wipe_viewport_bgra_py(
    const canvas::DisplayPyramid& pyr_a,
    const canvas::DisplayPyramid& pyr_b,
    OutBgraArray out_bgra,
    double src_x,
    double src_y,
    double zoom,
    double split_pos,
    const std::string& orientation,
    const std::string& peek,
    int32_t divider_thickness,
    const std::tuple<int, int, int, int>& divider_bgra,
    const std::string& interp,
    const std::tuple<int, int, int, int>& bg_bgra,
    int num_threads
) {
    int32_t vw = 0;
    int32_t vh = 0;
    int64_t out_stride_bytes = 0;
    inspect_out_bgra(out_bgra, vw, vh, out_stride_bytes);

    canvas::ViewportSpec vp{};
    vp.src_x = src_x;
    vp.src_y = src_y;
    vp.zoom = zoom;
    vp.interp = parse_interp_mode(interp);
    vp.bg_color = parse_bgra_tuple(bg_bgra);

    canvas::WipeSpec wipe{};
    wipe.split_pos = split_pos;
    wipe.orientation = parse_wipe_orientation(orientation);
    wipe.peek = parse_wipe_peek(peek);
    wipe.divider_thickness = divider_thickness;
    wipe.divider_color = parse_bgra_tuple(divider_bgra);

    uint8_t* dst = out_bgra.data();
    nb::gil_scoped_release release;
    canvas::render_wipe_viewport_bgra(pyr_a, pyr_b, dst, vw, vh, out_stride_bytes, vp, wipe, num_threads);
}

std::tuple<int32_t, int32_t, int32_t, int32_t> composite_brush_dab_py(
    MutableAnyCpuArray canvas_arr,
    ConstAnyCpuArray source_arr,
    double cx,
    double cy,
    double radius,
    double hardness,
    double opacity,
    std::optional<ConstAnyCpuArray> mask_opt,
    int32_t offset_x,
    int32_t offset_y,
    int num_threads
) {
    const ImageBufferInfo dst_info = inspect_image_array(canvas_arr, 0);
    const ImageBufferInfo src_info = inspect_image_array(source_arr, dst_info.channels);
    if (dst_info.is_u16 != src_info.is_u16) {
        throw std::invalid_argument("Brush dab canvas and source must have the same dtype");
    }
    if (dst_info.width != src_info.width || dst_info.height != src_info.height) {
        throw std::invalid_argument("Brush dab canvas and source must have the same height and width");
    }

    const void* mask_ptr = nullptr;
    canvas::MaskKind mask_kind = canvas::MaskKind::None;
    int64_t mask_row_stride = 0;
    if (mask_opt.has_value()) {
        const auto& m = *mask_opt;
        if (m.ndim() != 2) {
            throw std::invalid_argument("Brush dab mask must be 2D (H, W)");
        }
        if (static_cast<int32_t>(m.shape(0)) != dst_info.height ||
            static_cast<int32_t>(m.shape(1)) != dst_info.width) {
            throw std::invalid_argument("Brush dab mask shape must match canvas (H, W)");
        }
        if (dst_info.width > 1 && m.stride(1) != 1) {
            throw std::invalid_argument("Brush dab mask must be contiguous along columns");
        }
        mask_row_stride = (dst_info.height > 1) ? static_cast<int64_t>(m.stride(0))
                                                : static_cast<int64_t>(dst_info.width);
        const auto mdt = m.dtype();
        if (mdt == nb::dtype<float>()) {
            mask_kind = canvas::MaskKind::Float32;
        } else if (mdt == nb::dtype<uint8_t>()) {
            mask_kind = canvas::MaskKind::UInt8;
        } else if (mdt == nb::dtype<bool>()) {
            mask_kind = canvas::MaskKind::Bool8;
        } else {
            throw std::invalid_argument("Brush dab mask dtype must be float32, uint8, or bool");
        }
        mask_ptr = m.data();
    }

    void* dst_ptr = const_cast<void*>(dst_info.data);
    const void* src_ptr = src_info.data;

    canvas::DirtyRect dirty{};
    {
        nb::gil_scoped_release release;
        if (dst_info.is_u16) {
            dirty = canvas::composite_brush_dab_u16(
                static_cast<uint16_t*>(dst_ptr),
                static_cast<const uint16_t*>(src_ptr),
                dst_info.width,
                dst_info.height,
                dst_info.channels,
                dst_info.row_stride_elems,
                src_info.row_stride_elems,
                cx,
                cy,
                radius,
                hardness,
                opacity,
                mask_ptr,
                mask_kind,
                mask_row_stride,
                offset_x,
                offset_y,
                num_threads
            );
        } else {
            dirty = canvas::composite_brush_dab_u8(
                static_cast<uint8_t*>(dst_ptr),
                static_cast<const uint8_t*>(src_ptr),
                dst_info.width,
                dst_info.height,
                dst_info.channels,
                dst_info.row_stride_elems,
                src_info.row_stride_elems,
                cx,
                cy,
                radius,
                hardness,
                opacity,
                mask_ptr,
                mask_kind,
                mask_row_stride,
                offset_x,
                offset_y,
                num_threads
            );
        }
    }
    return {dirty.x0, dirty.y0, dirty.x1, dirty.y1};
}

}  // namespace

void register_canvas_engine(nb::module_& m) {
    nb::class_<canvas::DisplayPyramid>(m, "OfDisplayPyramid")
        .def_static(
            "from_array",
            &build_pyramid_py,
            nb::arg("image"),
            nb::arg("pixel_format") = "bgr",
            nb::arg("min_dim") = 256,
            nb::arg("num_threads") = 0
        )
        .def_prop_ro("width", &canvas::DisplayPyramid::width)
        .def_prop_ro("height", &canvas::DisplayPyramid::height)
        .def_prop_ro("num_levels", &canvas::DisplayPyramid::num_levels)
        .def_prop_ro("min_dim", &canvas::DisplayPyramid::min_dim)
        .def_prop_ro("memory_bytes", &canvas::DisplayPyramid::memory_bytes)
        .def("level_shape", &level_shape_py, nb::arg("level"))
        .def("level_bgra", &level_bgra_py, nb::arg("level"))
        .def("select_level", &canvas::DisplayPyramid::select_level, nb::arg("zoom"))
        .def(
            "update_dirty_rect",
            &update_dirty_rect_py,
            nb::arg("source"),
            nb::arg("x0"),
            nb::arg("y0"),
            nb::arg("x1"),
            nb::arg("y1"),
            nb::arg("pixel_format") = "bgr",
            nb::arg("num_threads") = 0
        )
        .def(
            "render_viewport_bgra",
            &render_viewport_bgra_py,
            nb::arg("out_bgra"),
            nb::arg("src_x") = 0.0,
            nb::arg("src_y") = 0.0,
            nb::arg("zoom") = 1.0,
            nb::arg("interp") = "auto",
            nb::arg("bg_bgra") = std::make_tuple(30, 30, 30, 255),
            nb::arg("num_threads") = 0
        );

    m.def(
        "of_canvas_render_viewport_bgra",
        &render_viewport_bgra_py,
        nb::arg("pyramid"),
        nb::arg("out_bgra"),
        nb::arg("src_x") = 0.0,
        nb::arg("src_y") = 0.0,
        nb::arg("zoom") = 1.0,
        nb::arg("interp") = "auto",
        nb::arg("bg_bgra") = std::make_tuple(30, 30, 30, 255),
        nb::arg("num_threads") = 0
    );

    m.def(
        "of_canvas_render_wipe_viewport_bgra",
        &render_wipe_viewport_bgra_py,
        nb::arg("pyr_a"),
        nb::arg("pyr_b"),
        nb::arg("out_bgra"),
        nb::arg("src_x") = 0.0,
        nb::arg("src_y") = 0.0,
        nb::arg("zoom") = 1.0,
        nb::arg("split_pos") = 0.5,
        nb::arg("orientation") = "vertical",
        nb::arg("peek") = "none",
        nb::arg("divider_thickness") = 0,
        nb::arg("divider_bgra") = std::make_tuple(255, 255, 255, 255),
        nb::arg("interp") = "auto",
        nb::arg("bg_bgra") = std::make_tuple(30, 30, 30, 255),
        nb::arg("num_threads") = 0
    );

    m.def(
        "of_canvas_composite_brush_dab",
        &composite_brush_dab_py,
        nb::arg("canvas"),
        nb::arg("source"),
        nb::arg("cx"),
        nb::arg("cy"),
        nb::arg("radius"),
        nb::arg("hardness") = 0.5,
        nb::arg("opacity") = 1.0,
        nb::arg("mask") = nb::none(),
        nb::arg("offset_x") = 0,
        nb::arg("offset_y") = 0,
        nb::arg("num_threads") = 0
    );
}

}  // namespace openfocus
