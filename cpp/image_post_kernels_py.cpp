#include "image_post_kernels_py.hpp"

#include "image_post_kernels.hpp"

#include <nanobind/ndarray.h>
#include <nanobind/stl/list.h>
#include <nanobind/stl/optional.h>

#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace openfocus {
namespace {

namespace nb = nanobind;

using ConstCpuArray = nb::ndarray<nb::ro, nb::device::cpu>;
using AnyCpuArray = nb::ndarray<nb::device::cpu>;

static_assert(sizeof(bool) == 1, "bool must be 1 byte for NumPy mask compatibility");

template <typename NDArray>
bool is_c_contiguous(const NDArray& arr) {
    for (size_t i = 0; i < arr.ndim(); ++i) {
        if (arr.shape(i) == 0) {
            return true;
        }
    }
    int64_t expected = 1;
    for (int i = static_cast<int>(arr.ndim()) - 1; i >= 0; --i) {
        const int64_t dim = static_cast<int64_t>(arr.shape(i));
        if (dim == 1) {
            continue;
        }
        if (static_cast<int64_t>(arr.stride(i)) != expected) {
            return false;
        }
        expected *= dim;
    }
    return true;
}

int32_t detect_elem_kind(const nb::dlpack::dtype& dt) {
    if (dt == nb::dtype<uint8_t>()) {
        return IMAGE_POST_U8;
    }
    if (dt == nb::dtype<uint16_t>()) {
        return IMAGE_POST_U16;
    }
    if (dt == nb::dtype<float>()) {
        return IMAGE_POST_F32;
    }
    throw std::invalid_argument("Unsupported dtype (expected uint8, uint16, or float32)");
}

template <typename NDArray>
void inspect_image_c_contig(
    const NDArray& arr,
    const char* name,
    int32_t* out_h,
    int32_t* out_w,
    int32_t* out_c
) {
    if (arr.ndim() != 2 && arr.ndim() != 3) {
        throw std::invalid_argument(std::string(name) + " must be 2-D or 3-D");
    }
    if (!is_c_contiguous(arr)) {
        throw std::invalid_argument(std::string(name) + " must be C-contiguous");
    }
    const int64_t h = static_cast<int64_t>(arr.shape(0));
    const int64_t w = static_cast<int64_t>(arr.shape(1));
    const int64_t c = (arr.ndim() == 3) ? static_cast<int64_t>(arr.shape(2)) : 1;
    if (h > std::numeric_limits<int32_t>::max() || w > std::numeric_limits<int32_t>::max()) {
        throw std::invalid_argument(std::string(name) + " dimensions exceed int32 range");
    }
    if (c != 1 && c != 3 && c != 4) {
        throw std::invalid_argument(std::string(name) + " must have 1, 3, or 4 channels");
    }
    *out_h = static_cast<int32_t>(h);
    *out_w = static_cast<int32_t>(w);
    *out_c = static_cast<int32_t>(c);
}

int32_t of_apply_flat_field_py(
    ConstCpuArray src,
    AnyCpuArray dst,
    ConstCpuArray gain,
    double float_max_clamp,
    int num_threads
) {
    if (src.dtype() != dst.dtype()) {
        throw std::invalid_argument("src and dst dtypes must match");
    }
    const int32_t elem_kind = detect_elem_kind(src.dtype());
    if (gain.dtype() != nb::dtype<float>()) {
        throw std::invalid_argument("gain must be float32");
    }

    int32_t sh = 0, sw = 0, sc = 0;
    int32_t dh = 0, dw = 0, dc = 0;
    int32_t gh = 0, gw = 0, gc = 0;
    inspect_image_c_contig(src, "src", &sh, &sw, &sc);
    inspect_image_c_contig(dst, "dst", &dh, &dw, &dc);
    inspect_image_c_contig(gain, "gain", &gh, &gw, &gc);

    if (sh != dh || sw != dw || sc != dc) {
        throw std::invalid_argument("src and dst shapes must match");
    }
    if (sh != gh || sw != gw) {
        throw std::invalid_argument("gain spatial shape must match src");
    }
    if (sc == 3 && gc == 4) {
        throw std::invalid_argument("3-channel src is incompatible with 4-channel gain");
    }

    const void* src_ptr = src.data();
    void* dst_ptr = dst.data();
    const auto* gain_ptr = static_cast<const float*>(gain.data());
    nb::gil_scoped_release release;
    return of_apply_flat_field(
        src_ptr,
        dst_ptr,
        gain_ptr,
        sh,
        sw,
        sc,
        gc,
        elem_kind,
        static_cast<float>(float_max_clamp),
        num_threads > 0 ? num_threads : 0
    );
}

int32_t of_colormap_colorize_py(
    ConstCpuArray index01,
    ConstCpuArray lut_bgr,
    AnyCpuArray out_bgr,
    bool invert,
    double gamma,
    int num_threads
) {
    if (index01.ndim() != 2 || index01.dtype() != nb::dtype<float>() || !is_c_contiguous(index01)) {
        throw std::invalid_argument("index01 must be a C-contiguous float32 (H, W) array");
    }
    if (lut_bgr.ndim() != 2 || lut_bgr.dtype() != nb::dtype<uint8_t>() || !is_c_contiguous(lut_bgr)
        || lut_bgr.shape(0) != 256 || lut_bgr.shape(1) != 3) {
        throw std::invalid_argument("lut_bgr must be a C-contiguous uint8 (256, 3) array");
    }
    const int64_t h = static_cast<int64_t>(index01.shape(0));
    const int64_t w = static_cast<int64_t>(index01.shape(1));
    if (h > std::numeric_limits<int32_t>::max() || w > std::numeric_limits<int32_t>::max()) {
        throw std::invalid_argument("index01 dimensions exceed int32 range");
    }
    if (out_bgr.ndim() != 3 || out_bgr.dtype() != nb::dtype<uint8_t>() || !is_c_contiguous(out_bgr)
        || static_cast<int64_t>(out_bgr.shape(0)) != h
        || static_cast<int64_t>(out_bgr.shape(1)) != w
        || out_bgr.shape(2) != 3) {
        throw std::invalid_argument("out_bgr must be a C-contiguous uint8 (H, W, 3) array");
    }

    const auto* idx_ptr = static_cast<const float*>(index01.data());
    const auto* lut_ptr = static_cast<const uint8_t*>(lut_bgr.data());
    auto* out_ptr = static_cast<uint8_t*>(out_bgr.data());
    nb::gil_scoped_release release;
    return of_colormap_colorize(
        idx_ptr,
        lut_ptr,
        out_ptr,
        static_cast<int32_t>(h),
        static_cast<int32_t>(w),
        invert,
        static_cast<float>(gamma),
        num_threads > 0 ? num_threads : 0
    );
}

int32_t of_depth_estimate_indices_py(
    ConstCpuArray index,
    AnyCpuArray out,
    int count,
    std::optional<ConstCpuArray> valid_mask,
    int num_threads
) {
    if (count < 2 || count > 65535) {
        throw std::invalid_argument("count must be in [2, 65535]");
    }
    if (index.ndim() != 2 || index.dtype() != nb::dtype<float>() || !is_c_contiguous(index)) {
        throw std::invalid_argument("index must be a C-contiguous float32 (H, W) array");
    }
    const int64_t h = static_cast<int64_t>(index.shape(0));
    const int64_t w = static_cast<int64_t>(index.shape(1));
    if (h > std::numeric_limits<int32_t>::max() || w > std::numeric_limits<int32_t>::max()) {
        throw std::invalid_argument("index dimensions exceed int32 range");
    }
    if (out.ndim() != 2 || out.dtype() != nb::dtype<uint16_t>() || !is_c_contiguous(out)
        || static_cast<int64_t>(out.shape(0)) != h
        || static_cast<int64_t>(out.shape(1)) != w) {
        throw std::invalid_argument("out must be a C-contiguous uint16 (H, W) array matching index");
    }

    const uint8_t* mask_ptr = nullptr;
    if (valid_mask.has_value()) {
        const auto& m = *valid_mask;
        const auto mdt = m.dtype();
        if (m.ndim() != 2 || !is_c_contiguous(m)
            || (mdt != nb::dtype<bool>() && mdt != nb::dtype<uint8_t>())
            || static_cast<int64_t>(m.shape(0)) != h
            || static_cast<int64_t>(m.shape(1)) != w) {
            throw std::invalid_argument("valid_mask must be a C-contiguous bool/uint8 (H, W) array matching index");
        }
        mask_ptr = static_cast<const uint8_t*>(m.data());
    }

    const auto* idx_ptr = static_cast<const float*>(index.data());
    auto* out_ptr = static_cast<uint16_t*>(out.data());
    nb::gil_scoped_release release;
    return of_depth_estimate_indices(
        idx_ptr,
        mask_ptr,
        out_ptr,
        static_cast<int32_t>(h),
        static_cast<int32_t>(w),
        static_cast<int32_t>(count),
        num_threads > 0 ? num_threads : 0
    );
}

int32_t of_depth_render_indices_py(
    ConstCpuArray indices,
    nb::list frames,
    AnyCpuArray out,
    int32_t row_start,
    int32_t row_stop
) {
    if (indices.ndim() != 2 || indices.dtype() != nb::dtype<uint16_t>()) {
        throw std::invalid_argument("indices must be a 2-D uint16 array");
    }
    const int64_t h = static_cast<int64_t>(indices.shape(0));
    const int64_t w = static_cast<int64_t>(indices.shape(1));
    if (h > std::numeric_limits<int32_t>::max() || w > std::numeric_limits<int32_t>::max()) {
        throw std::invalid_argument("indices dimensions exceed int32 range");
    }
    const int64_t count = static_cast<int64_t>(frames.size());
    if (count < 2 || count > 65535) {
        throw std::invalid_argument("frames count must be in [2, 65535]");
    }
    std::vector<openfocus::DepthRenderFrameView> views;
    views.reserve(static_cast<size_t>(count));
    int32_t channels = 0;
    int32_t frame_ndim = -1;
    bool any_u16 = false;
    for (nb::handle item : frames) {
        ConstCpuArray frame = nb::cast<ConstCpuArray>(item);
        if (frame.ndim() != 2 && frame.ndim() != 3) {
            throw std::invalid_argument("frame must be 2-D or 3-D");
        }
        const int32_t nd = static_cast<int32_t>(frame.ndim());
        if (frame_ndim < 0) {
            frame_ndim = nd;
        } else if (nd != frame_ndim) {
            throw std::invalid_argument("frames must have matching shapes");
        }
        if (static_cast<int64_t>(frame.shape(0)) != h
            || static_cast<int64_t>(frame.shape(1)) != w) {
            throw std::invalid_argument("frame dimensions must match indices");
        }
        const int64_t ch = (nd == 3) ? static_cast<int64_t>(frame.shape(2)) : 1;
        if (ch <= 0 || ch > std::numeric_limits<int32_t>::max()) {
            throw std::invalid_argument("frame channels exceed int32 range");
        }
        if (channels == 0) {
            channels = static_cast<int32_t>(ch);
        } else if (static_cast<int64_t>(channels) != ch) {
            throw std::invalid_argument("frames must have matching shapes");
        }
        openfocus::DepthRenderFrameView view{};
        view.data = frame.data();
        view.stride_row = static_cast<int64_t>(frame.stride(0));
        view.stride_col = static_cast<int64_t>(frame.stride(1));
        view.stride_ch = (nd == 3) ? static_cast<int64_t>(frame.stride(2)) : 0;
        view.channels = static_cast<int32_t>(ch);
        if (frame.dtype() == nb::dtype<uint8_t>()) {
            view.is_u16 = false;
        } else if (frame.dtype() == nb::dtype<uint16_t>()) {
            view.is_u16 = true;
            any_u16 = true;
        } else {
            throw std::invalid_argument("frame must be uint8 or uint16");
        }
        views.push_back(view);
    }
    if (out.ndim() != frame_ndim) {
        throw std::invalid_argument("out must match the frame ndim");
    }
    if (static_cast<int64_t>(out.shape(0)) != h
        || static_cast<int64_t>(out.shape(1)) != w
        || (frame_ndim == 3 && static_cast<int64_t>(out.shape(2)) != channels)) {
        throw std::invalid_argument("out shape must match frames");
    }
    if (!is_c_contiguous(out)) {
        throw std::invalid_argument("out must be C-contiguous");
    }
    const bool out_is_u16 = out.dtype() == nb::dtype<uint16_t>();
    if (!out_is_u16 && out.dtype() != nb::dtype<uint8_t>()) {
        throw std::invalid_argument("out must be uint8 or uint16");
    }
    if (out_is_u16 != any_u16) {
        throw std::invalid_argument("out dtype must follow the stack bit depth");
    }
    if (h == 0 || w == 0) {
        return 0;
    }
    if (row_stop < 0) {
        row_stop = static_cast<int32_t>(h);
    }
    if (row_start < 0 || row_start > row_stop || row_stop > h) {
        throw std::invalid_argument("row range must be within the indices height");
    }
    const uint16_t* idx_ptr = static_cast<const uint16_t*>(indices.data());
    void* out_ptr = out.data();
    nb::gil_scoped_release release;
    return openfocus::of_depth_render_indices(
        idx_ptr,
        static_cast<int64_t>(indices.stride(0)),
        static_cast<int64_t>(indices.stride(1)),
        views.data(),
        static_cast<int32_t>(count),
        out_ptr,
        static_cast<int32_t>(h),
        static_cast<int32_t>(w),
        channels,
        out_is_u16,
        row_start,
        row_stop
    );
}

int32_t of_background_composite_py(
    ConstCpuArray original,
    ConstCpuArray bgf,
    ConstCpuArray alpha,
    std::optional<ConstCpuArray> shift,
    ConstCpuArray sub,
    std::optional<ConstCpuArray> valid_bg,
    std::optional<ConstCpuArray> keep_front,
    AnyCpuArray out,
    int32_t row_start,
    int32_t row_stop
) {
    if (original.ndim() != 3 || !is_c_contiguous(original)) {
        throw std::invalid_argument("original must be a C-contiguous 3-D array");
    }
    const int64_t h = static_cast<int64_t>(original.shape(0));
    const int64_t w = static_cast<int64_t>(original.shape(1));
    const int64_t channels = static_cast<int64_t>(original.shape(2));
    if (channels != 3 && channels != 4) {
        throw std::invalid_argument("original must have 3 or 4 channels");
    }
    if (h > std::numeric_limits<int32_t>::max() || w > std::numeric_limits<int32_t>::max()) {
        throw std::invalid_argument("original dimensions exceed int32 range");
    }

    int32_t elem_kind = -1;
    if (original.dtype() == nb::dtype<uint8_t>()) {
        elem_kind = openfocus::IMAGE_POST_U8;
    } else if (original.dtype() == nb::dtype<uint16_t>()) {
        elem_kind = openfocus::IMAGE_POST_U16;
    } else if (original.dtype() == nb::dtype<float>()) {
        elem_kind = openfocus::IMAGE_POST_F32;
    } else if (original.dtype() == nb::dtype<double>()) {
        elem_kind = openfocus::IMAGE_POST_F64;
    } else {
        throw std::invalid_argument("original must be uint8, uint16, float32, or float64");
    }

    if (bgf.ndim() != 3 || bgf.dtype() != nb::dtype<float>() || !is_c_contiguous(bgf)
        || static_cast<int64_t>(bgf.shape(0)) != h
        || static_cast<int64_t>(bgf.shape(1)) != w
        || static_cast<int64_t>(bgf.shape(2)) != 3) {
        throw std::invalid_argument("bgf must be a C-contiguous float32 (H, W, 3) array");
    }
    if (alpha.ndim() != 2 || alpha.dtype() != nb::dtype<float>() || !is_c_contiguous(alpha)
        || static_cast<int64_t>(alpha.shape(0)) != h
        || static_cast<int64_t>(alpha.shape(1)) != w) {
        throw std::invalid_argument("alpha must be a C-contiguous float32 (H, W) array");
    }
    if (sub.ndim() != 2 || sub.dtype() != nb::dtype<bool>() || !is_c_contiguous(sub)
        || static_cast<int64_t>(sub.shape(0)) != h
        || static_cast<int64_t>(sub.shape(1)) != w) {
        throw std::invalid_argument("sub must be a C-contiguous bool (H, W) array");
    }
    if (out.ndim() != 3 || out.dtype() != original.dtype() || !is_c_contiguous(out)
        || static_cast<int64_t>(out.shape(0)) != h
        || static_cast<int64_t>(out.shape(1)) != w
        || static_cast<int64_t>(out.shape(2)) != channels) {
        throw std::invalid_argument("out must match original shape/dtype and be C-contiguous");
    }

    const float* shift_ptr = nullptr;
    if (shift.has_value()) {
        const auto& s = *shift;
        if (s.ndim() != 3 || s.dtype() != nb::dtype<float>() || !is_c_contiguous(s)
            || static_cast<int64_t>(s.shape(0)) != h
            || static_cast<int64_t>(s.shape(1)) != w
            || static_cast<int64_t>(s.shape(2)) != 3) {
            throw std::invalid_argument("shift must be a C-contiguous float32 (H, W, 3) array");
        }
        shift_ptr = static_cast<const float*>(s.data());
    }
    const uint8_t* valid_bg_ptr = nullptr;
    if (valid_bg.has_value()) {
        const auto& m = *valid_bg;
        if (m.ndim() != 2 || m.dtype() != nb::dtype<bool>() || !is_c_contiguous(m)
            || static_cast<int64_t>(m.shape(0)) != h
            || static_cast<int64_t>(m.shape(1)) != w) {
            throw std::invalid_argument("valid_bg must be a C-contiguous bool (H, W) array");
        }
        valid_bg_ptr = static_cast<const uint8_t*>(m.data());
    }
    const float* keep_front_ptr = nullptr;
    if (keep_front.has_value()) {
        const auto& k = *keep_front;
        if (k.ndim() != 2 || k.dtype() != nb::dtype<float>() || !is_c_contiguous(k)
            || static_cast<int64_t>(k.shape(0)) != h
            || static_cast<int64_t>(k.shape(1)) != w) {
            throw std::invalid_argument("keep_front must be a C-contiguous float32 (H, W) array");
        }
        keep_front_ptr = static_cast<const float*>(k.data());
    }

    if (row_stop < 0) {
        row_stop = static_cast<int32_t>(h);
    }
    if (row_start < 0 || row_start > row_stop || row_stop > h) {
        throw std::invalid_argument("row range must be within the original height");
    }
    if (h == 0 || w == 0 || row_start == row_stop) {
        return 0;
    }

    const void* original_ptr = original.data();
    const float* bgf_ptr = static_cast<const float*>(bgf.data());
    const float* alpha_ptr = static_cast<const float*>(alpha.data());
    const uint8_t* sub_ptr = static_cast<const uint8_t*>(sub.data());
    void* out_ptr = out.data();
    nb::gil_scoped_release release;
    return openfocus::of_background_composite(
        original_ptr,
        bgf_ptr,
        alpha_ptr,
        shift_ptr,
        sub_ptr,
        valid_bg_ptr,
        keep_front_ptr,
        out_ptr,
        static_cast<int32_t>(h),
        static_cast<int32_t>(w),
        static_cast<int32_t>(channels),
        elem_kind,
        row_start,
        row_stop
    );
}

int32_t of_background_halo_blend_py(
    ConstCpuArray bg,
    ConstCpuArray est,
    ConstCpuArray grain,
    ConstCpuArray dist,
    std::optional<ConstCpuArray> width_map,
    double width_scalar,
    ConstCpuArray lim3,
    AnyCpuArray out,
    int num_threads
) {
    if (bg.ndim() != 3 || bg.dtype() != nb::dtype<float>() || !is_c_contiguous(bg)
        || bg.shape(2) != 3) {
        throw std::invalid_argument("bg must be a C-contiguous float32 (H, W, 3) array");
    }
    const int64_t h = static_cast<int64_t>(bg.shape(0));
    const int64_t w = static_cast<int64_t>(bg.shape(1));
    if (h > std::numeric_limits<int32_t>::max() || w > std::numeric_limits<int32_t>::max()) {
        throw std::invalid_argument("bg dimensions exceed int32 range");
    }
    auto check3 = [&](const ConstCpuArray& a, const char* name) {
        if (a.ndim() != 3 || a.dtype() != nb::dtype<float>() || !is_c_contiguous(a)
            || static_cast<int64_t>(a.shape(0)) != h
            || static_cast<int64_t>(a.shape(1)) != w
            || a.shape(2) != 3) {
            throw std::invalid_argument(std::string(name) + " must match bg shape/dtype and be C-contiguous");
        }
    };
    check3(est, "est");
    check3(grain, "grain");
    if (out.ndim() != 3 || out.dtype() != nb::dtype<float>() || !is_c_contiguous(out)
        || static_cast<int64_t>(out.shape(0)) != h
        || static_cast<int64_t>(out.shape(1)) != w
        || out.shape(2) != 3) {
        throw std::invalid_argument("out must match bg shape/dtype and be C-contiguous");
    }
    if (dist.ndim() != 2 || dist.dtype() != nb::dtype<float>() || !is_c_contiguous(dist)
        || static_cast<int64_t>(dist.shape(0)) != h
        || static_cast<int64_t>(dist.shape(1)) != w) {
        throw std::invalid_argument("dist must be a C-contiguous float32 (H, W) array");
    }
    if (lim3.ndim() != 1 || lim3.dtype() != nb::dtype<float>() || !is_c_contiguous(lim3)
        || lim3.shape(0) != 3) {
        throw std::invalid_argument("lim3 must be a C-contiguous float32 (3,) array");
    }
    const float* width_ptr = nullptr;
    if (width_map.has_value()) {
        const auto& m = *width_map;
        if (m.ndim() != 2 || m.dtype() != nb::dtype<float>() || !is_c_contiguous(m)
            || static_cast<int64_t>(m.shape(0)) != h
            || static_cast<int64_t>(m.shape(1)) != w) {
            throw std::invalid_argument("width_map must be a C-contiguous float32 (H, W) array");
        }
        width_ptr = static_cast<const float*>(m.data());
    }

    const float* bg_ptr = static_cast<const float*>(bg.data());
    const float* est_ptr = static_cast<const float*>(est.data());
    const float* grain_ptr = static_cast<const float*>(grain.data());
    const float* dist_ptr = static_cast<const float*>(dist.data());
    const float* lim_ptr = static_cast<const float*>(lim3.data());
    float* out_ptr = static_cast<float*>(out.data());
    nb::gil_scoped_release release;
    return openfocus::of_background_halo_blend(
        bg_ptr, est_ptr, grain_ptr, dist_ptr, width_ptr,
        static_cast<float>(width_scalar), lim_ptr, out_ptr,
        static_cast<int32_t>(h), static_cast<int32_t>(w),
        num_threads > 0 ? num_threads : 0
    );
}

}  // namespace

void register_image_post_kernels(nb::module_& m) {
    m.def(
        "of_apply_flat_field",
        &of_apply_flat_field_py,
        nb::arg("src"),
        nb::arg("dst"),
        nb::arg("gain"),
        nb::arg("float_max_clamp") = 65535.0,
        nb::arg("num_threads") = 0
    );
    m.def(
        "of_colormap_colorize",
        &of_colormap_colorize_py,
        nb::arg("index01"),
        nb::arg("lut_bgr"),
        nb::arg("out_bgr"),
        nb::arg("invert") = false,
        nb::arg("gamma") = 1.0,
        nb::arg("num_threads") = 0
    );
    m.def(
        "of_depth_estimate_indices",
        &of_depth_estimate_indices_py,
        nb::arg("index"),
        nb::arg("out"),
        nb::arg("count"),
        nb::arg("valid_mask") = nb::none(),
        nb::arg("num_threads") = 0
    );
    m.def(
        "of_depth_render_indices",
        &of_depth_render_indices_py,
        nb::arg("indices"),
        nb::arg("frames"),
        nb::arg("out"),
        nb::arg("row_start") = 0,
        nb::arg("row_stop") = -1
    );
    m.def(
        "of_background_composite",
        &of_background_composite_py,
        nb::arg("original"),
        nb::arg("bgf"),
        nb::arg("alpha"),
        nb::arg("shift"),
        nb::arg("sub"),
        nb::arg("valid_bg"),
        nb::arg("keep_front"),
        nb::arg("out"),
        nb::arg("row_start") = 0,
        nb::arg("row_stop") = -1
    );
    m.def(
        "of_background_halo_blend",
        &of_background_halo_blend_py,
        nb::arg("bg"),
        nb::arg("est"),
        nb::arg("grain"),
        nb::arg("dist"),
        nb::arg("width_map"),
        nb::arg("width_scalar"),
        nb::arg("lim3"),
        nb::arg("out"),
        nb::arg("num_threads") = 0
    );
}

}  // namespace openfocus
