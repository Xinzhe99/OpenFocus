#include "retouch_kernels_py.hpp"

#include "retouch_kernels.hpp"

#include <nanobind/ndarray.h>
#include <nanobind/stl/vector.h>

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace openfocus {
namespace {

namespace nb = nanobind;

using ConstCpuArray = nb::ndarray<nb::ro, nb::device::cpu>;
using AnyCpuArray = nb::ndarray<nb::device::cpu>;

int32_t detect_elem_kind(const nb::dlpack::dtype& dt) {
    if (dt == nb::dtype<uint8_t>()) {
        return RETOUCH_U8;
    }
    if (dt == nb::dtype<uint16_t>()) {
        return RETOUCH_U16;
    }
    if (dt == nb::dtype<float>()) {
        return RETOUCH_F32;
    }
    throw std::invalid_argument("Unsupported dtype (expected uint8, uint16, or float32)");
}

template <typename NDArray>
int64_t check_row_packed_layout(
    const NDArray& arr,
    const char* name,
    int32_t* out_h,
    int32_t* out_w,
    int32_t* out_c
) {
    if (arr.ndim() != 2 && arr.ndim() != 3) {
        throw std::invalid_argument(std::string(name) + " must be 2-D or 3-D");
    }
    const int64_t h = static_cast<int64_t>(arr.shape(0));
    const int64_t w = static_cast<int64_t>(arr.shape(1));
    const int64_t c = (arr.ndim() == 3) ? static_cast<int64_t>(arr.shape(2)) : 1;
    if (c != 1 && c != 3 && c != 4) {
        throw std::invalid_argument(std::string(name) + " must have 1, 3, or 4 channels");
    }
    if (arr.ndim() == 3 && c > 1 && static_cast<int64_t>(arr.stride(2)) != 1) {
        throw std::invalid_argument(std::string(name) + " channels must be tightly packed");
    }
    if (w > 1 && static_cast<int64_t>(arr.stride(1)) != c) {
        throw std::invalid_argument(std::string(name) + " rows must be pixel-contiguous");
    }
    const int64_t row_stride = (h > 1) ? static_cast<int64_t>(arr.stride(0)) : (w * c);
    if (row_stride < w * c) {
        throw std::invalid_argument(std::string(name) + " has unsupported negative or overlapping row stride");
    }
    if (h < 0 || w < 0
        || h > std::numeric_limits<int32_t>::max()
        || w > std::numeric_limits<int32_t>::max()) {
        throw std::invalid_argument(std::string(name) + " dimensions exceed int32 range");
    }
    *out_h = static_cast<int32_t>(h);
    *out_w = static_cast<int32_t>(w);
    *out_c = static_cast<int32_t>(c);
    return row_stride;
}

bool is_f32_2d_c_contig(const AnyCpuArray& arr, int32_t expected_h, int32_t expected_w) {
    if (arr.ndim() != 2 || arr.dtype() != nb::dtype<float>()) {
        return false;
    }
    if (static_cast<int32_t>(arr.shape(0)) != expected_h || static_cast<int32_t>(arr.shape(1)) != expected_w) {
        return false;
    }
    if (expected_w > 1 && static_cast<int64_t>(arr.stride(1)) != 1) {
        return false;
    }
    if (expected_h > 1 && static_cast<int64_t>(arr.stride(0)) != expected_w) {
        return false;
    }
    return true;
}

int32_t of_retouch_adjust_tones_py(
    ConstCpuArray src,
    AnyCpuArray dst,
    double maximum,
    double exposure,
    double contrast,
    double highlights,
    double shadows,
    double saturation,
    double temperature,
    int num_threads
) {
    if (src.dtype() != dst.dtype()) {
        throw std::invalid_argument("src and dst dtypes must match");
    }
    const int32_t kind = detect_elem_kind(src.dtype());
    int32_t sh = 0, sw = 0, sc = 0;
    int32_t dh = 0, dw = 0, dc = 0;
    const int64_t src_stride = check_row_packed_layout(src, "src", &sh, &sw, &sc);
    const int64_t dst_stride = check_row_packed_layout(dst, "dst", &dh, &dw, &dc);
    if (sh != dh || sw != dw || sc != dc) {
        throw std::invalid_argument("src and dst shapes must match");
    }
    const void* src_ptr = src.data();
    void* dst_ptr = dst.data();
    nb::gil_scoped_release release;
    return of_retouch_adjust_tones(
        src_ptr, src_stride, dst_ptr, dst_stride,
        sh, sw, sc, kind,
        static_cast<float>(maximum),
        static_cast<float>(exposure),
        static_cast<float>(contrast),
        static_cast<float>(highlights),
        static_cast<float>(shadows),
        static_cast<float>(saturation),
        static_cast<float>(temperature),
        num_threads > 0 ? num_threads : 0
    );
}

int32_t of_retouch_brush_mask_py(
    AnyCpuArray out,
    int diameter,
    double hardness,
    int num_threads
) {
    if (diameter <= 0 || !is_f32_2d_c_contig(out, diameter, diameter)) {
        throw std::invalid_argument("out must be a C-contiguous float32 (diameter, diameter) array");
    }
    auto* out_ptr = static_cast<float*>(out.data());
    nb::gil_scoped_release release;
    return of_retouch_brush_mask(
        out_ptr, static_cast<int32_t>(diameter), hardness,
        num_threads > 0 ? num_threads : 0
    );
}

int32_t of_retouch_color_similarity_mask_py(
    ConstCpuArray patch,
    AnyCpuArray out,
    const std::vector<float>& ref_255,
    double dtype_max,
    int tolerance,
    int num_threads
) {
    const int32_t kind = detect_elem_kind(patch.dtype());
    int32_t h = 0, w = 0, c = 0;
    const int64_t row_stride = check_row_packed_layout(patch, "patch", &h, &w, &c);
    if (!is_f32_2d_c_contig(out, h, w)) {
        throw std::invalid_argument("out must be a C-contiguous float32 (H, W) array");
    }
    const void* patch_ptr = patch.data();
    auto* out_ptr = static_cast<float*>(out.data());
    const float* ref_ptr = ref_255.empty() ? nullptr : ref_255.data();
    const int32_t ref_len = static_cast<int32_t>(ref_255.size());
    nb::gil_scoped_release release;
    return of_retouch_color_similarity_mask(
        patch_ptr, row_stride, out_ptr, h, w, c, kind,
        ref_ptr, ref_len, static_cast<float>(dtype_max),
        static_cast<int32_t>(tolerance),
        num_threads > 0 ? num_threads : 0
    );
}

}  // namespace

void register_retouch_kernels(nb::module_& m) {
    m.def(
        "of_retouch_adjust_tones",
        &of_retouch_adjust_tones_py,
        nb::arg("src"),
        nb::arg("dst"),
        nb::arg("maximum"),
        nb::arg("exposure"),
        nb::arg("contrast"),
        nb::arg("highlights") = 0.0,
        nb::arg("shadows") = 0.0,
        nb::arg("saturation") = 0.0,
        nb::arg("temperature") = 0.0,
        nb::arg("num_threads") = 0
    );
    m.def(
        "of_retouch_brush_mask",
        &of_retouch_brush_mask_py,
        nb::arg("out"),
        nb::arg("diameter"),
        nb::arg("hardness"),
        nb::arg("num_threads") = 0
    );
    m.def(
        "of_retouch_color_similarity_mask",
        &of_retouch_color_similarity_mask_py,
        nb::arg("patch"),
        nb::arg("out"),
        nb::arg("ref_255"),
        nb::arg("dtype_max"),
        nb::arg("tolerance"),
        nb::arg("num_threads") = 0
    );
}

}  // namespace openfocus
