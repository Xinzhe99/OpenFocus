#include "timeseries_kernels_py.hpp"

#include "timeseries_kernels.hpp"

#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>

#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>

namespace openfocus {
namespace {

namespace nb = nanobind;

using ConstCpuArray = nb::ndarray<nb::ro, nb::device::cpu>;
using AnyCpuArray = nb::ndarray<nb::device::cpu>;

int32_t detect_ts_elem_kind(const nb::dlpack::dtype& dt) {
    if (dt == nb::dtype<uint8_t>()) {
        return TIMESERIES_U8;
    }
    if (dt == nb::dtype<uint16_t>()) {
        return TIMESERIES_U16;
    }
    throw std::invalid_argument("Unsupported dtype (expected uint8 or uint16)");
}

template <typename NDArray>
bool is_c_contiguous(const NDArray& arr) {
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

template <typename NDArray>
void require_bgr_u8_c_contig(const NDArray& arr, const char* name) {
    if (arr.ndim() != 3 || arr.dtype() != nb::dtype<uint8_t>() || arr.shape(2) != 3) {
        throw std::invalid_argument(std::string(name) + " must be uint8 with shape (H, W, 3)");
    }
    if (!is_c_contiguous(arr)) {
        throw std::invalid_argument(std::string(name) + " must be C-contiguous");
    }
}

int64_t check_row_packed_src(
    const ConstCpuArray& arr,
    int32_t* out_h,
    int32_t* out_w,
    int32_t* out_c
) {
    if (arr.ndim() != 2 && arr.ndim() != 3) {
        throw std::invalid_argument("src must be 2-D or 3-D");
    }
    const int64_t h = static_cast<int64_t>(arr.shape(0));
    const int64_t w = static_cast<int64_t>(arr.shape(1));
    const int64_t c = (arr.ndim() == 3) ? static_cast<int64_t>(arr.shape(2)) : 1;
    if (c != 1 && c != 3 && c != 4) {
        throw std::invalid_argument("src must have 1, 3, or 4 channels");
    }
    if (arr.ndim() == 3 && c > 1 && static_cast<int64_t>(arr.stride(2)) != 1) {
        throw std::invalid_argument("src channels must be tightly packed");
    }
    if (w > 1 && static_cast<int64_t>(arr.stride(1)) != c) {
        throw std::invalid_argument("src rows must be pixel-contiguous");
    }
    const int64_t row_stride = (h > 1) ? static_cast<int64_t>(arr.stride(0)) : (w * c);
    if (row_stride < w * c) {
        throw std::invalid_argument("src has unsupported negative or overlapping row stride");
    }
    if (h < 0 || w < 0
        || h > std::numeric_limits<int32_t>::max()
        || w > std::numeric_limits<int32_t>::max()) {
        throw std::invalid_argument("src dimensions exceed int32 range");
    }
    *out_h = static_cast<int32_t>(h);
    *out_w = static_cast<int32_t>(w);
    *out_c = static_cast<int32_t>(c);
    return row_stride;
}

int32_t of_timeseries_to_bgr8_py(
    ConstCpuArray src,
    AnyCpuArray dst_bgr,
    int num_threads
) {
    const int32_t kind = detect_ts_elem_kind(src.dtype());
    int32_t h = 0;
    int32_t w = 0;
    int32_t c = 0;
    const int64_t row_stride = check_row_packed_src(src, &h, &w, &c);
    require_bgr_u8_c_contig(dst_bgr, "dst_bgr");
    if (static_cast<int32_t>(dst_bgr.shape(0)) != h || static_cast<int32_t>(dst_bgr.shape(1)) != w) {
        throw std::invalid_argument("dst_bgr shape must match src (H, W, 3)");
    }
    const void* src_ptr = src.data();
    auto* dst_ptr = static_cast<uint8_t*>(dst_bgr.data());
    nb::gil_scoped_release release;
    return of_timeseries_to_bgr8(
        src_ptr,
        row_stride,
        dst_ptr,
        h,
        w,
        c,
        kind,
        num_threads > 0 ? num_threads : 0
    );
}

int32_t of_timeseries_compose_py(
    std::optional<ConstCpuArray> raw,
    std::optional<ConstCpuArray> fused,
    AnyCpuArray out,
    int layout_id,
    int gap,
    double split,
    bool swap_sides,
    int num_threads
) {
    require_bgr_u8_c_contig(out, "out");
    if (!raw.has_value() && !fused.has_value()) {
        throw std::invalid_argument("at least one of raw or fused must be provided");
    }
    int32_t ph = 0;
    int32_t pw = 0;
    const uint8_t* raw_ptr = nullptr;
    const uint8_t* fused_ptr = nullptr;
    if (raw.has_value()) {
        require_bgr_u8_c_contig(*raw, "raw");
        ph = static_cast<int32_t>(raw->shape(0));
        pw = static_cast<int32_t>(raw->shape(1));
        raw_ptr = static_cast<const uint8_t*>(raw->data());
    }
    if (fused.has_value()) {
        require_bgr_u8_c_contig(*fused, "fused");
        const int32_t fh = static_cast<int32_t>(fused->shape(0));
        const int32_t fw = static_cast<int32_t>(fused->shape(1));
        if (raw.has_value() && (fh != ph || fw != pw)) {
            throw std::invalid_argument("raw and fused shapes must match");
        }
        ph = fh;
        pw = fw;
        fused_ptr = static_cast<const uint8_t*>(fused->data());
    }
    const int32_t out_h = static_cast<int32_t>(out.shape(0));
    const int32_t out_w = static_cast<int32_t>(out.shape(1));
    auto* out_ptr = static_cast<uint8_t*>(out.data());
    nb::gil_scoped_release release;
    return of_timeseries_compose(
        raw_ptr,
        fused_ptr,
        out_ptr,
        pw,
        ph,
        out_w,
        out_h,
        static_cast<int32_t>(layout_id),
        static_cast<int32_t>(gap),
        static_cast<float>(split),
        swap_sides,
        num_threads > 0 ? num_threads : 0
    );
}

double of_adaptive_pair_similarity_py(
    ConstCpuArray c1,
    ConstCpuArray c2,
    ConstCpuArray hist1,
    ConstCpuArray hist2,
    double aspect1,
    double aspect2
) {
    if (c1.ndim() != 3 || c2.ndim() != 3 || c1.dtype() != nb::dtype<float>() || c2.dtype() != nb::dtype<float>()) {
        throw std::invalid_argument("c1 and c2 must be 3-D float32 arrays");
    }
    if (c1.shape(0) != c2.shape(0) || c1.shape(1) != c2.shape(1) || c1.shape(2) != 3 || c2.shape(2) != 3) {
        throw std::invalid_argument("c1 and c2 must have matching shape (H, W, 3)");
    }
    if (!is_c_contiguous(c1) || !is_c_contiguous(c2)) {
        throw std::invalid_argument("c1 and c2 must be C-contiguous");
    }
    if (hist1.ndim() != 1 || hist2.ndim() != 1 || hist1.dtype() != nb::dtype<float>() || hist2.dtype() != nb::dtype<float>()) {
        throw std::invalid_argument("hist1 and hist2 must be 1-D float32 arrays");
    }
    if (hist1.shape(0) != hist2.shape(0) || !is_c_contiguous(hist1) || !is_c_contiguous(hist2)) {
        throw std::invalid_argument("hist1 and hist2 must be matching C-contiguous 1-D arrays");
    }

    const int32_t height = static_cast<int32_t>(c1.shape(0));
    const int32_t width = static_cast<int32_t>(c1.shape(1));
    const int32_t hist_len = static_cast<int32_t>(hist1.shape(0));
    const auto* c1_ptr = static_cast<const float*>(c1.data());
    const auto* c2_ptr = static_cast<const float*>(c2.data());
    const auto* h1_ptr = static_cast<const float*>(hist1.data());
    const auto* h2_ptr = static_cast<const float*>(hist2.data());

    float score = 0.0f;
    int32_t rc = 0;
    {
        nb::gil_scoped_release release;
        rc = of_adaptive_pair_similarity(
            c1_ptr,
            c2_ptr,
            height,
            width,
            h1_ptr,
            h2_ptr,
            hist_len,
            static_cast<float>(aspect1),
            static_cast<float>(aspect2),
            &score
        );
    }
    if (rc != 0) {
        throw std::invalid_argument("of_adaptive_pair_similarity failed with error code " + std::to_string(rc));
    }
    return static_cast<double>(score);
}

int32_t of_timeseries_temporal_anomaly_py(
    ConstCpuArray cube,
    ConstCpuArray valid_mask,
    AnyCpuArray out_scores,
    int inner_gap,
    int outer_radius,
    int num_threads
) {
    if (cube.ndim() != 4 || cube.dtype() != nb::dtype<uint8_t>() || cube.shape(3) != 3) {
        throw std::invalid_argument("cube must be uint8 with shape (T, H, W, 3)");
    }
    if (!is_c_contiguous(cube)) {
        throw std::invalid_argument("cube must be C-contiguous");
    }
    if (valid_mask.ndim() != 1 || valid_mask.dtype() != nb::dtype<uint8_t>()) {
        throw std::invalid_argument("valid_mask must be 1-D uint8");
    }
    if (!is_c_contiguous(valid_mask)) {
        throw std::invalid_argument("valid_mask must be C-contiguous");
    }
    if (out_scores.ndim() != 1 || out_scores.dtype() != nb::dtype<float>()) {
        throw std::invalid_argument("out_scores must be 1-D float32");
    }
    if (!is_c_contiguous(out_scores)) {
        throw std::invalid_argument("out_scores must be C-contiguous");
    }
    const int64_t total64 = static_cast<int64_t>(cube.shape(0));
    const int64_t height64 = static_cast<int64_t>(cube.shape(1));
    const int64_t width64 = static_cast<int64_t>(cube.shape(2));
    if (total64 > std::numeric_limits<int32_t>::max()
        || height64 > std::numeric_limits<int32_t>::max()
        || width64 > std::numeric_limits<int32_t>::max()) {
        throw std::invalid_argument("cube dimensions exceed int32 range");
    }
    if (valid_mask.shape(0) != total64 || out_scores.shape(0) != total64) {
        throw std::invalid_argument("valid_mask and out_scores must match cube frame count");
    }
    const auto* cube_ptr = static_cast<const uint8_t*>(cube.data());
    const auto* mask_ptr = static_cast<const uint8_t*>(valid_mask.data());
    auto* out_ptr = static_cast<float*>(out_scores.data());
    nb::gil_scoped_release release;
    return of_timeseries_temporal_anomaly(
        cube_ptr,
        mask_ptr,
        static_cast<int32_t>(total64),
        static_cast<int32_t>(height64),
        static_cast<int32_t>(width64),
        static_cast<int32_t>(inner_gap),
        static_cast<int32_t>(outer_radius),
        out_ptr,
        num_threads > 0 ? num_threads : 0
    );
}

int32_t of_timeseries_blend_patch_u8_py(
    AnyCpuArray roi_bgr,
    ConstCpuArray fg_or_premul,
    ConstCpuArray inv_alpha,
    bool is_premul_u8
) {
    if (roi_bgr.ndim() != 3 || roi_bgr.dtype() != nb::dtype<uint8_t>() || roi_bgr.shape(2) != 3) {
        throw std::invalid_argument("roi_bgr must be uint8 with shape (H, W, 3)");
    }
    const int64_t h64 = static_cast<int64_t>(roi_bgr.shape(0));
    const int64_t w64 = static_cast<int64_t>(roi_bgr.shape(1));
    if (h64 > std::numeric_limits<int32_t>::max() || w64 > std::numeric_limits<int32_t>::max()) {
        throw std::invalid_argument("roi_bgr dimensions exceed int32 range");
    }
    const int64_t min_row = w64 * 3;
    const int64_t row_stride = (h64 > 1) ? static_cast<int64_t>(roi_bgr.stride(0)) : min_row;
    if (static_cast<int64_t>(roi_bgr.stride(2)) != 1
        || (w64 > 1 && static_cast<int64_t>(roi_bgr.stride(1)) != 3)
        || row_stride < min_row) {
        throw std::invalid_argument("roi_bgr must have tightly packed pixels and non-negative row stride >= width * 3");
    }
    const auto fg_dtype = is_premul_u8 ? nb::dtype<uint8_t>() : nb::dtype<uint16_t>();
    if (fg_or_premul.ndim() != 3 || fg_or_premul.dtype() != fg_dtype
        || fg_or_premul.shape(0) != h64 || fg_or_premul.shape(1) != w64 || fg_or_premul.shape(2) != 3
        || !is_c_contiguous(fg_or_premul)) {
        throw std::invalid_argument("fg_or_premul must be contiguous with matching shape (H, W, 3) and expected dtype");
    }
    if (inv_alpha.dtype() != nb::dtype<uint16_t>() || !is_c_contiguous(inv_alpha)
        || inv_alpha.shape(0) != h64 || inv_alpha.shape(1) != w64) {
        throw std::invalid_argument("inv_alpha must be contiguous uint16 with matching H and W");
    }
    int32_t inv_alpha_channels = 1;
    if (is_premul_u8) {
        if (inv_alpha.ndim() != 3 || inv_alpha.shape(2) != 3) {
            throw std::invalid_argument("inv_alpha must have shape (H, W, 3)");
        }
        inv_alpha_channels = 3;
    } else if (inv_alpha.ndim() == 3) {
        if (inv_alpha.shape(2) != 1) {
            throw std::invalid_argument("inv_alpha must have shape (H, W, 1)");
        }
    } else if (inv_alpha.ndim() != 2) {
        throw std::invalid_argument("inv_alpha must have shape (H, W, 1)");
    }
    auto* roi_ptr = static_cast<uint8_t*>(roi_bgr.data());
    const void* fg_ptr = fg_or_premul.data();
    const auto* alpha_ptr = static_cast<const uint16_t*>(inv_alpha.data());
    nb::gil_scoped_release release;
    return of_timeseries_blend_patch_u8(
        roi_ptr,
        row_stride,
        fg_ptr,
        alpha_ptr,
        inv_alpha_channels,
        static_cast<int32_t>(h64),
        static_cast<int32_t>(w64),
        is_premul_u8
    );
}

}  // namespace

void register_timeseries_kernels(nb::module_& m) {
    m.def(
        "of_timeseries_to_bgr8",
        &of_timeseries_to_bgr8_py,
        nb::arg("src"),
        nb::arg("dst_bgr"),
        nb::arg("num_threads") = 0
    );
    m.def(
        "of_timeseries_compose",
        &of_timeseries_compose_py,
        nb::arg("raw").none(),
        nb::arg("fused").none(),
        nb::arg("out"),
        nb::arg("layout_id"),
        nb::arg("gap"),
        nb::arg("split") = 0.5,
        nb::arg("swap_sides") = false,
        nb::arg("num_threads") = 0
    );
    m.def(
        "of_adaptive_pair_similarity",
        &of_adaptive_pair_similarity_py,
        nb::arg("c1"),
        nb::arg("c2"),
        nb::arg("hist1"),
        nb::arg("hist2"),
        nb::arg("aspect1"),
        nb::arg("aspect2")
    );
    m.def(
        "of_timeseries_temporal_anomaly",
        &of_timeseries_temporal_anomaly_py,
        nb::arg("cube"),
        nb::arg("valid_mask"),
        nb::arg("out_scores"),
        nb::arg("inner_gap") = 2,
        nb::arg("outer_radius") = 8,
        nb::arg("num_threads") = 0
    );
    m.def(
        "of_timeseries_blend_patch_u8",
        &of_timeseries_blend_patch_u8_py,
        nb::arg("roi_bgr"),
        nb::arg("fg_or_premul"),
        nb::arg("inv_alpha"),
        nb::arg("is_premul_u8")
    );
}

}  // namespace openfocus
