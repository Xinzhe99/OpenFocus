#include "mosaic_kernels_py.hpp"

#include "mosaic_kernels.hpp"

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

template <typename NDArray>
bool is_c_contiguous(const NDArray& arr) {
    int64_t expected = 1;
    for (int i = static_cast<int>(arr.ndim()) - 1; i >= 0; --i) {
        const int64_t dim = static_cast<int64_t>(arr.shape(i));
        if (dim == 0) {
            return true;
        }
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

int32_t checked_dim(int64_t value, const char* name) {
    if (value < 0 || value > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
        throw std::invalid_argument(std::string(name) + " dimension out of int32 range");
    }
    return static_cast<int32_t>(value);
}

template <typename T, typename NDArray>
void require_1d(const NDArray& arr, int64_t expected_len, const char* name) {
    if (arr.ndim() != 1 || arr.dtype() != nb::dtype<T>() || !is_c_contiguous(arr)) {
        throw std::invalid_argument(std::string(name) + " must be a C-contiguous 1-D array with expected dtype");
    }
    if (static_cast<int64_t>(arr.shape(0)) != expected_len) {
        throw std::invalid_argument(std::string(name) + " length mismatch");
    }
}

template <typename T, typename NDArray>
void require_2d(const NDArray& arr, int64_t expected_h, int64_t expected_w, const char* name) {
    if (arr.ndim() != 2 || arr.dtype() != nb::dtype<T>() || !is_c_contiguous(arr)) {
        throw std::invalid_argument(std::string(name) + " must be a C-contiguous 2-D array with expected dtype");
    }
    if (static_cast<int64_t>(arr.shape(0)) != expected_h ||
        static_cast<int64_t>(arr.shape(1)) != expected_w) {
        throw std::invalid_argument(std::string(name) + " shape mismatch");
    }
}

template <typename T, typename NDArray>
void require_3d_bgr(const NDArray& arr, int64_t expected_h, int64_t expected_w, const char* name) {
    if (arr.ndim() != 3 || arr.dtype() != nb::dtype<T>() || !is_c_contiguous(arr)) {
        throw std::invalid_argument(std::string(name) + " must be a C-contiguous 3-D array with expected dtype");
    }
    if (static_cast<int64_t>(arr.shape(0)) != expected_h ||
        static_cast<int64_t>(arr.shape(1)) != expected_w ||
        static_cast<int64_t>(arr.shape(2)) != 3) {
        throw std::invalid_argument(std::string(name) + " must have shape (H, W, 3)");
    }
}

void require_consistent_2d(const AnyCpuArray& arr, int64_t expected_h, int64_t expected_w) {
    const auto dt = arr.dtype();
    if (arr.ndim() != 2 || (dt != nb::dtype<bool>() && dt != nb::dtype<uint8_t>()) ||
        !is_c_contiguous(arr)) {
        throw std::invalid_argument("consistent must be a C-contiguous 2-D bool or uint8 array");
    }
    if (static_cast<int64_t>(arr.shape(0)) != expected_h ||
        static_cast<int64_t>(arr.shape(1)) != expected_w) {
        throw std::invalid_argument("consistent shape mismatch");
    }
}

int32_t of_mosaic_seam_dp_py(ConstCpuArray cost, AnyCpuArray out_path) {
    if (cost.ndim() != 2 || cost.dtype() != nb::dtype<float>() || !is_c_contiguous(cost)) {
        throw std::invalid_argument("cost must be a C-contiguous 2-D float32 array");
    }
    const int64_t h = static_cast<int64_t>(cost.shape(0));
    const int64_t w = static_cast<int64_t>(cost.shape(1));
    require_1d<int32_t>(out_path, h, "out_path");
    const int32_t h32 = checked_dim(h, "cost height");
    const int32_t w32 = checked_dim(w, "cost width");
    const auto* cost_ptr = static_cast<const float*>(cost.data());
    auto* path_ptr = static_cast<int32_t*>(out_path.data());
    nb::gil_scoped_release release;
    return of_mosaic_seam_dp(cost_ptr, h32, w32, path_ptr);
}

int32_t of_mosaic_blend_accumulate_sample_py(
    ConstCpuArray colors,
    ConstCpuArray alpha,
    std::optional<ConstCpuArray> weight_opt,
    AnyCpuArray coverage,
    AnyCpuArray fallback,
    AnyCpuArray fallback_weight,
    AnyCpuArray contributors,
    AnyCpuArray reference,
    AnyCpuArray consistent,
    int32_t mode,
    std::optional<AnyCpuArray> result_opt,
    std::optional<AnyCpuArray> total_opt,
    std::optional<AnyCpuArray> best_opt,
    int num_threads
) {
    if (mode != MOSAIC_BLEND_FEATHER && mode != MOSAIC_BLEND_HARD &&
        mode != MOSAIC_BLEND_MULTIBAND) {
        throw std::invalid_argument("mode must be 0 (feather), 1 (hard), or 2 (multiband)");
    }
    if (colors.ndim() != 3 || colors.dtype() != nb::dtype<float>() || !is_c_contiguous(colors) ||
        static_cast<int64_t>(colors.shape(2)) != 3) {
        throw std::invalid_argument("colors must be a C-contiguous float32 (H, W, 3) array");
    }
    const int64_t h = static_cast<int64_t>(colors.shape(0));
    const int64_t w = static_cast<int64_t>(colors.shape(1));
    const int32_t h32 = checked_dim(h, "colors height");
    const int32_t w32 = checked_dim(w, "colors width");

    require_2d<float>(alpha, h, w, "alpha");
    require_2d<float>(coverage, h, w, "coverage");
    require_3d_bgr<float>(fallback, h, w, "fallback");
    require_2d<float>(fallback_weight, h, w, "fallback_weight");
    require_2d<uint16_t>(contributors, h, w, "contributors");
    require_3d_bgr<float>(reference, h, w, "reference");
    require_consistent_2d(consistent, h, w);

    const float* weight_ptr = nullptr;
    if (weight_opt.has_value()) {
        require_2d<float>(*weight_opt, h, w, "weight");
        weight_ptr = static_cast<const float*>(weight_opt->data());
    } else if (mode != MOSAIC_BLEND_MULTIBAND) {
        throw std::invalid_argument("weight is required for feather and hard blend modes");
    }

    float* result_ptr = nullptr;
    float* total_ptr = nullptr;
    float* best_ptr = nullptr;
    if (mode == MOSAIC_BLEND_FEATHER) {
        if (!result_opt.has_value() || !total_opt.has_value()) {
            throw std::invalid_argument("result and total are required for feather mode");
        }
        require_3d_bgr<float>(*result_opt, h, w, "result");
        require_2d<float>(*total_opt, h, w, "total");
        result_ptr = static_cast<float*>(result_opt->data());
        total_ptr = static_cast<float*>(total_opt->data());
    } else if (mode == MOSAIC_BLEND_HARD) {
        if (!result_opt.has_value() || !best_opt.has_value()) {
            throw std::invalid_argument("result and best are required for hard mode");
        }
        require_3d_bgr<float>(*result_opt, h, w, "result");
        require_2d<float>(*best_opt, h, w, "best");
        result_ptr = static_cast<float*>(result_opt->data());
        best_ptr = static_cast<float*>(best_opt->data());
    }

    const auto* colors_ptr = static_cast<const float*>(colors.data());
    const auto* alpha_ptr = static_cast<const float*>(alpha.data());
    auto* coverage_ptr = static_cast<float*>(coverage.data());
    auto* fallback_ptr = static_cast<float*>(fallback.data());
    auto* fallback_weight_ptr = static_cast<float*>(fallback_weight.data());
    auto* contributors_ptr = static_cast<uint16_t*>(contributors.data());
    auto* reference_ptr = static_cast<float*>(reference.data());
    auto* consistent_ptr = static_cast<uint8_t*>(consistent.data());

    nb::gil_scoped_release release;
    return of_mosaic_blend_accumulate_sample(
        colors_ptr, alpha_ptr, weight_ptr, coverage_ptr, fallback_ptr, fallback_weight_ptr,
        contributors_ptr, reference_ptr, consistent_ptr, result_ptr, total_ptr, best_ptr,
        h32, w32, mode, num_threads > 0 ? num_threads : 0
    );
}

int32_t of_mosaic_pyramid_accum_level_py(
    ConstCpuArray layer,
    ConstCpuArray weight,
    AnyCpuArray num,
    AnyCpuArray den,
    int num_threads
) {
    if (layer.ndim() != 3 || layer.dtype() != nb::dtype<float>() || !is_c_contiguous(layer) ||
        static_cast<int64_t>(layer.shape(2)) != 3) {
        throw std::invalid_argument("layer must be a C-contiguous float32 (H, W, 3) array");
    }
    const int64_t h = static_cast<int64_t>(layer.shape(0));
    const int64_t w = static_cast<int64_t>(layer.shape(1));
    const int32_t h32 = checked_dim(h, "layer height");
    const int32_t w32 = checked_dim(w, "layer width");

    require_2d<float>(weight, h, w, "weight");
    require_3d_bgr<float>(num, h, w, "num");
    require_2d<float>(den, h, w, "den");

    const auto* layer_ptr = static_cast<const float*>(layer.data());
    const auto* weight_ptr = static_cast<const float*>(weight.data());
    auto* num_ptr = static_cast<float*>(num.data());
    auto* den_ptr = static_cast<float*>(den.data());

    nb::gil_scoped_release release;
    return of_mosaic_pyramid_accum_level(
        layer_ptr, weight_ptr, num_ptr, den_ptr, h32, w32,
        num_threads > 0 ? num_threads : 0
    );
}

int32_t of_mosaic_masked_sample_py(
    ConstCpuArray source,
    std::optional<ConstCpuArray> mask_opt,
    ConstCpuArray mx,
    ConstCpuArray my,
    ConstCpuArray valid,
    AnyCpuArray colors,
    AnyCpuArray opacity,
    int num_threads
) {
    if (source.ndim() < 2 || source.ndim() > 3 || !is_c_contiguous(source)) {
        throw std::invalid_argument("source must be a C-contiguous 2-D or 3-D array");
    }
    const auto source_dtype = source.dtype();
    int32_t source_kind = -1;
    if (source_dtype == nb::dtype<uint8_t>()) {
        source_kind = 0;
    } else if (source_dtype == nb::dtype<uint16_t>()) {
        source_kind = 1;
    } else {
        throw std::invalid_argument("source must have uint8 or uint16 dtype");
    }
    const int64_t sh = static_cast<int64_t>(source.shape(0));
    const int64_t sw = static_cast<int64_t>(source.shape(1));
    int32_t channels = 1;
    if (source.ndim() == 3) {
        const int64_t ch = static_cast<int64_t>(source.shape(2));
        if (ch != 1 && ch != 3 && ch != 4) {
            throw std::invalid_argument("source channel count must be 1, 3, or 4");
        }
        channels = static_cast<int32_t>(ch);
    }
    if (sh <= 0 || sw <= 0) {
        throw std::invalid_argument("source dimensions must be positive");
    }

    if (mx.ndim() != 2 || mx.dtype() != nb::dtype<double>() || !is_c_contiguous(mx) ||
        my.ndim() != 2 || my.dtype() != nb::dtype<double>() || !is_c_contiguous(my)) {
        throw std::invalid_argument("mx and my must be C-contiguous 2-D float64 arrays");
    }
    const int64_t h = static_cast<int64_t>(mx.shape(0));
    const int64_t w = static_cast<int64_t>(mx.shape(1));
    if (static_cast<int64_t>(my.shape(0)) != h || static_cast<int64_t>(my.shape(1)) != w) {
        throw std::invalid_argument("mx and my shape mismatch");
    }
    if (valid.ndim() != 2 || valid.dtype() != nb::dtype<bool>() || !is_c_contiguous(valid) ||
        static_cast<int64_t>(valid.shape(0)) != h || static_cast<int64_t>(valid.shape(1)) != w) {
        throw std::invalid_argument("valid must be a C-contiguous 2-D bool array matching mx/my");
    }
    require_3d_bgr<float>(colors, h, w, "colors");
    require_2d<float>(opacity, h, w, "opacity");

    const void* mask_ptr = nullptr;
    int32_t mask_kind = -1;
    if (mask_opt.has_value()) {
        const auto& mask = *mask_opt;
        if (mask.ndim() != 2 || !is_c_contiguous(mask) ||
            static_cast<int64_t>(mask.shape(0)) != sh ||
            static_cast<int64_t>(mask.shape(1)) != sw) {
            throw std::invalid_argument("mask must be a C-contiguous 2-D array matching source shape");
        }
        if (mask.dtype() == nb::dtype<bool>()) {
            mask_kind = 0;
        } else if (mask.dtype() == nb::dtype<uint8_t>()) {
            mask_kind = 1;
        } else if (mask.dtype() == nb::dtype<uint16_t>()) {
            mask_kind = 2;
        } else {
            throw std::invalid_argument("mask must have bool, uint8, or uint16 dtype");
        }
        mask_ptr = mask.data();
    }

    const int32_t h32 = checked_dim(h, "masked sample height");
    const int32_t w32 = checked_dim(w, "masked sample width");
    const int32_t sh32 = checked_dim(sh, "source height");
    const int32_t sw32 = checked_dim(sw, "source width");
    const auto* mx_ptr = static_cast<const double*>(mx.data());
    const auto* my_ptr = static_cast<const double*>(my.data());
    const auto* valid_ptr = static_cast<const uint8_t*>(valid.data());
    auto* colors_ptr = static_cast<float*>(colors.data());
    auto* opacity_ptr = static_cast<float*>(opacity.data());

    nb::gil_scoped_release release;
    return of_mosaic_masked_sample(
        source.data(), sh32, sw32, channels, source_kind, mask_ptr, mask_kind,
        mx_ptr, my_ptr, valid_ptr, colors_ptr, opacity_ptr, h32, w32,
        num_threads > 0 ? num_threads : 0
    );
}

int32_t of_mosaic_sample_separable_bilinear_py(
    ConstCpuArray src,
    ConstCpuArray mx,
    ConstCpuArray my,
    AnyCpuArray dst,
    int num_threads
) {
    if (src.ndim() != 2 || src.dtype() != nb::dtype<float>() || !is_c_contiguous(src)) {
        throw std::invalid_argument("src must be a C-contiguous 2-D float32 array");
    }
    const int64_t sh = static_cast<int64_t>(src.shape(0));
    const int64_t sw = static_cast<int64_t>(src.shape(1));
    if (sh <= 0 || sw <= 0) {
        throw std::invalid_argument("src dimensions must be positive");
    }
    if (mx.ndim() != 1 || mx.dtype() != nb::dtype<float>() || !is_c_contiguous(mx) ||
        my.ndim() != 1 || my.dtype() != nb::dtype<float>() || !is_c_contiguous(my)) {
        throw std::invalid_argument("mx and my must be C-contiguous 1-D float32 arrays");
    }
    const int64_t out_w = static_cast<int64_t>(mx.shape(0));
    const int64_t out_h = static_cast<int64_t>(my.shape(0));
    require_2d<float>(dst, out_h, out_w, "dst");

    const int32_t sh32 = checked_dim(sh, "src height");
    const int32_t sw32 = checked_dim(sw, "src width");
    const int32_t out_h32 = checked_dim(out_h, "output height");
    const int32_t out_w32 = checked_dim(out_w, "output width");
    nb::gil_scoped_release release;
    return of_mosaic_sample_separable_bilinear(
        static_cast<const float*>(src.data()), sh32, sw32,
        static_cast<const float*>(mx.data()), static_cast<const float*>(my.data()),
        static_cast<float*>(dst.data()), out_h32, out_w32,
        num_threads > 0 ? num_threads : 0
    );
}

int32_t of_mosaic_seam_cost_py(
    ConstCpuArray a,
    ConstCpuArray b,
    ConstCpuArray dist,
    ConstCpuArray common,
    AnyCpuArray out_cost,
    nb::object grad_a_x,
    nb::object grad_a_y,
    nb::object grad_b_x,
    nb::object grad_b_y,
    int num_threads
) {
    if (a.ndim() != 3 || a.shape(2) != 3 || a.dtype() != nb::dtype<float>() || !is_c_contiguous(a)) {
        throw std::invalid_argument("a must be a C-contiguous (H, W, 3) float32 array");
    }
    const int64_t h = static_cast<int64_t>(a.shape(0));
    const int64_t w = static_cast<int64_t>(a.shape(1));
    if (h <= 0 || w <= 0) {
        throw std::invalid_argument("a dimensions must be positive");
    }
    if (b.ndim() != 3 || b.shape(2) != 3 || b.dtype() != nb::dtype<float>() || !is_c_contiguous(b) ||
        static_cast<int64_t>(b.shape(0)) != h || static_cast<int64_t>(b.shape(1)) != w) {
        throw std::invalid_argument("b must be a C-contiguous (H, W, 3) float32 array matching a");
    }
    if (dist.ndim() != 2 || dist.dtype() != nb::dtype<float>() || !is_c_contiguous(dist) ||
        static_cast<int64_t>(dist.shape(0)) != h || static_cast<int64_t>(dist.shape(1)) != w) {
        throw std::invalid_argument("dist must be a C-contiguous 2-D float32 array matching a");
    }
    if (common.ndim() != 2 || common.dtype() != nb::dtype<uint8_t>() ||
        !is_c_contiguous(common) || static_cast<int64_t>(common.shape(0)) != h ||
        static_cast<int64_t>(common.shape(1)) != w) {
        throw std::invalid_argument("common must be a C-contiguous 2-D uint8 array matching a");
    }
    require_2d<float>(out_cost, h, w, "out_cost");
    std::optional<ConstCpuArray> gax_arr, gay_arr, gbx_arr, gby_arr;
    auto bind_grad = [&](const nb::object& obj, std::optional<ConstCpuArray>& slot) -> const float* {
        if (obj.is_none()) {
            return nullptr;
        }
        slot.emplace(nb::cast<ConstCpuArray>(obj));
        if (slot->ndim() != 2 || slot->dtype() != nb::dtype<float>() ||
            !is_c_contiguous(*slot) || static_cast<int64_t>(slot->shape(0)) != h ||
            static_cast<int64_t>(slot->shape(1)) != w) {
            throw std::invalid_argument("gradient arrays must be C-contiguous 2-D float32 arrays matching a");
        }
        return static_cast<const float*>(slot->data());
    };
    const float* gax = bind_grad(grad_a_x, gax_arr);
    const float* gay = bind_grad(grad_a_y, gay_arr);
    const float* gbx = bind_grad(grad_b_x, gbx_arr);
    const float* gby = bind_grad(grad_b_y, gby_arr);
    const bool has_grad = gax != nullptr && gay != nullptr &&
                          gbx != nullptr && gby != nullptr;
    if (!has_grad && (gax != nullptr || gay != nullptr || gbx != nullptr || gby != nullptr)) {
        throw std::invalid_argument("gradient arrays must be provided together or all omitted");
    }
    const int32_t h32 = checked_dim(h, "height");
    const int32_t w32 = checked_dim(w, "width");
    nb::gil_scoped_release release;
    return of_mosaic_seam_cost(
        static_cast<const float*>(a.data()),
        static_cast<const float*>(b.data()),
        gax, gay, gbx, gby,
        static_cast<const float*>(dist.data()),
        static_cast<const uint8_t*>(common.data()),
        static_cast<float*>(out_cost.data()),
        h32, w32, num_threads > 0 ? num_threads : 0
    );
}

void of_mosaic_undistort_radial_f64_py(
    ConstCpuArray x,
    ConstCpuArray y,
    AnyCpuArray out_x,
    AnyCpuArray out_y,
    AnyCpuArray out_valid,
    double cx,
    double cy,
    double shift_x,
    double shift_y,
    double radius_scale,
    double a,
    double b,
    double c,
    double source_limit,
    double upper,
    int num_threads
) {
    if (x.ndim() != 1 || x.dtype() != nb::dtype<double>() || !is_c_contiguous(x) ||
        y.ndim() != 1 || y.dtype() != nb::dtype<double>() || !is_c_contiguous(y)) {
        throw std::invalid_argument("x and y must be C-contiguous 1-D float64 arrays");
    }
    const int64_t count = static_cast<int64_t>(x.shape(0));
    if (static_cast<int64_t>(y.shape(0)) != count) {
        throw std::invalid_argument("x and y length mismatch");
    }
    require_1d<double>(out_x, count, "out_x");
    require_1d<double>(out_y, count, "out_y");
    require_1d<uint8_t>(out_valid, count, "out_valid");
    const auto* x_ptr = static_cast<const double*>(x.data());
    const auto* y_ptr = static_cast<const double*>(y.data());
    auto* out_x_ptr = static_cast<double*>(out_x.data());
    auto* out_y_ptr = static_cast<double*>(out_y.data());
    auto* out_valid_ptr = static_cast<uint8_t*>(out_valid.data());
    nb::gil_scoped_release release;
    of_mosaic_undistort_radial_f64_cpp(
        x_ptr, y_ptr, count,
        cx, cy, shift_x, shift_y, radius_scale,
        a, b, c, source_limit, upper,
        out_x_ptr, out_y_ptr, out_valid_ptr,
        num_threads > 0 ? num_threads : 0
    );
}

template <typename NDArray>
bool floating_dtype_kind(const NDArray& arr, bool& is_f64) {
    if (arr.dtype() == nb::dtype<double>()) {
        is_f64 = true;
        return true;
    }
    if (arr.dtype() == nb::dtype<float>()) {
        is_f64 = false;
        return true;
    }
    return false;
}

void of_mosaic_srgb_transfer_py(
    ConstCpuArray src,
    AnyCpuArray dst,
    int32_t channels,
    bool preserve_alpha,
    bool inverse,
    int num_threads
) {
    if (channels != 1 && channels != 3 && channels != 4) {
        throw std::invalid_argument("channels must be 1, 3, or 4");
    }
    if (src.ndim() < 1 || src.ndim() > 2 || dst.ndim() != src.ndim()) {
        throw std::invalid_argument("src and dst must be 1-D or 2-D arrays with matching rank");
    }
    if (src.ndim() == 1 && channels != 1) {
        throw std::invalid_argument("1-D arrays require channels == 1");
    }
    if (src.ndim() == 2 && static_cast<int64_t>(src.shape(1)) != channels) {
        throw std::invalid_argument("src trailing dimension must equal channels");
    }
    for (int i = 0; i < static_cast<int>(src.ndim()); ++i) {
        if (static_cast<int64_t>(dst.shape(i)) != static_cast<int64_t>(src.shape(i))) {
            throw std::invalid_argument("src and dst shape mismatch");
        }
    }
    if (!is_c_contiguous(src) || !is_c_contiguous(dst)) {
        throw std::invalid_argument("src and dst must be C-contiguous");
    }
    bool is_f64 = false;
    if (dst.dtype() != src.dtype() || !floating_dtype_kind(src, is_f64)) {
        throw std::invalid_argument("src and dst must share float32 or float64 dtype");
    }
    const int64_t n_pixels = static_cast<int64_t>(src.shape(0));
    nb::gil_scoped_release release;
    of_mosaic_srgb_transfer_cpp(
        src.data(), dst.data(), n_pixels, channels,
        preserve_alpha, inverse, is_f64,
        num_threads > 0 ? num_threads : 0
    );
}

void of_mosaic_apply_photometric_tile_py(
    ConstCpuArray src,
    AnyCpuArray dst,
    ConstCpuArray uv_x,
    ConstCpuArray uv_y,
    ConstCpuArray coeffs_3x6,
    double k1,
    double k2,
    double k3,
    bool has_vignette,
    bool linear,
    int num_threads
) {
    if (src.ndim() != 2 || dst.ndim() != 2) {
        throw std::invalid_argument("src and dst must be 2-D arrays");
    }
    const int64_t channel_count64 = static_cast<int64_t>(src.shape(1));
    if (channel_count64 != 3 && channel_count64 != 4) {
        throw std::invalid_argument("src must have 3 or 4 channels");
    }
    const int32_t channels = static_cast<int32_t>(channel_count64);
    const int64_t n_pixels = static_cast<int64_t>(src.shape(0));
    if (static_cast<int64_t>(dst.shape(0)) != n_pixels ||
        static_cast<int64_t>(dst.shape(1)) != channel_count64) {
        throw std::invalid_argument("src and dst shape mismatch");
    }
    if (!is_c_contiguous(src) || !is_c_contiguous(dst)) {
        throw std::invalid_argument("src and dst must be C-contiguous");
    }
    bool is_f64 = false;
    if (dst.dtype() != src.dtype() || !floating_dtype_kind(src, is_f64)) {
        throw std::invalid_argument("src and dst must share float32 or float64 dtype");
    }
    require_1d<double>(uv_x, n_pixels, "uv_x");
    require_1d<double>(uv_y, n_pixels, "uv_y");
    require_2d<double>(coeffs_3x6, 3, 6, "coeffs_3x6");
    nb::gil_scoped_release release;
    of_mosaic_apply_photometric_tile_cpp(
        src.data(), dst.data(), n_pixels, channels, is_f64,
        static_cast<const double*>(uv_x.data()),
        static_cast<const double*>(uv_y.data()),
        static_cast<const double*>(coeffs_3x6.data()),
        k1, k2, k3, has_vignette, linear,
        num_threads > 0 ? num_threads : 0
    );
}

}  // namespace

void register_mosaic_kernels(nb::module_& m) {
    m.def(
        "of_mosaic_seam_dp",
        &of_mosaic_seam_dp_py,
        nb::arg("cost"),
        nb::arg("out_path")
    );
    m.def(
        "of_mosaic_blend_accumulate_sample",
        &of_mosaic_blend_accumulate_sample_py,
        nb::arg("colors"),
        nb::arg("alpha"),
        nb::arg("weight"),
        nb::arg("coverage"),
        nb::arg("fallback"),
        nb::arg("fallback_weight"),
        nb::arg("contributors"),
        nb::arg("reference"),
        nb::arg("consistent"),
        nb::arg("mode"),
        nb::arg("result") = nb::none(),
        nb::arg("total") = nb::none(),
        nb::arg("best") = nb::none(),
        nb::arg("num_threads") = 0
    );
    m.def(
        "of_mosaic_pyramid_accum_level",
        &of_mosaic_pyramid_accum_level_py,
        nb::arg("layer"),
        nb::arg("weight"),
        nb::arg("num"),
        nb::arg("den"),
        nb::arg("num_threads") = 0
    );
    m.def(
        "of_mosaic_masked_sample",
        &of_mosaic_masked_sample_py,
        nb::arg("source"),
        nb::arg("mask"),
        nb::arg("mx"),
        nb::arg("my"),
        nb::arg("valid"),
        nb::arg("colors"),
        nb::arg("opacity"),
        nb::arg("num_threads") = 0
    );
    m.def(
        "of_mosaic_sample_separable_bilinear",
        &of_mosaic_sample_separable_bilinear_py,
        nb::arg("src"),
        nb::arg("mx"),
        nb::arg("my"),
        nb::arg("dst"),
        nb::arg("num_threads") = 0
    );
    m.def(
        "of_mosaic_seam_cost",
        &of_mosaic_seam_cost_py,
        nb::arg("a"),
        nb::arg("b"),
        nb::arg("dist"),
        nb::arg("common"),
        nb::arg("out_cost"),
        nb::arg("grad_a_x") = nb::none(),
        nb::arg("grad_a_y") = nb::none(),
        nb::arg("grad_b_x") = nb::none(),
        nb::arg("grad_b_y") = nb::none(),
        nb::arg("num_threads") = 0
    );
    m.def(
        "of_mosaic_undistort_radial_f64",
        &of_mosaic_undistort_radial_f64_py,
        nb::arg("x"),
        nb::arg("y"),
        nb::arg("out_x"),
        nb::arg("out_y"),
        nb::arg("out_valid"),
        nb::arg("cx"),
        nb::arg("cy"),
        nb::arg("shift_x"),
        nb::arg("shift_y"),
        nb::arg("radius_scale"),
        nb::arg("a"),
        nb::arg("b"),
        nb::arg("c"),
        nb::arg("source_limit"),
        nb::arg("upper"),
        nb::arg("num_threads") = 0
    );
    m.def(
        "of_mosaic_srgb_transfer",
        &of_mosaic_srgb_transfer_py,
        nb::arg("src"),
        nb::arg("dst"),
        nb::arg("channels"),
        nb::arg("preserve_alpha"),
        nb::arg("inverse"),
        nb::arg("num_threads") = 0
    );
    m.def(
        "of_mosaic_apply_photometric_tile",
        &of_mosaic_apply_photometric_tile_py,
        nb::arg("src"),
        nb::arg("dst"),
        nb::arg("uv_x"),
        nb::arg("uv_y"),
        nb::arg("coeffs_3x6"),
        nb::arg("k1"),
        nb::arg("k2"),
        nb::arg("k3"),
        nb::arg("has_vignette"),
        nb::arg("linear"),
        nb::arg("num_threads") = 0
    );
}

}  // namespace openfocus
