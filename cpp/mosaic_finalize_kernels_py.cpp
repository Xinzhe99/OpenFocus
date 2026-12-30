#include "mosaic_finalize_kernels_py.hpp"

#include "mosaic_finalize_kernels.hpp"

#include <nanobind/ndarray.h>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace openfocus {
namespace {
namespace nb = nanobind;
using ConstArray = nb::ndarray<nb::ro, nb::device::cpu>;
using Array = nb::ndarray<nb::device::cpu>;

template <typename A>
bool contiguous(const A& a) {
    int64_t stride = 1;
    for (int i = static_cast<int>(a.ndim()) - 1; i >= 0; --i) {
        const int64_t dim = static_cast<int64_t>(a.shape(i));
        if (dim > 1 && static_cast<int64_t>(a.stride(i)) != stride) return false;
        stride *= dim;
    }
    return true;
}
int32_t dim32(int64_t d) {
    if (d < 0 || d > std::numeric_limits<int32_t>::max()) throw std::invalid_argument("dimension out of range");
    return static_cast<int32_t>(d);
}
template <typename A> void require2(const A& a, int64_t h, int64_t w, nb::dlpack::dtype dt, const char* name) {
    if (a.ndim() != 2 || a.dtype() != dt || !contiguous(a) || a.shape(0) != h || a.shape(1) != w)
        throw std::invalid_argument(name);
}
template <typename A> void require3(const A& a, int64_t h, int64_t w, nb::dlpack::dtype dt, const char* name) {
    if (a.ndim() != 3 || a.dtype() != dt || !contiguous(a) || a.shape(0) != h || a.shape(1) != w || a.shape(2) != 3)
        throw std::invalid_argument(name);
}
int32_t finalize_py(Array result, ConstArray den, ConstArray fallback, ConstArray fbw,
                    ConstArray contributors, ConstArray reference, ConstArray consistent,
                    ConstArray coverage, int32_t mode, int num_threads) {
    if (result.ndim() != 3 || result.dtype() != nb::dtype<float>() || !contiguous(result) || result.shape(2) != 3)
        throw std::invalid_argument("result must be contiguous float32 (H,W,3)");
    const int64_t h = result.shape(0), w = result.shape(1);
    require2(den, h, w, nb::dtype<float>(), "total_or_best shape/dtype");
    require3(fallback, h, w, nb::dtype<float>(), "fallback shape/dtype");
    require2(fbw, h, w, nb::dtype<float>(), "fallback_weight shape/dtype");
    require2(contributors, h, w, nb::dtype<uint16_t>(), "contributors shape/dtype");
    require3(reference, h, w, nb::dtype<float>(), "reference shape/dtype");
    if (consistent.ndim() != 2 || (consistent.dtype() != nb::dtype<uint8_t>() && consistent.dtype() != nb::dtype<bool>()) || !contiguous(consistent) || consistent.shape(0) != h || consistent.shape(1) != w)
        throw std::invalid_argument("consistent shape/dtype");
    require2(coverage, h, w, nb::dtype<float>(), "coverage shape/dtype");
    nb::gil_scoped_release release;
    return of_mosaic_blend_finalize(static_cast<float*>(result.data()), static_cast<const float*>(den.data()),
        static_cast<const float*>(fallback.data()), static_cast<const float*>(fbw.data()),
        static_cast<const uint16_t*>(contributors.data()), static_cast<const float*>(reference.data()),
        static_cast<const uint8_t*>(consistent.data()), static_cast<const float*>(coverage.data()),
        dim32(h), dim32(w), mode, num_threads > 0 ? num_threads : 0);
}
int32_t normalize_py(Array layer, ConstArray den, int num_threads) {
    if (layer.ndim() != 3 || layer.dtype() != nb::dtype<float>() || !contiguous(layer) || layer.shape(2) != 3)
        throw std::invalid_argument("layer must be contiguous float32 (H,W,3)");
    const int64_t h = layer.shape(0), w = layer.shape(1);
    require2(den, h, w, nb::dtype<float>(), "den shape/dtype");
    nb::gil_scoped_release release;
    return of_mosaic_pyramid_normalize_level(static_cast<float*>(layer.data()), static_cast<const float*>(den.data()), dim32(h), dim32(w), num_threads > 0 ? num_threads : 0);
}
int32_t exposure_weight_py(ConstArray image_bgr, ConstArray cov, Array out_w,
                           Array acc_total, double contrast_weight,
                           double saturation_weight, double exposure_weight,
                           double exposure_sigma, double exposure_target,
                           int num_threads) {
    if (image_bgr.ndim() != 3 || image_bgr.dtype() != nb::dtype<float>() ||
        !contiguous(image_bgr) || image_bgr.shape(2) != 3)
        throw std::invalid_argument("image_bgr must be contiguous float32 (H,W,3)");
    const int64_t h = image_bgr.shape(0), w = image_bgr.shape(1);
    require2(cov, h, w, nb::dtype<float>(), "cov shape/dtype");
    require2(out_w, h, w, nb::dtype<double>(), "out_w shape/dtype");
    require2(acc_total, h, w, nb::dtype<double>(), "acc_total shape/dtype");
    nb::gil_scoped_release release;
    return of_mosaic_hdr_exposure_weight(
        static_cast<const float*>(image_bgr.data()), static_cast<const float*>(cov.data()),
        static_cast<double*>(out_w.data()), static_cast<double*>(acc_total.data()),
        dim32(h), dim32(w), contrast_weight, saturation_weight, exposure_weight,
        exposure_sigma, exposure_target, num_threads > 0 ? num_threads : 0);
}
int32_t hist_py(ConstArray lab, Array out) {
    if (lab.ndim() != 3 || lab.dtype() != nb::dtype<float>() || !contiguous(lab) || lab.shape(2) != 3)
        throw std::invalid_argument("lab must be contiguous float32 (H,W,3)");
    if (out.ndim() != 1 || out.shape(0) != 48 || out.dtype() != nb::dtype<float>() || !contiguous(out))
        throw std::invalid_argument("out_hist48 must be contiguous float32[48]");
    nb::gil_scoped_release release;
    return of_adaptive_lab_hist_3x16(static_cast<const float*>(lab.data()), dim32(lab.shape(0)), dim32(lab.shape(1)), static_cast<float*>(out.data()));
}
}
void register_mosaic_finalize_kernels(nb::module_& m) {
    m.def("of_mosaic_blend_finalize", &finalize_py, nb::arg("result"), nb::arg("total_or_best"), nb::arg("fallback"), nb::arg("fallback_weight"), nb::arg("contributors"), nb::arg("reference"), nb::arg("consistent"), nb::arg("coverage"), nb::arg("mode"), nb::arg("num_threads") = 0);
    m.def("of_mosaic_pyramid_normalize_level", &normalize_py, nb::arg("layer"), nb::arg("den"), nb::arg("num_threads") = 0);
    m.def("of_mosaic_hdr_exposure_weight", &exposure_weight_py, nb::arg("image_bgr"), nb::arg("cov"), nb::arg("out_w"), nb::arg("acc_total"), nb::arg("contrast_weight"), nb::arg("saturation_weight"), nb::arg("exposure_weight"), nb::arg("exposure_sigma"), nb::arg("exposure_target"), nb::arg("num_threads") = 0);
    m.def("of_adaptive_lab_hist_3x16", &hist_py, nb::arg("lab"), nb::arg("out_hist48"));
}
}
