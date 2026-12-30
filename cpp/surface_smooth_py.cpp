#include "surface_smooth_py.hpp"

#include "surface_smooth.hpp"

#include <nanobind/ndarray.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace openfocus {
namespace {

namespace nb = nanobind;

using ConstCpuArray = nb::ndarray<nb::ro, nb::device::cpu>;
using AnyCpuArray = nb::ndarray<nb::device::cpu>;
using ConstF32ContigArray2D =
        nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using ConstBoolContigArray2D =
        nb::ndarray<const bool, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using F32ContigArray2D =
        nb::ndarray<float, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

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
void require_f32_2d(const NDArray& arr, const char* name, int64_t* height = nullptr,
                    int64_t* width = nullptr) {
    if (arr.ndim() != 2) {
        throw std::invalid_argument(std::string(name) + " must be 2-D");
    }
    if (arr.dtype() != nb::dtype<float>()) {
        throw std::invalid_argument(std::string(name) + " must be float32");
    }
    if (!is_c_contiguous(arr)) {
        throw std::invalid_argument(std::string(name) + " must be C-contiguous");
    }
    if (height != nullptr) {
        *height = static_cast<int64_t>(arr.shape(0));
        *width = static_cast<int64_t>(arr.shape(1));
    }
}

template <typename A, typename B>
void require_same_shape(const A& a, const B& b, const char* name) {
    if (a.shape(0) != b.shape(0) || a.shape(1) != b.shape(1)) {
        throw std::invalid_argument(std::string(name) + " shape must match input");
    }
}

int32_t of_surface_separable_gaussian_f32_py(ConstCpuArray in, AnyCpuArray out, double sigma,
                                             int num_threads) {
    int64_t height = 0;
    int64_t width = 0;
    require_f32_2d(in, "in", &height, &width);
    require_f32_2d(out, "out", &height, &width);
    require_same_shape(in, out, "out");
    const auto* in_ptr = static_cast<const float*>(in.data());
    auto* out_ptr = static_cast<float*>(out.data());
    const int32_t rc = [&]() {
        nb::gil_scoped_release release;
        return of_surface_separable_gaussian_f32(in_ptr, out_ptr, static_cast<int32_t>(height),
                                                 static_cast<int32_t>(width),
                                                 static_cast<float>(sigma),
                                                 num_threads > 0 ? num_threads : 0);
    }();
    return rc;
}

int32_t of_surface_sparse_fill_invalid_sigma2_py(
        ConstF32ContigArray2D arr, ConstBoolContigArray2D valid,
        F32ContigArray2D out, int max_invalid, int num_threads) {
    const int64_t height = static_cast<int64_t>(arr.shape(0));
    const int64_t width = static_cast<int64_t>(arr.shape(1));
    if (valid.shape(0) != height || valid.shape(1) != width ||
        out.shape(0) != height || out.shape(1) != width) {
        throw std::invalid_argument("sparse invalid fill arrays must have the same shape");
    }
    const auto* arr_ptr = arr.data();
    const auto* valid_ptr = valid.data();
    auto* out_ptr = out.data();
    const int32_t rc = [&]() {
        nb::gil_scoped_release release;
        return of_surface_sparse_fill_invalid_sigma2(
            arr_ptr, valid_ptr, out_ptr, static_cast<int32_t>(height),
            static_cast<int32_t>(width), max_invalid,
            num_threads > 0 ? num_threads : 0);
    }();
    return rc;
}

int32_t of_surface_despike_5x5_f32_py(ConstCpuArray src, AnyCpuArray dst, double floor_scale,
                                      double ceil_scale, int num_threads) {
    int64_t height = 0;
    int64_t width = 0;
    require_f32_2d(src, "src", &height, &width);
    require_f32_2d(dst, "dst", &height, &width);
    require_same_shape(src, dst, "dst");
    const auto* src_ptr = static_cast<const float*>(src.data());
    auto* dst_ptr = static_cast<float*>(dst.data());
    const int32_t rc = [&]() {
        nb::gil_scoped_release release;
        return of_surface_despike_5x5_f32(src_ptr, dst_ptr, static_cast<int32_t>(height),
                                          static_cast<int32_t>(width),
                                          static_cast<float>(floor_scale),
                                          static_cast<float>(ceil_scale),
                                          num_threads > 0 ? num_threads : 0);
    }();
    return rc;
}

int32_t of_surface_confidence_blend_py(ConstCpuArray z_despiked, ConstCpuArray z_filled,
                                       ConstCpuArray conf, AnyCpuArray out, double low_thresh,
                                       int num_threads) {
    int64_t height = 0;
    int64_t width = 0;
    require_f32_2d(z_despiked, "z_despiked", &height, &width);
    require_f32_2d(z_filled, "z_filled", &height, &width);
    require_same_shape(z_despiked, z_filled, "z_filled");
    require_f32_2d(conf, "conf", &height, &width);
    require_same_shape(z_despiked, conf, "conf");
    require_f32_2d(out, "out", &height, &width);
    require_same_shape(z_despiked, out, "out");
    const auto* a_ptr = static_cast<const float*>(z_despiked.data());
    const auto* b_ptr = static_cast<const float*>(z_filled.data());
    const auto* c_ptr = static_cast<const float*>(conf.data());
    auto* out_ptr = static_cast<float*>(out.data());
    const int32_t rc = [&]() {
        nb::gil_scoped_release release;
        return of_surface_confidence_blend(a_ptr, b_ptr, c_ptr, out_ptr,
                                           static_cast<int32_t>(height),
                                           static_cast<int32_t>(width),
                                           static_cast<float>(low_thresh),
                                           num_threads > 0 ? num_threads : 0);
    }();
    return rc;
}

}  // namespace

void register_surface_smooth_kernels(nb::module_& m) {
    m.def("of_surface_separable_gaussian_f32", &of_surface_separable_gaussian_f32_py,
          nb::arg("in"), nb::arg("out"), nb::arg("sigma"), nb::arg("num_threads") = 0);
    m.def("of_surface_sparse_fill_invalid_sigma2",
          &of_surface_sparse_fill_invalid_sigma2_py,
          nb::arg("arr"), nb::arg("valid"), nb::arg("out"),
          nb::arg("max_invalid"), nb::arg("num_threads") = 0);
    m.def("of_surface_despike_5x5_f32", &of_surface_despike_5x5_f32_py, nb::arg("src"),
          nb::arg("dst"), nb::arg("floor_scale"), nb::arg("ceil_scale"),
          nb::arg("num_threads") = 0);
    m.def("of_surface_confidence_blend", &of_surface_confidence_blend_py, nb::arg("z_despiked"),
          nb::arg("z_filled"), nb::arg("conf"), nb::arg("out"), nb::arg("low_thresh"),
          nb::arg("num_threads") = 0);
}

}  // namespace openfocus
