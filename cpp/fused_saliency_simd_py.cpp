#include "fused_saliency_simd_py.hpp"

#include "fused_saliency_simd.hpp"

#include <nanobind/ndarray.h>

#include <cstdint>
#include <stdexcept>

namespace openfocus {
namespace {

namespace nb = nanobind;

using ConstAnyCpuArray = nb::ndarray<nb::ro, nb::device::cpu>;
using AnyCpuArray = nb::ndarray<nb::device::cpu>;

template <typename NDArray>
ArrayView make_view(const NDArray& arr) {
    ArrayView view{};
    view.data = const_cast<void*>(static_cast<const void*>(arr.data()));
    view.ndim = static_cast<int>(arr.ndim());
    if (view.ndim < 1 || view.ndim > 3) {
        throw std::invalid_argument("Unsupported array ndim");
    }
    for (int i = 0; i < view.ndim; ++i) {
        view.shape[i] = static_cast<int64_t>(arr.shape(i));
        view.stride[i] = static_cast<int64_t>(arr.stride(i));
    }
    const auto dt = arr.dtype();
    if (dt == nb::dtype<uint8_t>()) {
        view.itemsize = 1;
    } else if (dt == nb::dtype<uint16_t>()) {
        view.itemsize = 2;
    } else if (dt == nb::dtype<int32_t>()) {
        view.itemsize = 4;
        view.is_signed = true;
    } else if (dt == nb::dtype<int64_t>()) {
        view.itemsize = 8;
        view.is_signed = true;
    } else if (dt == nb::dtype<float>()) {
        view.itemsize = 4;
        view.is_signed = true;
        view.is_float = true;
    } else if (dt == nb::dtype<double>()) {
        view.itemsize = 8;
        view.is_signed = true;
        view.is_float = true;
    } else {
        throw std::invalid_argument("Unsupported ndarray dtype");
    }
    return view;
}

void of_gff_fused_saliency_argmax_py(ConstAnyCpuArray raw, AnyCpuArray best_saliency,
                                     AnyCpuArray max_indices, int frame_k,
                                     float sigma, bool downsample_2x,
                                     int num_threads) {
    const ArrayView raw_v = make_view(raw);
    const ArrayView best_v = make_view(best_saliency);
    const ArrayView idx_v = make_view(max_indices);
    nb::gil_scoped_release release;
    fused_saliency::saliency_argmax(raw_v, best_v, idx_v, frame_k, sigma,
                                    downsample_2x, num_threads);
}

void of_gff_fused_saliency_map_py(ConstAnyCpuArray raw, AnyCpuArray out_sal,
                                  float sigma, bool downsample_2x,
                                  int num_threads) {
    const ArrayView raw_v = make_view(raw);
    const ArrayView sal_v = make_view(out_sal);
    nb::gil_scoped_release release;
    fused_saliency::saliency_map(raw_v, sal_v, sigma, downsample_2x, num_threads);
}

}  // namespace

void register_fused_saliency_kernels(nb::module_& m) {
    m.def("of_gff_fused_saliency_argmax", &of_gff_fused_saliency_argmax_py,
          nb::arg("raw"), nb::arg("best_saliency"), nb::arg("max_indices"),
          nb::arg("frame_k"), nb::arg("sigma") = 5.0f,
          nb::arg("downsample_2x") = false, nb::arg("num_threads") = 0,
          "Fused GFF saliency map plus argmax update for one raw frame.");
    m.def("of_gff_fused_saliency_map", &of_gff_fused_saliency_map_py,
          nb::arg("raw"), nb::arg("out_sal"), nb::arg("sigma") = 5.0f,
          nb::arg("downsample_2x") = false, nb::arg("num_threads") = 0,
          "Fused GFF saliency map for one raw frame.");
}

}  // namespace openfocus
