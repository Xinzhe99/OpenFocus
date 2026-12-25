#include "openfocus_a_weber_py.hpp"

#include "openfocus_a_weber.hpp"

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

void of_a_weber_process_frame_py(ConstAnyCpuArray frame, AnyCpuArray max_score,
                                 AnyCpuArray weight_sum, AnyCpuArray accum, int radius,
                                 double blend_smoothing, bool first, int num_threads,
                                 weber::WeberWorkspace* workspace, bool u8_domain) {
    const auto fv = make_view(frame), mv = make_view(max_score),
                wv = make_view(weight_sum), av = make_view(accum);
    nb::gil_scoped_release release;
    weber::process_frame(fv, mv, wv, av, radius, blend_smoothing, first, num_threads,
                         workspace, u8_domain);
}

void of_a_weber_finalize_py(ConstAnyCpuArray accum, ConstAnyCpuArray weight_sum, AnyCpuArray out,
                            int num_threads, bool u8_domain) {
    const auto av = make_view(accum), wv = make_view(weight_sum),
              ov = make_view(out);
    nb::gil_scoped_release release;
    weber::finalize(av, wv, ov, num_threads, u8_domain);
}

}  // namespace

void register_openfocus_a_weber(nb::module_& m) {
    nb::class_<weber::WeberWorkspace>(m, "of_a_weber_workspace")
            .def(nb::init<>())
            .def("release", &weber::WeberWorkspace::release);
    m.def("of_a_weber_process_frame", &of_a_weber_process_frame_py,
          nb::arg("frame"), nb::arg("max_score"), nb::arg("weight_sum"), nb::arg("accum"),
          nb::arg("radius"), nb::arg("blend_smoothing"), nb::arg("first"),
          nb::arg("num_threads"), nb::arg("workspace").none() = nb::none(),
          nb::arg("u8_domain") = false);
    m.def("of_a_weber_finalize", &of_a_weber_finalize_py,
          nb::arg("accum"), nb::arg("weight_sum"), nb::arg("out"), nb::arg("num_threads"),
          nb::arg("u8_domain") = false);
}

}  // namespace openfocus
