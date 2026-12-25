#include "gauss_pyramid_py.hpp"
#include "gauss_pyramid.hpp"

#include <nanobind/ndarray.h>
#include <nanobind/stl/unique_ptr.h>

#include <cstring>
#include <stdexcept>

namespace nb = nanobind;

namespace openfocus {
namespace {

template <typename Arr>
ArrayView to_array_view(const Arr& arr) {
    ArrayView v{};
    v.data = const_cast<void*>(arr.data());
    v.ndim = static_cast<int>(arr.ndim());
    if (v.ndim != 2 && v.ndim != 3) {
        throw std::invalid_argument("Expected 2-D or 3-D array");
    }
    for (int i = 0; i < v.ndim; ++i) {
        v.shape[i] = static_cast<int64_t>(arr.shape(i));
        v.stride[i] = static_cast<int64_t>(arr.stride(i));
    }
    const auto dt = arr.dtype();
    v.itemsize = static_cast<int>(dt.bits / 8);
    v.is_float = (dt.code == static_cast<uint8_t>(nb::dlpack::dtype_code::Float));
    v.is_signed = (dt.code == static_cast<uint8_t>(nb::dlpack::dtype_code::Int)) || v.is_float;
    return v;
}

}  // namespace

void register_gauss_pyramid_kernels(nb::module_& m) {
    nb::class_<OpenFocusCGammaSession>(m, "OpenFocusCGammaSession")
        .def(nb::init<int64_t, int64_t, int64_t, double, bool, int, bool>(),
             nb::arg("height"), nb::arg("width"), nb::arg("channels"),
             nb::arg("smoothing"), nb::arg("track_winner") = false, nb::arg("num_threads") = 0,
             nb::arg("is_8bit") = true)
        .def("process_frame",
             [](OpenFocusCGammaSession& self, const nb::ndarray<nb::ro, nb::device::cpu>& frame,
                int64_t frame_index, int num_threads) {
                 ArrayView view = to_array_view(frame);
                 nb::gil_scoped_release release;
                 self.process_frame(view, frame_index, num_threads);
             },
             nb::arg("frame"), nb::arg("frame_index"), nb::arg("num_threads") = 0)
        .def("finalize",
             [](OpenFocusCGammaSession& self, nb::ndarray<nb::device::cpu> out,
                bool is_u8, int num_threads) {
                 ArrayView view = to_array_view(out);
                 nb::gil_scoped_release release;
                 self.finalize(view, is_u8, num_threads);
             },
             nb::arg("out"), nb::arg("is_u8"), nb::arg("num_threads") = 0)
        .def("copy_winner",
             [](const OpenFocusCGammaSession& self,
                nb::ndarray<uint16_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> dst) {
                 const auto& win = self.winner();
                 if (win.empty()) {
                     return false;
                 }
                 if (static_cast<int64_t>(dst.shape(0)) != self.height()
                         || static_cast<int64_t>(dst.shape(1)) != self.width()) {
                     throw std::invalid_argument("winner buffer shape mismatch");
                 }
                 std::memcpy(dst.data(), win.data(), win.size() * sizeof(uint16_t));
                 return true;
             },
             nb::arg("dst"))
        .def("release", &OpenFocusCGammaSession::release);

    nb::class_<OpenFocusBPyramidSession>(m, "OpenFocusBPyramidSession")
        .def("__init__",
             [](OpenFocusBPyramidSession* self, int64_t height, int64_t width, int64_t channels,
                nb::ndarray<const uint16_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> depth,
                int64_t frame_count, int num_threads, bool is_8bit) {
                 if (static_cast<int64_t>(depth.shape(0)) != height
                         || static_cast<int64_t>(depth.shape(1)) != width) {
                     throw std::invalid_argument("depth shape mismatch");
                 }
                 const uint16_t* ptr = depth.data();
                 nb::gil_scoped_release release;
                 new (self) OpenFocusBPyramidSession(height, width, channels, ptr, frame_count,
                                                 num_threads, is_8bit);
             },
             nb::arg("height"), nb::arg("width"), nb::arg("channels"),
             nb::arg("depth"), nb::arg("frame_count"), nb::arg("num_threads") = 0,
             nb::arg("is_8bit") = true)
        .def("merge_frame",
             [](OpenFocusBPyramidSession& self, const nb::ndarray<nb::ro, nb::device::cpu>& frame,
                int64_t frame_index, int num_threads) {
                 ArrayView view = to_array_view(frame);
                 nb::gil_scoped_release release;
                 self.merge_frame(view, frame_index, num_threads);
             },
             nb::arg("frame"), nb::arg("frame_index"), nb::arg("num_threads") = 0)
        .def("finalize",
             [](OpenFocusBPyramidSession& self, nb::ndarray<nb::device::cpu> out,
                bool is_u8, int num_threads) {
                 ArrayView view = to_array_view(out);
                 nb::gil_scoped_release release;
                 self.finalize(view, is_u8, num_threads);
             },
             nb::arg("out"), nb::arg("is_u8"), nb::arg("num_threads") = 0)
        .def("release", &OpenFocusBPyramidSession::release);
}

}  // namespace openfocus
