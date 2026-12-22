#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <cstdint>
#include <stdexcept>

#include "openfocus_ab.hpp"

namespace openfocus {

namespace nb = nanobind;

using ConstFloat2D = nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using ConstDouble2D = nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using AnyCpuArray = nb::ndarray<nb::device::cpu>;
using ConstAnyCpuArray = nb::ndarray<nb::ro, nb::device::cpu>;
using U16_2D = nb::ndarray<uint16_t, nb::ndim<2>, nb::device::cpu>;
using ConstU16_2D = nb::ndarray<const uint16_t, nb::ndim<2>, nb::device::cpu>;
using F32_2D = nb::ndarray<float, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using ConstF32_1D = nb::ndarray<const float, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using ConstI64_1D = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using I64_1D = nb::ndarray<int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using F32_1D = nb::ndarray<float, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using ConstF64_2D = nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using F64_2D = nb::ndarray<double, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

template <typename NDArray>
openfocus::ArrayView make_array_view(const NDArray& arr) {
    openfocus::ArrayView view{};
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
        view.is_signed = false;
        view.is_float = false;
    } else if (dt == nb::dtype<uint16_t>()) {
        view.itemsize = 2;
        view.is_signed = false;
        view.is_float = false;
    } else if (dt == nb::dtype<int32_t>()) {
        view.itemsize = 4;
        view.is_signed = true;
        view.is_float = false;
    } else if (dt == nb::dtype<uint32_t>()) {
        view.itemsize = 4;
        view.is_signed = false;
        view.is_float = false;
    } else if (dt == nb::dtype<int64_t>()) {
        view.itemsize = 8;
        view.is_signed = true;
        view.is_float = false;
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

template <typename T>
bool naturally_aligned(const void* p) {
    return reinterpret_cast<std::uintptr_t>(p) % alignof(T) == 0;
}

void register_alignment_bindings(nb::module_& m);
void register_fusion_bindings(nb::module_& m);
void register_pipeline_bindings(nb::module_& m);
void register_misc_bindings(nb::module_& m);

}  // namespace openfocus
