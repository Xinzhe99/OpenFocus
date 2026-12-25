#include "stereo_3d_kernels_py.hpp"

#include "stereo_3d_kernels.hpp"

#include <nanobind/ndarray.h>

#include <cstdint>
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
void require_c_contiguous(const NDArray& arr, const char* name) {
    if (!is_c_contiguous(arr)) {
        throw std::invalid_argument(std::string(name) + " must be C-contiguous");
    }
}

int32_t of_stereo_warp_eye_py(ConstCpuArray bgr, ConstCpuArray depth, AnyCpuArray out,
                              double sign, double disparity_px, double convergence,
                              int num_threads) {
    if (bgr.ndim() != 3 || bgr.shape(2) != 3) {
        throw std::invalid_argument("bgr must have shape (height, width, 3)");
    }
    if (depth.ndim() != 2) {
        throw std::invalid_argument("depth01 must be 2-D");
    }
    if (out.ndim() != 3 || out.shape(0) != bgr.shape(0) || out.shape(1) != bgr.shape(1) ||
        out.shape(2) != 3) {
        throw std::invalid_argument("out must match bgr shape");
    }
    if (bgr.dtype() != nb::dtype<uint8_t>() || out.dtype() != nb::dtype<uint8_t>()) {
        throw std::invalid_argument("bgr and out must be uint8");
    }
    if (depth.dtype() != nb::dtype<float>()) {
        throw std::invalid_argument("depth01 must be float32");
    }
    if (depth.shape(0) != bgr.shape(0) || depth.shape(1) != bgr.shape(1)) {
        throw std::invalid_argument("depth01 shape must match bgr height/width");
    }
    require_c_contiguous(bgr, "bgr");
    require_c_contiguous(depth, "depth01");
    require_c_contiguous(out, "out");
    const auto* bgr_ptr = static_cast<const uint8_t*>(bgr.data());
    const auto* depth_ptr = static_cast<const float*>(depth.data());
    auto* out_ptr = static_cast<uint8_t*>(out.data());
    const auto height = static_cast<int32_t>(bgr.shape(0));
    const auto width = static_cast<int32_t>(bgr.shape(1));
    int32_t rc;
    {
        nb::gil_scoped_release release;
        rc = of_stereo_warp_eye(bgr_ptr, depth_ptr, out_ptr, height, width,
                                static_cast<float>(sign), static_cast<float>(disparity_px),
                                static_cast<float>(convergence),
                                num_threads > 0 ? num_threads : 1);
    }
    return rc;
}

int32_t of_heightfield_normals_py(ConstCpuArray z, AnyCpuArray nx, AnyCpuArray ny,
                                  AnyCpuArray nz, double relief, double blur_sigma,
                                  int num_threads) {
    if (z.ndim() != 2) {
        throw std::invalid_argument("z must be 2-D");
    }
    if (z.dtype() != nb::dtype<float>()) {
        throw std::invalid_argument("z must be float32");
    }
    const int64_t height = z.shape(0);
    const int64_t width = z.shape(1);
    const int64_t total = height * width;
    const AnyCpuArray* outs[3] = {&nx, &ny, &nz};
    const char* names[3] = {"nx", "ny", "nz"};
    for (int i = 0; i < 3; ++i) {
        const AnyCpuArray& arr = *outs[i];
        if (arr.dtype() != nb::dtype<float>()) {
            throw std::invalid_argument(std::string(names[i]) + " must be float32");
        }
        if (arr.size() != static_cast<size_t>(total)) {
            throw std::invalid_argument(std::string(names[i]) + " must have height*width elements");
        }
        require_c_contiguous(arr, names[i]);
    }
    require_c_contiguous(z, "z");
    const auto* z_ptr = static_cast<const float*>(z.data());
    auto* nx_ptr = static_cast<float*>(nx.data());
    auto* ny_ptr = static_cast<float*>(ny.data());
    auto* nz_ptr = static_cast<float*>(nz.data());
    int32_t rc;
    {
        nb::gil_scoped_release release;
        rc = of_heightfield_normals(z_ptr, nx_ptr, ny_ptr, nz_ptr,
                                    static_cast<int32_t>(height), static_cast<int32_t>(width),
                                    static_cast<float>(relief), static_cast<float>(blur_sigma),
                                    num_threads > 0 ? num_threads : 1);
    }
    return rc;
}

}  // namespace

void register_stereo_3d_kernels(nb::module_& m) {
    m.def("of_stereo_warp_eye", &of_stereo_warp_eye_py, nb::arg("bgr"), nb::arg("depth01"),
          nb::arg("out"), nb::arg("sign"), nb::arg("disparity_px"), nb::arg("convergence"),
          nb::arg("num_threads") = 0);
    m.def("of_heightfield_normals", &of_heightfield_normals_py, nb::arg("z"), nb::arg("nx"),
          nb::arg("ny"), nb::arg("nz"), nb::arg("relief"), nb::arg("blur_sigma") = 1.0,
          nb::arg("num_threads") = 0);
}

}  // namespace openfocus
