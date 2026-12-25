#include "stackmff_native_py.hpp"
#include "stackmff_native.hpp"

#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <tuple>

namespace nb = nanobind;

namespace openfocus {

void register_stackmff_native(nb::module_& m) {
    m.def("stackmff_native_info", []() {
        auto info = stackmff::stackmff_native_info();
        nb::dict d;
        d["gpu_available"] = info.gpu_available;
        d["gpu_name"] = info.gpu_name;
        d["gpu_vram_bytes"] = info.gpu_vram_bytes;
        d["gpu_compute_units"] = info.gpu_compute_units;
        d["has_avx2"] = info.has_avx2;
        return d;
    });

    m.def("stackmff_detect_arch", [](const std::string& onnx_path) -> std::string {
        switch (stackmff::stackmff_detect_arch(onnx_path)) {
            case stackmff::StackMffArch::V4Flash:
                return "v4";
            case stackmff::StackMffArch::V123Loop:
                return "v123";
            default:
                return "";
        }
    }, nb::arg("onnx_path"));

    m.def("stackmff_release_gpu_cache", []() {
        nb::gil_scoped_release release;
        stackmff::stackmff_release_gpu_cache();
    });

    m.def(
        "stackmff_native_logits",
        [](nb::ndarray<const float, nb::c_contig, nb::device::cpu> planes,
           const std::string& onnx_path,
           bool use_gpu,
           int num_threads) -> std::tuple<nb::ndarray<nb::numpy, float>, std::string> {
            int N = 0, H = 0, W = 0;
            bool is_4d = false;
            if (planes.ndim() == 3) {
                N = static_cast<int>(planes.shape(0));
                H = static_cast<int>(planes.shape(1));
                W = static_cast<int>(planes.shape(2));
            } else if (planes.ndim() == 4) {
                if (planes.shape(0) != 1) {
                    throw std::invalid_argument("stackmff_native_logits expects batch size 1 for 4D input");
                }
                is_4d = true;
                N = static_cast<int>(planes.shape(1));
                H = static_cast<int>(planes.shape(2));
                W = static_cast<int>(planes.shape(3));
            } else {
                throw std::invalid_argument("stackmff_native_logits expects 3D [N,H,W] or 4D [1,N,H,W] float32 array");
            }
            if (N <= 0 || H <= 0 || W <= 0) {
                throw std::invalid_argument("stackmff_native_logits expects positive dimensions");
            }

            const float* in_ptr = planes.data();
            const size_t total = static_cast<size_t>(N) * static_cast<size_t>(H) * static_cast<size_t>(W);
            float* out_buf = new float[total];
            nb::capsule owner(out_buf, [](void* p) noexcept { delete[] static_cast<float*>(p); });

            std::string actual_backend;
            std::string err;
            bool ok = false;
            {
                nb::gil_scoped_release release;
                auto arch = stackmff::stackmff_detect_arch(onnx_path);
                if (arch == stackmff::StackMffArch::V4Flash) {
                    ok = stackmff::stackmff_v4_logits(
                        in_ptr, N, H, W, onnx_path, use_gpu, num_threads, out_buf, &actual_backend, &err);
                } else if (arch == stackmff::StackMffArch::V123Loop) {
                    ok = stackmff::stackmff_v3_logits(
                        in_ptr, N, H, W, onnx_path, use_gpu, num_threads, out_buf, &actual_backend, &err);
                } else {
                    err = "Unsupported ONNX checkpoint architecture for native StackMFF engine";
                }
            }
            if (!ok) {
                throw std::runtime_error(err.empty() ? "stackmff_native_logits failed" : err);
            }

            if (is_4d) {
                size_t shape[4] = {1, static_cast<size_t>(N), static_cast<size_t>(H), static_cast<size_t>(W)};
                return {nb::ndarray<nb::numpy, float>(out_buf, 4, shape, owner), actual_backend};
            } else {
                size_t shape[3] = {static_cast<size_t>(N), static_cast<size_t>(H), static_cast<size_t>(W)};
                return {nb::ndarray<nb::numpy, float>(out_buf, 3, shape, owner), actual_backend};
            }
        },
        nb::arg("planes"),
        nb::arg("onnx_path"),
        nb::arg("use_gpu") = true,
        nb::arg("num_threads") = 0);
}

}  // namespace openfocus
