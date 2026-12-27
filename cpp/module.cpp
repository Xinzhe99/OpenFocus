#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include <cstdint>
#include <string>
#include <vector>

#include "canvas_engine_py.hpp"
#include "compositing_kernels_py.hpp"
#include "dtcwt_kernels_py.hpp"
#include "fast_header_scan_py.hpp"
#include "fused_saliency_simd_py.hpp"
#include "gauss_pyramid_py.hpp"
#include "gfg_kernels_py.hpp"
#include "gff_kernels_py.hpp"
#include "gpu_opencl_runtime_py.hpp"
#include "image_post_kernels_py.hpp"
#include "io_kernels_py.hpp"
#include "live_preview_kernels_py.hpp"
#include "module_bindings.hpp"
#include "mosaic_finalize_kernels_py.hpp"
#include "mosaic_kernels_py.hpp"
#include "openfocus_a_weber_py.hpp"
#include "retouch_kernels_py.hpp"
#include "simd_dispatch.hpp"
#include "stack_ops_kernels_py.hpp"
#include "stackmff_native_py.hpp"
#include "stereo_3d_kernels_py.hpp"
#include "surface_smooth_py.hpp"
#include "timeseries_kernels_py.hpp"
#include "thread_pool.hpp"

namespace nb = nanobind;

namespace {

constexpr int kAbiVersion = 2;

std::string compiler_info() {
#if defined(_MSC_VER)
    return "MSVC " + std::to_string(_MSC_VER);
#elif defined(__clang__)
    return "Clang " + std::to_string(__clang_major__) + "." + std::to_string(__clang_minor__);
#elif defined(__GNUC__)
    return "GCC " + std::to_string(__GNUC__) + "." + std::to_string(__GNUC_MINOR__);
#else
    return "Unknown C++17";
#endif
}

double parallel_sum_smoke(
    nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> arr,
    int num_threads
) {
    const int64_t height = static_cast<int64_t>(arr.shape(0));
    const int64_t width = static_cast<int64_t>(arr.shape(1));
    const float* data = arr.data();

    if (height <= 0 || width <= 0) {
        return 0.0;
    }

    const int64_t band = 64;
    const int64_t num_tasks = (height + band - 1) / band;
    std::vector<double> partials(static_cast<size_t>(num_tasks), 0.0);

    {
        nb::gil_scoped_release release;
        openfocus::parallel_bands(
            height,
            band,
            num_threads,
            [&](int64_t start, int64_t stop) {
                double local_sum = 0.0;
                for (int64_t y = start; y < stop; ++y) {
                    const float* row = data + y * width;
                    double row_sum = 0.0;
                    for (int64_t x = 0; x < width; ++x) {
                        row_sum += static_cast<double>(row[x]);
                    }
                    local_sum += row_sum;
                }
                partials[static_cast<size_t>(start / band)] = local_sum;
            }
        );
    }

    double total = 0.0;
    for (double v : partials) {
        total += v;
    }
    return total;
}

}  // namespace

NB_MODULE(_openfocus_native, m) {
    m.doc() = "OpenFocus C++17 native compute kernels";
    m.def("abi_version", []() { return kAbiVersion; });
    m.def("compiler_info", &compiler_info);
    m.def("simd_info", &openfocus::simd::simd_info);
    m.def("set_force_scalar", &openfocus::simd::set_force_scalar, nb::arg("force"));
    m.def(
        "parallel_sum_smoke",
        &parallel_sum_smoke,
        nb::arg("arr"),
        nb::arg("num_threads") = 0
    );
    openfocus::register_alignment_bindings(m);
    openfocus::register_fusion_bindings(m);
    openfocus::register_pipeline_bindings(m);
    openfocus::register_misc_bindings(m);
    openfocus::register_canvas_engine(m);
    openfocus::register_compositing_kernels(m);
    openfocus::register_dtcwt_kernels(m);
    openfocus::register_fast_header_scan(m);
    openfocus::register_gfg_kernels(m);
    openfocus::register_gff_kernels(m);
    openfocus::register_gpu_opencl_runtime(m);
    openfocus::register_io_kernels(m);
    openfocus::register_live_preview_kernels(m);
    openfocus::register_fused_saliency_kernels(m);
    openfocus::register_gauss_pyramid_kernels(m);
    openfocus::register_image_post_kernels(m);
    openfocus::register_mosaic_finalize_kernels(m);
    openfocus::register_mosaic_kernels(m);
    openfocus::register_openfocus_a_weber(m);
    openfocus::register_retouch_kernels(m);
    openfocus::register_stack_ops_kernels(m);
    openfocus::register_stackmff_native(m);
    openfocus::register_stereo_3d_kernels(m);
    openfocus::register_surface_smooth_kernels(m);
    openfocus::register_timeseries_kernels(m);
    m.def("_shutdown_thread_pool", &openfocus::shutdown_thread_pool);
    try {
        nb::module_::import_("atexit").attr("register")(m.attr("_shutdown_thread_pool"));
    } catch (...) {
    }
}
