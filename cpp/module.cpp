#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/list.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "alignment_kernels.hpp"
#include "async_pipeline.hpp"
#include "lanczos_warp.hpp"
#include "raw_kernels.hpp"
#include "ecc_solver.hpp"
#include "openfocus_ab.hpp"
#include "openfocus_c.hpp"
#include "openfocus_pipeline.hpp"
#include "background_area.hpp"
#include "bayer_ahd.hpp"
#include "simd_dispatch.hpp"
#include "thread_pool.hpp"
#include "sensor_cleanup.hpp"
#include "misc_kernels.hpp"
#include "dtcwt_kernels_py.hpp"
#include "gfg_kernels_py.hpp"
#include "gff_kernels_py.hpp"
#include "io_kernels_py.hpp"
#include "live_preview_kernels_py.hpp"
#include "openfocus_a_weber_py.hpp"
#include "fused_saliency_simd_py.hpp"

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

using ConstFloat2D = nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using ConstDouble2D = nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

std::tuple<bool, bool, bool, double> ecc_check_identical_and_stats_py(
    ConstFloat2D tpl,
    ConstFloat2D src,
    int num_threads
) {
    if (tpl.shape(0) != src.shape(0) || tpl.shape(1) != src.shape(1)
            || tpl.shape(0) <= 0 || tpl.shape(1) <= 0) {
        return {false, false, false, -2.0};
    }
    const openfocus::GrayView tv{tpl.data(), static_cast<int>(tpl.shape(0)), static_cast<int>(tpl.shape(1))};
    const openfocus::GrayView sv{src.data(), static_cast<int>(src.shape(0)), static_cast<int>(src.shape(1))};
    openfocus::IdenticalStatsResult res{};
    {
        nb::gil_scoped_release release;
        res = openfocus::ecc_check_identical_and_stats_cpp(tv, sv, num_threads);
    }
    return {res.is_finite, res.is_nonflat, res.is_identical, res.rho_ident};
}

std::tuple<double, int64_t> ecc_eval_rho_warped_py(
    ConstFloat2D tpl,
    ConstFloat2D src,
    ConstDouble2D W,
    int y0,
    int y1,
    int x0,
    int x1,
    bool all_in
) {
    if (W.shape(0) != 3 || W.shape(1) != 3) {
        throw std::invalid_argument("W must have shape (3, 3)");
    }
    double W_copy[9];
    std::memcpy(W_copy, W.data(), sizeof(double) * 9);
    const openfocus::GrayView tv{tpl.data(), static_cast<int>(tpl.shape(0)), static_cast<int>(tpl.shape(1))};
    const openfocus::GrayView sv{src.data(), static_cast<int>(src.shape(0)), static_cast<int>(src.shape(1))};
    std::tuple<double, int64_t> res;
    {
        nb::gil_scoped_release release;
        res = openfocus::ecc_eval_rho_warped_cpp(tv, sv, W_copy, y0, y1, x0, x1, all_in);
    }
    return res;
}

std::tuple<bool, double, nb::ndarray<nb::numpy, float, nb::shape<3, 3>>> ecc_refine_pyramids_py(
    const std::vector<ConstFloat2D>& tpl_pyr,
    const std::vector<ConstFloat2D>& src_pyr,
    ConstDouble2D W_init,
    double rho_ident_full,
    int max_iter,
    double eps,
    int num_threads
) {
    if (W_init.shape(0) != 3 || W_init.shape(1) != 3) {
        throw std::invalid_argument("W_init must have shape (3, 3)");
    }
    if (tpl_pyr.size() != src_pyr.size() || tpl_pyr.empty()) {
        throw std::invalid_argument("Pyramid level lists must be non-empty and equal length");
    }
    std::vector<openfocus::GrayView> tv_pyr;
    std::vector<openfocus::GrayView> sv_pyr;
    tv_pyr.reserve(tpl_pyr.size());
    sv_pyr.reserve(src_pyr.size());
    for (size_t i = 0; i < tpl_pyr.size(); ++i) {
        const auto& t = tpl_pyr[i];
        const auto& s = src_pyr[i];
        if (t.shape(0) != s.shape(0) || t.shape(1) != s.shape(1) || t.shape(0) <= 0 || t.shape(1) <= 0) {
            throw std::invalid_argument("Pyramid level shapes must match");
        }
        tv_pyr.push_back({t.data(), static_cast<int>(t.shape(0)), static_cast<int>(t.shape(1))});
        sv_pyr.push_back({s.data(), static_cast<int>(s.shape(0)), static_cast<int>(s.shape(1))});
    }
    double W_copy[9];
    std::memcpy(W_copy, W_init.data(), sizeof(double) * 9);

    bool ok = false;
    double cc = -2.0;
    std::vector<float> mat_vec;
    {
        nb::gil_scoped_release release;
        std::tie(ok, cc, mat_vec) = openfocus::ecc_refine_pyramids_cpp(
            tv_pyr, sv_pyr, W_copy, rho_ident_full, max_iter, eps, num_threads);
    }

    float* heap_buf = new float[9];
    std::memcpy(heap_buf, mat_vec.data(), sizeof(float) * 9);
    nb::capsule owner(heap_buf, [](void* p) noexcept { delete[] static_cast<float*>(p); });
    nb::ndarray<nb::numpy, float, nb::shape<3, 3>> out_arr(heap_buf, {3, 3}, owner);
    return {ok, cc, out_arr};
}

std::tuple<bool, double, nb::ndarray<nb::numpy, float, nb::shape<3, 3>>> ecc_refine_pyramids_fast_py(
    const std::vector<ConstFloat2D>& tpl_pyr,
    const std::vector<ConstFloat2D>& src_pyr,
    ConstDouble2D W_init,
    double rho_ident_full,
    int max_iter,
    double eps,
    int num_threads
) {
    if (W_init.shape(0) != 3 || W_init.shape(1) != 3) {
        throw std::invalid_argument("W_init must have shape (3, 3)");
    }
    if (tpl_pyr.size() != src_pyr.size() || tpl_pyr.empty()) {
        throw std::invalid_argument("Pyramid level lists must be non-empty and equal length");
    }
    std::vector<openfocus::GrayView> tv_pyr;
    std::vector<openfocus::GrayView> sv_pyr;
    tv_pyr.reserve(tpl_pyr.size());
    sv_pyr.reserve(src_pyr.size());
    for (size_t i = 0; i < tpl_pyr.size(); ++i) {
        const auto& t = tpl_pyr[i];
        const auto& s = src_pyr[i];
        if (t.shape(0) != s.shape(0) || t.shape(1) != s.shape(1) || t.shape(0) <= 0 || t.shape(1) <= 0) {
            throw std::invalid_argument("Pyramid level shapes must match");
        }
        tv_pyr.push_back({t.data(), static_cast<int>(t.shape(0)), static_cast<int>(t.shape(1))});
        sv_pyr.push_back({s.data(), static_cast<int>(s.shape(0)), static_cast<int>(s.shape(1))});
    }
    double W_copy[9];
    std::memcpy(W_copy, W_init.data(), sizeof(double) * 9);

    bool ok = false;
    double cc = -2.0;
    std::vector<float> mat_vec;
    {
        nb::gil_scoped_release release;
        std::tie(ok, cc, mat_vec) = openfocus::ecc_refine_pyramids_fast_cpp(
            tv_pyr, sv_pyr, W_copy, rho_ident_full, max_iter, eps, num_threads);
    }

    float* heap_buf = new float[9];
    std::memcpy(heap_buf, mat_vec.data(), sizeof(float) * 9);
    nb::capsule owner(heap_buf, [](void* p) noexcept { delete[] static_cast<float*>(p); });
    nb::ndarray<nb::numpy, float, nb::shape<3, 3>> out_arr(heap_buf, {3, 3}, owner);
    return {ok, cc, out_arr};
}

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

using AnyCpuArray = nb::ndarray<nb::device::cpu>;

template <typename T>
bool naturally_aligned(const void* p) {
    return reinterpret_cast<std::uintptr_t>(p) % alignof(T) == 0;
}
using ConstAnyCpuArray = nb::ndarray<nb::ro, nb::device::cpu>;
using U16_2D = nb::ndarray<uint16_t, nb::ndim<2>, nb::device::cpu>;
using ConstU16_2D = nb::ndarray<const uint16_t, nb::ndim<2>, nb::device::cpu>;

void of_gray_rows_py(ConstAnyCpuArray image, AnyCpuArray output, int64_t start, int64_t stop,
                     int64_t scale, bool depth_color) {
    const auto iv = make_array_view(image);
    const auto ov = make_array_view(output);
    nb::gil_scoped_release release;
    openfocus::of_gray_rows_cpp(iv, ov, start, stop, scale, depth_color);
}

void of_down2_rows_py(ConstAnyCpuArray image, AnyCpuArray output, int64_t start, int64_t stop, int64_t scale) {
    const auto iv = make_array_view(image);
    const auto ov = make_array_view(output);
    nb::gil_scoped_release release;
    openfocus::of_down2_rows_cpp(iv, ov, start, stop, scale);
}

void of_burt_laplacian_rows_py(ConstAnyCpuArray gray, ConstAnyCpuArray reduced, AnyCpuArray output,
                               int64_t start, int64_t stop) {
    const auto gv = make_array_view(gray);
    const auto rv = make_array_view(reduced);
    const auto ov = make_array_view(output);
    nb::gil_scoped_release release;
    openfocus::of_burt_laplacian_rows_cpp(gv, rv, ov, start, stop);
}

int of_select_rows_a_py(
    ConstAnyCpuArray image, ConstAnyCpuArray gray, ConstAnyCpuArray half_gray, ConstAnyCpuArray laplacians,
    int levels, AnyCpuArray best, AnyCpuArray output,
    int64_t start, int64_t stop, int64_t scale, bool first, AnyCpuArray background
) {
    const auto iv = make_array_view(image);
    const auto gv = make_array_view(gray);
    const auto hv = make_array_view(half_gray);
    const auto lv = make_array_view(laplacians);
    const auto bv = make_array_view(best);
    const auto ov = make_array_view(output);
    const auto bgv = make_array_view(background);
    nb::gil_scoped_release release;
    return openfocus::of_select_rows_a_cpp(iv, gv, hv, lv, levels, bv, ov, start, stop, scale, first, bgv);
}

void of_blend_low_response_rows_py(AnyCpuArray output, ConstAnyCpuArray best, ConstAnyCpuArray background,
                                   int64_t start, int64_t stop) {
    const auto ov = make_array_view(output);
    const auto bv = make_array_view(best);
    const auto bgv = make_array_view(background);
    nb::gil_scoped_release release;
    openfocus::of_blend_low_response_rows_cpp(ov, bv, bgv, start, stop);
}

void of_depth_axis_iir_py(
    ConstU16_2D src,
    nb::object guide_obj,
    U16_2D output,
    uint32_t q, uint32_t t, uint32_t tm, uint32_t tl,
    int64_t count, int axis, int num_threads
) {
    if (src.stride(1) != 1 || output.stride(1) != 1) {
        throw std::invalid_argument("of_depth_axis_iir requires unit x-stride");
    }
    const uint16_t* g_ptr = nullptr;
    int64_t g_sy = 0;
    if (!guide_obj.is_none()) {
        auto g_arr = nb::cast<ConstU16_2D>(guide_obj);
        if (g_arr.stride(1) != 1) {
            throw std::invalid_argument("guide must have unit x-stride");
        }
        g_ptr = g_arr.data();
        g_sy = g_arr.stride(0);
    }
    const int64_t h = static_cast<int64_t>(src.shape(0));
    const int64_t w = static_cast<int64_t>(src.shape(1));
    nb::gil_scoped_release release;
    openfocus::of_depth_axis_iir_cpp(
        src.data(), src.stride(0), g_ptr, g_sy,
        output.data(), output.stride(0), h, w,
        q, t, tm, tl, count, axis, num_threads);
}

void of_activity_rows_py(ConstU16_2D gray, ConstU16_2D fine, U16_2D out, int64_t start, int64_t stop) {
    const int64_t w = static_cast<int64_t>(gray.shape(1));
    nb::gil_scoped_release release;
    openfocus::of_activity_rows_cpp(gray.data(), gray.stride(0), fine.data(), fine.stride(0),
                                    out.data(), out.stride(0), w, start, stop);
}

void of_detail_rows_py(ConstU16_2D gray, U16_2D out, int64_t row_offset) {
    const int64_t gh = static_cast<int64_t>(gray.shape(0));
    const int64_t gw = static_cast<int64_t>(gray.shape(1));
    const int64_t oh = static_cast<int64_t>(out.shape(0));
    const int64_t ow = static_cast<int64_t>(out.shape(1));
    nb::gil_scoped_release release;
    openfocus::of_detail_rows_cpp(gray.data(), gray.stride(0), gh, gw,
                                  out.data(), out.stride(0), oh, ow, row_offset);
}

void of_smooth_detail_rows_py(ConstAnyCpuArray detail, AnyCpuArray output, int64_t start, int64_t stop) {
    const auto dv = make_array_view(detail);
    const auto ov = make_array_view(output);
    nb::gil_scoped_release release;
    openfocus::of_smooth_detail_rows_cpp(dv, ov, start, stop);
}

void of_initialize_detail_rows_py(U16_2D second, U16_2D winner, int64_t start, int64_t stop) {
    const int64_t w = static_cast<int64_t>(second.shape(1));
    nb::gil_scoped_release release;
    openfocus::of_initialize_detail_rows_cpp(second.data(), second.stride(0),
                                             winner.data(), winner.stride(0), w, start, stop);
}

void of_select_detail_rows_py(ConstU16_2D activity, U16_2D best, U16_2D second, U16_2D winner,
                              uint16_t code, int64_t start, int64_t stop) {
    const int64_t w = static_cast<int64_t>(activity.shape(1));
    nb::gil_scoped_release release;
    openfocus::of_select_detail_rows_cpp(
        activity.data(), activity.stride(0), best.data(), best.stride(0),
        second.data(), second.stride(0), winner.data(), winner.stride(0),
        w, code, start, stop);
}

void of_detail_confidence_rows_py(ConstU16_2D coarse, ConstU16_2D best, U16_2D second,
                                  int64_t start, int64_t stop) {
    const int64_t w = static_cast<int64_t>(coarse.shape(1));
    nb::gil_scoped_release release;
    openfocus::of_detail_confidence_rows_cpp(
        coarse.data(), coarse.stride(0), best.data(), best.stride(0),
        second.data(), second.stride(0), w, start, stop);
}

void of_apply_detail_rows_py(U16_2D depth, ConstU16_2D mask, ConstU16_2D winner,
                             int64_t start, int64_t stop) {
    const int64_t w = static_cast<int64_t>(depth.shape(1));
    nb::gil_scoped_release release;
    openfocus::of_apply_detail_rows_cpp(
        depth.data(), depth.stride(0), mask.data(), mask.stride(0),
        winner.data(), winner.stride(0), w, start, stop);
}

void of_initialize_activity_rows_py(ConstU16_2D activity, U16_2D depth, nb::object votes_obj,
                                    int64_t reciprocal, int64_t start, int64_t stop) {
    uint16_t* v_ptr = nullptr;
    int64_t v_sy = 0;
    if (!votes_obj.is_none()) {
        auto v_arr = nb::cast<U16_2D>(votes_obj);
        v_ptr = v_arr.data();
        v_sy = v_arr.stride(0);
    }
    const int64_t w = static_cast<int64_t>(activity.shape(1));
    nb::gil_scoped_release release;
    openfocus::of_initialize_activity_rows_cpp(
        activity.data(), activity.stride(0), depth.data(), depth.stride(0),
        v_ptr, v_sy, w, reciprocal, start, stop);
}

void of_select_activity_rows_py(ConstU16_2D activity, U16_2D best, U16_2D depth,
                                nb::object votes_obj, uint16_t code, int64_t reciprocal,
                                int64_t start, int64_t stop) {
    uint16_t* v_ptr = nullptr;
    int64_t v_sy = 0;
    if (!votes_obj.is_none()) {
        auto v_arr = nb::cast<U16_2D>(votes_obj);
        v_ptr = v_arr.data();
        v_sy = v_arr.stride(0);
    }
    const int64_t w = static_cast<int64_t>(activity.shape(1));
    nb::gil_scoped_release release;
    openfocus::of_select_activity_rows_cpp(
        activity.data(), activity.stride(0), best.data(), best.stride(0),
        depth.data(), depth.stride(0), v_ptr, v_sy, w, code, reciprocal, start, stop);
}

void of_confidence_hist_rows_py(U16_2D best, ConstU16_2D votes,
                                    nb::ndarray<int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> hist,
                                    int64_t start, int64_t stop) {
    const int64_t w = static_cast<int64_t>(best.shape(1));
    nb::gil_scoped_release release;
    openfocus::of_confidence_hist_rows_cpp(
        best.data(), best.stride(0), votes.data(), votes.stride(0),
        hist.data(), w, start, stop);
}

void of_guide_rows_py(U16_2D best,
                      nb::ndarray<const float, nb::ndim<1>, nb::c_contig, nb::device::cpu> lut,
                      int64_t start, int64_t stop) {
    const int64_t w = static_cast<int64_t>(best.shape(1));
    nb::gil_scoped_release release;
    openfocus::of_guide_rows_cpp(best.data(), best.stride(0), lut.data(), w, start, stop);
}

void of_snap_rows_py(U16_2D depth,
                     nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> lut,
                     int64_t step, int64_t start, int64_t stop) {
    const int64_t w = static_cast<int64_t>(depth.shape(1));
    nb::gil_scoped_release release;
    openfocus::of_snap_rows_cpp(depth.data(), depth.stride(0), lut.data(), w, step, start, stop);
}

void of_resample_rows_u16_py(
    ConstU16_2D src, U16_2D out,
    nb::ndarray<const int32_t, nb::ndim<2>, nb::device::cpu> v_idx,
    nb::ndarray<const float, nb::ndim<2>, nb::device::cpu> v_w,
    nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> v_cnt,
    nb::ndarray<const int32_t, nb::ndim<2>, nb::device::cpu> h_idx,
    nb::ndarray<const float, nb::ndim<2>, nb::device::cpu> h_w,
    nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> h_cnt,
    int64_t start, int64_t stop
) {
    const int64_t sw = static_cast<int64_t>(src.shape(1));
    const int64_t ow = static_cast<int64_t>(out.shape(1));
    const int64_t vt = static_cast<int64_t>(v_idx.shape(1));
    const int64_t ht = static_cast<int64_t>(h_idx.shape(1));
    nb::gil_scoped_release release;
    openfocus::of_resample_rows_u16_cpp(
        src.data(), src.stride(0), sw,
        out.data(), out.stride(0), ow,
        v_idx.data(), v_idx.stride(0), vt,
        v_w.data(), v_w.stride(0),
        v_cnt.data(),
        h_idx.data(), h_idx.stride(0), ht,
        h_w.data(), h_w.stride(0),
        h_cnt.data(),
        start, stop);
}

void of_merge_rows_py(
    AnyCpuArray accumulator, ConstAnyCpuArray image, ConstU16_2D depth,
    int64_t index, int64_t step, int64_t start, int64_t stop,
    int64_t scale, bool first, bool reverse
) {
    const auto av = make_array_view(accumulator);
    const auto iv = make_array_view(image);
    nb::gil_scoped_release release;
    openfocus::of_merge_rows_cpp(av, iv, depth.data(), depth.stride(0),
                                 index, step, start, stop, scale, first, reverse);
}

void of_active_source_rows_py(
    ConstU16_2D depth, int64_t step,
    nb::ndarray<uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> active,
    int64_t start, int64_t stop
) {
    const int64_t w = static_cast<int64_t>(depth.shape(1));
    const int64_t alen = static_cast<int64_t>(active.shape(0));
    nb::gil_scoped_release release;
    openfocus::of_active_source_rows_cpp(depth.data(), depth.stride(0), w, step,
                                         active.data(), alen, start, stop);
}

void of_output_u16_to_u8_rows_py(ConstAnyCpuArray code, AnyCpuArray output,
                                 int64_t start, int64_t stop, bool e37) {
    const auto cv = make_array_view(code);
    const auto ov = make_array_view(output);
    nb::gil_scoped_release release;
    openfocus::of_output_u16_to_u8_rows_cpp(cv, ov, start, stop, e37);
}

void of_output_u16_to_f32_rows_py(ConstAnyCpuArray code, AnyCpuArray output,
                                  int64_t start, int64_t stop, float factor) {
    const auto cv = make_array_view(code);
    const auto ov = make_array_view(output);
    nb::gil_scoped_release release;
    openfocus::of_output_u16_to_f32_rows_cpp(cv, ov, start, stop, factor);
}

void of_a_process_frame_py(
    ConstAnyCpuArray image,
    AnyCpuArray half_gray,
    AnyCpuArray laplacians,
    nb::ndarray<int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> coarse_scratch,
    int levels,
    int last_weight,
    AnyCpuArray best,
    AnyCpuArray output,
    AnyCpuArray background,
    nb::ndarray<int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> band_state,
    int64_t band,
    int64_t scale,
    bool first,
    int num_threads
) {
    const auto iv = make_array_view(image);
    const auto hgv = make_array_view(half_gray);
    const auto lv = make_array_view(laplacians);
    const auto bv = make_array_view(best);
    const auto ov = make_array_view(output);
    const auto bgv = make_array_view(background);
    const int64_t n_slots = static_cast<int64_t>(band_state.shape(0));
    nb::gil_scoped_release release;
    openfocus::of_a_process_frame_cpp(
        iv, hgv, lv, coarse_scratch.data(), levels, last_weight,
        bv, ov, bgv, band_state.data(), n_slots, band, scale, first, num_threads);
}

void of_a_blend_background_parallel_py(
    AnyCpuArray output,
    ConstAnyCpuArray best,
    ConstAnyCpuArray background,
    nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> band_state,
    int64_t band,
    int num_threads
) {
    const auto ov = make_array_view(output);
    const auto bv = make_array_view(best);
    const auto bgv = make_array_view(background);
    const int64_t n_slots = static_cast<int64_t>(band_state.shape(0));
    nb::gil_scoped_release release;
    openfocus::of_a_blend_background_parallel_cpp(
        ov, bv, bgv, band_state.data(), n_slots, band, num_threads);
}

void of_output_codes_parallel_py(
    ConstAnyCpuArray code,
    AnyCpuArray output,
    bool is_u8,
    bool e37,
    float factor,
    int num_threads
) {
    const auto cv = make_array_view(code);
    const auto ov = make_array_view(output);
    nb::gil_scoped_release release;
    openfocus::of_output_codes_parallel_cpp(cv, ov, is_u8, e37, factor, num_threads);
}

void of_b_prepare_half_and_detail_py(
    ConstAnyCpuArray source,
    U16_2D half_out,
    nb::object detail_obj,
    nb::ndarray<const int32_t, nb::ndim<2>, nb::device::cpu> v_idx,
    nb::ndarray<const float, nb::ndim<2>, nb::device::cpu> v_w,
    nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> v_cnt,
    nb::ndarray<const int32_t, nb::ndim<2>, nb::device::cpu> h_idx,
    nb::ndarray<const float, nb::ndim<2>, nb::device::cpu> h_w,
    nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> h_cnt,
    int64_t scale,
    int num_threads
) {
    if (half_out.stride(1) != 1) {
        throw std::invalid_argument("half_out must have unit x-stride");
    }
    const auto sv = make_array_view(source);
    uint16_t* det_ptr = nullptr;
    int64_t det_sy = 0;
    if (!detail_obj.is_none()) {
        auto det_arr = nb::cast<U16_2D>(detail_obj);
        if (det_arr.stride(1) != 1) {
            throw std::invalid_argument("detail_out must have unit x-stride");
        }
        det_ptr = det_arr.data();
        det_sy = det_arr.stride(0);
    }
    const int64_t hh = static_cast<int64_t>(half_out.shape(0));
    const int64_t hw = static_cast<int64_t>(half_out.shape(1));
    const int64_t vt = static_cast<int64_t>(v_idx.shape(1));
    const int64_t ht = static_cast<int64_t>(h_idx.shape(1));
    nb::gil_scoped_release release;
    openfocus::of_b_prepare_half_and_detail_cpp(
        sv, half_out.data(), half_out.stride(0), hh, hw,
        det_ptr, det_sy,
        v_idx.data(), v_idx.stride(0), vt,
        v_w.data(), v_w.stride(0), v_cnt.data(),
        h_idx.data(), h_idx.stride(0), ht,
        h_w.data(), h_w.stride(0), h_cnt.data(),
        scale, num_threads);
}

void of_b_activity_and_select_py(
    ConstU16_2D half_gray,
    U16_2D work_buf,
    nb::object detail_obj,
    U16_2D best,
    U16_2D depth,
    nb::object votes_obj,
    nb::object detail_best_obj,
    nb::object detail_second_obj,
    nb::object detail_winner_obj,
    uint32_t q_fine, uint32_t t_fine, int64_t r_fine,
    uint32_t q_coarse, uint32_t t_coarse, int64_t r_coarse,
    uint16_t code, int64_t reciprocal,
    bool first, bool preserve_detail,
    int num_threads
) {
    auto req_u16_1 = [](const auto& a, const char* msg) {
        if (a.stride(1) != 1) throw std::invalid_argument(msg);
    };
    req_u16_1(half_gray, "half_gray must have unit x-stride");
    req_u16_1(work_buf, "work_buf must have unit x-stride");
    req_u16_1(best, "best must have unit x-stride");
    req_u16_1(depth, "depth must have unit x-stride");

    const uint16_t* dp_ptr = nullptr; int64_t dp_sy = 0;
    if (!detail_obj.is_none()) {
        auto a = nb::cast<ConstU16_2D>(detail_obj);
        req_u16_1(a, "detail_plane must have unit x-stride");
        dp_ptr = a.data(); dp_sy = a.stride(0);
    }
    uint16_t* v_ptr = nullptr; int64_t v_sy = 0;
    if (!votes_obj.is_none()) {
        auto a = nb::cast<U16_2D>(votes_obj);
        req_u16_1(a, "votes must have unit x-stride");
        v_ptr = a.data(); v_sy = a.stride(0);
    }
    uint16_t* db_ptr = nullptr; int64_t db_sy = 0;
    uint16_t* ds_ptr = nullptr; int64_t ds_sy = 0;
    uint16_t* dw_ptr = nullptr; int64_t dw_sy = 0;
    if (preserve_detail) {
        auto db = nb::cast<U16_2D>(detail_best_obj);
        auto ds = nb::cast<U16_2D>(detail_second_obj);
        auto dw = nb::cast<U16_2D>(detail_winner_obj);
        req_u16_1(db, "detail_best must have unit x-stride");
        req_u16_1(ds, "detail_second must have unit x-stride");
        req_u16_1(dw, "detail_winner must have unit x-stride");
        db_ptr = db.data(); db_sy = db.stride(0);
        ds_ptr = ds.data(); ds_sy = ds.stride(0);
        dw_ptr = dw.data(); dw_sy = dw.stride(0);
    }
    const int64_t hh = static_cast<int64_t>(half_gray.shape(0));
    const int64_t hw = static_cast<int64_t>(half_gray.shape(1));
    nb::gil_scoped_release release;
    openfocus::of_b_activity_and_select_cpp(
        half_gray.data(), half_gray.stride(0),
        work_buf.data(), work_buf.stride(0),
        dp_ptr, dp_sy,
        best.data(), best.stride(0),
        depth.data(), depth.stride(0),
        v_ptr, v_sy,
        db_ptr, db_sy,
        ds_ptr, ds_sy,
        dw_ptr, dw_sy,
        hh, hw,
        q_fine, t_fine, r_fine,
        q_coarse, t_coarse, r_coarse,
        code, reciprocal, first, preserve_detail, num_threads);
}

void of_depth_post_confidence_and_hist_py(
    U16_2D best,
    nb::object votes_obj,
    nb::object detail_best_obj,
    nb::object detail_second_obj,
    nb::object hist_obj,
    int num_threads
) {
    if (best.stride(1) != 1) throw std::invalid_argument("best must have unit x-stride");
    const uint16_t* v_ptr = nullptr; int64_t v_sy = 0;
    if (!votes_obj.is_none()) {
        auto a = nb::cast<ConstU16_2D>(votes_obj);
        if (a.stride(1) != 1) throw std::invalid_argument("votes must have unit x-stride");
        v_ptr = a.data(); v_sy = a.stride(0);
    }
    const uint16_t* db_ptr = nullptr; int64_t db_sy = 0;
    uint16_t* ds_ptr = nullptr; int64_t ds_sy = 0;
    if (!detail_best_obj.is_none() && !detail_second_obj.is_none()) {
        auto db = nb::cast<ConstU16_2D>(detail_best_obj);
        auto ds = nb::cast<U16_2D>(detail_second_obj);
        if (db.stride(1) != 1 || ds.stride(1) != 1) {
            throw std::invalid_argument("detail planes must have unit x-stride");
        }
        db_ptr = db.data(); db_sy = db.stride(0);
        ds_ptr = ds.data(); ds_sy = ds.stride(0);
    }
    int64_t* h_ptr = nullptr;
    if (!hist_obj.is_none()) {
        auto h = nb::cast<nb::ndarray<int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>>(hist_obj);
        if (h.shape(0) < 65536) throw std::invalid_argument("hist must have length >= 65536");
        h_ptr = h.data();
    }
    const int64_t hh = static_cast<int64_t>(best.shape(0));
    const int64_t hw = static_cast<int64_t>(best.shape(1));
    nb::gil_scoped_release release;
    openfocus::of_depth_post_confidence_and_hist_cpp(
        best.data(), best.stride(0), v_ptr, v_sy, db_ptr, db_sy, ds_ptr, ds_sy,
        h_ptr, hh, hw, num_threads);
}

void of_depth_guide_parallel_py(
    U16_2D best,
    nb::ndarray<const float, nb::ndim<1>, nb::c_contig, nb::device::cpu> lut,
    int num_threads
) {
    if (best.stride(1) != 1) throw std::invalid_argument("best must have unit x-stride");
    const int64_t hh = static_cast<int64_t>(best.shape(0));
    const int64_t hw = static_cast<int64_t>(best.shape(1));
    nb::gil_scoped_release release;
    openfocus::of_depth_guide_parallel_cpp(best.data(), best.stride(0), lut.data(), hh, hw, num_threads);
}

void of_depth_snap_and_detail_parallel_py(
    U16_2D depth,
    nb::object snap_lut_obj,
    int64_t step,
    nb::object detail_second_obj,
    nb::object detail_winner_obj,
    int num_threads
) {
    if (depth.stride(1) != 1) throw std::invalid_argument("depth must have unit x-stride");
    const int32_t* lut_ptr = nullptr;
    if (!snap_lut_obj.is_none()) {
        auto lut = nb::cast<nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>>(snap_lut_obj);
        if (lut.shape(0) < 1025) throw std::invalid_argument("snap_lut must have length >= 1025");
        lut_ptr = lut.data();
    }
    const uint16_t* ds_ptr = nullptr; int64_t ds_sy = 0;
    const uint16_t* dw_ptr = nullptr; int64_t dw_sy = 0;
    if (!detail_second_obj.is_none() && !detail_winner_obj.is_none()) {
        auto ds = nb::cast<ConstU16_2D>(detail_second_obj);
        auto dw = nb::cast<ConstU16_2D>(detail_winner_obj);
        if (ds.stride(1) != 1 || dw.stride(1) != 1) {
            throw std::invalid_argument("detail planes must have unit x-stride");
        }
        ds_ptr = ds.data(); ds_sy = ds.stride(0);
        dw_ptr = dw.data(); dw_sy = dw.stride(0);
    }
    const int64_t hh = static_cast<int64_t>(depth.shape(0));
    const int64_t hw = static_cast<int64_t>(depth.shape(1));
    nb::gil_scoped_release release;
    openfocus::of_depth_snap_and_detail_parallel_cpp(
        depth.data(), depth.stride(0), lut_ptr, step,
        ds_ptr, ds_sy, dw_ptr, dw_sy, hh, hw, num_threads);
}

void of_resample_u16_parallel_py(
    ConstU16_2D src, U16_2D out,
    nb::ndarray<const int32_t, nb::ndim<2>, nb::device::cpu> v_idx,
    nb::ndarray<const float, nb::ndim<2>, nb::device::cpu> v_w,
    nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> v_cnt,
    nb::ndarray<const int32_t, nb::ndim<2>, nb::device::cpu> h_idx,
    nb::ndarray<const float, nb::ndim<2>, nb::device::cpu> h_w,
    nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> h_cnt,
    int num_threads
) {
    if (src.stride(1) != 1 || out.stride(1) != 1) {
        throw std::invalid_argument("src and out must have unit x-stride");
    }
    const int64_t sw = static_cast<int64_t>(src.shape(1));
    const int64_t oh = static_cast<int64_t>(out.shape(0));
    const int64_t ow = static_cast<int64_t>(out.shape(1));
    const int64_t vt = static_cast<int64_t>(v_idx.shape(1));
    const int64_t ht = static_cast<int64_t>(h_idx.shape(1));
    nb::gil_scoped_release release;
    openfocus::of_resample_u16_parallel_cpp(
        src.data(), src.stride(0), sw,
        out.data(), out.stride(0), oh, ow,
        v_idx.data(), v_idx.stride(0), vt,
        v_w.data(), v_w.stride(0), v_cnt.data(),
        h_idx.data(), h_idx.stride(0), ht,
        h_w.data(), h_w.stride(0), h_cnt.data(),
        num_threads);
}

void of_b_active_sources_parallel_py(
    ConstU16_2D depth,
    int64_t step,
    nb::ndarray<uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> active,
    nb::object tiles_obj,
    int64_t tile_size,
    int num_threads
) {
    if (depth.stride(1) != 1) throw std::invalid_argument("depth must have unit x-stride");
    uint8_t* t_ptr = nullptr;
    if (!tiles_obj.is_none()) {
        auto tiles = nb::cast<nb::ndarray<uint8_t, nb::ndim<3>, nb::c_contig, nb::device::cpu>>(tiles_obj);
        t_ptr = tiles.data();
    }
    const int64_t h = static_cast<int64_t>(depth.shape(0));
    const int64_t w = static_cast<int64_t>(depth.shape(1));
    const int64_t count = static_cast<int64_t>(active.shape(0));
    nb::gil_scoped_release release;
    openfocus::of_b_active_sources_parallel_cpp(
        depth.data(), depth.stride(0), h, w, step, active.data(), count, t_ptr, tile_size, num_threads);
}

void of_b_active_row_spans_py(
    ConstU16_2D depth,
    int64_t step,
    nb::ndarray<int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> row_min,
    nb::ndarray<int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> row_max,
    int64_t count,
    int num_threads
) {
    if (depth.stride(1) != 1) throw std::invalid_argument("depth must have unit x-stride");
    if (count < 0 || static_cast<int64_t>(row_min.shape(0)) < count
        || static_cast<int64_t>(row_max.shape(0)) < count) {
        throw std::invalid_argument("row_min and row_max must hold at least count entries");
    }
    const int64_t h = static_cast<int64_t>(depth.shape(0));
    const int64_t w = static_cast<int64_t>(depth.shape(1));
    nb::gil_scoped_release release;
    openfocus::of_b_active_row_spans_cpp(
        depth.data(), depth.stride(0), h, w, step, row_min.data(), row_max.data(), count, num_threads);
}

void of_b_merge_frame_parallel_py(
    AnyCpuArray accumulator,
    ConstAnyCpuArray image,
    ConstU16_2D depth,
    int64_t index,
    int64_t step,
    int64_t scale,
    bool first,
    nb::object frame_tiles_obj,
    int64_t tile_size,
    int num_threads
) {
    if (depth.stride(1) != 1) throw std::invalid_argument("depth must have unit x-stride");
    const auto av = make_array_view(accumulator);
    const auto iv = make_array_view(image);
    const uint8_t* ft_ptr = nullptr;
    int64_t n_tile_cols = 0;
    if (!frame_tiles_obj.is_none()) {
        auto ft = nb::cast<nb::ndarray<const uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>>(frame_tiles_obj);
        ft_ptr = ft.data();
        n_tile_cols = static_cast<int64_t>(ft.shape(1));
    }
    nb::gil_scoped_release release;
    openfocus::of_b_merge_frame_parallel_cpp(
        av, iv, depth.data(), depth.stride(0),
        index, step, scale, first, ft_ptr, n_tile_cols, tile_size, num_threads);
}

void of_pyr_down_from_raw_py(ConstAnyCpuArray source, AnyCpuArray output, AnyCpuArray scratch,
                             float factor, int64_t start, int64_t stop) {
    const auto sv = make_array_view(source);
    const auto ov = make_array_view(output);
    const auto scv = make_array_view(scratch);
    nb::gil_scoped_release release;
    openfocus::of_pyr_down_from_raw_cpp(sv, ov, scv, factor, start, stop);
}

void of_pyr_down_f32_py(ConstAnyCpuArray source, AnyCpuArray output, AnyCpuArray scratch,
                        int64_t start, int64_t stop) {
    const auto sv = make_array_view(source);
    const auto ov = make_array_view(output);
    const auto scv = make_array_view(scratch);
    nb::gil_scoped_release release;
    openfocus::of_pyr_down_f32_cpp(sv, ov, scv, start, stop);
}

void of_pyr_level0_weights_from_raw_py(ConstAnyCpuArray coarse, ConstAnyCpuArray source,
                                       U16_2D weight, AnyCpuArray scratch,
                                       float factor, int64_t start, int64_t stop) {
    if (weight.stride(1) != 1) {
        throw std::invalid_argument("weight must have unit x-stride");
    }
    const auto cv = make_array_view(coarse);
    const auto sv = make_array_view(source);
    const auto wv = make_array_view(weight);
    const auto scv = make_array_view(scratch);
    nb::gil_scoped_release release;
    openfocus::of_pyr_level0_weights_from_raw_cpp(cv, sv, wv, scv, factor, start, stop);
}

void of_pyr_level0_merge_from_raw_py(ConstAnyCpuArray coarse, ConstAnyCpuArray source,
                                     ConstU16_2D weight, AnyCpuArray accumulator, U16_2D best,
                                     nb::object winner_obj, AnyCpuArray scratch,
                                     float factor, bool first, uint16_t index,
                                     int64_t start, int64_t stop, int noise_floor = 0) {
    if (weight.stride(1) != 1 || best.stride(1) != 1) {
        throw std::invalid_argument("weight and best must have unit x-stride");
    }
    uint16_t* win_ptr = nullptr;
    int64_t win_sy = 0;
    if (!winner_obj.is_none()) {
        auto win_arr = nb::cast<U16_2D>(winner_obj);
        if (win_arr.stride(1) != 1) {
            throw std::invalid_argument("winner must have unit x-stride");
        }
        win_ptr = win_arr.data();
        win_sy = win_arr.stride(0);
    }
    const auto cv = make_array_view(coarse);
    const auto sv = make_array_view(source);
    const auto wv = make_array_view(weight);
    const auto av = make_array_view(accumulator);
    const auto bv = make_array_view(best);
    const auto scv = make_array_view(scratch);
    nb::gil_scoped_release release;
    openfocus::of_pyr_level0_merge_from_raw_cpp(
        cv, sv, wv, av, bv, win_ptr, win_sy, scv, factor, first, index, start, stop, noise_floor);
}

void of_pyr_detail_weight_f32_py(ConstAnyCpuArray coarse, AnyCpuArray target,
                                 U16_2D weight, AnyCpuArray scratch,
                                 int64_t start, int64_t stop) {
    if (weight.stride(1) != 1) {
        throw std::invalid_argument("weight must have unit x-stride");
    }
    const auto cv = make_array_view(coarse);
    const auto tv = make_array_view(target);
    const auto wv = make_array_view(weight);
    const auto scv = make_array_view(scratch);
    nb::gil_scoped_release release;
    openfocus::of_pyr_detail_weight_f32_cpp(cv, tv, wv, scv, start, stop);
}

void of_pyr_merge_f32_py(ConstAnyCpuArray detail, ConstU16_2D weight, AnyCpuArray accumulator,
                         U16_2D best, nb::object winner_obj, bool first, uint16_t index,
                         int64_t start, int64_t stop, int noise_floor = 0) {
    if (weight.stride(1) != 1 || best.stride(1) != 1) {
        throw std::invalid_argument("weight and best must have unit x-stride");
    }
    uint16_t* win_ptr = nullptr;
    int64_t win_sy = 0;
    if (!winner_obj.is_none()) {
        auto win_arr = nb::cast<U16_2D>(winner_obj);
        if (win_arr.stride(1) != 1) {
            throw std::invalid_argument("winner must have unit x-stride");
        }
        win_ptr = win_arr.data();
        win_sy = win_arr.stride(0);
    }
    const auto dv = make_array_view(detail);
    const auto wv = make_array_view(weight);
    const auto av = make_array_view(accumulator);
    const auto bv = make_array_view(best);
    nb::gil_scoped_release release;
    openfocus::of_pyr_merge_f32_cpp(dv, wv, av, bv, win_ptr, win_sy, first, index, start, stop, noise_floor);
}

void of_pyr_merge_soft_f32_py(ConstAnyCpuArray detail, ConstU16_2D weight, AnyCpuArray accumulator,
                              AnyCpuArray wsum, bool first, int64_t start, int64_t stop) {
    if (weight.stride(1) != 1 || wsum.ndim() != 2 || wsum.stride(1) != 1) {
        throw std::invalid_argument("weight and wsum must be 2D with unit x-stride");
    }
    const auto dv = make_array_view(detail);
    const auto wv = make_array_view(weight);
    const auto av = make_array_view(accumulator);
    const auto wsv = make_array_view(wsum);
    nb::gil_scoped_release release;
    openfocus::of_pyr_merge_soft_f32_cpp(dv, wv, av, wsv, first, start, stop);
}

void of_pyr_reconstruct_f32_py(ConstAnyCpuArray coarse, AnyCpuArray target, AnyCpuArray scratch,
                               int64_t start, int64_t stop) {
    const auto cv = make_array_view(coarse);
    const auto tv = make_array_view(target);
    const auto scv = make_array_view(scratch);
    nb::gil_scoped_release release;
    openfocus::of_pyr_reconstruct_f32_cpp(cv, tv, scv, start, stop);
}

void of_pyr_output_f32_py(ConstAnyCpuArray source, AnyCpuArray output, bool is_u8,
                          int64_t start, int64_t stop) {
    const auto sv = make_array_view(source);
    const auto ov = make_array_view(output);
    nb::gil_scoped_release release;
    openfocus::of_pyr_output_f32_cpp(sv, ov, is_u8, start, stop);
}

using F32_2D = nb::ndarray<float, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

inline void validate_pyr_scratch_pool(
    F32_2D scratch_pool,
    int64_t height,
    int64_t width,
    int64_t channels,
    int num_threads
) {
    const int64_t need_slots = std::max<int64_t>(1, num_threads);
    const int64_t need_floats = openfocus::of_pyr_worker_scratch_floats(height, width, channels);
    if (static_cast<int64_t>(scratch_pool.shape(0)) < need_slots
            || static_cast<int64_t>(scratch_pool.shape(1)) < need_floats) {
        throw std::invalid_argument("scratch_pool is too small for pyramid dimensions/threads");
    }
}

int64_t of_pyr_worker_scratch_floats_py(int64_t height, int64_t width, int64_t channels) {
    return openfocus::of_pyr_worker_scratch_floats(height, width, channels);
}

void of_pyr_normalize_parallel_py(
    ConstAnyCpuArray source,
    AnyCpuArray output,
    float factor,
    int num_threads
) {
    const auto sv = make_array_view(source);
    const auto ov = make_array_view(output);
    nb::gil_scoped_release release;
    openfocus::of_pyr_normalize_parallel_cpp(sv, ov, factor, num_threads);
}

void of_pyr_process_level0_raw_py(
    ConstAnyCpuArray source,
    AnyCpuArray coarse0,
    AnyCpuArray accumulator0,
    U16_2D best0,
    nb::object weight0_obj,
    nb::object winner_obj,
    F32_2D scratch_pool,
    float factor,
    bool first,
    uint16_t index,
    uint32_t q,
    uint32_t t,
    int64_t filter_count,
    int num_threads,
    int noise_floor = 0
) {
    if (best0.stride(1) != 1) {
        throw std::invalid_argument("best0 must have unit x-stride");
    }
    openfocus::ArrayView wv{};
    const openfocus::ArrayView* wv_ptr = nullptr;
    if (!weight0_obj.is_none()) {
        auto w_arr = nb::cast<U16_2D>(weight0_obj);
        if (w_arr.stride(1) != 1) {
            throw std::invalid_argument("weight0 must have unit x-stride");
        }
        wv = make_array_view(w_arr);
        wv_ptr = &wv;
    } else if (q > 0 && !first) {
        throw std::invalid_argument("weight0 is required when q > 0 and not first");
    }
    uint16_t* win_ptr = nullptr;
    int64_t win_sy = 0;
    if (!winner_obj.is_none()) {
        auto win_arr = nb::cast<U16_2D>(winner_obj);
        if (win_arr.stride(1) != 1) {
            throw std::invalid_argument("winner must have unit x-stride");
        }
        win_ptr = win_arr.data();
        win_sy = win_arr.stride(0);
    }
    const auto sv = make_array_view(source);
    const auto cv = make_array_view(coarse0);
    const auto av = make_array_view(accumulator0);
    const auto bv = make_array_view(best0);
    validate_pyr_scratch_pool(scratch_pool, av.shape[0], av.shape[1], av.shape[2], num_threads);
    float* sp_ptr = scratch_pool.data();
    const int64_t sp_stride = static_cast<int64_t>(scratch_pool.shape(1));
    nb::gil_scoped_release release;
    openfocus::of_pyr_process_level0_raw_cpp(
        sv, cv, av, bv, wv_ptr, win_ptr, win_sy, sp_ptr, sp_stride,
        factor, first, index, q, t, filter_count, num_threads, noise_floor);
}

void of_pyr_process_level_f32_py(
    AnyCpuArray fine,
    AnyCpuArray coarse,
    AnyCpuArray accumulator,
    U16_2D best,
    nb::object weight_obj,
    nb::object winner_obj,
    F32_2D scratch_pool,
    bool first,
    uint16_t index,
    uint32_t q,
    uint32_t t,
    int64_t filter_count,
    int num_threads,
    int noise_floor = 0
) {
    if (best.stride(1) != 1) {
        throw std::invalid_argument("best must have unit x-stride");
    }
    openfocus::ArrayView wv{};
    const openfocus::ArrayView* wv_ptr = nullptr;
    if (!weight_obj.is_none()) {
        auto w_arr = nb::cast<U16_2D>(weight_obj);
        if (w_arr.stride(1) != 1) {
            throw std::invalid_argument("weight must have unit x-stride");
        }
        wv = make_array_view(w_arr);
        wv_ptr = &wv;
    } else if (q > 0 && !first) {
        throw std::invalid_argument("weight is required when q > 0 and not first");
    }
    uint16_t* win_ptr = nullptr;
    int64_t win_sy = 0;
    if (!winner_obj.is_none()) {
        auto win_arr = nb::cast<U16_2D>(winner_obj);
        if (win_arr.stride(1) != 1) {
            throw std::invalid_argument("winner must have unit x-stride");
        }
        win_ptr = win_arr.data();
        win_sy = win_arr.stride(0);
    }
    const auto fv = make_array_view(fine);
    const auto cv = make_array_view(coarse);
    const auto av = make_array_view(accumulator);
    const auto bv = make_array_view(best);
    validate_pyr_scratch_pool(scratch_pool, fv.shape[0], fv.shape[1], fv.shape[2], num_threads);
    float* sp_ptr = scratch_pool.data();
    const int64_t sp_stride = static_cast<int64_t>(scratch_pool.shape(1));
    nb::gil_scoped_release release;
    openfocus::of_pyr_process_level_f32_cpp(
        fv, cv, av, bv, wv_ptr, win_ptr, win_sy, sp_ptr, sp_stride,
        first, index, q, t, filter_count, num_threads, noise_floor);
}

void of_pyr_pool_weight_2x2_py(ConstAnyCpuArray src_w, AnyCpuArray dst_w, int num_threads) {
    const auto sv = make_array_view(src_w);
    const auto dv = make_array_view(dst_w);
    if (sv.ndim != 2 || dv.ndim != 2 || sv.stride[1] != 1 || dv.stride[1] != 1
            || !dv.is_float || dv.itemsize != 4
            || !((sv.is_float && sv.itemsize == 4) || (!sv.is_float && sv.itemsize == 2))) {
        throw std::invalid_argument("of_pyr_pool_weight_2x2 expects 2D u16/f32 src and 2D f32 dst with unit x-stride");
    }
    nb::gil_scoped_release release;
    openfocus::of_pyr_pool_weight_2x2_cpp(sv, dv, num_threads);
}

void of_pyr_process_guided_level_f32_py(
    ConstAnyCpuArray fine,
    AnyCpuArray coarse,
    ConstAnyCpuArray prev_w,
    AnyCpuArray cur_w,
    AnyCpuArray accumulator,
    AnyCpuArray best,
    F32_2D scratch_pool,
    bool first,
    int num_threads
) {
    const auto fv = make_array_view(fine);
    const auto cv = make_array_view(coarse);
    const auto pv = make_array_view(prev_w);
    const auto wv = make_array_view(cur_w);
    const auto av = make_array_view(accumulator);
    const auto bv = make_array_view(best);
    if (pv.ndim != 2 || wv.ndim != 2 || bv.ndim != 2
            || pv.stride[1] != 1 || wv.stride[1] != 1 || bv.stride[1] != 1
            || !wv.is_float || wv.itemsize != 4 || !bv.is_float || bv.itemsize != 4
            || !((pv.is_float && pv.itemsize == 4) || (!pv.is_float && pv.itemsize == 2))) {
        throw std::invalid_argument("of_pyr_process_guided_level_f32 expects 2D u16/f32 prev_w and f32 cur_w/best");
    }
    validate_pyr_scratch_pool(scratch_pool, fv.shape[0], fv.shape[1], fv.shape[2], num_threads);
    float* sp_ptr = scratch_pool.data();
    const int64_t sp_stride = static_cast<int64_t>(scratch_pool.shape(1));
    nb::gil_scoped_release release;
    openfocus::of_pyr_process_guided_level_f32_cpp(
        fv, cv, pv, wv, av, bv, sp_ptr, sp_stride, first, num_threads);
}

void of_pyr_reconstruct_level_f32_py(
    ConstAnyCpuArray coarse,
    AnyCpuArray target,
    F32_2D scratch_pool,
    int num_threads
) {
    const auto cv = make_array_view(coarse);
    const auto tv = make_array_view(target);
    validate_pyr_scratch_pool(scratch_pool, tv.shape[0], tv.shape[1], tv.shape[2], num_threads);
    float* sp_ptr = scratch_pool.data();
    const int64_t sp_stride = static_cast<int64_t>(scratch_pool.shape(1));
    nb::gil_scoped_release release;
    openfocus::of_pyr_reconstruct_level_f32_cpp(cv, tv, sp_ptr, sp_stride, num_threads);
}

void of_pyr_reconstruct_and_output_py(
    ConstAnyCpuArray coarse,
    ConstAnyCpuArray detail,
    AnyCpuArray output,
    bool is_u8,
    F32_2D scratch_pool,
    int num_threads
) {
    const auto cv = make_array_view(coarse);
    const auto dv = make_array_view(detail);
    const auto ov = make_array_view(output);
    validate_pyr_scratch_pool(scratch_pool, dv.shape[0], dv.shape[1], dv.shape[2], num_threads);
    float* sp_ptr = scratch_pool.data();
    const int64_t sp_stride = static_cast<int64_t>(scratch_pool.shape(1));
    nb::gil_scoped_release release;
    openfocus::of_pyr_reconstruct_and_output_cpp(cv, dv, ov, is_u8, sp_ptr, sp_stride, num_threads);
}

void of_pyr_output_parallel_f32_py(
    ConstAnyCpuArray source,
    AnyCpuArray output,
    bool is_u8,
    int num_threads
) {
    const auto sv = make_array_view(source);
    const auto ov = make_array_view(output);
    nb::gil_scoped_release release;
    openfocus::of_pyr_output_parallel_f32_cpp(sv, ov, is_u8, num_threads);
}

openfocus::ArrayView optional_array_view(const nb::object& obj, const char* msg) {
    if (obj.is_none()) {
        return openfocus::ArrayView{};
    }
    auto arr = nb::cast<AnyCpuArray>(obj);
    (void)msg;
    return make_array_view(arr);
}

void of_pyr_process_frame_raw_py(
    ConstAnyCpuArray source,
    nb::object rolling0_obj,
    nb::object rolling1_obj,
    const std::vector<AnyCpuArray>& accumulators,
    const std::vector<AnyCpuArray>& best,
    const std::vector<AnyCpuArray>& guided_w,
    nb::object weight0_obj,
    AnyCpuArray coarsest,
    AnyCpuArray coarsest_w,
    nb::object winner_obj,
    F32_2D scratch_pool,
    float factor,
    bool first,
    uint16_t index,
    uint32_t q,
    uint32_t t,
    int64_t filter_count,
    int num_threads,
    int noise_floor = 0
) {
    if (!(source.dtype() == nb::dtype<uint8_t>() || source.dtype() == nb::dtype<uint16_t>())) {
        throw std::invalid_argument("of_pyr_process_frame_raw expects uint8 or uint16 source");
    }
    if (source.ndim() != 3) {
        throw std::invalid_argument("of_pyr_process_frame_raw expects an HxWxC source");
    }
    if (accumulators.empty() || accumulators.size() != best.size()) {
        throw std::invalid_argument("of_pyr_process_frame_raw expects matching level buffer lists");
    }
    const auto sv = make_array_view(source);
    auto read_rolling = [](const nb::object& obj, const char* msg) {
        if (obj.is_none()) {
            throw std::invalid_argument(msg);
        }
        auto arr = nb::cast<AnyCpuArray>(obj);
        auto view = make_array_view(arr);
        if (view.ndim != 1 || !view.is_float || view.itemsize != 4 || view.stride[0] != 1) {
            throw std::invalid_argument(msg);
        }
        return view;
    };
    auto rolling0 = rolling0_obj.is_none() ? openfocus::ArrayView{}
        : read_rolling(rolling0_obj, "rolling0 must be a contiguous float32 1D array");
    auto rolling1 = read_rolling(rolling1_obj, "rolling1 must be a contiguous float32 1D array");
    std::vector<openfocus::ArrayView> acc_views;
    std::vector<openfocus::ArrayView> best_views;
    std::vector<openfocus::ArrayView> guided_views;
    acc_views.reserve(accumulators.size());
    best_views.reserve(best.size());
    for (size_t i = 0; i < accumulators.size(); ++i) {
        auto av = make_array_view(accumulators[i]);
        if (av.ndim != 3 || !av.is_float || av.itemsize != 4) {
            throw std::invalid_argument("accumulators must be float32 3D arrays");
        }
        acc_views.push_back(av);
        auto bv = make_array_view(best[i]);
        if (bv.ndim != 2 || bv.stride[1] != 1) {
            throw std::invalid_argument("best arrays must be 2D with unit x-stride");
        }
        if (i == 0) {
            if (bv.is_float || bv.itemsize != 2) {
                throw std::invalid_argument("level0 best array must be uint16");
            }
        } else if (!bv.is_float || bv.itemsize != 4) {
            throw std::invalid_argument("guided best arrays must be float32");
        }
        best_views.push_back(bv);
    }
    for (const auto& item : guided_w) {
        auto gv = make_array_view(item);
        if (gv.ndim != 1 || !gv.is_float || gv.itemsize != 4 || gv.stride[0] != 1) {
            throw std::invalid_argument("guided weights must be contiguous float32 1D arrays");
        }
        guided_views.push_back(gv);
    }
    auto weight0_view = optional_array_view(weight0_obj, "weight0 must be uint16 2D");
    const openfocus::ArrayView* weight0_ptr = nullptr;
    if (!weight0_obj.is_none()) {
        if (weight0_view.ndim != 2 || weight0_view.is_float || weight0_view.itemsize != 2
                || weight0_view.stride[1] != 1) {
            throw std::invalid_argument("weight0 must be uint16 2D with unit x-stride");
        }
        weight0_ptr = &weight0_view;
    }
    const auto cv = make_array_view(coarsest);
    const auto cwv = make_array_view(coarsest_w);
    if (cv.ndim != 3 || !cv.is_float || cv.itemsize != 4) {
        throw std::invalid_argument("coarsest must be float32 3D");
    }
    if (cwv.ndim != 2 || !cwv.is_float || cwv.itemsize != 4) {
        throw std::invalid_argument("coarsest_w must be float32 2D");
    }
    uint16_t* win_ptr = nullptr;
    int64_t win_sy = 0;
    if (!winner_obj.is_none()) {
        auto win_view = optional_array_view(winner_obj, "winner must be uint16 2D");
        if (win_view.ndim != 2 || win_view.is_float || win_view.itemsize != 2
                || win_view.stride[1] != 1) {
            throw std::invalid_argument("winner must be uint16 2D with unit x-stride");
        }
        win_ptr = static_cast<uint16_t*>(win_view.data);
        win_sy = win_view.stride[0];
    }
    validate_pyr_scratch_pool(scratch_pool, acc_views[0].shape[0], acc_views[0].shape[1],
                              acc_views[0].shape[2], num_threads);
    float* sp_ptr = scratch_pool.data();
    const int64_t sp_stride = static_cast<int64_t>(scratch_pool.shape(1));
    nb::gil_scoped_release release;
    openfocus::of_pyr_process_frame_raw_cpp(
        sv, rolling0, rolling1, acc_views.data(), best_views.data(),
        guided_views.empty() ? nullptr : guided_views.data(),
        static_cast<int64_t>(acc_views.size()), weight0_ptr, cv, cwv,
        win_ptr, win_sy, sp_ptr, sp_stride, factor, first, index,
        q, t, filter_count, num_threads, noise_floor);
}

void of_table_rows_py(ConstAnyCpuArray image, ConstAnyCpuArray table, AnyCpuArray output,
                      int64_t start, int64_t stop) {
    const auto iv = make_array_view(image);
    const auto tv = make_array_view(table);
    const auto ov = make_array_view(output);
    nb::gil_scoped_release release;
    openfocus::of_table_rows_cpp(iv, tv, ov, start, stop);
}

void of_fill_half_axis_py(
    int64_t source_length,
    nb::ndarray<int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> indices,
    nb::ndarray<float, nb::ndim<2>, nb::c_contig, nb::device::cpu> weights,
    nb::ndarray<int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> counts
) {
    if (indices.shape(1) != 8 || weights.shape(1) != 8
            || indices.shape(0) != weights.shape(0)
            || indices.shape(0) != counts.shape(0)) {
        throw std::invalid_argument("Invalid half axis plan buffers");
    }
    const int64_t target_length = static_cast<int64_t>(indices.shape(0));
    nb::gil_scoped_release release;
    openfocus::of_fill_half_axis_cpp(
        source_length, target_length, indices.data(), weights.data(), counts.data());
}

void of_fill_linear_axis_py(
    int64_t source_length,
    nb::ndarray<int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> indices,
    nb::ndarray<float, nb::ndim<2>, nb::c_contig, nb::device::cpu> weights,
    nb::ndarray<int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> counts
) {
    if (indices.shape(1) != 2 || weights.shape(1) != 2
            || indices.shape(0) != weights.shape(0)
            || indices.shape(0) != counts.shape(0)) {
        throw std::invalid_argument("Invalid linear axis plan buffers");
    }
    const int64_t target_length = static_cast<int64_t>(indices.shape(0));
    nb::gil_scoped_release release;
    openfocus::of_fill_linear_axis_cpp(
        source_length, target_length, indices.data(), weights.data(), counts.data());
}

double of_exposure_mean_py(ConstAnyCpuArray image, bool normalize_uint16, int num_threads) {
    const auto iv = make_array_view(image);
    nb::gil_scoped_release release;
    return openfocus::of_exposure_mean_cpp(iv, normalize_uint16, num_threads);
}

std::tuple<double, double, double> of_exposure_u16_rgb_sums_py(
    nb::ndarray<const uint16_t, nb::ndim<3>, nb::device::cpu> image
) {
    const auto view = make_array_view(image);
    if (view.shape[2] < 3) {
        throw std::invalid_argument("Expected at least three color channels");
    }
    double sums[3] = {};
    nb::gil_scoped_release release;
    openfocus::of_exposure_u16_rgb_sums_cpp(view, sums);
    return {sums[0], sums[1], sums[2]};
}

void of_apply_exposure_gain_py(ConstAnyCpuArray image, AnyCpuArray output, float gain,
                               int64_t start, int64_t stop, int num_threads) {
    const auto iv = make_array_view(image);
    const auto ov = make_array_view(output);
    nb::gil_scoped_release release;
    openfocus::of_apply_exposure_gain_cpp(iv, ov, gain, start, stop, num_threads);
}

void of_quantize_output_py(ConstAnyCpuArray src, AnyCpuArray dst, bool is_16bit, int num_threads) {
    const auto sv = make_array_view(src);
    const auto dv = make_array_view(dst);
    nb::gil_scoped_release release;
    openfocus::of_quantize_output_cpp(sv, dv, is_16bit, num_threads);
}

void of_tile_accumulate_py(AnyCpuArray acc, AnyCpuArray weight_acc,
                           ConstAnyCpuArray tile, ConstAnyCpuArray weight2d,
                           int64_t x0, int64_t y0, int num_threads) {
    const auto av = make_array_view(acc);
    const auto wav = make_array_view(weight_acc);
    const auto tv = make_array_view(tile);
    const auto w2v = make_array_view(weight2d);
    nb::gil_scoped_release release;
    openfocus::of_tile_accumulate_cpp(av, wav, tv, w2v, x0, y0, num_threads);
}

void of_tile_finalize_py(ConstAnyCpuArray acc, ConstAnyCpuArray weight_acc,
                         AnyCpuArray out, int64_t start, int64_t stop) {
    const auto av = make_array_view(acc);
    const auto wav = make_array_view(weight_acc);
    const auto ov = make_array_view(out);
    nb::gil_scoped_release release;
    openfocus::of_tile_finalize_cpp(av, wav, ov, start, stop);
}

using ConstF32_1D = nb::ndarray<const float, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using ConstI64_1D = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using I64_1D = nb::ndarray<int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using F32_1D = nb::ndarray<float, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using ConstF64_2D = nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using F64_2D = nb::ndarray<double, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

void of_align_swap_rgb_to_bgr_rows_py(ConstAnyCpuArray src, AnyCpuArray dst,
                                      int64_t y_start, int64_t y_stop) {
    const auto sv = make_array_view(src);
    const auto dv = make_array_view(dst);
    nb::gil_scoped_release release;
    openfocus::of_align_swap_rgb_to_bgr_rows_cpp(sv, dv, y_start, y_stop);
}

void of_align_swap_bgr_inplace_rows_py(AnyCpuArray arr, int64_t y_start, int64_t y_stop) {
    const auto av = make_array_view(arr);
    nb::gil_scoped_release release;
    openfocus::of_align_swap_bgr_inplace_rows_cpp(av, y_start, y_stop);
}

void of_align_gray16_rows_py(ConstAnyCpuArray image, AnyCpuArray out,
                             int64_t y_start, int64_t y_stop) {
    const auto iv = make_array_view(image);
    const auto ov = make_array_view(out);
    nb::gil_scoped_release release;
    openfocus::of_align_gray16_rows_cpp(iv, ov, y_start, y_stop);
}

void of_align_down_half_rows_py(ConstAnyCpuArray src, AnyCpuArray out,
                                int64_t oy_start, int64_t oy_stop) {
    const auto sv = make_array_view(src);
    const auto ov = make_array_view(out);
    nb::gil_scoped_release release;
    openfocus::of_align_down_half_rows_cpp(sv, ov, oy_start, oy_stop);
}

void of_align_blur5_py(ConstU16_2D src, U16_2D dst) {
    if (src.shape(0) < 5 || src.shape(1) < 5 ||
        src.shape(0) != dst.shape(0) || src.shape(1) != dst.shape(1)) {
        throw std::invalid_argument("Expected matching images of at least 5 by 5 pixels");
    }
    const auto sv = make_array_view(src);
    const auto dv = make_array_view(dst);
    nb::gil_scoped_release release;
    openfocus::of_align_blur5_cpp(sv, dv);
}

void of_align_sample_gradient_py(ConstU16_2D image, ConstF32_1D u, ConstF32_1D v, F64_2D out) {
    if (image.shape(0) < 2 || image.shape(1) < 2 || u.shape(0) != v.shape(0) ||
        out.shape(0) != 3 || out.shape(1) != u.shape(0)) {
        throw std::invalid_argument("Expected a 2D image, paired coordinates and a 3 by N result");
    }
    const auto iv = make_array_view(image);
    nb::gil_scoped_release release;
    openfocus::of_align_sample_gradient_cpp(iv, u.data(), v.data(), u.shape(0), out.data());
}

void of_align_fast_downsize_u16_rows_py(ConstAnyCpuArray img, AnyCpuArray out,
                                        int64_t oy_start, int64_t oy_stop) {
    const auto iv = make_array_view(img);
    const auto ov = make_array_view(out);
    nb::gil_scoped_release release;
    openfocus::of_align_fast_downsize_u16_rows_cpp(iv, ov, oy_start, oy_stop);
}

void of_align_warp_int_rows_py(ConstAnyCpuArray image, AnyCpuArray out,
                               float dx, float dy,
                               int64_t y_start, int64_t y_stop, bool bgr_rev) {
    const auto iv = make_array_view(image);
    const auto ov = make_array_view(out);
    nb::gil_scoped_release release;
    openfocus::of_align_warp_int_rows_cpp(iv, ov, dx, dy, y_start, y_stop, bgr_rev);
}

void of_lanczos4_warp_rows_py(ConstAnyCpuArray src, AnyCpuArray dst,
                             ConstAnyCpuArray minv, ConstAnyCpuArray wtab,
                             int64_t row_start, int64_t row_stop, bool allow_simd,
                             nb::ndarray<const uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> tiles,
                             int64_t tile_size) {
    if (minv.dtype() != nb::dtype<double>() || minv.size() != 9 || minv.ndim() != 1 || minv.stride(0) != 1) {
        throw std::invalid_argument("lanczos4 warp: minv must be 9 contiguous float64 values");
    }
    const bool u8 = src.dtype() == nb::dtype<uint8_t>();
    if ((!u8 && src.dtype() != nb::dtype<uint16_t>()) || dst.dtype() != src.dtype()) {
        throw std::invalid_argument("lanczos4 warp: matching uint8 or uint16 images required");
    }
    if (wtab.dtype() != (u8 ? nb::dtype<int16_t>() : nb::dtype<float>()) || wtab.ndim() != 2
            || wtab.shape(0) != 1024 || wtab.shape(1) != 64 || wtab.stride(1) != 1 || wtab.stride(0) != 64) {
        throw std::invalid_argument("lanczos4 warp: a matching contiguous 1024x64 weight table is required");
    }
    if ((!u8 && (!naturally_aligned<uint16_t>(src.data()) || !naturally_aligned<uint16_t>(dst.data())))
            || !naturally_aligned<double>(minv.data())
            || !(u8 ? naturally_aligned<int16_t>(wtab.data()) : naturally_aligned<float>(wtab.data()))) {
        throw std::invalid_argument("lanczos4 warp: arrays must be aligned to their element size");
    }
    const auto sv = make_array_view(src);
    const auto dv = make_array_view(dst);
    const auto* m = static_cast<const double*>(minv.data());
    const auto* w = wtab.data();
    const auto* mask = tiles.is_valid() ? tiles.data() : nullptr;
    if (tiles.is_valid() && (!mask || dv.shape[0] < 16 || dv.shape[1] < 1 || tile_size <= 0 || tile_size % 64
            || tiles.shape(0) != static_cast<size_t>(1 + (dv.shape[0] - 1) / tile_size)
            || tiles.shape(1) != static_cast<size_t>(1 + (dv.shape[1] - 1) / tile_size))) {
        throw std::invalid_argument("lanczos4 warp: tile mask must cover the output in whole 64-column blocks");
    }
    nb::gil_scoped_release release;
    openfocus::of_lanczos4_warp_rows_cpp(sv, dv, m, w, row_start, row_stop, allow_simd, mask, tile_size);
}

void of_align_warp_alignment_int_rows_py(
    ConstAnyCpuArray image, AnyCpuArray out,
    float tx, float ty, float cx, float cy,
    float p08, float p0c, float p18, float p1c,
    int64_t y_start, int64_t y_stop, bool bgr_rev
) {
    const auto iv = make_array_view(image);
    const auto ov = make_array_view(out);
    nb::gil_scoped_release release;
    openfocus::of_align_warp_alignment_int_rows_cpp(
        iv, ov, tx, ty, cx, cy, p08, p0c, p18, p1c, y_start, y_stop, bgr_rev);
}

void of_align_warp_alignment_float_rows_py(
    ConstAnyCpuArray image, AnyCpuArray out,
    float tx, float ty, float cx, float cy,
    float p08, float p0c, float p18, float p1c,
    int64_t y_start, int64_t y_stop
) {
    const auto iv = make_array_view(image);
    const auto ov = make_array_view(out);
    nb::gil_scoped_release release;
    openfocus::of_align_warp_alignment_float_rows_cpp(
        iv, ov, tx, ty, cx, cy, p08, p0c, p18, p1c, y_start, y_stop);
}

void of_align_valid_mask_rows_py(
    nb::ndarray<uint8_t, nb::ndim<2>, nb::device::cpu> mask,
    int64_t h, int64_t w,
    float tx, float ty, float cx, float cy,
    float p08, float p0c, float p18, float p1c,
    int64_t y_start, int64_t y_stop
) {
    uint8_t* ptr = mask.data();
    const int64_t sy = static_cast<int64_t>(mask.stride(0));
    const int64_t sx = static_cast<int64_t>(mask.stride(1));
    nb::gil_scoped_release release;
    openfocus::of_align_valid_mask_rows_cpp(
        ptr, sy, sx, h, w, tx, ty, cx, cy, p08, p0c, p18, p1c, y_start, y_stop);
}

std::tuple<float, float, bool> of_align_refine_level_py(
    ConstU16_2D a, ConstU16_2D b,
    float c_dx, float c_dy, double half, double step, int64_t crop
) {
    const auto av = make_array_view(a);
    const auto bv = make_array_view(b);
    nb::gil_scoped_release release;
    return openfocus::of_align_refine_level_cpp(av, bv, c_dx, c_dy, half, step, crop);
}

void of_align_score_chunk_u16_slice_py(
    ConstU16_2D ref, ConstU16_2D img_b,
    ConstF32_1D xs, ConstF32_1D ys,
    ConstF32_1D p08, ConstF32_1D p0c, ConstF32_1D p18, ConstF32_1D p1c,
    ConstF32_1D tx, ConstF32_1D ty, ConstF32_1D cx, ConstF32_1D cy,
    ConstI64_1D idx, int64_t k_start, int64_t k_stop,
    I64_1D ssum, I64_1D ssq, I64_1D cnt
) {
    const auto rv = make_array_view(ref);
    const auto bv = make_array_view(img_b);
    const float* xs_p = xs.data();
    const int64_t nxx = static_cast<int64_t>(xs.shape(0));
    const float* ys_p = ys.data();
    const int64_t nyy = static_cast<int64_t>(ys.shape(0));
    const float* p08_p = p08.data();
    const float* p0c_p = p0c.data();
    const float* p18_p = p18.data();
    const float* p1c_p = p1c.data();
    const float* tx_p = tx.data();
    const float* ty_p = ty.data();
    const float* cx_p = cx.data();
    const float* cy_p = cy.data();
    const int64_t* idx_p = idx.data();
    int64_t* ssum_p = ssum.data();
    int64_t* ssq_p = ssq.data();
    int64_t* cnt_p = cnt.data();
    nb::gil_scoped_release release;
    openfocus::of_align_score_chunk_u16_slice_cpp(
        rv, bv, xs_p, nxx, ys_p, nyy,
        p08_p, p0c_p, p18_p, p1c_p, tx_p, ty_p, cx_p, cy_p,
        idx_p, k_start, k_stop, ssum_p, ssq_p, cnt_p);
}

void of_align_score_grid_4d_slice_py(
    ConstU16_2D ref, ConstU16_2D img_b,
    ConstF32_1D xs, ConstF32_1D ys,
    float tx0, float ty0,
    ConstF32_1D cx_tab, ConstF32_1D cy_tab,
    ConstAnyCpuArray p08_tab, ConstAnyCpuArray p18_tab,
    int64_t n0, int64_t n1, int64_t n2, int64_t n3,
    int64_t k_start, int64_t k_stop,
    I64_1D out_best_k, F32_1D out_best_sc, int64_t slot
) {
    const auto rv = make_array_view(ref);
    const auto bv = make_array_view(img_b);
    const auto p08v = make_array_view(p08_tab);
    const auto p18v = make_array_view(p18_tab);
    const float* xs_p = xs.data();
    const int64_t nxx = static_cast<int64_t>(xs.shape(0));
    const float* ys_p = ys.data();
    const int64_t nyy = static_cast<int64_t>(ys.shape(0));
    const float* cx_p = cx_tab.data();
    const float* cy_p = cy_tab.data();
    int64_t* bk_p = out_best_k.data();
    float* bsc_p = out_best_sc.data();
    nb::gil_scoped_release release;
    openfocus::of_align_score_grid_4d_slice_cpp(
        rv, bv, xs_p, nxx, ys_p, nyy, tx0, ty0, cx_p, cy_p, p08v, p18v,
        n0, n1, n2, n3, k_start, k_stop, bk_p, bsc_p, slot);
}

nb::tuple of_align_score_grid_4d_parallel_py(
    ConstU16_2D ref, ConstU16_2D img_b,
    ConstF32_1D xs, ConstF32_1D ys,
    float tx0, float ty0,
    ConstF32_1D cx_tab, ConstF32_1D cy_tab,
    ConstAnyCpuArray p08_tab, ConstAnyCpuArray p18_tab,
    int64_t n0, int64_t n1, int64_t n2, int64_t n3,
    int64_t k_start, int64_t k_stop, int num_threads
) {
    const auto rv = make_array_view(ref);
    const auto bv = make_array_view(img_b);
    const auto p08v = make_array_view(p08_tab);
    const auto p18v = make_array_view(p18_tab);
    const float* xs_p = xs.data();
    const float* ys_p = ys.data();
    const float* cx_p = cx_tab.data();
    const float* cy_p = cy_tab.data();
    const int64_t nxx = static_cast<int64_t>(xs.shape(0));
    const int64_t nyy = static_cast<int64_t>(ys.shape(0));
    std::pair<int64_t, float> res;
    {
        nb::gil_scoped_release release;
        res = openfocus::of_align_score_grid_4d_parallel_cpp(
            rv, bv, xs_p, nxx, ys_p, nyy, tx0, ty0, cx_p, cy_p, p08v, p18v,
            n0, n1, n2, n3, k_start, k_stop, num_threads);
    }
    return nb::make_tuple(res.first, res.second);
}

bool of_align_perspective_has_rounding_edge_py(
    ConstF64_2D inverse, int64_t x0, int64_t x1, int64_t y0, int64_t y1,
    double bins, double tolerance
) {
    if (inverse.shape(0) < 3 || inverse.shape(1) < 3) {
        throw std::invalid_argument("inverse must be at least 3x3");
    }
    const double* ptr = inverse.data();
    nb::gil_scoped_release release;
    return openfocus::of_align_perspective_has_rounding_edge_cpp(
        ptr, x0, x1, y0, y1, bins, tolerance);
}

void of_align_warp_alignment_region_int_rows_py(
    ConstAnyCpuArray image, AnyCpuArray out,
    int64_t src_h, int64_t src_w, int64_t src_y0,
    int64_t x_off, int64_t y_off,
    float tx, float ty, float cx, float cy,
    float p08, float p0c, float p18, float p1c,
    int64_t oy_start, int64_t oy_stop, bool bgr_rev
) {
    const auto iv = make_array_view(image);
    const auto ov = make_array_view(out);
    nb::gil_scoped_release release;
    openfocus::of_align_warp_alignment_region_int_rows_cpp(
        iv, ov, src_h, src_w, src_y0, x_off, y_off,
        tx, ty, cx, cy, p08, p0c, p18, p1c, oy_start, oy_stop, bgr_rev);
}

void of_align_warp_alignment_region_float_rows_py(
    ConstAnyCpuArray image, AnyCpuArray out,
    int64_t src_h, int64_t src_w, int64_t src_y0,
    int64_t x_off, int64_t y_off,
    float tx, float ty, float cx, float cy,
    float p08, float p0c, float p18, float p1c,
    int64_t oy_start, int64_t oy_stop
) {
    const auto iv = make_array_view(image);
    const auto ov = make_array_view(out);
    nb::gil_scoped_release release;
    openfocus::of_align_warp_alignment_region_float_rows_cpp(
        iv, ov, src_h, src_w, src_y0, x_off, y_off,
        tx, ty, cx, cy, p08, p0c, p18, p1c, oy_start, oy_stop);
}

void of_align_warp_translation_region_int_rows_py(
    ConstAnyCpuArray image, AnyCpuArray out,
    int64_t src_h, int64_t src_w, int64_t src_y0,
    int64_t x_off, int64_t y_off,
    float dx, float dy,
    int64_t oy_start, int64_t oy_stop, bool bgr_rev
) {
    const auto iv = make_array_view(image);
    const auto ov = make_array_view(out);
    nb::gil_scoped_release release;
    openfocus::of_align_warp_translation_region_int_rows_cpp(
        iv, ov, src_h, src_w, src_y0, x_off, y_off,
        dx, dy, oy_start, oy_stop, bgr_rev);
}

void pack_png_scanlines_py(ConstAnyCpuArray src, AnyCpuArray dst, int num_threads) {
    const auto sv = make_array_view(src);
    const auto dv = make_array_view(dst);
    nb::gil_scoped_release release;
    openfocus::pack_png_scanlines_cpp(sv, dv, num_threads);
}

void of_develop_linear_u16_py(
    ConstAnyCpuArray src,
    AnyCpuArray dst,
    nb::ndarray<const float, nb::shape<3>, nb::c_contig, nb::device::cpu> scale,
    nb::ndarray<const float, nb::shape<3, 3>, nb::c_contig, nb::device::cpu> matrix,
    int64_t y_start,
    int64_t y_stop,
    bool src_is_bgr,
    bool dst_is_bgr,
    int num_threads
) {
    const auto sv = make_array_view(src);
    const auto dv = make_array_view(dst);
    const int64_t height = sv.shape[0];
    const int64_t stop = y_stop < 0 ? height : y_stop;
    float scale_copy[3];
    float matrix_copy[9];
    std::memcpy(scale_copy, scale.data(), sizeof(scale_copy));
    std::memcpy(matrix_copy, matrix.data(), sizeof(matrix_copy));
    nb::gil_scoped_release release;
    openfocus::of_develop_linear_u16_cpp(
        sv, dv, scale_copy, matrix_copy, y_start, stop, src_is_bgr, dst_is_bgr, num_threads);
}

void of_lut_swap_bgr_u16_py(
    ConstAnyCpuArray src,
    AnyCpuArray dst,
    nb::ndarray<const uint16_t, nb::shape<65536>, nb::c_contig, nb::device::cpu> lut,
    int64_t y_start,
    int64_t y_stop,
    int num_threads
) {
    const auto sv = make_array_view(src);
    const auto dv = make_array_view(dst);
    const int64_t height = sv.shape[0];
    const int64_t stop = y_stop < 0 ? height : y_stop;
    const uint16_t* lut_ptr = lut.data();
    nb::gil_scoped_release release;
    openfocus::of_lut_swap_bgr_u16_cpp(sv, dv, lut_ptr, y_start, stop, num_threads);
}

}

bool bayer_ahd_linear_u16_py(
    nb::ndarray<const uint16_t, nb::ndim<2>, nb::device::cpu> raw,
    nb::ndarray<const int32_t, nb::shape<2, 2>, nb::c_contig, nb::device::cpu> color,
    nb::ndarray<const uint16_t, nb::shape<2, 2>, nb::c_contig, nb::device::cpu> black,
    nb::ndarray<const float, nb::shape<3, 3>, nb::c_contig, nb::device::cpu> rgb_cam,
    nb::ndarray<const float, nb::shape<65536>, nb::c_contig, nb::device::cpu> cube_root,
    int flip,
    nb::ndarray<uint16_t, nb::ndim<3>, nb::c_contig, nb::device::cpu> out,
    int num_threads
) {
    const int64_t height = static_cast<int64_t>(raw.shape(0));
    const int64_t width = static_cast<int64_t>(raw.shape(1));
    if (height < openfocus::kBayerAhdMinSize || width < openfocus::kBayerAhdMinSize
        || height > INT32_MAX / 4 || width > INT32_MAX / 4 || raw.stride(1) != 1
        || raw.stride(0) < width) {
        throw std::invalid_argument("Bayer AHD needs a row-major mosaic of at least 16x16");
    }
    const bool transposed = (flip & 4) != 0;
    if (flip < 0 || flip > 7 || out.shape(2) != 3
        || static_cast<int64_t>(out.shape(0)) != (transposed ? width : height)
        || static_cast<int64_t>(out.shape(1)) != (transposed ? height : width)) {
        throw std::invalid_argument("Bayer AHD output must be (H, W, 3), or (W, H, 3) when transposed");
    }
    openfocus::BayerAhdLayout layout{};
    int greens = 0;
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            const int c = color.data()[i * 2 + j];
            if (c < 0 || c > 2) {
                throw std::invalid_argument("Bayer AHD colours must be 0, 1 or 2");
            }
            greens += c == 1;
            layout.color[i][j] = c;
            layout.black[i][j] = black.data()[i * 2 + j];
        }
    }
    const auto& lc = layout.color;
    const bool greens_on_main = lc[0][0] == 1 && lc[1][1] == 1 && lc[0][1] + lc[1][0] == 2
                                && lc[0][1] != 1;
    const bool greens_on_anti = lc[0][1] == 1 && lc[1][0] == 1 && lc[0][0] + lc[1][1] == 2
                                && lc[0][0] != 1;
    if (greens != 2 || !(greens_on_main || greens_on_anti)) {
        throw std::invalid_argument("Bayer AHD needs a 2x2 pattern with one red, one blue and two greens");
    }
    float cam[3][3];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            cam[i][j] = rgb_cam.data()[i * 3 + j];
        }
    }
    const uint16_t* src = raw.data();
    const float* table = cube_root.data();
    const int64_t stride = static_cast<int64_t>(raw.stride(0));
    uint16_t* dst = out.data();
    nb::gil_scoped_release release;
    return openfocus::bayer_ahd_linear_u16(src, stride, static_cast<int>(height), static_cast<int>(width),
                                    layout, cam, table, flip, dst, num_threads);
}

void of_u16_to_display_u8_py(
    ConstAnyCpuArray src, AnyCpuArray dst, bool bgr_rev, int num_threads
) {
    const auto sv = make_array_view(src);
    const auto dv = make_array_view(dst);
    nb::gil_scoped_release release;
    openfocus::of_u16_to_display_u8_cpp(sv, dv, bgr_rev, num_threads);
}

void of_bgr_to_rgb_py(
    ConstAnyCpuArray src, AnyCpuArray dst, int num_threads
) {
    const auto sv = make_array_view(src);
    const auto dv = make_array_view(dst);
    nb::gil_scoped_release release;
    openfocus::of_bgr_to_rgb_cpp(sv, dv, num_threads);
}

void background_area4_py(
    nb::ndarray<const uint16_t, nb::shape<-1, -1, 3>, nb::c_contig, nb::device::cpu> image,
    nb::ndarray<const bool, nb::ndim<2>, nb::c_contig, nb::device::cpu> mask,
    nb::ndarray<const float, nb::shape<3>, nb::c_contig, nb::device::cpu> gains,
    nb::ndarray<float, nb::shape<-1, -1, 3>, nb::c_contig, nb::device::cpu> small,
    nb::ndarray<float, nb::ndim<2>, nb::c_contig, nb::device::cpu> coverage,
    int threads
) {
    const size_t height = image.shape(0), width = image.shape(1);
    if (height < 16 || width < 16 || small.shape(0) != height / 4 || small.shape(1) != width / 4
        || mask.is_valid() != coverage.is_valid()
        || (mask.is_valid() && (mask.shape(0) != height || mask.shape(1) != width
                               || coverage.shape(0) != height / 4 || coverage.shape(1) != width / 4))) {
        throw std::invalid_argument("Invalid Auto Background area reduction shape");
    }
    nb::gil_scoped_release release;
    openfocus::background_area4(image.data(), mask.is_valid() ? mask.data() : nullptr, gains.data(),
                                height, width, small.data(), coverage.is_valid() ? coverage.data() : nullptr,
                                threads);
}

// --------------------------------------------------------------------------
// Sensor-coordinate defect scan, component split and repair
// --------------------------------------------------------------------------
template <typename T>
nb::ndarray<nb::numpy, T, nb::ndim<1>> numpy_1d(std::vector<T>&& values) {
    const int64_t count = static_cast<int64_t>(values.size());
    T* buffer = new T[count == 0 ? 1 : static_cast<size_t>(count)];
    if (count != 0) {
        std::memcpy(buffer, values.data(), values.size() * sizeof(T));
    }
    nb::capsule owner(buffer, [](void* p) noexcept { delete[] static_cast<T*>(p); });
    return nb::ndarray<nb::numpy, T, nb::ndim<1>>(buffer, {static_cast<size_t>(count)}, owner);
}

nb::ndarray<nb::numpy, uint8_t, nb::ndim<2>> numpy_u8_2d(std::vector<uint8_t>&& values,
                                                        int64_t rows, int64_t cols) {
    uint8_t* buffer = new uint8_t[values.empty() ? 1 : values.size()];
    if (!values.empty()) {
        std::memcpy(buffer, values.data(), values.size());
    }
    nb::capsule owner(buffer, [](void* p) noexcept { delete[] static_cast<uint8_t*>(p); });
    return nb::ndarray<nb::numpy, uint8_t, nb::ndim<2>>(buffer, {static_cast<size_t>(rows), static_cast<size_t>(cols)}, owner);
}

template <typename Arr>
bool packed_strides(const Arr& arr) {
    int64_t expected = 1;
    for (int axis = static_cast<int>(arr.ndim()) - 1; axis >= 0; --axis) {
        const int64_t shape = static_cast<int64_t>(arr.shape(axis));
        if (shape > 1) {
            if (arr.stride(axis) != expected) {
                return false;
            }
            expected *= shape;
        }
    }
    return true;
}

template <typename Arr>
void require_cpu_3d(const Arr& arr, const char* what) {
    if (arr.ndim() != 3) {
        throw std::invalid_argument(std::string(what) + " must be (height, width, channels)");
    }
    if (!packed_strides(arr)) {
        throw std::invalid_argument(std::string(what) + " must be C-contiguous");
    }
}

template <typename Arr>
bool cpu_array_is_u16(const Arr& arr, const char* what) {
    if (arr.dtype() == nb::dtype<uint8_t>()) {
        return false;
    }
    if (arr.dtype() == nb::dtype<uint16_t>()) {
        return true;
    }
    throw std::invalid_argument(std::string(what) + " must be uint8 or uint16");
}

nb::ndarray<nb::numpy, uint8_t, nb::ndim<2>> sensor_scan_tile_py(
    ConstAnyCpuArray tile, int64_t row_start, int64_t row_stop,
    int64_t col_start, int64_t col_stop, int64_t channels,
    int64_t color_channels, bool use_median7, int64_t num_threads) {
    require_cpu_3d(tile, "sensor tile");
    const int64_t th = static_cast<int64_t>(tile.shape(0));
    const int64_t tw = static_cast<int64_t>(tile.shape(1));
    const int64_t pc = static_cast<int64_t>(tile.shape(2));
    if (row_start < 0 || row_stop > th || row_stop <= row_start
            || col_start < 0 || col_stop > tw || col_stop <= col_start) {
        throw std::invalid_argument("sensor tile window is out of bounds");
    }
    if (channels < 1 || channels > pc || channels > 3) {
        throw std::invalid_argument("sensor tile channel count must be 1..min(3, pixel channels)");
    }
    const bool is_u16 = cpu_array_is_u16(tile, "sensor tile");
    std::vector<uint8_t> flags(static_cast<size_t>((row_stop - row_start) * (col_stop - col_start)));
    {
        nb::gil_scoped_release release;
        openfocus::sensor_scan_tile(
            tile.data(), th, tw, row_start, row_stop, col_start, col_stop,
            static_cast<int>(channels), static_cast<int>(pc), static_cast<int>(color_channels),
            is_u16, use_median7, static_cast<int>(num_threads), flags.data());
    }
    return numpy_u8_2d(std::move(flags), row_stop - row_start, col_stop - col_start);
}

nb::ndarray<nb::numpy, uint8_t, nb::ndim<1>> sensor_eval_sites_py(
    ConstAnyCpuArray image,
    nb::ndarray<const int64_t, nb::ro, nb::ndim<1>, nb::c_contig, nb::device::cpu> sites,
    int64_t channels, int64_t color_channels, bool use_median7,
    bool high_byte_diff, int64_t num_threads) {
    require_cpu_3d(image, "sensor image");
    const int64_t h = static_cast<int64_t>(image.shape(0));
    const int64_t w = static_cast<int64_t>(image.shape(1));
    const int64_t pc = static_cast<int64_t>(image.shape(2));
    if (channels < 1 || channels > pc || channels > 3) {
        throw std::invalid_argument("sensor image channel count must be 1..min(3, pixel channels)");
    }
    const bool is_u16 = cpu_array_is_u16(image, "sensor image");
    std::vector<uint8_t> flags(static_cast<size_t>(sites.shape(0)));
    {
        nb::gil_scoped_release release;
        openfocus::sensor_eval_sites(
            image.data(), h, w, sites.data(), static_cast<int64_t>(sites.shape(0)),
            static_cast<int>(channels), static_cast<int>(pc), static_cast<int>(color_channels),
            is_u16, use_median7, high_byte_diff, static_cast<int>(num_threads), flags.data());
    }
    return numpy_1d(std::move(flags));
}

std::tuple<nb::ndarray<nb::numpy, int64_t, nb::ndim<1>>,
           nb::ndarray<nb::numpy, int64_t, nb::ndim<1>>,
           nb::ndarray<nb::numpy, int32_t, nb::ndim<1>>,
           nb::ndarray<nb::numpy, int32_t, nb::ndim<1>>,
           nb::ndarray<nb::numpy, int32_t, nb::ndim<1>>,
           nb::ndarray<nb::numpy, int32_t, nb::ndim<1>>>
sensor_filter_components_py(
    nb::ndarray<const int64_t, nb::ro, nb::ndim<1>, nb::c_contig, nb::device::cpu> sites,
    int64_t height, int64_t width) {
    openfocus::SensorComponents comps;
    {
        nb::gil_scoped_release release;
        comps = openfocus::sensor_filter_components(
            sites.data(), static_cast<int64_t>(sites.shape(0)), height, width);
    }
    return {numpy_1d(std::move(comps.offsets)), numpy_1d(std::move(comps.indices)),
            numpy_1d(std::move(comps.min_r)), numpy_1d(std::move(comps.max_r)),
            numpy_1d(std::move(comps.min_c)), numpy_1d(std::move(comps.max_c))};
}

void sensor_repair_frame_py(
    ConstAnyCpuArray src, AnyCpuArray dst,
    nb::ndarray<const int64_t, nb::ro, nb::ndim<1>, nb::c_contig, nb::device::cpu> isolated,
    nb::ndarray<const int64_t, nb::ro, nb::ndim<1>, nb::c_contig, nb::device::cpu> clusters,
    nb::ndarray<nb::ro, nb::device::cpu> cluster_mask,
    int64_t radius, int64_t num_threads,
    nb::ndarray<nb::ro, nb::device::cpu> isolated_mask) {
    require_cpu_3d(src, "sensor source");
    require_cpu_3d(dst, "sensor output");
    if (src.shape(0) != dst.shape(0) || src.shape(1) != dst.shape(1)
            || src.shape(2) != dst.shape(2)) {
        throw std::invalid_argument("sensor source and output shapes must match");
    }
    const int64_t h = static_cast<int64_t>(src.shape(0));
    const int64_t w = static_cast<int64_t>(src.shape(1));
    const int64_t pc = static_cast<int64_t>(src.shape(2));
    if (pc < 1 || pc > 4) {
        throw std::invalid_argument("sensor source channel count must be between 1 and 4");
    }
    const bool is_u16 = cpu_array_is_u16(src, "sensor source");
    if (cpu_array_is_u16(dst, "sensor output") != is_u16) {
        throw std::invalid_argument("sensor source and output dtypes must match");
    }
    const int channels = (pc == 1 || pc == 2) ? 1 : 3;
    const int64_t* isolated_ptr = isolated.is_valid() ? isolated.data() : nullptr;
    const int64_t isolated_count = isolated.is_valid() ? static_cast<int64_t>(isolated.shape(0)) : 0;
    const int64_t* clusters_ptr = clusters.is_valid() ? clusters.data() : nullptr;
    const int64_t cluster_count = clusters.is_valid() ? static_cast<int64_t>(clusters.shape(0)) : 0;
    const void* cluster_mask_ptr = nullptr;
    bool cluster_mask_u16 = false;
    if (cluster_mask.is_valid()) {
        if (cluster_mask.ndim() != 2 || !packed_strides(cluster_mask)) {
            throw std::invalid_argument("cluster mask must be a C-contiguous 2-D array");
        }
        if (cluster_mask.shape(0) != h || cluster_mask.shape(1) != w) {
            throw std::invalid_argument("cluster mask shape must match sensor source height and width");
        }
        cluster_mask_u16 = cpu_array_is_u16(cluster_mask, "cluster mask");
        cluster_mask_ptr = cluster_mask.data();
    }
    const void* isolated_mask_ptr = nullptr;
    bool isolated_mask_u16 = false;
    if (isolated_mask.is_valid()) {
        if (isolated_mask.ndim() != 2 || !packed_strides(isolated_mask)) {
            throw std::invalid_argument("isolated mask must be a C-contiguous 2-D array");
        }
        if (isolated_mask.shape(0) != h || isolated_mask.shape(1) != w) {
            throw std::invalid_argument("isolated mask shape must match sensor source height and width");
        }
        isolated_mask_u16 = cpu_array_is_u16(isolated_mask, "isolated mask");
        isolated_mask_ptr = isolated_mask.data();
    }
    {
        nb::gil_scoped_release release;
        openfocus::sensor_repair_frame(
            src.data(), dst.data(), h, w, static_cast<int>(pc), channels, is_u16,
            isolated_ptr, isolated_count, clusters_ptr, cluster_count,
            cluster_mask_ptr, cluster_mask_u16, isolated_mask_ptr, isolated_mask_u16,
            static_cast<int>(radius), static_cast<int>(num_threads));
    }
}

std::tuple<nb::ndarray<nb::numpy, int64_t, nb::ndim<1>>,
           nb::ndarray<nb::numpy, int64_t, nb::ndim<1>>>
sensor_verify_candidates_py(
    nb::list frames,
    nb::ndarray<const int64_t, nb::ro, nb::ndim<1>, nb::c_contig, nb::device::cpu> sites,
    int64_t channels, int64_t color_channels, bool use_median7,
    int64_t min_votes, int64_t num_threads) {
    std::vector<openfocus::SensorFrameView> views;
    views.reserve(static_cast<size_t>(frames.size()));
    for (nb::handle item : frames) {
        ConstAnyCpuArray frame = nb::cast<ConstAnyCpuArray>(item);
        if (frame.ndim() < 2 || frame.ndim() > 3) {
            throw std::invalid_argument("sensor frame must be 2-D or 3-D");
        }
        if (!packed_strides(frame)) {
            throw std::invalid_argument("sensor frame must be C-contiguous");
        }
        openfocus::SensorFrameView view;
        view.data = frame.data();
        view.height = static_cast<int64_t>(frame.shape(0));
        view.width = static_cast<int64_t>(frame.shape(1));
        view.pixel_channels = frame.ndim() == 3 ? static_cast<int>(frame.shape(2)) : 1;
        view.is_u16 = cpu_array_is_u16(frame, "sensor frame");
        views.push_back(view);
    }
    openfocus::SensorVerifyResult result;
    {
        nb::gil_scoped_release release;
        result = openfocus::sensor_verify_candidates(
            views, sites.data(), static_cast<int64_t>(sites.shape(0)),
            static_cast<int>(channels), static_cast<int>(color_channels), use_median7,
            static_cast<int>(min_votes), static_cast<int>(num_threads));
    }
    return {numpy_1d(std::move(result.isolated)), numpy_1d(std::move(result.cluster))};
}

void of_block_variance_u8_band_py(ConstAnyCpuArray src, int64_t orig_h, int64_t orig_w,
                                  int64_t block_size, AnyCpuArray out_var,
                                  int64_t by_start, int64_t by_stop, bool bgr) {
    const auto sv = make_array_view(src);
    const auto ov = make_array_view(out_var);
    nb::gil_scoped_release release;
    openfocus::misc::block_variance_u8_band(sv, orig_h, orig_w, block_size, ov, by_start, by_stop, bgr);
}

void of_block_variance_f32_py(ConstAnyCpuArray gray, int64_t orig_h, int64_t orig_w,
                              int64_t block_size, AnyCpuArray out_var) {
    const auto gv = make_array_view(gray);
    const auto ov = make_array_view(out_var);
    nb::gil_scoped_release release;
    openfocus::misc::block_variance_f32(gv, orig_h, orig_w, block_size, ov);
}

void of_dct_argmax_update_blocks_py(ConstAnyCpuArray var_map, ConstAnyCpuArray max_var,
                                    AnyCpuArray best_idx, int64_t frame_idx) {
    const auto vv = make_array_view(var_map);
    const auto mv = make_array_view(max_var);
    const auto bv = make_array_view(best_idx);
    nb::gil_scoped_release release;
    openfocus::misc::dct_argmax_update_blocks(vv, mv, bv, frame_idx);
}

void of_dct_median_filter_i32_band_py(ConstAnyCpuArray src, AnyCpuArray dst, int64_t ksize,
                                      int64_t y_start, int64_t y_stop) {
    const auto sv = make_array_view(src);
    const auto dv = make_array_view(dst);
    nb::gil_scoped_release release;
    openfocus::misc::dct_median_filter_i32_band(sv, dv, ksize, y_start, y_stop);
}

void of_median_filter_2d_nearest_py(ConstAnyCpuArray src, AnyCpuArray dst, int64_t ksize,
                                    int num_threads) {
    const auto sv = make_array_view(src);
    const auto dv = make_array_view(dst);
    nb::gil_scoped_release release;
    openfocus::misc::median_filter_2d_nearest(sv, dv, ksize, num_threads);
}

void of_maximum_filter_3x3_reflect_py(ConstAnyCpuArray src, AnyCpuArray dst, int num_threads) {
    const auto sv = make_array_view(src);
    const auto dv = make_array_view(dst);
    nb::gil_scoped_release release;
    openfocus::misc::maximum_filter_3x3_reflect(sv, dv, num_threads);
}

void of_dct_copy_selected_blocks_py(ConstAnyCpuArray src, ConstAnyCpuArray final_idx,
                                    AnyCpuArray dst, int64_t orig_h, int64_t orig_w,
                                    int64_t block_size, int64_t frame_idx, bool is_u16) {
    const auto sv = make_array_view(src);
    const auto iv = make_array_view(final_idx);
    const auto dv = make_array_view(dst);
    nb::gil_scoped_release release;
    openfocus::misc::dct_copy_selected_blocks(sv, iv, dv, orig_h, orig_w, block_size,
                                              frame_idx, is_u16);
}

void of_smf_pack_rgb_window_py(ConstAnyCpuArray src, int64_t y0, int64_t x0, int64_t h, int64_t w,
                               AnyCpuArray dst, double gain, bool is_u16, bool to_f32) {
    const auto sv = make_array_view(src);
    const auto dv = make_array_view(dst);
    nb::gil_scoped_release release;
    openfocus::misc::smf_pack_rgb_window(sv, y0, x0, h, w, dv, gain, is_u16, to_f32);
}

void of_smf_pack_rgb_indexed_py(ConstAnyCpuArray src, ConstAnyCpuArray rows, ConstAnyCpuArray cols,
                                AnyCpuArray dst, double gain, bool is_u16, bool to_f32) {
    const auto sv = make_array_view(src);
    const auto rv = make_array_view(rows);
    const auto cv = make_array_view(cols);
    const auto dv = make_array_view(dst);
    nb::gil_scoped_release release;
    openfocus::misc::smf_pack_rgb_indexed(sv, rv, cv, dv, gain, is_u16, to_f32);
}

void of_smf_rgb_u8_to_luma_window_py(ConstAnyCpuArray src, int64_t y0, int64_t x0, int64_t h, int64_t w,
                                     AnyCpuArray dst) {
    const auto sv = make_array_view(src);
    const auto dv = make_array_view(dst);
    nb::gil_scoped_release release;
    openfocus::misc::smf_rgb_u8_to_luma_window(sv, y0, x0, h, w, dv);
}

void of_smf_rgb_u8_to_luma_indexed_py(ConstAnyCpuArray src, ConstAnyCpuArray rows, ConstAnyCpuArray cols,
                                      AnyCpuArray dst) {
    const auto sv = make_array_view(src);
    const auto rv = make_array_view(rows);
    const auto cv = make_array_view(cols);
    const auto dv = make_array_view(dst);
    nb::gil_scoped_release release;
    openfocus::misc::smf_rgb_u8_to_luma_indexed(sv, rv, cv, dv);
}

void of_smf_u8_to_luma_rows_py(ConstAnyCpuArray src, AnyCpuArray dst,
                               int64_t y_start, int64_t y_stop, bool rgb) {
    const auto sv = make_array_view(src);
    const auto dv = make_array_view(dst);
    nb::gil_scoped_release release;
    openfocus::misc::smf_u8_to_luma_rows(sv, dv, y_start, y_stop, rgb);
}

void of_smf_pack_rows_f32_py(ConstAnyCpuArray src, int64_t y_start, int64_t y_stop,
                             AnyCpuArray dst, bool rgb, bool is_u16) {
    const auto sv = make_array_view(src);
    const auto dv = make_array_view(dst);
    nb::gil_scoped_release release;
    openfocus::misc::smf_pack_rows_f32(sv, y_start, y_stop, dv, rgb, is_u16);
}

void of_v2_weighted_sum_layers_py(ConstAnyCpuArray probs_flat, int64_t p_start, int64_t p_stop,
                                  AnyCpuArray out_flat) {
    const auto pv = make_array_view(probs_flat);
    const auto ov = make_array_view(out_flat);
    nb::gil_scoped_release release;
    openfocus::misc::v2_weighted_sum_layers(pv, p_start, p_stop, ov);
}

void of_v2_scatter_strip_py(ConstAnyCpuArray src, ConstAnyCpuArray idx_strip, int64_t layer,
                            AnyCpuArray out_strip, bool is_rgb, double gain, double clamp_max) {
    const auto sv = make_array_view(src);
    const auto iv = make_array_view(idx_strip);
    const auto ov = make_array_view(out_strip);
    nb::gil_scoped_release release;
    openfocus::misc::v2_scatter_strip(sv, iv, layer, ov, is_rgb, gain, clamp_max);
}

double of_sum_u16_2d_norm_f64_py(ConstAnyCpuArray arr, int64_t start, int64_t stop) {
    const auto av = make_array_view(arr);
    nb::gil_scoped_release release;
    return openfocus::misc::sum_u16_2d_norm_f64(av, start, stop);
}

double of_sum_u16_3ch_norm_f64_py(ConstAnyCpuArray arr, int64_t start, int64_t stop) {
    const auto av = make_array_view(arr);
    nb::gil_scoped_release release;
    return openfocus::misc::sum_u16_3ch_norm_f64(av, start, stop);
}

void of_apply_lut_bgr_rev_rows_py(ConstAnyCpuArray src, ConstAnyCpuArray lut, AnyCpuArray dst,
                                  int64_t start, int64_t stop) {
    const auto sv = make_array_view(src);
    const auto lv = make_array_view(lut);
    const auto dv = make_array_view(dst);
    nb::gil_scoped_release release;
    openfocus::misc::apply_lut_bgr_rev_rows(sv, lv, dv, start, stop);
}

void of_apply_lut_exchange_red_blue_rows_py(AnyCpuArray image, ConstAnyCpuArray lut,
                                            int64_t start, int64_t stop) {
    const auto iv = make_array_view(image);
    const auto lv = make_array_view(lut);
    nb::gil_scoped_release release;
    openfocus::misc::apply_lut_exchange_red_blue_rows(iv, lv, start, stop);
}

void of_apply_lut_bgra_rows_py(ConstAnyCpuArray src, ConstAnyCpuArray lut, AnyCpuArray dst,
                               int64_t start, int64_t stop) {
    const auto sv = make_array_view(src);
    const auto lv = make_array_view(lut);
    const auto dv = make_array_view(dst);
    nb::gil_scoped_release release;
    openfocus::misc::apply_lut_bgra_rows(sv, lv, dv, start, stop);
}

void of_u16_bgr_rev_to_display_u8_py(ConstAnyCpuArray src, AnyCpuArray dst,
                                     int64_t start, int64_t stop) {
    const auto sv = make_array_view(src);
    const auto dv = make_array_view(dst);
    nb::gil_scoped_release release;
    openfocus::misc::u16_bgr_rev_to_display_u8(sv, dv, start, stop);
}

nb::dict ring_summary_dict(size_t consumed, size_t allocated_bytes,
                           bool order_ok, bool checksum_ok, bool cancelled) {
    nb::dict result;
    result["consumed"] = consumed;
    result["allocated_bytes"] = allocated_bytes;
    result["order_ok"] = order_ok;
    result["checksum_ok"] = checksum_ok;
    result["cancelled"] = cancelled;
    return result;
}

nb::dict of_ring_self_test_cpp_py(size_t num_frames, size_t num_slots,
                                  int num_workers, size_t slot_bytes,
                                  int64_t cancel_at, int64_t fail_at) {
    openfocus::RingSelfTestResult result;
    {
        nb::gil_scoped_release release;
        result = openfocus::of_ring_self_test_cpp(
            num_frames, num_slots, num_workers, slot_bytes, cancel_at, fail_at);
    }
    return ring_summary_dict(result.consumed, result.allocated_bytes,
                             result.order_ok, result.checksum_ok, result.cancelled);
}

nb::dict of_ring_warp_gain_stack_cpp_py(
    ConstAnyCpuArray frames, ConstAnyCpuArray matrices, ConstAnyCpuArray gains,
    ConstAnyCpuArray wtab, AnyCpuArray output,
    int64_t out_h, int64_t out_w, int num_slots, int num_workers,
    bool allow_simd, int64_t cancel_at
) {
    const bool u8 = frames.dtype() == nb::dtype<uint8_t>();
    if ((!u8 && frames.dtype() != nb::dtype<uint16_t>())) {
        throw std::invalid_argument("ring warp: uint8 or uint16 RGB frames required");
    }
    if (frames.ndim() != 4 || frames.shape(0) < 1 || frames.shape(1) < 1
            || frames.shape(2) < 1 || frames.shape(3) != 3) {
        throw std::invalid_argument("ring warp: frames must be (N, H, W, 3)");
    }
    const size_t num_frames = frames.shape(0);
    const int64_t height = static_cast<int64_t>(frames.shape(1));
    const int64_t width = static_cast<int64_t>(frames.shape(2));
    if (frames.stride(3) != 1 || frames.stride(2) != 3
            || frames.stride(1) != width * 3 || frames.stride(0) != height * width * 3) {
        throw std::invalid_argument("ring warp: frames must be contiguous RGB");
    }
    if (out_h <= 0 || out_w <= 0) {
        throw std::invalid_argument("ring warp: output dimensions must be positive");
    }
    if (output.dtype() != frames.dtype() || output.ndim() != 4
            || output.shape(0) != num_frames
            || output.shape(1) != static_cast<size_t>(out_h)
            || output.shape(2) != static_cast<size_t>(out_w)
            || output.shape(3) != 3) {
        throw std::invalid_argument("ring warp: output must match (N, out_h, out_w, 3) and frame dtype");
    }
    if (output.stride(3) != 1 || output.stride(2) != 3
            || output.stride(1) != out_w * 3 || output.stride(0) != out_h * out_w * 3) {
        throw std::invalid_argument("ring warp: output must be contiguous RGB");
    }
    if (!u8 && (!naturally_aligned<uint16_t>(frames.data())
                || !naturally_aligned<uint16_t>(output.data()))) {
        throw std::invalid_argument("ring warp: uint16 arrays must be naturally aligned");
    }

    const bool mat_f64 = matrices.dtype() == nb::dtype<double>();
    const bool mat_f32 = matrices.dtype() == nb::dtype<float>();
    if (!mat_f64 && !mat_f32) {
        throw std::invalid_argument("ring warp: matrices must be float64 or float32");
    }
    int64_t mat_frame_stride = 0;
    bool mat_affine = false;
    if (matrices.ndim() == 2) {
        const int64_t cols = static_cast<int64_t>(matrices.shape(1));
        if (matrices.shape(0) != num_frames || (cols != 6 && cols != 9)
                || matrices.stride(1) != 1 || matrices.stride(0) < cols) {
            throw std::invalid_argument("ring warp: matrices must be row-packed (N, 9), (N, 6), (N, 3, 3) or (N, 2, 3)");
        }
        mat_frame_stride = matrices.stride(0);
        mat_affine = cols == 6;
    } else if (matrices.ndim() == 3) {
        const int64_t rows = static_cast<int64_t>(matrices.shape(1));
        const int64_t cols = static_cast<int64_t>(matrices.shape(2));
        if (matrices.shape(0) != num_frames || cols != 3
                || (rows != 2 && rows != 3)
                || matrices.stride(2) != 1 || matrices.stride(1) != 3
                || matrices.stride(0) < rows * 3) {
            throw std::invalid_argument("ring warp: matrices must be row-packed (N, 9), (N, 6), (N, 3, 3) or (N, 2, 3)");
        }
        mat_frame_stride = matrices.stride(0);
        mat_affine = rows == 2;
    } else {
        throw std::invalid_argument("ring warp: matrices must be (N, 9), (N, 6), (N, 3, 3) or (N, 2, 3)");
    }
    if ((mat_f64 && !naturally_aligned<double>(matrices.data()))
            || (mat_f32 && !naturally_aligned<float>(matrices.data()))) {
        throw std::invalid_argument("ring warp: matrices must be naturally aligned");
    }
    std::vector<double> minv(num_frames * 9u);
    for (size_t frame = 0; frame < num_frames; ++frame) {
        const size_t base = frame * static_cast<size_t>(mat_frame_stride);
        const size_t dest = frame * 9u;
        const int64_t src_vals = mat_affine ? 6 : 9;
        for (int64_t i = 0; i < src_vals; ++i) {
            double value;
            if (mat_f64) {
                value = static_cast<const double*>(matrices.data())[base + static_cast<size_t>(i)];
            } else {
                value = static_cast<double>(static_cast<const float*>(matrices.data())[base + static_cast<size_t>(i)]);
            }
            if (!std::isfinite(value)) {
                throw std::invalid_argument("ring warp: matrices must be finite");
            }
            minv[dest + static_cast<size_t>(i)] = value;
        }
        if (mat_affine) {
            minv[dest + 6] = 0.0;
            minv[dest + 7] = 0.0;
            minv[dest + 8] = 1.0;
        }
    }

    const bool gain_f64 = gains.dtype() == nb::dtype<double>();
    const bool gain_f32 = gains.dtype() == nb::dtype<float>();
    if (!gain_f64 && !gain_f32) {
        throw std::invalid_argument("ring warp: gains must be float32 or float64");
    }
    int64_t gain_cols = 0;
    if (gains.ndim() == 1 && gains.shape(0) == num_frames && gains.stride(0) == 1) {
        gain_cols = 1;
    } else if (gains.ndim() == 2 && gains.shape(0) == num_frames
            && (gains.shape(1) == 1 || gains.shape(1) == 3)
            && gains.stride(1) == 1 && gains.stride(0) == static_cast<int64_t>(gains.shape(1))) {
        gain_cols = static_cast<int64_t>(gains.shape(1));
    } else {
        throw std::invalid_argument("ring warp: gains must be contiguous (N,), (N, 1) or (N, 3)");
    }
    if ((gain_f64 && !naturally_aligned<double>(gains.data()))
            || (gain_f32 && !naturally_aligned<float>(gains.data()))) {
        throw std::invalid_argument("ring warp: gains must be naturally aligned");
    }
    std::vector<float> gains3(num_frames * 3u);
    for (size_t frame = 0; frame < num_frames; ++frame) {
        for (int64_t c = 0; c < 3; ++c) {
            const size_t index = frame * static_cast<size_t>(gain_cols)
                + static_cast<size_t>(gain_cols == 1 ? 0 : c);
            double value;
            if (gain_f64) {
                value = static_cast<const double*>(gains.data())[index];
            } else {
                value = static_cast<double>(static_cast<const float*>(gains.data())[index]);
            }
            if (!std::isfinite(value)) {
                throw std::invalid_argument("ring warp: gains must be finite");
            }
            gains3[frame * 3u + static_cast<size_t>(c)] = static_cast<float>(value);
        }
    }

    if (wtab.dtype() != (u8 ? nb::dtype<int16_t>() : nb::dtype<float>()) || wtab.ndim() != 2
            || wtab.shape(0) != 1024 || wtab.shape(1) != 64
            || wtab.stride(1) != 1 || wtab.stride(0) != 64) {
        throw std::invalid_argument("ring warp: a matching contiguous 1024x64 weight table is required");
    }
    if (!(u8 ? naturally_aligned<int16_t>(wtab.data()) : naturally_aligned<float>(wtab.data()))) {
        throw std::invalid_argument("ring warp: weight table must be naturally aligned");
    }

    const int itemsize = u8 ? 1 : 2;
    openfocus::RingWarpGainSummary summary;
    {
        nb::gil_scoped_release release;
        summary = openfocus::of_ring_warp_gain_reduce_cpp(
            static_cast<const uint8_t*>(frames.data()), itemsize, num_frames,
            height, width, minv.data(), gains3.data(), wtab.data(),
            static_cast<uint8_t*>(output.data()), out_h, out_w,
            static_cast<size_t>(num_slots), num_workers, allow_simd, cancel_at);
    }
    return ring_summary_dict(summary.consumed, summary.allocated_bytes,
                             summary.order_ok, summary.checksum_ok, summary.cancelled);
}

std::vector<double> ring_build_inverse_matrices(
    const ConstAnyCpuArray& matrices, size_t num_frames, const char* label
) {
    const std::string prefix = std::string(label) + ": ";
    const bool mat_f64 = matrices.dtype() == nb::dtype<double>();
    const bool mat_f32 = matrices.dtype() == nb::dtype<float>();
    if (!mat_f64 && !mat_f32) {
        throw std::invalid_argument(prefix + "matrices must be float64 or float32");
    }
    int64_t mat_frame_stride = 0;
    bool mat_affine = false;
    if (matrices.ndim() == 2) {
        const int64_t cols = static_cast<int64_t>(matrices.shape(1));
        if (matrices.shape(0) != num_frames || (cols != 6 && cols != 9)
                || matrices.stride(1) != 1 || matrices.stride(0) < cols) {
            throw std::invalid_argument(prefix + "matrices must be row-packed (N, 9), (N, 6), (N, 3, 3) or (N, 2, 3)");
        }
        mat_frame_stride = matrices.stride(0);
        mat_affine = cols == 6;
    } else if (matrices.ndim() == 3) {
        const int64_t rows = static_cast<int64_t>(matrices.shape(1));
        const int64_t cols = static_cast<int64_t>(matrices.shape(2));
        if (matrices.shape(0) != num_frames || cols != 3
                || (rows != 2 && rows != 3)
                || matrices.stride(2) != 1 || matrices.stride(1) != 3
                || matrices.stride(0) < rows * 3) {
            throw std::invalid_argument(prefix + "matrices must be row-packed (N, 9), (N, 6), (N, 3, 3) or (N, 2, 3)");
        }
        mat_frame_stride = matrices.stride(0);
        mat_affine = rows == 2;
    } else {
        throw std::invalid_argument(prefix + "matrices must be (N, 9), (N, 6), (N, 3, 3) or (N, 2, 3)");
    }
    if ((mat_f64 && !naturally_aligned<double>(matrices.data()))
            || (mat_f32 && !naturally_aligned<float>(matrices.data()))) {
        throw std::invalid_argument(prefix + "matrices must be naturally aligned");
    }
    std::vector<double> minv(num_frames * 9u);
    for (size_t frame = 0; frame < num_frames; ++frame) {
        const size_t base = frame * static_cast<size_t>(mat_frame_stride);
        const size_t dest = frame * 9u;
        const int64_t src_vals = mat_affine ? 6 : 9;
        for (int64_t i = 0; i < src_vals; ++i) {
            double value;
            if (mat_f64) {
                value = static_cast<const double*>(matrices.data())[base + static_cast<size_t>(i)];
            } else {
                value = static_cast<double>(static_cast<const float*>(matrices.data())[base + static_cast<size_t>(i)]);
            }
            if (!std::isfinite(value)) {
                throw std::invalid_argument(prefix + "matrices must be finite");
            }
            minv[dest + static_cast<size_t>(i)] = value;
        }
        if (mat_affine) {
            minv[dest + 6] = 0.0;
            minv[dest + 7] = 0.0;
            minv[dest + 8] = 1.0;
        }
    }
    return minv;
}

std::vector<float> ring_build_gains_rgb(
    const ConstAnyCpuArray& gains, size_t num_frames, const char* label
) {
    const std::string prefix = std::string(label) + ": ";
    const bool gain_f64 = gains.dtype() == nb::dtype<double>();
    const bool gain_f32 = gains.dtype() == nb::dtype<float>();
    if (!gain_f64 && !gain_f32) {
        throw std::invalid_argument(prefix + "gains must be float32 or float64");
    }
    int64_t gain_cols = 0;
    if (gains.ndim() == 1 && gains.shape(0) == num_frames && gains.stride(0) == 1) {
        gain_cols = 1;
    } else if (gains.ndim() == 2 && gains.shape(0) == num_frames
            && (gains.shape(1) == 1 || gains.shape(1) == 3)
            && gains.stride(1) == 1 && gains.stride(0) == static_cast<int64_t>(gains.shape(1))) {
        gain_cols = static_cast<int64_t>(gains.shape(1));
    } else {
        throw std::invalid_argument(prefix + "gains must be contiguous (N,), (N, 1) or (N, 3)");
    }
    if ((gain_f64 && !naturally_aligned<double>(gains.data()))
            || (gain_f32 && !naturally_aligned<float>(gains.data()))) {
        throw std::invalid_argument(prefix + "gains must be naturally aligned");
    }
    std::vector<float> gains3(num_frames * 3u);
    for (size_t frame = 0; frame < num_frames; ++frame) {
        for (int64_t c = 0; c < 3; ++c) {
            const size_t index = frame * static_cast<size_t>(gain_cols)
                + static_cast<size_t>(gain_cols == 1 ? 0 : c);
            double value;
            if (gain_f64) {
                value = static_cast<const double*>(gains.data())[index];
            } else {
                value = static_cast<double>(static_cast<const float*>(gains.data())[index]);
            }
            if (!std::isfinite(value)) {
                throw std::invalid_argument(prefix + "gains must be finite");
            }
            gains3[frame * 3u + static_cast<size_t>(c)] = static_cast<float>(value);
        }
    }
    return gains3;
}

void ring_validate_weight_table(
    const ConstAnyCpuArray& wtab, bool u8, const char* label
) {
    const std::string prefix = std::string(label) + ": ";
    if (wtab.dtype() != (u8 ? nb::dtype<int16_t>() : nb::dtype<float>()) || wtab.ndim() != 2
            || wtab.shape(0) != 1024 || wtab.shape(1) != 64
            || wtab.stride(1) != 1 || wtab.stride(0) != 64) {
        throw std::invalid_argument(prefix + "a matching contiguous 1024x64 weight table is required");
    }
    if (!(u8 ? naturally_aligned<int16_t>(wtab.data()) : naturally_aligned<float>(wtab.data()))) {
        throw std::invalid_argument(prefix + "weight table must be naturally aligned");
    }
}

nb::object ring_as_sequence_fast(const nb::object& obj, const char* what) {
    PyObject* raw = PySequence_Fast(obj.ptr(), what);
    if (raw == nullptr) {
        throw nb::python_error();
    }
    return nb::steal(raw);
}

Py_ssize_t ring_seq_size(const nb::object& seq) {
    return PySequence_Fast_GET_SIZE(seq.ptr());
}

nb::object ring_seq_item(const nb::object& seq, Py_ssize_t index) {
    return nb::borrow<nb::object>(PySequence_Fast_GET_ITEM(seq.ptr(), index));
}

int64_t ring_py_i64(PyObject* item, const char* what, const char* label) {
    PyObject* index = PyNumber_Index(item);
    if (index == nullptr) {
        PyErr_Clear();
        throw std::invalid_argument(std::string(label) + ": " + what + " must be an integer");
    }
    const long long value = PyLong_AsLongLong(index);
    Py_DECREF(index);
    if (value == -1 && PyErr_Occurred()) {
        PyErr_Clear();
        throw std::invalid_argument(std::string(label) + ": " + what + " is out of range");
    }
    return static_cast<int64_t>(value);
}

uint64_t ring_py_u64(PyObject* item, const char* what, const char* label) {
    PyObject* index = PyNumber_Index(item);
    if (index == nullptr) {
        PyErr_Clear();
        throw std::invalid_argument(std::string(label) + ": " + what + " must be an integer");
    }
    const unsigned long long value = PyLong_AsUnsignedLongLong(index);
    Py_DECREF(index);
    if (value == static_cast<unsigned long long>(-1) && PyErr_Occurred()) {
        PyErr_Clear();
        throw std::invalid_argument(std::string(label) + ": " + what + " must be a non-negative 64-bit integer");
    }
    return static_cast<uint64_t>(value);
}

std::string ring_py_path(PyObject* item, const char* label) {
    PyObject* raw = PyOS_FSPath(item);
    if (raw == nullptr) {
        throw nb::python_error();
    }
    nb::object path_obj = nb::steal(raw);
    if (PyUnicode_Check(path_obj.ptr())) {
        Py_ssize_t length = 0;
        const char* data = PyUnicode_AsUTF8AndSize(path_obj.ptr(), &length);
        if (data == nullptr) {
            throw nb::python_error();
        }
        return std::string(data, static_cast<size_t>(length));
    }
    if (PyBytes_Check(path_obj.ptr())) {
        char* data = nullptr;
        Py_ssize_t length = 0;
        if (PyBytes_AsStringAndSize(path_obj.ptr(), &data, &length) < 0) {
            throw nb::python_error();
        }
        return std::string(data, static_cast<size_t>(length));
    }
    throw std::invalid_argument(std::string(label) + ": paths must be str, bytes or path-like");
}

std::vector<openfocus::TiffFrameSpec> ring_parse_tiff_specs(
    const nb::object& paths_obj, const nb::object& offsets_obj,
    const nb::object& byte_counts_obj, const nb::object& big_endian_obj,
    const nb::object& swap_rb_obj, const char* label,
    nb::object gain_normalize_obj,
    nb::object compressions_obj = nb::none(),
    nb::object rows_per_strip_obj = nb::none(),
    nb::object strip_offsets_obj = nb::none(),
    nb::object strip_byte_counts_obj = nb::none()
) {
    const std::string prefix = std::string(label) + ": ";
    nb::object paths = ring_as_sequence_fast(paths_obj, "paths must be a sequence");
    nb::object offsets = ring_as_sequence_fast(offsets_obj, "offsets must be a sequence");
    nb::object byte_counts = ring_as_sequence_fast(byte_counts_obj, "byte_counts must be a sequence");
    nb::object big_endian = ring_as_sequence_fast(big_endian_obj, "big_endian flags must be a sequence");
    nb::object swap_rb = ring_as_sequence_fast(swap_rb_obj, "swap_rb flags must be a sequence");
    const Py_ssize_t count = ring_seq_size(paths);
    if (count < 1 || count > 65536) {
        throw std::invalid_argument(prefix + "between 1 and 65536 TIFF frames required");
    }
    if (ring_seq_size(offsets) != count || ring_seq_size(byte_counts) != count
            || ring_seq_size(big_endian) != count || ring_seq_size(swap_rb) != count) {
        throw std::invalid_argument(prefix + "paths, offsets, byte_counts and flag lists must have equal length");
    }
    nb::object normalize_gain = nb::none();
    if (!gain_normalize_obj.is_none()) {
        normalize_gain = ring_as_sequence_fast(gain_normalize_obj, "gain normalize flags must be a sequence");
        if (ring_seq_size(normalize_gain) != count) {
            throw std::invalid_argument(prefix + "gain normalize flags must match frame count");
        }
    }
    nb::object compressions = nb::none();
    if (!compressions_obj.is_none()) {
        compressions = ring_as_sequence_fast(compressions_obj, "compressions must be a sequence");
        if (ring_seq_size(compressions) != count) {
            throw std::invalid_argument(prefix + "compressions must match frame count");
        }
    }
    nb::object rows_per_strip = nb::none();
    if (!rows_per_strip_obj.is_none()) {
        rows_per_strip = ring_as_sequence_fast(rows_per_strip_obj, "rows_per_strip must be a sequence");
        if (ring_seq_size(rows_per_strip) != count) {
            throw std::invalid_argument(prefix + "rows_per_strip must match frame count");
        }
    }
    if (strip_offsets_obj.is_none() != strip_byte_counts_obj.is_none()) {
        throw std::invalid_argument(prefix + "strip_offsets and strip_byte_counts must both be provided or both None");
    }
    nb::object strip_offsets = nb::none();
    nb::object strip_byte_counts = nb::none();
    if (!strip_offsets_obj.is_none()) {
        strip_offsets = ring_as_sequence_fast(strip_offsets_obj, "strip_offsets must be a sequence");
        strip_byte_counts = ring_as_sequence_fast(strip_byte_counts_obj, "strip_byte_counts must be a sequence");
        if (ring_seq_size(strip_offsets) != count || ring_seq_size(strip_byte_counts) != count) {
            throw std::invalid_argument(prefix + "strip_offsets and strip_byte_counts must match frame count");
        }
    }
    std::vector<openfocus::TiffFrameSpec> specs(static_cast<size_t>(count));
    for (Py_ssize_t i = 0; i < count; ++i) {
        openfocus::TiffFrameSpec& spec = specs[static_cast<size_t>(i)];
        spec.path = ring_py_path(ring_seq_item(paths, i).ptr(), label);
        spec.data_offset = ring_py_u64(ring_seq_item(offsets, i).ptr(), "data offset", label);
        spec.data_bytes = ring_py_u64(ring_seq_item(byte_counts, i).ptr(), "byte count", label);
        const int big = PyObject_IsTrue(ring_seq_item(big_endian, i).ptr());
        if (big < 0) {
            throw nb::python_error();
        }
        const int swap = PyObject_IsTrue(ring_seq_item(swap_rb, i).ptr());
        if (swap < 0) {
            throw nb::python_error();
        }
        spec.big_endian = big != 0;
        spec.swap_rb = swap != 0;
        if (!normalize_gain.is_none()) {
            const int norm = PyObject_IsTrue(ring_seq_item(normalize_gain, i).ptr());
            if (norm < 0) {
                throw nb::python_error();
            }
            spec.normalize_gain = norm != 0;
        }
        if (!compressions.is_none()) {
            const uint64_t comp = ring_py_u64(ring_seq_item(compressions, i).ptr(), "compression", label);
            if (comp > std::numeric_limits<uint16_t>::max()) {
                throw std::invalid_argument(prefix + "compression out of range");
            }
            spec.compression = static_cast<uint16_t>(comp);
        }
        if (!rows_per_strip.is_none()) {
            const uint64_t rps = ring_py_u64(ring_seq_item(rows_per_strip, i).ptr(), "rows_per_strip", label);
            spec.rows_per_strip = rps > std::numeric_limits<uint32_t>::max()
                ? std::numeric_limits<uint32_t>::max() : static_cast<uint32_t>(rps);
        }
        if (!strip_offsets.is_none()) {
            nb::object off_item = ring_seq_item(strip_offsets, i);
            nb::object cnt_item = ring_seq_item(strip_byte_counts, i);
            if (off_item.is_none() != cnt_item.is_none()) {
                throw std::invalid_argument(prefix + "per-frame strip_offsets and strip_byte_counts must both be set or None");
            }
            if (!off_item.is_none()) {
                nb::object frame_offs = ring_as_sequence_fast(off_item, "frame strip_offsets must be a sequence");
                nb::object frame_cnts = ring_as_sequence_fast(cnt_item, "frame strip_byte_counts must be a sequence");
                const Py_ssize_t n_strips = ring_seq_size(frame_offs);
                if (ring_seq_size(frame_cnts) != n_strips) {
                    throw std::invalid_argument(prefix + "per-frame strip_offsets and strip_byte_counts must have equal length");
                }
                spec.strip_offsets.reserve(static_cast<size_t>(n_strips));
                spec.strip_byte_counts.reserve(static_cast<size_t>(n_strips));
                for (Py_ssize_t s = 0; s < n_strips; ++s) {
                    spec.strip_offsets.push_back(
                        ring_py_u64(ring_seq_item(frame_offs, s).ptr(), "strip offset", label));
                    spec.strip_byte_counts.push_back(
                        ring_py_u64(ring_seq_item(frame_cnts, s).ptr(), "strip byte count", label));
                }
            }
        }
    }
    return specs;
}

template <typename NDArray>
void ring_validate_output(
    const NDArray& output, int64_t out_h, int64_t out_w,
    bool u8, const char* label
) {
    const std::string prefix = std::string(label) + ": ";
    const auto out_dtype = u8 ? nb::dtype<uint8_t>() : nb::dtype<float>();
    if (output.dtype() != out_dtype || output.ndim() != 3
            || output.shape(0) != static_cast<size_t>(out_h)
            || output.shape(1) != static_cast<size_t>(out_w)
            || output.shape(2) != 3) {
        throw std::invalid_argument(prefix + "output must be (out_h, out_w, 3) with uint8/uint16 frame dtype");
    }
    if (output.stride(2) != 1 || output.stride(1) != 3
            || output.stride(0) != out_w * 3) {
        throw std::invalid_argument(prefix + "output must be contiguous RGB");
    }
    if (!u8 && !naturally_aligned<float>(output.data())) {
        throw std::invalid_argument(prefix + "uint16 inputs and float output must be naturally aligned");
    }
}

uint16_t* ring_validate_winner(
    const nb::object& winner_obj, int64_t out_h, int64_t out_w, const char* label
) {
    if (winner_obj.is_none()) {
        return nullptr;
    }
    const std::string prefix = std::string(label) + ": ";
    auto win_arr = nb::cast<U16_2D>(winner_obj);
    if (win_arr.ndim() != 2
            || static_cast<int64_t>(win_arr.shape(0)) != out_h
            || static_cast<int64_t>(win_arr.shape(1)) != out_w
            || win_arr.stride(1) != 1 || win_arr.stride(0) != out_w) {
        throw std::invalid_argument(prefix + "winner must be contiguous (out_h, out_w) uint16");
    }
    return win_arr.data();
}

nb::dict of_fuse_openfocus_c_ring_py(
    ConstAnyCpuArray frames, ConstAnyCpuArray matrices, ConstAnyCpuArray gains,
    ConstAnyCpuArray wtab, AnyCpuArray output,
    int64_t out_h, int64_t out_w, double smoothing,
    int num_slots, int producer_workers, int fuse_threads,
    bool allow_simd, int64_t cancel_at,
    nb::object winner_obj, int64_t q0, int64_t t0, int64_t fc0
) {
    const bool u8 = frames.dtype() == nb::dtype<uint8_t>();
    if ((!u8 && frames.dtype() != nb::dtype<uint16_t>())) {
        throw std::invalid_argument("openfocus_c ring: uint8 or uint16 RGB frames required");
    }
    if (frames.ndim() != 4 || frames.shape(0) < 1 || frames.shape(1) < 1
            || frames.shape(2) < 1 || frames.shape(3) != 3) {
        throw std::invalid_argument("openfocus_c ring: frames must be (N, H, W, 3)");
    }
    const size_t num_frames = frames.shape(0);
    const int64_t height = static_cast<int64_t>(frames.shape(1));
    const int64_t width = static_cast<int64_t>(frames.shape(2));
    if (frames.stride(3) != 1 || frames.stride(2) != 3
            || frames.stride(1) != width * 3 || frames.stride(0) != height * width * 3) {
        throw std::invalid_argument("openfocus_c ring: frames must be contiguous RGB");
    }
    if (out_h <= 0 || out_w <= 0) {
        throw std::invalid_argument("openfocus_c ring: output dimensions must be positive");
    }
    if (num_slots <= 0) {
        throw std::invalid_argument("openfocus_c ring: num_slots must be positive");
    }
    ring_validate_output(output, out_h, out_w, u8, "openfocus_c ring");
    if (!u8 && !naturally_aligned<uint16_t>(frames.data())) {
        throw std::invalid_argument("openfocus_c ring: uint16 inputs and float output must be naturally aligned");
    }
    uint16_t* winner = ring_validate_winner(winner_obj, out_h, out_w, "openfocus_c ring");

    const std::vector<double> minv = ring_build_inverse_matrices(matrices, num_frames, "openfocus_c ring");
    const std::vector<float> gains3 = ring_build_gains_rgb(gains, num_frames, "openfocus_c ring");
    ring_validate_weight_table(wtab, u8, "openfocus_c ring");

    const int itemsize = u8 ? 1 : 2;
    openfocus::OpenFocusCRingSummary summary;
    {
        nb::gil_scoped_release release;
        summary = openfocus::of_fuse_openfocus_c_ring_cpp(
            static_cast<const uint8_t*>(frames.data()), itemsize, num_frames,
            height, width, minv.data(), gains3.data(), wtab.data(),
            static_cast<uint8_t*>(output.data()), winner, out_h, out_w,
            smoothing, static_cast<size_t>(num_slots), producer_workers,
            fuse_threads, allow_simd, cancel_at, q0, t0, fc0);
    }
    return ring_summary_dict(summary.consumed, summary.allocated_bytes,
                             summary.order_ok, summary.checksum_ok, summary.cancelled);
}

nb::dict of_fuse_openfocus_a_ring_py(
    ConstAnyCpuArray frames, ConstAnyCpuArray matrices, ConstAnyCpuArray gains,
    ConstAnyCpuArray wtab, AnyCpuArray output,
    int64_t out_h, int64_t out_w, int radius, double blend_smoothing,
    int num_slots, int producer_workers, int fuse_threads,
    bool allow_simd, int64_t cancel_at
) {
    const bool u8 = frames.dtype() == nb::dtype<uint8_t>();
    if ((!u8 && frames.dtype() != nb::dtype<uint16_t>())) {
        throw std::invalid_argument("openfocus_a ring: uint8 or uint16 RGB frames required");
    }
    if (frames.ndim() != 4 || frames.shape(0) < 1 || frames.shape(1) < 1
            || frames.shape(2) < 1 || frames.shape(3) != 3) {
        throw std::invalid_argument("openfocus_a ring: frames must be (N, H, W, 3)");
    }
    const size_t num_frames = frames.shape(0);
    const int64_t height = static_cast<int64_t>(frames.shape(1));
    const int64_t width = static_cast<int64_t>(frames.shape(2));
    if (frames.stride(3) != 1 || frames.stride(2) != 3
            || frames.stride(1) != width * 3 || frames.stride(0) != height * width * 3) {
        throw std::invalid_argument("openfocus_a ring: frames must be contiguous RGB");
    }
    if (out_h <= 0 || out_w <= 0) {
        throw std::invalid_argument("openfocus_a ring: output dimensions must be positive");
    }
    if (radius <= 0) {
        throw std::invalid_argument("openfocus_a ring: radius must be positive");
    }
    if (num_slots <= 0) {
        throw std::invalid_argument("openfocus_a ring: num_slots must be positive");
    }
    ring_validate_output(output, out_h, out_w, u8, "openfocus_a ring");
    if (!u8 && !naturally_aligned<uint16_t>(frames.data())) {
        throw std::invalid_argument("openfocus_a ring: uint16 inputs and float output must be naturally aligned");
    }

    const std::vector<double> minv = ring_build_inverse_matrices(matrices, num_frames, "openfocus_a ring");
    const std::vector<float> gains3 = ring_build_gains_rgb(gains, num_frames, "openfocus_a ring");
    ring_validate_weight_table(wtab, u8, "openfocus_a ring");

    const int itemsize = u8 ? 1 : 2;
    openfocus::OpenFocusARingSummary summary;
    {
        nb::gil_scoped_release release;
        summary = openfocus::of_fuse_openfocus_a_ring_cpp(
            static_cast<const uint8_t*>(frames.data()), itemsize, num_frames,
            height, width, minv.data(), gains3.data(), wtab.data(),
            static_cast<uint8_t*>(output.data()), out_h, out_w,
            radius, blend_smoothing, static_cast<size_t>(num_slots),
            producer_workers, fuse_threads, allow_simd, cancel_at);
    }
    return ring_summary_dict(summary.consumed, summary.allocated_bytes,
                             summary.order_ok, summary.checksum_ok, summary.cancelled);
}

namespace {

nb::dict of_fuse_openfocus_c_tiff_ring_impl_py(
    const std::vector<openfocus::TiffFrameSpec>& specs,
    int64_t in_h, int64_t in_w, int itemsize,
    const ConstAnyCpuArray& matrices, const ConstAnyCpuArray& gains,
    const ConstAnyCpuArray& wtab, const AnyCpuArray& output,
    int64_t out_h, int64_t out_w, double smoothing,
    int num_slots, int producer_workers, int fuse_threads,
    bool allow_simd, int64_t cancel_at,
    const nb::object& winner_obj, int64_t q0, int64_t t0, int64_t fc0,
    int warp_threads, nb::object on_frame_obj = nb::none()
) {
    const size_t num_frames = specs.size();
    if (itemsize != 1 && itemsize != 2) {
        throw std::invalid_argument("openfocus_c tiff ring: uint8 or uint16 RGB frames required");
    }
    if (num_frames == 0 || num_frames > 65536u) {
        throw std::invalid_argument("openfocus_c tiff ring: between 1 and 65536 frames required");
    }
    if (in_h <= 0 || in_w <= 0 || out_h <= 0 || out_w <= 0) {
        throw std::invalid_argument("openfocus_c tiff ring: invalid image geometry");
    }
    if (num_slots <= 0) {
        throw std::invalid_argument("openfocus_c tiff ring: num_slots must be positive");
    }
    const bool u8 = itemsize == 1;
    ring_validate_output(output, out_h, out_w, u8, "openfocus_c tiff ring");
    uint16_t* winner = ring_validate_winner(winner_obj, out_h, out_w, "openfocus_c tiff ring");
    const std::vector<double> minv = ring_build_inverse_matrices(
        matrices, num_frames, "openfocus_c tiff ring");
    const std::vector<float> gains3 = ring_build_gains_rgb(
        gains, num_frames, "openfocus_c tiff ring");
    ring_validate_weight_table(wtab, u8, "openfocus_c tiff ring");

    std::function<bool(size_t)> on_frame_cb;
    if (!on_frame_obj.is_none()) {
        on_frame_cb = [&on_frame_obj](size_t done) -> bool {
            nb::gil_scoped_acquire gil;
            return nb::cast<bool>(on_frame_obj(done));
        };
    }

    openfocus::OpenFocusCRingSummary summary;
    {
        nb::gil_scoped_release release;
        summary = openfocus::of_fuse_openfocus_c_tiff_ring_cpp(
            specs.data(), itemsize, num_frames, in_h, in_w,
            minv.data(), gains3.data(), wtab.data(),
            static_cast<uint8_t*>(output.data()), winner, out_h, out_w,
            smoothing, static_cast<size_t>(num_slots), producer_workers,
            fuse_threads, allow_simd, cancel_at, q0, t0, fc0, warp_threads,
            on_frame_cb);
    }
    return ring_summary_dict(summary.consumed, summary.allocated_bytes,
                             summary.order_ok, summary.checksum_ok, summary.cancelled);
}

nb::dict of_fuse_openfocus_c_tiff_ring_py(
    const nb::object& paths_obj, const nb::object& offsets_obj,
    const nb::object& byte_counts_obj, const nb::object& big_endian_obj,
    const nb::object& swap_rb_obj,
    int64_t in_h, int64_t in_w, int itemsize,
    ConstAnyCpuArray matrices, ConstAnyCpuArray gains,
    ConstAnyCpuArray wtab, AnyCpuArray output,
    int64_t out_h, int64_t out_w, double smoothing,
    int num_slots, int producer_workers, int fuse_threads,
    bool allow_simd, int64_t cancel_at,
    nb::object winner_obj, int64_t q0, int64_t t0, int64_t fc0,
    nb::object gain_normalize_obj, int warp_threads,
    nb::object on_frame_obj = nb::none(),
    nb::object compressions_obj = nb::none(),
    nb::object rows_per_strip_obj = nb::none(),
    nb::object strip_offsets_obj = nb::none(),
    nb::object strip_byte_counts_obj = nb::none()
) {
    const auto specs = ring_parse_tiff_specs(
        paths_obj, offsets_obj, byte_counts_obj, big_endian_obj, swap_rb_obj,
        "openfocus_c tiff ring", gain_normalize_obj,
        compressions_obj, rows_per_strip_obj, strip_offsets_obj, strip_byte_counts_obj);
    return of_fuse_openfocus_c_tiff_ring_impl_py(
        specs, in_h, in_w, itemsize, matrices, gains, wtab, output,
        out_h, out_w, smoothing, num_slots, producer_workers, fuse_threads,
        allow_simd, cancel_at, winner_obj, q0, t0, fc0, warp_threads, on_frame_obj);
}

nb::dict of_fuse_openfocus_c_tiff_ring_grouped_py(
    const nb::object& tiff_specs_obj, const nb::object& geometry_obj,
    ConstAnyCpuArray matrices, ConstAnyCpuArray gains,
    ConstAnyCpuArray wtab, AnyCpuArray output, const nb::object& out_shape_obj,
    double smoothing, int num_slots, int producer_workers, int fuse_threads,
    bool allow_simd, int64_t cancel_at,
    nb::object winner_obj, int64_t q0, int64_t t0, int64_t fc0,
    nb::object gain_normalize_obj, int warp_threads,
    nb::object on_frame_obj = nb::none(),
    nb::object compressions_obj = nb::none(),
    nb::object rows_per_strip_obj = nb::none(),
    nb::object strip_offsets_obj = nb::none(),
    nb::object strip_byte_counts_obj = nb::none()
) {
    const char* label = "openfocus_c tiff ring";
    const std::string prefix = std::string(label) + ": ";
    nb::object spec_group = ring_as_sequence_fast(tiff_specs_obj, "tiff_specs must be a sequence");
    if (ring_seq_size(spec_group) != 5) {
        throw std::invalid_argument(prefix + "tiff_specs must be (paths, offsets, byte_counts, big_endian_flags, swap_rb_flags)");
    }
    const auto specs = ring_parse_tiff_specs(
        ring_seq_item(spec_group, 0), ring_seq_item(spec_group, 1),
        ring_seq_item(spec_group, 2), ring_seq_item(spec_group, 3),
        ring_seq_item(spec_group, 4), label, gain_normalize_obj,
        compressions_obj, rows_per_strip_obj, strip_offsets_obj, strip_byte_counts_obj);
    nb::object geometry = ring_as_sequence_fast(geometry_obj, "geometry must be a sequence");
    if (ring_seq_size(geometry) != 3) {
        throw std::invalid_argument(prefix + "geometry must be (in_h, in_w, itemsize)");
    }
    const int64_t in_h = ring_py_i64(ring_seq_item(geometry, 0).ptr(), "in_h", label);
    const int64_t in_w = ring_py_i64(ring_seq_item(geometry, 1).ptr(), "in_w", label);
    const int itemsize = static_cast<int>(ring_py_i64(ring_seq_item(geometry, 2).ptr(), "itemsize", label));
    nb::object out_shape = ring_as_sequence_fast(out_shape_obj, "out_shape must be a sequence");
    if (ring_seq_size(out_shape) != 2) {
        throw std::invalid_argument(prefix + "output shape must be (out_h, out_w)");
    }
    const int64_t out_h = ring_py_i64(ring_seq_item(out_shape, 0).ptr(), "out_h", label);
    const int64_t out_w = ring_py_i64(ring_seq_item(out_shape, 1).ptr(), "out_w", label);
    return of_fuse_openfocus_c_tiff_ring_impl_py(
        specs, in_h, in_w, itemsize, matrices, gains, wtab, output,
        out_h, out_w, smoothing, num_slots, producer_workers, fuse_threads,
        allow_simd, cancel_at, winner_obj, q0, t0, fc0, warp_threads, on_frame_obj);
}

nb::dict of_fuse_openfocus_a_tiff_ring_impl_py(
    const std::vector<openfocus::TiffFrameSpec>& specs,
    int64_t in_h, int64_t in_w, int itemsize,
    const ConstAnyCpuArray& matrices, const ConstAnyCpuArray& gains,
    const ConstAnyCpuArray& wtab, const AnyCpuArray& output,
    int64_t out_h, int64_t out_w, int radius, double blend_smoothing,
    int num_slots, int producer_workers, int fuse_threads,
    bool allow_simd, int64_t cancel_at, int warp_threads,
    nb::object on_frame_obj = nb::none()
) {
    const size_t num_frames = specs.size();
    if (itemsize != 1 && itemsize != 2) {
        throw std::invalid_argument("openfocus_a tiff ring: uint8 or uint16 RGB frames required");
    }
    if (num_frames == 0 || num_frames > 65536u) {
        throw std::invalid_argument("openfocus_a tiff ring: between 1 and 65536 frames required");
    }
    if (in_h <= 0 || in_w <= 0 || out_h <= 0 || out_w <= 0) {
        throw std::invalid_argument("openfocus_a tiff ring: invalid image geometry");
    }
    if (radius <= 0) {
        throw std::invalid_argument("openfocus_a tiff ring: radius must be positive");
    }
    if (num_slots <= 0) {
        throw std::invalid_argument("openfocus_a tiff ring: num_slots must be positive");
    }
    const bool u8 = itemsize == 1;
    ring_validate_output(output, out_h, out_w, u8, "openfocus_a tiff ring");
    const std::vector<double> minv = ring_build_inverse_matrices(
        matrices, num_frames, "openfocus_a tiff ring");
    const std::vector<float> gains3 = ring_build_gains_rgb(
        gains, num_frames, "openfocus_a tiff ring");
    ring_validate_weight_table(wtab, u8, "openfocus_a tiff ring");

    std::function<bool(size_t)> on_frame_cb;
    if (!on_frame_obj.is_none()) {
        on_frame_cb = [&on_frame_obj](size_t done) -> bool {
            nb::gil_scoped_acquire gil;
            return nb::cast<bool>(on_frame_obj(done));
        };
    }

    openfocus::OpenFocusARingSummary summary;
    {
        nb::gil_scoped_release release;
        summary = openfocus::of_fuse_openfocus_a_tiff_ring_cpp(
            specs.data(), itemsize, num_frames, in_h, in_w,
            minv.data(), gains3.data(), wtab.data(),
            static_cast<uint8_t*>(output.data()), out_h, out_w,
            radius, blend_smoothing, static_cast<size_t>(num_slots),
            producer_workers, fuse_threads, allow_simd, cancel_at, warp_threads,
            on_frame_cb);
    }
    return ring_summary_dict(summary.consumed, summary.allocated_bytes,
                             summary.order_ok, summary.checksum_ok, summary.cancelled);
}

nb::dict of_fuse_openfocus_a_tiff_ring_py(
    const nb::object& paths_obj, const nb::object& offsets_obj,
    const nb::object& byte_counts_obj, const nb::object& big_endian_obj,
    const nb::object& swap_rb_obj,
    int64_t in_h, int64_t in_w, int itemsize,
    ConstAnyCpuArray matrices, ConstAnyCpuArray gains,
    ConstAnyCpuArray wtab, AnyCpuArray output,
    int64_t out_h, int64_t out_w, int radius, double blend_smoothing,
    int num_slots, int producer_workers, int fuse_threads,
    bool allow_simd, int64_t cancel_at,
    nb::object gain_normalize_obj, int warp_threads,
    nb::object on_frame_obj = nb::none(),
    nb::object compressions_obj = nb::none(),
    nb::object rows_per_strip_obj = nb::none(),
    nb::object strip_offsets_obj = nb::none(),
    nb::object strip_byte_counts_obj = nb::none()
) {
    const auto specs = ring_parse_tiff_specs(
        paths_obj, offsets_obj, byte_counts_obj, big_endian_obj, swap_rb_obj,
        "openfocus_a tiff ring", gain_normalize_obj,
        compressions_obj, rows_per_strip_obj, strip_offsets_obj, strip_byte_counts_obj);
    return of_fuse_openfocus_a_tiff_ring_impl_py(
        specs, in_h, in_w, itemsize, matrices, gains, wtab, output,
        out_h, out_w, radius, blend_smoothing, num_slots, producer_workers,
        fuse_threads, allow_simd, cancel_at, warp_threads, on_frame_obj);
}

nb::dict of_fuse_openfocus_a_tiff_ring_grouped_py(
    const nb::object& tiff_specs_obj, const nb::object& geometry_obj,
    ConstAnyCpuArray matrices, ConstAnyCpuArray gains,
    ConstAnyCpuArray wtab, AnyCpuArray output, const nb::object& out_shape_obj,
    int64_t radius, double blend_smoothing,
    int num_slots, int producer_workers, int fuse_threads,
    bool allow_simd, int64_t cancel_at,
    nb::object gain_normalize_obj, int warp_threads,
    nb::object on_frame_obj = nb::none(),
    nb::object compressions_obj = nb::none(),
    nb::object rows_per_strip_obj = nb::none(),
    nb::object strip_offsets_obj = nb::none(),
    nb::object strip_byte_counts_obj = nb::none()
) {
    const char* label = "openfocus_a tiff ring";
    const std::string prefix = std::string(label) + ": ";
    nb::object spec_group = ring_as_sequence_fast(tiff_specs_obj, "tiff_specs must be a sequence");
    if (ring_seq_size(spec_group) != 5) {
        throw std::invalid_argument(prefix + "tiff_specs must be (paths, offsets, byte_counts, big_endian_flags, swap_rb_flags)");
    }
    const auto specs = ring_parse_tiff_specs(
        ring_seq_item(spec_group, 0), ring_seq_item(spec_group, 1),
        ring_seq_item(spec_group, 2), ring_seq_item(spec_group, 3),
        ring_seq_item(spec_group, 4), label, gain_normalize_obj,
        compressions_obj, rows_per_strip_obj, strip_offsets_obj, strip_byte_counts_obj);
    nb::object geometry = ring_as_sequence_fast(geometry_obj, "geometry must be a sequence");
    if (ring_seq_size(geometry) != 3) {
        throw std::invalid_argument(prefix + "geometry must be (in_h, in_w, itemsize)");
    }
    const int64_t in_h = ring_py_i64(ring_seq_item(geometry, 0).ptr(), "in_h", label);
    const int64_t in_w = ring_py_i64(ring_seq_item(geometry, 1).ptr(), "in_w", label);
    const int itemsize = static_cast<int>(ring_py_i64(ring_seq_item(geometry, 2).ptr(), "itemsize", label));
    nb::object out_shape = ring_as_sequence_fast(out_shape_obj, "out_shape must be a sequence");
    if (ring_seq_size(out_shape) != 2) {
        throw std::invalid_argument(prefix + "output shape must be (out_h, out_w)");
    }
    const int64_t out_h = ring_py_i64(ring_seq_item(out_shape, 0).ptr(), "out_h", label);
    const int64_t out_w = ring_py_i64(ring_seq_item(out_shape, 1).ptr(), "out_w", label);
    return of_fuse_openfocus_a_tiff_ring_impl_py(
        specs, in_h, in_w, itemsize, matrices, gains, wtab, output,
        out_h, out_w, radius, blend_smoothing, num_slots, producer_workers,
        fuse_threads, allow_simd, cancel_at, warp_threads, on_frame_obj);
}

}  // namespace

NB_MODULE(_openfocus_native, m) {
    m.doc() = "OpenFocus C++17 native compute kernels";
    m.def("abi_version", []() { return kAbiVersion; });
    m.def("compiler_info", &compiler_info);
    m.def("background_area4", &background_area4_py, nb::arg("image").noconvert(),
          nb::arg("mask").none().noconvert(), nb::arg("gains").noconvert(),
          nb::arg("small").noconvert(), nb::arg("coverage").none().noconvert(), nb::arg("threads"));
    m.def("simd_info", &openfocus::simd::simd_info);
    m.def("set_force_scalar", &openfocus::simd::set_force_scalar, nb::arg("force"));
    m.def(
        "parallel_sum_smoke",
        &parallel_sum_smoke,
        nb::arg("arr"),
        nb::arg("num_threads") = 0
    );
    m.def(
        "ecc_check_identical_and_stats",
        &ecc_check_identical_and_stats_py,
        nb::arg("tpl"),
        nb::arg("src"),
        nb::arg("num_threads") = 1
    );
    m.def(
        "ecc_eval_rho_warped",
        &ecc_eval_rho_warped_py,
        nb::arg("tpl"),
        nb::arg("src"),
        nb::arg("W"),
        nb::arg("y0"),
        nb::arg("y1"),
        nb::arg("x0"),
        nb::arg("x1"),
        nb::arg("all_in")
    );
    m.def(
        "ecc_refine_pyramids",
        &ecc_refine_pyramids_py,
        nb::arg("tpl_pyr"),
        nb::arg("src_pyr"),
        nb::arg("W_init"),
        nb::arg("rho_ident_full"),
        nb::arg("max_iter") = 50,
        nb::arg("eps") = 1e-4,
        nb::arg("num_threads") = 1
    );
    m.def(
        "ecc_refine_pyramids_fast",
        &ecc_refine_pyramids_fast_py,
        nb::arg("tpl_pyr"),
        nb::arg("src_pyr"),
        nb::arg("W_init"),
        nb::arg("rho_ident_full"),
        nb::arg("max_iter") = 50,
        nb::arg("eps") = 1e-4,
        nb::arg("num_threads") = 1
    );
    m.def("of_gray_rows", &of_gray_rows_py);
    m.def("of_down2_rows", &of_down2_rows_py);
    m.def("of_burt_laplacian_rows", &of_burt_laplacian_rows_py);
    m.def("of_select_rows_a", &of_select_rows_a_py);
    m.def("of_blend_low_response_rows", &of_blend_low_response_rows_py);
    m.def(
        "of_depth_axis_iir",
        &of_depth_axis_iir_py,
        nb::arg("src"),
        nb::arg("guide").none(),
        nb::arg("output"),
        nb::arg("q"),
        nb::arg("t"),
        nb::arg("tm"),
        nb::arg("tl"),
        nb::arg("count"),
        nb::arg("axis"),
        nb::arg("num_threads")
    );
    m.def("of_activity_rows", &of_activity_rows_py);
    m.def("of_detail_rows", &of_detail_rows_py);
    m.def("of_smooth_detail_rows", &of_smooth_detail_rows_py);
    m.def("of_initialize_detail_rows", &of_initialize_detail_rows_py);
    m.def("of_select_detail_rows", &of_select_detail_rows_py);
    m.def("of_detail_confidence_rows", &of_detail_confidence_rows_py);
    m.def("of_apply_detail_rows", &of_apply_detail_rows_py);
    m.def(
        "of_initialize_activity_rows",
        &of_initialize_activity_rows_py,
        nb::arg("activity"),
        nb::arg("depth"),
        nb::arg("votes").none(),
        nb::arg("reciprocal"),
        nb::arg("start"),
        nb::arg("stop")
    );
    m.def(
        "of_select_activity_rows",
        &of_select_activity_rows_py,
        nb::arg("activity"),
        nb::arg("best"),
        nb::arg("depth"),
        nb::arg("votes").none(),
        nb::arg("code"),
        nb::arg("reciprocal"),
        nb::arg("start"),
        nb::arg("stop")
    );
    m.def("of_confidence_hist_rows", &of_confidence_hist_rows_py);
    m.def("of_guide_rows", &of_guide_rows_py);
    m.def("of_snap_rows", &of_snap_rows_py);
    m.def("of_resample_rows_u16", &of_resample_rows_u16_py);
    m.def("of_merge_rows", &of_merge_rows_py);
    m.def("of_active_source_rows", &of_active_source_rows_py);
    m.def("of_output_u16_to_u8_rows", &of_output_u16_to_u8_rows_py);
    m.def("of_output_u16_to_f32_rows", &of_output_u16_to_f32_rows_py);
    m.def("of_pyr_down_from_raw", &of_pyr_down_from_raw_py);
    m.def("of_pyr_down_f32", &of_pyr_down_f32_py);
    m.def("of_pyr_level0_weights_from_raw", &of_pyr_level0_weights_from_raw_py);
    m.attr("OF_PYR_HAS_NOISE_FLOOR") = true;
    m.def(
        "of_pyr_level0_merge_from_raw",
        &of_pyr_level0_merge_from_raw_py,
        nb::arg("coarse"),
        nb::arg("source"),
        nb::arg("weight"),
        nb::arg("accumulator"),
        nb::arg("best"),
        nb::arg("winner").none(),
        nb::arg("scratch"),
        nb::arg("factor"),
        nb::arg("first"),
        nb::arg("index"),
        nb::arg("start"),
        nb::arg("stop"),
        nb::arg("noise_floor") = 0
    );
    m.def("of_pyr_detail_weight_f32", &of_pyr_detail_weight_f32_py);
    m.def(
        "of_pyr_merge_f32",
        &of_pyr_merge_f32_py,
        nb::arg("detail"),
        nb::arg("weight"),
        nb::arg("accumulator"),
        nb::arg("best"),
        nb::arg("winner").none(),
        nb::arg("first"),
        nb::arg("index"),
        nb::arg("start"),
        nb::arg("stop"),
        nb::arg("noise_floor") = 0
    );
    m.def(
        "of_pyr_merge_soft_f32",
        &of_pyr_merge_soft_f32_py,
        nb::arg("detail"),
        nb::arg("weight"),
        nb::arg("accumulator"),
        nb::arg("wsum"),
        nb::arg("first"),
        nb::arg("start"),
        nb::arg("stop")
    );
    m.def("of_pyr_reconstruct_f32", &of_pyr_reconstruct_f32_py);
    m.def("of_pyr_output_f32", &of_pyr_output_f32_py);
    m.def("of_pyr_worker_scratch_floats", &of_pyr_worker_scratch_floats_py);
    m.def(
        "of_pyr_normalize_parallel",
        &of_pyr_normalize_parallel_py,
        nb::arg("source"),
        nb::arg("output"),
        nb::arg("factor"),
        nb::arg("num_threads") = 1
    );
    m.def(
        "of_pyr_process_level0_raw",
        &of_pyr_process_level0_raw_py,
        nb::arg("source"),
        nb::arg("coarse0"),
        nb::arg("accumulator0"),
        nb::arg("best0"),
        nb::arg("weight0").none(),
        nb::arg("winner").none(),
        nb::arg("scratch_pool"),
        nb::arg("factor"),
        nb::arg("first"),
        nb::arg("index"),
        nb::arg("q"),
        nb::arg("t"),
        nb::arg("filter_count"),
        nb::arg("num_threads") = 1,
        nb::arg("noise_floor") = 0
    );
    m.def(
        "of_pyr_process_level_f32",
        &of_pyr_process_level_f32_py,
        nb::arg("fine"),
        nb::arg("coarse"),
        nb::arg("accumulator"),
        nb::arg("best"),
        nb::arg("weight").none(),
        nb::arg("winner").none(),
        nb::arg("scratch_pool"),
        nb::arg("first"),
        nb::arg("index"),
        nb::arg("q"),
        nb::arg("t"),
        nb::arg("filter_count"),
        nb::arg("num_threads") = 1,
        nb::arg("noise_floor") = 0
    );
    m.def(
        "of_pyr_pool_weight_2x2",
        &of_pyr_pool_weight_2x2_py,
        nb::arg("src_w"),
        nb::arg("dst_w"),
        nb::arg("num_threads") = 1
    );
    m.def(
        "of_pyr_process_guided_level_f32",
        &of_pyr_process_guided_level_f32_py,
        nb::arg("fine"),
        nb::arg("coarse"),
        nb::arg("prev_w"),
        nb::arg("cur_w"),
        nb::arg("accumulator"),
        nb::arg("best"),
        nb::arg("scratch_pool"),
        nb::arg("first"),
        nb::arg("num_threads") = 1
    );
    m.attr("OF_PYR_HAS_GUIDED") = true;
    m.def(
        "of_pyr_reconstruct_level_f32",
        &of_pyr_reconstruct_level_f32_py,
        nb::arg("coarse"),
        nb::arg("target"),
        nb::arg("scratch_pool"),
        nb::arg("num_threads") = 1
    );
    m.def(
        "of_pyr_reconstruct_and_output",
        &of_pyr_reconstruct_and_output_py,
        nb::arg("coarse"),
        nb::arg("detail"),
        nb::arg("output"),
        nb::arg("is_u8"),
        nb::arg("scratch_pool"),
        nb::arg("num_threads") = 1
    );
    m.def(
        "of_pyr_output_parallel_f32",
        &of_pyr_output_parallel_f32_py,
        nb::arg("source"),
        nb::arg("output"),
        nb::arg("is_u8"),
        nb::arg("num_threads") = 1
    );
    m.def(
        "of_pyr_process_frame_raw",
        &of_pyr_process_frame_raw_py,
        nb::arg("source"),
        nb::arg("rolling0").none(),
        nb::arg("rolling1"),
        nb::arg("accumulators"),
        nb::arg("best"),
        nb::arg("guided_w"),
        nb::arg("weight0").none(),
        nb::arg("coarsest"),
        nb::arg("coarsest_w"),
        nb::arg("winner").none(),
        nb::arg("scratch_pool"),
        nb::arg("factor"),
        nb::arg("first"),
        nb::arg("index"),
        nb::arg("q"),
        nb::arg("t"),
        nb::arg("filter_count"),
        nb::arg("num_threads") = 1,
        nb::arg("noise_floor") = 0
    );
    m.attr("OF_PYR_HAS_FRAME_RAW") = true;
    m.def("of_a_process_frame", &of_a_process_frame_py);
    m.def("of_a_blend_background_parallel", &of_a_blend_background_parallel_py);
    m.def("of_output_codes_parallel", &of_output_codes_parallel_py);
    m.def("of_b_prepare_half_and_detail", &of_b_prepare_half_and_detail_py,
          nb::arg("source"), nb::arg("half_out"), nb::arg("detail_out").none(),
          nb::arg("v_idx"), nb::arg("v_w"), nb::arg("v_cnt"),
          nb::arg("h_idx"), nb::arg("h_w"), nb::arg("h_cnt"),
          nb::arg("scale"), nb::arg("num_threads") = 1);
    m.def("of_b_activity_and_select", &of_b_activity_and_select_py,
          nb::arg("half_gray"), nb::arg("work_buf"), nb::arg("detail_plane").none(),
          nb::arg("best"), nb::arg("depth"), nb::arg("votes").none(),
          nb::arg("detail_best").none(), nb::arg("detail_second").none(), nb::arg("detail_winner").none(),
          nb::arg("q_fine"), nb::arg("t_fine"), nb::arg("r_fine"),
          nb::arg("q_coarse"), nb::arg("t_coarse"), nb::arg("r_coarse"),
          nb::arg("code"), nb::arg("reciprocal"),
          nb::arg("first"), nb::arg("preserve_detail"), nb::arg("num_threads") = 1);
    m.def("of_depth_post_confidence_and_hist", &of_depth_post_confidence_and_hist_py,
          nb::arg("best"), nb::arg("votes").none(),
          nb::arg("detail_best").none(), nb::arg("detail_second").none(),
          nb::arg("hist").none(), nb::arg("num_threads") = 1);
    m.def("of_depth_guide_parallel", &of_depth_guide_parallel_py);
    m.def("of_depth_snap_and_detail_parallel", &of_depth_snap_and_detail_parallel_py,
          nb::arg("depth"), nb::arg("snap_lut").none(), nb::arg("step"),
          nb::arg("detail_second").none(), nb::arg("detail_winner").none(),
          nb::arg("num_threads") = 1);
    m.def("of_resample_u16_parallel", &of_resample_u16_parallel_py);
    m.def("of_b_active_sources_parallel", &of_b_active_sources_parallel_py,
          nb::arg("depth"), nb::arg("step"), nb::arg("active"),
          nb::arg("tiles").none(), nb::arg("tile_size"), nb::arg("num_threads") = 1);
    m.def("of_b_active_row_spans", &of_b_active_row_spans_py,
          nb::arg("depth"), nb::arg("step"), nb::arg("row_min"),
          nb::arg("row_max"), nb::arg("count"), nb::arg("num_threads") = 1);
    m.def("of_b_merge_frame_parallel", &of_b_merge_frame_parallel_py,
          nb::arg("accumulator"), nb::arg("image"), nb::arg("depth"),
          nb::arg("index"), nb::arg("step"), nb::arg("scale"), nb::arg("first"),
          nb::arg("frame_tiles").none(), nb::arg("tile_size"), nb::arg("num_threads") = 1);
    m.def("of_table_rows", &of_table_rows_py);
    m.def("of_fill_half_axis", &of_fill_half_axis_py);
    m.def("of_fill_linear_axis", &of_fill_linear_axis_py);
    m.def("of_exposure_mean", &of_exposure_mean_py,
          nb::arg("image"), nb::arg("normalize_uint16"), nb::arg("num_threads") = 4);
    m.def("of_exposure_u16_rgb_sums", &of_exposure_u16_rgb_sums_py, nb::arg("image").noconvert());
    m.def("of_apply_exposure_gain", &of_apply_exposure_gain_py,
          nb::arg("image"), nb::arg("output"), nb::arg("gain"),
          nb::arg("start"), nb::arg("stop"), nb::arg("num_threads") = 1);
    m.def("of_quantize_output", &of_quantize_output_py,
          nb::arg("src"), nb::arg("dst"), nb::arg("is_16bit"), nb::arg("num_threads") = 4);
    m.def("of_tile_accumulate", &of_tile_accumulate_py,
          nb::arg("acc"), nb::arg("weight_acc"), nb::arg("tile"), nb::arg("weight2d"),
          nb::arg("x0"), nb::arg("y0"), nb::arg("num_threads") = 4);
    m.def("of_tile_finalize", &of_tile_finalize_py);
    m.def("of_u16_to_display_u8", &of_u16_to_display_u8_py,
          nb::arg("src"), nb::arg("dst"), nb::arg("bgr_rev") = false, nb::arg("num_threads") = 8);
    m.def("of_bgr_to_rgb", &of_bgr_to_rgb_py,
          nb::arg("src"), nb::arg("dst"), nb::arg("num_threads") = 8);
    m.def("of_align_swap_rgb_to_bgr_rows", &of_align_swap_rgb_to_bgr_rows_py);
    m.def("of_align_swap_bgr_inplace_rows", &of_align_swap_bgr_inplace_rows_py);
    m.def("of_align_gray16_rows", &of_align_gray16_rows_py);
    m.def("of_align_down_half_rows", &of_align_down_half_rows_py);
    m.def("of_align_blur5", &of_align_blur5_py);
    m.def("of_align_sample_gradient", &of_align_sample_gradient_py);
    m.def("of_align_fast_downsize_u16_rows", &of_align_fast_downsize_u16_rows_py);
    m.def("of_align_warp_int_rows", &of_align_warp_int_rows_py);
    m.def("of_align_warp_alignment_int_rows", &of_align_warp_alignment_int_rows_py);
    m.def("of_lanczos4_warp_rows", &of_lanczos4_warp_rows_py,
          nb::arg("src").noconvert(), nb::arg("dst").noconvert(), nb::arg("minv").noconvert(),
          nb::arg("wtab").noconvert(), nb::arg("row_start"), nb::arg("row_stop"), nb::arg("allow_simd"),
          nb::arg("tiles").none().noconvert() = nb::none(), nb::arg("tile_size") = 0);
    m.def("of_ring_self_test_cpp", &of_ring_self_test_cpp_py,
          nb::arg("num_frames"), nb::arg("num_slots"), nb::arg("num_workers"),
          nb::arg("slot_bytes"), nb::arg("cancel_at") = -1, nb::arg("fail_at") = -1);
    m.def("of_ring_warp_gain_stack_cpp", &of_ring_warp_gain_stack_cpp_py,
          nb::arg("frames").noconvert(), nb::arg("matrices").noconvert(),
          nb::arg("gains").noconvert(), nb::arg("wtab").noconvert(),
          nb::arg("output").noconvert(), nb::arg("out_h"), nb::arg("out_w"),
          nb::arg("num_slots") = 3, nb::arg("num_workers") = 4,
          nb::arg("allow_simd") = true, nb::arg("cancel_at") = -1);
    m.def("of_fuse_openfocus_c_ring", &of_fuse_openfocus_c_ring_py,
          nb::arg("frames").noconvert(), nb::arg("matrices").noconvert(),
          nb::arg("gains").noconvert(), nb::arg("wtab").noconvert(),
          nb::arg("output").noconvert(), nb::arg("out_h"), nb::arg("out_w"),
          nb::arg("smoothing") = 2.4,
          nb::arg("num_slots") = 3, nb::arg("producer_workers") = 4,
          nb::arg("fuse_threads") = 1, nb::arg("allow_simd") = true,
          nb::arg("cancel_at") = -1, nb::arg("winner").none().noconvert() = nb::none(),
          nb::arg("q0") = -1, nb::arg("t0") = -1, nb::arg("fc0") = -1);
    m.def("of_fuse_openfocus_a_ring", &of_fuse_openfocus_a_ring_py,
          nb::arg("frames").noconvert(), nb::arg("matrices").noconvert(),
          nb::arg("gains").noconvert(), nb::arg("wtab").noconvert(),
          nb::arg("output").noconvert(), nb::arg("out_h"), nb::arg("out_w"),
          nb::arg("radius"), nb::arg("blend_smoothing") = 4.0,
          nb::arg("num_slots") = 3, nb::arg("producer_workers") = 4,
          nb::arg("fuse_threads") = 1, nb::arg("allow_simd") = true,
          nb::arg("cancel_at") = -1);
    m.def("of_fuse_openfocus_c_tiff_ring", &of_fuse_openfocus_c_tiff_ring_py,
          nb::arg("paths"), nb::arg("offsets"), nb::arg("byte_counts"),
          nb::arg("big_endian_flags"), nb::arg("swap_rb_flags"),
          nb::arg("in_h"), nb::arg("in_w"), nb::arg("itemsize"),
          nb::arg("matrices").noconvert(), nb::arg("gains").noconvert(),
          nb::arg("wtab").noconvert(), nb::arg("output").noconvert(),
          nb::arg("out_h"), nb::arg("out_w"), nb::arg("smoothing") = 2.4,
          nb::arg("num_slots") = 3, nb::arg("producer_workers") = 4,
          nb::arg("fuse_threads") = 1, nb::arg("allow_simd") = true,
          nb::arg("cancel_at") = -1, nb::arg("winner").none().noconvert() = nb::none(),
          nb::arg("q0") = -1, nb::arg("t0") = -1, nb::arg("fc0") = -1,
          nb::arg("gain_normalize_flags").none().noconvert() = nb::none(),
          nb::arg("warp_threads") = 1, nb::arg("on_frame") = nb::none(),
          nb::arg("compressions") = nb::none(), nb::arg("rows_per_strip") = nb::none(),
          nb::arg("strip_offsets") = nb::none(), nb::arg("strip_byte_counts") = nb::none());
    m.def("of_fuse_openfocus_c_tiff_ring", &of_fuse_openfocus_c_tiff_ring_grouped_py,
          nb::arg("tiff_specs"), nb::arg("geometry"),
          nb::arg("matrices").noconvert(), nb::arg("gains").noconvert(),
          nb::arg("wtab").noconvert(), nb::arg("output").noconvert(),
          nb::arg("out_shape"), nb::arg("smoothing") = 2.4,
          nb::arg("num_slots") = 3, nb::arg("producer_workers") = 4,
          nb::arg("fuse_threads") = 1, nb::arg("allow_simd") = true,
          nb::arg("cancel_at") = -1, nb::arg("winner").none().noconvert() = nb::none(),
          nb::arg("q0") = -1, nb::arg("t0") = -1, nb::arg("fc0") = -1,
          nb::arg("gain_normalize_flags").none().noconvert() = nb::none(),
          nb::arg("warp_threads") = 1, nb::arg("on_frame") = nb::none(),
          nb::arg("compressions") = nb::none(), nb::arg("rows_per_strip") = nb::none(),
          nb::arg("strip_offsets") = nb::none(), nb::arg("strip_byte_counts") = nb::none());
    m.def("of_fuse_openfocus_a_tiff_ring", &of_fuse_openfocus_a_tiff_ring_py,
          nb::arg("paths"), nb::arg("offsets"), nb::arg("byte_counts"),
          nb::arg("big_endian_flags"), nb::arg("swap_rb_flags"),
          nb::arg("in_h"), nb::arg("in_w"), nb::arg("itemsize"),
          nb::arg("matrices").noconvert(), nb::arg("gains").noconvert(),
          nb::arg("wtab").noconvert(), nb::arg("output").noconvert(),
          nb::arg("out_h"), nb::arg("out_w"),
          nb::arg("radius"), nb::arg("blend_smoothing") = 4.0,
          nb::arg("num_slots") = 3, nb::arg("producer_workers") = 4,
          nb::arg("fuse_threads") = 1, nb::arg("allow_simd") = true,
          nb::arg("cancel_at") = -1,
          nb::arg("gain_normalize_flags").none().noconvert() = nb::none(),
          nb::arg("warp_threads") = 1, nb::arg("on_frame") = nb::none(),
          nb::arg("compressions") = nb::none(), nb::arg("rows_per_strip") = nb::none(),
          nb::arg("strip_offsets") = nb::none(), nb::arg("strip_byte_counts") = nb::none());
    m.def("of_fuse_openfocus_a_tiff_ring", &of_fuse_openfocus_a_tiff_ring_grouped_py,
          nb::arg("tiff_specs"), nb::arg("geometry"),
          nb::arg("matrices").noconvert(), nb::arg("gains").noconvert(),
          nb::arg("wtab").noconvert(), nb::arg("output").noconvert(),
          nb::arg("out_shape"), nb::arg("radius"), nb::arg("blend_smoothing") = 4.0,
          nb::arg("num_slots") = 3, nb::arg("producer_workers") = 4,
          nb::arg("fuse_threads") = 1, nb::arg("allow_simd") = true,
          nb::arg("cancel_at") = -1,
          nb::arg("gain_normalize_flags").none().noconvert() = nb::none(),
          nb::arg("warp_threads") = 1, nb::arg("on_frame") = nb::none(),
          nb::arg("compressions") = nb::none(), nb::arg("rows_per_strip") = nb::none(),
          nb::arg("strip_offsets") = nb::none(), nb::arg("strip_byte_counts") = nb::none());
    m.def("of_align_warp_alignment_float_rows", &of_align_warp_alignment_float_rows_py);
    m.def("of_align_valid_mask_rows", &of_align_valid_mask_rows_py);
    m.def("of_align_refine_level", &of_align_refine_level_py);
    m.def("of_align_score_chunk_u16_slice", &of_align_score_chunk_u16_slice_py);
    m.def("of_align_score_grid_4d_slice", &of_align_score_grid_4d_slice_py);
    m.def("of_align_score_grid_4d_parallel", &of_align_score_grid_4d_parallel_py);
    m.def("of_align_perspective_has_rounding_edge", &of_align_perspective_has_rounding_edge_py);
    m.def("of_align_warp_alignment_region_int_rows", &of_align_warp_alignment_region_int_rows_py);
    m.def("of_align_warp_alignment_region_float_rows", &of_align_warp_alignment_region_float_rows_py);
    m.def("of_align_warp_translation_region_int_rows", &of_align_warp_translation_region_int_rows_py);
    m.def("pack_png_scanlines", &pack_png_scanlines_py,
          nb::arg("src"), nb::arg("dst"), nb::arg("num_threads") = 8);
    m.def("bayer_ahd_linear_u16", &bayer_ahd_linear_u16_py,
          nb::arg("raw"), nb::arg("color"), nb::arg("black"), nb::arg("rgb_cam"),
          nb::arg("cube_root"), nb::arg("flip"), nb::arg("out").noconvert(), nb::arg("num_threads") = 1);
    m.def("of_develop_linear_u16", &of_develop_linear_u16_py,
          nb::arg("src"), nb::arg("dst"), nb::arg("scale"), nb::arg("matrix"),
          nb::arg("y_start") = 0, nb::arg("y_stop") = -1,
          nb::arg("src_is_bgr") = true, nb::arg("dst_is_bgr") = true,
          nb::arg("num_threads") = 8);
    m.def("of_lut_swap_bgr_u16", &of_lut_swap_bgr_u16_py,
          nb::arg("src"), nb::arg("dst"), nb::arg("lut"),
          nb::arg("y_start") = 0, nb::arg("y_stop") = -1,
          nb::arg("num_threads") = 4);
    m.def("sensor_scan_seed_votes_cpp", &sensor_scan_tile_py,
          nb::arg("tile"), nb::arg("row_start"), nb::arg("row_stop"),
          nb::arg("col_start"), nb::arg("col_stop"), nb::arg("channels"),
          nb::arg("color_channels"), nb::arg("use_median7"), nb::arg("num_threads"));
    m.def("sensor_eval_sites_flags_cpp", &sensor_eval_sites_py,
          nb::arg("image"), nb::arg("sites"), nb::arg("channels"), nb::arg("color_channels"),
          nb::arg("use_median7"), nb::arg("high_byte_diff"), nb::arg("num_threads"));
    m.def("sensor_filter_components_cpp", &sensor_filter_components_py,
          nb::arg("sites"), nb::arg("height"), nb::arg("width"));
    m.def("sensor_repair_frame_cpp", &sensor_repair_frame_py,
          nb::arg("src"), nb::arg("dst"), nb::arg("isolated_rc").none(),
          nb::arg("cluster_rc").none(), nb::arg("bad_mask").none(),
          nb::arg("radius"), nb::arg("num_threads"), nb::arg("isolated_mask").none());
    m.def("sensor_verify_candidates_cpp", &sensor_verify_candidates_py,
          nb::arg("frames"), nb::arg("candidate_sites"), nb::arg("channels"),
          nb::arg("color_channels"), nb::arg("use_median7"), nb::arg("min_votes"),
          nb::arg("num_threads"));
    m.def("of_block_variance_u8_band", &of_block_variance_u8_band_py);
    m.def("of_block_variance_f32", &of_block_variance_f32_py);
    m.def("of_dct_argmax_update_blocks", &of_dct_argmax_update_blocks_py);
    m.def("of_dct_median_filter_i32_band", &of_dct_median_filter_i32_band_py);
    m.def("of_median_filter_2d_nearest", &of_median_filter_2d_nearest_py,
          nb::arg("src"), nb::arg("dst"), nb::arg("ksize"), nb::arg("num_threads") = 0);
    m.def("of_maximum_filter_3x3_reflect", &of_maximum_filter_3x3_reflect_py,
          nb::arg("src"), nb::arg("dst"), nb::arg("num_threads") = 0);
    m.def("of_dct_copy_selected_blocks", &of_dct_copy_selected_blocks_py);
    m.def("of_smf_pack_rgb_window", &of_smf_pack_rgb_window_py);
    m.def("of_smf_pack_rgb_indexed", &of_smf_pack_rgb_indexed_py);
    m.def("of_smf_rgb_u8_to_luma_window", &of_smf_rgb_u8_to_luma_window_py);
    m.def("of_smf_rgb_u8_to_luma_indexed", &of_smf_rgb_u8_to_luma_indexed_py);
    m.def("of_smf_u8_to_luma_rows", &of_smf_u8_to_luma_rows_py);
    m.def("of_smf_pack_rows_f32", &of_smf_pack_rows_f32_py);
    m.def("of_v2_weighted_sum_layers", &of_v2_weighted_sum_layers_py);
    m.def("of_v2_scatter_strip", &of_v2_scatter_strip_py);
    m.def("of_sum_u16_2d_norm_f64", &of_sum_u16_2d_norm_f64_py);
    m.def("of_sum_u16_3ch_norm_f64", &of_sum_u16_3ch_norm_f64_py);
    m.def("of_apply_lut_bgr_rev_rows", &of_apply_lut_bgr_rev_rows_py);
    m.def("of_apply_lut_exchange_red_blue_rows", &of_apply_lut_exchange_red_blue_rows_py);
    m.def("of_apply_lut_bgra_rows", &of_apply_lut_bgra_rows_py);
    m.def("of_u16_bgr_rev_to_display_u8", &of_u16_bgr_rev_to_display_u8_py);
    openfocus::register_dtcwt_kernels(m);
    openfocus::register_gfg_kernels(m);
    openfocus::register_gff_kernels(m);
    openfocus::register_io_kernels(m);
    openfocus::register_live_preview_kernels(m);
    openfocus::register_fused_saliency_kernels(m);
    openfocus::register_openfocus_a_weber(m);
    m.def("_shutdown_thread_pool", &openfocus::shutdown_thread_pool);
    try {
        nb::module_::import_("atexit").attr("register")(m.attr("_shutdown_thread_pool"));
    } catch (...) {
    }
}
