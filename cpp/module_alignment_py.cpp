#include "module_bindings.hpp"

#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "alignment_kernels.hpp"
#include "ecc_solver.hpp"
#include "lanczos_warp.hpp"

namespace nb = nanobind;

namespace {

using openfocus::AnyCpuArray;
using openfocus::ConstAnyCpuArray;
using openfocus::ConstDouble2D;
using openfocus::ConstF32_1D;
using openfocus::ConstF64_2D;
using openfocus::ConstFloat2D;
using openfocus::ConstI64_1D;
using openfocus::ConstU16_2D;
using openfocus::F32_1D;
using openfocus::F64_2D;
using openfocus::I64_1D;
using openfocus::U16_2D;
using openfocus::make_array_view;
using openfocus::naturally_aligned;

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

int32_t of_ecc_blur5_norm_f32_py(ConstAnyCpuArray src, AnyCpuArray dst, int32_t num_threads) {
    const auto sv = make_array_view(src);
    const auto dv = make_array_view(dst);
    const bool is_u16 = src.dtype() == nb::dtype<uint16_t>();
    if (src.ndim() != 2 || dst.ndim() != 2
            || (!is_u16 && src.dtype() != nb::dtype<uint8_t>())
            || dst.dtype() != nb::dtype<float>()
            || sv.shape[0] != dv.shape[0] || sv.shape[1] != dv.shape[1]
            || sv.shape[0] <= 0 || sv.shape[1] <= 0
            || sv.shape[0] > std::numeric_limits<int32_t>::max()
            || sv.shape[1] > std::numeric_limits<int32_t>::max()
            || sv.stride[0] < sv.shape[1] || sv.stride[1] != 1
            || dv.stride[0] != dv.shape[1] || dv.stride[1] != 1) {
        throw std::invalid_argument(
            "of_ecc_blur5_norm_f32 expects matching 2D uint8/uint16 input and contiguous float32 output");
    }
    int32_t rc = 0;
    {
        nb::gil_scoped_release release;
        rc = openfocus::of_ecc_blur5_norm_f32_cpp(
            sv.data, sv.stride[0], static_cast<float*>(dv.data),
            static_cast<int32_t>(sv.shape[0]), static_cast<int32_t>(sv.shape[1]),
            is_u16, num_threads);
    }
    return rc;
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

}  // namespace

namespace openfocus {

void register_alignment_bindings(nb::module_& m) {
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
    m.def("of_align_swap_rgb_to_bgr_rows", &of_align_swap_rgb_to_bgr_rows_py);
    m.def("of_align_swap_bgr_inplace_rows", &of_align_swap_bgr_inplace_rows_py);
    m.def("of_align_gray16_rows", &of_align_gray16_rows_py);
    m.def("of_align_down_half_rows", &of_align_down_half_rows_py);
    m.def("of_align_blur5", &of_align_blur5_py);
    m.def(
        "of_ecc_blur5_norm_f32",
        &of_ecc_blur5_norm_f32_py,
        nb::arg("src"),
        nb::arg("dst"),
        nb::arg("num_threads") = 0
    );
    m.def("of_align_sample_gradient", &of_align_sample_gradient_py);
    m.def("of_align_fast_downsize_u16_rows", &of_align_fast_downsize_u16_rows_py);
    m.def("of_align_warp_int_rows", &of_align_warp_int_rows_py);
    m.def("of_align_warp_alignment_int_rows", &of_align_warp_alignment_int_rows_py);
    m.def("of_lanczos4_warp_rows", &of_lanczos4_warp_rows_py,
          nb::arg("src").noconvert(), nb::arg("dst").noconvert(), nb::arg("minv").noconvert(),
          nb::arg("wtab").noconvert(), nb::arg("row_start"), nb::arg("row_stop"), nb::arg("allow_simd"),
          nb::arg("tiles").none().noconvert() = nb::none(), nb::arg("tile_size") = 0);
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
    m.def(
        "of_source_coverage_mask_u8",
        [](int32_t y_start, int32_t y_stop, int32_t width,
           double sx, double ox, double sy, double oy,
           nb::ndarray<const int32_t, nb::ndim<1>> step_kinds,
           nb::ndarray<const int32_t, nb::ndim<1>> step_dims,
           nb::ndarray<const double, nb::ndim<1>> step_params,
           nb::ndarray<uint8_t, nb::ndim<1>> out_mask,
           int32_t num_threads) {
            int32_t rc = 0;
            {
                nb::gil_scoped_release release;
                rc = of_source_coverage_mask_u8_cpp(
                    y_start, y_stop, width, sx, ox, sy, oy,
                    step_kinds.data(), step_dims.data(), step_params.data(),
                    static_cast<int32_t>(step_kinds.shape(0)),
                    out_mask.data(), num_threads);
            }
            return rc;
        },
        nb::arg("y_start"), nb::arg("y_stop"), nb::arg("width"),
        nb::arg("sx"), nb::arg("ox"), nb::arg("sy"), nb::arg("oy"),
        nb::arg("step_kinds"), nb::arg("step_dims"), nb::arg("step_params"),
        nb::arg("out_mask"), nb::arg("num_threads") = 0
    );
}

}  // namespace openfocus
