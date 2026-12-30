#include "module_bindings.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "openfocus_ab.hpp"
#include "openfocus_c.hpp"

namespace nb = nanobind;

namespace {

using openfocus::AnyCpuArray;
using openfocus::ConstAnyCpuArray;
using openfocus::ConstU16_2D;
using openfocus::F32_2D;
using openfocus::U16_2D;
using openfocus::make_array_view;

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

void of_pyr_select_coarsest_py(
    ConstAnyCpuArray coarse,
    ConstAnyCpuArray w_prev,
    AnyCpuArray coarsest,
    AnyCpuArray coarsest_w,
    bool is_first,
    int num_threads
) {
    const auto cv = make_array_view(coarse);
    const auto wv = make_array_view(w_prev);
    const auto ov = make_array_view(coarsest);
    const auto ow = make_array_view(coarsest_w);
    if (cv.ndim != 3 || ov.ndim != 3 || wv.ndim != 2 || ow.ndim != 2
            || cv.shape[0] != ov.shape[0] || cv.shape[1] != ov.shape[1] || cv.shape[2] != ov.shape[2]
            || ow.shape[0] != cv.shape[0] || ow.shape[1] != cv.shape[1]
            || !cv.is_float || cv.itemsize != 4 || !ov.is_float || ov.itemsize != 4
            || !ow.is_float || ow.itemsize != 4
            || !((wv.is_float && wv.itemsize == 4) || (!wv.is_float && wv.itemsize == 2))) {
        throw std::invalid_argument("of_pyr_select_coarsest expects matching 3D f32 coarse planes and 2D u16/f32 weights");
    }
    nb::gil_scoped_release release;
    openfocus::of_pyr_select_coarsest_cpp(cv, wv, ov, ow, is_first, num_threads);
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

}  // namespace

namespace openfocus {

void register_fusion_bindings(nb::module_& m) {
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
        "of_pyr_select_coarsest",
        &of_pyr_select_coarsest_py,
        nb::arg("coarse"),
        nb::arg("w_prev"),
        nb::arg("coarsest"),
        nb::arg("coarsest_w"),
        nb::arg("is_first"),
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
    m.def("of_b_bg_measure_plane",
          [](ConstAnyCpuArray plane, bool is_u16, std::optional<ConstF32_1D> look,
             int32_t grid_h, int32_t grid_w,
             int32_t reduce, int32_t cell, float scale,
             float sigma_fine, float sigma_med,
             F32_2D out_fine, F32_2D out_med, U16_2D out_gray,
             int32_t num_threads) -> int32_t {
              if (plane.ndim() != 2 || plane.stride(1) != 1) {
                  throw std::invalid_argument("plane must be a row-contiguous 2-D array");
              }
              if (is_u16 && plane.dtype() != nb::dtype<uint16_t>()) {
                  throw std::invalid_argument("expected uint16 plane");
              }
              if (!is_u16 && plane.dtype() != nb::dtype<float>()) {
                  throw std::invalid_argument("expected float32 plane");
              }
              if (look.has_value() && look->shape(0) < 65536) {
                  throw std::invalid_argument("look LUT must have at least 65536 entries");
              }
              if (out_fine.shape(0) != grid_h || out_fine.shape(1) != grid_w
                  || out_med.shape(0) != grid_h || out_med.shape(1) != grid_w
                  || out_gray.shape(0) != grid_h || out_gray.shape(1) != grid_w
                  || out_gray.stride(1) != 1 || out_gray.stride(0) != grid_w) {
                  throw std::invalid_argument("output grids must match (grid_h, grid_w)");
              }
              const void* plane_ptr = plane.data();
              const float* look_ptr = look.has_value() ? look->data() : nullptr;
              const int32_t plane_h = static_cast<int32_t>(plane.shape(0));
              const int32_t plane_w = static_cast<int32_t>(plane.shape(1));
              const int32_t plane_stride = static_cast<int32_t>(plane.stride(0));
              float* fine_ptr = out_fine.data();
              float* med_ptr = out_med.data();
              uint16_t* gray_ptr = out_gray.data();
              nb::gil_scoped_release release;
              return of_b_bg_measure_plane_cpp(
                  plane_ptr, is_u16, look_ptr, plane_h, plane_w, plane_stride,
                  grid_h, grid_w, reduce, cell, scale, sigma_fine, sigma_med,
                  fine_ptr, med_ptr, gray_ptr, num_threads);
          },
          nb::arg("plane"), nb::arg("is_u16"), nb::arg("look").none(),
          nb::arg("grid_h"), nb::arg("grid_w"),
          nb::arg("reduce"), nb::arg("cell"), nb::arg("scale"),
          nb::arg("sigma_fine"), nb::arg("sigma_med"),
          nb::arg("out_fine"), nb::arg("out_med"), nb::arg("out_gray"),
          nb::arg("num_threads") = 0);
    m.def("of_b_bg_apply_codes_u16",
          [](U16_2D codes, ConstFloat2D weight, ConstFloat2D pick,
             int32_t grid_h, int32_t grid_w, int32_t cov_h, int32_t cov_w,
             float step, float limit, float min_alpha, int32_t num_threads) -> int32_t {
              if (codes.stride(1) != 1 || codes.stride(0) != static_cast<int64_t>(codes.shape(1))) {
                  throw std::invalid_argument("codes must be a C-contiguous 2-D uint16 array");
              }
              if (weight.shape(0) != grid_h || weight.shape(1) != grid_w
                  || pick.shape(0) != grid_h || pick.shape(1) != grid_w) {
                  throw std::invalid_argument("weight and pick must match (grid_h, grid_w)");
              }
              uint16_t* codes_ptr = codes.data();
              const int32_t height = static_cast<int32_t>(codes.shape(0));
              const int32_t width = static_cast<int32_t>(codes.shape(1));
              const float* weight_ptr = weight.data();
              const float* pick_ptr = pick.data();
              nb::gil_scoped_release release;
              return of_b_bg_apply_codes_u16_cpp(
                  codes_ptr, height, width, weight_ptr, pick_ptr,
                  grid_h, grid_w, cov_h, cov_w, step, limit, min_alpha, num_threads);
          },
          nb::arg("codes"), nb::arg("weight"), nb::arg("pick"),
          nb::arg("grid_h"), nb::arg("grid_w"), nb::arg("cov_h"), nb::arg("cov_w"),
          nb::arg("step"), nb::arg("limit"), nb::arg("min_alpha"),
          nb::arg("num_threads") = 0);
    m.def("of_b_bg_close_dips_f32",
          [](ConstFloat2D depth, int32_t count, int32_t area, F32_2D out) {
              const int32_t h = static_cast<int32_t>(depth.shape(0));
              const int32_t w = static_cast<int32_t>(depth.shape(1));
              if (out.shape(0) != h || out.shape(1) != w) {
                  throw std::invalid_argument("out must match depth shape");
              }
              const float* d_ptr = depth.data();
              float* o_ptr = out.data();
              nb::gil_scoped_release release;
              of_b_bg_close_dips_f32_cpp(d_ptr, h, w, count, area, o_ptr);
          },
          nb::arg("depth"), nb::arg("count"), nb::arg("area"), nb::arg("out"));
    m.def("of_b_bg_median_sq_f16",
          [](nb::ndarray<const uint16_t, nb::ndim<3>, nb::c_contig, nb::device::cpu> stack_bits,
             F32_2D out, int32_t num_threads) {
              const int32_t count = static_cast<int32_t>(stack_bits.shape(0));
              const int32_t rows = static_cast<int32_t>(stack_bits.shape(1));
              const int32_t cols = static_cast<int32_t>(stack_bits.shape(2));
              if (out.shape(0) != rows || out.shape(1) != cols) {
                  throw std::invalid_argument("out must match (rows, cols)");
              }
              const uint16_t* s_ptr = stack_bits.data();
              float* o_ptr = out.data();
              nb::gil_scoped_release release;
              of_b_bg_median_sq_f16_cpp(s_ptr, count, rows, cols, o_ptr, num_threads);
          },
          nb::arg("stack_bits"), nb::arg("out"), nb::arg("num_threads") = 0);
    m.def("of_b_merge_frame_parallel", &of_b_merge_frame_parallel_py,
          nb::arg("accumulator"), nb::arg("image"), nb::arg("depth"),
          nb::arg("index"), nb::arg("step"), nb::arg("scale"), nb::arg("first"),
          nb::arg("frame_tiles").none(), nb::arg("tile_size"), nb::arg("num_threads") = 1);
}

}  // namespace openfocus
