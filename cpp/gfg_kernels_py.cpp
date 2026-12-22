#include "gfg_kernels_py.hpp"

#include "gfg_kernels.hpp"

#include <nanobind/ndarray.h>

#include <cstdint>
#include <stdexcept>

namespace openfocus {
namespace {

namespace nb = nanobind;

using ConstAnyCpuArray = nb::ndarray<nb::ro, nb::device::cpu>;
using AnyCpuArray = nb::ndarray<nb::device::cpu>;

// Same dtype/shape view builder as the module-level misc kernels.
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

void of_gfg_extract_channel_rows_py(ConstAnyCpuArray raw, int64_t ch, ConstAnyCpuArray lut,
                                    int64_t mode, AnyCpuArray out, int64_t y0, int64_t y1) {
    const auto rv = make_view(raw), lv = make_view(lut), ov = make_view(out);
    nb::gil_scoped_release release;
    openfocus::gfg::extract_channel_rows(rv, ch, lv, mode, ov, y0, y1);
}

double of_gfg_scharr_focus_score_rows_py(ConstAnyCpuArray gray, int64_t y0, int64_t y1) {
    const auto gv = make_view(gray);
    nb::gil_scoped_release release;
    return openfocus::gfg::scharr_focus_score_rows(gv, y0, y1);
}

double of_gfg_scharr_focus_score_exact_py(ConstAnyCpuArray gray) {
    const auto gv = make_view(gray);
    nb::gil_scoped_release release;
    return openfocus::gfg::scharr_focus_score_exact(gv);
}

void of_gfg_gfg_gradient_exact_py(ConstAnyCpuArray gray, double threshold, AnyCpuArray out) {
    const auto gv = make_view(gray), ov = make_view(out);
    nb::gil_scoped_release release;
    openfocus::gfg::gfg_gradient_exact(gv, threshold, ov);
}

void of_gfg_gfg_focus_ia_rows_py(ConstAnyCpuArray gray, int64_t mean_ksize, double threshold,
                                 AnyCpuArray ia, int64_t y0, int64_t y1) {
    const auto gv = make_view(gray), iv = make_view(ia);
    nb::gil_scoped_release release;
    openfocus::gfg::gfg_focus_ia_rows(gv, mean_ksize, threshold, iv, y0, y1);
}

void of_gfg_gfg_focus_ia_area4_rows_py(ConstAnyCpuArray gray, int64_t mean_ksize,
                                       double threshold, AnyCpuArray i_sub, AnyCpuArray p_sub,
                                       int64_t ys0, int64_t ys1) {
    const auto gv = make_view(gray), iv = make_view(i_sub), pv = make_view(p_sub);
    nb::gil_scoped_release release;
    openfocus::gfg::gfg_focus_ia_area4_rows(gv, mean_ksize, threshold, iv, pv, ys0, ys1);
}

void of_gfg_area4_channel_and_mask_roi_py(ConstAnyCpuArray raw, ConstAnyCpuArray lut, int64_t mode,
                                          int64_t ch, ConstAnyCpuArray idm_map, int64_t frame_i,
                                          int64_t sy0, int64_t sx0, int64_t sh, int64_t sw,
                                          AnyCpuArray i_sub, AnyCpuArray p_sub,
                                          int64_t ry0, int64_t ry1) {
    const auto rv = make_view(raw), lv = make_view(lut), mv = make_view(idm_map);
    const auto iv = make_view(i_sub), pv = make_view(p_sub);
    nb::gil_scoped_release release;
    openfocus::gfg::area4_channel_and_mask_roi(rv, lv, mode, ch, mv, frame_i, sy0, sx0, sh, sw,
                                               iv, pv, ry0, ry1);
}

void of_gfg_fgf_coeffs_exact_roi_py(ConstAnyCpuArray i_sub, ConstAnyCpuArray p_sub,
                                    int64_t full_hs, int64_t full_ws, int64_t sub_y0,
                                    int64_t sub_x0, int64_t ay0, int64_t ay1, int64_t ax0,
                                    int64_t ax1, int64_t my0, int64_t my1, int64_t mx0,
                                    int64_t mx1, double r_sub, double eps, AnyCpuArray mean_a,
                                    AnyCpuArray mean_b) {
    const auto iv = make_view(i_sub), pv = make_view(p_sub);
    const auto av = make_view(mean_a), bv = make_view(mean_b);
    nb::gil_scoped_release release;
    openfocus::gfg::fgf_coeffs_exact_roi(iv, pv, full_hs, full_ws, sub_y0, sub_x0, ay0, ay1, ax0,
                                         ax1, my0, my1, mx0, mx1, r_sub, eps, av, bv);
}

void of_gfg_fgf_apply_q_py(ConstAnyCpuArray mean_a, ConstAnyCpuArray i_img,
                           ConstAnyCpuArray mean_b, AnyCpuArray out) {
    const auto av = make_view(mean_a), iv = make_view(i_img), bv = make_view(mean_b),
                ov = make_view(out);
    nb::gil_scoped_release release;
    openfocus::gfg::fgf_apply_q(av, iv, bv, ov);
}

void of_gfg_fgf_upsample4_sobel_decision_rows_py(ConstAnyCpuArray mean_a_sub,
                                                 ConstAnyCpuArray mean_b_sub,
                                                 ConstAnyCpuArray gray, AnyCpuArray val,
                                                 AnyCpuArray sob_best, AnyCpuArray idx,
                                                 int64_t frame_i, double tie_eps,
                                                 bool first_valid, int64_t y_start,
                                                 int64_t y_stop) {
    const auto av = make_view(mean_a_sub), bv = make_view(mean_b_sub), gv = make_view(gray);
    const auto vv = make_view(val), sv = make_view(sob_best), xv = make_view(idx);
    nb::gil_scoped_release release;
    openfocus::gfg::fgf_upsample4_sobel_decision_rows(av, bv, gv, vv, sv, xv, frame_i, tie_eps,
                                                      first_valid, y_start, y_stop);
}

void of_gfg_gfg_sobel_decision_rows_py(ConstAnyCpuArray afm, AnyCpuArray val, AnyCpuArray sob_best,
                                       AnyCpuArray idx, int64_t frame_i, double tie_eps,
                                       bool first_valid, int64_t y0, int64_t y1) {
    const auto fv = make_view(afm), vv = make_view(val), sv = make_view(sob_best),
                xv = make_view(idx);
    nb::gil_scoped_release release;
    openfocus::gfg::gfg_sobel_decision_rows(fv, vv, sv, xv, frame_i, tie_eps, first_valid, y0, y1);
}

void of_gfg_sobel_abs_sum_py(ConstAnyCpuArray gx, ConstAnyCpuArray gy, AnyCpuArray out) {
    const auto xv = make_view(gx), yv = make_view(gy), ov = make_view(out);
    nb::gil_scoped_release release;
    openfocus::gfg::sobel_abs_sum(xv, yv, ov);
}

void of_gfg_active_bboxes_i32_rows_py(ConstAnyCpuArray idx, int64_t num_imgs, int64_t y0,
                                      int64_t y1, AnyCpuArray wins, AnyCpuArray ymin,
                                      AnyCpuArray ymax, AnyCpuArray xmin, AnyCpuArray xmax) {
    const auto iv = make_view(idx);
    const auto wv = make_view(wins), y0v = make_view(ymin), y1v = make_view(ymax);
    const auto x0v = make_view(xmin), x1v = make_view(xmax);
    nb::gil_scoped_release release;
    openfocus::gfg::active_bboxes_i32_rows(iv, num_imgs, y0, y1, wv, y0v, y1v, x0v, x1v);
}

void of_gfg_upsample4_accum_roi_rows_py(ConstAnyCpuArray raw, ConstAnyCpuArray lut, int64_t mode,
                                        int64_t ch, ConstAnyCpuArray mean_a,
                                        ConstAnyCpuArray mean_b, int64_t hs, int64_t ws,
                                        int64_t my0, int64_t my1, int64_t mx0, int64_t mx1,
                                        int64_t out_x0, int64_t out_x1, AnyCpuArray acc,
                                        AnyCpuArray sum_w, int64_t y_start, int64_t y_stop) {
    const auto rv = make_view(raw), lv = make_view(lut);
    const auto av = make_view(mean_a), bv = make_view(mean_b);
    const auto cv = make_view(acc), sv = make_view(sum_w);
    nb::gil_scoped_release release;
    openfocus::gfg::upsample4_accum_roi_rows(rv, lv, mode, ch, av, bv, hs, ws, my0, my1, mx0, mx1,
                                             out_x0, out_x1, cv, sv, y_start, y_stop);
}

void of_gfg_accumulate_gfg_py(ConstAnyCpuArray raw, ConstAnyCpuArray lut, int64_t mode,
                              ConstAnyCpuArray weight, AnyCpuArray acc, AnyCpuArray sum_w) {
    const auto rv = make_view(raw), lv = make_view(lut), wv = make_view(weight);
    const auto cv = make_view(acc), sv = make_view(sum_w);
    nb::gil_scoped_release release;
    openfocus::gfg::accumulate_gfg(rv, lv, mode, wv, cv, sv);
}

bool of_gfg_normalize_gfg_rows_py(AnyCpuArray acc, AnyCpuArray sum_w, int64_t start,
                                  int64_t stop) {
    const auto cv = make_view(acc), sv = make_view(sum_w);
    nb::gil_scoped_release release;
    return openfocus::gfg::normalize_gfg_rows(cv, sv, start, stop);
}

void of_gfg_fill_zero_weight_rows_py(ConstAnyCpuArray raw, ConstAnyCpuArray lut, int64_t mode,
                                     ConstAnyCpuArray idm_map, AnyCpuArray sum_w, int64_t frame_i,
                                     AnyCpuArray acc, int64_t start, int64_t stop) {
    const auto rv = make_view(raw), lv = make_view(lut), mv = make_view(idm_map);
    const auto sv = make_view(sum_w), cv = make_view(acc);
    nb::gil_scoped_release release;
    openfocus::gfg::fill_zero_weight_rows(rv, lv, mode, mv, sv, frame_i, cv, start, stop);
}

void of_gfg_quantize_gfg_rows_py(AnyCpuArray acc, AnyCpuArray out, int64_t start, int64_t stop) {
    const auto cv = make_view(acc), ov = make_view(out);
    nb::gil_scoped_release release;
    openfocus::gfg::quantize_gfg_rows(cv, ov, start, stop);
}

}  // namespace

void register_gfg_kernels(nb::module_& m) {
    m.def("of_gfg_extract_channel_rows", &of_gfg_extract_channel_rows_py);
    m.def("of_gfg_scharr_focus_score_rows", &of_gfg_scharr_focus_score_rows_py);
    m.def("of_gfg_scharr_focus_score_exact", &of_gfg_scharr_focus_score_exact_py);
    m.def("of_gfg_gfg_gradient_exact", &of_gfg_gfg_gradient_exact_py);
    m.def("of_gfg_gfg_focus_ia_rows", &of_gfg_gfg_focus_ia_rows_py);
    m.def("of_gfg_gfg_focus_ia_area4_rows", &of_gfg_gfg_focus_ia_area4_rows_py);
    m.def("of_gfg_area4_channel_and_mask_roi", &of_gfg_area4_channel_and_mask_roi_py);
    m.def("of_gfg_fgf_coeffs_exact_roi", &of_gfg_fgf_coeffs_exact_roi_py);
    m.def("of_gfg_fgf_apply_q", &of_gfg_fgf_apply_q_py);
    m.def("of_gfg_fgf_upsample4_sobel_decision_rows",
          &of_gfg_fgf_upsample4_sobel_decision_rows_py);
    m.def("of_gfg_gfg_sobel_decision_rows", &of_gfg_gfg_sobel_decision_rows_py);
    m.def("of_gfg_sobel_abs_sum", &of_gfg_sobel_abs_sum_py);
    m.def("of_gfg_active_bboxes_i32_rows", &of_gfg_active_bboxes_i32_rows_py);
    m.def("of_gfg_upsample4_accum_roi_rows", &of_gfg_upsample4_accum_roi_rows_py);
    m.def("of_gfg_accumulate_gfg", &of_gfg_accumulate_gfg_py);
    m.def("of_gfg_normalize_gfg_rows", &of_gfg_normalize_gfg_rows_py);
    m.def("of_gfg_fill_zero_weight_rows", &of_gfg_fill_zero_weight_rows_py);
    m.def("of_gfg_quantize_gfg_rows", &of_gfg_quantize_gfg_rows_py);
}

}  // namespace openfocus
