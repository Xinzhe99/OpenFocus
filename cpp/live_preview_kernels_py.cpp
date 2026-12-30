#include "live_preview_kernels_py.hpp"

#include "live_preview_kernels.hpp"

#include <nanobind/ndarray.h>

#include <cstdint>
#include <stdexcept>

namespace openfocus {
namespace {

namespace nb = nanobind;

using ConstAnyCpuArray = nb::ndarray<nb::ro, nb::device::cpu>;
using AnyCpuArray = nb::ndarray<nb::device::cpu>;

// Same view builder as the module-level GFG kernels, extended to the int16
// and 4-D shapes the live-preview stacks carry.
template <typename NDArray>
lp::LpView make_lp_view(const NDArray& arr) {
    lp::LpView view{};
    view.data = const_cast<void*>(static_cast<const void*>(arr.data()));
    view.ndim = static_cast<int>(arr.ndim());
    if (view.ndim < 1 || view.ndim > 4) {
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
    } else if (dt == nb::dtype<int16_t>()) {
        view.itemsize = 2;
        view.is_signed = true;
    } else if (dt == nb::dtype<int32_t>()) {
        view.itemsize = 4;
        view.is_signed = true;
    } else if (dt == nb::dtype<float>()) {
        view.itemsize = 4;
        view.is_signed = true;
        view.is_float = true;
    } else {
        throw std::invalid_argument("Unsupported ndarray dtype");
    }
    return view;
}

// --------------------------------------------------------------------------
// nanobind wrappers (views extracted, then the GIL is released)
// --------------------------------------------------------------------------

void of_lp_update_max_py(ConstAnyCpuArray cur, AnyCpuArray best, AnyCpuArray win, int64_t idx) {
    const lp::LpView cv = make_lp_view(cur), bv = make_lp_view(best), wv = make_lp_view(win);
    nb::gil_scoped_release release;
    lp::update_max(cv, bv, wv, idx);
}

void of_lp_merge_max_py(ConstAnyCpuArray src_v, ConstAnyCpuArray src_i, AnyCpuArray dst_v,
                        AnyCpuArray dst_i) {
    const lp::LpView sv = make_lp_view(src_v), si = make_lp_view(src_i),
                    dv = make_lp_view(dst_v), di = make_lp_view(dst_i);
    nb::gil_scoped_release release;
    lp::merge_max(sv, si, dv, di);
}

void of_lp_argmax_u8_chunk_py(ConstAnyCpuArray w_sub, int64_t c_s, int64_t c_e,
                              AnyCpuArray best_out, AnyCpuArray win_out) {
    const lp::LpView wv = make_lp_view(w_sub), bv = make_lp_view(best_out), gv = make_lp_view(win_out);
    nb::gil_scoped_release release;
    lp::argmax_u8_chunk(wv, c_s, c_e, bv, gv);
}

void of_lp_gather_indexed_band_py(ConstAnyCpuArray stack_bgr, ConstAnyCpuArray indices,
                                  AnyCpuArray out, int64_t rs, int64_t re) {
    const lp::LpView sv = make_lp_view(stack_bgr), iv = make_lp_view(indices), ov = make_lp_view(out);
    nb::gil_scoped_release release;
    lp::gather_indexed_band(sv, iv, ov, rs, re);
}

void of_lp_gather_continuous_band_py(ConstAnyCpuArray stack_bgr, ConstAnyCpuArray depth,
                                     AnyCpuArray out, int64_t rs, int64_t re) {
    const lp::LpView sv = make_lp_view(stack_bgr), dv = make_lp_view(depth), ov = make_lp_view(out);
    nb::gil_scoped_release release;
    lp::gather_continuous_band(sv, dv, ov, rs, re);
}

void of_lp_weber_response_py(ConstAnyCpuArray gray, ConstAnyCpuArray expected, AnyCpuArray out) {
    const lp::LpView gv = make_lp_view(gray), ev = make_lp_view(expected), ov = make_lp_view(out);
    nb::gil_scoped_release release;
    lp::weber_response(gv, ev, ov);
}

void of_lp_detail_energy_half_py(ConstAnyCpuArray gray, AnyCpuArray out) {
    const lp::LpView gv = make_lp_view(gray), ov = make_lp_view(out);
    nb::gil_scoped_release release;
    lp::detail_energy_half(gv, ov);
}

void of_lp_detail_top2_u16_py(ConstAnyCpuArray d_sub, AnyCpuArray det_best, AnyCpuArray det_second,
                              AnyCpuArray det_winner, int num_threads) {
    const lp::LpView dv = make_lp_view(d_sub), bv = make_lp_view(det_best),
                    sv = make_lp_view(det_second), wv = make_lp_view(det_winner);
    nb::gil_scoped_release release;
    lp::detail_top2_u16(dv, bv, sv, wv, num_threads);
}

void of_lp_gather_normalized_detail_band_py(ConstAnyCpuArray fine_stack, ConstAnyCpuArray coarse_stack,
                                            ConstAnyCpuArray winner, ConstAnyCpuArray x0_arr,
                                            ConstAnyCpuArray x1_arr, ConstAnyCpuArray fx_arr,
                                            ConstAnyCpuArray y0_arr, ConstAnyCpuArray y1_arr,
                                            ConstAnyCpuArray fy_arr, AnyCpuArray detail_out,
                                            int64_t rs, int64_t re) {
    const lp::LpView fv = make_lp_view(fine_stack), cv = make_lp_view(coarse_stack),
                    wv = make_lp_view(winner), x0v = make_lp_view(x0_arr),
                    x1v = make_lp_view(x1_arr), fxv = make_lp_view(fx_arr),
                    y0v = make_lp_view(y0_arr), y1v = make_lp_view(y1_arr),
                    fyv = make_lp_view(fy_arr), ov = make_lp_view(detail_out);
    nb::gil_scoped_release release;
    lp::gather_normalized_detail_band(fv, cv, wv, x0v, x1v, fxv, y0v, y1v, fyv, ov, rs, re);
}

void of_lp_raw_preview_gamma_bgr_py(ConstAnyCpuArray src_rgb, AnyCpuArray dst_bgr,
                                    float inv_gamma, float toe_slope, int num_threads) {
    const lp::LpView sv = make_lp_view(src_rgb), dv = make_lp_view(dst_bgr);
    nb::gil_scoped_release release;
    lp::raw_preview_gamma_bgr(sv, dv, inv_gamma, toe_slope, num_threads);
}

void of_lp_weber_contrast_f32_py(ConstAnyCpuArray gray, ConstAnyCpuArray fine,
                                 AnyCpuArray out_diff, int num_threads) {
    const lp::LpView gv = make_lp_view(gray), fv = make_lp_view(fine), ov = make_lp_view(out_diff);
    nb::gil_scoped_release release;
    lp::weber_contrast_f32(gv, fv, ov, num_threads);
}

void of_lp_accumulate_max_f32_py(ConstAnyCpuArray act, AnyCpuArray sum_act, AnyCpuArray best_act,
                                 AnyCpuArray best_idx, int16_t frame_idx, int num_threads) {
    const lp::LpView av = make_lp_view(act), sv = make_lp_view(sum_act),
                    bv = make_lp_view(best_act), iv = make_lp_view(best_idx);
    nb::gil_scoped_release release;
    lp::accumulate_max_f32(av, sv, bv, iv, frame_idx, num_threads);
}

void of_lp_pyramid_weight_u8_py(ConstAnyCpuArray fine_u8, ConstAnyCpuArray up_u8,
                                AnyCpuArray out_w_u8, int num_threads) {
    const lp::LpView fv = make_lp_view(fine_u8), uv = make_lp_view(up_u8), ov = make_lp_view(out_w_u8);
    nb::gil_scoped_release release;
    lp::pyramid_weight_u8(fv, uv, ov, num_threads);
}

}  // namespace

void register_live_preview_kernels(nb::module_& m) {
    m.def("of_lp_update_max", &of_lp_update_max_py);
    m.def("of_lp_merge_max", &of_lp_merge_max_py);
    m.def("of_lp_argmax_u8_chunk", &of_lp_argmax_u8_chunk_py);
    m.def("of_lp_gather_indexed_band", &of_lp_gather_indexed_band_py);
    m.def("of_lp_gather_continuous_band", &of_lp_gather_continuous_band_py);
    m.def("of_lp_gather_normalized_detail_band", &of_lp_gather_normalized_detail_band_py);
    m.def("of_lp_weber_response", &of_lp_weber_response_py);
    m.def("of_lp_detail_energy_half", &of_lp_detail_energy_half_py);
    m.def("of_lp_detail_top2_u16", &of_lp_detail_top2_u16_py,
          nb::arg("d_sub"), nb::arg("det_best"), nb::arg("det_second"), nb::arg("det_winner"),
          nb::arg("num_threads") = 0);
    m.def("of_lp_raw_preview_gamma_bgr", &of_lp_raw_preview_gamma_bgr_py,
          nb::arg("src_rgb"), nb::arg("dst_bgr"), nb::arg("inv_gamma"), nb::arg("toe_slope"),
          nb::arg("num_threads") = 0);
    m.def("of_lp_weber_contrast_f32", &of_lp_weber_contrast_f32_py,
          nb::arg("gray"), nb::arg("fine"), nb::arg("out_diff"), nb::arg("num_threads") = 0);
    m.def("of_lp_accumulate_max_f32", &of_lp_accumulate_max_f32_py,
          nb::arg("act"), nb::arg("sum_act"), nb::arg("best_act"), nb::arg("best_idx"),
          nb::arg("frame_idx"), nb::arg("num_threads") = 0);
    m.def("of_lp_pyramid_weight_u8", &of_lp_pyramid_weight_u8_py,
          nb::arg("fine_u8"), nb::arg("up_u8"), nb::arg("out_w_u8"),
          nb::arg("num_threads") = 0);
}

}  // namespace openfocus
