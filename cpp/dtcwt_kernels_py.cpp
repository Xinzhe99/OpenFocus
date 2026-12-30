#include "dtcwt_kernels_py.hpp"

#include "dtcwt_kernels.hpp"

#include <nanobind/ndarray.h>

#include <complex>
#include <cstdint>
#include <stdexcept>

namespace openfocus {
namespace {

namespace nb = nanobind;

using AnyCpuArray = nb::ndarray<nb::device::cpu>;
using ConstAnyCpuArray = nb::ndarray<nb::ro, nb::device::cpu>;
using ComplexPlaneRO = nb::ndarray<const std::complex<float>, nb::ro, nb::ndim<3>, nb::device::cpu>;
using ComplexPlaneRW = nb::ndarray<std::complex<float>, nb::ndim<3>, nb::device::cpu>;
using F32Contig4DRO =
    nb::ndarray<const float, nb::ro, nb::ndim<4>, nb::c_contig, nb::device::cpu>;
using F32Contig2DRW = nb::ndarray<float, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using I32Contig2DRO =
    nb::ndarray<const int32_t, nb::ro, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

// ---------------------------------------------------------------------------
// View plumbing (same conventions as cpp/module.cpp and cpp/misc_kernels.cpp)
// ---------------------------------------------------------------------------

template <typename NDArray>
ArrayView make_array_view(const NDArray& arr) {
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

inline dtcwt::ComplexPlane complex_plane(const ComplexPlaneRO& arr) {
    return dtcwt::ComplexPlane{const_cast<std::complex<float>*>(arr.data()), arr.stride(0),
                               arr.stride(1), arr.stride(2), static_cast<int64_t>(arr.shape(0)),
                               static_cast<int64_t>(arr.shape(1))};
}

inline dtcwt::ComplexPlane complex_plane(const ComplexPlaneRW& arr) {
    return dtcwt::ComplexPlane{arr.data(), arr.stride(0), arr.stride(1), arr.stride(2),
                               static_cast<int64_t>(arr.shape(0)),
                               static_cast<int64_t>(arr.shape(1))};
}

// ---------------------------------------------------------------------------
// nanobind wrappers (views extracted, then the GIL is released)
// ---------------------------------------------------------------------------

void of_dtcwt_vote_rows_py(ConstAnyCpuArray labels, AnyCpuArray output, int64_t start,
                           int64_t stop) {
    const auto lv = make_array_view(labels);
    const auto ov = make_array_view(output);
    nb::gil_scoped_release release;
    dtcwt::vote_rows(lv, ov, start, stop);
}

void of_dtcwt_extract_u8_rows_py(ConstAnyCpuArray src, AnyCpuArray dst, int64_t h, int64_t w,
                                 bool is_luma, int64_t ch, ConstAnyCpuArray lut_u8,
                                 ConstAnyCpuArray lut_r, ConstAnyCpuArray lut_g,
                                 ConstAnyCpuArray lut_b, ConstAnyCpuArray lut_gray,
                                 int64_t y_start, int64_t y_stop) {
    const auto sv = make_array_view(src);
    auto dv = make_array_view(dst);
    const auto lu = make_array_view(lut_u8);
    const auto lr = make_array_view(lut_r);
    const auto lg = make_array_view(lut_g);
    const auto lb = make_array_view(lut_b);
    const auto lgray = make_array_view(lut_gray);
    nb::gil_scoped_release release;
    dtcwt::extract_u8_rows(sv, dv, h, w, is_luma, ch, lu, lr, lg, lb, lgray, y_start, y_stop);
}

bool of_dtcwt_extract_num_rows_py(ConstAnyCpuArray src, AnyCpuArray dst, int64_t h, int64_t w,
                                  bool is_u16, bool is_luma, int64_t ch) {
    const auto sv = make_array_view(src);
    auto dv = make_array_view(dst);
    nb::gil_scoped_release release;
    return dtcwt::extract_num_rows(sv, dv, h, w, is_u16, is_luma, ch);
}

void of_dtcwt_colfilter_v5_rows_span_py(ConstAnyCpuArray src, AnyCpuArray dst, ConstAnyCpuArray h5,
                                        int64_t r, int64_t y_start, int64_t y_stop, int64_t x_lo,
                                        int64_t x_hi, int64_t dst_y0) {
    const auto sv = make_array_view(src);
    auto dv = make_array_view(dst);
    const auto hv = make_array_view(h5);
    nb::gil_scoped_release release;
    dtcwt::colfilter_v5_rows_span(sv, dv, hv, r, y_start, y_stop, x_lo, x_hi, dst_y0);
}

void of_dtcwt_colfilter_v7_rows_span_py(ConstAnyCpuArray src, AnyCpuArray dst, ConstAnyCpuArray h7,
                                        int64_t r, int64_t y_start, int64_t y_stop, int64_t x_lo,
                                        int64_t x_hi) {
    const auto sv = make_array_view(src);
    auto dv = make_array_view(dst);
    const auto hv = make_array_view(h7);
    nb::gil_scoped_release release;
    dtcwt::colfilter_v7_rows_span(sv, dv, hv, r, y_start, y_stop, x_lo, x_hi);
}

void of_dtcwt_colfilter_v5_v7_strip_py(ConstAnyCpuArray src, AnyCpuArray lo_dst,
                                       AnyCpuArray hi_dst, ConstAnyCpuArray h5,
                                       ConstAnyCpuArray h7, int64_t r, int64_t c,
                                       int64_t y_start, int64_t y_stop) {
    const auto sv = make_array_view(src);
    auto lov = make_array_view(lo_dst);
    auto hiv = make_array_view(hi_dst);
    const auto h5v = make_array_view(h5);
    const auto h7v = make_array_view(h7);
    nb::gil_scoped_release release;
    dtcwt::colfilter_v5_v7_strip(sv, lov, hiv, h5v, h7v, r, c, y_start, y_stop);
}

void of_dtcwt_colfilter_h5_rows_py(ConstAnyCpuArray src, AnyCpuArray dst, ConstAnyCpuArray h5,
                                   int64_t c, int64_t src_y0, int64_t dst_y0, int64_t n_rows) {
    const auto sv = make_array_view(src);
    auto dv = make_array_view(dst);
    const auto hv = make_array_view(h5);
    nb::gil_scoped_release release;
    dtcwt::colfilter_h5_rows(sv, dv, hv, c, src_y0, dst_y0, n_rows);
}

void of_dtcwt_colfilter_h_q2c_strip_local_py(ConstAnyCpuArray lo_strip, ConstAnyCpuArray hi_strip,
                                             ComplexPlaneRW hp_strip, ConstAnyCpuArray h0,
                                             ConstAnyCpuArray h1, int64_t n_pairs, int64_t c) {
    const auto lov = make_array_view(lo_strip);
    const auto hiv = make_array_view(hi_strip);
    const auto h0v = make_array_view(h0);
    const auto h1v = make_array_view(h1);
    const dtcwt::ComplexPlane plane = complex_plane(hp_strip);
    nb::gil_scoped_release release;
    dtcwt::colfilter_h_q2c_strip_local(lov, hiv, plane, h0v, h1v, n_pairs, c);
}

void of_dtcwt_coldfilt_v_rows_span_py(ConstAnyCpuArray src, AnyCpuArray dst, ConstAnyCpuArray ha,
                                      ConstAnyCpuArray hb, bool pos_sign, ConstAnyCpuArray xe_r,
                                      int64_t j_start, int64_t j_stop, int64_t x_lo,
                                      int64_t x_hi) {
    const auto sv = make_array_view(src);
    auto dv = make_array_view(dst);
    const auto hav = make_array_view(ha);
    const auto hbv = make_array_view(hb);
    const auto xev = make_array_view(xe_r);
    nb::gil_scoped_release release;
    dtcwt::coldfilt_v_rows_span(sv, dv, hav, hbv, pos_sign, xev, j_start, j_stop, x_lo, x_hi);
}

void of_dtcwt_coldfilt_v_rows_py(ConstAnyCpuArray src, AnyCpuArray dst, ConstAnyCpuArray ha,
                                 ConstAnyCpuArray hb, bool pos_sign, ConstAnyCpuArray xe_r,
                                 int64_t j_start, int64_t j_stop, int64_t c) {
    const auto sv = make_array_view(src);
    auto dv = make_array_view(dst);
    const auto hav = make_array_view(ha);
    const auto hbv = make_array_view(hb);
    const auto xev = make_array_view(xe_r);
    nb::gil_scoped_release release;
    dtcwt::coldfilt_v_rows(sv, dv, hav, hbv, pos_sign, xev, j_start, j_stop, c);
}

void of_dtcwt_coldfilt_h_rows_py(ConstAnyCpuArray src, AnyCpuArray dst, ConstAnyCpuArray ha,
                                 ConstAnyCpuArray hb, bool pos_sign, ConstAnyCpuArray xe_c,
                                 int64_t y_start, int64_t y_stop, int64_t groups_c) {
    const auto sv = make_array_view(src);
    auto dv = make_array_view(dst);
    const auto hav = make_array_view(ha);
    const auto hbv = make_array_view(hb);
    const auto xev = make_array_view(xe_c);
    nb::gil_scoped_release release;
    dtcwt::coldfilt_h_rows(sv, dv, hav, hbv, pos_sign, xev, y_start, y_stop, groups_c);
}

void of_dtcwt_coldfilt_h_q2c_strip_py(ConstAnyCpuArray lo, ConstAnyCpuArray hi_strip,
                                      ComplexPlaneRW hp_strip, ConstAnyCpuArray fa0b,
                                      ConstAnyCpuArray fa0a, ConstAnyCpuArray fa1b,
                                      ConstAnyCpuArray fa1a, ConstAnyCpuArray xe_c,
                                      int64_t y_pair_start, int64_t n_pairs, int64_t hp_w) {
    const auto lov = make_array_view(lo);
    const auto hiv = make_array_view(hi_strip);
    const auto f0bv = make_array_view(fa0b);
    const auto f0av = make_array_view(fa0a);
    const auto f1bv = make_array_view(fa1b);
    const auto f1av = make_array_view(fa1a);
    const auto xev = make_array_view(xe_c);
    const dtcwt::ComplexPlane plane = complex_plane(hp_strip);
    nb::gil_scoped_release release;
    dtcwt::coldfilt_h_q2c_strip(lov, hiv, plane, f0bv, f0av, f1bv, f1av, xev, y_pair_start,
                                n_pairs, hp_w);
}

void of_dtcwt_sum6_strip_py(ConstAnyCpuArray abs_strip, AnyCpuArray mag, int64_t y_start) {
    const auto sv = make_array_view(abs_strip);
    auto mv = make_array_view(mag);
    nb::gil_scoped_release release;
    dtcwt::sum6_strip(sv, mv, y_start);
}

void of_dtcwt_max3x3_update_rows_py(ConstAnyCpuArray mag, AnyCpuArray best_act,
                                    AnyCpuArray best_idx, int64_t frame_idx, bool is_first,
                                    int64_t y_start, int64_t y_stop) {
    const auto mv = make_array_view(mag);
    auto av = make_array_view(best_act);
    auto iv = make_array_view(best_idx);
    nb::gil_scoped_release release;
    dtcwt::max3x3_update_rows(mv, av, iv, frame_idx, is_first, y_start, y_stop);
}

void of_dtcwt_max3x3_update_py(ConstAnyCpuArray mag, AnyCpuArray best_act, AnyCpuArray best_idx,
                               int64_t frame_idx, bool is_first) {
    const auto mv = make_array_view(mag);
    auto av = make_array_view(best_act);
    auto iv = make_array_view(best_idx);
    nb::gil_scoped_release release;
    dtcwt::max3x3_update(mv, av, iv, frame_idx, is_first);
}

void of_dtcwt_scan_count_decisions_py(ConstAnyCpuArray decisions, AnyCpuArray counts_row) {
    const auto dv = make_array_view(decisions);
    auto cv = make_array_view(counts_row);
    nb::gil_scoped_release release;
    dtcwt::scan_count_decisions(dv, cv);
}

void of_dtcwt_scatter_hp_py(ConstAnyCpuArray decisions, int64_t frame_idx, ComplexPlaneRO packed,
                            ComplexPlaneRW fused_hp) {
    const auto dv = make_array_view(decisions);
    const dtcwt::ComplexPlane src = complex_plane(packed);
    const dtcwt::ComplexPlane dst = complex_plane(fused_hp);
    nb::gil_scoped_release release;
    dtcwt::scatter_hp(dv, frame_idx, src, dst);
}

void of_dtcwt_acc_weighted_lp_py(AnyCpuArray lp, ConstAnyCpuArray weight, ConstAnyCpuArray src) {
    auto lv = make_array_view(lp);
    const auto wv = make_array_view(weight);
    const auto sv = make_array_view(src);
    nb::gil_scoped_release release;
    dtcwt::acc_weighted_lp(lv, wv, sv);
}

void of_dtcwt_c2q_pair_rows_py(ComplexPlaneRO hp, AnyCpuArray quad, int64_t c0, int64_t c1,
                               double scale, int64_t y_start, int64_t y_stop) {
    const dtcwt::ComplexPlane plane = complex_plane(hp);
    auto qv = make_array_view(quad);
    nb::gil_scoped_release release;
    dtcwt::c2q_pair_rows(plane, qv, c0, c1, scale, y_start, y_stop);
}

void of_dtcwt_colifilt_v_add_py(ConstAnyCpuArray src0, ConstAnyCpuArray src1, AnyCpuArray dst,
                                ConstAnyCpuArray f0b, ConstAnyCpuArray f0a, ConstAnyCpuArray f1b,
                                ConstAnyCpuArray f1a, ConstAnyCpuArray xe_r, int64_t r,
                                int64_t c) {
    const auto s0v = make_array_view(src0);
    const auto s1v = make_array_view(src1);
    auto dv = make_array_view(dst);
    const auto f0bv = make_array_view(f0b);
    const auto f0av = make_array_view(f0a);
    const auto f1bv = make_array_view(f1b);
    const auto f1av = make_array_view(f1a);
    const auto xev = make_array_view(xe_r);
    nb::gil_scoped_release release;
    dtcwt::colifilt_v_add(s0v, s1v, dv, f0bv, f0av, f1bv, f1av, xev, r, c);
}

void of_dtcwt_colifilt_h_add_trim_py(ConstAnyCpuArray src0, ConstAnyCpuArray src1,
                                     AnyCpuArray dst, ConstAnyCpuArray f0b,
                                     ConstAnyCpuArray f0a, ConstAnyCpuArray f1b,
                                     ConstAnyCpuArray f1a, ConstAnyCpuArray xe_c, int64_t r,
                                     int64_t c, int64_t off_y, int64_t off_x, int64_t exp_r,
                                     int64_t exp_c) {
    const auto s0v = make_array_view(src0);
    const auto s1v = make_array_view(src1);
    auto dv = make_array_view(dst);
    const auto f0bv = make_array_view(f0b);
    const auto f0av = make_array_view(f0a);
    const auto f1bv = make_array_view(f1b);
    const auto f1av = make_array_view(f1a);
    const auto xev = make_array_view(xe_c);
    nb::gil_scoped_release release;
    dtcwt::colifilt_h_add_trim(s0v, s1v, dv, f0bv, f0av, f1bv, f1av, xev, r, c, off_y, off_x,
                               exp_r, exp_c);
}

void of_dtcwt_colfilter_v_add0_rows_py(ConstAnyCpuArray src7, ConstAnyCpuArray src5,
                                       AnyCpuArray dst, ConstAnyCpuArray g0, ConstAnyCpuArray g1,
                                       int64_t r, int64_t c, int64_t y_start, int64_t y_stop) {
    const auto s7v = make_array_view(src7);
    const auto s5v = make_array_view(src5);
    auto dv = make_array_view(dst);
    const auto g0v = make_array_view(g0);
    const auto g1v = make_array_view(g1);
    nb::gil_scoped_release release;
    dtcwt::colfilter_v_add0_rows(s7v, s5v, dv, g0v, g1v, r, c, y_start, y_stop);
}

void of_dtcwt_colfilter_h_add0_rows_py(ConstAnyCpuArray src7, ConstAnyCpuArray src5,
                                       AnyCpuArray dst, ConstAnyCpuArray g0, ConstAnyCpuArray g1,
                                       int64_t c, int64_t y_start, int64_t y_stop) {
    const auto s7v = make_array_view(src7);
    const auto s5v = make_array_view(src5);
    auto dv = make_array_view(dst);
    const auto g0v = make_array_view(g0);
    const auto g1v = make_array_view(g1);
    nb::gil_scoped_release release;
    dtcwt::colfilter_h_add0_rows(s7v, s5v, dv, g0v, g1v, c, y_start, y_stop);
}

void of_dtcwt_level0_select_sparse_rows_py(ConstAnyCpuArray src_x, ConstAnyCpuArray lo_full,
                                           bool has_lo_full, ConstAnyCpuArray decisions,
                                           int64_t frame_idx, ComplexPlaneRW out_hp,
                                           bool is_packed, ConstAnyCpuArray h0,
                                           ConstAnyCpuArray h1, int64_t r, int64_t c,
                                           AnyCpuArray lo_2row, AnyCpuArray hi_2row,
                                           int64_t qy_start, int64_t qy_stop) {
    const auto sv = make_array_view(src_x);
    const auto lv = make_array_view(lo_full);
    const auto dv = make_array_view(decisions);
    const auto h0v = make_array_view(h0);
    const auto h1v = make_array_view(h1);
    auto lov = make_array_view(lo_2row);
    auto hiv = make_array_view(hi_2row);
    const dtcwt::ComplexPlane out = complex_plane(out_hp);
    nb::gil_scoped_release release;
    dtcwt::level0_select_sparse_rows(sv, lv, has_lo_full, dv, frame_idx, out, is_packed, h0v, h1v,
                                     r, c, lov, hiv, qy_start, qy_stop);
}

void of_dtcwt_levelk_select_sparse_rows_py(ConstAnyCpuArray lolo, ConstAnyCpuArray lo_full,
                                           bool has_lo_full, ConstAnyCpuArray decisions,
                                           int64_t frame_idx, ComplexPlaneRW out_hp,
                                           bool is_packed, ConstAnyCpuArray fa0b,
                                           ConstAnyCpuArray fa0a, ConstAnyCpuArray fa1b,
                                           ConstAnyCpuArray fa1a, ConstAnyCpuArray xe_r,
                                           ConstAnyCpuArray xe_c, int64_t c_raw,
                                           AnyCpuArray lo_2row, AnyCpuArray hi_2row,
                                           int64_t qy_start, int64_t qy_stop) {
    const auto sv = make_array_view(lolo);
    const auto lv = make_array_view(lo_full);
    const auto dv = make_array_view(decisions);
    const auto f0bv = make_array_view(fa0b);
    const auto f0av = make_array_view(fa0a);
    const auto f1bv = make_array_view(fa1b);
    const auto f1av = make_array_view(fa1a);
    const auto xev = make_array_view(xe_r);
    const auto xecv = make_array_view(xe_c);
    auto lov = make_array_view(lo_2row);
    auto hiv = make_array_view(hi_2row);
    const dtcwt::ComplexPlane out = complex_plane(out_hp);
    nb::gil_scoped_release release;
    dtcwt::levelk_select_sparse_rows(sv, lv, has_lo_full, dv, frame_idx, out, is_packed, f0bv,
                                     f0av, f1bv, f1av, xev, xecv, c_raw, lov, hiv, qy_start,
                                     qy_stop);
}

void of_dtcwt_highpass_energy_upsample_add_f32_py(F32Contig4DRO hp_re_im,
                                                  F32Contig2DRW acc,
                                                  int32_t num_threads) {
    const int32_t lh = static_cast<int32_t>(hp_re_im.shape(0));
    const int32_t lw = static_cast<int32_t>(hp_re_im.shape(1));
    const int32_t orientations = static_cast<int32_t>(hp_re_im.shape(2));
    if (hp_re_im.shape(3) != 2) {
        throw std::invalid_argument("hp_re_im last dimension must be 2");
    }
    const int32_t dst_h = static_cast<int32_t>(acc.shape(0));
    const int32_t dst_w = static_cast<int32_t>(acc.shape(1));
    const float* hp_ptr = hp_re_im.data();
    float* acc_ptr = acc.data();
    nb::gil_scoped_release release;
    dtcwt::highpass_energy_upsample_add_f32(hp_ptr, lh, lw, orientations, acc_ptr, dst_h, dst_w,
                                            num_threads);
}

void of_depth_norm_index_f32_py(I32Contig2DRO argmax_map, int32_t n_frames, F32Contig2DRW out,
                                int32_t num_threads) {
    if (argmax_map.shape(0) != out.shape(0) || argmax_map.shape(1) != out.shape(1)) {
        throw std::invalid_argument("argmax_map and out shape mismatch");
    }
    const int32_t* src_ptr = argmax_map.data();
    float* out_ptr = out.data();
    const int64_t count = static_cast<int64_t>(argmax_map.shape(0)) * argmax_map.shape(1);
    nb::gil_scoped_release release;
    dtcwt::depth_norm_index_f32(src_ptr, count, n_frames, out_ptr, num_threads);
}

}  // namespace

void register_dtcwt_kernels(nb::module_& m) {
    m.def("of_dtcwt_vote_rows", &of_dtcwt_vote_rows_py);
    m.def("of_dtcwt_extract_u8_rows", &of_dtcwt_extract_u8_rows_py);
    m.def("of_dtcwt_extract_num_rows", &of_dtcwt_extract_num_rows_py);
    m.def("of_dtcwt_colfilter_v5_rows_span", &of_dtcwt_colfilter_v5_rows_span_py);
    m.def("of_dtcwt_colfilter_v7_rows_span", &of_dtcwt_colfilter_v7_rows_span_py);
    m.def("of_dtcwt_colfilter_v5_v7_strip", &of_dtcwt_colfilter_v5_v7_strip_py);
    m.def("of_dtcwt_colfilter_h5_rows", &of_dtcwt_colfilter_h5_rows_py);
    m.def("of_dtcwt_colfilter_h_q2c_strip_local", &of_dtcwt_colfilter_h_q2c_strip_local_py);
    m.def("of_dtcwt_coldfilt_v_rows_span", &of_dtcwt_coldfilt_v_rows_span_py);
    m.def("of_dtcwt_coldfilt_v_rows", &of_dtcwt_coldfilt_v_rows_py);
    m.def("of_dtcwt_coldfilt_h_rows", &of_dtcwt_coldfilt_h_rows_py);
    m.def("of_dtcwt_coldfilt_h_q2c_strip", &of_dtcwt_coldfilt_h_q2c_strip_py);
    m.def("of_dtcwt_sum6_strip", &of_dtcwt_sum6_strip_py);
    m.def("of_dtcwt_level0_select_sparse_rows", &of_dtcwt_level0_select_sparse_rows_py);
    m.def("of_dtcwt_levelk_select_sparse_rows", &of_dtcwt_levelk_select_sparse_rows_py);
    m.def("of_dtcwt_max3x3_update_rows", &of_dtcwt_max3x3_update_rows_py);
    m.def("of_dtcwt_max3x3_update", &of_dtcwt_max3x3_update_py);
    m.def("of_dtcwt_scan_count_decisions", &of_dtcwt_scan_count_decisions_py);
    m.def("of_dtcwt_scatter_hp", &of_dtcwt_scatter_hp_py);
    m.def("of_dtcwt_acc_weighted_lp", &of_dtcwt_acc_weighted_lp_py);
    m.def("of_dtcwt_c2q_pair_rows", &of_dtcwt_c2q_pair_rows_py);
    m.def("of_dtcwt_colifilt_v_add", &of_dtcwt_colifilt_v_add_py);
    m.def("of_dtcwt_colifilt_h_add_trim", &of_dtcwt_colifilt_h_add_trim_py);
    m.def("of_dtcwt_colfilter_v_add0_rows", &of_dtcwt_colfilter_v_add0_rows_py);
    m.def("of_dtcwt_colfilter_h_add0_rows", &of_dtcwt_colfilter_h_add0_rows_py);
    m.def("of_dtcwt_highpass_energy_upsample_add_f32",
          &of_dtcwt_highpass_energy_upsample_add_f32_py, nb::arg("hp_re_im"), nb::arg("acc"),
          nb::arg("num_threads") = 0);
    m.def("of_depth_norm_index_f32", &of_depth_norm_index_f32_py, nb::arg("argmax_map"),
          nb::arg("n_frames"), nb::arg("out"), nb::arg("num_threads") = 0);
}

}  // namespace openfocus
