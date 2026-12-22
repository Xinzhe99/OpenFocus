#include "gff_kernels_py.hpp"

#include "gff_kernels.hpp"

#include <nanobind/ndarray.h>

#include <cstdint>
#include <stdexcept>

namespace openfocus {
namespace {

namespace nb = nanobind;

using ConstAnyCpuArray = nb::ndarray<nb::ro, nb::device::cpu>;
using AnyCpuArray = nb::ndarray<nb::device::cpu>;

// Same dtype/shape view builder as the module-level GFG kernels.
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

void of_gff_sum_to_f32_rows_py(ConstAnyCpuArray raw, ConstAnyCpuArray lut, int64_t mode,
                               AnyCpuArray out, int64_t y0, int64_t y1) {
    const auto rv = make_view(raw), lv = make_view(lut), ov = make_view(out);
    nb::gil_scoped_release release;
    openfocus::gff::sum_to_f32_rows(rv, lv, mode, ov, y0, y1);
}

void of_gff_prep_bgr_roi_rows_py(ConstAnyCpuArray raw, ConstAnyCpuArray lut, int64_t mode,
                                 AnyCpuArray out, int64_t roi_y0, int64_t roi_x0, int64_t ry0,
                                 int64_t ry1) {
    const auto rv = make_view(raw), lv = make_view(lut), ov = make_view(out);
    nb::gil_scoped_release release;
    openfocus::gff::prep_bgr_roi_rows(rv, lv, mode, ov, roi_y0, roi_x0, ry0, ry1);
}

void of_gff_argmax_update_rows_py(ConstAnyCpuArray sal, ConstAnyCpuArray best,
                                  AnyCpuArray max_indices, int64_t k, int64_t start,
                                  int64_t stop) {
    const auto sv = make_view(sal), bv = make_view(best), iv = make_view(max_indices);
    nb::gil_scoped_release release;
    openfocus::gff::argmax_update_rows(sv, bv, iv, k, start, stop);
}

void of_gff_box3_exact_region_roi_rows_py(ConstAnyCpuArray img_roi, int64_t full_h,
                                          int64_t full_w, int64_t roi_y0, int64_t roi_x0,
                                          int64_t rad, int64_t y0, int64_t x0, int64_t rw,
                                          AnyCpuArray out, int64_t ry_start, int64_t ry_stop) {
    const auto iv = make_view(img_roi), ov = make_view(out);
    nb::gil_scoped_release release;
    openfocus::gff::box3_exact_region_roi_rows(iv, full_h, full_w, roi_y0, roi_x0, rad, y0, x0,
                                               rw, ov, ry_start, ry_stop);
}

void of_gff_stage1_roi_rows_py(ConstAnyCpuArray gray_roi, ConstAnyCpuArray max_indices,
                               int64_t frame_k, int64_t rad, double eps, int64_t full_h,
                               int64_t full_w, int64_t roi_y0, int64_t roi_x0, int64_t ay0,
                               int64_t ax0, int64_t aw, AnyCpuArray a_buf, AnyCpuArray b_buf,
                               int64_t ry_start, int64_t ry_stop) {
    const auto gv = make_view(gray_roi), iv = make_view(max_indices);
    const auto av = make_view(a_buf), bv = make_view(b_buf);
    nb::gil_scoped_release release;
    openfocus::gff::gf_stage1_roi_rows(gv, iv, frame_k, rad, eps, full_h, full_w, roi_y0, roi_x0,
                                       ay0, ax0, aw, av, bv, ry_start, ry_stop);
}

void of_gff_stage2_roi_rows_py(ConstAnyCpuArray gray_roi, ConstAnyCpuArray a_buf,
                               ConstAnyCpuArray b_buf, int64_t rad, int64_t full_h,
                               int64_t full_w, int64_t roi_y0, int64_t roi_x0, int64_t ay0,
                               int64_t ay1, int64_t ax0, int64_t ax1, int64_t qy0, int64_t qx0,
                               int64_t qw, AnyCpuArray q_out, int64_t ry_start, int64_t ry_stop) {
    const auto gv = make_view(gray_roi), av = make_view(a_buf), bv = make_view(b_buf),
                ov = make_view(q_out);
    nb::gil_scoped_release release;
    openfocus::gff::gf_stage2_roi_rows(gv, av, bv, rad, full_h, full_w, roi_y0, roi_x0, ay0,
                                       ay1, ax0, ax1, qy0, qx0, qw, ov, ry_start, ry_stop);
}

void of_gff_accumulate_frame_region_roi_rows_py(ConstAnyCpuArray bgr_roi, int64_t roi_y0,
                                                int64_t roi_x0, ConstAnyCpuArray base_patch,
                                                int64_t base_y0, int64_t base_x0,
                                                ConstAnyCpuArray wb, int64_t by0, int64_t by1,
                                                int64_t bx0, int64_t bx1, ConstAnyCpuArray wd,
                                                int64_t dy0, int64_t dy1, int64_t dx0,
                                                int64_t dx1, AnyCpuArray bn, AnyCpuArray bd,
                                                AnyCpuArray dn, AnyCpuArray dd, int64_t y_start,
                                                int64_t y_stop) {
    const auto rv = make_view(bgr_roi), pv = make_view(base_patch);
    const auto wv = make_view(wb), dv = make_view(wd);
    const auto nv = make_view(bn), bnv = make_view(bd), mv = make_view(dn), ev = make_view(dd);
    nb::gil_scoped_release release;
    openfocus::gff::accumulate_frame_region_roi_rows(rv, roi_y0, roi_x0, pv, base_y0, base_x0,
                                                     wv, by0, by1, bx0, bx1, dv, dy0, dy1, dx0,
                                                     dx1, nv, bnv, mv, ev, y_start, y_stop);
}

void of_gff_reconstruct_rows_py(ConstAnyCpuArray bn, ConstAnyCpuArray bd, ConstAnyCpuArray dn,
                                ConstAnyCpuArray dd, AnyCpuArray out, int64_t start,
                                int64_t stop) {
    const auto nv = make_view(bn), bnv = make_view(bd), mv = make_view(dn), ev = make_view(dd),
                ov = make_view(out);
    nb::gil_scoped_release release;
    openfocus::gff::reconstruct_rows(nv, bnv, mv, ev, ov, start, stop);
}

}  // namespace

void register_gff_kernels(nb::module_& m) {
    m.def("of_gff_sum_to_f32_rows", &of_gff_sum_to_f32_rows_py);
    m.def("of_gff_prep_bgr_roi_rows", &of_gff_prep_bgr_roi_rows_py);
    m.def("of_gff_argmax_update_rows", &of_gff_argmax_update_rows_py);
    m.def("of_gff_box3_exact_region_roi_rows", &of_gff_box3_exact_region_roi_rows_py);
    m.def("of_gff_stage1_roi_rows", &of_gff_stage1_roi_rows_py);
    m.def("of_gff_stage2_roi_rows", &of_gff_stage2_roi_rows_py);
    m.def("of_gff_accumulate_frame_region_roi_rows",
          &of_gff_accumulate_frame_region_roi_rows_py);
    m.def("of_gff_reconstruct_rows", &of_gff_reconstruct_rows_py);
}

}  // namespace openfocus
