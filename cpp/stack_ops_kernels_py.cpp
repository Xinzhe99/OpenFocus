#include "stack_ops_kernels_py.hpp"

#include "stack_ops_kernels.hpp"

#include <nanobind/ndarray.h>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace openfocus {
namespace {

namespace nb = nanobind;
using ConstArray = nb::ndarray<nb::ro, nb::device::cpu>;
using Array = nb::ndarray<nb::device::cpu>;

int32_t elem_kind(const nb::dlpack::dtype& dt) {
    if (dt == nb::dtype<uint8_t>()) return 0;
    if (dt == nb::dtype<uint16_t>()) return 1;
    if (dt == nb::dtype<float>()) return 2;
    throw std::invalid_argument("expected uint8, uint16, or float32");
}

int32_t normalize_elem_kind(const nb::dlpack::dtype& dt) {
    if (dt == nb::dtype<uint8_t>()) return 0;
    if (dt == nb::dtype<uint16_t>()) return 1;
    if (dt == nb::dtype<float>()) return 2;
    if (dt == nb::dtype<double>()) return 3;
    throw std::invalid_argument("expected uint8, uint16, float32, or float64");
}

int32_t dim32(int64_t n) {
    if (n < 0 || n > std::numeric_limits<int32_t>::max()) {
        throw std::invalid_argument("dimension out of int32 range");
    }
    return static_cast<int32_t>(n);
}

template <typename A>
bool is_c_contiguous(const A& a) {
    int64_t expected = 1;
    for (int i = static_cast<int>(a.ndim()) - 1; i >= 0; --i) {
        const int64_t d = static_cast<int64_t>(a.shape(i));
        if (d > 1 && static_cast<int64_t>(a.stride(i)) != expected) return false;
        expected *= d;
    }
    return true;
}

template <typename A>
bool is_row_packed(const A& a, int32_t ch) {
    if (a.ndim() == 2) {
        return (a.shape(1) <= 1 || a.stride(1) == 1)
            && (a.shape(0) <= 1 || a.stride(0) >= static_cast<int64_t>(a.shape(1)));
    }
    if (a.ndim() == 3) {
        return (a.shape(2) <= 1 || a.stride(2) == 1)
            && (a.shape(1) <= 1 || a.stride(1) == ch)
            && (a.shape(0) <= 1 || a.stride(0) >= static_cast<int64_t>(a.shape(1)) * ch);
    }
    return false;
}

nb::object stack_review_diff_py(ConstArray a, ConstArray b, double max_diff_tol) {
    const int32_t ka = elem_kind(a.dtype());
    const int32_t kb = elem_kind(b.dtype());
    if (ka > 1 || kb > 1 || a.ndim() != b.ndim() || !is_c_contiguous(a) || !is_c_contiguous(b)) {
        throw std::invalid_argument("diff arrays must be contiguous uint8/uint16");
    }
    int64_t count = 1;
    for (size_t i = 0; i < a.ndim(); ++i) {
        if (a.shape(i) != b.shape(i)) throw std::invalid_argument("diff shapes differ");
        count *= static_cast<int64_t>(a.shape(i));
    }
    const void* ap = a.data();
    const void* bp = b.data();
    double sum = 0.0;
    int32_t status = 0;
    {
        nb::gil_scoped_release release;
        status = of_stack_review_diff(ap, bp, count, ka, kb, max_diff_tol, &sum);
    }
    if (status < 0) throw std::invalid_argument("invalid arguments to of_stack_review_diff");
    if (status == 1) return nb::none();
    return nb::float_(sum);
}

int32_t normalize_f32_rows_py(
    ConstArray src, Array dst, int32_t row_start, int32_t row_stop,
    float pre_scale, int num_threads) {
    if ((src.ndim() != 2 && src.ndim() != 3) || dst.ndim() != src.ndim()
            || dst.dtype() != nb::dtype<float>()) {
        throw std::invalid_argument("src/dst must be matching 2D/3D arrays with C-contiguous float32 dst");
    }
    for (size_t i = 0; i < src.ndim(); ++i) {
        if (src.shape(i) != dst.shape(i)) throw std::invalid_argument("src/dst shapes differ");
    }
    const int32_t h = dim32(src.shape(0));
    const int32_t w = dim32(src.shape(1));
    const int32_t ch = src.ndim() == 3 ? dim32(src.shape(2)) : 1;
    if (ch <= 0) throw std::invalid_argument("channels must be positive");
    const int32_t kind = normalize_elem_kind(src.dtype());
    if (row_stop < 0) row_stop = h;
    if (row_start < 0 || row_start > row_stop || row_stop > h) {
        throw std::invalid_argument("row range must be within the source height");
    }
    if (h == 0 || w == 0 || row_start == row_stop) return 0;
    if (!is_c_contiguous(dst)) {
        throw std::invalid_argument("src/dst must be matching 2D/3D arrays with C-contiguous float32 dst");
    }
    const int64_t sy = static_cast<int64_t>(src.stride(0));
    const int64_t sx = static_cast<int64_t>(src.stride(1));
    const int64_t sc = src.ndim() == 3 ? static_cast<int64_t>(src.stride(2)) : 1;
    const void* sp = src.data();
    void* dp = dst.data();
    nb::gil_scoped_release release;
    return openfocus::of_normalize_f32_rows(
        sp, sy, sx, sc, dp, h, w, ch, kind, pre_scale, row_start, row_stop,
        num_threads > 0 ? num_threads : 0);
}

int32_t exposure_normalize_gain_py(
    ConstArray src, Array dst, float g0, float g1, float g2,
    float pre_scale, float clamp_max, float post_scale, bool round_int, int num_threads) {
    if (src.ndim() != dst.ndim() || (src.ndim() != 2 && src.ndim() != 3)
            || !is_c_contiguous(src) || !is_c_contiguous(dst)) {
        throw std::invalid_argument("src/dst must be matching C-contiguous 2D/3D arrays");
    }
    for (size_t i = 0; i < src.ndim(); ++i) {
        if (src.shape(i) != dst.shape(i)) throw std::invalid_argument("src/dst shapes differ");
    }
    const int32_t h = dim32(src.shape(0));
    const int32_t w = dim32(src.shape(1));
    const int32_t ch = src.ndim() == 2 ? 1 : dim32(src.shape(2));
    const int32_t sk = elem_kind(src.dtype());
    const int32_t dk = elem_kind(dst.dtype());
    const void* sp = src.data();
    void* dp = dst.data();
    nb::gil_scoped_release release;
    return of_exposure_normalize_gain(
        sp, dp, h, w, ch, sk, dk, g0, g1, g2, pre_scale, clamp_max, post_scale, round_int,
        num_threads > 0 ? num_threads : 0);
}

int32_t retouch_apply_dab_gain_py(
    Array dst, ConstArray src, ConstArray blend, int32_t dst_ch, int32_t src_ch,
    float gain, int num_threads, float src_scale) {
    if ((dst.ndim() != 2 && dst.ndim() != 3) || (src.ndim() != 2 && src.ndim() != 3) || blend.ndim() != 2) {
        throw std::invalid_argument("dab arrays must be 2D/3D dst/src and 2D blend");
    }
    const int32_t h = dim32(dst.shape(0));
    const int32_t w = dim32(dst.shape(1));
    if (src.shape(0) != h || src.shape(1) != w || blend.shape(0) != h || blend.shape(1) != w) {
        throw std::invalid_argument("dab spatial shapes must match");
    }
    const int32_t actual_dc = dst.ndim() == 2 ? 1 : dim32(dst.shape(2));
    const int32_t actual_sc = src.ndim() == 2 ? 1 : dim32(src.shape(2));
    if (actual_dc != dst_ch || actual_sc != src_ch || blend.dtype() != nb::dtype<float>()) {
        throw std::invalid_argument("dab channels or blend dtype invalid");
    }
    if (!is_row_packed(dst, dst_ch) || !is_row_packed(src, src_ch) || !is_row_packed(blend, 1)) {
        throw std::invalid_argument("dab arrays must be row-packed");
    }
    const int32_t dk = elem_kind(dst.dtype());
    const int32_t sk = elem_kind(src.dtype());
    const int64_t ds = h > 1 ? static_cast<int64_t>(dst.stride(0)) : static_cast<int64_t>(w) * dst_ch;
    const int64_t ss = h > 1 ? static_cast<int64_t>(src.stride(0)) : static_cast<int64_t>(w) * src_ch;
    const int64_t bs = h > 1 ? static_cast<int64_t>(blend.stride(0)) : static_cast<int64_t>(w);
    void* dp = dst.data();
    const void* sp = src.data();
    const auto* bp = static_cast<const float*>(blend.data());
    nb::gil_scoped_release release;
    return of_retouch_apply_dab_gain(
        dp, ds, sp, ss, bp, bs, h, w, dst_ch, src_ch, dk, sk, src_scale, gain,
        num_threads > 0 ? num_threads : 0);
}

}  // namespace

void register_stack_ops_kernels(nb::module_& m) {
    m.def("of_stack_review_diff", &stack_review_diff_py,
          nb::arg("a"), nb::arg("b"), nb::arg("max_diff_tol"));
    m.def("of_exposure_normalize_gain", &exposure_normalize_gain_py,
          nb::arg("src"), nb::arg("dst"),
          nb::arg("g0") = 1.0f, nb::arg("g1") = 1.0f, nb::arg("g2") = 1.0f,
          nb::arg("pre_scale") = 1.0f, nb::arg("clamp_max") = 255.0f,
          nb::arg("post_scale") = 1.0f, nb::arg("round_int") = true, nb::arg("num_threads") = 0);
    m.def("of_normalize_f32_rows", &normalize_f32_rows_py,
          nb::arg("src"), nb::arg("dst"), nb::arg("row_start") = 0,
          nb::arg("row_stop") = -1, nb::arg("pre_scale") = 1.0f,
          nb::arg("num_threads") = 0);
    m.def("of_retouch_apply_dab_gain", &retouch_apply_dab_gain_py,
          nb::arg("dst"), nb::arg("src"), nb::arg("blend"),
          nb::arg("dst_ch"), nb::arg("src_ch"),
          nb::arg("gain") = 1.0f, nb::arg("num_threads") = 0, nb::arg("src_scale") = 1.0f);
}

}  // namespace openfocus
