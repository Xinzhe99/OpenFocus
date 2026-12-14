// C++17 CPU kernels for the dual-tree complex wavelet transform fusion path
// (fusion_methods._dtcwt_native, fusion_methods._dtcwt_kernels). Every kernel
// mirrors its Numba predecessor bit for bit: float32 operation order, the
// reflect-edge index tables, complex64 pairing, complex-to-real quantization,
// and the integer vote tie-breaks are reproduced exactly so fusion output
// parity holds across the native, Numba, and pure-NumPy dispatch tiers.
//
// The dot products keep an explicit zero start and strictly left-associative
// accumulation, so this file must be compiled without floating-point
// contraction (the per-file /fp:strict and -ffp-contract=off flags that
// cpp/misc_kernels.cpp uses). Row and column strides come from the caller's
// NumPy views: Python hands over sliced buffers whose row stride is the full
// backing width, never the logical band width.

#include "dtcwt_kernels.hpp"

#include "openfocus_ab.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <cmath>
#include <complex>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace nb = nanobind;

namespace openfocus {
namespace {

using AnyCpuArray = nb::ndarray<nb::device::cpu>;
using ConstAnyCpuArray = nb::ndarray<nb::ro, nb::device::cpu>;
using ComplexPlaneRO = nb::ndarray<const std::complex<float>, nb::ro, nb::ndim<3>, nb::device::cpu>;
using ComplexPlaneRW = nb::ndarray<std::complex<float>, nb::ndim<3>, nb::device::cpu>;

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

// complex64 planes are extracted to raw pointers plus strides before the GIL
// is released; kernels never touch Python objects afterwards. Read-only
// planes are only read, so one kernel-facing mutable type is enough.
struct ComplexPlane {
    std::complex<float>* data = nullptr;
    int64_t s0 = 0, s1 = 0, s2 = 0;
    int64_t rows = 0, cols = 0;

    std::complex<float>& at(int64_t y, int64_t x, int64_t c) const {
        return data[y * s0 + x * s1 + c * s2];
    }
};

inline ComplexPlane complex_plane(const ComplexPlaneRO& arr) {
    return ComplexPlane{const_cast<std::complex<float>*>(arr.data()), arr.stride(0), arr.stride(1),
                        arr.stride(2), static_cast<int64_t>(arr.shape(0)),
                        static_cast<int64_t>(arr.shape(1))};
}

inline ComplexPlane complex_plane(const ComplexPlaneRW& arr) {
    return ComplexPlane{arr.data(), arr.stride(0), arr.stride(1), arr.stride(2),
                        static_cast<int64_t>(arr.shape(0)), static_cast<int64_t>(arr.shape(1))};
}

void require_kind(const ArrayView& v, int64_t itemsize, bool is_float, bool is_signed,
                  int ndim, const char* what) {
    if (v.ndim != ndim || v.itemsize != itemsize || v.is_float != is_float || v.is_signed != is_signed) {
        throw std::invalid_argument(std::string(what) + " has an unexpected shape or dtype");
    }
}

void require_f32(const ArrayView& v, int ndim, const char* what) {
    require_kind(v, 4, true, true, ndim, what);
}

void require_i32(const ArrayView& v, int ndim, const char* what) {
    require_kind(v, 4, false, true, ndim, what);
}

const float* f32_base(const ArrayView& v) {
    return static_cast<const float*>(v.data);
}

float* f32_base_w(const ArrayView& v) {
    return static_cast<float*>(v.data);
}

const int32_t* i32_base(const ArrayView& v) {
    return static_cast<const int32_t*>(v.data);
}

int32_t* i32_base_w(const ArrayView& v) {
    return static_cast<int32_t*>(v.data);
}

// ---------------------------------------------------------------------------
// Scalar math helpers (exact Numba float32 order)
// ---------------------------------------------------------------------------

// np.float32(np.sqrt(0.5)), the DTCWT quadrature pair scaling.
const float kSqrtHalf32 = static_cast<float>(std::sqrt(0.5));
const float kWR = static_cast<float>(0.299);
const float kWG = static_cast<float>(0.587);
const float kWB = static_cast<float>(0.114);
const float kInv255 = 255.0f;
const float kU16Scale = static_cast<float>(255.0 / 65535.0);

// _dot5_vals / _dot7_vals: zero start, strictly left-associative f32 sums.
inline float dot5(float v0, float v1, float v2, float v3, float v4,
                  float w0, float w1, float w2, float w3, float w4) {
    const float z = 0.0f;
    return ((((z + v0 * w0) + v1 * w1) + v2 * w2) + v3 * w3) + v4 * w4;
}

inline float dot7(float v0, float v1, float v2, float v3, float v4, float v5, float v6,
                  float w0, float w1, float w2, float w3, float w4, float w5, float w6) {
    const float z = 0.0f;
    return ((((((z + v0 * w0) + v1 * w1) + v2 * w2) + v3 * w3) + v4 * w4) + v5 * w5) + v6 * w6;
}

inline float dot5_idx(const float* row, int64_t xs, int64_t i0, int64_t i1, int64_t i2, int64_t i3,
                      int64_t i4, float w0, float w1, float w2, float w3, float w4) {
    return dot5(row[i0 * xs], row[i1 * xs], row[i2 * xs], row[i3 * xs], row[i4 * xs],
                w0, w1, w2, w3, w4);
}

// _ref_idx: dtcwt's symmetric extension, iterated until in bounds.
inline int64_t ref_idx(int64_t i, int64_t n) {
    if (n <= 1) {
        return 0;
    }
    while (i < 0 || i >= n) {
        if (i < 0) {
            i = -i - 1;
        }
        if (i >= n) {
            i = 2 * n - 1 - i;
        }
    }
    return i;
}

// _ref7_rows: seven consecutive rows around y with reflect edges.
inline void ref7_rows(const float* base, int64_t ys, int64_t y, int64_t r, const float* out[7]) {
    if (y >= 3 && y < r - 3) {
        out[0] = base + (y + 3) * ys;
        out[1] = base + (y + 2) * ys;
        out[2] = base + (y + 1) * ys;
        out[3] = base + y * ys;
        out[4] = base + (y - 1) * ys;
        out[5] = base + (y - 2) * ys;
        out[6] = base + (y - 3) * ys;
    } else {
        out[0] = base + ref_idx(y + 3, r) * ys;
        out[1] = base + ref_idx(y + 2, r) * ys;
        out[2] = base + ref_idx(y + 1, r) * ys;
        out[3] = base + y * ys;
        out[4] = base + ref_idx(y - 1, r) * ys;
        out[5] = base + ref_idx(y - 2, r) * ys;
        out[6] = base + ref_idx(y - 3, r) * ys;
    }
}

// _conv5_x / _conv7_x: horizontal convolution of one row with reflect edges.
inline float conv5_x(const float* row, int64_t xs, int64_t x, int64_t c, const float* h) {
    if (x >= 2 && x < c - 2) {
        return dot5(row[(x + 2) * xs], row[(x + 1) * xs], row[x * xs],
                    row[(x - 1) * xs], row[(x - 2) * xs], h[0], h[1], h[2], h[3], h[4]);
    }
    return dot5(row[ref_idx(x + 2, c) * xs], row[ref_idx(x + 1, c) * xs], row[x * xs],
                row[ref_idx(x - 1, c) * xs], row[ref_idx(x - 2, c) * xs],
                h[0], h[1], h[2], h[3], h[4]);
}

inline float conv7_x(const float* row, int64_t xs, int64_t x, int64_t c, const float* h) {
    if (x >= 3 && x < c - 3) {
        return dot7(row[(x + 3) * xs], row[(x + 2) * xs], row[(x + 1) * xs], row[x * xs],
                    row[(x - 1) * xs], row[(x - 2) * xs], row[(x - 3) * xs],
                    h[0], h[1], h[2], h[3], h[4], h[5], h[6]);
    }
    return dot7(row[ref_idx(x + 3, c) * xs], row[ref_idx(x + 2, c) * xs], row[ref_idx(x + 1, c) * xs],
                row[x * xs], row[ref_idx(x - 1, c) * xs], row[ref_idx(x - 2, c) * xs],
                row[ref_idx(x - 3, c) * xs], h[0], h[1], h[2], h[3], h[4], h[5], h[6]);
}

// CPython max(a, b) ordering; activity magnitudes are always finite.
inline float max2(float a, float b) {
    return (b > a) ? b : a;
}

// _store_q2c: quadrature mirror pair into two complex64 slots.
inline void store_q2c(ComplexPlane& dst, int64_t y, int64_t qx, float a, float b, float cc,
                      float d, int64_t c0, int64_t c1) {
    const float s = kSqrtHalf32;
    const float a_s = a * s, b_s = b * s, c_s = cc * s, d_s = d * s;
    dst.at(y, qx, c0) = std::complex<float>(a_s - d_s, b_s + c_s);
    dst.at(y, qx, c1) = std::complex<float>(a_s + d_s, b_s - c_s);
}

// _store_q2c_pair0: the six level-0 orientations of one quadruple.
inline void store_q2c_pair0(const float* hi_top, const float* hi_bot, int64_t hi_xs,
                            const float* lo_top, const float* lo_bot, int64_t lo_xs,
                            ComplexPlane& out, int64_t out_y, int64_t out_x, int64_t cx,
                            int64_t c, const float* h0, const float* h1) {
    store_q2c(out, out_y, out_x, conv5_x(hi_top, hi_xs, cx, c, h0),
              conv5_x(hi_top, hi_xs, cx + 1, c, h0), conv5_x(hi_bot, hi_xs, cx, c, h0),
              conv5_x(hi_bot, hi_xs, cx + 1, c, h0), 0, 5);
    store_q2c(out, out_y, out_x, conv7_x(lo_top, lo_xs, cx, c, h1),
              conv7_x(lo_top, lo_xs, cx + 1, c, h1), conv7_x(lo_bot, lo_xs, cx, c, h1),
              conv7_x(lo_bot, lo_xs, cx + 1, c, h1), 2, 3);
    store_q2c(out, out_y, out_x, conv7_x(hi_top, hi_xs, cx, c, h1),
              conv7_x(hi_top, hi_xs, cx + 1, c, h1), conv7_x(hi_bot, hi_xs, cx, c, h1),
              conv7_x(hi_bot, hi_xs, cx + 1, c, h1), 1, 4);
}

// _find_active_span: first/last column of one decision row owned by frame_idx.
inline void find_active_span(const int32_t* dec_row, int64_t xs, int64_t hp_w, int64_t frame_idx,
                             int64_t& first_qx, int64_t& last_qx) {
    first_qx = last_qx = -1;
    for (int64_t qx = 0; qx < hp_w; ++qx) {
        if (dec_row[qx * xs] == frame_idx) {
            if (first_qx < 0) {
                first_qx = qx;
            }
            last_qx = qx;
        }
    }
}

// _dot10_row: the two interleaved 5-tap halves of one 10-tap group.
inline float dot10_row(const float* row, int64_t xs, const int32_t* xe, int64_t p,
                       const float* h, int64_t odd_off) {
    const float e = dot5_idx(row, xs, xe[p + 10 + odd_off], xe[p + 6 + odd_off],
                             xe[p + 2 + odd_off], xe[p - 2 + odd_off], xe[p - 6 + odd_off],
                             h[0], h[2], h[4], h[6], h[8]);
    const float o = dot5_idx(row, xs, xe[p + 8 + odd_off], xe[p + 4 + odd_off],
                             xe[p + odd_off], xe[p - 4 + odd_off], xe[p - 8 + odd_off],
                             h[1], h[3], h[5], h[7], h[9]);
    return e + o;
}

// _coldfilt_h_eval: one horizontal group, ordered by the sign flag.
inline void coldfilt_h_eval(const float* row, int64_t xs, const float* ha, const float* hb,
                            bool pos_sign, const int32_t* xe, int64_t j, float& v1, float& v2) {
    const int64_t p = 10 + 4 * j;
    const float a = dot10_row(row, xs, xe, p, ha, 0);
    const float b = dot10_row(row, xs, xe, p, hb, 1);
    if (pos_sign) {
        v1 = a;
        v2 = b;
    } else {
        v1 = b;
        v2 = a;
    }
}

// _store_q2c_lvk: the six level-k orientations of one quadruple.
inline void store_q2c_lvk(ComplexPlane& out, int64_t out_y, int64_t out_x,
                          const float* hi_top, const float* hi_bot, int64_t hi_xs,
                          const float* lo_top, const float* lo_bot, int64_t lo_xs,
                          const float* fa0b, const float* fa0a, const float* fa1b,
                          const float* fa1a, const int32_t* xe, int64_t qx) {
    float a, b, cc, d;
    coldfilt_h_eval(hi_top, hi_xs, fa0b, fa0a, true, xe, qx, a, b);
    coldfilt_h_eval(hi_bot, hi_xs, fa0b, fa0a, true, xe, qx, cc, d);
    store_q2c(out, out_y, out_x, a, b, cc, d, 0, 5);
    coldfilt_h_eval(lo_top, lo_xs, fa1b, fa1a, false, xe, qx, a, b);
    coldfilt_h_eval(lo_bot, lo_xs, fa1b, fa1a, false, xe, qx, cc, d);
    store_q2c(out, out_y, out_x, a, b, cc, d, 2, 3);
    coldfilt_h_eval(hi_top, hi_xs, fa1b, fa1a, false, xe, qx, a, b);
    coldfilt_h_eval(hi_bot, hi_xs, fa1b, fa1a, false, xe, qx, cc, d);
    store_q2c(out, out_y, out_x, a, b, cc, d, 1, 4);
}

// _any_nonzero_2d: skip filters whose whole source region is zero.
inline bool any_nonzero_2d(const ArrayView& arr, int64_t r, int64_t c) {
    const float* base = f32_base(arr);
    const int64_t s0 = arr.stride[0], s1 = arr.stride[1];
    for (int64_t y = 0; y < r; ++y) {
        const float* row = base + y * s0;
        for (int64_t x = 0; x < c; ++x) {
            if (row[x * s1] != 0.0f) {
                return true;
            }
        }
    }
    return false;
}

void fill_zero_region(ArrayView& dst, int64_t rows, int64_t cols) {
    float* base = f32_base_w(dst);
    const int64_t s0 = dst.stride[0], s1 = dst.stride[1];
    for (int64_t y = 0; y < rows; ++y) {
        float* row = base + y * s0;
        for (int64_t x = 0; x < cols; ++x) {
            row[x * s1] = 0.0f;
        }
    }
}

// _colifilt_taps: the ten row/column indices of one qshift group.
inline void colifilt_taps(const int32_t* xe, int64_t j, int64_t a[5], int64_t b[5]) {
    a[0] = xe[2 * j + 9];
    a[1] = xe[2 * j + 7];
    a[2] = xe[2 * j + 5];
    a[3] = xe[2 * j + 3];
    a[4] = xe[2 * j + 1];
    b[0] = xe[2 * j + 10];
    b[1] = xe[2 * j + 8];
    b[2] = xe[2 * j + 6];
    b[3] = xe[2 * j + 4];
    b[4] = xe[2 * j + 2];
}

// _colifilt_tap4_1d: four horizontal qshift outputs of one group.
inline void colifilt_tap4_1d(const float* row, int64_t xs, const int64_t a[5], const int64_t b[5],
                             const float* fb, const float* fa, float out[4]) {
    out[0] = dot5_idx(row, xs, a[0], a[1], a[2], a[3], a[4], fb[0], fb[2], fb[4], fb[6], fb[8]);
    out[1] = dot5_idx(row, xs, b[0], b[1], b[2], b[3], b[4], fa[0], fa[2], fa[4], fa[6], fa[8]);
    out[2] = dot5_idx(row, xs, a[0], a[1], a[2], a[3], a[4], fb[1], fb[3], fb[5], fb[7], fb[9]);
    out[3] = dot5_idx(row, xs, b[0], b[1], b[2], b[3], b[4], fa[1], fa[3], fa[5], fa[7], fa[9]);
}

// _colifilt_tap4_v: four vertical qshift outputs of one group and column.
inline void colifilt_tap4_v(const float* src, int64_t ss0, int64_t ss1, const int64_t a[5],
                            const int64_t b[5], int64_t x, const float* fb, const float* fa,
                            float out[4]) {
    const float s0 = src[a[0] * ss0 + x * ss1];
    const float s1 = src[a[1] * ss0 + x * ss1];
    const float s2 = src[a[2] * ss0 + x * ss1];
    const float s3 = src[a[3] * ss0 + x * ss1];
    const float s4 = src[a[4] * ss0 + x * ss1];
    const float t0 = src[b[0] * ss0 + x * ss1];
    const float t1 = src[b[1] * ss0 + x * ss1];
    const float t2 = src[b[2] * ss0 + x * ss1];
    const float t3 = src[b[3] * ss0 + x * ss1];
    const float t4 = src[b[4] * ss0 + x * ss1];
    out[0] = dot5(s0, s1, s2, s3, s4, fb[0], fb[2], fb[4], fb[6], fb[8]);
    out[1] = dot5(t0, t1, t2, t3, t4, fa[0], fa[2], fa[4], fa[6], fa[8]);
    out[2] = dot5(s0, s1, s2, s3, s4, fb[1], fb[3], fb[5], fb[7], fb[9]);
    out[3] = dot5(t0, t1, t2, t3, t4, fa[1], fa[3], fa[5], fa[7], fa[9]);
}

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

// _dtcwt_kernels._vote: 3x3 majority vote with lowest-label tie-break.
void vote_rows(const ArrayView& labels, const ArrayView& output, int64_t start, int64_t stop) {
    require_i32(labels, 2, "vote labels");
    require_i32(output, 2, "vote output");
    const int64_t height = labels.shape[0], width = labels.shape[1];
    const int32_t* lab = i32_base(labels);
    const int64_t ls0 = labels.stride[0], ls1 = labels.stride[1];
    int32_t* out = i32_base_w(output);
    const int64_t os0 = output.stride[0], os1 = output.stride[1];
    for (int64_t y = start; y < stop; ++y) {
        const int64_t above = (y - 1 > 0) ? y - 1 : 0;
        const int64_t below = (y + 1 < height - 1) ? y + 1 : height - 1;
        const int32_t* row_a = lab + above * ls0;
        const int32_t* row_c = lab + y * ls0;
        const int32_t* row_b = lab + below * ls0;
        int32_t* out_row = out + y * os0;
        for (int64_t x = 0; x < width; ++x) {
            const int64_t left = (x - 1 > 0) ? x - 1 : 0;
            const int64_t right = (x + 1 < width - 1) ? x + 1 : width - 1;
            const int32_t neighbors[9] = {
                row_a[left * ls1], row_a[x * ls1], row_a[right * ls1],
                row_c[left * ls1], row_c[x * ls1], row_c[right * ls1],
                row_b[left * ls1], row_b[x * ls1], row_b[right * ls1],
            };
            int32_t best_label = neighbors[0];
            bool uniform = true;
            for (int i = 1; i < 9; ++i) {
                if (neighbors[i] != best_label) {
                    uniform = false;
                    break;
                }
            }
            if (uniform) {
                out_row[x * os1] = best_label;
                continue;
            }
            int32_t best_count = 0;
            for (int first = 0; first < 9; ++first) {
                const int32_t label = neighbors[first];
                int32_t count = 1;
                for (int later = first + 1; later < 9; ++later) {
                    if (neighbors[later] == label) {
                        ++count;
                    }
                }
                if (count > best_count || (count == best_count && label < best_label)) {
                    best_count = count;
                    best_label = label;
                }
            }
            out_row[x * os1] = best_label;
        }
    }
}

// _extract_u8_rows: uint8 source band to the float32 padded plane.
void extract_u8_rows(const ArrayView& src, ArrayView& dst, int64_t h, int64_t w, bool is_luma,
                     int64_t ch, const ArrayView& lut_u8, const ArrayView& lut_r,
                     const ArrayView& lut_g, const ArrayView& lut_b, const ArrayView& lut_gray,
                     int64_t y_start, int64_t y_stop) {
    require_kind(src, 1, false, false, 3, "uint8 source");
    require_f32(dst, 2, "extract destination");
    require_f32(lut_u8, 1, "uint8 lookup table");
    require_f32(lut_r, 1, "uint8 lookup table");
    require_f32(lut_g, 1, "uint8 lookup table");
    require_f32(lut_b, 1, "uint8 lookup table");
    require_f32(lut_gray, 1, "uint8 lookup table");
    const uint8_t* sbase = static_cast<const uint8_t*>(src.data);
    const int64_t ss0 = src.stride[0], ss1 = src.stride[1], ss2 = src.stride[2];
    const int64_t c0 = dst.shape[1];
    const int64_t width = (w < c0) ? w : c0;
    const bool is_1c = src.shape[2] == 1;
    float* dbase = f32_base_w(dst);
    const int64_t ds0 = dst.stride[0], ds1 = dst.stride[1];
    const float* lut = f32_base(is_luma ? lut_gray : lut_u8);
    const float* ltr = f32_base(lut_r);
    const float* ltg = f32_base(lut_g);
    const float* ltb = f32_base(lut_b);
    for (int64_t y = y_start; y < y_stop; ++y) {
        const uint8_t* s_row = sbase + (y < h ? y : h - 1) * ss0;
        float* d_row = dbase + y * ds0;
        if (is_1c) {
            for (int64_t x = 0; x < width; ++x) {
                d_row[x * ds1] = lut[s_row[x * ss1]];
            }
        } else if (is_luma) {
            for (int64_t x = 0; x < width; ++x) {
                const uint8_t* px = s_row + x * ss1;
                d_row[x * ds1] = (ltr[px[2 * ss2]] + ltg[px[ss2]]) + ltb[px[0]];
            }
        } else {
            for (int64_t x = 0; x < width; ++x) {
                d_row[x * ds1] = lut[s_row[x * ss1 + ch * ss2]];
            }
        }
        for (int64_t x = width; x < c0; ++x) {
            d_row[x * ds1] = d_row[(width - 1) * ds1];
        }
    }
}

// _read_num_px: numeric sample to the normalized float32 plane value.
struct NumPx {
    float value;
    bool nonfinite;
};

inline NumPx read_num_px(uint16_t raw_u16, float raw_f32, bool is_u16) {
    const float raw = is_u16 ? static_cast<float>(raw_u16) : raw_f32;
    const float scaled = is_u16 ? (raw * kU16Scale) : raw;
    const bool nonfinite = (!is_u16) && ((raw - raw) != 0.0f);
    return NumPx{scaled / kInv255, nonfinite};
}

// _extract_num_rows: uint16/float32 source band to the padded float32 plane.
bool extract_num_rows(const ArrayView& src, ArrayView& dst, int64_t h, int64_t w, bool is_u16,
                      bool is_luma, int64_t ch) {
    if (is_u16) {
        require_kind(src, 2, false, false, 3, "uint16 source");
    } else {
        require_f32(src, 3, "float32 source");
    }
    require_f32(dst, 2, "extract destination");
    const int64_t r0 = dst.shape[0], c0 = dst.shape[1];
    const bool is_1c = src.shape[2] == 1;
    const int64_t ss0 = src.stride[0], ss1 = src.stride[1], ss2 = src.stride[2];
    float* dbase = f32_base_w(dst);
    const int64_t ds0 = dst.stride[0], ds1 = dst.stride[1];
    bool nonfinite = false;
    if (is_u16) {
        const uint16_t* sbase = static_cast<const uint16_t*>(src.data);
        for (int64_t y = 0; y < r0; ++y) {
            const uint16_t* s_row = sbase + (y < h ? y : h - 1) * ss0;
            float* d_row = dbase + y * ds0;
            for (int64_t x = 0; x < c0; ++x) {
                const uint16_t* px = s_row + (x < w ? x : w - 1) * ss1;
                if (is_1c) {
                    const NumPx v = read_num_px(px[0], 0.0f, true);
                    nonfinite = nonfinite || v.nonfinite;
                    d_row[x * ds1] = is_luma ? ((kWR * v.value + kWG * v.value) + kWB * v.value)
                                             : v.value;
                } else if (is_luma) {
                    const NumPx b = read_num_px(px[0], 0.0f, true);
                    const NumPx g = read_num_px(px[ss2], 0.0f, true);
                    const NumPx r = read_num_px(px[2 * ss2], 0.0f, true);
                    nonfinite = nonfinite || b.nonfinite || g.nonfinite || r.nonfinite;
                    d_row[x * ds1] = (kWR * r.value + kWG * g.value) + kWB * b.value;
                } else {
                    const NumPx v = read_num_px(px[ch * ss2], 0.0f, true);
                    nonfinite = nonfinite || v.nonfinite;
                    d_row[x * ds1] = v.value;
                }
            }
        }
    } else {
        const float* sbase = f32_base(src);
        for (int64_t y = 0; y < r0; ++y) {
            const float* s_row = sbase + (y < h ? y : h - 1) * ss0;
            float* d_row = dbase + y * ds0;
            for (int64_t x = 0; x < c0; ++x) {
                const float* px = s_row + (x < w ? x : w - 1) * ss1;
                if (is_1c) {
                    const NumPx v = read_num_px(0, px[0], false);
                    nonfinite = nonfinite || v.nonfinite;
                    d_row[x * ds1] = is_luma ? ((kWR * v.value + kWG * v.value) + kWB * v.value)
                                             : v.value;
                } else if (is_luma) {
                    const NumPx b = read_num_px(0, px[0], false);
                    const NumPx g = read_num_px(0, px[ss2], false);
                    const NumPx r = read_num_px(0, px[2 * ss2], false);
                    nonfinite = nonfinite || b.nonfinite || g.nonfinite || r.nonfinite;
                    d_row[x * ds1] = (kWR * r.value + kWG * g.value) + kWB * b.value;
                } else {
                    const NumPx v = read_num_px(0, px[ch * ss2], false);
                    nonfinite = nonfinite || v.nonfinite;
                    d_row[x * ds1] = v.value;
                }
            }
        }
    }
    return nonfinite;
}

// _colfilter_v5_rows_span: vertical 5-tap band over a row span.
void colfilter_v5_rows_span(const ArrayView& src, ArrayView& dst, const ArrayView& h5, int64_t r,
                            int64_t y_start, int64_t y_stop, int64_t x_lo, int64_t x_hi,
                            int64_t dst_y0) {
    require_f32(src, 2, "column filter source");
    require_f32(dst, 2, "column filter destination");
    require_f32(h5, 1, "5-tap coefficients");
    const float* sbase = f32_base(src);
    const int64_t ss0 = src.stride[0], xs = src.stride[1];
    float* dbase = f32_base_w(dst);
    const int64_t ds0 = dst.stride[0], ds1 = dst.stride[1];
    const float* h = f32_base(h5);
    for (int64_t y = y_start; y < y_stop; ++y) {
        const bool interior = (y >= 2 && y < r - 2);
        const int64_t ip2 = interior ? y + 2 : ref_idx(y + 2, r);
        const int64_t ip1 = interior ? y + 1 : ref_idx(y + 1, r);
        const int64_t im1 = interior ? y - 1 : ref_idx(y - 1, r);
        const int64_t im2 = interior ? y - 2 : ref_idx(y - 2, r);
        const float* rp2 = sbase + ip2 * ss0;
        const float* rp1 = sbase + ip1 * ss0;
        const float* r0 = sbase + y * ss0;
        const float* rm1 = sbase + im1 * ss0;
        const float* rm2 = sbase + im2 * ss0;
        float* out_row = dbase + (y - dst_y0) * ds0;
        for (int64_t x = x_lo; x < x_hi; ++x) {
            out_row[x * ds1] = dot5(rp2[x * xs], rp1[x * xs], r0[x * xs], rm1[x * xs],
                                    rm2[x * xs], h[0], h[1], h[2], h[3], h[4]);
        }
    }
}

// _colfilter_v7_rows_span: vertical 7-tap band over a row span.
void colfilter_v7_rows_span(const ArrayView& src, ArrayView& dst, const ArrayView& h7, int64_t r,
                            int64_t y_start, int64_t y_stop, int64_t x_lo, int64_t x_hi) {
    require_f32(src, 2, "column filter source");
    require_f32(dst, 2, "column filter destination");
    require_f32(h7, 1, "7-tap coefficients");
    const float* sbase = f32_base(src);
    const int64_t ss0 = src.stride[0], xs = src.stride[1];
    float* dbase = f32_base_w(dst);
    const int64_t ds0 = dst.stride[0], ds1 = dst.stride[1];
    const float* h = f32_base(h7);
    for (int64_t y = y_start; y < y_stop; ++y) {
        const float* rows[7];
        ref7_rows(sbase, ss0, y, r, rows);
        float* out_row = dbase + (y - y_start) * ds0;
        for (int64_t x = x_lo; x < x_hi; ++x) {
            out_row[x * ds1] = dot7(rows[0][x * xs], rows[1][x * xs], rows[2][x * xs],
                                    rows[3][x * xs], rows[4][x * xs], rows[5][x * xs],
                                    rows[6][x * xs], h[0], h[1], h[2], h[3], h[4], h[5], h[6]);
        }
    }
}

// _colfilter_v5_v7_strip: lo/hi vertical bands of one strip in a single pass.
void colfilter_v5_v7_strip(const ArrayView& src, ArrayView& lo_dst, ArrayView& hi_dst,
                           const ArrayView& h5, const ArrayView& h7, int64_t r, int64_t c,
                           int64_t y_start, int64_t y_stop) {
    require_f32(src, 2, "column filter source");
    require_f32(lo_dst, 2, "column filter destination");
    require_f32(hi_dst, 2, "column filter destination");
    require_f32(h5, 1, "5-tap coefficients");
    require_f32(h7, 1, "7-tap coefficients");
    const float* sbase = f32_base(src);
    const int64_t ss0 = src.stride[0], xs = src.stride[1];
    float* lbase = f32_base_w(lo_dst);
    const int64_t ls0 = lo_dst.stride[0], ls1 = lo_dst.stride[1];
    float* hbase = f32_base_w(hi_dst);
    const int64_t hs0 = hi_dst.stride[0], hs1 = hi_dst.stride[1];
    const float* a = f32_base(h5);
    const float* w7 = f32_base(h7);
    for (int64_t y = y_start; y < y_stop; ++y) {
        const float* rows[7];
        ref7_rows(sbase, ss0, y, r, rows);
        float* lo_row = lbase + (y - y_start) * ls0;
        float* hi_row = hbase + (y - y_start) * hs0;
        for (int64_t x = 0; x < c; ++x) {
            const float s6 = rows[0][x * xs], s5 = rows[1][x * xs], s4 = rows[2][x * xs];
            const float s3 = rows[3][x * xs], s2 = rows[4][x * xs], s1 = rows[5][x * xs];
            const float s0 = rows[6][x * xs];
            lo_row[x * ls1] = dot5(s5, s4, s3, s2, s1, a[0], a[1], a[2], a[3], a[4]);
            hi_row[x * hs1] = dot7(s6, s5, s4, s3, s2, s1, s0,
                                   w7[0], w7[1], w7[2], w7[3], w7[4], w7[5], w7[6]);
        }
    }
}

// _colfilter_h5_rows: horizontal 5-tap band over a row block.
void colfilter_h5_rows(const ArrayView& src, ArrayView& dst, const ArrayView& h5, int64_t c,
                       int64_t src_y0, int64_t dst_y0, int64_t n_rows) {
    require_f32(src, 2, "row filter source");
    require_f32(dst, 2, "row filter destination");
    require_f32(h5, 1, "5-tap coefficients");
    const float* sbase = f32_base(src);
    const int64_t ss0 = src.stride[0], xs = src.stride[1];
    float* dbase = f32_base_w(dst);
    const int64_t ds0 = dst.stride[0], ds1 = dst.stride[1];
    const float* h = f32_base(h5);
    for (int64_t ry = 0; ry < n_rows; ++ry) {
        const float* row = sbase + (src_y0 + ry) * ss0;
        float* out = dbase + (dst_y0 + ry) * ds0;
        for (int64_t x = 0; x < c; ++x) {
            out[x * ds1] = conv5_x(row, xs, x, c, h);
        }
    }
}

// _colfilter_h_q2c_strip_local: level-0 strip straight into complex64.
void colfilter_h_q2c_strip_local(const ArrayView& lo_strip, const ArrayView& hi_strip,
                                 ComplexPlane hp_strip, const ArrayView& h0,
                                 const ArrayView& h1, int64_t n_pairs, int64_t c) {
    require_f32(lo_strip, 2, "quadrature strip");
    require_f32(hi_strip, 2, "quadrature strip");
    require_f32(h0, 1, "5-tap coefficients");
    require_f32(h1, 1, "7-tap coefficients");
    const float* lbase = f32_base(lo_strip);
    const int64_t ls0 = lo_strip.stride[0], lxs = lo_strip.stride[1];
    const float* hbase = f32_base(hi_strip);
    const int64_t hs0 = hi_strip.stride[0], hxs = hi_strip.stride[1];
    const float* c0 = f32_base(h0);
    const float* c1 = f32_base(h1);
    const int64_t hp_w = c >> 1;
    for (int64_t yp = 0; yp < n_pairs; ++yp) {
        const float* lo_top = lbase + (2 * yp) * ls0;
        const float* lo_bot = lbase + (2 * yp + 1) * ls0;
        const float* hi_top = hbase + (2 * yp) * hs0;
        const float* hi_bot = hbase + (2 * yp + 1) * hs0;
        for (int64_t qx = 0; qx < hp_w; ++qx) {
            store_q2c_pair0(hi_top, hi_bot, hxs, lo_top, lo_bot, lxs, hp_strip, yp, qx,
                            2 * qx, c, c0, c1);
        }
    }
}

// _coldfilt_v_rows_span: vertical qshift groups over a row span and column span.
void coldfilt_v_rows_span(const ArrayView& src, ArrayView& dst, const ArrayView& ha,
                          const ArrayView& hb, bool pos_sign, const ArrayView& xe_r,
                          int64_t j_start, int64_t j_stop, int64_t x_lo, int64_t x_hi) {
    require_f32(src, 2, "coldfilt source");
    require_f32(dst, 2, "coldfilt destination");
    require_f32(ha, 1, "qshift coefficients");
    require_f32(hb, 1, "qshift coefficients");
    require_i32(xe_r, 1, "reflect table");
    const float* sbase = f32_base(src);
    const int64_t ss0 = src.stride[0], xs = src.stride[1];
    float* dbase = f32_base_w(dst);
    const int64_t ds0 = dst.stride[0], ds1 = dst.stride[1];
    const int32_t* xe = i32_base(xe_r);
    const float* ha_t = f32_base(ha);
    const float* hb_t = f32_base(hb);
    const int64_t off1 = pos_sign ? 0 : 1;
    const int64_t off2 = pos_sign ? 1 : 0;
    for (int64_t j = j_start; j < j_stop; ++j) {
        const int64_t p = 10 + 4 * j;
        const float* se[10] = {
            sbase + xe[p + 10] * ss0, sbase + xe[p + 8] * ss0, sbase + xe[p + 6] * ss0,
            sbase + xe[p + 4] * ss0, sbase + xe[p + 2] * ss0, sbase + xe[p] * ss0,
            sbase + xe[p - 2] * ss0, sbase + xe[p - 4] * ss0, sbase + xe[p - 6] * ss0,
            sbase + xe[p - 8] * ss0,
        };
        const float* so[10] = {
            sbase + xe[p + 11] * ss0, sbase + xe[p + 9] * ss0, sbase + xe[p + 7] * ss0,
            sbase + xe[p + 5] * ss0, sbase + xe[p + 3] * ss0, sbase + xe[p + 1] * ss0,
            sbase + xe[p - 1] * ss0, sbase + xe[p - 3] * ss0, sbase + xe[p - 5] * ss0,
            sbase + xe[p - 7] * ss0,
        };
        float* out1 = dbase + (2 * (j - j_start) + off1) * ds0;
        float* out2 = dbase + (2 * (j - j_start) + off2) * ds0;
        for (int64_t x = x_lo; x < x_hi; ++x) {
            const int64_t v = x * xs;
            out1[x * ds1] = (dot5(se[0][v], se[2][v], se[4][v], se[6][v], se[8][v],
                                  ha_t[0], ha_t[2], ha_t[4], ha_t[6], ha_t[8])
                             + dot5(se[1][v], se[3][v], se[5][v], se[7][v], se[9][v],
                                    ha_t[1], ha_t[3], ha_t[5], ha_t[7], ha_t[9]));
            out2[x * ds1] = (dot5(so[0][v], so[2][v], so[4][v], so[6][v], so[8][v],
                                  hb_t[0], hb_t[2], hb_t[4], hb_t[6], hb_t[8])
                             + dot5(so[1][v], so[3][v], so[5][v], so[7][v], so[9][v],
                                    hb_t[1], hb_t[3], hb_t[5], hb_t[7], hb_t[9]));
        }
    }
}

void coldfilt_v_rows(const ArrayView& src, ArrayView& dst, const ArrayView& ha,
                     const ArrayView& hb, bool pos_sign, const ArrayView& xe_r, int64_t j_start,
                     int64_t j_stop, int64_t c) {
    coldfilt_v_rows_span(src, dst, ha, hb, pos_sign, xe_r, j_start, j_stop, 0, c);
}

// _coldfilt_h_rows: horizontal qshift groups over a row span.
void coldfilt_h_rows(const ArrayView& src, ArrayView& dst, const ArrayView& ha,
                     const ArrayView& hb, bool pos_sign, const ArrayView& xe_c, int64_t y_start,
                     int64_t y_stop, int64_t groups_c) {
    require_f32(src, 2, "coldfilt source");
    require_f32(dst, 2, "coldfilt destination");
    require_f32(ha, 1, "qshift coefficients");
    require_f32(hb, 1, "qshift coefficients");
    require_i32(xe_c, 1, "reflect table");
    const float* sbase = f32_base(src);
    const int64_t ss0 = src.stride[0], xs = src.stride[1];
    float* dbase = f32_base_w(dst);
    const int64_t ds0 = dst.stride[0], ds1 = dst.stride[1];
    const int32_t* xe = i32_base(xe_c);
    const float* ha_t = f32_base(ha);
    const float* hb_t = f32_base(hb);
    const int64_t off1 = pos_sign ? 0 : 1;
    const int64_t off2 = pos_sign ? 1 : 0;
    for (int64_t y = y_start; y < y_stop; ++y) {
        const float* row = sbase + y * ss0;
        float* out = dbase + y * ds0;
        for (int64_t j = 0; j < groups_c; ++j) {
            const int64_t p = 10 + 4 * j;
            const float e = dot10_row(row, xs, xe, p, ha_t, 0);
            const float o = dot10_row(row, xs, xe, p, hb_t, 1);
            out[(2 * j + off1) * ds1] = e;
            out[(2 * j + off2) * ds1] = o;
        }
    }
}

// _coldfilt_h_q2c_strip: level-k strip straight into complex64.
void coldfilt_h_q2c_strip(const ArrayView& lo, const ArrayView& hi_strip, ComplexPlane hp_strip,
                          const ArrayView& fa0b, const ArrayView& fa0a, const ArrayView& fa1b,
                          const ArrayView& fa1a, const ArrayView& xe_c, int64_t y_pair_start,
                          int64_t n_pairs, int64_t hp_w) {
    require_f32(lo, 2, "coldfilt source");
    require_f32(hi_strip, 2, "coldfilt source");
    require_f32(fa0b, 1, "qshift coefficients");
    require_f32(fa0a, 1, "qshift coefficients");
    require_f32(fa1b, 1, "qshift coefficients");
    require_f32(fa1a, 1, "qshift coefficients");
    require_i32(xe_c, 1, "reflect table");
    const float* lbase = f32_base(lo);
    const int64_t ls0 = lo.stride[0], lxs = lo.stride[1];
    const float* hbase = f32_base(hi_strip);
    const int64_t hs0 = hi_strip.stride[0], hxs = hi_strip.stride[1];
    const int32_t* xe = i32_base(xe_c);
    const float* f0b = f32_base(fa0b);
    const float* f0a = f32_base(fa0a);
    const float* f1b = f32_base(fa1b);
    const float* f1a = f32_base(fa1a);
    for (int64_t yp = 0; yp < n_pairs; ++yp) {
        const float* lo_top = lbase + (2 * (y_pair_start + yp)) * ls0;
        const float* lo_bot = lbase + (2 * (y_pair_start + yp) + 1) * ls0;
        const float* hi_top = hbase + (2 * yp) * hs0;
        const float* hi_bot = hbase + (2 * yp + 1) * hs0;
        for (int64_t qx = 0; qx < hp_w; ++qx) {
            store_q2c_lvk(hp_strip, yp, qx, hi_top, hi_bot, hxs, lo_top, lo_bot, lxs,
                          f0b, f0a, f1b, f1a, xe, qx);
        }
    }
}

// _sum6_strip: magnitude sum of one complex64 strip.
void sum6_strip(const ArrayView& abs_strip, ArrayView& mag, int64_t y_start) {
    require_f32(abs_strip, 3, "magnitude strip");
    require_f32(mag, 2, "magnitude destination");
    const int64_t n_rows = abs_strip.shape[0], w = abs_strip.shape[1];
    const float* abase = f32_base(abs_strip);
    const int64_t as0 = abs_strip.stride[0], as1 = abs_strip.stride[1], as2 = abs_strip.stride[2];
    float* mbase = f32_base_w(mag);
    const int64_t ms0 = mag.stride[0], ms1 = mag.stride[1];
    for (int64_t ry = 0; ry < n_rows; ++ry) {
        float* m_row = mbase + (y_start + ry) * ms0;
        const float* a_row = abase + ry * as0;
        for (int64_t x = 0; x < w; ++x) {
            const float* px = a_row + x * as1;
            float acc = px[0] + px[as2];
            acc = acc + px[2 * as2];
            acc = acc + px[3 * as2];
            acc = acc + px[4 * as2];
            m_row[x * ms1] = acc + px[5 * as2];
        }
    }
}

// _max3x3_update_rows: running 3x3 activity maximum and winning frame.
void max3x3_update_rows(const ArrayView& mag, ArrayView& best_act, ArrayView& best_idx,
                        int64_t frame_idx, bool is_first, int64_t y_start, int64_t y_stop) {
    require_f32(mag, 2, "activity magnitude");
    require_f32(best_act, 2, "best activity");
    require_i32(best_idx, 2, "best index");
    const int64_t h = mag.shape[0], w = mag.shape[1];
    const float* mbase = f32_base(mag);
    const int64_t ms0 = mag.stride[0], ms1 = mag.stride[1];
    float* abase = f32_base_w(best_act);
    const int64_t as0 = best_act.stride[0], as1 = best_act.stride[1];
    int32_t* ibase = i32_base_w(best_idx);
    const int64_t is0 = best_idx.stride[0], is1 = best_idx.stride[1];
    for (int64_t y = y_start; y < y_stop; ++y) {
        const float* rm = mbase + (y == 0 ? 0 : y - 1) * ms0;
        const float* r_cur = mbase + y * ms0;
        const float* rp = mbase + (y == h - 1 ? h - 1 : y + 1) * ms0;
        float* b_row = abase + y * as0;
        int32_t* i_row = ibase + y * is0;
        for (int64_t x = 0; x < w; ++x) {
            const int64_t xm = (x == 0) ? 0 : x - 1;
            const int64_t xp = (x == w - 1) ? w - 1 : x + 1;
            const int64_t v0 = xm * ms1, v1 = x * ms1, v2 = xp * ms1;
            const float m = max2(max2(rm[v0], max2(rm[v1], rm[v2])),
                                 max2(max2(r_cur[v0], max2(r_cur[v1], r_cur[v2])),
                                      max2(rp[v0], max2(rp[v1], rp[v2]))));
            if (is_first) {
                b_row[x * as1] = m;
                i_row[x * is1] = 0;
            } else if (m > b_row[x * as1]) {
                b_row[x * as1] = m;
                i_row[x * is1] = static_cast<int32_t>(frame_idx);
            }
        }
    }
}

void max3x3_update(const ArrayView& mag, ArrayView& best_act, ArrayView& best_idx,
                   int64_t frame_idx, bool is_first) {
    max3x3_update_rows(mag, best_act, best_idx, frame_idx, is_first, 0, mag.shape[0]);
}

// _scan_count_decisions: per-frame win counts of one decision plane.
void scan_count_decisions(const ArrayView& decisions, ArrayView& counts_row) {
    require_i32(decisions, 2, "decision plane");
    require_i32(counts_row, 1, "win counts");
    const int64_t h = decisions.shape[0], w = decisions.shape[1];
    const int64_t n = counts_row.shape[0];
    const int32_t* dbase = i32_base(decisions);
    const int64_t ds0 = decisions.stride[0], ds1 = decisions.stride[1];
    int32_t* counts = i32_base_w(counts_row);
    for (int64_t y = 0; y < h; ++y) {
        const int32_t* row = dbase + y * ds0;
        for (int64_t x = 0; x < w; ++x) {
            const int32_t idx = row[x * ds1];
            if (idx >= 0 && idx < n) {
                counts[idx] += 1;
            }
        }
    }
}

// _scatter_hp: gather one frame's packed quadruples into the fused plane.
void scatter_hp(const ArrayView& decisions, int64_t frame_idx, ComplexPlane packed,
                ComplexPlane fused_hp) {
    require_i32(decisions, 2, "decision plane");
    const int64_t hp_h = decisions.shape[0], hp_w = decisions.shape[1];
    const int32_t* dbase = i32_base(decisions);
    const int64_t ds0 = decisions.stride[0], ds1 = decisions.stride[1];
    int64_t pos = 0;
    for (int64_t qy = 0; qy < hp_h; ++qy) {
        const int32_t* row = dbase + qy * ds0;
        for (int64_t qx = 0; qx < hp_w; ++qx) {
            if (row[qx * ds1] == frame_idx) {
                for (int o = 0; o < 6; ++o) {
                    fused_hp.at(qy, qx, o) = packed.at(pos, 0, o);
                }
                ++pos;
            }
        }
    }
}

// _acc_weighted_lp: fused lowpass accumulation lp += weight * src.
void acc_weighted_lp(ArrayView& lp, const ArrayView& weight, const ArrayView& src) {
    require_f32(lp, 2, "lowpass accumulator");
    require_f32(weight, 2, "lowpass weight");
    require_f32(src, 2, "lowpass source");
    const int64_t h = lp.shape[0], w = lp.shape[1];
    float* lbase = f32_base_w(lp);
    const int64_t ls0 = lp.stride[0], ls1 = lp.stride[1];
    const float* wbase = f32_base(weight);
    const int64_t ws0 = weight.stride[0], ws1 = weight.stride[1];
    const float* sbase = f32_base(src);
    const int64_t ss0 = src.stride[0], ss1 = src.stride[1];
    for (int64_t y = 0; y < h; ++y) {
        float* l_row = lbase + y * ls0;
        const float* w_row = wbase + y * ws0;
        const float* s_row = sbase + y * ss0;
        for (int64_t x = 0; x < w; ++x) {
            l_row[x * ls1] = l_row[x * ls1] + w_row[x * ws1] * s_row[x * ss1];
        }
    }
}

// _c2q_pair_rows: complex-to-real pairs of one highpass row block.
void c2q_pair_rows(ComplexPlane hp, ArrayView& quad, int64_t c0, int64_t c1, double scale,
                   int64_t y_start, int64_t y_stop) {
    require_f32(quad, 2, "quad destination");
    const int64_t w2 = hp.cols;
    float* qbase = f32_base_w(quad);
    const int64_t qs0 = quad.stride[0], qs1 = quad.stride[1];
    for (int64_t y = y_start; y < y_stop; ++y) {
        float* q0 = qbase + (2 * y) * qs0;
        float* q1 = qbase + (2 * y + 1) * qs0;
        for (int64_t x = 0; x < w2; ++x) {
            const std::complex<float> z0 = hp.at(y, x, c0);
            const std::complex<float> z1 = hp.at(y, x, c1);
            const double w0r = static_cast<double>(z0.real()) * scale;
            const double w0i = static_cast<double>(z0.imag()) * scale;
            const double w1r = static_cast<double>(z1.real()) * scale;
            const double w1i = static_cast<double>(z1.imag()) * scale;
            const int64_t qx0 = 2 * x;
            q0[qx0 * qs1] = static_cast<float>(w0r + w1r);
            q0[(qx0 + 1) * qs1] = static_cast<float>(w0i + w1i);
            q1[qx0 * qs1] = static_cast<float>(w0i - w1i);
            q1[(qx0 + 1) * qs1] = static_cast<float>(-(w0r - w1r));
        }
    }
}

// _colifilt_v_add: vertical qshift synthesis of two quad sources.
void colifilt_v_add(const ArrayView& src0, const ArrayView& src1, ArrayView& dst,
                    const ArrayView& f0b, const ArrayView& f0a, const ArrayView& f1b,
                    const ArrayView& f1a, const ArrayView& xe_r, int64_t r, int64_t c) {
    require_f32(src0, 2, "qshift source");
    require_f32(src1, 2, "qshift source");
    require_f32(dst, 2, "qshift destination");
    require_f32(f0b, 1, "qshift coefficients");
    require_f32(f0a, 1, "qshift coefficients");
    require_f32(f1b, 1, "qshift coefficients");
    require_f32(f1a, 1, "qshift coefficients");
    require_i32(xe_r, 1, "reflect table");
    const bool z0 = !any_nonzero_2d(src0, r, c);
    const bool z1 = !any_nonzero_2d(src1, r, c);
    if (z0 && z1) {
        fill_zero_region(dst, 2 * r, c);
        return;
    }
    const float* s0base = f32_base(src0);
    const int64_t s0s0 = src0.stride[0], s0s1 = src0.stride[1];
    const float* s1base = f32_base(src1);
    const int64_t s1s0 = src1.stride[0], s1s1 = src1.stride[1];
    float* dbase = f32_base_w(dst);
    const int64_t ds0 = dst.stride[0], ds1 = dst.stride[1];
    const int32_t* xe = i32_base(xe_r);
    const float* fb0 = f32_base(f0b);
    const float* fa0 = f32_base(f0a);
    const float* fb1 = f32_base(f1b);
    const float* fa1 = f32_base(f1a);
    const int64_t groups = r >> 1;
    float vy[4], hy[4];
    for (int64_t j = 0; j < groups; ++j) {
        int64_t a[5], b[5];
        colifilt_taps(xe, j, a, b);
        const int64_t y0 = 4 * j;
        for (int64_t x = 0; x < c; ++x) {
            if (z0) {
                vy[0] = vy[1] = vy[2] = vy[3] = 0.0f;
            } else {
                colifilt_tap4_v(s0base, s0s0, s0s1, a, b, x, fb0, fa0, vy);
            }
            if (z1) {
                hy[0] = hy[1] = hy[2] = hy[3] = 0.0f;
            } else {
                colifilt_tap4_v(s1base, s1s0, s1s1, b, a, x, fb1, fa1, hy);
            }
            dbase[y0 * ds0 + x * ds1] = vy[0] + hy[0];
            dbase[(y0 + 1) * ds0 + x * ds1] = vy[1] + hy[1];
            dbase[(y0 + 2) * ds0 + x * ds1] = vy[2] + hy[2];
            dbase[(y0 + 3) * ds0 + x * ds1] = vy[3] + hy[3];
        }
    }
}

// _colifilt_h_add_trim: horizontal qshift synthesis with expected-size trim.
void colifilt_h_add_trim(const ArrayView& src0, const ArrayView& src1, ArrayView& dst,
                         const ArrayView& f0b, const ArrayView& f0a, const ArrayView& f1b,
                         const ArrayView& f1a, const ArrayView& xe_c, int64_t r, int64_t c,
                         int64_t off_y, int64_t off_x, int64_t exp_r, int64_t exp_c) {
    require_f32(src0, 2, "qshift source");
    require_f32(src1, 2, "qshift source");
    require_f32(dst, 2, "qshift destination");
    require_f32(f0b, 1, "qshift coefficients");
    require_f32(f0a, 1, "qshift coefficients");
    require_f32(f1b, 1, "qshift coefficients");
    require_f32(f1a, 1, "qshift coefficients");
    require_i32(xe_c, 1, "reflect table");
    const bool z0 = !any_nonzero_2d(src0, r, c);
    const bool z1 = !any_nonzero_2d(src1, r, c);
    if (z0 && z1) {
        fill_zero_region(dst, exp_r, exp_c);
        return;
    }
    const float* s0base = f32_base(src0);
    const int64_t s0s0 = src0.stride[0], s0s1 = src0.stride[1];
    const float* s1base = f32_base(src1);
    const int64_t s1s0 = src1.stride[0], s1s1 = src1.stride[1];
    float* dbase = f32_base_w(dst);
    const int64_t ds0 = dst.stride[0], ds1 = dst.stride[1];
    const int32_t* xe = i32_base(xe_c);
    const float* fb0 = f32_base(f0b);
    const float* fa0 = f32_base(f0a);
    const float* fb1 = f32_base(f1b);
    const float* fa1 = f32_base(f1a);
    const int64_t groups = c >> 1;
    float vx[4], hx[4];
    for (int64_t y = off_y; y < off_y + exp_r; ++y) {
        const float* r0 = s0base + y * s0s0;
        const float* r1 = s1base + y * s1s0;
        float* out = dbase + (y - off_y) * ds0;
        for (int64_t j = 0; j < groups; ++j) {
            int64_t a[5], b[5];
            colifilt_taps(xe, j, a, b);
            if (z0) {
                vx[0] = vx[1] = vx[2] = vx[3] = 0.0f;
            } else {
                colifilt_tap4_1d(r0, s0s1, a, b, fb0, fa0, vx);
            }
            if (z1) {
                hx[0] = hx[1] = hx[2] = hx[3] = 0.0f;
            } else {
                colifilt_tap4_1d(r1, s1s1, b, a, fb1, fa1, hx);
            }
            const int64_t x0 = 4 * j;
            for (int64_t k = 0; k < 4; ++k) {
                const int64_t xk = x0 + k;
                if (off_x <= xk && xk < off_x + exp_c) {
                    out[(xk - off_x) * ds1] = vx[k] + hx[k];
                }
            }
        }
    }
}

// _colfilter_v_add0_rows: level-0 vertical synthesis (7-tap + 5-tap).
void colfilter_v_add0_rows(const ArrayView& src7, const ArrayView& src5, ArrayView& dst,
                           const ArrayView& g0, const ArrayView& g1, int64_t r, int64_t c,
                           int64_t y_start, int64_t y_stop) {
    require_f32(src7, 2, "synthesis source");
    require_f32(src5, 2, "synthesis source");
    require_f32(dst, 2, "synthesis destination");
    require_f32(g0, 1, "7-tap coefficients");
    require_f32(g1, 1, "5-tap coefficients");
    const float* s7base = f32_base(src7);
    const int64_t s7s0 = src7.stride[0], xs7 = src7.stride[1];
    const float* s5base = f32_base(src5);
    const int64_t s5s0 = src5.stride[0], xs5 = src5.stride[1];
    float* dbase = f32_base_w(dst);
    const int64_t ds0 = dst.stride[0], ds1 = dst.stride[1];
    const float* k = f32_base(g0);
    const float* m = f32_base(g1);
    for (int64_t y = y_start; y < y_stop; ++y) {
        const float* rows7[7];
        ref7_rows(s7base, s7s0, y, r, rows7);
        const float* s5[5];
        if (r >= 6 && y >= 3 && y < r - 3) {
            s5[0] = s5base + (y + 2) * s5s0;
            s5[1] = s5base + (y + 1) * s5s0;
            s5[2] = s5base + y * s5s0;
            s5[3] = s5base + (y - 1) * s5s0;
            s5[4] = s5base + (y - 2) * s5s0;
        } else {
            s5[0] = s5base + ref_idx(y + 2, r) * s5s0;
            s5[1] = s5base + ref_idx(y + 1, r) * s5s0;
            s5[2] = s5base + y * s5s0;
            s5[3] = s5base + ref_idx(y - 1, r) * s5s0;
            s5[4] = s5base + ref_idx(y - 2, r) * s5s0;
        }
        float* out = dbase + y * ds0;
        for (int64_t x = 0; x < c; ++x) {
            out[x * ds1] = (dot7(rows7[0][x * xs7], rows7[1][x * xs7], rows7[2][x * xs7],
                                 rows7[3][x * xs7], rows7[4][x * xs7], rows7[5][x * xs7],
                                 rows7[6][x * xs7], k[0], k[1], k[2], k[3], k[4], k[5], k[6])
                            + dot5(s5[0][x * xs5], s5[1][x * xs5], s5[2][x * xs5],
                                   s5[3][x * xs5], s5[4][x * xs5], m[0], m[1], m[2], m[3],
                                   m[4]));
        }
    }
}

// _colfilter_h_add0_rows: level-0 horizontal synthesis (7-tap + 5-tap).
void colfilter_h_add0_rows(const ArrayView& src7, const ArrayView& src5, ArrayView& dst,
                           const ArrayView& g0, const ArrayView& g1, int64_t c, int64_t y_start,
                           int64_t y_stop) {
    require_f32(src7, 2, "synthesis source");
    require_f32(src5, 2, "synthesis source");
    require_f32(dst, 2, "synthesis destination");
    require_f32(g0, 1, "7-tap coefficients");
    require_f32(g1, 1, "5-tap coefficients");
    const float* s7base = f32_base(src7);
    const int64_t s7s0 = src7.stride[0], xs7 = src7.stride[1];
    const float* s5base = f32_base(src5);
    const int64_t s5s0 = src5.stride[0], xs5 = src5.stride[1];
    float* dbase = f32_base_w(dst);
    const int64_t ds0 = dst.stride[0], ds1 = dst.stride[1];
    const float* g0c = f32_base(g0);
    const float* g1c = f32_base(g1);
    for (int64_t y = y_start; y < y_stop; ++y) {
        const float* r7 = s7base + y * s7s0;
        const float* r5 = s5base + y * s5s0;
        float* out = dbase + y * ds0;
        for (int64_t x = 0; x < c; ++x) {
            out[x * ds1] = conv7_x(r7, xs7, x, c, g0c) + conv5_x(r5, xs5, x, c, g1c);
        }
    }
}

// _level0_select_sparse_rows: level-0 selection over active decision rows.
void level0_select_sparse_rows(const ArrayView& src_x, const ArrayView& lo_full, bool has_lo_full,
                               const ArrayView& decisions, int64_t frame_idx, ComplexPlane out_hp,
                               bool is_packed, const ArrayView& h0, const ArrayView& h1,
                               int64_t r, int64_t c, ArrayView& lo_2row, ArrayView& hi_2row,
                               int64_t qy_start, int64_t qy_stop) {
    require_f32(src_x, 2, "selection source");
    require_f32(lo_full, 2, "selection lowpass");
    require_i32(decisions, 2, "decision plane");
    require_f32(h0, 1, "5-tap coefficients");
    require_f32(h1, 1, "7-tap coefficients");
    const int64_t hp_w = decisions.shape[1];
    const int32_t* dbase = i32_base(decisions);
    const int64_t ds0 = decisions.stride[0], ds1 = decisions.stride[1];
    const float* c0 = f32_base(h0);
    const float* c1 = f32_base(h1);
    int64_t pos = 0;
    for (int64_t qy = qy_start; qy < qy_stop; ++qy) {
        const int32_t* dec_row = dbase + qy * ds0;
        int64_t first_qx, last_qx;
        find_active_span(dec_row, ds1, hp_w, frame_idx, first_qx, last_qx);
        if (first_qx < 0) {
            continue;
        }
        int64_t x_lo, x_hi;
        if (c < 8) {
            x_lo = 0;
            x_hi = c;
        } else {
            x_lo = (first_qx < 2) ? 0 : ((2 * first_qx - 3 > 0) ? 2 * first_qx - 3 : 0);
            x_hi = (last_qx >= hp_w - 2) ? c : ((2 * last_qx + 5 < c) ? 2 * last_qx + 5 : c);
            if (first_qx < 2 && x_hi < 4) {
                x_hi = 4;
            }
            if (last_qx >= hp_w - 2 && x_lo > c - 4) {
                x_lo = c - 4;
            }
        }
        const int64_t y0 = 2 * qy;
        colfilter_v7_rows_span(src_x, hi_2row, h1, r, y0, y0 + 2, x_lo, x_hi);
        const float* hi_top = f32_base(hi_2row);
        const float* hi_bot = hi_top + hi_2row.stride[0];
        const int64_t hi_xs = hi_2row.stride[1];
        const float *lo_top, *lo_bot;
        int64_t lo_xs;
        if (has_lo_full) {
            lo_top = f32_base(lo_full) + y0 * lo_full.stride[0];
            lo_bot = lo_top + lo_full.stride[0];
            lo_xs = lo_full.stride[1];
        } else {
            colfilter_v5_rows_span(src_x, lo_2row, h0, r, y0, y0 + 2, x_lo, x_hi, y0);
            lo_top = f32_base(lo_2row);
            lo_bot = lo_top + lo_2row.stride[0];
            lo_xs = lo_2row.stride[1];
        }
        for (int64_t qx = first_qx; qx <= last_qx; ++qx) {
            if (dec_row[qx * ds1] == frame_idx) {
                store_q2c_pair0(hi_top, hi_bot, hi_xs, lo_top, lo_bot, lo_xs, out_hp,
                                is_packed ? pos : qy, is_packed ? 0 : qx, 2 * qx, c, c0, c1);
                if (is_packed) {
                    ++pos;
                }
            }
        }
    }
}

// _levelk_select_sparse_rows: level-k selection over active decision rows.
void levelk_select_sparse_rows(const ArrayView& lolo, const ArrayView& lo_full, bool has_lo_full,
                               const ArrayView& decisions, int64_t frame_idx, ComplexPlane out_hp,
                               bool is_packed, const ArrayView& fa0b, const ArrayView& fa0a,
                               const ArrayView& fa1b, const ArrayView& fa1a, const ArrayView& xe_r,
                               const ArrayView& xe_c, int64_t c_raw, ArrayView& lo_2row,
                               ArrayView& hi_2row, int64_t qy_start, int64_t qy_stop) {
    require_f32(lolo, 2, "selection source");
    require_f32(lo_full, 2, "selection lowpass");
    require_i32(decisions, 2, "decision plane");
    require_f32(fa0b, 1, "qshift coefficients");
    require_f32(fa0a, 1, "qshift coefficients");
    require_f32(fa1b, 1, "qshift coefficients");
    require_f32(fa1a, 1, "qshift coefficients");
    require_i32(xe_r, 1, "reflect table");
    require_i32(xe_c, 1, "reflect table");
    const int64_t hp_w = decisions.shape[1];
    const int32_t* dbase = i32_base(decisions);
    const int64_t ds0 = decisions.stride[0], ds1 = decisions.stride[1];
    const int32_t* xe_cc = i32_base(xe_c);
    const float* f0b = f32_base(fa0b);
    const float* f0a = f32_base(fa0a);
    const float* f1b = f32_base(fa1b);
    const float* f1a = f32_base(fa1a);
    int64_t pos = 0;
    for (int64_t qy = qy_start; qy < qy_stop; ++qy) {
        const int32_t* dec_row = dbase + qy * ds0;
        int64_t first_qx, last_qx;
        find_active_span(dec_row, ds1, hp_w, frame_idx, first_qx, last_qx);
        if (first_qx < 0) {
            continue;
        }
        int64_t x_lo, x_hi;
        if (first_qx >= 3 && last_qx < hp_w - 3) {
            const int64_t p_lo = 10 + 4 * first_qx;
            const int64_t p_hi = 10 + 4 * last_qx;
            x_lo = c_raw;
            x_hi = 0;
            for (int64_t off = -8; off < 12; ++off) {
                const int64_t v = xe_cc[p_lo + off];
                const int64_t v2 = xe_cc[p_hi + off];
                const int64_t lo_v = (v < v2) ? v : v2;
                const int64_t hi_v = (v > v2) ? v : v2;
                if (lo_v < x_lo) {
                    x_lo = lo_v;
                }
                if (hi_v + 1 > x_hi) {
                    x_hi = hi_v + 1;
                }
            }
        } else {
            x_lo = 0;
            x_hi = c_raw;
        }
        coldfilt_v_rows_span(lolo, hi_2row, fa1b, fa1a, false, xe_r, qy, qy + 1, x_lo, x_hi);
        const float* hi_top = f32_base(hi_2row);
        const float* hi_bot = hi_top + hi_2row.stride[0];
        const int64_t hi_xs = hi_2row.stride[1];
        const float *lo_top, *lo_bot;
        int64_t lo_xs;
        if (has_lo_full) {
            lo_top = f32_base(lo_full) + (2 * qy) * lo_full.stride[0];
            lo_bot = lo_top + lo_full.stride[0];
            lo_xs = lo_full.stride[1];
        } else {
            coldfilt_v_rows_span(lolo, lo_2row, fa0b, fa0a, true, xe_r, qy, qy + 1, x_lo, x_hi);
            lo_top = f32_base(lo_2row);
            lo_bot = lo_top + lo_2row.stride[0];
            lo_xs = lo_2row.stride[1];
        }
        for (int64_t qx = first_qx; qx <= last_qx; ++qx) {
            if (dec_row[qx * ds1] == frame_idx) {
                store_q2c_lvk(out_hp, is_packed ? pos : qy, is_packed ? 0 : qx,
                              hi_top, hi_bot, hi_xs, lo_top, lo_bot, lo_xs, f0b, f0a, f1b, f1a,
                              xe_cc, qx);
                if (is_packed) {
                    ++pos;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// nanobind wrappers (views extracted, then the GIL is released)
// ---------------------------------------------------------------------------

void of_dtcwt_vote_rows_py(ConstAnyCpuArray labels, ConstAnyCpuArray output, int64_t start,
                           int64_t stop) {
    const auto lv = make_array_view(labels);
    const auto ov = make_array_view(output);
    nb::gil_scoped_release release;
    vote_rows(lv, ov, start, stop);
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
    extract_u8_rows(sv, dv, h, w, is_luma, ch, lu, lr, lg, lb, lgray, y_start, y_stop);
}

bool of_dtcwt_extract_num_rows_py(ConstAnyCpuArray src, AnyCpuArray dst, int64_t h, int64_t w,
                                  bool is_u16, bool is_luma, int64_t ch) {
    const auto sv = make_array_view(src);
    auto dv = make_array_view(dst);
    nb::gil_scoped_release release;
    return extract_num_rows(sv, dv, h, w, is_u16, is_luma, ch);
}

void of_dtcwt_colfilter_v5_rows_span_py(ConstAnyCpuArray src, AnyCpuArray dst, ConstAnyCpuArray h5,
                                        int64_t r, int64_t y_start, int64_t y_stop, int64_t x_lo,
                                        int64_t x_hi, int64_t dst_y0) {
    const auto sv = make_array_view(src);
    auto dv = make_array_view(dst);
    const auto hv = make_array_view(h5);
    nb::gil_scoped_release release;
    colfilter_v5_rows_span(sv, dv, hv, r, y_start, y_stop, x_lo, x_hi, dst_y0);
}

void of_dtcwt_colfilter_v7_rows_span_py(ConstAnyCpuArray src, AnyCpuArray dst, ConstAnyCpuArray h7,
                                        int64_t r, int64_t y_start, int64_t y_stop, int64_t x_lo,
                                        int64_t x_hi) {
    const auto sv = make_array_view(src);
    auto dv = make_array_view(dst);
    const auto hv = make_array_view(h7);
    nb::gil_scoped_release release;
    colfilter_v7_rows_span(sv, dv, hv, r, y_start, y_stop, x_lo, x_hi);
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
    colfilter_v5_v7_strip(sv, lov, hiv, h5v, h7v, r, c, y_start, y_stop);
}

void of_dtcwt_colfilter_h5_rows_py(ConstAnyCpuArray src, AnyCpuArray dst, ConstAnyCpuArray h5,
                                   int64_t c, int64_t src_y0, int64_t dst_y0, int64_t n_rows) {
    const auto sv = make_array_view(src);
    auto dv = make_array_view(dst);
    const auto hv = make_array_view(h5);
    nb::gil_scoped_release release;
    colfilter_h5_rows(sv, dv, hv, c, src_y0, dst_y0, n_rows);
}

void of_dtcwt_colfilter_h_q2c_strip_local_py(ConstAnyCpuArray lo_strip, ConstAnyCpuArray hi_strip,
                                             ComplexPlaneRW hp_strip, ConstAnyCpuArray h0,
                                             ConstAnyCpuArray h1, int64_t n_pairs, int64_t c) {
    const auto lov = make_array_view(lo_strip);
    const auto hiv = make_array_view(hi_strip);
    const auto h0v = make_array_view(h0);
    const auto h1v = make_array_view(h1);
    const ComplexPlane plane = complex_plane(hp_strip);
    nb::gil_scoped_release release;
    colfilter_h_q2c_strip_local(lov, hiv, plane, h0v, h1v, n_pairs, c);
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
    coldfilt_v_rows_span(sv, dv, hav, hbv, pos_sign, xev, j_start, j_stop, x_lo, x_hi);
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
    coldfilt_v_rows(sv, dv, hav, hbv, pos_sign, xev, j_start, j_stop, c);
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
    coldfilt_h_rows(sv, dv, hav, hbv, pos_sign, xev, y_start, y_stop, groups_c);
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
    const ComplexPlane plane = complex_plane(hp_strip);
    nb::gil_scoped_release release;
    coldfilt_h_q2c_strip(lov, hiv, plane, f0bv, f0av, f1bv, f1av, xev, y_pair_start, n_pairs,
                         hp_w);
}

void of_dtcwt_sum6_strip_py(ConstAnyCpuArray abs_strip, AnyCpuArray mag, int64_t y_start) {
    const auto sv = make_array_view(abs_strip);
    auto mv = make_array_view(mag);
    nb::gil_scoped_release release;
    sum6_strip(sv, mv, y_start);
}

void of_dtcwt_max3x3_update_rows_py(ConstAnyCpuArray mag, AnyCpuArray best_act,
                                    AnyCpuArray best_idx, int64_t frame_idx, bool is_first,
                                    int64_t y_start, int64_t y_stop) {
    const auto mv = make_array_view(mag);
    auto av = make_array_view(best_act);
    auto iv = make_array_view(best_idx);
    nb::gil_scoped_release release;
    max3x3_update_rows(mv, av, iv, frame_idx, is_first, y_start, y_stop);
}

void of_dtcwt_max3x3_update_py(ConstAnyCpuArray mag, AnyCpuArray best_act, AnyCpuArray best_idx,
                               int64_t frame_idx, bool is_first) {
    const auto mv = make_array_view(mag);
    auto av = make_array_view(best_act);
    auto iv = make_array_view(best_idx);
    nb::gil_scoped_release release;
    max3x3_update(mv, av, iv, frame_idx, is_first);
}

void of_dtcwt_scan_count_decisions_py(ConstAnyCpuArray decisions, AnyCpuArray counts_row) {
    const auto dv = make_array_view(decisions);
    auto cv = make_array_view(counts_row);
    nb::gil_scoped_release release;
    scan_count_decisions(dv, cv);
}

void of_dtcwt_scatter_hp_py(ConstAnyCpuArray decisions, int64_t frame_idx, ComplexPlaneRO packed,
                            ComplexPlaneRW fused_hp) {
    const auto dv = make_array_view(decisions);
    const ComplexPlane src = complex_plane(packed);
    const ComplexPlane dst = complex_plane(fused_hp);
    nb::gil_scoped_release release;
    scatter_hp(dv, frame_idx, src, dst);
}

void of_dtcwt_acc_weighted_lp_py(AnyCpuArray lp, ConstAnyCpuArray weight, ConstAnyCpuArray src) {
    auto lv = make_array_view(lp);
    const auto wv = make_array_view(weight);
    const auto sv = make_array_view(src);
    nb::gil_scoped_release release;
    acc_weighted_lp(lv, wv, sv);
}

void of_dtcwt_c2q_pair_rows_py(ComplexPlaneRO hp, AnyCpuArray quad, int64_t c0, int64_t c1,
                               double scale, int64_t y_start, int64_t y_stop) {
    const ComplexPlane plane = complex_plane(hp);
    auto qv = make_array_view(quad);
    nb::gil_scoped_release release;
    c2q_pair_rows(plane, qv, c0, c1, scale, y_start, y_stop);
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
    colifilt_v_add(s0v, s1v, dv, f0bv, f0av, f1bv, f1av, xev, r, c);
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
    colifilt_h_add_trim(s0v, s1v, dv, f0bv, f0av, f1bv, f1av, xev, r, c, off_y, off_x, exp_r,
                        exp_c);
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
    colfilter_v_add0_rows(s7v, s5v, dv, g0v, g1v, r, c, y_start, y_stop);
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
    colfilter_h_add0_rows(s7v, s5v, dv, g0v, g1v, c, y_start, y_stop);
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
    const ComplexPlane out = complex_plane(out_hp);
    nb::gil_scoped_release release;
    level0_select_sparse_rows(sv, lv, has_lo_full, dv, frame_idx, out, is_packed, h0v, h1v, r, c,
                              lov, hiv, qy_start, qy_stop);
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
    const ComplexPlane out = complex_plane(out_hp);
    nb::gil_scoped_release release;
    levelk_select_sparse_rows(sv, lv, has_lo_full, dv, frame_idx, out, is_packed, f0bv, f0av,
                              f1bv, f1av, xev, xecv, c_raw, lov, hiv, qy_start, qy_stop);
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
}

}  // namespace openfocus