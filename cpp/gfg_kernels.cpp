// GFG-FGF (Gradient-domain Guided Filter Fusion) CPU kernels ported from
// fusion_methods/_gfg_kernels.py. Every kernel mirrors its Numba predecessor
// bit for bit: float32 operation order, float64 running sums, edge
// replication via the same reflect loops, and the same skip/clamp decisions,
// so fusion output parity holds across the native, Numba, and pure-NumPy
// dispatch tiers. The Python module keeps allocation at its edge; this
// translation unit only reads inputs and writes caller-provided buffers.

#include "gfg_kernels.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "openfocus_ab.hpp"

// Keep multiply and add separately rounded like the Numba kernels; harmless
// where the build already passes -ffp-contract=off / /fp:precise.
#pragma STDC FP_CONTRACT OFF

namespace openfocus::gfg {
namespace {

// float32(255.0 / 65535.0), the shared u16-to-float normalization scale.
constexpr float kScaleU16 = static_cast<float>(255.0 / 65535.0);
constexpr float kInv255 = 255.0f;
constexpr float kNormEps = static_cast<float>(1e-6);
constexpr float kInv16 = 0.0625f;

// _reflect / _reflect101 from the Python module, loop for loop.
int64_t reflect(int64_t i, int64_t n) {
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

int64_t reflect101(int64_t i, int64_t n) {
    if (n <= 1) {
        return 0;
    }
    while (i < 0 || i >= n) {
        if (i < 0) {
            i = -i;
        }
        if (i >= n) {
            i = 2 * (n - 1) - i;
        }
    }
    return i;
}

void require_f32_2d(const ArrayView& v, const char* what) {
    if (v.itemsize != 4 || !v.is_float || v.ndim != 2) {
        throw std::invalid_argument(std::string(what) + " must be float32 2-D");
    }
}

void require_f32_3d(const ArrayView& v, const char* what) {
    if (v.itemsize != 4 || !v.is_float || v.ndim != 3) {
        throw std::invalid_argument(std::string(what) + " must be float32 3-D");
    }
}

void require_i32_2d(const ArrayView& v, const char* what) {
    if (v.itemsize != 4 || v.is_signed != true || v.is_float || v.ndim != 2) {
        throw std::invalid_argument(std::string(what) + " must be int32 2-D");
    }
}

// Validated raw source: uint8/uint16/float32, 2-D gray or 3/4-channel color.
// Returns the float32-normalized sample exactly like _norm_px.
template <typename T>
inline float norm_sample_typed(const ArrayView& raw, const float* lut, int64_t mode,
                               int64_t y, int64_t x, int64_t ch) {
    const int64_t off = y * raw.stride[0] + x * raw.stride[1]
            + (raw.ndim == 3 ? ch * raw.stride[2] : 0);
    const T value = static_cast<const T*>(raw.data)[static_cast<size_t>(off)];
    if (mode == 0) {
        return lut[static_cast<size_t>(static_cast<int64_t>(value))];
    }
    const float v = static_cast<float>(value);
    return mode == 1 ? (v * kScaleU16) / kInv255 : v / kInv255;
}

void validate_raw_lut(const ArrayView& raw, const ArrayView& lut, int64_t mode, int64_t ch) {
    if (raw.ndim != 2 && (raw.ndim != 3 || raw.shape[2] < 3)) {
        throw std::invalid_argument("raw source must be 2-D gray or have at least 3 channels");
    }
    if (raw.itemsize != 1 && raw.itemsize != 2 && raw.itemsize != 4) {
        throw std::invalid_argument("raw source must be uint8, uint16, or float32");
    }
    if (mode == 0) {
        if (raw.itemsize != 1) {
            throw std::invalid_argument("LUT mode 0 needs a uint8 source");
        }
        if (lut.ndim != 1 || lut.itemsize != 4 || !lut.is_float
                || lut.shape[0] < static_cast<int64_t>(1) << 8) {
            throw std::invalid_argument("LUT mode 0 needs a float32 lookup table of 256 entries");
        }
    }
    if (raw.ndim == 3 && ch >= raw.shape[2]) {
        throw std::invalid_argument("channel index outside the source");
    }
}

template <typename T>
inline float norm_sample(const ArrayView& raw, const float* lut, int64_t mode,
                         int64_t y, int64_t x, int64_t ch) {
    return norm_sample_typed<T>(raw, lut, mode, y, x, ch);
}

// Dispatch over the three accepted raw dtypes.
template <typename Fn>
void each_raw_sample(const ArrayView& raw, const float* lut, int64_t mode, int64_t y, int64_t x,
                     int64_t ch, Fn&& fn) {
    if (raw.itemsize == 1) {
        fn(norm_sample_typed<uint8_t>(raw, lut, mode, y, x, ch));
    } else if (raw.itemsize == 2) {
        fn(norm_sample_typed<uint16_t>(raw, lut, mode, y, x, ch));
    } else {
        fn(norm_sample_typed<float>(raw, lut, mode, y, x, ch));
    }
}

const float* f32_row(const ArrayView& v, int64_t y) {
    return static_cast<const float*>(v.data) + y * v.stride[0];
}

float* f32_row_w(const ArrayView& v, int64_t y) {
    return static_cast<float*>(v.data) + y * v.stride[0];
}

// _gfg_grad_pixel: the Gaussian-like four-neighborhood gradient in float32.
inline float gfg_grad_pixel(float g00, float g01, float g02, float g10, float g11, float g12,
                            float g20, float g21, float g22) {
    const float t1 = 0.0625f, t2 = 0.125f, t4 = 0.25f, half = 0.5f;
    float p = ((((g00 * t1 + g01 * t2) + g02 * t1) + g10 * t2) + g11 * t4) + g12 * t2;
    p = ((p + g20 * t1) + g21 * t2) + g22 * t1;
    return (std::fabs(g12 - p) + std::fabs(g10 - p) + std::fabs(g21 - p) + std::fabs(g01 - p)) * half;
}

// _ia_px: thresholded gradient, optionally replaced by the blurred residual.
inline float ia_px(float g, float val, float thr, bool use_blur, double csum_x, double inv) {
    if (g >= thr) {
        return g;
    }
    if (!use_blur) {
        return 0.0f;
    }
    return std::fabs(val - static_cast<float>(csum_x * inv));
}

// _gfg_ia_row: one float32 row of the gradient/focus map, written into out_row.
void gfg_ia_row(const ArrayView& gray, int64_t y, int64_t h, int64_t w, float thr, bool use_blur,
                const double* csum, double inv, float* out_row) {
    const int64_t ym = reflect(y - 1, h), yp = reflect(y + 1, h);
    const int64_t s1 = gray.stride[1];
    const float* rm = f32_row(gray, ym);
    const float* ry = f32_row(gray, y);
    const float* rp = f32_row(gray, yp);
    if (w <= 2) {
        for (int64_t x = 0; x < w; ++x) {
            const int64_t xm = reflect(x - 1, w), xp = reflect(x + 1, w);
            const float g = gfg_grad_pixel(
                rm[xm * s1], rm[x * s1], rm[xp * s1],
                ry[xm * s1], ry[x * s1], ry[xp * s1],
                rp[xm * s1], rp[x * s1], rp[xp * s1]);
            out_row[x] = ia_px(g, ry[x * s1], thr, use_blur, csum ? csum[static_cast<size_t>(x)] : 0.0, inv);
        }
        return;
    }
    const float g0 = gfg_grad_pixel(
        rm[0], rm[0], rm[s1],
        ry[0], ry[0], ry[s1],
        rp[0], rp[0], rp[s1]);
    out_row[0] = ia_px(g0, ry[0], thr, use_blur, csum ? csum[0] : 0.0, inv);
    for (int64_t x = 1; x < w - 1; ++x) {
        const float g = gfg_grad_pixel(
            rm[(x - 1) * s1], rm[x * s1], rm[(x + 1) * s1],
            ry[(x - 1) * s1], ry[x * s1], ry[(x + 1) * s1],
            rp[(x - 1) * s1], rp[x * s1], rp[(x + 1) * s1]);
        out_row[static_cast<size_t>(x)] = ia_px(g, ry[x * s1], thr, use_blur,
                                                csum ? csum[static_cast<size_t>(x)] : 0.0, inv);
    }
    const int64_t wm1 = w - 1, wm2 = w - 2;
    const float gn = gfg_grad_pixel(
        rm[wm2 * s1], rm[wm1 * s1], rm[wm1 * s1],
        ry[wm2 * s1], ry[wm1 * s1], ry[wm1 * s1],
        rp[wm2 * s1], rp[wm1 * s1], rp[wm1 * s1]);
    out_row[static_cast<size_t>(wm1)] = ia_px(gn, ry[wm1 * s1], thr, use_blur,
                                              csum ? csum[static_cast<size_t>(wm1)] : 0.0, inv);
}

// Sliding-window box mean state shared by gfg_focus_ia_rows and
// gfg_focus_ia_area4_rows (_init_blur1 / _blur1_step_row).
struct Blur1State {
    int64_t rad = 0;
    int64_t k = 1;
    int64_t w = 0;
    double inv = 1.0;
    std::vector<double> ring;  // k * w
    std::vector<double> csum;  // w
    std::vector<double> pref;  // w + k
    std::vector<int64_t> xidx; // w + 2 * rad
};

void blur1_step_row(const ArrayView& gray, int64_t sy, Blur1State& st, int64_t slot, bool replace) {
    const int64_t w = st.w, k = st.k;
    double acc = 0.0;
    st.pref[0] = 0.0;
    const float* row = f32_row(gray, sy);
    const int64_t s1 = gray.stride[1];
    for (size_t i = 0; i < st.xidx.size(); ++i) {
        acc += static_cast<double>(row[st.xidx[i] * s1]);
        st.pref[i + 1] = acc;
    }
    for (int64_t x = 0; x < w; ++x) {
        const double s = st.pref[static_cast<size_t>(x + k)] - st.pref[static_cast<size_t>(x)];
        const size_t ring_off = static_cast<size_t>(slot) * static_cast<size_t>(w) + static_cast<size_t>(x);
        st.csum[static_cast<size_t>(x)] += replace ? (s - st.ring[ring_off]) : s;
        st.ring[ring_off] = s;
    }
}

Blur1State init_blur1(const ArrayView& gray, int64_t h, int64_t w, int64_t mean_ksize,
                      int64_t y_start) {
    const int64_t rad = mean_ksize / 2;
    const int64_t k = 2 * rad + 1;
    Blur1State st;
    st.rad = rad;
    st.k = k;
    st.w = w;
    st.inv = 1.0 / static_cast<double>(k * k);
    st.ring.assign(static_cast<size_t>(k * w), 0.0);
    st.csum.assign(static_cast<size_t>(w), 0.0);
    st.pref.assign(static_cast<size_t>(w + k), 0.0);
    st.xidx.resize(static_cast<size_t>(w + 2 * rad));
    for (int64_t i = 0; i < w + 2 * rad; ++i) {
        st.xidx[static_cast<size_t>(i)] = reflect101(i - rad, w);
    }
    for (int64_t d = -rad; d <= rad; ++d) {
        blur1_step_row(gray, reflect101(y_start + d, h), st, d + rad, false);
    }
    return st;
}

// _upsample4_y_weights.
struct Up4YWeights {
    int64_t y0;
    int64_t y1;
    float wy1;
};

Up4YWeights upsample4_y_weights(int64_t y, int64_t hs) {
    const int64_t ys = y >> 2;
    const int64_t dy = y & 3;
    if (dy < 2) {
        const int64_t y0 = ys > 0 ? ys - 1 : 0;
        const float wy1 = ys > 0 ? (dy == 0 ? 0.625f : 0.875f) : 1.0f;
        return {y0, ys, wy1};
    }
    const int64_t y1 = (ys + 1 < hs) ? ys + 1 : hs - 1;
    const float wy1 = (ys + 1 < hs) ? (dy == 2 ? 0.125f : 0.375f) : 0.0f;
    return {ys, y1, wy1};
}

// _interp4_x.
inline void interp4_x(float v_l, float v_c, float v_r, bool has_left, bool has_right,
                      float* v0, float* v1, float* v2, float* v3) {
    const float c0625 = 0.625f, c0375 = 0.375f, c0875 = 0.875f, c0125 = 0.125f;
    if (has_left) {
        *v0 = v_l * c0375 + v_c * c0625;
        *v1 = v_l * c0125 + v_c * c0875;
    } else {
        *v0 = v_c;
        *v1 = v_c;
    }
    if (has_right) {
        *v2 = v_c * c0875 + v_r * c0125;
        *v3 = v_c * c0625 + v_r * c0375;
    } else {
        *v2 = v_c;
        *v3 = v_c;
    }
}

// _eval_upsample4_row into a caller-provided w-wide float32 row buffer.
void eval_upsample4_row(const ArrayView& ma, const ArrayView& mb, const ArrayView& gray,
                        int64_t hs, int64_t ws, int64_t y, float* dst_row) {
    const Up4YWeights wts = upsample4_y_weights(y, hs);
    const float wy0 = 1.0f - wts.wy1;
    const int64_t ms0 = ma.stride[0], ms1 = ma.stride[1];
    const float* ma_base = static_cast<const float*>(ma.data);
    const float* mb_base = static_cast<const float*>(mb.data);
    const float* gray_row = f32_row(gray, y);
    const int64_t gs1 = gray.stride[1];
    for (int64_t xs = 0; xs < ws; ++xs) {
        const int64_t xm = xs > 0 ? xs - 1 : 0;
        const int64_t xp = xs + 1 < ws ? xs + 1 : ws - 1;
        const float a_l = ma_base[wts.y0 * ms0 + xm * ms1] * wy0 + ma_base[wts.y1 * ms0 + xm * ms1] * wts.wy1;
        const float a_c = ma_base[wts.y0 * ms0 + xs * ms1] * wy0 + ma_base[wts.y1 * ms0 + xs * ms1] * wts.wy1;
        const float a_r = ma_base[wts.y0 * ms0 + xp * ms1] * wy0 + ma_base[wts.y1 * ms0 + xp * ms1] * wts.wy1;
        const float b_l = mb_base[wts.y0 * ms0 + xm * ms1] * wy0 + mb_base[wts.y1 * ms0 + xm * ms1] * wts.wy1;
        const float b_c = mb_base[wts.y0 * ms0 + xs * ms1] * wy0 + mb_base[wts.y1 * ms0 + xs * ms1] * wts.wy1;
        const float b_r = mb_base[wts.y0 * ms0 + xp * ms1] * wy0 + mb_base[wts.y1 * ms0 + xp * ms1] * wts.wy1;
        float a0, a1, a2, a3, b0, b1, b2, b3;
        interp4_x(a_l, a_c, a_r, xs > 0, xs + 1 < ws, &a0, &a1, &a2, &a3);
        interp4_x(b_l, b_c, b_r, xs > 0, xs + 1 < ws, &b0, &b1, &b2, &b3);
        const int64_t x0 = xs * 4;
        dst_row[static_cast<size_t>(x0)] = a0 * gray_row[x0 * gs1] + b0;
        dst_row[static_cast<size_t>(x0) + 1] = a1 * gray_row[(x0 + 1) * gs1] + b1;
        dst_row[static_cast<size_t>(x0) + 2] = a2 * gray_row[(x0 + 2) * gs1] + b2;
        dst_row[static_cast<size_t>(x0) + 3] = a3 * gray_row[(x0 + 3) * gs1] + b3;
    }
}

// _sobel_update_px.
inline void sobel_update_px(const float* r_prev, const float* r_curr, const float* r_next,
                            int64_t xm, int64_t x, int64_t xp, int64_t y,
                            const ArrayView& val, const ArrayView& sob_best, const ArrayView& idx,
                            int64_t frame_i, float eps, bool first_valid) {
    const float two = 2.0f;
    const float gx = ((r_prev[xp] - r_prev[xm]) + (r_next[xp] - r_next[xm]))
            + two * (r_curr[xp] - r_curr[xm]);
    const float gy = ((r_next[xm] + r_next[xp]) + two * r_next[x])
            - ((r_prev[xm] + r_prev[xp]) + two * r_prev[x]);
    const float s = std::fabs(gx) + std::fabs(gy);
    const float v = r_curr[x];
    const float v_cur = static_cast<const float*>(val.data)[y * val.stride[0] + x * val.stride[1]];
    const float diff = v - v_cur;
    const float best = static_cast<const float*>(sob_best.data)
            [y * sob_best.stride[0] + x * sob_best.stride[1]];
    if (first_valid || (diff > eps) || (std::fabs(diff) <= eps && s > best)) {
        static_cast<float*>(val.data)[y * val.stride[0] + x * val.stride[1]] = v;
        static_cast<float*>(sob_best.data)[y * sob_best.stride[0] + x * sob_best.stride[1]] = s;
        static_cast<int32_t*>(idx.data)[y * idx.stride[0] + x * idx.stride[1]] =
            static_cast<int32_t>(frame_i);
    }
}

// _sobel_row_decision over one row of the three float32 neighbor rows.
void sobel_row_decision(const float* r_prev, const float* r_curr, const float* r_next, int64_t y,
                        int64_t w, const ArrayView& val, const ArrayView& sob_best,
                        const ArrayView& idx, int64_t frame_i, float eps, bool first_valid) {
    if (w <= 2) {
        for (int64_t x = 0; x < w; ++x) {
            sobel_update_px(r_prev, r_curr, r_next, reflect101(x - 1, w), x, reflect101(x + 1, w),
                            y, val, sob_best, idx, frame_i, eps, first_valid);
        }
        return;
    }
    sobel_update_px(r_prev, r_curr, r_next, reflect101(-1, w), 0, 1, y, val, sob_best, idx,
                    frame_i, eps, first_valid);
    for (int64_t x = 1; x < w - 1; ++x) {
        sobel_update_px(r_prev, r_curr, r_next, x - 1, x, x + 1, y, val, sob_best, idx,
                        frame_i, eps, first_valid);
    }
    sobel_update_px(r_prev, r_curr, r_next, w - 2, w - 1, reflect101(w, w), y, val, sob_best, idx,
                    frame_i, eps, first_valid);
}

// _sample_mab_roi.
inline void sample_mab(const ArrayView& ma, const ArrayView& mb, int64_t my0, int64_t my1,
                       int64_t mx0, int64_t mx1, int64_t ys, int64_t xs, float& a, float& b) {
    if (my0 <= ys && ys < my1 && mx0 <= xs && xs < mx1) {
        const size_t off = static_cast<size_t>(ys - my0) * static_cast<size_t>(ma.stride[0])
                + static_cast<size_t>(xs - mx0) * static_cast<size_t>(ma.stride[1]);
        a = static_cast<const float*>(ma.data)[off];
        b = static_cast<const float*>(mb.data)[off];
    } else {
        a = 0.0f;
        b = 0.0f;
    }
}

}  // namespace

void extract_channel_rows(const ArrayView& raw, int64_t ch, const ArrayView& lut, int64_t mode,
                          const ArrayView& out, int64_t y0, int64_t y1) {
    validate_raw_lut(raw, lut, mode, ch);
    require_f32_2d(out, "channel extraction output");
    const int64_t w = out.shape[1];
    const float* ldata = static_cast<const float*>(lut.data);
    const int64_t os1 = out.stride[1];
    for (int64_t y = y0; y < y1; ++y) {
        float* orow = f32_row_w(out, y);
        for (int64_t x = 0; x < w; ++x) {
            float v = 0.0f;
            each_raw_sample(raw, ldata, mode, y, x, ch, [&](float s) { v = s; });
            orow[static_cast<size_t>(x) * os1] = v;
        }
    }
}

double scharr_focus_score_rows(const ArrayView& gray, int64_t y0, int64_t y1) {
    require_f32_2d(gray, "focus score input");
    const int64_t h = gray.shape[0], w = gray.shape[1];
    if (h <= 2 || w <= 2) {
        return 0.0;
    }
    const float c3 = 3.0f, c10 = 10.0f;
    double total = 0.0;
    const int64_t y_lo = std::max<int64_t>(1, y0), y_hi = std::min<int64_t>(h - 1, y1);
    const int64_t gs1 = gray.stride[1];
    for (int64_t y = y_lo; y < y_hi; ++y) {
        const float* r0 = f32_row(gray, y - 1);
        const float* r1 = f32_row(gray, y);
        const float* r2 = f32_row(gray, y + 1);
        double row_sum = 0.0;
        for (int64_t x = 1; x < w - 1; ++x) {
            const float a00 = r0[(x - 1) * gs1], a01 = r0[x * gs1], a02 = r0[(x + 1) * gs1];
            const float a10 = r1[(x - 1) * gs1], a12 = r1[(x + 1) * gs1];
            const float a20 = r2[(x - 1) * gs1], a21 = r2[x * gs1], a22 = r2[(x + 1) * gs1];
            const float gx = ((-c3 * a00 - c10 * a01) - c3 * a02) + ((c3 * a20 + c10 * a21) + c3 * a22);
            const float gy = ((-c3 * a00 + c3 * a02) + (-c10 * a10 + c10 * a12))
                    + (-c3 * a20 + c3 * a22);
            row_sum += static_cast<double>(gx * gx + gy * gy);
        }
        total += row_sum;
    }
    return total;
}

double scharr_focus_score_exact(const ArrayView& gray) {
    const int64_t h = gray.shape[0], w = gray.shape[1];
    if (h <= 2 || w <= 2) {
        return 0.0;
    }
    const double total = scharr_focus_score_rows(gray, 1, h - 1);
    return static_cast<double>(static_cast<float>(total / static_cast<double>((h - 2) * (w - 2))));
}

void gfg_gradient_exact(const ArrayView& gray, double threshold, const ArrayView& out) {
    require_f32_2d(gray, "gradient input");
    require_f32_2d(out, "gradient output");
    if (out.shape[0] != gray.shape[0] || out.shape[1] != gray.shape[1]) {
        throw std::invalid_argument("gradient output must match the input shape");
    }
    const int64_t h = gray.shape[0], w = gray.shape[1];
    const float thr = static_cast<float>(threshold);
    for (int64_t y = 0; y < h; ++y) {
        gfg_ia_row(gray, y, h, w, thr, false, nullptr, 1.0, f32_row_w(out, y));
    }
}

void gfg_focus_ia_rows(const ArrayView& gray, int64_t mean_ksize, double threshold,
                       const ArrayView& ia, int64_t y0, int64_t y1) {
    if (y0 >= y1) {
        return;
    }
    require_f32_2d(gray, "focus map input");
    require_f32_2d(ia, "focus map output");
    const int64_t h = gray.shape[0], w = gray.shape[1];
    const float thr = static_cast<float>(threshold);
    if (mean_ksize <= 1) {
        for (int64_t y = y0; y < y1; ++y) {
            gfg_ia_row(gray, y, h, w, thr, false, nullptr, 1.0, f32_row_w(ia, y));
        }
        return;
    }
    Blur1State st = init_blur1(gray, h, w, mean_ksize, y0);
    int64_t head = 0;
    for (int64_t y = y0; y < y1; ++y) {
        if (y > y0) {
            blur1_step_row(gray, reflect101(y + st.rad, h), st, head, true);
            head = (head + 1 < st.k) ? head + 1 : 0;
        }
        gfg_ia_row(gray, y, h, w, thr, true, st.csum.data(), st.inv, f32_row_w(ia, y));
    }
}

void gfg_focus_ia_area4_rows(const ArrayView& gray, int64_t mean_ksize, double threshold,
                             const ArrayView& i_sub, const ArrayView& p_sub,
                             int64_t ys0, int64_t ys1) {
    if (ys0 >= ys1) {
        return;
    }
    require_f32_2d(gray, "area4 input");
    require_f32_2d(i_sub, "area4 I_sub output");
    require_f32_2d(p_sub, "area4 p_sub output");
    const int64_t h = gray.shape[0], w = gray.shape[1];
    const int64_t ws = w / 4;
    const float thr = static_cast<float>(threshold);
    const int64_t y_start = ys0 * 4;
    const bool use_blur = mean_ksize > 1;
    std::vector<float> ia_row(static_cast<size_t>(w), 0.0f);
    std::vector<float> accI(static_cast<size_t>(ws), 0.0f), accP(static_cast<size_t>(ws), 0.0f);
    Blur1State st;
    if (use_blur) {
        st = init_blur1(gray, h, w, mean_ksize, y_start);
    }
    int64_t head = 0;
    const int64_t gs1 = gray.stride[1];
    for (int64_t ys = ys0; ys < ys1; ++ys) {
        std::fill(accI.begin(), accI.end(), 0.0f);
        std::fill(accP.begin(), accP.end(), 0.0f);
        for (int64_t dy = 0; dy < 4; ++dy) {
            const int64_t y = ys * 4 + dy;
            if (use_blur && y > y_start) {
                blur1_step_row(gray, reflect101(y + st.rad, h), st, head, true);
                head = (head + 1 < st.k) ? head + 1 : 0;
            }
            gfg_ia_row(gray, y, h, w, thr, use_blur, use_blur ? st.csum.data() : nullptr,
                       use_blur ? st.inv : 1.0, ia_row.data());
            const float* grow = f32_row(gray, y);
            const float* irow = ia_row.data();
            for (int64_t xs = 0; xs < ws; ++xs) {
                const int64_t x0 = xs * 4;
                accI[static_cast<size_t>(xs)] += ((grow[x0 * gs1] + grow[(x0 + 1) * gs1])
                        + (grow[(x0 + 2) * gs1] + grow[(x0 + 3) * gs1]));
                accP[static_cast<size_t>(xs)] += ((irow[x0] + irow[x0 + 1])
                        + (irow[x0 + 2] + irow[x0 + 3]));
            }
        }
        for (int64_t xs = 0; xs < ws; ++xs) {
            static_cast<float*>(i_sub.data)[ys * i_sub.stride[0] + xs * i_sub.stride[1]] =
                accI[static_cast<size_t>(xs)] * kInv16;
            static_cast<float*>(p_sub.data)[ys * p_sub.stride[0] + xs * p_sub.stride[1]] =
                accP[static_cast<size_t>(xs)] * kInv16;
        }
    }
}

void area4_channel_and_mask_roi(const ArrayView& raw, const ArrayView& lut, int64_t mode,
                                int64_t ch, const ArrayView& idm_map, int64_t frame_i,
                                int64_t sy0, int64_t sx0, int64_t sh, int64_t sw,
                                const ArrayView& i_sub, const ArrayView& p_sub,
                                int64_t ry0, int64_t ry1) {
    validate_raw_lut(raw, lut, mode, ch);
    require_i32_2d(idm_map, "idm map");
    require_f32_2d(i_sub, "area4 ROI I_sub output");
    require_f32_2d(p_sub, "area4 ROI p_sub output");
    const float* ldata = static_cast<const float*>(lut.data);
    const int32_t* idm = static_cast<const int32_t*>(idm_map.data);
    for (int64_t ry = ry0; ry < ry1; ++ry) {
        const int64_t y0 = (sy0 + ry) * 4;
        for (int64_t rx = 0; rx < sw; ++rx) {
            const int64_t x0 = (sx0 + rx) * 4;
            float sI = 0.0f;
            int64_t cnt = 0;
            for (int64_t dy = 0; dy < 4; ++dy) {
                const int64_t yy = y0 + dy;
                for (int64_t dx = 0; dx < 4; ++dx) {
                    const int64_t xx = x0 + dx;
                    each_raw_sample(raw, ldata, mode, yy, xx, ch, [&](float s) { sI += s; });
                    if (idm[yy * idm_map.stride[0] + xx * idm_map.stride[1]] ==
                            static_cast<int32_t>(frame_i)) {
                        ++cnt;
                    }
                }
            }
            static_cast<float*>(i_sub.data)[ry * i_sub.stride[0] + rx * i_sub.stride[1]] = sI * kInv16;
            static_cast<float*>(p_sub.data)[ry * p_sub.stride[0] + rx * p_sub.stride[1]] =
                static_cast<float>(cnt) * kInv16;
        }
    }
}

// _sub_stage1_row: the four float64 prefix sums and ring-buffer update of the
// first guided-filter stage.
void sub_stage1_row(const ArrayView& i_sub, const ArrayView& p_sub, int64_t sy,
                    const std::vector<int64_t>& xidx, int64_t k, int64_t w,
                    std::vector<double>& pI, std::vector<double>& pp,
                    std::vector<double>& pIp, std::vector<double>& pII,
                    std::vector<double>& ring4, int64_t slot, std::vector<double>& csum4,
                    bool replace) {
    double aI = 0.0, ap = 0.0, aIp = 0.0, aII = 0.0;
    pI[0] = pp[0] = pIp[0] = pII[0] = 0.0;
    const float* irow = f32_row(i_sub, sy);
    const float* prow = f32_row(p_sub, sy);
    const int64_t is1 = i_sub.stride[1], ps1 = p_sub.stride[1];
    for (size_t i = 0; i < xidx.size(); ++i) {
        const int64_t xx = xidx[i];
        const float iv = irow[xx * is1], pv = prow[xx * ps1];
        aI += static_cast<double>(iv);
        ap += static_cast<double>(pv);
        aIp += static_cast<double>(iv * pv);
        aII += static_cast<double>(iv * iv);
        pI[i + 1] = aI;
        pp[i + 1] = ap;
        pIp[i + 1] = aIp;
        pII[i + 1] = aII;
    }
    for (int64_t x = 0; x < w; ++x) {
        const double sv[4] = {
            pI[static_cast<size_t>(x + k)] - pI[static_cast<size_t>(x)],
            pp[static_cast<size_t>(x + k)] - pp[static_cast<size_t>(x)],
            pIp[static_cast<size_t>(x + k)] - pIp[static_cast<size_t>(x)],
            pII[static_cast<size_t>(x + k)] - pII[static_cast<size_t>(x)],
        };
        for (int64_t c = 0; c < 4; ++c) {
            double& ring = ring4[(static_cast<size_t>(slot) * static_cast<size_t>(w)
                                  + static_cast<size_t>(x)) * 4 + static_cast<size_t>(c)];
            const size_t csum_off = static_cast<size_t>(x) * 4 + static_cast<size_t>(c);
            csum4[csum_off] += replace ? (sv[static_cast<size_t>(c)] - ring)
                                       : sv[static_cast<size_t>(c)];
            ring = sv[static_cast<size_t>(c)];
        }
    }
}

// _sub_stage2_row_masked: the masked second-stage box sums.
void sub_stage2_row_masked(const std::vector<float>& a_buf, const std::vector<float>& b_buf,
                           int64_t aw, bool active, int64_t ry,
                           const std::vector<int64_t>& xloc, int64_t k, int64_t mw,
                           std::vector<double>& pa, std::vector<double>& pb,
                           std::vector<double>& ring2, int64_t slot,
                           std::vector<double>& csum2, bool replace) {
    if (active) {
        double aa = 0.0, ab = 0.0;
        pa[0] = pb[0] = 0.0;
        for (size_t i = 0; i < xloc.size(); ++i) {
            const int64_t lx = xloc[i];
            if (lx >= 0) {
                aa += static_cast<double>(a_buf[static_cast<size_t>(ry) * static_cast<size_t>(aw)
                                                + static_cast<size_t>(lx)]);
                ab += static_cast<double>(b_buf[static_cast<size_t>(ry) * static_cast<size_t>(aw)
                                                + static_cast<size_t>(lx)]);
            }
            pa[i + 1] = aa;
            pb[i + 1] = ab;
        }
        for (int64_t ix = 0; ix < mw; ++ix) {
            const double sa = pa[static_cast<size_t>(ix + k)] - pa[static_cast<size_t>(ix)];
            const double sb = pb[static_cast<size_t>(ix + k)] - pb[static_cast<size_t>(ix)];
            const size_t ring_off = (static_cast<size_t>(slot) * static_cast<size_t>(mw)
                                     + static_cast<size_t>(ix)) * 2;
            csum2[static_cast<size_t>(ix) * 2] += replace ? (sa - ring2[ring_off]) : sa;
            csum2[static_cast<size_t>(ix) * 2 + 1] += replace ? (sb - ring2[ring_off + 1]) : sb;
            ring2[ring_off] = sa;
            ring2[ring_off + 1] = sb;
        }
    } else {
        for (int64_t ix = 0; ix < mw; ++ix) {
            const size_t ring_off = (static_cast<size_t>(slot) * static_cast<size_t>(mw)
                                     + static_cast<size_t>(ix)) * 2;
            if (replace) {
                csum2[static_cast<size_t>(ix) * 2] -= ring2[ring_off];
                csum2[static_cast<size_t>(ix) * 2 + 1] -= ring2[ring_off + 1];
            }
            ring2[ring_off] = 0.0;
            ring2[ring_off + 1] = 0.0;
        }
    }
}

void fgf_coeffs_exact_roi(const ArrayView& i_sub, const ArrayView& p_sub,
                          int64_t full_hs, int64_t full_ws, int64_t sub_y0, int64_t sub_x0,
                          int64_t ay0, int64_t ay1, int64_t ax0, int64_t ax1,
                          int64_t my0, int64_t my1, int64_t mx0, int64_t mx1,
                          double r_sub, double eps, const ArrayView& mean_a,
                          const ArrayView& mean_b) {
    require_f32_2d(i_sub, "guided filter I_sub");
    require_f32_2d(p_sub, "guided filter p_sub");
    require_f32_2d(mean_a, "guided filter mean_a output");
    require_f32_2d(mean_b, "guided filter mean_b output");
    const int64_t rad = r_sub > 0.0 ? static_cast<int64_t>(r_sub) : 0;
    const int64_t k = 2 * rad + 1;
    const double inv = 1.0 / static_cast<double>(k * k);
    const float eps32 = static_cast<float>(eps);
    const float zero = 0.0f;
    const int64_t ah = ay1 - ay0, aw = ax1 - ax0;
    std::vector<float> a_buf(static_cast<size_t>(ah * aw), 0.0f),
            b_buf(static_cast<size_t>(ah * aw), 0.0f);
    std::vector<double> ring4(static_cast<size_t>(k * aw * 4), 0.0),
            csum4(static_cast<size_t>(aw * 4), 0.0);
    std::vector<double> pI(static_cast<size_t>(aw + k)), pp(static_cast<size_t>(aw + k)),
            pIp(static_cast<size_t>(aw + k)), pII(static_cast<size_t>(aw + k));
    std::vector<int64_t> xidx(static_cast<size_t>(aw + 2 * rad));
    for (int64_t i = 0; i < aw + 2 * rad; ++i) {
        xidx[static_cast<size_t>(i)] = reflect101(ax0 + i - rad, full_ws) - sub_x0;
    }
    int64_t head = 0;
    for (int64_t ry = 0; ry < ah; ++ry) {
        const int64_t d_lo = ry == 0 ? -rad : ry + rad;
        const int64_t d_hi = ry == 0 ? rad + 1 : ry + rad + 1;
        for (int64_t d = d_lo; d < d_hi; ++d) {
            sub_stage1_row(i_sub, p_sub, reflect101(ay0 + d, full_hs) - sub_y0, xidx, k, aw,
                           pI, pp, pIp, pII, ring4, ry == 0 ? d + rad : head, csum4, ry > 0);
        }
        if (ry > 0) {
            head = (head + 1 < k) ? head + 1 : 0;
        }
        for (int64_t x = 0; x < aw; ++x) {
            const size_t c_off = static_cast<size_t>(x) * 4;
            if (csum4[c_off + 1] == 0.0) {
                a_buf[static_cast<size_t>(ry) * static_cast<size_t>(aw) + static_cast<size_t>(x)] = zero;
                b_buf[static_cast<size_t>(ry) * static_cast<size_t>(aw) + static_cast<size_t>(x)] = zero;
            } else {
                const float mI = static_cast<float>(csum4[c_off] * inv);
                const float mp = static_cast<float>(csum4[c_off + 1] * inv);
                const float mIp = static_cast<float>(csum4[c_off + 2] * inv);
                const float mII = static_cast<float>(csum4[c_off + 3] * inv);
                const float a = (mIp - mI * mp) / ((mII - mI * mI) + eps32);
                a_buf[static_cast<size_t>(ry) * static_cast<size_t>(aw) + static_cast<size_t>(x)] = a;
                b_buf[static_cast<size_t>(ry) * static_cast<size_t>(aw) + static_cast<size_t>(x)] =
                    mp - a * mI;
            }
        }
    }

    const int64_t mh = my1 - my0, mw = mx1 - mx0;
    std::vector<double> ring2(static_cast<size_t>(k * mw * 2), 0.0),
            csum2(static_cast<size_t>(mw * 2), 0.0);
    std::vector<double> pa(static_cast<size_t>(mw + k)), pb(static_cast<size_t>(mw + k));
    std::vector<int64_t> xloc(static_cast<size_t>(mw + 2 * rad));
    for (int64_t i = 0; i < mw + 2 * rad; ++i) {
        const int64_t fx = reflect101(mx0 + i - rad, full_ws);
        xloc[static_cast<size_t>(i)] = (ax0 <= fx && fx < ax1) ? fx - ax0 : -1;
    }
    head = 0;
    for (int64_t ry_m = 0; ry_m < mh; ++ry_m) {
        const int64_t d_lo = ry_m == 0 ? -rad : ry_m + rad;
        const int64_t d_hi = ry_m == 0 ? rad + 1 : ry_m + rad + 1;
        for (int64_t d = d_lo; d < d_hi; ++d) {
            const int64_t fy = reflect101(my0 + d, full_hs);
            const bool active = ay0 <= fy && fy < ay1;
            sub_stage2_row_masked(a_buf, b_buf, aw, active, active ? fy - ay0 : 0, xloc, k, mw,
                                  pa, pb, ring2, ry_m == 0 ? d + rad : head, csum2, ry_m > 0);
        }
        if (ry_m > 0) {
            head = (head + 1 < k) ? head + 1 : 0;
        }
        for (int64_t ix = 0; ix < mw; ++ix) {
            static_cast<float*>(mean_a.data)[ry_m * mean_a.stride[0] + ix * mean_a.stride[1]] =
                static_cast<float>(csum2[static_cast<size_t>(ix) * 2] * inv);
            static_cast<float*>(mean_b.data)[ry_m * mean_b.stride[0] + ix * mean_b.stride[1]] =
                static_cast<float>(csum2[static_cast<size_t>(ix) * 2 + 1] * inv);
        }
    }
}

void fgf_apply_q(const ArrayView& mean_a, const ArrayView& i_img, const ArrayView& mean_b,
                 const ArrayView& out) {
    require_f32_2d(mean_a, "guided filter mean_a");
    require_f32_2d(i_img, "guided filter input");
    require_f32_2d(mean_b, "guided filter mean_b");
    require_f32_2d(out, "guided filter output");
    const int64_t h = i_img.shape[0], w = i_img.shape[1];
    const int64_t as1 = mean_a.stride[1], is1 = i_img.stride[1], bs1 = mean_b.stride[1],
                  os1 = out.stride[1];
    for (int64_t y = 0; y < h; ++y) {
        const float* a_row = f32_row(mean_a, y);
        const float* i_row = f32_row(i_img, y);
        const float* b_row = f32_row(mean_b, y);
        float* o_row = f32_row_w(out, y);
        for (int64_t x = 0; x < w; ++x) {
            o_row[x * os1] = a_row[x * as1] * i_row[x * is1] + b_row[x * bs1];
        }
    }
}

void fgf_upsample4_sobel_decision_rows(const ArrayView& mean_a_sub, const ArrayView& mean_b_sub,
                                       const ArrayView& gray, const ArrayView& val,
                                       const ArrayView& sob_best, const ArrayView& idx,
                                       int64_t frame_i, double tie_eps, bool first_valid,
                                       int64_t y_start, int64_t y_stop) {
    if (y_start >= y_stop) {
        return;
    }
    require_f32_2d(gray, "upsample4 gray");
    require_f32_2d(mean_a_sub, "upsample4 mean_a_sub");
    require_f32_2d(mean_b_sub, "upsample4 mean_b_sub");
    const int64_t h = gray.shape[0], w = gray.shape[1];
    const int64_t hs = mean_a_sub.shape[0], ws = mean_a_sub.shape[1];
    const float eps = static_cast<float>(tie_eps);
    // The upsampled rows span 4 * ws pixels; size the ring buffers for the
    // wider of the two so a malformed mean grid cannot overflow them.
    const size_t row_len = static_cast<size_t>(std::max<int64_t>(w, 4 * ws));
    std::vector<float> r_prev(row_len), r_curr(row_len), r_next(row_len);
    eval_upsample4_row(mean_a_sub, mean_b_sub, gray, hs, ws, reflect101(y_start - 1, h),
                       r_prev.data());
    eval_upsample4_row(mean_a_sub, mean_b_sub, gray, hs, ws, y_start, r_curr.data());
    for (int64_t y = y_start; y < y_stop; ++y) {
        eval_upsample4_row(mean_a_sub, mean_b_sub, gray, hs, ws, reflect101(y + 1, h),
                           r_next.data());
        sobel_row_decision(r_prev.data(), r_curr.data(), r_next.data(), y, w, val, sob_best, idx,
                           frame_i, eps, first_valid);
        std::swap(r_prev, r_curr);
        std::swap(r_curr, r_next);
    }
}

void gfg_sobel_decision_rows(const ArrayView& afm, const ArrayView& val, const ArrayView& sob_best,
                             const ArrayView& idx, int64_t frame_i, double tie_eps,
                             bool first_valid, int64_t y0, int64_t y1) {
    if (y0 >= y1) {
        return;
    }
    require_f32_2d(afm, "sobel decision input");
    const int64_t h = afm.shape[0], w = afm.shape[1];
    const float eps = static_cast<float>(tie_eps);
    for (int64_t y = y0; y < y1; ++y) {
        sobel_row_decision(f32_row(afm, reflect101(y - 1, h)), f32_row(afm, y),
                           f32_row(afm, reflect101(y + 1, h)), y, w, val, sob_best, idx,
                           frame_i, eps, first_valid);
    }
}

void sobel_abs_sum(const ArrayView& gx, const ArrayView& gy, const ArrayView& out) {
    require_f32_2d(gx, "sobel gx");
    require_f32_2d(gy, "sobel gy");
    require_f32_2d(out, "sobel output");
    const int64_t h = gx.shape[0], w = gx.shape[1];
    const int64_t xs1 = gx.stride[1], ys1 = gy.stride[1], os1 = out.stride[1];
    for (int64_t y = 0; y < h; ++y) {
        const float* gx_row = f32_row(gx, y);
        const float* gy_row = f32_row(gy, y);
        float* o_row = f32_row_w(out, y);
        for (int64_t x = 0; x < w; ++x) {
            o_row[x * os1] = std::fabs(gx_row[x * xs1]) + std::fabs(gy_row[x * ys1]);
        }
    }
}

void active_bboxes_i32_rows(const ArrayView& idx, int64_t num_imgs, int64_t y0, int64_t y1,
                            const ArrayView& wins, const ArrayView& ymin, const ArrayView& ymax,
                            const ArrayView& xmin, const ArrayView& xmax) {
    require_i32_2d(idx, "bbox index map");
    if (wins.ndim != 1 || wins.itemsize != 8
            || ymin.ndim != 1 || ymin.itemsize != 4 || ymax.ndim != 1 || ymax.itemsize != 4
            || xmin.ndim != 1 || xmin.itemsize != 4 || xmax.ndim != 1 || xmax.itemsize != 4) {
        throw std::invalid_argument("bbox outputs need int64 wins and int32 bounds");
    }
    const int64_t h = idx.shape[0], w = idx.shape[1];
    const int32_t* idm = static_cast<const int32_t*>(idx.data);
    int64_t* wins_p = static_cast<int64_t*>(wins.data);
    int32_t* ymin_p = static_cast<int32_t*>(ymin.data);
    int32_t* ymax_p = static_cast<int32_t*>(ymax.data);
    int32_t* xmin_p = static_cast<int32_t*>(xmin.data);
    int32_t* xmax_p = static_cast<int32_t*>(xmax.data);
    for (int64_t y = y0; y < y1; ++y) {
        for (int64_t x = 0; x < w; ++x) {
            const int64_t k = idm[y * idx.stride[0] + x * idx.stride[1]];
            if (k < 0 || k >= num_imgs) {
                throw std::invalid_argument("bbox index map value outside [0, num_imgs)");
            }
            const size_t ki = static_cast<size_t>(k);
            wins_p[ki] += 1;
            ymin_p[ki] = std::min(ymin_p[ki], static_cast<int32_t>(y));
            ymax_p[ki] = std::max(ymax_p[ki], static_cast<int32_t>(y));
            xmin_p[ki] = std::min(xmin_p[ki], static_cast<int32_t>(x));
            xmax_p[ki] = std::max(xmax_p[ki], static_cast<int32_t>(x));
        }
    }
}

// Reads the three normalized color channels of one pixel; a 2-D gray source
// replicates its single sample across c0/c1/c2 like _read_bgr_px callers do.
template <typename T, typename Fn>
void read_pixel_typed(const ArrayView& raw, const float* lut, int64_t mode, int64_t y, int64_t x,
                      Fn&& fn) {
    if (raw.ndim == 2) {
        const float v = norm_sample_typed<T>(raw, lut, mode, y, x, 0);
        fn(v, v, v);
        return;
    }
    fn(norm_sample_typed<T>(raw, lut, mode, y, x, 0),
       norm_sample_typed<T>(raw, lut, mode, y, x, 1),
       norm_sample_typed<T>(raw, lut, mode, y, x, 2));
}

template <typename Fn>
void read_pixel(const ArrayView& raw, const float* lut, int64_t mode, int64_t y, int64_t x,
                Fn&& fn) {
    if (raw.itemsize == 1) {
        read_pixel_typed<uint8_t>(raw, lut, mode, y, x, std::forward<Fn>(fn));
    } else if (raw.itemsize == 2) {
        read_pixel_typed<uint16_t>(raw, lut, mode, y, x, std::forward<Fn>(fn));
    } else {
        read_pixel_typed<float>(raw, lut, mode, y, x, std::forward<Fn>(fn));
    }
}

void upsample4_accum_roi_rows(const ArrayView& raw, const ArrayView& lut, int64_t mode,
                              int64_t ch, const ArrayView& mean_a, const ArrayView& mean_b,
                              int64_t hs, int64_t ws, int64_t my0, int64_t my1,
                              int64_t mx0, int64_t mx1, int64_t out_x0, int64_t out_x1,
                              const ArrayView& acc, const ArrayView& sum_w,
                              int64_t y_start, int64_t y_stop) {
    if (y_start >= y_stop) {
        return;
    }
    validate_raw_lut(raw, lut, mode, ch);
    require_f32_3d(acc, "GFG accumulator");
    require_f32_2d(sum_w, "GFG weight sum");
    const float zero = 0.0f;
    const float* ldata = static_cast<const float*>(lut.data);
    const int64_t xs_lo = out_x0 >> 2;
    const int64_t xs_hi = std::min(ws, (out_x1 + 3) >> 2);
    const int64_t sw_s0 = sum_w.stride[0], sw_s1 = sum_w.stride[1];
    const int64_t as0 = acc.stride[0], as1 = acc.stride[1], as2 = acc.stride[2];
    for (int64_t y = y_start; y < y_stop; ++y) {
        const Up4YWeights wts = upsample4_y_weights(y, hs);
        const float wy0 = 1.0f - wts.wy1;
        for (int64_t xs = xs_lo; xs < xs_hi; ++xs) {
            const int64_t xm = xs > 0 ? xs - 1 : 0;
            const int64_t xp = xs + 1 < ws ? xs + 1 : ws - 1;
            float a0l, b0l, a1l, b1l, a0c, b0c, a1c, b1c, a0r, b0r, a1r, b1r;
            sample_mab(mean_a, mean_b, my0, my1, mx0, mx1, wts.y0, xm, a0l, b0l);
            sample_mab(mean_a, mean_b, my0, my1, mx0, mx1, wts.y1, xm, a1l, b1l);
            sample_mab(mean_a, mean_b, my0, my1, mx0, mx1, wts.y0, xs, a0c, b0c);
            sample_mab(mean_a, mean_b, my0, my1, mx0, mx1, wts.y1, xs, a1c, b1c);
            sample_mab(mean_a, mean_b, my0, my1, mx0, mx1, wts.y0, xp, a0r, b0r);
            sample_mab(mean_a, mean_b, my0, my1, mx0, mx1, wts.y1, xp, a1r, b1r);
            const float a_l = a0l * wy0 + a1l * wts.wy1;
            const float b_l = b0l * wy0 + b1l * wts.wy1;
            const float a_c = a0c * wy0 + a1c * wts.wy1;
            const float b_c = b0c * wy0 + b1c * wts.wy1;
            const float a_r = a0r * wy0 + a1r * wts.wy1;
            const float b_r = b0r * wy0 + b1r * wts.wy1;
            if (a_l == zero && b_l == zero && a_c == zero && b_c == zero && a_r == zero
                    && b_r == zero) {
                continue;
            }
            float a0, a1, a2, a3, b0, b1, b2, b3;
            interp4_x(a_l, a_c, a_r, xs > 0, xs + 1 < ws, &a0, &a1, &a2, &a3);
            interp4_x(b_l, b_c, b_r, xs > 0, xs + 1 < ws, &b0, &b1, &b2, &b3);
            for (int64_t dx = 0; dx < 4; ++dx) {
                const int64_t x = xs * 4 + dx;
                if (x < out_x0 || x >= out_x1) {
                    continue;
                }
                const float aa = dx == 0 ? a0 : (dx == 1 ? a1 : (dx == 2 ? a2 : a3));
                const float bb = dx == 0 ? b0 : (dx == 1 ? b1 : (dx == 2 ? b2 : b3));
                if (aa == zero && bb == zero) {
                    continue;
                }
                const int64_t ch_sel = ch == 0 ? 0 : (ch == 1 ? 1 : 2);
                read_pixel(raw, ldata, mode, y, x, [&](float c0, float c1, float c2) {
                    const float g = raw.ndim == 2 ? c0
                            : (ch_sel == 0 ? c0 : (ch_sel == 1 ? c1 : c2));
                    const float wt = aa * g + bb;
                    static_cast<float*>(sum_w.data)[y * sw_s0 + x * sw_s1] += wt;
                    float* arow = static_cast<float*>(acc.data) + y * as0 + x * as1;
                    arow[0] += c0 * wt;
                    arow[as2] += c1 * wt;
                    arow[2 * as2] += c2 * wt;
                });
            }
        }
    }
}

void accumulate_gfg(const ArrayView& raw, const ArrayView& lut, int64_t mode,
                    const ArrayView& weight, const ArrayView& acc, const ArrayView& sum_w) {
    require_f32_2d(weight, "GFG weight");
    require_f32_3d(acc, "GFG accumulator");
    require_f32_2d(sum_w, "GFG weight sum");
    validate_raw_lut(raw, lut, mode, 0);
    const float* ldata = static_cast<const float*>(lut.data);
    const int64_t h = weight.shape[0], w = weight.shape[1];
    const int64_t ws0 = sum_w.stride[0], ws1 = sum_w.stride[1];
    const int64_t as0 = acc.stride[0], as1 = acc.stride[1], as2 = acc.stride[2];
    for (int64_t y = 0; y < h; ++y) {
        const float* wrow = f32_row(weight, y);
        float* srow = static_cast<float*>(sum_w.data) + y * ws0;
        float* arow_base = static_cast<float*>(acc.data) + y * as0;
        for (int64_t x = 0; x < w; ++x) {
            const float wt = wrow[x * weight.stride[1]];
            srow[x * ws1] += wt;
            float* arow = arow_base + x * as1;
            read_pixel(raw, ldata, mode, y, x, [&](float c0, float c1, float c2) {
                arow[0] += c0 * wt;
                arow[as2] += c1 * wt;
                arow[2 * as2] += c2 * wt;
            });
        }
    }
}

bool normalize_gfg_rows(const ArrayView& acc, const ArrayView& sum_w, int64_t start,
                        int64_t stop) {
    require_f32_3d(acc, "GFG accumulator");
    require_f32_2d(sum_w, "GFG weight sum");
    const int64_t w = sum_w.shape[1];
    bool has_zero = false;
    const int64_t ws0 = sum_w.stride[0], ws1 = sum_w.stride[1];
    const int64_t as0 = acc.stride[0], as1 = acc.stride[1], as2 = acc.stride[2];
    for (int64_t y = start; y < stop; ++y) {
        for (int64_t x = 0; x < w; ++x) {
            const float den = static_cast<const float*>(sum_w.data)[y * ws0 + x * ws1];
            if (den > kNormEps) {
                float* arow = static_cast<float*>(acc.data) + y * as0 + x * as1;
                arow[0] /= den;
                arow[as2] /= den;
                arow[2 * as2] /= den;
            } else {
                has_zero = true;
            }
        }
    }
    return has_zero;
}

void fill_zero_weight_rows(const ArrayView& raw, const ArrayView& lut, int64_t mode,
                           const ArrayView& idm_map, const ArrayView& sum_w, int64_t frame_i,
                           const ArrayView& acc, int64_t start, int64_t stop) {
    require_i32_2d(idm_map, "idm map");
    require_f32_2d(sum_w, "GFG weight sum");
    require_f32_3d(acc, "GFG accumulator");
    validate_raw_lut(raw, lut, mode, 0);
    const float* ldata = static_cast<const float*>(lut.data);
    const int32_t* idm = static_cast<const int32_t*>(idm_map.data);
    const int64_t w = sum_w.shape[1];
    const int64_t ws0 = sum_w.stride[0], ws1 = sum_w.stride[1];
    const int64_t as0 = acc.stride[0], as1 = acc.stride[1], as2 = acc.stride[2];
    for (int64_t y = start; y < stop; ++y) {
        for (int64_t x = 0; x < w; ++x) {
            const float den = static_cast<const float*>(sum_w.data)[y * ws0 + x * ws1];
            if (den <= kNormEps && idm[y * idm_map.stride[0] + x * idm_map.stride[1]]
                    == static_cast<int32_t>(frame_i)) {
                float* arow = static_cast<float*>(acc.data) + y * as0 + x * as1;
                read_pixel(raw, ldata, mode, y, x, [&](float c0, float c1, float c2) {
                    arow[0] = c0;
                    arow[as2] = c1;
                    arow[2 * as2] = c2;
                });
            }
        }
    }
}

void quantize_gfg_rows(const ArrayView& acc, const ArrayView& out, int64_t start, int64_t stop) {
    require_f32_3d(acc, "GFG accumulator");
    if (out.ndim != 3 || out.shape[2] < 3 || (out.itemsize != 1 && !(out.itemsize == 4 && out.is_float))) {
        throw std::invalid_argument("quantize output must be uint8 or float32 3-channel");
    }
    const int64_t w = acc.shape[1];
    const float scale = 255.0f, zero = 0.0f;
    const int64_t as0 = acc.stride[0], as1 = acc.stride[1], as2 = acc.stride[2];
    const int64_t os0 = out.stride[0], os1 = out.stride[1], os2 = out.stride[2];
    for (int64_t y = start; y < stop; ++y) {
        for (int64_t x = 0; x < w; ++x) {
            const float* arow = static_cast<const float*>(acc.data) + y * as0 + x * as1;
            float* orow = static_cast<float*>(out.data) + y * os0 + x * os1;
            for (int64_t c = 0; c < 3; ++c) {
                float v = arow[c * as2] * scale;
                if (v < zero) {
                    v = zero;
                } else if (v > scale) {
                    v = scale;
                }
                if (out.itemsize == 1) {
                    static_cast<uint8_t*>(out.data)[y * os0 + x * os1 + c * os2] =
                        static_cast<uint8_t>(v);
                } else {
                    orow[c * os2] = v;
                }
            }
        }
    }
}

}  // namespace openfocus::gfg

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
