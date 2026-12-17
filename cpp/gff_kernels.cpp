// Guided Filter fusion CPU kernels ported from fusion_methods/_gff_kernels.py.
// Every kernel mirrors its reference predecessor bit for bit: float32
// operation order, float64 prefix/ring sums, the same reflect loops (plain
// reflect for the cv2.blur-parity box filter, reflect101 for the guided
// filter), and the same zero-skip/clamp decisions, so fusion output parity
// holds across the native and reference dispatch tiers. The Python module
// keeps allocation at its edge; this translation unit only reads inputs and
// writes caller-provided buffers.

#include "gff_kernels.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "openfocus_ab.hpp"

// Keep multiply and add separately rounded like the reference kernels;
// harmless where the build already passes -ffp-contract=off / /fp:strict.
#pragma STDC FP_CONTRACT OFF

namespace openfocus::gff {
namespace {

// float32(255.0 / 65535.0) and 255.0, the shared normalization constants.
constexpr float kScaleU16 = static_cast<float>(255.0 / 65535.0);
constexpr float kInv255 = 255.0f;
constexpr float kReconEps = static_cast<float>(1e-6);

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
    if (v.itemsize != 4 || !v.is_float || v.ndim != 3 || v.shape[2] < 3) {
        throw std::invalid_argument(std::string(what) + " must be float32 3-channel");
    }
}

// Validated raw source: uint8/uint16/float32/float64, 2-D gray or 3+ channel
// color. Returns the float32-normalized sample exactly like _norm_px.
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

void validate_raw_lut(const ArrayView& raw, const ArrayView& lut, int64_t mode) {
    if (raw.ndim != 2 && (raw.ndim != 3 || raw.shape[2] < 3)) {
        throw std::invalid_argument("raw source must be 2-D gray or have at least 3 channels");
    }
    if (raw.itemsize != 1 && raw.itemsize != 2 && raw.itemsize != 4 && raw.itemsize != 8) {
        throw std::invalid_argument("raw source must be uint8, uint16, float32, or float64");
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
}

// Dispatch over the four accepted raw dtypes.
template <typename Fn>
inline void each_raw_sample(const ArrayView& raw, const float* lut, int64_t mode, int64_t y,
                            int64_t x, int64_t ch, Fn&& fn) {
    if (raw.itemsize == 1) {
        fn(norm_sample_typed<uint8_t>(raw, lut, mode, y, x, ch));
    } else if (raw.itemsize == 2) {
        fn(norm_sample_typed<uint16_t>(raw, lut, mode, y, x, ch));
    } else if (raw.itemsize == 4) {
        fn(norm_sample_typed<float>(raw, lut, mode, y, x, ch));
    } else {
        fn(norm_sample_typed<double>(raw, lut, mode, y, x, ch));
    }
}

// int32 or uint16 winner map, the two dtypes gff.py produces.
void require_idx_2d(const ArrayView& v, const char* what) {
    const bool known = (v.itemsize == 2 && !v.is_signed)
            || (v.itemsize == 4 && v.is_signed && !v.is_float);
    if (v.ndim != 2 || !known) {
        throw std::invalid_argument(std::string(what) + " must be uint16 or int32 2-D");
    }
}

const float* f32_row(const ArrayView& v, int64_t y) {
    return static_cast<const float*>(v.data) + y * v.stride[0];
}

float* f32_row_w(const ArrayView& v, int64_t y) {
    return static_cast<float*>(v.data) + y * v.stride[0];
}

}  // namespace

// ---------------------------------------------------------------------------
// sum_to_f32_rows / prep_bgr_roi_rows: normalized raw ingestion.
// ---------------------------------------------------------------------------

void sum_to_f32_rows(const ArrayView& raw, const ArrayView& lut, int64_t mode,
                     const ArrayView& out, int64_t y0, int64_t y1) {
    validate_raw_lut(raw, lut, mode);
    require_f32_2d(out, "normalized row sum output");
    const int64_t w = out.shape[1];
    const float* ldata = static_cast<const float*>(lut.data);
    const bool two_d = raw.ndim == 2;
    const int64_t os0 = out.stride[0], os1 = out.stride[1];
    for (int64_t y = y0; y < y1; ++y) {
        float* orow = static_cast<float*>(out.data) + y * os0;
        for (int64_t x = 0; x < w; ++x) {
            if (two_d) {
                float v = 0.0f;
                each_raw_sample(raw, ldata, mode, y, x, 0, [&](float s) { v = s; });
                orow[static_cast<size_t>(x) * static_cast<size_t>(os1)] = (v + v) + v;
            } else {
                float b = 0.0f, g = 0.0f, r = 0.0f;
                each_raw_sample(raw, ldata, mode, y, x, 0, [&](float s) { b = s; });
                each_raw_sample(raw, ldata, mode, y, x, 1, [&](float s) { g = s; });
                each_raw_sample(raw, ldata, mode, y, x, 2, [&](float s) { r = s; });
                orow[static_cast<size_t>(x) * static_cast<size_t>(os1)] = (b + g) + r;
            }
        }
    }
}

void prep_bgr_roi_rows(const ArrayView& raw, const ArrayView& lut, int64_t mode,
                       const ArrayView& out, int64_t roi_y0, int64_t roi_x0,
                       int64_t ry0, int64_t ry1) {
    validate_raw_lut(raw, lut, mode);
    require_f32_3d(out, "BGR ROI output");
    const int64_t rw = out.shape[1];
    const float* ldata = static_cast<const float*>(lut.data);
    const bool two_d = raw.ndim == 2;
    const int64_t os0 = out.stride[0], os1 = out.stride[1], os2 = out.stride[2];
    for (int64_t ry = ry0; ry < ry1; ++ry) {
        const int64_t sy = roi_y0 + ry;
        float* orow = static_cast<float*>(out.data) + ry * os0;
        for (int64_t rx = 0; rx < rw; ++rx) {
            if (two_d) {
                float v = 0.0f;
                each_raw_sample(raw, ldata, mode, sy, roi_x0 + rx, 0, [&](float s) { v = s; });
                orow[static_cast<size_t>(rx) * static_cast<size_t>(os1)] = v;
                orow[static_cast<size_t>(rx) * static_cast<size_t>(os1) + os2] = v;
                orow[static_cast<size_t>(rx) * static_cast<size_t>(os1) + 2 * os2] = v;
            } else {
                for (int64_t c = 0; c < 3; ++c) {
                    float v = 0.0f;
                    each_raw_sample(raw, ldata, mode, sy, roi_x0 + rx, c, [&](float s) { v = s; });
                    orow[static_cast<size_t>(rx) * static_cast<size_t>(os1)
                         + static_cast<size_t>(c) * static_cast<size_t>(os2)] = v;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// argmax_update_rows: strict-``>`` winner update, first-frame ties preserved.
// ---------------------------------------------------------------------------

namespace {

template <typename TIdx>
void argmax_update_typed(const ArrayView& sal, const ArrayView& best, const ArrayView& idx,
                         int64_t k, int64_t start, int64_t stop) {
    const int64_t w = sal.shape[1];
    const int64_t ss1 = sal.stride[1], bs1 = best.stride[1];
    const int64_t is0 = idx.stride[0], is1 = idx.stride[1];
    TIdx* idata = static_cast<TIdx*>(idx.data);
    for (int64_t y = start; y < stop; ++y) {
        const float* srow = f32_row(sal, y);
        float* brow = f32_row_w(best, y);
        TIdx* irow = idata + y * is0;
        for (int64_t x = 0; x < w; ++x) {
            const float val = srow[static_cast<size_t>(x) * static_cast<size_t>(ss1)];
            if (val > brow[static_cast<size_t>(x) * static_cast<size_t>(bs1)]) {
                brow[static_cast<size_t>(x) * static_cast<size_t>(bs1)] = val;
                irow[static_cast<size_t>(x) * static_cast<size_t>(is1)] = static_cast<TIdx>(k);
            }
        }
    }
}

}  // namespace

void argmax_update_rows(const ArrayView& sal, const ArrayView& best, const ArrayView& idx,
                        int64_t k, int64_t start, int64_t stop) {
    require_f32_2d(sal, "argmax saliency");
    require_f32_2d(best, "argmax best saliency");
    require_idx_2d(idx, "argmax winner map");
    if (idx.itemsize == 2) {
        argmax_update_typed<uint16_t>(sal, best, idx, k, start, stop);
    } else {
        argmax_update_typed<int32_t>(sal, best, idx, k, start, stop);
    }
}

// ---------------------------------------------------------------------------
// box3_exact_region_roi_rows: exact cv2.blur(..., BORDER_REFLECT) over an
// ROI row band, via float64 prefix and ring sums.
// ---------------------------------------------------------------------------

namespace {

void box3_step_row_roi(const ArrayView& img_roi, int64_t sy_local,
                       const std::vector<int64_t>& xidx_local, int64_t k, int64_t rw,
                       std::vector<double>& p0, std::vector<double>& p1, std::vector<double>& p2,
                       std::vector<double>& ring, int64_t slot, std::vector<double>& csum,
                       bool replace) {
    double a0 = 0.0, a1 = 0.0, a2 = 0.0;
    p0[0] = p1[0] = p2[0] = 0.0;
    const float* row = static_cast<const float*>(img_roi.data) + sy_local * img_roi.stride[0];
    const int64_t s1 = img_roi.stride[1], s2 = img_roi.stride[2];
    for (size_t i = 0; i < xidx_local.size(); ++i) {
        const int64_t xx = xidx_local[i];
        a0 += static_cast<double>(row[static_cast<size_t>(xx) * static_cast<size_t>(s1)]);
        a1 += static_cast<double>(row[static_cast<size_t>(xx) * static_cast<size_t>(s1) + s2]);
        a2 += static_cast<double>(row[static_cast<size_t>(xx) * static_cast<size_t>(s1) + 2 * s2]);
        p0[i + 1] = a0;
        p1[i + 1] = a1;
        p2[i + 1] = a2;
    }
    for (int64_t ix = 0; ix < rw; ++ix) {
        const double sv[3] = {
            p0[static_cast<size_t>(ix + k)] - p0[static_cast<size_t>(ix)],
            p1[static_cast<size_t>(ix + k)] - p1[static_cast<size_t>(ix)],
            p2[static_cast<size_t>(ix + k)] - p2[static_cast<size_t>(ix)],
        };
        for (int64_t c = 0; c < 3; ++c) {
            const size_t ring_off = (static_cast<size_t>(slot) * static_cast<size_t>(rw)
                                     + static_cast<size_t>(ix)) * 3 + static_cast<size_t>(c);
            const size_t csum_off = static_cast<size_t>(ix) * 3 + static_cast<size_t>(c);
            csum[csum_off] += replace ? (sv[static_cast<size_t>(c)] - ring[ring_off])
                                       : sv[static_cast<size_t>(c)];
            ring[ring_off] = sv[static_cast<size_t>(c)];
        }
    }
}

}  // namespace

void box3_exact_region_roi_rows(const ArrayView& img_roi, int64_t full_h, int64_t full_w,
                                int64_t roi_y0, int64_t roi_x0, int64_t rad, int64_t y0,
                                int64_t x0, int64_t rw, const ArrayView& out,
                                int64_t ry_start, int64_t ry_stop) {
    if (ry_start >= ry_stop) {
        return;
    }
    require_f32_3d(img_roi, "box3 ROI input");
    require_f32_3d(out, "box3 output");
    if (rad <= 0) {
        const int64_t is0 = img_roi.stride[0], is1 = img_roi.stride[1], is2 = img_roi.stride[2];
        const int64_t os0 = out.stride[0], os1 = out.stride[1], os2 = out.stride[2];
        for (int64_t ry = ry_start; ry < ry_stop; ++ry) {
            const int64_t sy = y0 + ry - roi_y0;
            const float* irow = static_cast<const float*>(img_roi.data) + sy * is0;
            float* orow = static_cast<float*>(out.data) + ry * os0;
            for (int64_t rx = 0; rx < rw; ++rx) {
                const int64_t sx = x0 + rx - roi_x0;
                for (int64_t c = 0; c < 3; ++c) {
                    orow[static_cast<size_t>(rx) * static_cast<size_t>(os1)
                         + static_cast<size_t>(c) * static_cast<size_t>(os2)]
                        = irow[static_cast<size_t>(sx) * static_cast<size_t>(is1)
                               + static_cast<size_t>(c) * static_cast<size_t>(is2)];
                }
            }
        }
        return;
    }
    const int64_t k = 2 * rad + 1;
    const double inv = 1.0 / static_cast<double>(k * k);
    std::vector<double> ring(static_cast<size_t>(k * rw * 3), 0.0),
            csum(static_cast<size_t>(rw * 3), 0.0);
    std::vector<double> p0(static_cast<size_t>(rw + k)), p1(static_cast<size_t>(rw + k)),
            p2(static_cast<size_t>(rw + k));
    std::vector<int64_t> xidx_local(static_cast<size_t>(rw + 2 * rad));
    for (int64_t i = 0; i < rw + 2 * rad; ++i) {
        xidx_local[static_cast<size_t>(i)] = reflect(x0 + i - rad, full_w) - roi_x0;
    }
    const int64_t os0 = out.stride[0], os1 = out.stride[1], os2 = out.stride[2];
    int64_t head = 0;
    for (int64_t ry = ry_start; ry < ry_stop; ++ry) {
        if (ry == ry_start) {
            for (int64_t d = -rad; d <= rad; ++d) {
                box3_step_row_roi(img_roi, reflect(y0 + ry_start + d, full_h) - roi_y0,
                                  xidx_local, k, rw, p0, p1, p2, ring, d + rad, csum, false);
            }
        } else {
            box3_step_row_roi(img_roi, reflect(y0 + ry + rad, full_h) - roi_y0,
                              xidx_local, k, rw, p0, p1, p2, ring, head, csum, true);
            head = (head + 1 < k) ? head + 1 : 0;
        }
        float* orow = static_cast<float*>(out.data) + ry * os0;
        for (int64_t ix = 0; ix < rw; ++ix) {
            for (int64_t c = 0; c < 3; ++c) {
                orow[static_cast<size_t>(ix) * static_cast<size_t>(os1)
                     + static_cast<size_t>(c) * static_cast<size_t>(os2)]
                    = static_cast<float>(csum[static_cast<size_t>(ix) * 3
                                              + static_cast<size_t>(c)] * inv);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// gf_stage1_roi_rows: exact Stage-1 guided-filter (a, b) coefficients.
// ---------------------------------------------------------------------------

namespace {

template <typename TIdx>
void gf_stage1_row_roi(const ArrayView& gray_roi, const ArrayView& idx, int64_t frame_k,
                       int64_t sy_global, int64_t roi_y0, int64_t roi_x0,
                       const std::vector<int64_t>& xidx_global, int64_t k, int64_t aw,
                       std::vector<double>& pI, std::vector<double>& pp,
                       std::vector<double>& pIp, std::vector<double>& pII,
                       std::vector<double>& ring4, int64_t slot, std::vector<double>& csum4,
                       bool replace) {
    double aI = 0.0, ap = 0.0, aIp = 0.0, aII = 0.0;
    pI[0] = pp[0] = pIp[0] = pII[0] = 0.0;
    const int64_t sy_local = sy_global - roi_y0;
    const float* row = f32_row(gray_roi, sy_local);
    const int64_t gs1 = gray_roi.stride[1];
    const TIdx* idata = static_cast<const TIdx*>(idx.data);
    const int64_t is0 = idx.stride[0], is1 = idx.stride[1];
    for (size_t i = 0; i < xidx_global.size(); ++i) {
        const int64_t gx = xidx_global[i];
        const float iv = row[static_cast<size_t>(gx - roi_x0) * static_cast<size_t>(gs1)];
        aI += static_cast<double>(iv);
        aII += static_cast<double>(iv * iv);
        if (static_cast<int64_t>(idata[static_cast<size_t>(sy_global) * static_cast<size_t>(is0)
                                       + static_cast<size_t>(gx) * static_cast<size_t>(is1)])
                == frame_k) {
            ap += 1.0;
            aIp += static_cast<double>(iv);
        }
        pI[i + 1] = aI;
        pp[i + 1] = ap;
        pIp[i + 1] = aIp;
        pII[i + 1] = aII;
    }
    for (int64_t ix = 0; ix < aw; ++ix) {
        const double sv[4] = {
            pI[static_cast<size_t>(ix + k)] - pI[static_cast<size_t>(ix)],
            pp[static_cast<size_t>(ix + k)] - pp[static_cast<size_t>(ix)],
            pIp[static_cast<size_t>(ix + k)] - pIp[static_cast<size_t>(ix)],
            pII[static_cast<size_t>(ix + k)] - pII[static_cast<size_t>(ix)],
        };
        for (int64_t c = 0; c < 4; ++c) {
            const size_t ring_off = (static_cast<size_t>(slot) * static_cast<size_t>(aw)
                                     + static_cast<size_t>(ix)) * 4 + static_cast<size_t>(c);
            const size_t csum_off = static_cast<size_t>(ix) * 4 + static_cast<size_t>(c);
            csum4[csum_off] += replace ? (sv[static_cast<size_t>(c)] - ring4[ring_off])
                                       : sv[static_cast<size_t>(c)];
            ring4[ring_off] = sv[static_cast<size_t>(c)];
        }
    }
}

void gf_stage1_emit_ab(const std::vector<double>& csum4, double inv, float eps32, int64_t aw,
                       const ArrayView& a_buf, const ArrayView& b_buf, int64_t row_out) {
    const float zero = 0.0f;
    const int64_t as1 = a_buf.stride[1], bs1 = b_buf.stride[1];
    float* arow = f32_row_w(a_buf, row_out);
    float* brow = f32_row_w(b_buf, row_out);
    for (int64_t ix = 0; ix < aw; ++ix) {
        const size_t off = static_cast<size_t>(ix) * 4;
        if (csum4[off + 1] == 0.0) {
            arow[static_cast<size_t>(ix) * static_cast<size_t>(as1)] = zero;
            brow[static_cast<size_t>(ix) * static_cast<size_t>(bs1)] = zero;
        } else {
            const float mI = static_cast<float>(csum4[off] * inv);
            const float mp = static_cast<float>(csum4[off + 1] * inv);
            const float mIp = static_cast<float>(csum4[off + 2] * inv);
            const float mII = static_cast<float>(csum4[off + 3] * inv);
            const float a = (mIp - mI * mp) / ((mII - mI * mI) + eps32);
            arow[static_cast<size_t>(ix) * static_cast<size_t>(as1)] = a;
            brow[static_cast<size_t>(ix) * static_cast<size_t>(bs1)] = mp - a * mI;
        }
    }
}

}  // namespace

void gf_stage1_roi_rows(const ArrayView& gray_roi, const ArrayView& idx, int64_t frame_k,
                        int64_t rad, double eps, int64_t full_h, int64_t full_w, int64_t roi_y0,
                        int64_t roi_x0, int64_t ay0, int64_t ax0, int64_t aw,
                        const ArrayView& a_buf, const ArrayView& b_buf,
                        int64_t ry_start, int64_t ry_stop) {
    if (ry_start >= ry_stop) {
        return;
    }
    require_f32_2d(gray_roi, "Stage-1 gray ROI");
    require_idx_2d(idx, "Stage-1 winner map");
    require_f32_2d(a_buf, "Stage-1 a_buf");
    require_f32_2d(b_buf, "Stage-1 b_buf");
    const int64_t k = 2 * rad + 1;
    const double inv = 1.0 / static_cast<double>(k * k);
    const float eps32 = static_cast<float>(eps);
    std::vector<double> ring4(static_cast<size_t>(k * aw * 4), 0.0),
            csum4(static_cast<size_t>(aw * 4), 0.0);
    std::vector<double> pI(static_cast<size_t>(aw + k)), pp(static_cast<size_t>(aw + k)),
            pIp(static_cast<size_t>(aw + k)), pII(static_cast<size_t>(aw + k));
    std::vector<int64_t> xidx_global(static_cast<size_t>(aw + 2 * rad));
    for (int64_t i = 0; i < aw + 2 * rad; ++i) {
        xidx_global[static_cast<size_t>(i)] = reflect101(ax0 + i - rad, full_w);
    }
    int64_t head = 0;
    for (int64_t ry = ry_start; ry < ry_stop; ++ry) {
        if (ry == ry_start) {
            for (int64_t d = -rad; d <= rad; ++d) {
                const int64_t sy_global = reflect101(ay0 + ry_start + d, full_h);
                if (idx.itemsize == 2) {
                    gf_stage1_row_roi<uint16_t>(gray_roi, idx, frame_k, sy_global, roi_y0,
                                                roi_x0, xidx_global, k, aw,
                                                pI, pp, pIp, pII, ring4, d + rad, csum4, false);
                } else {
                    gf_stage1_row_roi<int32_t>(gray_roi, idx, frame_k, sy_global, roi_y0,
                                               roi_x0, xidx_global, k, aw,
                                               pI, pp, pIp, pII, ring4, d + rad, csum4, false);
                }
            }
        } else {
            const int64_t sy_global = reflect101(ay0 + ry + rad, full_h);
            if (idx.itemsize == 2) {
                gf_stage1_row_roi<uint16_t>(gray_roi, idx, frame_k, sy_global, roi_y0, roi_x0,
                                            xidx_global, k, aw,
                                            pI, pp, pIp, pII, ring4, head, csum4, true);
            } else {
                gf_stage1_row_roi<int32_t>(gray_roi, idx, frame_k, sy_global, roi_y0, roi_x0,
                                           xidx_global, k, aw,
                                           pI, pp, pIp, pII, ring4, head, csum4, true);
            }
            head = (head + 1 < k) ? head + 1 : 0;
        }
        gf_stage1_emit_ab(csum4, inv, eps32, aw, a_buf, b_buf, ry);
    }
}

// ---------------------------------------------------------------------------
// gf_stage2_roi_rows: exact Stage-2 guided-filter weight q.
// ---------------------------------------------------------------------------

namespace {

void gf_stage2_row(const ArrayView& a_buf, const ArrayView& b_buf, bool active_row, int64_t ry,
                   const std::vector<int64_t>& xloc, int64_t k, int64_t qw,
                   std::vector<double>& pa, std::vector<double>& pb, std::vector<double>& ring2,
                   int64_t slot, std::vector<double>& csum2, bool replace) {
    if (active_row) {
        double aa = 0.0, ab = 0.0;
        pa[0] = pb[0] = 0.0;
        const int64_t as0 = a_buf.stride[0], as1 = a_buf.stride[1];
        const int64_t bs0 = b_buf.stride[0], bs1 = b_buf.stride[1];
        for (size_t i = 0; i < xloc.size(); ++i) {
            const int64_t lx = xloc[i];
            if (lx >= 0) {
                aa += static_cast<double>(static_cast<const float*>(a_buf.data)
                                          [static_cast<size_t>(ry) * static_cast<size_t>(as0)
                                           + static_cast<size_t>(lx) * static_cast<size_t>(as1)]);
                ab += static_cast<double>(static_cast<const float*>(b_buf.data)
                                          [static_cast<size_t>(ry) * static_cast<size_t>(bs0)
                                           + static_cast<size_t>(lx) * static_cast<size_t>(bs1)]);
            }
            pa[i + 1] = aa;
            pb[i + 1] = ab;
        }
        for (int64_t ix = 0; ix < qw; ++ix) {
            const double sa = pa[static_cast<size_t>(ix + k)] - pa[static_cast<size_t>(ix)];
            const double sb = pb[static_cast<size_t>(ix + k)] - pb[static_cast<size_t>(ix)];
            for (int64_t c = 0; c < 2; ++c) {
                const size_t ring_off = (static_cast<size_t>(slot) * static_cast<size_t>(qw)
                                         + static_cast<size_t>(ix)) * 2 + static_cast<size_t>(c);
                const size_t csum_off = static_cast<size_t>(ix) * 2 + static_cast<size_t>(c);
                const double s = c == 0 ? sa : sb;
                csum2[csum_off] += replace ? (s - ring2[ring_off]) : s;
                ring2[ring_off] = s;
            }
        }
    } else {
        for (int64_t ix = 0; ix < qw; ++ix) {
            for (int64_t c = 0; c < 2; ++c) {
                const size_t ring_off = (static_cast<size_t>(slot) * static_cast<size_t>(qw)
                                         + static_cast<size_t>(ix)) * 2 + static_cast<size_t>(c);
                if (replace) {
                    csum2[static_cast<size_t>(ix) * 2 + static_cast<size_t>(c)] -= ring2[ring_off];
                }
                ring2[ring_off] = 0.0;
            }
        }
    }
}

}  // namespace

void gf_stage2_roi_rows(const ArrayView& gray_roi, const ArrayView& a_buf, const ArrayView& b_buf,
                        int64_t rad, int64_t full_h, int64_t full_w, int64_t roi_y0,
                        int64_t roi_x0, int64_t ay0, int64_t ay1, int64_t ax0, int64_t ax1,
                        int64_t qy0, int64_t qx0, int64_t qw, const ArrayView& q_out,
                        int64_t ry_start, int64_t ry_stop) {
    if (ry_start >= ry_stop) {
        return;
    }
    require_f32_2d(gray_roi, "Stage-2 gray ROI");
    require_f32_2d(a_buf, "Stage-2 a_buf");
    require_f32_2d(b_buf, "Stage-2 b_buf");
    require_f32_2d(q_out, "Stage-2 q output");
    const int64_t k = 2 * rad + 1;
    const double inv = 1.0 / static_cast<double>(k * k);
    std::vector<double> ring2(static_cast<size_t>(k * qw * 2), 0.0),
            csum2(static_cast<size_t>(qw * 2), 0.0);
    std::vector<double> pa(static_cast<size_t>(qw + k)), pb(static_cast<size_t>(qw + k));
    std::vector<int64_t> xloc(static_cast<size_t>(qw + 2 * rad));
    for (int64_t i = 0; i < qw + 2 * rad; ++i) {
        const int64_t fx = reflect101(qx0 + i - rad, full_w);
        xloc[static_cast<size_t>(i)] = (ax0 <= fx && fx < ax1) ? fx - ax0 : -1;
    }
    const int64_t gx_off = qx0 - roi_x0;
    const int64_t gs0 = gray_roi.stride[0], gs1 = gray_roi.stride[1];
    const int64_t qs0 = q_out.stride[0], qs1 = q_out.stride[1];
    int64_t head = 0;
    for (int64_t ry_q = ry_start; ry_q < ry_stop; ++ry_q) {
        if (ry_q == ry_start) {
            for (int64_t d = -rad; d <= rad; ++d) {
                const int64_t fy = reflect101(qy0 + ry_start + d, full_h);
                const bool active = ay0 <= fy && fy < ay1;
                gf_stage2_row(a_buf, b_buf, active, active ? fy - ay0 : 0, xloc, k, qw,
                              pa, pb, ring2, d + rad, csum2, false);
            }
        } else {
            const int64_t fy = reflect101(qy0 + ry_q + rad, full_h);
            const bool active = ay0 <= fy && fy < ay1;
            gf_stage2_row(a_buf, b_buf, active, active ? fy - ay0 : 0, xloc, k, qw,
                          pa, pb, ring2, head, csum2, true);
            head = (head + 1 < k) ? head + 1 : 0;
        }
        const int64_t gy_local = qy0 + ry_q - roi_y0;
        const float* grow = static_cast<const float*>(gray_roi.data) + gy_local * gs0;
        float* qrow = static_cast<float*>(q_out.data) + ry_q * qs0;
        for (int64_t ix = 0; ix < qw; ++ix) {
            const float mean_a = static_cast<float>(csum2[static_cast<size_t>(ix) * 2] * inv);
            const float mean_b = static_cast<float>(csum2[static_cast<size_t>(ix) * 2 + 1] * inv);
            qrow[static_cast<size_t>(ix) * static_cast<size_t>(qs1)]
                = mean_a * grow[static_cast<size_t>(gx_off + ix) * static_cast<size_t>(gs1)]
                + mean_b;
        }
    }
}

// ---------------------------------------------------------------------------
// accumulate_frame_region_roi_rows: base and detail weighted contributions.
// ---------------------------------------------------------------------------

void accumulate_frame_region_roi_rows(const ArrayView& bgr_roi, int64_t roi_y0, int64_t roi_x0,
                                      const ArrayView& base_patch, int64_t base_y0,
                                      int64_t base_x0, const ArrayView& wb, int64_t by0,
                                      int64_t by1, int64_t bx0, int64_t bx1, const ArrayView& wd,
                                      int64_t dy0, int64_t dy1, int64_t dx0, int64_t dx1,
                                      const ArrayView& bn, const ArrayView& bd,
                                      const ArrayView& dn, const ArrayView& dd,
                                      int64_t y_start, int64_t y_stop) {
    require_f32_3d(bgr_roi, "accumulate BGR ROI");
    require_f32_3d(base_patch, "accumulate base patch");
    require_f32_2d(wb, "accumulate base weight");
    require_f32_2d(wd, "accumulate detail weight");
    require_f32_3d(bn, "accumulate base numerator");
    require_f32_3d(dn, "accumulate detail numerator");
    require_f32_2d(bd, "accumulate base denominator");
    require_f32_2d(dd, "accumulate detail denominator");
    const float zero = 0.0f;
    const int64_t ws0 = wb.stride[0], ws1 = wb.stride[1];
    const int64_t ds0 = wd.stride[0], ds1 = wd.stride[1];
    const int64_t ps0 = base_patch.stride[0], ps1 = base_patch.stride[1],
                  ps2 = base_patch.stride[2];
    const int64_t rs0 = bgr_roi.stride[0], rs1 = bgr_roi.stride[1], rs2 = bgr_roi.stride[2];
    const int64_t bn_s0 = bn.stride[0], bn_s1 = bn.stride[1], bn_s2 = bn.stride[2];
    const int64_t bd_s0 = bd.stride[0], bd_s1 = bd.stride[1];
    const int64_t dn_s0 = dn.stride[0], dn_s1 = dn.stride[1], dn_s2 = dn.stride[2];
    const int64_t dd_s0 = dd.stride[0], dd_s1 = dd.stride[1];
    for (int64_t y = std::max(by0, y_start); y < std::min(by1, y_stop); ++y) {
        const int64_t wy = y - by0, py = y - base_y0;
        const float* wrow = static_cast<const float*>(wb.data) + wy * ws0;
        const float* prow = static_cast<const float*>(base_patch.data) + py * ps0;
        float* drow = static_cast<float*>(bd.data) + y * bd_s0;
        float* nrow = static_cast<float*>(bn.data) + y * bn_s0;
        for (int64_t x = bx0; x < bx1; ++x) {
            const float w = wrow[static_cast<size_t>(x - bx0) * static_cast<size_t>(ws1)];
            if (w != zero) {
                const int64_t px = x - base_x0;
                drow[static_cast<size_t>(x) * static_cast<size_t>(bd_s1)] += w;
                for (int64_t c = 0; c < 3; ++c) {
                    nrow[static_cast<size_t>(x) * static_cast<size_t>(bn_s1)
                         + static_cast<size_t>(c) * static_cast<size_t>(bn_s2)]
                        += prow[static_cast<size_t>(px) * static_cast<size_t>(ps1)
                                + static_cast<size_t>(c) * static_cast<size_t>(ps2)] * w;
                }
            }
        }
    }
    for (int64_t y = std::max(dy0, y_start); y < std::min(dy1, y_stop); ++y) {
        const int64_t wy = y - dy0, py = y - base_y0, ry = y - roi_y0;
        const float* wrow = static_cast<const float*>(wd.data) + wy * ds0;
        const float* prow = static_cast<const float*>(base_patch.data) + py * ps0;
        const float* rrow = static_cast<const float*>(bgr_roi.data) + ry * rs0;
        float* drow = static_cast<float*>(dd.data) + y * dd_s0;
        float* nrow = static_cast<float*>(dn.data) + y * dn_s0;
        for (int64_t x = dx0; x < dx1; ++x) {
            const float w = wrow[static_cast<size_t>(x - dx0) * static_cast<size_t>(ds1)];
            if (w != zero) {
                const int64_t px = x - base_x0, rx = x - roi_x0;
                drow[static_cast<size_t>(x) * static_cast<size_t>(dd_s1)] += w;
                for (int64_t c = 0; c < 3; ++c) {
                    nrow[static_cast<size_t>(x) * static_cast<size_t>(dn_s1)
                         + static_cast<size_t>(c) * static_cast<size_t>(dn_s2)]
                        += (rrow[static_cast<size_t>(rx) * static_cast<size_t>(rs1)
                                 + static_cast<size_t>(c) * static_cast<size_t>(rs2)]
                            - prow[static_cast<size_t>(px) * static_cast<size_t>(ps1)
                                   + static_cast<size_t>(c) * static_cast<size_t>(ps2)]) * w;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// reconstruct_rows: normalize and clamp into uint8 or float32 output.
// ---------------------------------------------------------------------------

void reconstruct_rows(const ArrayView& bn, const ArrayView& bd, const ArrayView& dn,
                      const ArrayView& dd, const ArrayView& out, int64_t start,
                      int64_t stop) {
    require_f32_3d(bn, "reconstruct base numerator");
    require_f32_2d(bd, "reconstruct base denominator");
    require_f32_3d(dn, "reconstruct detail numerator");
    require_f32_2d(dd, "reconstruct detail denominator");
    if (out.ndim != 3 || out.shape[2] < 3
            || (out.itemsize != 1 && !(out.itemsize == 4 && out.is_float))) {
        throw std::invalid_argument("reconstruct output must be uint8 or float32 3-channel");
    }
    const int64_t width = out.shape[1];
    const float eps = kReconEps, scale = 255.0f, zero = 0.0f;
    const int64_t ns0 = bn.stride[0], ns1 = bn.stride[1], ns2 = bn.stride[2];
    const int64_t ds0 = bd.stride[0], ds1 = bd.stride[1];
    const int64_t ms0 = dn.stride[0], ms1 = dn.stride[1], ms2 = dn.stride[2];
    const int64_t es0 = dd.stride[0], es1 = dd.stride[1];
    const int64_t os0 = out.stride[0], os1 = out.stride[1], os2 = out.stride[2];
    const bool u8 = out.itemsize == 1;
    for (int64_t y = start; y < stop; ++y) {
        const float* nrow = static_cast<const float*>(bn.data) + y * ns0;
        const float* drow = static_cast<const float*>(bd.data) + y * ds0;
        const float* mrow = static_cast<const float*>(dn.data) + y * ms0;
        const float* erow = static_cast<const float*>(dd.data) + y * es0;
        float* orow = static_cast<float*>(out.data) + y * os0;
        uint8_t* urow = u8 ? static_cast<uint8_t*>(out.data) + y * os0 : nullptr;
        for (int64_t x = 0; x < width; ++x) {
            const float bden_val = drow[static_cast<size_t>(x) * static_cast<size_t>(ds1)];
            const float bden = bden_val > eps ? bden_val : eps;
            const float dden_val = erow[static_cast<size_t>(x) * static_cast<size_t>(es1)];
            const float dden = dden_val > eps ? dden_val : eps;
            const size_t n_off = static_cast<size_t>(x) * static_cast<size_t>(ns1);
            const size_t m_off = static_cast<size_t>(x) * static_cast<size_t>(ms1);
            const size_t o_off = static_cast<size_t>(x) * static_cast<size_t>(os1);
            for (int64_t c = 0; c < 3; ++c) {
                float val = ((nrow[n_off + static_cast<size_t>(c) * static_cast<size_t>(ns2)] / bden)
                             + (mrow[m_off + static_cast<size_t>(c) * static_cast<size_t>(ms2)] / dden))
                        * scale;
                if (val < zero) {
                    val = zero;
                } else if (val > scale) {
                    val = scale;
                }
                if (u8) {
                    urow[o_off + static_cast<size_t>(c) * static_cast<size_t>(os2)]
                        = static_cast<uint8_t>(val);
                } else {
                    orow[o_off + static_cast<size_t>(c) * static_cast<size_t>(os2)] = val;
                }
            }
        }
    }
}

}  // namespace openfocus::gff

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