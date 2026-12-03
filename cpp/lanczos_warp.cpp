#include "lanczos_warp.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "simd_dispatch.hpp"

// Every product and sum here must round separately, as in OpenCV's scalar
// remap: this file is built with floating-point contraction off.
//
// OpenCV's warpPerspective computes source positions in blocks of 64 columns:
// each block row starts from its own first column in double precision, and a
// position is rounded to 1/32 pixel. Lanczos4 then weights an 8x8 neighbourhood
// with a float table for that phase. Inside the image, each row of 8 products is
// summed left to right and added to the total. A neighbourhood touching the
// border adds its in-image products one at a time, starting from the border value.
// This arithmetic follows OpenCV's imgwarp.cpp (3-clause BSD license); see docs/THIRD_PARTY_NOTICES.md.

namespace openfocus {
namespace {

constexpr int kInterBits = 5;
constexpr int kTabSize = 1 << kInterBits;

inline int round_to_int(double v) { return static_cast<int>(std::nearbyint(v)); }

inline int16_t saturate_short(int v) {
    return static_cast<int16_t>(std::min(std::max(v, static_cast<int>(SHRT_MIN)), static_cast<int>(SHRT_MAX)));
}

inline uint16_t saturate_u16(float v) {
    const int i = static_cast<int>(std::nearbyintf(v));
    return static_cast<uint16_t>(std::min(std::max(i, 0), 65535));
}

void block_row_positions(const double* m, int64_t x, int64_t y, int bw, int16_t* xy, uint16_t* phase) {
    const double x0 = m[0] * x + m[1] * y + m[2];
    const double y0 = m[3] * x + m[4] * y + m[5];
    const double w0 = m[6] * x + m[7] * y + m[8];
    for (int x1 = 0; x1 < bw; ++x1) {
        double w = w0 + m[6] * x1;
        w = w ? kTabSize / w : 0;
        const double fx = std::max(static_cast<double>(INT_MIN), std::min(static_cast<double>(INT_MAX), (x0 + m[0] * x1) * w));
        const double fy = std::max(static_cast<double>(INT_MIN), std::min(static_cast<double>(INT_MAX), (y0 + m[3] * x1) * w));
        const int ix = round_to_int(fx), iy = round_to_int(fy);
        xy[2 * x1] = saturate_short(ix >> kInterBits);
        xy[2 * x1 + 1] = saturate_short(iy >> kInterBits);
        phase[x1] = static_cast<uint16_t>((iy & (kTabSize - 1)) * kTabSize + (ix & (kTabSize - 1)));
    }
}

void scalar_pixel(const uint16_t* src, int64_t sstep, int64_t sw, int64_t sh, int cn,
                  int64_t sx, int64_t sy, const float* weights, uint16_t* out) {
    if (sx >= 0 && sx < sw - 7 && sy >= 0 && sy < sh - 7) {
        const uint16_t* s0 = src + sy * sstep + sx * cn;
        for (int k = 0; k < cn; ++k) {
            const float* w = weights;
            float sum = 0;
            for (int r = 0; r < 8; ++r, w += 8) {
                // Form each tap row's pointer directly: stepping past the eighth
                // row could point beyond the end of an exactly sized buffer.
                const uint16_t* s = s0 + k + r * sstep;
                sum += s[0] * w[0] + s[cn] * w[1] + s[cn * 2] * w[2] + s[cn * 3] * w[3] +
                       s[cn * 4] * w[4] + s[cn * 5] * w[5] + s[cn * 6] * w[6] + s[cn * 7] * w[7];
            }
            out[k] = saturate_u16(sum);
        }
        return;
    }
    if (sx >= sw || sx + 8 <= 0 || sy >= sh || sy + 8 <= 0) {
        for (int k = 0; k < cn; ++k) out[k] = 0;
        return;
    }
    int64_t xs[8], ys[8];
    for (int i = 0; i < 8; ++i) {
        const int64_t xi = sx + i, yi = sy + i;
        xs[i] = (xi >= 0 && xi < sw) ? xi * cn : -1;
        ys[i] = (yi >= 0 && yi < sh) ? yi : -1;
    }
    for (int k = 0; k < cn; ++k) {
        const float* w = weights;
        const float border = 0.f;
        float sum = border * 1.f;
        for (int i = 0; i < 8; ++i, w += 8) {
            if (ys[i] < 0) continue;
            const uint16_t* row = src + ys[i] * sstep + k;
            for (int j = 0; j < 8; ++j) {
                if (xs[j] >= 0) sum += (row[xs[j]] - border) * w[j];
            }
        }
        out[k] = saturate_u16(sum);
    }
}

bool packed_pixels(const ArrayView& v, int cn) {
    if (v.itemsize != 2 || v.is_float || v.is_signed) return false;
    if (v.ndim == 2) return cn == 1 && v.stride[1] == 1;
    return v.ndim == 3 && v.shape[2] == cn && v.stride[2] == 1 && v.stride[1] == cn;
}

}  // namespace

void of_lanczos4_warp_u16_rows_cpp(const ArrayView& src, const ArrayView& dst,
                                   const double* minv, const float* wtab,
                                   int64_t row_start, int64_t row_stop, bool allow_simd) {
    const int cn = src.ndim == 3 ? static_cast<int>(src.shape[2]) : 1;
    if (cn < 1 || cn > 4 || !packed_pixels(src, cn) || !packed_pixels(dst, cn)) {
        throw std::invalid_argument("lanczos4 warp: uint16 images with packed 1-4 channel pixels required");
    }
    const int64_t sh = src.shape[0], sw = src.shape[1], dh = dst.shape[0], dw = dst.shape[1];
    if (src.stride[0] < sw * cn || dst.stride[0] < dw * cn || sh < 1 || sw < 1 || dh < 1 || dw < 1) {
        throw std::invalid_argument("lanczos4 warp: invalid image geometry");
    }
    if (byte_ranges_overlap(src.data, static_cast<uint64_t>(((sh - 1) * src.stride[0] + sw * cn) * 2),
                            dst.data, static_cast<uint64_t>(((dh - 1) * dst.stride[0] + dw * cn) * 2))) {
        throw std::invalid_argument("lanczos4 warp: source and destination overlap");
    }
    row_start = std::max<int64_t>(0, row_start);
    row_stop = std::min<int64_t>(dh, row_stop);
    const auto* s = static_cast<const uint16_t*>(src.data);
    auto* d = static_cast<uint16_t*>(dst.data);
    const int64_t sstep = src.stride[0];

    // OpenCV's block geometry: 16 rows by up to 1024/16 = 64 columns.
    const int bh0 = static_cast<int>(std::min<int64_t>(16, dh));
    const int bw0 = static_cast<int>(std::min<int64_t>(1024 / bh0, dw));
    const bool simd = allow_simd && cn == 3 && simd::use_avx2();
    // Each phase's weights transposed, so one load gives a tap column's eight row weights.
    std::vector<float> wtab_t;
    if (simd) {
        wtab_t.resize(static_cast<size_t>(kTabSize) * kTabSize * 64);
        for (int p = 0; p < kTabSize * kTabSize; ++p) {
            for (int r = 0; r < 8; ++r) {
                for (int c = 0; c < 8; ++c) wtab_t[p * 64 + c * 8 + r] = wtab[p * 64 + r * 8 + c];
            }
        }
    }
    int16_t xy[2 * 1024];
    uint16_t phase[1024];
    int interior[1024];
    for (int64_t y = row_start; y < row_stop; ++y) {
        uint16_t* out_row = d + y * dst.stride[0];
        for (int64_t x = 0; x < dw; x += bw0) {
            const int bw = static_cast<int>(std::min<int64_t>(bw0, dw - x));
            if (simd) {
                simd::lanczos4_block_positions_avx2(minv, x, y, bw, xy, phase);
            } else {
                block_row_positions(minv, x, y, bw, xy, phase);
            }
            int n = 0;
            for (int x1 = 0; x1 < bw; ++x1) {
                const int64_t sx = xy[2 * x1] - 3, sy = xy[2 * x1 + 1] - 3;
                if (simd && sx >= 0 && sx < sw - 7 && sy >= 0 && sy < sh - 7) {
                    interior[n++] = x1;
                } else {
                    scalar_pixel(s, sstep, sw, sh, cn, sx, sy, wtab + static_cast<size_t>(phase[x1]) * 64,
                                 out_row + (x + x1) * cn);
                }
            }
            if (n > 0 && !simd::lanczos4_strips_c3_u16_avx2(s, sstep, xy, phase, wtab_t.data(), interior, n,
                                                            out_row + x * 3)) {
                simd::lanczos4_interior_c3_u16_avx2(s, sstep, xy, phase, wtab, interior, n, out_row + x * 3);
            }
        }
    }
}

}  // namespace openfocus
