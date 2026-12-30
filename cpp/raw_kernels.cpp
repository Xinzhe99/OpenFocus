#include "raw_kernels.hpp"
#include "thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <vector>

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("no-math-errno")
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace openfocus {
namespace {

constexpr int kSrgbLutSize = 16384;
constexpr float kSrgbLutScale = static_cast<float>(kSrgbLutSize);
constexpr float kSrgbToeLimit = 0.0031308f;
constexpr float kSrgbToeSlope = 12.92f;
constexpr float kU16Max = 65535.0f;

struct SrgbLutEntry {
    float val;
    float diff;
};

const std::vector<SrgbLutEntry>& srgb_lut() {
    static std::vector<SrgbLutEntry> table;
    static std::once_flag once;
    std::call_once(once, []() {
        table.resize(kSrgbLutSize + 1);
        std::vector<float> vals(kSrgbLutSize + 2);
        for (int i = 0; i <= kSrgbLutSize; ++i) {
            const double x = static_cast<double>(i) / static_cast<double>(kSrgbLutSize);
            const double s = (x <= 0.0031308)
                ? (12.92 * x)
                : (1.055 * std::pow(x, 1.0 / 2.4) - 0.055);
            vals[static_cast<size_t>(i)] = static_cast<float>(std::max(0.0, std::min(1.0, s)));
        }
        vals[kSrgbLutSize + 1] = 1.0f;
        for (int i = 0; i <= kSrgbLutSize; ++i) {
            const float v0 = vals[static_cast<size_t>(i)];
            const float v1 = vals[static_cast<size_t>(i + 1)];
            table[static_cast<size_t>(i)] = {v0, v1 - v0};
        }
    });
    return table;
}

inline uint16_t srgb_encode_u16(float x, const SrgbLutEntry* lut) {
    if (!(x > 0.0f)) {
        return 0;
    }
    if (x >= 1.0f) {
        return 65535;
    }
    float s;
    if (x <= kSrgbToeLimit) {
        s = kSrgbToeSlope * x;
    } else {
        const float pos = x * kSrgbLutScale;
        const int idx = static_cast<int>(pos);
        const float frac = pos - static_cast<float>(idx);
        const SrgbLutEntry& entry = lut[idx];
        s = entry.val + frac * entry.diff;
    }
    const float scaled = s * kU16Max;
    const long rounded = std::lrintf(scaled);
    return static_cast<uint16_t>(rounded < 0 ? 0 : (rounded > 65535 ? 65535 : rounded));
}

inline void validate_u16_rgb_view(const ArrayView& v, const char* name) {
    if (v.data == nullptr || v.ndim != 3 || v.shape[2] != 3 || v.itemsize != 2
            || v.is_signed || v.is_float) {
        throw std::invalid_argument(std::string(name) + " must be a 3-channel uint16 array");
    }
    if (v.shape[0] < 0 || v.shape[1] < 0) {
        throw std::invalid_argument(std::string(name) + " has invalid shape");
    }
}

inline bool is_packed_row(const ArrayView& v) {
    return v.stride[2] == 1 && v.stride[1] == 3;
}

inline uint16_t clamp_u16(float v) {
    if (!(v > 0.0f)) {
        return 0;
    }
    if (v > kU16Max) {
        return 65535;
    }
    return static_cast<uint16_t>(v);
}

}

void of_develop_linear_u16_cpp(
    const ArrayView& src,
    const ArrayView& dst,
    const float* scale_rgb,
    const float* matrix_rgb,
    int64_t y_start,
    int64_t y_stop,
    bool src_is_bgr,
    bool dst_is_bgr,
    int num_threads
) {
    validate_u16_rgb_view(src, "src");
    validate_u16_rgb_view(dst, "dst");
    if (src.shape[0] != dst.shape[0] || src.shape[1] != dst.shape[1]) {
        throw std::invalid_argument("src and dst shapes must match");
    }
    const int64_t height = src.shape[0];
    const int64_t width = src.shape[1];
    if (y_start < 0 || y_stop < y_start || y_stop > height) {
        throw std::invalid_argument("Invalid row range for of_develop_linear_u16");
    }
    if (height == 0 || width == 0 || y_start == y_stop) {
        return;
    }

    const float sr = scale_rgb[0];
    const float sg = scale_rgb[1];
    const float sb = scale_rgb[2];
    const float m00 = matrix_rgb[0], m01 = matrix_rgb[1], m02 = matrix_rgb[2];
    const float m10 = matrix_rgb[3], m11 = matrix_rgb[4], m12 = matrix_rgb[5];
    const float m20 = matrix_rgb[6], m21 = matrix_rgb[7], m22 = matrix_rgb[8];

    const auto& lut = srgb_lut();
    const SrgbLutEntry* lut_ptr = lut.data();

    const int sc_r = src_is_bgr ? 2 : 0;
    const int sc_g = 1;
    const int sc_b = src_is_bgr ? 0 : 2;
    const int dc_r = dst_is_bgr ? 2 : 0;
    const int dc_g = 1;
    const int dc_b = dst_is_bgr ? 0 : 2;

    const bool packed = is_packed_row(src) && is_packed_row(dst);
    const auto* src_base = static_cast<const uint16_t*>(src.data);
    auto* dst_base = static_cast<uint16_t*>(dst.data);
    const int64_t src_sy = src.stride[0];
    const int64_t dst_sy = dst.stride[0];
    const int64_t src_sx = src.stride[1];
    const int64_t dst_sx = dst.stride[1];
    const int64_t src_sc = src.stride[2];
    const int64_t dst_sc = dst.stride[2];

    const int64_t rows = y_stop - y_start;
    const int64_t band = std::max<int64_t>(1, std::min<int64_t>(64, (262144 + width - 1) / std::max<int64_t>(1, width)));

    openfocus::parallel_bands(
        rows,
        band,
        num_threads,
        [&](int64_t b_start, int64_t b_stop) {
            for (int64_t row_off = b_start; row_off < b_stop; ++row_off) {
                const int64_t y = y_start + row_off;
                const uint16_t* srow = src_base + y * src_sy;
                uint16_t* drow = dst_base + y * dst_sy;
                if (packed) {
                    const uint16_t* s = srow;
                    uint16_t* d = drow;
                    for (int64_t x = 0; x < width; ++x, s += 3, d += 3) {
                        const float r_lin = static_cast<float>(s[sc_r]) * sr;
                        const float g_lin = static_cast<float>(s[sc_g]) * sg;
                        const float b_lin = static_cast<float>(s[sc_b]) * sb;
                        const float r_out = m00 * r_lin + m01 * g_lin + m02 * b_lin;
                        const float g_out = m10 * r_lin + m11 * g_lin + m12 * b_lin;
                        const float b_out = m20 * r_lin + m21 * g_lin + m22 * b_lin;
                        d[dc_r] = srgb_encode_u16(r_out, lut_ptr);
                        d[dc_g] = srgb_encode_u16(g_out, lut_ptr);
                        d[dc_b] = srgb_encode_u16(b_out, lut_ptr);
                    }
                } else {
                    for (int64_t x = 0; x < width; ++x) {
                        const uint16_t* s = srow + x * src_sx;
                        uint16_t* d = drow + x * dst_sx;
                        const float r_lin = static_cast<float>(s[sc_r * src_sc]) * sr;
                        const float g_lin = static_cast<float>(s[sc_g * src_sc]) * sg;
                        const float b_lin = static_cast<float>(s[sc_b * src_sc]) * sb;
                        const float r_out = m00 * r_lin + m01 * g_lin + m02 * b_lin;
                        const float g_out = m10 * r_lin + m11 * g_lin + m12 * b_lin;
                        const float b_out = m20 * r_lin + m21 * g_lin + m22 * b_lin;
                        d[dc_r * dst_sc] = srgb_encode_u16(r_out, lut_ptr);
                        d[dc_g * dst_sc] = srgb_encode_u16(g_out, lut_ptr);
                        d[dc_b * dst_sc] = srgb_encode_u16(b_out, lut_ptr);
                    }
                }
            }
        }
    );
}

void of_lut_swap_bgr_u16_cpp(
    const ArrayView& src,
    const ArrayView& dst,
    const uint16_t* lut,
    int64_t y_start,
    int64_t y_stop,
    int num_threads
) {
    validate_u16_rgb_view(src, "src");
    validate_u16_rgb_view(dst, "dst");
    if (src.shape[0] != dst.shape[0] || src.shape[1] != dst.shape[1]) {
        throw std::invalid_argument("src and dst shapes must match");
    }
    const int64_t height = src.shape[0];
    const int64_t width = src.shape[1];
    if (y_start < 0 || y_stop < y_start || y_stop > height) {
        throw std::invalid_argument("Invalid row range for of_lut_swap_bgr_u16");
    }
    if (height == 0 || width == 0 || y_start == y_stop) {
        return;
    }

    const bool packed = is_packed_row(src) && is_packed_row(dst);
    const auto* src_base = static_cast<const uint16_t*>(src.data);
    auto* dst_base = static_cast<uint16_t*>(dst.data);
    const int64_t src_sy = src.stride[0];
    const int64_t dst_sy = dst.stride[0];
    const int64_t src_sx = src.stride[1];
    const int64_t dst_sx = dst.stride[1];
    const int64_t src_sc = src.stride[2];
    const int64_t dst_sc = dst.stride[2];

    const int64_t rows = y_stop - y_start;
    const int64_t band = std::max<int64_t>(1, std::min<int64_t>(64, (262144 + width - 1) / std::max<int64_t>(1, width)));

    openfocus::parallel_bands(
        rows,
        band,
        num_threads,
        [&](int64_t b_start, int64_t b_stop) {
            for (int64_t row_off = b_start; row_off < b_stop; ++row_off) {
                const int64_t y = y_start + row_off;
                const uint16_t* srow = src_base + y * src_sy;
                uint16_t* drow = dst_base + y * dst_sy;
                if (packed) {
                    const uint16_t* s = srow;
                    uint16_t* d = drow;
                    for (int64_t x = 0; x < width; ++x, s += 3, d += 3) {
                        const uint16_t v0 = lut[s[2]];
                        const uint16_t v1 = lut[s[1]];
                        const uint16_t v2 = lut[s[0]];
                        d[0] = v0;
                        d[1] = v1;
                        d[2] = v2;
                    }
                } else {
                    for (int64_t x = 0; x < width; ++x) {
                        const uint16_t* s = srow + x * src_sx;
                        uint16_t* d = drow + x * dst_sx;
                        const uint16_t v0 = lut[s[2 * src_sc]];
                        const uint16_t v1 = lut[s[src_sc]];
                        const uint16_t v2 = lut[s[0]];
                        d[0] = v0;
                        d[dst_sc] = v1;
                        d[2 * dst_sc] = v2;
                    }
                }
            }
        }
    );
}

void of_raw_bayer_luma_full_prepare(
        const ArrayView& vis,
        const ArrayView& chroma_half,
        const ArrayView& g_full,
        const ArrayView& lut_g0,
        const ArrayView& lut_g1,
        int rr, int rc, int g0r, int g0c, int g1r, int g1c, int br, int bc,
        double blk_r, double blk_g0, double blk_g1, double blk_b,
        double white_val, double wb_r, double wb_b, double exp_shift,
        int num_threads) {
    if (vis.ndim != 2 || vis.itemsize != 2 || vis.is_signed || vis.is_float) {
        throw std::invalid_argument("of_raw_bayer_luma_full_prepare expects uint16 vis");
    }
    if (chroma_half.ndim != 2 || chroma_half.itemsize != 2
            || !chroma_half.is_signed || chroma_half.is_float) {
        throw std::invalid_argument("of_raw_bayer_luma_full_prepare expects int16 chroma_half");
    }
    if (g_full.ndim != 2 || g_full.itemsize != 2 || g_full.is_signed || g_full.is_float) {
        throw std::invalid_argument("of_raw_bayer_luma_full_prepare expects uint16 g_full");
    }
    if (lut_g0.ndim != 1 || lut_g0.itemsize != 2 || lut_g0.is_signed || lut_g0.is_float
            || lut_g0.shape[0] < 65536) {
        throw std::invalid_argument("of_raw_bayer_luma_full_prepare expects uint16 lut_g0");
    }
    if (lut_g1.ndim != 1 || lut_g1.itemsize != 2 || lut_g1.is_signed || lut_g1.is_float
            || lut_g1.shape[0] < 65536) {
        throw std::invalid_argument("of_raw_bayer_luma_full_prepare expects uint16 lut_g1");
    }
    const int64_t h = vis.shape[0];
    const int64_t w = vis.shape[1];
    if (h == 0 || w == 0) {
        return;
    }
    if ((h & 1) != 0 || (w & 1) != 0) {
        throw std::invalid_argument("of_raw_bayer_luma_full_prepare requires even dimensions");
    }
    const int64_t gh = h / 2;
    const int64_t gw = w / 2;
    if (chroma_half.shape[0] != gh || chroma_half.shape[1] != gw) {
        throw std::invalid_argument("chroma_half shape mismatch for of_raw_bayer_luma_full_prepare");
    }
    if (g_full.shape[0] != h || g_full.shape[1] != w) {
        throw std::invalid_argument("g_full shape mismatch for of_raw_bayer_luma_full_prepare");
    }
    const auto coord_ok = [](int r, int c) { return r >= 0 && r <= 1 && c >= 0 && c <= 1; };
    if (!coord_ok(rr, rc) || !coord_ok(g0r, g0c) || !coord_ok(g1r, g1c) || !coord_ok(br, bc)) {
        throw std::invalid_argument("Bayer layout coordinates must be 0 or 1");
    }

    const float sc_r = static_cast<float>(wb_r * exp_shift / std::max(1.0, white_val - blk_r));
    const float sc_g0 = static_cast<float>(exp_shift / std::max(1.0, white_val - blk_g0));
    const float sc_g1 = static_cast<float>(exp_shift / std::max(1.0, white_val - blk_g1));
    const float sc_b = static_cast<float>(wb_b * exp_shift / std::max(1.0, white_val - blk_b));
    const float bf_r = static_cast<float>(blk_r);
    const float bf_g0 = static_cast<float>(blk_g0);
    const float bf_g1 = static_cast<float>(blk_g1);
    const float bf_b = static_cast<float>(blk_b);
    const float kR = static_cast<float>(0.299);
    const float kB = static_cast<float>(0.114);
    const float kHalf = static_cast<float>(0.5);
    const float kLumaMax = static_cast<float>(65535.0);

    const auto* vbase = static_cast<const uint16_t*>(vis.data);
    const int64_t vsy = vis.stride[0];
    const int64_t vsx = vis.stride[1];
    const auto* lut0_base = static_cast<const uint16_t*>(lut_g0.data);
    const auto* lut1_base = static_cast<const uint16_t*>(lut_g1.data);
    const int64_t lut0_stride = lut_g0.stride[0];
    const int64_t lut1_stride = lut_g1.stride[0];
    auto* chroma_base = static_cast<int16_t*>(chroma_half.data);
    const int64_t csy = chroma_half.stride[0];
    const int64_t csx = chroma_half.stride[1];
    auto* g_base = static_cast<uint16_t*>(g_full.data);
    const int64_t gsy = g_full.stride[0];
    const int64_t gsx = g_full.stride[1];

    const int64_t step_x = 2 * vsx;
    const int64_t off_r = rc * vsx;
    const int64_t off_g0 = g0c * vsx;
    const int64_t off_g1 = g1c * vsx;
    const int64_t off_b = bc * vsx;
    const int64_t row_r = rr * vsy;
    const int64_t row_g0 = g0r * vsy;
    const int64_t row_g1 = g1r * vsy;
    const int64_t row_b = br * vsy;
    const int64_t row2 = 2 * vsy;

    openfocus::parallel_bands(
        gh,
        64,
        num_threads,
        [&](int64_t y0, int64_t y1) {
            for (int64_t y = y0; y < y1; ++y) {
                const uint16_t* rrow = vbase + (row2 * y) + row_r + off_r;
                const uint16_t* g0row = vbase + (row2 * y) + row_g0 + off_g0;
                const uint16_t* g1row = vbase + (row2 * y) + row_g1 + off_g1;
                const uint16_t* brow = vbase + (row2 * y) + row_b + off_b;
                int16_t* crow = chroma_base + y * csy;
                uint16_t* gy0 = g_base + (2 * y + g0r) * gsy + g0c * gsx;
                uint16_t* gy1 = g_base + (2 * y + g1r) * gsy + g1c * gsx;
                for (int64_t x = 0; x < gw; ++x) {
                    const int64_t xoff = x * step_x;
                    const uint16_t raw_r = rrow[xoff];
                    const uint16_t raw_g0 = g0row[xoff];
                    const uint16_t raw_g1 = g1row[xoff];
                    const uint16_t raw_b = brow[xoff];

                    float r_lin = (static_cast<float>(raw_r) - bf_r) * sc_r;
                    r_lin = r_lin < 0.0f ? 0.0f : (r_lin > 1.0f ? 1.0f : r_lin);
                    float g0_lin = (static_cast<float>(raw_g0) - bf_g0) * sc_g0;
                    g0_lin = g0_lin < 0.0f ? 0.0f : (g0_lin > 1.0f ? 1.0f : g0_lin);
                    float g1_lin = (static_cast<float>(raw_g1) - bf_g1) * sc_g1;
                    g1_lin = g1_lin < 0.0f ? 0.0f : (g1_lin > 1.0f ? 1.0f : g1_lin);
                    float b_lin = (static_cast<float>(raw_b) - bf_b) * sc_b;
                    b_lin = b_lin < 0.0f ? 0.0f : (b_lin > 1.0f ? 1.0f : b_lin);

                    const float g_avg = (g0_lin + g1_lin) * kHalf;
                    const float weighted = kR * (r_lin - g_avg) + kB * (b_lin - g_avg);
                    const float chroma = weighted * kLumaMax;
                    crow[x * csx] = static_cast<int16_t>(std::nearbyintf(chroma));

                    gy0[x * 2 * gsx] = lut0_base[static_cast<int64_t>(raw_g0) * lut0_stride];
                    gy1[x * 2 * gsx] = lut1_base[static_cast<int64_t>(raw_g1) * lut1_stride];
                }
            }
        }
    );

    const int c_top = (g0r == 0 && g0c == 1) ? 0 : 1;
    const int top_col = c_top;
    const int bottom_col = 1 - c_top;
    openfocus::parallel_bands(
        gh,
        64,
        num_threads,
        [&](int64_t y0, int64_t y1) {
            for (int64_t y = y0; y < y1; ++y) {
                const int64_t yp = y > 0 ? y - 1 : 0;
                const int64_t yn = y + 1 < gh ? y + 1 : gh - 1;
                const uint16_t* g0row = g_base + (2 * y + g0r) * gsy + g0c * gsx;
                const uint16_t* g1row = g_base + (2 * y + g1r) * gsy + g1c * gsx;
                const uint16_t* g0next = g_base + (2 * yn + g0r) * gsy + g0c * gsx;
                const uint16_t* g1prev = g_base + (2 * yp + g1r) * gsy + g1c * gsx;
                uint16_t* top_row = g_base + (2 * y) * gsy + top_col * gsx;
                uint16_t* bottom_row = g_base + (2 * y + 1) * gsy + bottom_col * gsx;
                for (int64_t x = 0; x < gw; ++x) {
                    const int64_t xr0 = c_top ? (x + 1 < gw ? x + 1 : gw - 1) : (x > 0 ? x - 1 : 0);
                    const int64_t xr1 = c_top == 0 ? (x + 1 < gw ? x + 1 : gw - 1) : (x > 0 ? x - 1 : 0);
                    const uint32_t g0 = g0row[x * 2 * gsx];
                    const uint32_t g1 = g1row[x * 2 * gsx];
                    const uint32_t top_sum = g0 + g0row[xr0 * 2 * gsx] + g1
                            + g1prev[x * 2 * gsx] + 2u;
                    const uint32_t bottom_sum = g1 + g1row[xr1 * 2 * gsx] + g0
                            + g0next[x * 2 * gsx] + 2u;
                    top_row[x * 2 * gsx] = static_cast<uint16_t>(top_sum >> 2);
                    bottom_row[x * 2 * gsx] = static_cast<uint16_t>(bottom_sum >> 2);
                }
            }
        }
    );
}

void of_raw_bayer_luma_full_apply(
        const ArrayView& g_full,
        const ArrayView& chroma_full,
        const ArrayView& srgb_lut,
        const ArrayView& out,
        int num_threads) {
    if (g_full.ndim != 2 || g_full.itemsize != 2 || g_full.is_signed || g_full.is_float) {
        throw std::invalid_argument("of_raw_bayer_luma_full_apply expects uint16 g_full");
    }
    if (chroma_full.ndim != 2 || chroma_full.itemsize != 2
            || !chroma_full.is_signed || chroma_full.is_float) {
        throw std::invalid_argument("of_raw_bayer_luma_full_apply expects int16 chroma_full");
    }
    if (srgb_lut.ndim != 1 || srgb_lut.shape[0] < 65536 || srgb_lut.is_float || srgb_lut.is_signed) {
        throw std::invalid_argument("invalid lut for of_raw_bayer_luma_full_apply");
    }
    if (out.ndim != 2) {
        throw std::invalid_argument("of_raw_bayer_luma_full_apply expects 2D output");
    }
    const int64_t h = out.shape[0];
    const int64_t w = out.shape[1];
    const bool lut_u8 = srgb_lut.itemsize == 1;
    const bool lut_u16 = srgb_lut.itemsize == 2;
    const bool out_u8 = out.itemsize == 1 && !out.is_signed && !out.is_float;
    const bool out_u16 = out.itemsize == 2 && !out.is_signed && !out.is_float;
    if (!((lut_u8 && out_u8) || (lut_u16 && out_u16))) {
        throw std::invalid_argument("of_raw_bayer_luma_full_apply supports matching uint8 or uint16 lut/out");
    }
    if (g_full.shape[0] != h || g_full.shape[1] != w
            || chroma_full.shape[0] != h || chroma_full.shape[1] != w) {
        throw std::invalid_argument("shape mismatch for of_raw_bayer_luma_full_apply");
    }
    if (h == 0 || w == 0) {
        return;
    }
    const auto* g_base = static_cast<const uint16_t*>(g_full.data);
    const auto* c_base = static_cast<const int16_t*>(chroma_full.data);
    const int64_t gsy = g_full.stride[0];
    const int64_t gsx = g_full.stride[1];
    const int64_t csy = chroma_full.stride[0];
    const int64_t csx = chroma_full.stride[1];
    const int64_t lstride = srgb_lut.stride[0];
    auto* o_base = out.data;
    const int64_t osy = out.stride[0];
    const int64_t osx = out.stride[1];

    openfocus::parallel_bands(
        h,
        64,
        num_threads,
        [&](int64_t y0, int64_t y1) {
            if (out_u8) {
                const auto* lut = static_cast<const uint8_t*>(srgb_lut.data);
                auto* ob = static_cast<uint8_t*>(o_base);
                for (int64_t y = y0; y < y1; ++y) {
                    const uint16_t* grow = g_base + y * gsy;
                    const int16_t* crow = c_base + y * csy;
                    uint8_t* orow = ob + y * osy;
                    for (int64_t x = 0; x < w; ++x) {
                        int32_t v = static_cast<int32_t>(grow[x * gsx])
                                + static_cast<int32_t>(crow[x * csx]);
                        if (v < 0) {
                            v = 0;
                        } else if (v > 65535) {
                            v = 65535;
                        }
                        orow[x * osx] = lut[static_cast<int64_t>(v) * lstride];
                    }
                }
            } else {
                const auto* lut = static_cast<const uint16_t*>(srgb_lut.data);
                auto* ob = static_cast<uint16_t*>(o_base);
                for (int64_t y = y0; y < y1; ++y) {
                    const uint16_t* grow = g_base + y * gsy;
                    const int16_t* crow = c_base + y * csy;
                    uint16_t* orow = ob + y * osy;
                    for (int64_t x = 0; x < w; ++x) {
                        int32_t v = static_cast<int32_t>(grow[x * gsx])
                                + static_cast<int32_t>(crow[x * csx]);
                        if (v < 0) {
                            v = 0;
                        } else if (v > 65535) {
                            v = 65535;
                        }
                        orow[x * osx] = lut[static_cast<int64_t>(v) * lstride];
                    }
                }
            }
        }
    );
}

void of_raw_undo_linear_balance_u16_cpp(
    const uint16_t* src,
    uint16_t* dst,
    int32_t height,
    int32_t width,
    float inv_r,
    float inv_g,
    float inv_b,
    float off_r,
    float off_g,
    float off_b,
    bool swap_rb,
    int32_t num_threads
) {
    if (height < 0 || width < 0) {
        throw std::invalid_argument("Invalid dimensions for of_raw_undo_linear_balance_u16");
    }
    if (height == 0 || width == 0) {
        return;
    }
    if (src == nullptr || dst == nullptr) {
        throw std::invalid_argument("src and dst must not be null");
    }
    const int64_t cols = width;
    const int64_t band = std::max<int64_t>(
        1, std::min<int64_t>(64, (262144 + cols - 1) / std::max<int64_t>(1, cols)));
    openfocus::parallel_bands(
        height,
        band,
        num_threads,
        [&](int64_t y0, int64_t y1) {
            for (int64_t y = y0; y < y1; ++y) {
                const uint16_t* s = src + y * cols * 3;
                uint16_t* d = dst + y * cols * 3;
                for (int64_t x = 0; x < cols; ++x, s += 3, d += 3) {
                    const uint16_t r = s[0];
                    const uint16_t g = s[1];
                    const uint16_t b = s[2];
                    const uint16_t nr = (r == 0) ? 0
                        : clamp_u16(std::nearbyintf(static_cast<float>(r) * inv_r + off_r));
                    const uint16_t ng = (g == 0) ? 0
                        : clamp_u16(std::nearbyintf(static_cast<float>(g) * inv_g + off_g));
                    const uint16_t nb = (b == 0) ? 0
                        : clamp_u16(std::nearbyintf(static_cast<float>(b) * inv_b + off_b));
                    if (swap_rb) {
                        d[0] = nb;
                        d[1] = ng;
                        d[2] = nr;
                    } else {
                        d[0] = nr;
                        d[1] = ng;
                        d[2] = nb;
                    }
                }
            }
        }
    );
}

namespace {

void dng_build_axis(
    const double* coords,
    int32_t len,
    double start,
    double end,
    double origin,
    double spacing,
    int32_t pts,
    std::vector<uint8_t>& mask,
    std::vector<int32_t>& low,
    std::vector<int32_t>& high,
    std::vector<float>& frac
) {
    mask.assign(len, 0);
    low.assign(len, 0);
    high.assign(len, 0);
    frac.assign(len, 0.0f);
    const double span = end - start;
    for (int32_t i = 0; i < len; ++i) {
        const double c = coords[i];
        if (c >= start - 1e-6 && c < end - 1e-6) {
            mask[i] = 1;
        }
        double u = (c - start) / span;
        if (u < 0.0) u = 0.0;
        if (u > 1.0) u = 1.0;
        if (pts > 1) {
            double grid = (u - origin) / spacing;
            if (grid < 0.0) grid = 0.0;
            const double maxg = static_cast<double>(pts - 1);
            if (grid > maxg) grid = maxg;
            const int32_t lo = static_cast<int32_t>(std::floor(grid));
            int32_t hi = lo + 1;
            if (hi > pts - 1) hi = pts - 1;
            low[i] = lo;
            high[i] = hi;
            frac[i] = static_cast<float>(grid - static_cast<double>(lo));
        } else {
            low[i] = 0;
            high[i] = 0;
            frac[i] = 0.0f;
        }
    }
}

struct DngMapAxes {
    std::vector<uint8_t> row_mask;
    std::vector<int32_t> row_low;
    std::vector<int32_t> row_high;
    std::vector<float> row_frac;
    std::vector<uint8_t> col_mask;
    std::vector<int32_t> col_low;
    std::vector<int32_t> col_high;
    std::vector<float> col_frac;
};

}  // namespace

int32_t of_dng_apply_gain_strip_u16_cpp(
    uint16_t* strip_bgr,
    int32_t strip_h,
    int32_t width,
    int32_t channel_index,
    bool is_multiply,
    const double* row_axis,
    const double* col_axis,
    bool swap_coords,
    const float* gains_flat,
    const int32_t* gm_offsets,
    const int32_t* gm_dims,
    const double* gm_params,
    int32_t n_maps,
    int32_t num_threads
) {
    if (strip_h < 0 || width < 0 || n_maps < 0) {
        throw std::invalid_argument("Invalid dimensions for of_dng_apply_gain_strip_u16");
    }
    if (strip_h == 0 || width == 0 || n_maps == 0) {
        return 0;
    }
    if (strip_bgr == nullptr || row_axis == nullptr || col_axis == nullptr
            || gains_flat == nullptr || gm_offsets == nullptr
            || gm_dims == nullptr || gm_params == nullptr) {
        throw std::invalid_argument("null pointer passed to of_dng_apply_gain_strip_u16");
    }
    std::vector<DngMapAxes> axes(static_cast<size_t>(n_maps));
    for (int32_t k = 0; k < n_maps; ++k) {
        const int32_t* d = gm_dims + static_cast<size_t>(k) * 6;
        const double* p = gm_params + static_cast<size_t>(k) * 4;
        const int32_t top = d[0];
        const int32_t bottom = d[1];
        const int32_t left = d[2];
        const int32_t right = d[3];
        const int32_t pv = d[4];
        const int32_t ph = d[5];
        const double orig_v = p[0];
        const double space_v = p[1];
        const double orig_h = p[2];
        const double space_h = p[3];
        DngMapAxes& a = axes[static_cast<size_t>(k)];
        if (!swap_coords) {
            dng_build_axis(row_axis, strip_h, static_cast<double>(top), static_cast<double>(bottom),
                           orig_v, space_v, pv, a.row_mask, a.row_low, a.row_high, a.row_frac);
            dng_build_axis(col_axis, width, static_cast<double>(left), static_cast<double>(right),
                           orig_h, space_h, ph, a.col_mask, a.col_low, a.col_high, a.col_frac);
        } else {
            dng_build_axis(row_axis, strip_h, static_cast<double>(left), static_cast<double>(right),
                           orig_h, space_h, ph, a.row_mask, a.row_low, a.row_high, a.row_frac);
            dng_build_axis(col_axis, width, static_cast<double>(top), static_cast<double>(bottom),
                           orig_v, space_v, pv, a.col_mask, a.col_low, a.col_high, a.col_frac);
        }
    }
    const int64_t cols = width;
    const int64_t band = std::max<int64_t>(
        1, std::min<int64_t>(64, (262144 + cols - 1) / std::max<int64_t>(1, cols)));
    openfocus::parallel_bands(
        strip_h,
        band,
        num_threads,
        [&](int64_t r0, int64_t r1) {
            for (int64_t r = r0; r < r1; ++r) {
                for (int64_t c = 0; c < cols; ++c) {
                    float gain = is_multiply ? 1.0f : 0.0f;
                    int32_t cnt = 0;
                    for (int32_t k = 0; k < n_maps; ++k) {
                        const DngMapAxes& a = axes[static_cast<size_t>(k)];
                        const int32_t y0 = swap_coords ? a.col_low[static_cast<size_t>(c)]
                                                       : a.row_low[static_cast<size_t>(r)];
                        const int32_t y1 = swap_coords ? a.col_high[static_cast<size_t>(c)]
                                                       : a.row_high[static_cast<size_t>(r)];
                        const float fy = swap_coords ? a.col_frac[static_cast<size_t>(c)]
                                                     : a.row_frac[static_cast<size_t>(r)];
                        const uint8_t my = swap_coords ? a.col_mask[static_cast<size_t>(c)]
                                                       : a.row_mask[static_cast<size_t>(r)];
                        const int32_t x0 = swap_coords ? a.row_low[static_cast<size_t>(r)]
                                                       : a.col_low[static_cast<size_t>(c)];
                        const int32_t x1 = swap_coords ? a.row_high[static_cast<size_t>(r)]
                                                       : a.col_high[static_cast<size_t>(c)];
                        const float fx = swap_coords ? a.row_frac[static_cast<size_t>(r)]
                                                     : a.col_frac[static_cast<size_t>(c)];
                        const uint8_t mx = swap_coords ? a.row_mask[static_cast<size_t>(r)]
                                                       : a.col_mask[static_cast<size_t>(c)];
                        if (!(my && mx)) {
                            continue;
                        }
                        const float* g = gains_flat + static_cast<size_t>(gm_offsets[k]);
                        const int32_t ph = gm_dims[static_cast<size_t>(k) * 6 + 5];
                        const float w0y = 1.0f - fy;
                        const float w0x = 1.0f - fx;
                        const float v0 = g[static_cast<size_t>(y0) * ph + x0] * w0y
                                       + g[static_cast<size_t>(y1) * ph + x0] * fy;
                        const float v1 = g[static_cast<size_t>(y0) * ph + x1] * w0y
                                       + g[static_cast<size_t>(y1) * ph + x1] * fy;
                        const float val = v0 * w0x + v1 * fx;
                        if (is_multiply) {
                            gain = gain * val;
                        } else {
                            gain += val;
                            ++cnt;
                        }
                    }
                    if (!is_multiply) {
                        gain = (cnt > 0) ? (gain / static_cast<float>(cnt)) : 1.0f;
                    }
                    const int64_t idx = (r * cols + c) * 3 + channel_index;
                    const float scaled = std::nearbyintf(static_cast<float>(strip_bgr[idx]) * gain);
                    strip_bgr[idx] = clamp_u16(scaled);
                }
            }
        }
    );
    return 0;
}

}
