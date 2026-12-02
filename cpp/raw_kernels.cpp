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
    if (x <= 0.0f) {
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

}  // namespace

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

}  // namespace openfocus
