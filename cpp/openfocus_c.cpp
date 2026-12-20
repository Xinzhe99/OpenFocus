#include "openfocus_c.hpp"
#include "async_pipeline.hpp"
#include "lanczos_warp.hpp"
#include "simd_dispatch.hpp"
#include "thread_pool.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <functional>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("no-math-errno")
#endif

namespace openfocus {
namespace {

constexpr float kD0 = 0.125f;
constexpr float kD1 = 0.375f;
constexpr float kE0 = 0.019027505f;
constexpr float kE1 = 0.318410337f;
constexpr float kE2 = 0.559359729f;
constexpr float kE3 = 0.103202470f;
constexpr float kPointOne = 0.1f;
constexpr float kWScale = 21845.0f;
constexpr float kF65535 = 65535.0f;
constexpr float kInv257 = static_cast<float>(1.0 / 257.0);
constexpr float kInv65535 = static_cast<float>(1.0 / 65535.0);
constexpr float kSoftEps = 1e-4f;

constexpr float kEvenWeights[5] = {kE0, kE1, kE2, kE3, 0.0f};
constexpr float kOddWeights[5] = {0.0f, kE3, kE2, kE1, kE0};

inline int64_t clamp_idx(int64_t v, int64_t hi) {
    return v < 0 ? 0 : (v > hi ? hi : v);
}

inline bool pyr_soft_tie(uint16_t score, uint16_t prev, int noise_floor) noexcept {
    if (noise_floor <= 0) {
        return false;
    }
    const uint32_t nf = static_cast<uint32_t>(noise_floor);
    const uint32_t s = static_cast<uint32_t>(score);
    const uint32_t p = static_cast<uint32_t>(prev);
    return p <= nf && s <= nf && s * 3u >= p * 2u && p * 3u >= s * 2u;
}

inline float read_raw_scaled(const ArrayView& v, int64_t y, int64_t x, int64_t c, float factor) {
    const int64_t off = y * v.stride[0] + x * v.stride[1] + (v.ndim == 3 ? c * v.stride[2] : 0);
    if (v.itemsize == 1) {
        return static_cast<float>(static_cast<const uint8_t*>(v.data)[off]) * factor;
    }
    if (v.itemsize == 2) {
        return static_cast<float>(static_cast<const uint16_t*>(v.data)[off]) * factor;
    }
    if (v.itemsize == 4) {
        if (v.is_float) {
            return static_cast<const float*>(v.data)[off] * factor;
        }
        if (v.is_signed) {
            return static_cast<float>(static_cast<const int32_t*>(v.data)[off]) * factor;
        }
        return static_cast<float>(static_cast<const uint32_t*>(v.data)[off]) * factor;
    }
    return static_cast<float>(static_cast<const double*>(v.data)[off]) * factor;
}

inline float read_f32(const ArrayView& v, int64_t y, int64_t x, int64_t c) {
    const int64_t off = y * v.stride[0] + x * v.stride[1] + c * v.stride[2];
    return static_cast<const float*>(v.data)[off];
}

inline void write_f32(const ArrayView& v, int64_t y, int64_t x, int64_t c, float val) {
    const int64_t off = y * v.stride[0] + x * v.stride[1] + c * v.stride[2];
    static_cast<float*>(v.data)[off] = val;
}

template <bool ScaledRaw>
void down_horizontal_impl(
    const ArrayView& source,
    const ArrayView& scratch,
    int64_t origin,
    int64_t rows,
    float factor
) {
    const int64_t width = source.shape[1];
    const int64_t channels = (source.ndim == 2) ? 1 : source.shape[2];
    const int64_t out_w = scratch.shape[1];
    const int64_t ix_stop = (width >= 3) ? std::min(out_w, (width - 1) / 2) : 0;

    auto read_s = [&](int64_t y, int64_t x, int64_t c) -> float {
        if constexpr (ScaledRaw) {
            return read_raw_scaled(source, y, x, c, factor);
        } else {
            return read_f32(source, y, x, c);
        }
    };

    const bool fast_src_3c = (channels == 3 && ix_stop > 1 && source.ndim == 3
                              && source.stride[2] == 1 && source.stride[1] == 3
                              && scratch.stride[2] == 1 && scratch.stride[1] == 3);
    const uint64_t src_row_bytes = static_cast<uint64_t>(width) * 3u * static_cast<uint64_t>(source.itemsize);
    const uint64_t dst_row_bytes = static_cast<uint64_t>(out_w) * 3u * sizeof(float);

    for (int64_t row = 0; row < rows; ++row) {
        const int64_t y = row + origin;
        float* h_row = static_cast<float*>(scratch.data) + row * scratch.stride[0];

        if (fast_src_3c) {
            const int64_t sx0 = 0;
            const int64_t sx1 = std::min(width - 1, int64_t{0});
            const int64_t sx2 = std::min(width - 1, int64_t{1});
            const int64_t sx3 = std::min(width - 1, int64_t{2});
            for (int64_t c = 0; c < 3; ++c) {
                float v = read_s(y, sx0, c) * kD0;
                v += read_s(y, sx1, c) * kD1;
                v += read_s(y, sx2, c) * kD1;
                h_row[c] = v + read_s(y, sx3, c) * kD0;
            }
            if constexpr (!ScaledRaw) {
                const float* sr = static_cast<const float*>(source.data) + y * source.stride[0];
                if (simd::use_simd() && ix_stop >= 4 && !byte_ranges_overlap(h_row, dst_row_bytes, sr, src_row_bytes)) {
                    simd::pyr_down_horiz_f32_3c_row_avx2(sr, h_row, ix_stop, kD0, kD1);
                } else {
                    for (int64_t x = 1; x < ix_stop; ++x) {
                        const float* p = sr + (2 * x - 1) * 3;
                        float* dst = h_row + x * 3;
                        for (int64_t c = 0; c < 3; ++c) {
                            float v = p[c] * kD0;
                            v += p[3 + c] * kD1;
                            v += p[6 + c] * kD1;
                            dst[c] = v + p[9 + c] * kD0;
                        }
                    }
                }
            } else if (source.itemsize == 1) {
                const uint8_t* sr = static_cast<const uint8_t*>(source.data) + y * source.stride[0];
                if (simd::use_avx2() && ix_stop >= 4 && !byte_ranges_overlap(h_row, dst_row_bytes, sr, src_row_bytes)) {
                    simd::pyr_down_horiz_raw_3c_row_avx2(sr, true, h_row, ix_stop, factor, kD0, kD1);
                } else {
                    for (int64_t x = 1; x < ix_stop; ++x) {
                        const uint8_t* p = sr + (2 * x - 1) * 3;
                        float* dst = h_row + x * 3;
                        for (int64_t c = 0; c < 3; ++c) {
                            float v = (static_cast<float>(p[c]) * factor) * kD0;
                            v += (static_cast<float>(p[3 + c]) * factor) * kD1;
                            v += (static_cast<float>(p[6 + c]) * factor) * kD1;
                            dst[c] = v + (static_cast<float>(p[9 + c]) * factor) * kD0;
                        }
                    }
                }
            } else {
                const uint16_t* sr = static_cast<const uint16_t*>(source.data) + y * source.stride[0];
                if (simd::use_avx2() && ix_stop >= 4 && !byte_ranges_overlap(h_row, dst_row_bytes, sr, src_row_bytes)) {
                    simd::pyr_down_horiz_raw_3c_row_avx2(sr, false, h_row, ix_stop, factor, kD0, kD1);
                } else {
                    for (int64_t x = 1; x < ix_stop; ++x) {
                        const uint16_t* p = sr + (2 * x - 1) * 3;
                        float* dst = h_row + x * 3;
                        for (int64_t c = 0; c < 3; ++c) {
                            float v = (static_cast<float>(p[c]) * factor) * kD0;
                            v += (static_cast<float>(p[3 + c]) * factor) * kD1;
                            v += (static_cast<float>(p[6 + c]) * factor) * kD1;
                            dst[c] = v + (static_cast<float>(p[9 + c]) * factor) * kD0;
                        }
                    }
                }
            }
            for (int64_t x = ix_stop; x < out_w; ++x) {
                const int64_t b = 2 * x - 1;
                const int64_t s0 = clamp_idx(b, width - 1);
                const int64_t s1 = clamp_idx(b + 1, width - 1);
                const int64_t s2 = clamp_idx(b + 2, width - 1);
                const int64_t s3 = clamp_idx(b + 3, width - 1);
                for (int64_t c = 0; c < 3; ++c) {
                    float v = read_s(y, s0, c) * kD0;
                    v += read_s(y, s1, c) * kD1;
                    v += read_s(y, s2, c) * kD1;
                    write_f32(scratch, row, x, c, v + read_s(y, s3, c) * kD0);
                }
            }
        } else {
            for (int64_t x = 0; x < out_w; ++x) {
                const int64_t b = 2 * x - 1;
                const int64_t s0 = clamp_idx(b, width - 1);
                const int64_t s1 = clamp_idx(b + 1, width - 1);
                const int64_t s2 = clamp_idx(b + 2, width - 1);
                const int64_t s3 = clamp_idx(b + 3, width - 1);
                for (int64_t c = 0; c < channels; ++c) {
                    float v = read_s(y, s0, c) * kD0;
                    v += read_s(y, s1, c) * kD1;
                    v += read_s(y, s2, c) * kD1;
                    write_f32(scratch, row, x, c, v + read_s(y, s3, c) * kD0);
                }
            }
        }
    }
}

void down_vertical_impl(
    const ArrayView& scratch,
    const ArrayView& output,
    int64_t height,
    int64_t origin,
    int64_t start,
    int64_t stop
) {
    const int64_t out_w = output.shape[1];
    const int64_t channels = output.shape[2];
    const bool packed = (scratch.stride[2] == 1 && scratch.stride[1] == channels
                         && output.stride[2] == 1 && output.stride[1] == channels);
    const int64_t elems = out_w * channels;

    for (int64_t y = start; y < stop; ++y) {
        const int64_t r0 = clamp_idx(2 * y - 1, height - 1) - origin;
        const int64_t r1 = clamp_idx(2 * y, height - 1) - origin;
        const int64_t r2 = clamp_idx(2 * y + 1, height - 1) - origin;
        const int64_t r3 = clamp_idx(2 * y + 2, height - 1) - origin;
        if (packed) {
            const float* p0 = static_cast<const float*>(scratch.data) + r0 * scratch.stride[0];
            const float* p1 = static_cast<const float*>(scratch.data) + r1 * scratch.stride[0];
            const float* p2 = static_cast<const float*>(scratch.data) + r2 * scratch.stride[0];
            const float* p3 = static_cast<const float*>(scratch.data) + r3 * scratch.stride[0];
            float* dst = static_cast<float*>(output.data) + y * output.stride[0];
            const uint64_t row_bytes = static_cast<uint64_t>(elems) * sizeof(float);
            if (simd::use_simd() && elems >= 8
                    && !byte_ranges_overlap(dst, row_bytes, p0, row_bytes)
                    && !byte_ranges_overlap(dst, row_bytes, p1, row_bytes)
                    && !byte_ranges_overlap(dst, row_bytes, p2, row_bytes)
                    && !byte_ranges_overlap(dst, row_bytes, p3, row_bytes)) {
                simd::pyr_down_vertical_row_f32_avx2(p0, p1, p2, p3, dst, elems, kD0, kD1);
            } else {
                for (int64_t i = 0; i < elems; ++i) {
                    float v = p0[i] * kD0;
                    v += p1[i] * kD1;
                    v += p2[i] * kD1;
                    dst[i] = v + p3[i] * kD0;
                }
            }
        } else {
            for (int64_t x = 0; x < out_w; ++x) {
                for (int64_t c = 0; c < channels; ++c) {
                    float v = read_f32(scratch, r0, x, c) * kD0;
                    v += read_f32(scratch, r1, x, c) * kD1;
                    v += read_f32(scratch, r2, x, c) * kD1;
                    write_f32(output, y, x, c, v + read_f32(scratch, r3, x, c) * kD0);
                }
            }
        }
    }
}

void up_horizontal_impl(
    const ArrayView& coarse,
    const ArrayView& scratch,
    int64_t origin,
    int64_t rows
) {
    const int64_t width = coarse.shape[1];
    const int64_t channels = coarse.shape[2];
    const int64_t out_w = scratch.shape[1];
    const int64_t ix_start = std::min(out_w, int64_t{4});
    const int64_t raw_stop = (width >= 3) ? std::min(out_w, 2 * (width - 2)) : ix_start;
    const int64_t pair_stop = ix_start + (std::max(int64_t{0}, raw_stop - ix_start) & ~int64_t{1});

    const bool fast_3c = (channels == 3 && pair_stop > ix_start
                          && coarse.stride[2] == 1 && coarse.stride[1] == 3
                          && scratch.stride[2] == 1 && scratch.stride[1] == 3);
    const bool fast_1c = (channels == 1 && pair_stop > ix_start
                          && coarse.stride[1] == 1 && scratch.stride[1] == 1);
    const uint64_t src_row_bytes = static_cast<uint64_t>(width) * static_cast<uint64_t>(channels) * sizeof(float);
    const uint64_t dst_row_bytes = static_cast<uint64_t>(out_w) * static_cast<uint64_t>(channels) * sizeof(float);

    for (int64_t row = 0; row < rows; ++row) {
        const int64_t y = row + origin;
        for (int64_t x = 0; x < ix_start; ++x) {
            const float* w = (x & 1) ? kOddWeights : kEvenWeights;
            const int64_t left = x / 2 - 2;
            const int64_t first = std::max(int64_t{0}, -left);
            const int64_t last = std::min(int64_t{5}, width - left);
            float total = 0.0f;
            for (int64_t k = first; k < last; ++k) {
                total += w[k];
            }
            for (int64_t c = 0; c < channels; ++c) {
                float val = 0.0f;
                for (int64_t k = first; k < last; ++k) {
                    val += read_f32(coarse, y, left + k, c) * w[k];
                }
                write_f32(scratch, row, x, c, val / total);
            }
        }
        if (fast_3c) {
            const float* sr = static_cast<const float*>(coarse.data) + y * coarse.stride[0];
            float* dr = static_cast<float*>(scratch.data) + row * scratch.stride[0];
            if (simd::use_simd() && (pair_stop - ix_start) >= 4
                    && !byte_ranges_overlap(dr, dst_row_bytes, sr, src_row_bytes)) {
                simd::pyr_up_horiz_3c_row_avx2(sr, dr, ix_start, pair_stop, kE0, kE1, kE2, kE3);
            } else {
                for (int64_t x = ix_start; x < pair_stop; x += 2) {
                    const int64_t left = x / 2 - 2;
                    const float* p = sr + left * 3;
                    float* d0 = dr + x * 3;
                    float* d1 = dr + (x + 1) * 3;
                    for (int64_t c = 0; c < 3; ++c) {
                        const float s0 = p[c];
                        const float s1 = p[3 + c];
                        const float s2 = p[6 + c];
                        const float s3 = p[9 + c];
                        const float s4 = p[12 + c];
                        float ve = (s0 * kE0 + s1 * kE1) + s2 * kE2;
                        ve = (ve + s3 * kE3) + 0.0f;
                        d0[c] = ve;
                        float vo = (0.0f + s1 * kE3) + s2 * kE2;
                        vo = (vo + s3 * kE1) + s4 * kE0;
                        d1[c] = vo;
                    }
                }
            }
        } else if (fast_1c) {
            const float* sr = static_cast<const float*>(coarse.data) + y * coarse.stride[0];
            float* dr = static_cast<float*>(scratch.data) + row * scratch.stride[0];
            if (simd::use_simd() && (pair_stop - ix_start) >= 16
                    && !byte_ranges_overlap(dr, dst_row_bytes, sr, src_row_bytes)) {
                simd::pyr_up_horiz_1c_row_avx2(sr, dr, ix_start, pair_stop, kE0, kE1, kE2, kE3);
            } else {
                for (int64_t x = ix_start; x < pair_stop; x += 2) {
                    const int64_t left = x / 2 - 2;
                    const float* p = sr + left;
                    float ve = (p[0] * kE0 + p[1] * kE1) + p[2] * kE2;
                    ve = (ve + p[3] * kE3);
                    dr[x] = ve;
                    float vo = (p[1] * kE3 + p[2] * kE2);
                    vo = (vo + p[3] * kE1) + p[4] * kE0;
                    dr[x + 1] = vo;
                }
            }
        } else if (pair_stop > ix_start) {
            for (int64_t x = ix_start; x < pair_stop; ++x) {
                const float* w = (x & 1) ? kOddWeights : kEvenWeights;
                const int64_t left = x / 2 - 2;
                for (int64_t c = 0; c < channels; ++c) {
                    float val = 0.0f;
                    for (int k = 0; k < 5; ++k) {
                        val += read_f32(coarse, y, left + k, c) * w[k];
                    }
                    write_f32(scratch, row, x, c, val);
                }
            }
        }
        for (int64_t x = pair_stop; x < out_w; ++x) {
            const float* w = (x & 1) ? kOddWeights : kEvenWeights;
            const int64_t left = x / 2 - 2;
            const int64_t first = std::max(int64_t{0}, -left);
            const int64_t last = std::min(int64_t{5}, width - left);
            float total = 0.0f;
            for (int64_t k = first; k < last; ++k) {
                total += w[k];
            }
            for (int64_t c = 0; c < channels; ++c) {
                float val = 0.0f;
                for (int64_t k = first; k < last; ++k) {
                    val += read_f32(coarse, y, left + k, c) * w[k];
                }
                write_f32(scratch, row, x, c, val / total);
            }
        }
    }
}

inline uint16_t encode_weight(float strength, int64_t channels, bool is_border) {
    if (is_border) {
        return 0;
    }
    if (channels == 1) {
        strength *= 3.0f;
    } else if (channels == 2) {
        strength *= 1.5f;
    }
    const float scaled = strength * kWScale;
    if (scaled >= 65535.0f) {
        return 65535;
    }
    if (scaled <= 0.0f) {
        return 0;
    }
    return static_cast<uint16_t>(static_cast<int32_t>(scaled));
}

template <bool ScaledRaw, bool UpdateWeight, bool WriteDetailInPlace>
void synth_detail_band_impl(
    const ArrayView& horizontal,
    const ArrayView& target_or_raw,
    const ArrayView& weight,
    int64_t coarse_height,
    int64_t origin,
    float factor,
    int64_t start,
    int64_t stop
) {
    const int64_t height = target_or_raw.shape[0];
    const int64_t width = target_or_raw.shape[1];
    const int64_t channels = (target_or_raw.ndim == 2) ? 1 : target_or_raw.shape[2];
    const bool h_packed3 = (channels == 3 && horizontal.stride[2] == 1 && horizontal.stride[1] == 3);
    const bool t_packed3 = (channels == 3 && target_or_raw.ndim == 3
                            && target_or_raw.stride[2] == 1 && target_or_raw.stride[1] == 3);
    uint16_t* w_base = static_cast<uint16_t*>(weight.data);
    const int64_t w_sy = weight.stride[0];

    for (int64_t y = start; y < stop; ++y) {
        const int64_t top = y / 2 - 2;
        const int odd = static_cast<int>(y & 1);
        const float* w = odd ? kOddWeights : kEvenWeights;
        const int64_t first = std::max(int64_t{0}, -top);
        const int64_t last = std::min(int64_t{5}, coarse_height - top);
        const bool y_border = (height > 2) && (y == 0 || y == height - 1);
        uint16_t* w_row = w_base + y * w_sy;

        if (first == 0 && last == 5 && channels == 3 && h_packed3 && t_packed3) {
            const float* hr0 = static_cast<const float*>(horizontal.data) + (top - origin) * horizontal.stride[0];
            const float* hr1 = hr0 + horizontal.stride[0];
            const float* hr2 = hr1 + horizontal.stride[0];
            const float* hr3 = hr2 + horizontal.stride[0];
            const float* hr4 = hr3 + horizontal.stride[0];
            const float w0 = odd ? 0.0f : kE0;
            const float w1 = odd ? kE3 : kE1;
            const float w2 = kE2;
            const float w3 = odd ? kE1 : kE3;
            const float w4 = odd ? kE0 : 0.0f;
            const uint64_t f3_bytes = static_cast<uint64_t>(width) * 3u * sizeof(float);
            const uint64_t w_bytes = static_cast<uint64_t>(width) * sizeof(uint16_t);
            const auto overlaps_any_hr = [hr0, hr1, hr2, hr3, hr4, f3_bytes](const void* ptr, uint64_t bytes) {
                return byte_ranges_overlap(ptr, bytes, hr0, f3_bytes)
                    || byte_ranges_overlap(ptr, bytes, hr1, f3_bytes)
                    || byte_ranges_overlap(ptr, bytes, hr2, f3_bytes)
                    || byte_ranges_overlap(ptr, bytes, hr3, f3_bytes)
                    || byte_ranges_overlap(ptr, bytes, hr4, f3_bytes);
            };

            if constexpr (!ScaledRaw && WriteDetailInPlace && UpdateWeight) {
                float* dst = static_cast<float*>(target_or_raw.data) + y * target_or_raw.stride[0];
                if (simd::use_avx2() && width >= 8
                        && !overlaps_any_hr(dst, f3_bytes)
                        && !overlaps_any_hr(w_row, w_bytes)
                        && !byte_ranges_overlap(dst, f3_bytes, w_row, w_bytes)) {
                    simd::pyr_detail_weight_3c_f32_avx2(
                        hr0, hr1, hr2, hr3, hr4, dst, w_row, width,
                        w0, w1, w2, w3, w4, kPointOne, kWScale, y_border);
                    continue;
                }
            } else if constexpr (ScaledRaw && !WriteDetailInPlace && UpdateWeight) {
                const void* raw_ptr = (target_or_raw.itemsize == 1)
                    ? static_cast<const void*>(static_cast<const uint8_t*>(target_or_raw.data) + y * target_or_raw.stride[0])
                    : static_cast<const void*>(static_cast<const uint16_t*>(target_or_raw.data) + y * target_or_raw.stride[0]);
                const uint64_t raw_bytes = static_cast<uint64_t>(width) * 3u * static_cast<uint64_t>(target_or_raw.itemsize);
                if (simd::use_avx2() && width >= 8
                        && !overlaps_any_hr(w_row, w_bytes)
                        && !byte_ranges_overlap(w_row, w_bytes, raw_ptr, raw_bytes)) {
                    simd::pyr_level0_weights_3c_f32_from_raw_avx2(
                        hr0, hr1, hr2, hr3, hr4, raw_ptr, target_or_raw.itemsize == 1, w_row, width,
                        factor, w0, w1, w2, w3, w4, kPointOne, kWScale, y_border);
                    continue;
                }
            }

            for (int64_t x = 0; x < width; ++x) {
                const int64_t off3 = x * 3;
                float lo0 = (hr0[off3] * w0 + hr1[off3] * w1) + hr2[off3] * w2;
                float lo1 = (hr0[off3 + 1] * w0 + hr1[off3 + 1] * w1) + hr2[off3 + 1] * w2;
                float lo2 = (hr0[off3 + 2] * w0 + hr1[off3 + 2] * w1) + hr2[off3 + 2] * w2;
                lo0 = (lo0 + hr3[off3] * w3) + hr4[off3] * w4;
                lo1 = (lo1 + hr3[off3 + 1] * w3) + hr4[off3 + 1] * w4;
                lo2 = (lo2 + hr3[off3 + 2] * w3) + hr4[off3 + 2] * w4;

                float s0, s1, s2;
                if constexpr (ScaledRaw) {
                    if (target_or_raw.itemsize == 1) {
                        const uint8_t* p = static_cast<const uint8_t*>(target_or_raw.data)
                                         + y * target_or_raw.stride[0] + off3;
                        s0 = static_cast<float>(p[0]) * factor;
                        s1 = static_cast<float>(p[1]) * factor;
                        s2 = static_cast<float>(p[2]) * factor;
                    } else {
                        const uint16_t* p = static_cast<const uint16_t*>(target_or_raw.data)
                                          + y * target_or_raw.stride[0] + off3;
                        s0 = static_cast<float>(p[0]) * factor;
                        s1 = static_cast<float>(p[1]) * factor;
                        s2 = static_cast<float>(p[2]) * factor;
                    }
                } else {
                    const float* p = static_cast<const float*>(target_or_raw.data)
                                   + y * target_or_raw.stride[0] + off3;
                    s0 = p[0];
                    s1 = p[1];
                    s2 = p[2];
                }

                const float v0 = s0 - lo0;
                const float v1 = s1 - lo1;
                const float v2 = s2 - lo2;
                if constexpr (WriteDetailInPlace) {
                    float* dst = static_cast<float*>(target_or_raw.data)
                               + y * target_or_raw.stride[0] + off3;
                    dst[0] = v0;
                    dst[1] = v1;
                    dst[2] = v2;
                }
                if constexpr (UpdateWeight) {
                    const bool is_border = y_border || (width > 2 && (x == 0 || x == width - 1));
                    const float strength = (std::abs(v0) + std::abs(v1)) + std::abs(v2);
                    w_row[x] = encode_weight(strength, 3, is_border);
                }
            }
        } else {
            float total = 0.0f;
            for (int64_t k = first; k < last; ++k) {
                total += w[k];
            }
            for (int64_t x = 0; x < width; ++x) {
                float strength = 0.0f;
                for (int64_t c = 0; c < channels; ++c) {
                    float lower = 0.0f;
                    for (int64_t k = first; k < last; ++k) {
                        lower += read_f32(horizontal, top + k - origin, x, c) * w[k];
                    }
                    lower /= total;
                    const float sample = ScaledRaw
                        ? read_raw_scaled(target_or_raw, y, x, c, factor)
                        : read_f32(target_or_raw, y, x, c);
                    const float value = sample - lower;
                    if constexpr (WriteDetailInPlace) {
                        write_f32(target_or_raw, y, x, c, value);
                    }
                    if constexpr (UpdateWeight) {
                        if (c < 3) {
                            strength += std::abs(value);
                        }
                    }
                }
                if constexpr (UpdateWeight) {
                    const bool is_border = y_border || (width > 2 && (x == 0 || x == width - 1));
                    w_row[x] = encode_weight(strength, channels, is_border);
                }
            }
        }
    }
}

}

void of_pyr_down_from_raw_cpp(
    const ArrayView& source,
    const ArrayView& output,
    const ArrayView& scratch,
    float factor,
    int64_t start,
    int64_t stop
) {
    if (start >= stop || source.shape[0] == 0 || source.shape[1] == 0) {
        return;
    }
    const int64_t height = source.shape[0];
    const int64_t origin = std::max(int64_t{0}, 2 * start - 1);
    const int64_t end = std::min(height, 2 * stop + 1);
    down_horizontal_impl<true>(source, scratch, origin, end - origin, factor);
    down_vertical_impl(scratch, output, height, origin, start, stop);
}

void of_pyr_down_f32_cpp(
    const ArrayView& source,
    const ArrayView& output,
    const ArrayView& scratch,
    int64_t start,
    int64_t stop
) {
    if (start >= stop || source.shape[0] == 0 || source.shape[1] == 0) {
        return;
    }
    const int64_t height = source.shape[0];
    const int64_t origin = std::max(int64_t{0}, 2 * start - 1);
    const int64_t end = std::min(height, 2 * stop + 1);
    down_horizontal_impl<false>(source, scratch, origin, end - origin, 1.0f);
    down_vertical_impl(scratch, output, height, origin, start, stop);
}

void of_pyr_level0_weights_from_raw_cpp(
    const ArrayView& coarse,
    const ArrayView& source,
    const ArrayView& weight,
    const ArrayView& scratch,
    float factor,
    int64_t start,
    int64_t stop
) {
    if (start >= stop || source.shape[0] == 0 || source.shape[1] == 0) {
        return;
    }
    const int64_t coarse_height = coarse.shape[0];
    const int64_t origin = std::max(int64_t{0}, start / 2 - 2);
    const int64_t end = std::min(coarse_height, (stop - 1) / 2 + 3);
    up_horizontal_impl(coarse, scratch, origin, end - origin);
    synth_detail_band_impl<true, true, false>(
        scratch, source, weight, coarse_height, origin, factor, start, stop);
}

void of_pyr_level0_merge_from_raw_cpp(
    const ArrayView& coarse,
    const ArrayView& source,
    const ArrayView& weight,
    const ArrayView& accumulator,
    const ArrayView& best,
    uint16_t* winner,
    int64_t winner_sy,
    const ArrayView& scratch,
    float factor,
    bool first,
    uint16_t index,
    int64_t start,
    int64_t stop,
    int noise_floor
) {
    if (start >= stop || source.shape[0] == 0 || source.shape[1] == 0) {
        return;
    }
    const int64_t width = weight.shape[1];
    const int64_t channels = accumulator.shape[2];
    const int64_t coarse_height = coarse.shape[0];
    const uint16_t* w_base = static_cast<const uint16_t*>(weight.data);
    const int64_t w_sy = weight.stride[0];
    uint16_t* b_base = static_cast<uint16_t*>(best.data);
    const int64_t b_sy = best.stride[0];

    const bool use_soft = (noise_floor > 0 && !first && index > 0);
    const float inv = use_soft ? (1.0f / static_cast<float>(static_cast<uint32_t>(index) + 1u)) : 0.0f;
    const bool simd_skip = !use_soft && simd::use_simd() && width >= 16;
    const bool avx2_skip = !use_soft && simd::use_avx2() && width >= 16;
    bool any_active = first;
    if (!first) {
        for (int64_t y = start; y < stop && !any_active; ++y) {
            const uint16_t* wr = w_base + y * w_sy;
            const uint16_t* br = b_base + y * b_sy;
            if (simd_skip) {
                if (simd::pyr_any_gt_u16_avx2(wr, br, width)) {
                    any_active = true;
                    break;
                }
            } else {
                for (int64_t x = 0; x < width; ++x) {
                    if (wr[x] > br[x] || (use_soft && pyr_soft_tie(wr[x], br[x], noise_floor))) {
                        any_active = true;
                        break;
                    }
                }
            }
        }
    }
    if (!any_active) {
        return;
    }

    const int64_t origin = std::max(int64_t{0}, start / 2 - 2);
    const int64_t end = std::min(coarse_height, (stop - 1) / 2 + 3);
    up_horizontal_impl(coarse, scratch, origin, end - origin);

    const bool h_packed3 = (channels == 3 && scratch.stride[2] == 1 && scratch.stride[1] == 3);
    const bool a_packed3 = (channels == 3 && accumulator.stride[2] == 1 && accumulator.stride[1] == 3);
    const bool s_packed3 = (channels == 3 && source.ndim == 3 && source.stride[2] == 1 && source.stride[1] == 3);

    for (int64_t y = start; y < stop; ++y) {
        const uint16_t* wr = w_base + y * w_sy;
        uint16_t* br = b_base + y * b_sy;
        if (!first) {
            bool row_active = false;
            if (simd_skip) {
                row_active = simd::pyr_any_gt_u16_avx2(wr, br, width);
            } else {
                for (int64_t x = 0; x < width; ++x) {
                    if (wr[x] > br[x] || (use_soft && pyr_soft_tie(wr[x], br[x], noise_floor))) {
                        row_active = true;
                        break;
                    }
                }
            }
            if (!row_active) {
                continue;
            }
        }

        const int64_t top = y / 2 - 2;
        const int odd = static_cast<int>(y & 1);
        const float* wt = odd ? kOddWeights : kEvenWeights;
        const int64_t first_k = std::max(int64_t{0}, -top);
        const int64_t last_k = std::min(int64_t{5}, coarse_height - top);
        uint16_t* win_row = (winner != nullptr) ? (winner + y * winner_sy) : nullptr;

        if (first_k == 0 && last_k == 5 && channels == 3 && h_packed3 && a_packed3 && s_packed3) {
            const float* hr0 = static_cast<const float*>(scratch.data) + (top - origin) * scratch.stride[0];
            const float* hr1 = hr0 + scratch.stride[0];
            const float* hr2 = hr1 + scratch.stride[0];
            const float* hr3 = hr2 + scratch.stride[0];
            const float* hr4 = hr3 + scratch.stride[0];
            float* acc_row = static_cast<float*>(accumulator.data) + y * accumulator.stride[0];
            const float w0 = odd ? 0.0f : kE0;
            const float w1 = odd ? kE3 : kE1;
            const float w2 = kE2;
            const float w3 = odd ? kE1 : kE3;
            const float w4 = odd ? kE0 : 0.0f;

            if (avx2_skip && (source.itemsize == 1 || source.itemsize == 2)) {
                const void* raw_row = (source.itemsize == 1)
                    ? static_cast<const void*>(static_cast<const uint8_t*>(source.data) + y * source.stride[0])
                    : static_cast<const void*>(static_cast<const uint16_t*>(source.data) + y * source.stride[0]);
                const uint64_t w_bytes = static_cast<uint64_t>(width) * sizeof(uint16_t);
                const uint64_t f3_bytes = static_cast<uint64_t>(width) * 3u * sizeof(float);
                const uint64_t raw_bytes = static_cast<uint64_t>(width) * 3u * static_cast<uint64_t>(source.itemsize);
                const auto overlaps_any_hr = [hr0, hr1, hr2, hr3, hr4, f3_bytes](const void* ptr, uint64_t bytes) {
                    return byte_ranges_overlap(ptr, bytes, hr0, f3_bytes)
                        || byte_ranges_overlap(ptr, bytes, hr1, f3_bytes)
                        || byte_ranges_overlap(ptr, bytes, hr2, f3_bytes)
                        || byte_ranges_overlap(ptr, bytes, hr3, f3_bytes)
                        || byte_ranges_overlap(ptr, bytes, hr4, f3_bytes);
                };
                const bool row_disjoint =
                    !byte_ranges_overlap(br, w_bytes, wr, w_bytes)
                    && (win_row == nullptr || !byte_ranges_overlap(br, w_bytes, win_row, w_bytes))
                    && !byte_ranges_overlap(br, w_bytes, acc_row, f3_bytes)
                    && !byte_ranges_overlap(br, w_bytes, raw_row, raw_bytes)
                    && !overlaps_any_hr(br, w_bytes)
                    && (win_row == nullptr || (
                        !byte_ranges_overlap(win_row, w_bytes, wr, w_bytes)
                        && !byte_ranges_overlap(win_row, w_bytes, acc_row, f3_bytes)
                        && !byte_ranges_overlap(win_row, w_bytes, raw_row, raw_bytes)
                        && !overlaps_any_hr(win_row, w_bytes)))
                    && !byte_ranges_overlap(acc_row, f3_bytes, wr, w_bytes)
                    && !byte_ranges_overlap(acc_row, f3_bytes, raw_row, raw_bytes)
                    && !overlaps_any_hr(acc_row, f3_bytes);
                if (row_disjoint) {
                    simd::pyr_level0_merge_3c_row_avx2(
                        wr, br, win_row, hr0, hr1, hr2, hr3, hr4, raw_row, source.itemsize == 1,
                        acc_row, width, factor, index, first, w0, w1, w2, w3, w4, kPointOne);
                    continue;
                }
            }

            for (int64_t x = 0; x < width; ++x) {
                const uint16_t wval = wr[x];
                const uint16_t prev = br[x];
                const bool soft = use_soft && pyr_soft_tie(wval, prev, noise_floor);
                if (!first && !soft && wval <= prev) {
                    continue;
                }
                if (first || !soft || wval > prev) {
                    br[x] = wval;
                    if (win_row != nullptr) {
                        win_row[x] = index;
                    }
                }
                const int64_t off3 = x * 3;
                float lo0 = (hr0[off3] * w0 + hr1[off3] * w1) + hr2[off3] * w2;
                float lo1 = (hr0[off3 + 1] * w0 + hr1[off3 + 1] * w1) + hr2[off3 + 1] * w2;
                float lo2 = (hr0[off3 + 2] * w0 + hr1[off3 + 2] * w1) + hr2[off3 + 2] * w2;
                lo0 = (lo0 + hr3[off3] * w3) + hr4[off3] * w4;
                lo1 = (lo1 + hr3[off3 + 1] * w3) + hr4[off3 + 1] * w4;
                lo2 = (lo2 + hr3[off3 + 2] * w3) + hr4[off3 + 2] * w4;

                float s0, s1, s2;
                if (source.itemsize == 1) {
                    const uint8_t* sp = static_cast<const uint8_t*>(source.data)
                                      + y * source.stride[0] + off3;
                    s0 = static_cast<float>(sp[0]) * factor;
                    s1 = static_cast<float>(sp[1]) * factor;
                    s2 = static_cast<float>(sp[2]) * factor;
                } else {
                    const uint16_t* sp = static_cast<const uint16_t*>(source.data)
                                       + y * source.stride[0] + off3;
                    s0 = static_cast<float>(sp[0]) * factor;
                    s1 = static_cast<float>(sp[1]) * factor;
                    s2 = static_cast<float>(sp[2]) * factor;
                }
                if (soft) {
                    acc_row[off3] += ((s0 - lo0) - acc_row[off3]) * inv;
                    acc_row[off3 + 1] += ((s1 - lo1) - acc_row[off3 + 1]) * inv;
                    acc_row[off3 + 2] += ((s2 - lo2) - acc_row[off3 + 2]) * inv;
                } else {
                    acc_row[off3] = s0 - lo0;
                    acc_row[off3 + 1] = s1 - lo1;
                    acc_row[off3 + 2] = s2 - lo2;
                }
            }
        } else {
            float total = 0.0f;
            for (int64_t k = first_k; k < last_k; ++k) {
                total += wt[k];
            }
            for (int64_t x = 0; x < width; ++x) {
                const uint16_t wval = wr[x];
                const uint16_t prev = br[x];
                const bool soft = use_soft && pyr_soft_tie(wval, prev, noise_floor);
                if (!first && !soft && wval <= prev) {
                    continue;
                }
                if (first || !soft || wval > prev) {
                    br[x] = wval;
                    if (win_row != nullptr) {
                        win_row[x] = index;
                    }
                }
                for (int64_t c = 0; c < channels; ++c) {
                    float lower = 0.0f;
                    for (int64_t k = first_k; k < last_k; ++k) {
                        lower += read_f32(scratch, top + k - origin, x, c) * wt[k];
                    }
                    lower /= total;
                    const float sample = read_raw_scaled(source, y, x, c, factor);
                    const float d = sample - lower;
                    if (soft) {
                        const float cur = read_f32(accumulator, y, x, c);
                        write_f32(accumulator, y, x, c, cur + (d - cur) * inv);
                    } else {
                        write_f32(accumulator, y, x, c, d);
                    }
                }
            }
        }
    }
}

void of_pyr_detail_weight_f32_cpp(
    const ArrayView& coarse,
    const ArrayView& target,
    const ArrayView& weight,
    const ArrayView& scratch,
    int64_t start,
    int64_t stop
) {
    if (start >= stop || target.shape[0] == 0 || target.shape[1] == 0) {
        return;
    }
    const int64_t coarse_height = coarse.shape[0];
    const int64_t origin = std::max(int64_t{0}, start / 2 - 2);
    const int64_t end = std::min(coarse_height, (stop - 1) / 2 + 3);
    up_horizontal_impl(coarse, scratch, origin, end - origin);
    synth_detail_band_impl<false, true, true>(
        scratch, target, weight, coarse_height, origin, 1.0f, start, stop);
}

void of_pyr_merge_f32_cpp(
    const ArrayView& detail,
    const ArrayView& weight,
    const ArrayView& accumulator,
    const ArrayView& best,
    uint16_t* winner,
    int64_t winner_sy,
    bool first,
    uint16_t index,
    int64_t start,
    int64_t stop,
    int noise_floor
) {
    if (start >= stop || weight.shape[1] == 0) {
        return;
    }
    const int64_t width = weight.shape[1];
    const int64_t channels = detail.shape[2];
    const uint16_t* w_base = static_cast<const uint16_t*>(weight.data);
    const int64_t w_sy = weight.stride[0];
    uint16_t* b_base = static_cast<uint16_t*>(best.data);
    const int64_t b_sy = best.stride[0];
    const bool packed3 = (channels == 3 && detail.stride[2] == 1 && detail.stride[1] == 3
                          && accumulator.stride[2] == 1 && accumulator.stride[1] == 3);
    const bool use_soft = (noise_floor > 0 && !first && index > 0);
    const float inv = use_soft ? (1.0f / static_cast<float>(static_cast<uint32_t>(index) + 1u)) : 0.0f;

    for (int64_t y = start; y < stop; ++y) {
        const uint16_t* wr = w_base + y * w_sy;
        uint16_t* br = b_base + y * b_sy;
        uint16_t* win_row = (winner != nullptr) ? (winner + y * winner_sy) : nullptr;
        if (first) {
            std::memmove(br, wr, static_cast<size_t>(width) * sizeof(uint16_t));
            if (win_row != nullptr) {
                std::fill_n(win_row, width, index);
            }
            if (packed3) {
                const float* dr = static_cast<const float*>(detail.data) + y * detail.stride[0];
                float* ar = static_cast<float*>(accumulator.data) + y * accumulator.stride[0];
                std::memmove(ar, dr, static_cast<size_t>(width * 3) * sizeof(float));
            } else {
                for (int64_t x = 0; x < width; ++x) {
                    for (int64_t c = 0; c < channels; ++c) {
                        write_f32(accumulator, y, x, c, read_f32(detail, y, x, c));
                    }
                }
            }
        } else if (packed3) {
            const float* dr = static_cast<const float*>(detail.data) + y * detail.stride[0];
            float* ar = static_cast<float*>(accumulator.data) + y * accumulator.stride[0];
            const uint64_t w_bytes = static_cast<uint64_t>(width) * sizeof(uint16_t);
            const uint64_t f3_bytes = static_cast<uint64_t>(width) * 3u * sizeof(float);
            const bool row_disjoint =
                !byte_ranges_overlap(br, w_bytes, wr, w_bytes)
                && (win_row == nullptr || !byte_ranges_overlap(br, w_bytes, win_row, w_bytes))
                && !byte_ranges_overlap(br, w_bytes, dr, f3_bytes)
                && !byte_ranges_overlap(br, w_bytes, ar, f3_bytes)
                && (win_row == nullptr || (
                    !byte_ranges_overlap(win_row, w_bytes, wr, w_bytes)
                    && !byte_ranges_overlap(win_row, w_bytes, dr, f3_bytes)
                    && !byte_ranges_overlap(win_row, w_bytes, ar, f3_bytes)))
                && !byte_ranges_overlap(ar, f3_bytes, wr, w_bytes)
                && !byte_ranges_overlap(ar, f3_bytes, dr, f3_bytes);
            if (!use_soft && simd::use_simd() && width >= 16 && row_disjoint) {
                simd::pyr_merge_f32_3c_row_avx2(wr, br, win_row, dr, ar, width, index);
                continue;
            }
            for (int64_t x = 0; x < width; ++x) {
                const uint16_t wval = wr[x];
                const uint16_t prev = br[x];
                const bool soft = use_soft && pyr_soft_tie(wval, prev, noise_floor);
                if (!soft && wval <= prev) {
                    continue;
                }
                if (!soft || wval > prev) {
                    br[x] = wval;
                    if (win_row != nullptr) {
                        win_row[x] = index;
                    }
                }
                const int64_t off = x * 3;
                if (soft) {
                    ar[off] += (dr[off] - ar[off]) * inv;
                    ar[off + 1] += (dr[off + 1] - ar[off + 1]) * inv;
                    ar[off + 2] += (dr[off + 2] - ar[off + 2]) * inv;
                } else {
                    ar[off] = dr[off];
                    ar[off + 1] = dr[off + 1];
                    ar[off + 2] = dr[off + 2];
                }
            }
        } else {
            for (int64_t x = 0; x < width; ++x) {
                const uint16_t wval = wr[x];
                const uint16_t prev = br[x];
                const bool soft = use_soft && pyr_soft_tie(wval, prev, noise_floor);
                if (!soft && wval <= prev) {
                    continue;
                }
                if (!soft || wval > prev) {
                    br[x] = wval;
                    if (win_row != nullptr) {
                        win_row[x] = index;
                    }
                }
                for (int64_t c = 0; c < channels; ++c) {
                    const float d = read_f32(detail, y, x, c);
                    if (soft) {
                        const float cur = read_f32(accumulator, y, x, c);
                        write_f32(accumulator, y, x, c, cur + (d - cur) * inv);
                    } else {
                        write_f32(accumulator, y, x, c, d);
                    }
                }
            }
        }
    }
}

void of_pyr_merge_soft_f32_cpp(
    const ArrayView& detail,
    const ArrayView& weight,
    const ArrayView& accumulator,
    const ArrayView& wsum,
    bool first,
    int64_t start,
    int64_t stop
) {
    if (start >= stop || weight.shape[1] == 0) {
        return;
    }
    const int64_t width = weight.shape[1];
    const int64_t channels = detail.shape[2];
    const uint16_t* w_base = static_cast<const uint16_t*>(weight.data);
    const int64_t w_sy = weight.stride[0];
    float* ws_base = static_cast<float*>(wsum.data);
    const int64_t ws_sy = wsum.stride[0];
    const bool packed3 = (channels == 3 && detail.stride[2] == 1 && detail.stride[1] == 3
                          && accumulator.stride[2] == 1 && accumulator.stride[1] == 3);

    for (int64_t y = start; y < stop; ++y) {
        const uint16_t* wr = w_base + y * w_sy;
        float* wsr = ws_base + y * ws_sy;
        if (first) {
            for (int64_t x = 0; x < width; ++x) {
                const float wn = static_cast<float>(wr[x]) * kInv65535 + kSoftEps;
                const float wn2 = wn * wn;
                wsr[x] = wn2 * wn2;
            }
            if (packed3) {
                const float* dr = static_cast<const float*>(detail.data) + y * detail.stride[0];
                float* ar = static_cast<float*>(accumulator.data) + y * accumulator.stride[0];
                std::memmove(ar, dr, static_cast<size_t>(width * 3) * sizeof(float));
            } else {
                for (int64_t x = 0; x < width; ++x) {
                    for (int64_t c = 0; c < channels; ++c) {
                        write_f32(accumulator, y, x, c, read_f32(detail, y, x, c));
                    }
                }
            }
        } else if (packed3) {
            const float* dr = static_cast<const float*>(detail.data) + y * detail.stride[0];
            float* ar = static_cast<float*>(accumulator.data) + y * accumulator.stride[0];
            for (int64_t x = 0; x < width; ++x) {
                const float wn = static_cast<float>(wr[x]) * kInv65535 + kSoftEps;
                const float wn2 = wn * wn;
                const float w = wn2 * wn2;
                const float total = wsr[x] + w;
                wsr[x] = total;
                const float alpha = w / total;
                const int64_t off = x * 3;
                ar[off] = ar[off] + (dr[off] - ar[off]) * alpha;
                ar[off + 1] = ar[off + 1] + (dr[off + 1] - ar[off + 1]) * alpha;
                ar[off + 2] = ar[off + 2] + (dr[off + 2] - ar[off + 2]) * alpha;
            }
        } else {
            for (int64_t x = 0; x < width; ++x) {
                const float wn = static_cast<float>(wr[x]) * kInv65535 + kSoftEps;
                const float wn2 = wn * wn;
                const float w = wn2 * wn2;
                const float total = wsr[x] + w;
                wsr[x] = total;
                const float alpha = w / total;
                for (int64_t c = 0; c < channels; ++c) {
                    const float cur = read_f32(accumulator, y, x, c);
                    write_f32(accumulator, y, x, c, cur + (read_f32(detail, y, x, c) - cur) * alpha);
                }
            }
        }
    }
}

void of_pyr_reconstruct_f32_cpp(
    const ArrayView& coarse,
    const ArrayView& target,
    const ArrayView& scratch,
    int64_t start,
    int64_t stop
) {
    if (start >= stop || target.shape[0] == 0 || target.shape[1] == 0) {
        return;
    }
    const int64_t width = target.shape[1];
    const int64_t channels = target.shape[2];
    const int64_t coarse_height = coarse.shape[0];
    const int64_t origin = std::max(int64_t{0}, start / 2 - 2);
    const int64_t end = std::min(coarse_height, (stop - 1) / 2 + 3);
    up_horizontal_impl(coarse, scratch, origin, end - origin);

    const bool packed = (scratch.stride[2] == 1 && scratch.stride[1] == channels
                         && target.stride[2] == 1 && target.stride[1] == channels);
    const int64_t elems = width * channels;

    for (int64_t y = start; y < stop; ++y) {
        const int64_t top = y / 2 - 2;
        const int odd = static_cast<int>(y & 1);
        const float* wt = odd ? kOddWeights : kEvenWeights;
        const int64_t first = std::max(int64_t{0}, -top);
        const int64_t last = std::min(int64_t{5}, coarse_height - top);

        if (first == 0 && last == 5 && packed) {
            const float* hr0 = static_cast<const float*>(scratch.data) + (top - origin) * scratch.stride[0];
            const float* hr1 = hr0 + scratch.stride[0];
            const float* hr2 = hr1 + scratch.stride[0];
            const float* hr3 = hr2 + scratch.stride[0];
            const float* hr4 = hr3 + scratch.stride[0];
            float* tr = static_cast<float*>(target.data) + y * target.stride[0];
            const float w0 = odd ? 0.0f : kE0;
            const float w1 = odd ? kE3 : kE1;
            const float w2 = kE2;
            const float w3 = odd ? kE1 : kE3;
            const float w4 = odd ? kE0 : 0.0f;
            const uint64_t row_bytes = static_cast<uint64_t>(elems) * sizeof(float);
            if (simd::use_simd() && elems >= 8
                    && !byte_ranges_overlap(tr, row_bytes, hr0, row_bytes)
                    && !byte_ranges_overlap(tr, row_bytes, hr1, row_bytes)
                    && !byte_ranges_overlap(tr, row_bytes, hr2, row_bytes)
                    && !byte_ranges_overlap(tr, row_bytes, hr3, row_bytes)
                    && !byte_ranges_overlap(tr, row_bytes, hr4, row_bytes)) {
                simd::pyr_reconstruct_row_f32_avx2(
                    hr0, hr1, hr2, hr3, hr4, tr, elems,
                    w0, w1, w2, w3, w4, kPointOne);
            } else {
                for (int64_t i = 0; i < elems; ++i) {
                    float lo = (hr0[i] * w0 + hr1[i] * w1) + hr2[i] * w2;
                    lo = (lo + hr3[i] * w3) + hr4[i] * w4;
                    tr[i] = tr[i] + lo;
                }
            }
        } else {
            float total = 0.0f;
            for (int64_t k = first; k < last; ++k) {
                total += wt[k];
            }
            for (int64_t x = 0; x < width; ++x) {
                for (int64_t c = 0; c < channels; ++c) {
                    float lo = 0.0f;
                    for (int64_t k = first; k < last; ++k) {
                        lo += read_f32(scratch, top + k - origin, x, c) * wt[k];
                    }
                    lo /= total;
                    write_f32(target, y, x, c, read_f32(target, y, x, c) + lo);
                }
            }
        }
    }
}

void of_pyr_output_f32_cpp(
    const ArrayView& source,
    const ArrayView& output,
    bool is_u8,
    int64_t start,
    int64_t stop
) {
    if (start >= stop || source.shape[1] == 0) {
        return;
    }
    const int64_t width = source.shape[1];
    const int64_t channels = source.shape[2];
    const bool packed = (source.stride[2] == 1 && source.stride[1] == channels
                         && output.stride[2] == 1 && output.stride[1] == channels);
    const int64_t elems = width * channels;
    const bool use_avx2_out = packed && simd::use_simd() && elems >= 8;

    for (int64_t y = start; y < stop; ++y) {
        if (packed) {
            const float* sr = static_cast<const float*>(source.data) + y * source.stride[0];
            const uint64_t src_row_bytes = static_cast<uint64_t>(elems) * sizeof(float);
            if (is_u8) {
                uint8_t* dr = static_cast<uint8_t*>(output.data) + y * output.stride[0];
                if (use_avx2_out && !byte_ranges_overlap(dr, static_cast<uint64_t>(elems), sr, src_row_bytes)) {
                    simd::pyr_output_f32_to_u8_row_avx2(sr, dr, elems);
                } else {
                    for (int64_t i = 0; i < elems; ++i) {
                        const float v = sr[i] < 0.0f ? 0.0f : (sr[i] > 1.0f ? 1.0f : sr[i]);
                        dr[i] = static_cast<uint8_t>(static_cast<int32_t>(v * kF65535) >> 8);
                    }
                }
            } else {
                float* dr = static_cast<float*>(output.data) + y * output.stride[0];
                if (use_avx2_out && (dr == sr || !byte_ranges_overlap(dr, src_row_bytes, sr, src_row_bytes))) {
                    simd::pyr_output_f32_to_f32_row_avx2(sr, dr, elems);
                } else {
                    for (int64_t i = 0; i < elems; ++i) {
                        const float v = sr[i] < 0.0f ? 0.0f : (sr[i] > 1.0f ? 1.0f : sr[i]);
                        dr[i] = std::nearbyintf(v * kF65535) * kInv257;
                    }
                }
            }
        } else {
            for (int64_t x = 0; x < width; ++x) {
                for (int64_t c = 0; c < channels; ++c) {
                    const float s = read_f32(source, y, x, c);
                    const float v = s < 0.0f ? 0.0f : (s > 1.0f ? 1.0f : s);
                    const float code = v * kF65535;
                    if (is_u8) {
                        const int64_t off = y * output.stride[0] + x * output.stride[1] + c * output.stride[2];
                        static_cast<uint8_t*>(output.data)[off] =
                            static_cast<uint8_t>(static_cast<int32_t>(code) >> 8);
                    } else {
                        write_f32(output, y, x, c, std::nearbyintf(code) * kInv257);
                    }
                }
            }
        }
    }
}

namespace {

constexpr int64_t kRingDownBand = 32;
constexpr int64_t kRingUpBand = 64;

inline int pyr_threads(int64_t pixels, int num_threads) {
    if (num_threads <= 1 || pixels < 196608) {
        return 1;
    }
    const int64_t wanted = pixels / 131072;
    return static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(num_threads, wanted)));
}

inline int64_t down_ring_band(int64_t , int ) {
    return kRingDownBand;
}

inline int64_t up_ring_band(int64_t , int ) {
    return kRingUpBand;
}

inline int iir_axis_threads(int64_t pixels, int axis, int num_threads) {
    if (num_threads <= 1) {
        return 1;
    }
    int64_t wanted = 1;
    if (axis != 0) {
        wanted = pixels / (128 * 1024);
    } else if (pixels >= 256 * 1024) {
        wanted = pixels / (128 * 1024);
    }
    return static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(num_threads, wanted)));
}

struct RowRingCache {
    float* base = nullptr;
    int64_t row_stride = 0;
    int slots = 0;
    int64_t cached_y[5] = {-1, -1, -1, -1, -1};

    void init(float* buf, int64_t stride, int n_slots) {
        base = buf;
        row_stride = stride;
        slots = n_slots;
        for (int i = 0; i < 5; ++i) {
            cached_y[i] = -1;
        }
    }

    template <typename ComputeFn>
    float* get(int64_t sy, ComputeFn&& compute_row) {
        const int slot = static_cast<int>(sy % slots);
        float* ptr = base + static_cast<int64_t>(slot) * row_stride;
        if (cached_y[slot] != sy) {
            compute_row(sy, ptr);
            cached_y[slot] = sy;
        }
        return ptr;
    }
};

inline ArrayView make_one_row_f32_view(float* ptr, int64_t width, int64_t channels) {
    ArrayView v{};
    v.data = ptr;
    v.shape[0] = 1;
    v.shape[1] = width;
    v.shape[2] = channels;
    v.stride[0] = width * channels;
    v.stride[1] = channels;
    v.stride[2] = 1;
    v.ndim = 3;
    v.itemsize = sizeof(float);
    v.is_signed = true;
    v.is_float = true;
    return v;
}

template <bool ScaledRaw>
void parallel_down_ring(
    const ArrayView& source,
    const ArrayView& output,
    float* scratch_pool,
    int64_t scratch_stride_floats,
    float factor,
    int num_threads
) {
    const int64_t height = source.shape[0];
    const int64_t out_h = output.shape[0];
    const int64_t out_w = output.shape[1];
    const int64_t channels = output.shape[2];
    if (height <= 0 || out_h <= 0 || out_w <= 0) {
        return;
    }
    const bool out_packed = (output.stride[2] == 1 && output.stride[1] == channels);
    const int64_t elems = out_w * channels;
    const int threads = pyr_threads(height * source.shape[1], num_threads);
    const int64_t band = down_ring_band(out_h, threads);

    parallel_bands_indexed(out_h, band, threads, [&](int slot, int64_t start, int64_t stop) {
        RowRingCache ring;
        ring.init(scratch_pool + static_cast<int64_t>(slot) * scratch_stride_floats, elems, 4);
        auto compute_h = [&](int64_t sy, float* dst_row) {
            const ArrayView one = make_one_row_f32_view(dst_row, out_w, channels);
            down_horizontal_impl<ScaledRaw>(source, one, sy, 1, factor);
        };
        for (int64_t y = start; y < stop; ++y) {
            const float* p0 = ring.get(clamp_idx(2 * y - 1, height - 1), compute_h);
            const float* p1 = ring.get(clamp_idx(2 * y, height - 1), compute_h);
            const float* p2 = ring.get(clamp_idx(2 * y + 1, height - 1), compute_h);
            const float* p3 = ring.get(clamp_idx(2 * y + 2, height - 1), compute_h);
            if (out_packed) {
                float* dst = static_cast<float*>(output.data) + y * output.stride[0];
                if (simd::use_simd() && elems >= 8) {
                    simd::pyr_down_vertical_row_f32_avx2(p0, p1, p2, p3, dst, elems, kD0, kD1);
                } else {
                    for (int64_t i = 0; i < elems; ++i) {
                        float v = p0[i] * kD0;
                        v += p1[i] * kD1;
                        v += p2[i] * kD1;
                        dst[i] = v + p3[i] * kD0;
                    }
                }
            } else {
                for (int64_t x = 0; x < out_w; ++x) {
                    for (int64_t c = 0; c < channels; ++c) {
                        const int64_t idx = x * channels + c;
                        float v = p0[idx] * kD0;
                        v += p1[idx] * kD1;
                        v += p2[idx] * kD1;
                        write_f32(output, y, x, c, v + p3[idx] * kD0);
                    }
                }
            }
        }
    });
}

void up_horiz_3c_span(
    const float* sr,
    float* dr,
    int64_t coarse_w,
    int64_t out_w,
    int64_t x_start,
    int64_t x_stop
) {
    const int64_t ix_start = std::min(out_w, int64_t{4});
    const int64_t raw_stop = (coarse_w >= 3) ? std::min(out_w, 2 * (coarse_w - 2)) : ix_start;
    const int64_t pair_stop = ix_start + (std::max(int64_t{0}, raw_stop - ix_start) & ~int64_t{1});

    const int64_t left_end = std::min(x_stop, ix_start);
    for (int64_t x = x_start; x < left_end; ++x) {
        const float* w = (x & 1) ? kOddWeights : kEvenWeights;
        const int64_t left = x / 2 - 2;
        const int64_t first = std::max(int64_t{0}, -left);
        const int64_t last = std::min(int64_t{5}, coarse_w - left);
        float total = 0.0f;
        for (int64_t k = first; k < last; ++k) total += w[k];
        for (int64_t c = 0; c < 3; ++c) {
            float val = 0.0f;
            for (int64_t k = first; k < last; ++k) {
                val += sr[(left + k) * 3 + c] * w[k];
            }
            dr[x * 3 + c] = val / total;
        }
    }

    const int64_t mid_start = std::max(x_start, ix_start);
    const int64_t mid_stop = std::min(x_stop, pair_stop);
    if (mid_stop > mid_start) {
        const int64_t even_start = ix_start + ((mid_start - ix_start) & ~int64_t{1});
        const int64_t even_stop = std::min(pair_stop, ix_start + (((mid_stop - ix_start) + 1) & ~int64_t{1}));
        if (simd::use_simd() && (even_stop - even_start) >= 4) {
            simd::pyr_up_horiz_3c_row_avx2(sr, dr, even_start, even_stop, kE0, kE1, kE2, kE3);
        } else {
            for (int64_t x = even_start; x < even_stop; x += 2) {
                const float* p = sr + (x / 2 - 2) * 3;
                float* d0 = dr + x * 3;
                float* d1 = dr + (x + 1) * 3;
                for (int64_t c = 0; c < 3; ++c) {
                    float ve = (p[c] * kE0 + p[3 + c] * kE1) + p[6 + c] * kE2;
                    d0[c] = (ve + p[9 + c] * kE3) + 0.0f;
                    float vo = (0.0f + p[3 + c] * kE3) + p[6 + c] * kE2;
                    d1[c] = (vo + p[9 + c] * kE1) + p[12 + c] * kE0;
                }
            }
        }
    }

    const int64_t right_start = std::max(x_start, pair_stop);
    for (int64_t x = right_start; x < x_stop; ++x) {
        const float* w = (x & 1) ? kOddWeights : kEvenWeights;
        const int64_t left = x / 2 - 2;
        const int64_t first = std::max(int64_t{0}, -left);
        const int64_t last = std::min(int64_t{5}, coarse_w - left);
        float total = 0.0f;
        for (int64_t k = first; k < last; ++k) total += w[k];
        for (int64_t c = 0; c < 3; ++c) {
            float val = 0.0f;
            for (int64_t k = first; k < last; ++k) {
                val += sr[(left + k) * 3 + c] * w[k];
            }
            dr[x * 3 + c] = val / total;
        }
    }
}

template <bool ScaledRaw>
void synth_scalar_row(
    const float* const* hr_ptrs,
    int64_t first_k,
    int64_t last_k,
    const float* wt,
    const ArrayView& src_view,
    const ArrayView* dst_detail,
    uint16_t* w_row,
    uint16_t* best_row,
    uint16_t* win_row,
    int64_t y,
    int64_t height,
    int64_t width,
    int64_t channels,
    float factor,
    bool write_detail,
    bool unfiltered_merge,
    bool first_frame,
    uint16_t index,
    int noise_floor = 0
) {
    const bool y_border = (height > 2) && (y == 0 || y == height - 1);
    const bool use_soft = (noise_floor > 0 && !first_frame && index > 0);
    const float inv = use_soft ? (1.0f / static_cast<float>(static_cast<uint32_t>(index) + 1u)) : 0.0f;
    float total = 0.0f;
    for (int64_t k = first_k; k < last_k; ++k) {
        total += wt[k];
    }
    for (int64_t x = 0; x < width; ++x) {
        const bool is_border = y_border || (width > 2 && (x == 0 || x == width - 1));
        float vals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float strength = 0.0f;
        for (int64_t c = 0; c < channels; ++c) {
            float lower = 0.0f;
            for (int64_t k = first_k; k < last_k; ++k) {
                lower += hr_ptrs[k][x * channels + c] * wt[k];
            }
            lower /= total;
            const float sample = ScaledRaw
                ? read_raw_scaled(src_view, y, x, c, factor)
                : read_f32(src_view, y, x, c);
            const float value = sample - lower;
            if (c < 4) vals[c] = value;
            if (write_detail && !unfiltered_merge) {
                write_f32(*dst_detail, y, x, c, value);
            }
            if (c < 3) {
                strength += std::abs(value);
            }
        }
        const uint16_t wval = encode_weight(strength, channels, is_border);
        if (unfiltered_merge) {
            const uint16_t prev = best_row[x];
            const bool soft = use_soft && pyr_soft_tie(wval, prev, noise_floor);
            if (first_frame || soft || wval > prev) {
                if (first_frame || !soft || wval > prev) {
                    best_row[x] = wval;
                    if (win_row != nullptr) {
                        win_row[x] = index;
                    }
                }
                for (int64_t c = 0; c < channels; ++c) {
                    if (soft) {
                        const float cur = read_f32(*dst_detail, y, x, c);
                        write_f32(*dst_detail, y, x, c, cur + (vals[c] - cur) * inv);
                    } else {
                        write_f32(*dst_detail, y, x, c, vals[c]);
                    }
                }
            }
        } else if (w_row != nullptr) {
            w_row[x] = wval;
        }
    }
}

}

int64_t of_pyr_worker_scratch_floats(int64_t , int64_t width, int64_t channels) {
    const int64_t cw = (width + 1) / 2;
    const int64_t need = std::max(int64_t{4} * cw * channels, int64_t{5} * width * channels);
    return ((need + 15) & ~int64_t{15}) + 16;
}

void of_pyr_normalize_parallel_cpp(
    const ArrayView& source,
    const ArrayView& output,
    float factor,
    int num_threads
) {
    const int64_t height = output.shape[0];
    const int64_t width = output.shape[1];
    const int64_t channels = output.shape[2];
    if (height <= 0 || width <= 0) {
        return;
    }
    const bool s_packed = (source.ndim == 2)
        ? (channels == 1 && source.stride[1] == 1)
        : (source.stride[2] == 1 && source.stride[1] == channels);
    const bool o_packed = (output.stride[2] == 1 && output.stride[1] == channels);
    const int64_t elems = width * channels;
    const int threads = pyr_threads(height * width, num_threads);

    parallel_bands(height, 64, threads, [&](int64_t start, int64_t stop) {
        for (int64_t y = start; y < stop; ++y) {
            if (s_packed && o_packed && !source.is_float
                    && (source.itemsize == 1 || source.itemsize == 2 || (source.itemsize == 4 && source.is_signed))) {
                float* dr = static_cast<float*>(output.data) + y * output.stride[0];
                if (source.itemsize == 1) {
                    const uint8_t* sr = static_cast<const uint8_t*>(source.data) + y * source.stride[0];
                    for (int64_t i = 0; i < elems; ++i) {
                        dr[i] = static_cast<float>(sr[i]) * factor;
                    }
                } else if (source.itemsize == 2) {
                    const uint16_t* sr = static_cast<const uint16_t*>(source.data) + y * source.stride[0];
                    for (int64_t i = 0; i < elems; ++i) {
                        dr[i] = static_cast<float>(sr[i]) * factor;
                    }
                } else {
                    const int32_t* sr = static_cast<const int32_t*>(source.data) + y * source.stride[0];
                    for (int64_t i = 0; i < elems; ++i) {
                        dr[i] = static_cast<float>(sr[i]) * factor;
                    }
                }
            } else {
                for (int64_t x = 0; x < width; ++x) {
                    for (int64_t c = 0; c < channels; ++c) {
                        write_f32(output, y, x, c, read_raw_scaled(source, y, x, c, factor));
                    }
                }
            }
        }
    });
}

void of_pyr_process_level0_raw_cpp(
    const ArrayView& source,
    const ArrayView& coarse0,
    const ArrayView& accumulator0,
    const ArrayView& best0,
    const ArrayView* weight0,
    uint16_t* winner,
    int64_t winner_sy,
    float* scratch_pool,
    int64_t scratch_stride_floats,
    float factor,
    bool first,
    uint16_t index,
    uint32_t q,
    uint32_t t,
    int64_t filter_count,
    int num_threads,
    int noise_floor
) {
    const int64_t height = source.shape[0];
    const int64_t width = source.shape[1];
    const int64_t channels = accumulator0.shape[2];
    const int64_t coarse_h = coarse0.shape[0];
    const int64_t coarse_w = coarse0.shape[1];
    if (height <= 0 || width <= 0) {
        return;
    }

    parallel_down_ring<true>(source, coarse0, scratch_pool, scratch_stride_floats, factor, num_threads);

    const int64_t elems = width * channels;
    const int threads = pyr_threads(height * width, num_threads);
    const int64_t up_band = up_ring_band(height, threads);
    const bool packed3 = (channels == 3 && source.ndim == 3
                          && source.stride[2] == 1 && source.stride[1] == 3
                          && accumulator0.stride[2] == 1 && accumulator0.stride[1] == 3
                          && coarse0.stride[2] == 1 && coarse0.stride[1] == 3
                          && (source.itemsize == 1 || source.itemsize == 2));
    const bool use_avx2_3c = packed3 && simd::use_avx2() && width >= 8;
    const bool raw_u8 = (source.itemsize == 1);
    uint16_t* best_base = static_cast<uint16_t*>(best0.data);
    const int64_t best_sy = best0.stride[0];

    if (q == 0 && (first || weight0 == nullptr)) {
        parallel_bands_indexed(height, up_band, threads, [&](int slot, int64_t start, int64_t stop) {
            RowRingCache ring;
            ring.init(scratch_pool + static_cast<int64_t>(slot) * scratch_stride_floats, elems, 5);
            auto compute_u = [&](int64_t cy, float* dst_row) {
                const ArrayView one = make_one_row_f32_view(dst_row, width, channels);
                up_horizontal_impl(coarse0, one, cy, 1);
            };
            for (int64_t y = start; y < stop; ++y) {
                const int64_t top = y / 2 - 2;
                const int odd = static_cast<int>(y & 1);
                const int64_t first_k = std::max(int64_t{0}, -top);
                const int64_t last_k = std::min(int64_t{5}, coarse_h - top);
                const bool y_border = (height > 2) && (y == 0 || y == height - 1);
                uint16_t* br = best_base + y * best_sy;
                uint16_t* win_r = (winner != nullptr) ? (winner + y * winner_sy) : nullptr;

                if (first_k == 0 && last_k == 5 && use_avx2_3c && (first || noise_floor <= 0 || index == 0)) {
                    if (!first && y_border) {
                        continue;
                    }
                    const float* hr0 = odd ? ring.base : ring.get(top, compute_u);
                    const float* hr1 = ring.get(top + 1, compute_u);
                    const float* hr2 = ring.get(top + 2, compute_u);
                    const float* hr3 = ring.get(top + 3, compute_u);
                    const float* hr4 = odd ? ring.get(top + 4, compute_u) : ring.base;
                    const void* raw_r = raw_u8
                        ? static_cast<const void*>(static_cast<const uint8_t*>(source.data) + y * source.stride[0])
                        : static_cast<const void*>(static_cast<const uint16_t*>(source.data) + y * source.stride[0]);
                    float* acc_r = static_cast<float*>(accumulator0.data) + y * accumulator0.stride[0];
                    simd::pyr_level0_unfiltered_merge_3c_from_raw_avx2(
                        hr0, hr1, hr2, hr3, hr4, raw_r, raw_u8, acc_r, br, win_r,
                        width, factor, index, first,
                        odd ? 0.0f : kE0, odd ? kE3 : kE1, kE2, odd ? kE1 : kE3, odd ? kE0 : 0.0f,
                        kPointOne, kWScale, y_border);
                } else {
                    const float* hr_ptrs[5] = {};
                    for (int64_t k = first_k; k < last_k; ++k) {
                        hr_ptrs[k] = ring.get(top + k, compute_u);
                    }
                    synth_scalar_row<true>(
                        hr_ptrs, first_k, last_k, odd ? kOddWeights : kEvenWeights,
                        source, &accumulator0, nullptr, br, win_r,
                        y, height, width, channels, factor, true, true, first, index, noise_floor);
                }
            }
        });
        return;
    }

    if (first) {
        parallel_bands_indexed(height, up_band, threads, [&](int slot, int64_t start, int64_t stop) {
            RowRingCache ring;
            ring.init(scratch_pool + static_cast<int64_t>(slot) * scratch_stride_floats, elems, 5);
            auto compute_u = [&](int64_t cy, float* dst_row) {
                const ArrayView one = make_one_row_f32_view(dst_row, width, channels);
                up_horizontal_impl(coarse0, one, cy, 1);
            };
            for (int64_t y = start; y < stop; ++y) {
                if (winner != nullptr) {
                    std::fill_n(winner + y * winner_sy, width, index);
                }
                const int64_t top = y / 2 - 2;
                const int odd = static_cast<int>(y & 1);
                const int64_t first_k = std::max(int64_t{0}, -top);
                const int64_t last_k = std::min(int64_t{5}, coarse_h - top);
                const bool y_border = (height > 2) && (y == 0 || y == height - 1);

                if (!odd && y + 1 < stop && !y_border
                        && !(height > 2 && y + 1 == height - 1)
                        && first_k == 0 && last_k == 5 && use_avx2_3c) {
                    if (winner != nullptr) {
                        std::fill_n(winner + (y + 1) * winner_sy, width, index);
                    }
                    const float* hr0 = ring.get(top, compute_u);
                    const float* hr1 = ring.get(top + 1, compute_u);
                    const float* hr2 = ring.get(top + 2, compute_u);
                    const float* hr3 = ring.get(top + 3, compute_u);
                    const float* hr4 = ring.get(top + 4, compute_u);
                    const void* raw_e = raw_u8
                        ? static_cast<const void*>(static_cast<const uint8_t*>(source.data) + y * source.stride[0])
                        : static_cast<const void*>(static_cast<const uint16_t*>(source.data) + y * source.stride[0]);
                    const void* raw_o = raw_u8
                        ? static_cast<const void*>(static_cast<const uint8_t*>(source.data) + (y + 1) * source.stride[0])
                        : static_cast<const void*>(static_cast<const uint16_t*>(source.data) + (y + 1) * source.stride[0]);
                    float* acc_e = static_cast<float*>(accumulator0.data) + y * accumulator0.stride[0];
                    float* acc_o = static_cast<float*>(accumulator0.data) + (y + 1) * accumulator0.stride[0];
                    simd::pyr_level0_first_3c_pair_from_raw_avx2(
                        hr0, hr1, hr2, hr3, hr4, raw_e, raw_o, raw_u8,
                        acc_e, acc_o, best_base + y * best_sy, best_base + (y + 1) * best_sy,
                        width, factor, kE0, kE1, kE2, kE3, kPointOne, kWScale);
                    ++y;
                    continue;
                }

                uint16_t* br = best_base + y * best_sy;
                if (first_k == 0 && last_k == 5 && use_avx2_3c) {
                    const float* hr0 = odd ? ring.base : ring.get(top, compute_u);
                    const float* hr1 = ring.get(top + 1, compute_u);
                    const float* hr2 = ring.get(top + 2, compute_u);
                    const float* hr3 = ring.get(top + 3, compute_u);
                    const float* hr4 = odd ? ring.get(top + 4, compute_u) : ring.base;
                    const void* raw_r = raw_u8
                        ? static_cast<const void*>(static_cast<const uint8_t*>(source.data) + y * source.stride[0])
                        : static_cast<const void*>(static_cast<const uint16_t*>(source.data) + y * source.stride[0]);
                    float* acc_r = static_cast<float*>(accumulator0.data) + y * accumulator0.stride[0];
                    simd::pyr_level0_first_3c_from_raw_avx2(
                        hr0, hr1, hr2, hr3, hr4, raw_r, raw_u8, acc_r, br, width, factor,
                        odd ? 0.0f : kE0, odd ? kE3 : kE1, kE2, odd ? kE1 : kE3, odd ? kE0 : 0.0f,
                        kPointOne, kWScale, y_border);
                } else {
                    const float* hr_ptrs[5] = {};
                    for (int64_t k = first_k; k < last_k; ++k) {
                        hr_ptrs[k] = ring.get(top + k, compute_u);
                    }
                    synth_scalar_row<true>(
                        hr_ptrs, first_k, last_k, odd ? kOddWeights : kEvenWeights,
                        source, &accumulator0, br, nullptr, nullptr,
                        y, height, width, channels, factor, true, false, true, index);
                }
            }
            of_depth_axis_iir_cpp(
                best_base + start * best_sy, best_sy, nullptr, 0,
                best_base + start * best_sy, best_sy, stop - start,
                width, q, t, 0, 0, filter_count, 1, 1);
        });
        of_depth_axis_iir_cpp(
            best_base, best_sy, nullptr, 0, best_base, best_sy,
            height, width, q, t, 0, 0, filter_count, 0,
            iir_axis_threads(height * width, 0, num_threads));
        return;
    }

    uint16_t* w_base = static_cast<uint16_t*>(weight0->data);
    const int64_t w_sy = weight0->stride[0];

    parallel_bands_indexed(height, up_band, threads, [&](int slot, int64_t start, int64_t stop) {
        RowRingCache ring;
        ring.init(scratch_pool + static_cast<int64_t>(slot) * scratch_stride_floats, elems, 5);
        auto compute_u = [&](int64_t cy, float* dst_row) {
            const ArrayView one = make_one_row_f32_view(dst_row, width, channels);
            up_horizontal_impl(coarse0, one, cy, 1);
        };
        for (int64_t y = start; y < stop; ++y) {
            const bool y_border = (height > 2) && (y == 0 || y == height - 1);
            if (y_border) {
                std::memset(w_base + y * w_sy, 0, static_cast<size_t>(width) * sizeof(uint16_t));
                continue;
            }
            const int64_t top = y / 2 - 2;
            const int odd = static_cast<int>(y & 1);
            const int64_t first_k = std::max(int64_t{0}, -top);
            const int64_t last_k = std::min(int64_t{5}, coarse_h - top);

            if (!odd && y + 1 < stop && !(height > 2 && y + 1 == height - 1)
                    && first_k == 0 && last_k == 5 && use_avx2_3c) {
                const float* hr0 = ring.get(top, compute_u);
                const float* hr1 = ring.get(top + 1, compute_u);
                const float* hr2 = ring.get(top + 2, compute_u);
                const float* hr3 = ring.get(top + 3, compute_u);
                const float* hr4 = ring.get(top + 4, compute_u);
                const void* raw_e = raw_u8
                    ? static_cast<const void*>(static_cast<const uint8_t*>(source.data) + y * source.stride[0])
                    : static_cast<const void*>(static_cast<const uint16_t*>(source.data) + y * source.stride[0]);
                const void* raw_o = raw_u8
                    ? static_cast<const void*>(static_cast<const uint8_t*>(source.data) + (y + 1) * source.stride[0])
                    : static_cast<const void*>(static_cast<const uint16_t*>(source.data) + (y + 1) * source.stride[0]);
                simd::pyr_level0_weights_3c_pair_from_raw_avx2(
                    hr0, hr1, hr2, hr3, hr4, raw_e, raw_o, raw_u8,
                    w_base + y * w_sy, w_base + (y + 1) * w_sy,
                    width, factor, kE0, kE1, kE2, kE3, kPointOne, kWScale);
                ++y;
                continue;
            }

            uint16_t* wr = w_base + y * w_sy;
            if (first_k == 0 && last_k == 5 && use_avx2_3c) {
                const float* hr0 = odd ? ring.base : ring.get(top, compute_u);
                const float* hr1 = ring.get(top + 1, compute_u);
                const float* hr2 = ring.get(top + 2, compute_u);
                const float* hr3 = ring.get(top + 3, compute_u);
                const float* hr4 = odd ? ring.get(top + 4, compute_u) : ring.base;
                const void* raw_r = raw_u8
                    ? static_cast<const void*>(static_cast<const uint8_t*>(source.data) + y * source.stride[0])
                    : static_cast<const void*>(static_cast<const uint16_t*>(source.data) + y * source.stride[0]);
                simd::pyr_level0_weights_3c_f32_from_raw_avx2(
                    hr0, hr1, hr2, hr3, hr4, raw_r, raw_u8, wr, width, factor,
                    odd ? 0.0f : kE0, odd ? kE3 : kE1, kE2, odd ? kE1 : kE3, odd ? kE0 : 0.0f,
                    kPointOne, kWScale, false);
            } else {
                const float* hr_ptrs[5] = {};
                for (int64_t k = first_k; k < last_k; ++k) {
                    hr_ptrs[k] = ring.get(top + k, compute_u);
                }
                synth_scalar_row<true>(
                    hr_ptrs, first_k, last_k, odd ? kOddWeights : kEvenWeights,
                    source, nullptr, wr, nullptr, nullptr,
                    y, height, width, channels, factor, false, false, false, index);
            }
        }
        if (q > 0) {
            of_depth_axis_iir_cpp(
                w_base + start * w_sy, w_sy, nullptr, 0,
                w_base + start * w_sy, w_sy, stop - start,
                width, q, t, 0, 0, filter_count, 1, 1);
        }
    });

    if (q > 0) {
        of_depth_axis_iir_cpp(
            w_base, w_sy, nullptr, 0, w_base, w_sy,
            height, width, q, t, 0, 0, filter_count, 0,
            iir_axis_threads(height * width, 0, num_threads));
    }

    const bool use_soft = (noise_floor > 0 && index > 0);
    const float inv = use_soft ? (1.0f / static_cast<float>(static_cast<uint32_t>(index) + 1u)) : 0.0f;
    const bool simd_skip = !use_soft && simd::use_simd() && width >= 16;
    const int64_t num_blks = (width + 63) / 64;

    parallel_bands_indexed(height, kRingUpBand, threads, [&](int slot, int64_t band_start, int64_t band_stop) {
        float* worker_buf = scratch_pool + static_cast<int64_t>(slot) * scratch_stride_floats;

        if (!use_soft && use_avx2_3c && num_blks <= 256) {
            for (int64_t s0 = band_start; s0 < band_stop; s0 += 16) {
                const int64_t s1 = std::min(band_stop, s0 + 16);
                const int n_rows = static_cast<int>(s1 - s0);
                uint16_t row_active_bits = 0;
                uint64_t band_blks[4] = {0, 0, 0, 0};
                uint64_t row_blks[16][4] = {};

                for (int r = 0; r < n_rows; ++r) {
                    const int64_t y = s0 + r;
                    const uint16_t* wr = w_base + y * w_sy;
                    const uint16_t* br = best_base + y * best_sy;
                    bool any_r = false;
                    for (int64_t blk = 0; blk < num_blks; ++blk) {
                        const int64_t bx = blk * 64;
                        const int64_t bw = std::min<int64_t>(64, width - bx);
                        bool blk_gt = false;
                        if (bw >= 16) {
                            blk_gt = simd::pyr_any_gt_u16_avx2(wr + bx, br + bx, bw);
                        } else {
                            for (int64_t k = 0; k < bw; ++k) {
                                if (wr[bx + k] > br[bx + k]) {
                                    blk_gt = true;
                                    break;
                                }
                            }
                        }
                        if (blk_gt) {
                            any_r = true;
                            const uint64_t bit = uint64_t{1} << (blk & 63);
                            band_blks[blk >> 6] |= bit;
                            row_blks[r][blk >> 6] |= bit;
                        }
                    }
                    if (any_r) {
                        row_active_bits |= static_cast<uint16_t>(1u << r);
                    }
                }
                if (row_active_bits == 0) {
                    continue;
                }

                RowRingCache ring;
                ring.init(worker_buf, elems, 5);
                auto compute_u_spans = [&](int64_t cy, float* dst_row) {
                    const float* sr = static_cast<const float*>(coarse0.data) + cy * coarse0.stride[0];
                    int64_t blk = 0;
                    while (blk < num_blks) {
                        if (((band_blks[blk >> 6] >> (blk & 63)) & 1u) == 0u) {
                            ++blk;
                            continue;
                        }
                        const int64_t b_start = blk;
                        while (blk < num_blks && ((band_blks[blk >> 6] >> (blk & 63)) & 1u) != 0u) {
                            ++blk;
                        }
                        up_horiz_3c_span(sr, dst_row, coarse_w, width,
                                         b_start * 64, std::min(width, blk * 64));
                    }
                };

                for (int r = 0; r < n_rows; ++r) {
                    if (((row_active_bits >> r) & 1u) == 0u) {
                        continue;
                    }
                    const int64_t y = s0 + r;
                    const int64_t top = y / 2 - 2;
                    const int odd = static_cast<int>(y & 1);
                    const int64_t first_k = std::max(int64_t{0}, -top);
                    const int64_t last_k = std::min(int64_t{5}, coarse_h - top);
                    const uint16_t* wr = w_base + y * w_sy;
                    uint16_t* br = best_base + y * best_sy;
                    uint16_t* win_r = (winner != nullptr) ? (winner + y * winner_sy) : nullptr;

                    if (first_k == 0 && last_k == 5) {
                        const float* hr0 = odd ? ring.base : ring.get(top, compute_u_spans);
                        const float* hr1 = ring.get(top + 1, compute_u_spans);
                        const float* hr2 = ring.get(top + 2, compute_u_spans);
                        const float* hr3 = ring.get(top + 3, compute_u_spans);
                        const float* hr4 = odd ? ring.get(top + 4, compute_u_spans) : ring.base;
                        const void* raw_r = raw_u8
                            ? static_cast<const void*>(static_cast<const uint8_t*>(source.data) + y * source.stride[0])
                            : static_cast<const void*>(static_cast<const uint16_t*>(source.data) + y * source.stride[0]);
                        float* acc_r = static_cast<float*>(accumulator0.data) + y * accumulator0.stride[0];
                        const float w0 = odd ? 0.0f : kE0;
                        const float w1 = odd ? kE3 : kE1;
                        const float w2 = kE2;
                        const float w3 = odd ? kE1 : kE3;
                        const float w4 = odd ? kE0 : 0.0f;

                        int64_t blk = 0;
                        while (blk < num_blks) {
                            if (((row_blks[r][blk >> 6] >> (blk & 63)) & 1u) == 0u) {
                                ++blk;
                                continue;
                            }
                            const int64_t b_start = blk;
                            while (blk < num_blks && ((row_blks[r][blk >> 6] >> (blk & 63)) & 1u) != 0u) {
                                ++blk;
                            }
                            simd::pyr_level0_merge_3c_span_avx2(
                                wr, br, win_r, hr0, hr1, hr2, hr3, hr4, raw_r, raw_u8, acc_r,
                                b_start * 64, std::min(width, blk * 64),
                                factor, index, false, w0, w1, w2, w3, w4, kPointOne);
                        }
                    } else {
                        const float* wt = odd ? kOddWeights : kEvenWeights;
                        const float* hr_ptrs[5] = {};
                        for (int64_t k = first_k; k < last_k; ++k) {
                            hr_ptrs[k] = ring.get(top + k, compute_u_spans);
                        }
                        float total = 0.0f;
                        for (int64_t k = first_k; k < last_k; ++k) total += wt[k];
                        for (int64_t x = 0; x < width; ++x) {
                            const uint16_t wval = wr[x];
                            if (wval <= br[x]) continue;
                            br[x] = wval;
                            if (win_r != nullptr) win_r[x] = index;
                            for (int64_t c = 0; c < 3; ++c) {
                                float lower = 0.0f;
                                for (int64_t k = first_k; k < last_k; ++k) {
                                    lower += hr_ptrs[k][x * 3 + c] * wt[k];
                                }
                                lower /= total;
                                const float sample = read_raw_scaled(source, y, x, c, factor);
                                write_f32(accumulator0, y, x, c, sample - lower);
                            }
                        }
                    }
                }
            }
            return;
        }

        RowRingCache ring;
        ring.init(worker_buf, elems, 5);
        auto compute_u = [&](int64_t cy, float* dst_row) {
            const ArrayView one = make_one_row_f32_view(dst_row, width, channels);
            up_horizontal_impl(coarse0, one, cy, 1);
        };
        for (int64_t y = band_start; y < band_stop; ++y) {
            const uint16_t* wr = w_base + y * w_sy;
            uint16_t* br = best_base + y * best_sy;
            bool row_active = false;
            if (simd_skip) {
                row_active = simd::pyr_any_gt_u16_avx2(wr, br, width);
            } else {
                for (int64_t x = 0; x < width; ++x) {
                    if (wr[x] > br[x] || (use_soft && pyr_soft_tie(wr[x], br[x], noise_floor))) {
                        row_active = true;
                        break;
                    }
                }
            }
            if (!row_active) {
                continue;
            }
            const int64_t top = y / 2 - 2;
            const int odd = static_cast<int>(y & 1);
            const float* wt = odd ? kOddWeights : kEvenWeights;
            const int64_t first_k = std::max(int64_t{0}, -top);
            const int64_t last_k = std::min(int64_t{5}, coarse_h - top);
            uint16_t* win_r = (winner != nullptr) ? (winner + y * winner_sy) : nullptr;
            const float* hr_ptrs[5] = {};
            for (int64_t k = first_k; k < last_k; ++k) {
                hr_ptrs[k] = ring.get(top + k, compute_u);
            }
            float total = 0.0f;
            for (int64_t k = first_k; k < last_k; ++k) total += wt[k];
            for (int64_t x = 0; x < width; ++x) {
                const uint16_t wval = wr[x];
                const uint16_t prev = br[x];
                const bool soft = use_soft && pyr_soft_tie(wval, prev, noise_floor);
                if (!soft && wval <= prev) continue;
                if (!soft || wval > prev) {
                    br[x] = wval;
                    if (win_r != nullptr) win_r[x] = index;
                }
                for (int64_t c = 0; c < channels; ++c) {
                    float lower = 0.0f;
                    for (int64_t k = first_k; k < last_k; ++k) {
                        lower += hr_ptrs[k][x * channels + c] * wt[k];
                    }
                    lower /= total;
                    const float sample = read_raw_scaled(source, y, x, c, factor);
                    const float d = sample - lower;
                    if (soft) {
                        const float cur = read_f32(accumulator0, y, x, c);
                        write_f32(accumulator0, y, x, c, cur + (d - cur) * inv);
                    } else {
                        write_f32(accumulator0, y, x, c, d);
                    }
                }
            }
        }
    });
}

void of_pyr_process_level_f32_cpp(
    const ArrayView& fine,
    const ArrayView& coarse,
    const ArrayView& accumulator,
    const ArrayView& best,
    const ArrayView* weight,
    uint16_t* winner,
    int64_t winner_sy,
    float* scratch_pool,
    int64_t scratch_stride_floats,
    bool first,
    uint16_t index,
    uint32_t q,
    uint32_t t,
    int64_t filter_count,
    int num_threads,
    int noise_floor
) {
    const int64_t height = fine.shape[0];
    const int64_t width = fine.shape[1];
    const int64_t channels = fine.shape[2];
    const int64_t coarse_h = coarse.shape[0];
    if (height <= 0 || width <= 0) {
        return;
    }

    parallel_down_ring<false>(fine, coarse, scratch_pool, scratch_stride_floats, 1.0f, num_threads);

    const int64_t elems = width * channels;
    const int threads = pyr_threads(height * width, num_threads);
    const int64_t up_band = up_ring_band(height, threads);
    const bool packed3 = (channels == 3
                          && fine.stride[2] == 1 && fine.stride[1] == 3
                          && accumulator.stride[2] == 1 && accumulator.stride[1] == 3
                          && coarse.stride[2] == 1 && coarse.stride[1] == 3);
    const bool use_avx2_3c = packed3 && simd::use_avx2() && width >= 8;
    uint16_t* best_base = static_cast<uint16_t*>(best.data);
    const int64_t best_sy = best.stride[0];

    if (q == 0 && (first || weight == nullptr)) {
        parallel_bands_indexed(height, up_band, threads, [&](int slot, int64_t start, int64_t stop) {
            RowRingCache ring;
            ring.init(scratch_pool + static_cast<int64_t>(slot) * scratch_stride_floats, elems, 5);
            auto compute_u = [&](int64_t cy, float* dst_row) {
                const ArrayView one = make_one_row_f32_view(dst_row, width, channels);
                up_horizontal_impl(coarse, one, cy, 1);
            };
            for (int64_t y = start; y < stop; ++y) {
                const int64_t top = y / 2 - 2;
                const int odd = static_cast<int>(y & 1);
                const int64_t first_k = std::max(int64_t{0}, -top);
                const int64_t last_k = std::min(int64_t{5}, coarse_h - top);
                const bool y_border = (height > 2) && (y == 0 || y == height - 1);
                uint16_t* br = best_base + y * best_sy;
                uint16_t* win_r = (winner != nullptr) ? (winner + y * winner_sy) : nullptr;

                if (first_k == 0 && last_k == 5 && use_avx2_3c && (first || noise_floor <= 0 || index == 0)) {
                    if (!first && y_border) {
                        continue;
                    }
                    const float* hr0 = odd ? ring.base : ring.get(top, compute_u);
                    const float* hr1 = ring.get(top + 1, compute_u);
                    const float* hr2 = ring.get(top + 2, compute_u);
                    const float* hr3 = ring.get(top + 3, compute_u);
                    const float* hr4 = odd ? ring.get(top + 4, compute_u) : ring.base;
                    const float* fine_r = static_cast<const float*>(fine.data) + y * fine.stride[0];
                    float* acc_r = static_cast<float*>(accumulator.data) + y * accumulator.stride[0];
                    simd::pyr_detail_unfiltered_merge_3c_f32_avx2(
                        hr0, hr1, hr2, hr3, hr4, fine_r, acc_r, br, win_r,
                        width, index, first,
                        odd ? 0.0f : kE0, odd ? kE3 : kE1, kE2, odd ? kE1 : kE3, odd ? kE0 : 0.0f,
                        kPointOne, kWScale, y_border);
                } else {
                    const float* hr_ptrs[5] = {};
                    for (int64_t k = first_k; k < last_k; ++k) {
                        hr_ptrs[k] = ring.get(top + k, compute_u);
                    }
                    synth_scalar_row<false>(
                        hr_ptrs, first_k, last_k, odd ? kOddWeights : kEvenWeights,
                        fine, &accumulator, nullptr, br, win_r,
                        y, height, width, channels, 1.0f, true, true, first, index, noise_floor);
                }
            }
        });
        return;
    }

    if (first) {
        parallel_bands_indexed(height, up_band, threads, [&](int slot, int64_t start, int64_t stop) {
            RowRingCache ring;
            ring.init(scratch_pool + static_cast<int64_t>(slot) * scratch_stride_floats, elems, 5);
            auto compute_u = [&](int64_t cy, float* dst_row) {
                const ArrayView one = make_one_row_f32_view(dst_row, width, channels);
                up_horizontal_impl(coarse, one, cy, 1);
            };
            for (int64_t y = start; y < stop; ++y) {
                if (winner != nullptr) {
                    std::fill_n(winner + y * winner_sy, width, index);
                }
                const int64_t top = y / 2 - 2;
                const int odd = static_cast<int>(y & 1);
                const int64_t first_k = std::max(int64_t{0}, -top);
                const int64_t last_k = std::min(int64_t{5}, coarse_h - top);
                const bool y_border = (height > 2) && (y == 0 || y == height - 1);

                if (!odd && y + 1 < stop && !y_border
                        && !(height > 2 && y + 1 == height - 1)
                        && first_k == 0 && last_k == 5 && use_avx2_3c) {
                    if (winner != nullptr) {
                        std::fill_n(winner + (y + 1) * winner_sy, width, index);
                    }
                    const float* hr0 = ring.get(top, compute_u);
                    const float* hr1 = ring.get(top + 1, compute_u);
                    const float* hr2 = ring.get(top + 2, compute_u);
                    const float* hr3 = ring.get(top + 3, compute_u);
                    const float* hr4 = ring.get(top + 4, compute_u);
                    const float* fe = static_cast<const float*>(fine.data) + y * fine.stride[0];
                    const float* fo = static_cast<const float*>(fine.data) + (y + 1) * fine.stride[0];
                    float* ae = static_cast<float*>(accumulator.data) + y * accumulator.stride[0];
                    float* ao = static_cast<float*>(accumulator.data) + (y + 1) * accumulator.stride[0];
                    simd::pyr_detail_first_3c_pair_f32_avx2(
                        hr0, hr1, hr2, hr3, hr4, fe, fo, ae, ao,
                        best_base + y * best_sy, best_base + (y + 1) * best_sy,
                        width, kE0, kE1, kE2, kE3, kPointOne, kWScale);
                    ++y;
                    continue;
                }

                uint16_t* br = best_base + y * best_sy;
                if (first_k == 0 && last_k == 5 && use_avx2_3c) {
                    const float* hr0 = odd ? ring.base : ring.get(top, compute_u);
                    const float* hr1 = ring.get(top + 1, compute_u);
                    const float* hr2 = ring.get(top + 2, compute_u);
                    const float* hr3 = ring.get(top + 3, compute_u);
                    const float* hr4 = odd ? ring.get(top + 4, compute_u) : ring.base;
                    const float* fr = static_cast<const float*>(fine.data) + y * fine.stride[0];
                    float* ar = static_cast<float*>(accumulator.data) + y * accumulator.stride[0];
                    simd::pyr_detail_first_3c_f32_avx2(
                        hr0, hr1, hr2, hr3, hr4, fr, ar, br, width,
                        odd ? 0.0f : kE0, odd ? kE3 : kE1, kE2, odd ? kE1 : kE3, odd ? kE0 : 0.0f,
                        kPointOne, kWScale, y_border);
                } else {
                    const float* hr_ptrs[5] = {};
                    for (int64_t k = first_k; k < last_k; ++k) {
                        hr_ptrs[k] = ring.get(top + k, compute_u);
                    }
                    synth_scalar_row<false>(
                        hr_ptrs, first_k, last_k, odd ? kOddWeights : kEvenWeights,
                        fine, &accumulator, br, nullptr, nullptr,
                        y, height, width, channels, 1.0f, true, false, true, index);
                }
            }
            of_depth_axis_iir_cpp(
                best_base + start * best_sy, best_sy, nullptr, 0,
                best_base + start * best_sy, best_sy, stop - start,
                width, q, t, 0, 0, filter_count, 1, 1);
        });
        of_depth_axis_iir_cpp(
            best_base, best_sy, nullptr, 0, best_base, best_sy,
            height, width, q, t, 0, 0, filter_count, 0,
            iir_axis_threads(height * width, 0, num_threads));
        return;
    }

    uint16_t* w_base = static_cast<uint16_t*>(weight->data);
    const int64_t w_sy = weight->stride[0];

    parallel_bands_indexed(height, up_band, threads, [&](int slot, int64_t start, int64_t stop) {
        RowRingCache ring;
        ring.init(scratch_pool + static_cast<int64_t>(slot) * scratch_stride_floats, elems, 5);
        auto compute_u = [&](int64_t cy, float* dst_row) {
            const ArrayView one = make_one_row_f32_view(dst_row, width, channels);
            up_horizontal_impl(coarse, one, cy, 1);
        };
        for (int64_t y = start; y < stop; ++y) {
            const int64_t top = y / 2 - 2;
            const int odd = static_cast<int>(y & 1);
            const int64_t first_k = std::max(int64_t{0}, -top);
            const int64_t last_k = std::min(int64_t{5}, coarse_h - top);
            const bool y_border = (height > 2) && (y == 0 || y == height - 1);

            if (!odd && y + 1 < stop && !y_border
                    && !(height > 2 && y + 1 == height - 1)
                    && first_k == 0 && last_k == 5 && use_avx2_3c) {
                const float* hr0 = ring.get(top, compute_u);
                const float* hr1 = ring.get(top + 1, compute_u);
                const float* hr2 = ring.get(top + 2, compute_u);
                const float* hr3 = ring.get(top + 3, compute_u);
                const float* hr4 = ring.get(top + 4, compute_u);
                float* te = static_cast<float*>(fine.data) + y * fine.stride[0];
                float* to = static_cast<float*>(fine.data) + (y + 1) * fine.stride[0];
                simd::pyr_detail_weight_3c_pair_f32_avx2(
                    hr0, hr1, hr2, hr3, hr4, te, to,
                    w_base + y * w_sy, w_base + (y + 1) * w_sy,
                    width, kE0, kE1, kE2, kE3, kPointOne, kWScale);
                ++y;
                continue;
            }

            uint16_t* wr = w_base + y * w_sy;
            if (first_k == 0 && last_k == 5 && use_avx2_3c) {
                const float* hr0 = odd ? ring.base : ring.get(top, compute_u);
                const float* hr1 = ring.get(top + 1, compute_u);
                const float* hr2 = ring.get(top + 2, compute_u);
                const float* hr3 = ring.get(top + 3, compute_u);
                const float* hr4 = odd ? ring.get(top + 4, compute_u) : ring.base;
                float* tr = static_cast<float*>(fine.data) + y * fine.stride[0];
                simd::pyr_detail_weight_3c_f32_avx2(
                    hr0, hr1, hr2, hr3, hr4, tr, wr, width,
                    odd ? 0.0f : kE0, odd ? kE3 : kE1, kE2, odd ? kE1 : kE3, odd ? kE0 : 0.0f,
                    kPointOne, kWScale, y_border);
            } else {
                const float* hr_ptrs[5] = {};
                for (int64_t k = first_k; k < last_k; ++k) {
                    hr_ptrs[k] = ring.get(top + k, compute_u);
                }
                synth_scalar_row<false>(
                    hr_ptrs, first_k, last_k, odd ? kOddWeights : kEvenWeights,
                    fine, &fine, wr, nullptr, nullptr,
                    y, height, width, channels, 1.0f, true, false, false, index);
            }
        }
        if (q > 0) {
            of_depth_axis_iir_cpp(
                w_base + start * w_sy, w_sy, nullptr, 0,
                w_base + start * w_sy, w_sy, stop - start,
                width, q, t, 0, 0, filter_count, 1, 1);
        }
    });

    if (q > 0) {
        of_depth_axis_iir_cpp(
            w_base, w_sy, nullptr, 0, w_base, w_sy,
            height, width, q, t, 0, 0, filter_count, 0,
            iir_axis_threads(height * width, 0, num_threads));
    }

    parallel_bands(height, 64, threads, [&](int64_t start, int64_t stop) {
        of_pyr_merge_f32_cpp(fine, *weight, accumulator, best, winner, winner_sy, false, index, start, stop, noise_floor);
    });
}

void of_pyr_pool_weight_2x2_cpp(
    const ArrayView& src_w,
    const ArrayView& dst_w,
    int num_threads
) {
    const int64_t ph = src_w.shape[0];
    const int64_t pw = src_w.shape[1];
    const int64_t ch = dst_w.shape[0];
    const int64_t cw = dst_w.shape[1];
    if (ph <= 0 || pw <= 0 || ch <= 0 || cw <= 0) {
        return;
    }
    const bool src_is_u16 = (!src_w.is_float && src_w.itemsize == 2);
    const int64_t s_sy = src_w.stride[0];
    const int64_t d_sy = dst_w.stride[0];
    float* dst_base = static_cast<float*>(dst_w.data);
    const int threads = pyr_threads(ch * cw, num_threads);

    parallel_bands(ch, 64, threads, [&](int64_t start, int64_t stop) {
        for (int64_t oy = start; oy < stop; ++oy) {
            const int64_t y0 = std::min(2 * oy, ph - 1);
            const int64_t y1 = std::min(2 * oy + 1, ph - 1);
            float* dr = dst_base + oy * d_sy;
            if (src_is_u16) {
                const uint16_t* r0 = static_cast<const uint16_t*>(src_w.data) + y0 * s_sy;
                const uint16_t* r1 = static_cast<const uint16_t*>(src_w.data) + y1 * s_sy;
                for (int64_t ox = 0; ox < cw; ++ox) {
                    const int64_t x0 = std::min(2 * ox, pw - 1);
                    const int64_t x1 = std::min(2 * ox + 1, pw - 1);
                    const float a = static_cast<float>(r0[x0]);
                    const float b = static_cast<float>(r0[x1]);
                    const float c = static_cast<float>(r1[x0]);
                    const float d = static_cast<float>(r1[x1]);
                    dr[ox] = 0.25f * ((a + b) + (c + d));
                }
            } else {
                const float* r0 = static_cast<const float*>(src_w.data) + y0 * s_sy;
                const float* r1 = static_cast<const float*>(src_w.data) + y1 * s_sy;
                for (int64_t ox = 0; ox < cw; ++ox) {
                    const int64_t x0 = std::min(2 * ox, pw - 1);
                    const int64_t x1 = std::min(2 * ox + 1, pw - 1);
                    dr[ox] = 0.25f * ((r0[x0] + r0[x1]) + (r1[x0] + r1[x1]));
                }
            }
        }
    });
}

void of_pyr_process_guided_level_f32_cpp(
    const ArrayView& fine,
    const ArrayView& coarse,
    const ArrayView& prev_w,
    const ArrayView& cur_w,
    const ArrayView& accumulator,
    const ArrayView& best,
    float* scratch_pool,
    int64_t scratch_stride_floats,
    bool first,
    int num_threads
) {
    const int64_t height = fine.shape[0];
    const int64_t width = fine.shape[1];
    const int64_t channels = fine.shape[2];
    const int64_t coarse_h = coarse.shape[0];
    if (height <= 0 || width <= 0) {
        return;
    }

    of_pyr_pool_weight_2x2_cpp(prev_w, cur_w, num_threads);
    parallel_down_ring<false>(fine, coarse, scratch_pool, scratch_stride_floats, 1.0f, num_threads);

    const int64_t elems = width * channels;
    const int threads = pyr_threads(height * width, num_threads);
    const int64_t up_band = up_ring_band(height, threads);
    const float* w_base = static_cast<const float*>(cur_w.data);
    const int64_t w_sy = cur_w.stride[0];
    float* b_base = static_cast<float*>(best.data);
    const int64_t b_sy = best.stride[0];
    const bool packed = (fine.stride[2] == 1 && fine.stride[1] == channels
                         && accumulator.stride[2] == 1 && accumulator.stride[1] == channels);

    parallel_bands_indexed(height, up_band, threads, [&](int slot, int64_t start, int64_t stop) {
        RowRingCache ring;
        ring.init(scratch_pool + static_cast<int64_t>(slot) * scratch_stride_floats, elems, 5);
        auto compute_u = [&](int64_t cy, float* dst_row) {
            const ArrayView one = make_one_row_f32_view(dst_row, width, channels);
            up_horizontal_impl(coarse, one, cy, 1);
        };
        for (int64_t y = start; y < stop; ++y) {
            const float* wr = w_base + y * w_sy;
            float* br = b_base + y * b_sy;
            if (!first) {
                bool any_win = false;
                for (int64_t x = 0; x < width; ++x) {
                    if (wr[x] > br[x]) {
                        any_win = true;
                        break;
                    }
                }
                if (!any_win) {
                    continue;
                }
            }
            const int64_t top = y / 2 - 2;
            const int odd = static_cast<int>(y & 1);
            const float* wt = odd ? kOddWeights : kEvenWeights;
            const int64_t first_k = std::max(int64_t{0}, -top);
            const int64_t last_k = std::min(int64_t{5}, coarse_h - top);
            const bool interior = (first_k == 0 && last_k == 5);
            const float* hr_ptrs[5] = {};
            if (interior) {
                hr_ptrs[0] = odd ? ring.base : ring.get(top, compute_u);
                hr_ptrs[1] = ring.get(top + 1, compute_u);
                hr_ptrs[2] = ring.get(top + 2, compute_u);
                hr_ptrs[3] = ring.get(top + 3, compute_u);
                hr_ptrs[4] = odd ? ring.get(top + 4, compute_u) : ring.base;
            } else {
                for (int64_t k = first_k; k < last_k; ++k) {
                    hr_ptrs[k] = ring.get(top + k, compute_u);
                }
            }
            float total = 1.0f;
            if (!interior) {
                total = 0.0f;
                for (int64_t k = first_k; k < last_k; ++k) total += wt[k];
            }
            const float w0 = odd ? 0.0f : kE0;
            const float w1 = odd ? kE3 : kE1;
            const float w2 = kE2;
            const float w3 = odd ? kE1 : kE3;
            const float w4 = odd ? kE0 : 0.0f;
            const float* fr = packed ? (static_cast<const float*>(fine.data) + y * fine.stride[0]) : nullptr;
            float* ar = packed ? (static_cast<float*>(accumulator.data) + y * accumulator.stride[0]) : nullptr;

            for (int64_t x = 0; x < width; ++x) {
                const float wval = wr[x];
                if (!first && wval <= br[x]) {
                    continue;
                }
                br[x] = wval;
                const int64_t base_i = x * channels;
                for (int64_t c = 0; c < channels; ++c) {
                    const int64_t i = base_i + c;
                    float lo = 0.0f;
                    if (interior) {
                        lo = (w4 == 0.0f)
                            ? (((hr_ptrs[0][i] * w0 + hr_ptrs[1][i] * w1) + hr_ptrs[2][i] * w2) + hr_ptrs[3][i] * w3)
                            : ((((hr_ptrs[1][i] * w1) + hr_ptrs[2][i] * w2) + hr_ptrs[3][i] * w3) + hr_ptrs[4][i] * w4);
                    } else {
                        for (int64_t k = first_k; k < last_k; ++k) {
                            lo += hr_ptrs[k][i] * wt[k];
                        }
                        lo /= total;
                    }
                    if (packed) {
                        ar[i] = fr[i] - lo;
                    } else {
                        write_f32(accumulator, y, x, c, read_f32(fine, y, x, c) - lo);
                    }
                }
            }
        }
    });
}

void of_pyr_reconstruct_level_f32_cpp(
    const ArrayView& coarse,
    const ArrayView& target,
    float* scratch_pool,
    int64_t scratch_stride_floats,
    int num_threads
) {
    const int64_t height = target.shape[0];
    const int64_t width = target.shape[1];
    const int64_t channels = target.shape[2];
    const int64_t coarse_h = coarse.shape[0];
    if (height <= 0 || width <= 0) {
        return;
    }
    const bool packed = (target.stride[2] == 1 && target.stride[1] == channels);
    const int64_t elems = width * channels;
    const bool use_avx2_rec = packed && simd::use_avx2() && elems >= 8;
    const int threads = pyr_threads(height * width, num_threads);

    parallel_bands_indexed(height, up_ring_band(height, threads), threads, [&](int slot, int64_t start, int64_t stop) {
        RowRingCache ring;
        ring.init(scratch_pool + static_cast<int64_t>(slot) * scratch_stride_floats, elems, 5);
        auto compute_u = [&](int64_t cy, float* dst_row) {
            const ArrayView one = make_one_row_f32_view(dst_row, width, channels);
            up_horizontal_impl(coarse, one, cy, 1);
        };
        for (int64_t y = start; y < stop; ++y) {
            const int64_t top = y / 2 - 2;
            const int odd = static_cast<int>(y & 1);
            const int64_t first_k = std::max(int64_t{0}, -top);
            const int64_t last_k = std::min(int64_t{5}, coarse_h - top);

            if (!odd && y + 1 < stop && first_k == 0 && last_k == 5 && use_avx2_rec) {
                const float* hr0 = ring.get(top, compute_u);
                const float* hr1 = ring.get(top + 1, compute_u);
                const float* hr2 = ring.get(top + 2, compute_u);
                const float* hr3 = ring.get(top + 3, compute_u);
                const float* hr4 = ring.get(top + 4, compute_u);
                float* te = static_cast<float*>(target.data) + y * target.stride[0];
                float* to = static_cast<float*>(target.data) + (y + 1) * target.stride[0];
                simd::pyr_reconstruct_pair_f32_avx2(hr0, hr1, hr2, hr3, hr4, te, to, elems, kE0, kE1, kE2, kE3, kPointOne);
                ++y;
                continue;
            }

            if (first_k == 0 && last_k == 5 && packed) {
                const float* hr0 = odd ? ring.base : ring.get(top, compute_u);
                const float* hr1 = ring.get(top + 1, compute_u);
                const float* hr2 = ring.get(top + 2, compute_u);
                const float* hr3 = ring.get(top + 3, compute_u);
                const float* hr4 = odd ? ring.get(top + 4, compute_u) : ring.base;
                float* tr = static_cast<float*>(target.data) + y * target.stride[0];
                const float w0 = odd ? 0.0f : kE0;
                const float w1 = odd ? kE3 : kE1;
                const float w2 = kE2;
                const float w3 = odd ? kE1 : kE3;
                const float w4 = odd ? kE0 : 0.0f;
                if (use_avx2_rec || (simd::use_simd() && elems >= 8)) {
                    simd::pyr_reconstruct_row_f32_avx2(hr0, hr1, hr2, hr3, hr4, tr, elems, w0, w1, w2, w3, w4, kPointOne);
                } else {
                    for (int64_t i = 0; i < elems; ++i) {
                        float lo = (w4 == 0.0f)
                            ? (((hr0[i] * w0 + hr1[i] * w1) + hr2[i] * w2) + hr3[i] * w3 + 0.0f)
                            : (((0.0f + hr1[i] * w1) + hr2[i] * w2) + hr3[i] * w3 + hr4[i] * w4);
                        tr[i] = tr[i] + lo;
                    }
                }
            } else {
                const float* wt = odd ? kOddWeights : kEvenWeights;
                const float* hr_ptrs[5] = {};
                for (int64_t k = first_k; k < last_k; ++k) {
                    hr_ptrs[k] = ring.get(top + k, compute_u);
                }
                float total = 0.0f;
                for (int64_t k = first_k; k < last_k; ++k) total += wt[k];
                for (int64_t x = 0; x < width; ++x) {
                    for (int64_t c = 0; c < channels; ++c) {
                        float lo = 0.0f;
                        for (int64_t k = first_k; k < last_k; ++k) {
                            lo += hr_ptrs[k][x * channels + c] * wt[k];
                        }
                        lo /= total;
                        write_f32(target, y, x, c, read_f32(target, y, x, c) + lo);
                    }
                }
            }
        }
    });
}

void of_pyr_reconstruct_and_output_cpp(
    const ArrayView& coarse,
    const ArrayView& detail,
    const ArrayView& output,
    bool is_u8,
    float* scratch_pool,
    int64_t scratch_stride_floats,
    int num_threads
) {
    const int64_t height = detail.shape[0];
    const int64_t width = detail.shape[1];
    const int64_t channels = detail.shape[2];
    const int64_t coarse_h = coarse.shape[0];
    if (height <= 0 || width <= 0) {
        return;
    }
    const bool packed = (detail.stride[2] == 1 && detail.stride[1] == channels
                         && output.stride[2] == 1 && output.stride[1] == channels);
    const int64_t elems = width * channels;
    const bool use_avx2_ro = packed && simd::use_avx2() && elems >= 8;
    const int threads = pyr_threads(height * width, num_threads);

    parallel_bands_indexed(height, up_ring_band(height, threads), threads, [&](int slot, int64_t start, int64_t stop) {
        RowRingCache ring;
        ring.init(scratch_pool + static_cast<int64_t>(slot) * scratch_stride_floats, elems, 5);
        auto compute_u = [&](int64_t cy, float* dst_row) {
            const ArrayView one = make_one_row_f32_view(dst_row, width, channels);
            up_horizontal_impl(coarse, one, cy, 1);
        };
        for (int64_t y = start; y < stop; ++y) {
            const int64_t top = y / 2 - 2;
            const int odd = static_cast<int>(y & 1);
            const int64_t first_k = std::max(int64_t{0}, -top);
            const int64_t last_k = std::min(int64_t{5}, coarse_h - top);

            if (!odd && y + 1 < stop && first_k == 0 && last_k == 5 && use_avx2_ro) {
                const float* hr0 = ring.get(top, compute_u);
                const float* hr1 = ring.get(top + 1, compute_u);
                const float* hr2 = ring.get(top + 2, compute_u);
                const float* hr3 = ring.get(top + 3, compute_u);
                const float* hr4 = ring.get(top + 4, compute_u);
                const float* de = static_cast<const float*>(detail.data) + y * detail.stride[0];
                const float* d_odd = static_cast<const float*>(detail.data) + (y + 1) * detail.stride[0];
                void* oe = is_u8
                    ? static_cast<void*>(static_cast<uint8_t*>(output.data) + y * output.stride[0])
                    : static_cast<void*>(static_cast<float*>(output.data) + y * output.stride[0]);
                void* oo = is_u8
                    ? static_cast<void*>(static_cast<uint8_t*>(output.data) + (y + 1) * output.stride[0])
                    : static_cast<void*>(static_cast<float*>(output.data) + (y + 1) * output.stride[0]);
                simd::pyr_reconstruct_output_pair_avx2(
                    hr0, hr1, hr2, hr3, hr4, de, d_odd, oe, oo, is_u8, elems, kE0, kE1, kE2, kE3, kPointOne);
                ++y;
                continue;
            }

            if (first_k == 0 && last_k == 5 && packed) {
                const float* hr0 = odd ? ring.base : ring.get(top, compute_u);
                const float* hr1 = ring.get(top + 1, compute_u);
                const float* hr2 = ring.get(top + 2, compute_u);
                const float* hr3 = ring.get(top + 3, compute_u);
                const float* hr4 = odd ? ring.get(top + 4, compute_u) : ring.base;
                const float* dr = static_cast<const float*>(detail.data) + y * detail.stride[0];
                void* out_r = is_u8
                    ? static_cast<void*>(static_cast<uint8_t*>(output.data) + y * output.stride[0])
                    : static_cast<void*>(static_cast<float*>(output.data) + y * output.stride[0]);
                const float w0 = odd ? 0.0f : kE0;
                const float w1 = odd ? kE3 : kE1;
                const float w2 = kE2;
                const float w3 = odd ? kE1 : kE3;
                const float w4 = odd ? kE0 : 0.0f;
                if (use_avx2_ro) {
                    simd::pyr_reconstruct_output_row_avx2(hr0, hr1, hr2, hr3, hr4, dr, out_r, is_u8, elems, w0, w1, w2, w3, w4, kPointOne);
                } else {
                    uint8_t* o8 = static_cast<uint8_t*>(out_r);
                    float* of = static_cast<float*>(out_r);
                    for (int64_t i = 0; i < elems; ++i) {
                        float lo = (w4 == 0.0f)
                            ? (((hr0[i] * w0 + hr1[i] * w1) + hr2[i] * w2) + hr3[i] * w3 + 0.0f)
                            : (((0.0f + hr1[i] * w1) + hr2[i] * w2) + hr3[i] * w3 + hr4[i] * w4);
                        const float rv = dr[i] + lo;
                        const float v = rv < 0.0f ? 0.0f : (rv > 1.0f ? 1.0f : rv);
                        if (is_u8) {
                            o8[i] = static_cast<uint8_t>(static_cast<int32_t>(v * kF65535) >> 8);
                        } else {
                            of[i] = std::nearbyintf(v * kF65535) * kInv257;
                        }
                    }
                }
            } else {
                const float* wt = odd ? kOddWeights : kEvenWeights;
                const float* hr_ptrs[5] = {};
                for (int64_t k = first_k; k < last_k; ++k) {
                    hr_ptrs[k] = ring.get(top + k, compute_u);
                }
                float total = 0.0f;
                for (int64_t k = first_k; k < last_k; ++k) total += wt[k];
                for (int64_t x = 0; x < width; ++x) {
                    for (int64_t c = 0; c < channels; ++c) {
                        float lo = 0.0f;
                        for (int64_t k = first_k; k < last_k; ++k) {
                            lo += hr_ptrs[k][x * channels + c] * wt[k];
                        }
                        lo /= total;
                        const float rv = read_f32(detail, y, x, c) + lo;
                        const float v = rv < 0.0f ? 0.0f : (rv > 1.0f ? 1.0f : rv);
                        const float code = v * kF65535;
                        if (is_u8) {
                            const int64_t off = y * output.stride[0] + x * output.stride[1] + c * output.stride[2];
                            static_cast<uint8_t*>(output.data)[off] =
                                static_cast<uint8_t>(static_cast<int32_t>(code) >> 8);
                        } else {
                            write_f32(output, y, x, c, std::nearbyintf(code) * kInv257);
                        }
                    }
                }
            }
        }
    });
}

void of_pyr_output_parallel_f32_cpp(
    const ArrayView& source,
    const ArrayView& output,
    bool is_u8,
    int num_threads
) {
    const int64_t height = source.shape[0];
    const int64_t width = source.shape[1];
    if (height <= 0 || width <= 0) {
        return;
    }
    const int threads = pyr_threads(height * width, num_threads);
    parallel_bands(height, 64, threads, [&](int64_t start, int64_t stop) {
        of_pyr_output_f32_cpp(source, output, is_u8, start, stop);
    });
}

namespace {

ArrayView make_f32_3d_view(void* data, int64_t height, int64_t width, int64_t channels) {
    ArrayView view{};
    view.data = data;
    view.shape[0] = height;
    view.shape[1] = width;
    view.shape[2] = channels;
    view.stride[0] = width * channels;
    view.stride[1] = channels;
    view.stride[2] = 1;
    view.ndim = 3;
    view.itemsize = 4;
    view.is_signed = true;
    view.is_float = true;
    return view;
}

ArrayView make_f32_2d_view(void* data, int64_t height, int64_t width) {
    ArrayView view{};
    view.data = data;
    view.shape[0] = height;
    view.shape[1] = width;
    view.shape[2] = 1;
    view.stride[0] = width;
    view.stride[1] = 1;
    view.stride[2] = 1;
    view.ndim = 2;
    view.itemsize = 4;
    view.is_signed = true;
    view.is_float = true;
    return view;
}

ArrayView make_u16_2d_view(void* data, int64_t height, int64_t width) {
    ArrayView view{};
    view.data = data;
    view.shape[0] = height;
    view.shape[1] = width;
    view.shape[2] = 1;
    view.stride[0] = width;
    view.stride[1] = 1;
    view.stride[2] = 1;
    view.ndim = 2;
    view.itemsize = 2;
    view.is_signed = false;
    view.is_float = false;
    return view;
}

ArrayView make_f32_1d_view(void* data, int64_t count) {
    ArrayView view{};
    view.data = data;
    view.shape[0] = count;
    view.stride[0] = 1;
    view.ndim = 1;
    view.itemsize = 4;
    view.is_signed = true;
    view.is_float = true;
    return view;
}

int64_t pyr_iir_weight(float radius) {
    const float r = std::max(radius, 1e-6f);
    const float half = r / 3.0f;
    const float exponent = 1.0f / (half + half);
    const float value = static_cast<float>(
        static_cast<float>(std::pow(0.045999825f, exponent)) * 4096.0f);
    const int64_t quantized = static_cast<int64_t>(value) & ~int64_t{1};
    return std::max(std::max(int64_t{1}, quantized), int64_t{2});
}

std::vector<std::pair<int64_t, int64_t>> pyr_levels(int64_t height, int64_t width) {
    std::vector<std::pair<int64_t, int64_t>> levels;
    levels.emplace_back(height, width);
    for (;;) {
        const int64_t next_h = (height + 1) / 2;
        const int64_t next_w = (width + 1) / 2;
        if (std::min(next_h, next_w) < 8
                && (levels.size() > 1 || (next_h == height && next_w == width))) {
            return levels;
        }
        levels.emplace_back(next_h, next_w);
        height = next_h;
        width = next_w;
    }
}

}  // namespace

void of_pyr_select_coarsest_cpp(
    const ArrayView& coarse,
    const ArrayView& w_prev,
    const ArrayView& coarsest,
    const ArrayView& coarsest_w,
    bool is_first,
    int num_threads
) {
    const int64_t ch = coarsest.shape[0];
    const int64_t cw = coarsest.shape[1];
    const int64_t channels = coarsest.shape[2];
    const int64_t ph = w_prev.shape[0];
    const int64_t pw = w_prev.shape[1];
    if (ch <= 0 || cw <= 0 || ph <= 0 || pw <= 0) {
        return;
    }
    const bool src_u16 = (!w_prev.is_float && w_prev.itemsize == 2);
    const int64_t w_sy = w_prev.stride[0];
    const int64_t w_sx = w_prev.stride[1];
    const int64_t cw_sy = coarsest_w.stride[0];
    const int64_t cw_sx = coarsest_w.stride[1];
    const int64_t c_sy = coarse.stride[0];
    const int64_t c_sx = coarse.stride[1];
    const int64_t c_sc = coarse.stride[2];
    const int64_t o_sy = coarsest.stride[0];
    const int64_t o_sx = coarsest.stride[1];
    const int64_t o_sc = coarsest.stride[2];
    const uint16_t* src_u16_base = static_cast<const uint16_t*>(w_prev.data);
    const float* src_f32_base = static_cast<const float*>(w_prev.data);
    const float* coarse_base = static_cast<const float*>(coarse.data);
    float* coarsest_base = static_cast<float*>(coarsest.data);
    float* weight_base = static_cast<float*>(coarsest_w.data);
    const int threads = pyr_threads(ch * cw, num_threads);

    parallel_bands(ch, 64, threads, [&](int64_t start, int64_t stop) {
        for (int64_t oy = start; oy < stop; ++oy) {
            const int64_t y0 = std::min(2 * oy, ph - 1);
            const int64_t y1 = std::min(2 * oy + 1, ph - 1);
            for (int64_t ox = 0; ox < cw; ++ox) {
                const int64_t x0 = std::min(2 * ox, pw - 1);
                const int64_t x1 = std::min(2 * ox + 1, pw - 1);
                float pooled;
                if (src_u16) {
                    const uint16_t* r0 = src_u16_base + y0 * w_sy;
                    const uint16_t* r1 = src_u16_base + y1 * w_sy;
                    const float a = static_cast<float>(r0[x0 * w_sx]);
                    const float b = static_cast<float>(r0[x1 * w_sx]);
                    const float c = static_cast<float>(r1[x0 * w_sx]);
                    const float d = static_cast<float>(r1[x1 * w_sx]);
                    pooled = 0.25f * ((a + b) + (c + d));
                } else {
                    const float* r0 = src_f32_base + y0 * w_sy;
                    const float* r1 = src_f32_base + y1 * w_sy;
                    pooled = 0.25f * ((r0[x0 * w_sx] + r0[x1 * w_sx])
                                      + (r1[x0 * w_sx] + r1[x1 * w_sx]));
                }
                const int64_t woff = oy * cw_sy + ox * cw_sx;
                if (!is_first && !(pooled > weight_base[woff])) {
                    continue;
                }
                weight_base[woff] = pooled;
                for (int64_t c = 0; c < channels; ++c) {
                    coarsest_base[oy * o_sy + ox * o_sx + c * o_sc] =
                        coarse_base[oy * c_sy + ox * c_sx + c * c_sc];
                }
            }
        }
    });
}

void of_pyr_process_frame_raw_cpp(
    const ArrayView& source,
    const ArrayView& rolling0,
    const ArrayView& rolling1,
    const ArrayView* accumulators,
    const ArrayView* best,
    const ArrayView* guided_w,
    int64_t level_count,
    const ArrayView* weight0,
    const ArrayView& coarsest,
    const ArrayView& coarsest_w,
    uint16_t* winner,
    int64_t winner_sy,
    float* scratch_pool,
    int64_t scratch_stride_floats,
    float factor,
    bool first,
    uint16_t index,
    uint32_t q0,
    uint32_t t0,
    int64_t filter_count,
    int num_threads,
    int noise_floor
) {
    constexpr int64_t kMaxLevels = 64;
    if (level_count <= 0) {
        return;
    }
    if (level_count > kMaxLevels) {
        throw std::invalid_argument("of_pyr_process_frame_raw: too many pyramid levels");
    }
    if (accumulators == nullptr || best == nullptr) {
        throw std::invalid_argument("of_pyr_process_frame_raw: missing level buffers");
    }
    const int64_t channels = accumulators[0].shape[2];
    const int64_t height = source.shape[0];
    const int64_t width = source.shape[1];
    if (height != accumulators[0].shape[0] || width != accumulators[0].shape[1]
            || height <= 0 || width <= 0 || channels <= 0) {
        throw std::invalid_argument("of_pyr_process_frame_raw: source/level shape mismatch");
    }
    if (!first && weight0 == nullptr) {
        throw std::invalid_argument("of_pyr_process_frame_raw: weight0 is required after first frame");
    }
    int64_t level_h[kMaxLevels + 1];
    int64_t level_w[kMaxLevels + 1];
    for (int64_t k = 0; k < level_count; ++k) {
        level_h[k] = accumulators[k].shape[0];
        level_w[k] = accumulators[k].shape[1];
    }
    level_h[level_count] = coarsest.shape[0];
    level_w[level_count] = coarsest.shape[1];
    if (rolling1.data == nullptr
            || rolling1.shape[0] < level_h[1] * level_w[1] * channels) {
        throw std::invalid_argument("of_pyr_process_frame_raw: rolling1 is too small");
    }
    if (level_count >= 2 && (rolling0.data == nullptr
            || rolling0.shape[0] < level_h[2] * level_w[2] * channels)) {
        throw std::invalid_argument("of_pyr_process_frame_raw: rolling0 is too small");
    }
    const int guided_count = (level_count >= 3) ? 2 : (level_count == 2 ? 1 : 0);
    if (guided_count > 0 && guided_w == nullptr) {
        throw std::invalid_argument("of_pyr_process_frame_raw: missing guided weight buffers");
    }

    ArrayView coarse0 = make_f32_3d_view(rolling1.data, level_h[1], level_w[1], channels);
    of_pyr_process_level0_raw_cpp(
        source, coarse0, accumulators[0], best[0], weight0,
        winner, winner_sy, scratch_pool, scratch_stride_floats,
        factor, first, index, q0, t0, filter_count, num_threads, noise_floor);

    ArrayView w_prev = first ? best[0] : *weight0;
    if (level_count == 1) {
        of_pyr_select_coarsest_cpp(
            coarse0, w_prev, coarsest, coarsest_w, first, num_threads);
        return;
    }

    for (int64_t k = 1; k < level_count; ++k) {
        void* fine_data = (k % 2 == 0) ? rolling0.data : rolling1.data;
        void* coarse_data = ((k + 1) % 2 == 0) ? rolling0.data : rolling1.data;
        ArrayView fine = make_f32_3d_view(fine_data, level_h[k], level_w[k], channels);
        ArrayView coarse = make_f32_3d_view(
            coarse_data, level_h[k + 1], level_w[k + 1], channels);
        const int guided_index = guided_count == 1 ? 0 : static_cast<int>((k - 1) % 2);
        if (guided_w[guided_index].data == nullptr
                || guided_w[guided_index].shape[0] < level_h[k] * level_w[k]) {
            throw std::invalid_argument("of_pyr_process_frame_raw: guided weight buffer is too small");
        }
        ArrayView cur_w = make_f32_2d_view(
            guided_w[guided_index].data, level_h[k], level_w[k]);
        of_pyr_process_guided_level_f32_cpp(
            fine, coarse, w_prev, cur_w, accumulators[k], best[k],
            scratch_pool, scratch_stride_floats, first, num_threads);
        w_prev = cur_w;
        if (k == level_count - 1) {
            of_pyr_select_coarsest_cpp(
                coarse, w_prev, coarsest, coarsest_w, first, num_threads);
        }
    }
}

namespace {

template <typename ProduceFn>
OpenFocusCRingSummary fuse_openfocus_c_ring_impl(
    int itemsize,
    size_t num_frames,
    int64_t height,
    int64_t width,
    const double* minv,
    const float* gains,
    const void* wtab,
    uint8_t* output,
    uint16_t* winner,
    int64_t out_h,
    int64_t out_w,
    double smoothing,
    size_t num_slots,
    int producer_workers,
    int fuse_threads,
    bool allow_simd,
    int64_t cancel_at,
    int64_t q0_override,
    int64_t t0_override,
    int64_t fc0_override,
    ProduceFn&& produce_fn,
    const std::function<bool(size_t)>& on_frame = {}
) {
    if (minv == nullptr || gains == nullptr || wtab == nullptr || output == nullptr) {
        throw std::invalid_argument("openfocus_c ring: missing matrix, gain, weight or output data");
    }
    if (itemsize != 1 && itemsize != 2) {
        throw std::invalid_argument("openfocus_c ring: uint8 or uint16 RGB frames required");
    }
    if (num_frames == 0 || num_frames > 65536u) {
        throw std::invalid_argument("openfocus_c ring: between 1 and 65536 frames required");
    }
    if (height <= 0 || width <= 0 || out_h <= 0 || out_w <= 0) {
        throw std::invalid_argument("openfocus_c ring: invalid image geometry");
    }
    const bool is_u8 = (itemsize == 1);
    const int64_t fuse_workers = fuse_threads > 0 ? fuse_threads : 1;
    const size_t frame_bytes = static_cast<size_t>(height) * static_cast<size_t>(width)
        * 3u * static_cast<size_t>(itemsize);
    const size_t slot_bytes = static_cast<size_t>(out_h) * static_cast<size_t>(out_w)
        * 3u * static_cast<size_t>(itemsize);

    int64_t q0 = q0_override;
    int64_t t0 = t0_override;
    int64_t fc0 = fc0_override;
    if (q0 < 0) {
        q0 = 0;
        t0 = 0;
        fc0 = 0;
        const double fuse_smoothing = smoothing * (5.0 / 3.0);
        const float parameter = static_cast<float>(
            std::max(0.0, (fuse_smoothing - 1.0) / 5.0));
        if (parameter > 0.0f) {
            const float extent = static_cast<float>(std::max(out_h, out_w));
            const float radius = static_cast<float>(
                static_cast<float>(extent * parameter) / 100.0f);
            if (radius != 0.0f) {
                q0 = pyr_iir_weight(radius);
                t0 = (4096 - q0) >> 1;
                fc0 = static_cast<int64_t>(radius);
            }
        }
    } else {
        if (t0 < 0) {
            t0 = (4096 - q0) >> 1;
        }
        if (fc0 < 0) {
            fc0 = 0;
        }
    }

    const auto levels = pyr_levels(out_h, out_w);
    const int64_t level_count = static_cast<int64_t>(levels.size()) - 1;
    const float factor = is_u8
        ? static_cast<float>(256.0 / 65280.0)
        : static_cast<float>(1.0 / 65535.0);

    std::vector<std::vector<float>> accumulator_storage;
    std::vector<std::vector<float>> best_f32_storage;
    std::vector<std::vector<float>> guided_storage;
    std::vector<uint16_t> best0;
    std::vector<uint16_t> weight0_storage;
    std::vector<float> rolling0;
    std::vector<float> rolling1;
    std::vector<float> coarsest_storage;
    std::vector<float> coarsest_w_storage;
    std::vector<ArrayView> accumulator_views;
    std::vector<ArrayView> best_views;
    std::vector<ArrayView> guided_views;
    ArrayView rolling0_view{};
    ArrayView rolling1_view{};
    ArrayView weight0_view{};
    ArrayView coarsest_view{};
    ArrayView coarsest_w_view{};
    std::vector<float> scratch;

    if (level_count >= 1) {
        rolling1.resize(static_cast<size_t>(levels[1].first * levels[1].second * 3));
        rolling1_view = make_f32_1d_view(rolling1.data(), static_cast<int64_t>(rolling1.size()));
        if (level_count >= 2) {
            rolling0.resize(static_cast<size_t>(levels[2].first * levels[2].second * 3));
            rolling0_view = make_f32_1d_view(rolling0.data(), static_cast<int64_t>(rolling0.size()));
        }
        accumulator_storage.resize(static_cast<size_t>(level_count));
        accumulator_views.resize(static_cast<size_t>(level_count));
        for (int64_t k = 0; k < level_count; ++k) {
            auto& storage = accumulator_storage[static_cast<size_t>(k)];
            storage.resize(static_cast<size_t>(levels[k].first * levels[k].second * 3));
            accumulator_views[static_cast<size_t>(k)] = make_f32_3d_view(
                storage.data(), levels[k].first, levels[k].second, 3);
        }
        best0.resize(static_cast<size_t>(levels[0].first * levels[0].second));
        best_views.resize(static_cast<size_t>(level_count));
        best_views[0] = make_u16_2d_view(best0.data(), levels[0].first, levels[0].second);
        best_f32_storage.resize(static_cast<size_t>(level_count - 1));
        for (int64_t k = 1; k < level_count; ++k) {
            auto& storage = best_f32_storage[static_cast<size_t>(k - 1)];
            storage.resize(static_cast<size_t>(levels[k].first * levels[k].second));
            best_views[static_cast<size_t>(k)] = make_f32_2d_view(
                storage.data(), levels[k].first, levels[k].second);
        }
        weight0_storage.resize(static_cast<size_t>(levels[0].first * levels[0].second));
        weight0_view = make_u16_2d_view(
            weight0_storage.data(), levels[0].first, levels[0].second);
        if (level_count >= 2) {
            const int guided_count = level_count >= 3 ? 2 : 1;
            guided_storage.resize(static_cast<size_t>(guided_count));
            guided_views.resize(static_cast<size_t>(guided_count));
            for (int i = 0; i < guided_count; ++i) {
                const auto& dims = levels[static_cast<size_t>(1 + i)];
                auto& storage = guided_storage[static_cast<size_t>(i)];
                storage.resize(static_cast<size_t>(dims.first * dims.second));
                guided_views[static_cast<size_t>(i)] = make_f32_1d_view(
                    storage.data(), static_cast<int64_t>(storage.size()));
            }
        }
        coarsest_storage.resize(static_cast<size_t>(levels.back().first * levels.back().second * 3));
        coarsest_view = make_f32_3d_view(
            coarsest_storage.data(), levels.back().first, levels.back().second, 3);
        coarsest_w_storage.resize(static_cast<size_t>(levels.back().first * levels.back().second));
        coarsest_w_view = make_f32_2d_view(
            coarsest_w_storage.data(), levels.back().first, levels.back().second);
    } else {
        coarsest_storage.resize(static_cast<size_t>(out_h * out_w * 3));
        coarsest_view = make_f32_3d_view(coarsest_storage.data(), out_h, out_w, 3);
        if (winner != nullptr) {
            std::fill_n(winner, static_cast<size_t>(out_h * out_w), uint16_t{0});
        }
    }

    const int64_t scratch_floats = std::max<int64_t>(
        16, of_pyr_worker_scratch_floats(out_h, out_w, 3));
    scratch.resize(static_cast<size_t>(std::max<int64_t>(1, fuse_workers))
                   * static_cast<size_t>(scratch_floats));
    const int64_t scratch_stride = scratch_floats;

    FrameRingBuffer ring(num_slots, slot_bytes, num_frames);
    std::atomic<size_t> consumed_atomic{0};
    std::atomic<bool> user_cancelled{false};
    bool order_ok = true;
    bool checksum_ok = true;

    const auto consume_fn = [&](size_t frame, const uint8_t* slot, size_t bytes) {
        if (frame != consumed_atomic.load(std::memory_order_relaxed)) {
            order_ok = false;
        }
        if (slot == nullptr || bytes != slot_bytes) {
            checksum_ok = false;
        }
        ArrayView source{};
        source.data = const_cast<uint8_t*>(slot);
        source.shape[0] = out_h;
        source.shape[1] = out_w;
        source.shape[2] = 3;
        source.stride[0] = out_w * 3;
        source.stride[1] = 3;
        source.stride[2] = 1;
        source.ndim = 3;
        source.itemsize = itemsize;
        source.is_signed = false;
        source.is_float = false;
        if (level_count >= 1) {
            of_pyr_process_frame_raw_cpp(
                source, rolling0_view, rolling1_view,
                accumulator_views.data(), best_views.data(),
                guided_views.empty() ? nullptr : guided_views.data(),
                level_count, &weight0_view, coarsest_view, coarsest_w_view,
                winner, winner != nullptr ? out_w : 0,
                scratch.data(), scratch_stride, factor,
                frame == 0, static_cast<uint16_t>(frame),
                static_cast<uint32_t>(q0), static_cast<uint32_t>(t0), fc0,
                static_cast<int>(fuse_workers), 0);
        } else if (frame == 0) {
            of_pyr_normalize_parallel_cpp(
                source, coarsest_view, factor, static_cast<int>(fuse_workers));
        }
        consumed_atomic.store(frame + 1, std::memory_order_relaxed);
        if (on_frame && on_frame(frame + 1)) {
            user_cancelled.store(true, std::memory_order_relaxed);
        }
    };

    const auto cancel_fn = [&](size_t) {
        return user_cancelled.load(std::memory_order_relaxed)
            || (cancel_at >= 0
                && static_cast<size_t>(cancel_at) < num_frames
                && consumed_atomic.load(std::memory_order_relaxed)
                    >= static_cast<size_t>(cancel_at));
    };

    const bool completed = run_ordered_ring_pipeline_with_worker(
        ring, num_frames, producer_workers, produce_fn, consume_fn, cancel_fn);

    if (completed && !ring.is_cancelled()) {
        ArrayView output_view{};
        output_view.data = output;
        output_view.shape[0] = out_h;
        output_view.shape[1] = out_w;
        output_view.shape[2] = 3;
        output_view.stride[0] = out_w * 3;
        output_view.stride[1] = 3;
        output_view.stride[2] = 1;
        output_view.ndim = 3;
        output_view.itemsize = is_u8 ? 1 : 4;
        output_view.is_signed = !is_u8;
        output_view.is_float = !is_u8;
        if (level_count >= 1) {
            for (int64_t idx = level_count - 1; idx >= 1; --idx) {
                const ArrayView& coarse_view = (idx == level_count - 1)
                    ? coarsest_view
                    : accumulator_views[static_cast<size_t>(idx + 1)];
                of_pyr_reconstruct_level_f32_cpp(
                    coarse_view, accumulator_views[static_cast<size_t>(idx)],
                    scratch.data(), scratch_stride, static_cast<int>(fuse_workers));
            }
            const ArrayView& result_coarse = (level_count == 1)
                ? coarsest_view
                : accumulator_views[1];
            of_pyr_reconstruct_and_output_cpp(
                result_coarse, accumulator_views[0], output_view, is_u8,
                scratch.data(), scratch_stride, static_cast<int>(fuse_workers));
        } else {
            of_pyr_output_parallel_f32_cpp(
                coarsest_view, output_view, is_u8, static_cast<int>(fuse_workers));
        }
    }

    return OpenFocusCRingSummary{
        consumed_atomic.load(std::memory_order_relaxed),
        ring.total_allocated_bytes(),
        order_ok,
        checksum_ok,
        ring.is_cancelled(),
    };
}

}  // namespace

OpenFocusCRingSummary of_fuse_openfocus_c_ring_cpp(
    const uint8_t* frames,
    int itemsize,
    size_t num_frames,
    int64_t height,
    int64_t width,
    const double* minv,
    const float* gains,
    const void* wtab,
    uint8_t* output,
    uint16_t* winner,
    int64_t out_h,
    int64_t out_w,
    double smoothing,
    size_t num_slots,
    int producer_workers,
    int fuse_threads,
    bool allow_simd,
    int64_t cancel_at,
    int64_t q0_override,
    int64_t t0_override,
    int64_t fc0_override
) {
    if (frames == nullptr || minv == nullptr || gains == nullptr
            || wtab == nullptr || output == nullptr) {
        throw std::invalid_argument("openfocus_c ring: missing frame, matrix, gain, weight or output data");
    }
    const size_t frame_bytes = static_cast<size_t>(height) * static_cast<size_t>(width)
        * 3u * static_cast<size_t>(itemsize);
    const auto produce_fn = [&](size_t frame, uint8_t* slot, size_t bytes, int) {
        (void)bytes;
        ArrayView src{};
        src.data = const_cast<uint8_t*>(frames + frame * frame_bytes);
        src.shape[0] = height;
        src.shape[1] = width;
        src.shape[2] = 3;
        src.stride[0] = width * 3;
        src.stride[1] = 3;
        src.stride[2] = 1;
        src.ndim = 3;
        src.itemsize = itemsize;
        src.is_signed = false;
        src.is_float = false;
        ArrayView dst{};
        dst.data = slot;
        dst.shape[0] = out_h;
        dst.shape[1] = out_w;
        dst.shape[2] = 3;
        dst.stride[0] = out_w * 3;
        dst.stride[1] = 3;
        dst.stride[2] = 1;
        dst.ndim = 3;
        dst.itemsize = itemsize;
        dst.is_signed = false;
        dst.is_float = false;
        of_lanczos4_warp_rows_cpp(
            src, dst, minv + frame * 9u, wtab, 0, out_h, allow_simd,
            nullptr, 0, gains + frame * 3u);
    };
    return fuse_openfocus_c_ring_impl(
        itemsize, num_frames, height, width, minv, gains, wtab, output,
        winner, out_h, out_w, smoothing, num_slots, producer_workers,
        fuse_threads, allow_simd, cancel_at, q0_override, t0_override,
        fc0_override, produce_fn);
}

OpenFocusCRingSummary of_fuse_openfocus_c_tiff_ring_cpp(
    const TiffFrameSpec* specs,
    int itemsize,
    size_t num_frames,
    int64_t height,
    int64_t width,
    const double* minv,
    const float* gains,
    const void* wtab,
    uint8_t* output,
    uint16_t* winner,
    int64_t out_h,
    int64_t out_w,
    double smoothing,
    size_t num_slots,
    int producer_workers,
    int fuse_threads,
    bool allow_simd,
    int64_t cancel_at,
    int64_t q0_override,
    int64_t t0_override,
    int64_t fc0_override,
    int warp_threads,
    const std::function<bool(size_t)>& on_frame
) {
    if (specs == nullptr || minv == nullptr || gains == nullptr
            || wtab == nullptr || output == nullptr) {
        throw std::invalid_argument("openfocus_c tiff ring: missing frame spec, matrix, gain, weight or output data");
    }
    if (num_slots == 0) {
        throw std::invalid_argument("openfocus_c tiff ring: num_slots must be positive");
    }
    if (itemsize != 1 && itemsize != 2) {
        throw std::invalid_argument("openfocus_c tiff ring: uint8 or uint16 RGB frames required");
    }
    if (num_frames == 0 || num_frames > 65536u) {
        throw std::invalid_argument("openfocus_c tiff ring: between 1 and 65536 frames required");
    }
    if (height <= 0 || width <= 0 || out_h <= 0 || out_w <= 0) {
        throw std::invalid_argument("openfocus_c tiff ring: invalid image geometry");
    }
    const size_t frame_bytes = static_cast<size_t>(height) * static_cast<size_t>(width)
        * 3u * static_cast<size_t>(itemsize);
    const int requested = producer_workers <= 0 ? 1 : producer_workers;
    const size_t worker_count = std::min<size_t>(
        static_cast<size_t>(requested), num_frames);
    WorkerScratchBuffers scratch(worker_count, frame_bytes);
    const auto produce_fn = [&](size_t frame, uint8_t* slot, size_t bytes, int worker) {
        (void)bytes;
        produce_tiff_frame_into_slot(
            specs, frame, slot, scratch.data(static_cast<size_t>(worker)),
            itemsize, height, width, out_h, out_w,
            minv + frame * 9u, gains + frame * 3u, wtab, allow_simd, warp_threads);
    };
    OpenFocusCRingSummary summary = fuse_openfocus_c_ring_impl(
        itemsize, num_frames, height, width, minv, gains, wtab, output,
        winner, out_h, out_w, smoothing, num_slots, producer_workers,
        fuse_threads, allow_simd, cancel_at, q0_override, t0_override,
        fc0_override, produce_fn, on_frame);
    summary.allocated_bytes += scratch.total_allocated_bytes();
    return summary;
}

}
