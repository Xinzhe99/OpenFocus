#include "retouch_kernels.hpp"

#include "thread_pool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace openfocus {
namespace {

constexpr int32_t kCosineLutSize = 4096;
constexpr double kPi = 3.14159265358979323846;

const std::array<float, kCosineLutSize + 1>& cosine_falloff_lut() {
    static const std::array<float, kCosineLutSize + 1> lut = []() {
        std::array<float, kCosineLutSize + 1> table{};
        for (int32_t i = 0; i <= kCosineLutSize; ++i) {
            const float angle = static_cast<float>(kPi * static_cast<double>(i) / static_cast<double>(kCosineLutSize));
            table[static_cast<size_t>(i)] = static_cast<float>(0.5 * (1.0 + static_cast<double>(std::cos(angle))));
        }
        table[0] = 1.0f;
        table[kCosineLutSize] = 0.0f;
        return table;
    }();
    return lut;
}

inline float clamp_f32(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

template <typename T>
inline T store_toned_value(float v, float maximum);

template <>
inline uint8_t store_toned_value<uint8_t>(float v, float maximum) {
    const float clamped = clamp_f32(v, 0.0f, maximum);
    return static_cast<uint8_t>(std::nearbyintf(clamped));
}

template <>
inline uint16_t store_toned_value<uint16_t>(float v, float maximum) {
    const float clamped = clamp_f32(v, 0.0f, maximum);
    return static_cast<uint16_t>(std::nearbyintf(clamped));
}

template <>
inline float store_toned_value<float>(float v, float maximum) {
    return clamp_f32(v, 0.0f, maximum);
}

template <typename T>
void adjust_tones_typed(
    const T* src,
    int64_t src_row_stride,
    T* dst,
    int64_t dst_row_stride,
    int32_t height,
    int32_t width,
    int32_t channels,
    float maximum,
    float exposure,
    float contrast,
    float highlights,
    float shadows,
    float saturation,
    float temperature,
    int32_t num_threads
) {
    const float exp_scale = static_cast<float>(std::pow(2.0, static_cast<double>(exposure)));
    const float con_scale = static_cast<float>(std::pow(2.0, static_cast<double>(contrast)));
    const float half_max = maximum * 0.5f;
    const bool rgb = (channels >= 3);
    const bool has_alpha = (channels == 4);
    const bool has_hs = (highlights != 0.0f || shadows != 0.0f);
    const bool has_sat = (saturation != 0.0f && rgb);
    const bool has_temp = (temperature != 0.0f && rgb);
    const float sat_mul = 1.0f + saturation;
    const float temp_b = 1.0f - 0.25f * temperature;
    const float temp_r = 1.0f + 0.25f * temperature;

    auto run_rows = [&](int64_t y0, int64_t y1) {
        for (int64_t y = y0; y < y1; ++y) {
            const T* srow = src + y * src_row_stride;
            T* drow = dst + y * dst_row_stride;
            if (!rgb) {
                for (int32_t x = 0; x < width; ++x) {
                    float c = static_cast<float>(srow[x]);
                    c *= exp_scale;
                    c -= half_max;
                    c *= con_scale;
                    c += half_max;
                    if (has_hs) {
                        const float level = clamp_f32(c / maximum, 0.0f, 1.0f);
                        const float smooth = level * level * (3.0f - 2.0f * level);
                        const float delta = maximum * (
                            highlights * smooth * (1.0f - level)
                            + shadows * (1.0f - smooth) * level
                        );
                        c += delta;
                    }
                    drow[x] = store_toned_value<T>(c, maximum);
                }
            } else {
                const int64_t stride_px = static_cast<int64_t>(channels);
                for (int32_t x = 0; x < width; ++x) {
                    const int64_t idx = static_cast<int64_t>(x) * stride_px;
                    float c0 = static_cast<float>(srow[idx + 0]);
                    float c1 = static_cast<float>(srow[idx + 1]);
                    float c2 = static_cast<float>(srow[idx + 2]);
                    c0 = (c0 * exp_scale - half_max) * con_scale + half_max;
                    c1 = (c1 * exp_scale - half_max) * con_scale + half_max;
                    c2 = (c2 * exp_scale - half_max) * con_scale + half_max;
                    if (has_hs) {
                        const float luma = c0 * 0.114f + c1 * 0.587f + c2 * 0.299f;
                        const float level = clamp_f32(luma / maximum, 0.0f, 1.0f);
                        const float smooth = level * level * (3.0f - 2.0f * level);
                        const float delta = maximum * (
                            highlights * smooth * (1.0f - level)
                            + shadows * (1.0f - smooth) * level
                        );
                        c0 += delta;
                        c1 += delta;
                        c2 += delta;
                    }
                    if (has_sat) {
                        const float luma = c0 * 0.114f + c1 * 0.587f + c2 * 0.299f;
                        c0 = (c0 - luma) * sat_mul + luma;
                        c1 = (c1 - luma) * sat_mul + luma;
                        c2 = (c2 - luma) * sat_mul + luma;
                    }
                    if (has_temp) {
                        c0 *= temp_b;
                        c2 *= temp_r;
                    }
                    drow[idx + 0] = store_toned_value<T>(c0, maximum);
                    drow[idx + 1] = store_toned_value<T>(c1, maximum);
                    drow[idx + 2] = store_toned_value<T>(c2, maximum);
                    if (has_alpha) {
                        drow[idx + 3] = srow[idx + 3];
                    }
                }
            }
        }
    };

    if (static_cast<int64_t>(height) * static_cast<int64_t>(width) >= 16384 && height >= 64) {
        parallel_bands(height, 64, num_threads, run_rows);
    } else {
        run_rows(0, height);
    }
}

template <typename T>
void color_similarity_typed(
    const T* patch,
    int64_t row_stride,
    float* out,
    int32_t height,
    int32_t width,
    int32_t channels,
    const float* ref_255,
    int32_t ref_len,
    float dtype_max,
    int32_t tolerance,
    int32_t num_threads
) {
    const float scale = static_cast<float>(255.0 / static_cast<double>(dtype_max));
    const bool needs_scale = (dtype_max != 255.0f);
    const int32_t clamped_tol = tolerance < 1 ? 1 : (tolerance > 100 ? 100 : tolerance);
    const double limit = static_cast<double>(clamped_tol) * 2.55;
    const float inner = static_cast<float>(limit * 0.65);
    const float outer = static_cast<float>(std::max(static_cast<double>(inner) + 1.0, limit * 1.15));
    const float inv_span = static_cast<float>(1.0 / (static_cast<double>(outer) - static_cast<double>(inner)));

    const bool use_rgb = (channels >= 3 && ref_len >= 3);
    const float ref_b = (ref_len > 0) ? ref_255[0] : 0.0f;
    const float ref_g = (ref_len > 1) ? ref_255[1] : 0.0f;
    const float ref_r = (ref_len > 2) ? ref_255[2] : 0.0f;
    const float luma_b = static_cast<float>(0.114 * static_cast<double>(scale));
    const float luma_g = static_cast<float>(0.587 * static_cast<double>(scale));
    const float luma_r = static_cast<float>(0.299 * static_cast<double>(scale));
    constexpr float kInv256 = 1.0f / 256.0f;
    constexpr float kInv9 = 1.0f / 9.0f;

    auto run_rows = [&](int64_t y0, int64_t y1) {
        for (int64_t y = y0; y < y1; ++y) {
            const T* prow = patch + y * row_stride;
            float* orow = out + y * static_cast<int64_t>(width);
            if (use_rgb) {
                const int64_t stride_px = static_cast<int64_t>(channels);
                for (int32_t x = 0; x < width; ++x) {
                    const int64_t idx = static_cast<int64_t>(x) * stride_px;
                    float b = static_cast<float>(prow[idx + 0]);
                    float g = static_cast<float>(prow[idx + 1]);
                    float r = static_cast<float>(prow[idx + 2]);
                    if (needs_scale) {
                        b *= scale;
                        g *= scale;
                        r *= scale;
                    }
                    const float rm = (r + ref_r) * 0.5f;
                    const float dr = r - ref_r;
                    const float dg = g - ref_g;
                    const float db = b - ref_b;
                    const float w_r = rm * kInv256 + 2.0f;
                    const float w_b = (255.0f - rm) * kInv256 + 2.0f;
                    float acc = (dr * dr * w_r + dg * dg * 4.0f + db * db * w_b) * kInv9;
                    if (acc < 0.0f) {
                        acc = 0.0f;
                    }
                    const float dist = std::sqrt(acc);
                    const float t = clamp_f32((dist - inner) * inv_span, 0.0f, 1.0f);
                    const float s = ((-2.0f * t) + 3.0f) * t * t;
                    orow[x] = 1.0f - s;
                }
            } else if (channels >= 3) {
                const int64_t stride_px = static_cast<int64_t>(channels);
                for (int32_t x = 0; x < width; ++x) {
                    const int64_t idx = static_cast<int64_t>(x) * stride_px;
                    const float luma = static_cast<float>(prow[idx + 0]) * luma_b
                                     + static_cast<float>(prow[idx + 1]) * luma_g
                                     + static_cast<float>(prow[idx + 2]) * luma_r;
                    const float dist = std::fabs(luma - ref_b);
                    const float t = clamp_f32((dist - inner) * inv_span, 0.0f, 1.0f);
                    const float s = ((-2.0f * t) + 3.0f) * t * t;
                    orow[x] = 1.0f - s;
                }
            } else {
                const int64_t stride_px = static_cast<int64_t>(channels);
                for (int32_t x = 0; x < width; ++x) {
                    float val = static_cast<float>(prow[static_cast<int64_t>(x) * stride_px]);
                    if (needs_scale) {
                        val *= scale;
                    }
                    const float dist = std::fabs(val - ref_b);
                    const float t = clamp_f32((dist - inner) * inv_span, 0.0f, 1.0f);
                    const float s = ((-2.0f * t) + 3.0f) * t * t;
                    orow[x] = 1.0f - s;
                }
            }
        }
    };

    if (static_cast<int64_t>(height) * static_cast<int64_t>(width) >= 16384 && height >= 64) {
        parallel_bands(height, 64, num_threads, run_rows);
    } else {
        run_rows(0, height);
    }
}

}  // namespace

int32_t of_retouch_adjust_tones(
    const void* src,
    int64_t src_row_stride_elems,
    void* dst,
    int64_t dst_row_stride_elems,
    int32_t height,
    int32_t width,
    int32_t channels,
    int32_t elem_kind,
    float maximum,
    float exposure,
    float contrast,
    float highlights,
    float shadows,
    float saturation,
    float temperature,
    int32_t num_threads
) {
    if (src == nullptr || dst == nullptr) {
        return -1;
    }
    if (height <= 0 || width <= 0) {
        return 0;
    }
    if (channels != 1 && channels != 3 && channels != 4) {
        return -2;
    }
    const int64_t min_stride = static_cast<int64_t>(width) * static_cast<int64_t>(channels);
    if (src_row_stride_elems < min_stride || dst_row_stride_elems < min_stride) {
        return -3;
    }
    if (!(maximum > 0.0f) || !std::isfinite(maximum)) {
        return -4;
    }
    switch (elem_kind) {
        case RETOUCH_U8:
            adjust_tones_typed<uint8_t>(
                static_cast<const uint8_t*>(src), src_row_stride_elems,
                static_cast<uint8_t*>(dst), dst_row_stride_elems,
                height, width, channels, maximum,
                exposure, contrast, highlights, shadows, saturation, temperature, num_threads
            );
            return 0;
        case RETOUCH_U16:
            adjust_tones_typed<uint16_t>(
                static_cast<const uint16_t*>(src), src_row_stride_elems,
                static_cast<uint16_t*>(dst), dst_row_stride_elems,
                height, width, channels, maximum,
                exposure, contrast, highlights, shadows, saturation, temperature, num_threads
            );
            return 0;
        case RETOUCH_F32:
            adjust_tones_typed<float>(
                static_cast<const float*>(src), src_row_stride_elems,
                static_cast<float*>(dst), dst_row_stride_elems,
                height, width, channels, maximum,
                exposure, contrast, highlights, shadows, saturation, temperature, num_threads
            );
            return 0;
        default:
            return -5;
    }
}

int32_t of_retouch_brush_mask(
    float* out,
    int32_t diameter,
    double hardness,
    int32_t num_threads
) {
    if (out == nullptr || diameter <= 0) {
        return -1;
    }
    if (diameter == 1) {
        out[0] = 1.0f;
        return 0;
    }
    const double h_d = hardness < 0.0 ? 0.0 : (hardness > 1.0 ? 1.0 : hardness);
    const float h = static_cast<float>(h_d);
    const float radius = static_cast<float>(static_cast<double>(diameter) * 0.5);
    const float center = static_cast<float>(static_cast<double>(diameter - 1) * 0.5);

    if (h_d >= 1.0) {
        const float r2 = radius * radius;
        auto run_hard = [&](int64_t y0, int64_t y1) {
            for (int64_t y = y0; y < y1; ++y) {
                const float dy = static_cast<float>(y) - center;
                const float dy2 = dy * dy;
                float* row = out + y * static_cast<int64_t>(diameter);
                for (int32_t x = 0; x < diameter; ++x) {
                    const float dx = static_cast<float>(x) - center;
                    row[x] = (dy2 + dx * dx <= r2) ? 1.0f : 0.0f;
                }
            }
        };
        if (diameter >= 128) {
            parallel_bands(diameter, 64, num_threads, run_hard);
        } else {
            run_hard(0, diameter);
        }
        return 0;
    }

    const auto& lut = cosine_falloff_lut();
    const float inv_radius = static_cast<float>(1.0 / static_cast<double>(radius));
    const float inv_one_minus_h = static_cast<float>(1.0 / (1.0 - h_d));
    const float lut_scale = static_cast<float>(kCosineLutSize);

    auto run_soft = [&](int64_t y0, int64_t y1) {
        for (int64_t y = y0; y < y1; ++y) {
            const float dy = static_cast<float>(y) - center;
            const float dy2 = dy * dy;
            float* row = out + y * static_cast<int64_t>(diameter);
            for (int32_t x = 0; x < diameter; ++x) {
                const float dx = static_cast<float>(x) - center;
                const float dist = std::sqrt(dy2 + dx * dx) * inv_radius;
                if (dist > 1.0f) {
                    row[x] = 0.0f;
                } else {
                    const float t = clamp_f32((dist - h) * inv_one_minus_h, 0.0f, 1.0f);
                    int32_t idx = static_cast<int32_t>(std::nearbyintf(t * lut_scale));
                    if (idx < 0) idx = 0;
                    if (idx > kCosineLutSize) idx = kCosineLutSize;
                    row[x] = lut[static_cast<size_t>(idx)];
                }
            }
        }
    };

    if (diameter >= 128) {
        parallel_bands(diameter, 64, num_threads, run_soft);
    } else {
        run_soft(0, diameter);
    }
    return 0;
}

int32_t of_retouch_color_similarity_mask(
    const void* patch,
    int64_t patch_row_stride_elems,
    float* out,
    int32_t height,
    int32_t width,
    int32_t channels,
    int32_t elem_kind,
    const float* ref_255,
    int32_t ref_len,
    float dtype_max,
    int32_t tolerance,
    int32_t num_threads
) {
    if (patch == nullptr || out == nullptr) {
        return -1;
    }
    if (height <= 0 || width <= 0) {
        return 0;
    }
    if (channels != 1 && channels != 3 && channels != 4) {
        return -2;
    }
    const int64_t min_stride = static_cast<int64_t>(width) * static_cast<int64_t>(channels);
    if (patch_row_stride_elems < min_stride) {
        return -3;
    }
    if (!(dtype_max > 0.0f) || !std::isfinite(dtype_max)) {
        return -4;
    }
    switch (elem_kind) {
        case RETOUCH_U8:
            color_similarity_typed<uint8_t>(
                static_cast<const uint8_t*>(patch), patch_row_stride_elems, out,
                height, width, channels, ref_255, ref_len, dtype_max, tolerance, num_threads
            );
            return 0;
        case RETOUCH_U16:
            color_similarity_typed<uint16_t>(
                static_cast<const uint16_t*>(patch), patch_row_stride_elems, out,
                height, width, channels, ref_255, ref_len, dtype_max, tolerance, num_threads
            );
            return 0;
        case RETOUCH_F32:
            color_similarity_typed<float>(
                static_cast<const float*>(patch), patch_row_stride_elems, out,
                height, width, channels, ref_255, ref_len, dtype_max, tolerance, num_threads
            );
            return 0;
        default:
            return -5;
    }
}

namespace {

inline int32_t reflect_101(int32_t i, int32_t n) {
    if (n <= 1) {
        return 0;
    }
    while (i < 0 || i >= n) {
        if (i < 0) {
            i = -i;
        } else {
            i = 2 * (n - 1) - i;
        }
    }
    return i;
}

}  // namespace

int32_t of_retouch_source_index_update(
    const float* src_bgr,
    const float* base_bgr,
    int64_t base_row_stride_elems,
    const uint8_t* valid_mask,
    float* best_score,
    int64_t score_row_stride,
    void* best_idx,
    int64_t idx_row_stride,
    bool idx_u16,
    uint8_t* any_valid,
    int64_t any_row_stride,
    int32_t height,
    int32_t width,
    int32_t frame_idx,
    int32_t num_threads
) {
    if (src_bgr == nullptr || base_bgr == nullptr || best_score == nullptr
        || best_idx == nullptr || any_valid == nullptr) {
        return -1;
    }
    if (height <= 0 || width <= 0) {
        return 0;
    }
    const int64_t w64 = static_cast<int64_t>(width);
    const int64_t h64 = static_cast<int64_t>(height);
    const int64_t src_row_stride = w64 * 3;
    if (base_row_stride_elems < src_row_stride) {
        return -2;
    }
    if (score_row_stride < w64 || idx_row_stride < w64 || any_row_stride < w64) {
        return -3;
    }
    const size_t npix = static_cast<size_t>(h64) * static_cast<size_t>(w64);
    std::vector<float> diff_raw(npix);
    std::vector<float> gray(npix);
    std::vector<float> abs_lap(npix);

    const int64_t band = 64;
    auto run_initial = [&](int64_t y0, int64_t y1) {
        for (int64_t y = y0; y < y1; ++y) {
            const float* srow = src_bgr + y * src_row_stride;
            const float* brow = base_bgr + y * base_row_stride_elems;
            const size_t row = static_cast<size_t>(y) * static_cast<size_t>(width);
            for (int32_t x = 0; x < width; ++x) {
                const int64_t idx = static_cast<int64_t>(x) * 3;
                const float sb = srow[idx + 0];
                const float sg = srow[idx + 1];
                const float sr = srow[idx + 2];
                const float bb = brow[idx + 0];
                const float bg = brow[idx + 1];
                const float br = brow[idx + 2];
                const size_t p = row + static_cast<size_t>(x);
                diff_raw[p] = (std::fabs(sb - bb) + std::fabs(sg - bg) + std::fabs(sr - br)) / 3.0f;
                gray[p] = 0.114f * sb + 0.587f * sg + 0.299f * sr;
            }
        }
    };
    if (h64 * w64 >= 16384) {
        parallel_bands(height, band, num_threads, run_initial);
    } else {
        run_initial(0, height);
    }

    auto run_lap = [&](int64_t y0, int64_t y1) {
        for (int64_t y = y0; y < y1; ++y) {
            const int32_t ym2 = reflect_101(static_cast<int32_t>(y) - 2, height);
            const int32_t ym1 = reflect_101(static_cast<int32_t>(y) - 1, height);
            const int32_t yp1 = reflect_101(static_cast<int32_t>(y) + 1, height);
            const int32_t yp2 = reflect_101(static_cast<int32_t>(y) + 2, height);
            (void)ym2;
            (void)yp2;
            const size_t row = static_cast<size_t>(y) * static_cast<size_t>(width);
            const size_t row_m1 = static_cast<size_t>(ym1) * static_cast<size_t>(width);
            const size_t row_p1 = static_cast<size_t>(yp1) * static_cast<size_t>(width);
            for (int32_t x = 0; x < width; ++x) {
                const int32_t xm1 = reflect_101(x - 1, width);
                const int32_t xp1 = reflect_101(x + 1, width);
                const float center = gray[row + static_cast<size_t>(x)];
                // OpenCV cv2.Laplacian(src, CV_32F, ksize=3) uses 2nd-order Sobel sum: [2,0,2; 0,-8,0; 2,0,2].
                const float lap = 2.0f * (
                    gray[row_m1 + static_cast<size_t>(xm1)]
                    + gray[row_m1 + static_cast<size_t>(xp1)]
                    + gray[row_p1 + static_cast<size_t>(xm1)]
                    + gray[row_p1 + static_cast<size_t>(xp1)])
                    - 8.0f * center;
                abs_lap[row + static_cast<size_t>(x)] = std::fabs(lap);
            }
        }
    };
    if (h64 * w64 >= 16384) {
        parallel_bands(height, band, num_threads, run_lap);
    } else {
        run_lap(0, height);
    }

    std::vector<int32_t> xm2(w64), xm1(w64), xp1(w64), xp2(w64);
    for (int32_t x = 0; x < width; ++x) {
        xm2[static_cast<size_t>(x)] = reflect_101(x - 2, width);
        xm1[static_cast<size_t>(x)] = reflect_101(x - 1, width);
        xp1[static_cast<size_t>(x)] = reflect_101(x + 1, width);
        xp2[static_cast<size_t>(x)] = reflect_101(x + 2, width);
    }
    auto run_hblur = [&](int64_t y0, int64_t y1) {
        std::vector<float> tmp_d(static_cast<size_t>(width));
        std::vector<float> tmp_s(static_cast<size_t>(width));
        for (int64_t y = y0; y < y1; ++y) {
            const size_t row = static_cast<size_t>(y) * static_cast<size_t>(width);
            float* drow = diff_raw.data() + row;
            float* srow = abs_lap.data() + row;
            for (int32_t x = 0; x < width; ++x) {
                const int32_t i0 = xm2[static_cast<size_t>(x)];
                const int32_t i1 = xm1[static_cast<size_t>(x)];
                const int32_t i2 = xp1[static_cast<size_t>(x)];
                const int32_t i3 = xp2[static_cast<size_t>(x)];
                tmp_d[static_cast<size_t>(x)] = 0.0625f * drow[i0] + 0.25f * drow[i1]
                    + 0.375f * drow[x] + 0.25f * drow[i2] + 0.0625f * drow[i3];
                tmp_s[static_cast<size_t>(x)] = 0.0625f * srow[i0] + 0.25f * srow[i1]
                    + 0.375f * srow[x] + 0.25f * srow[i2] + 0.0625f * srow[i3];
            }
            for (int32_t x = 0; x < width; ++x) {
                drow[x] = tmp_d[static_cast<size_t>(x)];
                srow[x] = tmp_s[static_cast<size_t>(x)];
            }
        }
    };
    if (h64 * w64 >= 16384) {
        parallel_bands(height, band, num_threads, run_hblur);
    } else {
        run_hblur(0, height);
    }

    auto run_update = [&](int64_t y0, int64_t y1) {
        for (int64_t y = y0; y < y1; ++y) {
            const int32_t ym2 = reflect_101(static_cast<int32_t>(y) - 2, height);
            const int32_t ym1 = reflect_101(static_cast<int32_t>(y) - 1, height);
            const int32_t yp1 = reflect_101(static_cast<int32_t>(y) + 1, height);
            const int32_t yp2 = reflect_101(static_cast<int32_t>(y) + 2, height);
            const size_t width_sz = static_cast<size_t>(width);
            const float* dm2 = diff_raw.data() + static_cast<size_t>(ym2) * width_sz;
            const float* dm1 = diff_raw.data() + static_cast<size_t>(ym1) * width_sz;
            const float* dc = diff_raw.data() + static_cast<size_t>(y) * width_sz;
            const float* dp1 = diff_raw.data() + static_cast<size_t>(yp1) * width_sz;
            const float* dp2 = diff_raw.data() + static_cast<size_t>(yp2) * width_sz;
            const float* sm2 = abs_lap.data() + static_cast<size_t>(ym2) * width_sz;
            const float* sm1 = abs_lap.data() + static_cast<size_t>(ym1) * width_sz;
            const float* sc = abs_lap.data() + static_cast<size_t>(y) * width_sz;
            const float* sp1 = abs_lap.data() + static_cast<size_t>(yp1) * width_sz;
            const float* sp2 = abs_lap.data() + static_cast<size_t>(yp2) * width_sz;
            float* score_row = best_score + y * score_row_stride;
            uint8_t* idx_row_u8 = static_cast<uint8_t*>(best_idx) + y * idx_row_stride;
            uint16_t* idx_row_u16 = static_cast<uint16_t*>(best_idx) + y * idx_row_stride;
            uint8_t* valid_row = any_valid + y * any_row_stride;
            const uint8_t* mask_row = valid_mask ? valid_mask + y * width_sz : nullptr;
            for (int32_t x = 0; x < width; ++x) {
                const float diff = 0.0625f * dm2[x] + 0.25f * dm1[x]
                    + 0.375f * dc[x] + 0.25f * dp1[x] + 0.0625f * dp2[x];
                const float sharp = 0.0625f * sm2[x] + 0.25f * sm1[x]
                    + 0.375f * sc[x] + 0.25f * sp1[x] + 0.0625f * sp2[x];
                if (mask_row != nullptr && mask_row[x] == 0) {
                    continue;
                }
                valid_row[x] = 1;
                const float score = diff - 1e-4f * sharp;
                if (score < score_row[x]) {
                    score_row[x] = score;
                    if (idx_u16) {
                        idx_row_u16[x] = static_cast<uint16_t>(frame_idx);
                    } else {
                        idx_row_u8[x] = static_cast<uint8_t>(frame_idx);
                    }
                }
            }
        }
    };
    if (h64 * w64 >= 16384) {
        parallel_bands(height, band, num_threads, run_update);
    } else {
        run_update(0, height);
    }
    return 0;
}

}  // namespace openfocus
