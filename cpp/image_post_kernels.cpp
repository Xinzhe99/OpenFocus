#include "image_post_kernels.hpp"

#include "thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace openfocus {
namespace {

constexpr int64_t kParallelPixelThreshold = 16384;
constexpr int64_t kParallelBandRows = 64;

inline float clamp_f32(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

template <typename T>
inline T store_flat_field(float q, float float_max_clamp);

template <>
inline uint8_t store_flat_field<uint8_t>(float q, float /*float_max_clamp*/) {
    const float r = std::nearbyintf(q);
    if (!(r >= 0.0f)) {
        return 0;
    }
    if (r >= 255.0f) {
        return 255;
    }
    return static_cast<uint8_t>(r);
}

template <>
inline uint16_t store_flat_field<uint16_t>(float q, float /*float_max_clamp*/) {
    const float r = std::nearbyintf(q);
    if (!(r >= 0.0f)) {
        return 0;
    }
    if (r >= 65535.0f) {
        return 65535;
    }
    return static_cast<uint16_t>(r);
}

template <>
inline float store_flat_field<float>(float q, float float_max_clamp) {
    return clamp_f32(q, 0.0f, float_max_clamp);
}

template <typename T>
void apply_flat_field_row(
    const T* srow,
    T* drow,
    const float* grow,
    int32_t width,
    int32_t src_ch,
    int32_t gain_ch,
    float float_max_clamp
) {
    if (src_ch == 1) {
        if (gain_ch == 1) {
            for (int32_t x = 0; x < width; ++x) {
                drow[x] = store_flat_field<T>(static_cast<float>(srow[x]) / grow[x], float_max_clamp);
            }
        } else if (gain_ch == 3) {
            for (int32_t x = 0; x < width; ++x) {
                const int64_t gidx = static_cast<int64_t>(x) * 3;
                const float g = (grow[gidx + 0] + grow[gidx + 1] + grow[gidx + 2]) / 3.0f;
                drow[x] = store_flat_field<T>(static_cast<float>(srow[x]) / g, float_max_clamp);
            }
        } else {
            for (int32_t x = 0; x < width; ++x) {
                const int64_t gidx = static_cast<int64_t>(x) * 4;
                const float g = (grow[gidx + 0] + grow[gidx + 1] + grow[gidx + 2] + grow[gidx + 3]) * 0.25f;
                drow[x] = store_flat_field<T>(static_cast<float>(srow[x]) / g, float_max_clamp);
            }
        }
        return;
    }

    if (src_ch == 3) {
        if (gain_ch == 1) {
            for (int32_t x = 0; x < width; ++x) {
                const float g = grow[x];
                const int64_t sidx = static_cast<int64_t>(x) * 3;
                drow[sidx + 0] = store_flat_field<T>(static_cast<float>(srow[sidx + 0]) / g, float_max_clamp);
                drow[sidx + 1] = store_flat_field<T>(static_cast<float>(srow[sidx + 1]) / g, float_max_clamp);
                drow[sidx + 2] = store_flat_field<T>(static_cast<float>(srow[sidx + 2]) / g, float_max_clamp);
            }
        } else {
            const int64_t n = static_cast<int64_t>(width) * 3;
            for (int64_t i = 0; i < n; ++i) {
                drow[i] = store_flat_field<T>(static_cast<float>(srow[i]) / grow[i], float_max_clamp);
            }
        }
        return;
    }

    if (gain_ch == 1) {
        for (int32_t x = 0; x < width; ++x) {
            const float g = grow[x];
            const int64_t sidx = static_cast<int64_t>(x) * 4;
            drow[sidx + 0] = store_flat_field<T>(static_cast<float>(srow[sidx + 0]) / g, float_max_clamp);
            drow[sidx + 1] = store_flat_field<T>(static_cast<float>(srow[sidx + 1]) / g, float_max_clamp);
            drow[sidx + 2] = store_flat_field<T>(static_cast<float>(srow[sidx + 2]) / g, float_max_clamp);
            drow[sidx + 3] = srow[sidx + 3];
        }
    } else {
        const int64_t g_step = static_cast<int64_t>(gain_ch);
        for (int32_t x = 0; x < width; ++x) {
            const int64_t sidx = static_cast<int64_t>(x) * 4;
            const int64_t gidx = static_cast<int64_t>(x) * g_step;
            drow[sidx + 0] = store_flat_field<T>(static_cast<float>(srow[sidx + 0]) / grow[gidx + 0], float_max_clamp);
            drow[sidx + 1] = store_flat_field<T>(static_cast<float>(srow[sidx + 1]) / grow[gidx + 1], float_max_clamp);
            drow[sidx + 2] = store_flat_field<T>(static_cast<float>(srow[sidx + 2]) / grow[gidx + 2], float_max_clamp);
            drow[sidx + 3] = srow[sidx + 3];
        }
    }
}

template <typename T>
void apply_flat_field_typed(
    const T* src,
    T* dst,
    const float* gain,
    int32_t height,
    int32_t width,
    int32_t src_ch,
    int32_t gain_ch,
    float float_max_clamp,
    int32_t num_threads
) {
    const int64_t src_row_stride = static_cast<int64_t>(width) * static_cast<int64_t>(src_ch);
    const int64_t gain_row_stride = static_cast<int64_t>(width) * static_cast<int64_t>(gain_ch);

    auto run_rows = [&](int64_t y0, int64_t y1) {
        for (int64_t y = y0; y < y1; ++y) {
            apply_flat_field_row<T>(
                src + y * src_row_stride,
                dst + y * src_row_stride,
                gain + y * gain_row_stride,
                width,
                src_ch,
                gain_ch,
                float_max_clamp
            );
        }
    };

    if (static_cast<int64_t>(height) * static_cast<int64_t>(width) >= kParallelPixelThreshold) {
        parallel_bands(height, kParallelBandRows, num_threads, run_rows);
    } else {
        run_rows(0, height);
    }
}

template <bool Invert, bool HasGamma>
void colorize_row(
    const float* irow,
    const uint8_t* lut_bgr,
    uint8_t* orow,
    int32_t width,
    float eff_gamma
) {
    for (int32_t x = 0; x < width; ++x) {
        const float v = irow[x];
        const int64_t out_off = static_cast<int64_t>(x) * 3;
        if (!std::isfinite(v)) {
            orow[out_off + 0] = 96;
            orow[out_off + 1] = 96;
            orow[out_off + 2] = 96;
            continue;
        }
        float xval = clamp_f32(v, 0.0f, 1.0f);
        if constexpr (Invert) {
            xval = 1.0f - xval;
        }
        if constexpr (HasGamma) {
            xval = std::pow(xval, eff_gamma);
        }
        const float scaled = clamp_f32(xval * 255.0f, 0.0f, 255.0f);
        int32_t idx = static_cast<int32_t>(scaled);
        if (idx < 0) {
            idx = 0;
        } else if (idx > 255) {
            idx = 255;
        }
        const int32_t lut_off = idx * 3;
        orow[out_off + 0] = lut_bgr[lut_off + 0];
        orow[out_off + 1] = lut_bgr[lut_off + 1];
        orow[out_off + 2] = lut_bgr[lut_off + 2];
    }
}

template <bool Invert, bool HasGamma>
void colorize_dispatch(
    const float* index01,
    const uint8_t* lut_bgr,
    uint8_t* out_bgr,
    int32_t height,
    int32_t width,
    float eff_gamma,
    int32_t num_threads
) {
    const int64_t row_w = static_cast<int64_t>(width);
    const int64_t out_row_stride = row_w * 3;

    auto run_rows = [&](int64_t y0, int64_t y1) {
        for (int64_t y = y0; y < y1; ++y) {
            colorize_row<Invert, HasGamma>(
                index01 + y * row_w,
                lut_bgr,
                out_bgr + y * out_row_stride,
                width,
                eff_gamma
            );
        }
    };

    if (static_cast<int64_t>(height) * row_w >= kParallelPixelThreshold) {
        parallel_bands(height, kParallelBandRows, num_threads, run_rows);
    } else {
        run_rows(0, height);
    }
}

}  // namespace

int32_t of_apply_flat_field(
    const void* src,
    void* dst,
    const float* gain,
    int32_t height,
    int32_t width,
    int32_t src_ch,
    int32_t gain_ch,
    int32_t elem_kind,
    float float_max_clamp,
    int32_t num_threads
) {
    if (height < 0 || width < 0) {
        return -1;
    }
    if (src_ch != 1 && src_ch != 3 && src_ch != 4) {
        return -2;
    }
    if (gain_ch != 1 && gain_ch != 3 && gain_ch != 4) {
        return -3;
    }
    if (src_ch == 3 && gain_ch == 4) {
        return -3;
    }
    if (elem_kind != IMAGE_POST_U8 && elem_kind != IMAGE_POST_U16 && elem_kind != IMAGE_POST_F32) {
        return -4;
    }
    if (elem_kind == IMAGE_POST_F32 && (!(float_max_clamp >= 0.0f) || !std::isfinite(float_max_clamp))) {
        return -5;
    }
    if (height == 0 || width == 0) {
        return 0;
    }
    if (src == nullptr || dst == nullptr || gain == nullptr) {
        return -1;
    }

    switch (elem_kind) {
        case IMAGE_POST_U8:
            apply_flat_field_typed<uint8_t>(
                static_cast<const uint8_t*>(src),
                static_cast<uint8_t*>(dst),
                gain, height, width, src_ch, gain_ch, float_max_clamp, num_threads
            );
            return 0;
        case IMAGE_POST_U16:
            apply_flat_field_typed<uint16_t>(
                static_cast<const uint16_t*>(src),
                static_cast<uint16_t*>(dst),
                gain, height, width, src_ch, gain_ch, float_max_clamp, num_threads
            );
            return 0;
        case IMAGE_POST_F32:
            apply_flat_field_typed<float>(
                static_cast<const float*>(src),
                static_cast<float*>(dst),
                gain, height, width, src_ch, gain_ch, float_max_clamp, num_threads
            );
            return 0;
        default:
            return -4;
    }
}

int32_t of_colormap_colorize(
    const float* index01,
    const uint8_t* lut_bgr,
    uint8_t* out_bgr,
    int32_t height,
    int32_t width,
    bool invert,
    float gamma,
    int32_t num_threads
) {
    if (height < 0 || width < 0) {
        return -1;
    }
    if (height == 0 || width == 0) {
        return 0;
    }
    if (index01 == nullptr || lut_bgr == nullptr || out_bgr == nullptr) {
        return -1;
    }

    const bool has_gamma = std::fabs(gamma - 1.0f) > 1e-6f;
    const float eff_gamma = has_gamma ? std::max(0.05f, gamma) : 1.0f;

    if (!invert && !has_gamma) {
        colorize_dispatch<false, false>(index01, lut_bgr, out_bgr, height, width, eff_gamma, num_threads);
    } else if (invert && !has_gamma) {
        colorize_dispatch<true, false>(index01, lut_bgr, out_bgr, height, width, eff_gamma, num_threads);
    } else if (!invert && has_gamma) {
        colorize_dispatch<false, true>(index01, lut_bgr, out_bgr, height, width, eff_gamma, num_threads);
    } else {
        colorize_dispatch<true, true>(index01, lut_bgr, out_bgr, height, width, eff_gamma, num_threads);
    }
    return 0;
}

int32_t of_depth_estimate_indices(
    const float* index,
    const uint8_t* valid_mask,
    uint16_t* out,
    int32_t height,
    int32_t width,
    int32_t count,
    int32_t num_threads
) {
    if (count < 2 || count > 65535) {
        return -2;
    }
    if (height < 0 || width < 0) {
        return -1;
    }
    if (height == 0 || width == 0) {
        return 0;
    }
    if (index == nullptr || out == nullptr) {
        return -1;
    }

    const int64_t row_w = static_cast<int64_t>(width);
    const double scale = static_cast<double>(count - 1);

    auto run_rows = [&](int64_t y0, int64_t y1) {
        if (valid_mask == nullptr) {
            for (int64_t y = y0; y < y1; ++y) {
                const float* irow = index + y * row_w;
                uint16_t* orow = out + y * row_w;
                for (int32_t x = 0; x < width; ++x) {
                    const float v = irow[x];
                    if (std::isfinite(v)) {
                        const double clamped = std::clamp(static_cast<double>(v), 0.0, 1.0);
                        orow[x] = static_cast<uint16_t>(
                            static_cast<uint32_t>(std::floor(clamped * scale + 0.5)) + 1u
                        );
                    } else {
                        orow[x] = 0;
                    }
                }
            }
        } else {
            for (int64_t y = y0; y < y1; ++y) {
                const float* irow = index + y * row_w;
                const uint8_t* mrow = valid_mask + y * row_w;
                uint16_t* orow = out + y * row_w;
                for (int32_t x = 0; x < width; ++x) {
                    const float v = irow[x];
                    if (mrow[x] != 0 && std::isfinite(v)) {
                        const double clamped = std::clamp(static_cast<double>(v), 0.0, 1.0);
                        orow[x] = static_cast<uint16_t>(
                            static_cast<uint32_t>(std::floor(clamped * scale + 0.5)) + 1u
                        );
                    } else {
                        orow[x] = 0;
                    }
                }
            }
        }
    };

    if (static_cast<int64_t>(height) * row_w >= kParallelPixelThreshold) {
        parallel_bands(height, kParallelBandRows, num_threads, run_rows);
    } else {
        run_rows(0, height);
    }
    return 0;
}

}  // namespace openfocus
