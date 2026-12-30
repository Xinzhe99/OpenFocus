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

namespace {

template <bool Promote, typename DstT, typename SrcT>
inline DstT depth_render_cast(SrcT value) {
    if constexpr (Promote) {
        return static_cast<DstT>(static_cast<uint16_t>(value) * 257u);
    } else {
        return static_cast<DstT>(value);
    }
}

template <bool Promote, typename SrcT, typename DstT>
inline void depth_render_copy_pixel(const SrcT* src, int64_t src_ch_stride,
                                    DstT* dst, int32_t channels) {
    if (channels == 3) {
        dst[0] = depth_render_cast<Promote, DstT>(src[0]);
        dst[1] = depth_render_cast<Promote, DstT>(src[src_ch_stride]);
        dst[2] = depth_render_cast<Promote, DstT>(src[2 * src_ch_stride]);
    } else if (channels == 4) {
        dst[0] = depth_render_cast<Promote, DstT>(src[0]);
        dst[1] = depth_render_cast<Promote, DstT>(src[src_ch_stride]);
        dst[2] = depth_render_cast<Promote, DstT>(src[2 * src_ch_stride]);
        dst[3] = depth_render_cast<Promote, DstT>(src[3 * src_ch_stride]);
    } else {
        for (int32_t c = 0; c < channels; ++c) {
            dst[c] = depth_render_cast<Promote, DstT>(src[c * src_ch_stride]);
        }
    }
}

template <typename SrcT, typename DstT>
int32_t depth_render_uniform(
    const uint16_t* indices,
    int64_t idx_stride_row,
    int64_t idx_stride_col,
    const DepthRenderFrameView* frames,
    int32_t frame_count,
    DstT* out,
    int32_t width,
    int32_t channels,
    int32_t row_start,
    int32_t row_stop
) {
    const int64_t out_row = static_cast<int64_t>(width) * channels;
    for (int64_t y = row_start; y < row_stop; ++y) {
        const uint16_t* irow = indices + y * idx_stride_row;
        DstT* orow = out + y * out_row;
        for (int64_t x = 0; x < width; ++x) {
            const uint32_t idx = irow[x * idx_stride_col];
            DstT* dst = orow + x * channels;
            if (idx == 0) {
                for (int32_t c = 0; c < channels; ++c) {
                    dst[c] = static_cast<DstT>(0);
                }
                continue;
            }
            if (idx > static_cast<uint32_t>(frame_count)) {
                return 1;
            }
            const DepthRenderFrameView& frame = frames[idx - 1];
            const SrcT* src = static_cast<const SrcT*>(frame.data)
                + y * frame.stride_row + x * frame.stride_col;
            depth_render_copy_pixel<false>(src, frame.stride_ch, dst, channels);
        }
    }
    return 0;
}

int32_t depth_render_mixed(
    const uint16_t* indices,
    int64_t idx_stride_row,
    int64_t idx_stride_col,
    const DepthRenderFrameView* frames,
    int32_t frame_count,
    uint16_t* out,
    int32_t width,
    int32_t channels,
    int32_t row_start,
    int32_t row_stop
) {
    const int64_t out_row = static_cast<int64_t>(width) * channels;
    for (int64_t y = row_start; y < row_stop; ++y) {
        const uint16_t* irow = indices + y * idx_stride_row;
        uint16_t* orow = out + y * out_row;
        for (int64_t x = 0; x < width; ++x) {
            const uint32_t idx = irow[x * idx_stride_col];
            uint16_t* dst = orow + x * channels;
            if (idx == 0) {
                for (int32_t c = 0; c < channels; ++c) {
                    dst[c] = 0;
                }
                continue;
            }
            if (idx > static_cast<uint32_t>(frame_count)) {
                return 1;
            }
            const DepthRenderFrameView& frame = frames[idx - 1];
            if (frame.is_u16) {
                const uint16_t* src = static_cast<const uint16_t*>(frame.data)
                    + y * frame.stride_row + x * frame.stride_col;
                depth_render_copy_pixel<false>(src, frame.stride_ch, dst, channels);
            } else {
                const uint8_t* src = static_cast<const uint8_t*>(frame.data)
                    + y * frame.stride_row + x * frame.stride_col;
                depth_render_copy_pixel<true>(src, frame.stride_ch, dst, channels);
            }
        }
    }
    return 0;
}

}  // namespace

int32_t of_depth_render_indices(
    const uint16_t* indices,
    int64_t idx_stride_row,
    int64_t idx_stride_col,
    const DepthRenderFrameView* frames,
    int32_t frame_count,
    void* out,
    int32_t height,
    int32_t width,
    int32_t channels,
    bool out_is_u16,
    int32_t row_start,
    int32_t row_stop
) {
    if (frame_count < 2 || frame_count > 65535) {
        return -2;
    }
    if (height < 0 || width < 0 || channels <= 0) {
        return -1;
    }
    if (row_stop < 0 || row_stop > height) {
        row_stop = height;
    }
    if (row_start < 0 || row_start > row_stop) {
        return -1;
    }
    if (height == 0 || width == 0 || row_start == row_stop) {
        return 0;
    }
    if (indices == nullptr || frames == nullptr || out == nullptr) {
        return -1;
    }
    bool any_u16 = false, any_u8 = false;
    for (int32_t i = 0; i < frame_count; ++i) {
        if (frames[i].data == nullptr || frames[i].channels != channels) {
            return -1;
        }
        if (frames[i].is_u16) {
            any_u16 = true;
        } else {
            any_u8 = true;
        }
    }
    if (out_is_u16 && !any_u16) {
        return -1;
    }
    if (!out_is_u16 && any_u16) {
        return -1;
    }
    if (!out_is_u16) {
        return depth_render_uniform<uint8_t, uint8_t>(
            indices, idx_stride_row, idx_stride_col, frames, frame_count,
            static_cast<uint8_t*>(out), width, channels, row_start, row_stop);
    }
    if (!any_u8) {
        return depth_render_uniform<uint16_t, uint16_t>(
            indices, idx_stride_row, idx_stride_col, frames, frame_count,
            static_cast<uint16_t*>(out), width, channels, row_start, row_stop);
    }
    return depth_render_mixed(
        indices, idx_stride_row, idx_stride_col, frames, frame_count,
        static_cast<uint16_t*>(out), width, channels, row_start, row_stop);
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

namespace {

inline uint16_t background_quantize_u16(float scaled) {
    // Matches np.clip(scaled, 0, 65535).astype(np.uint16): NaN casts to 0,
    // infinities saturate, and fractional values truncate toward zero.
    if (!(scaled == scaled) || scaled <= 0.0f) {
        return 0;
    }
    if (scaled >= 65535.0f) {
        return 65535;
    }
    return static_cast<uint16_t>(scaled);
}

template <typename OrigT>
inline float background_base_channel(OrigT value);

template <>
inline float background_base_channel<uint8_t>(uint8_t value) {
    return static_cast<float>(value) * 257.0f;
}

template <>
inline float background_base_channel<uint16_t>(uint16_t value) {
    return static_cast<float>(value);
}

template <>
inline float background_base_channel<float>(float value) {
    return static_cast<float>(background_quantize_u16(value * 257.0f));
}

template <>
inline float background_base_channel<double>(double value) {
    return static_cast<float>(background_quantize_u16(static_cast<float>(value) * 257.0f));
}

template <typename OrigT>
inline OrigT background_store_changed(float comp);

template <>
inline uint8_t background_store_changed<uint8_t>(float comp) {
    // background_fill._from16f for 8-bit output first truncates to uint16,
    // then rounds out16 / 257.0 back to the 8-bit range.
    const float scaled = static_cast<float>(background_quantize_u16(comp)) / 257.0f;
    const float rounded = std::nearbyintf(scaled);
    if (!(rounded >= 0.0f)) {
        return 0;
    }
    if (rounded >= 255.0f) {
        return 255;
    }
    return static_cast<uint8_t>(rounded);
}

template <>
inline uint16_t background_store_changed<uint16_t>(float comp) {
    return background_quantize_u16(comp);
}

template <>
inline float background_store_changed<float>(float comp) {
    return comp / 257.0f;
}

template <>
inline double background_store_changed<double>(float comp) {
    return static_cast<double>(comp / 257.0f);
}

template <typename OrigT, int Channels>
void background_composite_rows(
    const OrigT* original,
    const float* bgf,
    const float* alpha,
    const float* shift,
    const uint8_t* sub,
    const uint8_t* valid_bg,
    const float* keep_front,
    OrigT* out,
    int32_t width,
    int32_t row_start,
    int32_t row_stop
) {
    const int64_t row_px = static_cast<int64_t>(width);
    const int64_t row_c = row_px * Channels;
    const int64_t row_f = row_px * 3;
    for (int32_t y = row_start; y < row_stop; ++y) {
        const OrigT* orow = original + static_cast<int64_t>(y) * row_c;
        const float* brow = bgf + static_cast<int64_t>(y) * row_f;
        const float* arow = alpha + static_cast<int64_t>(y) * row_px;
        const float* srow = shift == nullptr ? nullptr : shift + static_cast<int64_t>(y) * row_f;
        const uint8_t* subrow = shift == nullptr ? nullptr : sub + static_cast<int64_t>(y) * row_px;
        const uint8_t* vrow = (shift == nullptr || valid_bg == nullptr)
            ? nullptr : valid_bg + static_cast<int64_t>(y) * row_px;
        const float* krow = (shift == nullptr || keep_front == nullptr)
            ? nullptr : keep_front + static_cast<int64_t>(y) * row_px;
        OrigT* outrow = out + static_cast<int64_t>(y) * row_c;

        for (int32_t x = 0; x < width; ++x) {
            const int64_t pi = static_cast<int64_t>(x) * Channels;
            const int64_t fi = static_cast<int64_t>(x) * 3;
            const float opacity = arow[x];
            const float one_minus = 1.0f - opacity;
            const float base0 = background_base_channel<OrigT>(orow[pi + 0]);
            const float base1 = background_base_channel<OrigT>(orow[pi + 1]);
            const float base2 = background_base_channel<OrigT>(orow[pi + 2]);

            const float left0 = base0 * one_minus;
            const float right0 = brow[fi + 0] * opacity;
            float comp0 = left0 + right0;
            const float left1 = base1 * one_minus;
            const float right1 = brow[fi + 1] * opacity;
            float comp1 = left1 + right1;
            const float left2 = base2 * one_minus;
            const float right2 = brow[fi + 2] * opacity;
            float comp2 = left2 + right2;

            if (shift != nullptr) {
                uint8_t mask = static_cast<uint8_t>(subrow[x] == 0);
                if (vrow != nullptr && vrow[x] == 0) {
                    mask = 0;
                }
                const float mask_f = mask != 0 ? 1.0f : 0.0f;
                float corr0 = srow[fi + 0] * mask_f;
                float corr1 = srow[fi + 1] * mask_f;
                float corr2 = srow[fi + 2] * mask_f;
                if (krow != nullptr) {
                    const float keep = krow[x];
                    corr0 *= keep;
                    corr1 *= keep;
                    corr2 *= keep;
                }
                comp0 = comp0 + corr0;
                comp1 = comp1 + corr1;
                comp2 = comp2 + corr2;
            }

            const bool unchanged = (comp0 == base0) && (comp1 == base1) && (comp2 == base2);
            if (unchanged) {
                outrow[pi + 0] = orow[pi + 0];
                outrow[pi + 1] = orow[pi + 1];
                outrow[pi + 2] = orow[pi + 2];
            } else {
                outrow[pi + 0] = background_store_changed<OrigT>(comp0);
                outrow[pi + 1] = background_store_changed<OrigT>(comp1);
                outrow[pi + 2] = background_store_changed<OrigT>(comp2);
            }
            if constexpr (Channels == 4) {
                outrow[pi + 3] = orow[pi + 3];
            }
        }
    }
}

template <typename OrigT>
void background_composite_dispatch_channels(
    const OrigT* original,
    const float* bgf,
    const float* alpha,
    const float* shift,
    const uint8_t* sub,
    const uint8_t* valid_bg,
    const float* keep_front,
    OrigT* out,
    int32_t width,
    int32_t channels,
    int32_t row_start,
    int32_t row_stop
) {
    if (channels == 4) {
        background_composite_rows<OrigT, 4>(
            original, bgf, alpha, shift, sub, valid_bg, keep_front, out,
            width, row_start, row_stop);
    } else {
        background_composite_rows<OrigT, 3>(
            original, bgf, alpha, shift, sub, valid_bg, keep_front, out,
            width, row_start, row_stop);
    }
}

}  // namespace

int32_t of_background_composite(
    const void* original,
    const float* bgf,
    const float* alpha,
    const float* shift,
    const uint8_t* sub,
    const uint8_t* valid_bg,
    const float* keep_front,
    void* out,
    int32_t height,
    int32_t width,
    int32_t channels,
    int32_t elem_kind,
    int32_t row_start,
    int32_t row_stop
) {
    if (height < 0 || width < 0 || (channels != 3 && channels != 4)) {
        return -1;
    }
    if (row_stop < 0 || row_stop > height) {
        row_stop = height;
    }
    if (row_start < 0 || row_start > row_stop) {
        return -1;
    }
    if (height == 0 || width == 0 || row_start == row_stop) {
        return 0;
    }
    if (original == nullptr || bgf == nullptr || alpha == nullptr || out == nullptr
        || (shift != nullptr && sub == nullptr)) {
        return -1;
    }

    switch (elem_kind) {
        case IMAGE_POST_U8:
            background_composite_dispatch_channels<uint8_t>(
                static_cast<const uint8_t*>(original), bgf, alpha, shift,
                sub, valid_bg, keep_front, static_cast<uint8_t*>(out),
                width, channels, row_start, row_stop);
            return 0;
        case IMAGE_POST_U16:
            background_composite_dispatch_channels<uint16_t>(
                static_cast<const uint16_t*>(original), bgf, alpha, shift,
                sub, valid_bg, keep_front, static_cast<uint16_t*>(out),
                width, channels, row_start, row_stop);
            return 0;
        case IMAGE_POST_F32:
            background_composite_dispatch_channels<float>(
                static_cast<const float*>(original), bgf, alpha, shift,
                sub, valid_bg, keep_front, static_cast<float*>(out),
                width, channels, row_start, row_stop);
            return 0;
        case IMAGE_POST_F64:
            background_composite_dispatch_channels<double>(
                static_cast<const double*>(original), bgf, alpha, shift,
                sub, valid_bg, keep_front, static_cast<double*>(out),
                width, channels, row_start, row_stop);
            return 0;
        default:
            return -2;
    }
}

int32_t of_background_halo_blend(
    const float* bg,
    const float* est,
    const float* grain,
    const float* dist,
    const float* width_map,
    float width_scalar,
    const float* lim3,
    float* out,
    int32_t height,
    int32_t width,
    int32_t num_threads
) {
    if (height < 0 || width < 0) {
        return -1;
    }
    if (height == 0 || width == 0) {
        return 0;
    }
    if (bg == nullptr || est == nullptr || grain == nullptr || dist == nullptr
        || lim3 == nullptr || out == nullptr) {
        return -1;
    }

    const int64_t row_px = static_cast<int64_t>(width);
    const int64_t row_f = row_px * 3;
    const float lim0 = lim3[0];
    const float lim1 = lim3[1];
    const float lim2 = lim3[2];

    auto run_rows = [&](int64_t y0, int64_t y1) {
        for (int64_t y = y0; y < y1; ++y) {
            const float* brow = bg + y * row_f;
            const float* erow = est + y * row_f;
            const float* grow = grain + y * row_f;
            const float* drow = dist + y * row_px;
            const float* wrow = width_map == nullptr ? nullptr : width_map + y * row_px;
            float* orow = out + y * row_f;
            for (int64_t x = 0; x < row_px; ++x) {
                const float w = wrow != nullptr ? wrow[x] : width_scalar;
                const float t = clamp_f32((drow[x] - 0.6f * w) / (0.4f * w), 0.0f, 1.0f);
                const float keep = t * t * (3.0f - 2.0f * t);
                const float one_minus = 1.0f - keep;
                const int64_t i3 = x * 3;
                const float g0 = clamp_f32(grow[i3 + 0], -lim0, lim0);
                const float g1 = clamp_f32(grow[i3 + 1], -lim1, lim1);
                const float g2 = clamp_f32(grow[i3 + 2], -lim2, lim2);
                orow[i3 + 0] = brow[i3 + 0] * keep + (erow[i3 + 0] + g0) * one_minus;
                orow[i3 + 1] = brow[i3 + 1] * keep + (erow[i3 + 1] + g1) * one_minus;
                orow[i3 + 2] = brow[i3 + 2] * keep + (erow[i3 + 2] + g2) * one_minus;
            }
        }
    };

    if (static_cast<int64_t>(height) * row_px >= kParallelPixelThreshold) {
        parallel_bands(height, kParallelBandRows, num_threads, run_rows);
    } else {
        run_rows(0, height);
    }
    return 0;
}

}  // namespace openfocus
