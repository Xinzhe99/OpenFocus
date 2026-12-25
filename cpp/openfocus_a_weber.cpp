// OpenFocus A streaming normalized-difference opacity and power-law weighted
// average CPU kernels. Each frame computes a 16-bit grayscale plane, applies a
// fine/coarse bidirectional exponential IIR normalized-contrast opacity map
// (reusing the multithreaded AVX2 IIR and normalized-difference kernels from
// openfocus_b_depth), and accumulates into caller-provided O(1)-memory
// max_score / weight_sum / accum buffers via a 1000-entry gamma LUT with
// exponent (11 - smoothing).

#include "openfocus_a_weber.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "async_pipeline.hpp"
#include "lanczos_warp.hpp"
#include "openfocus_ab.hpp"
#include "openfocus_pipeline.hpp"
#include "simd_dispatch.hpp"
#include "thread_pool.hpp"
#include "weber_avx2.hpp"

#pragma STDC FP_CONTRACT OFF

namespace openfocus::weber {
namespace {

constexpr int64_t kRowBand = 128;
constexpr float kScaleU16 = static_cast<float>(255.0 / 65535.0);
constexpr float kWeightFloor = static_cast<float>(1e-12);
constexpr int kCurveSize = 1000;

bool c_contiguous(const ArrayView& v) {
    if (v.ndim == 2) {
        return (v.shape[1] <= 1 || v.stride[1] == 1)
                && (v.shape[0] <= 1 || v.stride[0] == v.shape[1]);
    }
    return (v.shape[2] <= 1 || v.stride[2] == 1)
            && (v.shape[1] <= 1 || v.stride[1] == v.shape[2])
            && (v.shape[0] <= 1 || v.stride[0] == v.shape[1] * v.shape[2]);
}

void require_f32_plane(const ArrayView& v, int64_t height, int64_t width, const char* what) {
    if (v.ndim != 2 || v.itemsize != 4 || !v.is_float || v.shape[0] != height
            || v.shape[1] != width || !c_contiguous(v)) {
        throw std::invalid_argument(
                std::string(what) + " must be a contiguous float32 (H, W) plane");
    }
}

uint32_t iir_weight(float radius) {
    const float r = radius > 1e-6f ? radius : 1e-6f;
    const float half = r / 3.0f;
    const float exponent = 1.0f / (half + half);
    const float value = std::pow(0.045999825f, exponent) * 4096.0f;
    int q = static_cast<int>(value);
    if (q < 1) {
        q = 1;
    }
    q &= ~1;
    if (q < 2) {
        q = 2;
    }
    return static_cast<uint32_t>(q);
}

void iir_filter_u16(const uint16_t* src, uint16_t* dst, uint16_t* scratch,
                    int64_t height, int64_t width, float radius_px, int num_threads) {
    if (radius_px <= 0.0f) {
        if (dst != src) {
            std::memcpy(dst, src, static_cast<size_t>(height) * static_cast<size_t>(width) * sizeof(uint16_t));
        }
        return;
    }
    const uint32_t q = iir_weight(radius_px);
    const uint32_t t = (4096u - q) >> 1;
    const int64_t count = std::max<int64_t>(1, static_cast<int64_t>(radius_px));
    of_depth_axis_iir_cpp(src, width, nullptr, 0, scratch, width, height, width, q, t, 0, 0, count, 1, num_threads);
    of_depth_axis_iir_cpp(scratch, width, nullptr, 0, dst, width, height, width, q, t, 0, 0, count, 0, num_threads);
}

inline uint16_t float255_to_u16(float v) {
    const float s = v * 257.0f;
    if (s <= 0.0f) {
        return 0;
    }
    if (s >= 65535.0f) {
        return 65535;
    }
    return static_cast<uint16_t>(std::lrintf(s));
}

template <typename T>
void gray16_rows(const T* src, int64_t channels, uint16_t* gray,
                 int64_t height, int64_t width, int num_threads) {
    parallel_bands(height, kRowBand, num_threads, [&](int64_t y0, int64_t y1) {
        for (int64_t y = y0; y < y1; ++y) {
            uint16_t* out = gray + y * width;
            const T* row = src + y * width * channels;
            if (channels == 1) {
                for (int64_t x = 0; x < width; ++x) {
                    if constexpr (std::is_same_v<T, uint8_t>) {
                        out[x] = static_cast<uint16_t>(static_cast<uint32_t>(row[x]) << 8);
                    } else if constexpr (std::is_same_v<T, uint16_t>) {
                        out[x] = row[x];
                    } else {
                        out[x] = float255_to_u16(row[x]);
                    }
                }
            } else {
                for (int64_t x = 0; x < width; ++x) {
                    const T* px = row + x * channels;
                    if constexpr (std::is_same_v<T, uint8_t>) {
                        const uint32_t sum = static_cast<uint32_t>(px[0])
                                + static_cast<uint32_t>(px[1])
                                + static_cast<uint32_t>(px[2]);
                        out[x] = static_cast<uint16_t>((sum << 8) / 3u);
                    } else if constexpr (std::is_same_v<T, uint16_t>) {
                        const uint32_t sum = static_cast<uint32_t>(px[0])
                                + static_cast<uint32_t>(px[1])
                                + static_cast<uint32_t>(px[2]);
                        out[x] = static_cast<uint16_t>(sum / 3u);
                    } else {
                        const uint32_t sum = static_cast<uint32_t>(float255_to_u16(px[0]))
                                + static_cast<uint32_t>(float255_to_u16(px[1]))
                                + static_cast<uint32_t>(float255_to_u16(px[2]));
                        out[x] = static_cast<uint16_t>(sum / 3u);
                    }
                }
            }
        }
    });
}

std::array<float, kCurveSize> build_gamma_curve(double smoothing) {
    const double s = std::max(0.0, std::min(10.0, smoothing));
    const double exponent = 11.0 - s;
    std::array<float, kCurveSize> curve{};
    for (int i = 0; i < kCurveSize; ++i) {
        const double x = static_cast<double>(i) / static_cast<double>(kCurveSize - 1);
        curve[static_cast<size_t>(i)] = static_cast<float>(std::pow(x, exponent));
    }
    return curve;
}

inline float interp_curve(const std::array<float, kCurveSize>& curve, float x) {
    const float xf = x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x);
    const float pos = xf * static_cast<float>(kCurveSize - 1);
    const int ix = static_cast<int>(pos);
    if (ix >= kCurveSize - 1) {
        return curve[kCurveSize - 1];
    }
    const float delta = pos - static_cast<float>(ix);
    if (delta == 0.0f) {
        return curve[static_cast<size_t>(ix)];
    }
    const float c0 = curve[static_cast<size_t>(ix)];
    const float c1 = curve[static_cast<size_t>(ix + 1)];
    return (1.0f - delta) * c0 + delta * c1;
}

template <typename T>
int64_t finalize_row_avx2(const float* accum, const float* weight_sum, T* out,
                          int64_t width, int64_t channels) {
    if constexpr (std::is_same_v<T, uint8_t>) {
        return finalize_row_u8_avx2(accum, weight_sum, out, width, channels);
    } else {
        return finalize_row_f32_avx2(accum, weight_sum, out, width, channels);
    }
}

struct BilinearSampler {
    bool use_half = false;
    int64_t hw = 0;
    const int32_t* ix0 = nullptr;
    const int32_t* ix1 = nullptr;
    const int32_t* dx = nullptr;
    const int32_t* iy0 = nullptr;
    const int32_t* iy1 = nullptr;
    const int32_t* dy = nullptr;
};

void ensure_workspace(WeberWorkspace& ws, int64_t height, int64_t width) {
    const bool use_half = (height >= 2 && width >= 2);
    const int64_t hh = use_half ? (height / 2) : height;
    const int64_t hw = use_half ? (width / 2) : width;
    ws.half_h = hh;
    ws.half_w = hw;
    if (ws.cached_h != height || ws.cached_w != width) {
        ws.cached_h = height;
        ws.cached_w = width;
        if (use_half) {
            const size_t vy_total = static_cast<size_t>(hh) * 8u;
            const size_t hx_total = static_cast<size_t>(hw) * 8u;
            std::vector<int64_t> idx64(vy_total, 0);
            std::vector<int64_t> cnt64(static_cast<size_t>(hh), 0);
            ws.vy_w.assign(vy_total, 0.0f);
            of_fill_half_axis_cpp(height, hh, idx64.data(), ws.vy_w.data(), cnt64.data());
            ws.vy_idx.resize(vy_total);
            for (size_t i = 0; i < vy_total; ++i) {
                ws.vy_idx[i] = static_cast<int32_t>(idx64[i]);
            }
            ws.vy_cnt.resize(static_cast<size_t>(hh));
            for (int64_t i = 0; i < hh; ++i) {
                ws.vy_cnt[static_cast<size_t>(i)] = static_cast<int32_t>(cnt64[static_cast<size_t>(i)]);
            }
            idx64.assign(hx_total, 0);
            cnt64.assign(static_cast<size_t>(hw), 0);
            ws.hx_w.assign(hx_total, 0.0f);
            of_fill_half_axis_cpp(width, hw, idx64.data(), ws.hx_w.data(), cnt64.data());
            ws.hx_idx.resize(hx_total);
            for (size_t i = 0; i < hx_total; ++i) {
                ws.hx_idx[i] = static_cast<int32_t>(idx64[i]);
            }
            ws.hx_cnt.resize(static_cast<size_t>(hw));
            for (int64_t i = 0; i < hw; ++i) {
                ws.hx_cnt[static_cast<size_t>(i)] = static_cast<int32_t>(cnt64[static_cast<size_t>(i)]);
            }

            ws.up_ix0.resize(static_cast<size_t>(width));
            ws.up_ix1.resize(static_cast<size_t>(width));
            ws.up_dx.resize(static_cast<size_t>(width));
            for (int64_t x = 0; x < width; ++x) {
                float sx = std::min(static_cast<float>(x) * 0.5f,
                                    static_cast<float>(hw) - 1.001f);
                if (sx < 0.0f) {
                    sx = 0.0f;
                }
                const int32_t ix = static_cast<int32_t>(sx);
                ws.up_ix0[static_cast<size_t>(x)] = ix;
                ws.up_ix1[static_cast<size_t>(x)] = std::min<int32_t>(
                    ix + 1, static_cast<int32_t>(hw - 1));
                ws.up_dx[static_cast<size_t>(x)] =
                    static_cast<int32_t>((sx - static_cast<float>(ix)) * 256.0f);
            }
            ws.up_iy0.resize(static_cast<size_t>(height));
            ws.up_iy1.resize(static_cast<size_t>(height));
            ws.up_dy.resize(static_cast<size_t>(height));
            for (int64_t y = 0; y < height; ++y) {
                float sy = std::min(static_cast<float>(y) * 0.5f,
                                    static_cast<float>(hh) - 1.001f);
                if (sy < 0.0f) {
                    sy = 0.0f;
                }
                const int32_t iy = static_cast<int32_t>(sy);
                ws.up_iy0[static_cast<size_t>(y)] = iy;
                ws.up_iy1[static_cast<size_t>(y)] = std::min<int32_t>(
                    iy + 1, static_cast<int32_t>(hh - 1));
                ws.up_dy[static_cast<size_t>(y)] =
                    static_cast<int32_t>((sy - static_cast<float>(iy)) * 256.0f);
            }
        }
    }
    const size_t plane_elems = static_cast<size_t>(hh) * static_cast<size_t>(hw);
    ws.gray.resize(plane_elems);
    ws.blur.resize(plane_elems);
    ws.scratch.resize(plane_elems);
}

template <typename T>
void fuse_rows(const T* src, int64_t channels, float scale, const uint16_t* opacity,
               const std::array<float, kCurveSize>& curve,
               float* max_score, float* weight_sum, float* accum, int64_t height, int64_t width,
               bool first, int num_threads, const BilinearSampler& sampler) {
    parallel_bands(height, kRowBand, num_threads, [&](int64_t y0, int64_t y1) {
        for (int64_t y = y0; y < y1; ++y) {
            const int64_t row_p = y * width;
            const int32_t iy0 = sampler.use_half ? sampler.iy0[y] : 0;
            const int32_t iy1 = sampler.use_half ? sampler.iy1[y] : 0;
            const int32_t dy = sampler.use_half ? sampler.dy[y] : 0;
            const int32_t idy = 256 - dy;
            const uint16_t* row0 = sampler.use_half
                ? opacity + static_cast<int64_t>(iy0) * sampler.hw : nullptr;
            const uint16_t* row1 = sampler.use_half
                ? opacity + static_cast<int64_t>(iy1) * sampler.hw : nullptr;
            for (int64_t x = 0; x < width; ++x) {
                const int64_t p = row_p + x;
                float cur;
                if (sampler.use_half) {
                    const int32_t ix0 = sampler.ix0[x];
                    const int32_t ix1 = sampler.ix1[x];
                    const int32_t dx = sampler.dx[x];
                    const int32_t idx = 256 - dx;
                    const int64_t top = static_cast<int64_t>(row0[ix0]) * idx
                                      + static_cast<int64_t>(row0[ix1]) * dx;
                    const int64_t bot = static_cast<int64_t>(row1[ix0]) * idx
                                      + static_cast<int64_t>(row1[ix1]) * dx;
                    cur = static_cast<float>((top * idy + bot * dy) >> 16);
                } else {
                    cur = static_cast<float>(opacity[static_cast<size_t>(p)]);
                }
                float* acc = accum + p * channels;
                const T* sp = src + p * channels;
                if (first) {
                    max_score[p] = cur;
                    weight_sum[p] = 1.0f;
                    for (int64_t c = 0; c < channels; ++c) {
                        acc[c] = static_cast<float>(sp[c]) * scale;
                    }
                    continue;
                }
                const float old = max_score[p];
                if (cur < old) {
                    const float w = interp_curve(curve, cur / old);
                    if (w > 0.0f) {
                        weight_sum[p] += w;
                        for (int64_t c = 0; c < channels; ++c) {
                            acc[c] += w * (static_cast<float>(sp[c]) * scale);
                        }
                    }
                } else {
                    const float decay = (cur == 0.0f) ? 1.0f : interp_curve(curve, old / cur);
                    weight_sum[p] = weight_sum[p] * decay + 1.0f;
                    for (int64_t c = 0; c < channels; ++c) {
                        acc[c] = acc[c] * decay + static_cast<float>(sp[c]) * scale;
                    }
                    max_score[p] = cur;
                }
            }
        }
    });
}

template <typename T>
void finalize_rows(const float* accum, const float* weight_sum, T* out, int64_t channels,
                   int64_t height, int64_t width, int num_threads, bool u8_domain) {
    const bool use_avx2 = openfocus::simd::use_avx2() && width >= 8 && (channels == 1 || channels == 3)
            && !(std::is_same_v<T, uint8_t> && u8_domain);
    parallel_bands(height, kRowBand, num_threads, [&](int64_t y0, int64_t y1) {
        for (int64_t y = y0; y < y1; ++y) {
            const int64_t row_p = y * width;
            int64_t x = 0;
            if (use_avx2) {
                x = finalize_row_avx2(accum + row_p * channels, weight_sum + row_p,
                                      out + row_p * channels, width, channels);
            }
            for (; x < width; ++x) {
                const int64_t p = row_p + x;
                const float denom = fmaxf(weight_sum[p], kWeightFloor);
                for (int64_t c = 0; c < channels; ++c) {
                    const float val = accum[p * channels + c] / denom;
                    if constexpr (std::is_same_v<T, uint8_t>) {
                        if (u8_domain) {
                            const uint16_t q = static_cast<uint16_t>(
                                    fminf(fmaxf(val, 0.0f), 65535.0f));
                            out[p * channels + c] = static_cast<uint8_t>(q >> 8);
                        } else {
                            out[p * channels + c] = static_cast<uint8_t>(
                                    fminf(fmaxf(std::nearbyintf(val), 0.0f), 255.0f));
                        }
                    } else {
                        out[p * channels + c] = static_cast<T>(fminf(fmaxf(val, 0.0f), 255.0f));
                    }
                }
            }
        }
    });
}

}  // namespace

void process_frame(const ArrayView& frame, const ArrayView& max_score,
                   const ArrayView& weight_sum, const ArrayView& accum, int radius,
                   double blend_smoothing, bool first, int num_threads,
                   WeberWorkspace* ws, bool u8_domain) {
    if (frame.ndim != 2 && (frame.ndim != 3 || (frame.shape[2] != 1 && frame.shape[2] != 3 && frame.shape[2] != 4))) {
        throw std::invalid_argument("frame must be 2-D or 3-D with 1, 3, or 4 channels");
    }
    if ((frame.itemsize != 1 && frame.itemsize != 2 && frame.itemsize != 4)
            || (frame.itemsize == 4 && !frame.is_float) || (frame.itemsize != 4 && frame.is_float)) {
        throw std::invalid_argument("frame must be uint8, uint16, or float32");
    }
    if (!c_contiguous(frame)) {
        throw std::invalid_argument("frame must be C-contiguous");
    }
    const int64_t height = frame.shape[0], width = frame.shape[1];
    const int64_t channels = frame.ndim == 3 ? frame.shape[2] : 1;
    const bool u8_scale = u8_domain && frame.itemsize == 1 && !frame.is_float;
    const float scale = u8_scale ? 256.0f
            : (frame.itemsize == 2 ? kScaleU16 : 1.0f);
    require_f32_plane(max_score, height, width, "max_score");
    require_f32_plane(weight_sum, height, width, "weight_sum");
    if ((accum.ndim != 2 && accum.ndim != 3) || accum.itemsize != 4 || !accum.is_float
            || accum.shape[0] != height || accum.shape[1] != width
            || (accum.ndim == 3 && accum.shape[2] != channels) || !c_contiguous(accum)) {
        throw std::invalid_argument("accum must be a contiguous float32 plane matching frame.shape");
    }

    WeberWorkspace local_ws;
    if (ws == nullptr) {
        ws = &local_ws;
    }
    ensure_workspace(*ws, height, width);
    const bool use_half = (height >= 2 && width >= 2);
    const int64_t hh = ws->half_h;
    const int64_t hw = ws->half_w;
    const int threads = num_threads > 0 ? num_threads : 1;

    if (use_half && !frame.is_float) {
        const int64_t src_scale = frame.itemsize == 1 ? 256 : 1;
        of_b_prepare_half_and_detail_cpp(
            frame, ws->gray.data(), hw, hh, hw, nullptr, 0,
            ws->vy_idx.data(), 8, 8, ws->vy_w.data(), 8, ws->vy_cnt.data(),
            ws->hx_idx.data(), 8, 8, ws->hx_w.data(), 8, ws->hx_cnt.data(),
            src_scale, threads);
    } else if (use_half) {
        const size_t full_elems = static_cast<size_t>(height) * static_cast<size_t>(width);
        ws->full_gray.resize(full_elems);
        gray16_rows(static_cast<const float*>(frame.data), channels,
                    ws->full_gray.data(), height, width, threads);
        of_resample_u16_parallel_cpp(
            ws->full_gray.data(), width, width,
            ws->gray.data(), hw, hh, hw,
            ws->vy_idx.data(), 8, 8, ws->vy_w.data(), 8, ws->vy_cnt.data(),
            ws->hx_idx.data(), 8, 8, ws->hx_w.data(), 8, ws->hx_cnt.data(),
            threads);
    } else if (frame.itemsize == 1) {
        gray16_rows(static_cast<const uint8_t*>(frame.data), channels, ws->gray.data(), height, width, threads);
    } else if (frame.itemsize == 2) {
        gray16_rows(static_cast<const uint16_t*>(frame.data), channels, ws->gray.data(), height, width, threads);
    } else {
        gray16_rows(static_cast<const float*>(frame.data), channels, ws->gray.data(), height, width, threads);
    }

    const float extent = static_cast<float>(std::max(hh, hw));
    const int r_clamped = std::max(1, radius);
    const float param = static_cast<float>(
            static_cast<double>(r_clamped) * static_cast<double>(0.075f));
    const float fine_r = extent * (param * 0.5f) / 100.0f;
    const float coarse_r = extent * (param * 2.0f) / 100.0f;

    iir_filter_u16(ws->gray.data(), ws->blur.data(), ws->scratch.data(), hh, hw, fine_r, threads);
    parallel_bands(hh, kRowBand, threads, [&](int64_t y0, int64_t y1) {
        of_activity_rows_cpp(ws->gray.data(), hw, ws->blur.data(), hw,
                             ws->scratch.data(), hw, hw, y0, y1);
    });
    iir_filter_u16(ws->scratch.data(), ws->blur.data(), ws->gray.data(), hh, hw, coarse_r, threads);

    BilinearSampler sampler{};
    sampler.use_half = use_half;
    sampler.hw = hw;
    sampler.ix0 = ws->up_ix0.data();
    sampler.ix1 = ws->up_ix1.data();
    sampler.dx = ws->up_dx.data();
    sampler.iy0 = ws->up_iy0.data();
    sampler.iy1 = ws->up_iy1.data();
    sampler.dy = ws->up_dy.data();

    const std::array<float, kCurveSize> curve = build_gamma_curve(blend_smoothing);
    float* max_base = static_cast<float*>(max_score.data);
    float* weight_base = static_cast<float*>(weight_sum.data);
    float* accum_base = static_cast<float*>(accum.data);
    if (frame.itemsize == 1) {
        fuse_rows(static_cast<const uint8_t*>(frame.data), channels, scale, ws->blur.data(), curve,
                  max_base, weight_base, accum_base, height, width, first, threads, sampler);
    } else if (frame.itemsize == 2) {
        fuse_rows(static_cast<const uint16_t*>(frame.data), channels, scale, ws->blur.data(), curve,
                  max_base, weight_base, accum_base, height, width, first, threads, sampler);
    } else {
        fuse_rows(static_cast<const float*>(frame.data), channels, scale, ws->blur.data(), curve,
                  max_base, weight_base, accum_base, height, width, first, threads, sampler);
    }
}

void finalize(const ArrayView& accum, const ArrayView& weight_sum, const ArrayView& out,
              int num_threads, bool u8_domain) {
    if ((accum.ndim != 2 && accum.ndim != 3) || accum.itemsize != 4 || !accum.is_float
            || !c_contiguous(accum)) {
        throw std::invalid_argument("accum must be a contiguous float32 2-D or 3-D plane");
    }
    const int64_t height = accum.shape[0], width = accum.shape[1];
    const int64_t channels = accum.ndim == 3 ? accum.shape[2] : 1;
    require_f32_plane(weight_sum, height, width, "weight_sum");
    if (out.ndim != accum.ndim || out.shape[0] != height || out.shape[1] != width
            || (out.ndim == 3 && out.shape[2] != channels) || !c_contiguous(out)) {
        throw std::invalid_argument("out must match accum.shape");
    }
    const float* acc = static_cast<const float*>(accum.data);
    const float* weight_base = static_cast<const float*>(weight_sum.data);
    if (out.itemsize == 4 && out.is_float) {
        finalize_rows<float>(acc, weight_base, static_cast<float*>(out.data), channels,
                             height, width, num_threads, u8_domain);
    } else if (out.itemsize == 1 && !out.is_float && !out.is_signed) {
        finalize_rows<uint8_t>(acc, weight_base, static_cast<uint8_t*>(out.data), channels,
                               height, width, num_threads, u8_domain);
    } else {
        throw std::invalid_argument("out must be uint8 or float32");
    }
}

}  // namespace openfocus::weber

namespace openfocus {

namespace {

template <typename ProduceFn>
OpenFocusARingSummary fuse_openfocus_a_ring_impl(
    int itemsize,
    size_t num_frames,
    int64_t height,
    int64_t width,
    const double* minv,
    const float* gains,
    const void* wtab,
    uint8_t* output,
    int64_t out_h,
    int64_t out_w,
    int radius,
    double blend_smoothing,
    size_t num_slots,
    int producer_workers,
    int fuse_threads,
    bool allow_simd,
    int64_t cancel_at,
    ProduceFn&& produce_fn,
    const std::function<bool(size_t)>& on_frame = {}
) {
    if (minv == nullptr || gains == nullptr || wtab == nullptr || output == nullptr) {
        throw std::invalid_argument("openfocus_a ring: missing matrix, gain, weight or output data");
    }
    if (itemsize != 1 && itemsize != 2) {
        throw std::invalid_argument("openfocus_a ring: uint8 or uint16 RGB frames required");
    }
    if (num_frames == 0 || num_frames > 65536u) {
        throw std::invalid_argument("openfocus_a ring: between 1 and 65536 frames required");
    }
    if (height <= 0 || width <= 0 || out_h <= 0 || out_w <= 0) {
        throw std::invalid_argument("openfocus_a ring: invalid image geometry");
    }
    if (num_slots == 0) {
        throw std::invalid_argument("openfocus_a ring: num_slots must be positive");
    }
    if (radius <= 0) {
        throw std::invalid_argument("openfocus_a ring: radius must be positive");
    }
    const bool is_u8 = (itemsize == 1);
    const int fuse_workers = fuse_threads > 0 ? fuse_threads : 1;
    const size_t frame_bytes = static_cast<size_t>(height) * static_cast<size_t>(width)
        * 3u * static_cast<size_t>(itemsize);
    const size_t slot_bytes = static_cast<size_t>(out_h) * static_cast<size_t>(out_w)
        * 3u * static_cast<size_t>(itemsize);

    const size_t plane_elems = static_cast<size_t>(out_h) * static_cast<size_t>(out_w);
    std::vector<float> max_score(plane_elems);
    std::vector<float> weight_sum(plane_elems);
    std::vector<float> accum(plane_elems * 3u);

    auto make_plane_view = [](void* data, int64_t rows, int64_t cols, int ndim, int itemsize,
                              bool is_signed, bool is_float) {
        ArrayView view{};
        view.data = data;
        view.shape[0] = rows;
        view.shape[1] = cols;
        view.shape[2] = ndim == 3 ? 3 : 1;
        view.stride[0] = cols * (ndim == 3 ? 3 : 1);
        view.stride[1] = ndim == 3 ? 3 : 1;
        view.stride[2] = 1;
        view.ndim = ndim;
        view.itemsize = itemsize;
        view.is_signed = is_signed;
        view.is_float = is_float;
        return view;
    };

    const ArrayView max_score_view = make_plane_view(max_score.data(), out_h, out_w, 2, 4, true, true);
    const ArrayView weight_sum_view = make_plane_view(weight_sum.data(), out_h, out_w, 2, 4, true, true);
    const ArrayView accum_view = make_plane_view(accum.data(), out_h, out_w, 3, 4, true, true);

    openfocus::weber::WeberWorkspace ws;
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
        ArrayView frame_view{};
        frame_view.data = const_cast<uint8_t*>(slot);
        frame_view.shape[0] = out_h;
        frame_view.shape[1] = out_w;
        frame_view.shape[2] = 3;
        frame_view.stride[0] = out_w * 3;
        frame_view.stride[1] = 3;
        frame_view.stride[2] = 1;
        frame_view.ndim = 3;
        frame_view.itemsize = itemsize;
        frame_view.is_signed = false;
        frame_view.is_float = false;
        openfocus::weber::process_frame(
            frame_view, max_score_view, weight_sum_view, accum_view,
            radius, blend_smoothing, frame == 0, fuse_workers, &ws, is_u8);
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
        openfocus::weber::finalize(accum_view, weight_sum_view, output_view, fuse_workers, is_u8);
    }

    return OpenFocusARingSummary{
        consumed_atomic.load(std::memory_order_relaxed),
        ring.total_allocated_bytes(),
        order_ok,
        checksum_ok,
        ring.is_cancelled(),
    };
}
}  // namespace

OpenFocusARingSummary of_fuse_openfocus_a_ring_cpp(
    const uint8_t* frames,
    int itemsize,
    size_t num_frames,
    int64_t height,
    int64_t width,
    const double* minv,
    const float* gains,
    const void* wtab,
    uint8_t* output,
    int64_t out_h,
    int64_t out_w,
    int radius,
    double blend_smoothing,
    size_t num_slots,
    int producer_workers,
    int fuse_threads,
    bool allow_simd,
    int64_t cancel_at
) {
    if (frames == nullptr || minv == nullptr || gains == nullptr
            || wtab == nullptr || output == nullptr) {
        throw std::invalid_argument("openfocus_a ring: missing frame, matrix, gain, weight or output data");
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
    return fuse_openfocus_a_ring_impl(
        itemsize, num_frames, height, width, minv, gains, wtab, output,
        out_h, out_w, radius, blend_smoothing, num_slots, producer_workers,
        fuse_threads, allow_simd, cancel_at, produce_fn);
}

OpenFocusARingSummary of_fuse_openfocus_a_tiff_ring_cpp(
    const TiffFrameSpec* specs,
    int itemsize,
    size_t num_frames,
    int64_t height,
    int64_t width,
    const double* minv,
    const float* gains,
    const void* wtab,
    uint8_t* output,
    int64_t out_h,
    int64_t out_w,
    int radius,
    double blend_smoothing,
    size_t num_slots,
    int producer_workers,
    int fuse_threads,
    bool allow_simd,
    int64_t cancel_at,
    int warp_threads,
    const std::function<bool(size_t)>& on_frame
) {
    if (specs == nullptr || minv == nullptr || gains == nullptr
            || wtab == nullptr || output == nullptr) {
        throw std::invalid_argument("openfocus_a tiff ring: missing frame spec, matrix, gain, weight or output data");
    }
    if (itemsize != 1 && itemsize != 2) {
        throw std::invalid_argument("openfocus_a tiff ring: uint8 or uint16 RGB frames required");
    }
    if (num_frames == 0 || num_frames > 65536u) {
        throw std::invalid_argument("openfocus_a tiff ring: between 1 and 65536 frames required");
    }
    if (height <= 0 || width <= 0 || out_h <= 0 || out_w <= 0) {
        throw std::invalid_argument("openfocus_a tiff ring: invalid image geometry");
    }
    if (num_slots == 0) {
        throw std::invalid_argument("openfocus_a tiff ring: num_slots must be positive");
    }
    if (radius <= 0) {
        throw std::invalid_argument("openfocus_a tiff ring: radius must be positive");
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
    OpenFocusARingSummary summary = fuse_openfocus_a_ring_impl(
        itemsize, num_frames, height, width, minv, gains, wtab, output,
        out_h, out_w, radius, blend_smoothing, num_slots, producer_workers,
        fuse_threads, allow_simd, cancel_at, produce_fn, on_frame);
    summary.allocated_bytes += scratch.total_allocated_bytes();
    return summary;
}


}  // namespace openfocus
