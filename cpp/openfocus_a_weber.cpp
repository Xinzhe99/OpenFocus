// OpenFocus A Weber-normalized Burt-pyramid CPU kernels ported from the hard
// mode of fusion_methods/openfocus_a.py (_pyramid_plan, _a_gray_f32,
// _a_down2_f32, _a_bilinear_up, _weber_burt_response, the running-max
// selection loop, and the final weighted mean). Every kernel mirrors its
// reference predecessor: the float32 operation order of the Weber Burt
// response, the center-aligned bilinear taps of _expand_burt, the in-place
// bidirectional IIR of _a_iir_smooth_f32 (horizontal before vertical, no
// transpose), and the same power-16 decay selection, so the native and
// reference dispatch tiers agree element for element. The Python module
// keeps allocation at its edge; this translation unit only reads inputs and
// writes caller-provided buffers.

#include "openfocus_a_weber.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "async_pipeline.hpp"
#include "lanczos_warp.hpp"
#include "openfocus_ab.hpp"
#include "thread_pool.hpp"

// Keep multiply and add separately rounded like the reference kernels;
// harmless where the build already passes -ffp-contract=off / /fp:strict.
#pragma STDC FP_CONTRACT OFF

namespace openfocus::weber {
namespace {

namespace nb = nanobind;

using ConstAnyCpuArray = nb::ndarray<nb::ro, nb::device::cpu>;
using AnyCpuArray = nb::ndarray<nb::device::cpu>;

// Row bands for the row-parallel phases, matching the Python run_bands calls;
// the vertical IIR pass tiles 64 columns per task.
constexpr int64_t kRowBand = 128;
constexpr int64_t kColumnBand = 64;

// float32(255.0 / 65535.0), the channel-mean third, the Weber denominator,
// the response/weight floors, and the full Q11 pyramid weight.
constexpr float kScaleU16 = static_cast<float>(255.0 / 65535.0);
constexpr float kThird = static_cast<float>(1.0 / 3.0);
constexpr float kWeberDenom = 12.0f;
constexpr float kScoreFloor = static_cast<float>(1e-6);
constexpr float kWeightFloor = static_cast<float>(1e-12);
constexpr int kQ11Weight = 2048;

// Same dtype/shape view builder as the module-level GFF kernels.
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

// _pyramid_plan from the Python module, loop for loop: the shapes of the
// reduced planes and the Q11 weight of the extra octave.
struct PyramidPlan {
    std::vector<std::pair<int64_t, int64_t>> shapes;
    int last_weight = kQ11Weight;
};

PyramidPlan pyramid_plan(int64_t height, int64_t width, int radius) {
    const double octaves = std::log2(static_cast<double>(std::max(1, radius)));
    const int whole = static_cast<int>(octaves);
    const int full = whole + 3;
    // Python round() is half-to-even; lrint uses the default FE_TONEAREST mode.
    const int fraction = static_cast<int>(std::lrint((octaves - static_cast<double>(whole)) * 2048.0));
    PyramidPlan plan;
    plan.shapes.emplace_back(height, width);
    const int rounds = full + (fraction != 0 ? 1 : 0);
    for (int level = 0; level < rounds; ++level) {
        const auto [prev_height, prev_width] = plan.shapes.back();
        plan.shapes.emplace_back((prev_height + 1) / 2, (prev_width + 1) / 2);
        if (plan.shapes.back().first == 1 && plan.shapes.back().second == 1) {
            break;
        }
    }
    if (static_cast<int>(plan.shapes.size()) - 1 > full) {
        plan.last_weight = fraction;
    }
    return plan;
}

// Center-aligned bilinear source coordinate for one output axis. Maps with a
// double-precision ratio, clamps the coordinate to the source extent, and
// keeps the float32 weight from the double remainder.
struct BilinearAxis {
    int64_t c0, c1;
    float f;
};

BilinearAxis bilinear_axis(int64_t pos, int64_t out_n, int64_t in_n) {
    const double ratio = static_cast<double>(in_n) / static_cast<double>(out_n);
    double s = (static_cast<double>(pos) + 0.5) * ratio - 0.5;
    s = fmin(fmax(s, 0.0), static_cast<double>(in_n - 1));
    const double base = std::floor(s);
    const int64_t c0 = static_cast<int64_t>(base);
    return BilinearAxis{c0, std::min(c0 + 1, in_n - 1), static_cast<float>(s - base)};
}

// Portable center-aligned bilinear interpolation using separate multiply and
// add (no FMA contraction) so the native kernel and Python _a_bilinear_up
// agree bit-for-bit across all CPUs and OpenCV backends.
float bilinear_value(const float* plane, int64_t sw, const BilinearAxis& ay, const BilinearAxis& ax) {
    const float* r0 = plane + ay.c0 * sw;
    const float* r1 = plane + ay.c1 * sw;
    const float top = (r0[ax.c1] - r0[ax.c0]) * ax.f + r0[ax.c0];
    const float bottom = (r1[ax.c1] - r1[ax.c0]) * ax.f + r1[ax.c0];
    return (bottom - top) * ay.f + top;
}

// _a_down2_f32: exact 2x2 box downsample with edge clamping.
void down2(const std::vector<float>& src, int64_t sh, int64_t sw, std::vector<float>& dst,
           int64_t dh, int64_t dw, int num_threads) {
    const float* base = src.data();
    float* out_base = dst.data();
    parallel_bands(dh, kRowBand, num_threads, [&](int64_t y0, int64_t y1) {
        for (int64_t ry = y0; ry < y1; ++ry) {
            const float* top = base + std::min(2 * ry, sh - 1) * sw;
            const float* bottom = base + std::min(2 * ry + 1, sh - 1) * sw;
            float* out = out_base + ry * dw;
            for (int64_t rx = 0; rx < dw; ++rx) {
                const int64_t x0 = std::min(2 * rx, sw - 1), x1 = std::min(2 * rx + 1, sw - 1);
                out[rx] = (top[x0] + top[x1] + bottom[x0] + bottom[x1]) * 0.25f;
            }
        }
    });
}

// _a_bilinear_up into a caller-owned destination of shape (dh, dw).
void expand_rows(const std::vector<float>& src, int64_t sh, int64_t sw, std::vector<float>& dst,
                 int64_t dh, int64_t dw, int num_threads) {
    std::vector<BilinearAxis> axis_x(static_cast<size_t>(dw));
    for (int64_t x = 0; x < dw; ++x) {
        axis_x[static_cast<size_t>(x)] = bilinear_axis(x, dw, sw);
    }
    const float* base = src.data();
    float* dst_base = dst.data();
    parallel_bands(dh, kRowBand, num_threads, [&](int64_t y0, int64_t y1) {
        for (int64_t y = y0; y < y1; ++y) {
            const BilinearAxis ay = bilinear_axis(y, dh, sh);
            float* out = dst_base + y * dw;
            for (int64_t x = 0; x < dw; ++x) {
                out[static_cast<size_t>(x)] = bilinear_value(base, sw, ay, axis_x[static_cast<size_t>(x)]);
            }
        }
    });
}

// _a_gray_f32: grayscale [0, 255] plane, uint16 scaled by 255/65535 and the
// 3-channel mean built from float32 taps like the np.add chain.
template <typename T>
void gray_rows(const T* src, int64_t channels, float scale, std::vector<float>& gray,
               int64_t height, int64_t width, int num_threads) {
    parallel_bands(height, kRowBand, num_threads, [&](int64_t y0, int64_t y1) {
        for (int64_t y = y0; y < y1; ++y) {
            float* out = gray.data() + y * width;
            if (channels == 3) {
                const T* row = src + y * width * 3;
                for (int64_t x = 0; x < width; ++x) {
                    out[static_cast<size_t>(x)] = ((static_cast<float>(row[3 * x]) * scale
                                                    + static_cast<float>(row[3 * x + 1]) * scale)
                                                    + static_cast<float>(row[3 * x + 2]) * scale) * kThird;
                }
            } else {
                const T* row = src + y * width;
                for (int64_t x = 0; x < width; ++x) {
                    out[static_cast<size_t>(x)] = static_cast<float>(row[x]) * scale;
                }
            }
        }
    });
}

// Fused grayscale + Level-0 down2: computes full-resolution rows and the 1/2
// plane in one pass over the coarse row bands.
template <typename T>
void gray_and_down2_rows(const T* src, int64_t channels, float scale,
                         std::vector<float>& current, std::vector<float>& level1,
                         int64_t height, int64_t width, int64_t rh0, int64_t rw0,
                         int num_threads) {
    const int64_t row_len = width * channels;
    parallel_bands(rh0, kRowBand, num_threads, [&](int64_t y0, int64_t y1) {
        for (int64_t ry = y0; ry < y1; ++ry) {
            const int64_t y = 2 * ry;
            const int64_t y1_row = y + 1;
            for (int64_t yy = y; yy <= (y1_row < height ? y1_row : y); ++yy) {
                float* out = current.data() + yy * width;
                if (channels == 3) {
                    const T* row = src + yy * row_len;
                    for (int64_t x = 0; x < width; ++x) {
                        out[static_cast<size_t>(x)] = ((static_cast<float>(row[3 * x]) * scale
                                                        + static_cast<float>(row[3 * x + 1]) * scale)
                                                        + static_cast<float>(row[3 * x + 2]) * scale) * kThird;
                    }
                } else {
                    const T* row = src + yy * width;
                    for (int64_t x = 0; x < width; ++x) {
                        out[static_cast<size_t>(x)] = static_cast<float>(row[x]) * scale;
                    }
                }
            }
            const float* top = current.data() + std::min(y, height - 1) * width;
            const float* bottom = current.data() + std::min(y1_row, height - 1) * width;
            float* out = level1.data() + ry * rw0;
            for (int64_t rx = 0; rx < rw0; ++rx) {
                const int64_t x0 = std::min(2 * rx, width - 1);
                const int64_t x1 = std::min(2 * rx + 1, width - 1);
                out[rx] = (top[x0] + top[x1] + bottom[x0] + bottom[x1]) * 0.25f;
            }
        }
    });
}

// Power-16 running-max selection fused with the clamped-score floor, reading
// the raw frame directly (the first frame seeds, later frames decay and add).
template <typename T>
void fuse_rows(const T* src, int64_t channels, float scale, const std::vector<float>& score,
               float* max_score, float* weight_sum, float* accum, int64_t height, int64_t width,
               bool first, int num_threads) {
    parallel_bands(height, kRowBand, num_threads, [&](int64_t y0, int64_t y1) {
        for (int64_t y = y0; y < y1; ++y) {
            for (int64_t x = 0; x < width; ++x) {
                const int64_t p = y * width + x;
                const float sc = fmaxf(score[static_cast<size_t>(p)], kScoreFloor);
                float* acc = accum + p * channels;
                if (first) {
                    max_score[p] = sc;
                    weight_sum[p] = 1.0f;
                    for (int64_t c = 0; c < channels; ++c) {
                        acc[c] = static_cast<float>(src[p * channels + c]) * scale;
                    }
                    continue;
                }
                float cur = max_score[p];
                if (sc > cur) {
                    const float r = fminf(cur / sc, 1.0f);
                    const float r2 = r * r, r4 = r2 * r2, r8 = r4 * r4;
                    const float decay = r8 * r8;
                    weight_sum[p] *= decay;
                    for (int64_t c = 0; c < channels; ++c) {
                        acc[c] *= decay;
                    }
                    cur = sc;
                    max_score[p] = cur;
                    weight_sum[p] += 1.0f;
                    for (int64_t c = 0; c < channels; ++c) {
                        acc[c] += static_cast<float>(src[p * channels + c]) * scale;
                    }
                    continue;
                }
                const float r = sc / cur;
                const float r2 = r * r, r4 = r2 * r2, r8 = r4 * r4;
                const float weight = r8 * r8;
                weight_sum[p] += weight;
                for (int64_t c = 0; c < channels; ++c) {
                    acc[c] += weight * (static_cast<float>(src[p * channels + c]) * scale);
                }
            }
        }
    });
}

// Final weighted mean of one accumulator plane; uint8 rounds like np.rint and
// clamps like np.clip, float32 only clamps.
template <typename T>
void finalize_rows(const float* accum, const float* weight_sum, T* out, int64_t channels,
                   int64_t height, int64_t width, int num_threads) {
    parallel_bands(height, kRowBand, num_threads, [&](int64_t y0, int64_t y1) {
        for (int64_t y = y0; y < y1; ++y) {
            for (int64_t x = 0; x < width; ++x) {
                const int64_t p = y * width + x;
                const float denom = fmaxf(weight_sum[p], kWeightFloor);
                for (int64_t c = 0; c < channels; ++c) {
                    const float val = accum[p * channels + c] / denom;
                    if constexpr (std::is_same_v<T, uint8_t>) {
                        out[p * channels + c] = static_cast<uint8_t>(
                                fminf(fmaxf(std::nearbyintf(val), 0.0f), 255.0f));
                    } else {
                        out[p * channels + c] = static_cast<T>(fminf(fmaxf(val, 0.0f), 255.0f));
                    }
                }
            }
        }
    });
}

// Cross-frame scratch for the pyramid planes: a streaming loop reuses one
// workspace across calls instead of re-allocating the full-resolution planes
// (and re-faulting their pages) per frame; release() drops the capacity.
struct WeberWorkspace {
    std::vector<float> current, score, reduced, expanded, level1, coarse_cur;
    std::vector<BilinearAxis> axis_x;
    std::vector<std::vector<float>> coarse_laps;
    std::vector<std::vector<BilinearAxis>> coarse_axis_x;
    void release() {
        current.clear(); current.shrink_to_fit();
        score.clear(); score.shrink_to_fit();
        reduced.clear(); reduced.shrink_to_fit();
        expanded.clear(); expanded.shrink_to_fit();
        level1.clear(); level1.shrink_to_fit();
        coarse_cur.clear(); coarse_cur.shrink_to_fit();
        axis_x.clear(); axis_x.shrink_to_fit();
        for (auto& v : coarse_laps) { v.clear(); v.shrink_to_fit(); }
        coarse_laps.clear(); coarse_laps.shrink_to_fit();
        for (auto& v : coarse_axis_x) { v.clear(); v.shrink_to_fit(); }
        coarse_axis_x.clear(); coarse_axis_x.shrink_to_fit();
    }
};

void process_frame(const ArrayView& frame, const ArrayView& max_score,
                   const ArrayView& weight_sum, const ArrayView& accum, int radius,
                   double blend_smoothing, bool first, int num_threads,
                   WeberWorkspace* ws = nullptr) {
    if (frame.ndim != 2 && (frame.ndim != 3 || (frame.shape[2] != 1 && frame.shape[2] != 3))) {
        throw std::invalid_argument("frame must be 2-D or 3-D with 1 or 3 channels");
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
    const float scale = frame.itemsize == 2 ? kScaleU16 : 1.0f;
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
    std::vector<float>& current = ws->current;
    std::vector<float>& score = ws->score;
    std::vector<float>& reduced = ws->reduced;
    std::vector<float>& expanded = ws->expanded;
    std::vector<BilinearAxis>& axis_x = ws->axis_x;
    std::vector<float>& level1 = ws->level1;
    std::vector<float>& coarse_cur = ws->coarse_cur;
    const PyramidPlan plan = pyramid_plan(height, width, radius);
    const int levels = static_cast<int>(plan.shapes.size()) - 1;
    const float fraction = static_cast<float>(plan.last_weight) / 2048.0f;
    current.resize(static_cast<size_t>(height) * width);
    if (levels >= 1) {
        const auto [rh0, rw0] = plan.shapes[1];
        level1.resize(static_cast<size_t>(rh0) * rw0);
        if (frame.itemsize == 1) {
            gray_and_down2_rows(static_cast<const uint8_t*>(frame.data), channels, scale,
                                current, level1, height, width, rh0, rw0, num_threads);
        } else if (frame.itemsize == 2) {
            gray_and_down2_rows(static_cast<const uint16_t*>(frame.data), channels, scale,
                                current, level1, height, width, rh0, rw0, num_threads);
        } else {
            gray_and_down2_rows(static_cast<const float*>(frame.data), channels, scale,
                                current, level1, height, width, rh0, rw0, num_threads);
        }
    } else if (frame.itemsize == 1) {
        gray_rows(static_cast<const uint8_t*>(frame.data), channels, scale, current,
                  height, width, num_threads);
    } else if (frame.itemsize == 2) {
        gray_rows(static_cast<const uint16_t*>(frame.data), channels, scale, current,
                  height, width, num_threads);
    } else {
        gray_rows(static_cast<const float*>(frame.data), channels, scale, current,
                  height, width, num_threads);
    }

    score.resize(static_cast<size_t>(height) * width);
    if (levels == 0) {
        std::fill(score.begin(), score.end(), 0.0f);
    } else {
        // Build coarse Laplacians on the small 1/2, 1/4, ... planes first.
        ws->coarse_laps.resize(static_cast<size_t>(std::max(0, levels - 1)));
        ws->coarse_axis_x.resize(static_cast<size_t>(std::max(0, levels - 1)));
        for (int level = 1; level < levels; ++level) {
            const auto [ch, cw] = plan.shapes[static_cast<size_t>(level)];
            const auto [rh, rw] = plan.shapes[static_cast<size_t>(level) + 1];
            const bool weight_last = level == levels - 1 && plan.last_weight != kQ11Weight;
            reduced.resize(static_cast<size_t>(rh) * rw);
            expanded.resize(static_cast<size_t>(ch) * cw);
            ws->coarse_laps[static_cast<size_t>(level - 1)].resize(static_cast<size_t>(ch) * cw);
            const std::vector<float>& src_cur = (level == 1) ? level1 : coarse_cur;
            down2(src_cur, ch, cw, reduced, rh, rw, num_threads);
            expand_rows(reduced, rh, rw, expanded, ch, cw, num_threads);
            const float* cur_base = src_cur.data();
            const float* exp_base = expanded.data();
            float* lap_base = ws->coarse_laps[static_cast<size_t>(level - 1)].data();
            parallel_bands(ch, kRowBand, num_threads, [&](int64_t y0, int64_t y1) {
                for (int64_t y = y0; y < y1; ++y) {
                    for (int64_t x = 0; x < cw; ++x) {
                        const int64_t i = y * cw + x;
                        const float cur_v = cur_base[static_cast<size_t>(i)];
                        const float exp_v = exp_base[static_cast<size_t>(i)];
                        float v = fabsf(cur_v - exp_v) / (fmaxf(cur_v, exp_v) + kWeberDenom);
                        if (weight_last) {
                            v *= fraction;
                        }
                        lap_base[static_cast<size_t>(i)] = v;
                    }
                }
            });
            coarse_cur.swap(reduced);
        }
        const auto [rh0, rw0] = plan.shapes[1];
        axis_x.resize(static_cast<size_t>(width));
        for (int64_t x = 0; x < width; ++x) {
            axis_x[static_cast<size_t>(x)] = bilinear_axis(x, width, rw0);
        }
        for (int level = 1; level < levels; ++level) {
            const int64_t cw = plan.shapes[static_cast<size_t>(level)].second;
            auto& caxis = ws->coarse_axis_x[static_cast<size_t>(level - 1)];
            caxis.resize(static_cast<size_t>(width));
            for (int64_t x = 0; x < width; ++x) {
                caxis[static_cast<size_t>(x)] = bilinear_axis(x, width, cw);
            }
        }
        const bool do_smooth = blend_smoothing > 0.0 && std::min(height, width) >= 4;
        float a = 0.0f, b = 0.0f;
        if (do_smooth) {
            const double smooth_scale =
                    std::max(1.0, static_cast<double>(std::max(height, width)) / 2000.0);
            const int requested = static_cast<int>(std::lrint((1.5 + 1.5 * blend_smoothing) * smooth_scale));
            const int sm_rad = std::max(
                    1, std::min(requested, static_cast<int>(std::max<int64_t>(1, std::min(height, width) / 4))));
            a = static_cast<float>(std::exp(-1.0 / static_cast<double>(std::max(1, sm_rad))));
            b = static_cast<float>(1.0 - static_cast<double>(a));
        }
        const float* cur_base = current.data();
        const float* l1_base = level1.data();
        const bool weight_last0 = levels == 1 && plan.last_weight != kQ11Weight;
        parallel_bands(height, kRowBand, num_threads, [&](int64_t y0, int64_t y1) {
            for (int64_t y = y0; y < y1; ++y) {
                float* row = score.data() + y * width;
                const BilinearAxis ay0 = bilinear_axis(y, height, rh0);
                const int64_t yoff = y * width;
                for (int64_t x = 0; x < width; ++x) {
                    const float cur_v = cur_base[static_cast<size_t>(yoff + x)];
                    const float exp_v = bilinear_value(l1_base, rw0, ay0, axis_x[static_cast<size_t>(x)]);
                    float v = fabsf(cur_v - exp_v) / (fmaxf(cur_v, exp_v) + kWeberDenom);
                    if (weight_last0) {
                        v *= fraction;
                    }
                    row[static_cast<size_t>(x)] = v;
                }
                for (int level = 1; level < levels; ++level) {
                    const int64_t ch = plan.shapes[static_cast<size_t>(level)].first;
                    const int64_t cw = plan.shapes[static_cast<size_t>(level)].second;
                    const BilinearAxis ay = bilinear_axis(y, height, ch);
                    const float* lap = ws->coarse_laps[static_cast<size_t>(level - 1)].data();
                    const auto& caxis = ws->coarse_axis_x[static_cast<size_t>(level - 1)];
                    for (int64_t x = 0; x < width; ++x) {
                        row[static_cast<size_t>(x)]
                                += bilinear_value(lap, cw, ay, caxis[static_cast<size_t>(x)]);
                    }
                }
                if (do_smooth) {
                    for (int64_t x = 1; x < width; ++x) {
                        row[static_cast<size_t>(x)] = b * row[static_cast<size_t>(x)] + a * row[static_cast<size_t>(x) - 1];
                    }
                    for (int64_t x = width - 2; x >= 0; --x) {
                        row[static_cast<size_t>(x)] = b * row[static_cast<size_t>(x)] + a * row[static_cast<size_t>(x) + 1];
                    }
                }
            }
        });
        if (do_smooth) {
            // Vertical pass, in place per 64-column tile with row-major inner loop
            // so adjacent columns stream contiguously through L1/SIMD (no transpose).
            parallel_bands(width, kColumnBand, num_threads, [&](int64_t x0, int64_t x1) {
                float* base = score.data();
                for (int64_t y = 1; y < height; ++y) {
                    float* cur = base + y * width;
                    const float* prev = cur - width;
                    for (int64_t x = x0; x < x1; ++x) {
                        cur[x] = b * cur[x] + a * prev[x];
                    }
                }
                for (int64_t y = height - 2; y >= 0; --y) {
                    float* cur = base + y * width;
                    const float* next = cur + width;
                    for (int64_t x = x0; x < x1; ++x) {
                        cur[x] = b * cur[x] + a * next[x];
                    }
                }
            });
        }
    }

    float* max_base = static_cast<float*>(max_score.data);
    float* weight_base = static_cast<float*>(weight_sum.data);
    float* accum_base = static_cast<float*>(accum.data);
    if (frame.itemsize == 1) {
        fuse_rows(static_cast<const uint8_t*>(frame.data), channels, scale, score, max_base,
                  weight_base, accum_base, height, width, first, num_threads);
    } else if (frame.itemsize == 2) {
        fuse_rows(static_cast<const uint16_t*>(frame.data), channels, scale, score, max_base,
                  weight_base, accum_base, height, width, first, num_threads);
    } else {
        fuse_rows(static_cast<const float*>(frame.data), channels, scale, score, max_base,
                  weight_base, accum_base, height, width, first, num_threads);
    }
}

void finalize(const ArrayView& accum, const ArrayView& weight_sum, const ArrayView& out,
              int num_threads) {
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
                             height, width, num_threads);
    } else if (out.itemsize == 1 && !out.is_float && !out.is_signed) {
        finalize_rows<uint8_t>(acc, weight_base, static_cast<uint8_t*>(out.data), channels,
                               height, width, num_threads);
    } else {
        throw std::invalid_argument("out must be uint8 or float32");
    }
}

}  // namespace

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
    ProduceFn&& produce_fn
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
            radius, blend_smoothing, frame == 0, fuse_workers, &ws);
        consumed_atomic.store(frame + 1, std::memory_order_relaxed);
    };

    const auto cancel_fn = [&](size_t) {
        return cancel_at >= 0
            && static_cast<size_t>(cancel_at) < num_frames
            && consumed_atomic.load(std::memory_order_relaxed)
                >= static_cast<size_t>(cancel_at);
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
        openfocus::weber::finalize(accum_view, weight_sum_view, output_view, fuse_workers);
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
    int warp_threads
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
        fuse_threads, allow_simd, cancel_at, produce_fn);
    summary.allocated_bytes += scratch.total_allocated_bytes();
    return summary;
}

namespace {

namespace nb = nanobind;

using ConstAnyCpuArray = nb::ndarray<nb::ro, nb::device::cpu>;
using AnyCpuArray = nb::ndarray<nb::device::cpu>;

void of_a_weber_process_frame_py(ConstAnyCpuArray frame, AnyCpuArray max_score,
                                 AnyCpuArray weight_sum, AnyCpuArray accum, int radius,
                                 double blend_smoothing, bool first, int num_threads,
                                 weber::WeberWorkspace* workspace) {
    const auto fv = weber::make_view(frame), mv = weber::make_view(max_score),
                wv = weber::make_view(weight_sum), av = weber::make_view(accum);
    nb::gil_scoped_release release;
    openfocus::weber::process_frame(fv, mv, wv, av, radius, blend_smoothing, first, num_threads,
                                    workspace);
}

void of_a_weber_finalize_py(ConstAnyCpuArray accum, ConstAnyCpuArray weight_sum, AnyCpuArray out,
                            int num_threads) {
    const auto av = weber::make_view(accum), wv = weber::make_view(weight_sum),
              ov = weber::make_view(out);
    nb::gil_scoped_release release;
    openfocus::weber::finalize(av, wv, ov, num_threads);
}

}  // namespace

void register_openfocus_a_weber(nb::module_& m) {
    nb::class_<weber::WeberWorkspace>(m, "of_a_weber_workspace")
            .def(nb::init<>())
            .def("release", &weber::WeberWorkspace::release);
    m.def("of_a_weber_process_frame", &of_a_weber_process_frame_py,
          nb::arg("frame"), nb::arg("max_score"), nb::arg("weight_sum"), nb::arg("accum"),
          nb::arg("radius"), nb::arg("blend_smoothing"), nb::arg("first"),
          nb::arg("num_threads"), nb::arg("workspace").none() = nb::none());
    m.def("of_a_weber_finalize", &of_a_weber_finalize_py,
          nb::arg("accum"), nb::arg("weight_sum"), nb::arg("out"), nb::arg("num_threads"));
}

}  // namespace openfocus
