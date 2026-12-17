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
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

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

// Center-aligned bilinear source coordinate for one output axis. cv2.resize
// (the IPP resize backend) maps with a double-precision ratio, clamps the
// coordinate to the source extent, and keeps the float32 weight from the
// double remainder; bilinear_value reproduces its fma interpolation exactly.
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
    std::vector<float> current, score, reduced, expanded, laplacian;
    std::vector<BilinearAxis> axis_x;
    void release() {
        current.clear(); current.shrink_to_fit();
        score.clear(); score.shrink_to_fit();
        reduced.clear(); reduced.shrink_to_fit();
        expanded.clear(); expanded.shrink_to_fit();
        laplacian.clear(); laplacian.shrink_to_fit();
        axis_x.clear(); axis_x.shrink_to_fit();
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

    // Step 1: grayscale response plane.
    WeberWorkspace local_ws;
    if (ws == nullptr) {
        ws = &local_ws;
    }
    std::vector<float>& current = ws->current;
    std::vector<float>& score = ws->score;
    std::vector<float>& reduced = ws->reduced;
    std::vector<float>& expanded = ws->expanded;
    std::vector<float>& laplacian = ws->laplacian;
    std::vector<BilinearAxis>& axis_x = ws->axis_x;
    // Keep the full-resolution buffer in `current` across odd-level pyramids
    // so `reduced` never grows to full resolution on the next frame.
    if (reduced.capacity() > current.capacity()) {
        current.swap(reduced);
    }
    current.resize(static_cast<size_t>(height) * width);
    if (frame.itemsize == 1) {
        gray_rows(static_cast<const uint8_t*>(frame.data), channels, scale, current,
                  height, width, num_threads);
    } else if (frame.itemsize == 2) {
        gray_rows(static_cast<const uint16_t*>(frame.data), channels, scale, current,
                  height, width, num_threads);
    } else {
        gray_rows(static_cast<const float*>(frame.data), channels, scale, current,
                  height, width, num_threads);
    }

    // Steps 2-3: Weber Burt pyramid response.
    const PyramidPlan plan = pyramid_plan(height, width, radius);
    const int levels = static_cast<int>(plan.shapes.size()) - 1;
    const float fraction = static_cast<float>(plan.last_weight) / 2048.0f;
    score.resize(static_cast<size_t>(height) * width);
    if (levels == 0) {
        std::fill(score.begin(), score.end(), 0.0f);
    }
    axis_x.resize(static_cast<size_t>(width));
    for (int level = 0; level < levels; ++level) {
        const auto [ch, cw] = plan.shapes[static_cast<size_t>(level)];
        const auto [rh, rw] = plan.shapes[static_cast<size_t>(level) + 1];
        reduced.resize(static_cast<size_t>(rh) * rw);
        down2(current, ch, cw, reduced, rh, rw, num_threads);
        const bool weight_last = level == levels - 1 && plan.last_weight != kQ11Weight;
        if (level == 0) {
            // The current plane is already full size: expand on the fly to save
            // a full-resolution temporary plane (160 MB on 8K). Level 0 seeds
            // the score plane with a direct write, so it needs no zero-fill.
            for (int64_t x = 0; x < cw; ++x) {
                axis_x[static_cast<size_t>(x)] = bilinear_axis(x, cw, rw);
            }
            const float* cur_base = current.data();
            const float* red_base = reduced.data();
            float* score_base = score.data();
            parallel_bands(ch, kRowBand, num_threads, [&](int64_t y0, int64_t y1) {
                for (int64_t y = y0; y < y1; ++y) {
                    const BilinearAxis ay = bilinear_axis(y, ch, rh);
                    for (int64_t x = 0; x < cw; ++x) {
                        const int64_t i = y * cw + x;
                        const float cur_v = cur_base[static_cast<size_t>(i)];
                        const float exp_v = bilinear_value(red_base, rw, ay, axis_x[static_cast<size_t>(x)]);
                        float v = fabsf(cur_v - exp_v) / (fmaxf(cur_v, exp_v) + kWeberDenom);
                        if (weight_last) {
                            v *= fraction;
                        }
                        score_base[static_cast<size_t>(i)] = v;
                    }
                }
            });
        } else {
            // Reduced-scale Laplacian, upsampled straight into the score.
            expanded.resize(static_cast<size_t>(ch) * cw);
            laplacian.resize(static_cast<size_t>(ch) * cw);
            expand_rows(reduced, rh, rw, expanded, ch, cw, num_threads);
            const float* cur_base = current.data();
            const float* exp_base = expanded.data();
            float* lap_base = laplacian.data();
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
            for (int64_t x = 0; x < width; ++x) {
                axis_x[static_cast<size_t>(x)] = bilinear_axis(x, width, cw);
            }
            const float* lap_up = laplacian.data();
            float* score_base = score.data();
            parallel_bands(height, kRowBand, num_threads, [&](int64_t y0, int64_t y1) {
                for (int64_t y = y0; y < y1; ++y) {
                    const BilinearAxis ay = bilinear_axis(y, height, ch);
                    for (int64_t x = 0; x < width; ++x) {
                        score_base[static_cast<size_t>(y * width + x)]
                                += bilinear_value(lap_up, cw, ay, axis_x[static_cast<size_t>(x)]);
                    }
                }
            });
        }
        current.swap(reduced);
    }

    // Step 4: optional in-place bidirectional IIR smoothing of the score.
    if (blend_smoothing > 0.0 && std::min(height, width) >= 4) {
        const double smooth_scale =
                std::max(1.0, static_cast<double>(std::max(height, width)) / 2000.0);
        const int requested = static_cast<int>(std::lrint((1.5 + 1.5 * blend_smoothing) * smooth_scale));
        const int sm_rad = std::max(
                1, std::min(requested, static_cast<int>(std::max<int64_t>(1, std::min(height, width) / 4))));
        const float a = static_cast<float>(std::exp(-1.0 / static_cast<double>(std::max(1, sm_rad))));
        const float b = static_cast<float>(1.0 - static_cast<double>(a));
        // Horizontal pass, in place per row (parallel across rows).
        parallel_bands(height, kRowBand, num_threads, [&](int64_t y0, int64_t y1) {
            for (int64_t y = y0; y < y1; ++y) {
                float* row = score.data() + y * width;
                for (int64_t x = 1; x < width; ++x) {
                    row[static_cast<size_t>(x)] = b * row[static_cast<size_t>(x)] + a * row[static_cast<size_t>(x) - 1];
                }
                for (int64_t x = width - 2; x >= 0; --x) {
                    row[static_cast<size_t>(x)] = b * row[static_cast<size_t>(x)] + a * row[static_cast<size_t>(x) + 1];
                }
            }
        });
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

    // Step 5: clamp the score and fuse the Power-16 running-max accumulation.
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
