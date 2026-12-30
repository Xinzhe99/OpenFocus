#include "mosaic_kernels.hpp"

#include "thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

namespace openfocus {
namespace {

constexpr int64_t kParallelMinPixels = 16384;
constexpr int32_t kParallelMinRows = 64;
constexpr int64_t kBandRows = 64;

inline int argmin3(float c0, float c1, float c2, float& best) {
    if (std::isnan(c0)) {
        best = c0;
        return 0;
    }
    if (std::isnan(c1)) {
        best = c1;
        return 1;
    }
    if (std::isnan(c2)) {
        best = c2;
        return 2;
    }
    best = c0;
    int choice = 0;
    if (c1 < best) {
        best = c1;
        choice = 1;
    }
    if (c2 < best) {
        best = c2;
        choice = 2;
    }
    return choice;
}

inline int32_t argmin_row(const float* row, int32_t width) {
    int32_t best_idx = 0;
    float best_val = row[0];
    if (std::isnan(best_val)) {
        return 0;
    }
    for (int32_t x = 1; x < width; ++x) {
        const float v = row[x];
        if (std::isnan(v)) {
            return x;
        }
        if (v < best_val) {
            best_val = v;
            best_idx = x;
        }
    }
    return best_idx;
}

template <int32_t Mode>
void accumulate_sample_impl(
    const float* colors,
    const float* alpha,
    const float* weight,
    float* coverage,
    float* fallback,
    float* fallback_weight,
    uint16_t* contributors,
    float* reference,
    uint8_t* consistent,
    float* result,
    float* total,
    float* best,
    int32_t height,
    int32_t width,
    int32_t num_threads
) {
    (void)weight;
    (void)result;
    (void)total;
    (void)best;

    auto run_rows = [&](int64_t y0, int64_t y1) {
        const int64_t w64 = static_cast<int64_t>(width);
        for (int64_t y = y0; y < y1; ++y) {
            const int64_t row = y * w64;
            const int64_t row3 = row * 3;
            const float* col_r = colors + row3;
            const float* alp_r = alpha + row;
            [[maybe_unused]] const float* wgt_r =
                (Mode != MOSAIC_BLEND_MULTIBAND) ? (weight + row) : nullptr;
            float* cov_r = coverage + row;
            float* fb_r = fallback + row3;
            float* fbw_r = fallback_weight + row;
            uint16_t* cnt_r = contributors + row;
            float* ref_r = reference + row3;
            uint8_t* con_r = consistent + row;
            [[maybe_unused]] float* res_r =
                (Mode != MOSAIC_BLEND_MULTIBAND) ? (result + row3) : nullptr;
            [[maybe_unused]] float* tot_r =
                (Mode == MOSAIC_BLEND_FEATHER) ? (total + row) : nullptr;
            [[maybe_unused]] float* bst_r =
                (Mode == MOSAIC_BLEND_HARD) ? (best + row) : nullptr;

            for (int32_t x = 0; x < width; ++x) {
                const int64_t c = static_cast<int64_t>(x) * 3;
                const float a = alp_r[x];
                const float c0 = col_r[c + 0];
                const float c1 = col_r[c + 1];
                const float c2 = col_r[c + 2];

                cov_r[x] += (1.0f - cov_r[x]) * a;

                const bool visible = (a > 0.0f);
                if (visible) {
                    const uint16_t count = cnt_r[x];
                    if (count == 0) {
                        ref_r[c + 0] = c0;
                        ref_r[c + 1] = c1;
                        ref_r[c + 2] = c2;
                    } else if (con_r[x] != 0) {
                        if (!(c0 == ref_r[c + 0] && c1 == ref_r[c + 1] && c2 == ref_r[c + 2])) {
                            con_r[x] = 0;
                        }
                    }
                    cnt_r[x] = static_cast<uint16_t>(count + 1U);
                }

                fb_r[c + 0] += c0 * a;
                fb_r[c + 1] += c1 * a;
                fb_r[c + 2] += c2 * a;
                fbw_r[x] += a;

                if constexpr (Mode == MOSAIC_BLEND_FEATHER) {
                    const float eff = wgt_r[x] * a;
                    res_r[c + 0] += c0 * eff;
                    res_r[c + 1] += c1 * eff;
                    res_r[c + 2] += c2 * eff;
                    tot_r[x] += eff;
                } else if constexpr (Mode == MOSAIC_BLEND_HARD) {
                    const float score = wgt_r[x] * a;
                    if (visible && score > bst_r[x]) {
                        res_r[c + 0] = c0;
                        res_r[c + 1] = c1;
                        res_r[c + 2] = c2;
                        bst_r[x] = score;
                    }
                }
            }
        }
    };

    if (static_cast<int64_t>(height) * static_cast<int64_t>(width) >= kParallelMinPixels &&
        height >= kParallelMinRows) {
        parallel_bands(height, kBandRows, num_threads, run_rows);
    } else {
        run_rows(0, height);
    }
}

}  // namespace

int32_t of_mosaic_seam_dp(
    const float* cost,
    int32_t height,
    int32_t width,
    int32_t* out_path
) {
    if (cost == nullptr || out_path == nullptr) {
        return -1;
    }
    if (height < 0 || width < 0) {
        return -2;
    }
    if (height == 0) {
        return 0;
    }
    if (width == 0) {
        return -2;
    }

    const size_t w = static_cast<size_t>(width);
    const size_t h = static_cast<size_t>(height);
    std::vector<float> prev(cost, cost + w);
    if (height == 1) {
        out_path[0] = argmin_row(prev.data(), width);
        return 0;
    }

    constexpr float kInf = std::numeric_limits<float>::infinity();
    std::vector<float> curr(w);
    std::vector<int8_t> back(h * w, static_cast<int8_t>(0));

    for (int32_t y = 1; y < height; ++y) {
        const size_t row_off = static_cast<size_t>(y) * w;
        const float* cost_row = cost + row_off;
        int8_t* back_row = back.data() + row_off;
        bool any_finite = false;

        for (int32_t x = 0; x < width; ++x) {
            const float c0 = (x > 0) ? prev[static_cast<size_t>(x - 1)] : kInf;
            const float c1 = prev[static_cast<size_t>(x)];
            const float c2 = (x + 1 < width) ? prev[static_cast<size_t>(x + 1)] : kInf;
            float best = 0.0f;
            const int choice = argmin3(c0, c1, c2, best);
            const float val = cost_row[x] + best;
            curr[static_cast<size_t>(x)] = val;
            back_row[x] = static_cast<int8_t>(choice - 1);
            if (std::isfinite(val)) {
                any_finite = true;
            }
        }

        if (!any_finite) {
            std::copy(cost_row, cost_row + w, curr.data());
            std::fill(back_row, back_row + w, static_cast<int8_t>(0));
        }
        prev.swap(curr);
    }

    out_path[height - 1] = argmin_row(prev.data(), width);
    for (int32_t y = height - 1; y > 0; --y) {
        const int32_t cur_x = out_path[y];
        const int8_t step = back[static_cast<size_t>(y) * w + static_cast<size_t>(cur_x)];
        int32_t next_x = cur_x + static_cast<int32_t>(step);
        if (next_x < 0) {
            next_x = 0;
        } else if (next_x >= width) {
            next_x = width - 1;
        }
        out_path[y - 1] = next_x;
    }
    return 0;
}

int32_t of_mosaic_blend_accumulate_sample(
    const float* colors,
    const float* alpha,
    const float* weight,
    float* coverage,
    float* fallback,
    float* fallback_weight,
    uint16_t* contributors,
    float* reference,
    uint8_t* consistent,
    float* result,
    float* total,
    float* best,
    int32_t height,
    int32_t width,
    int32_t mode,
    int32_t num_threads
) {
    if (height < 0 || width < 0) {
        return -2;
    }
    if (mode != MOSAIC_BLEND_FEATHER && mode != MOSAIC_BLEND_HARD &&
        mode != MOSAIC_BLEND_MULTIBAND) {
        return -3;
    }
    if (height == 0 || width == 0) {
        return 0;
    }
    if (colors == nullptr || alpha == nullptr || coverage == nullptr || fallback == nullptr ||
        fallback_weight == nullptr || contributors == nullptr || reference == nullptr ||
        consistent == nullptr) {
        return -1;
    }
    if (mode == MOSAIC_BLEND_FEATHER) {
        if (weight == nullptr || result == nullptr || total == nullptr) {
            return -1;
        }
        accumulate_sample_impl<MOSAIC_BLEND_FEATHER>(
            colors, alpha, weight, coverage, fallback, fallback_weight,
            contributors, reference, consistent, result, total, best,
            height, width, num_threads
        );
        return 0;
    }
    if (mode == MOSAIC_BLEND_HARD) {
        if (weight == nullptr || result == nullptr || best == nullptr) {
            return -1;
        }
        accumulate_sample_impl<MOSAIC_BLEND_HARD>(
            colors, alpha, weight, coverage, fallback, fallback_weight,
            contributors, reference, consistent, result, total, best,
            height, width, num_threads
        );
        return 0;
    }
    accumulate_sample_impl<MOSAIC_BLEND_MULTIBAND>(
        colors, alpha, weight, coverage, fallback, fallback_weight,
        contributors, reference, consistent, result, total, best,
        height, width, num_threads
    );
    return 0;
}

int32_t of_mosaic_pyramid_accum_level(
    const float* layer,
    const float* weight,
    float* num,
    float* den,
    int32_t height,
    int32_t width,
    int32_t num_threads
) {
    if (height < 0 || width < 0) {
        return -2;
    }
    if (height == 0 || width == 0) {
        return 0;
    }
    if (layer == nullptr || weight == nullptr || num == nullptr || den == nullptr) {
        return -1;
    }

    auto run_rows = [&](int64_t y0, int64_t y1) {
        const int64_t w64 = static_cast<int64_t>(width);
        for (int64_t y = y0; y < y1; ++y) {
            const int64_t row = y * w64;
            const int64_t row3 = row * 3;
            const float* l_r = layer + row3;
            const float* w_r = weight + row;
            float* n_r = num + row3;
            float* d_r = den + row;
            for (int32_t x = 0; x < width; ++x) {
                const float w = w_r[x];
                const int64_t c = static_cast<int64_t>(x) * 3;
                n_r[c + 0] += l_r[c + 0] * w;
                n_r[c + 1] += l_r[c + 1] * w;
                n_r[c + 2] += l_r[c + 2] * w;
                d_r[x] += w;
            }
        }
    };

    if (static_cast<int64_t>(height) * static_cast<int64_t>(width) >= kParallelMinPixels &&
        height >= kParallelMinRows) {
        parallel_bands(height, kBandRows, num_threads, run_rows);
    } else {
        run_rows(0, height);
    }
    return 0;
}

namespace {

inline float masked_mask_factor(const void* mask, int64_t index, int32_t mask_kind) {
    if (mask_kind < 0) {
        return 1.0f;
    }
    if (mask_kind == 0) {
        return static_cast<const uint8_t*>(mask)[index] != 0 ? 1.0f : 0.0f;
    }
    if (mask_kind == 1) {
        return static_cast<float>(static_cast<const uint8_t*>(mask)[index]) / 255.0f;
    }
    return static_cast<float>(static_cast<const uint16_t*>(mask)[index]) / 65535.0f;
}

template <typename SampleT>
inline void masked_read_sample(
        const SampleT* source, int64_t index, int32_t channels, float sample_max,
        float& r, float& g, float& b, float& alpha) {
    if (channels == 1) {
        const float value = static_cast<float>(source[index]);
        r = value;
        g = value;
        b = value;
        alpha = 1.0f;
    } else if (channels == 3) {
        const SampleT* pixel = source + index * 3;
        r = static_cast<float>(pixel[0]);
        g = static_cast<float>(pixel[1]);
        b = static_cast<float>(pixel[2]);
        alpha = 1.0f;
    } else {
        const SampleT* pixel = source + index * 4;
        r = static_cast<float>(pixel[0]);
        g = static_cast<float>(pixel[1]);
        b = static_cast<float>(pixel[2]);
        alpha = static_cast<float>(pixel[3]) / sample_max;
    }
}

template <typename SampleT>
void masked_sample_impl(
        const SampleT* source,
        int64_t source_height,
        int64_t source_width,
        int32_t channels,
        const void* mask,
        int32_t mask_kind,
        const double* mx,
        const double* my,
        const uint8_t* valid,
        float* colors,
        float* opacity,
        int64_t height,
        int64_t width,
        int num_threads) {
    const float sample_max = static_cast<float>(sizeof(SampleT) == 2 ? 65535 : 255);
    auto run_rows = [&](int64_t y0, int64_t y1) {
        for (int64_t y = y0; y < y1; ++y) {
            const int64_t row = y * width;
            for (int64_t x = 0; x < width; ++x) {
                const int64_t pixel = row + x;
                const bool is_valid = valid[pixel] != 0;
                const double px = is_valid ? mx[pixel] : 0.0;
                const double py = is_valid ? my[pixel] : 0.0;
                const double fx = std::nearbyint(px * 32.0) / 32.0;
                const double fy = std::nearbyint(py * 32.0) / 32.0;
                const int64_t bx = static_cast<int64_t>(std::floor(fx));
                const int64_t by = static_cast<int64_t>(std::floor(fy));
                const double frac_x = fx - static_cast<double>(bx);
                const double frac_y = fy - static_cast<double>(by);
                float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, total_alpha = 0.0f;
                for (int dy = 0; dy < 2; ++dy) {
                    const int64_t sy = std::min<int64_t>(std::max<int64_t>(by + dy, 0), source_height - 1);
                    const double wy = dy ? frac_y : 1.0 - frac_y;
                    for (int dx = 0; dx < 2; ++dx) {
                        const int64_t sx = std::min<int64_t>(std::max<int64_t>(bx + dx, 0), source_width - 1);
                        const double wx = dx ? frac_x : 1.0 - frac_x;
                        const float weight = static_cast<float>(wx * wy * (is_valid ? 1.0 : 0.0));
                        const int64_t source_index = sy * source_width + sx;
                        float r = 0.0f, g = 0.0f, b = 0.0f, alpha = 1.0f;
                        masked_read_sample(source, source_index, channels, sample_max, r, g, b, alpha);
                        if (mask_kind >= 0) {
                            alpha *= masked_mask_factor(mask, source_index, mask_kind);
                        }
                        alpha *= weight;
                        c0 += r * alpha;
                        c1 += g * alpha;
                        c2 += b * alpha;
                        total_alpha += alpha;
                    }
                }
                if (total_alpha > 0.0f) {
                    c0 /= total_alpha;
                    c1 /= total_alpha;
                    c2 /= total_alpha;
                }
                const int64_t out = pixel * 3;
                colors[out + 0] = c0;
                colors[out + 1] = c1;
                colors[out + 2] = c2;
                opacity[pixel] = total_alpha;
            }
        }
    };
    if (height * width >= kParallelMinPixels && height >= kParallelMinRows) {
        parallel_bands(height, kBandRows, num_threads, run_rows);
    } else {
        run_rows(0, height);
    }
}

}  // namespace

int32_t of_mosaic_masked_sample(
        const void* source,
        int32_t source_height,
        int32_t source_width,
        int32_t channels,
        int32_t source_kind,
        const void* mask,
        int32_t mask_kind,
        const double* mx,
        const double* my,
        const uint8_t* valid,
        float* colors,
        float* opacity,
        int32_t height,
        int32_t width,
        int32_t num_threads) {
    if (height < 0 || width < 0 || source_height <= 0 || source_width <= 0) {
        return -2;
    }
    if (channels != 1 && channels != 3 && channels != 4) {
        return -2;
    }
    if (source_kind != 0 && source_kind != 1) {
        return -2;
    }
    if (mask_kind < -1 || mask_kind > 2) {
        return -2;
    }
    if (height == 0 || width == 0) {
        return 0;
    }
    if (source == nullptr || mx == nullptr || my == nullptr || valid == nullptr
            || colors == nullptr || opacity == nullptr || (mask_kind >= 0 && mask == nullptr)) {
        return -1;
    }
    const int64_t sh = source_height;
    const int64_t sw = source_width;
    const int64_t h = height;
    const int64_t w = width;
    if (source_kind == 1) {
        masked_sample_impl(
            static_cast<const uint16_t*>(source), sh, sw, channels, mask, mask_kind,
            mx, my, valid, colors, opacity, h, w, num_threads);
    } else {
        masked_sample_impl(
            static_cast<const uint8_t*>(source), sh, sw, channels, mask, mask_kind,
            mx, my, valid, colors, opacity, h, w, num_threads);
    }
    return 0;
}

int32_t of_mosaic_sample_separable_bilinear(
        const float* src,
        int32_t src_h,
        int32_t src_w,
        const float* mx,
        const float* my,
        float* dst,
        int32_t out_h,
        int32_t out_w,
        int32_t num_threads) {
    if (src_h <= 0 || src_w <= 0 || out_h < 0 || out_w < 0) {
        return -2;
    }
    if (out_h == 0 || out_w == 0) {
        return 0;
    }
    if (src == nullptr || mx == nullptr || my == nullptr || dst == nullptr) {
        return -1;
    }
    std::vector<int32_t> ix0(static_cast<size_t>(out_w));
    std::vector<int32_t> ix1(static_cast<size_t>(out_w));
    std::vector<float> wx(static_cast<size_t>(out_w));
    for (int32_t x = 0; x < out_w; ++x) {
        const float u = mx[x];
        const float fl = std::floor(u);
        const int32_t i0 = (fl >= -1.0f && fl < static_cast<float>(src_w))
            ? static_cast<int32_t>(fl) : -2;
        ix0[static_cast<size_t>(x)] = i0;
        ix1[static_cast<size_t>(x)] = i0 + 1;
        wx[static_cast<size_t>(x)] = u - fl;
    }
    const int64_t sw = src_w;
    const int64_t ow = out_w;
    auto run_rows = [&](int64_t y0, int64_t y1) {
        for (int64_t y = y0; y < y1; ++y) {
            const float v = my[y];
            const float fl = std::floor(v);
            const int32_t j0 = (fl >= -1.0f && fl < static_cast<float>(src_h))
                ? static_cast<int32_t>(fl) : -2;
            const int32_t j1 = j0 + 1;
            const float wy1 = v - fl;
            const float wy0 = 1.0f - wy1;
            const float* row0 = (j0 >= 0 && j0 < src_h)
                ? src + static_cast<int64_t>(j0) * sw : nullptr;
            const float* row1 = (j1 >= 0 && j1 < src_h)
                ? src + static_cast<int64_t>(j1) * sw : nullptr;
            float* out_row = dst + y * ow;
            for (int32_t x = 0; x < out_w; ++x) {
                const int32_t x0 = ix0[static_cast<size_t>(x)];
                const int32_t x1 = ix1[static_cast<size_t>(x)];
                const float f = wx[static_cast<size_t>(x)];
                const float wx0 = 1.0f - f;
                const bool vx0 = x0 >= 0 && x0 < src_w;
                const bool vx1 = x1 >= 0 && x1 < src_w;
                float sum = 0.0f;
                if (row0 != nullptr) {
                    if (vx0) {
                        sum += row0[x0] * (wy0 * wx0);
                    }
                    if (vx1) {
                        sum += row0[x1] * (wy0 * f);
                    }
                }
                if (row1 != nullptr) {
                    if (vx0) {
                        sum += row1[x0] * (wy1 * wx0);
                    }
                    if (vx1) {
                        sum += row1[x1] * (wy1 * f);
                    }
                }
                out_row[x] = sum;
            }
        }
    };
    parallel_bands(out_h, 32, num_threads, run_rows);
    return 0;
}

int32_t of_mosaic_seam_cost(
        const float* a,
        const float* b,
        const float* grad_a_x,
        const float* grad_a_y,
        const float* grad_b_x,
        const float* grad_b_y,
        const float* dist,
        const uint8_t* common,
        float* out_cost,
        int32_t height,
        int32_t width,
        int32_t num_threads) {
    if (height <= 0 || width <= 0) {
        return -2;
    }
    if (a == nullptr || b == nullptr || dist == nullptr || common == nullptr ||
        out_cost == nullptr) {
        return -1;
    }
    const bool has_grad = grad_a_x != nullptr && grad_a_y != nullptr &&
                          grad_b_x != nullptr && grad_b_y != nullptr;
    if (!has_grad && (grad_a_x != nullptr || grad_a_y != nullptr ||
                      grad_b_x != nullptr || grad_b_y != nullptr)) {
        return -1;
    }
    const int64_t w = width;
    auto run_rows = [&](int64_t y0, int64_t y1) {
        for (int64_t y = y0; y < y1; ++y) {
            for (int32_t x = 0; x < width; ++x) {
                const int64_t p = y * w + x;
                if (common[p] == 0) {
                    out_cost[p] = INFINITY;
                    continue;
                }
                const int64_t c = p * 3;
                float value = (std::fabs(a[c] - b[c]) +
                               std::fabs(a[c + 1] - b[c + 1]) +
                               std::fabs(a[c + 2] - b[c + 2])) / 3.0f;
                if (has_grad) {
                    value += (std::fabs(grad_a_x[p] - grad_b_x[p]) +
                              std::fabs(grad_a_y[p] - grad_b_y[p])) * 0.125f;
                }
                value += 0.5f / (dist[p] + 1.0f);
                out_cost[p] = value;
            }
        }
    };
    parallel_bands(height, 32, num_threads, run_rows);
    return 0;
}

void of_mosaic_undistort_radial_f64_cpp(
        const double* x,
        const double* y,
        int64_t count,
        double cx,
        double cy,
        double shift_x,
        double shift_y,
        double radius_scale,
        double a,
        double b,
        double c,
        double source_limit,
        double upper,
        double* out_x,
        double* out_y,
        uint8_t* out_valid,
        int32_t num_threads) {
    if (count <= 0) {
        return;
    }
    if (x == nullptr || y == nullptr || out_x == nullptr || out_y == nullptr ||
        out_valid == nullptr) {
        return;
    }
    const double linear = 1.0 - a - b - c;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    auto run = [&](int64_t i0, int64_t i1) {
        for (int64_t i = i0; i < i1; ++i) {
            const double dx = x[i] - cx - shift_x;
            const double dy = y[i] - cy - shift_y;
            const double sr = std::hypot(dx, dy) / radius_scale;
            if (!(std::isfinite(sr) && (sr < source_limit))) {
                out_x[i] = nan;
                out_y[i] = nan;
                out_valid[i] = 0;
                continue;
            }
            const double target = sr;
            double lo = 0.0;
            double hi = upper;
            for (int iteration = 0; iteration < 64; ++iteration) {
                const double mid = lo + (hi - lo) * 0.5;
                const double r_val =
                    ((a * mid + b) * mid + c) * mid * mid + linear * mid;
                if (r_val >= target) {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            const double radius = (lo + hi) * 0.5;
            const double scale = (target > 0.0) ? (radius / target) : 1.0;
            const double r_chk =
                ((a * radius + b) * radius + c) * radius * radius + linear * radius;
            const double ux = cx + dx * scale;
            const double uy = cy + dy * scale;
            const bool valid =
                (std::abs(r_chk - target) <= 1e-10 * std::max(1.0, target)) &&
                std::isfinite(ux) && std::isfinite(uy);
            if (valid) {
                out_x[i] = ux;
                out_y[i] = uy;
                out_valid[i] = 1;
            } else {
                out_x[i] = nan;
                out_y[i] = nan;
                out_valid[i] = 0;
            }
        }
    };
    if (count >= kParallelMinPixels) {
        parallel_bands(count, 4096, num_threads, run);
    } else {
        run(0, count);
    }
}

namespace {

inline float srgb_to_linear_f(float v) {
    constexpr float kThreshold = 0.04045f;
    constexpr float kLinearScale = 12.92f;
    constexpr float kOffset = 0.055f;
    constexpr float kScale = 1.055f;
    constexpr float kGamma = 2.4f;
    return v <= kThreshold
        ? v / kLinearScale
        : std::pow((v + kOffset) / kScale, kGamma);
}

inline float linear_to_srgb_f(float v) {
    constexpr float kThreshold = 0.0031308f;
    constexpr float kLinearScale = 12.92f;
    constexpr float kScale = 1.055f;
    constexpr float kOffset = 0.055f;
    constexpr float kInvGamma = static_cast<float>(1.0 / 2.4);
    return v <= kThreshold
        ? v * kLinearScale
        : kScale * std::pow(v, kInvGamma) - kOffset;
}

inline double srgb_to_linear_d(double v) {
    constexpr double kThreshold = 0.04045;
    constexpr double kLinearScale = 12.92;
    constexpr double kOffset = 0.055;
    constexpr double kScale = 1.055;
    constexpr double kGamma = 2.4;
    return v <= kThreshold
        ? v / kLinearScale
        : std::pow((v + kOffset) / kScale, kGamma);
}

inline double linear_to_srgb_d(double v) {
    constexpr double kThreshold = 0.0031308;
    constexpr double kLinearScale = 12.92;
    constexpr double kScale = 1.055;
    constexpr double kOffset = 0.055;
    constexpr double kInvGamma = 1.0 / 2.4;
    return v <= kThreshold
        ? v * kLinearScale
        : kScale * std::pow(v, kInvGamma) - kOffset;
}

template <typename T>
inline T srgb_to_linear_value(T v) {
    if constexpr (std::is_same_v<T, float>) {
        return srgb_to_linear_f(v);
    } else {
        return srgb_to_linear_d(v);
    }
}

template <typename T>
void srgb_transfer_impl(
        const T* src,
        T* dst,
        int64_t n_pixels,
        int32_t channels,
        bool preserve_alpha,
        bool inverse,
        int32_t num_threads) {
    const int32_t color_ch = (preserve_alpha && channels == 4) ? 3 : channels;
    auto run = [&](int64_t i0, int64_t i1) {
        for (int64_t i = i0; i < i1; ++i) {
            const int64_t base = i * static_cast<int64_t>(channels);
            for (int32_t c = 0; c < color_ch; ++c) {
                const T v = src[base + c];
                if constexpr (std::is_same_v<T, float>) {
                    dst[base + c] = inverse ? linear_to_srgb_f(v) : srgb_to_linear_f(v);
                } else {
                    dst[base + c] = inverse ? linear_to_srgb_d(v) : srgb_to_linear_d(v);
                }
            }
            if (preserve_alpha && channels == 4) {
                dst[base + 3] = src[base + 3];
            }
        }
    };
    if (n_pixels >= kParallelMinPixels) {
        parallel_bands(n_pixels, 4096, num_threads, run);
    } else {
        run(0, n_pixels);
    }
}

template <typename T>
void apply_photometric_tile_impl(
        const T* src,
        T* dst,
        int64_t n_pixels,
        int32_t channels,
        const double* uv_x,
        const double* uv_y,
        const double* coeffs_3x6,
        double k1,
        double k2,
        double k3,
        bool has_vignette,
        bool linear,
        int32_t num_threads) {
    const double log_min = std::log(0.5);
    const double log_max = std::log(2.0);
    auto run = [&](int64_t i0, int64_t i1) {
        for (int64_t i = i0; i < i1; ++i) {
            const double x = uv_x[i];
            const double y = uv_y[i];
            double vig = 0.0;
            if (has_vignette) {
                const double r2 = x * x + y * y;
                vig = std::log(1.0 / (1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))));
            }
            double gains[3];
            for (int32_t ch = 0; ch < 3; ++ch) {
                const double* cptr = coeffs_3x6 + ch * 6;
                double lg = cptr[0] + x * cptr[1] + y * cptr[2] +
                            (x * x) * cptr[3] + (x * y) * cptr[4] +
                            (y * y) * cptr[5] + vig;
                lg = std::min(log_max, std::max(log_min, lg));
                gains[ch] = std::exp(lg);
            }
            const int64_t base = i * static_cast<int64_t>(channels);
            for (int32_t ch = 0; ch < 3; ++ch) {
                T v = src[base + ch];
                if (linear) {
                    v = srgb_to_linear_value<T>(v);
                }
                if constexpr (std::is_same_v<T, float>) {
                    dst[base + ch] =
                        static_cast<float>(static_cast<double>(v) * gains[ch]);
                } else {
                    dst[base + ch] = v * gains[ch];
                }
            }
            if (channels == 4) {
                dst[base + 3] = src[base + 3];
            }
        }
    };
    if (n_pixels >= kParallelMinPixels) {
        parallel_bands(n_pixels, 4096, num_threads, run);
    } else {
        run(0, n_pixels);
    }
}

}  // namespace

void of_mosaic_srgb_transfer_cpp(
        const void* src,
        void* dst,
        int64_t n_pixels,
        int32_t channels,
        bool preserve_alpha,
        bool inverse,
        bool is_f64,
        int32_t num_threads) {
    if (n_pixels <= 0 || channels <= 0 || src == nullptr || dst == nullptr) {
        return;
    }
    if (is_f64) {
        srgb_transfer_impl<double>(
            static_cast<const double*>(src), static_cast<double*>(dst),
            n_pixels, channels, preserve_alpha, inverse, num_threads);
    } else {
        srgb_transfer_impl<float>(
            static_cast<const float*>(src), static_cast<float*>(dst),
            n_pixels, channels, preserve_alpha, inverse, num_threads);
    }
}

void of_mosaic_apply_photometric_tile_cpp(
        const void* src,
        void* dst,
        int64_t n_pixels,
        int32_t channels,
        bool is_f64,
        const double* uv_x,
        const double* uv_y,
        const double* coeffs_3x6,
        double k1,
        double k2,
        double k3,
        bool has_vignette,
        bool linear,
        int32_t num_threads) {
    if (n_pixels <= 0 || (channels != 3 && channels != 4) ||
        src == nullptr || dst == nullptr || uv_x == nullptr || uv_y == nullptr ||
        coeffs_3x6 == nullptr) {
        return;
    }
    if (is_f64) {
        apply_photometric_tile_impl<double>(
            static_cast<const double*>(src), static_cast<double*>(dst),
            n_pixels, channels, uv_x, uv_y, coeffs_3x6,
            k1, k2, k3, has_vignette, linear, num_threads);
    } else {
        apply_photometric_tile_impl<float>(
            static_cast<const float*>(src), static_cast<float*>(dst),
            n_pixels, channels, uv_x, uv_y, coeffs_3x6,
            k1, k2, k3, has_vignette, linear, num_threads);
    }
}

}  // namespace openfocus
