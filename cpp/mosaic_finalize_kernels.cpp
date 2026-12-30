#include "mosaic_finalize_kernels.hpp"

#include "thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace openfocus {
namespace {
constexpr int64_t kMinParallelPixels = 16384;
constexpr int32_t kMinParallelRows = 64;
constexpr int64_t kBandRows = 64;

template <typename Fn>
void run_rows(int32_t height, int32_t width, int32_t num_threads, Fn&& fn) {
    auto rows = [&](int64_t y0, int64_t y1) { fn(y0, y1); };
    if (static_cast<int64_t>(height) * width >= kMinParallelPixels && height >= kMinParallelRows)
        parallel_bands(height, kBandRows, num_threads, rows);
    else
        rows(0, height);
}

inline double logaddexp_stable(double a, double b) {
    if (std::isnan(a) || std::isnan(b)) return a + b;
    if (a == b) return a + 0.693147180559945309417232121458176568;
    const double hi = a > b ? a : b;
    const double lo = a > b ? b : a;
    if (hi == std::numeric_limits<double>::infinity()) return hi;
    return hi + std::log1p(std::exp(lo - hi));
}
}  // namespace

int32_t of_mosaic_blend_finalize(
    float* result, const float* total_or_best, const float* fallback,
    const float* fallback_weight, const uint16_t* contributors,
    const float* reference, const uint8_t* consistent, const float* coverage,
    int32_t height, int32_t width, int32_t mode, int32_t num_threads) {
    if (height < 0 || width < 0) return -2;
    if (mode < 0 || mode > 2) return -3;
    if (height == 0 || width == 0) return 0;
    if (!result || !total_or_best || !fallback || !fallback_weight || !contributors ||
        !reference || !consistent || !coverage) return -1;
    run_rows(height, width, num_threads, [&](int64_t y0, int64_t y1) {
        const int64_t w = width;
        for (int64_t y = y0; y < y1; ++y) {
            const int64_t row = y * w, row3 = row * 3;
            for (int32_t x = 0; x < width; ++x) {
                const int64_t i = row + x, j = row3 + static_cast<int64_t>(x) * 3;
                if (coverage[i] <= 0.0f) {
                    result[j] = result[j + 1] = result[j + 2] = 0.0f;
                    continue;
                }
                if (contributors[i] > 0 && consistent[i] != 0) {
                    result[j] = reference[j]; result[j + 1] = reference[j + 1]; result[j + 2] = reference[j + 2];
                    continue;
                }
                const float den = total_or_best[i];
                const bool missing = mode == 1 ? den <= 0.0f : den <= 1e-12f;
                if (missing) {
                    if (fallback_weight[i] > 0.0f) {
                        result[j] = fallback[j] / fallback_weight[i];
                        result[j + 1] = fallback[j + 1] / fallback_weight[i];
                        result[j + 2] = fallback[j + 2] / fallback_weight[i];
                    } else if (mode == 0) {
                        result[j] = result[j + 1] = result[j + 2] = 0.0f;
                    }
                } else if (mode == 0) {
                    result[j] /= den; result[j + 1] /= den; result[j + 2] /= den;
                }
            }
        }
    });
    return 0;
}

int32_t of_mosaic_pyramid_normalize_level(
    float* layer, const float* den, int32_t height, int32_t width, int32_t num_threads) {
    if (height < 0 || width < 0) return -2;
    if (height == 0 || width == 0) return 0;
    if (!layer || !den) return -1;
    run_rows(height, width, num_threads, [&](int64_t y0, int64_t y1) {
        for (int64_t y = y0; y < y1; ++y) for (int32_t x = 0; x < width; ++x) {
            const int64_t i = y * width + x, j = i * 3;
            if (den[i] > 1e-12f) { layer[j] /= den[i]; layer[j + 1] /= den[i]; layer[j + 2] /= den[i]; }
            else layer[j] = layer[j + 1] = layer[j + 2] = 0.0f;
        }
    });
    return 0;
}

int32_t of_mosaic_hdr_exposure_weight(
    const float* image_bgr, const float* cov, double* out_w, double* acc_total,
    int32_t height, int32_t width, double contrast_weight, double saturation_weight,
    double exposure_weight, double exposure_sigma, double exposure_target,
    int32_t num_threads) {
    if (height < 0 || width < 0) return -2;
    if (height == 0 || width == 0) return 0;
    if (!image_bgr || !cov || !out_w || !acc_total) return -1;
    const int64_t pixels = static_cast<int64_t>(height) * width;
    std::vector<float> gray(static_cast<size_t>(pixels));
    constexpr double kLogFloor = 1e-30;
    const double log_eps = std::log(1e-12);
    run_rows(height, width, num_threads, [&](int64_t y0, int64_t y1) {
        for (int64_t y = y0; y < y1; ++y) {
            for (int32_t x = 0; x < width; ++x) {
                const int64_t p = y * width + x, j = p * 3;
                gray[static_cast<size_t>(p)] =
                    0.0722f * image_bgr[j] + 0.7152f * image_bgr[j + 1] +
                    0.2126f * image_bgr[j + 2];
            }
        }
    });
    run_rows(height, width, num_threads, [&](int64_t y0, int64_t y1) {
        for (int64_t y = y0; y < y1; ++y) {
            const int64_t row = y * width;
            const int64_t y_up = y == 0 ? (height == 1 ? 0 : 1) : y - 1;
            const int64_t y_dn = y + 1 >= height ? (height == 1 ? 0 : height - 2) : y + 1;
            for (int32_t x = 0; x < width; ++x) {
                const int64_t p = row + x, j = p * 3;
                const int64_t x_lt = x == 0 ? (width == 1 ? 0 : 1) : x - 1;
                const int64_t x_rt = x + 1 >= width ? (width == 1 ? 0 : width - 2) : x + 1;
                const int64_t pu = y_up * width + x;
                const int64_t pd = y_dn * width + x;
                const int64_t pl = row + x_lt;
                const int64_t pr = row + x_rt;
                const float n_sum = gray[pu] * cov[pu] + gray[pd] * cov[pd] +
                                    gray[pl] * cov[pl] + gray[pr] * cov[pr];
                const float n_cov = cov[pu] + cov[pd] + cov[pl] + cov[pr];
                const float contrast = n_cov > 0.0f
                    ? std::fabs(n_sum / n_cov - gray[p]) : 0.0f;
                const double b = image_bgr[j], g = image_bgr[j + 1], r = image_bgr[j + 2];
                const double mu = (b + g + r) / 3.0;
                const double sat = std::sqrt(((b - mu) * (b - mu) +
                                              (g - mu) * (g - mu) +
                                              (r - mu) * (r - mu)) / 3.0);
                double log_q = 0.0;
                if (contrast_weight != 0.0)
                    log_q += contrast_weight * std::log(std::max(static_cast<double>(contrast), kLogFloor));
                if (saturation_weight != 0.0)
                    log_q += saturation_weight * std::log(std::max(sat, kLogFloor));
                if (exposure_weight != 0.0) {
                    const double db = (b - exposure_target) / exposure_sigma;
                    const double dg = (g - exposure_target) / exposure_sigma;
                    const double dr = (r - exposure_target) / exposure_sigma;
                    log_q -= exposure_weight * (db * db + dg * dg + dr * dr) / 2.0;
                }
                const double weight = std::exp(logaddexp_stable(log_q, log_eps)) * static_cast<double>(cov[p]);
                out_w[p] = weight;
                acc_total[p] += weight;
            }
        }
    });
    return 0;
}

int32_t of_adaptive_lab_hist_3x16(const float* lab, int32_t height, int32_t width, float* out_hist48) {
    if (height < 0 || width < 0) return -2;
    if (!out_hist48 || (!lab && height != 0 && width != 0)) return -1;
    uint32_t counts[48] = {};
    const int64_t pixels = static_cast<int64_t>(height) * width;
    for (int64_t i = 0; i < pixels; ++i) for (int ch = 0; ch < 3; ++ch) {
        const float v = lab[i * 3 + ch];
        if (!(v >= 0.0f && v <= 256.0f)) continue;
        int bin = static_cast<int>(v * (16.0f / 256.0f));
        if (bin == 16) bin = 15;
        ++counts[ch * 16 + bin];
    }
    uint32_t total_count = 0;
    for (uint32_t count : counts) total_count += count;
    const float total = static_cast<float>(total_count);
    for (int i = 0; i < 48; ++i) out_hist48[i] = total > 0.0f ? static_cast<float>(counts[i]) / total : 0.0f;
    return 0;
}

}  // namespace openfocus
