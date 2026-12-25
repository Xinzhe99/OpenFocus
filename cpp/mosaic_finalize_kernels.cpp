#include "mosaic_finalize_kernels.hpp"

#include "thread_pool.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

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
