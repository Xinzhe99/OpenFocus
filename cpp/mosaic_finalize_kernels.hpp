#pragma once

#include <cstdint>

namespace openfocus {

int32_t of_mosaic_blend_finalize(
    float* result, const float* total_or_best, const float* fallback,
    const float* fallback_weight, const uint16_t* contributors,
    const float* reference, const uint8_t* consistent, const float* coverage,
    int32_t height, int32_t width, int32_t mode, int32_t num_threads = 0);

int32_t of_mosaic_pyramid_normalize_level(
    float* layer, const float* den, int32_t height, int32_t width,
    int32_t num_threads = 0);

int32_t of_adaptive_lab_hist_3x16(
    const float* lab, int32_t height, int32_t width, float* out_hist48);

}  // namespace openfocus
