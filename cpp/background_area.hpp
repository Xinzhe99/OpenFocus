#pragma once

#include <cstdint>

namespace openfocus {

void background_area4(const uint16_t* image, const bool* mask, const float* gains,
                      int64_t height, int64_t width, float* small, float* coverage, int threads);

}  // namespace openfocus
