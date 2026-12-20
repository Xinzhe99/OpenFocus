#pragma once

#include <cstdint>

#include "openfocus_ab.hpp"

namespace openfocus {

// Destination-to-source mapping with a zero border. Each phase has 8x8 signed
// Q15 taps for uint8 pixels or float taps for uint16 pixels.
// ``exposure_gain`` optionally holds three finite BGR gains applied to the
// clamped warp value of each output channel before the final round; a null
// pointer (or all-unit gains) keeps the untouched zero-overhead path.
void of_lanczos4_warp_rows_cpp(const ArrayView& src, const ArrayView& dst,
                               const double* minv, const void* wtab,
                               int64_t row_start, int64_t row_stop, bool allow_simd,
                               const uint8_t* tiles, int64_t tile_size,
                               const float* exposure_gain = nullptr,
                               bool normalize_u16_gain = false,
                               bool swap_rb = false);

}
