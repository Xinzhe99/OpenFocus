#pragma once

#include <cstdint>

#include "openfocus_ab.hpp"

namespace openfocus {

// Lanczos4 perspective warp of uint16 pixels with a zero constant border, producing
// the bytes OpenCV's warpPerspective(INTER_LANCZOS4, BORDER_CONSTANT) produces.
// `minv` maps destination to source pixels (OpenCV's matrix after its own inversion).
// `wtab` is OpenCV's 32x32-phase table of 8x8 float weights, read from cv2 by the caller.
// Writes destination rows [row_start, row_stop). Interior 3-channel pixels use AVX2 when
// available unless `allow_simd` is false; everything else uses the scalar path.
void of_lanczos4_warp_u16_rows_cpp(const ArrayView& src, const ArrayView& dst,
                                   const double* minv, const float* wtab,
                                   int64_t row_start, int64_t row_stop, bool allow_simd);

}  // namespace openfocus
