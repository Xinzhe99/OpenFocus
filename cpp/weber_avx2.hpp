#pragma once

#include <cstdint>

namespace openfocus::weber {

// AVX2 row kernels for OpenFocus A Weber weighted-mean finalization. Each
// function processes full 8-pixel AVX2 chunks starting from column 0 and
// returns the next unprocessed column index so the caller's scalar loop
// finishes any tail or non-AVX2 execution.

int64_t finalize_row_u8_avx2(const float* accum, const float* weight_sum,
                             uint8_t* out, int64_t width, int64_t channels);
int64_t finalize_row_u8_domain_avx2(const float* accum, const float* weight_sum,
                                    uint8_t* out, int64_t width, int64_t channels);
int64_t finalize_row_f32_avx2(const float* accum, const float* weight_sum,
                              float* out, int64_t width, int64_t channels);

}  // namespace openfocus::weber
