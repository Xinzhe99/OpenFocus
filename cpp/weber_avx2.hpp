#pragma once

#include <cstdint>

namespace openfocus::weber {

// AVX2 row kernels for OpenFocus A Weber grayscale/down2, running-max power-16
// fusion, and weighted-mean finalization. Each function processes full 8-pixel
// AVX2 chunks starting from column 0 and returns the next unprocessed column
// index so the caller's scalar loop finishes any tail or non-AVX2 execution.

int64_t gray_row_u8_avx2(const uint8_t* row, int64_t width, int64_t channels,
                         float scale, float* out);
int64_t gray_row_u16_avx2(const uint16_t* row, int64_t width, int64_t channels,
                          float scale, float* out);
int64_t gray_row_f32_avx2(const float* row, int64_t width, int64_t channels,
                          float scale, float* out);

int64_t down2_row_f32_avx2(const float* top, const float* bottom, int64_t sw,
                           int64_t dw, float* out);

int64_t fuse_row_u8_avx2(const uint8_t* src, int64_t width, int64_t channels,
                         float scale, const float* score, float* max_score,
                         float* weight_sum, float* accum, bool first);
int64_t fuse_row_u16_avx2(const uint16_t* src, int64_t width, int64_t channels,
                          float scale, const float* score, float* max_score,
                          float* weight_sum, float* accum, bool first);
int64_t fuse_row_f32_avx2(const float* src, int64_t width, int64_t channels,
                          float scale, const float* score, float* max_score,
                          float* weight_sum, float* accum, bool first);

int64_t finalize_row_u8_avx2(const float* accum, const float* weight_sum,
                             uint8_t* out, int64_t width, int64_t channels);
int64_t finalize_row_f32_avx2(const float* accum, const float* weight_sum,
                              float* out, int64_t width, int64_t channels);

}  // namespace openfocus::weber
