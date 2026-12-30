#pragma once

#include <cstdint>

namespace openfocus {

void background_area4(const uint16_t* image, const bool* mask, const float* gains,
                      int64_t height, int64_t width, float* small, float* coverage, int threads);

void background_add_offsets(const float* image, const float* coarse, const float* real_offset,
                            const float* dist, const float* width_map, float* out,
                            int64_t height, int64_t width, int64_t small_h, int64_t small_w,
                            int64_t real_h, int64_t real_w, int threads);

void background_peel(const uint8_t* mask, const uint8_t* known, uint8_t* out,
                     int64_t height, int64_t width, int depth);

void guided_filter_color_cpp(const float* I_rgb, const float* p, float* out,
                             int32_t height, int32_t width, int32_t r, float eps,
                             int32_t num_threads = 0);

void background_reduce_energy_f32_cpp(const float* energy, int32_t frames, int32_t height,
                                      int32_t width, int32_t y_start, int32_t y_stop,
                                      float* peak, float* median, void* indices,
                                      bool indices_u16, int32_t num_threads = 0);

}
