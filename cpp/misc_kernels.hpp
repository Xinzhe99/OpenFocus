#pragma once

#include <cstdint>

#include "openfocus_ab.hpp"

namespace openfocus::misc {

// DCT block-variance kernels. `src` is uint8 (2-D gray or 3-D BGR when `bgr`);
// `out_var` is float32. Rows and columns past orig_h/orig_w replicate the last
// in-bounds sample, matching the Numba kernels bit for bit.
void block_variance_u8_band(const ArrayView& src, int64_t orig_h, int64_t orig_w,
                            int64_t block_size, const ArrayView& out_var,
                            int64_t by_start, int64_t by_stop, bool bgr);
void block_variance_f32(const ArrayView& gray, int64_t orig_h, int64_t orig_w,
                        int64_t block_size, const ArrayView& out_var);

// StackMFF RGB packing and luma. Pack sources are uint8/uint16 RGB pixels
// (channel 0 = R); destinations are float32 (optionally gain-clamped) or a
// plain uint8 BGR swap. Luma destinations are float32 planes.
void smf_pack_rgb_window(const ArrayView& src, int64_t y0, int64_t x0, int64_t h, int64_t w,
                         const ArrayView& dst, double gain, bool is_u16, bool to_f32);
void smf_pack_rgb_indexed(const ArrayView& src, const ArrayView& rows, const ArrayView& cols,
                          const ArrayView& dst, double gain, bool is_u16, bool to_f32);
void smf_rgb_u8_to_luma_window(const ArrayView& src, int64_t y0, int64_t x0, int64_t h, int64_t w,
                               const ArrayView& dst);
void smf_rgb_u8_to_luma_indexed(const ArrayView& src, const ArrayView& rows, const ArrayView& cols,
                                const ArrayView& dst);
void smf_u8_to_luma_rows(const ArrayView& src, const ArrayView& dst,
                         int64_t y_start, int64_t y_stop, bool rgb);
void smf_pack_rows_f32(const ArrayView& src, int64_t y_start, int64_t y_stop,
                       const ArrayView& dst, bool rgb, bool is_u16);

// Image pipeline utilities. Sum kernels return the float64 band total of
// float32-normalized samples; LUT kernels map uint8/uint16 samples through a
// same-width lookup table; the display kernel narrows reversed u16 BGR to u8.
double sum_u16_2d_norm_f64(const ArrayView& arr, int64_t start, int64_t stop);
double sum_u16_3ch_norm_f64(const ArrayView& arr, int64_t start, int64_t stop);
void apply_lut_bgr_rev_rows(const ArrayView& src, const ArrayView& lut, const ArrayView& dst,
                            int64_t start, int64_t stop);
void apply_lut_exchange_red_blue_rows(const ArrayView& image, const ArrayView& lut,
                                      int64_t start, int64_t stop);
void apply_lut_bgra_rows(const ArrayView& src, const ArrayView& lut, const ArrayView& dst,
                         int64_t start, int64_t stop);
void u16_bgr_rev_to_display_u8(const ArrayView& src, const ArrayView& dst,
                               int64_t start, int64_t stop);

}  // namespace openfocus::misc