#pragma once

#include <cstdint>

#include "openfocus_ab.hpp"

namespace openfocus::misc {

// DCT block-variance kernels. `src` is uint8 (2-D gray or 3-D BGR when `bgr`);
// `out_var` is float32. Rows and columns past orig_h/orig_w replicate the last
// in-bounds sample for bit-exact parity.
void block_variance_u8_band(const ArrayView& src, int64_t orig_h, int64_t orig_w,
                            int64_t block_size, const ArrayView& out_var,
                            int64_t by_start, int64_t by_stop, bool bgr);
void block_variance_f32(const ArrayView& gray, int64_t orig_h, int64_t orig_w,
                        int64_t block_size, const ArrayView& out_var);

// DCT argmax reduction, median, and selected-block copy. argmax_update_blocks
// keeps each block's strict `>` running maximum of var_map across frames;
// median_filter_i32_band is the edge-replicated int32 median over rows
// [y_start, y_stop); copy_selected_blocks copies every block of a
// uint8/uint16/float32 frame whose final_idx entry equals frame_idx into a
// uint8/float32 mosaic (uint16 sources scale by 255/65535 when `is_u16`).
void dct_argmax_update_blocks(const ArrayView& var_map, const ArrayView& max_var,
                              const ArrayView& best_idx, int64_t frame_idx);
void dct_median_filter_i32_band(const ArrayView& src, const ArrayView& dst, int64_t ksize,
                                int64_t y_start, int64_t y_stop);
void dct_copy_selected_blocks(const ArrayView& src, const ArrayView& final_idx,
                              const ArrayView& dst, int64_t orig_h, int64_t orig_w,
                              int64_t block_size, int64_t frame_idx, bool is_u16);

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

// StackMFF V2 reconstruction. v2_weighted_sum_layers reduces float32
// (n_layers, total) probabilities to the ordered float32 weighted layer sum
// in 1024-element blocks; v2_scatter_strip copies the pixels whose int32 or
// int64 index equals `layer` from a uint8/uint16/float32 3-channel source
// (channel 0 = R when `is_rgb`) into a uint8 or float32 strip, scaling
// uint16 by float(255/65535) and clamping to [0, clamp_max] with `gain`
// when gain != 1.0.
void v2_weighted_sum_layers(const ArrayView& probs, int64_t p_start, int64_t p_stop,
                            const ArrayView& out);
void v2_scatter_strip(const ArrayView& src, const ArrayView& idx, int64_t layer,
                      const ArrayView& out, bool is_rgb, double gain, double clamp_max);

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
// Matched exposure strips: uint8/uint16 apply the normalized 0..255 exposure
// gain order with channel LUTs and nearest-even rounding; float32 applies a
// scalar gain and clamps to 0..255 while preserving a fourth alpha channel.
void exposure_matched_rows(const ArrayView& src, const ArrayView& dst,
                           int64_t start, int64_t stop, float g0, float g1, float g2);
void u16_bgr_rev_to_display_u8(const ArrayView& src, const ArrayView& dst,
                               int64_t start, int64_t stop);

// Generic 2-D edge-replicated (mode="nearest") median filter supporting
// uint8, uint16, int32, int64, float32, and float64, plus separable 3x3
// reflect-mode maximum filter for float32/float64.
void median_filter_2d_nearest(const ArrayView& src, const ArrayView& dst, int64_t ksize,
                              int num_threads);
void maximum_filter_3x3_reflect(const ArrayView& src, const ArrayView& dst, int num_threads);

// Generic 2-D convolution matching utils/ndimage.py::convolve_2d (flipped
// kernel, double accumulation, nearest/reflect/mirror/constant borders).
int32_t of_convolve_2d_cpp(const void* src, void* dst, int32_t height, int32_t width,
                           int32_t elem_kind, const double* kernel, int32_t kh, int32_t kw,
                           int32_t border_mode, int32_t num_threads = 0);

// Compute a defocus- and exposure-invariant stack motion score in [0, 100] from
// K contiguous grayscale uint8 thumbnails of shape (count, height, width).
float stack_motion_score(const uint8_t* frames, int32_t count, int32_t height, int32_t width);

// Paige-Saunders LSQR for a float64 COO sparse matrix, matching
// utils/sparse_solvers.py::lsqr with zero allocations inside the iteration loop.
struct LsqrResult {
    int32_t istop;
    int32_t itn;
    double r1norm;
    double rnorm;
    double anorm;
    double acond;
    double arnorm;
    double xnorm;
};

LsqrResult of_sparse_lsqr_f64_cpp(const int64_t* rows, const int64_t* cols, const double* data,
                                  int64_t nnz, int64_t m, int64_t n, const double* b,
                                  double damp, double atol, double btol, double conlim,
                                  int32_t iter_lim, double* x_out);

}  // namespace openfocus::misc