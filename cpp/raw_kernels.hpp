#pragma once

#include "openfocus_ab.hpp"

#include <cstdint>

namespace openfocus {

void of_develop_linear_u16_cpp(
    const ArrayView& src,
    const ArrayView& dst,
    const float* scale_rgb,
    const float* matrix_rgb,
    int64_t y_start,
    int64_t y_stop,
    bool src_is_bgr,
    bool dst_is_bgr,
    int num_threads
);

void of_lut_swap_bgr_u16_cpp(
    const ArrayView& src,
    const ArrayView& dst,
    const uint16_t* lut,
    int64_t y_start,
    int64_t y_stop,
    int num_threads
);

void of_raw_bayer_luma_full_prepare(
    const ArrayView& vis,
    const ArrayView& chroma_half,
    const ArrayView& g_full,
    const ArrayView& lut_g0,
    const ArrayView& lut_g1,
    int rr, int rc, int g0r, int g0c, int g1r, int g1c, int br, int bc,
    double blk_r, double blk_g0, double blk_g1, double blk_b,
    double white_val, double wb_r, double wb_b, double exp_shift,
    int num_threads
);

void of_raw_bayer_luma_full_apply(
    const ArrayView& g_full,
    const ArrayView& chroma_full,
    const ArrayView& srgb_lut,
    const ArrayView& out,
    int num_threads
);

void of_raw_undo_linear_balance_u16_cpp(
    const uint16_t* src,
    uint16_t* dst,
    int32_t height,
    int32_t width,
    float inv_r,
    float inv_g,
    float inv_b,
    float off_r,
    float off_g,
    float off_b,
    bool swap_rb,
    int32_t num_threads = 0
);

int32_t of_dng_apply_gain_strip_u16_cpp(
    uint16_t* strip_bgr,
    int32_t strip_h,
    int32_t width,
    int32_t channel_index,
    bool is_multiply,
    const double* row_axis,
    const double* col_axis,
    bool swap_coords,
    const float* gains_flat,
    const int32_t* gm_offsets,
    const int32_t* gm_dims,
    const double* gm_params,
    int32_t n_maps,
    int32_t num_threads = 0
);

}
