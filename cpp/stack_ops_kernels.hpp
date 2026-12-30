#pragma once
#include <cstdint>
namespace openfocus {
int32_t of_stack_review_diff(const void*, const void*, int64_t, int32_t, int32_t, double, double*);
int32_t of_exposure_normalize_gain(const void*, void*, int32_t, int32_t, int32_t, int32_t, int32_t, float, float, float, float, float, float, bool, int32_t = 0);
/**
 * Normalize a 2-D/3-D image to a C-contiguous float32 frame with element
 * strides. Source strides are in source elements and may be non-contiguous or
 * negative. src_kind: 0 = uint8, 1 = uint16, 2 = float32, 3 = float64.
 * pre_scale is applied after the float32 cast (uint16 uses 255/65535).
 */
int32_t of_normalize_f32_rows(
    const void* src, int64_t stride_row_elems, int64_t stride_col_elems, int64_t stride_ch_elems,
    void* dst, int32_t height, int32_t width, int32_t channels,
    int32_t src_kind, float pre_scale, int32_t row_start = 0, int32_t row_stop = -1,
    int32_t num_threads = 0);
int32_t of_retouch_apply_dab_gain(
    void* target, int64_t dst_row_stride_elems, const void* src, int64_t src_row_stride_elems,
    const float* blend, int64_t blend_stride, int32_t height, int32_t width,
    int32_t dst_ch, int32_t src_ch, int32_t dst_kind, int32_t src_kind,
    float src_scale, float gain, int32_t num_threads = 0);
int32_t of_b_settle_switches_f32(
    const uint16_t* gray_u16, int32_t count, int32_t grid_h, int32_t grid_w,
    const float* picks, float scale, float low, float high,
    float* out_f32, int32_t num_threads = 0);
int32_t of_b_settle_shared_photo_f16(
    const uint16_t* med_f16_bits, int32_t count, int32_t box_h, int32_t box_w,
    int32_t full_h, int32_t full_w, int32_t y0, int32_t x0,
    const float* present, const uint8_t* active, const float* best,
    float faint, float near_f, float stay, float* out_costs, int32_t num_threads = 0);
}
