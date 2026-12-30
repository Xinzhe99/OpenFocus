#pragma once

#include <cstdint>

namespace openfocus {

struct ArrayView {
    void* data = nullptr;
    int64_t shape[3]{1, 1, 1};
    int64_t stride[3]{0, 0, 1};
    int ndim = 2;
    int itemsize = 1;
    bool is_signed = false;
    bool is_float = false;
};

inline bool byte_ranges_overlap(const void* lhs, uint64_t lhs_bytes,
                                const void* rhs, uint64_t rhs_bytes) {
    if (lhs_bytes == 0 || rhs_bytes == 0) {
        return false;
    }
    const auto left = reinterpret_cast<uintptr_t>(lhs);
    const auto right = reinterpret_cast<uintptr_t>(rhs);
    return left <= right ? right - left < lhs_bytes : left - right < rhs_bytes;
}

// True when rows [a_start, a_stop) of `a` and rows [b_start, b_stop) of `b`
// share any byte. A row covers `a_elems` / `b_elems` adjacent elements from
// its first one: the count a kernel touches, which a view's own shape does
// not always state.
inline bool packed_rows_overlap(const ArrayView& a, int64_t a_start, int64_t a_stop, int64_t a_elems,
                                const ArrayView& b, int64_t b_start, int64_t b_stop, int64_t b_elems) {
    if (a_start >= a_stop || b_start >= b_stop || a_elems <= 0 || b_elems <= 0) {
        return false;
    }
    const auto low_address = [](const ArrayView& v, int64_t start, int64_t stop) {
        const int64_t y = v.stride[0] < 0 ? stop - 1 : start;
        return static_cast<const uint8_t*>(v.data) + y * v.stride[0] * v.itemsize;
    };
    const auto extent = [](const ArrayView& v, int64_t start, int64_t stop, int64_t elems) {
        const int64_t sy = v.stride[0] < 0 ? -v.stride[0] : v.stride[0];
        return static_cast<uint64_t>(((stop - start - 1) * sy + elems) * v.itemsize);
    };
    return byte_ranges_overlap(low_address(a, a_start, a_stop), extent(a, a_start, a_stop, a_elems),
                               low_address(b, b_start, b_stop), extent(b, b_start, b_stop, b_elems));
}

void of_gray_rows_cpp(const ArrayView& image, const ArrayView& output,
                      int64_t start, int64_t stop, int64_t scale, bool depth_color);

void of_down2_rows_cpp(const ArrayView& image, const ArrayView& output,
                       int64_t start, int64_t stop, int64_t scale);

void of_burt_laplacian_rows_cpp(const ArrayView& gray, const ArrayView& reduced,
                                const ArrayView& output, int64_t start, int64_t stop);

int of_select_rows_a_cpp(
    const ArrayView& image,
    const ArrayView& gray,
    const ArrayView& half_gray,
    const ArrayView& laplacians,
    int levels,
    const ArrayView& best,
    const ArrayView& output,
    int64_t start,
    int64_t stop,
    int64_t scale,
    bool first,
    const ArrayView& background
);

void of_blend_low_response_rows_cpp(
    const ArrayView& output,
    const ArrayView& best,
    const ArrayView& background,
    int64_t start,
    int64_t stop
);

void of_depth_axis_iir_cpp(
    const uint16_t* src,
    int64_t src_sy,
    const uint16_t* guide,
    int64_t guide_sy,
    uint16_t* out,
    int64_t out_sy,
    int64_t h,
    int64_t w,
    uint32_t q,
    uint32_t t,
    uint32_t tm,
    uint32_t tl,
    int64_t count,
    int axis,
    int num_threads
);

void of_activity_rows_cpp(const uint16_t* gray, int64_t g_sy,
                          const uint16_t* fine, int64_t f_sy,
                          uint16_t* out, int64_t o_sy,
                          int64_t w, int64_t start, int64_t stop);

void of_detail_rows_cpp(const uint16_t* gray, int64_t g_sy, int64_t gh, int64_t gw,
                        uint16_t* out, int64_t o_sy, int64_t oh, int64_t ow,
                        int64_t row_offset);

void of_smooth_detail_rows_cpp(const ArrayView& detail, const ArrayView& output,
                               int64_t start, int64_t stop);

void of_initialize_detail_rows_cpp(uint16_t* second, int64_t s_sy,
                                   uint16_t* winner, int64_t w_sy,
                                   int64_t w, int64_t start, int64_t stop);

void of_select_detail_rows_cpp(const uint16_t* activity, int64_t a_sy,
                               uint16_t* best, int64_t b_sy,
                               uint16_t* second, int64_t s_sy,
                               uint16_t* winner, int64_t w_sy,
                               int64_t w, uint16_t code, int64_t start, int64_t stop);

void of_detail_confidence_rows_cpp(const uint16_t* coarse, int64_t c_sy,
                                   const uint16_t* best, int64_t b_sy,
                                   uint16_t* second, int64_t s_sy,
                                   int64_t w, int64_t start, int64_t stop);

void of_apply_detail_rows_cpp(uint16_t* depth, int64_t d_sy,
                              const uint16_t* mask, int64_t m_sy,
                              const uint16_t* winner, int64_t w_sy,
                              int64_t w, int64_t start, int64_t stop);

void of_initialize_activity_rows_cpp(const uint16_t* activity, int64_t a_sy,
                                     uint16_t* depth, int64_t d_sy,
                                     uint16_t* votes, int64_t v_sy,
                                     int64_t w, int64_t reciprocal,
                                     int64_t start, int64_t stop);

void of_select_activity_rows_cpp(const uint16_t* activity, int64_t a_sy,
                                 uint16_t* best, int64_t b_sy,
                                 uint16_t* depth, int64_t d_sy,
                                 uint16_t* votes, int64_t v_sy,
                                 int64_t w, uint16_t code, int64_t reciprocal,
                                 int64_t start, int64_t stop);

void of_confidence_hist_rows_cpp(uint16_t* best, int64_t b_sy,
                                  const uint16_t* votes, int64_t v_sy,
                                  int64_t* hist, int64_t w,
                                  int64_t start, int64_t stop);

void of_guide_rows_cpp(uint16_t* best, int64_t b_sy, const float* lut,
                       int64_t w, int64_t start, int64_t stop);

void of_snap_rows_cpp(uint16_t* depth, int64_t d_sy, const int32_t* lut,
                      int64_t w, int64_t step, int64_t start, int64_t stop);

void of_resample_rows_u16_cpp(
    const uint16_t* src, int64_t s_sy, int64_t sw,
    uint16_t* out, int64_t o_sy, int64_t ow,
    const int32_t* v_idx, int64_t vi_sy, int64_t v_taps,
    const float* v_w, int64_t vw_sy,
    const int32_t* v_cnt,
    const int32_t* h_idx, int64_t hi_sy, int64_t h_taps,
    const float* h_w, int64_t hw_sy,
    const int32_t* h_cnt,
    int64_t start, int64_t stop
);

void of_merge_rows_cpp(
    const ArrayView& accumulator,
    const ArrayView& image,
    const uint16_t* depth, int64_t d_sy,
    int64_t index, int64_t step,
    int64_t start, int64_t stop,
    int64_t scale, bool first, bool reverse
);

void of_active_source_rows_cpp(
    const uint16_t* depth, int64_t d_sy, int64_t w,
    int64_t step, uint8_t* active, int64_t active_len,
    int64_t start, int64_t stop
);

void of_output_u16_to_u8_rows_cpp(
    const ArrayView& code, const ArrayView& output,
    int64_t start, int64_t stop, bool e37
);

void of_output_u16_to_f32_rows_cpp(
    const ArrayView& code, const ArrayView& output,
    int64_t start, int64_t stop, float factor
);

void of_a_process_frame_cpp(
    const ArrayView& image,
    const ArrayView& half_gray,
    const ArrayView& laplacians,
    int32_t* coarse_scratch,
    int levels,
    int last_weight,
    const ArrayView& best,
    const ArrayView& output,
    const ArrayView& background,
    int32_t* band_state,
    int64_t n_slots,
    int64_t band,
    int64_t scale,
    bool first,
    int num_threads
);

void of_a_blend_background_parallel_cpp(
    const ArrayView& output,
    const ArrayView& best,
    const ArrayView& background,
    const int32_t* band_state,
    int64_t n_slots,
    int64_t band,
    int num_threads
);

void of_output_codes_parallel_cpp(
    const ArrayView& code,
    const ArrayView& output,
    bool is_u8,
    bool e37,
    float factor,
    int num_threads
);

void of_b_prepare_half_and_detail_cpp(
    const ArrayView& source,
    uint16_t* half_out, int64_t ho_sy, int64_t hh, int64_t hw,
    uint16_t* detail_out, int64_t do_sy,
    const int32_t* v_idx, int64_t vi_sy, int64_t v_taps,
    const float* v_w, int64_t vw_sy,
    const int32_t* v_cnt,
    const int32_t* h_idx, int64_t hi_sy, int64_t h_taps,
    const float* h_w, int64_t hw_sy,
    const int32_t* h_cnt,
    int64_t scale,
    int num_threads
);

void of_b_activity_and_select_cpp(
    const uint16_t* half_gray, int64_t hg_sy,
    uint16_t* work_buf, int64_t wb_sy,
    const uint16_t* detail_plane, int64_t dp_sy,
    uint16_t* best, int64_t b_sy,
    uint16_t* depth, int64_t d_sy,
    uint16_t* votes, int64_t v_sy,
    uint16_t* detail_best, int64_t db_sy,
    uint16_t* detail_second, int64_t ds_sy,
    uint16_t* detail_winner, int64_t dw_sy,
    int64_t hh, int64_t hw,
    uint32_t q_fine, uint32_t t_fine, int64_t r_fine,
    uint32_t q_coarse, uint32_t t_coarse, int64_t r_coarse,
    uint16_t code, int64_t reciprocal,
    bool first, bool preserve_detail,
    int num_threads
);

void of_depth_post_confidence_and_hist_cpp(
    uint16_t* best, int64_t b_sy,
    const uint16_t* votes, int64_t v_sy,
    const uint16_t* detail_best, int64_t db_sy,
    uint16_t* detail_second, int64_t ds_sy,
    int64_t* hist_out,
    int64_t hh, int64_t hw,
    int num_threads
);

int32_t of_b_bg_measure_plane_cpp(
    const void* plane,
    bool is_u16,
    const float* look_lut65536,
    int32_t plane_h,
    int32_t plane_w,
    int32_t plane_stride,
    int32_t grid_h,
    int32_t grid_w,
    int32_t reduce,
    int32_t cell,
    float scale,
    float sigma_fine,
    float sigma_med,
    float* out_fine_f32,
    float* out_med_f32,
    uint16_t* out_gray_u16,
    int32_t num_threads
);

int32_t of_b_bg_apply_codes_u16_cpp(
    uint16_t* codes,
    int32_t height,
    int32_t width,
    const float* weight,
    const float* pick,
    int32_t grid_h,
    int32_t grid_w,
    int32_t cov_h,
    int32_t cov_w,
    float step,
    float limit,
    float min_alpha,
    int32_t num_threads = 0
);

void of_b_bg_close_dips_f32_cpp(
    const float* depth,
    int32_t height,
    int32_t width,
    int32_t count,
    int32_t area,
    float* out
);

void of_b_bg_median_sq_f16_cpp(
    const uint16_t* stack_f16_bits,
    int32_t count,
    int32_t rows,
    int32_t cols,
    float* out_f32,
    int32_t num_threads = 0
);

void of_depth_guide_parallel_cpp(
    uint16_t* best, int64_t b_sy,
    const float* lut,
    int64_t hh, int64_t hw,
    int num_threads
);

void of_depth_snap_and_detail_parallel_cpp(
    uint16_t* depth, int64_t d_sy,
    const int32_t* snap_lut, int64_t step,
    const uint16_t* detail_second, int64_t ds_sy,
    const uint16_t* detail_winner, int64_t dw_sy,
    int64_t hh, int64_t hw,
    int num_threads
);

void of_resample_u16_parallel_cpp(
    const uint16_t* src, int64_t s_sy, int64_t sw,
    uint16_t* out, int64_t o_sy, int64_t oh, int64_t ow,
    const int32_t* v_idx, int64_t vi_sy, int64_t v_taps,
    const float* v_w, int64_t vw_sy,
    const int32_t* v_cnt,
    const int32_t* h_idx, int64_t hi_sy, int64_t h_taps,
    const float* h_w, int64_t hw_sy,
    const int32_t* h_cnt,
    int num_threads
);

void of_b_active_sources_parallel_cpp(
    const uint16_t* depth, int64_t d_sy,
    int64_t h, int64_t w,
    int64_t step,
    uint8_t* active, int64_t count,
    uint8_t* tiles, int64_t tile_size,
    int num_threads
);

// Per-frame merge row spans [row_min, row_max). Frame 0 always covers [0, h)
// because it initializes the accumulator; for k >= 1 the span covers every row
// holding a pixel whose code floor-divided by `step` equals k or k - 1, the
// only codes whose per-pixel merge test in of_merge_rows_cpp can write frame k.
// Rows outside a span are provably no-ops for that frame.
void of_b_active_row_spans_cpp(
    const uint16_t* depth, int64_t d_sy,
    int64_t h, int64_t w,
    int64_t step,
    int64_t* row_min, int64_t* row_max, int64_t count,
    int num_threads
);

void of_b_merge_frame_parallel_cpp(
    const ArrayView& accumulator,
    const ArrayView& image,
    const uint16_t* depth, int64_t d_sy,
    int64_t index, int64_t step,
    int64_t scale, bool first,
    const uint8_t* frame_tiles, int64_t n_tile_cols, int64_t tile_size,
    int num_threads
);

}
