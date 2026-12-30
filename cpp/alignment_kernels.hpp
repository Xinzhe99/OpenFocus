#pragma once

#include "openfocus_ab.hpp"

#include <algorithm>
#include <cstdint>
#include <tuple>
#include <utility>

namespace openfocus {

// Keep the same operation order as the sampler at the four grid corners.
inline bool alignment_grid_overlaps(float x0, float x1, float y0, float y1,
                                    float cx, float cy, float tx, float ty,
                                    float sine, float cosine, float width, float height) {
    const float dx0 = x0 - cx, dx1 = x1 - cx, dy0 = y0 - cy, dy1 = y1 - cy;
    const float ux0 = dx0 * cosine, ux1 = dx1 * cosine;
    const float uy0 = dy0 * sine, uy1 = dy1 * sine;
    const float vx0 = dx0 * sine, vx1 = dx1 * sine;
    const float vy0 = dy0 * cosine, vy1 = dy1 * cosine;
    return std::max(ux0, ux1) + std::max(uy0, uy1) + tx >= 0.0f &&
           std::min(ux0, ux1) + std::min(uy0, uy1) + tx < width &&
           std::max(vy0, vy1) - std::min(vx0, vx1) + ty >= 0.0f &&
           std::min(vy0, vy1) - std::max(vx0, vx1) + ty < height;
}

void of_align_swap_rgb_to_bgr_rows_cpp(
    const ArrayView& src,
    const ArrayView& dst,
    int64_t y_start,
    int64_t y_stop
);

void of_align_swap_bgr_inplace_rows_cpp(
    const ArrayView& arr,
    int64_t y_start,
    int64_t y_stop
);

void of_align_gray16_rows_cpp(
    const ArrayView& image,
    const ArrayView& out,
    int64_t y_start,
    int64_t y_stop
);

void of_align_down_half_rows_cpp(
    const ArrayView& src,
    const ArrayView& out,
    int64_t oy_start,
    int64_t oy_stop
);

void of_align_blur5_cpp(const ArrayView& src, const ArrayView& dst);

void of_align_sample_gradient_cpp(
    const ArrayView& image, const float* u, const float* v, int64_t n, double* out
);

void of_align_fast_downsize_u16_rows_cpp(
    const ArrayView& img,
    const ArrayView& out,
    int64_t oy_start,
    int64_t oy_stop
);

void of_align_warp_int_rows_cpp(
    const ArrayView& image,
    const ArrayView& out,
    float dx,
    float dy,
    int64_t y_start,
    int64_t y_stop,
    bool bgr_rev
);

void of_align_warp_alignment_int_rows_cpp(
    const ArrayView& image,
    const ArrayView& out,
    float tx, float ty, float cx, float cy,
    float p08, float p0c, float p18, float p1c,
    int64_t y_start,
    int64_t y_stop,
    bool bgr_rev
);

void of_align_warp_alignment_float_rows_cpp(
    const ArrayView& image,
    const ArrayView& out,
    float tx, float ty, float cx, float cy,
    float p08, float p0c, float p18, float p1c,
    int64_t y_start,
    int64_t y_stop
);

void of_align_valid_mask_rows_cpp(
    uint8_t* mask,
    int64_t mask_sy,
    int64_t mask_sx,
    int64_t h,
    int64_t w,
    float tx, float ty, float cx, float cy,
    float p08, float p0c, float p18, float p1c,
    int64_t y_start,
    int64_t y_stop
);

std::tuple<float, float, bool> of_align_refine_level_cpp(
    const ArrayView& a,
    const ArrayView& b,
    float c_dx,
    float c_dy,
    double half,
    double step,
    int64_t crop
);

void of_align_score_chunk_u16_slice_cpp(
    const ArrayView& ref,
    const ArrayView& img_b,
    const float* xs, int64_t nxx,
    const float* ys, int64_t nyy,
    const float* p08, const float* p0c, const float* p18, const float* p1c,
    const float* tx, const float* ty, const float* cx, const float* cy,
    const int64_t* idx, int64_t k_start, int64_t k_stop,
    int64_t* ssum, int64_t* ssq, int64_t* cnt
);

void of_align_score_grid_4d_slice_cpp(
    const ArrayView& ref,
    const ArrayView& img_b,
    const float* xs, int64_t nxx,
    const float* ys, int64_t nyy,
    float tx0, float ty0,
    const float* cx_tab, const float* cy_tab,
    const ArrayView& p08_tab, const ArrayView& p18_tab,
    int64_t n0, int64_t n1, int64_t n2, int64_t n3,
    int64_t k_start, int64_t k_stop,
    int64_t* out_best_k, float* out_best_sc, int64_t slot
);

std::pair<int64_t, float> of_align_score_grid_4d_parallel_cpp(
    const ArrayView& ref,
    const ArrayView& img_b,
    const float* xs, int64_t nxx,
    const float* ys, int64_t nyy,
    float tx0, float ty0,
    const float* cx_tab, const float* cy_tab,
    const ArrayView& p08_tab, const ArrayView& p18_tab,
    int64_t n0, int64_t n1, int64_t n2, int64_t n3,
    int64_t k_start, int64_t k_stop, int num_threads
);

bool of_align_perspective_has_rounding_edge_cpp(
    const double* inverse,
    int64_t x0, int64_t x1,
    int64_t y0, int64_t y1,
    double bins,
    double tolerance
);

void of_align_warp_alignment_region_int_rows_cpp(
    const ArrayView& image,
    const ArrayView& out,
    int64_t src_h, int64_t src_w, int64_t src_y0,
    int64_t x_off, int64_t y_off,
    float tx, float ty, float cx, float cy,
    float p08, float p0c, float p18, float p1c,
    int64_t oy_start, int64_t oy_stop,
    bool bgr_rev
);

void of_align_warp_alignment_region_float_rows_cpp(
    const ArrayView& image,
    const ArrayView& out,
    int64_t src_h, int64_t src_w, int64_t src_y0,
    int64_t x_off, int64_t y_off,
    float tx, float ty, float cx, float cy,
    float p08, float p0c, float p18, float p1c,
    int64_t oy_start, int64_t oy_stop
);

void of_align_warp_translation_region_int_rows_cpp(
    const ArrayView& image,
    const ArrayView& out,
    int64_t src_h, int64_t src_w, int64_t src_y0,
    int64_t x_off, int64_t y_off,
    float dx, float dy,
    int64_t oy_start, int64_t oy_stop,
    bool bgr_rev
);

int32_t of_ecc_blur5_norm_f32_cpp(
    const void* src, int64_t src_row_stride_elems, float* dst,
    int32_t height, int32_t width, bool is_u16, int32_t num_threads = 0
);

int32_t of_source_coverage_mask_u8_cpp(
    int32_t y_start, int32_t y_stop, int32_t width,
    double sx, double ox, double sy, double oy,
    const int32_t* step_kinds, const int32_t* step_dims,
    const double* step_params, int32_t n_steps,
    uint8_t* out_mask, int32_t num_threads = 0
);

}
