#pragma once

#include "openfocus_ab.hpp"

#include <cstdint>

namespace openfocus::gff {

void sum_to_f32_rows(const ArrayView& raw, const ArrayView& lut, int64_t mode,
                     const ArrayView& out, int64_t y0, int64_t y1);

void prep_bgr_roi_rows(const ArrayView& raw, const ArrayView& lut, int64_t mode,
                       const ArrayView& out, int64_t roi_y0, int64_t roi_x0,
                       int64_t ry0, int64_t ry1);

void argmax_update_rows(const ArrayView& sal, const ArrayView& best, const ArrayView& idx,
                        int64_t k, int64_t start, int64_t stop);

void box3_exact_region_roi_rows(const ArrayView& img_roi, int64_t full_h, int64_t full_w,
                                int64_t roi_y0, int64_t roi_x0, int64_t rad, int64_t y0,
                                int64_t x0, int64_t rw, const ArrayView& out,
                                int64_t ry_start, int64_t ry_stop);

void gf_stage1_roi_rows(const ArrayView& gray_roi, const ArrayView& idx, int64_t frame_k,
                        int64_t rad, double eps, int64_t full_h, int64_t full_w, int64_t roi_y0,
                        int64_t roi_x0, int64_t ay0, int64_t ax0, int64_t aw,
                        const ArrayView& a_buf, const ArrayView& b_buf,
                        int64_t ry_start, int64_t ry_stop);

void gf_stage2_roi_rows(const ArrayView& gray_roi, const ArrayView& a_buf, const ArrayView& b_buf,
                        int64_t rad, int64_t full_h, int64_t full_w, int64_t roi_y0,
                        int64_t roi_x0, int64_t ay0, int64_t ay1, int64_t ax0, int64_t ax1,
                        int64_t qy0, int64_t qx0, int64_t qw, const ArrayView& q_out,
                        int64_t ry_start, int64_t ry_stop);

void accumulate_frame_region_roi_rows(const ArrayView& bgr_roi, int64_t roi_y0, int64_t roi_x0,
                                      const ArrayView& base_patch, int64_t base_y0,
                                      int64_t base_x0, const ArrayView& wb, int64_t by0,
                                      int64_t by1, int64_t bx0, int64_t bx1, const ArrayView& wd,
                                      int64_t dy0, int64_t dy1, int64_t dx0, int64_t dx1,
                                      const ArrayView& bn, const ArrayView& bd,
                                      const ArrayView& dn, const ArrayView& dd,
                                      int64_t y_start, int64_t y_stop);

void reconstruct_rows(const ArrayView& bn, const ArrayView& bd, const ArrayView& dn,
                      const ArrayView& dd, const ArrayView& out, int64_t start,
                      int64_t stop);

}  // namespace openfocus::gff