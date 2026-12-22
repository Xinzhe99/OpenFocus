#pragma once

#include "openfocus_ab.hpp"

#include <cstdint>

namespace openfocus::gfg {

void extract_channel_rows(const ArrayView& raw, int64_t ch, const ArrayView& lut, int64_t mode,
                          const ArrayView& out, int64_t y0, int64_t y1);

double scharr_focus_score_rows(const ArrayView& gray, int64_t y0, int64_t y1);

double scharr_focus_score_exact(const ArrayView& gray);

void gfg_gradient_exact(const ArrayView& gray, double threshold, const ArrayView& out);

void gfg_focus_ia_rows(const ArrayView& gray, int64_t mean_ksize, double threshold,
                       const ArrayView& ia, int64_t y0, int64_t y1);

void gfg_focus_ia_area4_rows(const ArrayView& gray, int64_t mean_ksize, double threshold,
                             const ArrayView& i_sub, const ArrayView& p_sub,
                             int64_t ys0, int64_t ys1);

void area4_channel_and_mask_roi(const ArrayView& raw, const ArrayView& lut, int64_t mode,
                                int64_t ch, const ArrayView& idm_map, int64_t frame_i,
                                int64_t sy0, int64_t sx0, int64_t sh, int64_t sw,
                                const ArrayView& i_sub, const ArrayView& p_sub,
                                int64_t ry0, int64_t ry1);

void fgf_coeffs_exact_roi(const ArrayView& i_sub, const ArrayView& p_sub,
                          int64_t full_hs, int64_t full_ws, int64_t sub_y0, int64_t sub_x0,
                          int64_t ay0, int64_t ay1, int64_t ax0, int64_t ax1,
                          int64_t my0, int64_t my1, int64_t mx0, int64_t mx1,
                          double r_sub, double eps, const ArrayView& mean_a,
                          const ArrayView& mean_b);

void fgf_apply_q(const ArrayView& mean_a, const ArrayView& i_img, const ArrayView& mean_b,
                 const ArrayView& out);

void fgf_upsample4_sobel_decision_rows(const ArrayView& mean_a_sub, const ArrayView& mean_b_sub,
                                       const ArrayView& gray, const ArrayView& val,
                                       const ArrayView& sob_best, const ArrayView& idx,
                                       int64_t frame_i, double tie_eps, bool first_valid,
                                       int64_t y_start, int64_t y_stop);

void gfg_sobel_decision_rows(const ArrayView& afm, const ArrayView& val, const ArrayView& sob_best,
                             const ArrayView& idx, int64_t frame_i, double tie_eps,
                             bool first_valid, int64_t y0, int64_t y1);

void sobel_abs_sum(const ArrayView& gx, const ArrayView& gy, const ArrayView& out);

void active_bboxes_i32_rows(const ArrayView& idx, int64_t num_imgs, int64_t y0, int64_t y1,
                            const ArrayView& wins, const ArrayView& ymin, const ArrayView& ymax,
                            const ArrayView& xmin, const ArrayView& xmax);

void upsample4_accum_roi_rows(const ArrayView& raw, const ArrayView& lut, int64_t mode,
                              int64_t ch, const ArrayView& mean_a, const ArrayView& mean_b,
                              int64_t hs, int64_t ws, int64_t my0, int64_t my1,
                              int64_t mx0, int64_t mx1, int64_t out_x0, int64_t out_x1,
                              const ArrayView& acc, const ArrayView& sum_w,
                              int64_t y_start, int64_t y_stop);

void accumulate_gfg(const ArrayView& raw, const ArrayView& lut, int64_t mode,
                    const ArrayView& weight, const ArrayView& acc, const ArrayView& sum_w);

bool normalize_gfg_rows(const ArrayView& acc, const ArrayView& sum_w, int64_t start,
                        int64_t stop);

void fill_zero_weight_rows(const ArrayView& raw, const ArrayView& lut, int64_t mode,
                           const ArrayView& idm_map, const ArrayView& sum_w, int64_t frame_i,
                           const ArrayView& acc, int64_t start, int64_t stop);

void quantize_gfg_rows(const ArrayView& acc, const ArrayView& out, int64_t start, int64_t stop);

}  // namespace openfocus::gfg
