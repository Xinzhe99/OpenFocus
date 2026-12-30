#pragma once

#include "openfocus_ab.hpp"

#include <complex>
#include <cstdint>

namespace openfocus::dtcwt {

// complex64 planes are extracted to raw pointers plus strides before the GIL
// is released; kernels never touch Python objects afterwards. Read-only
// planes are only read, so one kernel-facing mutable type is enough.
struct ComplexPlane {
    std::complex<float>* data = nullptr;
    int64_t s0 = 0, s1 = 0, s2 = 0;
    int64_t rows = 0, cols = 0;

    std::complex<float>& at(int64_t y, int64_t x, int64_t c) const {
        return data[y * s0 + x * s1 + c * s2];
    }
};

void vote_rows(const ArrayView& labels, const ArrayView& output, int64_t start, int64_t stop);

void extract_u8_rows(const ArrayView& src, ArrayView& dst, int64_t h, int64_t w, bool is_luma,
                     int64_t ch, const ArrayView& lut_u8, const ArrayView& lut_r,
                     const ArrayView& lut_g, const ArrayView& lut_b, const ArrayView& lut_gray,
                     int64_t y_start, int64_t y_stop);

bool extract_num_rows(const ArrayView& src, ArrayView& dst, int64_t h, int64_t w, bool is_u16,
                      bool is_luma, int64_t ch);

void colfilter_v5_rows_span(const ArrayView& src, ArrayView& dst, const ArrayView& h5, int64_t r,
                            int64_t y_start, int64_t y_stop, int64_t x_lo, int64_t x_hi,
                            int64_t dst_y0);

void colfilter_v7_rows_span(const ArrayView& src, ArrayView& dst, const ArrayView& h7, int64_t r,
                            int64_t y_start, int64_t y_stop, int64_t x_lo, int64_t x_hi);

void colfilter_v5_v7_strip(const ArrayView& src, ArrayView& lo_dst, ArrayView& hi_dst,
                           const ArrayView& h5, const ArrayView& h7, int64_t r, int64_t c,
                           int64_t y_start, int64_t y_stop);

void colfilter_h5_rows(const ArrayView& src, ArrayView& dst, const ArrayView& h5, int64_t c,
                       int64_t src_y0, int64_t dst_y0, int64_t n_rows);

void colfilter_h_q2c_strip_local(const ArrayView& lo_strip, const ArrayView& hi_strip,
                                 ComplexPlane hp_strip, const ArrayView& h0,
                                 const ArrayView& h1, int64_t n_pairs, int64_t c);

void coldfilt_v_rows_span(const ArrayView& src, ArrayView& dst, const ArrayView& ha,
                          const ArrayView& hb, bool pos_sign, const ArrayView& xe_r,
                          int64_t j_start, int64_t j_stop, int64_t x_lo, int64_t x_hi);

void coldfilt_v_rows(const ArrayView& src, ArrayView& dst, const ArrayView& ha,
                     const ArrayView& hb, bool pos_sign, const ArrayView& xe_r, int64_t j_start,
                     int64_t j_stop, int64_t c);

void coldfilt_h_rows(const ArrayView& src, ArrayView& dst, const ArrayView& ha,
                     const ArrayView& hb, bool pos_sign, const ArrayView& xe_c, int64_t y_start,
                     int64_t y_stop, int64_t groups_c);

void coldfilt_h_q2c_strip(const ArrayView& lo, const ArrayView& hi_strip, ComplexPlane hp_strip,
                          const ArrayView& fa0b, const ArrayView& fa0a, const ArrayView& fa1b,
                          const ArrayView& fa1a, const ArrayView& xe_c, int64_t y_pair_start,
                          int64_t n_pairs, int64_t hp_w);

void sum6_strip(const ArrayView& abs_strip, ArrayView& mag, int64_t y_start);

void max3x3_update_rows(const ArrayView& mag, ArrayView& best_act, ArrayView& best_idx,
                        int64_t frame_idx, bool is_first, int64_t y_start, int64_t y_stop);

void max3x3_update(const ArrayView& mag, ArrayView& best_act, ArrayView& best_idx,
                   int64_t frame_idx, bool is_first);

void highpass_energy_upsample_add_f32(const float* hp_re_im, int32_t lh, int32_t lw,
                                      int32_t orientations, float* acc, int32_t dst_h,
                                      int32_t dst_w, int32_t num_threads = 0);

void depth_norm_index_f32(const int32_t* argmax_map, int64_t count, int32_t n_frames, float* out,
                          int32_t num_threads = 0);

void scan_count_decisions(const ArrayView& decisions, ArrayView& counts_row);

void scatter_hp(const ArrayView& decisions, int64_t frame_idx, ComplexPlane packed,
                ComplexPlane fused_hp);

void acc_weighted_lp(ArrayView& lp, const ArrayView& weight, const ArrayView& src);

void c2q_pair_rows(ComplexPlane hp, ArrayView& quad, int64_t c0, int64_t c1, double scale,
                   int64_t y_start, int64_t y_stop);

void colifilt_v_add(const ArrayView& src0, const ArrayView& src1, ArrayView& dst,
                    const ArrayView& f0b, const ArrayView& f0a, const ArrayView& f1b,
                    const ArrayView& f1a, const ArrayView& xe_r, int64_t r, int64_t c);

void colifilt_h_add_trim(const ArrayView& src0, const ArrayView& src1, ArrayView& dst,
                         const ArrayView& f0b, const ArrayView& f0a, const ArrayView& f1b,
                         const ArrayView& f1a, const ArrayView& xe_c, int64_t r, int64_t c,
                         int64_t off_y, int64_t off_x, int64_t exp_r, int64_t exp_c);

void colfilter_v_add0_rows(const ArrayView& src7, const ArrayView& src5, ArrayView& dst,
                           const ArrayView& g0, const ArrayView& g1, int64_t r, int64_t c,
                           int64_t y_start, int64_t y_stop);

void colfilter_h_add0_rows(const ArrayView& src7, const ArrayView& src5, ArrayView& dst,
                           const ArrayView& g0, const ArrayView& g1, int64_t c, int64_t y_start,
                           int64_t y_stop);

void level0_select_sparse_rows(const ArrayView& src_x, const ArrayView& lo_full, bool has_lo_full,
                               const ArrayView& decisions, int64_t frame_idx, ComplexPlane out_hp,
                               bool is_packed, const ArrayView& h0, const ArrayView& h1,
                               int64_t r, int64_t c, ArrayView& lo_2row, ArrayView& hi_2row,
                               int64_t qy_start, int64_t qy_stop);

void levelk_select_sparse_rows(const ArrayView& lolo, const ArrayView& lo_full, bool has_lo_full,
                               const ArrayView& decisions, int64_t frame_idx, ComplexPlane out_hp,
                               bool is_packed, const ArrayView& fa0b, const ArrayView& fa0a,
                               const ArrayView& fa1b, const ArrayView& fa1a, const ArrayView& xe_r,
                               const ArrayView& xe_c, int64_t c_raw, ArrayView& lo_2row,
                               ArrayView& hi_2row, int64_t qy_start, int64_t qy_stop);

}  // namespace openfocus::dtcwt
