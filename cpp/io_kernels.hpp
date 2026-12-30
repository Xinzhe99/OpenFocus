#pragma once

#include "openfocus_ab.hpp"

#include <cstdint>
#include <utility>
#include <vector>

namespace openfocus::io {

void tiff_postprocess_inplace(const ArrayView& arr, bool byteswap,
                              bool unpredict_hdiff, bool swap_rb, int num_threads);

int64_t packbits_decode(const ArrayView& src, const ArrayView& dst);

int32_t png_scanline_opaque(const ArrayView& buf, int64_t offset, int64_t row_bytes,
                            int64_t row_idx, int64_t bpp, int64_t sample_bytes);

// PSD fallback contribution winner score: BGR absdiff channels are averaged in
// float32, then the capped absolute Laplacian is weighted by 0.05.
void psd_score_rows(const ArrayView& src, const ArrayView& reference,
                    const ArrayView& lap, const ArrayView& out);
void psd_winner_update(const ArrayView& score, const ArrayView& best,
                       const ArrayView& winner, int64_t frame_index);
void psd_build_layer_mask(const ArrayView& winner_map, int32_t layer_idx,
                          int32_t ox, int32_t oy, const ArrayView& out_mask,
                          int num_threads = 0);

std::vector<std::uint8_t> packbits_encode(const ArrayView& src);

std::pair<std::vector<std::uint8_t>, std::vector<std::uint8_t>> packbits_encode_rows(
    const ArrayView& src,
    int32_t count_bytes
);

void bayer_luma_half(
    const ArrayView& vis,
    int rr, int rc, int g0r, int g0c, int g1r, int g1c, int br, int bc,
    double blk_r, double blk_g0, double blk_g1, double blk_b,
    double white_val, double wb_r, double wb_b, double exp_shift,
    const ArrayView& srgb_lut, const ArrayView& out, int num_threads);

void bayer_bgr_half(
    const ArrayView& vis,
    int rr, int rc, int g0r, int g0c, int g1r, int g1c, int br, int bc,
    double blk_r, double blk_g0, double blk_g1, double blk_b,
    double white_val, double wb_r, double wb_b, double exp_shift,
    const ArrayView& srgb_lut, const ArrayView& out, int num_threads);

void mono_luma_full(
    const ArrayView& vis, double black_val, double white_val, double exp_shift,
    const ArrayView& srgb_lut, const ArrayView& out, int num_threads);

void xtrans_luma_half(
    const ArrayView& vis, const ArrayView& colors_6x6,
    double blk_r, double blk_g, double blk_b,
    double white_val, double wb_r, double wb_g, double wb_b, double exp_shift,
    const ArrayView& srgb_lut, const ArrayView& out, int num_threads);

}  // namespace openfocus::io
