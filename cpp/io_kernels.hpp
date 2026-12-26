#pragma once

#include "openfocus_ab.hpp"

#include <cstdint>
#include <utility>
#include <vector>

namespace openfocus::io {

void tiff_postprocess_inplace(const ArrayView& arr, bool byteswap,
                              bool unpredict_hdiff, bool swap_rb, int num_threads);

int64_t packbits_decode(const ArrayView& src, const ArrayView& dst);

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

void xtrans_luma_half(
    const ArrayView& vis, const ArrayView& colors_6x6,
    double blk_r, double blk_g, double blk_b,
    double white_val, double wb_r, double wb_g, double wb_b, double exp_shift,
    const ArrayView& srgb_lut, const ArrayView& out, int num_threads);

}  // namespace openfocus::io
