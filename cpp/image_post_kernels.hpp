#pragma once

#include <cstdint>

namespace openfocus {

enum ImagePostElemKind : int32_t {
    IMAGE_POST_U8 = 0,
    IMAGE_POST_U16 = 1,
    IMAGE_POST_F32 = 2,
};

/**
 * Divide a flat-field float32 gain map out of a contiguous image buffer,
 * matching utils/dust_map.py::apply_flat_field without intermediate full-frame
 * float32 allocations.
 *
 * - elem_kind: 0 = uint8, 1 = uint16, 2 = float32.
 * - src_ch in {1, 3, 4}; gain_ch in {1, 3, 4} (src_ch == 3 requires gain_ch in {1, 3}).
 * - If src_ch == 1 and gain_ch > 1, per-pixel gain is the arithmetic mean across gain_ch.
 * - If src_ch == 4, BGR channels 0..2 are divided and alpha channel 3 is copied verbatim.
 *
 * Returns 0 on success, negative error code on invalid arguments.
 */
int32_t of_apply_flat_field(
    const void* src,
    void* dst,
    const float* gain,
    int32_t height,
    int32_t width,
    int32_t src_ch,
    int32_t gain_ch,
    int32_t elem_kind,
    float float_max_clamp,
    int32_t num_threads = 0
);

/**
 * Map a contiguous 2-D float32 [0, 1] index image to a contiguous uint8 BGR
 * pseudo-color image using a 256x3 uint8 BGR LUT, matching utils/colormap.py::colorize.
 *
 * Non-finite pixels receive (96, 96, 96).
 *
 * Returns 0 on success, negative error code on invalid arguments.
 */
int32_t of_colormap_colorize(
    const float* index01,
    const uint8_t* lut_bgr,
    uint8_t* out_bgr,
    int32_t height,
    int32_t width,
    bool invert,
    float gamma,
    int32_t num_threads = 0
);

/**
 * Quantize a contiguous 2-D float32 normalized focus map into 1-based uint16
 * frame indices in [1, count] (0 for invalid/non-finite pixels), matching
 * core/depth_products.py::estimate_indices.
 *
 * valid_mask may be nullptr; when non-null, byte != 0 indicates a valid pixel.
 *
 * Returns 0 on success, negative error code on invalid arguments.
 */
int32_t of_depth_estimate_indices(
    const float* index,
    const uint8_t* valid_mask,
    uint16_t* out,
    int32_t height,
    int32_t width,
    int32_t count,
    int32_t num_threads = 0
);

}  // namespace openfocus
