#pragma once

#include <cstdint>

namespace openfocus {

enum RetouchElemKind : int32_t {
    RETOUCH_U8 = 0,
    RETOUCH_U16 = 1,
    RETOUCH_F32 = 2,
};

/**
 * Apply global tone and colour adjustments matching utils/retouch.py::adjust_tones.
 *
 * Supports uint8, uint16, and float32 images with 1, 3, or 4 channels.
 * Rows within src/dst may have arbitrary row strides (>= width * channels);
 * pixels within a row must be tightly packed. For 4-channel images, alpha is
 * copied verbatim from src to dst.
 *
 * Returns 0 on success, negative error code on invalid arguments.
 */
int32_t of_retouch_adjust_tones(
    const void* src,
    int64_t src_row_stride_elems,
    void* dst,
    int64_t dst_row_stride_elems,
    int32_t height,
    int32_t width,
    int32_t channels,
    int32_t elem_kind,
    float maximum,
    float exposure,
    float contrast,
    float highlights,
    float shadows,
    float saturation,
    float temperature,
    int32_t num_threads = 0
);

/**
 * Generate a circular brush alpha mask (diameter x diameter, float32 in [0, 1])
 * matching utils/retouch.py::brush_mask.
 *
 * Returns 0 on success, negative error code on invalid arguments.
 */
int32_t of_retouch_brush_mask(
    float* out,
    int32_t diameter,
    double hardness,
    int32_t num_threads = 0
);

/**
 * Compute perceptual colour similarity mask (height x width, float32 in [0, 1])
 * matching utils/retouch.py::_color_similarity_mask.
 *
 * Rows within patch may have arbitrary row stride (>= width * channels);
 * pixels within a row must be tightly packed. `out` is contiguous (H x W).
 *
 * Returns 0 on success, negative error code on invalid arguments.
 */
int32_t of_retouch_color_similarity_mask(
    const void* patch,
    int64_t patch_row_stride_elems,
    float* out,
    int32_t height,
    int32_t width,
    int32_t channels,
    int32_t elem_kind,
    const float* ref_255,
    int32_t ref_len,
    float dtype_max,
    int32_t tolerance,
    int32_t num_threads = 0
);

}  // namespace openfocus
