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

/**
 * Score one source frame against the base and update the per-pixel winner map
 * matching utils/retouch.py::source_index_map.
 *
 * src_bgr is tightly packed float32 BGR (height x width x 3); base_bgr rows
 * may have arbitrary row stride. valid_mask, when non-null, is tightly packed
 * uint8/bool (height x width). Rows of best_score, best_idx and any_valid may
 * have arbitrary row strides. best_idx is uint8 unless idx_u16 is true.
 *
 * Returns 0 on success, negative error code on invalid arguments.
 */
int32_t of_retouch_source_index_update(
    const float* src_bgr,
    const float* base_bgr,
    int64_t base_row_stride_elems,
    const uint8_t* valid_mask,
    float* best_score,
    int64_t score_row_stride,
    void* best_idx,
    int64_t idx_row_stride,
    bool idx_u16,
    uint8_t* any_valid,
    int64_t any_row_stride,
    int32_t height,
    int32_t width,
    int32_t frame_idx,
    int32_t num_threads = 0
);

}  // namespace openfocus
