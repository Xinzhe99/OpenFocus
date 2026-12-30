#pragma once

#include <cstdint>

namespace openfocus {

enum TimeseriesElemKind : int32_t {
    TIMESERIES_U8 = 0,
    TIMESERIES_U16 = 1,
};

enum TimeseriesLayoutId : int32_t {
    TIMESERIES_LAYOUT_SIDE_BY_SIDE = 0,
    TIMESERIES_LAYOUT_TOP_BOTTOM = 1,
    TIMESERIES_LAYOUT_WIPE = 2,
    TIMESERIES_LAYOUT_RAW_ONLY = 3,
    TIMESERIES_LAYOUT_FUSED_ONLY = 4,
};

/**
 * Normalize uint8 or uint16 images (1, 3, or 4 channels) to contiguous 8-bit BGR,
 * matching core/_timeseries_scan.py::to_bgr8 bit-for-bit.
 *
 * Rows within src may have arbitrary element stride (>= width * channels);
 * pixels within a row must be tightly packed. `dst_bgr` is contiguous (H, W, 3).
 *
 * Returns 0 on success, negative error code on invalid arguments.
 */
int32_t of_timeseries_to_bgr8(
    const void* src,
    int64_t src_row_stride_elems,
    uint8_t* dst_bgr,
    int32_t height,
    int32_t width,
    int32_t channels,
    int32_t elem_kind,
    int32_t num_threads = 0
);

/**
 * Compose equal-size uint8 BGR raw and fused panels into an even-dimension
 * output frame, matching core/_timeseries_render.py::compose bit-for-bit.
 *
 * layout_id: 0 = side_by_side, 1 = top_bottom, 2 = wipe, 3 = raw_only, 4 = fused_only.
 * `raw_bgr` and `fused_bgr` (when required by layout_id) are contiguous (ph, pw, 3).
 * `out_bgr` is contiguous (out_h, out_w, 3).
 *
 * Returns 0 on success, negative error code on invalid arguments.
 */
int32_t of_timeseries_compose(
    const uint8_t* raw_bgr,
    const uint8_t* fused_bgr,
    uint8_t* out_bgr,
    int32_t pw,
    int32_t ph,
    int32_t out_w,
    int32_t out_h,
    int32_t layout_id,
    int32_t gap,
    float split,
    bool swap_sides,
    int32_t num_threads = 0
);

/**
 * Compute focus-stack-aware multi-cue pair similarity in [0.0, 1.0],
 * matching core/adaptive_split.py::pair_similarity.
 *
 * `c1` and `c2` are contiguous float32 Lab spatial descriptors of shape (height, width, 3)
 * with height >= 5 and width >= 5. `hist1` and `hist2` are contiguous float32 arrays of
 * length `hist_len`.
 *
 * Returns 0 on success, negative error code on invalid arguments.
 */
int32_t of_adaptive_pair_similarity(
    const float* c1,
    const float* c2,
    int32_t height,
    int32_t width,
    const float* hist1,
    const float* hist2,
    int32_t hist_len,
    float aspect1,
    float aspect2,
    float* out_score
);

/**
 * Score each frame's inter-stack temporal dissimilarity in [0, 100] against its
 * guard-gapped rolling temporal median, matching
 * core/_timeseries_anomaly.py::score_temporal_thumbnails.
 *
 * `cube` is contiguous uint8 BGR of shape (total, height, width, 3) with values
 * already normalized to the common grid; `valid_mask` is length `total` (0 or 1);
 * `out_scores` is length `total` float32, NaN for invalid frames. Neighbor
 * indices match `_split_neighbors(total, valid_mask, inner_gap, outer_radius)`.
 *
 * Returns 0 on success, negative error code on invalid arguments.
 */
int32_t of_timeseries_temporal_anomaly(
    const uint8_t* cube,
    const uint8_t* valid_mask,
    int32_t total,
    int32_t height,
    int32_t width,
    int32_t inner_gap,
    int32_t outer_radius,
    float* out_scores,
    int32_t num_threads = 0
);

/**
 * Blend an annotation patch into a strided uint8 BGR ROI in-place, matching
 * core/_timeseries_render.py::_burn_scale_bar and ::_draw_text bit-for-bit.
 *
 * `roi_bgr` is a strided (H, W, 3) view with row stride >= width * 3 elements.
 * When `is_premul_u8` is true, `fg_or_premul` is contiguous (H, W, 3) uint8
 * premultiplied color and `inv_alpha` is contiguous (H, W, 3) uint16.
 * Otherwise `fg_or_premul` is contiguous (H, W, 3) uint16 premultiplied color
 * and `inv_alpha` is contiguous (H, W, 1) uint16.
 *
 * Returns 0 on success, negative error code on invalid arguments.
 */
int32_t of_timeseries_blend_patch_u8(
    uint8_t* roi_bgr,
    int64_t roi_row_stride_elems,
    const void* fg_or_premul,
    const uint16_t* inv_alpha,
    int32_t inv_alpha_channels,
    int32_t height,
    int32_t width,
    bool is_premul_u8
);

}  // namespace openfocus
