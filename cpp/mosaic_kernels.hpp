#pragma once

#include <cstdint>

namespace openfocus {

enum MosaicBlendMode : int32_t {
    MOSAIC_BLEND_FEATHER = 0,
    MOSAIC_BLEND_HARD = 1,
    MOSAIC_BLEND_MULTIBAND = 2,
};

/**
 * Dynamic-programming minimum-cost seam path matching core/mosaic_seam.py::_path.
 *
 * `cost` is C-contiguous float32 (height, width) and may contain +inf.
 * `out_path` is int32 (height,) receiving the column index per row.
 *
 * Returns 0 on success, negative error code on invalid arguments.
 */
int32_t of_mosaic_seam_dp(
    const float* cost,
    int32_t height,
    int32_t width,
    int32_t* out_path
);

/**
 * Single-pass per-sample pixel-state accumulation for core/mosaic_blend.py::blend_tiles.
 *
 * All arrays are C-contiguous with pixel dimensions (height, width):
 *   - 3-channel float32: colors, fallback, reference, result (feather/hard only)
 *   - 1-channel float32: alpha, weight (feather/hard only), coverage, fallback_weight,
 *     total (feather only), best (hard only)
 *   - 1-channel uint16: contributors
 *   - 1-channel uint8/bool: consistent (0 or 1)
 *
 * Returns 0 on success, negative error code on invalid arguments.
 */
int32_t of_mosaic_blend_accumulate_sample(
    const float* colors,
    const float* alpha,
    const float* weight,
    float* coverage,
    float* fallback,
    float* fallback_weight,
    uint16_t* contributors,
    float* reference,
    uint8_t* consistent,
    float* result,
    float* total,
    float* best,
    int32_t height,
    int32_t width,
    int32_t mode,
    int32_t num_threads = 0
);

/**
 * Fused Laplacian pyramid level accumulation:
 *   num[y, x, c] += layer[y, x, c] * weight[y, x]
 *   den[y, x]    += weight[y, x]
 *
 * All arrays are C-contiguous float32 with dimensions (height, width, 3) or (height, width).
 *
 * Returns 0 on success, negative error code on invalid arguments.
 */
int32_t of_mosaic_pyramid_accum_level(
    const float* layer,
    const float* weight,
    float* num,
    float* den,
    int32_t height,
    int32_t width,
    int32_t num_threads = 0
);

/**
 * Alpha-weighted bilinear source sampling matching core/mosaic.py::_masked_sample.
 *
 * `source` is C-contiguous uint8/uint16 with shape (SH, SW) or (SH, SW, channels),
 * channels in {1, 3, 4}; `source_kind` is 0 for uint8 and 1 for uint16.
 * `mask` is optional C-contiguous bool/uint8/uint16 (SH, SW); `mask_kind` is
 * -1 for none, 0 for bool, 1 for uint8, and 2 for uint16.
 * `mx`/`my` are C-contiguous float64 (H, W); `valid` is C-contiguous bool (H, W).
 * `colors` is C-contiguous float32 (H, W, 3); `opacity` is C-contiguous float32 (H, W).
 *
 * Returns 0 on success, negative error code on invalid arguments.
 */
int32_t of_mosaic_masked_sample(
    const void* source,
    int32_t source_height,
    int32_t source_width,
    int32_t channels,
    int32_t source_kind,
    const void* mask,
    int32_t mask_kind,
    const double* mx,
    const double* my,
    const uint8_t* valid,
    float* colors,
    float* opacity,
    int32_t height,
    int32_t width,
    int32_t num_threads = 0
);

/**
 * Separable bilinear sampling of a float32 2-D source with constant-zero border.
 * `src` is C-contiguous (src_h, src_w); `mx` is 1-D float32 (out_w); `my` is
 * 1-D float32 (out_h); `dst` is C-contiguous float32 (out_h, out_w).
 *
 * Returns 0 on success, negative error code on invalid arguments.
 */
int32_t of_mosaic_sample_separable_bilinear(
    const float* src,
    int32_t src_h,
    int32_t src_w,
    const float* mx,
    const float* my,
    float* dst,
    int32_t out_h,
    int32_t out_w,
    int32_t num_threads = 0
);

/**
 * Compute seam cost for one mosaic child side. Optional gradient pointers must
 * either all be null (color mode) or all be non-null (color_gradient mode).
 * Returns 0 on success, negative error code on invalid arguments.
 */
int32_t of_mosaic_seam_cost(
    const float* a,
    const float* b,
    const float* grad_a_x,
    const float* grad_a_y,
    const float* grad_b_x,
    const float* grad_b_y,
    const float* dist,
    const uint8_t* common,
    float* out_cost,
    int32_t height,
    int32_t width,
    int32_t num_threads = 0
);

/**
 * Radial lens undistortion matching core/mosaic_projection.py::undistort_points.
 *
 * `x`, `y`, `out_x`, and `out_y` are C-contiguous 1-D float64 arrays of length
 * `count`; `out_valid` is C-contiguous 1-D uint8 receiving 0 or 1 per element.
 */
void of_mosaic_undistort_radial_f64_cpp(
    const double* x,
    const double* y,
    int64_t count,
    double cx,
    double cy,
    double shift_x,
    double shift_y,
    double radius_scale,
    double a,
    double b,
    double c,
    double source_limit,
    double upper,
    double* out_x,
    double* out_y,
    uint8_t* out_valid,
    int32_t num_threads
);

/**
 * sRGB transfer matching core/mosaic_photo.py::_transfer.
 *
 * Handles contiguous (n_pixels, channels) or flattened scalars when channels == 1.
 * With preserve_alpha and four channels, channel 3 is copied unchanged.
 */
void of_mosaic_srgb_transfer_cpp(
    const void* src,
    void* dst,
    int64_t n_pixels,
    int32_t channels,
    bool preserve_alpha,
    bool inverse,
    bool is_f64,
    int32_t num_threads = 0
);

/**
 * Per-pixel photometric gain/vignette correction matching
 * core/mosaic_photo.py::apply_photometric_tile.
 *
 * src/dst are contiguous float32 or float64 (n_pixels, 3 or 4). uv_x/uv_y are
 * contiguous float64 (n_pixels,), and coeffs_3x6 is contiguous float64 (3, 6).
 */
void of_mosaic_apply_photometric_tile_cpp(
    const void* src,
    void* dst,
    int64_t n_pixels,
    int32_t channels,
    bool is_f64,
    const double* uv_x,
    const double* uv_y,
    const double* coeffs_3x6,
    double k1,
    double k2,
    double k3,
    bool has_vignette,
    bool linear,
    int32_t num_threads = 0
);

}  // namespace openfocus
