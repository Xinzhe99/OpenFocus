#pragma once

#include <cstdint>

namespace openfocus {

enum ImagePostElemKind : int32_t {
    IMAGE_POST_U8 = 0,
    IMAGE_POST_U16 = 1,
    IMAGE_POST_F32 = 2,
    IMAGE_POST_F64 = 3,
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

/**
 * Copy pixels selected by a 1-based uint16 source-index map from a list of
 * same-shaped uint8/uint16 frames into a contiguous output canvas, matching
 * core/depth_products.py::render_indices. Zero indices leave zero pixels and
 * promote 8-bit sources by *257 when the output is uint16.
 *
 * Frame views carry element strides (like nanobind ndarray::stride), so strided
 * frames and index views are accepted. Output must be C-contiguous.
 *
 * Returns 0 on success, 1 when an index exceeds frame_count, negative on
 * invalid arguments.
 */
struct DepthRenderFrameView {
    const void* data = nullptr;
    int64_t stride_row = 0;
    int64_t stride_col = 0;
    int64_t stride_ch = 0;
    int32_t channels = 1;
    bool is_u16 = false;
};

int32_t of_depth_render_indices(
    const uint16_t* indices,
    int64_t idx_stride_row,
    int64_t idx_stride_col,
    const DepthRenderFrameView* frames,
    int32_t frame_count,
    void* out,
    int32_t height,
    int32_t width,
    int32_t channels,
    bool out_is_u16,
    int32_t row_start = 0,
    int32_t row_stop = -1
);

/**
 * Composite a replacement background into a contiguous BGR/BGRA image,
 * matching core/background_fill.py::_composite_background_image without
 * allocating per-band float32 temporaries.
 *
 * original is converted to the same uint16 intensity scale as background_fill
 * uses before compositing (8-bit * 257, float * 257 clipped and truncated).
 * bgf is the float32 BGR background (H, W, 3), alpha the float32 opacity map,
 * and sub/valid_bg/keep_front are bool/float32 masks used only when shift is
 * non-null. out must be C-contiguous with the same shape/dtype as original.
 *
 * elem_kind: 0 = uint8, 1 = uint16, 2 = float32, 3 = float64.
 *
 * Returns 0 on success, negative on invalid arguments.
 */
int32_t of_background_composite(
    const void* original,
    const float* bgf,
    const float* alpha,
    const float* shift,
    const uint8_t* sub,
    const uint8_t* valid_bg,
    const float* keep_front,
    void* out,
    int32_t height,
    int32_t width,
    int32_t channels,
    int32_t elem_kind,
    int32_t row_start = 0,
    int32_t row_stop = -1
);

int32_t of_background_halo_blend(
    const float* bg,
    const float* est,
    const float* grain,
    const float* dist,
    const float* width_map,
    float width_scalar,
    const float* lim3,
    float* out,
    int32_t height,
    int32_t width,
    int32_t num_threads = 0
);

}  // namespace openfocus
