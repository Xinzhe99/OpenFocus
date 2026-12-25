#pragma once

#include <cstdint>

namespace openfocus {

int32_t of_watermark_blend_patch(void* base, int64_t base_row_stride_elems, const uint8_t* ring, int64_t ring_row_stride, const uint8_t* fill, int64_t fill_row_stride, int32_t height, int32_t width, int32_t channels, int32_t elem_kind, float opacity, float maximum, bool white_ink, int32_t num_threads = 0);
int32_t of_composite_checkerboard_alpha(const uint8_t* src, int64_t src_row_stride, const uint8_t* alpha_plane, int64_t alpha_row_stride, uint8_t* dst_bgr, int32_t height, int32_t width, int32_t src_ch, double origin_x, double origin_y, double scale_x, double scale_y, int32_t num_threads = 0);
int32_t of_unsharp_mask_sigma1(const void* src, void* dst, int32_t height, int32_t width, int32_t channels, int32_t elem_kind, float amount, int32_t num_threads = 0);

}  // namespace openfocus
