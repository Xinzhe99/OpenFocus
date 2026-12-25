#pragma once
#include <cstdint>
namespace openfocus {
int32_t of_stack_review_diff(const void*, const void*, int64_t, int32_t, int32_t, double, double*);
int32_t of_exposure_normalize_gain(const void*, void*, int32_t, int32_t, int32_t, int32_t, int32_t, float, float, float, float, float, float, bool, int32_t = 0);
int32_t of_retouch_apply_dab_gain(
    void* target, int64_t dst_row_stride_elems, const void* src, int64_t src_row_stride_elems,
    const float* blend, int64_t blend_stride, int32_t height, int32_t width,
    int32_t dst_ch, int32_t src_ch, int32_t dst_kind, int32_t src_kind,
    float src_scale, float gain, int32_t num_threads = 0);
}
