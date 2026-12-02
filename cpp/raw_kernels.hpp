#pragma once

#include "openfocus_ab.hpp"

#include <cstdint>

namespace openfocus {

void of_develop_linear_u16_cpp(
    const ArrayView& src,
    const ArrayView& dst,
    const float* scale_rgb,
    const float* matrix_rgb,
    int64_t y_start,
    int64_t y_stop,
    bool src_is_bgr,
    bool dst_is_bgr,
    int num_threads
);

void of_lut_swap_bgr_u16_cpp(
    const ArrayView& src,
    const ArrayView& dst,
    const uint16_t* lut,
    int64_t y_start,
    int64_t y_stop,
    int num_threads
);

}  // namespace openfocus
