#pragma once

#include <cstdint>

namespace openfocus {

// Wave-1 C++17 acceleration for OpenFocus depth surface despiking, separable
// Gaussian smoothing, and confidence-aware blending. All kernels are pure
// C++17 (no Python/nanobind headers) and mirror core/_surface_smooth.py.

// of_surface_despike_5x5: 5x5 local median + 5x5 local MAD outlier replacement
// matching pass 1 of _despike_surface (BORDER_REPLICATE, exact median of 25).
// ``in`` and ``out`` are height*width contiguous float32 arrays; out may alias
// in. Returns 0 on success.
int32_t of_surface_despike_5x5(const float* in, float* out, int32_t height, int32_t width,
                               float floor_scale, float ceil_scale, float mad_mult,
                               int32_t num_threads);

// of_surface_separable_gaussian_f32: separable Gaussian blur with
// BORDER_REPLICATE and OpenCV getGaussianKernel weights/ksize selection for
// CV_32F (ksize = round(8*sigma + 1) | 1). Returns 0 on success.
int32_t of_surface_separable_gaussian_f32(const float* in, float* out, int32_t height,
                                          int32_t width, float sigma, int32_t num_threads);

// of_surface_confidence_blend: fused elementwise confidence-weighted blend.
// alpha = clip(conf / low_thresh, 0, 1); finite z_filled pixels become
// alpha*z_despiked + (1-alpha)*z_filled, others keep z_despiked. Returns 0 on
// success.
int32_t of_surface_confidence_blend(const float* z_despiked, const float* z_filled,
                                    const float* conf, float* out, int32_t height,
                                    int32_t width, float low_thresh, int32_t num_threads);

}  // namespace openfocus
