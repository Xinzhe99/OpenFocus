#pragma once

#include <cstdint>

namespace openfocus {

// Wave-1 C++17 acceleration for OpenFocus depth surface separable Gaussian
// smoothing and confidence-aware blending. All kernels are pure C++17 (no
// Python/nanobind headers) and mirror core/_surface_smooth.py.

// of_surface_separable_gaussian_f32: separable Gaussian blur with
// BORDER_REPLICATE and OpenCV getGaussianKernel weights/ksize selection for
// CV_32F (ksize = round(8*sigma + 1) | 1). Returns 0 on success.
int32_t of_surface_separable_gaussian_f32(const float* in, float* out, int32_t height,
                                          int32_t width, float sigma, int32_t num_threads);

// Fast path for sparse invalid masks: fill non-finite pixels using the sigma=2
// separable Gaussian exactly matching the full native Gaussian pass. Returns 0
// when all invalid pixels were filled, 1 when the mask is too large or not yet
// filled at sigma=2 (caller falls back to the multi-scale fill), negative on
// invalid arguments. Output is not valid unless 0 is returned.
int32_t of_surface_sparse_fill_invalid_sigma2(
    const float* arr, const bool* valid, float* out, int32_t height, int32_t width,
    int32_t max_invalid, int32_t num_threads);

// of_surface_despike_5x5_f32: Pass 1 of _despike_surface (5x5 median,
// residual 5x5 median-based local MAD, spike replacement) with BORDER_REPLICATE.
// Supports src == dst. Returns 0 on success.
int32_t of_surface_despike_5x5_f32(const float* src, float* dst, int32_t height,
                                   int32_t width, float floor_scale, float ceil_scale,
                                   int32_t num_threads = 0);

// of_surface_confidence_blend: fused elementwise confidence-weighted blend.
// alpha = clip(conf / low_thresh, 0, 1); finite z_filled pixels become
// alpha*z_despiked + (1-alpha)*z_filled, others keep z_despiked. Returns 0 on
// success.
int32_t of_surface_confidence_blend(const float* z_despiked, const float* z_filled,
                                    const float* conf, float* out, int32_t height,
                                    int32_t width, float low_thresh, int32_t num_threads);

}  // namespace openfocus
