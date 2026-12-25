#pragma once

#include <cstdint>

namespace openfocus {

// Wave-1 C++17 acceleration for OpenFocus Stereo 3D export and heightfield
// normals. Both kernels are pure C++17 (no Python/nanobind headers) and mirror
// core/stereo_3d_export.py numerically.
//
// of_stereo_warp_eye: horizontal disparity warp of one eye view, matching
// _warp_eye_stripe (scatter-max source selection, tie-break on larger source
// column, nearest filled column fallback biased by ``sign``). Arrays are
// height*width*3 BGR uint8 input/output and height*width float32 depth in
// [0, 1]. Returns 0 on success.
int32_t of_stereo_warp_eye(const uint8_t* bgr, const float* depth01, uint8_t* out,
                           int32_t height, int32_t width, float sign, float disparity_px,
                           float convergence, int32_t num_threads);

// of_heightfield_normals: full path of compute_heightfield_normals when
// ``gradients is None``: optional separable Gaussian blur (BORDER_REFLECT_101),
// numpy-compatible central/one-sided differences, and unit normal
// normalization. Writes height*width contiguous float32 outputs. Returns 0 on
// success, negative when a shape is too small to differentiate.
int32_t of_heightfield_normals(const float* z, float* nx, float* ny, float* nz,
                               int32_t height, int32_t width, float relief,
                               float blur_sigma, int32_t num_threads);

}  // namespace openfocus
