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

// of_heightfield_scatter_zbuf: zero ``zbuf_roi`` (rw*rh uint64 elements) and
// scatter-max packed ``(depth_quantized << 32) | vertex_index`` keys from valid
// vertices whose projected grid position falls inside the ROI. Matches the
// NumPy scatter-max path in render_heightfield bit-for-bit. Returns 0 on
// success, negative on invalid arguments.
int32_t of_heightfield_scatter_zbuf(const int32_t* px, const int32_t* py,
                                    const float* depth, const uint8_t* valid,
                                    int64_t n, int32_t x0, int32_t y0, int32_t rw,
                                    int32_t rh, float dmin, float dmax,
                                    uint64_t* zbuf_roi);

// of_zbuf_fill_holes: iterative 3x3 max-dilation hole fill matching
// _fill_zbuf_holes in core/stereo_3d_export.py. Fills only zero cells where
// ``inside_surface != 0`` and the dilated neighborhood is nonzero, stopping
// early when a pass fills nothing or no holes remain. Returns 0 on success,
// negative on invalid arguments.
int32_t of_zbuf_fill_holes(uint64_t* zbuf_roi, const uint8_t* inside_surface,
                           int32_t rh, int32_t rw, int32_t max_passes);

// of_heightfield_shade_colors: Blinn-Phong heightfield vertex shading matching
// PreparedHeightfield.shaded_colors. Inputs are n RGB uint8 albedo vertices and
// n float32 unit normals; outputs n RGB uint8 vertices in ``out_rgb``. Returns 0
// on success, negative on invalid arguments.
int32_t of_heightfield_shade_colors(const uint8_t* albedo_rgb, const float* nx,
                                    const float* ny, const float* nz, int64_t n,
                                    float lkx, float lky, float lkz,
                                    float lfx, float lfy, float lfz,
                                    float ambient, float key_intensity,
                                    float fill_intensity, float spec_gain,
                                    float hx, float hy, float hz, float shininess,
                                    uint8_t* out_rgb, int32_t num_threads = 0);

// of_heightfield_resolve_canvas: resolve a packed Z-buffer ROI into the RGB
// canvas by copying each hit vertex's shaded color, matching the NumPy resolve
// in render_heightfield. Returns 0 on success, negative on invalid arguments.
int32_t of_heightfield_resolve_canvas(const uint64_t* zbuf_roi,
                                      const uint8_t* shaded_rgb, int64_t n_verts,
                                      uint8_t* canvas_rgb, int32_t canvas_w,
                                      int32_t x0, int32_t y0, int32_t rw,
                                      int32_t rh, int32_t num_threads = 0);

// of_html3d_pack_heightfield_bgra: single fused pass matching the BGRA
// quantization in encode_heightfield_png_data_uri (core/html_3d_export.py):
// clamp z01 to [0, 1], optionally invert, round to 16-bit with
// nearbyintf(v * 65534) + 1, and pack BGRA with blue=255 / alpha=255 for valid
// pixels and zeroed color (alpha=255) for masked pixels. Returns 0 on success,
// negative on invalid arguments.
int32_t of_html3d_pack_heightfield_bgra(const float* z01, const uint8_t* valid,
                                        uint8_t* out_bgra, int32_t height,
                                        int32_t width, bool invert_depth,
                                        int32_t num_threads = 0);

// of_html3d_despike_mad_f32: median-absolute-deviation outlier filter matching
// despike_heightfield (core/html_3d_export.py). Takes the NaNs-filled field and
// its 5x5 median, computes fabsf(filled - med5) over valid pixels, the exact
// median MAD, thresh = max(0.06, 3.5 * 1.4826 * mad), replaces outliers with
// med5, then computes exact linear-interpolated p1/p99 over valid outputs and
// clips to [p1, p99] when p99 > p1 + 1e-5. Returns 0 on success, negative on
// invalid arguments.
int32_t of_html3d_despike_mad_f32(const float* filled, const float* med5,
                                  const uint8_t* valid, float* out,
                                  int32_t height, int32_t width,
                                  int32_t num_threads = 0);

// of_mesh_build_stl_facets_cpp: write binary STL facets for valid cells in
// rows [row_start, row_end) matching utils/mesh_export.py::_write_stl. `cells`
// is (gh - 1, gw - 1) uint8 (nonzero = valid cell); `row_offsets` gives each
// row's starting cell index in `out_bytes` (100 bytes per cell, two facets).
void of_mesh_build_stl_facets_cpp(const double* xs, int32_t gw, const double* ys,
                                  int32_t gh, const float* height,
                                  const uint8_t* cells, int32_t row_start,
                                  int32_t row_end, const int32_t* row_offsets,
                                  double z_scale, uint8_t* out_bytes,
                                  int32_t num_threads);

}  // namespace openfocus
