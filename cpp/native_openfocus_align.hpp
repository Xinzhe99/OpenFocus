#pragma once

#include "async_pipeline.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace openfocus {
namespace native_align {

struct NativeOpenFocusAlignOptions {
    float max_shift_x_pct = 8.0f;
    float max_shift_y_pct = 8.0f;
    float max_rot_deg = 5.0f;
    float max_mag_pct = 5.0f;
    int min_dim = 64;
    int divisor = 1600;
    int grid_half = 3;
    int max_rounds = 16;
    bool gated_refine = true;
};

struct NativeOpenFocusAlignResult {
    // Flattened (num_frames * 9) row-major 3x3 destination-to-source (inverse)
    // warp matrices aligning every frame onto ref_frame's coordinate grid.
    std::vector<double> minv;
    size_t ref_frame = 0u;
    size_t converged_pairs = 0u;
    size_t fallback_pairs = 0u;
    bool cancelled = false;
};

// Estimates per-frame 3x3 inverse warp matrices (minv) for a TIFF stack using
// pure-C++17 OpenFocus coarse-to-fine 4D similarity search (translation,
// rotation, magnification) backed by openfocus::of_align_score_grid_4d_parallel_cpp
// and gated sub-pixel Gauss-Newton refinement.
//
// Frames are anchored to the middle reference frame (ref_frame = num_frames / 2)
// and chained outward along adjacent pairs while keeping working-set memory
// strictly O(1) in num_frames. When out_exposure_means is non-null, per-frame
// RGB/scalar exposure means are collected on the same disk read pass.
NativeOpenFocusAlignResult solve_tiff_stack_openfocus(
    const std::vector<TiffFrameSpec>& specs,
    int itemsize,
    int64_t height,
    int64_t width,
    int n_threads,
    const NativeOpenFocusAlignOptions& opts = {},
    const std::function<bool()>& is_cancelled = {},
    const std::function<void(int, int)>& on_progress = {},
    std::vector<std::array<double, 3>>* out_exposure_means = nullptr,
    bool exposure_match_rgb = false
);

}  // namespace native_align
}  // namespace openfocus
