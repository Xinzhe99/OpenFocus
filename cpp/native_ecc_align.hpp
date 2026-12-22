#pragma once

#include "async_pipeline.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace openfocus {
namespace native_align {

// Pure-C++17 Lanczos4 32x32x8x8 interpolation weight table matching
// of_lanczos4_warp_rows_cpp:
//   - itemsize == 1 -> int16_t[1024 * 64] in signed Q15 (each phase sums to 32768)
//   - itemsize == 2 -> float[1024 * 64]   (each phase sums to 1.0f)
// Thread-safe static lifetime; zero OpenCV dependency.
const void* lanczos4_weight_table(int itemsize);

struct NativeEccAlignResult {
    // Flattened (num_frames * 9) row-major 3x3 destination-to-source (inverse)
    // warp matrices aligning every frame onto ref_frame's coordinate grid.
    std::vector<double> minv;
    size_t ref_frame = 0u;
    size_t converged_pairs = 0u;
    size_t fallback_pairs = 0u;
    double mean_correlation = 1.0;
    bool cancelled = false;
};

// Estimates per-frame 3x3 inverse warp matrices (minv) for a TIFF stack using
// pure-C++17 downscaled grayscale pyramids, zero-padded radix-2 2D FFT phase
// correlation initialization, and openfocus::ecc_refine_pyramids_cpp.
//
// Frames are anchored to the middle reference frame (ref_frame = num_frames / 2)
// and chained outward along adjacent pairs so overlapping focus bands stay crisp,
// keeping working-set memory strictly O(1) in num_frames. When out_exposure_means
// is non-null, per-frame RGB/scalar exposure means are collected on the same read pass.
NativeEccAlignResult solve_tiff_stack_ecc(
    const std::vector<TiffFrameSpec>& specs,
    int itemsize,
    int64_t height,
    int64_t width,
    int n_threads,
    const std::function<bool()>& is_cancelled = {},
    const std::function<void(int, int)>& on_progress = {},
    std::vector<std::array<double, 3>>* out_exposure_means = nullptr,
    bool exposure_match_rgb = false
);

}  // namespace native_align
}  // namespace openfocus
