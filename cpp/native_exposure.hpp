#pragma once

#include "async_pipeline.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace openfocus {
namespace native_exposure {

struct NativeExposureResult {
    // Flattened (num_frames * 3) per-channel RGB gains applied to each frame
    // to match the middle reference frame (ref_frame = num_frames / 2).
    // For scalar exposure matching, all 3 channels of a frame hold the same gain.
    std::vector<float> gains;
    size_t ref_frame = 0u;
    bool match_rgb = false;
    bool cancelled = false;
};

// Computes scalar (3 identical entries) or per-channel RGB (R, G, B) mean
// intensity normalized to the [0, 255] scale for a single decoded chunky RGB
// buffer (itemsize == 1 for uint8, itemsize == 2 for uint16).
std::array<double, 3> compute_frame_rgb_means(
    const uint8_t* raw,
    int itemsize,
    int64_t height,
    int64_t width,
    bool match_rgb,
    int n_threads
);

// Converts per-frame RGB/scalar means into flattened (num_frames * 3) gains
// relative to ref_frame, matching OpenFocus's _exposure_gain_for_means
// semantics (near-zero means safely yield 1.0f; ref_frame always gets 1.0f).
NativeExposureResult compute_gains_from_means(
    const std::vector<std::array<double, 3>>& frame_means,
    size_t ref_frame,
    bool match_rgb
);

// Streams a TIFF stack with O(1) working memory (a single reusable frame
// buffer), measures each frame's intensity mean, and returns per-frame RGB
// gains anchored to the middle reference frame (num_frames / 2).
NativeExposureResult estimate_tiff_stack_exposure(
    const std::vector<TiffFrameSpec>& specs,
    int itemsize,
    int64_t height,
    int64_t width,
    bool match_rgb,
    int n_threads,
    const std::function<bool()>& is_cancelled = {},
    const std::function<void(int, int)>& on_progress = {}
);

}  // namespace native_exposure
}  // namespace openfocus
