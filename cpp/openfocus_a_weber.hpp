#pragma once

#include "openfocus_ab.hpp"
#include "async_pipeline.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace openfocus {

struct OpenFocusARingSummary {
    size_t consumed = 0;
    size_t allocated_bytes = 0;
    bool order_ok = false;
    bool checksum_ok = false;
    bool cancelled = false;
};

OpenFocusARingSummary of_fuse_openfocus_a_ring_cpp(
    const uint8_t* frames,
    int itemsize,
    size_t num_frames,
    int64_t height,
    int64_t width,
    const double* minv,
    const float* gains,
    const void* wtab,
    uint8_t* output,
    int64_t out_h,
    int64_t out_w,
    int radius,
    double blend_smoothing,
    size_t num_slots,
    int producer_workers,
    int fuse_threads,
    bool allow_simd,
    int64_t cancel_at
);

OpenFocusARingSummary of_fuse_openfocus_a_tiff_ring_cpp(
    const TiffFrameSpec* specs,
    int itemsize,
    size_t num_frames,
    int64_t height,
    int64_t width,
    const double* minv,
    const float* gains,
    const void* wtab,
    uint8_t* output,
    int64_t out_h,
    int64_t out_w,
    int radius,
    double blend_smoothing,
    size_t num_slots,
    int producer_workers,
    int fuse_threads,
    bool allow_simd,
    int64_t cancel_at,
    int warp_threads = 1,
    const std::function<bool(size_t)>& on_frame = {}
);

namespace weber {

struct BilinearAxis {
    int64_t c0 = 0;
    int64_t c1 = 0;
    float f = 0.0f;
};

// Cross-frame scratch for the pyramid planes: a streaming loop reuses one
// workspace across calls instead of re-allocating the full-resolution planes
// (and re-faulting their pages) per frame; release() drops the capacity.
struct WeberWorkspace {
    std::vector<float> current, score, reduced, expanded, level1, coarse_cur;
    std::vector<BilinearAxis> axis_x;
    std::vector<std::vector<float>> coarse_laps;
    std::vector<std::vector<BilinearAxis>> coarse_axis_x;
    void release() {
        current.clear(); current.shrink_to_fit();
        score.clear(); score.shrink_to_fit();
        reduced.clear(); reduced.shrink_to_fit();
        expanded.clear(); expanded.shrink_to_fit();
        level1.clear(); level1.shrink_to_fit();
        coarse_cur.clear(); coarse_cur.shrink_to_fit();
        axis_x.clear(); axis_x.shrink_to_fit();
        for (auto& v : coarse_laps) { v.clear(); v.shrink_to_fit(); }
        coarse_laps.clear(); coarse_laps.shrink_to_fit();
        for (auto& v : coarse_axis_x) { v.clear(); v.shrink_to_fit(); }
        coarse_axis_x.clear(); coarse_axis_x.shrink_to_fit();
    }
};

void process_frame(const ArrayView& frame, const ArrayView& max_score,
                   const ArrayView& weight_sum, const ArrayView& accum, int radius,
                   double blend_smoothing, bool first, int num_threads,
                   WeberWorkspace* ws = nullptr);

void finalize(const ArrayView& accum, const ArrayView& weight_sum, const ArrayView& out,
              int num_threads);

}  // namespace weber

}  // namespace openfocus
