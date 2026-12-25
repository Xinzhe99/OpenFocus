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

// Cross-frame scratch for the streaming opacity planes: a streaming loop reuses
// one workspace across calls instead of re-allocating the full-resolution planes
// (and re-faulting their pages) per frame; release() drops the capacity.
struct WeberWorkspace {
    std::vector<uint16_t> gray, blur, scratch, full_gray;
    int64_t cached_h = 0, cached_w = 0, half_h = 0, half_w = 0;
    std::vector<int32_t> vy_idx, vy_cnt, hx_idx, hx_cnt;
    std::vector<float> vy_w, hx_w;
    std::vector<int32_t> up_ix0, up_ix1, up_dx, up_iy0, up_iy1, up_dy;
    void release() {
        gray.clear(); gray.shrink_to_fit();
        blur.clear(); blur.shrink_to_fit();
        scratch.clear(); scratch.shrink_to_fit();
        full_gray.clear(); full_gray.shrink_to_fit();
        vy_idx.clear(); vy_idx.shrink_to_fit();
        vy_cnt.clear(); vy_cnt.shrink_to_fit();
        hx_idx.clear(); hx_idx.shrink_to_fit();
        hx_cnt.clear(); hx_cnt.shrink_to_fit();
        vy_w.clear(); vy_w.shrink_to_fit();
        hx_w.clear(); hx_w.shrink_to_fit();
        up_ix0.clear(); up_ix0.shrink_to_fit();
        up_ix1.clear(); up_ix1.shrink_to_fit();
        up_dx.clear(); up_dx.shrink_to_fit();
        up_iy0.clear(); up_iy0.shrink_to_fit();
        up_iy1.clear(); up_iy1.shrink_to_fit();
        up_dy.clear(); up_dy.shrink_to_fit();
        cached_h = 0; cached_w = 0; half_h = 0; half_w = 0;
    }
};

void process_frame(const ArrayView& frame, const ArrayView& max_score,
                   const ArrayView& weight_sum, const ArrayView& accum, int radius,
                   double blend_smoothing, bool first, int num_threads,
                   WeberWorkspace* ws = nullptr, bool u8_domain = false);

void finalize(const ArrayView& accum, const ArrayView& weight_sum, const ArrayView& out,
              int num_threads, bool u8_domain = false);

}  // namespace weber

}  // namespace openfocus
