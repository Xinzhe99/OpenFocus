#pragma once

#include "openfocus_ab.hpp"
#include "async_pipeline.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>

namespace openfocus {

struct OpenFocusCRingSummary {
    size_t consumed = 0;
    size_t allocated_bytes = 0;
    bool order_ok = false;
    bool checksum_ok = false;
    bool cancelled = false;
};

void of_pyr_down_from_raw_cpp(
    const ArrayView& source,
    const ArrayView& output,
    const ArrayView& scratch,
    float factor,
    int64_t start,
    int64_t stop
);

void of_pyr_down_f32_cpp(
    const ArrayView& source,
    const ArrayView& output,
    const ArrayView& scratch,
    int64_t start,
    int64_t stop
);

void of_pyr_level0_weights_from_raw_cpp(
    const ArrayView& coarse,
    const ArrayView& source,
    const ArrayView& weight,
    const ArrayView& scratch,
    float factor,
    int64_t start,
    int64_t stop
);

void of_pyr_level0_merge_from_raw_cpp(
    const ArrayView& coarse,
    const ArrayView& source,
    const ArrayView& weight,
    const ArrayView& accumulator,
    const ArrayView& best,
    uint16_t* winner,
    int64_t winner_sy,
    const ArrayView& scratch,
    float factor,
    bool first,
    uint16_t index,
    int64_t start,
    int64_t stop,
    int noise_floor = 0
);

void of_pyr_detail_weight_f32_cpp(
    const ArrayView& coarse,
    const ArrayView& target,
    const ArrayView& weight,
    const ArrayView& scratch,
    int64_t start,
    int64_t stop
);

void of_pyr_merge_f32_cpp(
    const ArrayView& detail,
    const ArrayView& weight,
    const ArrayView& accumulator,
    const ArrayView& best,
    uint16_t* winner,
    int64_t winner_sy,
    bool first,
    uint16_t index,
    int64_t start,
    int64_t stop,
    int noise_floor = 0
);

void of_pyr_merge_soft_f32_cpp(
    const ArrayView& detail,
    const ArrayView& weight,
    const ArrayView& accumulator,
    const ArrayView& wsum,
    bool first,
    int64_t start,
    int64_t stop
);

void of_pyr_reconstruct_f32_cpp(
    const ArrayView& coarse,
    const ArrayView& target,
    const ArrayView& scratch,
    int64_t start,
    int64_t stop
);

void of_pyr_output_f32_cpp(
    const ArrayView& source,
    const ArrayView& output,
    bool is_u8,
    int64_t start,
    int64_t stop
);

int64_t of_pyr_worker_scratch_floats(int64_t height, int64_t width, int64_t channels);

void of_pyr_normalize_parallel_cpp(
    const ArrayView& source,
    const ArrayView& output,
    float factor,
    int num_threads
);

void of_pyr_process_level0_raw_cpp(
    const ArrayView& source,
    const ArrayView& coarse0,
    const ArrayView& accumulator0,
    const ArrayView& best0,
    const ArrayView* weight0,
    uint16_t* winner,
    int64_t winner_sy,
    float* scratch_pool,
    int64_t scratch_stride_floats,
    float factor,
    bool first,
    uint16_t index,
    uint32_t q,
    uint32_t t,
    int64_t filter_count,
    int num_threads,
    int noise_floor = 0
);

void of_pyr_process_level_f32_cpp(
    const ArrayView& fine,
    const ArrayView& coarse,
    const ArrayView& accumulator,
    const ArrayView& best,
    const ArrayView* weight,
    uint16_t* winner,
    int64_t winner_sy,
    float* scratch_pool,
    int64_t scratch_stride_floats,
    bool first,
    uint16_t index,
    uint32_t q,
    uint32_t t,
    int64_t filter_count,
    int num_threads,
    int noise_floor = 0
);

void of_pyr_pool_weight_2x2_cpp(
    const ArrayView& src_w,
    const ArrayView& dst_w,
    int num_threads
);

void of_pyr_process_guided_level_f32_cpp(
    const ArrayView& fine,
    const ArrayView& coarse,
    const ArrayView& prev_w,
    const ArrayView& cur_w,
    const ArrayView& accumulator,
    const ArrayView& best,
    float* scratch_pool,
    int64_t scratch_stride_floats,
    bool first,
    int num_threads
);

void of_pyr_reconstruct_level_f32_cpp(
    const ArrayView& coarse,
    const ArrayView& target,
    float* scratch_pool,
    int64_t scratch_stride_floats,
    int num_threads
);

void of_pyr_reconstruct_and_output_cpp(
    const ArrayView& coarse,
    const ArrayView& detail,
    const ArrayView& output,
    bool is_u8,
    float* scratch_pool,
    int64_t scratch_stride_floats,
    int num_threads
);

void of_pyr_output_parallel_f32_cpp(
    const ArrayView& source,
    const ArrayView& output,
    bool is_u8,
    int num_threads
);

void of_pyr_select_coarsest_cpp(
    const ArrayView& coarse,
    const ArrayView& w_prev,
    const ArrayView& coarsest,
    const ArrayView& coarsest_w,
    bool is_first,
    int num_threads = 1
);

void of_pyr_process_frame_raw_cpp(
    const ArrayView& source,
    const ArrayView& rolling0,
    const ArrayView& rolling1,
    const ArrayView* accumulators,
    const ArrayView* best,
    const ArrayView* guided_w,
    int64_t level_count,
    const ArrayView* weight0,
    const ArrayView& coarsest,
    const ArrayView& coarsest_w,
    uint16_t* winner,
    int64_t winner_sy,
    float* scratch_pool,
    int64_t scratch_stride_floats,
    float factor,
    bool first,
    uint16_t index,
    uint32_t q0,
    uint32_t t0,
    int64_t filter_count,
    int num_threads,
    int noise_floor = 0
);

OpenFocusCRingSummary of_fuse_openfocus_c_ring_cpp(
    const uint8_t* frames,
    int itemsize,
    size_t num_frames,
    int64_t height,
    int64_t width,
    const double* minv,
    const float* gains,
    const void* wtab,
    uint8_t* output,
    uint16_t* winner,
    int64_t out_h,
    int64_t out_w,
    double smoothing,
    size_t num_slots,
    int producer_workers,
    int fuse_threads,
    bool allow_simd,
    int64_t cancel_at,
    int64_t q0_override = -1,
    int64_t t0_override = -1,
    int64_t fc0_override = -1
);

OpenFocusCRingSummary of_fuse_openfocus_c_tiff_ring_cpp(
    const TiffFrameSpec* specs,
    int itemsize,
    size_t num_frames,
    int64_t height,
    int64_t width,
    const double* minv,
    const float* gains,
    const void* wtab,
    uint8_t* output,
    uint16_t* winner,
    int64_t out_h,
    int64_t out_w,
    double smoothing,
    size_t num_slots,
    int producer_workers,
    int fuse_threads,
    bool allow_simd,
    int64_t cancel_at,
    int64_t q0_override = -1,
    int64_t t0_override = -1,
    int64_t fc0_override = -1,
    int warp_threads = 1,
    const std::function<bool(size_t)>& on_frame = {}
);

}
