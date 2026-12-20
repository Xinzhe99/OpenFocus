#pragma once

#include <nanobind/nanobind.h>

#include "async_pipeline.hpp"

#include <cstddef>
#include <cstdint>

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
    int warp_threads = 1
);

// Registers the OpenFocus A Weber-normalized Burt-pyramid CPU kernels that
// back the hard-mode selection loop of fusion_methods/openfocus_a.py. The
// ``of_a_weber_*`` exports convert their NumPy arguments to ArrayViews and
// release the GIL around the C++17 computation, mirroring the GFF kernel
// exports in cpp/gff_kernels.*.
void register_openfocus_a_weber(nanobind::module_& m);

}  // namespace openfocus
