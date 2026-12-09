#pragma once

#include <cstdint>
#include <vector>

namespace openfocus {

// Connected components of a defect-site set on the pixel grid. A component is
// kept only when it fits the compact-cluster contract (span <= 5 in each axis,
// area <= 20). `offsets` has one extra entry so component k is
// indices[offsets[k]:offsets[k + 1]] (positions into the sorted `sites` array).
struct SensorComponents {
    std::vector<int64_t> offsets;
    std::vector<int64_t> indices;
    std::vector<int32_t> min_r;
    std::vector<int32_t> max_r;
    std::vector<int32_t> min_c;
    std::vector<int32_t> max_c;
};

// Per-pixel defect flags for the rows [row_start, row_stop) and columns
// [col_start, col_stop) of one image tile. `tile` is (tile_h, tile_w,
// pixel_channels) and only the first `channels` planes participate. Flags pack
// one hot/cold bit pair per channel: bit 2c = hot, bit 2c+1 = cold. A single
// channel is replicated across an RGB triplet when color_channels == 3.
// `out` receives (row_stop - row_start) * (col_stop - col_start) bytes.
void sensor_scan_tile(const void* tile, int64_t tile_h, int64_t tile_w,
                      int64_t row_start, int64_t row_stop,
                      int64_t col_start, int64_t col_stop,
                      int channels, int pixel_channels, int color_channels,
                      bool is_u16, bool use_median7, int num_threads, uint8_t* out);

// Flags at explicit flat pixel indices, matching the per-site evaluation used
// by the seed and verification passes.
void sensor_eval_sites(const void* image, int64_t height, int64_t width,
                       const int64_t* sites, int64_t count,
                       int channels, int pixel_channels, int color_channels,
                       bool is_u16, bool use_median7, bool high_byte_diff,
                       int num_threads, uint8_t* out);

// Union-find over the defect sites (flat row-major indices, sorted ascending).
SensorComponents sensor_filter_components(const int64_t* sites, int64_t count,
                                          int64_t height, int64_t width);

// Repair a frame in place through `dst` (which must already hold a copy of
// `src`). Either isolated/cluster site lists or the full isolated defect mask
// is used; the mask form also repairs clustered defects with a window median.
// `src`/`dst` are (height, width, pixel_channels); only `channels` planes are
// rewritten. `radius` is the window-median radius for clustered defects.
void sensor_repair_frame(const void* src, void* dst, int64_t height, int64_t width,
                         int pixel_channels, int channels, bool is_u16,
                         const int64_t* isolated, int64_t isolated_count,
                         const int64_t* clusters, int64_t cluster_count,
                         const void* cluster_mask, bool cluster_mask_u16,
                         const void* isolated_mask, bool isolated_mask_u16,
                         int radius, int num_threads);

}
