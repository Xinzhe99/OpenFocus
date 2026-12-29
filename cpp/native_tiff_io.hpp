#pragma once

#include "async_pipeline.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace openfocus::native_cli {

struct TiffImageInfo {
    std::string path;
    uint64_t file_size = 0;
    bool big_endian = false;
    bool is_bigtiff = false;
    bool is_tiled = false;
    bool multi_page = false;
    uint32_t width = 0;
    uint32_t height = 0;
    uint16_t bits_per_sample = 0;
    bool uniform_bits_per_sample = true;
    uint16_t samples_per_pixel = 1;
    uint16_t photometric = 0;
    uint16_t compression = 1;
    uint16_t planar_config = 1;
    uint16_t predictor = 1;
    uint16_t sample_format = 1;
    uint16_t orientation = 1;
    uint16_t fill_order = 1;
    std::vector<uint64_t> extra_samples;
    uint32_t rows_per_strip = 0;
    std::vector<uint64_t> strip_offsets;
    std::vector<uint64_t> strip_byte_counts;
    uint64_t total_strip_bytes = 0;
    bool is_reduced = false;  // NewSubfileType reduced bit / old SubfileType=2
};

// Parses IFD0 of a classic TIFF or BigTIFF file without decoding pixel data.
// Throws std::runtime_error on I/O errors or malformed TIFF headers.
TiffImageInfo inspect_tiff(const std::string& path);

// Parses the 0-based physical TIFF page (IFD chain index) without decoding
// pixels. Throws std::runtime_error when the page is missing or malformed.
TiffImageInfo inspect_tiff_page(const std::string& path, uint32_t page_index);

// Returns the physical page indices that Python exposes as source frames:
// pages whose IFD chain entry is not an auxiliary thumbnail, mask, or reduced
// overview (same bounded heuristic as utils/image_loader.py).
std::vector<uint32_t> tiff_source_page_indices(const std::string& path);

// Validates that openfocus_core's TIFF reader supports ``info`` (see
// is_streamable_tiff) and builds the corresponding TiffFrameSpec.
// photometric=0 grayscale (inverted) and RGB with a non-alpha fourth channel
// (dropped) are decoded here in full and kept in TiffFrameSpec::memory in their
// stored orientation; other frames are streamed. Grayscale frames are expanded to
// R=G=B during decode to match Python/tifffile's default RGB-normalized load.
// Orientations 2..8 are transformed after decode to match Python/tifffile EXIF
// orientation; 5..8 swap width/height. Throws std::runtime_error with a clear
// diagnostic if unsupported, or if a frame decoded here cannot be read.
openfocus::TiffFrameSpec make_tiff_frame_spec(const TiffImageInfo& info, bool swap_rb = false);

// Returns true if ``make_tiff_frame_spec`` supports the layout of ``info``; the
// rules are listed at of_inspect_tiff in openfocus_c_api.h. RGB with samples=4
// and no ExtraSamples tag is decoded from ``info.path`` to check the fourth
// channel. If ``reason`` is non-null and false is returned, populates a short
// message.
bool is_streamable_tiff(const TiffImageInfo& info, std::string* reason = nullptr);

// Logical frame dimensions after applying the TIFF Orientation tag (5..8
// transpose the stored header width/height).
uint32_t tiff_oriented_width(const TiffImageInfo& info) noexcept;
uint32_t tiff_oriented_height(const TiffImageInfo& info) noexcept;

// Atomically writes a baseline uncompressed chunky RGB 8-bit or 16-bit TIFF
// (classic TIFF below 4 GiB, BigTIFF above) by writing to a sibling temp file
// and replacing ``output_path``. ``row_stride_bytes`` is 0 for tightly packed
// rows or a positive source row stride in bytes. Throws std::runtime_error on failure.
void write_rgb_tiff_atomic(
    const std::string& output_path,
    const void* rgb_pixels,
    uint32_t width,
    uint32_t height,
    uint16_t bits_per_sample,
    const std::string& software_tag = "OpenFocus",
    size_t row_stride_bytes = 0,
    double calibration_um_per_px = 0.0
);

// Atomically writes a baseline RGB PNG (8-bit or 16-bit, no filter) to a sibling
// temp file and replaces ``output_path`` using bounded streaming buffers.
// ``row_stride_bytes`` is 0 for tightly packed rows or a positive source row
// stride in bytes. Throws std::runtime_error on failure.
void write_rgb_png_atomic(
    const std::string& output_path,
    const void* rgb_pixels,
    uint32_t width,
    uint32_t height,
    uint16_t bits_per_sample,
    size_t row_stride_bytes = 0
);

// Atomically writes UTF-8 text to a sibling temp file and replaces ``output_path``.
// Throws std::runtime_error on failure.
void write_text_atomic(
    const std::string& output_path,
    const std::string& utf8_text
);

// Reads IFD0 microscopy calibration tags (ImageDescription, XResolution,
// ResolutionUnit) and applies the native subset of utils/scalebar.py rules.
// Throws std::runtime_error on unreadable/non-TIFF files; malformed metadata
// tags are ignored and yield found=false.
struct TiffCalibrationInfo {
    bool found = false;
    double um_per_pixel = 0.0;
};

TiffCalibrationInfo detect_tiff_calibration(const std::string& path);

const char* compression_name(uint16_t code) noexcept;
const char* photometric_name(uint16_t code) noexcept;
const char* sample_format_name(uint16_t code) noexcept;

}  // namespace openfocus::native_cli
