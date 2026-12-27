#pragma once

#include <cstdint>
#include <vector>

namespace openfocus::header_scan {

enum class ScanStatus : int { Ok = 0, Unsupported = 1, Error = 2 };

struct JpegHeaderScan {
    uint32_t width = 0;
    uint32_t height = 0;
    uint8_t components = 0;
    uint8_t orientation = 1;
    bool sequential = false;
    bool single_scan = false;
    bool has_exif = false;
    std::vector<uint8_t> exif;
    bool has_icc = false;
    std::vector<uint8_t> icc;
};

// Scans a baseline 8-bit grayscale/RGB JPEG header from an open file descriptor.
// Returns Unsupported for progressive/CMYK/arithmetic layouts, malformed or
// truncated headers, and headers whose metadata exceeds the bounded scan budget.
ScanStatus scan_jpeg_fd(int fd, uint64_t file_size, bool want_exif, bool want_icc,
                        JpegHeaderScan& out);

struct TiffHeaderScan {
    bool big_endian = false;
    uint32_t width = 0;
    uint32_t height = 0;
    uint16_t photometric = 0;
    uint16_t samples = 0;
    uint16_t compression = 0;
    uint16_t planar = 0;
    uint16_t fillorder = 0;
    uint32_t orientation = 1;
    uint16_t bps = 0;
    bool has_exif_tags = false;
    uint32_t ifd_offset = 0;
    bool has_icc = false;
    std::vector<uint8_t> icc;
    bool has_desc = false;
    std::vector<uint8_t> desc;
    bool has_xres = false;
    double xres = 0.0;
    uint32_t resunit = 2;
    uint64_t strip_bytes = 0;
    bool has_direct_hint = false;
    uint64_t direct_offset = 0;
};

// Scans IFD0 of a classic single-page strip TIFF (uint8/uint16 grayscale or RGB).
// Returns Unsupported for BigTIFF, multi-page, tiled, alpha/DNG, malformed or
// unsupported layouts so Python falls back to tifffile.
ScanStatus scan_tiff_fd(int fd, uint64_t file_size, bool want_metadata, bool want_icc,
                        bool want_px, bool opencv_env_clear, TiffHeaderScan& out);

}  // namespace openfocus::header_scan
