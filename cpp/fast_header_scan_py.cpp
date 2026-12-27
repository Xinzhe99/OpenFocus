#include "fast_header_scan_py.hpp"

#include "fast_header_scan.hpp"

#include <cstdint>
#include <vector>

namespace openfocus {
namespace {

namespace nb = nanobind;

nb::bytes to_bytes(const std::vector<std::uint8_t>& data) {
    if (data.empty()) {
        return nb::bytes("", 0);
    }
    return nb::bytes(reinterpret_cast<const char*>(data.data()), data.size());
}

nb::object of_fast_scan_jpeg_header_py(int fd, std::uint64_t file_size, bool want_exif,
                                       bool want_icc) {
    header_scan::JpegHeaderScan scan{};
    header_scan::ScanStatus status;
    {
        nb::gil_scoped_release release;
        status = header_scan::scan_jpeg_fd(fd, file_size, want_exif, want_icc, scan);
    }
    if (status != header_scan::ScanStatus::Ok) {
        return nb::none();
    }
    return nb::make_tuple(
        scan.width, scan.height, static_cast<unsigned int>(scan.components),
        static_cast<unsigned int>(scan.orientation), scan.sequential, scan.single_scan,
        scan.has_exif, to_bytes(scan.exif), scan.has_icc, to_bytes(scan.icc));
}

nb::object of_fast_scan_png_header_py(int fd, std::uint64_t file_size, bool want_exif,
                                      bool want_icc) {
    header_scan::PngHeaderScan scan{};
    header_scan::ScanStatus status;
    {
        nb::gil_scoped_release release;
        status = header_scan::scan_png_fd(fd, file_size, want_exif, want_icc, scan);
    }
    if (status != header_scan::ScanStatus::Ok) {
        return nb::none();
    }
    return nb::make_tuple(
        scan.width, scan.height, static_cast<unsigned int>(scan.bit_depth),
        static_cast<unsigned int>(scan.color_type),
        static_cast<unsigned int>(scan.orientation), scan.has_exif, to_bytes(scan.exif),
        scan.has_icc, to_bytes(scan.icc_chunk));
}

nb::object of_fast_is_dng_tiff_py(int fd, std::uint64_t file_size) {
    header_scan::DngStatus status;
    {
        nb::gil_scoped_release release;
        status = header_scan::scan_dng_tiff_fd(fd, file_size);
    }
    if (status == header_scan::DngStatus::Fallback) {
        return nb::none();
    }
    return nb::bool_(status == header_scan::DngStatus::Yes);
}

nb::object of_fast_scan_tiff_header_py(int fd, std::uint64_t file_size, bool want_metadata,
                                       bool want_icc, bool want_px, bool opencv_env_clear) {
    header_scan::TiffHeaderScan scan{};
    header_scan::ScanStatus status;
    {
        nb::gil_scoped_release release;
        status = header_scan::scan_tiff_fd(fd, file_size, want_metadata, want_icc, want_px,
                                           opencv_env_clear, scan);
    }
    if (status != header_scan::ScanStatus::Ok) {
        return nb::none();
    }
    return nb::make_tuple(
        scan.big_endian, scan.width, scan.height, static_cast<unsigned int>(scan.photometric),
        static_cast<unsigned int>(scan.samples), static_cast<unsigned int>(scan.compression),
        static_cast<unsigned int>(scan.planar), static_cast<unsigned int>(scan.fillorder),
        scan.orientation, static_cast<unsigned int>(scan.bps), scan.has_exif_tags,
        scan.ifd_offset, scan.has_icc, to_bytes(scan.icc), scan.has_desc, to_bytes(scan.desc),
        scan.has_xres, scan.xres, scan.resunit, scan.strip_bytes, scan.has_direct_hint,
        scan.direct_offset);
}

}  // namespace

void register_fast_header_scan(nb::module_& m) {
    m.def("of_fast_scan_jpeg_header", &of_fast_scan_jpeg_header_py,
          nb::arg("fd"), nb::arg("file_size"), nb::arg("want_exif"), nb::arg("want_icc"));
    m.def("of_fast_scan_tiff_header", &of_fast_scan_tiff_header_py,
          nb::arg("fd"), nb::arg("file_size"), nb::arg("want_metadata"), nb::arg("want_icc"),
          nb::arg("want_px"), nb::arg("opencv_env_clear"));
    m.def("of_fast_scan_png_header", &of_fast_scan_png_header_py,
          nb::arg("fd"), nb::arg("file_size"), nb::arg("want_exif"), nb::arg("want_icc"));
    m.def("of_fast_is_dng_tiff", &of_fast_is_dng_tiff_py,
          nb::arg("fd"), nb::arg("file_size"));
}

}  // namespace openfocus
