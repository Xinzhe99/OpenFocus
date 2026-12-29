#include "fast_header_scan.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <utility>

#if defined(_WIN32)
#include <io.h>
#else
#include <unistd.h>
#endif

namespace openfocus::header_scan {
namespace {

constexpr uint64_t kScanBufferLimit = 4u * 1024u * 1024u;
constexpr uint64_t kMaxTagValues = 1u << 20;
constexpr uint64_t kParallelStripMinPixels = 1u << 18;
constexpr uint64_t kOpenCvMaxDimension = 1u << 20;
constexpr uint64_t kOpenCvMaxPixels = 1u << 30;

bool host_is_big_endian() noexcept {
    const uint16_t probe = 1u;
    return *reinterpret_cast<const uint8_t*>(&probe) == 0u;
}

uint16_t read_u16(const uint8_t* p, bool be) noexcept {
    if (be) {
        return static_cast<uint16_t>((static_cast<uint16_t>(p[0]) << 8) | p[1]);
    }
    return static_cast<uint16_t>((static_cast<uint16_t>(p[1]) << 8) | p[0]);
}

uint32_t read_u32(const uint8_t* p, bool be) noexcept {
    if (be) {
        return (static_cast<uint32_t>(p[0]) << 24)
            | (static_cast<uint32_t>(p[1]) << 16)
            | (static_cast<uint32_t>(p[2]) << 8)
            | static_cast<uint32_t>(p[3]);
    }
    return (static_cast<uint32_t>(p[3]) << 24)
        | (static_cast<uint32_t>(p[2]) << 16)
        | (static_cast<uint32_t>(p[1]) << 8)
        | static_cast<uint32_t>(p[0]);
}

struct FdReader {
    int fd = -1;

    ScanStatus read_exact(uint64_t offset, uint8_t* dst, size_t len) const {
        if (len == 0u) {
            return ScanStatus::Ok;
        }
        if (offset > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
            return ScanStatus::Unsupported;
        }
#if defined(_WIN32)
        if (_lseeki64(fd, static_cast<__int64>(offset), SEEK_SET) < 0) {
            return ScanStatus::Error;
        }
        size_t got = 0u;
        while (got < len) {
            const size_t step = std::min<size_t>(len - got, 1u << 30);
            const int n = _read(fd, dst + got, static_cast<unsigned int>(step));
            if (n < 0) {
                if (errno == EINTR) {
                    continue;
                }
                return ScanStatus::Error;
            }
            if (n == 0) {
                return ScanStatus::Unsupported;
            }
            got += static_cast<size_t>(n);
        }
#else
        if (lseek(fd, static_cast<off_t>(offset), SEEK_SET) < 0) {
            return ScanStatus::Error;
        }
        size_t got = 0u;
        while (got < len) {
            const ssize_t n = ::read(fd, dst + got, len - got);
            if (n < 0) {
                if (errno == EINTR) {
                    continue;
                }
                return ScanStatus::Error;
            }
            if (n == 0) {
                return ScanStatus::Unsupported;
            }
            got += static_cast<size_t>(n);
        }
#endif
        return ScanStatus::Ok;
    }
};

struct JpegOrient {
    uint8_t orientation = 1;
};

JpegOrient parse_jpeg_orientation(const uint8_t* payload, size_t len) noexcept {
    if (len < 14u || std::memcmp(payload, "Exif\x00\x00", 6u) != 0) {
        return {};
    }
    const uint8_t* tiff = payload + 6u;
    const size_t tlen = len - 6u;
    if (tlen < 8u) {
        return {};
    }
    bool be = false;
    if (tiff[0] == 'I' && tiff[1] == 'I') {
        be = false;
    } else if (tiff[0] == 'M' && tiff[1] == 'M') {
        be = true;
    } else {
        return {};
    }
    if (read_u16(tiff + 2u, be) != 42u) {
        return {};
    }
    const uint64_t ifd0 = read_u32(tiff + 4u, be);
    if (ifd0 + 2u > tlen) {
        return {};
    }
    const uint64_t count = read_u16(tiff + static_cast<size_t>(ifd0), be);
    if (count > 256u || ifd0 + 2u + count * 12u > tlen) {
        return {};
    }
    for (uint64_t i = 0u; i < count; ++i) {
        const size_t off = static_cast<size_t>(ifd0 + 2u + i * 12u);
        const uint16_t tag = read_u16(tiff + off, be);
        const uint16_t ftype = read_u16(tiff + off + 2u, be);
        const uint32_t cnt = read_u32(tiff + off + 4u, be);
        if (tag == 274u && ftype == 3u && cnt == 1u) {
            const uint16_t value = read_u16(tiff + off + 8u, be);
            JpegOrient result;
            result.orientation = (value >= 1u && value <= 8u) ? static_cast<uint8_t>(value) : 1u;
            return result;
        }
    }
    return {};
}

bool is_jpeg_simple_marker(uint8_t code) noexcept {
    return code == 0xC4u || code == 0xDBu || code == 0xDDu || code == 0xFEu;
}

ScanStatus scan_jpeg(const FdReader& reader, uint64_t file_size, bool want_exif, bool want_icc,
                     JpegHeaderScan& out) {
    std::vector<uint8_t> buf;
    buf.reserve(65536u);

    auto ensure = [&](uint64_t need) -> ScanStatus {
        if (need > kScanBufferLimit) {
            return ScanStatus::Unsupported;
        }
        while (buf.size() < need) {
            if (buf.size() >= file_size) {
                return ScanStatus::Unsupported;
            }
            const uint64_t remaining = file_size - buf.size();
            const uint64_t want = std::max<uint64_t>(65536u, need - buf.size());
            const size_t step = static_cast<size_t>(std::min<uint64_t>(want, remaining));
            const size_t old = buf.size();
            buf.resize(old + step);
            const ScanStatus status = reader.read_exact(old, buf.data() + old, step);
            if (status != ScanStatus::Ok) {
                return status;
            }
            if (buf.size() > kScanBufferLimit) {
                return ScanStatus::Unsupported;
            }
        }
        return ScanStatus::Ok;
    };

    ScanStatus status = ensure(4u);
    if (status != ScanStatus::Ok) {
        return status;
    }
    if (buf[0] != 0xFFu || buf[1] != 0xD8u) {
        return ScanStatus::Unsupported;
    }

    uint64_t pos = 2u;
    uint32_t raw_w = 0u;
    uint32_t raw_h = 0u;
    uint8_t components = 0u;
    uint8_t orientation = 1u;
    bool sequential = false;
    bool single_scan = false;
    bool seen_exif = false;
    bool has_exif = false;
    std::vector<uint8_t> exif;
    uint8_t icc_total = 0u;
    std::array<bool, 256> icc_present{};
    std::array<std::vector<uint8_t>, 256> icc_chunks;

    while (true) {
        if (pos + 4u > buf.size()) {
            status = ensure(pos + 4u);
            if (status != ScanStatus::Ok) {
                return status;
            }
        }
        if (buf[static_cast<size_t>(pos)] != 0xFFu) {
            return ScanStatus::Unsupported;
        }
        while (pos < buf.size() && buf[static_cast<size_t>(pos)] == 0xFFu) {
            ++pos;
        }
        if (pos >= buf.size()) {
            return ScanStatus::Unsupported;
        }
        const uint8_t code = buf[static_cast<size_t>(pos)];
        ++pos;
        if (code == 0xD9u || code == 0x00u) {
            return ScanStatus::Unsupported;
        }
        if ((code >= 0xD0u && code <= 0xD7u) || code == 0x01u) {
            continue;
        }
        if (pos + 2u > buf.size()) {
            status = ensure(pos + 2u);
            if (status != ScanStatus::Ok) {
                return status;
            }
        }
        const uint16_t seg_len = static_cast<uint16_t>(
            (static_cast<uint16_t>(buf[static_cast<size_t>(pos)]) << 8)
            | buf[static_cast<size_t>(pos + 1u)]);
        if (seg_len < 2u) {
            return ScanStatus::Unsupported;
        }
        const uint64_t end = pos + seg_len;
        while (end > buf.size()) {
            status = ensure(end);
            if (status != ScanStatus::Ok) {
                return status;
            }
        }
        const size_t body_start = static_cast<size_t>(pos + 2u);
        const size_t seg_end = static_cast<size_t>(end);
        if (code == 0xDAu) {
            if (!sequential || raw_w == 0u || raw_h == 0u) {
                return ScanStatus::Unsupported;
            }
            const uint8_t ncomp = body_start < seg_end ? buf[body_start] : 0u;
            single_scan = (seg_len == 6u + 2u * static_cast<unsigned>(components) && ncomp == components);
            break;
        }
        if (code == 0xC0u || code == 0xC1u) {
            if (sequential || seg_len < 8u) {
                return ScanStatus::Unsupported;
            }
            if (buf[body_start] != 8u) {
                return ScanStatus::Unsupported;
            }
            raw_h = read_u16(buf.data() + body_start + 1u, true);
            raw_w = read_u16(buf.data() + body_start + 3u, true);
            components = buf[body_start + 5u];
            if (raw_w == 0u || raw_h == 0u || (components != 1u && components != 3u)) {
                return ScanStatus::Unsupported;
            }
            sequential = true;
        } else if (code >= 0xC2u && code <= 0xCFu && code != 0xC4u && code != 0xC8u && code != 0xCCu) {
            return ScanStatus::Unsupported;
        } else if (code == 0xE1u) {
            const size_t seg_size = seg_end - body_start;
            if (seg_size >= 6u && std::memcmp(buf.data() + body_start, "Exif\x00\x00", 6u) == 0) {
                if (!seen_exif) {
                    seen_exif = true;
                    orientation = parse_jpeg_orientation(buf.data() + body_start, seg_size).orientation;
                    if (want_exif) {
                        has_exif = true;
                        exif.assign(buf.begin() + static_cast<std::ptrdiff_t>(body_start),
                                    buf.begin() + static_cast<std::ptrdiff_t>(seg_end));
                    }
                }
            }
        } else if (code == 0xE2u) {
            const size_t seg_size = seg_end - body_start;
            if (seg_size >= 14u && std::memcmp(buf.data() + body_start, "ICC_PROFILE\x00", 12u) == 0) {
                const uint8_t seq_no = buf[body_start + 12u];
                const uint8_t total_no = buf[body_start + 13u];
                if (seq_no < 1u || total_no < 1u || seq_no > total_no) {
                    return ScanStatus::Unsupported;
                }
                if (icc_total != 0u && icc_total != total_no) {
                    return ScanStatus::Unsupported;
                }
                icc_total = total_no;
                icc_present[seq_no] = true;
                if (want_icc) {
                    icc_chunks[seq_no].assign(
                        buf.begin() + static_cast<std::ptrdiff_t>(body_start + 14u),
                        buf.begin() + static_cast<std::ptrdiff_t>(seg_end));
                }
            }
        } else if (!is_jpeg_simple_marker(code) && !(code >= 0xE0u && code <= 0xEFu)) {
            return ScanStatus::Unsupported;
        }
        pos = end;
    }

    if (!sequential || raw_w == 0u || raw_h == 0u || (components != 1u && components != 3u)) {
        return ScanStatus::Unsupported;
    }
    if (icc_total != 0u) {
        for (uint32_t seq = 1u; seq <= icc_total; ++seq) {
            if (!icc_present[seq]) {
                return ScanStatus::Unsupported;
            }
        }
    }
    out.width = raw_w;
    out.height = raw_h;
    out.components = components;
    out.orientation = orientation;
    out.sequential = sequential;
    out.single_scan = single_scan;
    out.has_exif = has_exif;
    out.exif = std::move(exif);
    out.has_icc = icc_total != 0u;
    if (want_icc && icc_total != 0u) {
        size_t total = 0u;
        for (uint32_t seq = 1u; seq <= icc_total; ++seq) {
            total += icc_chunks[seq].size();
        }
        out.icc.reserve(total);
        for (uint32_t seq = 1u; seq <= icc_total; ++seq) {
            out.icc.insert(out.icc.end(), icc_chunks[seq].begin(), icc_chunks[seq].end());
        }
    }
    return ScanStatus::Ok;
}

// --- PNG -------------------------------------------------------------------

constexpr uint64_t kPngExifLimit = 16u * 1024u * 1024u;
constexpr uint64_t kPngIccpLimit = 4u * 1024u * 1024u;
constexpr uint64_t kPngTailScanBytes = 8192u;
constexpr uint8_t kPngSignature[8] = {0x89u, 'P', 'N', 'G', '\r', '\n', 0x1Au, '\n'};
constexpr uint8_t kPngExifPrefix[6] = {'E', 'x', 'i', 'f', 0, 0};
constexpr uint8_t kPngIendChunk[12] = {
    0, 0, 0, 0, 'I', 'E', 'N', 'D', 0xAEu, 0x42u, 0x60u, 0x82u,
};

uint32_t png_crc32_update(uint32_t crc, const uint8_t* data, size_t len) noexcept {
    crc = ~crc;
    for (size_t i = 0u; i < len; ++i) {
        crc ^= data[i];
        for (int bit = 0; bit < 8; ++bit) {
            crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
        }
    }
    return ~crc;
}

bool find_png_tail_exif(const std::vector<uint8_t>& tail, std::vector<uint8_t>& payload_out) {
    if (tail.size() < 12u
            || std::memcmp(tail.data() + tail.size() - 12u, kPngIendChunk, 12u) != 0) {
        return false;
    }
    const uint64_t end_limit = tail.size() - 12u;
    uint64_t search_end = end_limit;
    while (search_end >= 8u) {
        bool found = false;
        uint64_t idx = 0u;
        for (uint64_t i = search_end - 4u;; --i) {
            if (tail[static_cast<size_t>(i)] == 'e'
                    && tail[static_cast<size_t>(i + 1u)] == 'X'
                    && tail[static_cast<size_t>(i + 2u)] == 'I'
                    && tail[static_cast<size_t>(i + 3u)] == 'f') {
                found = true;
                idx = i;
                break;
            }
            if (i == 4u) {
                break;
            }
        }
        if (!found) {
            return false;
        }
        const uint32_t chunk_len = read_u32(tail.data() + static_cast<size_t>(idx - 4u), true);
        const uint64_t payload_start = idx + 4u;
        const uint64_t payload_end = payload_start + static_cast<uint64_t>(chunk_len);
        if (payload_end + 4u <= end_limit) {
            const uint32_t expected = read_u32(tail.data() + static_cast<size_t>(payload_end), true);
            const uint32_t crc = png_crc32_update(
                png_crc32_update(0u, reinterpret_cast<const uint8_t*>("eXIf"), 4u),
                tail.data() + static_cast<size_t>(payload_start), static_cast<size_t>(chunk_len));
            if (crc == expected) {
                uint64_t pos = payload_end + 4u;
                while (pos < end_limit && pos + 8u <= end_limit) {
                    const uint32_t nxt_len = read_u32(tail.data() + static_cast<size_t>(pos), true);
                    pos += 12u + static_cast<uint64_t>(nxt_len);
                }
                if (pos == end_limit) {
                    payload_out.assign(
                        tail.begin() + static_cast<std::ptrdiff_t>(payload_start),
                        tail.begin() + static_cast<std::ptrdiff_t>(payload_end));
                    return true;
                }
            }
        }
        search_end = idx;
    }
    return false;
}

ScanStatus scan_png(const FdReader& reader, uint64_t file_size, bool want_exif, bool want_icc,
                    PngHeaderScan& out) {
    if (file_size < 33u) {
        return ScanStatus::Unsupported;
    }
    std::vector<uint8_t> buf(static_cast<size_t>(std::min<uint64_t>(8192u, file_size)));
    ScanStatus status = reader.read_exact(0u, buf.data(), buf.size());
    if (status != ScanStatus::Ok) {
        return status;
    }
    if (buf.size() < 33u || std::memcmp(buf.data(), kPngSignature, 8u) != 0) {
        return ScanStatus::Unsupported;
    }
    if (read_u32(buf.data() + 8u, true) != 13u || std::memcmp(buf.data() + 12u, "IHDR", 4u) != 0) {
        return ScanStatus::Unsupported;
    }
    const uint32_t raw_w = read_u32(buf.data() + 16u, true);
    const uint32_t raw_h = read_u32(buf.data() + 20u, true);
    const uint8_t bit_depth = buf[24u];
    const uint8_t color_type = buf[25u];
    const uint8_t comp = buf[26u];
    const uint8_t flt_m = buf[27u];
    const uint8_t interlace = buf[28u];
    if (raw_w == 0u || raw_h == 0u || (bit_depth != 8u && bit_depth != 16u)
            || (color_type != 0u && color_type != 2u) || comp != 0u || flt_m != 0u
            || (interlace != 0u && interlace != 1u)) {
        return ScanStatus::Unsupported;
    }

    auto read_cached = [&](uint64_t offset, uint64_t length, uint8_t* dst) -> ScanStatus {
        if (length == 0u) {
            return ScanStatus::Ok;
        }
        if (offset <= buf.size() && length <= buf.size() - offset) {
            std::memcpy(dst, buf.data() + static_cast<size_t>(offset), static_cast<size_t>(length));
            return ScanStatus::Ok;
        }
        return reader.read_exact(offset, dst, static_cast<size_t>(length));
    };

    uint64_t file_off = 33u;
    bool saw_idat = false;
    uint64_t idat_next_off = 0u;
    uint8_t orientation = 1u;
    bool exif_payload_set = false;
    std::vector<uint8_t> exif;
    bool has_icc = false;
    std::vector<uint8_t> icc_chunk;
    while (file_off <= file_size && file_size - file_off >= 8u) {
        uint8_t hdr[8];
        if (read_cached(file_off, 8u, hdr) != ScanStatus::Ok) {
            return ScanStatus::Unsupported;
        }
        const uint32_t length = read_u32(hdr, true);
        const uint64_t data_off = file_off + 8u;
        const uint64_t next_off = data_off + static_cast<uint64_t>(length) + 4u;
        if (next_off > file_size) {
            return ScanStatus::Unsupported;
        }
        if (std::memcmp(hdr + 4u, "IDAT", 4u) == 0) {
            saw_idat = true;
            idat_next_off = next_off;
            break;
        }
        if (std::memcmp(hdr + 4u, "tRNS", 4u) == 0
                || std::memcmp(hdr + 4u, "acTL", 4u) == 0
                || std::memcmp(hdr + 4u, "IEND", 4u) == 0) {
            return ScanStatus::Unsupported;
        }
        if (std::memcmp(hdr + 4u, "eXIf", 4u) == 0) {
            if (static_cast<uint64_t>(length) > kPngExifLimit) {
                return ScanStatus::Unsupported;  // Python raises SourceExifTooLarge
            }
            std::vector<uint8_t> payload(static_cast<size_t>(length));
            if (read_cached(data_off, static_cast<uint64_t>(length), payload.data())
                    != ScanStatus::Ok) {
                return ScanStatus::Unsupported;
            }
            std::vector<uint8_t> prefixed;
            prefixed.reserve(payload.size() + 6u);
            prefixed.insert(prefixed.end(), kPngExifPrefix, kPngExifPrefix + 6u);
            prefixed.insert(prefixed.end(), payload.begin(), payload.end());
            orientation = parse_jpeg_orientation(prefixed.data(), prefixed.size()).orientation;
            if (want_exif && !exif_payload_set) {
                exif = std::move(prefixed);
                exif_payload_set = true;
            }
        } else if (std::memcmp(hdr + 4u, "iCCP", 4u) == 0 && want_icc) {
            if (static_cast<uint64_t>(length) > kPngIccpLimit || has_icc) {
                return ScanStatus::Unsupported;  // Python re-scan handles these
            }
            std::vector<uint8_t> chunk(static_cast<size_t>(length));
            if (read_cached(data_off, static_cast<uint64_t>(length), chunk.data())
                    != ScanStatus::Ok) {
                return ScanStatus::Unsupported;
            }
            icc_chunk = std::move(chunk);
            has_icc = true;
        }
        file_off = next_off;
    }
    if (!saw_idat) {
        return ScanStatus::Unsupported;
    }
    if (!exif_payload_set && orientation == 1u && idat_next_off < file_size - 12u) {
        uint64_t tail_start = idat_next_off;
        if (file_size > kPngTailScanBytes && file_size - kPngTailScanBytes > tail_start) {
            tail_start = file_size - kPngTailScanBytes;
        }
        std::vector<uint8_t> tail(static_cast<size_t>(file_size - tail_start));
        if (reader.read_exact(tail_start, tail.data(), tail.size()) != ScanStatus::Ok) {
            return ScanStatus::Unsupported;
        }
        std::vector<uint8_t> tail_payload;
        if (find_png_tail_exif(tail, tail_payload)) {
            std::vector<uint8_t> prefixed;
            prefixed.reserve(tail_payload.size() + 6u);
            prefixed.insert(prefixed.end(), kPngExifPrefix, kPngExifPrefix + 6u);
            prefixed.insert(prefixed.end(), tail_payload.begin(), tail_payload.end());
            orientation = parse_jpeg_orientation(prefixed.data(), prefixed.size()).orientation;
            if (want_exif) {
                exif = std::move(prefixed);
                exif_payload_set = true;
            }
        }
    }

    out.width = raw_w;
    out.height = raw_h;
    out.bit_depth = bit_depth;
    out.color_type = color_type;
    out.orientation = orientation;
    out.has_exif = exif_payload_set;
    out.exif = std::move(exif);
    out.has_icc = has_icc;
    out.icc_chunk = std::move(icc_chunk);
    return ScanStatus::Ok;
}

DngStatus scan_dng_tiff(const FdReader& reader, uint64_t file_size) {
    if (file_size < 8u) {
        return DngStatus::No;
    }
    uint8_t hdr[8];
    if (reader.read_exact(0u, hdr, 8u) != ScanStatus::Ok) {
        return DngStatus::No;
    }
    bool be = false;
    if (hdr[0] == 'I' && hdr[1] == 'I') {
        be = false;
    } else if (hdr[0] == 'M' && hdr[1] == 'M') {
        be = true;
    } else {
        return DngStatus::No;
    }
    if (read_u16(hdr + 2u, be) != 42u) {
        return DngStatus::Fallback;
    }
    const uint32_t ifd_off = read_u32(hdr + 4u, be);
    if (ifd_off < 8u) {
        return DngStatus::No;
    }
    uint8_t cnt[2];
    if (reader.read_exact(static_cast<uint64_t>(ifd_off), cnt, 2u) != ScanStatus::Ok) {
        return DngStatus::No;
    }
    const uint32_t n_entries = read_u16(cnt, be);
    if (n_entries == 0u || n_entries > 256u) {
        return DngStatus::Fallback;
    }
    std::vector<uint8_t> entries(static_cast<size_t>(n_entries) * 12u);
    if (reader.read_exact(static_cast<uint64_t>(ifd_off) + 2u, entries.data(), entries.size())
            != ScanStatus::Ok) {
        return DngStatus::No;
    }
    for (uint32_t i = 0u; i < n_entries; ++i) {
        if (read_u16(entries.data() + static_cast<size_t>(i) * 12u, be) == 50706u) {
            return DngStatus::Yes;
        }
    }
    return DngStatus::No;
}

// --- TIFF -------------------------------------------------------------------

struct RawTag {
    uint16_t ftype = 0;
    uint32_t count = 0;
    uint8_t value[4]{};
};

size_t tiff_type_size(uint16_t ftype) noexcept {
    switch (ftype) {
        case 1u:
        case 2u:
        case 6u:
        case 7u:
            return 1u;
        case 3u:
        case 8u:
            return 2u;
        case 4u:
        case 9u:
        case 11u:
            return 4u;
        case 5u:
        case 10u:
        case 12u:
            return 8u;
        default:
            return 0u;
    }
}

enum class ValueKind { None, Bytes, Str, Shorts, Longs, Rationals };

struct TagValue {
    ValueKind kind = ValueKind::None;
    std::vector<uint8_t> raw;
    std::vector<uint64_t> ints;
    std::vector<std::pair<uint32_t, uint32_t>> rationals;
};

TagValue read_tiff_values(const FdReader& reader, const RawTag& tag, bool be, uint64_t file_size,
                          ScanStatus& status) {
    TagValue result;
    const size_t esize = tiff_type_size(tag.ftype);
    if (esize == 0u || tag.count == 0u || tag.count > kMaxTagValues) {
        return result;
    }
    const uint64_t total = static_cast<uint64_t>(esize) * tag.count;
    const uint8_t* ptr = nullptr;
    std::vector<uint8_t> storage;
    if (total <= 4u) {
        ptr = tag.value;
    } else {
        const uint64_t offset = read_u32(tag.value, be);
        if (offset > file_size || total > file_size - offset) {
            return result;
        }
        storage.resize(static_cast<size_t>(total));
        status = reader.read_exact(offset, storage.data(), storage.size());
        if (status != ScanStatus::Ok) {
            return result;
        }
        ptr = storage.data();
    }
    switch (tag.ftype) {
        case 1u:
        case 7u:
            result.kind = ValueKind::Bytes;
            result.raw.assign(ptr, ptr + static_cast<size_t>(total));
            return result;
        case 2u: {
            size_t len = static_cast<size_t>(total);
            while (len > 0u && ptr[len - 1u] == 0u) {
                --len;
            }
            result.kind = ValueKind::Str;
            result.raw.assign(ptr, ptr + len);
            return result;
        }
        case 3u:
            result.kind = ValueKind::Shorts;
            result.ints.reserve(static_cast<size_t>(tag.count));
            for (uint32_t i = 0u; i < tag.count; ++i) {
                result.ints.push_back(read_u16(ptr + static_cast<size_t>(i) * 2u, be));
            }
            return result;
        case 4u:
            result.kind = ValueKind::Longs;
            result.ints.reserve(static_cast<size_t>(tag.count));
            for (uint32_t i = 0u; i < tag.count; ++i) {
                result.ints.push_back(read_u32(ptr + static_cast<size_t>(i) * 4u, be));
            }
            return result;
        case 5u:
            result.kind = ValueKind::Rationals;
            result.rationals.reserve(static_cast<size_t>(tag.count));
            for (uint32_t i = 0u; i < tag.count; ++i) {
                const uint8_t* p = ptr + static_cast<size_t>(i) * 8u;
                result.rationals.emplace_back(read_u32(p, be), read_u32(p + 4u, be));
            }
            return result;
        default:
            return result;
    }
}

struct OptInt {
    bool present = false;
    bool valid = false;
    int64_t value = 0;
};

OptInt read_tiff_int(const FdReader& reader, const std::map<uint16_t, RawTag>& tags, uint16_t tag_id,
                     bool be, uint64_t file_size, ScanStatus& status) {
    OptInt result;
    const auto it = tags.find(tag_id);
    if (it == tags.end()) {
        return result;
    }
    result.present = true;
    const TagValue value = read_tiff_values(reader, it->second, be, file_size, status);
    if (status != ScanStatus::Ok) {
        return result;
    }
    if (value.kind == ValueKind::Shorts || value.kind == ValueKind::Longs) {
        if (value.ints.size() == 1u) {
            result.valid = true;
            result.value = static_cast<int64_t>(value.ints[0]);
        }
        return result;
    }
    if (value.kind == ValueKind::Rationals && value.rationals.size() == 1u) {
        // Python int() on a rational tuple raises TypeError and falls back.
        status = ScanStatus::Unsupported;
    }
    return result;
}

bool is_exif_tag(uint16_t tag) noexcept {
    switch (tag) {
        case 270u:
        case 271u:
        case 272u:
        case 274u:
        case 282u:
        case 283u:
        case 296u:
        case 305u:
        case 306u:
        case 315u:
        case 33432u:
        case 34665u:
        case 34853u:
            return true;
        default:
            return false;
    }
}

ScanStatus scan_tiff(const FdReader& reader, uint64_t file_size, bool want_metadata, bool want_icc,
                     bool want_px, bool opencv_env_clear, TiffHeaderScan& out) {
    if (file_size < 8u) {
        return ScanStatus::Unsupported;
    }
    uint8_t hdr[8]{};
    ScanStatus status = reader.read_exact(0u, hdr, 8u);
    if (status != ScanStatus::Ok) {
        return status;
    }
    bool be = false;
    if (hdr[0] == 'I' && hdr[1] == 'I') {
        be = false;
    } else if (hdr[0] == 'M' && hdr[1] == 'M') {
        be = true;
    } else {
        return ScanStatus::Unsupported;
    }
    if (read_u16(hdr + 2u, be) != 42u) {
        return ScanStatus::Unsupported;
    }
    const uint64_t ifd_off = read_u32(hdr + 4u, be);
    if (ifd_off < 8u || ifd_off + 2u > file_size) {
        return ScanStatus::Unsupported;
    }
    uint8_t cnt_raw[2]{};
    status = reader.read_exact(ifd_off, cnt_raw, 2u);
    if (status != ScanStatus::Ok) {
        return status;
    }
    const uint32_t n_entries = read_u16(cnt_raw, be);
    if (n_entries == 0u || n_entries > 256u
            || ifd_off + 2u + static_cast<uint64_t>(n_entries) * 12u + 4u > file_size) {
        return ScanStatus::Unsupported;
    }
    std::vector<uint8_t> table(static_cast<size_t>(n_entries) * 12u + 4u);
    status = reader.read_exact(ifd_off + 2u, table.data(), table.size());
    if (status != ScanStatus::Ok) {
        return status;
    }
    if (read_u32(table.data() + static_cast<size_t>(n_entries) * 12u, be) != 0u) {
        return ScanStatus::Unsupported;  // multi-page -> tifffile
    }
    std::map<uint16_t, RawTag> tags;
    for (uint32_t i = 0u; i < n_entries; ++i) {
        const uint8_t* ep = table.data() + static_cast<size_t>(i) * 12u;
        const uint16_t tag_id = read_u16(ep, be);
        if (tag_id == 322u || tag_id == 323u || tag_id == 324u || tag_id == 325u
                || tag_id == 338u || tag_id == 50706u) {
            return ScanStatus::Unsupported;
        }
        RawTag raw{};
        raw.ftype = read_u16(ep + 2u, be);
        raw.count = read_u32(ep + 4u, be);
        std::memcpy(raw.value, ep + 8u, 4u);
        tags[tag_id] = raw;
    }

    OptInt o_w = read_tiff_int(reader, tags, 256u, be, file_size, status);
    if (status != ScanStatus::Ok) return status;
    OptInt o_h = read_tiff_int(reader, tags, 257u, be, file_size, status);
    if (status != ScanStatus::Ok) return status;
    if (!o_w.valid || !o_h.valid || o_w.value <= 0 || o_h.value <= 0) {
        return ScanStatus::Unsupported;
    }
    if (o_w.value > std::numeric_limits<uint32_t>::max()
            || o_h.value > std::numeric_limits<uint32_t>::max()) {
        return ScanStatus::Unsupported;
    }
    const uint32_t raw_w = static_cast<uint32_t>(o_w.value);
    const uint32_t raw_h = static_cast<uint32_t>(o_h.value);

    auto defaulted = [&](uint16_t tag_id, int64_t defval, bool& ok) -> int64_t {
        OptInt result = read_tiff_int(reader, tags, tag_id, be, file_size, status);
        if (status != ScanStatus::Ok) {
            ok = false;
            return defval;
        }
        if (!result.present) {
            ok = true;
            return defval;
        }
        ok = result.valid;
        return result.valid ? result.value : 0;
    };

    bool ok = true;
    const OptInt photometric_opt = read_tiff_int(reader, tags, 262u, be, file_size, status);
    if (status != ScanStatus::Ok) return status;
    if (!photometric_opt.present || !photometric_opt.valid) {
        return ScanStatus::Unsupported;
    }
    const int64_t photometric = photometric_opt.value;
    if (!(photometric == 0 || photometric == 1 || photometric == 2)) {
        return ScanStatus::Unsupported;
    }
    const int64_t samples = defaulted(277u, 1, ok);
    if (!ok || samples != (photometric == 2 ? 3 : 1)) {
        return ScanStatus::Unsupported;
    }
    const int64_t compression = defaulted(259u, 1, ok);
    if (!ok || !(compression == 1 || compression == 5 || compression == 8
                 || compression == 32946 || compression == 32773)) {
        return ScanStatus::Unsupported;
    }
    const int64_t planar = defaulted(284u, 1, ok);
    if (!ok || planar != 1) {
        return ScanStatus::Unsupported;
    }
    const int64_t fillorder = defaulted(266u, 1, ok);
    if (!ok || fillorder != 1) {
        return ScanStatus::Unsupported;
    }
    const int64_t orientation = defaulted(274u, 1, ok);
    if (!ok) {
        return ScanStatus::Unsupported;
    }

    const auto bps_it = tags.find(258u);
    if (bps_it == tags.end()) {
        return ScanStatus::Unsupported;
    }
    const TagValue bps_vals = read_tiff_values(reader, bps_it->second, be, file_size, status);
    if (status != ScanStatus::Ok) return status;
    if ((bps_vals.kind != ValueKind::Shorts && bps_vals.kind != ValueKind::Longs)
            || bps_vals.ints.size() != static_cast<size_t>(samples)) {
        return ScanStatus::Unsupported;
    }
    for (uint64_t v : bps_vals.ints) {
        if (v != bps_vals.ints[0]) {
            return ScanStatus::Unsupported;
        }
    }
    if (bps_vals.ints[0] != 8u && bps_vals.ints[0] != 16u) {
        return ScanStatus::Unsupported;
    }
    const uint16_t bps = static_cast<uint16_t>(bps_vals.ints[0]);

    if (const auto sf_it = tags.find(339u); sf_it != tags.end()) {
        const TagValue sf_vals = read_tiff_values(reader, sf_it->second, be, file_size, status);
        if (status != ScanStatus::Ok) return status;
        if (sf_vals.kind != ValueKind::Shorts && sf_vals.kind != ValueKind::Longs) {
            return ScanStatus::Unsupported;
        }
        for (uint64_t v : sf_vals.ints) {
            if (v != 1u) {
                return ScanStatus::Unsupported;
            }
        }
    }

    const auto off_it = tags.find(273u);
    const auto cnt_it = tags.find(279u);
    if (off_it == tags.end() || cnt_it == tags.end()) {
        return ScanStatus::Unsupported;
    }
    const TagValue off_vals = read_tiff_values(reader, off_it->second, be, file_size, status);
    if (status != ScanStatus::Ok) return status;
    const TagValue cnt_vals = read_tiff_values(reader, cnt_it->second, be, file_size, status);
    if (status != ScanStatus::Ok) return status;
    if ((off_vals.kind != ValueKind::Shorts && off_vals.kind != ValueKind::Longs)
            || (cnt_vals.kind != ValueKind::Shorts && cnt_vals.kind != ValueKind::Longs)
            || off_vals.ints.empty() || off_vals.ints.size() != cnt_vals.ints.size()) {
        return ScanStatus::Unsupported;
    }
    const std::vector<uint64_t>& offsets = off_vals.ints;
    const std::vector<uint64_t>& counts = cnt_vals.ints;

    int64_t rows_per_strip = defaulted(278u, static_cast<int64_t>(raw_h), ok);
    if (!ok || rows_per_strip < 1) {
        return ScanStatus::Unsupported;
    }
    const uint64_t rps = static_cast<uint64_t>(rows_per_strip);

    // Predictor: a malformed tag only disables the direct hint in Python.
    OptInt predictor_opt = read_tiff_int(reader, tags, 317u, be, file_size, status);
    if (status != ScanStatus::Ok) return status;
    const bool predictor_is_one = !predictor_opt.present
        || (predictor_opt.valid && predictor_opt.value == 1);

    const auto checked_add_u64 = [](uint64_t a, uint64_t b, uint64_t& out) -> bool {
        if (a > std::numeric_limits<uint64_t>::max() - b) {
            return false;
        }
        out = a + b;
        return true;
    };
    const auto checked_mul_u64 = [](uint64_t a, uint64_t b, uint64_t& out) -> bool {
        if (a != 0u && b > std::numeric_limits<uint64_t>::max() / a) {
            return false;
        }
        out = a * b;
        return true;
    };

    uint64_t strip_bytes = 0u;
    const bool compressed = compression == 5 || compression == 8
        || compression == 32946 || compression == 32773;
    if (orientation == 1 && (photometric == 1 || photometric == 2) && compressed) {
        const uint64_t strips = (static_cast<uint64_t>(raw_h) + rps - 1u) / rps;
        const uint64_t pixels = static_cast<uint64_t>(raw_w) * static_cast<uint64_t>(raw_h);
        const uint64_t max_dim = std::max<uint64_t>(raw_w, raw_h);
        const bool limits = opencv_env_clear && max_dim <= kOpenCvMaxDimension
            && pixels <= kOpenCvMaxPixels;
        if (pixels >= kParallelStripMinPixels && limits && strips >= 4u
                && offsets.size() == strips) {
            bool valid_strips = true;
            bool overflow = false;
            uint64_t total = 0u;
            for (size_t i = 0u; i < offsets.size(); ++i) {
                const uint64_t o = offsets[i];
                const uint64_t c = counts[i];
                if (o == 0u || c == 0u || o > file_size || c > file_size - o) {
                    valid_strips = false;
                    break;
                }
                if (!checked_add_u64(total, c, total)) {
                    overflow = true;
                    break;
                }
            }
            if (valid_strips) {
                if (overflow) {
                    return ScanStatus::Unsupported;
                }
                strip_bytes = total;
            }
        }
    }

    bool has_direct_hint = false;
    uint64_t direct_offset = 0u;
    const bool native_endian = (be == host_is_big_endian());
    if (orientation == 1 && compression == 1 && predictor_is_one
            && photometric == 2 && samples == 3 && (bps == 8u || native_endian)) {
        const uint64_t itemsize = bps == 8u ? 1u : 2u;
        uint64_t expected = 0u;
        const bool expected_ok =
            checked_mul_u64(static_cast<uint64_t>(raw_h), static_cast<uint64_t>(raw_w), expected)
            && checked_mul_u64(expected, 3u * itemsize, expected);
        const uint64_t first_off = offsets[0];
        uint64_t total = 0u;
        bool total_ok = true;
        for (uint64_t c : counts) {
            if (!checked_add_u64(total, c, total)) {
                total_ok = false;
                break;
            }
        }
        bool contiguous = true;
        for (size_t i = 0u; i + 1u < offsets.size(); ++i) {
            uint64_t next_off = 0u;
            if (!checked_add_u64(offsets[i], counts[i], next_off) || next_off != offsets[i + 1u]) {
                contiguous = false;
                break;
            }
        }
        if (expected_ok && total_ok && first_off > 0u
                && first_off <= file_size && expected <= file_size - first_off
                && total == expected && contiguous) {
            has_direct_hint = true;
            direct_offset = first_off;
        }
    }

    bool has_icc = false;
    std::vector<uint8_t> icc;
    if ((want_metadata || want_icc)) {
        if (const auto icc_it = tags.find(34675u); icc_it != tags.end()) {
            TagValue iv = read_tiff_values(reader, icc_it->second, be, file_size, status);
            if (status != ScanStatus::Ok) return status;
            if (iv.kind != ValueKind::Bytes) {
                return ScanStatus::Unsupported;
            }
            has_icc = true;
            icc = std::move(iv.raw);
        }
    }

    bool has_desc = false;
    std::vector<uint8_t> desc;
    bool has_xres = false;
    double xres = 0.0;
    uint32_t resunit = 2u;
    if (want_px) {
        if (const auto d_it = tags.find(270u); d_it != tags.end()) {
            const TagValue dv = read_tiff_values(reader, d_it->second, be, file_size, status);
            if (status != ScanStatus::Ok) return status;
            if (dv.kind == ValueKind::Str) {
                has_desc = true;
                desc = dv.raw;
            }
        }
        if (const auto x_it = tags.find(282u); x_it != tags.end()) {
            const TagValue xv = read_tiff_values(reader, x_it->second, be, file_size, status);
            if (status != ScanStatus::Ok) return status;
            if ((xv.kind == ValueKind::Shorts || xv.kind == ValueKind::Longs) && !xv.ints.empty()) {
                has_xres = true;
                xres = static_cast<double>(xv.ints[0]);
            } else if (xv.kind == ValueKind::Rationals && !xv.rationals.empty()) {
                const auto [num, den] = xv.rationals[0];
                if (den != 0u) {
                    has_xres = true;
                    xres = static_cast<double>(num) / static_cast<double>(den);
                }
            }
        }
        OptInt ru = read_tiff_int(reader, tags, 296u, be, file_size, status);
        if (status != ScanStatus::Ok) return status;
        if (ru.present && ru.valid) {
            resunit = static_cast<uint32_t>(ru.value);
        }
    }

    out.big_endian = be;
    out.width = raw_w;
    out.height = raw_h;
    out.photometric = static_cast<uint16_t>(photometric);
    out.samples = static_cast<uint16_t>(samples);
    out.compression = static_cast<uint16_t>(compression);
    out.planar = static_cast<uint16_t>(planar);
    out.fillorder = static_cast<uint16_t>(fillorder);
    out.orientation = static_cast<uint32_t>(orientation);
    out.bps = bps;
    out.has_exif_tags = false;
    for (const auto& [tag_id, _] : tags) {
        if (is_exif_tag(tag_id)) {
            out.has_exif_tags = true;
            break;
        }
    }
    out.ifd_offset = static_cast<uint32_t>(ifd_off);
    out.has_icc = has_icc;
    out.icc = std::move(icc);
    out.has_desc = has_desc;
    out.desc = std::move(desc);
    out.has_xres = has_xres;
    out.xres = xres;
    out.resunit = resunit;
    out.strip_bytes = strip_bytes;
    out.has_direct_hint = has_direct_hint;
    out.direct_offset = direct_offset;
    return ScanStatus::Ok;
}

}  // namespace

ScanStatus scan_jpeg_fd(int fd, uint64_t file_size, bool want_exif, bool want_icc,
                        JpegHeaderScan& out) {
    const FdReader reader{fd};
    return scan_jpeg(reader, file_size, want_exif, want_icc, out);
}

ScanStatus scan_png_fd(int fd, uint64_t file_size, bool want_exif, bool want_icc,
                       PngHeaderScan& out) {
    const FdReader reader{fd};
    return scan_png(reader, file_size, want_exif, want_icc, out);
}

DngStatus scan_dng_tiff_fd(int fd, uint64_t file_size) {
    const FdReader reader{fd};
    return scan_dng_tiff(reader, file_size);
}

ScanStatus scan_tiff_fd(int fd, uint64_t file_size, bool want_metadata, bool want_icc,
                        bool want_px, bool opencv_env_clear, TiffHeaderScan& out) {
    const FdReader reader{fd};
    return scan_tiff(reader, file_size, want_metadata, want_icc, want_px, opencv_env_clear, out);
}

}  // namespace openfocus::header_scan
