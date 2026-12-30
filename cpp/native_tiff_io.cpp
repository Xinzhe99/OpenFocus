#include "native_tiff_io.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <process.h>
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace openfocus::native_cli {
namespace {

constexpr uint16_t kTypeByte = 1;
constexpr uint16_t kTypeAscii = 2;
constexpr uint16_t kTypeShort = 3;
constexpr uint16_t kTypeLong = 4;
constexpr uint16_t kTypeRational = 5;
constexpr uint16_t kTypeSByte = 6;
constexpr uint16_t kTypeUndefined = 7;
constexpr uint16_t kTypeSShort = 8;
constexpr uint16_t kTypeSLong = 9;
constexpr uint16_t kTypeSRational = 10;
constexpr uint16_t kTypeFloat = 11;
constexpr uint16_t kTypeDouble = 12;
constexpr uint16_t kTypeLong8 = 16;
constexpr uint16_t kTypeSLong8 = 17;
constexpr uint16_t kTypeIfd8 = 18;

constexpr uint16_t kTagImageWidth = 256;
constexpr uint16_t kTagImageLength = 257;
constexpr uint16_t kTagBitsPerSample = 258;
constexpr uint16_t kTagCompression = 259;
constexpr uint16_t kTagPhotometric = 262;
constexpr uint16_t kTagFillOrder = 266;
constexpr uint16_t kTagNewSubfileType = 254;
constexpr uint16_t kTagSubfileType = 255;
constexpr uint16_t kTagStripOffsets = 273;
constexpr uint16_t kTagXResolution = 282;
constexpr uint16_t kTagYResolution = 283;
constexpr uint16_t kTagOrientation = 274;
constexpr uint16_t kTagSamplesPerPixel = 277;
constexpr uint16_t kTagRowsPerStrip = 278;
constexpr uint16_t kTagStripByteCounts = 279;
constexpr uint16_t kTagPlanarConfig = 284;
constexpr uint16_t kTagResolutionUnit = 296;
constexpr uint16_t kTagSoftware = 305;
constexpr uint16_t kTagPredictor = 317;
constexpr uint16_t kTagTileWidth = 322;
constexpr uint16_t kTagTileLength = 323;
constexpr uint16_t kTagTileOffsets = 324;
constexpr uint16_t kTagTileByteCounts = 325;
constexpr uint16_t kTagExtraSamples = 338;
constexpr uint16_t kTagSampleFormat = 339;

bool host_is_big_endian() noexcept {
    const uint16_t probe = 1u;
    return *reinterpret_cast<const uint8_t*>(&probe) == 0u;
}

bool host_is_little_endian() noexcept {
    const uint16_t probe = 1u;
    return *reinterpret_cast<const uint8_t*>(&probe) == 1u;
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

uint64_t read_u64(const uint8_t* p, bool be) noexcept {
    if (be) {
        return (static_cast<uint64_t>(read_u32(p, true)) << 32)
            | static_cast<uint64_t>(read_u32(p + 4, true));
    }
    return (static_cast<uint64_t>(read_u32(p + 4, false)) << 32)
        | static_cast<uint64_t>(read_u32(p, false));
}

size_t tiff_type_size(uint16_t ftype) noexcept {
    switch (ftype) {
        case kTypeByte:
        case kTypeAscii:
        case kTypeSByte:
        case kTypeUndefined:
            return 1u;
        case kTypeShort:
        case kTypeSShort:
            return 2u;
        case kTypeLong:
        case kTypeSLong:
        case kTypeFloat:
            return 4u;
        case kTypeRational:
        case kTypeSRational:
        case kTypeDouble:
        case kTypeLong8:
        case kTypeSLong8:
        case kTypeIfd8:
            return 8u;
        default:
            return 0u;
    }
}

struct RawTag {
    uint16_t ftype = 0;
    uint64_t count = 0;
    uint8_t inline_bytes[8]{};
};

void read_exact(std::ifstream& in, uint64_t offset, uint8_t* dst, size_t len,
                const std::string& path) {
    if (len == 0u) {
        return;
    }
    if (offset > static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max())) {
        throw std::runtime_error("TIFF offset out of range: '" + path + "'");
    }
    in.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    if (!in) {
        throw std::runtime_error("TIFF seek failed: '" + path + "'");
    }
    in.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(len));
    if (static_cast<size_t>(in.gcount()) != len) {
        throw std::runtime_error("TIFF truncated read: '" + path + "'");
    }
}

std::vector<uint64_t> read_uint_tag_values(
    std::ifstream& in,
    const RawTag& tag,
    bool be,
    bool bigtiff,
    uint64_t file_size,
    const std::string& path
) {
    const size_t elem_size = tiff_type_size(tag.ftype);
    if (elem_size == 0u) {
        throw std::runtime_error("TIFF unsupported tag type in '" + path + "'");
    }
    if (tag.ftype != kTypeByte && tag.ftype != kTypeShort && tag.ftype != kTypeLong
            && tag.ftype != kTypeLong8 && tag.ftype != kTypeIfd8) {
        throw std::runtime_error("TIFF unexpected non-integer tag type in '" + path + "'");
    }
    constexpr uint64_t kMaxTagValues = 1u << 22;
    if (tag.count > kMaxTagValues) {
        throw std::runtime_error("TIFF tag array count exceeds limit in '" + path + "'");
    }
    if (tag.count > std::numeric_limits<uint64_t>::max() / elem_size) {
        throw std::runtime_error("TIFF tag byte size overflow in '" + path + "'");
    }
    const uint64_t total_bytes = tag.count * elem_size;
    const size_t inline_limit = bigtiff ? 8u : 4u;

    std::vector<uint8_t> storage;
    const uint8_t* ptr = nullptr;
    if (total_bytes <= inline_limit) {
        ptr = tag.inline_bytes;
    } else {
        const uint64_t val_offset = bigtiff
            ? read_u64(tag.inline_bytes, be)
            : static_cast<uint64_t>(read_u32(tag.inline_bytes, be));
        if (val_offset > file_size || total_bytes > file_size - val_offset) {
            throw std::runtime_error("TIFF tag data out of bounds in '" + path + "'");
        }
        storage.resize(static_cast<size_t>(total_bytes));
        read_exact(in, val_offset, storage.data(), storage.size(), path);
        ptr = storage.data();
    }

    std::vector<uint64_t> values;
    values.reserve(static_cast<size_t>(tag.count));
    for (uint64_t i = 0; i < tag.count; ++i) {
        const uint8_t* elem = ptr + static_cast<size_t>(i) * elem_size;
        if (elem_size == 1u) {
            values.push_back(elem[0]);
        } else if (elem_size == 2u) {
            values.push_back(read_u16(elem, be));
        } else if (elem_size == 4u) {
            values.push_back(read_u32(elem, be));
        } else {
            values.push_back(read_u64(elem, be));
        }
    }
    return values;
}

void append_u16_native(std::vector<uint8_t>& buf, uint16_t v) {
    const auto* p = reinterpret_cast<const uint8_t*>(&v);
    buf.insert(buf.end(), p, p + sizeof(v));
}

void append_u32_native(std::vector<uint8_t>& buf, uint32_t v) {
    const auto* p = reinterpret_cast<const uint8_t*>(&v);
    buf.insert(buf.end(), p, p + sizeof(v));
}

void append_u64_native(std::vector<uint8_t>& buf, uint64_t v) {
    const auto* p = reinterpret_cast<const uint8_t*>(&v);
    buf.insert(buf.end(), p, p + sizeof(v));
}

void append_classic_entry(
    std::vector<uint8_t>& buf,
    uint16_t tag,
    uint16_t ftype,
    uint32_t count,
    uint32_t value_or_offset
) {
    append_u16_native(buf, tag);
    append_u16_native(buf, ftype);
    append_u32_native(buf, count);
    if (ftype == kTypeShort && count == 1u) {
        append_u16_native(buf, static_cast<uint16_t>(value_or_offset));
        append_u16_native(buf, 0u);
    } else {
        append_u32_native(buf, value_or_offset);
    }
}

void append_bigtiff_entry(
    std::vector<uint8_t>& buf,
    uint16_t tag,
    uint16_t ftype,
    uint64_t count,
    uint64_t value_or_offset
) {
    append_u16_native(buf, tag);
    append_u16_native(buf, ftype);
    append_u64_native(buf, count);
    if (ftype == kTypeShort && count == 1u) {
        append_u16_native(buf, static_cast<uint16_t>(value_or_offset));
        append_u16_native(buf, 0u);
        append_u32_native(buf, 0u);
    } else if (ftype == kTypeShort && count == 3u) {
        const uint16_t s = static_cast<uint16_t>(value_or_offset);
        append_u16_native(buf, s);
        append_u16_native(buf, s);
        append_u16_native(buf, s);
        append_u16_native(buf, 0u);
    } else if (ftype == kTypeLong && count == 1u) {
        append_u32_native(buf, static_cast<uint32_t>(value_or_offset));
        append_u32_native(buf, 0u);
    } else {
        append_u64_native(buf, value_or_offset);
    }
}

std::filesystem::path make_temp_sibling_path(const std::filesystem::path& target) {
    static std::atomic<uint64_t> counter{0};
    const uint64_t seq = counter.fetch_add(1u, std::memory_order_relaxed);
#if defined(_WIN32)
    const unsigned long pid = static_cast<unsigned long>(_getpid());
#else
    const unsigned long pid = static_cast<unsigned long>(::getpid());
#endif
    const std::filesystem::path parent = target.parent_path();
    const std::string base = target.filename().u8string();
    const std::string tmp_name = "." + base + ".tmp." + std::to_string(pid) + "." + std::to_string(seq);
    return parent.empty() ? std::filesystem::u8path(tmp_name)
                          : (parent / std::filesystem::u8path(tmp_name));
}

void write_all_stream(std::ofstream& out, const uint8_t* data, uint64_t bytes,
                      const std::string& label) {
    constexpr uint64_t kChunk = 64u * 1024u * 1024u;
    uint64_t offset = 0u;
    while (offset < bytes) {
        const uint64_t step = std::min<uint64_t>(kChunk, bytes - offset);
        out.write(reinterpret_cast<const char*>(data + offset),
                  static_cast<std::streamsize>(step));
        if (!out) {
            throw std::runtime_error("Failed writing TIFF output: '" + label + "'");
        }
        offset += step;
    }
}

void replace_file_atomic(const std::filesystem::path& src, const std::filesystem::path& dst,
                         const std::string& dst_label) {
#if defined(_WIN32)
    if (!MoveFileExW(src.c_str(), dst.c_str(),
                     MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        const DWORD err = GetLastError();
        throw std::runtime_error(
            "Failed to finalize output '" + dst_label + "' (Win32 error "
            + std::to_string(static_cast<unsigned long>(err)) + ")");
    }
#else
    std::error_code ec;
    std::filesystem::rename(src, dst, ec);
    if (ec) {
        throw std::runtime_error(
            "Failed to finalize output '" + dst_label + "': " + ec.message());
    }
#endif
}

}  // namespace

namespace {
void read_tiff_header_stream(std::ifstream& in, uint64_t file_size, const std::string& path,
                             bool& big_endian, bool& is_bigtiff, uint64_t& ifd_offset) {
    uint8_t header[16]{};
    read_exact(in, 0u, header, 8u, path);
    if (header[0] == 'I' && header[1] == 'I') {
        big_endian = false;
    } else if (header[0] == 'M' && header[1] == 'M') {
        big_endian = true;
    } else {
        throw std::runtime_error("Not a TIFF file (invalid byte-order signature): '" + path + "'");
    }
    const uint16_t magic = read_u16(header + 2, big_endian);
    if (magic == 42u) {
        is_bigtiff = false;
        ifd_offset = static_cast<uint64_t>(read_u32(header + 4, big_endian));
    } else if (magic == 43u) {
        if (file_size < 16u) {
            throw std::runtime_error("Truncated BigTIFF header: '" + path + "'");
        }
        read_exact(in, 8u, header + 8, 8u, path);
        const uint16_t off_size = read_u16(header + 4, big_endian);
        const uint16_t reserved = read_u16(header + 6, big_endian);
        if (off_size != 8u || reserved != 0u) {
            throw std::runtime_error("Unsupported BigTIFF offset size: '" + path + "'");
        }
        is_bigtiff = true;
        ifd_offset = read_u64(header + 8, big_endian);
    } else {
        throw std::runtime_error(
            "Not a TIFF file (unexpected magic " + std::to_string(magic) + "): '" + path + "'");
    }
}

TiffImageInfo inspect_tiff_ifd_stream(
    std::ifstream& in,
    uint64_t file_size,
    const std::string& path,
    bool big_endian,
    bool is_bigtiff,
    uint64_t ifd_offset,
    uint64_t* next_ifd_out
) {
    const uint64_t count_bytes = is_bigtiff ? 8u : 2u;
    const uint64_t entry_bytes = is_bigtiff ? 20u : 12u;
    const uint64_t next_bytes = is_bigtiff ? 8u : 4u;
    const uint64_t first_ifd = is_bigtiff ? 16u : 8u;
    TiffImageInfo info{};
    info.path = path;
    info.file_size = file_size;
    info.big_endian = big_endian;
    info.is_bigtiff = is_bigtiff;
    if (ifd_offset < first_ifd || ifd_offset > file_size
            || count_bytes > file_size - ifd_offset) {
        throw std::runtime_error("TIFF IFD offset out of bounds: '" + path + "'");
    }

    uint8_t cnt_buf[8]{};
    read_exact(in, ifd_offset, cnt_buf, static_cast<size_t>(count_bytes), path);
    const uint64_t n_entries = info.is_bigtiff
        ? read_u64(cnt_buf, info.big_endian)
        : static_cast<uint64_t>(read_u16(cnt_buf, info.big_endian));
    if (n_entries == 0u || n_entries > 4096u) {
        throw std::runtime_error("TIFF IFD entry count invalid: '" + path + "'");
    }
    const uint64_t table_bytes = n_entries * entry_bytes + next_bytes;
    if (table_bytes > file_size - (ifd_offset + count_bytes)) {
        throw std::runtime_error("TIFF IFD extends past end of file: '" + path + "'");
    }

    std::vector<uint8_t> table(static_cast<size_t>(table_bytes));
    read_exact(in, ifd_offset + count_bytes, table.data(), table.size(), path);

    const uint64_t next_ifd = info.is_bigtiff
        ? read_u64(table.data() + static_cast<size_t>(n_entries * entry_bytes), info.big_endian)
        : static_cast<uint64_t>(
              read_u32(table.data() + static_cast<size_t>(n_entries * entry_bytes), info.big_endian));
    if (next_ifd_out != nullptr) {
        *next_ifd_out = next_ifd;
    }
    info.multi_page = (next_ifd != 0u);

    std::unordered_map<uint16_t, RawTag> tags;
    tags.reserve(static_cast<size_t>(n_entries));
    for (uint64_t i = 0; i < n_entries; ++i) {
        const uint8_t* ep = table.data() + static_cast<size_t>(i * entry_bytes);
        const uint16_t tag_id = read_u16(ep, info.big_endian);
        RawTag raw{};
        raw.ftype = read_u16(ep + 2, info.big_endian);
        if (info.is_bigtiff) {
            raw.count = read_u64(ep + 4, info.big_endian);
            std::memcpy(raw.inline_bytes, ep + 12, 8u);
        } else {
            raw.count = static_cast<uint64_t>(read_u32(ep + 4, info.big_endian));
            std::memcpy(raw.inline_bytes, ep + 8, 4u);
        }
        if (tag_id == kTagTileWidth || tag_id == kTagTileLength
                || tag_id == kTagTileOffsets || tag_id == kTagTileByteCounts) {
            info.is_tiled = true;
        }
        tags[tag_id] = raw;
    }

    auto read_single = [&](uint16_t tag_id, uint64_t def_val, bool required) -> uint64_t {
        const auto it = tags.find(tag_id);
        if (it == tags.end()) {
            if (required) {
                throw std::runtime_error(
                    "TIFF missing required tag " + std::to_string(tag_id) + ": '" + path + "'");
            }
            return def_val;
        }
        const auto vals = read_uint_tag_values(
            in, it->second, info.big_endian, info.is_bigtiff, file_size, path);
        if (vals.empty()) {
            throw std::runtime_error(
                "TIFF empty tag " + std::to_string(tag_id) + ": '" + path + "'");
        }
        return vals[0];
    };

    const uint64_t w64 = read_single(kTagImageWidth, 0u, true);
    const uint64_t h64 = read_single(kTagImageLength, 0u, true);
    if (w64 == 0u || h64 == 0u || w64 > std::numeric_limits<uint32_t>::max()
            || h64 > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error("TIFF invalid dimensions in '" + path + "'");
    }
    info.width = static_cast<uint32_t>(w64);
    info.height = static_cast<uint32_t>(h64);
    const uint64_t new_subfile = read_single(kTagNewSubfileType, 0u, false);
    const uint64_t old_subfile = read_single(kTagSubfileType, 0u, false);
    info.is_reduced = ((new_subfile & 1u) != 0u) || old_subfile == 2u;
    info.samples_per_pixel = static_cast<uint16_t>(read_single(kTagSamplesPerPixel, 1u, false));
    info.compression = static_cast<uint16_t>(read_single(kTagCompression, 1u, false));
    info.photometric = static_cast<uint16_t>(read_single(kTagPhotometric, 0u, false));
    info.planar_config = static_cast<uint16_t>(read_single(kTagPlanarConfig, 1u, false));
    info.predictor = static_cast<uint16_t>(read_single(kTagPredictor, 1u, false));
    info.orientation = static_cast<uint16_t>(read_single(kTagOrientation, 1u, false));
    info.fill_order = static_cast<uint16_t>(read_single(kTagFillOrder, 1u, false));

    const uint64_t rps64 = read_single(kTagRowsPerStrip, static_cast<uint64_t>(info.height), false);
    info.rows_per_strip = rps64 == 0u
        ? info.height
        : static_cast<uint32_t>(std::min<uint64_t>(rps64, static_cast<uint64_t>(info.height)));

    const auto bps_it = tags.find(kTagBitsPerSample);
    if (bps_it != tags.end()) {
        const auto bps_vals = read_uint_tag_values(
            in, bps_it->second, info.big_endian, info.is_bigtiff, file_size, path);
        if (!bps_vals.empty()) {
            info.bits_per_sample = static_cast<uint16_t>(bps_vals[0]);
            info.uniform_bits_per_sample = (bps_vals.size() == info.samples_per_pixel)
                && std::all_of(bps_vals.begin(), bps_vals.end(),
                               [&](uint64_t v) { return v == bps_vals[0]; });
        }
    } else {
        info.bits_per_sample = 1u;
        info.uniform_bits_per_sample = true;
    }

    const auto sf_it = tags.find(kTagSampleFormat);
    if (sf_it != tags.end()) {
        const auto sf_vals = read_uint_tag_values(
            in, sf_it->second, info.big_endian, info.is_bigtiff, file_size, path);
        if (!sf_vals.empty()) {
            info.sample_format = static_cast<uint16_t>(sf_vals[0]);
            for (uint64_t v : sf_vals) {
                if (v != sf_vals[0]) {
                    info.sample_format = 0u;
                    break;
                }
            }
        }
    } else {
        info.sample_format = 1u;
    }

    const auto es_it = tags.find(kTagExtraSamples);
    if (es_it != tags.end()) {
        info.extra_samples = read_uint_tag_values(
            in, es_it->second, info.big_endian, info.is_bigtiff, file_size, path);
    }

    if (!info.is_tiled) {
        const auto off_it = tags.find(kTagStripOffsets);
        const auto cnt_it = tags.find(kTagStripByteCounts);
        if (off_it != tags.end() && cnt_it != tags.end()) {
            info.strip_offsets = read_uint_tag_values(
                in, off_it->second, info.big_endian, info.is_bigtiff, file_size, path);
            info.strip_byte_counts = read_uint_tag_values(
                in, cnt_it->second, info.big_endian, info.is_bigtiff, file_size, path);
            uint64_t total = 0u;
            for (uint64_t c : info.strip_byte_counts) {
                if (c > std::numeric_limits<uint64_t>::max() - total) {
                    throw std::runtime_error("TIFF strip byte count overflow in '" + path + "'");
                }
                total += c;
            }
            info.total_strip_bytes = total;
        }
    }

    return info;
}

}  // namespace

TiffImageInfo inspect_tiff_page(const std::string& path, uint32_t page_index) {
    const std::filesystem::path fs_path = std::filesystem::u8path(path);
    std::error_code ec;
    if (!std::filesystem::exists(fs_path, ec) || ec) {
        throw std::runtime_error("TIFF file not found: '" + path + "'");
    }
    if (!std::filesystem::is_regular_file(fs_path, ec) || ec) {
        throw std::runtime_error("TIFF path is not a regular file: '" + path + "'");
    }
    const uint64_t file_size = std::filesystem::file_size(fs_path, ec);
    if (ec || file_size < 8u) {
        throw std::runtime_error("Invalid or empty TIFF file: '" + path + "'");
    }
    std::ifstream in(fs_path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Cannot open TIFF file: '" + path + "'");
    }
    bool big_endian = false;
    bool is_bigtiff = false;
    uint64_t ifd_offset = 0u;
    read_tiff_header_stream(in, file_size, path, big_endian, is_bigtiff, ifd_offset);
    const uint64_t count_bytes = is_bigtiff ? 8u : 2u;
    const uint64_t first_ifd = is_bigtiff ? 16u : 8u;
    std::unordered_set<uint64_t> visited;
    for (uint32_t step = 0u; step < page_index; ++step) {
        if (ifd_offset < first_ifd || ifd_offset > file_size
                || count_bytes > file_size - ifd_offset) {
            throw std::runtime_error("TIFF IFD offset out of bounds: '" + path + "'");
        }
        if (!visited.insert(ifd_offset).second) {
            throw std::runtime_error("Cyclic TIFF IFD chain: '" + path + "'");
        }
        uint64_t next_offset = 0u;
        inspect_tiff_ifd_stream(
            in, file_size, path, big_endian, is_bigtiff, ifd_offset, &next_offset);
        if (next_offset == 0u) {
            throw std::runtime_error("TIFF page index out of range: '" + path + "'");
        }
        ifd_offset = next_offset;
    }
    if (ifd_offset < first_ifd || ifd_offset > file_size
            || count_bytes > file_size - ifd_offset) {
        throw std::runtime_error("TIFF IFD offset out of bounds: '" + path + "'");
    }
    if (!visited.insert(ifd_offset).second) {
        throw std::runtime_error("Cyclic TIFF IFD chain: '" + path + "'");
    }
    uint64_t next_ifd = 0u;
    TiffImageInfo info = inspect_tiff_ifd_stream(
        in, file_size, path, big_endian, is_bigtiff, ifd_offset, &next_ifd);
    if (next_ifd != 0u && visited.count(next_ifd) != 0u) {
        throw std::runtime_error("Cyclic TIFF IFD chain: '" + path + "'");
    }
    return info;
}

TiffImageInfo inspect_tiff(const std::string& path) {
    return inspect_tiff_page(path, 0u);
}

std::vector<uint32_t> tiff_source_page_indices(const std::string& path) {
    const std::filesystem::path fs_path = std::filesystem::u8path(path);
    std::error_code ec;
    if (!std::filesystem::exists(fs_path, ec) || ec) {
        throw std::runtime_error("TIFF file not found: '" + path + "'");
    }
    if (!std::filesystem::is_regular_file(fs_path, ec) || ec) {
        throw std::runtime_error("TIFF path is not a regular file: '" + path + "'");
    }
    const uint64_t file_size = std::filesystem::file_size(fs_path, ec);
    if (ec || file_size < 8u) {
        throw std::runtime_error("Invalid or empty TIFF file: '" + path + "'");
    }
    std::ifstream in(fs_path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Cannot open TIFF file: '" + path + "'");
    }
    bool big_endian = false;
    bool is_bigtiff = false;
    uint64_t ifd_offset = 0u;
    read_tiff_header_stream(in, file_size, path, big_endian, is_bigtiff, ifd_offset);
    const uint64_t count_bytes = is_bigtiff ? 8u : 2u;
    const uint64_t first_ifd = is_bigtiff ? 16u : 8u;
    std::vector<uint32_t> pages;
    bool have_primary = false;
    uint32_t primary_w = 0u;
    uint32_t primary_h = 0u;
    std::unordered_set<uint64_t> visited;
    for (uint32_t index = 0u; index < 65536u; ++index) {
        if (ifd_offset < first_ifd || ifd_offset > file_size
                || count_bytes > file_size - ifd_offset) {
            throw std::runtime_error("TIFF IFD offset out of bounds: '" + path + "'");
        }
        if (!visited.insert(ifd_offset).second) {
            throw std::runtime_error("Cyclic TIFF IFD chain: '" + path + "'");
        }
        uint64_t next_ifd = 0u;
        const TiffImageInfo info = inspect_tiff_ifd_stream(
            in, file_size, path, big_endian, is_bigtiff, ifd_offset, &next_ifd);
        bool auxiliary = info.is_reduced;
        if (!auxiliary && have_primary && info.width < primary_w && info.height < primary_h) {
            if (info.compression == 6u) {
                auxiliary = true;
            } else if (std::max(info.width, info.height) <= 512u
                    && static_cast<uint64_t>(info.width) * 4u <= primary_w
                    && static_cast<uint64_t>(info.height) * 4u <= primary_h) {
                auxiliary = true;
            } else if (static_cast<uint64_t>(info.width) * 2u <= primary_w
                    && static_cast<uint64_t>(info.height) * 2u <= primary_h) {
                const double lhs = static_cast<double>(info.width) * primary_h;
                const double rhs = static_cast<double>(info.height) * primary_w;
                const double tolerance = static_cast<double>(std::max(primary_w, primary_h)) * 2.0;
                auxiliary = std::abs(lhs - rhs) <= tolerance;
            }
        }
        if (!auxiliary) {
            if (!have_primary) {
                have_primary = true;
                primary_w = info.width;
                primary_h = info.height;
            }
            pages.push_back(index);
        }
        if (next_ifd == 0u) {
            return pages;
        }
        if (visited.count(next_ifd) != 0u) {
            throw std::runtime_error("Cyclic TIFF IFD chain: '" + path + "'");
        }
        ifd_offset = next_ifd;
    }
    throw std::runtime_error("TIFF page count exceeds maximum of 65536: '" + path + "'");
}

namespace {
std::vector<uint8_t> decode_tiff_compat_to_rgb(const TiffImageInfo& info);
}

bool is_streamable_tiff(const TiffImageInfo& info, std::string* reason) {
    auto fail = [&](const std::string& msg) {
        if (reason != nullptr) {
            *reason = msg;
        }
        return false;
    };
    if (info.width == 0u || info.height == 0u) {
        return fail("image dimensions must be positive");
    }
    if (info.is_tiled) {
        return fail("tiled TIFFs are not supported; expected strip-based RGB or grayscale TIFF");
    }
    const bool four_ch_rgb = info.photometric == 2u && info.samples_per_pixel == 4u
        && (info.extra_samples.empty()
            || (info.extra_samples.size() == 1u && info.extra_samples[0] == 0u));
    uint64_t stored_channels = 0u;
    if (info.photometric == 2u && info.samples_per_pixel == 3u) {
        stored_channels = 3u;
    } else if (four_ch_rgb) {
        stored_channels = 4u;
    } else if ((info.photometric == 0u || info.photometric == 1u)
            && info.samples_per_pixel == 1u) {
        stored_channels = 1u;
    } else {
        return fail(
            "expected RGB (photometric=2, samples=3) or grayscale (photometric=0/1, samples=1) TIFF");
    }
    if (info.planar_config != 1u) {
        return fail("planar TIFFs are not supported; expected chunky RGB or grayscale");
    }
    if (!info.uniform_bits_per_sample || (info.bits_per_sample != 8u && info.bits_per_sample != 16u)) {
        return fail("expected uniform 8-bit or 16-bit samples");
    }
    if (info.sample_format != 1u) {
        return fail("expected unsigned integer samples (SampleFormat=1)");
    }
    if (info.compression != 1u && info.compression != 32773u) {
        return fail(std::string("unsupported compression '") + compression_name(info.compression)
                    + "' (expected uncompressed or PackBits)");
    }
    if (info.predictor != 1u) {
        return fail("TIFF horizontal differencing predictor is not supported in direct stream mode");
    }
    if (info.fill_order != 1u) {
        return fail("reversed bit order (FillOrder=" + std::to_string(info.fill_order) + ") is not supported");
    }
    if (info.orientation < 1u || info.orientation > 8u) {
        return fail("unsupported TIFF orientation (" + std::to_string(info.orientation) + "); expected 1..8");
    }
    if (info.strip_offsets.empty() || info.strip_offsets.size() != info.strip_byte_counts.size()) {
        return fail("missing or mismatched StripOffsets / StripByteCounts");
    }
    for (size_t i = 0; i < info.strip_offsets.size(); ++i) {
        const uint64_t off = info.strip_offsets[i];
        const uint64_t cnt = info.strip_byte_counts[i];
        if (off > info.file_size || cnt > info.file_size - off) {
            return fail("strip " + std::to_string(i) + " lies outside file bounds");
        }
    }
    const uint64_t itemsize = static_cast<uint64_t>(info.bits_per_sample / 8u);
    const uint64_t row_bytes = static_cast<uint64_t>(info.width) * stored_channels * itemsize;
    if (row_bytes == 0u || static_cast<uint64_t>(info.height) > std::numeric_limits<uint64_t>::max() / row_bytes) {
        return fail("image byte size overflow");
    }
    const uint64_t expected_bytes = static_cast<uint64_t>(info.height) * row_bytes;
    if (info.compression == 1u) {
        if (info.total_strip_bytes != expected_bytes) {
            return fail("uncompressed strip byte total (" + std::to_string(info.total_strip_bytes)
                        + ") does not match expected frame size (" + std::to_string(expected_bytes) + ")");
        }
    } else {
        const uint64_t rps = info.rows_per_strip > 0u
            ? std::min<uint64_t>(info.rows_per_strip, info.height)
            : static_cast<uint64_t>(info.height);
        const uint64_t expected_strips = (static_cast<uint64_t>(info.height) + rps - 1u) / rps;
        if (static_cast<uint64_t>(info.strip_offsets.size()) != expected_strips) {
            return fail("PackBits strip count mismatch");
        }
    }
    if (four_ch_rgb && info.extra_samples.empty()) {
        try {
            (void)decode_tiff_compat_to_rgb(info);
        } catch (const std::runtime_error& exc) {
            return fail(exc.what());
        }
    }
    return true;
}

uint32_t tiff_oriented_width(const TiffImageInfo& info) noexcept {
    return openfocus::tiff_orientation_swaps_dimensions(info.orientation) ? info.height : info.width;
}

uint32_t tiff_oriented_height(const TiffImageInfo& info) noexcept {
    return openfocus::tiff_orientation_swaps_dimensions(info.orientation) ? info.width : info.height;
}

namespace {

void packbits_decode_strip(const uint8_t* src, size_t src_size, uint8_t* dst,
                           size_t dst_size, const std::string& path) {
    size_t sp = 0u;
    size_t dp = 0u;
    while (sp < src_size && dp < dst_size) {
        int h = static_cast<int>(src[sp++]);
        if (h >= 128) {
            h -= 256;
        }
        if (h >= 0) {
            const size_t n = static_cast<size_t>(h) + 1u;
            if (n > src_size - sp || n > dst_size - dp) {
                throw std::runtime_error("TIFF PackBits literal overrun: '" + path + "'");
            }
            std::memcpy(dst + dp, src + sp, n);
            sp += n;
            dp += n;
        } else if (h != -128) {
            const size_t n = static_cast<size_t>(-h) + 1u;
            if (sp >= src_size || n > dst_size - dp) {
                throw std::runtime_error("TIFF PackBits repeat overrun: '" + path + "'");
            }
            std::memset(dst + dp, src[sp++], n);
            dp += n;
        }
    }
    if (dp != dst_size) {
        throw std::runtime_error("TIFF PackBits short decode: '" + path + "'");
    }
}

std::vector<uint8_t> decode_tiff_compat_to_rgb(const TiffImageInfo& info) {
    const uint64_t itemsize = static_cast<uint64_t>(info.bits_per_sample / 8u);
    const uint64_t src_channels = info.samples_per_pixel;
    const uint64_t src_row_bytes = static_cast<uint64_t>(info.width) * src_channels * itemsize;
    const uint64_t dst_row_bytes = static_cast<uint64_t>(info.width) * 3u * itemsize;
    if (dst_row_bytes == 0u
            || static_cast<uint64_t>(info.height)
                > std::numeric_limits<uint64_t>::max() / dst_row_bytes) {
        throw std::runtime_error("TIFF compatibility decode size overflow: '" + info.path + "'");
    }
    const uint64_t dst_bytes = dst_row_bytes * static_cast<uint64_t>(info.height);
    if (dst_bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        throw std::runtime_error("TIFF compatibility decode too large: '" + info.path + "'");
    }
    std::vector<uint8_t> out(static_cast<size_t>(dst_bytes), 0u);
    std::ifstream in(std::filesystem::u8path(info.path), std::ios::binary);
    if (!in) {
        throw std::runtime_error("Cannot open TIFF file: '" + info.path + "'");
    }
    const uint64_t rps = info.rows_per_strip > 0u
        ? std::min<uint64_t>(info.rows_per_strip, info.height)
        : static_cast<uint64_t>(info.height);
    const uint64_t expected_strips = (static_cast<uint64_t>(info.height) + rps - 1u) / rps;
    if (info.strip_offsets.size() != expected_strips
            || info.strip_offsets.size() != info.strip_byte_counts.size()) {
        throw std::runtime_error("TIFF strip layout mismatch: '" + info.path + "'");
    }
    const bool validate_fourth = src_channels == 4u && info.extra_samples.empty();
    const bool miniswhite = info.photometric == 0u && src_channels == 1u;
    const uint16_t peak = info.bits_per_sample == 16u ? 65535u : 255u;
    bool fourth_all_opaque = true;
    bool fourth_all_zero = true;
    bool rgb_nonzero = false;
    const auto read_sample = [&](const uint8_t* p, uint64_t index) -> uint16_t {
        if (itemsize == 1u) {
            return p[index];
        }
        return read_u16(p + static_cast<size_t>(index * 2u), info.big_endian);
    };
    const auto store_sample = [&](uint8_t* p, uint64_t index, uint16_t value) {
        if (itemsize == 1u) {
            p[index] = static_cast<uint8_t>(value);
        } else {
            std::memcpy(p + static_cast<size_t>(index * 2u), &value, sizeof(value));
        }
    };
    uint64_t dst_row_index = 0u;
    for (size_t s = 0u; s < info.strip_offsets.size(); ++s) {
        const uint64_t strip_rows = std::min<uint64_t>(rps, info.height - dst_row_index);
        const uint64_t strip_stored = strip_rows * src_row_bytes;
        if (strip_stored > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            throw std::runtime_error("TIFF strip too large: '" + info.path + "'");
        }
        std::vector<uint8_t> decoded;
        const uint64_t off = info.strip_offsets[s];
        const uint64_t cnt = info.strip_byte_counts[s];
        if (info.compression == 1u) {
            if (cnt != strip_stored) {
                throw std::runtime_error("TIFF strip byte count mismatch: '" + info.path + "'");
            }
            decoded.resize(static_cast<size_t>(cnt));
            read_exact(in, off, decoded.data(), decoded.size(), info.path);
        } else {
            if (cnt > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
                throw std::runtime_error("TIFF compressed strip too large: '" + info.path + "'");
            }
            std::vector<uint8_t> compressed(static_cast<size_t>(cnt));
            read_exact(in, off, compressed.data(), compressed.size(), info.path);
            decoded.resize(static_cast<size_t>(strip_stored));
            packbits_decode_strip(compressed.data(), compressed.size(),
                                  decoded.data(), decoded.size(), info.path);
        }
        for (uint64_t y = 0u; y < strip_rows; ++y) {
            const uint8_t* src_row = decoded.data() + static_cast<size_t>(y * src_row_bytes);
            uint8_t* dst_row = out.data()
                + static_cast<size_t>((dst_row_index + y) * dst_row_bytes);
            for (uint32_t x = 0u; x < info.width; ++x) {
                const uint8_t* sp_row = src_row + static_cast<size_t>(x) * static_cast<size_t>(src_channels * itemsize);
                uint8_t* dp_row = dst_row + static_cast<size_t>(x) * static_cast<size_t>(3u * itemsize);
                if (src_channels == 1u) {
                    uint16_t value = read_sample(sp_row, 0u);
                    if (miniswhite) {
                        value = static_cast<uint16_t>(peak - value);
                    }
                    store_sample(dp_row, 0u, value);
                    store_sample(dp_row, 1u, value);
                    store_sample(dp_row, 2u, value);
                } else {
                    const uint16_t r = read_sample(sp_row, 0u);
                    const uint16_t g = read_sample(sp_row, 1u);
                    const uint16_t b = read_sample(sp_row, 2u);
                    if (r != 0u || g != 0u || b != 0u) {
                        rgb_nonzero = true;
                    }
                    if (src_channels == 4u) {
                        const uint16_t a = read_sample(sp_row, 3u);
                        if (validate_fourth) {
                            if (a != peak) {
                                fourth_all_opaque = false;
                            }
                            if (a != 0u) {
                                fourth_all_zero = false;
                            }
                        }
                    }
                    store_sample(dp_row, 0u, r);
                    store_sample(dp_row, 1u, g);
                    store_sample(dp_row, 2u, b);
                }
            }
        }
        dst_row_index += strip_rows;
    }
    if (validate_fourth
            && !(fourth_all_opaque || (fourth_all_zero && rgb_nonzero))) {
        throw std::runtime_error(
            "TIFF 4-channel RGB alpha is partially transparent or empty: '" + info.path + "'");
    }
    return out;
}

}  // namespace

openfocus::TiffFrameSpec make_tiff_frame_spec(const TiffImageInfo& info, bool swap_rb) {
    std::string reason;
    if (!is_streamable_tiff(info, &reason)) {
        throw std::runtime_error("Unsupported TIFF '" + info.path + "': " + reason);
    }
    openfocus::TiffFrameSpec spec{};
    spec.path = info.path;
    spec.big_endian = info.big_endian;
    spec.swap_rb = swap_rb;
    spec.normalize_gain = false;
    spec.compression = info.compression;
    spec.orientation = info.orientation;
    const bool four_ch_rgb = info.photometric == 2u && info.samples_per_pixel == 4u;
    const bool miniswhite = info.photometric == 0u && info.samples_per_pixel == 1u;
    spec.channels = (info.photometric == 1u || miniswhite) ? 1u : 3u;
    spec.rows_per_strip = info.rows_per_strip;
    spec.data_offset = info.strip_offsets[0];
    spec.data_bytes = info.total_strip_bytes;
    if (info.compression != 1u || info.strip_offsets.size() > 1u) {
        spec.strip_offsets = info.strip_offsets;
        spec.strip_byte_counts = info.strip_byte_counts;
    }
    if (four_ch_rgb || miniswhite) {
        spec.channels = 3u;
        spec.big_endian = false;
        auto decoded = std::make_shared<std::vector<uint8_t>>(decode_tiff_compat_to_rgb(info));
        spec.memory = std::shared_ptr<const std::vector<uint8_t>>(decoded);
        spec.data_offset = 0u;
        spec.data_bytes = 0u;
        spec.strip_offsets.clear();
        spec.strip_byte_counts.clear();
    }
    return spec;
}

void write_rgb_tiff_atomic(
    const std::string& output_path,
    const void* rgb_pixels,
    uint32_t width,
    uint32_t height,
    uint16_t bits_per_sample,
    const std::string& software_tag,
    size_t row_stride_bytes,
    double calibration_um_per_px
) {
    if (output_path.empty()) {
        throw std::runtime_error("Output TIFF path is empty");
    }
    if (rgb_pixels == nullptr || width == 0u || height == 0u) {
        throw std::runtime_error("Invalid image buffer for TIFF export");
    }
    if (bits_per_sample != 8u && bits_per_sample != 16u) {
        throw std::runtime_error("Only 8-bit and 16-bit RGB TIFF output are supported");
    }
    const bool write_calibration = std::isfinite(calibration_um_per_px) && calibration_um_per_px > 0.0;
    if (write_calibration && (calibration_um_per_px < 1e-4 || calibration_um_per_px > 1e3)) {
        throw std::runtime_error("TIFF calibration must be within 1e-4..1e3 um/px");
    }
    uint32_t cal_num = 0u;
    uint32_t cal_den = 1u;
    if (write_calibration) {
        const double xres = 1e4 / calibration_um_per_px;
        const double den = xres <= 4000.0 ? 1000000.0 : (xres <= 400000.0 ? 10000.0 : 10.0);
        const double num = std::round(xres * den);
        if (!std::isfinite(num) || num < 1.0 || num > static_cast<double>(std::numeric_limits<uint32_t>::max())) {
            throw std::runtime_error("TIFF calibration resolution overflow");
        }
        cal_num = static_cast<uint32_t>(num);
        cal_den = static_cast<uint32_t>(den);
    }
    const uint64_t itemsize = static_cast<uint64_t>(bits_per_sample / 8u);
    const uint64_t row_bytes64 = static_cast<uint64_t>(width) * 3u * itemsize;
    if (row_bytes64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max())
            || row_bytes64 > std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(height)) {
        throw std::runtime_error("Image too large for TIFF export");
    }
    const uint64_t pixel_bytes = row_bytes64 * static_cast<uint64_t>(height);
    if (pixel_bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        throw std::runtime_error("Image too large for TIFF export");
    }
    if (row_stride_bytes == 0u) {
        row_stride_bytes = static_cast<size_t>(row_bytes64);
    } else if (row_stride_bytes < row_bytes64) {
        throw std::runtime_error("TIFF row stride is smaller than one packed RGB row");
    }
    if (row_stride_bytes != static_cast<size_t>(row_bytes64) && height > 1u
            && row_stride_bytes > std::numeric_limits<size_t>::max() / (height - 1u)) {
        throw std::runtime_error("Image too large for TIFF export");
    }

    const std::string software_z = software_tag + '\0';
    const bool use_bigtiff =
        pixel_bytes > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) - 4096u;
    const bool be = host_is_big_endian();

    std::vector<uint8_t> header;
    header.reserve(512u);

    const uint16_t kNumTags = write_calibration ? 15u : 12u;
    if (!use_bigtiff) {
        header.push_back(be ? 'M' : 'I');
        header.push_back(be ? 'M' : 'I');
        append_u16_native(header, 42u);
        append_u32_native(header, 8u);  // IFD0 at byte 8

        const uint32_t after_ifd = 8u + 2u + static_cast<uint32_t>(kNumTags) * 12u + 4u;
        const uint32_t bps_offset = after_ifd;
        const uint32_t sf_offset = bps_offset + 6u;
        const uint32_t xres_offset = sf_offset + 6u;
        const uint32_t yres_offset = xres_offset + 8u;
        const bool sw_inline = software_z.size() <= 4u;
        const uint32_t sw_offset = write_calibration ? yres_offset + 8u : sf_offset + 6u;
        const uint32_t sw_end = sw_inline ? sw_offset : (sw_offset + static_cast<uint32_t>(software_z.size()));
        const uint32_t pixel_offset = (sw_end + 7u) & ~7u;

        append_u16_native(header, kNumTags);
        append_classic_entry(header, kTagImageWidth, kTypeLong, 1u, width);
        append_classic_entry(header, kTagImageLength, kTypeLong, 1u, height);
        append_classic_entry(header, kTagBitsPerSample, kTypeShort, 3u, bps_offset);
        append_classic_entry(header, kTagCompression, kTypeShort, 1u, 1u);
        append_classic_entry(header, kTagPhotometric, kTypeShort, 1u, 2u);
        append_classic_entry(header, kTagStripOffsets, kTypeLong, 1u, pixel_offset);
        append_classic_entry(header, kTagSamplesPerPixel, kTypeShort, 1u, 3u);
        append_classic_entry(header, kTagRowsPerStrip, kTypeLong, 1u, height);
        append_classic_entry(header, kTagStripByteCounts, kTypeLong, 1u, static_cast<uint32_t>(pixel_bytes));
        if (write_calibration) {
            append_classic_entry(header, kTagXResolution, kTypeRational, 1u, xres_offset);
            append_classic_entry(header, kTagYResolution, kTypeRational, 1u, yres_offset);
        }
        append_classic_entry(header, kTagPlanarConfig, kTypeShort, 1u, 1u);
        if (write_calibration) {
            append_classic_entry(header, kTagResolutionUnit, kTypeShort, 1u, 3u);
        }
        if (sw_inline) {
            uint32_t packed = 0u;
            std::memcpy(&packed, software_z.data(), software_z.size());
            append_classic_entry(header, kTagSoftware, kTypeAscii,
                                 static_cast<uint32_t>(software_z.size()), packed);
        } else {
            append_classic_entry(header, kTagSoftware, kTypeAscii,
                                 static_cast<uint32_t>(software_z.size()), sw_offset);
        }
        append_classic_entry(header, kTagSampleFormat, kTypeShort, 3u, sf_offset);
        append_u32_native(header, 0u);  // next IFD = 0

        append_u16_native(header, bits_per_sample);
        append_u16_native(header, bits_per_sample);
        append_u16_native(header, bits_per_sample);
        append_u16_native(header, 1u);
        append_u16_native(header, 1u);
        append_u16_native(header, 1u);
        if (write_calibration) {
            append_u32_native(header, cal_num);
            append_u32_native(header, cal_den);
            append_u32_native(header, cal_num);
            append_u32_native(header, cal_den);
        }
        if (!sw_inline) {
            header.insert(header.end(), software_z.begin(), software_z.end());
        }
        while (header.size() < pixel_offset) {
            header.push_back(0u);
        }
    } else {
        header.push_back(be ? 'M' : 'I');
        header.push_back(be ? 'M' : 'I');
        append_u16_native(header, 43u);
        append_u16_native(header, 8u);
        append_u16_native(header, 0u);
        append_u64_native(header, 16u);  // IFD0 at byte 16

        const uint64_t after_ifd = 16u + 8u + static_cast<uint64_t>(kNumTags) * 20u + 8u;
        const bool sw_inline = software_z.size() <= 8u;
        const uint64_t sw_offset = after_ifd;
        const uint64_t sw_end = sw_inline ? after_ifd : (sw_offset + software_z.size());
        const uint64_t pixel_offset = (sw_end + 7u) & ~uint64_t{7u};

        append_u64_native(header, kNumTags);
        append_bigtiff_entry(header, kTagImageWidth, kTypeLong, 1u, width);
        append_bigtiff_entry(header, kTagImageLength, kTypeLong, 1u, height);
        append_bigtiff_entry(header, kTagBitsPerSample, kTypeShort, 3u, bits_per_sample);
        append_bigtiff_entry(header, kTagCompression, kTypeShort, 1u, 1u);
        append_bigtiff_entry(header, kTagPhotometric, kTypeShort, 1u, 2u);
        append_bigtiff_entry(header, kTagStripOffsets, kTypeLong8, 1u, pixel_offset);
        append_bigtiff_entry(header, kTagSamplesPerPixel, kTypeShort, 1u, 3u);
        append_bigtiff_entry(header, kTagRowsPerStrip, kTypeLong, 1u, height);
        append_bigtiff_entry(header, kTagStripByteCounts, kTypeLong8, 1u, pixel_bytes);
        if (write_calibration) {
            const auto inline_rational = [be](uint32_t num, uint32_t den) -> uint64_t {
                return be ? ((static_cast<uint64_t>(num) << 32) | den)
                          : (static_cast<uint64_t>(num) | (static_cast<uint64_t>(den) << 32));
            };
            append_bigtiff_entry(header, kTagXResolution, kTypeRational, 1u,
                                 inline_rational(cal_num, cal_den));
            append_bigtiff_entry(header, kTagYResolution, kTypeRational, 1u,
                                 inline_rational(cal_num, cal_den));
        }
        append_bigtiff_entry(header, kTagPlanarConfig, kTypeShort, 1u, 1u);
        if (write_calibration) {
            append_bigtiff_entry(header, kTagResolutionUnit, kTypeShort, 1u, 3u);
        }
        if (sw_inline) {
            uint64_t packed = 0u;
            std::memcpy(&packed, software_z.data(), software_z.size());
            append_bigtiff_entry(header, kTagSoftware, kTypeAscii, software_z.size(), packed);
        } else {
            append_bigtiff_entry(header, kTagSoftware, kTypeAscii, software_z.size(), sw_offset);
        }
        append_bigtiff_entry(header, kTagSampleFormat, kTypeShort, 3u, 1u);
        append_u64_native(header, 0u);  // next IFD = 0

        if (!sw_inline) {
            header.insert(header.end(), software_z.begin(), software_z.end());
        }
        while (header.size() < pixel_offset) {
            header.push_back(0u);
        }
    }

    const std::filesystem::path target_path = std::filesystem::u8path(output_path);
    const std::filesystem::path parent = target_path.parent_path();
    if (!parent.empty()) {
        std::error_code ec;
        if (!std::filesystem::exists(parent, ec) || !std::filesystem::is_directory(parent, ec)) {
            throw std::runtime_error("Output directory does not exist: '" + parent.u8string() + "'");
        }
    }

    const std::filesystem::path tmp_path = make_temp_sibling_path(target_path);
    try {
        {
            std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
            if (!out) {
                throw std::runtime_error("Cannot create temporary TIFF file: '" + tmp_path.u8string() + "'");
            }
            write_all_stream(out, header.data(), static_cast<uint64_t>(header.size()), output_path);
            const auto* pixels = static_cast<const uint8_t*>(rgb_pixels);
            if (row_stride_bytes == static_cast<size_t>(row_bytes64)) {
                write_all_stream(out, pixels, pixel_bytes, output_path);
            } else {
                for (uint32_t y = 0u; y < height; ++y) {
                    write_all_stream(out, pixels + static_cast<size_t>(y) * row_stride_bytes,
                                     row_bytes64, output_path);
                }
            }
            out.flush();
            if (!out) {
                throw std::runtime_error("Failed flushing TIFF output: '" + output_path + "'");
            }
        }
        replace_file_atomic(tmp_path, target_path, output_path);
    } catch (...) {
        std::error_code rm_ec;
        std::filesystem::remove(tmp_path, rm_ec);
        throw;
    }
}

namespace {

uint32_t png_crc_update(uint32_t crc, const uint8_t* data, size_t n) {
    static const std::array<uint32_t, 256> table = [] {
        std::array<uint32_t, 256> result{};
        for (uint32_t i = 0u; i < 256u; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? ((c >> 1) ^ 0xedb88320u) : (c >> 1);
            }
            result[i] = c;
        }
        return result;
    }();
    for (size_t i = 0u; i < n; ++i) {
        crc = table[(crc ^ data[i]) & 0xffu] ^ (crc >> 8u);
    }
    return crc;
}

void png_u32be(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xffu));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xffu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xffu));
    out.push_back(static_cast<uint8_t>(v & 0xffu));
}


void png_chunk(std::vector<uint8_t>& out, const char type[4], const uint8_t* data, size_t n) {
    png_u32be(out, static_cast<uint32_t>(n));
    out.insert(out.end(), type, type + 4);
    if (data != nullptr && n > 0u) {
        out.insert(out.end(), data, data + n);
    }
    uint32_t crc = png_crc_update(0xffffffffu, reinterpret_cast<const uint8_t*>(type), 4u);
    if (data != nullptr && n > 0u) {
        crc = png_crc_update(crc, data, n);
    }
    png_u32be(out, crc ^ 0xffffffffu);
}

void png_write_stream(std::ofstream& out, const uint8_t* data, size_t n, const std::string& label) {
    if (n == 0u) return;
    out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(n));
    if (!out) {
        throw std::runtime_error("Failed writing PNG output: '" + label + "'");
    }
}

void png_write_crc(std::ofstream& out, const uint8_t* data, size_t n, uint32_t& crc,
                   const std::string& label) {
    png_write_stream(out, data, n, label);
    crc = png_crc_update(crc, data, n);
}

void png_adler_update(uint32_t& a, uint32_t& b, const uint8_t* data, size_t n) {
    while (n > 0u) {
        const size_t take = std::min<size_t>(n, 5552u);
        for (size_t i = 0u; i < take; ++i) {
            a += data[i];
            b += a;
        }
        a %= 65521u;
        b %= 65521u;
        data += take;
        n -= take;
    }
}

}  // namespace

void write_rgb_png_atomic(
    const std::string& output_path,
    const void* rgb_pixels,
    uint32_t width,
    uint32_t height,
    uint16_t bits_per_sample,
    size_t row_stride_bytes
) {
    if (output_path.empty()) {
        throw std::runtime_error("Output PNG path is empty");
    }
    if (rgb_pixels == nullptr || width == 0u || height == 0u) {
        throw std::runtime_error("Invalid image buffer for PNG export");
    }
    if (bits_per_sample != 8u && bits_per_sample != 16u) {
        throw std::runtime_error("Only 8-bit and 16-bit RGB PNG output are supported");
    }
    const size_t itemsize = static_cast<size_t>(bits_per_sample / 8u);
    const uint64_t row_bytes64 = static_cast<uint64_t>(width) * 3u * itemsize;
    if (row_bytes64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        throw std::runtime_error("Image too large for PNG export");
    }
    const size_t row_bytes = static_cast<size_t>(row_bytes64);
    if (row_stride_bytes == 0u) {
        row_stride_bytes = row_bytes;
    } else if (row_stride_bytes < row_bytes) {
        throw std::runtime_error("PNG row stride is smaller than one packed RGB row");
    }
    if (height > 1u && row_stride_bytes > std::numeric_limits<size_t>::max() / (height - 1u)) {
        throw std::runtime_error("Image too large for PNG export");
    }
    if (row_bytes64 + 1u > std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(height)) {
        throw std::runtime_error("Image too large for PNG export");
    }
    const uint64_t raw_bytes64 = (row_bytes64 + 1u) * static_cast<uint64_t>(height);
    if (raw_bytes64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        throw std::runtime_error("Image too large for PNG export");
    }
    if (raw_bytes64 > 0x7fffffffu) {
        throw std::runtime_error("PNG IDAT payload exceeds the PNG 2 GiB chunk limit");
    }
    const uint64_t block_count = (raw_bytes64 + 65534u) / 65535u;
    const uint64_t zlib_bytes64 = 2u + 5u * block_count + raw_bytes64 + 4u;
    if (zlib_bytes64 > 0x7fffffffu) {
        throw std::runtime_error("PNG IDAT payload exceeds the PNG 2 GiB chunk limit");
    }
    const uint32_t zlib_bytes = static_cast<uint32_t>(zlib_bytes64);

    const std::filesystem::path target_path = std::filesystem::u8path(output_path);
    const std::filesystem::path parent = target_path.parent_path();
    if (!parent.empty()) {
        std::error_code ec;
        if (!std::filesystem::exists(parent, ec) || !std::filesystem::is_directory(parent, ec)) {
            throw std::runtime_error("Output directory does not exist: '" + parent.u8string() + "'");
        }
    }
    const std::filesystem::path tmp_path = make_temp_sibling_path(target_path);
    try {
        {
            std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
            if (!out) {
                throw std::runtime_error("Cannot create temporary PNG file: '" + tmp_path.u8string() + "'");
            }
            const uint8_t signature[8] = {0x89u, 0x50u, 0x4eu, 0x47u, 0x0du, 0x0au, 0x1au, 0x0au};
            png_write_stream(out, signature, 8u, output_path);

            std::vector<uint8_t> ihdr;
            png_u32be(ihdr, width);
            png_u32be(ihdr, height);
            ihdr.push_back(static_cast<uint8_t>(bits_per_sample));
            ihdr.push_back(2u);
            ihdr.push_back(0u);
            ihdr.push_back(0u);
            ihdr.push_back(0u);
            std::vector<uint8_t> ihdr_chunk;
            png_chunk(ihdr_chunk, "IHDR", ihdr.data(), ihdr.size());
            png_write_stream(out, ihdr_chunk.data(), ihdr_chunk.size(), output_path);

            const uint8_t idat_length[4] = {
                static_cast<uint8_t>((zlib_bytes >> 24) & 0xffu),
                static_cast<uint8_t>((zlib_bytes >> 16) & 0xffu),
                static_cast<uint8_t>((zlib_bytes >> 8) & 0xffu),
                static_cast<uint8_t>(zlib_bytes & 0xffu),
            };
            png_write_stream(out, idat_length, 4u, output_path);
            const uint8_t idat_type[4] = {'I', 'D', 'A', 'T'};
            png_write_stream(out, idat_type, 4u, output_path);
            uint32_t crc = png_crc_update(0xffffffffu, idat_type, 4u);
            const uint8_t zlib_header[2] = {0x78u, 0x01u};
            png_write_crc(out, zlib_header, 2u, crc, output_path);

            uint32_t adler_a = 1u;
            uint32_t adler_b = 0u;
            uint64_t emitted = 0u;
            std::vector<uint8_t> block;
            block.reserve(65535u);
            const auto emit_block = [&](bool final_block) {
                const uint32_t len = static_cast<uint32_t>(block.size());
                const uint8_t hdr[5] = {
                    static_cast<uint8_t>(final_block ? 0x01u : 0x00u),
                    static_cast<uint8_t>(len & 0xffu),
                    static_cast<uint8_t>((len >> 8) & 0xffu),
                    static_cast<uint8_t>(~len & 0xffu),
                    static_cast<uint8_t>((~len >> 8) & 0xffu),
                };
                png_write_crc(out, hdr, 5u, crc, output_path);
                if (!block.empty()) {
                    png_write_crc(out, block.data(), block.size(), crc, output_path);
                }
                png_adler_update(adler_a, adler_b, block.data(), block.size());
                emitted += static_cast<uint64_t>(block.size());
                block.clear();
            };

            const auto* pixels = static_cast<const uint8_t*>(rgb_pixels);
            std::vector<uint8_t> row(row_bytes + 1u);
            for (uint32_t y = 0u; y < height; ++y) {
                row[0] = 0u;
                const uint8_t* src = pixels + static_cast<size_t>(y) * row_stride_bytes;
                if (itemsize == 1u || !host_is_little_endian()) {
                    std::memcpy(row.data() + 1u, src, row_bytes);
                } else {
                    for (size_t at = 0u; at < row_bytes; at += 2u) {
                        row[at + 1u] = src[at + 1u];
                        row[at + 2u] = src[at];
                    }
                }
                size_t pos = 0u;
                while (pos < row.size()) {
                    const size_t take = std::min<size_t>(65535u - block.size(), row.size() - pos);
                    block.insert(block.end(), row.data() + pos, row.data() + pos + take);
                    pos += take;
                    if (block.size() == 65535u) {
                        emit_block(emitted + static_cast<uint64_t>(block.size()) == raw_bytes64);
                    }
                }
            }
            if (!block.empty()) {
                emit_block(true);
            }
            if (emitted != raw_bytes64) {
                throw std::runtime_error("PNG scanline payload size mismatch");
            }
            const uint32_t adler = (adler_b << 16u) | adler_a;
            const uint8_t adler_bytes[4] = {
                static_cast<uint8_t>((adler >> 24) & 0xffu),
                static_cast<uint8_t>((adler >> 16) & 0xffu),
                static_cast<uint8_t>((adler >> 8) & 0xffu),
                static_cast<uint8_t>(adler & 0xffu),
            };
            png_write_crc(out, adler_bytes, 4u, crc, output_path);
            const uint32_t crc_final = crc ^ 0xffffffffu;
            const uint8_t crc_bytes[4] = {
                static_cast<uint8_t>((crc_final >> 24) & 0xffu),
                static_cast<uint8_t>((crc_final >> 16) & 0xffu),
                static_cast<uint8_t>((crc_final >> 8) & 0xffu),
                static_cast<uint8_t>(crc_final & 0xffu),
            };
            png_write_stream(out, crc_bytes, 4u, output_path);

            std::vector<uint8_t> iend_chunk;
            png_chunk(iend_chunk, "IEND", nullptr, 0u);
            png_write_stream(out, iend_chunk.data(), iend_chunk.size(), output_path);
            out.flush();
            if (!out) {
                throw std::runtime_error("Failed flushing PNG output: '" + output_path + "'");
            }
        }
        replace_file_atomic(tmp_path, target_path, output_path);
    } catch (...) {
        std::error_code rm_ec;
        std::filesystem::remove(tmp_path, rm_ec);
        throw;
    }
}

void write_text_atomic(const std::string& output_path, const std::string& utf8_text) {
    if (output_path.empty()) {
        throw std::runtime_error("Output path must be non-empty");
    }
    const std::filesystem::path target_path = std::filesystem::u8path(output_path);
    const std::filesystem::path parent = target_path.parent_path();
    if (!parent.empty()) {
        std::error_code ec;
        if (!std::filesystem::exists(parent, ec) || !std::filesystem::is_directory(parent, ec)) {
            throw std::runtime_error("Output directory does not exist: '" + parent.u8string() + "'");
        }
    }
    const std::filesystem::path tmp_path = make_temp_sibling_path(target_path);
    try {
        {
            std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
            if (!out) {
                throw std::runtime_error("Cannot create temporary project file: '" + tmp_path.u8string() + "'");
            }
            if (!utf8_text.empty()) {
                out.write(utf8_text.data(), static_cast<std::streamsize>(utf8_text.size()));
            }
            out.flush();
            if (!out) {
                throw std::runtime_error("Failed flushing project output: '" + output_path + "'");
            }
        }
        replace_file_atomic(tmp_path, target_path, output_path);
    } catch (...) {
        std::error_code rm_ec;
        std::filesystem::remove(tmp_path, rm_ec);
        throw;
    }
}

namespace {

std::string lower_trimmed(const std::string& input) {
    size_t begin = 0;
    size_t end = input.size();
    while (begin < end && (input[begin] == ' ' || input[begin] == '\t'
                           || input[begin] == '\r' || input[begin] == '\n' || input[begin] == '\0')) {
        ++begin;
    }
    while (end > begin && (input[end - 1] == ' ' || input[end - 1] == '\t'
                           || input[end - 1] == '\r' || input[end - 1] == '\n' || input[end - 1] == '\0')) {
        --end;
    }
    std::string out = input.substr(begin, end - begin);
    for (char& ch : out) {
        if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
    }
    return out;
}

bool unit_factor(const std::string& raw, double* factor) {
    static const std::unordered_map<std::string, double> units = {
        {"nm", 1e-3}, {"nanometer", 1e-3}, {"nanometers", 1e-3},
        {"um", 1.0}, {"\xC2\xB5m", 1.0}, {"\xB5m", 1.0}, {"\xCE\xBCm", 1.0},
        {"micron", 1.0}, {"microns", 1.0}, {"micronmeter", 1.0},
        {"micrometer", 1.0}, {"micrometers", 1.0},
        {"mm", 1e3}, {"millimeter", 1e3}, {"millimeters", 1e3},
        {"cm", 1e4}, {"centimeter", 1e4}, {"centimeters", 1e4},
        {"m", 1e6}, {"meter", 1e6}, {"meters", 1e6},
    };
    const auto it = units.find(lower_trimmed(raw));
    if (it == units.end()) return false;
    *factor = it->second;
    return true;
}

bool plausible_um(double value) {
    return std::isfinite(value) && value >= 1e-4 && value <= 1e3;
}

bool find_quoted(const std::string& text, const std::string& key, std::string* out) {
    const size_t pos = text.find(key);
    if (pos == std::string::npos) return false;
    size_t at = pos + key.size();
    if (at >= text.size() || text[at] != '"') return false;
    ++at;
    const size_t end = text.find('"', at);
    if (end == std::string::npos) return false;
    *out = text.substr(at, end - at);
    return true;
}

bool parse_decimal(const std::string& token, double* out) {
    if (token.empty()) return false;
    for (char ch : token) {
        if (!((ch >= '0' && ch <= '9') || ch == '.' || ch == 'e' || ch == 'E'
              || ch == '+' || ch == '-')) {
            return false;
        }
    }
    char* end = nullptr;
    const double value = std::strtod(token.c_str(), &end);
    if (end == token.c_str() || *end != '\0' || !std::isfinite(value)) return false;
    *out = value;
    return true;
}

bool read_calibration_tag_bytes(
        std::ifstream& in,
        const RawTag& tag,
        bool be,
        bool bigtiff,
        uint64_t file_size,
        uint64_t max_count,
        std::vector<uint8_t>* out) {
    const size_t elem_size = tiff_type_size(tag.ftype);
    if (elem_size == 0u || tag.count == 0u || tag.count > max_count
            || tag.count > std::numeric_limits<uint64_t>::max() / elem_size) {
        return false;
    }
    const uint64_t total_bytes = tag.count * elem_size;
    const size_t inline_limit = bigtiff ? 8u : 4u;
    try {
        if (total_bytes <= inline_limit) {
            out->assign(tag.inline_bytes, tag.inline_bytes + total_bytes);
            return true;
        }
        const uint64_t offset = bigtiff
            ? read_u64(tag.inline_bytes, be)
            : static_cast<uint64_t>(read_u32(tag.inline_bytes, be));
        if (offset > file_size || total_bytes > file_size - offset) return false;
        out->resize(static_cast<size_t>(total_bytes));
        read_exact(in, offset, out->data(), out->size(), "<metadata>");
        return true;
    } catch (...) {
        return false;
    }
}

}  // namespace

TiffCalibrationInfo detect_tiff_calibration(const std::string& path) {
    inspect_tiff(path);  // reject non-TIFFs and structurally invalid IFD0 before re-parsing
    std::ifstream in(std::filesystem::u8path(path), std::ios::binary);
    if (!in) {
        throw std::runtime_error("Cannot open TIFF file: '" + path + "'");
    }
    in.seekg(0, std::ios::end);
    const std::streamoff end_off = in.tellg();
    if (!in || end_off < 8) {
        throw std::runtime_error("Invalid or empty TIFF file: '" + path + "'");
    }
    const uint64_t file_size = static_cast<uint64_t>(end_off);
    uint8_t header[16]{};
    read_exact(in, 0u, header, 8u, path);
    bool big_endian = false;
    if (header[0] == 'I' && header[1] == 'I') {
        big_endian = false;
    } else if (header[0] == 'M' && header[1] == 'M') {
        big_endian = true;
    } else {
        throw std::runtime_error("Not a TIFF file (invalid byte-order signature): '" + path + "'");
    }
    const uint16_t magic = read_u16(header + 2, big_endian);
    bool is_bigtiff = false;
    uint64_t ifd_offset = 0u;
    if (magic == 42u) {
        ifd_offset = static_cast<uint64_t>(read_u32(header + 4, big_endian));
    } else if (magic == 43u) {
        if (file_size < 16u) {
            throw std::runtime_error("Truncated BigTIFF header: '" + path + "'");
        }
        read_exact(in, 8u, header + 8, 8u, path);
        if (read_u16(header + 4, big_endian) != 8u
                || read_u16(header + 6, big_endian) != 0u) {
            throw std::runtime_error("Unsupported BigTIFF offset size: '" + path + "'");
        }
        is_bigtiff = true;
        ifd_offset = read_u64(header + 8, big_endian);
    } else {
        throw std::runtime_error(
            "Not a TIFF file (unexpected magic " + std::to_string(magic) + "): '" + path + "'");
    }
    const uint64_t count_bytes = is_bigtiff ? 8u : 2u;
    const uint64_t entry_bytes = is_bigtiff ? 20u : 12u;
    if (ifd_offset < (is_bigtiff ? 16u : 8u) || ifd_offset > file_size
            || count_bytes > file_size - ifd_offset) {
        throw std::runtime_error("TIFF IFD0 offset out of bounds: '" + path + "'");
    }
    uint8_t cnt_buf[8]{};
    read_exact(in, ifd_offset, cnt_buf, static_cast<size_t>(count_bytes), path);
    const uint64_t n_entries = is_bigtiff
        ? read_u64(cnt_buf, big_endian)
        : static_cast<uint64_t>(read_u16(cnt_buf, big_endian));
    if (n_entries == 0u || n_entries > 4096u
            || n_entries > std::numeric_limits<uint64_t>::max() / entry_bytes) {
        throw std::runtime_error("TIFF IFD0 entry count invalid: '" + path + "'");
    }
    const uint64_t table_bytes = n_entries * entry_bytes;
    if (table_bytes > file_size - ifd_offset - count_bytes
            || table_bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        throw std::runtime_error("TIFF IFD0 extends past end of file: '" + path + "'");
    }
    std::vector<uint8_t> table(static_cast<size_t>(table_bytes));
    read_exact(in, ifd_offset + count_bytes, table.data(), table.size(), path);

    std::unordered_map<uint16_t, RawTag> tags;
    for (uint64_t i = 0; i < n_entries; ++i) {
        const uint64_t entry_off = i * entry_bytes;
        if (entry_off > table.size() || entry_bytes > table.size() - entry_off) {
            throw std::runtime_error("TIFF IFD0 entry out of bounds: '" + path + "'");
        }
        const uint8_t* ep = table.data() + static_cast<size_t>(entry_off);
        const uint16_t tag_id = read_u16(ep, big_endian);
        if (tag_id != 270u && tag_id != 282u && tag_id != 296u) continue;
        RawTag raw{};
        raw.ftype = read_u16(ep + 2, big_endian);
        if (is_bigtiff) {
            raw.count = read_u64(ep + 4, big_endian);
            std::memcpy(raw.inline_bytes, ep + 12, 8u);
        } else {
            raw.count = static_cast<uint64_t>(read_u32(ep + 4, big_endian));
            std::memcpy(raw.inline_bytes, ep + 8, 4u);
        }
        tags[tag_id] = raw;
    }

    std::string description;
    const auto desc_it = tags.find(270u);
    if (desc_it != tags.end() && desc_it->second.ftype == kTypeAscii) {
        std::vector<uint8_t> bytes;
        if (read_calibration_tag_bytes(in, desc_it->second, big_endian, is_bigtiff,
                                       file_size, 1u << 20, &bytes)) {
            size_t len = 0;
            while (len < bytes.size() && bytes[len] != 0u) ++len;
            description.assign(reinterpret_cast<const char*>(bytes.data()), len);
        }
    }

    bool has_xres = false;
    double xres = 0.0;
    const auto xres_it = tags.find(282u);
    if (xres_it != tags.end() && xres_it->second.ftype == kTypeRational) {
        std::vector<uint8_t> bytes;
        if (read_calibration_tag_bytes(in, xres_it->second, big_endian, is_bigtiff,
                                       file_size, 16u, &bytes) && bytes.size() >= 8u) {
            const uint32_t num = read_u32(bytes.data(), big_endian);
            const uint32_t den = read_u32(bytes.data() + 4, big_endian);
            if (den != 0u) {
                xres = static_cast<double>(num) / static_cast<double>(den);
                has_xres = std::isfinite(xres) && xres > 0.0;
            }
        }
    }

    uint16_t resunit = 2u;
    const auto unit_it = tags.find(296u);
    if (unit_it != tags.end() && unit_it->second.ftype == kTypeShort
            && unit_it->second.count == 1u) {
        std::vector<uint8_t> bytes;
        if (read_calibration_tag_bytes(in, unit_it->second, big_endian, is_bigtiff,
                                       file_size, 1u, &bytes) && bytes.size() >= 2u) {
            resunit = read_u16(bytes.data(), big_endian);
        }
    }

    TiffCalibrationInfo result;
    if (description.find("PhysicalSizeX=") != std::string::npos) {
        std::string value_text;
        std::string unit_text = "\xC2\xB5m";
        std::string found_unit;
        double value = 0.0;
        if (find_quoted(description, "PhysicalSizeX=", &value_text)
                && parse_decimal(value_text, &value)) {
            if (find_quoted(description, "PhysicalSizeXUnit=", &found_unit)) unit_text = found_unit;
            double factor = 0.0;
            if (unit_factor(unit_text, &factor) && plausible_um(value * factor)) {
                result.found = true;
                result.um_per_pixel = value * factor;
                return result;
            }
        }
    }
    if (description.find("ImageJ=") != std::string::npos && has_xres) {
        const size_t at = description.find("unit=");
        if (at != std::string::npos) {
            size_t begin = at + 5u;
            size_t end = begin;
            while (end < description.size() && description[end] != '\r'
                   && description[end] != '\n' && description[end] != ';') {
                ++end;
            }
            double factor = 0.0;
            if (unit_factor(description.substr(begin, end - begin), &factor)
                    && plausible_um(factor / xres)) {
                result.found = true;
                result.um_per_pixel = factor / xres;
                return result;
            }
        }
    }
    if (resunit == 3u && has_xres && plausible_um(1e4 / xres)) {
        result.found = true;
        result.um_per_pixel = 1e4 / xres;
    }
    return result;
}

const char* compression_name(uint16_t code) noexcept {
    switch (code) {
        case 1u: return "none";
        case 5u: return "lzw";
        case 7u: return "jpeg";
        case 8u:
        case 32946u: return "deflate";
        case 32773u: return "packbits";
        case 50000u: return "zstd";
        default: return "other";
    }
}

const char* photometric_name(uint16_t code) noexcept {
    switch (code) {
        case 0u: return "miniswhite";
        case 1u: return "minisblack";
        case 2u: return "rgb";
        case 3u: return "palette";
        case 5u: return "cmyk";
        case 6u: return "ycbcr";
        default: return "other";
    }
}

const char* sample_format_name(uint16_t code) noexcept {
    switch (code) {
        case 1u: return "uint";
        case 2u: return "int";
        case 3u: return "float";
        default: return "unknown";
    }
}

}  // namespace openfocus::native_cli
