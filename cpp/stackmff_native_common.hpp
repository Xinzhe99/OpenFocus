#pragma once

#include "gpu_opencl_runtime.hpp"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <string>
#include <system_error>

namespace openfocus::stackmff {
namespace detail {

struct FileKey {
    std::string path;
    uint64_t size = 0;
    int64_t mtime = 0;
    bool operator==(const FileKey& o) const {
        return size == o.size && mtime == o.mtime && path == o.path;
    }
};

inline FileKey make_file_key(const std::string& path) {
    FileKey k;
    k.path = path;
    std::error_code ec;
    const auto fs_path = std::filesystem::u8path(path);
    auto st_size = std::filesystem::file_size(fs_path, ec);
    if (!ec) k.size = static_cast<uint64_t>(st_size);
    auto st_time = std::filesystem::last_write_time(fs_path, ec);
    if (!ec) k.mtime = static_cast<int64_t>(st_time.time_since_epoch().count());
    return k;
}

struct ClBuf {
    const openfocus::gpu::OpenClLibrary* lib = nullptr;
    openfocus::gpu::cl::cl_mem mem = nullptr;
    size_t bytes = 0;
    ClBuf() = default;
    ClBuf(const ClBuf&) = delete;
    ClBuf& operator=(const ClBuf&) = delete;
    ClBuf(ClBuf&& o) noexcept : lib(o.lib), mem(o.mem), bytes(o.bytes) {
        o.mem = nullptr;
        o.bytes = 0;
    }
    ClBuf& operator=(ClBuf&& o) noexcept {
        if (this != &o) {
            release();
            lib = o.lib;
            mem = o.mem;
            bytes = o.bytes;
            o.mem = nullptr;
            o.bytes = 0;
        }
        return *this;
    }
    void release() {
        if (mem && lib) {
            lib->api().release_mem_object(mem);
            mem = nullptr;
            bytes = 0;
        }
    }
    ~ClBuf() { release(); }
};

inline float cpu_gelu(float x) {
    return 0.5f * x * (1.0f + std::erff(x * 0.7071067811865475244f));
}

}  // namespace detail
}  // namespace openfocus::stackmff
