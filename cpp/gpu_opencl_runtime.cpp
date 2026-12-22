#include "gpu_opencl_runtime.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
#include <limits>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace openfocus {
namespace gpu {

namespace cl {

bool OpenClDispatchTable::has_required_symbols() const noexcept {
    return get_platform_ids != nullptr &&
           get_platform_info != nullptr &&
           get_device_ids != nullptr &&
           get_device_info != nullptr &&
           create_context != nullptr &&
           release_context != nullptr &&
           create_command_queue != nullptr &&
           release_command_queue != nullptr &&
           flush != nullptr &&
           finish != nullptr &&
           create_buffer != nullptr &&
           release_mem_object != nullptr &&
           enqueue_read_buffer != nullptr &&
           enqueue_write_buffer != nullptr &&
           enqueue_copy_buffer != nullptr &&
           create_program_with_source != nullptr &&
           build_program != nullptr &&
           get_program_build_info != nullptr &&
           release_program != nullptr &&
           create_kernel != nullptr &&
           release_kernel != nullptr &&
           set_kernel_arg != nullptr &&
           enqueue_nd_range_kernel != nullptr &&
           wait_for_events != nullptr &&
           release_event != nullptr;
}

const char* error_name(cl_int err) noexcept {
    switch (err) {
        case kSuccess: return "CL_SUCCESS";
        case kDeviceNotFound: return "CL_DEVICE_NOT_FOUND";
        case kDeviceNotAvailable: return "CL_DEVICE_NOT_AVAILABLE";
        case kCompilerNotAvailable: return "CL_COMPILER_NOT_AVAILABLE";
        case kMemObjectAllocationFailure: return "CL_MEM_OBJECT_ALLOCATION_FAILURE";
        case kOutOfResources: return "CL_OUT_OF_RESOURCES";
        case kOutOfHostMemory: return "CL_OUT_OF_HOST_MEMORY";
        case kBuildProgramFailure: return "CL_BUILD_PROGRAM_FAILURE";
        case kInvalidValue: return "CL_INVALID_VALUE";
        case kInvalidDeviceType: return "CL_INVALID_DEVICE_TYPE";
        case kInvalidPlatform: return "CL_INVALID_PLATFORM";
        case kInvalidDevice: return "CL_INVALID_DEVICE";
        case kInvalidContext: return "CL_INVALID_CONTEXT";
        case kInvalidQueueProperties: return "CL_INVALID_QUEUE_PROPERTIES";
        case kInvalidCommandQueue: return "CL_INVALID_COMMAND_QUEUE";
        case kInvalidHostPtr: return "CL_INVALID_HOST_PTR";
        case kInvalidMemObject: return "CL_INVALID_MEM_OBJECT";
        case kInvalidProgram: return "CL_INVALID_PROGRAM";
        case kInvalidProgramExecutable: return "CL_INVALID_PROGRAM_EXECUTABLE";
        case kInvalidKernelName: return "CL_INVALID_KERNEL_NAME";
        case kInvalidKernel: return "CL_INVALID_KERNEL";
        case kInvalidArgIndex: return "CL_INVALID_ARG_INDEX";
        case kInvalidArgValue: return "CL_INVALID_ARG_VALUE";
        case kInvalidArgSize: return "CL_INVALID_ARG_SIZE";
        case kInvalidWorkGroupSize: return "CL_INVALID_WORK_GROUP_SIZE";
        case kInvalidBufferSize: return "CL_INVALID_BUFFER_SIZE";
        case kPlatformNotFoundKhr: return "CL_PLATFORM_NOT_FOUND_KHR";
        default: return "CL_UNKNOWN_ERROR";
    }
}

}  // namespace cl

namespace {

template <typename FnPtr>
bool resolve_symbol(void* lib_handle, const char* name, FnPtr& out_fn) noexcept {
    out_fn = nullptr;
    if (lib_handle == nullptr || name == nullptr) {
        return false;
    }
#if defined(_WIN32)
    FARPROC sym = GetProcAddress(static_cast<HMODULE>(lib_handle), name);
    if (sym == nullptr) {
        return false;
    }
    static_assert(sizeof(FnPtr) == sizeof(sym), "Function pointer size mismatch");
    std::memcpy(&out_fn, &sym, sizeof(FnPtr));
    return out_fn != nullptr;
#else
    void* sym = dlsym(lib_handle, name);
    if (sym == nullptr) {
        return false;
    }
    static_assert(sizeof(FnPtr) == sizeof(sym), "Pointer size mismatch");
    std::memcpy(&out_fn, &sym, sizeof(FnPtr));
    return out_fn != nullptr;
#endif
}

void* open_shared_library(const std::string& path, std::string& out_error) noexcept {
    try {
#if defined(_WIN32)
        HMODULE mod = LoadLibraryA(path.c_str());
        if (mod == nullptr) {
            const DWORD code = GetLastError();
            out_error = "LoadLibraryA('" + path + "') failed with Win32 error " + std::to_string(code);
            return nullptr;
        }
        return static_cast<void*>(mod);
#else
        (void)dlerror();
        void* handle = dlopen(path.c_str(), RTLD_LAZY | RTLD_LOCAL);
        if (handle == nullptr) {
            const char* err = dlerror();
            out_error = "dlopen('" + path + "') failed: " + (err ? err : "unknown error");
            return nullptr;
        }
        return handle;
#endif
    } catch (...) {
        return nullptr;
    }
}

void close_shared_library(void* handle) noexcept {
    if (handle == nullptr) {
        return;
    }
#if defined(_WIN32)
    FreeLibrary(static_cast<HMODULE>(handle));
#else
    dlclose(handle);
#endif
}

std::string trim_cl_string(const std::vector<char>& raw) {
    std::size_t len = raw.size();
    while (len > 0 && raw[len - 1] == '\0') {
        --len;
    }
    std::size_t start = 0;
    while (start < len && std::isspace(static_cast<unsigned char>(raw[start]))) {
        ++start;
    }
    while (len > start && std::isspace(static_cast<unsigned char>(raw[len - 1]))) {
        --len;
    }
    return std::string(raw.data() + start, len - start);
}

std::string query_platform_string(
    const cl::OpenClDispatchTable& api,
    cl::cl_platform_id platform,
    cl::cl_platform_info param) {
    std::size_t size = 0;
    if (api.get_platform_info(platform, param, 0, nullptr, &size) != cl::kSuccess || size == 0) {
        return {};
    }
    std::vector<char> buf(size, '\0');
    if (api.get_platform_info(platform, param, size, buf.data(), nullptr) != cl::kSuccess) {
        return {};
    }
    return trim_cl_string(buf);
}

std::string query_device_string(
    const cl::OpenClDispatchTable& api,
    cl::cl_device_id device,
    cl::cl_device_info param) {
    std::size_t size = 0;
    if (api.get_device_info(device, param, 0, nullptr, &size) != cl::kSuccess || size == 0) {
        return {};
    }
    std::vector<char> buf(size, '\0');
    if (api.get_device_info(device, param, size, buf.data(), nullptr) != cl::kSuccess) {
        return {};
    }
    return trim_cl_string(buf);
}

template <typename T>
bool query_device_scalar(
    const cl::OpenClDispatchTable& api,
    cl::cl_device_id device,
    cl::cl_device_info param,
    T& out_val) noexcept {
    T tmp{};
    if (api.get_device_info(device, param, sizeof(T), &tmp, nullptr) != cl::kSuccess) {
        return false;
    }
    out_val = tmp;
    return true;
}

bool has_extension_token(const std::string& extensions, const char* token) noexcept {
    if (token == nullptr || *token == '\0') {
        return false;
    }
    const std::size_t token_len = std::strlen(token);
    std::size_t pos = 0;
    while (pos < extensions.size()) {
        while (pos < extensions.size() && std::isspace(static_cast<unsigned char>(extensions[pos]))) {
            ++pos;
        }
        const std::size_t start = pos;
        while (pos < extensions.size() && !std::isspace(static_cast<unsigned char>(extensions[pos]))) {
            ++pos;
        }
        if ((pos - start) == token_len && extensions.compare(start, token_len, token) == 0) {
            return true;
        }
    }
    return false;
}

DeviceType classify_device_type(cl::cl_device_type raw_type) noexcept {
    if ((raw_type & cl::kDeviceTypeGpu) != 0ULL) {
        return DeviceType::GPU;
    }
    if ((raw_type & cl::kDeviceTypeAccelerator) != 0ULL) {
        return DeviceType::Accelerator;
    }
    if ((raw_type & cl::kDeviceTypeCpu) != 0ULL) {
        return DeviceType::CPU;
    }
    if ((raw_type & cl::kDeviceTypeCustom) != 0ULL) {
        return DeviceType::Custom;
    }
    return DeviceType::Other;
}

std::uint64_t next_power_of_two(std::uint64_t v) noexcept {
    if (v <= 1ULL) {
        return 1ULL;
    }
    if (v > (1ULL << 63)) {
        return 0ULL;  // Overflow sentinel
    }
    --v;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    v |= v >> 32;
    return v + 1ULL;
}

// Compact pure-C++17 SHA-256 for collision-free kernel source + options hashing.
class Sha256 {
public:
    void update(const std::uint8_t* data, std::size_t len) noexcept {
        for (std::size_t i = 0; i < len; ++i) {
            block_[block_len_++] = data[i];
            if (block_len_ == 64) {
                compress(block_);
                total_bits_ += 512ULL;
                block_len_ = 0;
            }
        }
    }

    std::string final_hex() {
        total_bits_ += static_cast<std::uint64_t>(block_len_) * 8ULL;
        block_[block_len_++] = 0x80u;
        if (block_len_ > 56) {
            while (block_len_ < 64) {
                block_[block_len_++] = 0u;
            }
            compress(block_);
            block_len_ = 0;
        }
        while (block_len_ < 56) {
            block_[block_len_++] = 0u;
        }
        for (int i = 7; i >= 0; --i) {
            block_[block_len_++] = static_cast<std::uint8_t>((total_bits_ >> (i * 8)) & 0xFFu);
        }
        compress(block_);

        static constexpr char kHex[] = "0123456789abcdef";
        std::string out(64, '0');
        for (std::size_t i = 0; i < 8; ++i) {
            const std::uint32_t w = state_[i];
            for (std::size_t j = 0; j < 8; ++j) {
                out[i * 8 + j] = kHex[(w >> ((7 - j) * 4)) & 0xFu];
            }
        }
        return out;
    }

private:
    static std::uint32_t rotr(std::uint32_t x, std::uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void compress(const std::uint8_t block[64]) noexcept {
        static constexpr std::array<std::uint32_t, 64> kK = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
            0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
            0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
            0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
            0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
            0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
            0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
            0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
        };

        std::uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<std::uint32_t>(block[i * 4]) << 24) |
                   (static_cast<std::uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<std::uint32_t>(block[i * 4 + 2]) << 8) |
                   static_cast<std::uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const std::uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const std::uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        std::uint32_t a = state_[0];
        std::uint32_t b = state_[1];
        std::uint32_t c = state_[2];
        std::uint32_t d = state_[3];
        std::uint32_t e = state_[4];
        std::uint32_t f = state_[5];
        std::uint32_t g = state_[6];
        std::uint32_t h = state_[7];

        for (int i = 0; i < 64; ++i) {
            const std::uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const std::uint32_t ch = (e & f) ^ ((~e) & g);
            const std::uint32_t t1 = h + s1 + ch + kK[static_cast<std::size_t>(i)] + w[i];
            const std::uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const std::uint32_t t2 = s0 + maj;

            h = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }

        state_[0] += a;
        state_[1] += b;
        state_[2] += c;
        state_[3] += d;
        state_[4] += e;
        state_[5] += f;
        state_[6] += g;
        state_[7] += h;
    }

    std::array<std::uint32_t, 8> state_ = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    std::uint8_t block_[64] = {};
    std::size_t block_len_ = 0;
    std::uint64_t total_bits_ = 0;
};

}  // namespace

const char* device_type_name(DeviceType type) noexcept {
    switch (type) {
        case DeviceType::GPU: return "GPU";
        case DeviceType::CPU: return "CPU";
        case DeviceType::Accelerator: return "Accelerator";
        case DeviceType::Custom: return "Custom";
        case DeviceType::Other: return "Other";
    }
    return "Other";
}

const char* pool_status_name(PoolAcquireStatus status) noexcept {
    switch (status) {
        case PoolAcquireStatus::Ok: return "ok";
        case PoolAcquireStatus::InvalidSize: return "invalid_size";
        case PoolAcquireStatus::Oversize: return "oversize";
        case PoolAcquireStatus::BudgetExceeded: return "budget_exceeded";
        case PoolAcquireStatus::PoolClosed: return "pool_closed";
        case PoolAcquireStatus::BackendFailed: return "backend_failed";
    }
    return "unknown";
}

// ---------------------------------------------------------------------------
// OpenClLibrary
// ---------------------------------------------------------------------------

OpenClLibrary::~OpenClLibrary() noexcept {
    unload();
}

OpenClLibrary::OpenClLibrary(OpenClLibrary&& other) noexcept
    : handle_(other.handle_),
      loaded_path_(std::move(other.loaded_path_)),
      last_error_(std::move(other.last_error_)),
      api_(other.api_) {
    other.handle_ = nullptr;
    other.api_ = {};
}

OpenClLibrary& OpenClLibrary::operator=(OpenClLibrary&& other) noexcept {
    if (this != &other) {
        unload();
        handle_ = other.handle_;
        loaded_path_ = std::move(other.loaded_path_);
        last_error_ = std::move(other.last_error_);
        api_ = other.api_;
        other.handle_ = nullptr;
        other.api_ = {};
    }
    return *this;
}

std::vector<std::string> OpenClLibrary::default_library_candidates() {
#if defined(_WIN32)
    return {"OpenCL.dll"};
#elif defined(__APPLE__)
    return {
        "/System/Library/Frameworks/OpenCL.framework/OpenCL",
        "/System/Library/Frameworks/OpenCL.framework/Versions/Current/OpenCL",
    };
#else
    return {"libOpenCL.so.1", "libOpenCL.so"};
#endif
}

const OpenClLibrary& OpenClLibrary::shared() noexcept {
    static OpenClLibrary instance;
    static std::once_flag init_flag;
    std::call_once(init_flag, []() {
        (void)instance.load();
    });
    return instance;
}

bool OpenClLibrary::load() noexcept {
    try {
        return load(default_library_candidates());
    } catch (...) {
        return false;
    }
}

bool OpenClLibrary::load(const std::vector<std::string>& candidates) noexcept {
    unload();
    try {
        if (candidates.empty()) {
            last_error_ = "No OpenCL library candidates provided";
            return false;
        }
        std::string combined_errors;
        for (const std::string& candidate : candidates) {
            if (candidate.empty()) {
                continue;
            }
            std::string open_err;
            void* handle = open_shared_library(candidate, open_err);
            if (handle == nullptr) {
                if (!combined_errors.empty()) {
                    combined_errors += "; ";
                }
                combined_errors += open_err;
                continue;
            }

            cl::OpenClDispatchTable tbl{};
            resolve_symbol(handle, "clGetPlatformIDs", tbl.get_platform_ids);
            resolve_symbol(handle, "clGetPlatformInfo", tbl.get_platform_info);
            resolve_symbol(handle, "clGetDeviceIDs", tbl.get_device_ids);
            resolve_symbol(handle, "clGetDeviceInfo", tbl.get_device_info);

            resolve_symbol(handle, "clCreateContext", tbl.create_context);
            resolve_symbol(handle, "clReleaseContext", tbl.release_context);
            resolve_symbol(handle, "clCreateCommandQueue", tbl.create_command_queue);
            resolve_symbol(handle, "clReleaseCommandQueue", tbl.release_command_queue);
            resolve_symbol(handle, "clFlush", tbl.flush);
            resolve_symbol(handle, "clFinish", tbl.finish);

            resolve_symbol(handle, "clCreateBuffer", tbl.create_buffer);
            resolve_symbol(handle, "clReleaseMemObject", tbl.release_mem_object);
            resolve_symbol(handle, "clEnqueueReadBuffer", tbl.enqueue_read_buffer);
            resolve_symbol(handle, "clEnqueueWriteBuffer", tbl.enqueue_write_buffer);
            resolve_symbol(handle, "clEnqueueCopyBuffer", tbl.enqueue_copy_buffer);
            resolve_symbol(handle, "clEnqueueFillBuffer", tbl.enqueue_fill_buffer);

            resolve_symbol(handle, "clCreateProgramWithSource", tbl.create_program_with_source);
            resolve_symbol(handle, "clBuildProgram", tbl.build_program);
            resolve_symbol(handle, "clGetProgramBuildInfo", tbl.get_program_build_info);
            resolve_symbol(handle, "clReleaseProgram", tbl.release_program);

            resolve_symbol(handle, "clCreateKernel", tbl.create_kernel);
            resolve_symbol(handle, "clReleaseKernel", tbl.release_kernel);
            resolve_symbol(handle, "clSetKernelArg", tbl.set_kernel_arg);
            resolve_symbol(handle, "clEnqueueNDRangeKernel", tbl.enqueue_nd_range_kernel);

            resolve_symbol(handle, "clWaitForEvents", tbl.wait_for_events);
            resolve_symbol(handle, "clReleaseEvent", tbl.release_event);

            if (!tbl.has_required_symbols()) {
                close_shared_library(handle);
                if (!combined_errors.empty()) {
                    combined_errors += "; ";
                }
                combined_errors += "Library '" + candidate + "' is missing required OpenCL 1.2 symbols";
                continue;
            }

            handle_ = handle;
            api_ = tbl;
            loaded_path_ = candidate;
            last_error_.clear();
            return true;
        }
        last_error_ = combined_errors.empty()
                          ? "OpenCL runtime library unavailable"
                          : combined_errors;
        return false;
    } catch (...) {
        unload();
        return false;
    }
}

void OpenClLibrary::unload() noexcept {
    if (handle_ != nullptr) {
        close_shared_library(handle_);
        handle_ = nullptr;
    }
    api_ = {};
    loaded_path_.clear();
}

// ---------------------------------------------------------------------------
// Device discovery
// ---------------------------------------------------------------------------

std::vector<OpenClDeviceInfo> discover_opencl_devices(
    const OpenClLibrary& lib, bool include_unavailable) noexcept {
    std::vector<OpenClDeviceInfo> result;
    if (!lib.is_loaded()) {
        return result;
    }
    try {
        const auto& api = lib.api();
        cl::cl_uint num_platforms = 0;
        const cl::cl_int plat_count_err = api.get_platform_ids(0, nullptr, &num_platforms);
        if (plat_count_err != cl::kSuccess || num_platforms == 0) {
            return result;
        }

        std::vector<cl::cl_platform_id> platforms(num_platforms, nullptr);
        if (api.get_platform_ids(num_platforms, platforms.data(), &num_platforms) != cl::kSuccess) {
            return result;
        }
        platforms.resize(num_platforms);

        std::uint32_t global_device_idx = 0;
        for (std::uint32_t p_idx = 0; p_idx < platforms.size(); ++p_idx) {
            cl::cl_platform_id platform = platforms[p_idx];
            if (platform == nullptr) {
                continue;
            }

            const std::string plat_name = query_platform_string(api, platform, cl::kPlatformName);
            const std::string plat_vendor = query_platform_string(api, platform, cl::kPlatformVendor);
            const std::string plat_version = query_platform_string(api, platform, cl::kPlatformVersion);

            cl::cl_uint num_devices = 0;
            const cl::cl_int dev_count_err =
                api.get_device_ids(platform, cl::kDeviceTypeAll, 0, nullptr, &num_devices);
            if (dev_count_err != cl::kSuccess || num_devices == 0) {
                continue;
            }

            std::vector<cl::cl_device_id> devices(num_devices, nullptr);
            if (api.get_device_ids(platform, cl::kDeviceTypeAll, num_devices, devices.data(), &num_devices) !=
                cl::kSuccess) {
                continue;
            }
            devices.resize(num_devices);

            for (std::uint32_t d_idx = 0; d_idx < devices.size(); ++d_idx) {
                cl::cl_device_id dev = devices[d_idx];
                if (dev == nullptr) {
                    continue;
                }

                cl::cl_bool dev_avail = cl::kFalse;
                cl::cl_bool compiler_avail = cl::kFalse;
                query_device_scalar(api, dev, cl::kDeviceAvailable, dev_avail);
                query_device_scalar(api, dev, cl::kDeviceCompilerAvailable, compiler_avail);
                const bool is_usable = (dev_avail != cl::kFalse) && (compiler_avail != cl::kFalse);
                if (!include_unavailable && !is_usable) {
                    continue;
                }

                OpenClDeviceInfo info;
                info.platform_index = p_idx;
                info.device_index = global_device_idx++;
                info.platform_device_index = d_idx;
                info.platform_name = plat_name;
                info.platform_vendor = plat_vendor;
                info.platform_version = plat_version;
                info.device_name = query_device_string(api, dev, cl::kDeviceName);
                info.vendor = query_device_string(api, dev, cl::kDeviceVendor);
                info.driver_version = query_device_string(api, dev, cl::kDriverVersion);
                info.device_version = query_device_string(api, dev, cl::kDeviceVersion);

                cl::cl_device_type raw_type = 0;
                if (query_device_scalar(api, dev, cl::kDeviceType, raw_type)) {
                    info.device_type = classify_device_type(raw_type);
                }

                cl::cl_ulong global_mem = 0;
                if (query_device_scalar(api, dev, cl::kDeviceGlobalMemSize, global_mem)) {
                    info.global_mem_bytes = global_mem;
                }

                cl::cl_ulong max_alloc = 0;
                if (query_device_scalar(api, dev, cl::kDeviceMaxMemAllocSize, max_alloc)) {
                    info.max_alloc_bytes = max_alloc;
                }

                cl::cl_ulong local_mem = 0;
                if (query_device_scalar(api, dev, cl::kDeviceLocalMemSize, local_mem)) {
                    info.local_mem_bytes = local_mem;
                }

                cl::cl_uint cu = 0;
                if (query_device_scalar(api, dev, cl::kDeviceMaxComputeUnits, cu)) {
                    info.compute_units = cu;
                }

                std::size_t max_wg = 0;
                if (query_device_scalar(api, dev, cl::kDeviceMaxWorkGroupSize, max_wg)) {
                    info.max_work_group_size = max_wg;
                }

                const std::string extensions = query_device_string(api, dev, cl::kDeviceExtensions);
                info.fp64_supported = has_extension_token(extensions, "cl_khr_fp64");

                cl::cl_bool unified = cl::kFalse;
                if (query_device_scalar(api, dev, cl::kDeviceHostUnifiedMemory, unified)) {
                    info.host_unified_memory = (unified != cl::kFalse);
                }

                info.available = is_usable;
                info.platform_id = platform;
                info.device_id = dev;
                result.push_back(std::move(info));
            }
        }
    } catch (...) {
        result.clear();
    }
    return result;
}

std::vector<OpenClDeviceInfo> discover_opencl_devices(bool include_unavailable) noexcept {
    return discover_opencl_devices(OpenClLibrary::shared(), include_unavailable);
}

bool opencl_available() noexcept {
    const OpenClLibrary& lib = OpenClLibrary::shared();
    if (!lib.is_loaded()) {
        return false;
    }
    return !discover_opencl_devices(lib, false).empty();
}

bool select_best_device(
    const std::vector<OpenClDeviceInfo>& devices,
    OpenClDeviceInfo& out_device,
    bool allow_cpu) noexcept {
    const OpenClDeviceInfo* best = nullptr;
    auto rank = [](const OpenClDeviceInfo& d) -> int {
        if (d.device_type == DeviceType::GPU) {
            return d.host_unified_memory ? 2 : 3;  // Prefer discrete GPU over integrated
        }
        if (d.device_type == DeviceType::Accelerator) {
            return 1;
        }
        return 0;
    };

    for (const OpenClDeviceInfo& d : devices) {
        if (!d.available) {
            continue;
        }
        if (!allow_cpu && d.device_type == DeviceType::CPU) {
            continue;
        }
        if (best == nullptr) {
            best = &d;
            continue;
        }
        const int r_cand = rank(d);
        const int r_best = rank(*best);
        if (r_cand > r_best ||
            (r_cand == r_best && d.global_mem_bytes > best->global_mem_bytes) ||
            (r_cand == r_best && d.global_mem_bytes == best->global_mem_bytes &&
             d.compute_units > best->compute_units)) {
            best = &d;
        }
    }

    if (best == nullptr) {
        return false;
    }
    try {
        out_device = *best;
        return true;
    } catch (...) {
        return false;
    }
}

// ---------------------------------------------------------------------------
// MockBufferBackend
// ---------------------------------------------------------------------------

MockBufferBackend::MockBufferBackend(std::uint64_t max_single_alloc_bytes) noexcept
    : max_single_alloc_bytes_(max_single_alloc_bytes) {}

BufferHandle MockBufferBackend::allocate(
    std::uint64_t bytes, cl::cl_mem_flags /*flags*/, std::string* out_error) noexcept {
    try {
        std::lock_guard<std::mutex> lock(mutex_);
        if (bytes == 0) {
            if (out_error != nullptr) {
                *out_error = "MockBufferBackend: zero-byte allocation rejected";
            }
            return nullptr;
        }
        if (max_single_alloc_bytes_ > 0 && bytes > max_single_alloc_bytes_) {
            if (out_error != nullptr) {
                *out_error = "MockBufferBackend: requested bytes exceed backend allocation cap";
            }
            return nullptr;
        }
        if (fail_next_allocs_ > 0) {
            --fail_next_allocs_;
            if (out_error != nullptr) {
                *out_error = "MockBufferBackend: injected allocation failure";
            }
            return nullptr;
        }
        const std::uintptr_t token = static_cast<std::uintptr_t>(next_token_++);
        BufferHandle handle = reinterpret_cast<BufferHandle>(token << 4);
        live_[handle] = bytes;
        live_bytes_ += bytes;
        ++total_allocs_;
        return handle;
    } catch (...) {
        return nullptr;
    }
}

void MockBufferBackend::deallocate(BufferHandle handle) noexcept {
    if (handle == nullptr) {
        return;
    }
    try {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = live_.find(handle);
        if (it == live_.end()) {
            return;
        }
        live_bytes_ -= it->second;
        live_.erase(it);
        ++total_frees_;
        freed_order_.push_back(handle);
    } catch (...) {
    }
}

void MockBufferBackend::set_fail_next_allocs(std::uint64_t count) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    fail_next_allocs_ = count;
}

std::uint64_t MockBufferBackend::total_allocs() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return total_allocs_;
}

std::uint64_t MockBufferBackend::total_frees() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return total_frees_;
}

std::size_t MockBufferBackend::live_count() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return live_.size();
}

std::uint64_t MockBufferBackend::live_bytes() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return live_bytes_;
}

std::vector<BufferHandle> MockBufferBackend::freed_order() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return freed_order_;
}

// ---------------------------------------------------------------------------
// OpenClBufferBackend
// ---------------------------------------------------------------------------

OpenClBufferBackend::OpenClBufferBackend(const OpenClLibrary* lib, cl::cl_context context) noexcept
    : lib_(lib), context_(context) {}

BufferHandle OpenClBufferBackend::allocate(
    std::uint64_t bytes, cl::cl_mem_flags flags, std::string* out_error) noexcept {
    if (lib_ == nullptr || !lib_->is_loaded() || context_ == nullptr) {
        if (out_error != nullptr) {
            try {
                *out_error = "OpenClBufferBackend: invalid OpenCL library or context";
            } catch (...) {
            }
        }
        return nullptr;
    }
    if (bytes == 0 || bytes > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        if (out_error != nullptr) {
            try {
                *out_error = "OpenClBufferBackend: invalid buffer size";
            } catch (...) {
            }
        }
        return nullptr;
    }
    cl::cl_int err = cl::kSuccess;
    cl::cl_mem mem = lib_->api().create_buffer(
        context_, flags, static_cast<std::size_t>(bytes), nullptr, &err);
    if (err != cl::kSuccess || mem == nullptr) {
        if (out_error != nullptr) {
            try {
                *out_error = std::string("clCreateBuffer failed: ") + cl::error_name(err) +
                             " (" + std::to_string(err) + ")";
            } catch (...) {
            }
        }
        return nullptr;
    }
    return static_cast<BufferHandle>(mem);
}

void OpenClBufferBackend::deallocate(BufferHandle handle) noexcept {
    if (handle == nullptr || lib_ == nullptr || !lib_->is_loaded()) {
        return;
    }
    (void)lib_->api().release_mem_object(static_cast<cl::cl_mem>(handle));
}

// ---------------------------------------------------------------------------
// DeviceBufferPool
// ---------------------------------------------------------------------------

DeviceBufferPool::DeviceBufferPool(
    std::shared_ptr<IBufferBackend> backend, BufferPoolConfig config) noexcept
    : backend_(std::move(backend)), config_(config) {
    stats_.max_pool_bytes = config_.max_pool_bytes;
}

DeviceBufferPool::~DeviceBufferPool() noexcept {
    (void)release();
}

std::uint64_t DeviceBufferPool::compute_bucket_bytes(
    std::uint64_t requested_bytes, const BufferPoolConfig& config) noexcept {
    if (requested_bytes == 0 || config.max_pool_bytes == 0) {
        return 0;
    }
    const std::uint64_t effective_max =
        (config.max_single_alloc_bytes > 0 && config.max_single_alloc_bytes < config.max_pool_bytes)
            ? config.max_single_alloc_bytes
            : config.max_pool_bytes;
    if (requested_bytes > effective_max) {
        return 0;
    }
    if (!config.power_of_two_buckets) {
        return requested_bytes;
    }
    const std::uint64_t floor_bytes = std::max<std::uint64_t>(1ULL, config.min_bucket_bytes);
    const std::uint64_t target = std::max<std::uint64_t>(requested_bytes, floor_bytes);
    const std::uint64_t pow2 = next_power_of_two(target);
    if (pow2 == 0ULL || pow2 > effective_max) {
        return effective_max;
    }
    return pow2;
}

bool DeviceBufferPool::evict_lru_one_locked() noexcept {
    if (lru_list_.empty()) {
        return false;
    }
    const CachedEntry entry = lru_list_.back();
    lru_list_.pop_back();

    auto idx_it = cached_index_.find(entry.cache_id);
    if (idx_it != cached_index_.end()) {
        const BucketKey key{entry.bucket_bytes, entry.flags};
        auto b_map_it = buckets_.find(key);
        if (b_map_it != buckets_.end()) {
            b_map_it->second.erase(idx_it->second.bucket_it);
            if (b_map_it->second.empty()) {
                buckets_.erase(b_map_it);
            }
        }
        cached_index_.erase(idx_it);
    }

    if (backend_ != nullptr && entry.handle != nullptr) {
        backend_->deallocate(entry.handle);
        ++stats_.backend_frees;
    }
    stats_.cached_bytes -= entry.bucket_bytes;
    stats_.cached_count = lru_list_.size();
    ++stats_.evictions;
    return true;
}

std::size_t DeviceBufferPool::evict_all_cached_locked(bool count_as_eviction) noexcept {
    const std::size_t count = lru_list_.size();
    for (const CachedEntry& entry : lru_list_) {
        if (backend_ != nullptr && entry.handle != nullptr) {
            backend_->deallocate(entry.handle);
            ++stats_.backend_frees;
        }
        if (count_as_eviction) {
            ++stats_.evictions;
        }
    }
    lru_list_.clear();
    buckets_.clear();
    cached_index_.clear();
    stats_.cached_bytes = 0;
    stats_.cached_count = 0;
    return count;
}

PoolAcquireStatus DeviceBufferPool::acquire(
    std::uint64_t requested_bytes,
    cl::cl_mem_flags flags,
    PooledBuffer& out_buf,
    std::string* out_error) noexcept {
    out_buf = {};
    if (requested_bytes == 0) {
        if (out_error != nullptr) {
            try {
                *out_error = "Requested buffer size must be > 0";
            } catch (...) {
            }
        }
        return PoolAcquireStatus::InvalidSize;
    }

    try {
        std::lock_guard<std::mutex> lock(mutex_);
        if (closed_ || backend_ == nullptr) {
            if (out_error != nullptr) {
                *out_error = "DeviceBufferPool is closed";
            }
            return PoolAcquireStatus::PoolClosed;
        }

        const std::uint64_t effective_max =
            (config_.max_single_alloc_bytes > 0 && config_.max_single_alloc_bytes < config_.max_pool_bytes)
                ? config_.max_single_alloc_bytes
                : config_.max_pool_bytes;
        if (config_.max_pool_bytes == 0 || requested_bytes > effective_max) {
            ++stats_.oversize_rejections;
            if (out_error != nullptr) {
                *out_error = "Requested buffer exceeds single-allocation or pool VRAM ceiling";
            }
            return PoolAcquireStatus::Oversize;
        }

        const std::uint64_t bucket_bytes = compute_bucket_bytes(requested_bytes, config_);
        if (bucket_bytes == 0 || bucket_bytes > config_.max_pool_bytes) {
            ++stats_.oversize_rejections;
            if (out_error != nullptr) {
                *out_error = "Computed bucket size exceeds pool VRAM ceiling";
            }
            return PoolAcquireStatus::Oversize;
        }

        // Fast path: O(1) bucket cache hit (MRU handle for warmth).
        const BucketKey key{bucket_bytes, flags};
        auto b_it = buckets_.find(key);
        if (b_it != buckets_.end() && !b_it->second.empty()) {
            const std::uint64_t cache_id = b_it->second.front();
            b_it->second.pop_front();
            if (b_it->second.empty()) {
                buckets_.erase(b_it);
            }

            auto idx_it = cached_index_.find(cache_id);
            BufferHandle handle = nullptr;
            if (idx_it != cached_index_.end()) {
                handle = idx_it->second.lru_it->handle;
                lru_list_.erase(idx_it->second.lru_it);
                cached_index_.erase(idx_it);
            }

            stats_.cached_bytes -= bucket_bytes;
            stats_.cached_count = lru_list_.size();

            const std::uint64_t lease_id = next_lease_id_++;
            active_[lease_id] = ActiveEntry{handle, requested_bytes, bucket_bytes, flags};
            stats_.active_bytes += bucket_bytes;
            stats_.active_count = active_.size();
            ++stats_.acquires;
            ++stats_.hits;

            out_buf = PooledBuffer{lease_id, handle, requested_bytes, bucket_bytes, flags};
            return PoolAcquireStatus::Ok;
        }

        // Cache miss: verify that even after full cache eviction, active + new fits in budget.
        if (bucket_bytes > config_.max_pool_bytes - stats_.active_bytes) {
            ++stats_.budget_rejections;
            if (out_error != nullptr) {
                *out_error = "Active VRAM usage plus allocation exceeds pool VRAM budget";
            }
            return PoolAcquireStatus::BudgetExceeded;
        }

        // Evict least-recently-used idle cached buffers until active + cached + bucket <= budget.
        while (stats_.cached_bytes > (config_.max_pool_bytes - stats_.active_bytes - bucket_bytes)) {
            if (!evict_lru_one_locked()) {
                break;
            }
        }

        std::string alloc_err;
        BufferHandle handle = backend_->allocate(bucket_bytes, flags, &alloc_err);
        if (handle == nullptr && !lru_list_.empty()) {
            // Driver-level OOM recovery: release all remaining idle buffers and retry once.
            (void)evict_all_cached_locked(true);
            alloc_err.clear();
            handle = backend_->allocate(bucket_bytes, flags, &alloc_err);
        }
        if (handle == nullptr) {
            ++stats_.alloc_failures;
            if (out_error != nullptr) {
                *out_error = alloc_err.empty() ? "Backend buffer allocation failed" : alloc_err;
            }
            return PoolAcquireStatus::BackendFailed;
        }

        const std::uint64_t lease_id = next_lease_id_++;
        active_[lease_id] = ActiveEntry{handle, requested_bytes, bucket_bytes, flags};
        stats_.active_bytes += bucket_bytes;
        stats_.active_count = active_.size();
        ++stats_.acquires;
        ++stats_.misses;
        ++stats_.backend_allocs;
        const std::uint64_t total_live = stats_.active_bytes + stats_.cached_bytes;
        if (total_live > stats_.peak_bytes) {
            stats_.peak_bytes = total_live;
        }

        out_buf = PooledBuffer{lease_id, handle, requested_bytes, bucket_bytes, flags};
        return PoolAcquireStatus::Ok;
    } catch (...) {
        return PoolAcquireStatus::BackendFailed;
    }
}

bool DeviceBufferPool::recycle(std::uint64_t lease_id) noexcept {
    if (lease_id == 0) {
        return false;
    }
    try {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = active_.find(lease_id);
        if (it == active_.end()) {
            return false;
        }
        const ActiveEntry entry = it->second;
        active_.erase(it);
        stats_.active_bytes -= entry.bucket_bytes;
        stats_.active_count = active_.size();
        ++stats_.releases;

        if (closed_ || entry.bucket_bytes > config_.max_pool_bytes) {
            if (backend_ != nullptr && entry.handle != nullptr) {
                backend_->deallocate(entry.handle);
                ++stats_.backend_frees;
            }
            return true;
        }

        // Ensure returning this buffer to the cache keeps total_live <= max_pool_bytes.
        while (stats_.active_bytes + stats_.cached_bytes + entry.bucket_bytes > config_.max_pool_bytes) {
            if (!evict_lru_one_locked()) {
                break;
            }
        }
        if (stats_.active_bytes + stats_.cached_bytes + entry.bucket_bytes > config_.max_pool_bytes) {
            if (backend_ != nullptr && entry.handle != nullptr) {
                backend_->deallocate(entry.handle);
                ++stats_.backend_frees;
            }
            return true;
        }

        const std::uint64_t cache_id = next_cache_id_++;
        lru_list_.push_front(CachedEntry{cache_id, entry.handle, entry.bucket_bytes, entry.flags});
        auto lru_it = lru_list_.begin();

        const BucketKey key{entry.bucket_bytes, entry.flags};
        BucketList& blist = buckets_[key];
        blist.push_front(cache_id);
        auto bucket_it = blist.begin();

        cached_index_[cache_id] = CacheLocation{lru_it, bucket_it};
        stats_.cached_bytes += entry.bucket_bytes;
        stats_.cached_count = lru_list_.size();
        return true;
    } catch (...) {
        return false;
    }
}

bool DeviceBufferPool::discard(std::uint64_t lease_id) noexcept {
    if (lease_id == 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = active_.find(lease_id);
    if (it == active_.end()) {
        return false;
    }
    const ActiveEntry entry = it->second;
    active_.erase(it);
    stats_.active_bytes -= entry.bucket_bytes;
    stats_.active_count = active_.size();
    ++stats_.releases;
    if (backend_ != nullptr && entry.handle != nullptr) {
        backend_->deallocate(entry.handle);
        ++stats_.backend_frees;
    }
    return true;
}

std::size_t DeviceBufferPool::clear() noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return evict_all_cached_locked(false);
}

std::size_t DeviceBufferPool::release() noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    closed_ = true;
    std::size_t freed = evict_all_cached_locked(false);
    for (const auto& kv : active_) {
        if (backend_ != nullptr && kv.second.handle != nullptr) {
            backend_->deallocate(kv.second.handle);
            ++stats_.backend_frees;
        }
        ++freed;
    }
    active_.clear();
    stats_.active_bytes = 0;
    stats_.active_count = 0;
    return freed;
}

bool DeviceBufferPool::is_closed() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return closed_;
}

BufferPoolStats DeviceBufferPool::stats() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return stats_;
}

// ---------------------------------------------------------------------------
// ProgramCache
// ---------------------------------------------------------------------------

ProgramCache::ProgramCache(
    const OpenClLibrary* lib,
    cl::cl_context context,
    cl::cl_device_id device,
    std::size_t max_programs) noexcept
    : lib_(lib), context_(context), device_(device), max_programs_(max_programs) {}

ProgramCache::~ProgramCache() noexcept {
    clear();
}

std::string ProgramCache::hash_source(
    const std::string& source, const std::string& build_options) {
    Sha256 hasher;
    if (!source.empty()) {
        hasher.update(reinterpret_cast<const std::uint8_t*>(source.data()), source.size());
    }
    const std::uint8_t sep = 0u;
    hasher.update(&sep, 1);
    if (!build_options.empty()) {
        hasher.update(reinterpret_cast<const std::uint8_t*>(build_options.data()), build_options.size());
    }
    return hasher.final_hex();
}

void ProgramCache::release_entry_locked(CachedProgram& entry) noexcept {
    if (lib_ == nullptr || !lib_->is_loaded()) {
        entry.kernels.clear();
        entry.program = nullptr;
        return;
    }
    const auto& api = lib_->api();
    for (auto& kv : entry.kernels) {
        if (kv.second != nullptr) {
            (void)api.release_kernel(kv.second);
        }
    }
    entry.kernels.clear();
    if (entry.program != nullptr) {
        (void)api.release_program(entry.program);
        entry.program = nullptr;
    }
}

std::string ProgramCache::fetch_build_log_locked(cl::cl_program program) const noexcept {
    if (lib_ == nullptr || !lib_->is_loaded() || program == nullptr || device_ == nullptr) {
        return {};
    }
    try {
        const auto& api = lib_->api();
        std::size_t log_size = 0;
        if (api.get_program_build_info(
                program, device_, cl::kProgramBuildLog, 0, nullptr, &log_size) != cl::kSuccess ||
            log_size == 0) {
            return {};
        }
        std::vector<char> buf(log_size, '\0');
        if (api.get_program_build_info(
                program, device_, cl::kProgramBuildLog, log_size, buf.data(), nullptr) != cl::kSuccess) {
            return {};
        }
        return trim_cl_string(buf);
    } catch (...) {
        return {};
    }
}

bool ProgramCache::get_or_build(
    const std::string& source,
    const std::string& build_options,
    cl::cl_program& out_program,
    std::string* out_error_log) noexcept {
    out_program = nullptr;
    if (source.empty()) {
        if (out_error_log != nullptr) {
            try {
                *out_error_log = "ProgramCache: empty OpenCL source";
            } catch (...) {
            }
        }
        return false;
    }
    if (lib_ == nullptr || !lib_->is_loaded() || context_ == nullptr || device_ == nullptr) {
        if (out_error_log != nullptr) {
            try {
                *out_error_log = "ProgramCache: OpenCL runtime or context is not initialized";
            } catch (...) {
            }
        }
        return false;
    }

    try {
        const std::string key = hash_source(source, build_options);
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = programs_.find(key);
        if (it != programs_.end()) {
            lru_keys_.splice(lru_keys_.begin(), lru_keys_, it->second.lru_it);
            ++hits_;
            out_program = it->second.program;
            return true;
        }

        const auto& api = lib_->api();
        const char* src_ptr = source.c_str();
        const std::size_t src_len = source.size();
        cl::cl_int err = cl::kSuccess;
        cl::cl_program prog = api.create_program_with_source(context_, 1u, &src_ptr, &src_len, &err);
        if (err != cl::kSuccess || prog == nullptr) {
            if (out_error_log != nullptr) {
                *out_error_log = std::string("clCreateProgramWithSource failed: ") +
                                 cl::error_name(err) + " (" + std::to_string(err) + ")";
            }
            return false;
        }

        const char* opts_ptr = build_options.empty() ? nullptr : build_options.c_str();
        err = api.build_program(prog, 1u, &device_, opts_ptr, nullptr, nullptr);
        if (err != cl::kSuccess) {
            const std::string build_log = fetch_build_log_locked(prog);
            (void)api.release_program(prog);
            if (out_error_log != nullptr) {
                *out_error_log = std::string("clBuildProgram failed: ") + cl::error_name(err) +
                                 " (" + std::to_string(err) + ")";
                if (!build_log.empty()) {
                    *out_error_log += "\n" + build_log;
                }
            }
            return false;
        }

        // Enforce bounded cache size by evicting LRU compiled program when full.
        if (max_programs_ > 0 && programs_.size() >= max_programs_ && !lru_keys_.empty()) {
            const std::string evict_key = lru_keys_.back();
            lru_keys_.pop_back();
            auto evict_it = programs_.find(evict_key);
            if (evict_it != programs_.end()) {
                release_entry_locked(evict_it->second);
                programs_.erase(evict_it);
            }
        }

        lru_keys_.push_front(key);
        CachedProgram entry;
        entry.program = prog;
        entry.lru_it = lru_keys_.begin();
        programs_.emplace(key, std::move(entry));
        ++misses_;
        out_program = prog;
        return true;
    } catch (...) {
        return false;
    }
}

bool ProgramCache::get_kernel(
    const std::string& source,
    const std::string& build_options,
    const std::string& kernel_name,
    cl::cl_kernel& out_kernel,
    std::string* out_error_log) noexcept {
    out_kernel = nullptr;
    if (kernel_name.empty()) {
        if (out_error_log != nullptr) {
            try {
                *out_error_log = "ProgramCache: empty kernel name";
            } catch (...) {
            }
        }
        return false;
    }

    cl::cl_program program = nullptr;
    if (!get_or_build(source, build_options, program, out_error_log)) {
        return false;
    }

    try {
        const std::string key = hash_source(source, build_options);
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = programs_.find(key);
        if (it == programs_.end()) {
            if (out_error_log != nullptr) {
                *out_error_log = "ProgramCache: compiled program evicted before kernel creation";
            }
            return false;
        }
        auto k_it = it->second.kernels.find(kernel_name);
        if (k_it != it->second.kernels.end()) {
            out_kernel = k_it->second;
            return true;
        }

        cl::cl_int err = cl::kSuccess;
        cl::cl_kernel kernel = lib_->api().create_kernel(it->second.program, kernel_name.c_str(), &err);
        if (err != cl::kSuccess || kernel == nullptr) {
            if (out_error_log != nullptr) {
                *out_error_log = std::string("clCreateKernel('") + kernel_name + "') failed: " +
                                 cl::error_name(err) + " (" + std::to_string(err) + ")";
            }
            return false;
        }
        it->second.kernels.emplace(kernel_name, kernel);
        out_kernel = kernel;
        return true;
    } catch (...) {
        return false;
    }
}

void ProgramCache::clear() noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto& kv : programs_) {
        release_entry_locked(kv.second);
    }
    programs_.clear();
    lru_keys_.clear();
}

std::size_t ProgramCache::program_count() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return programs_.size();
}

std::size_t ProgramCache::kernel_count() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    std::size_t total = 0;
    for (const auto& kv : programs_) {
        total += kv.second.kernels.size();
    }
    return total;
}

std::uint64_t ProgramCache::cache_hits() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return hits_;
}

std::uint64_t ProgramCache::cache_misses() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return misses_;
}

// ---------------------------------------------------------------------------
// OpenClContext
// ---------------------------------------------------------------------------

OpenClContext::~OpenClContext() noexcept {
    release();
}

std::uint64_t OpenClContext::compute_default_pool_budget(
    std::uint64_t global_mem_bytes, std::uint64_t max_alloc_bytes) noexcept {
    constexpr std::uint64_t kMaxDefaultPoolBytes = 1024ULL * 1024ULL * 1024ULL;  // 1 GiB cap
    constexpr std::uint64_t kFallbackPoolBytes = 256ULL * 1024ULL * 1024ULL;
    if (global_mem_bytes == 0) {
        return max_alloc_bytes > 0 ? std::min(kFallbackPoolBytes, max_alloc_bytes) : kFallbackPoolBytes;
    }
    std::uint64_t budget = std::min<std::uint64_t>(kMaxDefaultPoolBytes, global_mem_bytes / 4ULL);
    if (max_alloc_bytes > 0) {
        budget = std::min<std::uint64_t>(budget, max_alloc_bytes);
    }
    return budget;
}

std::unique_ptr<OpenClContext> OpenClContext::create(
    const OpenClDeviceInfo& device,
    const BufferPoolConfig& pool_cfg,
    std::string* out_error,
    const OpenClLibrary* lib) noexcept {
    try {
        const OpenClLibrary* runtime = (lib != nullptr) ? lib : &OpenClLibrary::shared();
        if (!runtime->is_loaded()) {
            if (out_error != nullptr) {
                *out_error = runtime->last_error().empty()
                                 ? "OpenCL runtime library not loaded"
                                 : runtime->last_error();
            }
            return nullptr;
        }
        if (device.device_id == nullptr) {
            if (out_error != nullptr) {
                *out_error = "OpenClContext::create: device_id is null";
            }
            return nullptr;
        }

        const auto& api = runtime->api();
        cl::cl_context_properties props[3] = {
            cl::kContextPlatform,
            reinterpret_cast<cl::cl_context_properties>(device.platform_id),
            0,
        };
        const cl::cl_context_properties* props_ptr =
            (device.platform_id != nullptr) ? props : nullptr;

        cl::cl_int err = cl::kSuccess;
        cl::cl_context context = api.create_context(
            props_ptr, 1u, &device.device_id, nullptr, nullptr, &err);
        if (err != cl::kSuccess || context == nullptr) {
            if (out_error != nullptr) {
                *out_error = std::string("clCreateContext failed: ") + cl::error_name(err) +
                             " (" + std::to_string(err) + ")";
            }
            return nullptr;
        }

        cl::cl_command_queue queue = api.create_command_queue(context, device.device_id, 0ULL, &err);
        if (err != cl::kSuccess || queue == nullptr) {
            (void)api.release_context(context);
            if (out_error != nullptr) {
                *out_error = std::string("clCreateCommandQueue failed: ") + cl::error_name(err) +
                             " (" + std::to_string(err) + ")";
            }
            return nullptr;
        }

        std::unique_ptr<OpenClContext> ctx(new OpenClContext());
        ctx->lib_ = runtime;
        ctx->device_info_ = device;
        ctx->context_ = context;
        ctx->queue_ = queue;

        BufferPoolConfig effective_cfg = pool_cfg;
        if (effective_cfg.max_single_alloc_bytes == 0 && device.max_alloc_bytes > 0) {
            effective_cfg.max_single_alloc_bytes =
                std::min(effective_cfg.max_pool_bytes, device.max_alloc_bytes);
        }
        auto backend = std::make_shared<OpenClBufferBackend>(runtime, context);
        ctx->buffer_pool_ = std::make_shared<DeviceBufferPool>(std::move(backend), effective_cfg);
        ctx->program_cache_ = std::make_unique<ProgramCache>(runtime, context, device.device_id);
        return ctx;
    } catch (...) {
        if (out_error != nullptr) {
            try {
                *out_error = "OpenClContext::create: unexpected exception";
            } catch (...) {
            }
        }
        return nullptr;
    }
}

std::unique_ptr<OpenClContext> OpenClContext::create_default(
    std::string* out_error, bool allow_cpu) noexcept {
    const OpenClLibrary& lib = OpenClLibrary::shared();
    if (!lib.is_loaded()) {
        if (out_error != nullptr) {
            try {
                *out_error = lib.last_error().empty()
                                 ? "OpenCL runtime library unavailable"
                                 : lib.last_error();
            } catch (...) {
            }
        }
        return nullptr;
    }
    const auto devices = discover_opencl_devices(lib, false);
    OpenClDeviceInfo chosen;
    if (!select_best_device(devices, chosen, allow_cpu)) {
        if (out_error != nullptr) {
            try {
                *out_error = "No suitable OpenCL compute device found";
            } catch (...) {
            }
        }
        return nullptr;
    }
    BufferPoolConfig cfg;
    cfg.max_pool_bytes = compute_default_pool_budget(chosen.global_mem_bytes, chosen.max_alloc_bytes);
    cfg.max_single_alloc_bytes = chosen.max_alloc_bytes > 0
                                     ? std::min(cfg.max_pool_bytes, chosen.max_alloc_bytes)
                                     : cfg.max_pool_bytes;
    return create(chosen, cfg, out_error, &lib);
}

void OpenClContext::release() noexcept {
    if (queue_ != nullptr && lib_ != nullptr && lib_->is_loaded()) {
        (void)lib_->api().finish(queue_);
    }
    if (program_cache_ != nullptr) {
        program_cache_->clear();
        program_cache_.reset();
    }
    if (buffer_pool_ != nullptr) {
        (void)buffer_pool_->release();
        buffer_pool_.reset();
    }
    if (queue_ != nullptr && lib_ != nullptr && lib_->is_loaded()) {
        (void)lib_->api().release_command_queue(queue_);
        queue_ = nullptr;
    }
    if (context_ != nullptr && lib_ != nullptr && lib_->is_loaded()) {
        (void)lib_->api().release_context(context_);
        context_ = nullptr;
    }
    lib_ = nullptr;
}

PoolAcquireStatus OpenClContext::acquire_buffer(
    std::uint64_t bytes,
    cl::cl_mem_flags flags,
    ScopedPooledBuffer& out_buf,
    std::string* out_error) noexcept {
    out_buf.reset();
    if (buffer_pool_ == nullptr) {
        if (out_error != nullptr) {
            try {
                *out_error = "OpenClContext: buffer pool is not initialized";
            } catch (...) {
            }
        }
        return PoolAcquireStatus::PoolClosed;
    }
    PooledBuffer raw;
    const PoolAcquireStatus st = buffer_pool_->acquire(bytes, flags, raw, out_error);
    if (st == PoolAcquireStatus::Ok) {
        out_buf = ScopedPooledBuffer(buffer_pool_, raw);
    }
    return st;
}

cl::cl_int OpenClContext::write_buffer(
    cl::cl_mem buffer,
    const void* src,
    std::size_t bytes,
    std::size_t offset,
    bool blocking) const noexcept {
    if (!is_valid() || lib_ == nullptr || !lib_->is_loaded() || buffer == nullptr || src == nullptr) {
        return cl::kInvalidValue;
    }
    return lib_->api().enqueue_write_buffer(
        queue_, buffer, blocking ? cl::kTrue : cl::kFalse, offset, bytes, src, 0u, nullptr, nullptr);
}

cl::cl_int OpenClContext::read_buffer(
    cl::cl_mem buffer,
    void* dst,
    std::size_t bytes,
    std::size_t offset,
    bool blocking) const noexcept {
    if (!is_valid() || lib_ == nullptr || !lib_->is_loaded() || buffer == nullptr || dst == nullptr) {
        return cl::kInvalidValue;
    }
    return lib_->api().enqueue_read_buffer(
        queue_, buffer, blocking ? cl::kTrue : cl::kFalse, offset, bytes, dst, 0u, nullptr, nullptr);
}

cl::cl_int OpenClContext::copy_buffer(
    cl::cl_mem src,
    cl::cl_mem dst,
    std::size_t bytes,
    std::size_t src_offset,
    std::size_t dst_offset) const noexcept {
    if (!is_valid() || lib_ == nullptr || !lib_->is_loaded() || src == nullptr || dst == nullptr) {
        return cl::kInvalidValue;
    }
    return lib_->api().enqueue_copy_buffer(
        queue_, src, dst, src_offset, dst_offset, bytes, 0u, nullptr, nullptr);
}

cl::cl_int OpenClContext::flush() const noexcept {
    if (!is_valid() || lib_ == nullptr || !lib_->is_loaded()) {
        return cl::kInvalidCommandQueue;
    }
    return lib_->api().flush(queue_);
}

cl::cl_int OpenClContext::finish() const noexcept {
    if (!is_valid() || lib_ == nullptr || !lib_->is_loaded()) {
        return cl::kInvalidCommandQueue;
    }
    return lib_->api().finish(queue_);
}

}  // namespace gpu

// ---------------------------------------------------------------------------
// Top-level openfocus_core C++ GPU runtime discovery API
// ---------------------------------------------------------------------------

bool of_gpu_opencl_available() noexcept {
    return gpu::opencl_available();
}

std::size_t of_gpu_device_count() noexcept {
    return gpu::discover_opencl_devices(false).size();
}

bool of_gpu_get_device_info(std::size_t index, gpu::OpenClDeviceInfo& out_info) noexcept {
    const auto devices = gpu::discover_opencl_devices(false);
    if (index >= devices.size()) {
        return false;
    }
    try {
        out_info = devices[index];
        return true;
    } catch (...) {
        return false;
    }
}

std::vector<gpu::OpenClDeviceInfo> of_gpu_discover_devices() noexcept {
    return gpu::discover_opencl_devices(false);
}

}  // namespace openfocus
