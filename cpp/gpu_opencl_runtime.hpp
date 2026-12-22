#pragma once

#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace openfocus {
namespace gpu {

// Self-contained OpenCL 1.2 C ABI definitions.
// Kept inside openfocus::gpu::cl so builds require zero OpenCL SDK headers
// and never collide with <CL/cl.h> if a downstream consumer also includes it.
namespace cl {

#if defined(_WIN32)
#define OF_CL_API_CALL __stdcall
#else
#define OF_CL_API_CALL
#endif

using cl_int = std::int32_t;
using cl_uint = std::uint32_t;
using cl_ulong = std::uint64_t;
using cl_bool = cl_uint;
using cl_bitfield = cl_ulong;
using cl_device_type = cl_bitfield;
using cl_platform_info = cl_uint;
using cl_device_info = cl_uint;
using cl_mem_flags = cl_bitfield;
using cl_context_properties = std::intptr_t;
using cl_command_queue_properties = cl_bitfield;
using cl_program_build_info = cl_uint;
using cl_map_flags = cl_bitfield;

struct _cl_platform_id;
struct _cl_device_id;
struct _cl_context;
struct _cl_command_queue;
struct _cl_mem;
struct _cl_program;
struct _cl_kernel;
struct _cl_event;

using cl_platform_id = _cl_platform_id*;
using cl_device_id = _cl_device_id*;
using cl_context = _cl_context*;
using cl_command_queue = _cl_command_queue*;
using cl_mem = _cl_mem*;
using cl_program = _cl_program*;
using cl_kernel = _cl_kernel*;
using cl_event = _cl_event*;

constexpr cl_bool kFalse = 0u;
constexpr cl_bool kTrue = 1u;

// Error codes (OpenCL 1.2 specification)
constexpr cl_int kSuccess = 0;
constexpr cl_int kDeviceNotFound = -1;
constexpr cl_int kDeviceNotAvailable = -2;
constexpr cl_int kCompilerNotAvailable = -3;
constexpr cl_int kMemObjectAllocationFailure = -4;
constexpr cl_int kOutOfResources = -5;
constexpr cl_int kOutOfHostMemory = -6;
constexpr cl_int kBuildProgramFailure = -11;
constexpr cl_int kInvalidValue = -30;
constexpr cl_int kInvalidDeviceType = -31;
constexpr cl_int kInvalidPlatform = -32;
constexpr cl_int kInvalidDevice = -33;
constexpr cl_int kInvalidContext = -34;
constexpr cl_int kInvalidQueueProperties = -35;
constexpr cl_int kInvalidCommandQueue = -36;
constexpr cl_int kInvalidHostPtr = -37;
constexpr cl_int kInvalidMemObject = -38;
constexpr cl_int kInvalidProgram = -44;
constexpr cl_int kInvalidProgramExecutable = -45;
constexpr cl_int kInvalidKernelName = -46;
constexpr cl_int kInvalidKernel = -48;
constexpr cl_int kInvalidArgIndex = -49;
constexpr cl_int kInvalidArgValue = -50;
constexpr cl_int kInvalidArgSize = -51;
constexpr cl_int kInvalidWorkGroupSize = -54;
constexpr cl_int kInvalidBufferSize = -61;
constexpr cl_int kPlatformNotFoundKhr = -1001;

// Platform info enums
constexpr cl_platform_info kPlatformProfile = 0x0900u;
constexpr cl_platform_info kPlatformVersion = 0x0901u;
constexpr cl_platform_info kPlatformName = 0x0902u;
constexpr cl_platform_info kPlatformVendor = 0x0903u;
constexpr cl_platform_info kPlatformExtensions = 0x0904u;

// Device types
constexpr cl_device_type kDeviceTypeDefault = (1ULL << 0);
constexpr cl_device_type kDeviceTypeCpu = (1ULL << 1);
constexpr cl_device_type kDeviceTypeGpu = (1ULL << 2);
constexpr cl_device_type kDeviceTypeAccelerator = (1ULL << 3);
constexpr cl_device_type kDeviceTypeCustom = (1ULL << 4);
constexpr cl_device_type kDeviceTypeAll = 0xFFFFFFFFULL;

// Device info enums
constexpr cl_device_info kDeviceType = 0x1000u;
constexpr cl_device_info kDeviceVendorId = 0x1001u;
constexpr cl_device_info kDeviceMaxComputeUnits = 0x1002u;
constexpr cl_device_info kDeviceMaxWorkGroupSize = 0x1004u;
constexpr cl_device_info kDeviceMaxMemAllocSize = 0x1010u;
constexpr cl_device_info kDeviceGlobalMemSize = 0x101Fu;
constexpr cl_device_info kDeviceLocalMemSize = 0x1023u;
constexpr cl_device_info kDeviceAvailable = 0x1027u;
constexpr cl_device_info kDeviceCompilerAvailable = 0x1028u;
constexpr cl_device_info kDeviceName = 0x102Bu;
constexpr cl_device_info kDeviceVendor = 0x102Cu;
constexpr cl_device_info kDriverVersion = 0x102Du;
constexpr cl_device_info kDeviceVersion = 0x102Fu;
constexpr cl_device_info kDeviceExtensions = 0x1030u;
constexpr cl_device_info kDeviceHostUnifiedMemory = 0x1035u;

// Context properties
constexpr cl_context_properties kContextPlatform = 0x1084;

// Memory flags
constexpr cl_mem_flags kMemReadWrite = (1ULL << 0);
constexpr cl_mem_flags kMemWriteOnly = (1ULL << 1);
constexpr cl_mem_flags kMemReadOnly = (1ULL << 2);
constexpr cl_mem_flags kMemUseHostPtr = (1ULL << 3);
constexpr cl_mem_flags kMemAllocHostPtr = (1ULL << 4);
constexpr cl_mem_flags kMemCopyHostPtr = (1ULL << 5);

// Command queue properties
constexpr cl_command_queue_properties kQueueOutOfOrderExecModeEnable = (1ULL << 0);
constexpr cl_command_queue_properties kQueueProfilingEnable = (1ULL << 1);

// Program build info
constexpr cl_program_build_info kProgramBuildStatus = 0x1181u;
constexpr cl_program_build_info kProgramBuildOptions = 0x1182u;
constexpr cl_program_build_info kProgramBuildLog = 0x1183u;

// Function pointer typedefs matching the OpenCL 1.2 C ABI
using PFN_clGetPlatformIDs = cl_int(OF_CL_API_CALL*)(cl_uint, cl_platform_id*, cl_uint*);
using PFN_clGetPlatformInfo = cl_int(OF_CL_API_CALL*)(cl_platform_id, cl_platform_info, std::size_t, void*, std::size_t*);
using PFN_clGetDeviceIDs = cl_int(OF_CL_API_CALL*)(cl_platform_id, cl_device_type, cl_uint, cl_device_id*, cl_uint*);
using PFN_clGetDeviceInfo = cl_int(OF_CL_API_CALL*)(cl_device_id, cl_device_info, std::size_t, void*, std::size_t*);

using PFN_clContextNotify = void(OF_CL_API_CALL*)(const char*, const void*, std::size_t, void*);
using PFN_clCreateContext = cl_context(OF_CL_API_CALL*)(
    const cl_context_properties*, cl_uint, const cl_device_id*, PFN_clContextNotify, void*, cl_int*);
using PFN_clReleaseContext = cl_int(OF_CL_API_CALL*)(cl_context);

using PFN_clCreateCommandQueue = cl_command_queue(OF_CL_API_CALL*)(
    cl_context, cl_device_id, cl_command_queue_properties, cl_int*);
using PFN_clReleaseCommandQueue = cl_int(OF_CL_API_CALL*)(cl_command_queue);
using PFN_clFlush = cl_int(OF_CL_API_CALL*)(cl_command_queue);
using PFN_clFinish = cl_int(OF_CL_API_CALL*)(cl_command_queue);

using PFN_clCreateBuffer = cl_mem(OF_CL_API_CALL*)(cl_context, cl_mem_flags, std::size_t, void*, cl_int*);
using PFN_clReleaseMemObject = cl_int(OF_CL_API_CALL*)(cl_mem);
using PFN_clEnqueueReadBuffer = cl_int(OF_CL_API_CALL*)(
    cl_command_queue, cl_mem, cl_bool, std::size_t, std::size_t, void*, cl_uint, const cl_event*, cl_event*);
using PFN_clEnqueueWriteBuffer = cl_int(OF_CL_API_CALL*)(
    cl_command_queue, cl_mem, cl_bool, std::size_t, std::size_t, const void*, cl_uint, const cl_event*, cl_event*);
using PFN_clEnqueueCopyBuffer = cl_int(OF_CL_API_CALL*)(
    cl_command_queue, cl_mem, cl_mem, std::size_t, std::size_t, std::size_t, cl_uint, const cl_event*, cl_event*);
using PFN_clEnqueueFillBuffer = cl_int(OF_CL_API_CALL*)(
    cl_command_queue, cl_mem, const void*, std::size_t, std::size_t, std::size_t, cl_uint, const cl_event*, cl_event*);

using PFN_clBuildNotify = void(OF_CL_API_CALL*)(cl_program, void*);
using PFN_clCreateProgramWithSource = cl_program(OF_CL_API_CALL*)(
    cl_context, cl_uint, const char**, const std::size_t*, cl_int*);
using PFN_clBuildProgram = cl_int(OF_CL_API_CALL*)(
    cl_program, cl_uint, const cl_device_id*, const char*, PFN_clBuildNotify, void*);
using PFN_clGetProgramBuildInfo = cl_int(OF_CL_API_CALL*)(
    cl_program, cl_device_id, cl_program_build_info, std::size_t, void*, std::size_t*);
using PFN_clReleaseProgram = cl_int(OF_CL_API_CALL*)(cl_program);

using PFN_clCreateKernel = cl_kernel(OF_CL_API_CALL*)(cl_program, const char*, cl_int*);
using PFN_clReleaseKernel = cl_int(OF_CL_API_CALL*)(cl_kernel);
using PFN_clSetKernelArg = cl_int(OF_CL_API_CALL*)(cl_kernel, cl_uint, std::size_t, const void*);
using PFN_clEnqueueNDRangeKernel = cl_int(OF_CL_API_CALL*)(
    cl_command_queue, cl_kernel, cl_uint, const std::size_t*, const std::size_t*, const std::size_t*,
    cl_uint, const cl_event*, cl_event*);

using PFN_clWaitForEvents = cl_int(OF_CL_API_CALL*)(cl_uint, const cl_event*);
using PFN_clReleaseEvent = cl_int(OF_CL_API_CALL*)(cl_event);

struct OpenClDispatchTable {
    PFN_clGetPlatformIDs get_platform_ids = nullptr;
    PFN_clGetPlatformInfo get_platform_info = nullptr;
    PFN_clGetDeviceIDs get_device_ids = nullptr;
    PFN_clGetDeviceInfo get_device_info = nullptr;

    PFN_clCreateContext create_context = nullptr;
    PFN_clReleaseContext release_context = nullptr;
    PFN_clCreateCommandQueue create_command_queue = nullptr;
    PFN_clReleaseCommandQueue release_command_queue = nullptr;
    PFN_clFlush flush = nullptr;
    PFN_clFinish finish = nullptr;

    PFN_clCreateBuffer create_buffer = nullptr;
    PFN_clReleaseMemObject release_mem_object = nullptr;
    PFN_clEnqueueReadBuffer enqueue_read_buffer = nullptr;
    PFN_clEnqueueWriteBuffer enqueue_write_buffer = nullptr;
    PFN_clEnqueueCopyBuffer enqueue_copy_buffer = nullptr;
    PFN_clEnqueueFillBuffer enqueue_fill_buffer = nullptr;  // Optional (OpenCL 1.2)

    PFN_clCreateProgramWithSource create_program_with_source = nullptr;
    PFN_clBuildProgram build_program = nullptr;
    PFN_clGetProgramBuildInfo get_program_build_info = nullptr;
    PFN_clReleaseProgram release_program = nullptr;

    PFN_clCreateKernel create_kernel = nullptr;
    PFN_clReleaseKernel release_kernel = nullptr;
    PFN_clSetKernelArg set_kernel_arg = nullptr;
    PFN_clEnqueueNDRangeKernel enqueue_nd_range_kernel = nullptr;

    PFN_clWaitForEvents wait_for_events = nullptr;
    PFN_clReleaseEvent release_event = nullptr;

    bool has_required_symbols() const noexcept;
};

const char* error_name(cl_int err) noexcept;

}  // namespace cl

enum class DeviceType : std::uint8_t {
    GPU = 0,
    CPU = 1,
    Accelerator = 2,
    Custom = 3,
    Other = 4,
};

const char* device_type_name(DeviceType type) noexcept;

struct OpenClDeviceInfo {
    std::uint32_t platform_index = 0;
    std::uint32_t device_index = 0;
    std::uint32_t platform_device_index = 0;
    std::string platform_name;
    std::string platform_vendor;
    std::string platform_version;
    std::string device_name;
    std::string vendor;
    std::string driver_version;
    std::string device_version;
    DeviceType device_type = DeviceType::Other;
    std::uint64_t global_mem_bytes = 0;
    std::uint64_t max_alloc_bytes = 0;
    std::uint64_t local_mem_bytes = 0;
    std::uint32_t compute_units = 0;
    std::size_t max_work_group_size = 0;
    bool fp64_supported = false;
    bool host_unified_memory = false;
    bool available = false;
    cl::cl_platform_id platform_id = nullptr;
    cl::cl_device_id device_id = nullptr;
};

// Dynamic runtime loader for the platform OpenCL ICD library.
class OpenClLibrary {
public:
    OpenClLibrary() noexcept = default;
    ~OpenClLibrary() noexcept;

    OpenClLibrary(const OpenClLibrary&) = delete;
    OpenClLibrary& operator=(const OpenClLibrary&) = delete;
    OpenClLibrary(OpenClLibrary&& other) noexcept;
    OpenClLibrary& operator=(OpenClLibrary&& other) noexcept;

    static const OpenClLibrary& shared() noexcept;
    static std::vector<std::string> default_library_candidates();

    bool load() noexcept;
    bool load(const std::vector<std::string>& candidates) noexcept;
    void unload() noexcept;

    bool is_loaded() const noexcept { return handle_ != nullptr && api_.has_required_symbols(); }
    const std::string& loaded_path() const noexcept { return loaded_path_; }
    const std::string& last_error() const noexcept { return last_error_; }
    const cl::OpenClDispatchTable& api() const noexcept { return api_; }

private:
    void* handle_ = nullptr;
    std::string loaded_path_;
    std::string last_error_;
    cl::OpenClDispatchTable api_;
};

// Device discovery and availability helpers.
std::vector<OpenClDeviceInfo> discover_opencl_devices(
    const OpenClLibrary& lib, bool include_unavailable = false) noexcept;
std::vector<OpenClDeviceInfo> discover_opencl_devices(bool include_unavailable = false) noexcept;
bool opencl_available() noexcept;
bool select_best_device(
    const std::vector<OpenClDeviceInfo>& devices,
    OpenClDeviceInfo& out_device,
    bool allow_cpu = false) noexcept;

// Backend-injected buffer allocator abstraction so DeviceBufferPool is 100%
// unit-testable without a physical GPU or OpenCL ICD.
using BufferHandle = void*;

enum class PoolAcquireStatus : std::uint8_t {
    Ok = 0,
    InvalidSize = 1,
    Oversize = 2,
    BudgetExceeded = 3,
    PoolClosed = 4,
    BackendFailed = 5,
};

const char* pool_status_name(PoolAcquireStatus status) noexcept;

class IBufferBackend {
public:
    virtual ~IBufferBackend() = default;
    virtual BufferHandle allocate(
        std::uint64_t bytes, cl::cl_mem_flags flags, std::string* out_error) noexcept = 0;
    virtual void deallocate(BufferHandle handle) noexcept = 0;
};

// Deterministic in-memory mock allocator for unit tests (zero OS/GPU calls).
class MockBufferBackend final : public IBufferBackend {
public:
    explicit MockBufferBackend(std::uint64_t max_single_alloc_bytes = 0) noexcept;
    ~MockBufferBackend() override = default;

    BufferHandle allocate(
        std::uint64_t bytes, cl::cl_mem_flags flags, std::string* out_error) noexcept override;
    void deallocate(BufferHandle handle) noexcept override;

    void set_fail_next_allocs(std::uint64_t count) noexcept;
    std::uint64_t total_allocs() const noexcept;
    std::uint64_t total_frees() const noexcept;
    std::size_t live_count() const noexcept;
    std::uint64_t live_bytes() const noexcept;
    std::vector<BufferHandle> freed_order() const;

private:
    mutable std::mutex mutex_;
    std::uint64_t max_single_alloc_bytes_ = 0;
    std::uint64_t next_token_ = 1;
    std::uint64_t fail_next_allocs_ = 0;
    std::uint64_t total_allocs_ = 0;
    std::uint64_t total_frees_ = 0;
    std::uint64_t live_bytes_ = 0;
    std::unordered_map<BufferHandle, std::uint64_t> live_;
    std::vector<BufferHandle> freed_order_;
};

// Real OpenCL buffer allocator backed by clCreateBuffer / clReleaseMemObject.
class OpenClBufferBackend final : public IBufferBackend {
public:
    OpenClBufferBackend(const OpenClLibrary* lib, cl::cl_context context) noexcept;
    ~OpenClBufferBackend() override = default;

    BufferHandle allocate(
        std::uint64_t bytes, cl::cl_mem_flags flags, std::string* out_error) noexcept override;
    void deallocate(BufferHandle handle) noexcept override;

private:
    const OpenClLibrary* lib_ = nullptr;
    cl::cl_context context_ = nullptr;
};

struct BufferPoolConfig {
    std::uint64_t max_pool_bytes = 256ULL * 1024ULL * 1024ULL;
    std::uint64_t max_single_alloc_bytes = 0;  // 0 => use max_pool_bytes
    std::uint64_t min_bucket_bytes = 4096ULL;
    bool power_of_two_buckets = true;
};

struct BufferPoolStats {
    std::uint64_t acquires = 0;
    std::uint64_t hits = 0;
    std::uint64_t misses = 0;
    std::uint64_t releases = 0;
    std::uint64_t evictions = 0;
    std::uint64_t backend_allocs = 0;
    std::uint64_t backend_frees = 0;
    std::uint64_t oversize_rejections = 0;
    std::uint64_t budget_rejections = 0;
    std::uint64_t alloc_failures = 0;
    std::uint64_t active_bytes = 0;
    std::uint64_t cached_bytes = 0;
    std::uint64_t peak_bytes = 0;
    std::uint64_t max_pool_bytes = 0;
    std::size_t active_count = 0;
    std::size_t cached_count = 0;

    double hit_ratio() const noexcept {
        return acquires > 0 ? static_cast<double>(hits) / static_cast<double>(acquires) : 0.0;
    }
};

struct PooledBuffer {
    std::uint64_t lease_id = 0;
    BufferHandle handle = nullptr;
    std::uint64_t requested_bytes = 0;
    std::uint64_t bucket_bytes = 0;
    cl::cl_mem_flags flags = cl::kMemReadWrite;

    bool valid() const noexcept { return lease_id != 0 && handle != nullptr; }
    cl::cl_mem as_cl_mem() const noexcept { return static_cast<cl::cl_mem>(handle); }
};

// Bounded persistent device buffer pool with O(1) bucket lookup and O(1) LRU eviction.
class DeviceBufferPool {
public:
    DeviceBufferPool(std::shared_ptr<IBufferBackend> backend, BufferPoolConfig config = {}) noexcept;
    ~DeviceBufferPool() noexcept;

    DeviceBufferPool(const DeviceBufferPool&) = delete;
    DeviceBufferPool& operator=(const DeviceBufferPool&) = delete;

    static std::uint64_t compute_bucket_bytes(
        std::uint64_t requested_bytes, const BufferPoolConfig& config) noexcept;

    PoolAcquireStatus acquire(
        std::uint64_t requested_bytes,
        cl::cl_mem_flags flags,
        PooledBuffer& out_buf,
        std::string* out_error = nullptr) noexcept;

    bool recycle(const PooledBuffer& buf) noexcept { return recycle(buf.lease_id); }
    bool recycle(std::uint64_t lease_id) noexcept;
    bool discard(std::uint64_t lease_id) noexcept;

    // Drops all idle cached buffers while preserving active leases.
    std::size_t clear() noexcept;

    // Deterministically frees both idle cached buffers and all tracked active buffers,
    // marking the pool closed against further allocations.
    std::size_t release() noexcept;

    bool is_closed() const noexcept;
    BufferPoolStats stats() const noexcept;
    const BufferPoolConfig& config() const noexcept { return config_; }

private:
    struct BucketKey {
        std::uint64_t bucket_bytes = 0;
        cl::cl_mem_flags flags = 0;
        bool operator==(const BucketKey& other) const noexcept {
            return bucket_bytes == other.bucket_bytes && flags == other.flags;
        }
    };

    struct BucketKeyHash {
        std::size_t operator()(const BucketKey& k) const noexcept {
            const std::size_t h1 = std::hash<std::uint64_t>{}(k.bucket_bytes);
            const std::size_t h2 = std::hash<std::uint64_t>{}(k.flags);
            return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
        }
    };

    struct ActiveEntry {
        BufferHandle handle = nullptr;
        std::uint64_t requested_bytes = 0;
        std::uint64_t bucket_bytes = 0;
        cl::cl_mem_flags flags = 0;
    };

    struct CachedEntry {
        std::uint64_t cache_id = 0;
        BufferHandle handle = nullptr;
        std::uint64_t bucket_bytes = 0;
        cl::cl_mem_flags flags = 0;
    };

    using LruList = std::list<CachedEntry>;
    using BucketList = std::list<std::uint64_t>;

    struct CacheLocation {
        LruList::iterator lru_it;
        BucketList::iterator bucket_it;
    };

    bool evict_lru_one_locked() noexcept;
    std::size_t evict_all_cached_locked(bool count_as_eviction) noexcept;

    std::shared_ptr<IBufferBackend> backend_;
    BufferPoolConfig config_;
    mutable std::mutex mutex_;
    bool closed_ = false;
    std::uint64_t next_lease_id_ = 1;
    std::uint64_t next_cache_id_ = 1;
    std::unordered_map<std::uint64_t, ActiveEntry> active_;
    LruList lru_list_;
    std::unordered_map<BucketKey, BucketList, BucketKeyHash> buckets_;
    std::unordered_map<std::uint64_t, CacheLocation> cached_index_;
    BufferPoolStats stats_;
};

// RAII lease guard that recycles its buffer on scope exit when the pool is still alive.
class ScopedPooledBuffer {
public:
    ScopedPooledBuffer() noexcept = default;
    ScopedPooledBuffer(std::weak_ptr<DeviceBufferPool> pool, PooledBuffer buf) noexcept
        : pool_(std::move(pool)), buf_(buf) {}
    ~ScopedPooledBuffer() noexcept { reset(); }

    ScopedPooledBuffer(const ScopedPooledBuffer&) = delete;
    ScopedPooledBuffer& operator=(const ScopedPooledBuffer&) = delete;

    ScopedPooledBuffer(ScopedPooledBuffer&& other) noexcept
        : pool_(std::move(other.pool_)), buf_(other.buf_) {
        other.buf_ = {};
    }

    ScopedPooledBuffer& operator=(ScopedPooledBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            pool_ = std::move(other.pool_);
            buf_ = other.buf_;
            other.buf_ = {};
        }
        return *this;
    }

    void reset() noexcept {
        if (buf_.valid()) {
            if (auto locked = pool_.lock()) {
                locked->recycle(buf_.lease_id);
            }
            buf_ = {};
        }
        pool_.reset();
    }

    bool valid() const noexcept { return buf_.valid(); }
    const PooledBuffer& buffer() const noexcept { return buf_; }
    BufferHandle handle() const noexcept { return buf_.handle; }
    cl::cl_mem as_cl_mem() const noexcept { return buf_.as_cl_mem(); }
    std::uint64_t requested_bytes() const noexcept { return buf_.requested_bytes; }
    std::uint64_t bucket_bytes() const noexcept { return buf_.bucket_bytes; }

private:
    std::weak_ptr<DeviceBufferPool> pool_;
    PooledBuffer buf_;
};

// Source-hash -> compiled cl_program / cl_kernel cache with build-log diagnostics.
class ProgramCache {
public:
    ProgramCache(
        const OpenClLibrary* lib,
        cl::cl_context context,
        cl::cl_device_id device,
        std::size_t max_programs = 256) noexcept;
    ~ProgramCache() noexcept;

    ProgramCache(const ProgramCache&) = delete;
    ProgramCache& operator=(const ProgramCache&) = delete;

    static std::string hash_source(
        const std::string& source, const std::string& build_options = "");

    bool get_or_build(
        const std::string& source,
        const std::string& build_options,
        cl::cl_program& out_program,
        std::string* out_error_log = nullptr) noexcept;

    bool get_kernel(
        const std::string& source,
        const std::string& build_options,
        const std::string& kernel_name,
        cl::cl_kernel& out_kernel,
        std::string* out_error_log = nullptr) noexcept;

    void clear() noexcept;

    std::size_t program_count() const noexcept;
    std::size_t kernel_count() const noexcept;
    std::uint64_t cache_hits() const noexcept;
    std::uint64_t cache_misses() const noexcept;

private:
    struct CachedProgram {
        cl::cl_program program = nullptr;
        std::unordered_map<std::string, cl::cl_kernel> kernels;
        std::list<std::string>::iterator lru_it;
    };

    void release_entry_locked(CachedProgram& entry) noexcept;
    std::string fetch_build_log_locked(cl::cl_program program) const noexcept;

    const OpenClLibrary* lib_ = nullptr;
    cl::cl_context context_ = nullptr;
    cl::cl_device_id device_ = nullptr;
    std::size_t max_programs_ = 256;
    mutable std::mutex mutex_;
    std::list<std::string> lru_keys_;
    std::unordered_map<std::string, CachedProgram> programs_;
    std::uint64_t hits_ = 0;
    std::uint64_t misses_ = 0;
};

// Owns an OpenCL context, command queue, persistent DeviceBufferPool, and ProgramCache.
class OpenClContext {
public:
    ~OpenClContext() noexcept;

    OpenClContext(const OpenClContext&) = delete;
    OpenClContext& operator=(const OpenClContext&) = delete;

    static std::uint64_t compute_default_pool_budget(
        std::uint64_t global_mem_bytes, std::uint64_t max_alloc_bytes) noexcept;

    static std::unique_ptr<OpenClContext> create(
        const OpenClDeviceInfo& device,
        const BufferPoolConfig& pool_cfg,
        std::string* out_error = nullptr,
        const OpenClLibrary* lib = nullptr) noexcept;

    static std::unique_ptr<OpenClContext> create_default(
        std::string* out_error = nullptr, bool allow_cpu = false) noexcept;

    void release() noexcept;

    bool is_valid() const noexcept { return context_ != nullptr && queue_ != nullptr; }
    const OpenClDeviceInfo& device_info() const noexcept { return device_info_; }
    const OpenClLibrary* library() const noexcept { return lib_; }
    cl::cl_context context() const noexcept { return context_; }
    cl::cl_command_queue queue() const noexcept { return queue_; }
    std::shared_ptr<DeviceBufferPool> buffer_pool() const noexcept { return buffer_pool_; }
    ProgramCache& program_cache() noexcept { return *program_cache_; }

    PoolAcquireStatus acquire_buffer(
        std::uint64_t bytes,
        cl::cl_mem_flags flags,
        ScopedPooledBuffer& out_buf,
        std::string* out_error = nullptr) noexcept;

    cl::cl_int write_buffer(
        cl::cl_mem buffer,
        const void* src,
        std::size_t bytes,
        std::size_t offset = 0,
        bool blocking = true) const noexcept;

    cl::cl_int read_buffer(
        cl::cl_mem buffer,
        void* dst,
        std::size_t bytes,
        std::size_t offset = 0,
        bool blocking = true) const noexcept;

    cl::cl_int copy_buffer(
        cl::cl_mem src,
        cl::cl_mem dst,
        std::size_t bytes,
        std::size_t src_offset = 0,
        std::size_t dst_offset = 0) const noexcept;

    cl::cl_int flush() const noexcept;
    cl::cl_int finish() const noexcept;

private:
    OpenClContext() noexcept = default;

    const OpenClLibrary* lib_ = nullptr;
    OpenClDeviceInfo device_info_;
    cl::cl_context context_ = nullptr;
    cl::cl_command_queue queue_ = nullptr;
    std::shared_ptr<DeviceBufferPool> buffer_pool_;
    std::unique_ptr<ProgramCache> program_cache_;
};

}  // namespace gpu

// Top-level openfocus_core C++ GPU runtime discovery API.
bool of_gpu_opencl_available() noexcept;
std::size_t of_gpu_device_count() noexcept;
bool of_gpu_get_device_info(std::size_t index, gpu::OpenClDeviceInfo& out_info) noexcept;
std::vector<gpu::OpenClDeviceInfo> of_gpu_discover_devices() noexcept;

}  // namespace openfocus
