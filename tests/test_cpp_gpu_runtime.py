"""Pure-C++17 zero-SDK OpenCL compute runtime & DeviceBufferPool regression suite."""
from __future__ import annotations

import ast
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import pytest

from core import _native, gpu_runtime


ROOT = Path(__file__).resolve().parents[1]

_PURE_CPP_HARNESS = r"""
#include "gpu_opencl_runtime.hpp"

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

using namespace openfocus;
using namespace openfocus::gpu;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "CHECK failed at line %d: %s\n", __LINE__, #cond); \
            std::abort();                                                          \
        }                                                                          \
    } while (0)

static void test_dynamic_loader_graceful_fallback() {
    const auto candidates = OpenClLibrary::default_library_candidates();
    CHECK(!candidates.empty());

    OpenClLibrary missing;
    CHECK(!missing.is_loaded());
    CHECK(!missing.load({"/nonexistent/openfocus_missing_opencl_icd.so.999"}));
    CHECK(!missing.is_loaded());
    CHECK(missing.loaded_path().empty());
    CHECK(!missing.last_error().empty());

    const auto empty_devs = discover_opencl_devices(missing, true);
    CHECK(empty_devs.empty());

    // Process-wide probe must never crash or throw even on headless hosts.
    const bool avail = of_gpu_opencl_available();
    const std::size_t count = of_gpu_device_count();
    const auto devs = of_gpu_discover_devices();
    CHECK(count == devs.size());
    CHECK(avail == (count > 0));

    OpenClDeviceInfo info;
    CHECK(!of_gpu_get_device_info(count + 100, info));
    if (count > 0) {
        CHECK(of_gpu_get_device_info(0, info));
        CHECK(info.available);
    }

    // Context creation against a missing library must fail cleanly.
    OpenClDeviceInfo fake_dev;
    std::string ctx_err;
    auto bad_ctx = OpenClContext::create(fake_dev, BufferPoolConfig{}, &ctx_err, &missing);
    CHECK(bad_ctx == nullptr);
    CHECK(!ctx_err.empty());
}

static void test_device_selection_and_budget() {
    std::vector<OpenClDeviceInfo> devices;

    OpenClDeviceInfo cpu;
    cpu.device_name = "Test CPU";
    cpu.device_type = DeviceType::CPU;
    cpu.global_mem_bytes = 32ULL * 1024ULL * 1024ULL * 1024ULL;
    cpu.compute_units = 16;
    cpu.available = true;
    devices.push_back(cpu);

    OpenClDeviceInfo igpu;
    igpu.device_name = "Integrated GPU";
    igpu.device_type = DeviceType::GPU;
    igpu.host_unified_memory = true;
    igpu.global_mem_bytes = 8ULL * 1024ULL * 1024ULL * 1024ULL;
    igpu.compute_units = 24;
    igpu.available = true;
    devices.push_back(igpu);

    OpenClDeviceInfo dgpu;
    dgpu.device_name = "Discrete GPU";
    dgpu.device_type = DeviceType::GPU;
    dgpu.host_unified_memory = false;
    dgpu.global_mem_bytes = 12ULL * 1024ULL * 1024ULL * 1024ULL;
    dgpu.compute_units = 48;
    dgpu.available = true;
    devices.push_back(dgpu);

    OpenClDeviceInfo chosen;
    CHECK(select_best_device(devices, chosen, false));
    CHECK(chosen.device_name == "Discrete GPU");

    // CPU-only list: skipped when allow_cpu == false, chosen when allow_cpu == true.
    std::vector<OpenClDeviceInfo> cpu_only = {cpu};
    CHECK(!select_best_device(cpu_only, chosen, false));
    CHECK(select_best_device(cpu_only, chosen, true));
    CHECK(chosen.device_name == "Test CPU");

    // Default pool budget respects 1 GiB cap, 25% VRAM fraction, and max_alloc_bytes.
    const std::uint64_t b1 = OpenClContext::compute_default_pool_budget(
        16ULL * 1024ULL * 1024ULL * 1024ULL, 4ULL * 1024ULL * 1024ULL * 1024ULL);
    CHECK(b1 == 1024ULL * 1024ULL * 1024ULL);
    const std::uint64_t b2 = OpenClContext::compute_default_pool_budget(
        1024ULL * 1024ULL * 1024ULL, 512ULL * 1024ULL * 1024ULL);
    CHECK(b2 == 256ULL * 1024ULL * 1024ULL);
    const std::uint64_t b3 = OpenClContext::compute_default_pool_budget(
        8ULL * 1024ULL * 1024ULL * 1024ULL, 128ULL * 1024ULL * 1024ULL);
    CHECK(b3 == 128ULL * 1024ULL * 1024ULL);
}

static void test_program_cache_hashing_and_errors() {
    const std::string h1 = ProgramCache::hash_source("__kernel void f(){}", "-cl-fast-relaxed-math");
    const std::string h2 = ProgramCache::hash_source("__kernel void f(){}", "-cl-fast-relaxed-math");
    const std::string h3 = ProgramCache::hash_source("__kernel void f(){}", "");
    CHECK(h1.size() == 64);
    CHECK(h1 == h2);
    CHECK(h1 != h3);

    ProgramCache cache(nullptr, nullptr, nullptr);
    cl::cl_program prog = nullptr;
    std::string err;
    CHECK(!cache.get_or_build("__kernel void f(){}", "", prog, &err));
    CHECK(prog == nullptr);
    CHECK(!err.empty());
    CHECK(cache.program_count() == 0);
    CHECK(cache.kernel_count() == 0);
}

static void test_buffer_pool_reuse_lru_budget_and_release() {
    auto backend = std::make_shared<MockBufferBackend>();
    BufferPoolConfig cfg;
    cfg.max_pool_bytes = 1024;
    cfg.max_single_alloc_bytes = 768;
    cfg.min_bucket_bytes = 256;
    cfg.power_of_two_buckets = true;

    auto pool = std::make_shared<DeviceBufferPool>(backend, cfg);

    // Invalid size & oversize rejections
    PooledBuffer b;
    std::string err;
    CHECK(pool->acquire(0, cl::kMemReadWrite, b, &err) == PoolAcquireStatus::InvalidSize);
    CHECK(pool->acquire(769, cl::kMemReadWrite, b, &err) == PoolAcquireStatus::Oversize);
    CHECK(pool->stats().oversize_rejections == 1);
    CHECK(backend->total_allocs() == 0);

    // Power-of-two bucketing: 100 -> 256, 300 -> 512
    PooledBuffer b1;
    CHECK(pool->acquire(100, cl::kMemReadWrite, b1) == PoolAcquireStatus::Ok);
    CHECK(b1.bucket_bytes == 256);
    const BufferHandle h1 = b1.handle;

    // Recycle & re-acquire across 100 iterations: zero extra backend allocs
    CHECK(pool->recycle(b1));
    CHECK(!pool->recycle(b1));  // Double-recycle is safely ignored
    for (int i = 0; i < 100; ++i) {
        PooledBuffer r;
        CHECK(pool->acquire(200, cl::kMemReadWrite, r) == PoolAcquireStatus::Ok);
        CHECK(r.handle == h1);
        CHECK(r.bucket_bytes == 256);
        CHECK(pool->recycle(r));
    }
    CHECK(backend->total_allocs() == 1);
    CHECK(pool->stats().hits == 100);
    CHECK(pool->stats().misses == 1);
    CHECK(pool->stats().hit_ratio() > 0.99);

    // Exact-size mode + deterministic LRU eviction order
    auto lru_backend = std::make_shared<MockBufferBackend>();
    BufferPoolConfig exact_cfg;
    exact_cfg.max_pool_bytes = 1024;
    exact_cfg.max_single_alloc_bytes = 1024;
    exact_cfg.min_bucket_bytes = 1;
    exact_cfg.power_of_two_buckets = false;
    auto lru_pool = std::make_shared<DeviceBufferPool>(lru_backend, exact_cfg);

    PooledBuffer a, bb, c;
    CHECK(lru_pool->acquire(256, cl::kMemReadWrite, a) == PoolAcquireStatus::Ok);
    CHECK(lru_pool->acquire(512, cl::kMemReadWrite, bb) == PoolAcquireStatus::Ok);
    CHECK(lru_pool->acquire(256, cl::kMemReadOnly, c) == PoolAcquireStatus::Ok);
    // Active = 1024; acquiring another buffer must fail with BudgetExceeded without thrashing.
    PooledBuffer overflow;
    CHECK(lru_pool->acquire(64, cl::kMemReadWrite, overflow) == PoolAcquireStatus::BudgetExceeded);
    CHECK(lru_pool->stats().budget_rejections == 1);

    // Recycle order: a (oldest), bb, c (newest) => LRU tail is a, then bb, then c.
    const BufferHandle ha = a.handle;
    const BufferHandle hb = bb.handle;
    const BufferHandle hc = c.handle;
    CHECK(lru_pool->recycle(a));
    CHECK(lru_pool->recycle(bb));
    CHECK(lru_pool->recycle(c));
    CHECK(lru_pool->stats().cached_bytes == 1024);

    // Acquire 768 bytes -> must evict a (256) and bb (512), keeping c (256) cached!
    PooledBuffer d;
    CHECK(lru_pool->acquire(768, cl::kMemReadWrite, d) == PoolAcquireStatus::Ok);
    const auto freed = lru_backend->freed_order();
    CHECK(freed.size() == 2);
    CHECK(freed[0] == ha);
    CHECK(freed[1] == hb);
    CHECK(lru_pool->stats().cached_bytes == 256);
    CHECK(lru_pool->stats().evictions == 2);

    // Verify c is still cached and reused on acquire!
    PooledBuffer c2;
    CHECK(lru_pool->acquire(256, cl::kMemReadOnly, c2) == PoolAcquireStatus::Ok);
    CHECK(c2.handle == hc);

    // ScopedPooledBuffer RAII recycle + safe teardown after release()
    CHECK(lru_pool->recycle(d));
    CHECK(lru_pool->recycle(c2));
    {
        PooledBuffer raw;
        CHECK(lru_pool->acquire(256, cl::kMemReadOnly, raw) == PoolAcquireStatus::Ok);
        ScopedPooledBuffer scoped(lru_pool, raw);
        CHECK(scoped.valid());
        CHECK(lru_pool->stats().active_count == 1);
    }
    CHECK(lru_pool->stats().active_count == 0);

    // clear() drops idle cached buffers; release() closes pool and frees everything
    CHECK(lru_pool->clear() > 0);
    CHECK(lru_pool->stats().cached_count == 0);
    CHECK(lru_backend->live_count() == 0);

    PooledBuffer active_before_release;
    CHECK(lru_pool->acquire(128, cl::kMemReadWrite, active_before_release) == PoolAcquireStatus::Ok);
    ScopedPooledBuffer dangling_guard(lru_pool, active_before_release);
    CHECK(lru_pool->release() == 1);
    CHECK(lru_pool->is_closed());
    CHECK(lru_backend->live_count() == 0);
    CHECK(lru_backend->total_allocs() == lru_backend->total_frees());

    PooledBuffer after_close;
    CHECK(lru_pool->acquire(64, cl::kMemReadWrite, after_close) == PoolAcquireStatus::PoolClosed);
    // dangling_guard destructor safely no-ops against closed pool.
}

static void test_mock_opencl_icd_end_to_end(const std::string& incomplete_path, const std::string& mock_path) {
    // Loading an incomplete library alone must fail cleanly with diagnostic message.
    OpenClLibrary bad_lib;
    CHECK(!bad_lib.load({incomplete_path}));
    CHECK(!bad_lib.is_loaded());
    CHECK(bad_lib.last_error().find("missing required OpenCL 1.2 symbols") != std::string::npos);

    // Fallback across candidates: skips incomplete library and loads valid mock ICD.
    OpenClLibrary lib;
    CHECK(lib.load({incomplete_path, mock_path}));
    CHECK(lib.is_loaded());
    CHECK(lib.loaded_path() == mock_path);
    CHECK(lib.last_error().empty());

    // Discovery filters unavailable devices by default and includes them when requested.
    const auto usable = discover_opencl_devices(lib, false);
    CHECK(usable.size() == 2);
    CHECK(usable[0].platform_name == "OpenFocus MockCL");
    CHECK(usable[0].device_name == "Mock Discrete GPU");
    CHECK(usable[0].device_type == DeviceType::GPU);
    CHECK(usable[0].fp64_supported);
    CHECK(!usable[0].host_unified_memory);
    CHECK(usable[0].global_mem_bytes == 8ULL * 1024ULL * 1024ULL * 1024ULL);
    CHECK(usable[0].compute_units == 32u);
    CHECK(usable[0].available);

    CHECK(usable[1].device_name == "Mock Host CPU");
    CHECK(usable[1].device_type == DeviceType::CPU);
    CHECK(!usable[1].fp64_supported);
    CHECK(usable[1].host_unified_memory);
    CHECK(usable[1].available);

    const auto all_devs = discover_opencl_devices(lib, true);
    CHECK(all_devs.size() == 3);
    CHECK(!all_devs[2].available);

    OpenClDeviceInfo chosen;
    CHECK(select_best_device(usable, chosen, false));
    CHECK(chosen.device_name == "Mock Discrete GPU");

    // Context + real OpenClBufferBackend + write/copy/read round-trip + pool reuse.
    BufferPoolConfig cfg;
    cfg.max_pool_bytes = 64ULL * 1024ULL;
    cfg.max_single_alloc_bytes = 32ULL * 1024ULL;
    cfg.min_bucket_bytes = 256ULL;
    cfg.power_of_two_buckets = true;

    std::string ctx_err;
    auto ctx = OpenClContext::create(chosen, cfg, &ctx_err, &lib);
    CHECK(ctx != nullptr);
    CHECK(ctx->is_valid());
    CHECK(ctx_err.empty());

    cl::cl_mem first_mem = nullptr;
    cl::cl_mem second_mem = nullptr;
    {
        ScopedPooledBuffer src_buf;
        ScopedPooledBuffer dst_buf;
        CHECK(ctx->acquire_buffer(512, cl::kMemReadWrite, src_buf) == PoolAcquireStatus::Ok);
        CHECK(ctx->acquire_buffer(512, cl::kMemReadWrite, dst_buf) == PoolAcquireStatus::Ok);
        first_mem = src_buf.as_cl_mem();
        second_mem = dst_buf.as_cl_mem();
        CHECK(first_mem != nullptr);
        CHECK(second_mem != nullptr);

        std::vector<std::uint8_t> host_in(512);
        for (std::size_t i = 0; i < host_in.size(); ++i) {
            host_in[i] = static_cast<std::uint8_t>((i * 13u + 7u) & 0xFFu);
        }
        std::vector<std::uint8_t> host_out(512, 0u);
        CHECK(ctx->write_buffer(src_buf.as_cl_mem(), host_in.data(), host_in.size()) == cl::kSuccess);
        CHECK(ctx->copy_buffer(src_buf.as_cl_mem(), dst_buf.as_cl_mem(), host_in.size()) == cl::kSuccess);
        CHECK(ctx->read_buffer(dst_buf.as_cl_mem(), host_out.data(), host_out.size()) == cl::kSuccess);
        CHECK(host_in == host_out);
        CHECK(ctx->flush() == cl::kSuccess);
        CHECK(ctx->finish() == cl::kSuccess);
    }
    // Recycled buffers must be reused on next acquire with zero extra clCreateBuffer calls.
    {
        ScopedPooledBuffer reused;
        CHECK(ctx->acquire_buffer(400, cl::kMemReadWrite, reused) == PoolAcquireStatus::Ok);
        CHECK(reused.as_cl_mem() == first_mem || reused.as_cl_mem() == second_mem);
        CHECK(ctx->buffer_pool()->stats().hits == 1);
        CHECK(ctx->buffer_pool()->stats().backend_allocs == 2);
    }

    // ProgramCache: compile, cache hit, kernel lookup, build-log diagnostics, and LRU cap.
    ProgramCache bounded_cache(&lib, ctx->context(), chosen.device_id, 2);
    cl::cl_program p1 = nullptr;
    cl::cl_program p1_again = nullptr;
    std::string build_err;
    CHECK(bounded_cache.get_or_build("__kernel void k1() {}", "-O2", p1, &build_err));
    CHECK(p1 != nullptr);
    CHECK(bounded_cache.get_or_build("__kernel void k1() {}", "-O2", p1_again, &build_err));
    CHECK(p1_again == p1);
    CHECK(bounded_cache.cache_misses() == 1);
    CHECK(bounded_cache.cache_hits() == 1);

    cl::cl_kernel k1 = nullptr;
    cl::cl_kernel k1_again = nullptr;
    CHECK(bounded_cache.get_kernel("__kernel void k1() {}", "-O2", "k1", k1, &build_err));
    CHECK(bounded_cache.get_kernel("__kernel void k1() {}", "-O2", "k1", k1_again, &build_err));
    CHECK(k1 != nullptr && k1 == k1_again);
    CHECK(bounded_cache.kernel_count() == 1);

    cl::cl_kernel bad_k = nullptr;
    CHECK(!bounded_cache.get_kernel("__kernel void k1() {}", "-O2", "missing_kernel", bad_k, &build_err));
    CHECK(bad_k == nullptr);
    CHECK(build_err.find("CL_INVALID_KERNEL_NAME") != std::string::npos);

    cl::cl_program bad_p = nullptr;
    build_err.clear();
    CHECK(!bounded_cache.get_or_build("__kernel void broken() { SYNTAX_ERROR; }", "", bad_p, &build_err));
    CHECK(bad_p == nullptr);
    CHECK(build_err.find("CL_BUILD_PROGRAM_FAILURE") != std::string::npos);
    CHECK(build_err.find("mock compiler: syntax error") != std::string::npos);

    // LRU cap of 2 programs: inserting k2 and k3 evicts k1.
    cl::cl_program p2 = nullptr;
    cl::cl_program p3 = nullptr;
    CHECK(bounded_cache.get_or_build("__kernel void k2() {}", "", p2, &build_err));
    CHECK(bounded_cache.get_or_build("__kernel void k3() {}", "", p3, &build_err));
    CHECK(p2 != nullptr && p3 != nullptr && p2 != p3);
    CHECK(bounded_cache.program_count() == 2);
    bounded_cache.clear();
    CHECK(bounded_cache.program_count() == 0);

    ctx->release();
    CHECK(!ctx->is_valid());
}

int main(int argc, char** argv) {
    test_dynamic_loader_graceful_fallback();
    test_device_selection_and_budget();
    test_program_cache_hashing_and_errors();
    test_buffer_pool_reuse_lru_budget_and_release();
    if (argc >= 3) {
        test_mock_opencl_icd_end_to_end(argv[1], argv[2]);
    }
    std::printf("OPENFOCUS_CPP_GPU_RUNTIME_OK\n");
    return 0;
}
"""

_MOCK_INCOMPLETE_ICD_SRC = r"""
#include <cstdint>

#if defined(_WIN32)
#define MOCK_CL_EXPORT extern "C" __declspec(dllexport)
#define MOCK_CL_CALL __stdcall
#else
#define MOCK_CL_EXPORT extern "C" __attribute__((visibility("default")))
#define MOCK_CL_CALL
#endif

MOCK_CL_EXPORT std::int32_t MOCK_CL_CALL clGetPlatformIDs(
    std::uint32_t /*num_entries*/, void** /*platforms*/, std::uint32_t* num_platforms) {
    if (num_platforms) {
        *num_platforms = 0;
    }
    return 0;
}
"""

_MOCK_OPENCL_ICD_SRC = r"""
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#if defined(_WIN32)
#define MOCK_CL_EXPORT extern "C" __declspec(dllexport)
#define MOCK_CL_CALL __stdcall
#else
#define MOCK_CL_EXPORT extern "C" __attribute__((visibility("default")))
#define MOCK_CL_CALL
#endif

namespace {

struct MockPlatform {
    int id = 1;
};

struct MockDevice {
    std::uint64_t type = 0;
    const char* name = "";
    const char* vendor = "OpenFocus";
    const char* driver = "1.2.0-mock";
    const char* version = "OpenCL 1.2 Mock";
    const char* extensions = "";
    std::uint64_t global_mem = 0;
    std::uint64_t max_alloc = 0;
    std::uint64_t local_mem = 32768;
    std::uint32_t compute_units = 1;
    std::size_t max_wg = 256;
    std::uint32_t unified = 0;
    std::uint32_t available = 1;
    std::uint32_t compiler_available = 1;
};

struct MockContext {
    MockDevice* device = nullptr;
};

struct MockQueue {
    MockContext* ctx = nullptr;
};

struct MockMem {
    std::vector<std::uint8_t> data;
};

struct MockProgram {
    std::string source;
    std::string build_log;
};

struct MockKernel {
    std::string name;
};

MockPlatform g_platform{};
MockDevice g_devices[3] = {
    {
        (1ULL << 2),
        "Mock Discrete GPU",
        "OpenFocus",
        "1.2.0-mock",
        "OpenCL 1.2 Mock",
        "cl_khr_fp64 cl_khr_byte_addressable_store",
        8ULL * 1024ULL * 1024ULL * 1024ULL,
        2ULL * 1024ULL * 1024ULL * 1024ULL,
        49152ULL,
        32u,
        256u,
        0u,
        1u,
        1u,
    },
    {
        (1ULL << 1),
        "Mock Host CPU",
        "OpenFocus",
        "1.2.0-mock",
        "OpenCL 1.2 Mock",
        "cl_khr_byte_addressable_store",
        16ULL * 1024ULL * 1024ULL * 1024ULL,
        4ULL * 1024ULL * 1024ULL * 1024ULL,
        32768ULL,
        8u,
        1024u,
        1u,
        1u,
        1u,
    },
    {
        (1ULL << 2),
        "Mock Offline GPU",
        "OpenFocus",
        "1.2.0-mock",
        "OpenCL 1.2 Mock",
        "",
        4ULL * 1024ULL * 1024ULL * 1024ULL,
        1ULL * 1024ULL * 1024ULL * 1024ULL,
        32768ULL,
        16u,
        256u,
        0u,
        0u,
        1u,
    },
};

std::int32_t copy_str(const char* src, std::size_t param_size, void* param_val, std::size_t* ret_size) {
    const std::size_t len = std::strlen(src) + 1;
    if (ret_size) {
        *ret_size = len;
    }
    if (param_val) {
        if (param_size < len) {
            return -30;
        }
        std::memcpy(param_val, src, len);
    }
    return 0;
}

template <typename T>
std::int32_t copy_scalar(T val, std::size_t param_size, void* param_val, std::size_t* ret_size) {
    if (ret_size) {
        *ret_size = sizeof(T);
    }
    if (param_val) {
        if (param_size < sizeof(T)) {
            return -30;
        }
        std::memcpy(param_val, &val, sizeof(T));
    }
    return 0;
}

}  // namespace

MOCK_CL_EXPORT std::int32_t MOCK_CL_CALL clGetPlatformIDs(
    std::uint32_t num_entries, void** platforms, std::uint32_t* num_platforms) {
    if (num_platforms) {
        *num_platforms = 1u;
    }
    if (platforms && num_entries >= 1u) {
        platforms[0] = &g_platform;
    }
    return 0;
}

MOCK_CL_EXPORT std::int32_t MOCK_CL_CALL clGetPlatformInfo(
    void* platform, std::uint32_t param, std::size_t sz, void* val, std::size_t* ret) {
    if (platform != &g_platform) {
        return -32;
    }
    switch (param) {
        case 0x0900u: return copy_str("FULL_PROFILE", sz, val, ret);
        case 0x0901u: return copy_str("OpenCL 1.2 Mock", sz, val, ret);
        case 0x0902u: return copy_str("OpenFocus MockCL", sz, val, ret);
        case 0x0903u: return copy_str("OpenFocus", sz, val, ret);
        case 0x0904u: return copy_str("", sz, val, ret);
        default: return -30;
    }
}

MOCK_CL_EXPORT std::int32_t MOCK_CL_CALL clGetDeviceIDs(
    void* platform, std::uint64_t /*device_type*/, std::uint32_t num_entries,
    void** devices, std::uint32_t* num_devices) {
    if (platform != &g_platform) {
        return -32;
    }
    if (num_devices) {
        *num_devices = 3u;
    }
    if (devices) {
        for (std::uint32_t i = 0; i < num_entries && i < 3u; ++i) {
            devices[i] = &g_devices[i];
        }
    }
    return 0;
}

MOCK_CL_EXPORT std::int32_t MOCK_CL_CALL clGetDeviceInfo(
    void* device, std::uint32_t param, std::size_t sz, void* val, std::size_t* ret) {
    auto* d = static_cast<MockDevice*>(device);
    if (!d) {
        return -33;
    }
    switch (param) {
        case 0x1000u: return copy_scalar(d->type, sz, val, ret);
        case 0x1002u: return copy_scalar(d->compute_units, sz, val, ret);
        case 0x1004u: return copy_scalar(d->max_wg, sz, val, ret);
        case 0x1010u: return copy_scalar(d->max_alloc, sz, val, ret);
        case 0x101Fu: return copy_scalar(d->global_mem, sz, val, ret);
        case 0x1023u: return copy_scalar(d->local_mem, sz, val, ret);
        case 0x1027u: return copy_scalar(d->available, sz, val, ret);
        case 0x1028u: return copy_scalar(d->compiler_available, sz, val, ret);
        case 0x102Bu: return copy_str(d->name, sz, val, ret);
        case 0x102Cu: return copy_str(d->vendor, sz, val, ret);
        case 0x102Du: return copy_str(d->driver, sz, val, ret);
        case 0x102Fu: return copy_str(d->version, sz, val, ret);
        case 0x1030u: return copy_str(d->extensions, sz, val, ret);
        case 0x1035u: return copy_scalar(d->unified, sz, val, ret);
        default: return -30;
    }
}

MOCK_CL_EXPORT void* MOCK_CL_CALL clCreateContext(
    const std::intptr_t* /*props*/, std::uint32_t num_devices, void* const* devices,
    void (MOCK_CL_CALL*)(const char*, const void*, std::size_t, void*), void*, std::int32_t* err) {
    if (num_devices == 0 || !devices || !devices[0]) {
        if (err) *err = -33;
        return nullptr;
    }
    if (err) *err = 0;
    return new MockContext{static_cast<MockDevice*>(devices[0])};
}

MOCK_CL_EXPORT std::int32_t MOCK_CL_CALL clReleaseContext(void* ctx) {
    delete static_cast<MockContext*>(ctx);
    return 0;
}

MOCK_CL_EXPORT void* MOCK_CL_CALL clCreateCommandQueue(
    void* ctx, void* /*dev*/, std::uint64_t /*props*/, std::int32_t* err) {
    if (!ctx) {
        if (err) *err = -34;
        return nullptr;
    }
    if (err) *err = 0;
    return new MockQueue{static_cast<MockContext*>(ctx)};
}

MOCK_CL_EXPORT std::int32_t MOCK_CL_CALL clReleaseCommandQueue(void* q) {
    delete static_cast<MockQueue*>(q);
    return 0;
}

MOCK_CL_EXPORT std::int32_t MOCK_CL_CALL clFlush(void* q) { return q ? 0 : -36; }
MOCK_CL_EXPORT std::int32_t MOCK_CL_CALL clFinish(void* q) { return q ? 0 : -36; }

MOCK_CL_EXPORT void* MOCK_CL_CALL clCreateBuffer(
    void* ctx, std::uint64_t /*flags*/, std::size_t size, void* /*host_ptr*/, std::int32_t* err) {
    if (!ctx || size == 0) {
        if (err) *err = -61;
        return nullptr;
    }
    auto* m = new MockMem();
    m->data.assign(size, 0u);
    if (err) *err = 0;
    return m;
}

MOCK_CL_EXPORT std::int32_t MOCK_CL_CALL clReleaseMemObject(void* mem) {
    delete static_cast<MockMem*>(mem);
    return 0;
}

MOCK_CL_EXPORT std::int32_t MOCK_CL_CALL clEnqueueWriteBuffer(
    void* q, void* mem, std::uint32_t /*blocking*/, std::size_t offset, std::size_t size,
    const void* ptr, std::uint32_t, const void* const*, void**) {
    auto* m = static_cast<MockMem*>(mem);
    if (!q || !m || !ptr || offset + size > m->data.size()) return -30;
    std::memcpy(m->data.data() + offset, ptr, size);
    return 0;
}

MOCK_CL_EXPORT std::int32_t MOCK_CL_CALL clEnqueueReadBuffer(
    void* q, void* mem, std::uint32_t /*blocking*/, std::size_t offset, std::size_t size,
    void* ptr, std::uint32_t, const void* const*, void**) {
    auto* m = static_cast<MockMem*>(mem);
    if (!q || !m || !ptr || offset + size > m->data.size()) return -30;
    std::memcpy(ptr, m->data.data() + offset, size);
    return 0;
}

MOCK_CL_EXPORT std::int32_t MOCK_CL_CALL clEnqueueCopyBuffer(
    void* q, void* src, void* dst, std::size_t src_off, std::size_t dst_off, std::size_t size,
    std::uint32_t, const void* const*, void**) {
    auto* s = static_cast<MockMem*>(src);
    auto* d = static_cast<MockMem*>(dst);
    if (!q || !s || !d || src_off + size > s->data.size() || dst_off + size > d->data.size()) return -30;
    std::memcpy(d->data.data() + dst_off, s->data.data() + src_off, size);
    return 0;
}

MOCK_CL_EXPORT std::int32_t MOCK_CL_CALL clEnqueueFillBuffer(
    void* q, void* mem, const void* pattern, std::size_t pattern_size, std::size_t offset, std::size_t size,
    std::uint32_t, const void* const*, void**) {
    auto* m = static_cast<MockMem*>(mem);
    if (!q || !m || !pattern || pattern_size == 0 || offset + size > m->data.size()) return -30;
    for (std::size_t i = 0; i < size; i += pattern_size) {
        std::memcpy(m->data.data() + offset + i, pattern, pattern_size);
    }
    return 0;
}

MOCK_CL_EXPORT void* MOCK_CL_CALL clCreateProgramWithSource(
    void* ctx, std::uint32_t count, const char** strings, const std::size_t* lengths, std::int32_t* err) {
    if (!ctx || count == 0 || !strings) {
        if (err) *err = -30;
        return nullptr;
    }
    auto* p = new MockProgram();
    for (std::uint32_t i = 0; i < count; ++i) {
        if (lengths && lengths[i] > 0) {
            p->source.append(strings[i], lengths[i]);
        } else if (strings[i]) {
            p->source.append(strings[i]);
        }
    }
    if (err) *err = 0;
    return p;
}

MOCK_CL_EXPORT std::int32_t MOCK_CL_CALL clBuildProgram(
    void* prog, std::uint32_t, void* const*, const char*, void (MOCK_CL_CALL*)(void*, void*), void*) {
    auto* p = static_cast<MockProgram*>(prog);
    if (!p) return -44;
    if (p->source.find("SYNTAX_ERROR") != std::string::npos) {
        p->build_log = "mock compiler: syntax error in kernel source";
        return -11;
    }
    p->build_log.clear();
    return 0;
}

MOCK_CL_EXPORT std::int32_t MOCK_CL_CALL clGetProgramBuildInfo(
    void* prog, void* /*dev*/, std::uint32_t param, std::size_t sz, void* val, std::size_t* ret) {
    auto* p = static_cast<MockProgram*>(prog);
    if (!p || param != 0x1183u) return -30;
    return copy_str(p->build_log.c_str(), sz, val, ret);
}

MOCK_CL_EXPORT std::int32_t MOCK_CL_CALL clReleaseProgram(void* prog) {
    delete static_cast<MockProgram*>(prog);
    return 0;
}

MOCK_CL_EXPORT void* MOCK_CL_CALL clCreateKernel(void* prog, const char* name, std::int32_t* err) {
    if (!prog || !name || std::strcmp(name, "missing_kernel") == 0) {
        if (err) *err = -46;
        return nullptr;
    }
    if (err) *err = 0;
    return new MockKernel{name};
}

MOCK_CL_EXPORT std::int32_t MOCK_CL_CALL clReleaseKernel(void* k) {
    delete static_cast<MockKernel*>(k);
    return 0;
}

MOCK_CL_EXPORT std::int32_t MOCK_CL_CALL clSetKernelArg(void* k, std::uint32_t, std::size_t, const void*) {
    return k ? 0 : -48;
}

MOCK_CL_EXPORT std::int32_t MOCK_CL_CALL clEnqueueNDRangeKernel(
    void* q, void* k, std::uint32_t, const std::size_t*, const std::size_t*, const std::size_t*,
    std::uint32_t, const void* const*, void**) {
    return (q && k) ? 0 : -36;
}

MOCK_CL_EXPORT std::int32_t MOCK_CL_CALL clWaitForEvents(std::uint32_t, const void* const*) { return 0; }
MOCK_CL_EXPORT std::int32_t MOCK_CL_CALL clReleaseEvent(void*) { return 0; }
"""


def test_opencl_runtime_has_zero_sdk_or_python_dependencies() -> None:
    """Pure C++17 runtime must not include OpenCL SDK, Python, nanobind, or Qt headers."""
    for rel in ("cpp/gpu_opencl_runtime.hpp", "cpp/gpu_opencl_runtime.cpp"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "#include <CL/" not in text
        assert '#include "CL/' not in text
        assert "#include <OpenCL/" not in text
        assert "nanobind" not in text
        assert "Python.h" not in text
        assert "QApplication" not in text
    cmake_text = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    assert "find_package(OpenCL" not in cmake_text


def test_core_gpu_runtime_module_is_strictly_headless() -> None:
    """core/gpu_runtime.py must have zero PyQt6, pyopencl, numpy, cv2, or torch imports."""
    src = (ROOT / "core" / "gpu_runtime.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden = {"PyQt6", "pyopencl", "cv2", "numpy", "torch"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                assert top not in forbidden, f"Forbidden import {alias.name} in core/gpu_runtime.py"
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".")[0]
            assert top not in forbidden, f"Forbidden import from {node.module} in core/gpu_runtime.py"


def test_core_gpu_runtime_graceful_fallback_without_native(monkeypatch: pytest.MonkeyPatch) -> None:
    """When _openfocus_native is absent, core.gpu_runtime degrades cleanly without raising."""
    monkeypatch.setattr(_native, "load_native", lambda: None)
    assert gpu_runtime.native_gpu_runtime_available() is False
    assert gpu_runtime.opencl_library_loaded() is False
    assert gpu_runtime.opencl_library_path() == ""
    assert gpu_runtime.opencl_available() is False
    assert gpu_runtime.device_count() == 0
    assert gpu_runtime.discover_devices() == []
    assert gpu_runtime.get_device_info(0) is None
    assert gpu_runtime.get_device_info(-1) is None
    diag = gpu_runtime.runtime_diagnostics()
    assert diag == {
        "native_runtime_available": False,
        "opencl_library_loaded": False,
        "opencl_library_path": "",
        "opencl_available": False,
        "device_count": 0,
        "devices": [],
    }


def _find_built_artifact(build_dir: Path, candidates: tuple[str, ...]) -> Path:
    for base in (build_dir, build_dir / "Release"):
        for name in candidates:
            path = base / name
            if path.exists():
                return path
    raise AssertionError(f"Built artifact {candidates} not found under {build_dir}")


def test_pure_cpp_openfocus_core_builds_zero_warnings_and_passes_harness(tmp_path: Path) -> None:
    """Build openfocus_core with OPENFOCUS_BUILD_PYTHON=OFF and run pure-C++17 unit + mock-ICD harness."""
    cmake_exe = shutil.which("cmake")
    if cmake_exe is None:
        pytest.skip("cmake not installed")
    assert cmake_exe is not None

    harness_dir = tmp_path / "harness"
    harness_dir.mkdir(parents=True, exist_ok=True)
    (harness_dir / "test_gpu_runtime.cpp").write_text(_PURE_CPP_HARNESS, encoding="utf-8")
    (harness_dir / "mock_incomplete_icd.cpp").write_text(_MOCK_INCOMPLETE_ICD_SRC, encoding="utf-8")
    (harness_dir / "mock_opencl_icd.cpp").write_text(_MOCK_OPENCL_ICD_SRC, encoding="utf-8")
    root_cmake = ROOT.as_posix()
    (harness_dir / "CMakeLists.txt").write_text(
        f"""cmake_minimum_required(VERSION 3.18)
project(openfocus_gpu_runtime_harness LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(OPENFOCUS_BUILD_PYTHON OFF CACHE BOOL "" FORCE)
set(OPENFOCUS_BUILD_NATIVE_CLI OFF CACHE BOOL "" FORCE)
set(OPENFOCUS_BUILD_C_API_SHARED OFF CACHE BOOL "" FORCE)

add_subdirectory("{root_cmake}" openfocus_build)

if(MSVC)
  set_property(SOURCE "{root_cmake}/cpp/gpu_opencl_runtime.cpp" TARGET_DIRECTORY openfocus_core APPEND PROPERTY COMPILE_OPTIONS /W4 /WX)
else()
  set_property(SOURCE "{root_cmake}/cpp/gpu_opencl_runtime.cpp" TARGET_DIRECTORY openfocus_core APPEND PROPERTY COMPILE_OPTIONS -Wall -Wextra -Werror)
endif()

add_library(mock_incomplete_icd SHARED mock_incomplete_icd.cpp)
add_library(mock_opencl_icd SHARED mock_opencl_icd.cpp)

add_executable(gpu_runtime_harness test_gpu_runtime.cpp)
target_link_libraries(gpu_runtime_harness PRIVATE openfocus_core)
if(MSVC)
  target_compile_options(gpu_runtime_harness PRIVATE /W4 /WX)
else()
  target_compile_options(gpu_runtime_harness PRIVATE -Wall -Wextra -Werror)
endif()
if(MINGW)
  target_link_options(mock_incomplete_icd PRIVATE -static -static-libgcc -static-libstdc++)
  target_link_options(mock_opencl_icd PRIVATE -static -static-libgcc -static-libstdc++)
  target_link_options(gpu_runtime_harness PRIVATE -static -static-libgcc -static-libstdc++)
endif()
""",
        encoding="utf-8",
    )

    build_dir = tmp_path / "build"
    cfg_cmd: list[str] = [
        cmake_exe,
        "-S",
        str(harness_dir),
        "-B",
        str(build_dir),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
    ]
    if shutil.which("ninja"):
        cfg_cmd.extend(["-G", "Ninja"])
    cfg_res = subprocess.run(cfg_cmd, capture_output=True, text=True, check=False)
    assert cfg_res.returncode == 0, f"CMake configure failed:\n{cfg_res.stdout}\n{cfg_res.stderr}"

    compile_db = build_dir / "compile_commands.json"
    if compile_db.exists():
        import json

        entries = json.loads(compile_db.read_text(encoding="utf-8"))
        rt_entries = [e for e in entries if str(e.get("file", "")).endswith("gpu_opencl_runtime.cpp")]
        assert rt_entries, "gpu_opencl_runtime.cpp missing from compile_commands.json"
        if sys.platform != "win32":
            cmd_str = str(rt_entries[0].get("command", ""))
            assert "-Wall" in cmd_str and "-Wextra" in cmd_str and "-Werror" in cmd_str, (
                f"Expected strict warning flags on gpu_opencl_runtime.cpp, got: {cmd_str}"
            )

    bld_cmd: list[str] = [
        cmake_exe,
        "--build",
        str(build_dir),
        "--config",
        "Release",
        "--target",
        "gpu_runtime_harness",
        "mock_incomplete_icd",
        "mock_opencl_icd",
        "--parallel",
    ]
    bld_res = subprocess.run(bld_cmd, capture_output=True, text=True, check=False)
    assert bld_res.returncode == 0, f"CMake build failed:\n{bld_res.stdout}\n{bld_res.stderr}"

    exe_path = _find_built_artifact(build_dir, ("gpu_runtime_harness.exe", "gpu_runtime_harness"))
    incomplete_lib = _find_built_artifact(
        build_dir,
        (
            "mock_incomplete_icd.dll",
            "libmock_incomplete_icd.dll",
            "libmock_incomplete_icd.so",
            "libmock_incomplete_icd.dylib",
        ),
    )
    mock_lib = _find_built_artifact(
        build_dir,
        (
            "mock_opencl_icd.dll",
            "libmock_opencl_icd.dll",
            "libmock_opencl_icd.so",
            "libmock_opencl_icd.dylib",
        ),
    )

    run_res = subprocess.run(
        [str(exe_path), str(incomplete_lib), str(mock_lib)],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert run_res.returncode == 0, f"Harness failed:\n{run_res.stdout}\n{run_res.stderr}"
    assert "OPENFOCUS_CPP_GPU_RUNTIME_OK" in run_res.stdout

    # Also verify Python nanobind probe against the mock ICD libraries when native extension is built.
    mod = _native.load_native()
    if mod is not None and hasattr(mod, "of_gpu_probe_library_candidates"):
        ok_bad, path_bad, err_bad = mod.of_gpu_probe_library_candidates([str(incomplete_lib)])
        assert ok_bad is False
        assert path_bad == ""
        assert "missing required OpenCL 1.2 symbols" in err_bad

        ok_good, path_good, err_good = mod.of_gpu_probe_library_candidates([str(incomplete_lib), str(mock_lib)])
        assert ok_good is True
        assert path_good == str(mock_lib)
        assert err_good == ""


def _require_native():
    mod = _native.load_native()
    if mod is None or not hasattr(mod, "OfGpuBufferPool"):
        pytest.skip("Native _openfocus_native GPU runtime bindings not built")
    return mod


def test_native_dynamic_loader_headless_safety() -> None:
    """Dynamic OpenCL loader must probe safely without crashing or hanging on headless VMs."""
    mod = _require_native()
    loaded, path, err = mod.of_gpu_probe_library_candidates(
        ["/nonexistent/path/libOpenCL_does_not_exist.so.999"]
    )
    assert loaded is False
    assert path == ""
    assert isinstance(err, str) and len(err) > 0

    avail = mod.of_gpu_opencl_available()
    count = mod.of_gpu_device_count()
    devices = mod.of_gpu_discover_devices()
    assert isinstance(avail, bool)
    assert isinstance(count, int) and count >= 0
    assert isinstance(devices, list) and len(devices) == count
    assert avail == (count > 0)
    assert mod.of_gpu_get_device_info(count + 50) is None

    # Verify core.gpu_runtime matches _openfocus_native.
    assert gpu_runtime.native_gpu_runtime_available() is True
    assert gpu_runtime.opencl_available() == avail
    assert gpu_runtime.device_count() == count
    py_devices = gpu_runtime.discover_devices()
    assert len(py_devices) == count
    assert gpu_runtime.get_device_info(-1) is None
    assert gpu_runtime.get_device_info(count + 50) is None
    diag = gpu_runtime.runtime_diagnostics()
    assert diag["native_runtime_available"] is True
    assert diag["opencl_available"] == avail
    assert diag["device_count"] == count


def test_native_program_source_sha256_hash_parity() -> None:
    """ProgramCache::hash_source must match SHA-256(source + '\\0' + build_options)."""
    mod = _require_native()
    src = "__kernel void scale(__global float* a, float k) { a[get_global_id(0)] *= k; }"
    opts = "-cl-mad-enable -D TILE=16"
    expected = hashlib.sha256(src.encode("utf-8") + b"\x00" + opts.encode("utf-8")).hexdigest()
    assert mod.of_gpu_hash_kernel_source(src, opts) == expected
    assert mod.of_gpu_hash_kernel_source(src, "") != expected


def test_native_buffer_pool_reuse_and_bucketing() -> None:
    """Power-of-two recycling eliminates per-frame allocation churn and isolates flags."""
    mod = _require_native()
    pool = mod.OfGpuBufferPool(
        max_pool_bytes=4096,
        max_single_alloc_bytes=2048,
        min_bucket_bytes=256,
        power_of_two_buckets=True,
    )

    first = pool.acquire(100, flags=1)
    assert first["ok"] is True
    assert first["bucket_bytes"] == 256
    token = first["handle_token"]
    assert pool.recycle(first["lease_id"]) is True
    assert pool.recycle(first["lease_id"]) is False  # double-recycle safe

    # 200 simulated frames requesting sizes within the 256-byte bucket -> 0 new allocs
    for sz in (64, 128, 200, 256) * 50:
        lease = pool.acquire(sz, flags=1)
        assert lease["ok"] is True
        assert lease["handle_token"] == token
        assert lease["bucket_bytes"] == 256
        assert pool.recycle(lease["lease_id"]) is True

    # Different memory flags must not cross-reuse the RW handle
    ro_lease = pool.acquire(128, flags=4)
    assert ro_lease["ok"] is True
    assert ro_lease["handle_token"] != token
    assert pool.recycle(ro_lease["lease_id"]) is True

    st = pool.stats()
    assert st["backend_allocs"] == 2
    assert st["hits"] == 200
    assert st["misses"] == 2
    assert st["hit_ratio"] > 0.99

    assert pool.release() == 2
    assert pool.backend_live_count == 0
    assert pool.backend_live_bytes == 0


def test_native_buffer_pool_vram_cap_lru_eviction_and_oversize() -> None:
    """Pool enforces VRAM cap, rejects oversize/budget-exceeded, and evicts strictly LRU."""
    mod = _require_native()
    pool = mod.OfGpuBufferPool(
        max_pool_bytes=1024,
        max_single_alloc_bytes=768,
        min_bucket_bytes=1,
        power_of_two_buckets=False,
    )

    # Zero-size and oversize rejections
    assert pool.acquire(0)["status"] == "invalid_size"
    assert pool.acquire(769)["status"] == "oversize"
    assert pool.stats()["oversize_rejections"] == 1

    # Fill 1024 bytes active across 3 buffers: A(256), B(512), C(256, flags=4)
    a = pool.acquire(256, flags=1)
    b = pool.acquire(512, flags=1)
    c = pool.acquire(256, flags=4)
    assert a["ok"] and b["ok"] and c["ok"]

    # Active bytes == 1024 -> additional acquire rejected cleanly with budget_exceeded
    denied = pool.acquire(64, flags=1)
    assert denied["ok"] is False
    assert denied["status"] == "budget_exceeded"
    assert pool.stats()["budget_rejections"] == 1

    # Recycle A, then B, then C => LRU order is A (oldest), B, C (newest)
    assert pool.recycle(a["lease_id"]) is True
    assert pool.recycle(b["lease_id"]) is True
    assert pool.recycle(c["lease_id"]) is True

    # Re-acquire and recycle A so A becomes newest; LRU order is now B (oldest), C, A (newest)
    a2 = pool.acquire(256, flags=1)
    assert a2["handle_token"] == a["handle_token"]
    assert pool.recycle(a2["lease_id"]) is True

    # Acquire 768 bytes -> must evict B (512) and C (256), keeping A (256) cached!
    d = pool.acquire(768, flags=2)
    assert d["ok"] is True
    assert pool.freed_tokens() == [b["handle_token"], c["handle_token"]]
    st = pool.stats()
    assert st["evictions"] == 2
    assert st["active_bytes"] == 768
    assert st["cached_bytes"] == 256
    assert pool.backend_live_bytes == 1024

    # A is still hot in cache
    a3 = pool.acquire(256, flags=1)
    assert a3["ok"] is True
    assert a3["handle_token"] == a["handle_token"]

    # clear() drops idle buffers only; active leases stay intact
    assert pool.recycle(a3["lease_id"]) is True
    assert pool.clear() == 1
    assert pool.stats()["cached_count"] == 0
    assert pool.stats()["active_count"] == 1

    # release() frees active buffers and closes pool
    assert pool.release() == 1
    assert pool.is_closed is True
    assert pool.backend_live_count == 0
    assert pool.acquire(64)["status"] == "pool_closed"


def test_native_buffer_pool_oom_retry_and_throughput() -> None:
    """Backend allocation failure triggers idle-cache flush + retry; steady-state acquire is O(1)."""
    mod = _require_native()
    pool = mod.OfGpuBufferPool(
        max_pool_bytes=8192,
        max_single_alloc_bytes=8192,
        min_bucket_bytes=256,
        power_of_two_buckets=True,
    )

    # Seed idle cache with a 512-byte buffer
    seed = pool.acquire(512, flags=1)
    assert seed["ok"] is True
    assert pool.recycle(seed["lease_id"]) is True

    # Inject 1 backend OOM failure: pool must flush idle cache and retry successfully
    pool.set_fail_next_allocs(1)
    recovered = pool.acquire(1024, flags=1)
    assert recovered["ok"] is True
    assert pool.stats()["evictions"] == 1
    assert pool.recycle(recovered["lease_id"]) is True

    # Throughput micro-benchmark: 10,000 acquire/recycle cycles with 0 alloc churn
    t0 = time.perf_counter()
    for _ in range(10_000):
        item = pool.acquire(1024, flags=1)
        assert item["ok"] is True
        assert pool.recycle(item["lease_id"]) is True
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    st = pool.stats()
    assert st["backend_allocs"] == 2
    assert st["hits"] == 10_000
    assert elapsed_ms < 5000.0, f"Unexpectedly slow 10k pooled cycles: {elapsed_ms:.2f} ms"
    assert pool.release() >= 1
    assert pool.backend_live_count == 0
