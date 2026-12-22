#include "gpu_opencl_runtime_py.hpp"

#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <cstdint>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

namespace openfocus {
namespace {

namespace nb = nanobind;

nb::dict device_info_to_dict(const gpu::OpenClDeviceInfo& info) {
    nb::dict d;
    d["platform_index"] = info.platform_index;
    d["device_index"] = info.device_index;
    d["platform_device_index"] = info.platform_device_index;
    d["platform_name"] = info.platform_name;
    d["platform_vendor"] = info.platform_vendor;
    d["platform_version"] = info.platform_version;
    d["device_name"] = info.device_name;
    d["vendor"] = info.vendor;
    d["driver_version"] = info.driver_version;
    d["device_version"] = info.device_version;
    d["device_type"] = std::string(gpu::device_type_name(info.device_type));
    d["global_mem_bytes"] = info.global_mem_bytes;
    d["max_alloc_bytes"] = info.max_alloc_bytes;
    d["local_mem_bytes"] = info.local_mem_bytes;
    d["compute_units"] = info.compute_units;
    d["max_work_group_size"] = static_cast<std::uint64_t>(info.max_work_group_size);
    d["fp64_supported"] = info.fp64_supported;
    d["host_unified_memory"] = info.host_unified_memory;
    d["available"] = info.available;
    return d;
}

nb::dict pool_stats_to_dict(const gpu::BufferPoolStats& st) {
    nb::dict d;
    d["acquires"] = st.acquires;
    d["hits"] = st.hits;
    d["misses"] = st.misses;
    d["releases"] = st.releases;
    d["evictions"] = st.evictions;
    d["backend_allocs"] = st.backend_allocs;
    d["backend_frees"] = st.backend_frees;
    d["oversize_rejections"] = st.oversize_rejections;
    d["budget_rejections"] = st.budget_rejections;
    d["alloc_failures"] = st.alloc_failures;
    d["active_bytes"] = st.active_bytes;
    d["cached_bytes"] = st.cached_bytes;
    d["peak_bytes"] = st.peak_bytes;
    d["max_pool_bytes"] = st.max_pool_bytes;
    d["active_count"] = static_cast<std::uint64_t>(st.active_count);
    d["cached_count"] = static_cast<std::uint64_t>(st.cached_count);
    d["hit_ratio"] = st.hit_ratio();
    return d;
}

// Deterministic mock-backed DeviceBufferPool wrapper for headless verification and profiling.
class PyGpuBufferPool {
public:
    PyGpuBufferPool(
        std::uint64_t max_pool_bytes,
        std::uint64_t max_single_alloc_bytes,
        std::uint64_t min_bucket_bytes,
        bool power_of_two_buckets,
        std::uint64_t backend_max_alloc_bytes)
        : backend_(std::make_shared<gpu::MockBufferBackend>(backend_max_alloc_bytes)) {
        gpu::BufferPoolConfig cfg;
        cfg.max_pool_bytes = max_pool_bytes;
        cfg.max_single_alloc_bytes = max_single_alloc_bytes;
        cfg.min_bucket_bytes = min_bucket_bytes;
        cfg.power_of_two_buckets = power_of_two_buckets;
        pool_ = std::make_unique<gpu::DeviceBufferPool>(backend_, cfg);
    }

    nb::dict acquire(std::uint64_t requested_bytes, std::uint64_t flags) {
        gpu::PooledBuffer buf;
        std::string err;
        gpu::PoolAcquireStatus status = gpu::PoolAcquireStatus::PoolClosed;
        {
            nb::gil_scoped_release release;
            status = pool_->acquire(requested_bytes, flags, buf, &err);
        }
        nb::dict out;
        out["status"] = std::string(gpu::pool_status_name(status));
        out["ok"] = (status == gpu::PoolAcquireStatus::Ok);
        out["lease_id"] = buf.lease_id;
        out["handle_token"] = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(buf.handle));
        out["requested_bytes"] = buf.requested_bytes;
        out["bucket_bytes"] = buf.bucket_bytes;
        out["flags"] = buf.flags;
        out["error"] = err;
        return out;
    }

    bool recycle(std::uint64_t lease_id) {
        nb::gil_scoped_release release;
        return pool_->recycle(lease_id);
    }

    bool discard(std::uint64_t lease_id) {
        nb::gil_scoped_release release;
        return pool_->discard(lease_id);
    }

    std::uint64_t clear() {
        nb::gil_scoped_release release;
        return static_cast<std::uint64_t>(pool_->clear());
    }

    std::uint64_t release() {
        nb::gil_scoped_release release;
        return static_cast<std::uint64_t>(pool_->release());
    }

    bool is_closed() const { return pool_->is_closed(); }

    void set_fail_next_allocs(std::uint64_t count) { backend_->set_fail_next_allocs(count); }

    std::vector<std::uint64_t> freed_tokens() const {
        const auto freed = backend_->freed_order();
        std::vector<std::uint64_t> tokens;
        tokens.reserve(freed.size());
        for (gpu::BufferHandle h : freed) {
            tokens.push_back(static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(h)));
        }
        return tokens;
    }

    std::uint64_t backend_live_count() const { return static_cast<std::uint64_t>(backend_->live_count()); }
    std::uint64_t backend_live_bytes() const { return backend_->live_bytes(); }

    nb::dict stats() const { return pool_stats_to_dict(pool_->stats()); }

private:
    std::shared_ptr<gpu::MockBufferBackend> backend_;
    std::unique_ptr<gpu::DeviceBufferPool> pool_;
};

}  // namespace

void register_gpu_opencl_runtime(nb::module_& m) {
    m.def(
        "of_gpu_opencl_available",
        []() {
            nb::gil_scoped_release release;
            return of_gpu_opencl_available();
        },
        "Return True when the dynamic OpenCL 1.2 runtime is loaded and at least one compute device is usable.");

    m.def(
        "of_gpu_opencl_library_loaded",
        []() {
            nb::gil_scoped_release release;
            return gpu::OpenClLibrary::shared().is_loaded();
        },
        "Return True when the platform OpenCL ICD shared library was dynamically loaded.");

    m.def(
        "of_gpu_opencl_library_path",
        []() {
            nb::gil_scoped_release release;
            return gpu::OpenClLibrary::shared().loaded_path();
        },
        "Return the loaded OpenCL ICD library path, or an empty string if unavailable.");

    m.def(
        "of_gpu_device_count",
        []() {
            nb::gil_scoped_release release;
            return static_cast<std::uint64_t>(of_gpu_device_count());
        },
        "Return the number of usable OpenCL compute devices discovered by the C++17 runtime.");

    m.def(
        "of_gpu_get_device_info",
        [](std::size_t index) -> nb::object {
            gpu::OpenClDeviceInfo info;
            bool ok = false;
            {
                nb::gil_scoped_release release;
                ok = of_gpu_get_device_info(index, info);
            }
            if (!ok) {
                return nb::none();
            }
            return device_info_to_dict(info);
        },
        nb::arg("index"),
        "Return metadata dict for the OpenCL device at index, or None if out of range.");

    m.def(
        "of_gpu_discover_devices",
        [](bool include_unavailable) {
            std::vector<gpu::OpenClDeviceInfo> devices;
            {
                nb::gil_scoped_release release;
                devices = gpu::discover_opencl_devices(include_unavailable);
            }
            nb::list out;
            for (const auto& info : devices) {
                out.append(device_info_to_dict(info));
            }
            return out;
        },
        nb::arg("include_unavailable") = false,
        "Discover OpenCL compute devices via the zero-SDK C++17 dynamic loader.");

    m.def(
        "of_gpu_hash_kernel_source",
        [](const std::string& source, const std::string& build_options) {
            return gpu::ProgramCache::hash_source(source, build_options);
        },
        nb::arg("source"),
        nb::arg("build_options") = "",
        "Return deterministic SHA-256 cache key for an OpenCL kernel source and build options.");

    m.def(
        "of_gpu_probe_library_candidates",
        [](const std::vector<std::string>& candidates) {
            gpu::OpenClLibrary lib;
            bool loaded = false;
            {
                nb::gil_scoped_release release;
                loaded = lib.load(candidates);
            }
            return std::make_tuple(loaded, lib.loaded_path(), lib.last_error());
        },
        nb::arg("candidates"),
        "Probe explicit OpenCL library candidate paths without mutating process-wide runtime state.");

    nb::class_<PyGpuBufferPool>(m, "OfGpuBufferPool")
        .def(
            nb::init<std::uint64_t, std::uint64_t, std::uint64_t, bool, std::uint64_t>(),
            nb::arg("max_pool_bytes"),
            nb::arg("max_single_alloc_bytes") = 0,
            nb::arg("min_bucket_bytes") = 4096,
            nb::arg("power_of_two_buckets") = true,
            nb::arg("backend_max_alloc_bytes") = 0)
        .def("acquire", &PyGpuBufferPool::acquire, nb::arg("requested_bytes"), nb::arg("flags") = 1)
        .def("recycle", &PyGpuBufferPool::recycle, nb::arg("lease_id"))
        .def("discard", &PyGpuBufferPool::discard, nb::arg("lease_id"))
        .def("clear", &PyGpuBufferPool::clear)
        .def("release", &PyGpuBufferPool::release)
        .def_prop_ro("is_closed", &PyGpuBufferPool::is_closed)
        .def("set_fail_next_allocs", &PyGpuBufferPool::set_fail_next_allocs, nb::arg("count"))
        .def("freed_tokens", &PyGpuBufferPool::freed_tokens)
        .def_prop_ro("backend_live_count", &PyGpuBufferPool::backend_live_count)
        .def_prop_ro("backend_live_bytes", &PyGpuBufferPool::backend_live_bytes)
        .def("stats", &PyGpuBufferPool::stats);
}

}  // namespace openfocus
