"""Headless query facade for the pure-C++17 zero-SDK OpenCL compute runtime.

Wraps the dynamic OpenCL 1.2 discovery helpers exposed by ``core._openfocus_native``
(backed by ``openfocus_core``'s ``cpp/gpu_opencl_runtime.{hpp,cpp}``) and degrades
gracefully when the native extension or a platform OpenCL ICD is absent.
Strictly headless: zero PyQt6, OpenCV, NumPy, or PyOpenCL imports.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from core import _native


@dataclass(frozen=True, slots=True)
class GpuDeviceInfo:
    """Metadata for a compute device discovered by the C++17 OpenCL runtime."""

    platform_index: int
    device_index: int
    platform_device_index: int
    platform_name: str
    platform_vendor: str
    platform_version: str
    device_name: str
    vendor: str
    driver_version: str
    device_version: str
    device_type: str
    global_mem_bytes: int
    max_alloc_bytes: int
    local_mem_bytes: int
    compute_units: int
    max_work_group_size: int
    fp64_supported: bool
    host_unified_memory: bool
    available: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "platform_index": self.platform_index,
            "device_index": self.device_index,
            "platform_device_index": self.platform_device_index,
            "platform_name": self.platform_name,
            "platform_vendor": self.platform_vendor,
            "platform_version": self.platform_version,
            "device_name": self.device_name,
            "vendor": self.vendor,
            "driver_version": self.driver_version,
            "device_version": self.device_version,
            "device_type": self.device_type,
            "global_mem_bytes": self.global_mem_bytes,
            "max_alloc_bytes": self.max_alloc_bytes,
            "local_mem_bytes": self.local_mem_bytes,
            "compute_units": self.compute_units,
            "max_work_group_size": self.max_work_group_size,
            "fp64_supported": self.fp64_supported,
            "host_unified_memory": self.host_unified_memory,
            "available": self.available,
        }


def _device_from_raw(raw: dict[str, Any]) -> GpuDeviceInfo:
    return GpuDeviceInfo(
        platform_index=int(raw.get("platform_index", 0)),
        device_index=int(raw.get("device_index", 0)),
        platform_device_index=int(raw.get("platform_device_index", 0)),
        platform_name=str(raw.get("platform_name", "")),
        platform_vendor=str(raw.get("platform_vendor", "")),
        platform_version=str(raw.get("platform_version", "")),
        device_name=str(raw.get("device_name", "")),
        vendor=str(raw.get("vendor", "")),
        driver_version=str(raw.get("driver_version", "")),
        device_version=str(raw.get("device_version", "")),
        device_type=str(raw.get("device_type", "Other")),
        global_mem_bytes=int(raw.get("global_mem_bytes", 0)),
        max_alloc_bytes=int(raw.get("max_alloc_bytes", 0)),
        local_mem_bytes=int(raw.get("local_mem_bytes", 0)),
        compute_units=int(raw.get("compute_units", 0)),
        max_work_group_size=int(raw.get("max_work_group_size", 0)),
        fp64_supported=bool(raw.get("fp64_supported", False)),
        host_unified_memory=bool(raw.get("host_unified_memory", False)),
        available=bool(raw.get("available", False)),
    )


def native_gpu_runtime_available() -> bool:
    """Return True when the C++17 GPU runtime symbols are present in ``_openfocus_native``."""
    mod = _native.load_native()
    return mod is not None and hasattr(mod, "of_gpu_opencl_available")


def opencl_library_loaded() -> bool:
    """Return True when the platform OpenCL ICD shared library was dynamically loaded."""
    mod = _native.load_native()
    if mod is None or not hasattr(mod, "of_gpu_opencl_library_loaded"):
        return False
    return bool(mod.of_gpu_opencl_library_loaded())


def opencl_library_path() -> str:
    """Return the dynamically loaded OpenCL ICD library path, or ``''`` if unavailable."""
    mod = _native.load_native()
    if mod is None or not hasattr(mod, "of_gpu_opencl_library_path"):
        return ""
    return str(mod.of_gpu_opencl_library_path())


def opencl_available() -> bool:
    """Return True when the C++17 OpenCL runtime is loaded and at least one device is usable."""
    mod = _native.load_native()
    if mod is None or not hasattr(mod, "of_gpu_opencl_available"):
        return False
    return bool(mod.of_gpu_opencl_available())


def device_count() -> int:
    """Return the number of usable OpenCL compute devices discovered by the C++17 runtime."""
    mod = _native.load_native()
    if mod is None or not hasattr(mod, "of_gpu_device_count"):
        return 0
    return int(mod.of_gpu_device_count())


def discover_devices(*, include_unavailable: bool = False) -> list[GpuDeviceInfo]:
    """Return metadata for OpenCL devices discovered by the zero-SDK C++17 loader."""
    mod = _native.load_native()
    if mod is None or not hasattr(mod, "of_gpu_discover_devices"):
        return []
    raw_list = mod.of_gpu_discover_devices(bool(include_unavailable))
    return [_device_from_raw(item) for item in raw_list]


def get_device_info(index: int) -> GpuDeviceInfo | None:
    """Return metadata for the usable OpenCL device at ``index``, or ``None`` if absent."""
    if index < 0:
        return None
    mod = _native.load_native()
    if mod is None or not hasattr(mod, "of_gpu_get_device_info"):
        return None
    raw = mod.of_gpu_get_device_info(int(index))
    return _device_from_raw(raw) if raw is not None else None


def runtime_diagnostics() -> dict[str, object]:
    """Return a non-throwing headless diagnostic snapshot of the C++17 OpenCL runtime."""
    devices = discover_devices()
    return {
        "native_runtime_available": native_gpu_runtime_available(),
        "opencl_library_loaded": opencl_library_loaded(),
        "opencl_library_path": opencl_library_path(),
        "opencl_available": opencl_available(),
        "device_count": len(devices),
        "devices": [d.to_dict() for d in devices],
    }


__all__ = [
    "GpuDeviceInfo",
    "device_count",
    "discover_devices",
    "get_device_info",
    "native_gpu_runtime_available",
    "opencl_available",
    "opencl_library_loaded",
    "opencl_library_path",
    "runtime_diagnostics",
]
