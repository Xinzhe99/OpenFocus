"""One execution plan for every heavy pipeline stage."""
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
import atexit
import math
import os
import sys
import threading
from typing import Any, Optional
import numpy as np

from constants import FRAME_RAM_BUDGET_BYTES, RESOURCE_PREFERENCE_DEFAULT
from core import torch_backend
from core.algorithms import get_fusion
from utils import memory
from utils.logging_setup import debug_enabled, log_action, log_debug
from utils.platform_utils import cpu_limits

_DEFAULT_FRAME_RAM_BUDGET_BYTES = FRAME_RAM_BUDGET_BYTES
BUDGET_RATIO = 0.45
MAX_AUTO_CPU_CAPACITY = 32
RESERVE_BYTES = 1024 ** 3
RESERVE_RATIO = 0.15
RESERVE_CAP_BYTES = 1536 * 1024 * 1024  # available_ram already nets out running processes; 1.5 GiB cap avoids over-rejecting 16 GB+ machines with 3-4 GB free (<=10 GiB machines and the 1 GiB floor unchanged)
VRAM_RESERVE_RATIO = 0.15
VRAM_RESERVE_BYTES = 512 * 1024 ** 2
# OpenCL device workspace headroom, distinct from the host/VRAM admission reserves above.
OPENCL_WORKSPACE_RESERVE_BYTES = 16 * 1024 * 1024
# OpenCL VRAM reads reuse the GPU-base device probe when a context can be made cheaply.
VRAM_BUDGET_RATIO = 0.70
PREFERENCE_BALANCED, PREFERENCE_RESPONSIVE, PREFERENCE_MAXIMUM, PREFERENCE_DEFAULT = "balanced", "responsive", "maximum", RESOURCE_PREFERENCE_DEFAULT
PREFERENCES = (PREFERENCE_MAXIMUM, PREFERENCE_BALANCED, PREFERENCE_RESPONSIVE)

def raw_sensor_shape(sizes):
    """Return the validated, aspect-expanded sensor height and width."""
    aspect = float(sizes.pixel_aspect)
    if not math.isfinite(aspect) or aspect <= 0:
        raise ValueError('Invalid RAW pixel aspect ratio')
    width = math.ceil(max(sizes.raw_width, sizes.width) * max(1, aspect, 1 / aspect))
    height = max(sizes.raw_height, sizes.height)
    if width <= 0 or height <= 0:
        raise ValueError('Invalid RAW dimensions')
    return int(height), int(width)

def raw_decode_bytes(sensor_width, sensor_height, output_nbytes=0, encoded_bytes=0, *, cfa=False, linear_direct=False):
    """Conservative RAW decode workspace plus output and encoded input."""
    if linear_direct:
        return int(output_nbytes) * 2 + int(encoded_bytes)
    return int(sensor_width) * int(sensor_height) * (10 if cfa else 16) + int(output_nbytes) + int(encoded_bytes)

@dataclass(frozen=True)
class ResourceSnapshot:
    """What the machine can give right now."""
    available_ram: int = 0
    total_ram: int = 0
    process_rss: int = 0
    physical_cores: int = 1
    logical_cpus: int = 1
    free_vram: int = 0
    total_vram: int = 0
    device_kind: str = "CPU"
    cpu_limit: float = 0
    physical_cores_known: bool = False
    commit_headroom: Optional[int] = None
    process_commit_headroom: Optional[int] = None

    @property
    def ram_known(self) -> bool:
        return self.available_ram > 0 and self.total_ram > 0

    @property
    def vram_known(self) -> bool:
        return self.free_vram >= 0 and self.total_vram > 0

@dataclass(frozen=True)
class Workload:
    """The shape of the work, independent of the machine running it."""
    algorithm: str = ""
    frames: int = 1
    height: int = 0
    width: int = 0
    channels: int = 3
    itemsize: int = 1
    block_size: Optional[int] = None
    tile_overlap: int = 0
    fixed_bytes: Optional[int] = None
    per_worker_bytes: Optional[int] = None
    fixed_vram_bytes: int = 0
    per_worker_vram_bytes: int = 0
    outer_tasks: Optional[int] = None
    parallel_layer: str = "outer"

@dataclass(frozen=True)
class ExecutionPlan:
    """Decisions for one stage. Frozen: a running job never changes shape."""
    workers: int = 1
    native_threads: int = 1
    max_in_flight: int = 1
    ram_budget: int = 0
    vram_budget: int = 0
    device_kind: str = "CPU"
    reasons: tuple = field(default_factory=tuple)
    tile_size: Optional[int] = None
    required_ram: int = 0
    required_vram: int = 0
    device_fallback: Optional[str] = None

    def describe(self) -> str:
        return (f"workers={self.workers}, threads={self.native_threads}, in-flight={self.max_in_flight}, "
                f"ram={memory.mb(self.ram_budget):.0f}MB, vram={memory.mb(self.vram_budget):.0f}MB, "
                f"device={self.device_kind}")

@dataclass(frozen=True)
class ProcessBudget:
    """Envelope for one isolated child job, frozen when the job is admitted."""
    comfortable_ram: int = 0
    maximum_ram: int = 0
    frame_ram: int = 0

    def __post_init__(self):
        if min(self.comfortable_ram, self.maximum_ram, self.frame_ram) < 0:
            raise ValueError("Process budget limits must be nonnegative")
        if self.comfortable_ram > self.maximum_ram:
            raise ValueError("comfortable_ram must not exceed maximum_ram")

_DIRECTML_ADAPTER_INDEX = 0

def set_directml_adapter(index):
    """Use the same DXGI adapter for DirectML execution and its budget."""
    global _DIRECTML_ADAPTER_INDEX
    _DIRECTML_ADAPTER_INDEX = max(0, int(index))

def _dxgi_method(obj, index, restype, *argtypes):
    if sys.platform != "win32":
        raise OSError("DXGI requires Windows")
    import ctypes
    table = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    return ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(table[index])

def _dxgi_release(obj) -> None:
    import ctypes
    _dxgi_method(obj, 2, ctypes.c_uint32)(obj)

def _dxgi_guid(value):
    import ctypes
    import uuid
    return (ctypes.c_ubyte * 16).from_buffer_copy(uuid.UUID(value).bytes_le)

@contextmanager
def _dxgi_factory():
    if sys.platform != "win32":
        raise OSError("DXGI requires Windows")
    import ctypes
    factory = ctypes.c_void_p()
    try:
        create = ctypes.WinDLL('dxgi').CreateDXGIFactory1
        create.argtypes, create.restype = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)), ctypes.c_int32
        if create(ctypes.byref(_dxgi_guid('770aae78-f26f-4dba-a829-253c83d1b387')), ctypes.byref(factory)) < 0 or not factory.value:
            raise OSError('CreateDXGIFactory1 failed')
        yield factory
    finally:
        if factory.value:
            _dxgi_release(factory)

def _dxgi_local_budget(adapter):
    import ctypes

    class VideoMemoryInfo(ctypes.Structure):
        _fields_ = [(n, ctypes.c_uint64) for n in ('budget', 'usage', 'available_reservation', 'reservation')]

    adapter3 = ctypes.c_void_p()
    try:
        qi = _dxgi_method(adapter, 0, ctypes.c_int32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p))
        if qi(adapter, ctypes.byref(_dxgi_guid('645967a4-1392-4310-a798-8053ce3e93fd')), ctypes.byref(adapter3)) < 0 or not adapter3.value:
            return None
        query_mem = _dxgi_method(adapter3, 14, ctypes.c_int32, ctypes.c_uint32, ctypes.c_int32, ctypes.POINTER(VideoMemoryInfo))
        info = VideoMemoryInfo()
        if query_mem(adapter3, 0, 0, ctypes.byref(info)) < 0 or not info.budget:
            return None
        return max(0, info.budget - info.usage), info.budget
    finally:
        if adapter3.value:
            _dxgi_release(adapter3)

def _iter_dxgi_adapters(enum_slot: int, desc_slot: int, *, with_flags: bool, limit: Optional[int]):
    import ctypes
    base = (
        ('name', ctypes.c_wchar * 128), ('vendor', ctypes.c_uint32), ('device', ctypes.c_uint32),
        ('subsystem', ctypes.c_uint32), ('revision', ctypes.c_uint32), ('dedicated', ctypes.c_size_t),
        ('system', ctypes.c_size_t), ('shared', ctypes.c_size_t), ('luid', ctypes.c_uint32 * 2),
    )

    class AdapterDesc1(ctypes.Structure):
        _fields_ = (*base, ('flags', ctypes.c_uint32))

    class AdapterDesc0(ctypes.Structure):
        _fields_ = base

    desc_cls: Any = AdapterDesc1 if with_flags else AdapterDesc0
    with _dxgi_factory() as factory:
        enum = _dxgi_method(factory, enum_slot, ctypes.c_int32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p))
        index = 0
        while limit is None or index < limit:
            adapter = ctypes.c_void_p()
            hr = enum(factory, index, ctypes.byref(adapter))
            if hr == ctypes.c_int32(0x887A0002).value or (limit is not None and (hr < 0 or not adapter.value)):
                break
            if hr < 0 or not adapter.value:
                raise OSError('EnumAdapters1 failed')
            try:
                desc = desc_cls()
                if _dxgi_method(adapter, desc_slot, ctypes.c_int32, ctypes.POINTER(desc_cls))(adapter, ctypes.byref(desc)) < 0:
                    if limit is None:
                        raise OSError('GetDesc1 failed')
                else:
                    yield index, adapter, desc
            finally:
                _dxgi_release(adapter)
            index += 1

def _dxgi_adapter_budgets(vendor):
    return [(tuple(desc.luid), desc.name, desc.dedicated, _dxgi_local_budget(adapter))
            for _, adapter, desc in _iter_dxgi_adapters(12, 10, with_flags=True, limit=None)
            if desc.vendor == vendor and desc.vendor != 0x1414 and not (desc.flags & 2)]

def directml_adapters():
    """Enumerate hardware DXGI adapters, preferring discrete GPU memory."""
    if sys.platform != 'win32':
        return []
    try:
        found = [(i, desc.name, int(desc.vendor), int(desc.dedicated))
                 for i, _, desc in _iter_dxgi_adapters(7, 8, with_flags=False, limit=64)
                 if desc.vendor != 0x1414]
    except (OSError, AttributeError, ValueError):
        return []
    return sorted(found, key=lambda item: (item[3] > 512 * 1024 ** 2, item[2] in (0x10de, 0x1002, 0x8086),
                                          item[3], -item[0]), reverse=True)

def _directml_memory() -> tuple:
    if sys.platform != 'win32':
        return 0, 0
    import ctypes
    try:
        with _dxgi_factory() as factory:
            adapter = ctypes.c_void_p()
            enum = _dxgi_method(factory, 7, ctypes.c_int32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p))
            try:
                if enum(factory, _DIRECTML_ADAPTER_INDEX, ctypes.byref(adapter)) < 0 or not adapter.value:
                    return 0, 0
                return _dxgi_local_budget(adapter) or (0, 0)
            finally:
                if adapter.value:
                    _dxgi_release(adapter)
    except (OSError, AttributeError, ValueError):
        return 0, 0

def _gpu_memory(kind: str) -> tuple:
    if kind in ('TENSORRT', 'TORCH_CUDA'):
        kind = 'CUDA'
    elif (reading := torch_backend.device_memory(kind)) is not None:
        return reading
    if kind not in ('CUDA', 'ROCM'):
        return 0, 0
    import ctypes
    free, total = ctypes.c_size_t(), ctypes.c_size_t()
    try:
        if kind == 'ROCM':
            lib = ctypes.CDLL('amdhip64.dll' if sys.platform == 'win32' else 'libamdhip64.so')
            previous = ctypes.c_int()
            if lib.hipInit(0) or lib.hipGetDevice(ctypes.byref(previous)) or lib.hipSetDevice(0):
                return 0, 0
            try:
                if lib.hipMemGetInfo(ctypes.byref(free), ctypes.byref(total)):
                    return 0, 0
            finally:
                lib.hipSetDevice(previous.value)
        else:
            lib = ctypes.CDLL('nvcuda.dll' if sys.platform == 'win32' else 'libcuda.so.1')
            device, context = ctypes.c_int(), ctypes.c_void_p()
            if lib.cuInit(0) or lib.cuDeviceGet(ctypes.byref(device), 0):
                return 0, 0
            lib.cuDevicePrimaryCtxRetain.argtypes = (ctypes.POINTER(ctypes.c_void_p), ctypes.c_int)
            if lib.cuDevicePrimaryCtxRetain(ctypes.byref(context), device.value):
                return 0, 0
            try:
                lib.cuCtxPushCurrent_v2.argtypes = (ctypes.c_void_p,)
                if lib.cuCtxPushCurrent_v2(context):
                    return 0, 0
                try:
                    if lib.cuMemGetInfo_v2(ctypes.byref(free), ctypes.byref(total)):
                        return 0, 0
                finally:
                    lib.cuCtxPopCurrent_v2(ctypes.byref(ctypes.c_void_p()))
            finally:
                lib.cuDevicePrimaryCtxRelease_v2(device.value)
        return int(free.value), int(total.value)
    except (OSError, AttributeError, ValueError):
        return 0, 0

def probe_memory() -> ResourceSnapshot:
    """Read current physical and commit memory without CPU or GPU queries."""
    available, total, commit_headroom, process_commit_headroom = memory.admission_memory_bytes()
    return ResourceSnapshot(available_ram=int(available or 0), total_ram=int(total or 0),
                            process_rss=int(memory.process_rss_bytes() or 0),
                            commit_headroom=commit_headroom, process_commit_headroom=process_commit_headroom)

def _opencl_memory() -> tuple:
    """OpenCL device VRAM without compiling kernels or building a context."""
    try:
        cl = __import__('pyopencl')
        from fusion_methods import _openfocus_gpu_base as base
        for platform in cl.get_platforms():
            try:
                devices = platform.get_devices(device_type=cl.device_type.GPU)
            except Exception:
                continue
            for device in devices:
                try:
                    reading = base._hook('_free_vram', base._free_vram_impl)(device)
                except Exception:
                    continue
                if reading and reading[1] > 0:
                    return reading
    except (ImportError, OSError, RuntimeError):
        pass
    return 0, 0

def _native_opencl_memory() -> tuple:
    """Built-in C++ OpenCL VRAM fallback when pyopencl is unavailable."""
    try:
        from core import _openfocus_native as native
        info = native.stackmff_native_info()
        total = int(info.get('gpu_vram_bytes') or 0)
        if info.get('gpu_available') and total > 0:
            free, probed_total = _gpu_memory('CUDA')
            if free > 0 and probed_total > 0 and abs(probed_total - total) <= max(total // 8, 256 << 20):
                return free, probed_total
            return int(total * 0.8), total
    except (ImportError, OSError, RuntimeError, AttributeError):
        pass
    return 0, 0

def probe_resources(device_kind: Optional[str] = None) -> ResourceSnapshot:
    """Read the machine once. Every field may be zero when unknowable."""
    cores, logical, limit, topology_known = cpu_limits()
    ram, kind = probe_memory(), str(device_kind or "CPU").upper()
    if kind == 'OPENCL':
        free_vram, total_vram = _opencl_memory()
        if total_vram <= 0:
            free_vram, total_vram = _native_opencl_memory()
    else:
        free_vram, total_vram = (_directml_memory() if kind == 'DIRECTML'
                                 else _gpu_memory(kind) if kind in ('CUDA', 'ROCM', 'XPU', 'OPENVINO', 'TENSORRT', 'TORCH_CUDA')
                                 else (0, 0))
    return replace(ram, physical_cores=max(1, int(cores)), logical_cpus=max(1, int(logical)),
                   free_vram=free_vram, total_vram=total_vram, device_kind=kind,
                   cpu_limit=limit, physical_cores_known=topology_known)

def ram_budget(snapshot: ResourceSnapshot) -> int:
    """Bytes a stage may allocate *on top of* what is already resident."""
    return _apply_budget_cap(_detected_ram_budget(snapshot), 'comfortable_ram')

def _detected_ram_budget(snapshot: ResourceSnapshot) -> int:
    if not snapshot.ram_known:
        return 0
    available = snapshot.available_ram
    for headroom in (snapshot.commit_headroom, snapshot.process_commit_headroom):
        if headroom is not None:
            available = min(available, max(0, headroom))
    budget = max(0, int(min(BUDGET_RATIO * available, _detected_ram_ceiling(snapshot))))
    if (peers := _effective_peer_divisor()) > 1:
        budget = max(0, budget // peers)
    return budget

def vram_budget(snapshot: ResourceSnapshot) -> int:
    """Bytes of new VRAM allocation allowed, or 0 when there is no VRAM."""
    if not snapshot.vram_known:
        return 0
    reserve = max(VRAM_RESERVE_BYTES, int(VRAM_RESERVE_RATIO * snapshot.total_vram))
    budget = max(0, int(min(VRAM_BUDGET_RATIO * snapshot.free_vram, snapshot.free_vram - reserve)))
    if (peers := _effective_peer_divisor()) > 1:
        budget = max(0, budget // peers)
    return budget

def cpu_capacity(snapshot: ResourceSnapshot, preference: str) -> int:
    """Usable capacity, retaining at least one spare core in balanced mode."""
    cores = min(max(1, snapshot.physical_cores), max(1, snapshot.logical_cpus),
                MAX_AUTO_CPU_CAPACITY)
    if snapshot.cpu_limit > 0:
        cores = min(cores, max(1, math.floor(snapshot.cpu_limit)))
    cap = cores if preference == PREFERENCE_MAXIMUM else (max(1, math.floor(cores * 0.5)) if preference == PREFERENCE_RESPONSIVE else max(1, min(cores - 1, math.floor(cores * 0.8))))
    if (peers := _effective_peer_divisor()) > 1:
        return max(1, cap // peers)
    return cap

def native_thread_ceiling(preference=PREFERENCE_DEFAULT, user_threads=0):
    """CPU allowance for a serial owner independent of outer task count."""
    capacity = cpu_capacity(probe_resources(), preference)
    return min(capacity, int(user_threads)) if user_threads and int(user_threads) > 0 else capacity

def cpu_facts(preference: str = PREFERENCE_DEFAULT) -> dict:
    """CPU topology and what automatic threads resolve to, for diagnostics."""
    snapshot = probe_resources()
    return {'physical_cores': snapshot.physical_cores, 'logical_cpus': snapshot.logical_cpus,
            'cpu_limit': snapshot.cpu_limit, 'physical_cores_known': snapshot.physical_cores_known,
            'automatic_threads': {name: cpu_capacity(snapshot, name) for name in PREFERENCES},
            'resource_preference': preference}

def log_render_resources(phase: str, preference: str = PREFERENCE_DEFAULT) -> None:
    """Record process memory around a render, and the CPU facts at its start."""
    if not debug_enabled():
        return
    try:
        log_debug('render_resources', phase=phase, rss_bytes=memory.process_rss_bytes(),
                  peak_rss_bytes=memory.peak_rss_bytes(), available_ram_bytes=memory.available_memory_bytes(),
                  total_ram_bytes=memory.total_memory_bytes(), **(cpu_facts(preference) if phase == 'start' else {}))
    except Exception:
        log_debug('render_resources', phase=phase, unavailable=True)

class ResourceLimitError(MemoryError):
    """The minimum working set cannot safely be admitted."""

    def __init__(self, *args, admission=None):
        super().__init__(*args)
        self.admission = admission

_ACTIVE_PROCESS_BUDGET: Optional[ProcessBudget] = None

def _apply_budget_cap(limit: int, attr: str) -> int:
    active = _ACTIVE_PROCESS_BUDGET
    return limit if active is None else min(limit, max(0, int(getattr(active, attr))))

def ram_ceiling(snapshot: ResourceSnapshot) -> int:
    """Most new RAM one stage may take: everything above the desktop reserve."""
    return _apply_budget_cap(_detected_ram_ceiling(snapshot), 'maximum_ram')

def _desktop_reserve(snapshot: ResourceSnapshot) -> int:
    """Desktop reserve, never more than half the free RAM (issue 808)."""
    if not snapshot.ram_known:
        return 0
    reserve = max(RESERVE_BYTES, min(int(RESERVE_RATIO * snapshot.total_ram), RESERVE_CAP_BYTES))
    return min(reserve, max(0, int(snapshot.available_ram // 2)))

def _detected_ram_ceiling(snapshot: ResourceSnapshot) -> int:
    if not snapshot.ram_known:
        return 0
    ceiling = max(0, int(snapshot.available_ram - _desktop_reserve(snapshot)))
    for headroom in (snapshot.commit_headroom, snapshot.process_commit_headroom):
        if headroom is not None:
            ceiling = min(ceiling, max(0, headroom))
    return ceiling

_MEMORY_LIMIT_FALLBACKS = {
    'memory_limit_unknown': "Available physical memory could not be determined, so OpenFocus could not verify whether enough memory is free. Check system memory availability or restart OpenFocus and retry.",
    'memory_limit_desktop_reserve_zero': "Insufficient memory: need {required} of new allocations, and OpenFocus can allocate 0 MB right now. The operating system reports {available} of available physical RAM, which is below the {reserve} OpenFocus reserves to keep the system responsive. Close other applications or large stacks to free physical RAM, then retry.",
    'memory_limit_physical': "Insufficient memory: need {required} of new allocations, but OpenFocus can allocate at most {ceiling} (the operating system reports {available} of available physical RAM, and OpenFocus reserves {reserve} for the system). Close other applications or large stacks to free physical RAM, then retry.",
    'memory_limit_commit': "Insufficient memory: need {required} of new allocations, but the operating system's commit limit (RAM and page file) allows at most {ceiling} (even though {available} of physical RAM is reported available). Close other applications or increase the system page file / virtual memory limit, then retry.",
    'memory_limit_process_commit': "Insufficient memory: need {required} of new allocations, but this process's OS memory limit allows at most {ceiling} (the operating system reports {available} of available physical RAM). Close other open stacks or restart OpenFocus and retry.",
    'memory_limit_budget_cap': "Insufficient memory: need {required} of new allocations, but the active memory limit allows at most {ceiling}. Close other large stacks or retry with a lower image scale or smaller tile size.",
}

def _format_memory_amount(value_bytes: int) -> str:
    value = max(0, int(value_bytes))
    if value == 0:
        return "0 MB"
    if value >= 1024 ** 3:
        return f"{value / (1024 ** 3):.2f} GB"
    return f"{memory.mb(value):.0f} MB" if value >= 1024 ** 2 else "< 1 MB"

def _memory_limit_template(key: str) -> str:
    try:
        from locales import trans
        text = trans.t(key)
        if isinstance(text, str) and text and text != key:
            return text
    except (ImportError, AttributeError, RuntimeError):
        log_debug('memory_limit_translation_unavailable', key=key)
    return _MEMORY_LIMIT_FALLBACKS[key]

_ADMISSION_CONTEXT_KEYS = ('estimator', 'method', 'frames', 'shape', 'mode')

def _sanitize_admission_context(context: Optional[Mapping[str, object]]) -> dict:
    """Keep only short, non-PII fields that are safe to embed in admission errors and reports."""
    if not context:
        return {}
    safe: dict[str, Any] = {}
    for key in _ADMISSION_CONTEXT_KEYS:
        value = context.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, int) or isinstance(value, str) and 0 < len(value) <= 64 or isinstance(value, tuple) and value and all(
                isinstance(item, int) and not isinstance(item, bool) for item in value):
            safe[key] = value
    return safe

def _admission_context_suffix(safe: dict) -> str:
    """Compact driver hint appended to the localized limit message; empty without context."""
    if not safe:
        return ""
    estimator, details = safe.get('estimator'), []
    if safe.get('method') is not None:
        details.append(str(safe['method']))
    if safe.get('frames') is not None:
        details.append(f"{safe['frames']} frames")
    if estimator is not None and details:
        return f" [{estimator}: {', '.join(details)}]"
    if estimator is not None:
        return f" [{estimator}]"
    return " [" + ", ".join(f"{key}={value!r}" for key, value in safe.items()) + "]"

def _format_memory_limit_error(required_bytes: int, snapshot: ResourceSnapshot, ceiling: int,
                               context: Optional[Mapping[str, object]] = None) -> str:
    if not snapshot.ram_known:
        return _memory_limit_template('memory_limit_unknown')
    reserve = _desktop_reserve(snapshot)
    physical_ceiling = max(0, int(snapshot.available_ram - reserve))
    sys_commit = max(0, int(snapshot.commit_headroom)) if snapshot.commit_headroom is not None else None
    proc_commit = max(0, int(snapshot.process_commit_headroom)) if snapshot.process_commit_headroom is not None else None
    commit_limits = [v for v in (sys_commit, proc_commit) if v is not None]
    commit_ceiling = min(commit_limits) if commit_limits else None
    detected_ceiling = min(physical_ceiling, commit_ceiling) if commit_ceiling is not None else physical_ceiling
    effective_ceiling = max(0, int(ceiling))
    fields = {'required': _format_memory_amount(required_bytes), 'ceiling': _format_memory_amount(effective_ceiling),
              'available': _format_memory_amount(snapshot.available_ram), 'reserve': _format_memory_amount(reserve)}
    if effective_ceiling < detected_ceiling:
        key = 'memory_limit_budget_cap'
    elif (proc_commit is not None and effective_ceiling == proc_commit and proc_commit < physical_ceiling
          and (sys_commit is None or proc_commit < sys_commit)):
        key = 'memory_limit_process_commit'
    elif commit_ceiling is not None and effective_ceiling == commit_ceiling and commit_ceiling < physical_ceiling:
        key = 'memory_limit_commit'
    else:
        key = 'memory_limit_desktop_reserve_zero' if physical_ceiling == 0 else 'memory_limit_physical'
    suffix = _admission_context_suffix(_sanitize_admission_context(context))
    try:
        return _memory_limit_template(key).format(**fields) + suffix
    except (KeyError, ValueError, IndexError):
        return _MEMORY_LIMIT_FALLBACKS[key].format(**fields) + suffix

_ADMISSION_BYTES_LIMIT = 10**15
_ADMISSION_BYTE_FIELDS = frozenset((
    'required_bytes', 'available_ram_bytes', 'total_ram_bytes', 'available_commit_bytes',
    'process_commit_headroom_bytes', 'ram_ceiling'))

def _memory_rejection_details(required_bytes, snapshot, ceiling, context=None):
    # Context keys live here and in the error message suffix only; report gates keep bytes.
    try:
        details: dict[str, Any] = {'resource_status': 'insufficient' if snapshot.ram_known else 'unknown'}
        values = {'required_bytes': required_bytes}
        if snapshot.available_ram > 0:
            values['available_ram_bytes'] = snapshot.available_ram
        if snapshot.total_ram > 0:
            values['total_ram_bytes'] = snapshot.total_ram
        if snapshot.commit_headroom is not None:
            values['available_commit_bytes'] = snapshot.commit_headroom
        if snapshot.process_commit_headroom is not None:
            values['process_commit_headroom_bytes'] = snapshot.process_commit_headroom
        if snapshot.ram_known:
            values['ram_ceiling'] = ceiling
        details.update({k: min(int(v), _ADMISSION_BYTES_LIMIT) for k, v in values.items() if v >= 0})
        safe = _sanitize_admission_context(context)
        details.update({k: v for k, v in safe.items() if k not in details})
    except Exception:
        log_debug('resource_admission_details_failed')
        return None
    try:
        log_action('resource_admission', **details)
    except Exception:
        log_debug('resource_admission_log_failed')
    return details

def require_memory(required_bytes: int, snapshot: Optional[ResourceSnapshot] = None,
                   user_limit: Optional[int] = None, *,
                   context: Optional[Mapping[str, object]] = None) -> int:
    """Admit a known new allocation; return the RAM budget the stage may use."""
    if required_bytes < 0:
        raise ValueError("required_bytes must be nonnegative")
    if snapshot is None:
        # Unpacked RAW sessions a render keeps are spare memory it gives back.
        from core.raw_sessions import admit_releasing_kept
        return admit_releasing_kept(lambda: _require_memory(required_bytes, probe_memory(), user_limit, context))
    return _require_memory(required_bytes, snapshot, user_limit, context)


def _require_memory(required_bytes: int, snapshot: ResourceSnapshot, user_limit: Optional[int],
                    context: Optional[Mapping[str, object]]) -> int:
    budget, ceiling = ram_budget(snapshot), ram_ceiling(snapshot)
    if user_limit is not None:
        cap = max(0, int(user_limit))
        budget, ceiling = min(budget, cap), min(ceiling, cap)
    if snapshot.ram_known:
        if budget > 0 and required_bytes <= budget:
            return budget
        if ceiling > 0 and required_bytes <= ceiling:
            return max(1, int(required_bytes))
    raise ResourceLimitError(_format_memory_limit_error(required_bytes, snapshot, ceiling, context),
                             admission=_memory_rejection_details(required_bytes, snapshot, ceiling, context))

def _adaptive_frame_ram_cap(snapshot: ResourceSnapshot) -> int:
    total_ram = getattr(snapshot, 'total_ram', 0) or 0
    if FRAME_RAM_BUDGET_BYTES != _DEFAULT_FRAME_RAM_BUDGET_BYTES or total_ram <= 16 * 1024 ** 3:
        return int(FRAME_RAM_BUDGET_BYTES)
    return min(2 * 1024 ** 3, max(int(FRAME_RAM_BUDGET_BYTES), int(total_ram) // 32))

def make_process_budget(parent_frame_bytes: int = 0, snapshot: Optional[ResourceSnapshot] = None) -> ProcessBudget:
    """Freeze the envelope for one isolated child job before it starts work."""
    if parent_frame_bytes < 0:
        raise ValueError("parent_frame_bytes must be nonnegative")
    snapshot = probe_memory() if snapshot is None else _account_consumed_headroom(snapshot)
    if snapshot.process_commit_headroom is not None:
        snapshot = replace(snapshot, process_commit_headroom=None)
    comfortable, maximum = _detected_ram_budget(snapshot), _detected_ram_ceiling(snapshot)
    frame = min(_adaptive_frame_ram_cap(snapshot), comfortable // 2) if snapshot.ram_known else 0
    return ProcessBudget(comfortable_ram=comfortable, maximum_ram=maximum,
                         frame_ram=max(0, frame - int(parent_frame_bytes)))

def _account_consumed_headroom(snapshot: ResourceSnapshot) -> ResourceSnapshot:
    if not snapshot.ram_known:
        return snapshot
    current = probe_memory()
    available = min(snapshot.available_ram, current.available_ram) if current.ram_known else snapshot.available_ram
    commit = snapshot.commit_headroom
    if current.commit_headroom is not None:
        commit = current.commit_headroom if commit is None else min(commit, current.commit_headroom)
    if available == snapshot.available_ram and commit == snapshot.commit_headroom:
        return snapshot
    return replace(snapshot, available_ram=int(available), commit_headroom=commit)

@contextmanager
def process_budget(budget: Optional[ProcessBudget] = None):
    """Apply one child job's envelope to every thread in this process."""
    global _ACTIVE_PROCESS_BUDGET
    if budget is None:
        yield None
        return
    previous, _ACTIVE_PROCESS_BUDGET = _ACTIVE_PROCESS_BUDGET, budget
    try:
        yield budget
    finally:
        _ACTIVE_PROCESS_BUDGET = previous

def frame_ram_budget(snapshot: ResourceSnapshot) -> int:
    """Managed frame RAM this process may hold in RAM right now."""
    if not snapshot.ram_known:
        return 0
    cap = min(_adaptive_frame_ram_cap(snapshot), max(0, ram_budget(snapshot)) // 2)
    if _ACTIVE_PROCESS_BUDGET is not None:
        cap = min(cap, max(0, int(_ACTIVE_PROCESS_BUDGET.frame_ram)))
    return max(0, int(cap))

_INFLIGHT_DECODE_LOCK = threading.Lock()
_INFLIGHT_DECODE_BYTES = 0

def _inflight_decode_bytes() -> int:
    with _INFLIGHT_DECODE_LOCK:
        return _INFLIGHT_DECODE_BYTES

@contextmanager
def reserve_decode_bytes(nbytes: int):
    """Ledger one active decode/prefetch window against the shared frame-RAM pool.

    Concurrent prefetchers converge on what is left instead of each opening its
    own full window; a reservation never refuses, it only informs.
    """
    global _INFLIGHT_DECODE_BYTES
    nbytes = max(0, int(nbytes))
    if nbytes == 0:
        yield 0
        return
    with _INFLIGHT_DECODE_LOCK:
        _INFLIGHT_DECODE_BYTES += nbytes
    try:
        yield nbytes
    finally:
        with _INFLIGHT_DECODE_LOCK:
            _INFLIGHT_DECODE_BYTES -= nbytes

def available_decode_budget(snapshot: ResourceSnapshot) -> int:
    """Frame-RAM headroom left for new decode windows after in-flight reservations."""
    return max(0, frame_ram_budget(snapshot) - _inflight_decode_bytes())

def registration_working_set(height, width, worker_bytes):
    """Reference gray buffer and one active pair-estimation workspace."""
    return height * width * 4, worker_bytes

def estimate_working_set(workload: Workload) -> tuple:
    """Conservative fixed and per-worker allocation estimates for CPU stages."""
    pixels = max(0, workload.height) * max(0, workload.width)
    channels, frames = max(1, workload.channels), max(1, workload.frames)
    frame_float = pixels * channels * np.dtype(np.float32).itemsize
    if workload.algorithm in ('openfocus_b', 'openfocus_c'):
        scratch = 192 + channels * (64 if workload.algorithm == 'openfocus_c' else 16)
        if workload.block_size:
            fixed = pixels * ((channels + 1) * 4 + 4 + channels * 4)
            per_worker = int(workload.block_size) ** 2 * (scratch + frames * channels * (max(1, workload.itemsize) + 4))
        else:
            fixed, per_worker = pixels * (scratch + frames * channels * 4) + 4 * 1024 * 1024, max(1, pixels * channels * 4)
    elif workload.block_size:
        tile_px = int(workload.block_size) ** 2
        fixed = pixels * (channels + 1) * 4
        per_worker = math.ceil(frames * tile_px * channels * (max(1, workload.itemsize) + 4) * 5.6) + tile_px * (channels + 1) * 4
    elif workload.algorithm == "registration":
        fixed, per_worker = frames * pixels * channels * max(1, workload.itemsize), frame_float * 6
    else:
        fixed, per_worker = (frames + 1) * frame_float, frame_float * 6
    if workload.fixed_bytes is not None:
        fixed = int(workload.fixed_bytes)
    if workload.per_worker_bytes is not None:
        per_worker = int(workload.per_worker_bytes)
    if fixed < 0 or per_worker < 0:
        raise ValueError("Working-set estimates must be nonnegative")
    if fixed + per_worker <= 0:
        raise ResourceLimitError("The stage's minimum working set is unknown")
    return fixed, per_worker

def plan_execution(workload: Workload, snapshot: Optional[ResourceSnapshot] = None,
                   preference: str = PREFERENCE_DEFAULT, user_threads: Optional[int] = None,
                   user_batch: Optional[int] = None, ram_budget_override: Optional[int] = None) -> ExecutionPlan:
    """Admit fixed buffers plus concurrent workers without changing geometry."""
    if workload.parallel_layer not in ("outer", "native"):
        raise ValueError("parallel_layer must be 'outer' or 'native'")
    try:
        requires_estimate = get_fusion(workload.algorithm).neural
    except ValueError:
        requires_estimate = False
    if requires_estimate and (workload.fixed_bytes is None or workload.per_worker_bytes is None):
        raise ResourceLimitError("AI requires an explicit working-set estimate")
    snapshot = snapshot or probe_resources()
    capacity = cpu_capacity(snapshot, preference)
    ceiling = min(capacity, int(user_threads)) if user_threads is not None and user_threads > 0 else capacity
    fixed, per_worker = estimate_working_set(workload)
    ram = require_memory(fixed + per_worker, snapshot, ram_budget_override,
                         context={'estimator': 'fusion_plan', 'method': workload.algorithm,
                                  'frames': workload.frames})
    tasks = (workload.outer_tasks if workload.outer_tasks is not None
             else (ceiling if workload.block_size else max(1, workload.frames)))
    workers = 1 if workload.parallel_layer == "native" else min(ceiling, max(1, int(tasks)))
    if user_batch is not None and user_batch > 0:
        workers = min(workers, int(user_batch))
    reasons = []
    if per_worker and (by_memory := (ram - fixed) // per_worker) < workers:
        workers = by_memory
        reasons.append(f"memory: {workers} worker(s) fit after fixed buffers")
    has_vram = torch_backend.has_device_memory(snapshot.device_kind)
    vram = vram_budget(snapshot) if has_vram else 0
    gpu_fixed, gpu_worker = workload.fixed_vram_bytes, workload.per_worker_vram_bytes
    if gpu_fixed < 0 or gpu_worker < 0:
        raise ValueError("VRAM estimates must be nonnegative")
    if has_vram:
        if gpu_fixed + gpu_worker <= 0:
            raise ResourceLimitError(f"{snapshot.device_kind} requires an explicit working-set estimate")
        if not fits_in_budget(gpu_fixed + gpu_worker, vram):
            raise ResourceLimitError("Insufficient or unknown available GPU memory")
        workers = 1
    plan = ExecutionPlan(workers=workers, native_threads=ceiling if workers == 1 else 1, max_in_flight=workers,
                         ram_budget=ram, vram_budget=vram, device_kind=snapshot.device_kind, reasons=tuple(reasons))
    log_debug('execution_plan', algorithm=workload.algorithm, frames=workload.frames,
              shape=(workload.height, workload.width, workload.channels), block_size=workload.block_size,
              layer=workload.parallel_layer, tasks=tasks, fixed_bytes=fixed, per_worker_bytes=per_worker,
              available_ram=snapshot.available_ram, ram_budget=ram, vram_budget=vram, preference=preference,
              user_threads=user_threads, cpu_capacity=capacity, workers=plan.workers,
              native_threads=plan.native_threads, device=plan.device_kind, reasons=plan.reasons)
    return plan

def neural_tile_bytes(frames, height, width, channels, block, kind, estimate_inference,
                      source_bytes=0, *, output_bytes=None, streamed_crops=False, estimate_device=None):
    """Host and device working sets for one complete-stack spatial tile."""
    from fusion_methods.neural_runtime import native_startup_bytes
    tile_pixels = (((block + 63) // 64) * 64) ** 2
    if output_bytes is None:
        output_bytes = height * width * ((channels + 1) * 4 + channels * 4)
    crops = block * block * channels * (12 if streamed_crops else frames * 8)
    staging = frames * tile_pixels * 4 * (6 if streamed_crops else 2 * channels + 3)
    reduction = tile_pixels * (channels * 4 * 3 + 8)
    inference = estimate_inference(frames, block, block, kind)
    device = estimate_device(frames, block, block, kind) if estimate_device is not None else inference + staging + reduction
    return output_bytes + source_bytes + crops + inference + staging + reduction + native_startup_bytes(kind), device

def plan_neural_tiles(
    frames: int, height: int, width: int, channels: int, block_size: int, device_kind: str,
    estimate_inference, *, directory: bool = False, itemsize: int = 1,
    source_resolution_bytes: int = 0, source_cache_bytes: int = 0, output_bytes: Optional[int] = None,
    resident_output_bytes: int = 0, streamed_crops: bool = False, estimate_device=None,
    snapshot: Optional[ResourceSnapshot] = None, preference: str = PREFERENCE_DEFAULT,
    user_threads: Optional[int] = None,
):
    """Choose the largest viable accelerator tile, breaking ties by device order."""
    if min(source_resolution_bytes, source_cache_bytes, resident_output_bytes) < 0:
        raise ValueError('Source workspace and resident output sizes must be nonnegative')
    if output_bytes is not None and output_bytes < 0:
        raise ValueError('Output workspace size must be nonnegative')
    from fusion_methods.neural_common import ATTENTION_PAD_ALIGN
    from fusion_methods.neural_runtime import UNIFIED_MEMORY_KINDS, VRAM_GATED_KINDS, candidate_devices

    live, snapshot = snapshot is None, snapshot or probe_resources(device_kind)
    maximum = max(1, min(int(block_size), height, width))
    source_bytes = source_cache_bytes + source_resolution_bytes
    if not source_resolution_bytes and directory:
        source_bytes += height * width * channels * max(4, itemsize) * 2
    ceiling = ram_ceiling(snapshot)
    if _ACTIVE_PROCESS_BUDGET is not None:
        ceiling = min(ceiling, max(0, _ACTIVE_PROCESS_BUDGET.maximum_ram - resident_output_bytes))
    if not snapshot.ram_known:
        require_memory(0, snapshot)
    requested, native_cuda = str(device_kind).upper(), ('TENSORRT', 'TORCH_CUDA')
    best: Optional[tuple[int, str, int, int, int]] = None
    requested_failure: Optional[str] = None
    required = 0
    for kind in candidate_devices(requested, probe_ort=live):
        if kind == 'CPU' and best is not None:
            break
        dedicated = kind in VRAM_GATED_KINDS
        if dedicated:
            same = kind == requested or (kind in native_cuda and requested in native_cuda)
            dev_snap = probe_resources(kind) if live and not same else snapshot
            if dev_snap.device_kind.upper() != (requested if same else kind) or not dev_snap.vram_known:
                if kind == requested:
                    requested_failure = 'free GPU memory could not be read'
                log_debug('neural_tile_device_skipped', device=kind, probed_device=dev_snap.device_kind,
                          free_vram_bytes=dev_snap.free_vram, total_vram_bytes=dev_snap.total_vram)
                continue
            device_budget = vram_budget(dev_snap)
        elif kind == 'CPU' or kind in UNIFIED_MEMORY_KINDS:
            device_budget = 0
        else:
            continue
        first, last, block = (1 if best is None else best[0] // ATTENTION_PAD_ALIGN + 1), (maximum - 1) // ATTENTION_PAD_ALIGN, maximum
        while True:
            required, device_required = neural_tile_bytes(
                frames, height, width, channels, block, kind, estimate_inference,
                source_bytes, output_bytes=output_bytes, streamed_crops=streamed_crops, estimate_device=estimate_device)
            device_fits = not dedicated or fits_in_budget(device_required, device_budget)
            ram_fits = ceiling > 0 and required <= ceiling
            if ram_fits and device_fits:
                best = block, kind, required, device_required if dedicated else 0, device_budget
                if block == maximum:
                    break
                first = block // ATTENTION_PAD_ALIGN + 1
            else:
                if kind == requested:
                    limits = ([f'RAM needs {memory.mb(required):.0f} MiB, {memory.mb(ceiling):.0f} MiB usable'] if not ram_fits else [])
                    if not device_fits:
                        limits.append(f'VRAM needs {memory.mb(device_required):.0f} MiB, {memory.mb(device_budget):.0f} MiB usable')
                    requested_failure = f'{block}px tile: ' + ', '.join(limits)
                log_debug('neural_tile_rejected', block=block, device=kind, required_bytes=required,
                          ram_ceiling=ceiling, ram_fits=ram_fits, required_vram_bytes=device_required if dedicated else 0,
                          vram_budget=device_budget, vram_fits=device_fits)
                if block != maximum:
                    last = block // ATTENTION_PAD_ALIGN - 1
            if first > last:
                break
            block = ((first + last) // 2) * ATTENTION_PAD_ALIGN
        if best is not None and best[0] == maximum:
            break
    if best is not None:
        block, kind, required, device_required, device_budget = best
        capacity = cpu_capacity(snapshot, preference)
        threads = min(capacity, int(user_threads)) if user_threads is not None and user_threads > 0 else capacity
        fallback = None if kind == requested else f'{requested}: {requested_failure or "backend unavailable"}'
        log_debug('neural_tile_plan', frames=frames, shape=(height, width, channels),
                  block_requested=int(block_size), block_after_image_clamp=maximum, block=block, device=kind,
                  requested_device=requested, fallback=fallback, required_bytes=required,
                  required_vram_bytes=device_required, ram_ceiling=ceiling, available_ram=snapshot.available_ram,
                  resident_output_bytes=resident_output_bytes, preference=preference, user_threads=user_threads,
                  cpu_capacity=capacity, native_threads=max(1, threads))
        return block, ExecutionPlan(
            workers=1, native_threads=max(1, threads), max_in_flight=1, ram_budget=ceiling,
            vram_budget=device_budget, device_kind=kind, required_ram=required,
            required_vram=device_required, device_fallback=fallback, reasons=(f'neural tile {block}px, {kind}',))
    raise ResourceLimitError(_format_memory_limit_error(required, snapshot, ceiling),
                             admission=_memory_rejection_details(required, snapshot, ceiling))

def fits_in_budget(required_bytes: int, budget: int) -> bool:
    """True when a stage's minimum working set can be allocated at all."""
    return required_bytes >= 0 and (required_bytes == 0 or (budget > 0 and required_bytes <= budget))

_HEAVY_JOB_LOCK = threading.RLock()
_HEAVY_JOB_WAIT_LOCK = threading.Lock()
_HEAVY_JOB_FOREGROUND_WAITERS = 0
_LEASE_LOCK = threading.Lock()
_LEASE_DEPTH = 0
_LEASE_HANDLE = None
_LEASE_PATH: Optional[str] = None
_WINDOWS_LEASE_OFFSET = 0x7FFFFFF0

def _lease_dir():
    from utils.app_paths import user_data_dir
    return user_data_dir() / "active-jobs"

def _try_lock_lease(handle) -> bool:
    try:
        if sys.platform == "win32":
            import msvcrt
            handle.seek(_WINDOWS_LEASE_OFFSET)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False

def _unlock_close_lease(handle) -> None:
    if handle is None:
        return
    try:
        if sys.platform == "win32":
            import msvcrt
            handle.seek(_WINDOWS_LEASE_OFFSET)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    except (OSError, ValueError):
        pass
    try:
        handle.close()
    except OSError:
        pass

def _acquire_cross_process_lease() -> None:
    global _LEASE_DEPTH, _LEASE_HANDLE, _LEASE_PATH
    with _LEASE_LOCK:
        _LEASE_DEPTH += 1
        if _LEASE_DEPTH > 1:
            return
        try:
            directory = _lease_dir()
            directory.mkdir(parents=True, exist_ok=True)
            path = str(directory / f"{os.getpid()}.lease")
            handle = open(path, "a+b")
            if _try_lock_lease(handle):
                _LEASE_HANDLE, _LEASE_PATH = handle, path
            else:
                handle.close()
        except OSError:
            pass

def _release_cross_process_lease(*, force: bool = False) -> None:
    global _LEASE_DEPTH, _LEASE_HANDLE, _LEASE_PATH
    with _LEASE_LOCK:
        if not force:
            _LEASE_DEPTH = max(0, _LEASE_DEPTH - 1)
            if _LEASE_DEPTH > 0:
                return
        else:
            _LEASE_DEPTH = 0
        handle, path = _LEASE_HANDLE, _LEASE_PATH
        _LEASE_HANDLE = _LEASE_PATH = None
    _unlock_close_lease(handle)
    if path:
        try:
            os.remove(path)
        except OSError:
            pass

atexit.register(_release_cross_process_lease, force=True)

def active_process_heavy_jobs() -> int:
    """Count distinct live OpenFocus processes currently holding a heavy-job lease."""
    try:
        directory = _lease_dir()
        if not directory.is_dir():
            return 1 if _LEASE_DEPTH > 0 else 0
        own = os.path.normcase(os.path.abspath(_LEASE_PATH)) if _LEASE_PATH else None
        live = 0
        with os.scandir(directory) as entries:
            for entry in entries:
                if not entry.is_file() or not entry.name.endswith(".lease"):
                    continue
                abspath = os.path.abspath(entry.path)
                if own is not None and os.path.normcase(abspath) == own:
                    live += 1
                    continue
                try:
                    h = open(abspath, "r+b")
                except OSError:
                    live += 1
                    continue
                if _try_lock_lease(h):
                    _unlock_close_lease(h)
                    try:
                        os.remove(abspath)
                    except OSError:
                        pass
                else:
                    h.close()
                    live += 1
        return live
    except OSError:
        return 1 if _LEASE_DEPTH > 0 else 0

def _effective_peer_divisor() -> int:
    if _LEASE_DEPTH <= 0:
        return 1
    return max(1, active_process_heavy_jobs())


def heavy_job_waiting() -> bool:
    """True while a foreground heavy job is waiting to acquire the global lock."""
    return _HEAVY_JOB_FOREGROUND_WAITERS > 0


@contextmanager
def heavy_job(should_cancel=None, *, preempt_background: bool = True, acquire_lease: bool = True):
    """Serialize heavy job lifetimes, allowing same-thread nested stages."""
    global _HEAVY_JOB_FOREGROUND_WAITERS

    def check_cancel():
        if should_cancel is not None and should_cancel():
            from core.registration import RegistrationCancelled
            raise RegistrationCancelled()

    if preempt_background:
        cancel_prewarm = getattr(sys.modules.get('core.render_process'), 'cancel_prewarm', None)
        if callable(cancel_prewarm):
            cancel_prewarm()
    check_cancel()
    waited = 0
    if not _HEAVY_JOB_LOCK.acquire(blocking=False):
        if preempt_background:
            with _HEAVY_JOB_WAIT_LOCK:
                _HEAVY_JOB_FOREGROUND_WAITERS += 1
        try:
            while True:
                if _HEAVY_JOB_LOCK.acquire(timeout=0.05):
                    break
                waited += 1
                check_cancel()
        finally:
            if preempt_background:
                with _HEAVY_JOB_WAIT_LOCK:
                    _HEAVY_JOB_FOREGROUND_WAITERS -= 1
    if acquire_lease:
        _acquire_cross_process_lease()
    try:
        if waited:
            log_debug('heavy_job.waited', waited_ms=waited * 50)
        check_cancel()
        yield
    finally:
        if acquire_lease:
            _release_cross_process_lease()
        _HEAVY_JOB_LOCK.release()
