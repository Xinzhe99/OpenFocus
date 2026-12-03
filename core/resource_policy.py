"""One execution plan for every heavy pipeline stage.

The fusion orchestrator, the tile workers, the AI adapter and the alignment
passes each used to decide their own concurrency and memory limits, from
different numbers (a 45% free-RAM share here, a hard-coded 80 "image units"
there, an assumed core count from ``logical // 2``). Those decisions could
disagree: the planner shrank a tile while the per-tile call started its own
thread pool, or the neural path accepted a batch the conv buffers could not
hold.

This module is the single place that turns a *resource snapshot* and a
*workload* into an immutable *execution plan*: how many outer workers, how
many native threads each may use, how many results may be in flight, and how
much RAM/VRAM the stage may allocate on top of what is already resident.

Deliberately boring: plain dataclasses, no plugin registry, no per-algorithm
policy classes. Ratios here are conservative starting points to be calibrated
by the soak harness, not measured constants.
"""
import math
import sys
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import Any, Optional

import numpy as np

from constants import FRAME_RAM_BUDGET_BYTES
_DEFAULT_FRAME_RAM_BUDGET_BYTES = FRAME_RAM_BUDGET_BYTES
from utils import memory
from utils.logging_setup import debug_enabled, log_action, log_debug
from utils.platform_utils import cpu_limits
from core.algorithms import get_fusion
from core import torch_backend

# Share of currently-available physical memory one stage may plan to allocate.
BUDGET_RATIO = 0.45
# Never plan to leave the machine with less than this for the desktop.
RESERVE_BYTES = 1024 ** 3
# The proportional reserve (15% of total RAM) is capped so large machines do
# not set aside ~10 GB for the desktop and starve every stage.
RESERVE_RATIO = 0.15
RESERVE_CAP_BYTES = 4 * 1024 ** 3

# GPU reserves: the allocator keeps freed blocks, so free VRAM is what matters.
VRAM_RESERVE_RATIO = 0.15
VRAM_RESERVE_BYTES = 512 * 1024 ** 2
VRAM_BUDGET_RATIO = 0.70

PREFERENCE_BALANCED = "balanced"
PREFERENCE_RESPONSIVE = "responsive"
PREFERENCE_MAXIMUM = "maximum"
PREFERENCES = (PREFERENCE_BALANCED, PREFERENCE_RESPONSIVE, PREFERENCE_MAXIMUM)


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


def raw_decode_bytes(sensor_width, sensor_height, output_nbytes=0, encoded_bytes=0,
                     *, cfa=False, linear_direct=False):
    """Conservative RAW decode workspace plus output and encoded input.

    - ``linear_direct=True``: direct TIFF LinearRaw read without LibRaw sensor
      buffers (at most ~2x output plus encoded container headroom).
    - ``cfa=True``: 1-channel CFA sensor (2 B/px raw samples + 8 B/px 4-ch
      LibRaw work buffer = 10 B/px) plus output and encoded input.
    - Default (``cfa=False, linear_direct=False``): up to 16 B/px LibRaw
      workspace for multi-channel stacked/unknown sensors plus output & input.
    """
    if linear_direct:
        return int(output_nbytes) * 2 + int(encoded_bytes)
    per_sensor_px = 10 if cfa else 16
    return (int(sensor_width) * int(sensor_height) * per_sensor_px
            + int(output_nbytes) + int(encoded_bytes))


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
    # Windows-reported commit headroom; None means unavailable, zero exhausted.
    commit_headroom: Optional[int] = None
    # The immediate job's per-process limit applies only to this process.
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
    # Newly allocated bytes only: resident inputs belong to the snapshot.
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
        return (f"workers={self.workers}, threads={self.native_threads}, "
                f"in-flight={self.max_in_flight}, "
                f"ram={memory.mb(self.ram_budget):.0f}MB, "
                f"vram={memory.mb(self.vram_budget):.0f}MB, "
                f"device={self.device_kind}")


@dataclass(frozen=True)
class ProcessBudget:
    """Envelope for one isolated child job, frozen when the job is admitted.

    Values are newly allocated bytes, like the snapshot budgets they come
    from. Zero means unknown or exhausted, never unlimited. ``frame_ram`` is
    the slice of the job-wide managed frame RAM this process may hold, so a
    child never re-grants the part its parent is still using.
    """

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
        create.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p))
        create.restype = ctypes.c_int32
        iid = _dxgi_guid('770aae78-f26f-4dba-a829-253c83d1b387')
        if create(ctypes.byref(iid), ctypes.byref(factory)) < 0 or not factory.value:
            raise OSError('CreateDXGIFactory1 failed')
        yield factory
    finally:
        if factory.value:
            _dxgi_method(factory, 2, ctypes.c_uint32)(factory)


def _dxgi_local_budget(adapter):
    import ctypes

    class VideoMemoryInfo(ctypes.Structure):
        _fields_ = [(name, ctypes.c_uint64) for name in
                    ('budget', 'usage', 'available_reservation', 'reservation')]

    adapter3 = ctypes.c_void_p()
    try:
        query_interface = _dxgi_method(adapter, 0, ctypes.c_int32, ctypes.c_void_p,
                                       ctypes.POINTER(ctypes.c_void_p))
        iid = _dxgi_guid('645967a4-1392-4310-a798-8053ce3e93fd')
        if query_interface(adapter, ctypes.byref(iid), ctypes.byref(adapter3)) < 0 or not adapter3.value:
            return None
        query_memory = _dxgi_method(adapter3, 14, ctypes.c_int32, ctypes.c_uint32,
                                    ctypes.c_int32, ctypes.POINTER(VideoMemoryInfo))
        info = VideoMemoryInfo()
        # Node 0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL.
        if query_memory(adapter3, 0, 0, ctypes.byref(info)) < 0 or not info.budget:
            return None
        return max(0, info.budget - info.usage), info.budget
    finally:
        if adapter3.value:
            _dxgi_method(adapter3, 2, ctypes.c_uint32)(adapter3)


def _dxgi_adapter_budgets(vendor):
    """Return (LUID, name, dedicated bytes, optional LOCAL budget) per hardware adapter."""
    import ctypes
    from itertools import count

    class AdapterDesc1(ctypes.Structure):
        _fields_ = [('name', ctypes.c_wchar * 128), ('vendor', ctypes.c_uint32),
                    ('device', ctypes.c_uint32), ('subsystem', ctypes.c_uint32),
                    ('revision', ctypes.c_uint32), ('dedicated', ctypes.c_size_t),
                    ('system', ctypes.c_size_t), ('shared', ctypes.c_size_t),
                    ('luid', ctypes.c_uint32 * 2), ('flags', ctypes.c_uint32)]

    adapters = []
    with _dxgi_factory() as factory:
        enumerate_adapter = _dxgi_method(factory, 12, ctypes.c_int32, ctypes.c_uint32,
                                         ctypes.POINTER(ctypes.c_void_p))
        for index in count():
            adapter = ctypes.c_void_p()
            hr = enumerate_adapter(factory, index, ctypes.byref(adapter))
            if hr == ctypes.c_int32(0x887A0002).value:  # DXGI_ERROR_NOT_FOUND
                break
            if hr < 0 or not adapter.value:
                raise OSError('EnumAdapters1 failed')
            try:
                desc = AdapterDesc1()
                get_desc = _dxgi_method(adapter, 10, ctypes.c_int32, ctypes.POINTER(AdapterDesc1))
                if get_desc(adapter, ctypes.byref(desc)) < 0:
                    raise OSError('GetDesc1 failed')
                if desc.vendor == vendor and desc.vendor != 0x1414 and not (desc.flags & 2):
                    adapters.append((tuple(desc.luid), desc.name, desc.dedicated,
                                     _dxgi_local_budget(adapter)))
            finally:
                _dxgi_method(adapter, 2, ctypes.c_uint32)(adapter)
    return adapters


def directml_adapters():
    """Enumerate hardware DXGI adapters, preferring discrete GPU memory."""
    if sys.platform != 'win32':
        return []
    import ctypes

    class AdapterDesc(ctypes.Structure):
        _fields_ = [('name', ctypes.c_wchar * 128), ('vendor', ctypes.c_uint32),
                    ('device', ctypes.c_uint32), ('subsystem', ctypes.c_uint32),
                    ('revision', ctypes.c_uint32), ('dedicated', ctypes.c_size_t),
                    ('system', ctypes.c_size_t), ('shared', ctypes.c_size_t),
                    ('luid', ctypes.c_uint32 * 2)]

    found = []
    try:
        with _dxgi_factory() as factory:
            enum = _dxgi_method(factory, 7, ctypes.c_int32, ctypes.c_uint32,
                                ctypes.POINTER(ctypes.c_void_p))
            for index in range(64):
                adapter = ctypes.c_void_p()
                if enum(factory, index, ctypes.byref(adapter)) < 0 or not adapter.value:
                    break
                try:
                    desc = AdapterDesc()
                    get_desc = _dxgi_method(adapter, 8, ctypes.c_int32, ctypes.POINTER(AdapterDesc))
                    if get_desc(adapter, ctypes.byref(desc)) >= 0 and desc.vendor != 0x1414:
                        found.append((index, desc.name, int(desc.vendor), int(desc.dedicated)))
                finally:
                    _dxgi_method(adapter, 2, ctypes.c_uint32)(adapter)
    except (OSError, AttributeError, ValueError):
        return []
    return sorted(found, key=lambda item: (item[3] > 512 * 1024 ** 2,
                                          item[2] in (0x10de, 0x1002, 0x8086),
                                          item[3], -item[0]), reverse=True)


def _directml_memory() -> tuple:
    """Free and total LOCAL budget for the selected ORT DirectML adapter.

    DXGI's budget and usage are process-specific and change over time. LOCAL
    also describes the GPU-accessible pool on unified-memory adapters; host
    admission remains necessary in both cases. Failure is an unknown budget.
    """
    if sys.platform != 'win32':
        return 0, 0
    import ctypes
    try:
        with _dxgi_factory() as factory:
            adapter = ctypes.c_void_p()
            enumerate_adapter = _dxgi_method(factory, 7, ctypes.c_int32, ctypes.c_uint32,
                                             ctypes.POINTER(ctypes.c_void_p))
            try:
                if (enumerate_adapter(factory, _DIRECTML_ADAPTER_INDEX, ctypes.byref(adapter)) < 0
                        or not adapter.value):
                    return 0, 0
                return _dxgi_local_budget(adapter) or (0, 0)
            finally:
                if adapter.value:
                    _dxgi_method(adapter, 2, ctypes.c_uint32)(adapter)
    except (OSError, AttributeError, ValueError):
        return 0, 0


def _gpu_memory(kind: str) -> tuple:
    """Return free and total bytes without importing a full ML framework."""
    if kind in ('TENSORRT', 'TORCH_CUDA'):
        # Native engines run on CUDA ordinal zero independent of host frameworks.
        kind = 'CUDA'
    else:
        reading = torch_backend.device_memory(kind)
        if reading is not None:
            return reading
    if kind not in ('CUDA', 'ROCM'):
        return 0, 0
    import ctypes

    free, total = ctypes.c_size_t(), ctypes.c_size_t()
    try:
        if kind == 'ROCM':
            library = ctypes.CDLL('amdhip64.dll' if sys.platform == 'win32' else 'libamdhip64.so')
            previous = ctypes.c_int()
            if library.hipInit(0) or library.hipGetDevice(ctypes.byref(previous)):
                return 0, 0
            if library.hipSetDevice(0):
                return 0, 0
            try:
                if library.hipMemGetInfo(ctypes.byref(free), ctypes.byref(total)):
                    return 0, 0
            finally:
                library.hipSetDevice(previous.value)
        else:
            library = ctypes.CDLL('nvcuda.dll' if sys.platform == 'win32' else 'libcuda.so.1')
            device, context = ctypes.c_int(), ctypes.c_void_p()
            if library.cuInit(0) or library.cuDeviceGet(ctypes.byref(device), 0):
                return 0, 0
            retain = library.cuDevicePrimaryCtxRetain
            retain.argtypes = (ctypes.POINTER(ctypes.c_void_p), ctypes.c_int)
            if retain(ctypes.byref(context), device.value):
                return 0, 0
            try:
                push = library.cuCtxPushCurrent_v2
                push.argtypes = (ctypes.c_void_p,)
                if push(context):
                    return 0, 0
                try:
                    if library.cuMemGetInfo_v2(ctypes.byref(free), ctypes.byref(total)):
                        return 0, 0
                finally:
                    popped = ctypes.c_void_p()
                    library.cuCtxPopCurrent_v2(ctypes.byref(popped))
            finally:
                library.cuDevicePrimaryCtxRelease_v2(device.value)
        return int(free.value), int(total.value)
    except (OSError, AttributeError, ValueError):
        return 0, 0


def probe_memory() -> ResourceSnapshot:
    """Read current physical and commit memory without CPU or GPU queries."""
    available, total, commit_headroom, process_commit_headroom = memory.admission_memory_bytes()
    return ResourceSnapshot(
        available_ram=int(available or 0),
        total_ram=int(total or 0),
        process_rss=int(memory.process_rss_bytes() or 0),
        commit_headroom=commit_headroom,
        process_commit_headroom=process_commit_headroom,
    )


def probe_resources(device_kind: Optional[str] = None) -> ResourceSnapshot:
    """Read the machine once. Every field may be zero when unknowable."""
    cores, logical, limit, topology_known = cpu_limits()

    ram = probe_memory()
    kind = str(device_kind or "CPU").upper()
    free_vram = total_vram = 0
    if kind == 'DIRECTML':
        free_vram, total_vram = _directml_memory()
    elif kind in ('CUDA', 'ROCM', 'XPU', 'OPENVINO', 'TENSORRT', 'TORCH_CUDA'):
        free_vram, total_vram = _gpu_memory(kind)
    return replace(
        ram,
        physical_cores=max(1, int(cores)),
        logical_cpus=max(1, int(logical)),
        free_vram=free_vram,
        total_vram=total_vram,
        device_kind=kind,
        cpu_limit=limit,
        physical_cores_known=topology_known,
    )


def ram_budget(snapshot: ResourceSnapshot) -> int:
    """Bytes a stage may allocate *on top of* what is already resident.

    The source stack is already counted in ``available_ram``'s complement, so
    it is not subtracted a second time here; what this bounds is the new
    allocation the stage is about to make. An active process budget can only
    lower this share, never raise it.
    """
    return _apply_comfortable(_detected_ram_budget(snapshot))


def _detected_ram_budget(snapshot: ResourceSnapshot) -> int:
    """Comfortable share the machine offers, before any child-job envelope."""
    if not snapshot.ram_known:
        return 0
    available = snapshot.available_ram
    for headroom in (snapshot.commit_headroom, snapshot.process_commit_headroom):
        if headroom is not None:
            available = min(available, max(0, headroom))
    return max(0, int(min(BUDGET_RATIO * available,
                          _detected_ram_ceiling(snapshot))))


def vram_budget(snapshot: ResourceSnapshot) -> int:
    """Bytes of new VRAM allocation allowed, or 0 when there is no VRAM."""
    if not snapshot.vram_known:
        return 0
    reserve = max(VRAM_RESERVE_BYTES,
                  int(VRAM_RESERVE_RATIO * snapshot.total_vram))
    headroom = snapshot.free_vram - reserve
    return max(0, int(min(VRAM_BUDGET_RATIO * snapshot.free_vram, headroom)))


def cpu_capacity(snapshot: ResourceSnapshot, preference: str) -> int:
    """Usable capacity, retaining at least one spare core in balanced mode."""
    cores = min(max(1, snapshot.physical_cores), max(1, snapshot.logical_cpus))
    if snapshot.cpu_limit > 0:
        cores = min(cores, max(1, math.floor(snapshot.cpu_limit)))
    if preference == PREFERENCE_MAXIMUM:
        return cores
    if preference == PREFERENCE_RESPONSIVE:
        return max(1, math.floor(cores * 0.5))
    return max(1, min(cores - 1, math.floor(cores * 0.8)))


def native_thread_ceiling(preference=PREFERENCE_BALANCED, user_threads=0):
    """CPU allowance for a serial owner independent of outer task count."""
    capacity = cpu_capacity(probe_resources(), preference)
    return min(capacity, int(user_threads)) if user_threads and int(user_threads) > 0 else capacity


def cpu_facts(preference: str = PREFERENCE_BALANCED) -> dict:
    """CPU topology and what automatic threads resolve to, for diagnostics."""
    snapshot = probe_resources()
    return {'physical_cores': snapshot.physical_cores, 'logical_cpus': snapshot.logical_cpus,
            'cpu_limit': snapshot.cpu_limit,
            'physical_cores_known': snapshot.physical_cores_known,
            'automatic_threads': {name: cpu_capacity(snapshot, name) for name in PREFERENCES},
            'resource_preference': preference}


def log_render_resources(phase: str, preference: str = PREFERENCE_BALANCED) -> None:
    """Record process memory around a render, and the CPU facts at its start.

    Detailed logging only, and never a reason for a render to fail.
    """
    if not debug_enabled():
        return
    try:
        log_debug('render_resources', phase=phase, rss_bytes=memory.process_rss_bytes(),
                  peak_rss_bytes=memory.peak_rss_bytes(),
                  available_ram_bytes=memory.available_memory_bytes(),
                  total_ram_bytes=memory.total_memory_bytes(),
                  **(cpu_facts(preference) if phase == 'start' else {}))
    except Exception:
        log_debug('render_resources', phase=phase, unavailable=True)


class ResourceLimitError(MemoryError):
    """The minimum working set cannot safely be admitted."""

    def __init__(self, *args, admission=None):
        super().__init__(*args)
        self.admission = admission


# One isolated child job owns its process, so every producer thread reads the
# same envelope from here instead of carrying a per-thread copy.
_ACTIVE_PROCESS_BUDGET: Optional[ProcessBudget] = None


def _active_process_budget() -> Optional[ProcessBudget]:
    """Envelope currently in force, if this process is a child job.

    A single reference to an immutable object, so a producer thread observes
    either the previous or the new envelope, never a partly applied one.
    """
    return _ACTIVE_PROCESS_BUDGET


def _apply_comfortable(limit: int) -> int:
    active = _active_process_budget()
    if active is None:
        return limit
    return min(limit, max(0, int(active.comfortable_ram)))


def _apply_maximum(limit: int) -> int:
    active = _active_process_budget()
    if active is None:
        return limit
    return min(limit, max(0, int(active.maximum_ram)))


def ram_ceiling(snapshot: ResourceSnapshot) -> int:
    """Most new RAM one stage may take: everything above the desktop reserve.

    ``ram_budget`` is the comfortable share used to size concurrency; this is
    the hard limit for admitting a single minimum working set that does not
    fit in that share. An active process budget can only lower it.
    """
    return _apply_maximum(_detected_ram_ceiling(snapshot))


def _desktop_reserve(snapshot: ResourceSnapshot) -> int:
    """Physical RAM kept for the operating system and desktop."""
    if not snapshot.ram_known:
        return 0
    return max(RESERVE_BYTES,
               min(int(RESERVE_RATIO * snapshot.total_ram), RESERVE_CAP_BYTES))


def _detected_ram_ceiling(snapshot: ResourceSnapshot) -> int:
    """Reserve-protected headroom the machine offers, before any envelope."""
    if not snapshot.ram_known:
        return 0
    reserve = _desktop_reserve(snapshot)
    ceiling = max(0, int(snapshot.available_ram - reserve))
    for headroom in (snapshot.commit_headroom, snapshot.process_commit_headroom):
        if headroom is not None:
            ceiling = min(ceiling, max(0, headroom))
    return ceiling


_MEMORY_LIMIT_FALLBACKS = {
    'memory_limit_unknown': (
        "Available physical memory could not be determined, so OpenFocus could not "
        "verify whether enough memory is free. Check system memory availability or "
        "restart OpenFocus and retry."
    ),
    'memory_limit_desktop_reserve_zero': (
        "Insufficient memory: need {required} of new allocations, and OpenFocus can "
        "allocate 0 MB right now. The operating system reports {available} of available "
        "physical RAM, which is below the {reserve} OpenFocus reserves to keep the "
        "system responsive. Close other applications or large stacks to free physical "
        "RAM, then retry."
    ),
    'memory_limit_physical': (
        "Insufficient memory: need {required} of new allocations, but OpenFocus can "
        "allocate at most {ceiling} (the operating system reports {available} of "
        "available physical RAM, and OpenFocus reserves {reserve} for the system). "
        "Close other applications or large stacks to free physical RAM, then retry."
    ),
    'memory_limit_commit': (
        "Insufficient memory: need {required} of new allocations, but the operating "
        "system's commit limit (RAM and page file) allows at most {ceiling} (even "
        "though {available} of physical RAM is reported available). Close other "
        "applications or increase the system page file / virtual memory limit, then "
        "retry."
    ),
    'memory_limit_process_commit': (
        "Insufficient memory: need {required} of new allocations, but this process's "
        "OS memory limit allows at most {ceiling} (the operating system reports "
        "{available} of available physical RAM). Close other open stacks or restart "
        "OpenFocus and retry."
    ),
    'memory_limit_budget_cap': (
        "Insufficient memory: need {required} of new allocations, but the active "
        "memory limit allows at most {ceiling}. Close other large stacks or retry "
        "with a lower image scale or smaller tile size."
    ),
}


def _format_memory_amount(value_bytes: int) -> str:
    """Human-readable memory quantity consistent with OpenFocus's MB/GB units."""
    value = max(0, int(value_bytes))
    if value == 0:
        return "0 MB"
    if value >= 1024 ** 3:
        return f"{value / (1024 ** 3):.2f} GB"
    if value >= 1024 ** 2:
        return f"{memory.mb(value):.0f} MB"
    return "< 1 MB"


def _memory_limit_template(key: str) -> str:
    try:
        from locales import trans
        text = trans.t(key)
        if isinstance(text, str) and text and text != key:
            return text
    except (ImportError, AttributeError, RuntimeError):
        log_debug('memory_limit_translation_unavailable', key=key)
    return _MEMORY_LIMIT_FALLBACKS[key]


def _format_memory_limit_error(required_bytes: int, snapshot: ResourceSnapshot,
                               ceiling: int) -> str:
    """Build a localized, cause-specific explanation for a rejected RAM admission."""
    if not snapshot.ram_known:
        return _memory_limit_template('memory_limit_unknown')

    reserve = _desktop_reserve(snapshot)
    physical_ceiling = max(0, int(snapshot.available_ram - reserve))
    system_commit = (max(0, int(snapshot.commit_headroom))
                     if snapshot.commit_headroom is not None else None)
    process_commit = (max(0, int(snapshot.process_commit_headroom))
                      if snapshot.process_commit_headroom is not None else None)
    commit_limits = [v for v in (system_commit, process_commit) if v is not None]
    commit_ceiling = min(commit_limits) if commit_limits else None
    detected_ceiling = (min(physical_ceiling, commit_ceiling)
                        if commit_ceiling is not None else physical_ceiling)
    effective_ceiling = max(0, int(ceiling))

    fields = {
        'required': _format_memory_amount(required_bytes),
        'ceiling': _format_memory_amount(effective_ceiling),
        'available': _format_memory_amount(snapshot.available_ram),
        'reserve': _format_memory_amount(reserve),
    }

    if effective_ceiling < detected_ceiling:
        key = 'memory_limit_budget_cap'
    elif (process_commit is not None
          and effective_ceiling == process_commit
          and process_commit < physical_ceiling
          and (system_commit is None or process_commit < system_commit)):
        key = 'memory_limit_process_commit'
    elif (commit_ceiling is not None
          and effective_ceiling == commit_ceiling
          and commit_ceiling < physical_ceiling):
        key = 'memory_limit_commit'
    elif physical_ceiling == 0:
        key = 'memory_limit_desktop_reserve_zero'
    else:
        key = 'memory_limit_physical'

    template = _memory_limit_template(key)
    try:
        return template.format(**fields)
    except (KeyError, ValueError, IndexError):
        return _MEMORY_LIMIT_FALLBACKS[key].format(**fields)


_ADMISSION_BYTES_LIMIT = 10**15
_ADMISSION_BYTE_FIELDS = frozenset((
    'required_bytes', 'available_ram_bytes', 'total_ram_bytes', 'available_commit_bytes',
    'process_commit_headroom_bytes', 'ram_ceiling'))


def _memory_rejection_details(required_bytes, snapshot, ceiling):
    # Diagnostics must never affect the admission decision.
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
        details.update({key: min(int(value), _ADMISSION_BYTES_LIMIT)
                        for key, value in values.items() if value >= 0})
    except Exception:
        return None
    try:
        log_action('resource_admission', **details)
    except Exception:
        pass
    return details


def require_memory(required_bytes: int, snapshot: Optional[ResourceSnapshot] = None,
                   user_limit: Optional[int] = None) -> int:
    """Admit a known new allocation; return the RAM budget the stage may use.

    Within the comfortable share the whole share is returned, so callers can
    add workers. A larger minimum working set is still admitted up to the
    reserve-protected ceiling, but then the budget is exactly that working
    set, leaving no room for extra concurrency. Both limits, and any user
    limit, are clamped again by an active process budget.
    """
    if required_bytes < 0:
        raise ValueError("required_bytes must be nonnegative")
    snapshot = snapshot or probe_resources()
    budget = ram_budget(snapshot)
    ceiling = ram_ceiling(snapshot)
    if user_limit is not None:
        budget = min(budget, max(0, int(user_limit)))
        ceiling = min(ceiling, max(0, int(user_limit)))
    if not snapshot.ram_known:
        raise ResourceLimitError(_format_memory_limit_error(required_bytes, snapshot, ceiling),
                                 admission=_memory_rejection_details(required_bytes, snapshot, ceiling))
    if budget > 0 and required_bytes <= budget:
        return budget
    if ceiling > 0 and required_bytes <= ceiling:
        return max(1, int(required_bytes))
    raise ResourceLimitError(
        _format_memory_limit_error(required_bytes, snapshot, ceiling),
        admission=_memory_rejection_details(required_bytes, snapshot, ceiling))


def _adaptive_frame_ram_cap(snapshot: ResourceSnapshot) -> int:
    """Scale transient frame RAM limit on >16 GiB workstations cleanly."""
    total_ram = getattr(snapshot, 'total_ram', 0) or 0
    if (FRAME_RAM_BUDGET_BYTES != _DEFAULT_FRAME_RAM_BUDGET_BYTES
            or total_ram <= 16 * 1024 ** 3):
        return int(FRAME_RAM_BUDGET_BYTES)
    return min(2 * 1024 ** 3, max(int(FRAME_RAM_BUDGET_BYTES), int(total_ram) // 32))


def make_process_budget(parent_frame_bytes: int = 0,
                        snapshot: Optional[ResourceSnapshot] = None) -> ProcessBudget:
    """Freeze the envelope for one isolated child job before it starts work.

    ``snapshot`` is the admission reading, possibly taken before this process
    existed. Whatever this process has loaded since is already missing from a
    fresh reading, so the current one may only tighten the shared envelope.
    An immediate job's per-process limit is checked separately in the child;
    the parent's remaining job allowance is not shared with it. ``parent_frame_bytes``
    is the managed frame RAM the parent still holds; the job-wide frame cap is
    shared, so the child's slice is only the remainder.
    """
    if parent_frame_bytes < 0:
        raise ValueError("parent_frame_bytes must be nonnegative")
    if snapshot is None:
        snapshot = probe_memory()
    else:
        snapshot = _account_consumed_headroom(snapshot)
    if snapshot.process_commit_headroom is not None:
        snapshot = replace(snapshot, process_commit_headroom=None)
    comfortable = _detected_ram_budget(snapshot)
    maximum = _detected_ram_ceiling(snapshot)
    frame = (min(_adaptive_frame_ram_cap(snapshot), comfortable // 2)
             if snapshot.ram_known else 0)
    return ProcessBudget(comfortable_ram=comfortable, maximum_ram=maximum,
                         frame_ram=max(0, frame - int(parent_frame_bytes)))


def _account_consumed_headroom(snapshot: ResourceSnapshot) -> ResourceSnapshot:
    """Lower an admission snapshot by the headroom this process already used.

    Physical and commit headroom already exclude allocations made so far.
    A new reading can only tighten the admitted envelope; a machine that
    freed memory meanwhile does not widen it.
    """
    if not snapshot.ram_known:
        return snapshot
    current = probe_memory()
    available = (min(snapshot.available_ram, current.available_ram)
                 if current.ram_known else snapshot.available_ram)
    commit = snapshot.commit_headroom
    if current.commit_headroom is not None:
        commit = (current.commit_headroom if commit is None
                  else min(commit, current.commit_headroom))
    if available == snapshot.available_ram and commit == snapshot.commit_headroom:
        return snapshot
    return replace(snapshot, available_ram=int(available), commit_headroom=commit)


@contextmanager
def process_budget(budget: Optional[ProcessBudget] = None):
    """Apply one child job's envelope to every thread in this process.

    Entered by the job's owner thread before producers start; producer threads
    read the active envelope directly, so no per-thread plumbing is needed.
    ``None`` leaves the ordinary policy in place. Exit restores the previous
    envelope, which is the ordinary policy for a job-scoped context.
    """
    global _ACTIVE_PROCESS_BUDGET
    if budget is None:
        yield None
        return
    previous = _ACTIVE_PROCESS_BUDGET
    _ACTIVE_PROCESS_BUDGET = budget
    try:
        yield budget
    finally:
        _ACTIVE_PROCESS_BUDGET = previous


def frame_ram_budget(snapshot: ResourceSnapshot) -> int:
    """Managed frame RAM this process may hold in RAM right now.

    Snapshots and numerical scratch share the machine-scaled frame cap and at
    most half the comfortable budget; an active child job's slice is the
    tighter bound. Unknown memory keeps the disk-mapping fallback (zero).
    """
    if not snapshot.ram_known:
        return 0
    cap = min(_adaptive_frame_ram_cap(snapshot), max(0, ram_budget(snapshot)) // 2)
    active = _active_process_budget()
    if active is not None:
        cap = min(cap, max(0, int(active.frame_ram)))
    return max(0, int(cap))


def registration_working_set(height, width, worker_bytes):
    """Reference gray buffer and one active pair-estimation workspace."""
    return height * width * 4, worker_bytes


def estimate_working_set(workload: Workload) -> tuple:
    """Conservative fixed and per-worker allocation estimates for CPU stages."""
    pixels = max(0, workload.height) * max(0, workload.width)
    channels = max(1, workload.channels)
    frames = max(1, workload.frames)
    frame_float = pixels * channels * np.dtype(np.float32).itemsize
    if workload.algorithm in ('openfocus_b', 'openfocus_c'):
        # The depth estimator retains several int64 maps, filter intermediates,
        # and histogram/LUT scratch. C additionally holds pyramid reconstructions.
        scratch = 192 + channels * (64 if workload.algorithm == 'openfocus_c' else 16)
        if workload.block_size:
            tile_pixels = int(workload.block_size) ** 2
            fixed = pixels * ((channels + 1) * 4 + 4 + channels * 4)
            per_worker = tile_pixels * (scratch + frames * channels * (max(1, workload.itemsize) + 4))
        else:
            fixed = pixels * (scratch + frames * channels * 4) + 4 * 1024 * 1024
            per_worker = max(1, pixels * channels * 4)
    elif workload.block_size:
        fixed = pixels * (channels + 1) * 4
        per_worker = math.ceil(frames * int(workload.block_size) ** 2 * channels
                               * (max(1, workload.itemsize) + 4) * 5.6)
        # A completed tile and its weight remain live until ordered reduction.
        per_worker += int(workload.block_size) ** 2 * (channels + 1) * 4
    elif workload.algorithm == "registration":
        fixed = frames * pixels * channels * max(1, workload.itemsize)
        per_worker = frame_float * 6
    else:
        fixed = (frames + 1) * frame_float
        per_worker = frame_float * 6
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
                   preference: str = PREFERENCE_BALANCED,
                   user_threads: Optional[int] = None,
                   user_batch: Optional[int] = None,
                   ram_budget_override: Optional[int] = None) -> ExecutionPlan:
    """Admit fixed buffers plus concurrent workers without changing geometry.

    Explicit footprints replace the default CPU estimates. Native stages such
    as AI must provide their own estimates and set ``parallel_layer='native'``.
    Thread and batch values are upper bounds; None/zero selects automatic.
    A RAM override is an additional cap, never permission to exceed headroom.
    """
    if workload.parallel_layer not in ("outer", "native"):
        raise ValueError("parallel_layer must be 'outer' or 'native'")
    try:
        requires_estimate = get_fusion(workload.algorithm).neural
    except ValueError:
        requires_estimate = False
    if requires_estimate:
        if workload.fixed_bytes is None or workload.per_worker_bytes is None:
            raise ResourceLimitError("AI requires an explicit working-set estimate")
    snapshot = snapshot or probe_resources()
    capacity = cpu_capacity(snapshot, preference)
    ceiling = (min(capacity, int(user_threads))
               if user_threads is not None and user_threads > 0 else capacity)
    fixed, per_worker = estimate_working_set(workload)
    ram = require_memory(fixed + per_worker, snapshot, ram_budget_override)
    tasks = workload.outer_tasks
    if tasks is None:
        tasks = ceiling if workload.block_size else max(1, workload.frames)
    workers = min(ceiling, max(1, int(tasks)))
    if workload.parallel_layer == "native":
        workers = 1
    if user_batch is not None and user_batch > 0:
        workers = min(workers, int(user_batch))
    reasons = []
    if per_worker:
        by_memory = (ram - fixed) // per_worker
        if by_memory < workers:
            workers = by_memory
            reasons.append(f"memory: {workers} worker(s) fit after fixed buffers")

    vram = vram_budget(snapshot) if torch_backend.has_device_memory(
        snapshot.device_kind) else 0
    gpu_fixed = workload.fixed_vram_bytes
    gpu_worker = workload.per_worker_vram_bytes
    if gpu_fixed < 0 or gpu_worker < 0:
        raise ValueError("VRAM estimates must be nonnegative")
    if torch_backend.has_device_memory(snapshot.device_kind):
        if gpu_fixed + gpu_worker <= 0:
            raise ResourceLimitError(
                f"{snapshot.device_kind} requires an explicit working-set estimate")
        if not fits_in_budget(gpu_fixed + gpu_worker, vram):
            raise ResourceLimitError("Insufficient or unknown available GPU memory")
        if gpu_worker:
            workers = min(workers, (vram - gpu_fixed) // gpu_worker)
        # GPU inference has one owner and one stream; no parallel submissions.
        workers = 1
    native = ceiling if workers == 1 else 1
    plan = ExecutionPlan(workers=workers, native_threads=native,
                         max_in_flight=workers, ram_budget=ram, vram_budget=vram,
                         device_kind=snapshot.device_kind, reasons=tuple(reasons))
    log_debug('execution_plan', algorithm=workload.algorithm, frames=workload.frames,
              shape=(workload.height, workload.width, workload.channels),
              block_size=workload.block_size, layer=workload.parallel_layer, tasks=tasks,
              fixed_bytes=fixed, per_worker_bytes=per_worker,
              available_ram=snapshot.available_ram, ram_budget=ram, vram_budget=vram,
              preference=preference, user_threads=user_threads, cpu_capacity=capacity,
              workers=plan.workers, native_threads=plan.native_threads,
              device=plan.device_kind, reasons=plan.reasons)
    return plan


def neural_tile_bytes(frames, height, width, channels, block, kind,
                      estimate_inference, source_bytes=0, *, output_bytes=None,
                      streamed_crops=False, estimate_device=None):
    """Host and device working sets for one complete-stack spatial tile.

    An explicit device estimator includes the backend's entire device working set.
    """
    padded = ((block + 63) // 64) * 64
    tile_pixels = padded * padded
    from fusion_methods.neural_runtime import native_startup_bytes
    if output_bytes is None:
        output_bytes = height * width * ((channels + 1) * 4 + channels * 4)
    # Packed crops and their scratch stay on the host. Streamed source crops
    # reuse that workspace for one frame.
    crops = block * block * channels * (12 if streamed_crops else frames * 8)
    staging = frames * tile_pixels * 4 * (6 if streamed_crops else 2 * channels + 3)
    reduction = tile_pixels * (channels * 4 * 3 + 8)
    inference = estimate_inference(frames, block, block, kind)
    device = (estimate_device(frames, block, block, kind) if estimate_device is not None
              else inference + staging + reduction)
    host = output_bytes + source_bytes + crops + inference + staging + reduction + native_startup_bytes(kind)
    return host, device


def plan_neural_tiles(frames: int, height: int, width: int, channels: int,
                      block_size: int, device_kind: str, estimate_inference,
                      *, directory: bool = False, itemsize: int = 1,
                      source_resolution_bytes: int = 0, source_cache_bytes: int = 0,
                      output_bytes: Optional[int] = None, resident_output_bytes: int = 0,
                      streamed_crops: bool = False,
                      estimate_device=None,
                      snapshot: Optional[ResourceSnapshot] = None,
                      preference: str = PREFERENCE_BALANCED,
                      user_threads: Optional[int] = None):
    """Choose the largest viable accelerator tile, breaking ties by device order.

    Include future output, source crops, staging, inference and reduction.
    Already initialized maps are accounted for by the live reading, so debit
    them only from the isolated process envelope when there is one.
    """
    if min(source_resolution_bytes, source_cache_bytes, resident_output_bytes) < 0:
        raise ValueError('Source workspace and resident output sizes must be nonnegative')
    if output_bytes is not None and output_bytes < 0:
        raise ValueError('Output workspace size must be nonnegative')
    from fusion_methods.neural_common import ATTENTION_PAD_ALIGN

    live = snapshot is None
    snapshot = snapshot or probe_resources(device_kind)
    maximum = max(1, min(int(block_size), height, width))
    minimum = min(maximum, ATTENTION_PAD_ALIGN)
    source_bytes = source_cache_bytes + source_resolution_bytes
    if not source_resolution_bytes and directory:
        # Legacy directories lack descriptor geometry/decoder information.
        source_bytes += height * width * channels * max(4, itemsize) * 2
    ceiling = ram_ceiling(snapshot)
    active = _active_process_budget()
    if active is not None:
        ceiling = min(ceiling, max(0, active.maximum_ram - resident_output_bytes))
    if not snapshot.ram_known:
        require_memory(0, snapshot)
    from fusion_methods.neural_runtime import (UNIFIED_MEMORY_KINDS, VRAM_GATED_KINDS,
                                               candidate_devices)
    requested = str(device_kind).upper()
    kinds = candidate_devices(requested, probe_ort=live)
    native_cuda = ('TENSORRT', 'TORCH_CUDA')
    best: Optional[tuple[int, str, int, int, int]] = None
    requested_failure: Optional[str] = None
    for kind in kinds:
        if kind == 'CPU' and best is not None:
            break
        dedicated = kind in VRAM_GATED_KINDS
        if dedicated:
            # Both native NVIDIA engines run on CUDA ordinal zero.
            same_device = kind == requested or (kind in native_cuda and requested in native_cuda)
            device_snapshot = probe_resources(kind) if live and not same_device else snapshot
            expected_kind = requested if same_device else kind
            if device_snapshot.device_kind.upper() != expected_kind or not device_snapshot.vram_known:
                if kind == requested:
                    requested_failure = 'free GPU memory could not be read'
                log_debug('neural_tile_device_skipped', device=kind,
                          probed_device=device_snapshot.device_kind,
                          free_vram_bytes=device_snapshot.free_vram,
                          total_vram_bytes=device_snapshot.total_vram)
                continue
            device_budget = vram_budget(device_snapshot)
        elif kind == 'CPU' or kind in UNIFIED_MEMORY_KINDS:
            device_budget = 0
        else:
            continue
        # Try the exact request first. A smaller tile is sized on the model's
        # padding grid so it uses the space already paid for by inference.
        # The working-set estimate increases with the size for each device.
        first = 1 if best is None else best[0] // ATTENTION_PAD_ALIGN + 1
        last = (maximum - 1) // ATTENTION_PAD_ALIGN
        block = maximum
        while True:
            required, device_required = neural_tile_bytes(
                frames, height, width, channels, block, kind, estimate_inference,
                source_bytes, output_bytes=output_bytes, streamed_crops=streamed_crops,
                estimate_device=estimate_device)
            device_fits = not dedicated or fits_in_budget(device_required, device_budget)
            ram_fits = ceiling > 0 and required <= ceiling
            if ram_fits and device_fits:
                best = block, kind, required, device_required if dedicated else 0, device_budget
                if block == maximum:
                    break
                first = block // ATTENTION_PAD_ALIGN + 1
            else:
                if kind == requested:
                    limits = []
                    if not ram_fits:
                        limits.append(f'RAM needs {memory.mb(required):.0f} MiB, '
                                      f'{memory.mb(ceiling):.0f} MiB usable')
                    if not device_fits:
                        limits.append(f'VRAM needs {memory.mb(device_required):.0f} MiB, '
                                      f'{memory.mb(device_budget):.0f} MiB usable')
                    requested_failure = f'{block}px tile: ' + ', '.join(limits)
                log_debug('neural_tile_rejected', block=block, device=kind,
                          required_bytes=required, ram_ceiling=ceiling, ram_fits=ram_fits,
                          required_vram_bytes=device_required if dedicated else 0,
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
        threads = (min(capacity, int(user_threads))
                   if user_threads is not None and user_threads > 0 else capacity)
        fallback = (None if kind == requested else
                    f'{requested}: {requested_failure or "backend unavailable"}')
        log_debug('neural_tile_plan', frames=frames, shape=(height, width, channels),
                  block_requested=int(block_size), block_after_image_clamp=maximum,
                  block=block, device=kind, requested_device=requested,
                  fallback=fallback, required_bytes=required,
                  required_vram_bytes=device_required, ram_ceiling=ceiling,
                  available_ram=snapshot.available_ram, resident_output_bytes=resident_output_bytes,
                  preference=preference, user_threads=user_threads, cpu_capacity=capacity,
                  native_threads=max(1, threads))
        return block, ExecutionPlan(
            workers=1, native_threads=max(1, threads), max_in_flight=1,
            ram_budget=ceiling, vram_budget=device_budget, device_kind=kind,
            required_ram=required, required_vram=device_required,
            device_fallback=fallback,
            reasons=(f'neural tile {block}px, {kind}',))
    raise ResourceLimitError(
        _format_memory_limit_error(required, snapshot, ceiling),
        admission=_memory_rejection_details(required, snapshot, ceiling))


def fits_in_budget(required_bytes: int, budget: int) -> bool:
    """True when a stage's minimum working set can be allocated at all.

    Callers use this to refuse work *before* allocating, with a message the
    user can act on, instead of being killed by the OS mid-fusion.
    """
    return required_bytes >= 0 and (required_bytes == 0 or
                                    budget > 0 and required_bytes <= budget)


_HEAVY_JOB_LOCK = threading.RLock()


@contextmanager
def heavy_job(should_cancel=None, *, preempt_background: bool = True):
    """Serialize heavy job lifetimes, allowing same-thread nested stages.

    Waiting is cooperative. Cancellation never revokes a running owner's
    lease: callers must finish/join native work before leaving this context.
    Nested pool workers must use their owner's plan, not acquire this lease.
    """
    def check_cancel():
        if should_cancel is not None and should_cancel():
            from core.registration import RegistrationCancelled
            raise RegistrationCancelled()

    if preempt_background:
        render_process = sys.modules.get('core.render_process')
        cancel_prewarm = getattr(render_process, 'cancel_prewarm', None)
        if callable(cancel_prewarm):
            cancel_prewarm()

    waited = 0
    while True:
        check_cancel()
        if _HEAVY_JOB_LOCK.acquire(timeout=0.05):
            break
        waited += 1
    try:
        if waited:
            # Another heavy job held the lease; the wait is not processing time.
            log_debug('heavy_job.waited', waited_ms=waited * 50)
        check_cancel()
        yield
    finally:
        _HEAVY_JOB_LOCK.release()
