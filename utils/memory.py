"""Process and system memory via stdlib and platform APIs (no third-party deps)."""
from contextlib import contextmanager
from contextvars import ContextVar
import logging
import os
import sys
from typing import Any

_ACTIVE_EXECUTION: ContextVar[Any] = ContextVar("openfocus_execution", default=None)


class InsufficientMemoryError(MemoryError):
    """OpenFocus declined work, or could not create an object, for lack of memory."""


if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    class _MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD), *(
            (name, ctypes.c_ulonglong) for name in (
                "ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile",
                "ullTotalVirtual", "ullAvailVirtual", "ullAvailExtendedVirtual"))]

    class _JobBasicLimits(ctypes.Structure):
        _fields_ = [("process_time", ctypes.c_longlong), ("job_time", ctypes.c_longlong),
                    ("flags", wintypes.DWORD), ("minimum_working_set", ctypes.c_size_t),
                    ("maximum_working_set", ctypes.c_size_t), ("active_limit", wintypes.DWORD),
                    ("affinity", ctypes.c_size_t), ("priority", wintypes.DWORD), ("scheduling", wintypes.DWORD)]

    class _JobIoCounters(ctypes.Structure):
        _fields_ = [(name, ctypes.c_ulonglong) for name in (
            "read_operations", "write_operations", "other_operations",
            "read_bytes", "write_bytes", "other_bytes")]

    class _JobExtendedLimits(ctypes.Structure):
        _fields_ = [("basic", _JobBasicLimits), ("io", _JobIoCounters),
                    ("process_memory", ctypes.c_size_t), ("job_memory", ctypes.c_size_t),
                    ("peak_process_memory", ctypes.c_size_t), ("peak_job_memory", ctypes.c_size_t)]

    class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), *(
            (name, ctypes.c_size_t) for name in (
                "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage"))]

    class _PROCESS_MEMORY_COUNTERS_EX(_PROCESS_MEMORY_COUNTERS):
        _fields_ = [("PrivateUsage", ctypes.c_size_t)]

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _psapi = ctypes.WinDLL("psapi", use_last_error=True)
    _global_memory_status = _kernel32.GlobalMemoryStatusEx
    _global_memory_status.argtypes = (ctypes.POINTER(_MEMORYSTATUSEX),)
    _global_memory_status.restype = wintypes.BOOL
    _query_job = _kernel32.QueryInformationJobObject
    _query_job.argtypes = (wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID,
                          wintypes.DWORD, ctypes.POINTER(wintypes.DWORD))
    _query_job.restype = wintypes.BOOL
    _get_process_counters = _psapi.GetProcessMemoryInfo
    _get_process_counters.argtypes = (wintypes.HANDLE, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS), wintypes.DWORD)
    _get_process_counters.restype = wintypes.BOOL
    _kernel32.GetCurrentProcess.argtypes = ()
    _kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    _process_handle = _kernel32.GetCurrentProcess()


def _windows_memory_status():
    stat = _MEMORYSTATUSEX()
    stat.dwLength = ctypes.sizeof(stat)
    if not _global_memory_status(ctypes.byref(stat)):
        raise OSError("GlobalMemoryStatusEx failed")
    return stat


def _windows_job_process_limit():
    limits = _JobExtendedLimits()
    if (_query_job(None, 9, ctypes.byref(limits), ctypes.sizeof(limits), None)
            and limits.basic.flags & 0x100):
        return int(limits.process_memory)
    return None


def _macos_memory():
    import ctypes
    libc = ctypes.CDLL(None)
    libc.sysctlbyname.argtypes = (
        ctypes.c_char_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.c_void_p, ctypes.c_size_t)
    libc.sysctlbyname.restype = ctypes.c_int
    total = ctypes.c_uint64()
    size = ctypes.c_size_t(ctypes.sizeof(total))
    if libc.sysctlbyname(b"hw.memsize", ctypes.byref(total), ctypes.byref(size), None, 0) != 0 or size.value != 8:
        return 0, 0
    total_bytes = total.value
    libc.mach_host_self.argtypes, libc.mach_host_self.restype = (), ctypes.c_uint
    libc.host_page_size.argtypes = (ctypes.c_uint, ctypes.POINTER(ctypes.c_size_t))
    libc.host_page_size.restype = ctypes.c_int
    libc.mach_port_deallocate.argtypes = (ctypes.c_uint, ctypes.c_uint)
    libc.mach_port_deallocate.restype = ctypes.c_int
    task = ctypes.c_uint.in_dll(libc, "mach_task_self_").value
    host = libc.mach_host_self()
    if not host:
        return 0, 0
    try:
        page_size = ctypes.c_size_t()
        if libc.host_page_size(host, ctypes.byref(page_size)) != 0 or not page_size.value:
            return 0, 0
        argtypes = (ctypes.c_uint, ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint))
        for fn, flavor, n_ints in ((getattr(libc, "host_statistics64", None), 4, 40), (libc.host_statistics, 2, 15)):
            if fn is None:
                continue
            fn.argtypes, fn.restype = argtypes, ctypes.c_int
            stats = (ctypes.c_uint * n_ints)()
            count = ctypes.c_uint(n_ints)
            if fn(host, flavor, stats, ctypes.byref(count)) == 0 and 3 <= count.value <= n_ints:
                return min(total_bytes, (stats[0] + stats[2]) * page_size.value), total_bytes
        return 0, 0
    finally:
        libc.mach_port_deallocate(task, host)


def _linux_memory_limit(available, total):
    from utils.platform_utils import _linux_cgroup_paths
    for path, version in _linux_cgroup_paths("memory"):
        limit_file = "memory.max" if version == "cgroup2" else "memory.limit_in_bytes"
        usage_file = "memory.current" if version == "cgroup2" else "memory.usage_in_bytes"
        limit = 0
        try:
            with open(path + "/" + limit_file, encoding="ascii") as fh:
                value = fh.read().strip()
            if value == "max":
                continue
            limit = int(value)
            if limit <= 0:
                continue
            total = min(total, limit)
            with open(path + "/" + usage_file, encoding="ascii") as fh:
                usage = int(fh.read().strip())
            available = min(available, max(0, limit - usage))
        except (OSError, ValueError):
            if limit > 0:
                available = 0
    return available, total


def _posix_memory():
    if sys.platform == "darwin":
        return _macos_memory()
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/meminfo", encoding="ascii") as fh:
                fields = dict(line.split(":", 1) for line in fh if ":" in line)
            total = int(fields["MemTotal"].split()[0]) * 1024
            avail = int(fields.get("MemAvailable", fields.get("MemFree", "0")).split()[0]) * 1024
            return _linux_memory_limit(avail, total)
        except (OSError, ValueError, KeyError, IndexError):
            return 0, 0
    try:
        page = os.sysconf("SC_PAGE_SIZE")
        return max(0, os.sysconf("SC_AVPHYS_PAGES")) * page, max(0, os.sysconf("SC_PHYS_PAGES")) * page
    except (ValueError, OSError, AttributeError):
        return 0, 0


def system_memory_bytes():
    """(available_bytes, total_bytes) from a single OS reading."""
    try:
        if sys.platform == "win32":
            stat = _windows_memory_status()
            return int(stat.ullAvailPhys), int(stat.ullTotalPhys)
        return _posix_memory()
    except Exception:
        logging.getLogger(__name__).debug("system memory reading failed", exc_info=True)
        return 0, 0


def admission_memory_bytes():
    """Return physical bytes, reported commit and immediate-job headroom."""
    try:
        if sys.platform == "win32":
            stat = _windows_memory_status()
            limit = _windows_job_process_limit()
            job_headroom = None
            if limit is not None:
                counters = _process_counters(extended=True)
                job_headroom = max(0, limit - int(counters.PrivateUsage)) if counters else 0
            return int(stat.ullAvailPhys), int(stat.ullTotalPhys), int(stat.ullAvailPageFile), job_headroom
        return *system_memory_bytes(), None, None
    except Exception:
        logging.getLogger(__name__).debug("admission memory reading failed", exc_info=True)
        return 0, 0, None, None


def available_memory_bytes() -> int:
    """Physical memory the OS says it can hand out right now."""
    return system_memory_bytes()[0]


def total_memory_bytes() -> int:
    return system_memory_bytes()[1]


def _process_counters(extended=False):
    counters = _PROCESS_MEMORY_COUNTERS_EX() if extended else _PROCESS_MEMORY_COUNTERS()
    counters.cb = ctypes.sizeof(counters)
    return counters if _get_process_counters(_process_handle, ctypes.byref(counters), counters.cb) else None


def failure_memory_snapshot():
    """Available Windows memory counters; omit readings that cannot be obtained."""
    if sys.platform != 'win32':
        return {}
    import ctypes
    from ctypes import wintypes

    class PERFORMANCE_INFORMATION(ctypes.Structure):
        _fields_ = [('cb', wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in (
                'CommitTotal', 'CommitLimit', 'CommitPeak', 'PhysicalTotal', 'PhysicalAvailable',
                'SystemCache', 'KernelTotal', 'KernelPaged', 'KernelNonpaged', 'PageSize')
        ] + [(name, wintypes.DWORD) for name in ('HandleCount', 'ProcessCount', 'ThreadCount')]

    result = {}
    try:
        info = PERFORMANCE_INFORMATION()
        info.cb = ctypes.sizeof(info)
        psapi = ctypes.WinDLL('psapi', use_last_error=True)
        psapi.GetPerformanceInfo.argtypes = [ctypes.POINTER(PERFORMANCE_INFORMATION), wintypes.DWORD]
        psapi.GetPerformanceInfo.restype = wintypes.BOOL
        if psapi.GetPerformanceInfo(ctypes.byref(info), info.cb) and info.PageSize:
            result.update(
                commit_total_bytes=int(info.CommitTotal * info.PageSize),
                commit_limit_bytes=int(info.CommitLimit * info.PageSize),
                available_ram_bytes=int(info.PhysicalAvailable * info.PageSize),
            )
    except Exception:
        logging.getLogger(__name__).debug("Windows performance counters probe failed", exc_info=True)
    try:
        if (counters := _process_counters(extended=True)) is not None:
            result.update(private_commit_bytes=int(counters.PrivateUsage),
                          working_set_bytes=int(counters.WorkingSetSize))
    except Exception:
        logging.getLogger(__name__).debug("process memory counters probe failed", exc_info=True)
    return {key: value for key, value in result.items() if 0 <= value <= sys.maxsize}


def _unix_max_rss_bytes() -> int:
    import resource
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(usage) * (1024 if sys.platform != "darwin" else 1)


def process_rss_bytes() -> int:
    """Resident size of this process."""
    try:
        if sys.platform == "win32":
            counters = _process_counters()
            return int(counters.WorkingSetSize) if counters is not None else 0
        try:
            with open("/proc/self/statm", "r", encoding="ascii") as fh:
                return int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        except (OSError, ValueError, IndexError, AttributeError):
            return _unix_max_rss_bytes()
    except Exception:
        logging.getLogger(__name__).debug("process RSS reading failed", exc_info=True)
        return 0


def peak_rss_bytes() -> int:
    """Largest resident size this process has reached."""
    try:
        if sys.platform == "win32":
            counters = _process_counters()
            return int(counters.PeakWorkingSetSize) if counters is not None else 0
        return _unix_max_rss_bytes()
    except Exception:
        logging.getLogger(__name__).debug("peak RSS reading failed", exc_info=True)
        return 0


def mb(value_bytes: int) -> float:
    return value_bytes / (1024.0 ** 2)


def configure_opencv_memory() -> None:
    """Disable OpenCV OpenCL and internal threading; safe to call repeatedly."""
    try:
        import cv2
    except Exception:
        logging.getLogger(__name__).debug("OpenCV import for memory setup failed", exc_info=True)
        return
    try:
        cv2.ocl.setUseOpenCL(False)
    except Exception:
        logging.getLogger(__name__).debug("OpenCV OpenCL disable failed", exc_info=True)
    try:
        cv2.setNumThreads(0)
    except Exception:
        logging.getLogger(__name__).debug("OpenCV thread limit failed", exc_info=True)


@contextmanager
def scoped_opencv_threads(threads: int | None = None):
    """Temporarily enable bounded OpenCV parallelism for a single-shot full-frame op."""
    try:
        import cv2
        from core.registration import _active_backend_bounds_threads, _warp_threads_lock
    except Exception:
        yield
        return
    if _ACTIVE_EXECUTION.get() is not None or threads == 1 or not _active_backend_bounds_threads():
        yield
        return
    from utils.platform_utils import physical_core_count
    cap = min(16, physical_core_count())
    target = min(cap, int(threads)) if threads else cap
    if target <= 1:
        yield
        return
    with _warp_threads_lock:
        previous = cv2.getNumThreads()
        cv2.setNumThreads(target)
        try:
            yield
        finally:
            cv2.setNumThreads(0 if previous == 1 else previous)
