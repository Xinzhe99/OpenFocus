"""
跨平台工具模块 - 处理 Windows/macOS/Linux 兼容性
"""

import os
from functools import lru_cache
import platform
import struct
import sys

from constants import NATIVE_WORKER_STACK_BYTES
from utils.logging_setup import get_logger

_logger = get_logger(__name__)


def get_os_type() -> str:
    """Return 'windows', 'macos', 'linux', or 'unknown'."""
    if sys.platform.startswith(('win32', 'cygwin')):
        return 'windows'
    if sys.platform == 'darwin':
        return 'macos'
    if sys.platform.startswith('linux'):
        return 'linux'
    return {'darwin': 'macos', 'windows': 'windows', 'linux': 'linux'}.get(
        platform.system().lower(), 'unknown')


_UI_FONT_FAMILIES = {
    'macos': ('SF Pro', 'Helvetica Neue', 'Arial'),
    'windows': ('Segoe UI', 'Microsoft YaHei', 'Arial'),
    'linux': ('Ubuntu', 'DejaVu Sans', 'Arial'),
}
_MONOSPACE_FONT_FAMILIES = {
    'macos': ('SF Mono', 'Monaco', 'Menlo', 'Consolas'),
    'windows': ('Consolas', 'Courier New'),
    'linux': ('Ubuntu Mono', 'DejaVu Sans Mono', 'Consolas'),
}


def _format_css_font_stack(families: tuple[str, ...], generic: str) -> str:
    quoted = [f'"{family}"' if family not in ('Arial', 'Consolas') else family for family in families]
    return ', '.join((*quoted, generic))


def get_ui_font_families() -> tuple[str, ...]:
    """Return ordered QFont-compatible UI font families for the active OS."""
    return _UI_FONT_FAMILIES.get(get_os_type(), _UI_FONT_FAMILIES['linux'])


def get_monospace_font_families() -> tuple[str, ...]:
    """Return ordered QFont-compatible monospace font families for the active OS."""
    return _MONOSPACE_FONT_FAMILIES.get(get_os_type(), _MONOSPACE_FONT_FAMILIES['linux'])


def get_ui_font_family() -> str:
    """CSS UI font-family stack for the active OS."""
    return _format_css_font_stack(get_ui_font_families(), 'sans-serif')


def get_monospace_font_family() -> str:
    """CSS monospace font-family stack for the active OS."""
    return _format_css_font_stack(get_monospace_font_families(), 'monospace')


def get_default_font() -> str:
    """Default UI font name for the active OS."""
    return {'macos': 'SF Pro', 'windows': 'Microsoft YaHei'}.get(get_os_type(), 'Ubuntu')


def is_windows() -> bool:
    return get_os_type() == 'windows'


def is_macos() -> bool:
    return get_os_type() == 'macos'


def is_linux() -> bool:
    return get_os_type() == 'linux'


def configure_native_worker_stack(worker) -> None:
    """Provide macOS workers enough stack for native numerical libraries."""
    if is_macos():
        worker.setStackSize(max(worker.stackSize(), NATIVE_WORKER_STACK_BYTES))


__all__ = [
    'get_os_type', 'get_ui_font_families', 'get_monospace_font_families',
    'get_ui_font_family', 'get_monospace_font_family', 'get_default_font',
    'is_windows', 'is_macos', 'is_linux', 'configure_native_worker_stack',
    'cached_compute_gpu', 'has_compute_gpu', 'cpu_limits', 'physical_core_count',
]


def cached_compute_gpu():
    """Nonblocking verified AI capability; hardware presence is independent."""
    try:
        from core.multi_focus_fusion import neural_device_kind
        from fusion_methods import neural_runtime
        kind = neural_device_kind()
        return None if kind is None else neural_runtime.is_accelerator(kind)
    except Exception:
        _logger.debug("accelerator probe failed", exc_info=True)
        return None


def has_compute_gpu() -> bool:
    """Probe supported AI execution when necessary; never use GPU-name hints."""
    present = cached_compute_gpu()
    if present is not None:
        return present
    from core.multi_focus_fusion import ensure_neural_device_kind
    from fusion_methods import neural_runtime
    return neural_runtime.is_accelerator(ensure_neural_device_kind())


def _windows_physical_cores() -> int:
    """Count RelationProcessorCore records via GetLogicalProcessorInformationEx."""
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    func = kernel32.GetLogicalProcessorInformationEx
    func.argtypes = [wintypes.DWORD, ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD)]
    func.restype = wintypes.BOOL
    length = wintypes.DWORD(0)
    func(0, None, ctypes.byref(length))
    if length.value <= 0:
        return 0
    buffer = ctypes.create_string_buffer(length.value)
    if not func(0, ctypes.byref(buffer), ctypes.byref(length)):
        return 0
    raw = bytes(buffer[:length.value])
    groups = _windows_process_group_affinities()
    if groups is None or len(groups) > 1:
        allowed = groups if groups is not None else _windows_active_group_ids()
        return _windows_core_records(raw, allowed_groups=allowed)
    return _windows_core_records(raw, *_windows_affinity())


def _windows_core_records(raw, affinity_mask=0, affinity_group=0, *, allowed_groups=None):
    """Decode processor-core records, intersecting the process affinity mask."""
    cores, offset = 0, 0
    pointer_size = struct.calcsize("P")
    stride = pointer_size + 8
    while offset + 8 <= len(raw):
        relationship, size = struct.unpack_from("<II", raw, offset)
        if size < 8 or offset + size > len(raw):
            return 0
        if relationship == 0:
            if allowed_groups is not None:
                if size >= 32:
                    groups = struct.unpack_from("<H", raw, offset + 30)[0]
                    for index in range(groups):
                        start = offset + 32 + index * stride
                        if start + stride > offset + size:
                            return 0
                        mask = int.from_bytes(raw[start:start + pointer_size], "little")
                        group = struct.unpack_from("<H", raw, start + pointer_size)[0]
                        if group in allowed_groups and mask:
                            cores += 1
                            break
            elif not affinity_mask:
                cores += 1
            elif size >= 32:
                groups = struct.unpack_from("<H", raw, offset + 30)[0]
                for index in range(groups):
                    start = offset + 32 + index * stride
                    if start + stride > offset + size:
                        return 0
                    mask = int.from_bytes(raw[start:start + pointer_size], "little")
                    group = struct.unpack_from("<H", raw, start + pointer_size)[0]
                    if group == affinity_group and mask & affinity_mask:
                        cores += 1
                        break
        offset += size
    return cores


def _parse_cpu_list(text: str) -> tuple[int, ...]:
    """Parse Linux sysfs cpulist syntax (e.g. '0-3,6,8-9') into CPU IDs."""
    text = text.removesuffix("\0").strip()
    if not text:
        return ()
    cpus = set()
    for part in text.split(","):
        bounds = part.strip().split("-", 1)
        if any(not (b.isascii() and b.isdecimal()) for b in bounds):
            raise ValueError(f"Invalid CPU list entry: {part!r}")
        start, end = int(bounds[0]), int(bounds[-1])
        if end < start:
            raise ValueError(f"Invalid CPU range: {part!r}")
        cpus.update(range(start, end + 1))
    return tuple(sorted(cpus))


def _linux_sysfs_physical_cores(affinity=None, sys_cpu_root: str = "/sys/devices/system/cpu") -> int:
    """Count usable physical cores from Linux sysfs when /proc lacks IDs."""
    if affinity is None:
        try:
            with open(os.path.join(sys_cpu_root, "online"), encoding="ascii") as fh:
                cpus = set(_parse_cpu_list(fh.read()))
        except OSError:
            try:
                entries = os.listdir(sys_cpu_root)
            except OSError:
                return 0
            cpus = {int(n[3:]) for n in entries if n.startswith("cpu") and n[3:].isascii() and n[3:].isdecimal()}
        except ValueError:
            return 0
    else:
        cpus = set(affinity)

    remaining, cores = cpus.copy(), 0
    for cpu_id in cpus:
        if cpu_id not in remaining:
            continue
        topo = os.path.join(sys_cpu_root, f"cpu{cpu_id}", "topology")
        for sibling_file in ("core_cpus_list", "thread_siblings_list"):
            try:
                with open(os.path.join(topo, sibling_file), encoding="ascii") as fh:
                    siblings = cpus.intersection(_parse_cpu_list(fh.read()))
            except (OSError, ValueError):
                continue
            if cpu_id not in siblings:
                continue
            if not siblings <= remaining:
                return 0
            remaining.difference_update(siblings)
            cores += 1
            break

    def read_int(path, default=None):
        try:
            with open(path, encoding="ascii") as fh:
                return int(fh.read())
        except FileNotFoundError:
            if default is not None:
                return default
            raise

    id_groups = set()
    for cpu_id in remaining:
        topo = os.path.join(sys_cpu_root, f"cpu{cpu_id}", "topology")
        try:
            package = read_int(os.path.join(topo, "physical_package_id"))
            core = read_int(os.path.join(topo, "core_id"))
            if package < 0 or core < 0:
                return 0
            domain = [read_int(os.path.join(topo, attr), -1) for attr in ("die_id", "cluster_id")]
        except (OSError, ValueError):
            return 0
        id_groups.add((package, *domain, core))
    return cores + len(id_groups)


def _linux_physical_cores() -> int:
    """Count physical cores available to the calling thread's affinity."""
    try:
        affinity = set(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        affinity = None
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as fh:
            records = fh.read().strip().split("\n\n")
        pairs = set()
        subset = affinity is not None and len(affinity) < len(records)
        for record in records:
            if subset:
                key, _, value = record.partition("\n")[0].partition(":")
                if key.strip() == "processor" and int(value) not in affinity:
                    continue
            fields = {k.strip(): v.strip() for line in record.splitlines() if ":" in line
                      for k, v in (line.split(":", 1),)}
            if affinity is not None and int(fields.get("processor", "-1")) not in affinity:
                continue
            package, core = int(fields["physical id"]), int(fields["core id"])
            if package < 0 or core < 0:
                break
            pairs.add((package, core))
        else:
            if pairs:
                return len(pairs)
    except (KeyError, OSError, ValueError):
        pass
    return _linux_sysfs_physical_cores(affinity)


def _macos_physical_cores() -> int:
    """sysctl hw.physicalcpu (Apple silicon reports P+E cores)."""
    import ctypes
    try:
        libc = ctypes.CDLL(None)
        libc.sysctlbyname.argtypes = (
            ctypes.c_char_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.c_void_p, ctypes.c_size_t)
        libc.sysctlbyname.restype = ctypes.c_int
        value = ctypes.c_int()
        size = ctypes.c_size_t(ctypes.sizeof(value))
        if (libc.sysctlbyname(b"hw.physicalcpu", ctypes.byref(value), ctypes.byref(size), None, 0) != 0
                or size.value != ctypes.sizeof(value)):
            return 0
        return max(0, value.value)
    except (AttributeError, OSError):
        return 0


def _linux_cgroup_paths(controller):
    """Yield this cgroup and its ancestors on matching v1/v2 mounts."""
    try:
        with open("/proc/self/cgroup", encoding="utf-8") as fh:
            memberships = fh.read()
        with open("/proc/self/mountinfo", encoding="utf-8") as fh:
            mounts = fh.read()
    except OSError:
        return
    yield from _parse_linux_cgroup_paths(controller, memberships, mounts)


@lru_cache(maxsize=8)
def _parse_linux_cgroup_paths(controller, membership_text, mount_text):
    """Reuse parsing only for identical live membership and mount snapshots."""
    from pathlib import PurePosixPath
    memberships = [line.strip().split(":", 2) for line in membership_text.split("\n")]
    paths, seen = [], set()
    def unescape(value):
        for enc, dec in (("\\040", " "), ("\\011", "\t"), ("\\012", "\n"), ("\\134", "\\")):
            value = value.replace(enc, dec)
        return value

    for line in mount_text.split("\n"):
        before, separator, after = line.partition(" - ")
        left, right = before.split(), after.split()
        if not separator or len(left) < 5 or len(right) < 3:
            continue
        version = right[0]
        if version not in ("cgroup", "cgroup2") or (version == "cgroup" and controller not in right[2].split(",")):
            continue
        root, mount = PurePosixPath(unescape(left[3])), PurePosixPath(unescape(left[4]))
        for membership in memberships:
            if len(membership) != 3:
                continue
            _, controllers, location = membership
            if (version == "cgroup2" and controllers) or (version == "cgroup" and controller not in controllers.split(",")):
                continue
            location = PurePosixPath(location)
            try:
                relative = location.relative_to(root)
            except ValueError:
                if location != PurePosixPath("/"):
                    continue
                relative = PurePosixPath(".")
            current = mount / relative
            if ".." in current.parts:
                continue
            while True:
                key = (str(current), version)
                if key not in seen:
                    seen.add(key)
                    paths.append(key)
                if current == mount:
                    break
                current = current.parent
    return tuple(paths)


def _linux_cpu_quota():
    """Tightest inherited CPU quota in cores, or zero when unrestricted/unknown."""
    limits = []
    for path, version in _linux_cgroup_paths("cpu"):
        try:
            if version == "cgroup2":
                with open(path + "/cpu.max", encoding="ascii") as fh:
                    quota, period = fh.read().split()
                if quota == "max":
                    continue
            else:
                with open(path + "/cpu.cfs_quota_us", encoding="ascii") as fh:
                    quota = fh.read().strip()
                with open(path + "/cpu.cfs_period_us", encoding="ascii") as fh:
                    period = fh.read().strip()
            quota, period = int(quota), int(period)
            if quota > 0 and period > 0:
                limits.append(quota / period)
        except (OSError, ValueError):
            continue
    return min(limits) if limits else 0


def _windows_process_group_affinities():
    """Return this process's single processor-group set, or None when multi-group/unknown."""
    import ctypes
    from ctypes import wintypes

    try:
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.GetProcessGroupAffinity.argtypes = [
            wintypes.HANDLE, ctypes.POINTER(wintypes.USHORT), ctypes.POINTER(wintypes.USHORT)]
        kernel.GetProcessGroupAffinity.restype = wintypes.BOOL
        handle = kernel.GetCurrentProcess()
        count = wintypes.USHORT(0)
        if not kernel.GetProcessGroupAffinity(handle, ctypes.byref(count), None):
            if ctypes.get_last_error() != 122 or count.value <= 0:
                return None
        if count.value != 1:
            return None
        groups = (wintypes.USHORT * count.value)()
        actual = wintypes.USHORT(count.value)
        if not kernel.GetProcessGroupAffinity(handle, ctypes.byref(actual), groups):
            return None
        return {int(groups[i]) for i in range(int(actual.value))}
    except (OSError, AttributeError):
        return None


def _windows_active_group_ids():
    import ctypes
    from ctypes import wintypes

    try:
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        func = kernel.GetActiveProcessorGroupCount
        func.argtypes = []
        func.restype = wintypes.WORD
        count = int(func())
        if count > 0:
            return set(range(count))
    except (OSError, AttributeError):
        pass
    return {0}


def _windows_active_processor_count():
    import ctypes
    from ctypes import wintypes

    try:
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        func = kernel.GetActiveProcessorCount
        func.argtypes = [wintypes.WORD]
        func.restype = wintypes.DWORD
        return int(func(0xFFFF))
    except (OSError, AttributeError):
        return 0


def _windows_affinity():
    import ctypes
    from ctypes import wintypes

    class GroupAffinity(ctypes.Structure):
        _fields_ = [("mask", ctypes.c_size_t), ("group", wintypes.WORD), ("reserved", wintypes.WORD * 3)]

    try:
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = kernel.GetCurrentThread.restype = wintypes.HANDLE
        kernel.GetProcessAffinityMask.argtypes = [
            wintypes.HANDLE, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
        kernel.GetThreadGroupAffinity.argtypes = [wintypes.HANDLE, ctypes.POINTER(GroupAffinity)]
        kernel.GetProcessAffinityMask.restype = kernel.GetThreadGroupAffinity.restype = wintypes.BOOL
        process_mask, system_mask, group = ctypes.c_size_t(), ctypes.c_size_t(), GroupAffinity()
        if (kernel.GetProcessAffinityMask(kernel.GetCurrentProcess(), ctypes.byref(process_mask), ctypes.byref(system_mask))
                and kernel.GetThreadGroupAffinity(kernel.GetCurrentThread(), ctypes.byref(group))):
            return int(process_mask.value), int(group.group)
    except (OSError, AttributeError):
        pass
    return 0, 0


def _affinity_cpu_count():
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        pass
    if is_windows():
        groups = _windows_process_group_affinities()
        if groups is None or len(groups) > 1:
            active = _windows_active_processor_count()
            if active > 0:
                return active
        return _windows_affinity()[0].bit_count()
    return 0


def cpu_limits():
    """Return physical capacity, allowed logical CPUs, quota and topology validity."""
    logical = max(1, os.cpu_count() or 1)
    if (affinity := _affinity_cpu_count()) > 0:
        logical = min(logical, affinity)
    detected, quota = 0, 0
    try:
        if is_windows():
            detected = _windows_physical_cores()
        elif is_linux():
            detected, quota = _linux_physical_cores(), _linux_cpu_quota()
        elif is_macos():
            detected = _macos_physical_cores()
    except (OSError, AttributeError, ValueError):
        detected = 0
    known = detected > 0
    cores = min(logical, detected) if known else 1
    if quota > 0:
        cores = min(cores, max(1, int(quota)))
    return cores, logical, quota, known


def physical_core_count() -> int:
    """Usable physical-core capacity; one conservative core if topology is unknown."""
    return cpu_limits()[0]
