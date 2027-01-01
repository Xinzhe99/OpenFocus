"""Order focus-bracketed frames from near to far focus using EXIF metadata."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import json
import math
import os
import shutil
import struct
import subprocess
import threading
import time
from typing import List, Optional, Sequence, Tuple

from utils.logging_setup import get_logger

_log = get_logger(__name__)

@dataclass(frozen=True)
class FocusPosition:
    path: str
    step: Optional[float] = None
    near_step: Optional[float] = None
    infinity_step: Optional[float] = None
    distance_m: Optional[float] = None

_stack_files = ContextVar("openfocus_stack_files", default=())
_near_ends: dict = {}
_near_ends_lock = threading.Lock()
_EXIFTOOL_ARGUMENTS = 24000     # characters of file names in one call; Windows takes 32767 in all

class FocusProbeCancelled(InterruptedError):
    """The caller cancelled a focus metadata probe."""

def _check_cancelled(cancelled):
    if cancelled is not None and cancelled():
        raise FocusProbeCancelled("Focus metadata probe cancelled")

def _number(record: dict, *names: str) -> Optional[float]:
    for name in names:
        value = record.get(name)
        if value is None or isinstance(value, bool):
            continue
        try:
            return float(value)
        except (TypeError, ValueError, OverflowError):
            continue
    return None

def _ifd_entries(data: bytes | memoryview, offset: int, endian: str) -> List[Tuple[int, int, int, bytes | memoryview]]:
    if offset < 0 or offset + 2 > len(data):
        return []
    count = struct.unpack_from(f"{endian}H", data, offset)[0]
    if count > 4096 or offset + 2 + count * 12 > len(data):
        return []
    return [(*struct.unpack_from(f"{endian}HHI", data, offset + 2 + i * 12),
             data[offset + 10 + i * 12:offset + 14 + i * 12]) for i in range(count)]

_OM_NOTE_WINDOW = 256 * 1024
_OM_NOTE_LIMIT = 1024 * 1024
_OM_MARKER = b"OM SYSTEM\0\0\0"

def _parse_om_system_note(data: bytes | memoryview, base: int, path: str) -> Optional[FocusPosition]:
    header = base + len(_OM_MARKER)
    if (order := data[header:header + 2]) not in (b"II", b"MM"):
        return None
    endian = "<" if order == b"II" else ">"
    focus_ifd = next((base + struct.unpack(f"{endian}I", val)[0]
                      for tag, _t, count, val in _ifd_entries(data, header + 4, endian)
                      if tag == 0x2050 and count == 1), None)
    if focus_ifd is None:
        return None
    values = {tag: float(struct.unpack_from(f"{endian}{'h' if ftype == 8 else 'H'}", val)[0])
              for tag, ftype, count, val in _ifd_entries(data, focus_ifd, endian)
              if tag in (0x0301, 0x0303, 0x0304) and count == 1 and ftype in (3, 8)}
    if 0x0301 not in values:
        return None
    return FocusPosition(path=path, step=values[0x0301],
                         near_step=values.get(0x0304), infinity_step=values.get(0x0303))

def read_om_system_focus(path: str) -> Optional[FocusPosition]:
    """Focus steps from an OM SYSTEM ORF or JPEG's maker notes (no external tools)."""
    ext = os.path.splitext(path)[1].lower()
    if ext not in (".orf", ".jpg", ".jpeg"):
        return None
    try:
        with open(path, "rb") as handle:
            if ext != ".orf":
                data = handle.read(_OM_NOTE_LIMIT)
                base = data.find(_OM_MARKER)
                return _parse_om_system_note(data, base, path) if base >= 0 else None
            buf = bytearray(_OM_NOTE_WINDOW + len(_OM_MARKER) - 1)
            view = memoryview(buf)
            keep = total = 0
            while total < _OM_NOTE_LIMIT:
                room = min(_OM_NOTE_WINDOW, _OM_NOTE_LIMIT - total)
                n = handle.readinto(view[keep:keep + room])
                total += n
                valid = keep + n
                if (base := buf.find(_OM_MARKER, 0, valid)) >= 0:
                    focus = _parse_om_system_note(view[:valid], base, path)
                    if focus is not None or n < room or total == _OM_NOTE_LIMIT:
                        return focus
                    # The first marker wins even if its IFD extends into later windows.
                    note = b''.join((view[base:valid], handle.read(_OM_NOTE_LIMIT - total)))
                    return _parse_om_system_note(note, 0, path)
                if n < room:
                    return None
                # Carry only the bytes that could start a split marker.
                keep = len(_OM_MARKER) - 1
                view[:keep] = view[valid - keep:valid]
    except (OSError, ValueError):
        return None
    return None

def _norm_key(path: str) -> str:
    return os.path.normcase(os.path.abspath(path))

def _read_with_exiftool(paths: Sequence[str], *, cancelled=None) -> List[FocusPosition]:
    """Focus positions of all files, or nothing when one cannot be read."""
    groups, room = [], 0
    for path in paths:
        size = len(path.encode("utf-16-le", "surrogatepass")) // 2 + 3      # as Windows counts characters
        room -= size
        if not groups or room < 0:
            groups.append([])
            room = _EXIFTOOL_ARGUMENTS - size
        groups[-1].append(path)
    positions = []
    for group in groups:
        if not (part := _exiftool_positions(group, cancelled=cancelled)):
            return []
        positions += part
    return positions

def _exiftool_positions(paths: Sequence[str], *, cancelled=None) -> List[FocusPosition]:
    _check_cancelled(cancelled)
    if not (executable := shutil.which("exiftool") or shutil.which("exiftool.exe")):
        return []
    args = [executable, "-json", "-n", "-FocusStepCount", "-FocusStepInfinity",
            "-FocusStepNear", "-FocusDistance", "-FocusDistance2", "-SubjectDistance", "--", *paths]
    try:
        with subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as process:
            deadline = time.monotonic() + 60
            try:
                while True:
                    _check_cancelled(cancelled)
                    if (remaining := deadline - time.monotonic()) <= 0:
                        raise subprocess.TimeoutExpired(args, 60)
                    try:
                        stdout, _ = process.communicate(timeout=min(0.1, remaining) if cancelled is not None else remaining)
                        break
                    except subprocess.TimeoutExpired:
                        continue
            finally:
                if process.poll() is None:
                    process.kill()
                    process.communicate()
            _check_cancelled(cancelled)
            if process.returncode != 0:
                return []
    except FocusProbeCancelled:
        raise
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        _log.info("exiftool unavailable for focus ordering: %s", exc)
        return []
    try:
        records = json.loads(stdout)
    except (ValueError, RecursionError):
        return []
    if not isinstance(records, list):
        return []
    by_path = {_norm_key(r["SourceFile"]): r for r in records if isinstance(r, dict) and isinstance(r.get("SourceFile"), str)}
    positions = []
    for path in paths:
        if (record := by_path.get(_norm_key(path))) is None:
            return []
        step, near_step = _number(record, "FocusStepCount"), _number(record, "FocusStepNear")
        infinity_step = _number(record, "FocusStepInfinity")
        distance = _number(record, "FocusDistance", "FocusDistance2", "SubjectDistance")
        if distance is not None and distance <= 0:
            distance = math.inf if infinity_step is not None else None
        positions.append(FocusPosition(
            path=path, step=step if step is not None and math.isfinite(step) else None,
            near_step=near_step if near_step is not None and math.isfinite(near_step) else None,
            infinity_step=infinity_step if infinity_step is not None and math.isfinite(infinity_step) else None,
            distance_m=distance))
    return positions

def _steps_descend_toward_far(positions: Sequence[FocusPosition]) -> Optional[bool]:
    votes = {p.near_step > p.infinity_step for p in positions
             if p.near_step is not None and p.infinity_step is not None and p.near_step != p.infinity_step}
    if len(votes) == 1:
        return votes.pop()
    pairs = [(p.step, math.log(p.distance_m)) for p in positions
             if p.step is not None and p.distance_m is not None and math.isfinite(p.distance_m) and p.distance_m > 0]
    if len(pairs) < 2 or len({d for _, d in pairs}) < 2:
        return None
    mean_s, mean_d = sum(s for s, _ in pairs) / len(pairs), sum(d for _, d in pairs) / len(pairs)
    covariance = sum((s - mean_s) * (d - mean_d) for s, d in pairs)
    return None if covariance == 0 else covariance < 0

def _order(positions: Sequence[FocusPosition]) -> Tuple[Optional[List[str]], str]:
    if not all(p.step is not None for p in positions):
        return None, "some frames have no focus-step count"
    if len({p.step for p in positions}) < 2:
        return None, "every frame has the same focus step"
    if (descending := _steps_descend_toward_far(positions)) is None:
        return None, "focus-step direction unknown"
    return [p.path for p in sorted(positions, key=lambda p: p.step, reverse=descending)], ""

def _positions(paths, *, cancelled=None):
    native = []
    for path in paths:
        _check_cancelled(cancelled)
        native.append(read_om_system_focus(path))
        if native[-1] is None:      # rules out the native order, so ask exiftool before reading the rest
            break
    _check_cancelled(cancelled)
    if (len(native) == len(paths) and all(p is not None and p.step is not None for p in native)
            and _steps_descend_toward_far(native) is not None):
        return native, "OM SYSTEM focus steps"
    exif = _read_with_exiftool(paths, cancelled=cancelled)
    if len(exif) != len(paths):
        return [], None
    for index, (path, p) in enumerate(zip(paths, exif)):
        _check_cancelled(cancelled)
        if index >= len(native):
            complete = None not in (p.step, p.near_step, p.infinity_step)
            native.append(None if complete else read_om_system_focus(path))
        if p.step is None and native[index] is None:    # no reader knows this one, so there is no order to find
            break
    native += [None] * (len(paths) - len(native))
    return [FocusPosition(
        path=p.path, step=om.step if om is not None and om.step is not None else p.step,
        near_step=om.near_step if om is not None and om.near_step is not None else p.near_step,
        infinity_step=om.infinity_step if om is not None and om.infinity_step is not None else p.infinity_step,
        distance_m=p.distance_m) for om, p in zip(native, exif)], "EXIF focus steps (exiftool)"

def focus_near_end(paths: Sequence[str], *, cancelled=None) -> Optional[int]:
    """Return the nearest-focus endpoint in the given frame order, or None."""
    paths = list(paths)
    count = len(paths)
    _check_cancelled(cancelled)
    if count < 2 or not all(paths) or len(set(paths)) != count:
        return None
    positions, _ = _positions(paths, cancelled=cancelled)
    if not positions or not all(p.step is not None for p in positions) or len({p.step for p in positions}) < 2:
        return None
    if (descending := _steps_descend_toward_far(positions)) is None:
        return None
    nearness = [p.step if descending else -p.step for p in positions]
    order, rank, start = sorted(range(count), key=lambda i: nearness[i]), [0.0] * count, 0
    while start < count:
        stop = start
        while stop + 1 < count and nearness[order[stop + 1]] == nearness[order[start]]:
            stop += 1
        for k in range(start, stop + 1):
            rank[order[k]] = (start + stop) / 2.0
        start = stop + 1
    mean = (count - 1) / 2.0
    trend = sum((i - mean) * rank[i] for i in range(count))
    ordered_trend = sum((i - mean) * rank[k] for i, k in enumerate(order))
    if abs(trend) < 0.8 * ordered_trend:
        return None
    near, far = (0, count - 1) if trend < 0 else (count - 1, 0)
    return near if nearness[near] == nearness[order[-1]] and nearness[far] == nearness[order[0]] else None

def source_paths(frames) -> list:
    """The file that each frame comes from, or None."""
    from core.source_frames import _original_source
    originals = [_original_source(frame) for frame in frames]
    return [os.fspath(item) if isinstance(item, (str, os.PathLike)) else getattr(item, "path", None) for item in originals]

@contextmanager
def stack_files(paths):
    """Within it, photos that have lost their file are taken to come from ``paths``, which are in the order of the merge."""
    token = _stack_files.set(tuple(paths))
    try:
        yield
    finally:
        _stack_files.reset(token)

def frames_near_last(frames, *, cancelled=None) -> Optional[bool]:
    """Whether the last of these frames has the nearest focus, or None when their files cannot tell."""
    paths, known = source_paths(frames), _stack_files.get()
    if len(known) == len(paths):        # prepared photos and previews do not know their file
        paths = [path or other for path, other in zip(paths, known)]
    return files_near_last(paths, cancelled=cancelled)

def files_near_last(paths, *, cancelled=None) -> Optional[bool]:
    """Whether the last of these files has the nearest focus, or None when they cannot tell."""
    if not all(isinstance(path, str) and path for path in paths):
        return None
    try:
        stats = [os.stat(path) for path in paths]
    except OSError:
        return None
    # A stack is rendered many times and reading its files again can take seconds.
    key = tuple((path, stat.st_mtime_ns, stat.st_size) for path, stat in zip(paths, stats))
    with _near_ends_lock:
        known, near_end = key in _near_ends, _near_ends.get(key)
    if not known:
        near_end = focus_near_end(paths, cancelled=cancelled)
        with _near_ends_lock:
            while len(_near_ends) >= 8:
                _near_ends.pop(next(iter(_near_ends)))
            _near_ends[key] = near_end
    return None if near_end is None else near_end > 0

def order_by_focus(paths: Sequence[str], *, cancelled=None) -> Tuple[List[str], Optional[str]]:
    """Return `paths` near-to-far when EXIF focus steps allow it."""
    if len(paths := list(paths)) < 2:
        return paths, None
    positions, how = _positions(paths, cancelled=cancelled)
    if positions and (ordered := _order(positions)[0]) is not None:
        return ordered, how
    return paths, None

def order_items_by_focus(items, path_of, *, cancelled=None) -> list:
    """Return `items` near-to-far by the focus steps of their files, else as given."""
    items = list(items)
    paths = list(dict.fromkeys(path_of(item) for item in items))
    if len(paths) < 2 or not all(paths):
        return items
    ordered, how = order_by_focus(paths, cancelled=cancelled)
    if how is None:
        return items
    rank = {path: index for index, path in enumerate(ordered)}
    return sorted(items, key=lambda item: rank[path_of(item)])

def misplaced_focus_order(paths: Sequence[str]) -> Optional[List[str]]:
    """Return the near-to-far order of `paths` that run neither near-to-far nor far-to-near, else None."""
    if len(paths := list(paths)) < 3:
        return None
    positions, _how = _positions(paths)
    if not positions or (ordered := _order(positions)[0]) is None:
        return None
    steps = [p.step for p in positions]
    pairs = list(zip(steps, steps[1:]))
    return None if all(a <= b for a, b in pairs) or all(a >= b for a, b in pairs) else ordered
