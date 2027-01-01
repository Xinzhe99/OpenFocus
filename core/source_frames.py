"""Path-backed source frames, bounded display previews and byte-budgeted pixels.

Only explicit pixel consumers call resolve_frame. Metadata and display_image
never cause a full-resolution decode; transforms retain that separation.
"""
from collections import OrderedDict
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import cache, partial
import math
import os
import threading
import time
import weakref

import cv2
import numpy as np
from PIL import Image

from constants import RESOURCE_PREFERENCE_DEFAULT
from core._jpeg_fast_preview import fast_single_scan_jpeg_preview as _fast_single_scan_jpeg_preview
from core.frame_storage import is_mapped_frame, store_frame
from core._tiff_compat import TIFF_EXTENSIONS
from core.fusion_color import FusionColorTransform
from utils.image_utils import read_image_exif  # noqa: F401
from utils.logging_setup import get_logger

logger = get_logger(__name__)
PREVIEW_EDGE = 768
PREVIEW_DECODE_BUDGET = 32 * 1024 * 1024
_PREVIEW_WORKING_BYTES = 72 * 1024 * 1024
_JPEG_PREVIEW_WORKING_BYTES = 128 * 1024 * 1024
_DEFAULT_PIL_THUMBNAIL = Image.Image.thumbnail


class _UnavailablePreview(np.ndarray):
    """Diagnostic display pixels that must never enter an image algorithm."""

class FrameCache:
    """Strong references to decoded pixels, bounded by actual array bytes."""

    def __init__(self, max_bytes=None):
        self.max_bytes = 256 * 1024 ** 2 if max_bytes is None else max(0, int(max_bytes))
        self._last_adapted_max = self.max_bytes if max_bytes is None else None
        self.bytes, self._items, self._lock = 0, OrderedDict(), threading.RLock()

    def adapt_to_memory(self, snapshot=None) -> int:
        """Scale cache capacity to free RAM unless externally pinned."""
        if self._last_adapted_max != self.max_bytes:
            return self.max_bytes
        try:
            from core import resource_policy as policy
            snap = snapshot or policy.probe_memory()
            if not getattr(snap, 'ram_known', False):
                return self.max_bytes
            budget = policy.ram_budget(snap)
        except Exception:
            logger.debug('cache budget adaptation failed', exc_info=True)
            return self.max_bytes
        target = min(1024 * 1024 ** 2, max(min(64 * 1024 ** 2, budget // 2), budget // 5))
        with self._lock:
            if self._last_adapted_max == self.max_bytes:
                self.max_bytes = self._last_adapted_max = target
                self.make_room(0)
            return self.max_bytes

    def get(self, key):
        with self._lock:
            if (image := self._items.pop(key, None)) is not None:
                self._items[key] = image
                logger.debug('source cache hit bytes=%d entries=%d', self.bytes, len(self._items))
            return image

    def make_room(self, size):
        """Drop old cache owners before allocation; live consumers keep their views."""
        with self._lock:
            while self._items and self.bytes + size > self.max_bytes:
                _, removed = self._items.popitem(last=False)
                self.bytes -= removed.nbytes
                logger.debug('source cache eviction bytes=%d released=%d', self.bytes, removed.nbytes)

    def put(self, key, image, *, should_cancel=None):
        with self._lock:
            _check_resolution_cancel(should_cancel)
            if (previous := self._items.pop(key, None)) is not None:
                self.bytes -= previous.nbytes
            self.make_room(image.nbytes)
            if image.nbytes <= self.max_bytes:
                self._items[key] = image
                self.bytes += image.nbytes
            logger.debug('source cache fill bytes=%d budget=%d', self.bytes, self.max_bytes)

    def clear(self):
        with self._lock:
            self._items.clear()
            self.bytes = 0


SOURCE_CACHE = FrameCache()
PREVIEW_CACHE = FrameCache(64 * 1024 * 1024)
_retain_decoded_sources = ContextVar('retain_decoded_sources', default=True)
_store_resolved_frame = ContextVar('_store_resolved_frame', default=True)
_decoded_here: ContextVar[dict | None] = ContextVar('source_decoded_here', default=None)
_area_resizer = ContextVar('source_area_resizer', default=None)
_tiff_workers = ContextVar('source_tiff_workers', default=None)
_raw_develop_settings: ContextVar[object] = ContextVar('source_raw_develop_settings', default=None)
_raw_preview_open_tif: ContextVar[object] = ContextVar('source_raw_preview_open_tif', default=None)
_raw_preview_fallback_shape: ContextVar[tuple[int, int] | None] = ContextVar('source_raw_preview_fallback_shape', default=None)
_resolution_observer = None


def _active_raw_develop_settings():
    settings = _raw_develop_settings.get()
    if settings is None:
        from core.raw_develop import load_raw_develop_settings
        settings = load_raw_develop_settings()
    return settings


@contextmanager
def observe_resolved_frames(observer):
    """Observe borrowed pixels inside a heavy-job lease, including producer threads."""
    global _resolution_observer
    previous = _resolution_observer
    _resolution_observer = observer if previous is None else (lambda f, p: (previous(f, p), observer(f, p)))
    try:
        yield
    finally:
        _resolution_observer = previous


@contextmanager
def _contextvar_scope(var, value):
    token = var.set(value)
    try:
        yield
    finally:
        var.reset(token)


def source_area_resizer(backend):
    return _contextvar_scope(_area_resizer, backend)


def source_tiff_workers(maxworkers):
    return _contextvar_scope(_tiff_workers, maxworkers)

class DecodeBreakdown:
    """Thread-safe io_decode sub-stage accumulator: metadata, decompression, copies."""

    PHASES = ('file_open_meta', 'pixel_decompress', 'dtype_copy')

    def __init__(self):
        self._lock, self._seconds = threading.Lock(), dict.fromkeys(self.PHASES, 0.0)

    def add(self, phase, seconds):
        with self._lock:
            self._seconds[phase] += seconds

    def report(self) -> dict:
        with self._lock:
            return {f'{phase}_ms': round(seconds * 1000.0, 3) for phase, seconds in self._seconds.items()}


_decode_breakdown = ContextVar('source_decode_breakdown', default=None)


@contextmanager
def decode_breakdown():
    """Collect io_decode sub-stage timings for every source resolved in this context.

    The accumulator is copied into the worker contexts of ``resolve_frames_in_order``,
    so parallel resolution reports its phases too.
    """
    state = DecodeBreakdown()
    token = _decode_breakdown.set(state)
    try:
        yield state
    finally:
        _decode_breakdown.reset(token)


def _record_decode_phase(phase, started):
    state = _decode_breakdown.get()
    if state is not None:
        state.add(phase, time.perf_counter() - started)


def without_source_cache_growth():
    return _contextvar_scope(_retain_decoded_sources, False)


def without_storing_resolved_frames(): return _contextvar_scope(_store_resolved_frame, False)


def decoding_each_source_once():
    """While this is active, a photo that is resolved twice, such as with and without a repair, is decoded once."""
    return _contextvar_scope(_decoded_here, {})


_decode_condition = threading.Condition()
_active_decodes = 0
_decode_draining = False


@contextmanager
def _admit_source_decode(required, should_cancel=None):
    """Reclaim cached pixels or drain other native decodes under pressure."""
    from core.raw_sessions import admit_releasing_kept
    from core.resource_policy import ResourceLimitError, probe_memory, require_memory
    global _active_decodes, _decode_draining
    with _decode_condition:
        while True:
            _check_resolution_cancel(should_cancel)
            if _decode_draining:
                _decode_condition.wait(.05)
                continue
            try:
                require_memory(required, snapshot=probe_memory())
            except ResourceLimitError:
                SOURCE_CACHE.clear()
                try:
                    admit_releasing_kept(lambda: require_memory(required, snapshot=probe_memory()))
                except ResourceLimitError:
                    if not _active_decodes:
                        raise
                    _decode_draining = True
                    try:
                        while _active_decodes:
                            _check_resolution_cancel(should_cancel)
                            _decode_condition.wait(.05)
                    finally:
                        _decode_draining = False
                        _decode_condition.notify_all()
                    continue
            _active_decodes += 1
            break
    try:
        yield
    finally:
        with _decode_condition:
            _active_decodes -= 1
            _decode_condition.notify_all()


def _scaled_size(width, height, edge=PREVIEW_EDGE):
    factor = min(1.0, edge / max(width, height))
    return max(1, round(width * factor)), max(1, round(height * factor))


def _orient_dims(width, height, orientation):
    return (height, width) if orientation in (5, 6, 7, 8) else (width, height)


def _ensure_unchanged(path, expected, msg='Source changed since it was opened; reopen the stack'):
    if _fingerprint(path) != expected:
        raise OSError(f'{msg}: {path}')


def _preview_sharpness(image):
    if image is None or isinstance(image, _UnavailablePreview) or (image.ndim == 3 and image.shape[2] == 4):
        return None
    h, w = image.shape[:2]
    if h <= 0 or w <= 0:
        return None
    small = cv2.resize(image, _scaled_size(w, h, 320.0), interpolation=cv2.INTER_AREA) if max(h, w) > 320 else image
    return float(cv2.Laplacian(small if small.ndim == 2 else cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


_UNSET = object()


class PreviewPixels:
    """A preview's disk lifetime without pinning its pixel allocation."""

    def __init__(self, image):
        from core.frame_storage import (
            _file_key, _frame_file, _release_file_owner, _storage_error,
            scratch_directory, select_scratch, track_temp_file, write_frame,
        )
        with scratch_directory():
            directory = select_scratch(image.nbytes)
            try:
                fd, self.path = _frame_file(directory, image.nbytes, prefix='openfocus-preview-')
            except OSError as exc:
                raise _storage_error(directory, image.nbytes, exc) from exc
            self.shape, self.dtype = image.shape, image.dtype
            try:
                with os.fdopen(fd, 'wb', buffering=0) as stream:
                    write_frame(stream.fileno(), image)
            except BaseException as exc:
                _release_file_owner(_file_key(self.path))
                if isinstance(exc, OSError):
                    raise _storage_error(directory, image.nbytes, exc) from exc
                raise
            track_temp_file(self, self.path)
        self._sharpness = _UNSET

    @property
    def sharpness(self):
        """Laplacian score of the preview; computed on first use, never on the open path."""
        if self._sharpness is _UNSET:
            self._sharpness = _preview_sharpness(self.get())
        return self._sharpness

    @property
    def nbytes(self):
        return math.prod(self.shape) * self.dtype.itemsize

    def get(self):
        image = PREVIEW_CACHE.get(self.path)
        if image is None:
            image = np.fromfile(self.path, dtype=self.dtype).reshape(self.shape)
            PREVIEW_CACHE.put(self.path, image)
        return image


def store_preview(image):
    if isinstance(image, PreviewPixels) or image is None:
        return image
    stored = PreviewPixels(image)
    PREVIEW_CACHE.put(stored.path, image)
    return stored


def with_preview(frame, preview, shape=None):
    return replace(frame, preview=store_preview(preview), shape=frame.shape if shape is None else shape)


def preview_ready(frame):
    return not isinstance(frame, SourceFrame) or frame.preview is not None


def _check_resolution_cancel(should_cancel):
    if should_cancel is not None and should_cancel():
        from core.registration import RegistrationCancelled
        raise RegistrationCancelled()


def _check_preview_cancel(should_cancel):
    if should_cancel is not None and should_cancel(): raise InterruptedError('Source preview cancelled')


def ensure_preview(frame, should_cancel=None):
    _check_preview_cancel(should_cancel)
    if isinstance(frame, ProcessedFrame):
        return _small(resolve_frame(frame, should_cancel=should_cancel))
    if not isinstance(frame, SourceFrame):
        return frame
    if frame.preview is None and not _fast_single_scan_jpeg_preview(frame, should_cancel):
        from core.image_loader import is_raw_source
        _ensure_unchanged(frame.path, frame.fingerprint, 'Source changed since it was opened')
        if is_raw_source(frame.path):
            if getattr(frame, '_raw_develop_dirty', False):
                h, w = _orient_dims(*(frame.native_shape or frame.shape)[:2], frame.orientation)
                object.__setattr__(frame, 'preview_is_available', False)
                return _unavailable_preview(w, h)
            return scan_raw_preview(frame, should_cancel=should_cancel)
        loaded = scan_source(frame.path, frame.scale, linear=False, page_index=frame.page, should_cancel=should_cancel)[0]
        if loaded.fingerprint != frame.fingerprint:
            raise OSError(f'Source changed since it was opened: {frame.path}')
        for operation in frame.transforms:
            loaded = transform_frame(loaded, operation['operation'], **{k: v for k, v in operation.items() if k != 'operation'})
        _check_preview_cancel(should_cancel)
        for attr in ('preview', 'preview_is_available', 'preview_is_display'):
            object.__setattr__(frame, attr, getattr(loaded, attr))
    return frame.preview.get() if isinstance(frame.preview, PreviewPixels) else frame.preview


def ensure_display_preview(frame, should_cancel=None):
    """Recover one selected RAW display after bounded embedded previews fail."""
    preview = ensure_preview(frame, should_cancel=should_cancel)
    if not isinstance(frame, SourceFrame) or frame.preview_is_available or (image := _decode_raw_preview(frame, should_cancel, develop=True)) is None:
        return preview
    stored = store_preview(image)
    _check_preview_cancel(should_cancel)
    frame._set_raw_develop_preview(stored)
    return image


def _fingerprint(path):
    stat = os.stat(path)
    return stat.st_size, stat.st_mtime_ns


@cache
def _windows_file_change_clock():
    import ctypes
    from msvcrt import get_osfhandle

    class FileBasicInfo(ctypes.Structure):
        _fields_ = [('creation', ctypes.c_int64), ('access', ctypes.c_int64),
                    ('write', ctypes.c_int64), ('change', ctypes.c_int64), ('attributes', ctypes.c_uint32)]
    get_info = ctypes.WinDLL('kernel32').GetFileInformationByHandleEx
    get_info.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32)
    get_info.restype = ctypes.c_int

    def change_time(fd):
        info = FileBasicInfo()
        return info.change if get_info(get_osfhandle(fd), 0, ctypes.byref(info), ctypes.sizeof(info)) else 0
    return change_time


def _file_generation(stream):
    fd = stream.fileno()
    stat = os.fstat(fd)
    change = _windows_file_change_clock()(fd) if os.name == 'nt' else stat.st_ctime_ns
    return (stat.st_size, stat.st_mtime_ns, stat.st_dev, stat.st_ino, change) if (stat.st_ino and change) else None


@cache
def _windows_trusted_root(root):
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL('kernel32', use_last_error=True)
    k32.GetDriveTypeW.argtypes, k32.GetDriveTypeW.restype = (wintypes.LPCWSTR,), wintypes.UINT
    k32.GetVolumeInformationW.argtypes = (
        wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(wintypes.DWORD),
        ctypes.POINTER(wintypes.DWORD), wintypes.LPWSTR, wintypes.DWORD)
    k32.GetVolumeInformationW.restype = wintypes.BOOL
    name = ctypes.create_unicode_buffer(26)
    try:
        return bool(k32.GetDriveTypeW(root) == 3 and k32.GetVolumeInformationW(root, None, 0, None, None, None, name, 26)
                    and name.value.strip().upper() == 'NTFS')
    except OSError:
        return False


def _windows_change_time_trusted(path):
    return _windows_trusted_root(os.path.splitdrive(os.path.abspath(path))[0] + os.sep)


def _file_generation_at(path):
    if os.name == 'nt' and not _windows_change_time_trusted(path):
        return None
    try:
        with open(path, 'rb') as stream:
            return _file_generation(stream)
    except OSError:
        return None


def _small(image, edge=PREVIEW_EDGE):
    h, w = image.shape[:2]
    return cv2.resize(image, _scaled_size(w, h, edge), interpolation=cv2.INTER_AREA) if max(h, w) > edge else np.ascontiguousarray(image)


def _orient(image, orientation):
    from core.image_loader import _EXIF_TRANSFORMS
    transform = _EXIF_TRANSFORMS.get(orientation)
    result = np.ascontiguousarray(transform(image)) if transform else image
    return result.view(_UnavailablePreview) if isinstance(image, _UnavailablePreview) else result


def _unavailable_preview(width, height):
    tw, th = _scaled_size(width, height)
    preview = np.full((th, tw, 3), 32, np.uint8)
    l, t, r, b = tw // 4, th // 4, max(tw // 4, tw - tw // 4 - 1), max(th // 4, th - th // 4 - 1)
    cv2.rectangle(preview, (l, t), (r, b), (120, 120, 120), 1)
    cv2.line(preview, (l, t), (r, b), (210, 210, 210), 1)
    cv2.line(preview, (l, b), (r, t), (210, 210, 210), 1)
    return preview.view(_UnavailablePreview)



def _operation(image, operation):
    kind = operation['operation']
    if kind == 'rotate':
        return cv2.rotate(image, operation['code'])
    if kind == 'flip':
        return cv2.flip(image, operation['code'])
    if kind == 'resize':
        return cv2.resize(image, (operation['width'], operation['height']), interpolation=cv2.INTER_AREA)
    raise ValueError(f'Unknown source transform: {kind}')


_source_lifetime_lock = threading.RLock()
_source_lifetime_counts = {}
_source_lifetime_entries = {}
_retired_source_groups = []


# Frames register a normalized abspath without resolving symlinks; entries are
# canonicalized with realpath only while a retired group needs matching, then
# demoted back to raw keys once no cleanup is pending.
class _SourceLifetimeEntry:
    __slots__ = ('raw', 'key', 'count')

    def __init__(self, raw, key):
        self.raw = raw
        self.key = key
        self.count = 0


def _source_lifetime_key(path):
    return os.path.normcase(os.path.realpath(os.path.abspath(os.fspath(path))))


def _source_lifetime_raw_key(path):
    return os.path.normcase(os.path.abspath(os.fspath(path)))


def _register_source_lifetime(path):
    raw = _source_lifetime_raw_key(path)
    with _source_lifetime_lock:
        entry = _source_lifetime_entries.get(raw)
        if entry is None:
            key = _source_lifetime_key(raw) if _retired_source_groups else raw
            entry = _SourceLifetimeEntry(raw, key)
            _source_lifetime_entries[raw] = entry
        _source_lifetime_counts[entry.key] = _source_lifetime_counts.get(entry.key, 0) + 1
        entry.count += 1
    return entry


def _canonicalize_source_lifetimes_locked():
    resolved = [(entry, _source_lifetime_key(entry.raw)) for entry in _source_lifetime_entries.values()]
    counts = {}
    for entry, key in resolved:
        entry.key = key
        counts[key] = counts.get(key, 0) + entry.count
    _source_lifetime_counts.clear()
    _source_lifetime_counts.update(counts)


def _demote_source_lifetimes_locked():
    counts = {}
    for entry in _source_lifetime_entries.values():
        entry.key = entry.raw
        counts[entry.key] = counts.get(entry.key, 0) + entry.count
    _source_lifetime_counts.clear()
    _source_lifetime_counts.update(counts)


def _release_source_lifetime(entry):
    callbacks = []
    with _source_lifetime_lock:
        entry.count -= 1
        key = entry.key
        remaining = _source_lifetime_counts[key] - 1
        if remaining:
            _source_lifetime_counts[key] = remaining
        else:
            del _source_lifetime_counts[key]
        if entry.count == 0:
            _source_lifetime_entries.pop(entry.raw, None)
        if _retired_source_groups:
            for group in tuple(_retired_source_groups):
                if not any(_source_lifetime_counts.get(item, 0) for item in group[0]):
                    _retired_source_groups.remove(group)
                    callbacks.append(group[1])
            if not _retired_source_groups:
                _demote_source_lifetimes_locked()
    for callback in callbacks:
        callback()


def retire_owned_files(paths, cleanup):
    keys = frozenset(_source_lifetime_key(path) for path in paths)
    with _source_lifetime_lock:
        if _source_lifetime_entries and not _retired_source_groups:
            _canonicalize_source_lifetimes_locked()
        if any(_source_lifetime_counts.get(path, 0) for path in keys):
            _retired_source_groups.append((keys, cleanup))
            return
        if _source_lifetime_entries and not _retired_source_groups:
            _demote_source_lifetimes_locked()
    cleanup()


class _FrameViewMixin:
    @property
    def ndim(self):
        return len(self.shape)

    @property
    def size(self):
        return math.prod(self.shape)

    @property
    def nbytes(self):
        return self.size * self.dtype.itemsize

    def __array__(self, dtype=None, copy=None):
        image = self.full_resolution()
        return np.array(image, dtype=dtype, copy=True) if copy else np.asarray(image, dtype=dtype)

    def __getitem__(self, item):
        return self.full_resolution()[item]

    def copy(self):
        return store_frame(self.full_resolution())


def _store_in_resolution_cache(cache, frame, image, should_cancel):
    if cache is not None and _store_resolved_frame.get():
        stored = cache.put(frame, image, should_cancel=should_cancel)
        if stored is not None:
            _check_resolution_cancel(should_cancel)
            return stored
    return None


@dataclass(frozen=True, eq=False)
class SourceFrame(_FrameViewMixin):
    path: str
    page: int
    shape: tuple
    dtype: np.dtype
    preview: object
    fingerprint: tuple
    scale: float = 1.0
    orientation: int = 1
    transforms: tuple = ()
    linear_metadata: object = None
    preview_is_display: bool = False
    native_shape: tuple = ()
    preview_is_available: bool = True
    grayscale: bool = False
    raw_sensor_shape: tuple = ()
    _rgb_tiff_offset: int | None = None
    _rgb_tiff_generation: tuple | None = None
    _direct_tiff_hint: tuple | None = None
    _jpeg_components: int = 0
    _jpeg_single_scan: bool = False
    _tiff_strip_bytes: int = 0
    _raw_kind: str = ""
    _raw_develop_dirty: bool = False
    _raw_develop_override: object = None
    _without_defects: tuple | None = None      # see note_no_defects

    def __post_init__(self):
        weakref.finalize(self, _release_source_lifetime, _register_source_lifetime(self.path))

    def __copy__(self):
        return replace(self)

    def __deepcopy__(self, memo):
        copied = replace(self)
        memo[id(self)] = copied
        return copied

    def _set_raw_develop_preview(self, stored):
        available = stored is not None
        for attr, val in (('preview_is_display', available), ('preview_is_available', available),
                          ('_raw_develop_dirty', not available), ('preview', stored)):
            object.__setattr__(self, attr, val)

    def validate_source(self):
        if self._rgb_tiff_offset is not None:
            with open(self.path, 'rb') as stream:
                self._validate_direct_tiff_stream(stream)
            return
        _ensure_unchanged(self.path, self.fingerprint)

    def _validate_direct_tiff_stream(self, stream):
        if _file_generation(stream) != self._rgb_tiff_generation:
            raise OSError(f'Source changed since it was opened; reopen the stack: {self.path}')

    @contextmanager
    def _open_direct_tiff(self):
        with open(self.path, 'rb') as stream:
            self._validate_direct_tiff_stream(stream)
            yield stream
            self._validate_direct_tiff_stream(stream)

    def _source_cache_key(self):
        return (self.path, self.page, self.fingerprint, self.scale,
                tuple(tuple(sorted(op.items())) for op in self.transforms),
                self.linear_metadata, tuple(self.shape),
                tuple(vars(self._raw_develop_override).items()) if self._raw_develop_override else None)

    def _develops_on_gpu(self):
        """Whether these pixels may differ from LibRaw's by rounding, which exact alignments must not meet."""
        from core.image_loader import is_raw_source
        from core.raw_gpu_develop import enabled
        return enabled() and is_raw_source(self.path)

    def _developed_photos(self):
        """Pictures that the running fusion keeps for its next pass, if it develops this photo on the GPU."""
        from core.image_loader import is_raw_source
        from core.raw_gpu_develop import developed_photos
        return developed_photos() if is_raw_source(self.path) else None

    def _source_cache_get(self):
        key = self._source_cache_key()
        if (hit := SOURCE_CACHE.get(key)) is None and self._develops_on_gpu():
            hit = SOURCE_CACHE.get(('gpu', key))
        return hit

    def cached_pixels(self):
        self.validate_source()
        return self._source_cache_get()

    def _lookup_cached(self, cache, should_cancel):
        hit = cache.get(self, should_cancel=should_cancel) if cache is not None else None
        return hit if hit is not None else self._source_cache_get()

    def full_resolution(self, *, should_cancel=None):
        _check_resolution_cancel(should_cancel)
        if self._rgb_tiff_offset is not None:
            with self._open_direct_tiff() as stream:
                image = np.memmap(stream, mode='r', offset=self._rgb_tiff_offset, dtype=self.dtype, shape=self.shape)[..., ::-1]
            _check_resolution_cancel(should_cancel)
            return image
        self.validate_source()
        from core import frame_resolution_cache as _resolution_cache
        cache = _resolution_cache.current()
        if (cached := self._lookup_cached(cache, should_cancel)) is not None:
            _check_resolution_cancel(should_cancel)
            return cached
        store_result = _store_resolved_frame.get()
        key = self._source_cache_key() if (_retain_decoded_sources.get() and store_result and not getattr(cache, 'read_only', False)) else None
        if key is not None:
            key = ('gpu', key) if self._develops_on_gpu() else key
            SOURCE_CACHE.make_room(self.nbytes)
        if (kept := self._developed_photos()) is not None and (image := kept.get(self._source_cache_key())) is not None:
            _check_resolution_cancel(should_cancel)
            return image
        decoded = _decoded_here.get()
        if decoded is not None and (image := decoded.get(self._source_cache_key())) is not None:
            return image
        with _admit_source_decode(frame_resolution_bytes(self), should_cancel):
            image = self._decode(key, cache if store_result else None, should_cancel)
        if kept is not None:
            kept.offer(self._source_cache_key(), image)
        if decoded is not None:
            decoded[self._source_cache_key()] = image
        return image

    def _mapped_jpeg_pixels(self, should_cancel):
        from core import frame_resolution_cache
        from core.frame_storage import create_frame, frame_region
        from core.image_loader import _decode_jpeg_bgr_into
        from core.registration import RegistrationCancelled
        from utils.logging_setup import log_operation
        from utils.performance_profile import current as current_profile
        _check_resolution_cancel(should_cancel)
        self.validate_source()
        if (cached := self._lookup_cached(frame_resolution_cache.current(), should_cancel)) is not None:
            return cached
        with _admit_source_decode(_jpeg_scanline_workspace_bytes(self), should_cancel), \
                log_operation('source_decode', path=self.path, page=self.page, scale=self.scale, cancel_on=(RegistrationCancelled,)), \
                current_profile().stage('source_decode'):
            image = create_frame(self.shape, self.dtype)
            with frame_region(image, write=True, writeback=True) as destination:
                _check_resolution_cancel(should_cancel)
                decoded = _decode_jpeg_bgr_into(self.path, self.fingerprint[0], destination)
            _check_resolution_cancel(should_cancel)
            self.validate_source()
            return image if decoded else None

    def _decode(self, key, cache, should_cancel=None):
        from core.image_loader import _downscale_page, decode_image, decode_tiff_page, is_raw_source, is_scaled_jpeg, linear_raw_metadata_matches
        from core.registration import RegistrationCancelled
        from utils.logging_setup import log_operation
        from utils.performance_profile import current as current_profile
        with log_operation('source_decode', path=self.path, page=self.page, scale=self.scale, cancel_on=(RegistrationCancelled,)), \
                current_profile().stage('source_decode'):
            scaled_at_decode, started = False, time.perf_counter()
            if self.linear_metadata is not None:
                from utils.linear_dng import load_linear_raw
                image, metadata = load_linear_raw(self.path, scale_factor=self.scale)
                _check_resolution_cancel(should_cancel)
                if not linear_raw_metadata_matches(metadata, self.linear_metadata):
                    raise ValueError(f'Camera calibration changed: {self.path}')
            elif is_raw_source(self.path):
                image = decode_image(self.path, allow_transparent_png=True, scale_factor=self.scale,
                                     raw_develop_settings=(self._raw_develop_override or _active_raw_develop_settings()))
                scaled_at_decode = 0 < self.scale <= 1
            elif os.path.splitext(self.path)[1].lower() in TIFF_EXTENSIONS:
                image = decode_tiff_page(self.path, self.page, preserve_grayscale=self.ndim == 2, maxworkers=_tiff_workers.get())
            else:
                kw = {'preserve_grayscale': self.ndim == 2}
                if is_scaled_jpeg(self.path, self.scale):
                    kw.update(scale_factor=self.scale, area_resizer=_area_resizer.get())
                    scaled_at_decode = True
                else:
                    kw['allow_transparent_png'] = True
                image = decode_image(self.path, **kw)
            _record_decode_phase('pixel_decompress', started)
            _check_resolution_cancel(should_cancel)
            if image is None:
                raise ValueError(f'Could not decode source: {self.path}')
            started = time.perf_counter()
            if self.shape[-1] == 4 and image.ndim == 3 and image.shape[2] == 3:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
                _check_resolution_cancel(should_cancel)
            if self.linear_metadata is None and self.scale != 1 and not scaled_at_decode:
                image = _downscale_page(image, self.scale, _area_resizer.get())
                _check_resolution_cancel(should_cancel)
            for operation in self.transforms:
                _check_resolution_cancel(should_cancel)
                image = _operation(image, operation)
                _check_resolution_cancel(should_cancel)
            _record_decode_phase('dtype_copy', started)
            if image.shape != self.shape or image.dtype != self.dtype:
                raise ValueError(f'Source header does not match decoded pixels: {self.path}: {image.shape}/{image.dtype}, expected {self.shape}/{self.dtype}')
            _check_resolution_cancel(should_cancel)
            _ensure_unchanged(self.path, self.fingerprint, 'Source changed while decoding; reopen the stack')
            if (stored := _store_in_resolution_cache(cache, self, image, should_cancel)) is not None:
                return stored
            if key is not None and _store_resolved_frame.get():
                SOURCE_CACHE.put(key, image, should_cancel=should_cancel)
            _check_resolution_cancel(should_cancel)
            return image


def _match_alignment_processor(processor):
    from core import openfocus_alignment as _oa
    from core.registration import PerspectiveWarp, _ORIGINAL_PERSPECTIVE_CALL
    if isinstance(processor, PerspectiveWarp) and PerspectiveWarp.__call__ is _ORIGINAL_PERSPECTIVE_CALL:
        return 'perspective', processor, None, None
    if isinstance(processor, partial):
        kw = processor.keywords
        transform = kw.get('transform')
        if processor.func in (_oa.apply_alignment, _oa._ORIGINAL_APPLY_ALIGNMENT) and isinstance(transform, _oa.AlignmentTransform):
            return 'alignment', transform, kw.get('interpolation'), kw.get('should_cancel')
        if processor.func in (_oa.apply_translation, _oa._ORIGINAL_APPLY_TRANSLATION) and isinstance(transform, _oa.TranslationTransform):
            return 'translation', transform, None, kw.get('should_cancel')
    return None


@dataclass(frozen=True, eq=False)
class ProcessedFrame(_FrameViewMixin):
    """Repeatable per-frame processing, resolved only by a pixel consumer."""
    source: object
    processor: object
    shape: tuple
    dtype: np.dtype
    should_cancel: object = None
    scratch_bytes: int = 0
    store_source: bool = True

    @property
    def linear_metadata(self):
        return getattr(self.source, 'linear_metadata', None)

    @property
    def preview_is_display(self):
        return False

    @property
    def preview_is_available(self):
        return True

    def full_resolution(self, *, should_cancel=None, cache_result=True):
        from core.registration import RegistrationCancelled

        def cancelled():
            return (should_cancel is not None and should_cancel()) or (self.should_cancel is not None and self.should_cancel())
        if cancelled():
            raise RegistrationCancelled()
        from core import frame_resolution_cache as _resolution_cache
        from core.frame_storage import scratch_directory
        cache = _resolution_cache.current() if cache_result else None
        with scratch_directory():
            select_frame_scratch((self,), should_cancel=cancelled)
            if cache is not None and (hit := cache.get(self, should_cancel=cancelled)) is not None:
                _check_resolution_cancel(cancelled)
                return hit
            image = None
            if isinstance(self.processor, partial) and self.processor.func is _crop_pixels:
                kw = self.processor.keywords
                image = _try_resolve_region_direct(self.source, kw['x'], kw['y'], kw['width'], kw['height'],
                                                   channels=kw.get('channels'), should_cancel=cancelled)
            if image is None:
                from core.resource_policy import frame_ram_budget, probe_memory, ram_ceiling, require_memory
                required = frame_resolution_bytes(self)
                jpeg_warp, jpeg_exposure = _is_mappable_jpeg_warp(self), _can_map_exposure(self)
                snapshot = probe_memory() if jpeg_warp or jpeg_exposure else None
                mapped = snapshot is not None and (
                    required > ram_ceiling(snapshot) or (getattr(cache, 'read_only', False) and required > frame_ram_budget(snapshot)))
                if mapped and jpeg_warp:
                    if (source := self.source._mapped_jpeg_pixels(cancelled)) is not None:
                        if _resolution_observer is not None:
                            _resolution_observer(self.source, source)
                        image = self.processor._call_mapped_jpeg(self.source, source, should_cancel=cancelled)
                        del source
                    else:
                        snapshot = None
                if image is None:
                    mapped_exposure = mapped and jpeg_exposure
                    if required and not mapped_exposure:
                        require_memory(required, snapshot)
                    image = self._resolve_and_process(cancelled, mapped_exposure)
            if cancelled():
                raise RegistrationCancelled()
            if image.shape != self.shape or image.dtype != self.dtype:
                raise ValueError('Processed frame does not match its declared shape/dtype')
            if (stored := _store_in_resolution_cache(cache, self, image, cancelled)) is not None:
                return stored
        _check_resolution_cancel(cancelled)
        return image

    def _resolve_and_process(self, cancelled, mapped_exposure):
        from core.resource_policy import ResourceLimitError, require_memory
        with _contextvar_scope(_store_resolved_frame, _store_resolved_frame.get() and self.store_source):
            if isinstance(self.source, (SourceFrame, ProcessedFrame)):
                image = self.source.full_resolution(should_cancel=cancelled)
                if _resolution_observer is not None:
                    _resolution_observer(self.source, image)
            else:
                image = resolve_frame(self.source, should_cancel=cancelled)
        _check_resolution_cancel(cancelled)
        if self.scratch_bytes and not mapped_exposure:
            try:
                require_memory(self.scratch_bytes)
            except ResourceLimitError:
                if _is_mappable_jpeg_warp(self):
                    return self.processor._call_mapped_jpeg(self.source, image, should_cancel=cancelled)
                if not _can_map_exposure(self):
                    raise
                mapped_exposure = True
        if mapped_exposure:
            if self.processor.gain == 1.0:
                return image
            from core.frame_storage import frame_region
            require_memory(_exposure_workspace_bytes(self.source))
            with frame_region(image) as borrowed:
                matched = self.processor._apply(borrowed, cancelled, mapped=True)
                return image if matched is borrowed else matched
        if isinstance(self.processor, FusionColorTransform):
            return self.processor(image, should_cancel=cancelled)
        from core import openfocus_alignment as _oa
        from core.registration import _merge_cancel_callbacks
        direct_tiff = is_direct_rgb_tiff(self.source)
        if (warp := _match_alignment_processor(self.processor)) is not None:
            kind, target_obj, interp, proc_cancel = warp
            if kind == 'perspective' and (direct_tiff or getattr(target_obj.source, 'digest_kind', None) == 'file'):
                return target_obj.call_with_source(self.source, image, should_cancel=cancelled)
            if kind == 'alignment' and self.processor.func is _oa._ORIGINAL_APPLY_ALIGNMENT and (direct_tiff or target_obj.source.digest_kind == 'file'):
                return _oa._apply_alignment_for_source(self.source, image, target_obj, interpolation=interp,
                                                       should_cancel=_merge_cancel_callbacks(cancelled, proc_cancel))
            if kind == 'translation' and self.processor.func is _oa._ORIGINAL_APPLY_TRANSLATION and (direct_tiff or target_obj.source.digest_kind == 'file'):
                return _oa.apply_translation(image, target_obj, source=self.source,
                                             should_cancel=_merge_cancel_callbacks(cancelled, proc_cancel))
        return self.processor(image)


def _is_mappable_jpeg_warp(frame):
    from core.registration import PerspectiveWarp, _ORIGINAL_PERSPECTIVE_CALL
    if type(frame) is not ProcessedFrame or not isinstance(frame.processor, PerspectiveWarp):
        return False
    source = frame.source
    return (PerspectiveWarp.__call__ is _ORIGINAL_PERSPECTIVE_CALL
            and type(source) is SourceFrame and source._jpeg_single_scan
            and source._jpeg_components == 3 and source.scale == 1.0 and not source.transforms
            and source.orientation == 1 and source.dtype == np.uint8
            and source.shape == source.native_shape and source.shape[2:] == (3,))


def _can_map_exposure(frame):
    return (type(frame.processor) is _ExposureGain and not frame.processor.normalize
            and _is_mappable_jpeg_warp(frame.source))


@dataclass(frozen=True, eq=False)
class TileExposureCache:
    frames: list
    gains: tuple[float | tuple[float, float, float], ...] | None
    options: tuple = ()

    def __iter__(self):
        return iter(self.frames)


@dataclass(frozen=True, eq=False)
class NativePreparedCache:
    frames: list
    sources: tuple
    options: tuple
    valid_mask: np.ndarray | None = None
    gains: tuple | None = None

    def __iter__(self):
        return iter(self.frames)

    @staticmethod
    def source_identities(frames, should_cancel):
        identities = []
        for frame in frames:
            _check_resolution_cancel(should_cancel)
            source = _original_source(frame)
            if not isinstance(source, SourceFrame):
                return None
            source.validate_source()
            with open(source.path, 'rb') as stream:
                generation = _file_generation(stream)
            if generation is None:
                return None
            if generation[:2] != source.fingerprint:
                raise OSError(f'Source changed since it was opened; reopen the stack: {source.path}')
            identities.append((source.path, (source._source_cache_key(), frame.shape, frame.dtype.str), generation))
        return tuple(identities)

    def matches(self, sources):
        if sources is None or len(sources) != len(self.sources):
            return False
        same_sources = True
        for (path, key, generation), (_, saved_key, saved_generation) in zip(sources, self.sources):
            if key != saved_key:
                same_sources = False
            elif generation != saved_generation:
                raise OSError(f'Source changed since it was prepared; reopen the stack: {path}')
        return same_sources


def _resolve_static_view(frame, arr, source_to_validate, label, should_cancel):
    _check_resolution_cancel(should_cancel)
    _check_resolution_cancel(frame.should_cancel)
    validate_frame_source(source_to_validate)
    if arr.shape != frame.shape or arr.dtype != frame.dtype:
        raise ValueError(f'{label} does not match its declared shape/dtype')
    view = arr.view()
    view.setflags(write=False)
    return view


@dataclass(frozen=True, eq=False)
class PreparedFrame(ProcessedFrame):
    original: SourceFrame | None = None
    made_from: object = None        # the lazy photo with its alignment and other steps

    def full_resolution(self, *, should_cancel=None, cache_result=True):
        return _resolve_static_view(self, self.source, self, 'Prepared frame', should_cancel)


@dataclass(frozen=True, eq=False)
class RepairedFrame(ProcessedFrame):
    """A photo without its hot pixels, to be aligned like the photo from the file (``utils/_repaired_photos.py``)."""


@dataclass(frozen=True, eq=False)
class RetainedFrame(ProcessedFrame):
    pixels: object = None

    def full_resolution(self, *, should_cancel=None, cache_result=True):
        return _resolve_static_view(self, self.pixels, self.source, 'Retained frame', should_cancel)


def _underlying_pixels(frame):
    return frame.source if isinstance(frame, PreparedFrame) else frame.pixels if isinstance(frame, RetainedFrame) else frame


def frame_has_mapped_pixels(frame):
    return is_mapped_frame(_underlying_pixels(frame))


def mapped_pixels(frame):
    target = _underlying_pixels(frame)
    return target if is_mapped_frame(target) else None


def without_retained_pixels(frame):
    if isinstance(frame, RetainedFrame):
        return without_retained_pixels(frame.source)
    if isinstance(frame, ProcessedFrame):
        source = without_retained_pixels(frame.source)
        if source is not frame.source:
            return replace(frame, source=source)
    return frame


def process_frame(frame, processor, *, shape=None, dtype=None, should_cancel=None,
                  scratch_bytes=None, store_source=True):
    shape = tuple(frame.shape if shape is None else shape)
    dtype = np.dtype(frame.dtype if dtype is None else dtype)
    scratch = math.prod(shape) * dtype.itemsize * 2 if scratch_bytes is None else max(0, int(scratch_bytes))
    return ProcessedFrame(frame, processor, shape, dtype, should_cancel, scratch, store_source)


from core._fast_header_scan import direct_rgb_tiff_gray16  # noqa: E402,F401


def display_image(frame):
    return ensure_preview(frame)


def processing_preview(frame):
    if isinstance(frame, ProcessedFrame):
        return _small(resolve_frame(frame))
    if not isinstance(frame, SourceFrame):
        return frame
    if frame.linear_metadata is not None:
        if max(frame.shape[:2]) > PREVIEW_EDGE and resolve_frame is _ORIGINAL_RESOLVE_FRAME and hasattr(frame.linear_metadata, 'color_matrix'):
            from core.image_loader import is_raw_source
            if (frame.raw_sensor_shape or is_raw_source(frame.path)) and (decoded := _decode_raw_preview(frame, None, develop=False)) is not None:
                return decoded
        return _small(resolve_frame(frame))
    preview = display_image(frame)
    return preview if frame.preview_is_available else _small(resolve_frame(frame))


def frame_source_cache_bytes(frame):
    while isinstance(frame, ProcessedFrame):
        if isinstance(frame, RetainedFrame):
            return 0
        frame = frame.source
    return frame.nbytes if isinstance(frame, SourceFrame) and frame._rgb_tiff_offset is None else 0


def source_cache_growth_bytes(frames):
    return min(max(0, SOURCE_CACHE.max_bytes - SOURCE_CACHE.bytes), sum(frame_source_cache_bytes(f) for f in frames))


def frame_resolution_bytes(frame, *, metadata_only=False):
    if isinstance(frame, RetainedFrame):
        return 0
    if isinstance(frame, ProcessedFrame):
        source = frame.source
        if not (decode_peak := frame_resolution_bytes(source, metadata_only=metadata_only)):
            return frame.scratch_bytes
        input_bytes = source.nbytes
        while isinstance(source, ProcessedFrame):
            source = source.source
            input_bytes = max(input_bytes, source.nbytes)
        return max(decode_peak, input_bytes + frame.scratch_bytes)
    if isinstance(frame, SourceFrame):
        if frame._rgb_tiff_offset is not None:
            return frame.nbytes
        if frame._tiff_strip_bytes and frame.scale == 1.0 and not frame.transforms and frame.orientation == 1 and frame.linear_metadata is None:
            from core.image_loader import TIFF_STRIP_DECODE_MARGIN_BYTES
            return 2 * frame.nbytes + frame._tiff_strip_bytes + TIFF_STRIP_DECODE_MARGIN_BYTES
        encoded = frame.fingerprint[0] if metadata_only else os.path.getsize(frame.path)
        if frame.raw_sensor_shape:
            from core.resource_policy import raw_decode_bytes
            return raw_decode_bytes(frame.raw_sensor_shape[1], frame.raw_sensor_shape[0], frame.nbytes, encoded,
                                    cfa=(frame._raw_kind == 'cfa'), linear_direct=(frame._raw_kind == 'linear_direct'))
        if frame._jpeg_components and frame.scale == 1.0 and not frame.transforms:
            h, w = frame.shape[:2]
            coefficients = 0 if frame._jpeg_single_scan else _jpeg_full_buffer_bytes(w, h, frame._jpeg_components)
            return encoded + _jpeg_scanline_workspace_bytes(frame) + max(frame.nbytes + coefficients, 2 * frame.nbytes)
        return math.prod(frame.native_shape or frame.shape) * frame.dtype.itemsize * 4 + frame.nbytes + encoded * 2
    return 0


def _jpeg_scanline_workspace_bytes(frame):
    return 128 * max(frame.shape[:2]) + 128 * 1024


def select_frame_scratch(frames, *, preferred_size=0, working_size=None, should_cancel=None):
    from core.frame_storage import capture_scratch, select_scratch
    state = capture_scratch()
    if state is not None and state.directory is not None:
        return state.directory
    peak, paths = 0, []
    for frame in frames:
        while True:
            _check_preview_cancel(should_cancel)
            peak = max(peak, frame.nbytes + int(getattr(frame, 'scratch_bytes', 0)))
            if isinstance(frame, ProcessedFrame):
                frame = frame.source
                continue
            path = frame.path if isinstance(frame, SourceFrame) else getattr(frame, 'filename', None)
            if path:
                paths.append(path)
            break
    return select_scratch(0, paths, preferred_size=max(peak * 4, preferred_size),
                          working_size=peak * 4 if working_size is None else working_size)


def resolve_frame(frame, *, should_cancel=None):
    image = frame.full_resolution(should_cancel=should_cancel) if isinstance(frame, (SourceFrame, ProcessedFrame)) else frame
    if _resolution_observer is not None:
        _resolution_observer(frame, image)
    return image


_ORIGINAL_RESOLVE_FRAME = resolve_frame


def scratch_source_headers(paths, should_cancel=None):
    from core.registration import RegistrationCancelled
    headers = []
    for path in paths:
        _check_resolution_cancel(should_cancel)
        try:
            headers.extend(scan_source(path, header_only=True, page_index=-1, should_cancel=should_cancel))
        except InterruptedError as exc:
            raise RegistrationCancelled() from exc
        except RegistrationCancelled:
            raise
        except Exception:
            _check_resolution_cancel(should_cancel)
    _check_resolution_cancel(should_cancel)
    return headers


def _resolve_with_threads(frame, threads, should_cancel, tiff_workers=None):
    from core.registration import deferred_warp_threads
    with deferred_warp_threads(threads), _contextvar_scope(_tiff_workers, tiff_workers):
        return resolve_frame(frame, should_cancel=should_cancel)


def resolve_frames_in_order(frames, workers, *, should_cancel=None, thread_count=None, resource_preference=RESOURCE_PREFERENCE_DEFAULT):
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor, wait
    from contextvars import copy_context
    from threadpoolctl import threadpool_limits
    from core import resource_policy as policy
    from core.registration import exchange_opencv_threads
    workers = max(1, int(workers))
    inner_threads = max(1, max(1, policy.native_thread_ceiling(resource_preference, thread_count or 0)) // workers)
    previous_cv_threads = exchange_opencv_threads(0)
    # Parallel resolution already spreads frames across workers. Two strip-decode
    # threads per frame is the point where the codec pool engages without
    # oversubscribing the cores; one would disable the parallel strip reader.
    tiff_workers = min(2, inner_threads) if workers > 1 else _tiff_workers.get()
    pending, iterator = deque(), iter(frames)
    try:
        with threadpool_limits(limits=inner_threads):
            pool = ThreadPoolExecutor(max_workers=workers, initializer=lambda: threadpool_limits(limits=inner_threads))
            try:
                exhausted = False
                while pending or not exhausted:
                    _check_resolution_cancel(should_cancel)
                    while not exhausted and len(pending) < workers:
                        if (frame := next(iterator, None)) is None and (exhausted := True):
                            break
                        pending.append((frame, pool.submit(copy_context().run, _resolve_with_threads, frame, inner_threads, should_cancel, tiff_workers)))
                    if not pending:
                        break
                    for _, future in pending:
                        if future.done() and future.exception() is not None:
                            future.result()
                    future = pending[0][1]
                    if not future.done():
                        wait((future,), timeout=0.05)
                        continue
                    pending.popleft()
                    image = future.result()
                    del future
                    yield image
                    del image
            finally:
                for _, future in pending:
                    future.cancel()
                pool.shutdown(wait=True, cancel_futures=True)
    finally:
        exchange_opencv_threads(0 if previous_cv_threads == 1 else previous_cv_threads)


def materialize_frames(frames, should_cancel=None, *, staging_bytes=0, preferred_staging_bytes=0,
                       thread_count=None, max_in_flight=None, resource_preference=RESOURCE_PREFERENCE_DEFAULT,
                       progress_callback=None, prefer_ram=True, parallel_processed=False):
    from collections.abc import Sequence
    from contextlib import closing
    from core import resource_policy as policy
    from core.frame_storage import scratch_directory, select_scratch
    scope = nullcontext()
    if _raw_develop_settings.get() is None:
        from core.raw_develop import load_raw_develop_settings
        scope = _contextvar_scope(_raw_develop_settings, load_raw_develop_settings())
    with scope, scratch_directory():
        _check_resolution_cancel(should_cancel)
        known = isinstance(frames, Sequence)
        total, workers, decode_peak = (len(frames) if known else 0), 1, 0
        if known:
            size = sum(f.nbytes for f in frames if not frame_has_mapped_pixels(f))
            select_scratch(size + staging_bytes, [f.path for f in frames if isinstance(f, SourceFrame)],
                           preferred_size=size + staging_bytes + preferred_staging_bytes)
            sources = frames if parallel_processed else [f for f in frames if isinstance(f, SourceFrame)]
            if len(sources) > 1 or (prefer_ram and total > 1):
                decode_peak = max((frame_resolution_bytes(f) for f in sources), default=0)
            if len(sources) > 1:
                plan = policy.plan_execution(
                    policy.Workload(algorithm='decode', frames=len(sources),
                                    fixed_bytes=(source_cache_growth_bytes(sources) if _retain_decoded_sources.get() else 0),
                                    per_worker_bytes=decode_peak, outer_tasks=min(8, len(sources))),
                    preference=resource_preference, user_threads=thread_count or 0)
                workers = min(plan.workers, plan.max_in_flight, len(sources))
            if prefer_ram and total > 1 and not parallel_processed:
                decode_peak = max(decode_peak, max((frame_resolution_bytes(f) for f in frames if isinstance(f, ProcessedFrame)), default=0))
        if max_in_flight is not None:
            workers = min(workers, max(1, int(max_in_flight)))
        result = []

        def append(image):
            _check_resolution_cancel(should_cancel)
            if not is_mapped_frame(image):
                use_ram = prefer_ram and known
                pending_bytes = min(workers, max(0, total - len(result) - 1)) * decode_peak
                if use_ram and pending_bytes:
                    use_ram = image.nbytes + pending_bytes <= policy.ram_ceiling(policy.probe_memory())
                image = store_frame(image, prefer_ram=use_ram)
            result.append(image)
            if progress_callback is not None and total:
                progress_callback(len(result), total)
        if workers == 1:
            threads = 1 if thread_count is None else policy.native_thread_ceiling(resource_preference, thread_count)
            for frame in frames:
                _check_resolution_cancel(should_cancel)
                if not known:
                    select_scratch((0 if frame_has_mapped_pixels(frame) else frame.nbytes) + staging_bytes,
                                   [frame.path] if isinstance(frame, SourceFrame) else ())
                    staging_bytes = 0
                append(_resolve_with_threads(frame, threads, should_cancel, _tiff_workers.get()))
        else:
            with closing(resolve_frames_in_order(frames, workers, should_cancel=should_cancel,
                                                 thread_count=thread_count, resource_preference=resource_preference)) as resolved:
                for image in resolved:
                    append(image)
                    del image
        _check_resolution_cancel(should_cancel)
        return result


def _original_source(frame):
    while isinstance(frame, ProcessedFrame):
        frame = frame.original if isinstance(frame, PreparedFrame) else frame.source
    return frame


def _searched_stack(frames):
    """What a search for hot pixels depends on, or ``None`` unless the photos come straight from their files."""
    if not all(isinstance(frame, SourceFrame) for frame in frames):
        return None
    return (*vars(_active_raw_develop_settings()).items(), *(frame._source_cache_key() for frame in frames))


def note_no_defects(frames):
    """The same photos, which remember, also in other processes, that a search of this very stack found nothing."""
    if (stack := _searched_stack(frames)) is not None:
        for frame in frames:
            object.__setattr__(frame, '_without_defects', stack)
    return frames


def known_without_defects(frames):
    """Whether a search of these photos, in this or the opposite order, found nothing."""
    found = getattr(frames[0], '_without_defects', None) if frames else None
    return (found is not None and all(getattr(frame, '_without_defects', None) is found for frame in frames)
            and found in (_searched_stack(frames), _searched_stack(frames[::-1])))


def validate_frame_source(source):
    original = _original_source(source)
    if isinstance(original, SourceFrame):
        original.validate_source()


from core._fast_header_scan import (  # noqa: E402,F401
    map_direct_tiff_frame as _map_direct_tiff_frame,
    map_native_rgb_tiffs,
)


def materialize_for_repeated_access(frames, should_cancel=None, *, thread_count=0, resource_preference=RESOURCE_PREFERENCE_DEFAULT,
                                    progress_callback=None, required=False, staging_bytes=0, parallel_processed=False):
    indices = [i for i, f in enumerate(frames) if isinstance(f, (SourceFrame, ProcessedFrame))
               and not isinstance(f, (RetainedFrame, PreparedFrame)) and not is_direct_rgb_tiff(f)]
    if not indices:
        return frames
    lazy = [frames[i] for i in indices]
    from core.frame_storage import ScratchSpaceError, scratch_directory, select_scratch
    originals = [orig if isinstance(orig, SourceFrame) else None for orig in (_original_source(f) for f in lazy)]
    with scratch_directory():
        try:
            select_scratch(sum(f.nbytes for f in lazy) + staging_bytes, [o.path for o in originals if o is not None])
        except ScratchSpaceError:
            if required:
                raise
            logger.warning('Insufficient scratch space for source snapshots; using streamed sources')
            return frames
        if progress_callback is not None:
            progress_callback(0, len(lazy))
        stored = materialize_frames(lazy, should_cancel, thread_count=thread_count, resource_preference=resource_preference,
                                    progress_callback=progress_callback, prefer_ram=False,
                                    staging_bytes=staging_bytes, parallel_processed=parallel_processed)
    result = list(frames)
    for index, original, image in zip(indices, originals, stored):
        result[index] = PreparedFrame(source=image, processor=None, shape=image.shape, dtype=image.dtype,
                                      should_cancel=should_cancel, original=original,
                                      made_from=without_retained_pixels(frames[index]))
    return result


def transform_frame(frame, operation, **params):
    op = {'operation': operation, **params}
    if not isinstance(frame, SourceFrame):
        return store_frame(_operation(frame, op))
    h, w = frame.shape[:2]
    if operation == 'rotate' and params['code'] in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE):
        shape = (w, h) + frame.shape[2:]
    elif operation == 'resize':
        shape = (params['height'], params['width']) + frame.shape[2:]
    else:
        shape = frame.shape
    preview_op = _scale_resize_op({'operation': operation, 'width': shape[1], 'height': shape[0]}) if operation == 'resize' else op
    preview = store_preview(_small(_operation(display_image(frame), preview_op))) if preview_ready(frame) else None
    return replace(frame, shape=shape, preview=preview, transforms=frame.transforms + (op,),
                   _rgb_tiff_offset=None, _rgb_tiff_generation=None, _direct_tiff_hint=None)



def _make_source_frame(path, page, h, w, channels, dtype, preview, stamp, scale, orientation, **kw):
    return SourceFrame(path, page, (max(1, int(h * scale)), max(1, int(w * scale)), channels), dtype, store_preview(preview),
                       stamp, scale, orientation, native_shape=(h, w, channels),
                       preview_is_available=not isinstance(preview, _UnavailablePreview), **kw)


def _retain_resolved_pixels(frame, pixels):
    """Keep a full decode the bounded preview already produced for the resolve path."""
    if _retain_decoded_sources.get() and _store_resolved_frame.get():
        SOURCE_CACHE.put(frame._source_cache_key(), pixels)



def scan_source(path, scale=1.0, *, linear=False, header_only=False, page_index=None, should_cancel=None,
                metadata_out=None, px_size_out=None, profiles_out=None):
    """Read headers and bounded previews. A frozenset can select physical TIFF pages."""
    from core.image_loader import is_raw_source
    from utils.linear_dng import is_dng_file
    _check_preview_cancel(should_cancel)
    path = os.path.abspath(os.fspath(path))
    if not math.isfinite(scale) or not 0 < scale <= 1:
        raise ValueError('Source scale must be in (0, 1]')
    extension = os.path.splitext(path)[1].lower()
    if header_only and not linear:
        from core._fast_header_scan import try_fast_scan_header
        started = time.perf_counter()
        if (fast := try_fast_scan_header(path, extension, scale, page_index, should_cancel, metadata_out, px_size_out, profiles_out)) is not None:
            _record_decode_phase('file_open_meta', started)
            return fast[0]
    stamp, frames = _fingerprint(path), []
    tiff_source = extension in TIFF_EXTENSIONS
    tif_context = nullcontext(None)
    if tiff_source or (extension == '.dng' and is_raw_source(path) and is_dng_file(path)):
        import tifffile
        tif_context = tifffile.TiffFile(path)
    started = time.perf_counter()
    try:
        with tif_context as tif:
            raw_source = bool(tif.is_dng) if tiff_source else is_raw_source(path)
            if tiff_source and not raw_source:
                frames = _scan_tiff(tif, path, stamp, scale, header_only, page_index, should_cancel, metadata_out, px_size_out, profiles_out)
            if raw_source:
                frames.append(_scan_raw_source(tif, path, stamp, scale, linear, header_only, tiff_source, should_cancel, metadata_out, px_size_out, profiles_out))
    finally:
        if header_only:
            # A header-only scan is pure file/metadata work: no preview or pixel decode runs here.
            _record_decode_phase('file_open_meta', started)
    if not raw_source and not tiff_source:
        frames.append(_scan_pil_source(path, stamp, scale, extension, header_only, should_cancel, metadata_out, profiles_out))
    _check_preview_cancel(should_cancel)
    _ensure_unchanged(path, stamp, 'Source changed while reading its preview')
    logger.debug('source manifest path=%s frames=%d preview_bytes=%d header_only=%s', path, len(frames),
                 sum(frame.preview.nbytes for frame in frames if frame.preview is not None), header_only)
    return frames


from core._source_frame_exposure import (  # noqa: E402, F401
    _EXPOSURE_TABLE_MIN_RATIO, _ExposureGain, _exposure_table, _exposure_table_entries,
    _exposure_workspace_bytes, _match_through_table, _matched_strip, _normalize_frame,
    _uses_exposure_table, crop_transparent_frames, exposure_frames, match_align_only_exposure,
    match_exposure_frames, normalize_frames, reported_gains,
)
from core._source_frame_preview import (  # noqa: E402, F401
    _apply_preview_transforms, _check_preview_budget, _decode_pil_preview_bytes,
    _decode_png16_via_imagecodecs, _decode_spng_stream, _format_png_preview, _inspect_pil_alpha,
    _jpeg_full_buffer_bytes, _jpeg_header_is_single_scan, _normalize_preview_bgr, _pil_preview,
    _png_preview, _png_preview_extra_bytes, _png_scanline_is_opaque, _png_stream_has_transparency,
    _read_png_ihdr, _read_png_keyed_gray, _read_stream_at, _reorient_page_preview,
    _scale_resize_op, _scan_pil_source, _sort_preview_pages,
)
from core._source_frame_raw import (  # noqa: E402, F401
    _RAW_CALIBRATION_CACHE_LIMIT, _decode_jpeg_ranges, _decode_raw_preview, _open_rawpy,
    _raw_bitmap_preview, _raw_calibration_lock, _raw_calibrations, _raw_embedded_fallback,
    _raw_file_generation, _raw_lzw_preview, _raw_preview, _raw_rw2_preview,
    _raw_tiff_jpeg_preview, _scan_linear_raw_calibration, _scan_raw_source, _try_page_preview,
    scan_raw_preview,
)
from core._source_frame_regions import (  # noqa: E402, F401
    _copy_region_pixels, _crop_array, _crop_cached_frame, _crop_pixels, _fits_region,
    _is_uncompressed_contiguous_linear_dng, _mmap_region_spec, _open_verified_tiff_stream,
    _read_direct_linear_dng_region, _read_direct_rgb_tiff_region, _read_mmap_rgb_region,
    _try_resolve_region_direct, _unwrap_region_target, borrow_frame_region, crop_frame,
    is_direct_rgb_tiff, read_rgb_tiff_rows, resolve_active_tiles, resolve_region,
)
from core._source_frame_tiff import (  # noqa: E402, F401
    _append_tiff_px_size, _check_opencv_lzw_alpha, _eager_tiff_page_preview,
    _full_tiff_preview_page, _matching_tiff_previews, _opencv_tiff_preview,
    _opencv_tiff_preview_bytes, _prefer_eager_opencv_lzw, _record_scan_metadata, _scan_tiff,
    _tiff_embedded_preview, _tiff_orientation, _tiff_preview, _tiff_scan_entries,
    _tiff_segment_budget, _validate_tiff_alpha, is_tiff_auxiliary_page, iter_tiff_source_pages,
)
