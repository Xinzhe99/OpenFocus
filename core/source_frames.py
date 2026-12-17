"""Path-backed source frames, bounded display previews and byte-budgeted pixels.

Only explicit pixel consumers call resolve_frame. Metadata and display_image
never cause a full-resolution decode; transforms retain that separation.
"""
from collections import OrderedDict
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import cache, partial
from io import BytesIO
import math
import mmap
import os
import struct
import threading
import time
import weakref
import zlib

import cv2
import numpy as np
from PIL import Image

from core._jpeg_fast_preview import fast_single_scan_jpeg_preview as _fast_single_scan_jpeg_preview
from core.frame_storage import is_mapped_frame, store_frame
from core.fusion_color import FusionColorTransform
from utils.image_utils import read_image_exif
from utils.logging_setup import get_logger

logger = get_logger(__name__)
PREVIEW_EDGE = 768
PREVIEW_DECODE_BUDGET = 32 * 1024 * 1024
_PREVIEW_WORKING_BYTES = 72 * 1024 * 1024
_JPEG_PREVIEW_WORKING_BYTES = 128 * 1024 * 1024
_DEFAULT_PIL_THUMBNAIL = Image.Image.thumbnail
_RAW_CALIBRATION_CACHE_LIMIT = 2048
_raw_calibrations = OrderedDict()
_raw_calibration_lock = threading.Lock()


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


_decode_condition = threading.Condition()
_active_decodes = 0
_decode_draining = False


@contextmanager
def _admit_source_decode(required, should_cancel=None):
    """Reclaim cached pixels or drain other native decodes under pressure."""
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
                    require_memory(required, snapshot=probe_memory())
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


def _scale_resize_op(operation):
    if operation['operation'] != 'resize':
        return operation
    w, h = _scaled_size(operation['width'], operation['height'])
    return dict(operation, width=w, height=h)


def _apply_preview_transforms(preview, transforms):
    for operation in transforms:
        preview = _small(_operation(preview, _scale_resize_op(operation)))
    return preview


def scan_raw_preview(frame, should_cancel=None):
    """Extract a bounded RAW preview directly from container offsets without rescanning."""
    _check_preview_cancel(should_cancel)
    _ensure_unchanged(frame.path, frame.fingerprint, 'Source changed since it was opened')
    h, w = (frame.native_shape or frame.shape)[:2]
    with _contextvar_scope(_raw_preview_fallback_shape, _orient_dims(h, w, frame.orientation)):
        preview = _raw_preview(None, frame.orientation, frame.path, should_cancel)
    _check_preview_cancel(should_cancel)
    _ensure_unchanged(frame.path, frame.fingerprint, 'Source changed since it was opened')
    preview = _apply_preview_transforms(preview, frame.transforms)
    _check_preview_cancel(should_cancel)
    object.__setattr__(frame, 'preview', store_preview(preview))
    object.__setattr__(frame, 'preview_is_available', not isinstance(preview, _UnavailablePreview))
    object.__setattr__(frame, 'preview_is_display', True)
    return frame.preview.get() if isinstance(frame.preview, PreviewPixels) else frame.preview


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


def _decode_raw_preview(frame, should_cancel, *, develop):
    """Recover bounded RAW pixels, keeping camera-linear codes for replay when needed."""
    from core.image_loader import decode_image, is_raw_source, linear_raw_metadata_matches
    if not is_raw_source(frame.path):
        return None
    _check_preview_cancel(should_cancel)
    _ensure_unchanged(frame.path, frame.fingerprint, 'Source changed since it was opened')
    import rawpy
    from core.resource_policy import raw_decode_bytes, raw_sensor_shape, require_memory
    if frame.raw_sensor_shape:
        height, width = frame.raw_sensor_shape
    else:
        with rawpy.RawPy() as raw:
            raw.open_file(frame.path)
            height, width = raw_sensor_shape(raw.sizes)
    require_memory(raw_decode_bytes(width, height, PREVIEW_DECODE_BUDGET, cfa=(frame._raw_kind == 'cfa'), linear_direct=(frame._raw_kind == 'linear_direct')))
    _check_preview_cancel(should_cancel)
    scale = min(frame.scale, PREVIEW_EDGE / max(frame.native_shape or frame.shape))
    if frame.linear_metadata is not None:
        from utils.linear_dng import develop_linear, load_linear_raw
        image, metadata = load_linear_raw(frame.path, scale_factor=scale)
        _check_preview_cancel(should_cancel)
        if not linear_raw_metadata_matches(metadata, frame.linear_metadata):
            raise ValueError(f'Camera calibration changed: {frame.path}')
        if develop:
            import inspect
            kw = {'develop_settings': _active_raw_develop_settings()} if 'develop_settings' in inspect.signature(develop_linear).parameters else {}
            image = develop_linear(_small(image), metadata, **kw)
    elif develop and getattr(frame, '_raw_develop_dirty', False):
        from core.raw_develop import render_raw_develop_preview
        image = render_raw_develop_preview(frame.path, _active_raw_develop_settings(), max_side=PREVIEW_EDGE)
        _check_preview_cancel(should_cancel)
    else:
        image = decode_image(frame.path, allow_transparent_png=True, scale_factor=scale, raw_develop_settings=_active_raw_develop_settings())
        _check_preview_cancel(should_cancel)
        if image is None:
            raise ValueError(f'Could not decode source display: {frame.path}')
    image = _apply_preview_transforms(_small(image), frame.transforms)
    _check_preview_cancel(should_cancel)
    _ensure_unchanged(frame.path, frame.fingerprint, 'Source changed while decoding its display')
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


def _read_stream_at(stream, offset, size):
    position = stream.tell()
    try:
        stream.seek(offset)
        return stream.read(size)
    finally:
        stream.seek(position)


def _read_png_ihdr(stream):
    header = _read_stream_at(stream, 0, 33)
    if len(header) != 33 or header[:16] != b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR':
        return None
    w, h, bits, color_type = struct.unpack('>IIBB', header[16:26])
    return header, w, h, bits, color_type


def _jpeg_header_is_single_scan(image, components):
    stream = getattr(image, 'fp', None)
    if stream is None or not components or image.info.get('progressive') or image.info.get('progression'):
        return False
    position = stream.tell()
    try:
        stream.seek(0)
        if stream.read(2) != b'\xff\xd8':
            return False
        sequential = False
        while stream.tell() < position:
            marker = stream.read(2)
            while marker == b'\xff\xff':
                marker = b'\xff' + stream.read(1)
            if len(marker) != 2 or marker[0] != 0xff:
                return False
            code, length = marker[1], int.from_bytes(stream.read(2), 'big')
            if length < 2 or stream.tell() + length - 2 > position:
                return False
            if code == 0xda:
                return sequential and length == 6 + 2 * components and stream.read(1) == bytes((components,))
            if code in (0xc0, 0xc1) and not sequential:
                sequential = True
            elif code not in (0xc4, 0xdb, 0xdd, 0xfe) and not 0xe0 <= code <= 0xef:
                return False
            stream.seek(length - 2, os.SEEK_CUR)
        return False
    finally:
        stream.seek(position)


def _jpeg_full_buffer_bytes(width, height, components):
    return 2 * components * (width + 31) * (height + 31)


def _decode_spng_stream(image, should_cancel, *, allow_color_types=(0, 2, 6), extra_bytes=0):
    from core.resource_policy import require_memory
    if (stream := image.fp) is None:
        return None
    position = stream.tell()
    try:
        parsed = _read_png_ihdr(stream)
        if parsed is None or parsed[3] != 8 or parsed[4] not in allow_color_types or position < 41 or parsed[1:3] != image.size:
            return None
        header, width, height, _, color_type = parsed
        channels = {0: 1, 2: 3, 4: 2, 6: 4}[color_type]
        raster_bytes = width * height * channels
        if raster_bytes > PREVIEW_DECODE_BUDGET:
            return None
        stream.seek(position - 4)
        if stream.read(4) != b'IDAT':
            return None
        start, data_bytes = position - 8, os.fstat(stream.fileno()).st_size - (position - 8)
        encoded_bytes = len(header) + data_bytes
        working = max(encoded_bytes + raster_bytes + 3 * width * channels + 128 * 1024, extra_bytes)
        if data_bytes < 12 or working > _PREVIEW_WORKING_BYTES:
            return None
        require_memory(working)
        _check_preview_cancel(should_cancel)
        stream.seek(start)
        encoded = bytearray(encoded_bytes)
        encoded[:len(header)] = header
        with memoryview(encoded) as output:
            if stream.readinto(output[len(header):]) != data_bytes:
                raise OSError('Truncated PNG pixel stream')
    finally:
        stream.seek(position)
    _check_preview_cancel(should_cancel)
    try:
        import imagecodecs
        decoded = imagecodecs.spng_decode(encoded)
    except (ImportError, RuntimeError, ValueError):
        return None
    del encoded
    _check_preview_cancel(should_cancel)
    expected_shape = (height, width) if channels == 1 else (height, width, channels)
    return (decoded, channels) if (decoded is not None and decoded.dtype == np.uint8 and decoded.shape == expected_shape) else None


def _png_preview_extra_bytes(image, target, channels, alpha, orientation):
    (width, height), (tw, th) = image.size, target
    raster_bytes, reduced_bytes, display_bytes = width * height * channels, tw * th * channels, tw * th * (4 if alpha else 3)
    resize_bytes = 0
    if target != image.size:
        scratch = (4 * ((width // tw) * (height // th) + tw * channels) if width % tw == height % th == 0
                   else 24 * (width + height) + 4 * (th + 1) + 8 * tw * channels * min(th, max(1, cv2.getNumThreads())))
        resize_bytes = raster_bytes + reduced_bytes + scratch
    return max(resize_bytes, reduced_bytes + display_bytes, 2 * display_bytes if 2 <= orientation <= 8 else 0)


def _format_png_preview(decoded, channels, target, image_size, alpha, should_cancel):
    if target != image_size:
        decoded = cv2.resize(decoded, target, interpolation=cv2.INTER_AREA)
        _check_preview_cancel(should_cancel)
    if channels == 2:
        if alpha:
            out = np.empty((decoded.shape[0], decoded.shape[1], 4), dtype=np.uint8)
            out[:, :, :3], out[:, :, 3] = decoded[:, :, :1], decoded[:, :, 1]
            return out
        return cv2.cvtColor(decoded[:, :, 0], cv2.COLOR_GRAY2BGR)
    conv = ({1: cv2.COLOR_GRAY2BGRA, 3: cv2.COLOR_RGB2BGRA, 4: cv2.COLOR_RGBA2BGRA} if alpha
            else {1: cv2.COLOR_GRAY2BGR, 3: cv2.COLOR_RGB2BGR, 4: cv2.COLOR_RGBA2BGR})
    return cv2.cvtColor(decoded, conv[channels])


def _png_preview(image, target, alpha, orientation, should_cancel):
    if image.fp is None or (parsed := _read_png_ihdr(image.fp)) is None or parsed[3] != 8 or parsed[4] not in (0, 2, 6):
        return None
    extra = _png_preview_extra_bytes(image, target, {0: 1, 2: 3, 6: 4}[parsed[4]], alpha, orientation)
    result = _decode_spng_stream(image, should_cancel, allow_color_types=(0, 2, 6), extra_bytes=extra)
    return None if result is None else _format_png_preview(result[0], result[1], target, image.size, alpha, should_cancel)


def _png_scanline_is_opaque(buf, offset, row_bytes, row_idx, bpp, alpha_offsets):
    flt = buf[offset]
    if flt > 4:
        return None
    pixels = np.frombuffer(buf, dtype=np.uint8, count=row_bytes - 1, offset=offset + 1)
    try:
        for off in alpha_offsets:
            lane = pixels[off::bpp]
            if flt == 0 or (row_idx == 0 and flt == 2):
                ok = np.all(lane == 255)
            elif flt == 1 or (row_idx == 0 and flt == 4):
                ok = lane[0] == 255 and np.all(lane[1:] == 0)
            elif row_idx == 0:
                ok = lane[0] == 255 and np.all(lane[1:] == 128)
            elif flt in (2, 4):
                ok = np.all(lane == 0)
            else:
                ok = lane[0] == 128 and np.all(lane[1:] == 0)
            if not ok:
                return False
        return True
    finally:
        del pixels


def _png_stream_has_transparency(path, expected_size, expected_dtype, should_cancel=None):
    """Stream non-interlaced 8/16-bit LA/RGBA PNG IDAT rows in O(width) memory."""
    from core.resource_policy import ResourceLimitError, require_memory
    expected_w, expected_h = expected_size
    dtype = np.dtype(expected_dtype)
    if expected_w <= 0 or expected_h <= 0 or dtype not in (np.dtype(np.uint8), np.dtype(np.uint16)):
        return None
    expected_depth = 8 if dtype == np.dtype(np.uint8) else 16
    row_bytes = height = bpp = offset = row_idx = 0
    alpha_offsets, decomp, buf = (), None, bytearray()
    saw_ihdr = saw_idat = saw_iend = False

    def _feed_zlib(data, *, flush=False):
        nonlocal offset, row_idx
        out = decomp.flush(262144) if flush else decomp.decompress(data, 262144)
        while out:
            buf.extend(out)
            while offset + row_bytes <= len(buf):
                if row_idx >= height or (opaque := _png_scanline_is_opaque(buf, offset, row_bytes, row_idx, bpp, alpha_offsets)) is None:
                    return False
                if not opaque:
                    return True
                row_idx, offset = row_idx + 1, offset + row_bytes
                if row_idx & 63 == 0:
                    _check_preview_cancel(should_cancel)
            if offset:
                del buf[:offset]
                offset = 0
            if not flush and not decomp.unconsumed_tail:
                break
            _check_preview_cancel(should_cancel)
            out = decomp.flush(262144) if flush else decomp.decompress(decomp.unconsumed_tail, 262144)
        return None

    try:
        with open(path, 'rb') as fh:
            if fh.read(8) != b'\x89PNG\r\n\x1a\n':
                return None
            while len(chunk_hdr := fh.read(8)) == 8:
                length, ctype = int.from_bytes(chunk_hdr[:4], 'big'), chunk_hdr[4:8]
                if not saw_ihdr:
                    if ctype != b'IHDR' or length != 13 or len(ihdr := fh.read(13)) != 13 or len(fh.read(4)) != 4:
                        return None
                    w, height, bit_depth, color_type, comp, flt_m, interlace = struct.unpack('>IIBBBBB', ihdr)
                    if (w, height) != (expected_w, expected_h) or bit_depth != expected_depth or color_type not in (4, 6) or comp or flt_m or interlace:
                        return None
                    sample_bytes = bit_depth // 8
                    bpp = (2 if color_type == 4 else 4) * sample_bytes
                    row_bytes, alpha_offsets = 1 + w * bpp, tuple(bpp - sample_bytes + i for i in range(sample_bytes))
                    require_memory(row_bytes * 4 + 512 * 1024)
                    decomp, saw_ihdr = zlib.decompressobj(), True
                elif ctype in (b'acTL', b'tRNS'):
                    return None
                elif ctype == b'IDAT':
                    saw_idat, remaining = True, length
                    while remaining > 0:
                        _check_preview_cancel(should_cancel)
                        if not (piece := fh.read(min(65536, remaining))):
                            return None
                        remaining -= len(piece)
                        if (verdict := _feed_zlib(piece)) is not None:
                            return True if verdict else None
                    if len(fh.read(4)) != 4:
                        return None
                elif ctype == b'IEND':
                    if length != 0 or len(fh.read(4)) != 4:
                        return None
                    saw_iend = True
                    break
                else:
                    fh.seek(length + 4, os.SEEK_CUR)
            else:
                return None
        if not (saw_ihdr and saw_idat and saw_iend):
            return None
        if (verdict := _feed_zlib(b'', flush=True)) is not None:
            return True if verdict else None
        return False if (row_idx == height and len(buf) == offset and decomp.eof) else None
    except InterruptedError:
        raise
    except (ImportError, OSError, zlib.error, ValueError, ResourceLimitError):
        return None


def _decode_png16_via_imagecodecs(path, working, should_cancel):
    from core.resource_policy import require_memory
    require_memory(working)
    _check_preview_cancel(should_cancel)
    import imagecodecs
    with open(path, 'rb') as fh:
        raw_bytes = fh.read()
    _check_preview_cancel(should_cancel)
    decoded = imagecodecs.png_decode(raw_bytes)
    del raw_bytes
    _check_preview_cancel(should_cancel)
    return decoded


def _read_png_keyed_gray(image, source_path, info, itemsize):
    key = info['transparency']
    if image.mode == 'L':
        if image.fp is not None:
            bits = int.from_bytes(_read_stream_at(image.fp, 24, 1), 'big')
        elif source_path:
            with open(source_path, 'rb') as fh:
                bits = int.from_bytes(_read_stream_at(fh, 24, 1), 'big')
        else:
            bits = None
        if bits in (2, 4):
            key *= 255 // ((1 << bits) - 1)
    gray = np.asarray(image, dtype=np.uint16 if itemsize == 2 else np.uint8)
    return (gray * 255 if image.mode == '1' else gray), key


def _inspect_pil_alpha(path, image, dtype, *, target=None, orientation=1, should_cancel=None):
    from core.resource_policy import ResourceLimitError, require_memory
    _check_preview_cancel(should_cancel)
    info, (width, height) = getattr(image, 'info', {}), image.size
    is_png = getattr(image, 'format', None) == 'PNG'
    is_apng = getattr(image, 'custom_mimetype', None) == 'image/apng'
    try:
        if is_png and 'transparency' not in info and not is_apng:
            if dtype == np.uint8 and target is not None and image.fp is not None:
                extra = _png_preview_extra_bytes(image, target, len(image.getbands()), True, orientation)
                if (spng := _decode_spng_stream(image, should_cancel, allow_color_types=(4, 6), extra_bytes=extra)) is not None:
                    decoded, ch = spng
                    transparent = bool(decoded.size > 0 and np.min(decoded[..., -1]) != 255)
                    return transparent, _format_png_preview(decoded, ch, target, image.size, transparent, should_cancel)
            if (streamed := _png_stream_has_transparency(path, image.size, dtype, should_cancel=should_cancel)) is not None:
                return streamed, None
            if dtype == np.uint16:
                raster_bytes = width * height * len(image.getbands()) * 2
                working = os.path.getsize(path) + raster_bytes + 128 * 1024
                if raster_bytes <= PREVIEW_DECODE_BUDGET and working <= _PREVIEW_WORKING_BYTES:
                    decoded = _decode_png16_via_imagecodecs(path, working, should_cancel)
                    if decoded is not None and decoded.ndim == 3 and decoded.shape[2] in (2, 4):
                        return bool(decoded.size > 0 and np.min(decoded[..., -1]) != np.iinfo(decoded.dtype).max), None
        working = width * height * max(4, len(image.getbands())) * dtype.itemsize * 4
        if working > PREVIEW_DECODE_BUDGET:
            return True, None
        require_memory(working)
        _check_preview_cancel(should_cancel)
        if is_png and type(info.get('transparency')) is int and image.mode in ('1', 'L', 'I', 'I;16', 'I;16B'):
            gray, key = _read_png_keyed_gray(image, path, info, dtype.itemsize)
            return bool(np.any(gray == key)), None
        if is_png and isinstance(info.get('transparency'), tuple) and image.mode == 'RGB':
            key = tuple(int(v) for v in info['transparency'][:3])
            if dtype == np.uint16:
                encoded_bytes = os.path.getsize(path)
                if working + encoded_bytes > _PREVIEW_WORKING_BYTES:
                    return True, None
                arr = _decode_png16_via_imagecodecs(path, working + encoded_bytes, should_cancel)
                if arr is None or arr.ndim != 3 or arr.shape[2] not in (3, 4):
                    return True, None
                if arr.shape[2] == 4:
                    return bool(arr.size > 0 and np.min(arr[..., 3]) != np.iinfo(arr.dtype).max), None
            elif any(v < 0 or v > 255 for v in key):
                return False, None
            else:
                arr = np.asarray(image)
            return bool(np.any((arr[..., 0] == key[0]) & (arr[..., 1] == key[1]) & (arr[..., 2] == key[2]))), None
        alpha_band = (image if image.mode in ('RGBA', 'LA', 'RGBa', 'La') else image.convert('RGBA')).getchannel('A')
        return bool(alpha_band.getextrema()[0] < 255), None
    except InterruptedError:
        raise
    except (ImportError, OSError, RuntimeError, ValueError, ResourceLimitError):
        return True, None


def _check_preview_budget(working, width, height, orientation=1, kind='Preview decoder', *, budget=PREVIEW_DECODE_BUDGET):
    if working > budget:
        logger.warning('%s exceeds budget size=%sx%s need=%d budget=%d', kind, width, height, working, budget)
        return _orient(_unavailable_preview(width, height), orientation)
    return None


def _pil_preview(image, *, itemsize=1, alpha=False, jpeg_single_scan=None, orientation=1, should_cancel=None):
    width, height = image.size
    target = _scaled_size(width, height)
    components, info, cmyk = len(image.getbands()), getattr(image, 'info', {}), image.mode == 'CMYK'
    profile, source_path = info.get('icc_profile', b''), getattr(image, 'filename', '')
    jpeg = getattr(image, 'format', None) == 'JPEG'
    if jpeg and jpeg_single_scan is None:
        jpeg_single_scan = _jpeg_header_is_single_scan(image, components)
    coefficients = (_jpeg_full_buffer_bytes(width, height, components)
                    if info.get('progressive') or info.get('progression') or (jpeg and not jpeg_single_scan) else 0)
    # Multi-scan JPEGs retain coefficients at original size even when decoding a reduced raster.
    budget = _JPEG_PREVIEW_WORKING_BYTES if jpeg and source_path and not cmyk and coefficients else PREVIEW_DECODE_BUDGET
    row_scratch = width * max(4, max(3, components)) * 32
    from core.resource_policy import ResourceLimitError, require_memory
    default_thumb = Image.Image.thumbnail is _DEFAULT_PIL_THUMBNAIL
    if (getattr(image, 'format', None) == 'PNG' and source_path and itemsize == 1
            and 'transparency' not in info and getattr(image, 'custom_mimetype', None) != 'image/apng' and default_thumb):
        if (preview := _png_preview(image, target, alpha, orientation, should_cancel)) is not None:
            return preview
    if jpeg and source_path and not cmyk and not alpha and itemsize == 1 and default_thumb and os.path.isfile(source_path):
        scale_den = next((k for k in (8, 4, 2) if (width + k - 1) // k >= target[0] and (height + k - 1) // k >= target[1]), 1)
        if scale_den > 1:
            working = ((width + scale_den - 1) // scale_den) * ((height + scale_den - 1) // scale_den) * max(4, components) * 4 + coefficients + row_scratch
            if (unavailable := _check_preview_budget(working, width, height, budget=budget)) is not None:
                return unavailable
            try:
                import imagecodecs
                with open(source_path, 'rb') as fh:
                    encoded_bytes = os.fstat(fh.fileno()).st_size
                    raw_bytes = None
                    if working + encoded_bytes <= max(budget, _PREVIEW_WORKING_BYTES):
                        require_memory(working + encoded_bytes)
                        _check_preview_cancel(should_cancel)
                        raw_bytes = fh.read(encoded_bytes)
                if raw_bytes is not None:
                    _check_preview_cancel(should_cancel)
                    try:
                        decoded = imagecodecs.jpeg8_decode(raw_bytes, outcolorspace='BGR', scale=(1, scale_den))
                    except TypeError:
                        decoded = None
                    del raw_bytes
                    if decoded is not None:
                        _check_preview_cancel(should_cancel)
                        return decoded if decoded.shape[:2][::-1] == target else cv2.resize(decoded, target, interpolation=cv2.INTER_AREA)
            except InterruptedError:
                raise
            except (ImportError, OSError, RuntimeError, ValueError, ResourceLimitError):
                pass
    image.draft('CMYK' if cmyk else 'RGB', target)
    working = image.width * image.height * max(4, len(image.getbands())) * itemsize * 4 + coefficients + row_scratch
    if (unavailable := _check_preview_budget(working, width, height, budget=budget)) is not None:
        return unavailable
    require_memory(working)
    _check_preview_cancel(should_cancel)
    if (getattr(image, 'format', None) == 'PNG' and alpha and type(info.get('transparency')) is int
            and image.mode in ('1', 'L', 'I', 'I;16', 'I;16B')):
        gray, key = _read_png_keyed_gray(image, source_path, info, itemsize)
        display = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGRA)
        display[..., 3][gray == key] = 0
        _check_preview_cancel(should_cancel)
        return _small(display)
    image.thumbnail((PREVIEW_EDGE, PREVIEW_EDGE), Image.Resampling.LANCZOS)
    _check_preview_cancel(should_cancel)
    if cmyk:
        from core.image_loader import cmyk_to_bgr
        return cmyk_to_bgr(image, source_path, profile)
    if image.mode in ('I', 'I;16', 'I;16B'):
        return cv2.cvtColor(np.asarray(image).astype(np.uint16), cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(np.asarray(image.convert('RGBA' if alpha else 'RGB')), cv2.COLOR_RGBA2BGRA if alpha else cv2.COLOR_RGB2BGR)


def _normalize_preview_bgr(image, context_label):
    from core.image_loader import UnsupportedTransparency, _has_transparency, _normalize_bgr
    if _has_transparency(image):
        raise UnsupportedTransparency(f'Transparent {context_label} are unsupported')
    return _small(_normalize_bgr(image))


def _sort_preview_pages(pages):
    pages.sort(key=lambda p: (
        max(p.imagewidth, p.imagelength) < PREVIEW_EDGE,
        p.imagewidth * p.imagelength if max(p.imagewidth, p.imagelength) >= PREVIEW_EDGE else -p.imagewidth * p.imagelength,
    ))


def _reorient_page_preview(preview, page, orientation):
    po = _tiff_orientation(page)
    return _orient(_orient(preview, {6: 8, 8: 6}.get(po, po)), orientation)


def _decode_pil_preview_bytes(encoded, orientation, should_cancel):
    try:
        with Image.open(BytesIO(encoded)) as image:
            preview = _pil_preview(image, should_cancel=should_cancel)
        if not isinstance(preview, _UnavailablePreview):
            _check_preview_cancel(should_cancel)
            return _orient(preview, orientation)
    except InterruptedError:
        raise
    except (OSError, ValueError, MemoryError, Image.DecompressionBombError):
        pass
    finally:
        del encoded
    return None


def _raw_lzw_preview(page, should_cancel=None):
    from itertools import accumulate
    from PIL import TiffImagePlugin
    from core.resource_policy import require_memory
    working = (page.imagewidth * page.imagelength * max(3, page.samplesperpixel)
               * np.dtype(page.dtype).itemsize * 4 + sum(page.databytecounts) * 4 + len(page.dataoffsets) * 32 + 65536)
    if working > PREVIEW_DECODE_BUDGET or page.planarconfig != 1:
        return _unavailable_preview(page.imagewidth, page.imagelength)
    require_memory(working)
    stream = page.parent.filehandle
    header = b'II*\x00\x08\x00\x00\x00' if page.parent.byteorder == '<' else b'MM\x00*\x00\x00\x00\x08'
    ifd = TiffImagePlugin.ImageFileDirectory_v2(ifh=header)
    for tag, value in ((256, page.imagewidth), (257, page.imagelength), (258, (np.dtype(page.dtype).itemsize * 8,) * page.samplesperpixel),
                       (259, 5), (262, int(page.photometric)), (266, page.fillorder), (274, _tiff_orientation(page)),
                       (277, page.samplesperpixel), (284, 1), (317, page.predictor)):
        ifd[tag] = value
    offsets_tag, counts_tag = (324, 325) if page.is_tiled else (273, 279)
    if page.is_tiled:
        ifd[322], ifd[323] = page.tilewidth, page.tilelength
    else:
        ifd[278] = page.rowsperstrip
    if page.extrasamples:
        ifd[338] = tuple(map(int, page.extrasamples))
    ifd.tagtype[offsets_tag] = ifd.tagtype[counts_tag] = 4
    ifd[offsets_tag], ifd[counts_tag] = (0,) * len(page.dataoffsets), tuple(page.databytecounts)
    position = len(header) + len(ifd.tobytes(offset=8)) if page.is_tiled else 0
    ifd[offsets_tag] = tuple(accumulate((position, *page.databytecounts[:-1])))
    with BytesIO() as encoded:
        encoded.write(header)
        encoded.write(ifd.tobytes(offset=8))
        for offset, length in zip(page.dataoffsets, page.databytecounts):
            _check_preview_cancel(should_cancel)
            if offset < 0 or length < 0 or offset + length > stream.size:
                raise ValueError('Invalid embedded TIFF preview range')
            stream.seek(offset)
            if len(data := stream.read(length)) != length:
                raise ValueError('Truncated embedded TIFF preview')
            encoded.write(data)
        _check_preview_cancel(should_cancel)
        image = cv2.imdecode(np.frombuffer(encoded.getbuffer(), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError('Unsupported embedded TIFF preview codec')
    return _normalize_preview_bgr(image, 'RAW previews')


def _try_page_preview(page, orientation, should_cancel, *, allow_lzw=False, use_page_orientation=False):
    try:
        preview = _raw_lzw_preview(page, should_cancel) if (allow_lzw and int(page.compression) == 5) else _tiff_preview(page, should_cancel=should_cancel)
    except InterruptedError:
        raise
    except (ImportError, OSError, ValueError, MemoryError):
        _check_preview_cancel(should_cancel)
        return None
    if isinstance(preview, _UnavailablePreview):
        return None
    if use_page_orientation:
        return preview if 'Orientation' in page.tags else _orient(preview, orientation)
    return _reorient_page_preview(preview, page, orientation)


def _raw_bitmap_preview(path, orientation, should_cancel=None, *, tif=None):
    import tifffile
    from core.batch_converter import _raw_preview_pages
    close_tif = False
    try:
        if tif is None:
            tif, close_tif = tifffile.TiffFile(path), True
        candidates = [
            p for p in _raw_preview_pages(tif, should_cancel)
            if int(p.photometric) in (0, 1, 2) and (int(p.photometric) == 2 or p.is_reduced)
            and p.samplesperpixel in (1, 3, 4) and np.dtype(p.dtype) in (np.dtype(np.uint8), np.dtype(np.uint16))
            and p.imagewidth * p.imagelength <= 4_000_000 and not p.tags.get('CFARepeatPatternDim')
        ]
        _sort_preview_pages(candidates)
        for page in candidates:
            _check_preview_cancel(should_cancel)
            if (preview := _try_page_preview(page, orientation, should_cancel, allow_lzw=True)) is not None:
                return preview
    except InterruptedError:
        raise
    except (OSError, ValueError, struct.error, tifffile.TiffFileError):
        pass
    finally:
        if close_tif and tif is not None:
            tif.close()
    return None


def _decode_jpeg_ranges(stream, ranges, file_size, orientation, should_cancel, seen=None):
    from core import resource_policy
    for offset, length in ranges:
        if seen is not None:
            if (offset, length) in seen:
                continue
            seen.add((offset, length))
        _check_preview_cancel(should_cancel)
        if not (0 < length <= 32 * 1024 * 1024 and 0 <= offset <= file_size - length):
            continue
        stream.seek(offset)
        if stream.read(2) != b'\xff\xd8':
            continue
        try:
            resource_policy.require_memory(length * 2)
        except MemoryError:
            continue
        stream.seek(offset)
        encoded = stream.read(length)
        if len(encoded) == length and (preview := _decode_pil_preview_bytes(encoded, orientation, should_cancel)) is not None:
            return preview
    return None


def _raw_rw2_preview(path, orientation, should_cancel=None):
    from core import raw_container_previews as containers
    try:
        with open(path, 'rb') as stream:
            if stream.read(4) != containers.RW2_MAGIC:
                return None
            file_size = os.fstat(stream.fileno()).st_size
            return _decode_jpeg_ranges(stream, containers.rw2_jpeg_ranges(stream, file_size, should_cancel),
                                       file_size, orientation, should_cancel)
    except InterruptedError:
        raise
    except OSError:
        return None


def _raw_tiff_jpeg_preview(tif, path, orientation, should_cancel=None):
    from core.batch_converter import _raw_preview_pages, _tiff_tag_integers
    pages = list(_raw_preview_pages(tif, should_cancel))
    _sort_preview_pages(pages)
    file_size = getattr(tif.filehandle, 'size', None)
    if file_size is None:
        try:
            file_size = os.path.getsize(path)
        except OSError:
            return None
    fh, seen_ranges = tif.filehandle, set()
    for page in pages:
        _check_preview_cancel(should_cancel)
        offsets, lengths = _tiff_tag_integers(page.tags.get(513)), _tiff_tag_integers(page.tags.get(514))
        ranges = list(zip(offsets, lengths)) if (offsets is not None and lengths is not None and len(offsets) == len(lengths)) else []
        is_jpeg_ifd = int(page.photometric) in (2, 6) and int(page.compression) in (6, 7)
        if is_jpeg_ifd and len(page.dataoffsets) == 1:
            ranges.append((int(page.dataoffsets[0]), int(page.databytecounts[0])))
        if (preview := _decode_jpeg_ranges(fh, ranges, file_size, orientation, should_cancel, seen_ranges)) is not None:
            return preview
        if (is_jpeg_ifd and 1 < len(page.dataoffsets) == len(page.databytecounts)
                and 0 < sum(int(c) for c in page.databytecounts) <= 32 * 1024 * 1024
                and max(page.imagewidth, page.imagelength) <= 4096 and page.imagewidth * page.imagelength <= 12_000_000):
            if (preview := _try_page_preview(page, orientation, should_cancel)) is not None:
                return preview
    return None


@contextmanager
def _open_rawpy(raw, path):
    if raw is not None:
        yield raw
        return
    import rawpy
    with rawpy.RawPy() as opened:
        opened.open_file(path)
        yield opened


def _raw_preview(raw, orientation, path, should_cancel=None):
    """Read bounded embedded display pixels without unpacking the sensor."""
    import rawpy
    import tifffile
    from core.batch_converter import _embedded_raw_jpegs
    _check_preview_cancel(should_cancel)
    tif, fallback_shape = _raw_preview_open_tif.get(), _raw_preview_fallback_shape.get()
    if (preview := _raw_rw2_preview(path, orientation, should_cancel)) is not None:
        return preview
    if not (tif is not None and getattr(_embedded_raw_jpegs, '__module__', '') == 'core.batch_converter'):
        for encoded in _embedded_raw_jpegs(path, should_cancel=should_cancel):
            preview = _decode_pil_preview_bytes(encoded, orientation, should_cancel)
            _check_preview_cancel(should_cancel)
            if preview is not None:
                return preview
    owned_tif = None
    try:
        if tif is None:
            from core.image_loader import _RAW_TIFF_MAGICS
            try:
                with open(path, 'rb') as stream:
                    if stream.read(4) in _RAW_TIFF_MAGICS:
                        owned_tif = tif = tifffile.TiffFile(path)
            except (OSError, ValueError, struct.error, tifffile.TiffFileError):
                tif = None
        if tif is not None and (preview := _raw_tiff_jpeg_preview(tif, path, orientation, should_cancel)) is not None:
            return preview
        if (preview := _raw_bitmap_preview(path, orientation, should_cancel, tif=tif)) is not None:
            return preview
    finally:
        if owned_tif is not None:
            owned_tif.close()
    from core.resource_policy import require_memory
    require_memory(PREVIEW_DECODE_BUDGET)
    _check_preview_cancel(should_cancel)
    try:
        with _open_rawpy(raw, path) as raw_obj:
            _check_preview_cancel(should_cancel)
            sizes = getattr(raw_obj, 'sizes', None)
            raw_pixels = (max(int(getattr(sizes, 'width', 0) or 0) * int(getattr(sizes, 'height', 0) or 0),
                              int(getattr(sizes, 'raw_width', 0) or 0) * int(getattr(sizes, 'raw_height', 0) or 0))
                          if sizes is not None else 0)
            if raw_pixels <= 500_000_000:
                thumb = raw_obj.extract_thumb()
                _check_preview_cancel(should_cancel)
                if thumb.format == rawpy.ThumbFormat.JPEG and len(thumb.data) <= 32 * 1024 * 1024:
                    with Image.open(BytesIO(thumb.data)) as image:
                        return _orient(_pil_preview(image, should_cancel=should_cancel), orientation)
                if (thumb.format == rawpy.ThumbFormat.BITMAP and thumb.data.ndim == 3
                        and thumb.data.shape[2] == 3 and thumb.data.nbytes * 4 <= PREVIEW_DECODE_BUDGET):
                    return _orient(_small(cv2.cvtColor(thumb.data, cv2.COLOR_RGB2BGR)), orientation)
    except (rawpy.LibRawNoThumbnailError, rawpy.LibRawUnsupportedThumbnailError, OSError):
        pass
    w, h = ((raw.sizes.width, raw.sizes.height) if raw is not None
            else (fallback_shape[1], fallback_shape[0]) if fallback_shape is not None else (PREVIEW_EDGE, PREVIEW_EDGE))
    logger.warning('RAW preview unavailable without sensor decode path=%s', path)
    return _orient(_unavailable_preview(w, h), orientation)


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
_retired_source_groups = []


def _source_lifetime_key(path):
    return os.path.normcase(os.path.realpath(os.path.abspath(os.fspath(path))))


def _release_source_lifetime(path):
    callbacks = []
    with _source_lifetime_lock:
        remaining = _source_lifetime_counts[path] - 1
        if remaining:
            _source_lifetime_counts[path] = remaining
        else:
            del _source_lifetime_counts[path]
        for group in tuple(_retired_source_groups):
            if not any(_source_lifetime_counts.get(item, 0) for item in group[0]):
                _retired_source_groups.remove(group)
                callbacks.append(group[1])
    for callback in callbacks:
        callback()


def retire_owned_files(paths, cleanup):
    keys = frozenset(_source_lifetime_key(path) for path in paths)
    with _source_lifetime_lock:
        if any(_source_lifetime_counts.get(path, 0) for path in keys):
            _retired_source_groups.append((keys, cleanup))
            return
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
    _jpeg_components: int = 0
    _jpeg_single_scan: bool = False
    _tiff_strip_bytes: int = 0
    _raw_kind: str = ""
    _raw_develop_dirty: bool = False
    _raw_develop_override: object = None

    def __post_init__(self):
        path = _source_lifetime_key(self.path)
        with _source_lifetime_lock:
            _source_lifetime_counts[path] = _source_lifetime_counts.get(path, 0) + 1
        weakref.finalize(self, _release_source_lifetime, path)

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

    def cached_pixels(self):
        self.validate_source()
        return SOURCE_CACHE.get(self._source_cache_key())

    def _lookup_cached(self, cache, should_cancel):
        hit = cache.get(self, should_cancel=should_cancel) if cache is not None else None
        return hit if hit is not None else SOURCE_CACHE.get(self._source_cache_key())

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
            SOURCE_CACHE.make_room(self.nbytes)
        with _admit_source_decode(frame_resolution_bytes(self), should_cancel):
            return self._decode(key, cache if store_result else None, should_cancel)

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
            elif os.path.splitext(self.path)[1].lower() in ('.tif', '.tiff'):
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

    def full_resolution(self, *, should_cancel=None, cache_result=True):
        return _resolve_static_view(self, self.source, self, 'Prepared frame', should_cancel)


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


def _fits_region(shape, x, y, width, height):
    return x >= 0 and y >= 0 and width >= 0 and height >= 0 and x + width <= shape[1] and y + height <= shape[0]


def _crop_array(image, x, y, width, height, channels=None):
    crop = image[y:y + height, x:x + width]
    return crop[:, :, :channels] if channels is not None and crop.ndim == 3 else crop


def _crop_pixels(image, *, x, y, width, height, channels):
    return _crop_array(image, x, y, width, height, channels)


def crop_frame(frame, x, y, width, height, *, channels=None, should_cancel=None, store_source=None):
    if store_source is None:
        store_source = not (isinstance(frame, (SourceFrame, ProcessedFrame))
                            and not isinstance(frame, (RetainedFrame, PreparedFrame)))
    shape = (height, width, channels) if (channels is not None and frame.ndim == 3) else (height, width) + frame.shape[2:]
    return process_frame(frame, partial(_crop_pixels, x=x, y=y, width=width, height=height, channels=channels),
                         shape=shape, should_cancel=should_cancel, scratch_bytes=0, store_source=store_source)


def is_direct_rgb_tiff(frame):
    return bool(isinstance(frame, SourceFrame) and frame._rgb_tiff_offset is not None)


def _mmap_region_spec(frame_shape, dtype, width, height, channels):
    src_ch = frame_shape[2] if len(frame_shape) == 3 else 1
    out_ch = src_ch if channels is None or len(frame_shape) != 3 else channels
    out_shape = (height, width) if len(frame_shape) == 2 else (height, width, out_ch)
    return src_ch, out_ch, out_shape


def _read_mmap_rgb_region(stream, offset, frame_shape, dtype, x, y, width, height, channels, should_cancel, *, admit=True):
    from core import _alignment_kernels as _native_kernels
    from core.openfocus_alignment import _run_row_bands
    from core.registration import _warp_thread_budget
    from core.resource_policy import require_memory
    src_ch, out_ch, out_shape = _mmap_region_spec(frame_shape, dtype, width, height, channels)
    if width == 0 or height == 0:
        return np.empty(out_shape, dtype=dtype)
    if admit:
        require_memory(height * width * out_ch * dtype.itemsize)
    output = np.empty(out_shape, dtype=dtype)
    with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        rgb_full = np.ndarray(frame_shape, dtype=dtype, buffer=mm, offset=offset)
        try:
            rgb_crop = rgb_full[y:y + height, x:x + width]
            if len(frame_shape) == 3 and src_ch == 3 and out_ch == 3 and _native_kernels.available() and dtype in (np.uint8, np.uint16):
                swap_fn = _native_kernels.swap_rgb_to_bgr_rows_u8 if dtype == np.uint8 else _native_kernels.swap_rgb_to_bgr_rows_u16
                _run_row_bands(height, 128, should_cancel, swap_fn, rgb_crop, output,
                               parallel_pixels=height * width, workers=_warp_thread_budget())
            else:
                bgr_crop = rgb_crop[..., ::-1] if rgb_crop.ndim == 3 else rgb_crop
                output[...] = bgr_crop[:, :, :channels] if (channels is not None and bgr_crop.ndim == 3) else bgr_crop
            del rgb_crop
        finally:
            del rgb_full
    return output


def _read_direct_rgb_tiff_region(frame, x, y, width, height, *, channels=None, should_cancel=None):
    from core.resource_policy import require_memory
    _check_resolution_cancel(should_cancel)
    if not is_direct_rgb_tiff(frame):
        raise TypeError('_read_direct_rgb_tiff_region requires a direct-mapped RGB SourceFrame')
    if not _fits_region(frame.shape, x, y, width, height):
        raise ValueError('Requested region does not fit the frame')
    dtype = np.dtype(frame.dtype)
    _, out_ch, out_shape = _mmap_region_spec(frame.shape, dtype, width, height, channels)
    if width == 0 or height == 0:
        return np.empty(out_shape, dtype=dtype)
    require_memory(height * width * out_ch * dtype.itemsize)
    with frame._open_direct_tiff() as stream:
        output = _read_mmap_rgb_region(stream, frame._rgb_tiff_offset, frame.shape, dtype,
                                       x, y, width, height, channels, should_cancel, admit=False)
    _check_resolution_cancel(should_cancel)
    return output


def _is_uncompressed_contiguous_linear_dng(frame):
    return bool(
        isinstance(frame, SourceFrame) and frame.linear_metadata is not None
        and frame._raw_kind == 'linear_direct' and frame.scale == 1 and not frame.transforms
        and frame.orientation == 1 and frame.ndim == 3 and frame.shape[2] == 3
        and frame.dtype == np.dtype(np.uint16)
        and os.path.splitext(frame.path)[1].lower() in ('.dng', '.tif', '.tiff')
    )


@contextmanager
def _open_verified_tiff_stream(frame, *, linear_dng=False):
    import tifffile
    with open(frame.path, 'rb') as stream:
        generation = _file_generation(stream)
        if (generation[:2] if generation is not None else _fingerprint(frame.path)) != frame.fingerprint:
            raise OSError(f'Source changed since it was opened; reopen the stack: {frame.path}')
        info = None
        if linear_dng or generation is not None:
            with tifffile.TiffFile(stream) as tif:
                if linear_dng:
                    from core.image_loader import linear_raw_metadata_matches
                    from utils.linear_dng import _read_linear_dng_header_from_tif
                    metadata, direct_info = _read_linear_dng_header_from_tif(tif)
                    if not linear_raw_metadata_matches(metadata, frame.linear_metadata):
                        raise ValueError(f'Camera calibration changed: {frame.path}')
                    if (direct_info is not None and direct_info.is_memmappable
                            and direct_info.samplesperpixel == 3
                            and (direct_info.height, direct_info.width, 3) == frame.shape):
                        info = direct_info
                else:
                    page = tif.pages[frame.page]
                    if (page.is_memmappable and int(page.photometric) == 2 and page.axes == 'YXS'
                            and page.shape == frame.shape and page.samplesperpixel == 3
                            and page.dtype == frame.dtype and frame.dtype in (np.uint8, np.uint16)
                            and frame.dtype.newbyteorder(tif.byteorder).isnative
                            and page.bitspersample == frame.dtype.itemsize * 8):
                        info = page.dataoffsets[0]
        if generation is not None and _file_generation(stream) != generation:
            raise OSError(f'Source changed while opening the {"DNG" if linear_dng else "TIFF"}: {frame.path}')
        yield stream, generation, info


def _read_direct_linear_dng_region(frame, x, y, width, height, *, channels=None, should_cancel=None):
    from core.resource_policy import require_memory
    _check_resolution_cancel(should_cancel)
    if not _fits_region(frame.shape, x, y, width, height):
        return None
    dtype = np.dtype(np.uint16)
    _, out_ch, out_shape = _mmap_region_spec(frame.shape, dtype, width, height, channels)
    if width == 0 or height == 0:
        return np.empty(out_shape, dtype=dtype)
    require_memory(height * width * out_ch * dtype.itemsize)
    with _open_verified_tiff_stream(frame, linear_dng=True) as (stream, _, direct_info):
        if direct_info is None:
            return None
        output = _read_mmap_rgb_region(stream, direct_info.dataoffsets[0], frame.shape, dtype,
                                       x, y, width, height, channels, should_cancel, admit=False)
        _ensure_unchanged(frame.path, frame.fingerprint, 'Source changed while reading DNG region')
    _check_resolution_cancel(should_cancel)
    return output


def _unwrap_region_target(frame, x, y, width, height, channels, should_cancel):
    from core.registration import _merge_cancel_callbacks
    target, rx, ry, rw, rh, rc = frame, int(x), int(y), int(width), int(height), channels
    while type(target) is ProcessedFrame and isinstance(target.processor, partial) and target.processor.func is _crop_pixels:
        kw = target.processor.keywords
        if not _fits_region((kw['height'], kw['width']), rx, ry, rw, rh):
            return None
        left, top, inner_c, src_shape = kw['x'], kw['y'], kw.get('channels'), target.source.shape
        if not _fits_region(src_shape, left, top, kw['width'], kw['height']) or (
                inner_c is not None and len(src_shape) == 3 and not 0 <= inner_c <= src_shape[2]):
            return None
        rx, ry = rx + int(left), ry + int(top)
        rc = inner_c if rc is None else (min(rc, inner_c) if inner_c is not None else rc)
        target = target.source
        if isinstance(target, ProcessedFrame):
            should_cancel = _merge_cancel_callbacks(should_cancel, target.should_cancel)
    return target, rx, ry, rw, rh, rc, should_cancel


def _copy_region_pixels(crop, should_cancel):
    from core.resource_policy import require_memory
    require_memory(crop.nbytes)
    pixels = np.array(crop, copy=True, order='C')
    _check_resolution_cancel(should_cancel)
    return pixels


def _crop_cached_frame(cache, target_frame, x, y, width, height, channels, borrow, should_cancel):
    if cache is None or not isinstance(target_frame, (SourceFrame, ProcessedFrame)):
        return None
    if (hit := cache.get(target_frame, should_cancel=should_cancel)) is None:
        return None
    crop = _crop_array(hit, x, y, width, height, channels)
    return crop if borrow else _copy_region_pixels(crop, should_cancel)


def _try_resolve_region_direct(frame, x, y, width, height, *, channels=None, should_cancel=None, borrow=False,
                               tile_mask=None):
    from core import frame_resolution_cache as _resolution_cache
    from core import openfocus_alignment as _oa
    from core.registration import PerspectiveWarp, _ORIGINAL_PERSPECTIVE_CALL, _merge_cancel_callbacks
    if isinstance(frame, ProcessedFrame):
        should_cancel = _merge_cancel_callbacks(should_cancel, frame.should_cancel)
    _check_resolution_cancel(should_cancel)
    if frame.ndim < 2 or not _fits_region(frame.shape, x, y, width, height):
        return None
    cache = _resolution_cache.current()
    if (cached := _crop_cached_frame(cache, frame, x, y, width, height, channels, borrow, should_cancel)) is not None:
        return cached
    if (unwrapped := _unwrap_region_target(frame, x, y, width, height, channels, should_cancel)) is None:
        return None
    target, tx, ty, tw, th, tc, should_cancel = unwrapped
    _check_resolution_cancel(should_cancel)
    if target is not frame and (cached := _crop_cached_frame(cache, target, tx, ty, tw, th, tc, borrow, should_cancel)) is not None:
        return cached
    if tile_mask is not None and not (
            type(target) is ProcessedFrame and isinstance(target.processor, partial)
            and target.processor.func is _oa._ORIGINAL_APPLY_ALIGNMENT
            and target.processor.keywords.get('interpolation') == 'lanczos'):
        return None
    if is_direct_rgb_tiff(target):
        return _read_direct_rgb_tiff_region(target, tx, ty, tw, th, channels=tc, should_cancel=should_cancel)
    if _is_uncompressed_contiguous_linear_dng(target) and (
            direct_linear := _read_direct_linear_dng_region(target, tx, ty, tw, th, channels=tc, should_cancel=should_cancel)) is not None:
        return direct_linear
    if type(target) is not ProcessedFrame:
        return None
    processor, inner = target.processor, (getattr(cache, '_cache', cache) if cache is not None else None)
    if (borrow and cache is not None and getattr(cache, 'enabled', True)
            and not getattr(cache, 'degraded', False) and not getattr(cache, 'read_only', False)
            and not getattr(cache, 'closed', False)
            and (inner is None or inner._used + target.nbytes <= inner.max_bytes)):
        return None
    if isinstance(processor, FusionColorTransform):
        if isinstance(target.source, np.ndarray):
            from core.frame_storage import frame_region
            with frame_region(target.source, (slice(ty, ty + th), slice(tx, tx + tw))) as pixels:
                region = processor(pixels, should_cancel=should_cancel)
        else:
            pixels = _try_resolve_region_direct(target.source, tx, ty, tw, th, should_cancel=should_cancel, borrow=borrow)
            if pixels is None:
                return None
            region = processor(pixels, should_cancel=should_cancel)
        return region if tc is None else region[..., :tc]
    if (warp := _match_alignment_processor(processor)) is None:
        return None
    kind, target_obj, interp, proc_cancel = warp
    if kind == 'perspective':
        region = target_obj.warp_region(target.source, tx, ty, tw, th, channels=tc, should_cancel=should_cancel)
    elif kind == 'alignment' and processor.func is _oa.apply_alignment and _oa.apply_alignment is _oa._ORIGINAL_APPLY_ALIGNMENT:
        region = _oa.apply_alignment_region(target.source, target_obj, tx, ty, tw, th, channels=tc, interpolation=interp,
                                            should_cancel=_merge_cancel_callbacks(should_cancel, proc_cancel),
                                            tile_mask=tile_mask)
    elif kind == 'translation' and processor.func is _oa.apply_translation and _oa.apply_translation is _oa._ORIGINAL_APPLY_TRANSLATION:
        region = _oa.apply_translation_region(target.source, target_obj, tx, ty, tw, th, channels=tc,
                                              should_cancel=_merge_cancel_callbacks(should_cancel, proc_cancel))
    else:
        return None
    _check_resolution_cancel(should_cancel)
    return region


def resolve_active_tiles(frame, tiles, tile_size, should_cancel):
    """Borrow cached pixels or resample contributing tiles without caching a partial frame."""
    from core import frame_resolution_cache
    from core.registration import _merge_cancel_callbacks

    cache = frame_resolution_cache.current()
    if (type(frame) is not ProcessedFrame or not getattr(cache, 'read_only', False)
            or frame.shape[0] < 16 or frame.shape[2:] != (3,)
            or frame.dtype not in (np.uint8, np.uint16) or tiles.all()):
        return None
    should_cancel = _merge_cancel_callbacks(should_cancel, frame.should_cancel)
    exposure = frame.processor if type(frame.processor) is _ExposureGain else None
    if exposure is not None:
        if (hit := cache.get(frame, should_cancel=should_cancel)) is not None:
            return hit
        # The depth pass must already have measured the entire aligned frame.
        if exposure.gain is None or exposure.normalize:
            return None
        frame = frame.source
    h, w = frame.shape[:2]
    mask = np.ascontiguousarray(tiles, dtype=np.bool_).view(np.uint8)
    pixels = _try_resolve_region_direct(frame, 0, 0, w, h, should_cancel=should_cancel,
                                        borrow=True, tile_mask=(mask, tile_size))
    if pixels is None or exposure is None:
        return pixels
    from core.resource_policy import require_memory
    require_memory(pixels.nbytes + _exposure_workspace_bytes(frame))
    return exposure._apply(pixels, should_cancel)


def read_rgb_tiff_rows(frame, y0, y1, dest_buf, *, should_cancel=None):
    _check_resolution_cancel(should_cancel)
    if not is_direct_rgb_tiff(frame):
        raise TypeError('read_rgb_tiff_rows requires a direct-mapped RGB SourceFrame')
    row_count = int(y1) - int(y0)
    if row_count <= 0:
        return dest_buf[:0]
    row_bytes = frame.shape[1] * frame.shape[2] * frame.dtype.itemsize
    expected_bytes = row_count * row_bytes
    view = memoryview(dest_buf[:row_count]).cast('B')
    with frame._open_direct_tiff() as stream:
        stream.seek(frame._rgb_tiff_offset + int(y0) * row_bytes)
        offset = 0
        while offset < expected_bytes:
            _check_resolution_cancel(should_cancel)
            n = stream.readinto(view[offset:expected_bytes])
            if not n:
                raise OSError(f'Truncated RGB TIFF row read from {frame.path}')
            offset += n
    _check_resolution_cancel(should_cancel)
    return dest_buf[:row_count]


@contextmanager
def borrow_frame_region(frame, key, *, should_cancel=None):
    from core.frame_storage import frame_region
    if (isinstance(frame, ProcessedFrame) and not isinstance(frame, (PreparedFrame, RetainedFrame))
            and isinstance(key, tuple) and len(key) == 2
            and all(isinstance(s, slice) and s.step in (None, 1) and s.start is not None and s.stop is not None for s in key)):
        sy, sx = key
        direct = _try_resolve_region_direct(
            frame, int(sx.start), int(sy.start), int(sx.stop) - int(sx.start), int(sy.stop) - int(sy.start),
            should_cancel=should_cancel, borrow=True)
        if direct is not None:
            with frame_region(direct) as region:
                yield region
            return
    image = resolve_frame(frame, should_cancel=should_cancel)
    if isinstance(frame, SourceFrame) and frame._rgb_tiff_offset is not None:
        yield image[key]
    else:
        with frame_region(image, key) as region:
            yield region


def resolve_region(frame, x, y, width, height, *, channels=None, should_cancel=None):
    from core.frame_storage import scratch_directory
    _check_resolution_cancel(should_cancel)
    region = crop_frame(frame, x, y, width, height, channels=channels)
    if (direct := _try_resolve_region_direct(frame, x, y, width, height, channels=channels, should_cancel=should_cancel)) is not None:
        if direct.shape != region.shape:
            raise ValueError('Requested region does not fit the frame')
        return direct if (direct.flags.owndata and direct.flags.c_contiguous) else _copy_region_pixels(direct, should_cancel)
    with scratch_directory():
        select_frame_scratch((frame,), should_cancel=should_cancel)
        crop = region.processor(resolve_frame(frame, should_cancel=should_cancel))
    if crop.shape != region.shape:
        raise ValueError('Requested region does not fit the frame')
    return _copy_region_pixels(crop, should_cancel)


def _normalize_frame(image, *, should_cancel, gain=1.0):
    from core.frame_storage import create_transient_frame
    from utils.image_utils import apply_exposure_gain
    output = create_transient_frame(image.shape, np.float32)
    for y in range(0, image.shape[0], 128):
        _check_resolution_cancel(should_cancel)
        pixels, strip = image[y:y + 128], output[y:y + 128]
        if image.dtype == np.uint16:
            np.multiply(pixels, np.float32(255.0 / 65535.0), out=strip, dtype=np.float32)
        else:
            np.copyto(strip, pixels, casting='unsafe')
        if (adjusted := apply_exposure_gain(strip, gain, copy=False)) is not strip:
            strip[:] = adjusted
    return output


def normalize_frames(frames, should_cancel=None):
    if not any(frame.dtype == np.uint16 for frame in frames):
        return list(frames)
    normalize = partial(_normalize_frame, should_cancel=should_cancel)
    return [
        frame if frame.dtype == np.float32 else process_frame(
            frame, normalize, dtype=np.float32, should_cancel=should_cancel, store_source=False,
            scratch_bytes=frame.size * 4 + min(frame.shape[0], 128) * math.prod(frame.shape[1:]) * 4)
        for frame in frames
    ]


@dataclass(eq=False)
class _ExposureGain:
    gain: float | tuple[float, float, float] | None
    target: float | tuple[float, float, float] | None
    should_cancel: object
    normalize: bool = False

    def __call__(self, image):
        return self._apply(image, self.should_cancel)

    def _apply(self, image, should_cancel, *, mapped=False):
        from core.frame_storage import create_frame, create_transient_frame, frame_region
        from utils.image_utils import _exposure_gain_for_means, _exposure_mean, apply_exposure_gain
        if self.gain is None:
            mean = _exposure_mean(image, should_cancel, normalize_uint16=True, match_rgb=isinstance(self.target, tuple))
            self.gain = _exposure_gain_for_means(mean, self.target)
        if self.normalize:
            return _normalize_frame(image, should_cancel=should_cancel, gain=self.gain)
        if self.gain == 1.0:
            return image
        output = (create_frame if mapped else create_transient_frame)(image.shape, image.dtype)
        with (frame_region(output, write=True) if mapped else nullcontext(output)) as destination:
            if self.target is not None and _uses_exposure_table(image.shape, image.dtype):
                _match_through_table(image, self.gain, destination, should_cancel)
            else:
                adjust = _matched_strip if self.target is not None else apply_exposure_gain
                for y in range(0, image.shape[0], 128):
                    _check_resolution_cancel(should_cancel)
                    destination[y:y + 128] = adjust(image[y:y + 128], self.gain)
        return output

    def can_preview(self, is_display, linear_metadata):
        return self.gain is not None and (self.gain == 1 or not is_display or linear_metadata is None)

    def preview(self, image, is_display, linear_metadata):
        if not self.can_preview(is_display, linear_metadata):
            return None
        if self.gain == 1:
            return image
        from utils.image_utils import apply_exposure_gain
        return (_matched_strip if self.target is not None else apply_exposure_gain)(image, self.gain)


def exposure_frames(frames, gains, should_cancel=None, *, normalize=False):
    result = []
    for frame, gain in zip(frames, gains):
        convert = normalize and frame.dtype != np.float32
        if gain == 1.0 and not convert:
            result.append(frame)
            continue
        strip = min(frame.shape[0], 128) * math.prod(frame.shape[1:])
        dtype, workspace = ((np.float32, frame.size * 4 + strip * 4) if convert
                            else (frame.dtype, frame.nbytes + strip * (4 + frame.dtype.itemsize)))
        result.append(process_frame(frame, _ExposureGain(gain, None, should_cancel, normalize=convert),
                                    dtype=dtype, should_cancel=should_cancel, store_source=False, scratch_bytes=workspace))
    return result


def _matched_strip(strip, gain):
    from utils.image_utils import apply_exposure_gain, normalize_fuse_input, quantize_fuse_output
    if strip.dtype == np.uint8:
        # Truncating a gain just below one darkens every nonzero sample.
        adjusted = apply_exposure_gain(strip.astype(np.float32), gain, copy=False)
        np.rint(adjusted, out=adjusted)
        return adjusted.astype(np.uint8)
    if strip.dtype == np.uint16:
        normalized, _ = normalize_fuse_input([strip])
        adjusted = apply_exposure_gain(normalized[0], gain)
        del normalized
        return quantize_fuse_output(adjusted, True)
    return apply_exposure_gain(strip, gain)


_EXPOSURE_TABLE_MIN_RATIO = 4


def _exposure_table_entries(shape, dtype):
    return (np.iinfo(dtype).max + 1) * (shape[2] if len(shape) == 3 else 1)


def _uses_exposure_table(shape, dtype):
    dtype = np.dtype(dtype)
    return dtype in (np.uint8, np.uint16) and len(shape) in (2, 3) and math.prod(shape) >= _EXPOSURE_TABLE_MIN_RATIO * _exposure_table_entries(shape, dtype)


def _exposure_table(gain, dtype, shape):
    codes = np.arange(np.iinfo(dtype).max + 1, dtype=dtype)
    ramp = codes[None, :] if len(shape) == 2 else np.repeat(codes[None, :, None], shape[2], axis=2)
    return np.ascontiguousarray(np.asarray(_matched_strip(ramp, gain))[0].reshape(codes.size, -1))


def _match_through_table(image, gain, output, should_cancel):
    from core.openfocus_alignment import _run_row_bands
    from core.registration import _warp_thread_budget
    from fusion_methods._openfocus_execution import cancellation_check, run_bands, uses_rows
    from fusion_methods._openfocus_kernels import table_rows
    table = _exposure_table(gain, image.dtype, image.shape)
    if image.ndim == 3 and image.flags.c_contiguous and output.flags.c_contiguous and (table == table[:, :1]).all():
        table = np.ascontiguousarray(table[:, :1])
        image, output = image.reshape(image.shape[0], -1), output.reshape(output.shape[0], -1)
    workers = 1 if uses_rows() else _warp_thread_budget()
    if workers > 1:
        _run_row_bands(image.shape[0], 128, cancellation_check(lambda: _check_resolution_cancel(should_cancel)),
                       table_rows, image, table, output, parallel_pixels=image.shape[0] * image.shape[1], workers=workers)
        return
    run_bands(image.shape[0], 128, lambda start, stop: (_check_resolution_cancel(should_cancel), table_rows(image, table, output, start, stop)))


def _exposure_workspace_bytes(frame):
    dtype = np.dtype(frame.dtype)
    strip = min(frame.shape[0], 128) * math.prod(frame.shape[1:]) * (12 if dtype == np.uint16 else 4 + dtype.itemsize)
    return max(strip, _exposure_table_entries(frame.shape, dtype) * 16) if _uses_exposure_table(frame.shape, dtype) else strip


def match_exposure_frames(frames, should_cancel=None, *, reference_index=0, match_rgb=False):
    from core.frame_resolution_cache import within_retention_limit
    from core.frame_storage import frame_region
    from utils.image_utils import _exposure_mean
    reference = frames[reference_index]
    with frame_region(resolve_frame(reference, should_cancel=should_cancel)) as pixels:
        target = _exposure_mean(pixels, should_cancel, normalize_uint16=True, match_rgb=match_rgb)
    store_sources = within_retention_limit(frames)
    return [
        process_frame(frame, _ExposureGain(1.0 if frame is reference else None, target, should_cancel),
                      store_source=store_sources, should_cancel=should_cancel,
                      scratch_bytes=frame.nbytes + _exposure_workspace_bytes(frame))
        for frame in frames
    ]


def crop_transparent_frames(frames, should_cancel=None):
    from core.transparency import crop_transparent_stack
    if not any(frame.ndim == 3 and frame.shape[2] == 4 for frame in frames):
        return frames, None
    first = resolve_frame(frames[0])
    _, region = crop_transparent_stack([first], should_cancel)
    shape, dtype, y0, y1, x0, x1, _ = region
    alpha = store_frame(first[:, :, 3])
    del first
    msg = 'Transparent PNG frames must have identical dimensions, bit depths and alpha masks'
    for frame in frames[1:]:
        _check_resolution_cancel(should_cancel)
        if frame.shape != shape or frame.dtype != dtype:
            raise ValueError(msg)
        image = resolve_frame(frame)
        for y in range(0, shape[0], 256):
            _check_resolution_cancel(should_cancel)
            if not np.array_equal(image[y:y + 256, :, 3], alpha[y:y + 256]):
                raise ValueError(msg)
        del image
    return [crop_frame(frame, x0, y0, x1 - x0, y1 - y0, channels=3, should_cancel=should_cancel) for frame in frames], region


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


def resolve_frames_in_order(frames, workers, *, should_cancel=None, thread_count=None, resource_preference='balanced'):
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
                       thread_count=None, max_in_flight=None, resource_preference='balanced',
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


def validate_frame_source(source):
    original = _original_source(source)
    if isinstance(original, SourceFrame):
        original.validate_source()


def _map_direct_tiff_frame(frame, is_linear_dng):
    with _open_verified_tiff_stream(frame, linear_dng=is_linear_dng) as (_, generation, info):
        if generation is not None and info is not None:
            offset = info.dataoffsets[0] if is_linear_dng else info
            return replace(frame, _rgb_tiff_offset=offset, _rgb_tiff_generation=generation)
    return frame


def map_native_rgb_tiffs(frames, should_cancel=None):
    result = []
    for frame in frames:
        _check_resolution_cancel(should_cancel)
        if type(frame) is ProcessedFrame and isinstance(frame.processor, FusionColorTransform):
            source, = map_native_rgb_tiffs((frame.source,), should_cancel)
            result.append(frame if source is frame.source else replace(frame, source=source))
            continue
        if isinstance(frame, SourceFrame) and frame.scale == 1 and not frame.transforms and frame.orientation == 1:
            ext = os.path.splitext(frame.path)[1].lower()
            is_tiff_rgb = not frame.raw_sensor_shape and frame.linear_metadata is None and ext in ('.tif', '.tiff')
            is_dng_u16 = frame.linear_metadata is not None and frame.dtype == np.dtype(np.uint16) and ext in ('.dng', '.tif', '.tiff')
            if is_tiff_rgb or is_dng_u16:
                frame = _map_direct_tiff_frame(frame, is_dng_u16)
        result.append(frame)
    return result


def materialize_for_repeated_access(frames, should_cancel=None, *, thread_count=0, resource_preference='balanced',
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
                                      should_cancel=should_cancel, original=original)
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
    return replace(frame, shape=shape, preview=preview, transforms=frame.transforms + (op,))


def _tiff_orientation(page):
    tag = getattr(page, 'tags', {}).get('Orientation')
    return int(tag.value) if tag is not None else 1


def _opencv_tiff_preview_bytes(page) -> int:
    working = page.imagewidth * page.imagelength * max(3, page.samplesperpixel) * np.dtype(page.dtype).itemsize * 4
    if working <= PREVIEW_DECODE_BUDGET and (size := getattr(getattr(getattr(page, 'parent', None), 'filehandle', None), 'size', None)) is not None:
        working += int(size) * 2
    return working


def _opencv_tiff_preview(page):
    if (unavailable := _check_preview_budget(_opencv_tiff_preview_bytes(page), page.imagewidth, page.imagelength,
                                             _tiff_orientation(page), 'TIFF native preview')) is not None:
        return unavailable
    from core.resource_policy import require_memory
    require_memory(_opencv_tiff_preview_bytes(page))
    ok, pages = cv2.imdecodemulti(np.memmap(page.parent.filehandle.path, dtype=np.uint8, mode='r'),
                                  flags=cv2.IMREAD_UNCHANGED, range=(page.index, page.index + 1))
    if not ok or len(pages) != 1:
        raise ValueError(f'Could not decode TIFF preview page {page.index + 1}')
    return _normalize_preview_bgr(pages[0], 'TIFF pages')


def _prefer_eager_opencv_lzw(page) -> bool:
    return _opencv_tiff_preview_bytes(page) <= PREVIEW_DECODE_BUDGET or not (hasattr(page, 'segments') and hasattr(page, 'is_tiled'))


def _full_tiff_preview_page(page) -> bool:
    """Whether the bounded preview of this page decodes the complete page anyway."""
    return (int(getattr(page, 'compression', 1)) == 5 and int(page.samplesperpixel) != 2
            and int(page.photometric) not in (3, 5) and _prefer_eager_opencv_lzw(page))


def _tiff_segment_budget(page, channels, itemsize, extra=0):
    seg_h = page.tilelength if page.is_tiled else min(page.imagelength, page.rowsperstrip)
    seg_w = page.tilewidth if page.is_tiled else page.imagewidth
    return seg_h, seg_w, seg_h * seg_w * channels * itemsize * 4 + max(page.databytecounts, default=0) * 2 + extra


def _check_opencv_lzw_alpha(page, should_cancel):
    from core.image_loader import UnsupportedTransparency
    _check_preview_cancel(should_cancel)
    if isinstance(_opencv_tiff_preview(page), _UnavailablePreview):
        raise UnsupportedTransparency('TIFF alpha cannot be safely validated within the preview budget')
    _check_preview_cancel(should_cancel)


def _validate_tiff_alpha(page, should_cancel=None):
    samples = page.samplesperpixel
    if samples not in (2, 4):
        return
    alpha, separate, dtype = samples - 1, page.planarconfig == 2, np.dtype(page.dtype)
    from core.image_loader import UnsupportedTransparency
    if dtype not in (np.dtype(np.uint8), np.dtype(np.uint16)):
        raise UnsupportedTransparency('Unsupported TIFF alpha sample type')
    opaque = np.iinfo(dtype).max
    if page.is_memmappable:
        mapped = page.asarray(out='memmap')
        for y in range(0, page.imagelength, 128):
            _check_preview_cancel(should_cancel)
            if np.min(mapped[alpha, y:y + 128, :] if separate else mapped[y:y + 128, :, alpha]) != opaque:
                raise UnsupportedTransparency('Transparent TIFF pages are unsupported')
        return
    if int(page.compression) == 5 and samples == 4 and not separate and _prefer_eager_opencv_lzw(page):
        _check_opencv_lzw_alpha(page, should_cancel)
        return
    segment_h, segment_w, working = _tiff_segment_budget(page, 4, dtype.itemsize)
    if working > PREVIEW_DECODE_BUDGET:
        raise UnsupportedTransparency('TIFF alpha cannot be safely validated within the preview budget')
    from core.resource_policy import require_memory
    require_memory(working)
    try:
        for segment, position, _ in page.segments(maxworkers=1, buffersize=0):
            _check_preview_cancel(should_cancel)
            plane, _, y, x, _ = position
            if separate and plane != alpha:
                continue
            if segment is None:
                if page.nodata == opaque:
                    continue
                raise UnsupportedTransparency('TIFF alpha segment is missing')
            hh, ww = min(segment_h, page.imagelength - y), min(segment_w, page.imagewidth - x)
            if hh > 0 and ww > 0 and np.min(segment[:, :hh, :ww, 0 if separate else alpha]) != opaque:
                raise UnsupportedTransparency('Transparent TIFF pages are unsupported')
    except UnsupportedTransparency:
        raise
    except (ImportError, ValueError):
        if samples == 2 or separate:
            raise UnsupportedTransparency('TIFF alpha cannot be validated without a TIFF codec')
        _check_opencv_lzw_alpha(page, should_cancel)


def _tiff_preview(page, should_cancel=None):
    _check_preview_cancel(should_cancel)
    h, w = page.imagelength, page.imagewidth
    step, channels, separate = max(1, math.ceil(max(h, w) / PREVIEW_EDGE)), page.samplesperpixel, page.planarconfig == 2
    if channels not in (1, 2, 3, 4) or (separate and channels != 2):
        raise ValueError('Unsupported TIFF sample/planar layout')
    orientation = _tiff_orientation(page)
    from core.image_loader import UnsupportedTransparency, cmyk_to_bgr, tiff_palette_bgr, validate_tiff_page
    path = page.parent.filehandle.path
    cmyk, palette = validate_tiff_page(path, page), int(page.photometric) == 3
    if _full_tiff_preview_page(page):
        return _opencv_tiff_preview(page)
    from core.resource_policy import require_memory
    itemsize = np.dtype(page.dtype).itemsize
    small_bytes = math.ceil(h / step) * math.ceil(w / step) * channels * itemsize * (4 if palette else 1)
    if page.is_memmappable:
        require_memory(small_bytes * 4)
        mapped = page.asarray(out='memmap')
        sampled = mapped[:, ::step, ::step].transpose(1, 2, 0) if separate else mapped[::step, ::step]
        small = np.array(sampled if sampled.ndim == 3 else sampled[:, :, None], copy=True)
        del sampled, mapped
    else:
        _, _, working = _tiff_segment_budget(page, channels, itemsize, small_bytes)
        if working > PREVIEW_DECODE_BUDGET:
            logger.warning('TIFF preview segment exceeds budget need=%d budget=%d', working, PREVIEW_DECODE_BUDGET)
            return _orient(_unavailable_preview(w, h), orientation)
        require_memory(working)
        small = np.full((math.ceil(h / step), math.ceil(w / step), channels), page.nodata if channels == 2 else 0, dtype=page.dtype)
        try:
            for segment, position, _ in page.segments(maxworkers=1, buffersize=0):
                _check_preview_cancel(should_cancel)
                if segment is None:
                    continue
                plane, _, y, x, _ = position
                y0, x0 = (-y) % step, (-x) % step
                sampled = segment[0][y0::step, x0::step]
                sy, sx = (y + y0) // step, (x + x0) // step
                hh, ww = min(sampled.shape[0], small.shape[0] - sy), min(sampled.shape[1], small.shape[1] - sx)
                if hh > 0 and ww > 0:
                    small[sy:sy + hh, sx:sx + ww, slice(plane, plane + 1) if separate else slice(None)] = sampled[:hh, :ww]
        except (ImportError, ValueError):
            if cmyk or palette or channels == 2:
                raise
            return _opencv_tiff_preview(page)
    if palette:
        return _orient(tiff_palette_bgr(page, small[:, :, 0]), orientation)
    if cmyk:
        tag = page.tags.get(34675)
        return _orient(cmyk_to_bgr(Image.fromarray(small, 'CMYK'), path, tag.value if tag is not None else b''), orientation)
    if channels == 2:
        if np.any(small[:, :, 1] != np.iinfo(small.dtype).max):
            raise UnsupportedTransparency('Transparent TIFF pages are unsupported')
        small, channels = small[:, :, :1], 1
    if int(page.photometric) == 0:
        small = np.iinfo(small.dtype).max - small
    if channels == 4 and np.any(small[:, :, 3] != np.iinfo(small.dtype).max):
        raise UnsupportedTransparency('Transparent TIFF pages are unsupported')
    from core.image_loader import _normalize_bgr
    return _orient(_normalize_bgr(small, src_rgb=True), orientation)


def _matching_tiff_previews(page, following, should_cancel):
    from itertools import chain
    orientation = _tiff_orientation(page)
    for c in chain(page.pages or (), following):
        _check_preview_cancel(should_cancel)
        if (c.is_reduced and not c.is_mask and 0 < c.imagewidth <= page.imagewidth and 0 < c.imagelength <= page.imagelength
                and abs(c.imagewidth * page.imagelength - c.imagelength * page.imagewidth) <= max(page.imagewidth, page.imagelength)
                and c.samplesperpixel == page.samplesperpixel and c.photometric == page.photometric
                and ('Orientation' not in c.tags or _tiff_orientation(c) == orientation)):
            yield c


def _tiff_embedded_preview(page, candidates, should_cancel):
    orientation = _tiff_orientation(page)
    for candidate in sorted((p for p in _matching_tiff_previews(page, candidates, should_cancel) if int(p.compression) != 5),
                            key=lambda p: p.imagewidth * p.imagelength, reverse=True):
        _check_preview_cancel(should_cancel)
        if (preview := _try_page_preview(candidate, orientation, should_cancel, use_page_orientation=True)) is not None:
            return preview
    return None


def _tiff_scan_entries(pages, page_index, header_only, should_cancel):
    selected = page_index if isinstance(page_index, frozenset) else None
    if (selected is not None and not selected) or (selected is None and page_index is not None and page_index < -1):
        return
    last_selected, entries = (max(selected) if selected is not None else page_index), enumerate(pages)

    def next_entry():
        _check_preview_cancel(should_cancel)
        return next(entries, None)
    entry = next_entry()
    while entry is not None:
        index, page = entry
        include = index in selected if selected is not None else page_index in (None, -1, index)
        if include and not getattr(page, 'is_reduced', False):
            following = []
            if not header_only:
                entry = next_entry()
                while entry is not None and getattr(entry[1], 'is_reduced', False):
                    following.append(entry[1])
                    entry = next_entry()
            yield index, page, following
            if index == last_selected or page_index == -1:
                return
            if not header_only:
                continue
        elif index == last_selected:
            return
        entry = next_entry()


def _append_tiff_px_size(tif, out_list, *, append_none=False):
    if out_list is None:
        return
    if tif is not None and getattr(tif, 'pages', None):
        from utils.scalebar import _calibration_from_tags, _rational
        try:
            tags = tif.pages[0].tags
            desc = tags[270].value if 270 in tags else ''
            if isinstance(desc, bytes):
                desc = desc.decode('latin-1')
            out_list.append(_calibration_from_tags(
                str(desc or ''), _rational(tags[282].value) if 282 in tags else None, int(tags[296].value) if 296 in tags else 2))
            return
        except (OSError, ValueError, TypeError, EOFError):
            pass
    if append_none:
        out_list.append(None)


def _record_scan_metadata(metadata_out, profiles_out, exif, profile):
    if metadata_out is not None:
        metadata_out.append((exif, profile))
    if profiles_out is not None:
        profiles_out.append(profile)


def _make_source_frame(path, page, h, w, channels, dtype, preview, stamp, scale, orientation, **kw):
    return SourceFrame(path, page, (max(1, int(h * scale)), max(1, int(w * scale)), channels), dtype, store_preview(preview),
                       stamp, scale, orientation, native_shape=(h, w, channels),
                       preview_is_available=not isinstance(preview, _UnavailablePreview), **kw)


def _retain_resolved_pixels(frame, pixels):
    """Keep a full decode the bounded preview already produced for the resolve path."""
    if _retain_decoded_sources.get() and _store_resolved_frame.get():
        SOURCE_CACHE.put(frame._source_cache_key(), pixels)


def _eager_tiff_page_preview(tif, path, index, page, orientation, scale, should_cancel):
    """Decode one page for its bounded preview and, when exact, for later resolution."""
    if (orientation != 1 or scale != 1.0 or not _full_tiff_preview_page(page)
            or _opencv_tiff_preview_bytes(page) > PREVIEW_DECODE_BUDGET):
        return _tiff_preview(page, should_cancel), None
    from core.image_loader import (UnsupportedColorSpace, UnsupportedDepth, UnsupportedTransparency,
                                   decode_tiff_page)
    from core.resource_policy import require_memory
    require_memory(_opencv_tiff_preview_bytes(page))
    try:
        full = decode_tiff_page(path, index, maxworkers=_tiff_workers.get(), tif=tif)
    except (UnsupportedTransparency, UnsupportedColorSpace, UnsupportedDepth):
        raise
    except (OSError, ValueError):
        return _tiff_preview(page, should_cancel), None
    _check_preview_cancel(should_cancel)
    return _small(_normalize_preview_bgr(full, 'TIFF pages')), full


def _scan_tiff(tif, path, stamp, scale, header_only, page_index, should_cancel, metadata_out, px_size_out, profiles_out):
    from core.image_loader import UnsupportedColorSpace, _safe_exif_bytes, _tiff_page_exif, _tiff_page_profile, strip_tiff_page_bytes, validate_tiff_page
    from utils.image_utils import SourceExifTooLarge
    _append_tiff_px_size(tif, px_size_out)
    frames, profile_cache = [], ({} if profiles_out is not None else None)
    for index, page, following in _tiff_scan_entries(tif.pages, page_index, header_only, should_cancel):
        if not validate_tiff_page(path, page):
            _validate_tiff_alpha(page, should_cancel)
        orientation = _tiff_orientation(page)
        w, h = _orient_dims(page.imagewidth, page.imagelength, orientation)
        preview, full = None, None
        if not header_only:
            preview = _tiff_embedded_preview(page, following, should_cancel)
            if preview is None:
                preview, full = _eager_tiff_page_preview(tif, path, index, page, orientation, scale, should_cancel)
        _check_preview_cancel(should_cancel)
        strip_bytes = strip_tiff_page_bytes(page, tif.filehandle.size) if orientation == 1 and scale == 1.0 else 0
        frame = _make_source_frame(
            path, index, h, w, 3, np.dtype(page.dtype), preview, stamp, scale, orientation,
            grayscale=(page.samplesperpixel in (1, 2) and page.photometric in (0, 1)), _tiff_strip_bytes=strip_bytes)
        frames.append(frame)
        if full is not None and frame.shape == full.shape and frame.dtype == full.dtype:
            _retain_resolved_pixels(frame, full)
        del preview, full
        if metadata_out is not None or profiles_out is not None:
            try:
                raw_exif = _tiff_page_exif(tif, page, path) if metadata_out is not None else b''
                profile = _tiff_page_profile(path, page, cache=profile_cache)
            except (SourceExifTooLarge, UnsupportedColorSpace, InterruptedError):
                raise
            except (OSError, ValueError, TypeError, EOFError):
                raw_exif, profile = b'', b''
            _record_scan_metadata(metadata_out, profiles_out, _safe_exif_bytes(path, raw_exif), profile)
    return frames


def _raw_file_generation(path):
    try:
        with open(path, 'rb') as stream:
            return _file_generation(stream)
    except OSError:
        return None


def _scan_linear_raw_calibration(path, raw, generation, tiff_source, should_cancel):
    from utils.linear_dng import _camera_raw_calibration, _linear_dng_calibration, _validate_metadata, is_dng_file
    if tiff_source:
        metadata = _linear_dng_calibration(path)
        _validate_metadata(metadata)
        return metadata
    metadata = None
    if generation is not None:
        with _raw_calibration_lock:
            entry = _raw_calibrations.get(path)
            if entry is not None and entry[0] == generation:
                metadata = entry[1]
    if metadata is None:
        if is_dng_file(path):
            metadata = _linear_dng_calibration(path)
            _validate_metadata(metadata)
            return metadata
        metadata = _camera_raw_calibration(path, raw)
    _check_preview_cancel(should_cancel)
    if generation is not None:
        if _raw_file_generation(path) != generation:
            raise OSError(f'Source changed while reading RAW calibration: {path}')
        with _raw_calibration_lock:
            _raw_calibrations[path] = generation, metadata
            _raw_calibrations.move_to_end(path)
            if len(_raw_calibrations) > _RAW_CALIBRATION_CACHE_LIMIT:
                _raw_calibrations.popitem(last=False)
    return metadata


def _raw_embedded_fallback(path, tif, header_only, should_cancel):
    """Embedded-preview scan result when LibRaw cannot open the RAW file.

    Returns (preview, sensor_shape, width, height, orientation); width/height
    are 0 when no usable embedded representation exists. Header-only scans
    read dimensions from TIFF pages without decoding pixels.
    """
    if not header_only:
        try:
            with _contextvar_scope(_raw_preview_open_tif, tif):
                preview = _raw_preview(None, 1, path, should_cancel)
        except (InterruptedError, MemoryError):
            raise
        except Exception:
            logger.debug('Embedded RAW preview decode failed', exc_info=True)
            return None, (), 0, 0, 1
        if preview is None or isinstance(preview, _UnavailablePreview):
            return None, (), 0, 0, 1
        return preview, (), int(preview.shape[1]), int(preview.shape[0]), 1
    import tifffile
    close_tif = False
    try:
        if tif is None:
            tif, close_tif = tifffile.TiffFile(path), True
        page = next(iter(tif.pages), None)
        if page is None:
            return None, (), 0, 0, 1
        width, height = _orient_dims(int(page.imagewidth), int(page.imagelength), 1)
        return None, (), width, height, 1
    except (InterruptedError, MemoryError):
        raise
    except Exception:
        logger.debug('Embedded RAW header scan failed', exc_info=True)
        return None, (), 0, 0, 1
    finally:
        if close_tif and tif is not None:
            tif.close()


def _scan_raw_source(tif, path, stamp, scale, linear, header_only, tiff_source, should_cancel, metadata_out, px_size_out, profiles_out):
    import rawpy
    from core.image_loader import _raw_oriented_size, _raw_output_icc_profile, _read_safe_exif, _safe_exif_bytes
    from core.resource_policy import raw_sensor_shape
    from utils.image_utils import SourceExifTooLarge
    generation = _raw_file_generation(path) if linear and not tiff_source else None
    metadata, raw_kind = None, 'cfa'
    if linear and tif is not None and bool(getattr(tif, 'is_dng', False)):
        from utils.linear_dng import _read_linear_dng_header_from_tif
        metadata, direct_info = _read_linear_dng_header_from_tif(tif)
        raw_kind = 'linear_direct' if direct_info is not None else 'cfa'
    frame_dtype = np.dtype(np.uint16)
    try:
        with rawpy.RawPy() as raw:
            raw.open_file(path)
            _check_preview_cancel(should_cancel)
            sensor_shape = raw_sensor_shape(raw.sizes)
            width, height = _raw_oriented_size(raw.sizes)
            orientation = (1, 2, 4, 3, 5, 8, 6, 7)[raw.sizes.flip] if raw.sizes.flip in range(8) else 1
            if linear and metadata is None:
                metadata = _scan_linear_raw_calibration(path, raw, generation, tiff_source, should_cancel)
            _check_preview_cancel(should_cancel)
            with _contextvar_scope(_raw_preview_open_tif, tif):
                preview = None if header_only else _raw_preview(raw, orientation, path, should_cancel)
    except InterruptedError:
        raise
    except (rawpy.LibRawError, OSError, ValueError):
        if linear:
            raise
        # The bundled LibRaw cannot unpack this RAW variant, but the file may
        # still carry a displayable embedded preview. Linear sensor scans stay
        # strict above because a preview is not sensor data.
        preview, sensor_shape, width, height, orientation = _raw_embedded_fallback(
            path, tif, header_only, should_cancel)
        if width <= 0 or height <= 0 or (not header_only and preview is None):
            raise
        if preview is not None:
            frame_dtype = preview.dtype
    _check_preview_cancel(should_cancel)
    _append_tiff_px_size(tif, px_size_out, append_none=True)
    if metadata_out is not None or profiles_out is not None:
        raw_profile = b'' if linear else _raw_output_icc_profile()
        raw_exif = b''
        if metadata_out is not None:
            if tif is not None and getattr(tif, 'filehandle', None) is not None:
                try:
                    from utils.raw_exif import read_tiff_raw_exif_from_stream
                    fh = tif.filehandle
                    fh.seek(0)
                    raw_exif = _safe_exif_bytes(path, read_tiff_raw_exif_from_stream(fh, fh.read(4)))
                except SourceExifTooLarge:
                    raise
                except Exception:
                    raw_exif = _read_safe_exif(path)
            else:
                raw_exif = _read_safe_exif(path)
        _record_scan_metadata(metadata_out, profiles_out, raw_exif, raw_profile)
    return _make_source_frame(path, 0, height, width, 3, frame_dtype, preview, stamp, scale, orientation,
                              linear_metadata=metadata, preview_is_display=True, raw_sensor_shape=sensor_shape, _raw_kind=raw_kind)


def _scan_pil_source(path, stamp, scale, extension, header_only, should_cancel, metadata_out, profiles_out):
    with Image.open(path) as image:
        from core.image_loader import _JPEG_EXTENSIONS, _pil_image_profile, _pil_metadata_from_image, _pil_source_dtype, validate_pil_header
        validate_pil_header(path, image)
        (raw_w, raw_h), bands = image.size, image.getbands()
        alpha, dtype, parsed_exif = ('A' in bands or 'transparency' in image.info), _pil_source_dtype(image), read_image_exif(image)
        orientation = int(parsed_exif.get(274, 1))
        width, height = _orient_dims(raw_w, raw_h, orientation)
        if metadata_out is not None:
            exif, profile = _pil_metadata_from_image(path, image, pre_exif=parsed_exif)
            _record_scan_metadata(metadata_out, profiles_out, exif, profile)
        elif profiles_out is not None:
            profiles_out.append(_pil_image_profile(path, image))
        preview = None
        if alpha:
            target = None if header_only else _scaled_size(raw_w, raw_h)
            alpha, preview = _inspect_pil_alpha(path, image, dtype, target=target, orientation=orientation, should_cancel=should_cancel)
            if preview is not None:
                preview = _orient(preview, orientation)
        grayscale = image.mode in ('1', 'L', 'I', 'I;16', 'I;16B') and not alpha
        jpeg_components = len(bands) if image.format == 'JPEG' and image.mode in ('L', 'RGB') and not alpha and extension in _JPEG_EXTENSIONS else 0
        jpeg_single_scan = _jpeg_header_is_single_scan(image, jpeg_components) if jpeg_components else None
        if not header_only and preview is None:
            preview = _orient(_pil_preview(image, itemsize=dtype.itemsize, alpha=alpha, jpeg_single_scan=jpeg_single_scan,
                                           orientation=orientation, should_cancel=should_cancel), orientation)
    _check_preview_cancel(should_cancel)
    return _make_source_frame(path, 0, height, width, 4 if alpha else 3, dtype, preview, stamp, scale, orientation,
                              grayscale=grayscale, _jpeg_components=jpeg_components, _jpeg_single_scan=bool(jpeg_single_scan))


def scan_source(path, scale=1.0, *, linear=False, header_only=False, page_index=None, should_cancel=None,
                metadata_out=None, px_size_out=None, profiles_out=None):
    """Read headers and bounded previews. A frozenset can select physical TIFF pages."""
    from core.image_loader import is_raw_source
    from utils.linear_dng import is_dng_file
    _check_preview_cancel(should_cancel)
    path = os.path.abspath(os.fspath(path))
    if not math.isfinite(scale) or not 0 < scale <= 1:
        raise ValueError('Source scale must be in (0, 1]')
    stamp, extension, frames = _fingerprint(path), os.path.splitext(path)[1].lower(), []
    tiff_source = extension in ('.tif', '.tiff')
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
