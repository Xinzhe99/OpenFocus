"""Translation and wide similarity search with reusable Q8.8 warps.

The wide detector uses float32 evaluation order. Plans retain immutable source
identities, never decoded frame stacks.
"""
from collections import deque
from dataclasses import asdict, dataclass
from concurrent.futures import ThreadPoolExecutor, wait
from contextvars import copy_context
from contextlib import closing, nullcontext
import hashlib
import math
import mmap
import os
import sys
import threading

import numpy as np

from constants import OPENFOCUS_WIDE_ALIGNMENT_BACKEND
from core import resource_policy
from core import _alignment_kernels as _native_kernels
from core.source_frames import resolve_frame, source_cache_growth_bytes, without_source_cache_growth
from core.registration_errors import AlignmentEstimationError, RejectedAlignmentFrame
from utils.logging_setup import get_logger

logger = get_logger(__name__)

_F32 = np.float32
F32 = np.float32
_PI_F32 = F32(math.pi)
_180_F32 = F32(180.0)
_HALF_F32 = F32(0.5)
_ONE_F32 = F32(1.0)
_FLIP = np.uint32(0x80000000)
_BIG = F32(1.0e6)
_WEIGHTS = (12, 64, 37, 2)
_HASH_CHUNK_BYTES = 4 * 1024 * 1024
_BGR_HASH_CHUNK_BYTES = _HASH_CHUNK_BYTES // 2
_PARALLEL_PIXEL_THRESHOLD = 512 * 512
_MAX_ALIGNMENT_WORKERS = min(16, os.cpu_count() or 1)
_PARALLEL_BATCH_LOCK = threading.Lock()
_ALIGNMENT_POOL = None
_IDENTITY_F8 = (0., 0., 0., 0., 0., 1., 1., 1.)
ALIGNMENT_PLAN_VERSION = 2
_OPENFOCUS_WIDE_ALIGNMENT_BACKEND = OPENFOCUS_WIDE_ALIGNMENT_BACKEND
_REFINE_LEVEL_CAP = 1024
_REFINE_CORR_GATE = 0.9928
_REFINE_SUPPORT_GATE = 0.5
_REFINE_COND_LIMIT = 1.e5
_REFINE_MIN_SAMPLES = 50
_REFINE_TEXTURE_SHARE = 1.e-3
_REFINE_MIN_LEVEL = 32
_REFINE_GRID_X = 80
_REFINE_GRID_Y = 64
_REFINE_RIM = 4
_REFINE_RIM_LONG_SIDE = 768
_REFINE_MAX_STEPS = 6
_REFINE_STEP_CORR_FLOOR = 0.5
_REFINE_CHANGE_MIN = 0.004
_REFINE_CHANGE_MAX = 3.0
_REFINE_TOP_MIN_SIDE = 192


def _measure_deferred_alignment():
    reg = sys.modules.get('core.registration')
    measure = getattr(reg, 'measure_deferred_alignment', None) if reg is not None else None
    return measure() if measure is not None else nullcontext()


def _is_bgr_rev(image):
    return (isinstance(image, np.ndarray) and image.flags.aligned and not image.flags.c_contiguous
            and image.ndim == 3 and image.shape[2] == 3
            and image.dtype in (np.uint8, np.uint16)
            and image[..., ::-1].flags.c_contiguous)


def _alignment_pool():
    global _ALIGNMENT_POOL
    if _ALIGNMENT_POOL is None:
        _ALIGNMENT_POOL = ThreadPoolExecutor(
            max_workers=_MAX_ALIGNMENT_WORKERS - 1, thread_name_prefix='openfocus-align',
        )
    return _ALIGNMENT_POOL


def _alignment_workers(work_items, min_items=_PARALLEL_PIXEL_THRESHOLD):
    if work_items < min_items:
        return 1
    reg = sys.modules.get('core.registration')
    var = getattr(reg, '_deferred_warp_threads', None) if reg is not None else None
    explicit = var.get() if var is not None else None
    if explicit is not None:
        try:
            value = explicit() if callable(explicit) else explicit
            return max(1, min(_MAX_ALIGNMENT_WORKERS, int(value)))
        except Exception:
            return 1
    return min(_MAX_ALIGNMENT_WORKERS, max(1, os.cpu_count() or 1))


def _check_cancel(should_cancel):
    if should_cancel is not None and should_cancel():
        from core.registration import RegistrationCancelled
        raise RegistrationCancelled()


def _run_parallel_indexed(workers, run_slice):
    if workers <= 1 or not _PARALLEL_BATCH_LOCK.acquire(blocking=False):
        return False
    futures = []
    try:
        pool = _alignment_pool()
        for idx in range(1, workers):
            futures.append(pool.submit(run_slice, idx))
        run_slice(0)
    except BaseException:
        for future in futures:
            future.cancel()
        raise
    finally:
        try:
            wait(futures)
        finally:
            _PARALLEL_BATCH_LOCK.release()
    for future in futures:
        future.result()
    return True


def _run_parallel_ranges(fn, args, ranges, trailing=()):
    bounds = list(ranges)
    return _run_parallel_indexed(
        len(bounds),
        lambda idx: fn(*args, *bounds[idx], *trailing),
    )


def _run_row_bands(rows, band, should_cancel, fn, *args, parallel_pixels=0, workers=None,
                   min_pixels=_PARALLEL_PIXEL_THRESHOLD):
    """Run a row-bounded native kernel, checking cancellation between batches."""
    if rows <= 0:
        _check_cancel(should_cancel)
        return
    if rows <= band or parallel_pixels < min_pixels:
        workers = 1
    elif workers is None:
        workers = _alignment_workers(parallel_pixels)
    workers = max(1, min(workers, _MAX_ALIGNMENT_WORKERS, (rows + band - 1) // band))
    if should_cancel is None:
        if workers > 1 and _run_parallel_ranges(fn, args, (
            (rows * i // workers, rows * (i + 1) // workers) for i in range(workers)
        )):
            return
        fn(*args, 0, rows)
        return
    wave = workers * band
    for w_start in range(0, rows, wave):
        _check_cancel(should_cancel)
        w_stop = min(rows, w_start + wave)
        if w_stop - w_start > band and _run_parallel_ranges(fn, args, (
            (s, min(w_stop, s + band)) for s in range(w_start, w_stop, band)
        )):
            continue
        for start in range(w_start, w_stop, band):
            if start != w_start:
                _check_cancel(should_cancel)
            fn(*args, start, min(w_stop, start + band))
    _check_cancel(should_cancel)


def _with_direct_tiff_view(source, src_shape, src_dtype, fn, *, y0=None, y1=None):
    """Map a direct-RGB TIFF temporarily, pass full array or row band to ``fn``, and release views."""
    with source._open_direct_tiff() as stream:
        with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            rgb_full = np.ndarray(
                src_shape, dtype=src_dtype, buffer=mm, offset=source._rgb_tiff_offset,
            )
            view = rgb_full[y0:y1] if y0 is not None else rgb_full
            try:
                return fn(view)
            finally:
                del view, rgb_full


def _copy_bgr_rev_crop(crop, is_bgr_rev_src, should_cancel, *, workers=None):
    """Copy a crop into C-contiguous BGR order using native RGB->BGR swap when available."""
    if (crop.ndim == 3 and crop.shape[2] == 3
            and is_bgr_rev_src and _native_kernels.available()):
        h, w = crop.shape[:2]
        out = np.empty((h, w, 3), dtype=crop.dtype)
        swap_fn = (_native_kernels.swap_rgb_to_bgr_rows_u8 if crop.dtype == np.uint8
                   else _native_kernels.swap_rgb_to_bgr_rows_u16)
        _run_row_bands(
            h, 128, should_cancel, swap_fn, crop[..., ::-1], out,
            parallel_pixels=h * w, workers=workers,
        )
        return out
    return np.array(crop, copy=True, order='C')


def _swap_bgr_inplace(warped, should_cancel, *, workers=None):
    """Convert an RGB-warped 3-channel buffer in place to BGR when native kernels exist."""
    if warped.ndim == 3 and warped.shape[2] == 3:
        if _native_kernels.available() and warped.dtype in (np.uint8, np.uint16):
            swap_fn = (_native_kernels.swap_bgr_inplace_rows_u8 if warped.dtype == np.uint8
                       else _native_kernels.swap_bgr_inplace_rows_u16)
            _run_row_bands(
                warped.shape[0], 128, should_cancel, swap_fn, warped,
                parallel_pixels=warped.shape[0] * warped.shape[1], workers=workers,
            )
            return warped
        return np.ascontiguousarray(warped[..., ::-1])
    return warped


def _geometry(frame, *, internal_float=False):
    shape = tuple(frame.shape)
    dtype = np.dtype(frame.dtype)
    if (len(shape) not in (2, 3) or min(shape[:2]) < 1
            or (len(shape) == 3 and shape[2] not in (1, 3, 4))):
        raise ValueError(f'Unsupported alignment shape: {shape}')
    if (dtype not in (np.dtype('uint8'), np.dtype('uint16'))
            and not (internal_float and dtype in (np.dtype('float32'), np.dtype('float64')))):
        raise ValueError(f'Alignment requires uint8 or uint16'
                         f'{" or normalized internal float32/float64" if internal_float else ""}, got {dtype}')
    return shape, dtype


def _hash_scratch_bytes(frame):
    """Upper bound for the temporary C-order buffer used by pixel hashing."""
    if not isinstance(frame, np.ndarray):
        return min(math.prod(frame.shape) * np.dtype(frame.dtype).itemsize, _HASH_CHUNK_BYTES)
    if frame.flags.c_contiguous:
        return 0
    if _is_bgr_rev(frame) and frame.shape[1] * 3 * frame.dtype.itemsize <= _BGR_HASH_CHUNK_BYTES:
        return min(frame.nbytes, _BGR_HASH_CHUNK_BYTES)
    return min(frame.nbytes, _HASH_CHUNK_BYTES)


def _hash_pixels(image, should_cancel):
    _check_cancel(should_cancel)
    digest = hashlib.sha256()
    image = np.asarray(image)
    if image.size == 0:
        _check_cancel(should_cancel)
        return digest.hexdigest()
    if image.flags.c_contiguous:
        view = memoryview(image).cast('B')
        step = len(view) if should_cancel is None else _HASH_CHUNK_BYTES
        for offset in range(0, len(view), step):
            _check_cancel(should_cancel)
            digest.update(view[offset:offset + step])
    elif _is_bgr_rev(image) and image.shape[1] * 3 * image.dtype.itemsize <= _BGR_HASH_CHUNK_BYTES:
        h, w = image.shape[:2]
        band = min(h, _BGR_HASH_CHUNK_BYTES // (w * 3 * image.dtype.itemsize))
        buf = np.empty((band, w, 3), dtype=image.dtype)
        src_rgb = image[..., ::-1]
        swap_fn = (
            (_native_kernels.swap_rgb_to_bgr_rows_u8 if image.dtype == np.uint8
             else _native_kernels.swap_rgb_to_bgr_rows_u16)
            if _native_kernels.available() else None
        )
        for start in range(0, h, band):
            _check_cancel(should_cancel)
            stop = min(h, start + band)
            out = buf[:stop - start]
            if swap_fn is not None:
                swap_fn(src_rgb[start:stop], out, 0, stop - start)
            else:
                out[...] = image[start:stop]
            digest.update(memoryview(out).cast('B'))
    else:
        items = min(image.size, max(1, _HASH_CHUNK_BYTES // image.itemsize))
        with np.nditer(image, flags=['external_loop', 'buffered'],
                       op_flags=['readonly', 'contig'], casting='no', order='C',
                       buffersize=items) as chunks:
            for chunk in chunks:
                _check_cancel(should_cancel)
                digest.update(memoryview(chunk).cast('B'))
    _check_cancel(should_cancel)
    return digest.hexdigest()


def _pixel_digest(image, should_cancel, *, source=None):
    _check_cancel(should_cancel)
    from core import frame_resolution_cache
    from core.source_frames import is_direct_rgb_tiff
    if source is not None and is_direct_rgb_tiff(source):
        return frame_resolution_cache.source_digest(
            source, lambda: _hash_pixels(image, should_cancel))
    return frame_resolution_cache.pixel_digest(
        image, lambda: _hash_pixels(image, should_cancel))


def _source_file_identity(frame):
    while not isinstance(frame, np.ndarray) and hasattr(frame, 'source'):
        frame = frame.source
    return (os.fspath(getattr(frame, 'path', '')), int(getattr(frame, 'page', 0)),
            tuple(getattr(frame, 'fingerprint', ())))


def _file_digest(path, should_cancel):
    """Hash the complete encoded file with bounded, cancellable reads."""
    _check_cancel(should_cancel)
    digest = hashlib.sha256()
    buffer = memoryview(bytearray(64 * 1024))
    with open(path, 'rb', buffering=0) as stream:
        while count := stream.readinto(buffer):
            _check_cancel(should_cancel)
            digest.update(buffer[:count])
    _check_cancel(should_cancel)
    return digest.hexdigest()


def _can_use_file_digest(frame, *, allow_mapped_tiff=False):
    from core.source_frames import SourceFrame, is_direct_rgb_tiff

    return (type(frame) is SourceFrame and not frame.transforms and frame.scale == 1.0
            and bool(frame.path) and bool(frame.fingerprint)
            and (allow_mapped_tiff or not is_direct_rgb_tiff(frame)))


def _build_file_source_fingerprint(frame, should_cancel, *, include_context=True):
    """Build a file-backed SourceFingerprint without requiring decoded pixels."""
    path, page, file_stamp = _source_file_identity(frame)
    context = _source_context(frame) if include_context else ''
    from core import frame_resolution_cache
    digest = frame_resolution_cache.file_digest(
        frame, lambda: _file_digest(path, should_cancel))
    identity = SourceFingerprint(tuple(frame.shape), np.dtype(frame.dtype).str,
                                 digest, path, page, file_stamp, context, digest_kind='file')
    identity.validate_file()
    return identity


def _build_source_fingerprint(frame, image, should_cancel, *, include_context=True):
    """Build a pixel identity or use encoded bytes for an unmodified file source."""
    if _can_use_file_digest(frame):
        return _build_file_source_fingerprint(frame, should_cancel, include_context=True)
    path, page, file_stamp = _source_file_identity(frame)
    context = _source_context(frame) if include_context else ''
    identity = SourceFingerprint(tuple(image.shape), image.dtype.str,
                                 _pixel_digest(image, should_cancel, source=frame),
                                 path, page, file_stamp, context)
    identity.validate_file()
    return identity


@dataclass(frozen=True)
class SourceFingerprint:
    """Decoded pixel identity plus the descriptor's file identity, if present."""

    shape: tuple
    dtype: str
    sha256: str
    path: str = ''
    page: int = 0
    file_stamp: tuple = ()
    context: str = ''
    digest_kind: str = 'pixel'

    @classmethod
    def from_dict(cls, source, *, geometry_validator=None):
        shape, dtype = tuple(source['shape']), np.dtype(source['dtype'])
        if geometry_validator is not None:
            from types import SimpleNamespace
            geometry_validator(SimpleNamespace(shape=shape, dtype=dtype, path=source['path']))
        digest = source['sha256']
        if len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError('Invalid source digest')
        return cls(
            shape, dtype.str, digest, source['path'], int(source['page']),
            tuple(source['file_stamp']), source.get('context', ''),
            source.get('digest_kind', 'pixel'),
        )

    def validate_file(self):
        if self.path and self.file_stamp:
            stat = os.stat(self.path)
            if (stat.st_size, stat.st_mtime_ns) != self.file_stamp:
                raise OSError(f'Source changed since alignment: {self.path}')

    def _matches_descriptor(self, source):
        return (tuple(source.shape) == self.shape
                and np.dtype(source.dtype).str == self.dtype
                and _source_file_identity(source) == (self.path, self.page, self.file_stamp)
                and (not self.context or _source_context(source) == self.context))

    def _validate_file_digest(self, should_cancel, source=None):
        from core import frame_resolution_cache
        compute = lambda: _file_digest(self.path, should_cancel)
        digest = compute() if source is None else frame_resolution_cache.file_digest(source, compute)
        if digest != self.sha256:
            raise ValueError('Alignment source pixels changed')
        self.validate_file()

    def _validate_file_descriptor(self, source, should_cancel):
        if not _can_use_file_digest(source, allow_mapped_tiff=True) or not self._matches_descriptor(source):
            raise ValueError('Alignment source identity changed')
        source.validate_source()
        self._validate_file_digest(should_cancel, source)

    def validate_direct_source(self, source_frame, should_cancel=None):
        """Validate a direct-mapped RGB TIFF source via render-scope digest if cached."""
        _check_cancel(should_cancel)
        from core import frame_resolution_cache
        from core.source_frames import is_direct_rgb_tiff
        if not is_direct_rgb_tiff(source_frame):
            return False
        if not self._matches_descriptor(source_frame):
            raise ValueError('Alignment source identity changed')
        if self.digest_kind == 'file':
            self._validate_file_descriptor(source_frame, should_cancel)
            return True
        digest = frame_resolution_cache.get_source_digest(source_frame)
        if digest is None:
            return False
        if digest != self.sha256:
            raise ValueError('Alignment source pixels changed')
        return True

    def validate_pixels(self, image, should_cancel=None, *, source=None):
        _check_cancel(should_cancel)
        self.validate_file()
        if tuple(image.shape) != self.shape or np.dtype(image.dtype).str != self.dtype:
            raise ValueError('Alignment source shape or dtype changed')
        if self.digest_kind == 'file' and self.path:
            if source is not None:
                self._validate_file_descriptor(source, should_cancel)
                return
            from core.image_loader import decode_image, decode_tiff_page
            self._validate_file_digest(should_cancel)
            resource_policy.require_memory(math.prod(self.shape[:2]) * 32 + self.file_stamp[0] * 2)
            gray = len(self.shape) == 2
            has_linear = False
            if self.context:
                import json
                try:
                    has_linear = bool(json.loads(self.context).get('linear_metadata'))
                except (ValueError, TypeError, AttributeError):
                    has_linear = False
            if has_linear:
                from utils.linear_dng import load_linear_raw
                disk_pixels, _ = load_linear_raw(self.path)
            elif os.path.splitext(self.path)[1].lower() in ('.tif', '.tiff'):
                disk_pixels = decode_tiff_page(self.path, self.page, preserve_grayscale=gray)
            else:
                disk_pixels = decode_image(self.path, allow_transparent_png=True, preserve_grayscale=gray)
            _check_cancel(should_cancel)
            if disk_pixels is not None and self.shape[2:] == (4,) and disk_pixels.shape[2:] == (3,):
                import cv2
                disk_pixels = cv2.cvtColor(disk_pixels, cv2.COLOR_BGR2BGRA)
            if (disk_pixels is None or disk_pixels.shape != self.shape
                    or disk_pixels.dtype.str != self.dtype
                    or not _alignment_pixels_equal(image, disk_pixels, should_cancel)):
                raise ValueError('Alignment source pixels changed')
            self.validate_file()
            return
        if _pixel_digest(image, should_cancel, source=source) != self.sha256:
            raise ValueError('Alignment source pixels changed')
        self.validate_file()


def _first_valid_index(length, predicate):
    low, high = 0, length
    while low < high:
        middle = (low + high) // 2
        if predicate(middle):
            low = middle + 1
        else:
            high = middle
    return low


@dataclass(frozen=True)
class TranslationTransform:
    """Translation in full-resolution pixels; sample at (x-dx, y-dy).

    The previous reference is already aligned to source zero, so pair_dx/dy
    and dx/dy are in that same anchor coordinate system.
    """

    source_index: int
    dx: float
    dy: float
    pair_dx: float
    pair_dy: float
    source: SourceFingerprint

    def __post_init__(self):
        if not all(math.isfinite(v) for v in (self.dx, self.dy, self.pair_dx, self.pair_dy)):
            raise ValueError('Translation must be finite')

    @property
    def is_identity(self):
        return self.dx == 0.0 and self.dy == 0.0

    @property
    def valid_bounds(self):
        """Half-open (left, top, right, bottom) output rectangle, no allocation.

        Validity is the sampler's geometric in-bounds flag, including its last
        row/column clamp. Pixel darkness is never used to infer validity.
        """
        h, w = self.source.shape[:2]
        left = _first_valid_index(w, lambda m: _F32(m) - _F32(self.dx) < _F32(0))
        right = _first_valid_index(w, lambda m: _F32(m) - _F32(self.dx) < _F32(w))
        top = _first_valid_index(h, lambda m: _F32(m) - _F32(self.dy) < _F32(0))
        bottom = _first_valid_index(h, lambda m: _F32(m) - _F32(self.dy) < _F32(h))
        return (left, top, right, bottom) if left < right and top < bottom else (0, 0, 0, 0)


@dataclass(frozen=True)
class TranslationPlan:
    transforms: tuple
    reference_index: int
    processing_order: tuple
    max_shift_ratio: float
    estimation_bytes: int

    @property
    def reference(self):
        return self.transforms[self.reference_index].source

    def validate_sources(self, sources, *, should_cancel=None):
        _validate_plan_sources(sources, self.transforms, _geometry, should_cancel)


def _validate_plan_sources(sources, transforms, geometry, should_cancel):
    if len(sources) != len(transforms):
        raise ValueError('Alignment source count changed')
    for frame, transform in zip(sources, transforms):
        _check_cancel(should_cancel)
        expected = transform.source
        if isinstance(frame, np.ndarray):
            expected.validate_pixels(frame, should_cancel)
        else:
            if (geometry(frame) != (expected.shape, np.dtype(expected.dtype))
                    or _source_file_identity(frame) != (expected.path, expected.page, expected.file_stamp)):
                raise ValueError('Alignment source descriptor changed')
            expected.validate_file()
            if expected.context and _source_context(frame) != expected.context:
                raise ValueError('Alignment source calibration or transforms changed')
    _check_cancel(should_cancel)


def _alignment_geometry(frame):
    return _geometry(frame, internal_float=not _source_file_identity(frame)[0])


def _validate_internal_float(image, should_cancel):
    if image.dtype.kind != 'f':
        return
    for start in range(0, len(image), 128):
        _check_cancel(should_cancel)
        band = image[start:start + 128]
        if not np.isfinite(band).all() or band.min() < 0 or band.max() > 255:
            raise ValueError('Internal floating alignment pixels must be finite and in [0, 255]')
    _check_cancel(should_cancel)


def _alloc_alignment_plane(shape, dtype, *, spillable: bool = False):
    """Allocate an array or spill-capable transient plane when memory is tight."""
    dt = np.dtype(dtype)
    if spillable:
        from core.frame_storage import create_transient_frame
        return create_transient_frame(shape, dt)
    return np.empty(shape, dtype=dt)


def _band_is_uniform(band):
    """Exact scalar range of one bounded gray band without a full mask."""
    return band.size == 0 or bool(np.min(band) == np.max(band))


def _alignment_gray16(image, should_cancel, *, spillable: bool = False):
    if image.dtype.kind != 'f':
        return _gray16(image, should_cancel, spillable=spillable)
    _validate_internal_float(image, should_cancel)
    gray = _alloc_alignment_plane(image.shape[:2], np.uint16, spillable=spillable)
    take = min(image.shape[2], 3) if image.ndim == 3 else 1
    rows = max(1, min(128, _HASH_CHUNK_BYTES // (image.shape[1] * take * 10)))
    for start in range(0, len(image), rows):
        _check_cancel(should_cancel)
        band = image[start:start + rows]
        color = band[:, :, :take] if image.ndim == 3 else band
        scaled = color.astype(np.float64)
        scaled *= 257.
        np.rint(scaled, out=scaled)
        codes = scaled.astype(np.uint16)
        gray[start:start + rows] = (
            codes.sum(axis=2, dtype=np.uint32) // take if image.ndim == 3 else codes
        )
    _check_cancel(should_cancel)
    return gray


def _gray16_uniform(image, should_cancel, *, spillable: bool = False):
    """Convert once with the established path, then verify bounded gray bands."""
    gray = _alignment_gray16(image, should_cancel, spillable=spillable)
    rows = max(1, min(128, gray.shape[0]))
    for start in range(0, len(gray), rows):
        _check_cancel(should_cancel)
        if not _band_is_uniform(gray[start:start + rows]):
            return gray, False
    _check_cancel(should_cancel)
    return gray, True


def _resolution_bytes(frame, geometry_fn):
    shape, dtype = geometry_fn(frame)
    channels = shape[2] if len(shape) == 3 else 1
    return math.prod(shape) * dtype.itemsize + shape[1] * (channels * 64 + 256)


def translation_resolution_bytes(frame):
    """New RAM needed by apply_translation, excluding already decoded input."""
    return _resolution_bytes(frame, _geometry)


def _decode_bytes(frame):
    if isinstance(frame, np.ndarray):
        return 0
    from core import source_frames
    estimate = getattr(source_frames, 'frame_resolution_bytes', None)
    if estimate is not None:
        return int(estimate(frame))
    shape, dtype = _geometry(frame)
    native = tuple(getattr(frame, 'native_shape', ())) or shape
    encoded = os.path.getsize(frame.path) if getattr(frame, 'path', '') else 0
    return math.prod(native) * dtype.itemsize * 4 + math.prod(shape) * dtype.itemsize + encoded * 2


def estimate_translation_bytes(sources):
    """Conservative new RAM bound independent of stack length."""
    if not sources:
        raise ValueError('Alignment requires at least one source')
    shape, _ = _geometry(sources[0])
    h, w = shape[:2]
    for frame in sources:
        if _geometry(frame)[0] != shape:
            raise ValueError('Alignment sources must have equal shapes')
    return (h * w * 10 + max(_decode_bytes(frame) for frame in sources)
            + w * 1024 + 256 * 256 * 128)


def _gray16(image, should_cancel, *, spillable: bool = False):
    _check_cancel(should_cancel)
    gray = _alloc_alignment_plane(image.shape[:2], np.uint16, spillable=spillable)
    if _native_kernels.available() and image.ndim in (2, 3):
        kernel_rows = (_native_kernels.gray16_u8_rows if image.dtype == np.uint8 else
                       _native_kernels.gray16_u16_rows if image.dtype == np.uint16 else None)
        if kernel_rows is not None:
            src = image[..., ::-1] if _is_bgr_rev(image) else image
            _run_row_bands(
                len(src), 128, should_cancel, kernel_rows, src, gray,
                parallel_pixels=src.shape[0] * src.shape[1],
            )
            return gray
    for y, row in enumerate(image):
        _check_cancel(should_cancel)
        if image.ndim == 2:
            gray[y] = row
        else:
            take = min(image.shape[2], 3)
            gray[y] = row[:, :take].sum(axis=1, dtype=np.uint32) // take
        if image.dtype == np.uint8:
            gray[y] <<= 8
    return gray


def _down_half(src, should_cancel):
    """Separable (12,64,37,2)/115, rounded after EACH axis, edge replicated."""
    _check_cancel(should_cancel)
    h, w = src.shape
    oh = (h + 1) // 2
    out = np.empty((oh, (w + 1) // 2), dtype=np.uint16)
    if _native_kernels.available() and src.dtype == np.uint16 and src.ndim == 2:
        _run_row_bands(
            oh, 128, should_cancel, _native_kernels.down_half_rows, src, out,
            parallel_pixels=h * w,
        )
        return out
    cols = np.arange(0, w, 2)
    for y in range(0, h, 2):
        _check_cancel(should_cancel)
        vertical = np.zeros(w, np.uint32)
        for i, weight in enumerate(_WEIGHTS):
            vertical += src[min(max(y - 1 + i, 0), h - 1)].astype(np.uint32) * weight
        vertical = (vertical + 57) // 115
        value = np.zeros(cols.size, np.uint32)
        for i, weight in enumerate(_WEIGHTS):
            value += vertical[np.clip(cols - 1 + i, 0, w - 1)] * weight
        out[y // 2] = (value + 57) // 115
    return out


def _pyramid(gray, should_cancel):
    levels = [gray]
    for _ in range(6):
        if min(levels[-1].shape) < 16:
            break
        levels.append(_down_half(levels[-1], should_cancel))
    while len(levels) > 1 and min(levels[-1].shape) < 64:
        levels.pop()
    return levels


def _axis_samples(coords, length, *, padding=0):
    """Sampler indices and weights with float32 clamp ordering."""
    coords = np.asarray(coords, dtype=np.float32).copy()
    extent = length + 2 * padding
    invalid = (coords >= _F32(extent)) | (coords < 0)
    coords[coords >= _F32(extent - 1)] = _F32(extent) - _F32(1.0010000467300415)
    np.maximum(coords, _F32(0), out=coords)
    indices = coords.astype(np.int32)
    frac = ((coords - indices.astype(np.float32)) * _F32(256)).astype(np.uint32)
    lo = np.clip(indices - padding, 0, length - 1)
    hi = np.clip(indices + 1 - padding, 0, length - 1)
    return lo, hi, frac, invalid


def _bilinear_accumulate(plane, iy, jy, ix, jx, gx, fx, gy, fy, invalid, *, floating=False):
    sdt = np.float64 if floating else np.uint32
    top = plane[iy, ix].astype(sdt) * gx + plane[iy, jx].astype(sdt) * fx
    bottom = plane[jy, ix].astype(sdt) * gx + plane[jy, jx].astype(sdt) * fx
    weighted = top * gy + bottom * fy
    values = weighted / 65536. if floating else weighted >> 16
    return np.where(invalid, np.uint32(0), values)


def _sample_plane(image, x, y, *, padding=0):
    """Bounded crop sampler; uint32 is sufficient for 65535 * 65536."""
    ix, jx, fx, invalid_x = _axis_samples(x, image.shape[1], padding=padding)
    iy, jy, fy, invalid_y = _axis_samples(y, image.shape[0], padding=padding)
    return _bilinear_accumulate(
        image, iy[:, None], jy[:, None], ix[None, :], jx[None, :],
        (np.uint32(256) - fx)[None, :], fx[None, :],
        (np.uint32(256) - fy)[:, None], fy[:, None],
        invalid_y[:, None] | invalid_x[None, :],
    )


_ORIGINAL_SAMPLE_PLANE = _sample_plane


def _refine_level(a, b, c_dx, c_dy, *, half, step, crop, should_cancel):
    _check_cancel(should_cancel)
    _sample_plane(a, np.zeros(1, np.float32), np.zeros(1, np.float32))
    _check_cancel(should_cancel)
    if (_native_kernels.available() and a.dtype == np.uint16
            and b.dtype == np.uint16 and a.ndim == b.ndim == 2):
        dx, dy, found = _native_kernels.refine_level(
            a, b, _F32(c_dx), _F32(c_dy), _F32(half), _F32(step), int(crop))
        return (float(dx), float(dy)) if found else None
    h, w = a.shape
    padding = int(np.ceil(max(abs(c_dx), abs(c_dy), 1.0) + half)) + 1
    n = min(crop, h, w)
    cy, cx = (h - n) // 2, (w - n) // 2
    reference = a[cy:cy + n, cx:cx + n].astype(np.int64)
    xs = np.arange(cx, cx + n, dtype=np.float32)
    ys = np.arange(cy, cy + n, dtype=np.float32)
    count = int(round(2 * half / step)) | 1
    offsets = (np.arange(count) - (count - 1) // 2) * step
    best = None
    best_score = _F32(np.finfo(np.float32).max)
    for ody in offsets:
        _check_cancel(should_cancel)
        dy = c_dy + ody
        y = ys + padding - _F32(dy)
        for odx in offsets:
            _check_cancel(should_cancel)
            dx = c_dx + odx
            sampled = _sample_plane(b, xs + padding - _F32(dx), y, padding=padding)
            difference = reference - sampled.astype(np.int64)
            mean = float(difference.mean())
            mean_sq = float((difference * difference).mean())
            score = float(np.sqrt(max(mean_sq - mean * mean, 0.0)))
            if score < float(best_score):
                best_score = _F32(score)
                best = (float(dx), float(dy))
    return best


def _estimate_pair(reference, current, should_cancel):
    a, b = _pyramid(reference, should_cancel), _pyramid(current, should_cancel)
    dx = dy = 0.0
    first = True
    for level in range(len(a) - 1, -1, -1):
        _check_cancel(should_cancel)
        if min(a[level].shape) < 16:
            continue
        scale = 0.5 ** level
        if first:
            center = _refine_level(a[level], b[level], 0.0, 0.0, half=12.0,
                                   step=1.0, crop=128, should_cancel=should_cancel)
            first = False
        else:
            center = _refine_level(a[level], b[level], dx * scale, dy * scale,
                                   half=1.5, step=0.25, crop=256,
                                   should_cancel=should_cancel)
        dx, dy = center[0] / scale, center[1] / scale
    return dx, dy


def _warp(image, dx, dy, should_cancel):
    if dx == 0.0 and dy == 0.0:
        _check_cancel(should_cancel)
        return image
    _check_cancel(should_cancel)
    _sample_plane(image, np.zeros(1, np.float32), np.zeros(1, np.float32))
    _check_cancel(should_cancel)
    h, w = image.shape[:2]
    if (_native_kernels.available() and image.dtype in (np.uint8, np.uint16)
            and image.ndim in (2, 3)):
        output = np.empty_like(image)
        if _is_bgr_rev(image):
            _run_row_bands(
                h, 128, should_cancel, _native_kernels.warp_int_rows_bgr_rev,
                image[..., ::-1], output, _F32(dx), _F32(dy), parallel_pixels=h * w,
            )
        else:
            _run_row_bands(
                h, 128, should_cancel, _native_kernels.warp_int_rows,
                image, output, _F32(dx), _F32(dy), parallel_pixels=h * w,
            )
        return output
    return _warp_translation_region_np(image, 0, 0, w, h, h, w, 0, dx, dy, should_cancel)


def estimate_translation_plan(sources, *, max_shift_ratio=0.05,
                              should_cancel=None, progress_callback=None):
    """Estimate once; retain only immutable transforms and source identities."""
    _check_cancel(should_cancel)
    ratio = float(max_shift_ratio)
    if not math.isfinite(ratio) or not 0 <= ratio <= 1:
        raise ValueError('max_shift_ratio must be finite and in [0, 1]')
    needed = estimate_translation_bytes(sources)
    h, w = _geometry(sources[0])[0][:2]
    resource_policy.plan_execution(resource_policy.Workload(
        algorithm='openfocus_translation', frames=len(sources), height=h, width=w,
        fixed_bytes=needed, per_worker_bytes=0, outer_tasks=1), user_threads=1)
    transforms = []
    previous = None
    for index, frame in enumerate(sources):
        _check_cancel(should_cancel)
        image = resolve_frame(frame)
        _check_cancel(should_cancel)
        if not isinstance(image, np.ndarray) or _geometry(image) != _geometry(frame):
            raise ValueError('Alignment source metadata does not match decoded pixels')
        identity = _build_source_fingerprint(frame, image, should_cancel, include_context=False)
        gray = _gray16(image, should_cancel)
        del image
        pair_x = pair_y = 0.0
        if index and ratio:
            pair_x, pair_y = _estimate_pair(previous, gray, should_cancel)
            if abs(pair_x) > w * ratio or abs(pair_y) > h * ratio:
                raise ValueError(f'Translation for frame {index} exceeds max_shift_ratio: '
                                 f'({pair_x}, {pair_y}) full-resolution pixels')
        transforms.append(TranslationTransform(index, pair_x, pair_y, pair_x, pair_y, identity))
        previous = _warp(gray, pair_x, pair_y, should_cancel)
        del gray
        if progress_callback is not None:
            progress_callback(index + 1, len(sources))
    _check_cancel(should_cancel)
    return TranslationPlan(tuple(transforms), 0, tuple(range(len(sources))), ratio, needed)


def apply_translation(image, transform, *, should_cancel=None, source=None):
    """Validate source identity and apply a reusable full-resolution transform."""
    with _measure_deferred_alignment():
        _check_cancel(should_cancel)
        _geometry(image)
        if not isinstance(transform, TranslationTransform):
            raise TypeError('transform must be a TranslationTransform')
        resource_policy.require_memory(translation_resolution_bytes(image))
        transform.source.validate_pixels(image, should_cancel, source=source)
        result = _warp(image, transform.dx, transform.dy, should_cancel)
        _check_cancel(should_cancel)
        return result


_ORIGINAL_APPLY_TRANSLATION = apply_translation


def _write_bilinear_planes(output, oy, band, iy_b, jy_b, ix, jx, gx, fx, gy, fy,
                           invalid, *, floating=False):
    if band.ndim == 2:
        output[oy] = _bilinear_accumulate(
            band, iy_b, jy_b, ix, jx, gx, fx, gy, fy, invalid, floating=floating,
        )
    else:
        for channel in range(band.shape[2]):
            res = _bilinear_accumulate(
                band[:, :, channel], iy_b, jy_b, ix, jx, gx, fx, gy, fy,
                invalid, floating=floating,
            )
            if isinstance(oy, slice):
                output[:, :, channel] = res
            else:
                output[oy, :, channel] = res


def _warp_translation_region_np(band, x, y, width, height, src_h, src_w, src_y0, dx, dy, should_cancel):
    xs = np.arange(x, x + width, dtype=np.float32) - _F32(dx)
    ys = np.arange(y, y + height, dtype=np.float32) - _F32(dy)
    ix, jx, fx, invalid_x = _axis_samples(xs, src_w)
    iy, jy, fy, invalid_y = _axis_samples(ys, src_h)
    band_h = band.shape[0]
    out_shape = (height, width) if band.ndim == 2 else (height, width, band.shape[2])
    output = np.empty(out_shape, dtype=band.dtype)
    _write_bilinear_planes(
        output, slice(None), band,
        np.clip(iy - src_y0, 0, max(0, band_h - 1))[:, None],
        np.clip(jy - src_y0, 0, max(0, band_h - 1))[:, None],
        ix[None, :], jx[None, :], (np.uint32(256) - fx)[None, :], fx[None, :],
        (np.uint32(256) - fy)[:, None], fy[:, None], invalid_y[:, None] | invalid_x[None, :],
    )
    _check_cancel(should_cancel)
    return output


def _validate_direct_rgb_source(fingerprint, source_frame, should_cancel):
    if fingerprint.validate_direct_source(source_frame, should_cancel):
        return
    pixels = resolve_frame(source_frame, should_cancel=should_cancel)
    fingerprint.validate_pixels(pixels, should_cancel, source=source_frame)


def _prepare_region_request(source_or_image, transform, expected_type, x, y, width, height, should_cancel):
    from core.source_frames import is_direct_rgb_tiff

    _check_cancel(should_cancel)
    if not isinstance(transform, expected_type):
        raise TypeError(f'transform must be a {expected_type.__name__}')
    src_h, src_w = transform.source.shape[:2]
    if x < 0 or y < 0 or width < 0 or height < 0 or x + width > src_w or y + height > src_h:
        raise ValueError('Requested region does not fit the frame')
    direct_tiff = is_direct_rgb_tiff(source_or_image)
    image = None if direct_tiff else (
        source_or_image if isinstance(source_or_image, np.ndarray)
        else resolve_frame(source_or_image, should_cancel=should_cancel)
    )
    return direct_tiff, image


def _resolve_region_source(source_or_image, image, direct_tiff, transform, width, height,
                           channels, should_cancel, *, internal_float=False):
    if direct_tiff:
        _validate_direct_rgb_source(transform.source, source_or_image, should_cancel)
        src_shape = tuple(source_or_image.shape)
        src_dtype = np.dtype(source_or_image.dtype)
    else:
        _geometry(image, internal_float=internal_float)
        if internal_float:
            _validate_internal_float(image, should_cancel)
        src_obj = None if isinstance(source_or_image, np.ndarray) else source_or_image
        transform.source.validate_pixels(image, should_cancel, source=src_obj)
        src_shape = tuple(image.shape)
        src_dtype = np.dtype(image.dtype)
    out_channels = (src_shape[2] if len(src_shape) == 3 and channels is None
                    else channels if len(src_shape) == 3 else None)
    out_shape = (height, width) if out_channels is None else (height, width, out_channels)
    return src_shape, src_dtype, out_shape


def _identity_region_crop(source_or_image, image, direct_tiff, x, y, width, height,
                          channels, should_cancel):
    from core.source_frames import _read_direct_rgb_tiff_region

    if direct_tiff:
        return _read_direct_rgb_tiff_region(
            source_or_image, x, y, width, height, channels=channels, should_cancel=should_cancel)
    cropped = image[y:y + height, x:x + width]
    if channels is not None and cropped.ndim == 3:
        cropped = cropped[:, :, :channels]
    return _copy_bgr_rev_crop(cropped, _is_bgr_rev(image), should_cancel)


def _dispatch_region_warp(source_or_image, image, direct_tiff, src_shape, src_dtype,
                          src_y0, src_y1, height, width, kernel_bgr, kernel_std,
                          kernel_args, np_fn, should_cancel):
    full_out_shape = (height, width) if len(src_shape) == 2 else (height, width, src_shape[2])
    src_h, src_w = src_shape[:2]
    if direct_tiff:
        def run_band(rgb_band):
            if _native_kernels.available():
                output = np.empty(full_out_shape, dtype=src_dtype)
                _run_row_bands(
                    height, 128, should_cancel, kernel_bgr,
                    rgb_band, output, src_h, src_w, src_y0, *kernel_args,
                    parallel_pixels=height * width,
                )
                return output
            return np_fn(rgb_band[..., ::-1], src_y0)

        return _with_direct_tiff_view(source_or_image, src_shape, src_dtype, run_band, y0=src_y0, y1=src_y1)
    if _native_kernels.available() and len(src_shape) in (2, 3) and kernel_std is not None:
        output = np.empty(full_out_shape, dtype=src_dtype)
        bgr_rev = _is_bgr_rev(image)
        _run_row_bands(
            height, 128, should_cancel, kernel_bgr if bgr_rev else kernel_std,
            image[..., ::-1] if bgr_rev else image, output, src_h, src_w, 0, *kernel_args,
            parallel_pixels=height * width,
        )
        return output
    return np_fn(image, 0)


def _admit_region_bounds(out_shape, src_shape, src_dtype, src_h, src_w, direct_tiff,
                         width, height, u_lo, u_hi, v_lo, v_hi, pad_bounds, pad_band, *, scratch_bytes=0):
    if u_hi < -pad_bounds or u_lo >= src_w + pad_bounds or v_hi < -pad_bounds or v_lo >= src_h + pad_bounds:
        resource_policy.require_memory(math.prod(out_shape) * src_dtype.itemsize)
        return None
    src_y0 = max(0, int(math.floor(v_lo)) - pad_band)
    src_y1 = min(src_h, int(math.ceil(v_hi)) + pad_band + 1)
    full_ch = src_shape[2] if len(src_shape) == 3 else 1
    out_bytes = height * width * full_ch * src_dtype.itemsize
    band_bytes = (src_y1 - src_y0) * src_w * full_ch * src_dtype.itemsize if direct_tiff else 0
    resource_policy.require_memory(out_bytes + band_bytes + scratch_bytes)
    return src_y0, src_y1


def _trim_region_channels(output, channels):
    if channels is not None and output.ndim == 3 and output.shape[2] != channels:
        return np.array(output[:, :, :channels], copy=True, order='C')
    return output


def apply_translation_region(source_or_image, transform, x, y, width, height, *,
                             channels=None, should_cancel=None):
    """Compute a single rectangular translation crop bit-identical to apply_translation."""
    direct_tiff, image = _prepare_region_request(
        source_or_image, transform, TranslationTransform, x, y, width, height, should_cancel,
    )
    with _measure_deferred_alignment():
        return _apply_translation_region_resolved(
            source_or_image, image, direct_tiff, transform, x, y, width, height,
            channels=channels, should_cancel=should_cancel,
        )


def _apply_translation_region_resolved(source_or_image, image, direct_tiff, transform,
                                       x, y, width, height, *, channels=None, should_cancel=None):
    src_h, src_w = transform.source.shape[:2]
    src_shape, src_dtype, out_shape = _resolve_region_source(
        source_or_image, image, direct_tiff, transform, width, height, channels, should_cancel,
    )
    if height == 0 or width == 0:
        return np.empty(out_shape, dtype=src_dtype)
    if transform.is_identity:
        return _identity_region_crop(source_or_image, image, direct_tiff, x, y, width, height, channels, should_cancel)

    if _sample_plane is not _ORIGINAL_SAMPLE_PLANE and not direct_tiff:
        _sample_plane(image, np.zeros(1, np.float32), np.zeros(1, np.float32))
        _check_cancel(should_cancel)

    vx0 = float(_F32(x) - _F32(transform.dx))
    vx1 = float(_F32(x + width - 1) - _F32(transform.dx))
    vy0 = float(_F32(y) - _F32(transform.dy))
    vy1 = float(_F32(y + height - 1) - _F32(transform.dy))
    span = _admit_region_bounds(
        out_shape, src_shape, src_dtype, src_h, src_w, direct_tiff,
        width, height, vx0, vx1, vy0, vy1, 0.0, 2,
    )
    if span is None:
        return np.zeros(out_shape, dtype=src_dtype)
    src_y0, src_y1 = span

    output = _dispatch_region_warp(
        source_or_image, image, direct_tiff, src_shape, src_dtype, src_y0, src_y1, height, width,
        _native_kernels.warp_translation_region_int_rows_bgr_rev,
        _native_kernels.warp_translation_region_int_rows if src_dtype in (np.uint8, np.uint16) else None,
        (int(x), int(y), _F32(transform.dx), _F32(transform.dy)),
        lambda band, y0: _warp_translation_region_np(
            band, x, y, width, height, src_h, src_w, y0, transform.dx, transform.dy, should_cancel),
        should_cancel,
    )
    return _trim_region_channels(output, channels)


def fast_downsize(img, should_cancel=None, *, spillable=False):
    """2x2 mean (sum+2)>>2, ceil dimensions and edge tail."""
    h, w = img.shape
    oh = (h + 1) // 2
    out = _alloc_alignment_plane((oh, (w + 1) // 2), np.uint16, spillable=spillable)
    if _native_kernels.available() and img.dtype == np.uint16 and img.ndim == 2:
        _run_row_bands(
            oh, 128, should_cancel, _native_kernels.fast_downsize_u16_rows, img, out,
            parallel_pixels=h * w,
        )
        return out
    xs = np.arange(0, w, 2)
    xe = np.minimum(xs + 1, w - 1)
    for y in range(0, h, 2):
        _check_cancel(should_cancel)
        row = img[y].astype(np.uint32)
        other = img[min(y + 1, h - 1)].astype(np.uint32)
        out[y // 2] = (row[xs] + row[xe] + other[xs] + other[xe] + 2) >> 2
    return out


def build_pyramid(img, min_dim=16, should_cancel=None, *, spillable=False):
    """CreatePyramid semantics: while min(w,h) >= min_dim: append(half)."""
    lev = [np.ascontiguousarray(img, dtype=np.uint16)]
    while min(lev[-1].shape) >= min_dim:
        _check_cancel(should_cancel)
        lev.append(fast_downsize(lev[-1], should_cancel, spillable=spillable))
    return lev


def _rot_trig_f32(rot_vals):
    rot_bits = rot_vals.view(np.uint32) ^ _FLIP
    rad = rot_bits.view(np.float32) * _PI_F32 / _180_F32
    return np.sin(rad).astype(np.float32), np.cos(rad).astype(np.float32)


def _div_f32_safe(num, denom):
    out = np.full(np.broadcast_shapes(num.shape, denom.shape), _BIG, dtype=np.float32)
    np.divide(num, denom, out=out, where=denom != F32(0.0))
    return out


def gpu_params(f8):
    """Candidate f8 {tx,ty,cx,cy,rot,magx,magy,bright} -> inverse-map fields."""
    f8 = np.asarray(f8, dtype=np.float32)
    single = f8.ndim == 1
    if single:
        f8 = f8[None, :]
    s, c = _rot_trig_f32(f8[..., 4])
    magx, magy = f8[..., 5], f8[..., 6]
    fields = dict(P08=_div_f32_safe(s, magx), P0C=_div_f32_safe(s, magy),
                  P18=_div_f32_safe(c, magx), P1C=_div_f32_safe(c, magy),
                  tx=f8[..., 0], ty=f8[..., 1], cx=f8[..., 2], cy=f8[..., 3])
    return {k: v[0] for k, v in fields.items()} if single else fields


def map_coords(uv_fields, xs, ys):
    """Detector inverse map using float32 operations."""
    dx_ = xs - uv_fields["cx"][..., None, None]
    dy_ = ys - uv_fields["cy"][..., None, None]
    v = dy_ * uv_fields["P1C"][..., None, None] - dx_ * uv_fields["P08"][..., None, None] + uv_fields["ty"][..., None, None]
    u = dx_ * uv_fields["P18"][..., None, None] + dy_ * uv_fields["P0C"][..., None, None] + uv_fields["tx"][..., None, None]
    return u, v


def _centered_coord(count, t, step, base_val, M=None):
    d = (F32(1 - count) * _HALF_F32 + t) * step
    if M is not None:
        d = d * M
        d = d + d
    return d + base_val


def enumerate_candidates(cfg8, cnts, steps, M, start=0, stop=None):
    """cfg8: 8 f32 {rng0,rng1,rng2,rng3,rot,magx,magy,bright}. Returns (N, f8 (N,8) f32)."""
    n0, n1, n2, n3 = (int(c) for c in cnts)
    N = n0 * n1 * n2 * n3
    if N <= 0:
        return N, None
    i = np.arange(start, N if stop is None else min(stop, N), dtype=np.int64)
    N = len(i)

    def _crem(ii, n):
        q = np.trunc(ii / n).astype(np.int64)
        return ii - q * n

    t0 = _crem(i, n0).astype(np.float32)
    i = np.trunc(i / n0).astype(np.int64)
    t1 = _crem(i, n1).astype(np.float32)
    i = np.trunc(i / n1).astype(np.int64)
    t2 = _crem(i, n2).astype(np.float32)
    t3 = _crem(np.trunc(i / n2).astype(np.int64), n3).astype(np.float32)

    step0, step1, step2, step3 = (F32(x) for x in steps)
    cfg = np.asarray(cfg8, dtype=np.float32)

    out = np.empty((N, 8), dtype=np.float32)
    out[:, 0] = cfg[0]
    out[:, 1] = cfg[1]
    out[:, 2] = _centered_coord(n0, t0, step0, cfg[2], M)
    out[:, 3] = _centered_coord(n1, t1, step1, cfg[3], M)
    out[:, 4] = _centered_coord(n3, t3, step3, cfg[4])
    mag = _centered_coord(n2, t2, step2, cfg[5])
    out[:, 5] = mag
    out[:, 6] = mag
    out[:, 7] = _ONE_F32
    return N, out


_ORIGINAL_ENUMERATE_CANDIDATES = enumerate_candidates


def _grid_4d_tables(cfg8, cnts, steps, M):
    """Precompute exact float32 coordinate and trigonometric axis tables."""
    n0, n1, n2, n3 = (int(c) for c in cnts)
    cfg = np.asarray(cfg8, dtype=np.float32)
    step0, step1, step2, step3 = (F32(x) for x in steps)
    cx_tab = _centered_coord(n0, np.arange(n0, dtype=np.float32), step0, cfg[2], M)
    cy_tab = _centered_coord(n1, np.arange(n1, dtype=np.float32), step1, cfg[3], M)
    mag_tab = _centered_coord(n2, np.arange(n2, dtype=np.float32), step2, cfg[5])
    rot_tab = _centered_coord(n3, np.arange(n3, dtype=np.float32), step3, cfg[4])
    s_tab, c_tab = _rot_trig_f32(rot_tab[:, None])
    mag_row = mag_tab[None, :]
    return (
        cx_tab, cy_tab, mag_tab, rot_tab,
        _div_f32_safe(s_tab, mag_row), _div_f32_safe(c_tab, mag_row),
    )


def _score_chunk(img_a, img_b, xs, ys, cand, *, _ref=None):
    """Score candidate transforms over a uint16 level with oob-skip semantics."""
    fields = gpu_params(cand)
    # Grid candidates carry magx==magy, so P0C==P08 and P1C==P18.
    x_lo, x_hi = np.float32(xs[0]), np.float32(xs[-1])
    y_lo, y_hi = np.float32(ys[0]), np.float32(ys[-1])
    dx0, dx1 = x_lo - fields['cx'], x_hi - fields['cx']
    dy0, dy1 = y_lo - fields['cy'], y_hi - fields['cy']

    def _span(a, b, origin):
        ax0, ax1 = dx0 * a, dx1 * a
        by0, by1 = dy0 * b, dy1 * b
        return (np.minimum(ax0, ax1) + np.minimum(by0, by1) + origin,
                np.maximum(ax0, ax1) + np.maximum(by0, by1) + origin)

    u_lo, u_hi = _span(fields['P18'], fields['P0C'], fields['tx'])
    v_lo, v_hi = _span(-fields['P08'], fields['P1C'], fields['ty'])
    W, Hh = np.float32(img_b.shape[1]), np.float32(img_b.shape[0])
    alive = (u_hi >= np.float32(0.0)) & (u_lo < W) & (v_hi >= np.float32(0.0)) & (v_lo < Hh)

    C = cand.shape[0]
    ssum = np.zeros(C, dtype=np.int64)
    ssq = np.zeros(C, dtype=np.int64)
    cnt = np.zeros(C, dtype=np.int64)
    if not alive.any():
        return ssum, ssq, cnt
    idx = np.nonzero(alive)[0]
    if (_native_kernels.available() and img_a.dtype == np.uint16
            and img_b.dtype == np.uint16 and img_a.ndim == 2 and img_b.ndim == 2):
        ref = _ref if _ref is not None else np.ascontiguousarray(
            img_a[ys.astype(np.int64)[:, None], xs.astype(np.int64)[None, :]], dtype=np.uint16,
        )
        xs_f, ys_f = np.ascontiguousarray(xs, dtype=np.float32), np.ascontiguousarray(ys, dtype=np.float32)
        n_alive = len(idx)
        workers = (_alignment_workers(n_alive * ref.size, min_items=32_768) if n_alive >= 16 else 1)
        workers = min(workers, max(1, n_alive // 8))
        args = (ref, img_b, xs_f, ys_f, fields["P08"], fields["P0C"], fields["P18"], fields["P1C"],
                fields["tx"], fields["ty"], fields["cx"], fields["cy"], idx)
        output = (ssum, ssq, cnt)
        kernel = _native_kernels.score_chunk_u16_slice
        if workers <= 1 or not _run_parallel_ranges(kernel, args, (
            (n_alive * i // workers, n_alive * (i + 1) // workers) for i in range(workers)
        ), output):
            kernel(*args, 0, n_alive, *output)
        return ssum, ssq, cnt
    u, v = map_coords({k: v[idx] for k, v in fields.items()}, xs[None, :], ys[:, None])
    nyy, nxx = len(ys), len(xs)
    t, oob = _bilinear_points(img_b, np.ascontiguousarray(u).reshape(-1), np.ascontiguousarray(v).reshape(-1))
    t = t.reshape(len(idx), nyy, nxx)
    oob = oob.reshape(len(idx), nyy, nxx)
    ref = img_a[ys.astype(np.int64)[:, None], xs.astype(np.int64)[None, :]].astype(np.int64)
    d = np.where(oob, np.int64(0), ref[None, :, :] - t)
    cnt[idx] = (~oob).sum(axis=(1, 2))
    ssum[idx] = d.sum(axis=(1, 2))
    ssq[idx] = (d * d).sum(axis=(1, 2))
    return ssum, ssq, cnt


_ORIGINAL_SCORE_CHUNK = _score_chunk


def _decide(ssum, ssq, cnt):
    """Select the lowest float-domain variance with at least two samples."""
    denom = np.maximum(cnt.astype(np.float32), _ONE_F32).astype(np.float64)
    msq_f = (ssq.astype(np.float64) / denom).astype(np.float32)
    msu_f = (ssum.astype(np.float64) / denom).astype(np.float32)
    var_f = msq_f - msu_f * msu_f
    with np.errstate(invalid="ignore"):
        score = np.sqrt(var_f).astype(np.float32)
    ok = (cnt >= 2) & ~np.isnan(score)
    score = np.where(ok, score, np.float32(np.inf))
    win = int(np.argmin(score))
    return (-1, np.float32(np.inf)) if not np.isfinite(score[win]) else (win, score[win])


def _div_rot(coef_eff, half_dim):
    """asin(1/halfDim)*coef*180/pi in double, stored f32."""
    return F32(math.asin(1.0 / np.float64(half_dim)) * np.float64(coef_eff) * 180.0 / math.pi)


def _cnt_step(rng, div, grid_half):
    """cnt = min((2*trunc(rng/div))|1, (2*gridHalf)|1)|1; step = 2*rng/(cnt-1)."""
    n32 = np.int32(int(np.trunc(F32(rng) / F32(div))))
    a = np.int32(np.int32(n32 * np.int32(2)) | np.int32(1))
    cap = np.int32((2 * grid_half) | 1)
    cnt = int(np.int32((a if a < cap else cap) | np.int32(1)))
    step = F32(2.0) * F32(rng) / F32(cnt - 1) if cnt > 1 else F32(0.0)
    return cnt, step


def grid_level_4d(img_a, img_b, base8, ranges4, coef=1.0, grid_half=8,
                  divisor=4, max_rounds=16, verbose=False, tag="", should_cancel=None,
                  *, _div_scale=1.0, _init_f8=None):
    """Search a single pyramid level."""
    A = np.ascontiguousarray(img_a, dtype=np.uint16)
    B = np.ascontiguousarray(img_b, dtype=np.uint16)
    H, W = A.shape
    coef_eff = F32(0.2) if F32(coef) == F32(1.0) else F32(0.5)
    half_dim = F32(max(W, H) // 2)
    M = half_dim
    inv_scale = 1.0 / max(1.0, float(_div_scale))
    div_shift = F32(float(coef_eff) * float(_HALF_F32) / float(M) * inv_scale)
    div_mag = F32(float(coef_eff) / float(M) * inv_scale)
    div_rot = F32(float(_div_rot(coef_eff, half_dim)) * inv_scale)
    divs = (div_shift, div_shift, div_mag, div_rot)

    area = W * H
    base = np.array(base8, dtype=np.float32)
    rng = [F32(r) for r in ranges4]
    f8 = base.copy()
    rounds = 0

    for rnd in range(max_rounds):
        _check_cancel(should_cancel)
        rounds = rnd + 1
        cnts, steps = zip(*(_cnt_step(rng[k], divs[k], grid_half) for k in range(4)))
        cnts, steps = list(cnts), list(steps)
        N = cnts[0] * cnts[1] * cnts[2] * cnts[3]
        if verbose:
            logger.debug("  [%s] lvl rnd%d: cnt=%s N=%s rng=%s",
                         tag, rnd, cnts, N, [f"{float(r):.4g}" for r in rng])
        if N <= 1:
            f8 = base.copy()
            break
        if N > 20_000_000:
            raise AlignmentEstimationError('Alignment candidate domain is too large')
        if rnd == 0:
            # The previous frame is already warped. Sampling its first row and
            # column overweights the empty border when motion reverses.
            x_step = max(1, int(math.sqrt(area / divisor)))
            row_step = max(1, int(area / divisor / x_step))
            x_start = min(W // 2, x_step // 2)
            y_start = min(H // 2, row_step // 2)
            xs = np.arange(x_start, W, x_step, dtype=np.int64)
            ys = np.arange(y_start, H, row_step, dtype=np.int64)
            # Chain warps leave zero borders the correlation can prefer; when the
            # init maps the frame inside itself, sample only that valid box.
            if _init_f8 is not None:
                box = _valid_inscribed_box(_init_f8, W, H)
                if box is not None:
                    x_lo, x_hi, y_lo, y_hi = box
                    x_start = max(x_start, x_lo)
                    y_start = max(y_start, y_lo)
                    if x_start < min(W, x_hi) and y_start < min(H, y_hi):
                        xs = np.arange(x_start, min(W, x_hi), x_step, dtype=np.int64)
                        ys = np.arange(y_start, min(H, y_hi), row_step, dtype=np.int64)
            xs_f, ys_f = xs.astype(np.float32), ys.astype(np.float32)
            samples = len(xs) * len(ys)
            ref_grid = (np.ascontiguousarray(A[ys[:, None], xs[None, :]], dtype=np.uint16)
                        if _native_kernels.available() else None)

        best_score = np.float32(np.inf)
        winner = None
        if (_native_kernels.available() and _score_chunk is _ORIGINAL_SCORE_CHUNK
                and enumerate_candidates is _ORIGINAL_ENUMERATE_CANDIDATES
                and A.dtype == np.uint16 and B.dtype == np.uint16 and samples > 0
                and min(cnts) > 0):
            cx_tab, cy_tab, mag_tab, rot_tab, p08_tab, p18_tab = _grid_4d_tables(base, cnts, steps, M)
            n0, n1, n2, n3 = (int(c) for c in cnts)
            total_workers = min(_alignment_workers(N * samples, min_items=32_768), max(1, N // 256))
            slice_limit = N if should_cancel is None else max(1, 1_048_576 // samples)
            wave = min(N, slice_limit * total_workers)
            best_k = -1
            kernel = _native_kernels.score_grid_4d_slice
            args = (ref_grid, B, xs_f, ys_f, F32(base[0]), F32(base[1]), cx_tab, cy_tab,
                    p08_tab, p18_tab, n0, n1, n2, n3)
            out_k = np.empty(total_workers, dtype=np.int64)
            out_sc = np.empty(total_workers, dtype=np.float32)
            for lo in range(0, N, wave):
                _check_cancel(should_cancel)
                span = min(N, lo + wave) - lo
                workers = max(min(total_workers, max(1, span // 256)), (span + slice_limit - 1) // slice_limit)

                def _run_slice(s_idx):
                    s0 = lo + (span * s_idx) // workers
                    s1 = lo + (span * (s_idx + 1)) // workers
                    kernel(*args, s0, s1, out_k, out_sc, s_idx)

                ran_par = _run_parallel_indexed(workers, _run_slice)
                for s_idx in range(workers):
                    if not ran_par:
                        _check_cancel(should_cancel)
                        _run_slice(s_idx)
                    if int(out_k[s_idx]) >= 0 and out_sc[s_idx] < best_score:
                        best_score = np.float32(out_sc[s_idx])
                        best_k = int(out_k[s_idx])
            if best_k >= 0:
                rem, ix = divmod(best_k, n0)
                rem, iy = divmod(rem, n1)
                ir, im = divmod(rem, n2)
                winner = np.array((base[0], base[1], cx_tab[ix], cy_tab[iy], rot_tab[ir],
                                   mag_tab[im], mag_tab[im], _ONE_F32), dtype=np.float32)
        else:
            chunk = max(1, 65_536 // max(samples, 1))
            for lo in range(0, N, chunk):
                _check_cancel(should_cancel)
                _, cand = enumerate_candidates(base, cnts, steps, M, lo, lo + chunk)
                ssum, ssq, cnt = (
                    _score_chunk(A, B, xs_f, ys_f, cand, _ref=ref_grid)
                    if _score_chunk is _ORIGINAL_SCORE_CHUNK
                    else _score_chunk(A, B, xs_f, ys_f, cand)
                )
                win, sc = _decide(ssum, ssq, cnt)
                if win >= 0 and sc < best_score:
                    winner, best_score = cand[win].copy(), sc
        if winner is None:
            raise AlignmentEstimationError('Alignment has no eligible overlapping samples')
        f8 = winner
        base = f8.copy()
        for k in range(4):
            if cnts[k] > 1:
                rng[k] = min(F32(steps[k]), F32(rng[k] * _HALF_F32))
    _check_cancel(should_cancel)
    return f8, rng, rounds


def align_pair_wide(ref_u16, test_u16, h_pct=12.0, v_pct=12.0, rot_deg=6.0,
                    mag_pct=6.0, min_dim=64, divisor=100, grid_half=8,
                    max_rounds=24, verbose=False, should_cancel=None, initial_f8=None,
                    *, _a_pyr=None, _b_pyr=None, _proxy_scale=1.0, _gated_refine=True):
    """Coarse-to-fine 4D search over the shared pyramid."""
    if min(ref_u16.shape) < 2:
        raise AlignmentEstimationError("Alignment requires at least two pixels per axis")
    A_pyr = build_pyramid(ref_u16, min_dim, should_cancel) if _a_pyr is None else _a_pyr
    B_pyr = build_pyramid(test_u16, min_dim, should_cancel) if _b_pyr is None else _b_pyr
    n = min(len(A_pyr), len(B_pyr))
    while n > 1 and min(A_pyr[n - 1].shape) < min_dim:
        n -= 1
    A_pyr, B_pyr = A_pyr[:n], B_pyr[:n]

    base = np.array(_IDENTITY_F8 if initial_f8 is None else initial_f8, dtype=np.float32)
    fixed_center = h_pct == 0 and v_pct == 0
    if fixed_center:
        cx, cy = F32((ref_u16.shape[1] - 1) / 2), F32((ref_u16.shape[0] - 1) / 2)
        tx, ty = map_coords(gpu_params(base), cx, cy)
        base[:4] = (tx.item(), ty.item(), cx, cy)
    init_f8 = base.copy()
    rounds_total = 0
    for lvl in range(n - 1, -1, -1):
        _check_cancel(should_cancel)
        s = F32(0.5) ** lvl
        A, B = A_pyr[lvl], B_pyr[lvl]
        base_lvl = base.copy()
        base_lvl[:4] = [F32(base[i] * s) for i in range(4)]
        if lvl == n - 1:
            shift_frac = [F32(h_pct) / F32(100.0), F32(v_pct) / F32(100.0)]
        else:
            fine_step = F32(1.5 / (max(float(A_pyr[0].shape[1]), float(A_pyr[0].shape[0]))
                                   * max(1.0, float(_proxy_scale))))
            shift_frac = [F32(0.0) if h_pct == 0 else fine_step, F32(0.0) if v_pct == 0 else fine_step]
        mag_rng, rot_rng = F32(mag_pct) / F32(100.0) * s, F32(rot_deg) * s
        rot_cov = float(np.sin(np.radians(float(rot_rng)))) * 0.5
        sfx = 0.0 if fixed_center else max(float(shift_frac[0]), rot_cov)
        sfy = 0.0 if fixed_center else max(float(shift_frac[1]), rot_cov)
        rng = [F32(sfx), F32(sfy), mag_rng, rot_rng]
        level_grid = grid_half
        if rot_rng == 0 and mag_rng == 0:
            radius = F32(F32(max(sfx, sfy)) * F32(max(A.shape) // 2) * F32(2))
            level_grid = max(grid_half, math.ceil(float(radius)))
        div_scale = float(_proxy_scale) if (lvl == 0 and float(_proxy_scale) > 1.0) else 1.0
        init_lvl = None
        if initial_f8 is not None:
            init_lvl = init_f8.copy()
            init_lvl[:4] = [F32(init_f8[i] * s) for i in range(4)]
        f8, _r, rounds = grid_level_4d(
            A, B, base_lvl, rng, coef=1.0, grid_half=level_grid, divisor=divisor,
            max_rounds=max_rounds, verbose=verbose, tag=f"wide{lvl}",
            should_cancel=should_cancel, _div_scale=div_scale, _init_f8=init_lvl,
        )
        rounds_total += rounds
        base = f8.copy()
        base[:4] = [F32(f8[i] / s) for i in range(4)]
        if verbose:
            logger.debug("  [wide] lvl%d: eff=(%.2f,%.2f) rot=%.3f mag=%.4f",
                         lvl, float(base[0] - base[2]), float(base[1] - base[3]),
                         float(base[4]), float(base[5]))
    _check_cancel(should_cancel)
    if _gated_refine:
        base = _refine_gated_levels(A_pyr, B_pyr, base, h_pct, v_pct, rot_deg, mag_pct,
                                    init_f8, should_cancel)
    return base, rounds_total


def _blur5(img):
    """Separable binomial low-pass with reflected borders and one final rounding."""
    h, w = img.shape
    if h < 5 or w < 5:
        return img
    native = _native_kernels.blur5_u16(img)
    if native is not None:
        return native
    import cv2

    # Both integer passes and the rounding offset fit exactly in float32.
    kernel = np.array([1, 4, 6, 4, 1], np.float32)
    rows = min(h, max(1, (512 * 1024) // (4 * w)))
    scratch = np.empty((min(h, rows + 4), w), np.float32)
    result = np.empty((h, w), np.uint16)
    for start in range(0, h, rows):
        stop = min(h, start + rows)
        top, bottom = max(0, start - 2), min(h, stop + 2)
        cv2.sepFilter2D(img[top:bottom], cv2.CV_32F, kernel, kernel,
                        dst=scratch[:bottom - top], borderType=cv2.BORDER_REFLECT_101)
        band = scratch[start - top:stop - top]
        band += 128
        band *= 1 / 256
        result[start:stop] = band
    return result


def _sample_val(image, u, v):
    """One bilinear tap in float64; out-of-range points read zero."""
    ix, jx, fx, invalid_x = _axis_samples(u, image.shape[1])
    iy, jy, fy, invalid_y = _axis_samples(v, image.shape[0])
    return _bilinear_accumulate(
        image, iy, jy, ix, jx, np.uint32(256) - fx, fx, np.uint32(256) - fy, fy,
        invalid_x | invalid_y, floating=True)


def _sample5(image, u, v):
    """Point values and central differences at the refinement grid coordinates."""
    native = _native_kernels.sample_gradient_u16(image, u, v)
    if native is not None:
        return native
    return (_sample_val(image, u, v),
            (_sample_val(image, u + 1, v) - _sample_val(image, u - 1, v)) * .5,
            (_sample_val(image, u, v + 1) - _sample_val(image, u, v - 1)) * .5)


def _refine_params(f8, scale, x0, y0):
    """Level-relative (c, s, u0, v0) projection of one f8 at one pyramid scale."""
    tx, ty, cx, cy, theta, m = (float(v) for v in f8[:6])
    c, s = math.cos(math.radians(theta)) / m, math.sin(math.radians(theta)) / m
    offset = (scale - 1) * .5
    dx = (x0 * scale + offset - cx) / scale
    dy = (y0 * scale + offset - cy) / scale
    return c, s, (tx - offset) / scale + c * dx - s * dy, (ty - offset) / scale + s * dx + c * dy


def _valid_inscribed_box(f8, w, h, pad=2):
    """Axis-aligned box inside the warped frame, for sampling the search grid."""
    f8 = np.asarray(f8, dtype=np.float64)
    tx, ty, cx, cy = (float(v) for v in f8[:4])
    theta, mx, my = (float(v) for v in f8[4:7])
    if tx == cx and ty == cy and theta == 0. and mx == 1. and my == 1.:
        return None
    fields = gpu_params(f8.astype(np.float32))
    m = np.array([[fields['P18'], -fields['P08'], fields['tx'] - fields['cx'] * fields['P18'] + fields['cy'] * fields['P08']],
                  [fields['P0C'], fields['P1C'], fields['ty'] - fields['cx'] * fields['P0C'] - fields['cy'] * fields['P1C']],
                  [0., 0., 1.]], dtype=np.float64)
    try:
        fwd = np.linalg.inv(m)
    except np.linalg.LinAlgError:
        return None
    corners = [(0., 0.), (float(w - 1), 0.), (0., float(h - 1)), (float(w - 1), float(h - 1))]
    mapped = []
    for px, py in corners:
        q = fwd @ np.array([px, py, 1.0])
        if abs(q[2]) < 1e-12:
            return None
        mapped.append((q[0] / q[2], q[1] / q[2]))
    (tlx, tly), (trx, tr_y), (blx, bly), (brx, bry) = mapped
    x_lo = max(0, math.ceil(max(tlx, blx)) + pad)
    x_hi = min(w, math.floor(min(trx, brx)) - pad + 1)
    y_lo = max(0, math.ceil(max(tly, tr_y)) + pad)
    y_hi = min(h, math.floor(min(bly, bry)) - pad + 1)
    if x_hi - x_lo < 8 or y_hi - y_lo < 8:
        return None
    return (x_lo, x_hi, y_lo, y_hi)


def _refine_gated(a, b, f, hx, hy, rot, mag, scale, init, long_side, range_box,
                  should_cancel=None):
    """Gauss-Newton refinement of one blurred pyramid level (no LM damping).

    The fit grid drives the steps; acceptance is judged on an independent
    grid offset by half a step: correlation, support, per-axis texture,
    Jacobian conditioning and the range against the chain initial f8.
    Returns (f8 | None, diagnostics); None means keep the input transform.
    """
    h, w = a.shape
    diag = {'accept': False, 'reason': 'small', 'score': -1., 'support': 0.,
            'steps': 0, 'range': True, 'r_eval': -1., 'r_wide': -1., 'cond': -1.}
    if min(h, w) < _REFINE_MIN_LEVEL:
        return None, diag
    x0, y0 = (w - 1) * .5, (h - 1) * .5
    tx, ty, cx, cy, theta, m = (float(v) for v in f[:6])
    offset = (scale - 1) * .5
    c, s, u0, v0 = _refine_params(f, scale, x0, y0)
    stepx = max(1, math.ceil(w / _REFINE_GRID_X))
    stepy = max(1, math.ceil(h / _REFINE_GRID_Y))
    # A fixed 4 px rim lets the acceptance grid straddle the blurred border on
    # large levels; keep the rim proportional there.
    margin = max(_REFINE_RIM, min(h, w) // 16) if long_side > _REFINE_RIM_LONG_SIDE else _REFINE_RIM
    yy, xx = np.mgrid[margin + stepy // 2:h - margin:stepy, margin + stepx // 2:w - margin:stepx]
    xx = np.ascontiguousarray(xx, dtype=np.float32).ravel()
    yy = np.ascontiguousarray(yy, dtype=np.float32).ravel()
    x, y = xx - x0, yy - y0
    a0 = _sample5(a, xx, yy)
    rad = max(x0, y0)
    best = None
    score = -1.
    for step in range(_REFINE_MAX_STEPS):
        _check_cancel(should_cancel)
        u, v = u0 + c * x - s * y, v0 + s * x + c * y
        ok = (u >= 3) & (v >= 3) & (u < w - 3) & (v < h - 3)
        if ok.sum() < _REFINE_MIN_SAMPLES:
            break
        av, ax, ay = a0[0][ok], a0[1][ok], a0[2][ok]
        bv, bx, by = _sample5(b, u[ok], v[ok])
        av -= av.mean()
        bv -= bv.mean()
        aa = av @ av
        bb = bv @ bv
        if aa < 1 or bb < 1:
            break
        correlation = (av @ bv) / math.sqrt(aa * bb)
        if not math.isfinite(correlation) or correlation < _REFINE_STEP_CORR_FLOOR or correlation <= score:
            break
        best = (c, s, u0, v0)
        score = correlation
        diag['score'] = score
        diag['steps'] = step + 1
        diag['support'] = float(ok.sum()) / float(ok.size)
        if step == _REFINE_MAX_STEPS - 1:
            break
        gain = math.sqrt(aa / bb)
        r = av - bv * gain
        gx = (bx * gain + (c * ax - s * ay) / (c * c + s * s)) * .5
        gy = (by * gain + (s * ax + c * ay) / (c * c + s * s)) * .5
        cols = []
        if hx:
            cols.append(gx)
        if hy:
            cols.append(gy)
        if mag:
            cols.append((gx * x[ok] + gy * y[ok]) / rad)
        if rot:
            cols.append((gy * x[ok] - gx * y[ok]) / rad)
        if not cols:
            break
        j = np.array(cols)
        j -= j.mean(axis=1)[:, None]
        gram = j @ j.T
        cond = float(np.linalg.cond(gram))
        if not math.isfinite(cond) or cond > _REFINE_COND_LIMIT:
            break
        z = np.linalg.solve(gram, j @ r)
        picks = iter(z)
        du, dv = next(picks) if hx else 0., next(picks) if hy else 0.
        dc, ds = next(picks) / rad if mag else 0., next(picks) / rad if rot else 0.
        change = math.hypot(du, dv) + math.hypot(dc, ds) * rad
        if not _REFINE_CHANGE_MIN <= change <= _REFINE_CHANGE_MAX:
            break
        u0 += du
        v0 += dv
        c += dc
        s += ds
        if not mag:
            norm = math.hypot(c, s) * m
            if norm <= 0:
                break
            c /= norm
            s /= norm
        if not rot:
            s = math.tan(math.radians(theta)) * c
    _check_cancel(should_cancel)
    if best is None:
        diag['reason'] = 'no-improvement'
        return None, diag
    c, s, u0, v0 = best
    r = math.degrees(math.atan2(s, c))
    zoom = 1 / math.hypot(c, s)
    bnd_x, bnd_y, rot_bound, mag_bound = range_box
    uc = (tx - offset) / scale - u0
    vc = (ty - offset) / scale - v0
    out_cx = (x0 + (c * uc + s * vc) / (c * c + s * s)) * scale + offset if hx else cx
    out_cy = (y0 + (c * vc - s * uc) / (c * c + s * s)) * scale + offset if hy else cy
    out = np.array([tx, ty, out_cx, out_cy,
                    r if rot else theta, zoom if mag else m, zoom if mag else m, 1.],
                   dtype=np.float32)
    if not np.isfinite(out).all():
        diag['reason'] = 'nonfinite'
        return None, diag
    range_ok = (abs(out[2] - init[2]) <= bnd_x * long_side + 1e-6
                and abs(out[3] - init[3]) <= bnd_y * long_side + 1e-6
                and abs(out[4] - init[4]) <= rot_bound + 1e-6
                and abs(out[5] - init[5]) <= mag_bound + 1e-6)
    diag['range'] = range_ok
    if not range_ok:
        diag['reason'] = 'range'
        return None, diag
    # Same phase as the fit grid: an integer offset keeps both grids off the
    # half-pixel interpolation seam.
    exx, eyy = xx + max(.5, stepx // 2), yy + max(.5, stepy // 2)
    a0e = _sample5(a, exx, eyy)
    xe, ye = exx - x0, eyy - y0
    ec, es, eu0, ev0 = _refine_params(out, scale, x0, y0)
    ue = eu0 + ec * xe - es * ye
    ve = ev0 + es * xe + ec * ye
    oke = (ue >= 3) & (ve >= 3) & (ue < w - 3) & (ve < h - 3)
    wc, ws, wu0, wv0 = _refine_params(f, scale, x0, y0)
    uw = wu0 + wc * xe - ws * ye
    vw = wv0 + ws * xe + wc * ye
    okw = (uw >= 3) & (vw >= 3) & (uw < w - 3) & (vw < h - 3)
    both = oke & okw
    if both.sum() < _REFINE_MIN_SAMPLES:
        diag['reason'] = 'coverage'
        return None, diag
    support = float(both.sum()) / float(both.size)
    diag['support'] = support
    if support < _REFINE_SUPPORT_GATE:
        diag['reason'] = 'coverage'
        return None, diag
    ave = a0e[0][both]
    bve = _sample5(b, ue[both], ve[both])
    bvw = _sample_val(b, uw[both], vw[both])
    ave = ave - ave.mean()
    bv_ref = bve[0] - bve[0].mean()
    bv_wide = bvw - bvw.mean()
    aa = ave @ ave
    rr = bv_ref @ bv_ref
    rw = bv_wide @ bv_wide
    if aa < 1 or rr < 1 or rw < 1:
        diag['reason'] = 'texture'
        return None, diag
    r_eval = float((ave @ bv_ref) / math.sqrt(aa * rr))
    r_wide = float((ave @ bv_wide) / math.sqrt(aa * rw))
    diag['r_eval'] = r_eval
    diag['r_wide'] = r_wide
    ex = float(a0e[1][both] @ a0e[1][both])
    ey = float(a0e[2][both] @ a0e[2][both])
    total = ex + ey
    if total <= 0 or (hx and ex < _REFINE_TEXTURE_SHARE * total) \
            or (hy and ey < _REFINE_TEXTURE_SHARE * total):
        diag['reason'] = 'texture'
        return None, diag
    gain = math.sqrt(aa / rr)
    xe, ye = xe[both], ye[both]
    gx = (bve[1] * gain + (c * a0e[1][both] - s * a0e[2][both]) / (c * c + s * s)) * .5
    gy = (bve[2] * gain + (s * a0e[1][both] + c * a0e[2][both]) / (c * c + s * s)) * .5
    cols = []
    if hx:
        cols.append(gx)
    if hy:
        cols.append(gy)
    if mag:
        cols.append((gx * xe + gy * ye) / rad)
    if rot:
        cols.append((gy * xe - gx * ye) / rad)
    if not cols:
        diag['reason'] = 'singular'
        return None, diag
    j = np.array(cols)
    j -= j.mean(axis=1)[:, None]
    cond = float(np.linalg.cond(j @ j.T))
    diag['cond'] = cond
    if not math.isfinite(cond) or cond > _REFINE_COND_LIMIT:
        diag['reason'] = 'singular'
        return None, diag
    accept = r_eval >= _REFINE_CORR_GATE and r_eval > r_wide
    diag['accept'] = bool(accept)
    diag['reason'] = '' if accept else 'correlation'
    _check_cancel(should_cancel)
    return (out, diag) if accept else (None, diag)


def _refine_gated_levels(A_pyr, B_pyr, base, h_pct, v_pct, rot_deg, mag_pct,
                         init, should_cancel=None):
    """Gated refinement over the bounded levels, coarsest first."""
    n = len(A_pyr)
    if n == 0 or min(A_pyr[0].shape) < _REFINE_MIN_LEVEL:
        return base
    lvl = 0
    while lvl + 1 < n and max(A_pyr[lvl].shape) > _REFINE_LEVEL_CAP:
        lvl += 1
    if max(A_pyr[lvl].shape) > _REFINE_LEVEL_CAP:
        # Extreme aspect ratio: the coarsest level still exceeds the cap, so no
        # level participates and refinement keeps the input transform.
        return base
    top = lvl + 1 if (lvl + 1 < n and min(A_pyr[lvl].shape) >= _REFINE_TOP_MIN_SIDE) else lvl
    long_side = float(max(A_pyr[0].shape))
    rot_cov = float(np.sin(np.radians(float(rot_deg)))) * .5
    fixed_center = h_pct == 0 and v_pct == 0
    bnd_x = 0. if fixed_center else max(h_pct / 100., rot_cov)
    bnd_y = 0. if fixed_center else max(v_pct / 100., rot_cov)
    range_box = (bnd_x, bnd_y, float(rot_deg), mag_pct / 100.)
    f = np.array(base, np.float32)
    for i in range(top, lvl - 1, -1):
        _check_cancel(should_cancel)
        out, _diag = _refine_gated(_blur5(A_pyr[i]), _blur5(B_pyr[i]), f,
                                   h_pct > 0, v_pct > 0, rot_deg > 0, mag_pct > 0,
                                   2.0 ** i, init, long_side, range_box, should_cancel)
        if out is not None:
            f = out
        elif _diag['reason'] != 'correlation' or _diag['r_wide'] < _REFINE_CORR_GATE:
            # A structural rejection or an acceptable wide fit ends the chain;
            # two weak candidates justify one finer level.
            break
    _check_cancel(should_cancel)
    return f


def _source_context(frame):
    import dataclasses
    import json

    def plain(value):
        if dataclasses.is_dataclass(value):
            return plain(dataclasses.asdict(value))
        if isinstance(value, dict):
            return {key: plain(item) for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            return [plain(item) for item in value]
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        return value

    context = {key: plain(getattr(frame, key, None)) for key in (
        'linear_metadata', 'scale', 'orientation', 'transforms', 'native_shape')}
    if getattr(frame, 'raw_sensor_shape', ()):
        from core.raw_develop import load_raw_develop_settings
        context['raw_develop'] = load_raw_develop_settings().to_dict()
    if not isinstance(frame, np.ndarray) and hasattr(frame, 'source'):
        context['source'] = _source_context(frame.source)
    return json.dumps(context, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _bilinear_points(image, u, v):
    """Pointwise sampler, bounded by the caller's row/candidate chunk."""
    ix, jx, fx, invalid_x = _axis_samples(u, image.shape[1])
    iy, jy, fy, invalid_y = _axis_samples(v, image.shape[0])
    invalid = invalid_x | invalid_y
    return _bilinear_accumulate(
        image, iy, jy, ix, jx, np.uint32(256) - fx, fx, np.uint32(256) - fy, fy,
        invalid, floating=(image.dtype.kind == 'f'),
    ), invalid


_ORIGINAL_BILINEAR_POINTS = _bilinear_points


@dataclass(frozen=True)
class AlignmentTransform:
    source_index: int
    f8: tuple
    pair_f8: tuple
    source: SourceFingerprint
    reference_index: int
    rounds: int = 0
    failure: str = ''

    def __post_init__(self):
        if (not isinstance(self.f8, tuple) or not isinstance(self.pair_f8, tuple)
                or len(self.f8) != 8 or len(self.pair_f8) != 8
                or not all(math.isfinite(v) for v in self.f8 + self.pair_f8)
                or self.f8[5] <= 0 or self.f8[6] <= 0 or self.rounds < 0
                or self.f8[7] != 1 or self.pair_f8[7] != 1
                or not isinstance(self.failure, str)):
            raise ValueError('Invalid immutable alignment transform')

    @property
    def is_identity(self):
        tx, ty, cx, cy, rot, mx, my, _ = self.f8
        return tx == cx and ty == cy and rot == 0 and mx == 1 and my == 1

    @property
    def inverse_matrix(self):
        fields = gpu_params(self.f8)
        a, b, c, d = (float(fields[key]) for key in ('P18', 'P0C', 'P08', 'P1C'))
        tx, ty, cx, cy = self.f8[:4]
        return np.array([[a, b, tx - a * cx - b * cy],
                         [-c, d, ty + c * cx - d * cy], [0., 0., 1.]])

    @property
    def valid_bounds(self):
        h, w = self.source.shape[:2]
        if self.is_identity:
            return 0, 0, w, h
        fields = gpu_params(self.f8)
        if self.f8[4] == 0:
            left = _first_valid_index(w, lambda m: map_coords(fields, np.float32(m), np.float32(0))[0].item() < 0)
            right = _first_valid_index(w, lambda m: map_coords(fields, np.float32(m), np.float32(0))[0].item() < w)
            top = _first_valid_index(h, lambda m: map_coords(fields, np.float32(0), np.float32(m))[1].item() < 0)
            bottom = _first_valid_index(h, lambda m: map_coords(fields, np.float32(0), np.float32(m))[1].item() < h)
            return (left, top, right, bottom) if left < right and top < bottom else (0, 0, 0, 0)

        def valid(left, top, right, bottom):
            x = np.array([left, right - 1], np.float32)
            y = np.array([top, bottom - 1], np.float32)
            u, v = map_coords(fields, x[None, :], y[:, None])
            return bool(((u >= 0) & (u < w) & (v >= 0) & (v < h)).all())

        inset = _first_valid_index(
            (min(h, w) - 1) // 2,
            lambda ins: not (
                min(ins, w // 2) < w - min(ins, w // 2)
                and min(ins, h // 2) < h - min(ins, h // 2)
                and valid(min(ins, w // 2), min(ins, h // 2), w - min(ins, w // 2), h - min(ins, h // 2))
            ),
        )
        left, top = min(inset, w // 2), min(inset, h // 2)
        return ((left, top, w - left, h - top)
                if left < w - left and top < h - top and valid(left, top, w - left, h - top)
                else (0, 0, 0, 0))


@dataclass(frozen=True)
class AlignmentPlan:
    transforms: tuple
    reference_index: int
    processing_order: tuple
    max_shift_ratio: float
    estimation_bytes: int
    failure_policy: str = 'fail'
    rotation: float = 0.
    magnification: float = 3.
    max_shift_x_ratio: float | None = None
    max_shift_y_ratio: float | None = None
    auto_crop: bool = True
    interpolation: str | None = None
    alignment_roi: tuple | None = None

    def __post_init__(self):
        count = len(self.transforms)
        if (not isinstance(self.transforms, tuple) or count == 0
                or not 0 <= self.reference_index < count
                or tuple(sorted(self.processing_order)) != tuple(range(count))
                or self.processing_order[0] != self.reference_index
                or any(t.source_index != i or not 0 <= t.reference_index < count
                       for i, t in enumerate(self.transforms))
                or not math.isfinite(self.max_shift_ratio) or not 0 <= self.max_shift_ratio <= 1
                or self.failure_policy not in ('fail', 'continue')
                or not math.isfinite(self.rotation) or not 0 <= self.rotation <= 180
                or not math.isfinite(self.magnification) or not 0 <= self.magnification < 100
                or (self.max_shift_x_ratio is not None and (not math.isfinite(self.max_shift_x_ratio) or not 0 <= self.max_shift_x_ratio <= 1))
                or (self.max_shift_y_ratio is not None and (not math.isfinite(self.max_shift_y_ratio) or not 0 <= self.max_shift_y_ratio <= 1))
                or not isinstance(self.auto_crop, bool)
                or (self.interpolation is not None and self.interpolation not in ('lanczos', 'cubic', 'linear'))
                or (self.alignment_roi is not None and (
                    not isinstance(self.alignment_roi, tuple) or len(self.alignment_roi) != 4
                    or any(type(v) is not int for v in self.alignment_roi)
                    or self.alignment_roi[2] <= 0 or self.alignment_roi[3] <= 0))
                or self.estimation_bytes < 0):
            raise ValueError('Invalid alignment plan')

    @property
    def reference(self):
        return self.transforms[self.reference_index].source

    @property
    def effective_max_shift_x_ratio(self) -> float:
        return self.max_shift_ratio if self.max_shift_x_ratio is None else self.max_shift_x_ratio

    @property
    def effective_max_shift_y_ratio(self) -> float:
        return self.max_shift_ratio if self.max_shift_y_ratio is None else self.max_shift_y_ratio

    def validate_sources(self, sources, *, should_cancel=None):
        _validate_plan_sources(sources, self.transforms, _alignment_geometry, should_cancel)

    def to_dict(self):
        return {'version': ALIGNMENT_PLAN_VERSION, **asdict(self)}

    @classmethod
    def from_dict(cls, data):
        if data['version'] != ALIGNMENT_PLAN_VERSION:
            raise ValueError('Unsupported alignment plan version')
        transforms = tuple(
            AlignmentTransform(
                int(item['source_index']), tuple(item['f8']), tuple(item['pair_f8']),
                SourceFingerprint.from_dict(item['source'], geometry_validator=_alignment_geometry),
                int(item['reference_index']), int(item['rounds']), item['failure'],
            )
            for item in data['transforms']
        )
        raw_roi = data.get('alignment_roi')
        rx, ry = data.get('max_shift_x_ratio'), data.get('max_shift_y_ratio')
        return cls(
            transforms, int(data['reference_index']), tuple(data['processing_order']),
            float(data['max_shift_ratio']), int(data['estimation_bytes']), data['failure_policy'],
            float(data['rotation']), float(data['magnification']),
            max_shift_x_ratio=None if rx is None else float(rx),
            max_shift_y_ratio=None if ry is None else float(ry),
            auto_crop=bool(data.get('auto_crop', True)),
            interpolation=data.get('interpolation'),
            alignment_roi=tuple(int(v) for v in raw_roi) if raw_roi is not None else None,
        )


def alignment_resolution_bytes(frame):
    """Warp-only output and row/hash scratch; source decode is charged separately."""
    return _resolution_bytes(frame, _alignment_geometry)


def _alignment_stack_geometry(sources):
    if not sources:
        raise ValueError('Alignment requires at least one source')
    h, w = _alignment_geometry(sources[0])[0][:2]
    for source in sources:
        if _alignment_geometry(source)[0][:2] != (h, w):
            raise ValueError('Alignment sources must have equal shapes in both spatial axes')
    return h, w


def _alignment_memory(height, width, decode_peak, plane_limit=None):
    planes = height * width * 16
    if plane_limit is not None:
        planes = min(planes, plane_limit)
    # width*1024 + 16MiB is the shared wide-search/hash scratch. Gated refinement
    # runs serially after it inside the same headroom: its two uint16 planes peak
    # at 4MiB (1024 level cap), the sepFilter2D band at 512KiB+4 rows, and each
    # 80x64 grid vector at a few MiB.
    return planes + decode_peak + width * 1024 + 16 * 1024 * 1024


def _alignment_pyramid_bytes(height, width):
    total = height * width * 2
    while min(height, width) >= 64:
        height, width = (height + 1) // 2, (width + 1) // 2
        total += height * width * 2
    return total


def _alignment_spill_bytes(height, width, count, reference_frame):
    plane = height * width * 2
    if count == 1:
        return plane
    pyramids = 3 if count > 3 and reference_frame not in (1, count) else 2
    return plane + pyramids * _alignment_pyramid_bytes(height, width)


def estimate_alignment_bytes(sources):
    """Anchor/previous gray, two pyramids, current decode and bounded scoring."""
    h, w = _alignment_stack_geometry(sources)
    return _alignment_memory(h, w, max(_decode_bytes(frame) for frame in sources))


def _warp_alignment(image, f8, should_cancel, *, spillable: bool = False):
    tx, ty, cx, cy, rotation, mx, my, _ = f8
    _check_cancel(should_cancel)
    if tx == cx and ty == cy and rotation == 0 and mx == 1 and my == 1:
        return image
    probe = image if image.ndim == 2 else image[:, :, 0]
    _bilinear_points(probe, np.zeros(1, np.float32), np.zeros(1, np.float32))
    _check_cancel(should_cancel)
    fields = gpu_params(f8)
    h, w = image.shape[:2]
    output = (_alloc_alignment_plane(image.shape, image.dtype, spillable=True)
              if spillable else np.empty_like(image))
    if (_native_kernels.available() and image.ndim in (2, 3)
            and image.dtype in (np.uint8, np.uint16, np.float32, np.float64)):
        bgr_rev = _is_bgr_rev(image)
        kernel = (_native_kernels.warp_alignment_int_rows_bgr_rev if bgr_rev
                  else _native_kernels.warp_alignment_float_rows if image.dtype.kind == 'f'
                  else _native_kernels.warp_alignment_int_rows)
        _run_row_bands(
            h, 128, should_cancel, kernel, image[..., ::-1] if bgr_rev else image, output,
            fields["tx"], fields["ty"], fields["cx"], fields["cy"],
            fields["P08"], fields["P0C"], fields["P18"], fields["P1C"],
            parallel_pixels=h * w,
        )
        return output
    xs = np.arange(w, dtype=np.float32)
    for y in range(h):
        _check_cancel(should_cancel)
        u, v = map_coords(fields, xs, np.float32(y))
        u, v = u.reshape(-1), v.reshape(-1)
        if image.ndim == 2:
            output[y] = _bilinear_points(image, u, v)[0]
        else:
            for channel in range(image.shape[2]):
                output[y, :, channel] = _bilinear_points(image[:, :, channel], u, v)[0]
    _check_cancel(should_cancel)
    return output


_REMAP_ROWS = 16


def _remap_similarity(src, matrix, x, y, width, height, src_y0, interpolation, should_cancel):
    """Use the same absolute sample coordinates for full frames, crops and TIFF bands."""
    import cv2

    output = np.empty((height, width, *src.shape[2:]), src.dtype)
    columns = np.arange(x, x + width, dtype=np.float64)
    u0 = matrix[0, 0] * columns + matrix[0, 2]
    v0 = matrix[1, 0] * columns + matrix[1, 2]
    del columns
    rows = min(height, _REMAP_ROWS)
    maps = np.empty((2, rows, width), np.float32)
    # Float-map remap can round 16-bit samples differently at a SIMD row tail.
    # Use the same integer interpolation phases for every crop width.
    coords = np.empty((rows, width, 2), np.int16)
    phases = np.empty((rows, width), np.uint16)
    for start in range(0, height, rows):
        _check_cancel(should_cancel)
        stop = min(start + rows, height)
        yy = np.arange(y + start, y + stop, dtype=np.float64)[:, None]
        u, v = maps[:, :stop - start]
        np.add(u0, yy * matrix[0, 1], out=u)
        np.add(v0, yy * matrix[1, 1], out=v)
        xy, phase = coords[:stop - start], phases[:stop - start]
        cv2.convertMaps(u, v, cv2.CV_16SC2, xy, phase)
        if src_y0:
            xy[..., 1] -= src_y0
        cv2.remap(src, xy, phase, interpolation, dst=output[start:stop], borderMode=cv2.BORDER_CONSTANT)
    return output


def _warp_cv_band(src, dst, m3, flags, start, stop):
    import cv2

    band_m = m3.copy()
    if start:
        band_m[0, 2] += m3[0, 1] * float(start)
        band_m[1, 2] += m3[1, 1] * float(start)
    cv2.warpPerspective(
        src, band_m, (dst.shape[1], stop - start), dst=dst[start:stop],
        flags=flags, borderMode=cv2.BORDER_CONSTANT,
    )


def _warp_alignment_opencl(source, inverse, x, y, width, height, bgr_rev, should_cancel):
    """Exact Lanczos4 region warp through the render's shared OpenCL accelerator."""
    from core.registration import _deferred_ecc_gpu

    backend = _deferred_ecc_gpu.get()
    if backend is None:
        return None, None
    return backend.warp(
        source, inverse, (source.shape[1], source.shape[0]), should_cancel,
        bgr_rev=bgr_rev, region=(x, y, width, height), method='openfocus', inverse_map=True,
    ), backend


def _warp_alignment_cv_region(image, transform, x, y, width, height, interpolation,
                              should_cancel, *, src_y0=0, bgr_rev=False, tile_mask=None):
    import cv2
    from core.registration import _warp_thread_budget, interpolation_flag

    _check_cancel(should_cancel)
    if height <= 0 or width <= 0:
        out_shape = (height, width) if image.ndim == 2 else (height, width, image.shape[2])
        return np.empty(out_shape, dtype=image.dtype)
    is_bgr_rev = bool(bgr_rev or _is_bgr_rev(image))
    src = image[..., ::-1] if is_bgr_rev else image
    singleton = src.ndim == 3 and src.shape[2] == 1
    work_src = src[:, :, 0] if singleton else src

    m3 = transform.inverse_matrix.copy()
    mode = interpolation_flag(interpolation)
    backend = None
    if mode in (cv2.INTER_LINEAR, cv2.INTER_CUBIC):
        output = _remap_similarity(work_src, m3, x, y, width, height, src_y0, mode, should_cancel)
    else:
        from core import _lanczos_warp

        if not src_y0 and not singleton:
            accelerated, backend = _warp_alignment_opencl(
                work_src, m3, x, y, width, height, is_bgr_rev, should_cancel)
            if accelerated is not None:
                return accelerated
        m3[0, 2] += m3[0, 0] * x + m3[0, 1] * y
        m3[1, 2] += m3[1, 0] * x + m3[1, 1] * y
        m3[1, 2] -= src_y0
        flags = mode | cv2.WARP_INVERSE_MAP
        threads = _warp_thread_budget()
        output = _lanczos_warp.warp(
            work_src, m3, (width, height), flags, threads=threads, should_cancel=should_cancel,
            tile_mask=tile_mask,
        )
    if output is None:
        out_shape = (height, width) if work_src.ndim == 2 else (height, width, work_src.shape[2])
        output = np.empty(out_shape, dtype=work_src.dtype)
        if should_cancel is None or height <= 512:
            cv2.warpPerspective(
                work_src, m3, (width, height), dst=output,
                flags=flags, borderMode=cv2.BORDER_CONSTANT,
            )
        else:
            _run_row_bands(
                height, 512, should_cancel, _warp_cv_band, work_src, output, m3, flags,
                parallel_pixels=0 if threads <= 1 else height * width,
                workers=1 if threads <= 1 else threads,
            )
    warped = output[:, :, None] if singleton else output
    if is_bgr_rev:
        warped = _swap_bgr_inplace(warped, should_cancel)
    _check_cancel(should_cancel)
    if backend is not None:
        backend.note_cpu_warp('openfocus')
    return warped


def _warp_alignment_cv(image, transform, interpolation, should_cancel):
    h, w = image.shape[:2]
    return _warp_alignment_cv_region(image, transform, 0, 0, w, h, interpolation, should_cancel)


def _apply_alignment_common(image, transform, should_cancel, interpolation, source=None):
    with _measure_deferred_alignment():
        _check_cancel(should_cancel)
        _alignment_geometry(image)
        _validate_internal_float(image, should_cancel)
        if not isinstance(transform, AlignmentTransform):
            raise TypeError('transform must be an AlignmentTransform')
        transform.source.validate_pixels(image, should_cancel, source=source)
        if not transform.is_identity:
            resource_policy.require_memory(alignment_resolution_bytes(image))
            if interpolation is not None:
                return _warp_alignment_cv(image, transform, interpolation, should_cancel)
        return _warp_alignment(image, transform.f8, should_cancel)


def apply_alignment(image, transform, *, should_cancel=None, interpolation=None):
    return _apply_alignment_common(image, transform, should_cancel, interpolation)


_ORIGINAL_APPLY_ALIGNMENT = apply_alignment


def _apply_alignment_for_source(source_frame, image, transform, should_cancel=None, *, interpolation=None):
    """Apply full alignment using source_frame's render-scope digest if available."""
    return _apply_alignment_common(image, transform, should_cancel, interpolation, source=source_frame)


def _warp_alignment_region_np(band, x, y, width, height, src_h, src_w, src_y0, fields, should_cancel):
    out_shape = (height, width) if band.ndim == 2 else (height, width, band.shape[2])
    output = np.empty(out_shape, dtype=band.dtype)
    xs = np.arange(x, x + width, dtype=np.float32)
    floating = band.dtype.kind == 'f'
    band_h = band.shape[0]
    for oy in range(height):
        _check_cancel(should_cancel)
        u, v = map_coords(fields, xs, np.float32(y + oy))
        ix, jx, fx, invalid_x = _axis_samples(u.reshape(-1), src_w)
        iy, jy, fy, invalid_y = _axis_samples(v.reshape(-1), src_h)
        _write_bilinear_planes(
            output, oy, band,
            np.clip(iy - src_y0, 0, max(0, band_h - 1)),
            np.clip(jy - src_y0, 0, max(0, band_h - 1)),
            ix, jx, np.uint32(256) - fx, fx, np.uint32(256) - fy, fy,
            invalid_x | invalid_y, floating=floating,
        )
    _check_cancel(should_cancel)
    return output


def apply_alignment_region(source_or_image, transform, x, y, width, height, *,
                           channels=None, should_cancel=None, interpolation=None, tile_mask=None):
    """Warp a crop. With a tile mask, only marked output tiles are defined."""
    direct_tiff, image = _prepare_region_request(
        source_or_image, transform, AlignmentTransform, x, y, width, height, should_cancel,
    )
    with _measure_deferred_alignment():
        return _apply_alignment_region_resolved(
            source_or_image, image, direct_tiff, transform, x, y, width, height,
            channels=channels, should_cancel=should_cancel, interpolation=interpolation, tile_mask=tile_mask,
        )


def _apply_alignment_region_resolved(source_or_image, image, direct_tiff, transform,
                                     x, y, width, height, *, channels=None, should_cancel=None,
                                     interpolation=None, tile_mask=None):
    src_h, src_w = transform.source.shape[:2]
    src_shape, src_dtype, out_shape = _resolve_region_source(
        source_or_image, image, direct_tiff, transform, width, height, channels,
        should_cancel, internal_float=True,
    )
    if height == 0 or width == 0:
        return np.empty(out_shape, dtype=src_dtype)
    if transform.is_identity:
        return _identity_region_crop(source_or_image, image, direct_tiff, x, y, width, height, channels, should_cancel)

    if _bilinear_points is not _ORIGINAL_BILINEAR_POINTS and not direct_tiff:
        probe = image if image.ndim == 2 else image[:, :, 0]
        _bilinear_points(probe, np.zeros(1, np.float32), np.zeros(1, np.float32))
        _check_cancel(should_cancel)

    fields = gpu_params(transform.f8)
    cx_corners = np.array([x, x + width - 1, x + width - 1, x], dtype=np.float32)
    cy_corners = np.array([y, y, y + height - 1, y + height - 1], dtype=np.float32)
    u_c, v_c = map_coords(fields, cx_corners, cy_corners)
    # Scratch = per-row remap planes (14 bytes/px, _REMAP_ROWS cap) + 16 bytes
    # per row of staging; only the two fixed-point bilinear/cubic backends use it.
    pad = (5 if interpolation == 'lanczos' else 4 if interpolation == 'cubic' else 2)
    span = _admit_region_bounds(
        out_shape, src_shape, src_dtype, src_h, src_w, direct_tiff,
        width, height, float(np.min(u_c)), float(np.max(u_c)),
        float(np.min(v_c)), float(np.max(v_c)), pad, pad,
        scratch_bytes=(width * (14 * min(height, _REMAP_ROWS) + 32) + 16 * _REMAP_ROWS
                       if str(interpolation).lower() in ('linear', 'cubic') else 0),
    )
    if span is None:
        return np.zeros(out_shape, dtype=src_dtype)
    src_y0, src_y1 = span

    if interpolation is not None:
        if direct_tiff:
            output = _with_direct_tiff_view(
                source_or_image, src_shape, src_dtype,
                lambda rgb_band: _warp_alignment_cv_region(
                    rgb_band[..., ::-1], transform, x, y, width, height,
                    interpolation, should_cancel, src_y0=src_y0, bgr_rev=True, tile_mask=tile_mask,
                ),
                y0=src_y0, y1=src_y1,
            )
        else:
            output = _warp_alignment_cv_region(
                image, transform, x, y, width, height, interpolation, should_cancel, tile_mask=tile_mask,
            )
    else:
        kernel_std = (
            (_native_kernels.warp_alignment_region_float_rows if src_dtype.kind == 'f'
             else _native_kernels.warp_alignment_region_int_rows)
            if src_dtype in (np.uint8, np.uint16, np.float32, np.float64) else None
        )
        output = _dispatch_region_warp(
            source_or_image, image, direct_tiff, src_shape, src_dtype, src_y0, src_y1, height, width,
            _native_kernels.warp_alignment_region_int_rows_bgr_rev, kernel_std,
            (int(x), int(y), fields["tx"], fields["ty"], fields["cx"], fields["cy"],
             fields["P08"], fields["P0C"], fields["P18"], fields["P1C"]),
            lambda band, y0: _warp_alignment_region_np(
                band, x, y, width, height, src_h, src_w, y0, fields, should_cancel),
            should_cancel,
        )

    return _trim_region_channels(output, channels)


def alignment_valid_mask(transform, *, should_cancel=None):
    """Geometric validity, independent of black source pixels and interpolation."""
    h, w = transform.source.shape[:2]
    mask = np.empty((h, w), bool)
    fields = gpu_params(transform.f8)
    if _native_kernels.available():
        _run_row_bands(
            h, 256, should_cancel, _native_kernels.valid_mask_rows, mask, h, w,
            fields["tx"], fields["ty"], fields["cx"], fields["cy"],
            fields["P08"], fields["P0C"], fields["P18"], fields["P1C"],
            parallel_pixels=h * w,
        )
        return mask
    xs = np.arange(w, dtype=np.float32)
    for y in range(h):
        _check_cancel(should_cancel)
        u, v = map_coords(fields, xs, np.float32(y))
        mask[y] = ((u >= 0) & (u < w) & (v >= 0) & (v < h)).reshape(-1)
    _check_cancel(should_cancel)
    return mask


def _alignment_pixels_equal(first, second, should_cancel):
    for start in range(0, len(first), 128):
        _check_cancel(should_cancel)
        if not np.array_equal(first[start:start + 128], second[start:start + 128]):
            return False
    return True


def _check_finite_range(value, name, hi, *, hi_closed=True, unit=''):
    v = float(value)
    if not math.isfinite(v) or v < 0 or (v > hi if hi_closed else v >= hi):
        bracket = ']' if hi_closed else ')'
        suffix = f' {unit}' if unit else ''
        raise ValueError(f'{name} must be finite and in [0, {hi}{bracket}{suffix}')
    return v


def _map_f8_est(f8, dx, dy, sx=1.0, sy=1.0, *, to_full=False):
    if not dx and not dy and sx == 1.0 and sy == 1.0:
        return f8
    if to_full:
        out = f8.copy()
        out[0] = F32((float(f8[0]) + dx) * sx)
        out[1] = F32((float(f8[1]) + dy) * sy)
        out[2] = F32((float(f8[2]) + dx) * sx)
        out[3] = F32((float(f8[3]) + dy) * sy)
        return out
    return (
        float(f8[0]) / sx - dx, float(f8[1]) / sy - dy,
        float(f8[2]) / sx - dx, float(f8[3]) / sy - dy,
        *(float(v) for v in f8[4:]),
    )


def _jpeg_alignment_dct_scale(sources, w, h):
    """Largest DCT factor whose scaled decode still reaches the refinement cap.

    Pure single-scan JPEG frames without transforms or a pre-scaled raster
    qualify; the decoded long side must stay at least _REFINE_LEVEL_CAP and the
    short side at least 512 so neither the wide search nor the gated refinement
    under-samples. A stack whose frames disagree falls back to full resolution.
    """
    from core.image_loader import is_scaled_jpeg
    from core.source_frames import SourceFrame
    scale = 1.0
    for den in (2, 4, 8):
        dw, dh = int(w / den), int(h / den)
        if not all(type(f) is SourceFrame and is_scaled_jpeg(f.path, 1.0 / den)
                   and not f.transforms and f.scale == 1.0 and f.linear_metadata is None
                   and f._jpeg_single_scan and max(dw, dh) >= _REFINE_LEVEL_CAP
                   and min(dw, dh) >= 512 for f in sources):
            break
        scale = 1.0 / den
    return scale


def _decode_jpeg_dct(path, scale, orientation, should_cancel):
    """imagecodecs DCT-scaled JPEG decode plus the full-path orientation fix."""
    import imagecodecs
    from core.image_loader import _apply_orientation_value
    _check_cancel(should_cancel)
    with open(path, 'rb') as stream:
        raw = stream.read(os.fstat(stream.fileno()).st_size)
    img = imagecodecs.jpeg8_decode(raw, outcolorspace='BGR', scale=(1, round(1.0 / scale)))
    del raw
    _check_cancel(should_cancel)
    if img is None:
        return None
    return _apply_orientation_value(img, orientation)


def estimate_alignment_plan(sources, *, max_shift_ratio=.05, reference_frame=1,
                            rotation=0., magnification=3., should_cancel=None,
                            progress_callback=None, failure_policy='fail',
                            max_shift_x_ratio=None, max_shift_y_ratio=None,
                            max_rotation_deg=None, max_scale_change=None,
                            alignment_roi=None, auto_crop=True, interpolation=None):
    """Sequential wide search; rotation in degrees, magnification in percent."""
    _check_cancel(should_cancel)
    ratio = _check_finite_range(max_shift_ratio, 'max_shift_ratio', 1)
    rx = ratio if max_shift_x_ratio is None else _check_finite_range(max_shift_x_ratio, 'max_shift_x_ratio', 1)
    ry = ratio if max_shift_y_ratio is None else _check_finite_range(max_shift_y_ratio, 'max_shift_y_ratio', 1)
    if max_rotation_deg is not None:
        rotation = max_rotation_deg
    if max_scale_change is not None:
        magnification = float(max_scale_change) * 100.0
    rotation = _check_finite_range(rotation, 'rotation', 180, unit='degrees')
    magnification = _check_finite_range(magnification, 'magnification', 100, hi_closed=False, unit='percent')
    if failure_policy not in ('fail', 'continue'):
        raise ValueError('Invalid alignment failure policy')
    if interpolation is not None and interpolation not in ('lanczos', 'cubic', 'linear'):
        raise ValueError(f'Unsupported interpolation: {interpolation!r}')
    h, w = _alignment_stack_geometry(sources)
    roi = None
    if alignment_roi is not None:
        from core.registration import normalize_alignment_roi
        roi = normalize_alignment_roi(alignment_roi, (h, w))
    if not isinstance(reference_frame, (int, np.integer)) or not 1 <= reference_frame <= len(sources):
        raise ValueError(f'OpenFocus reference frame {reference_frame} is outside the stack of {len(sources)} frames')
    ref = reference_frame - 1
    active_search = bool(rx or ry or rotation or magnification)

    from core.raw_proxy import decode_raw_luma_proxy, estimate_raw_proxy_decode_bytes, is_raw_proxy_candidate
    use_raw_proxy = (
        len(sources) >= 2 and min(h, w) >= 256 and (roi is None or min(roi[2], roi[3]) >= 128)
        and all(is_raw_proxy_candidate(frame) and _can_use_file_digest(frame) for frame in sources)
    )
    if use_raw_proxy:
        from core import frame_resolution_cache as _frc
        _sc = _frc.current()
        if all((_sc is not None and _sc.get(frame, should_cancel=should_cancel) is not None)
               or frame.cached_pixels() is not None for frame in sources):
            use_raw_proxy = False

    proxy_ref_full = None
    proxy_w, proxy_h = (w + 1) // 2, (h + 1) // 2
    scale_x = scale_y = 1.0
    if use_raw_proxy:
        proxy_ref_full = decode_raw_luma_proxy(sources[ref], None, dtype=np.uint16, should_cancel=should_cancel)
        if proxy_ref_full is None or min(proxy_ref_full.shape[:2]) < 64:
            proxy_ref_full = None
            use_raw_proxy = False
        else:
            proxy_h, proxy_w = proxy_ref_full.shape[:2]
            scale_x, scale_y = float(w) / float(proxy_w), float(h) / float(proxy_h)

    jpeg_dct_scale = _jpeg_alignment_dct_scale(sources, w, h) if not use_raw_proxy else 1.0
    use_jpeg_proxy = jpeg_dct_scale < 1.0
    if use_jpeg_proxy:
        proxy_h, proxy_w = max(2, int(h * jpeg_dct_scale)), max(2, int(w * jpeg_dct_scale))
        scale_x, scale_y = float(w) / float(proxy_w), float(h) / float(proxy_h)
    use_proxy_dims = use_raw_proxy or use_jpeg_proxy

    est_h, est_w = (proxy_h, proxy_w) if use_proxy_dims else (h, w)
    if use_raw_proxy:
        sensor_pixels = max((math.prod(frame.raw_sensor_shape) if getattr(frame, 'raw_sensor_shape', ())
                             else est_h * est_w) for frame in sources)
        proxy_decode = max((estimate_raw_proxy_decode_bytes(frame, None, is_luma=True) for frame in sources), default=0)
        decode_peak = max(int(sensor_pixels * 2 + est_h * est_w * 4), proxy_decode)
    else:
        decode_peak = max(_decode_bytes(frame) for frame in sources)
    needed = _alignment_memory(est_h, est_w, decode_peak)
    low_ram_spill = False
    snapshot = resource_policy.probe_resources()
    try:
        plan = resource_policy.plan_execution(resource_policy.Workload(
            algorithm='openfocus_alignment', frames=len(sources), height=est_h, width=est_w,
            fixed_bytes=needed, per_worker_bytes=0, outer_tasks=1),
            snapshot=snapshot, user_threads=1)
    except resource_policy.ResourceLimitError:
        import gc
        from core.source_frames import SOURCE_CACHE
        from utils.logging_setup import log_action

        snap = resource_policy.probe_memory()
        if not snap.ram_known:
            raise
        SOURCE_CACHE.clear()
        gc.collect()
        snap = resource_policy.probe_memory()
        ceiling_now = resource_policy.ram_ceiling(snap)
        if ceiling_now <= 0:
            raise
        min_needed = _alignment_memory(est_h, est_w, decode_peak, resource_policy.frame_ram_budget(snap))
        if min_needed > ceiling_now:
            raise
        plan = resource_policy.plan_execution(resource_policy.Workload(
            algorithm='openfocus_alignment', frames=len(sources), height=est_h, width=est_w,
            fixed_bytes=min_needed, per_worker_bytes=0, outer_tasks=1), user_threads=1)
        low_ram_spill = True
        log_action('openfocus_alignment_low_ram_degrade', required_bytes=min_needed, budget_bytes=ceiling_now)

    host_budget = getattr(plan, 'ram_budget', 0) or 0
    prefetch_workers = 0
    search_threads = nullcontext()
    if not low_ram_spill and len(sources) >= 2 and host_budget > needed:
        align_workers = min(_alignment_workers(est_h * est_w, min_items=1),
                            resource_policy.cpu_capacity(snapshot, resource_policy.PREFERENCE_BALANCED))
        if align_workers > 1:
            scratch_bytes = (max(2 * _HASH_CHUNK_BYTES, est_w * 512)
                             if not use_raw_proxy and any(np.dtype(f.dtype).kind == 'f' for f in sources)
                             else max(_HASH_CHUNK_BYTES, est_w * 16))
            per_prefetch = max(decode_peak + est_h * est_w * 2 + scratch_bytes,
                               _alignment_pyramid_bytes(est_h, est_w) + est_w * 64)
            cache_growth = 0 if use_proxy_dims else source_cache_growth_bytes(sources)
            prefetch_workers = max(0, min(4, len(sources) - 1, align_workers // 2,
                                          (host_budget - needed - cache_growth) // per_prefetch))
            if prefetch_workers:
                from core.registration import deferred_warp_threads
                search_threads = deferred_warp_threads(align_workers - prefetch_workers)

    has_right_chain = 0 < ref < len(sources) - 1
    order = (ref, *range(ref - 1, -1, -1), *range(ref + 1, len(sources)))
    transforms = [None] * len(sources)
    previous = anchor = prev_pyr = anchor_pyr = None
    previous_index = ref
    # The reference frame opens the chain as the requested coordinate origin.
    # A bounded gray plane supplies no relative motion: it keeps an identity
    # slot, the chain passes through it, and the first textured frame after a
    # flat origin reseeds the chain instead of aligning against the plane.
    anchor_source = ref
    ref_uniform = prev_uniform = False

    if roi is not None:
        rx0, ry0, rw, rh = roi
        roi_span = float(max(rw, rh))
        h_pct = min(50.0, (w * rx / roi_span) * 100.0) if rx > 0 else 0.0
        v_pct = min(50.0, (h * ry / roi_span) * 100.0) if ry > 0 else 0.0
        if use_proxy_dims:
            rx0_p = max(0, min(proxy_w - 2, int(round(rx0 / scale_x))))
            ry0_p = max(0, min(proxy_h - 2, int(round(ry0 / scale_y))))
            rw_p = max(2, min(proxy_w - rx0_p, int(round(rw / scale_x))))
            rh_p = max(2, min(proxy_h - ry0_p, int(round(rh / scale_y))))
        else:
            rx0_p, ry0_p, rw_p, rh_p = rx0, ry0, rw, rh
    else:
        rx0 = ry0 = rx0_p = ry0_p = 0
        rw_p, rh_p = est_w, est_h
        h_pct, v_pct = rx * 100.0, ry * 100.0

    def _finish_source(identity, gray, uniform, cancelled):
        needs_pyramid = bool(prefetch_workers and active_search and not uniform and min(gray.shape) >= 2)
        return identity, gray, uniform, (build_pyramid(gray, 64, cancelled, spillable=False)
                                         if needs_pyramid else None)

    def prepare_source(source_index, cancelled):
        nonlocal proxy_ref_full
        _check_cancel(cancelled)
        frame = sources[source_index]
        if use_raw_proxy:
            if source_index == ref and proxy_ref_full is not None:
                proxy_full, proxy_ref_full = proxy_ref_full, None
            else:
                proxy_full = decode_raw_luma_proxy(frame, proxy_w, dtype=np.uint16, should_cancel=cancelled)
                if proxy_full is None:
                    with without_source_cache_growth():
                        image = resolve_frame(frame, should_cancel=cancelled)
                    _check_cancel(cancelled)
                    proxy_full = _alignment_gray16(image, cancelled, spillable=False)
                    del image
                if proxy_full.shape[:2] != (proxy_h, proxy_w):
                    import cv2
                    proxy_full = cv2.resize(proxy_full, (proxy_w, proxy_h), interpolation=cv2.INTER_AREA)
            gray = np.ascontiguousarray(
                proxy_full[ry0_p:ry0_p + rh_p, rx0_p:rx0_p + rw_p] if roi is not None else proxy_full
            )
            gray, uniform = _gray16_uniform(gray, cancelled, spillable=False)
            uniform = min(gray.shape) >= 2 and uniform
            return _finish_source(_build_file_source_fingerprint(frame, cancelled, include_context=True),
                                  gray, uniform, cancelled)

        if use_jpeg_proxy:
            with without_source_cache_growth() if low_ram_spill else nullcontext():
                image = _decode_jpeg_dct(frame.path, jpeg_dct_scale, frame.orientation, cancelled)
            if image is None:
                with without_source_cache_growth() if low_ram_spill else nullcontext():
                    image = resolve_frame(frame, should_cancel=cancelled)
            _check_cancel(cancelled)
            region_img = image[ry0_p:ry0_p + rh_p, rx0_p:rx0_p + rw_p] if roi is not None else image
            gray, uniform = _gray16_uniform(region_img, cancelled, spillable=low_ram_spill)
            uniform = min(gray.shape) >= 2 and uniform
            del image, region_img
            return _finish_source(_build_file_source_fingerprint(frame, cancelled, include_context=True),
                                  gray, uniform, cancelled)

        with without_source_cache_growth() if low_ram_spill else nullcontext():
            image = resolve_frame(frame, should_cancel=cancelled)
        _check_cancel(cancelled)
        if not isinstance(image, np.ndarray) or _alignment_geometry(image) != _alignment_geometry(frame):
            raise ValueError('Alignment source metadata does not match decoded pixels')
        if image.ndim == 3 and image.shape[2] == 4:
            from core.image_loader import _has_transparency, UnsupportedTransparency
            if _has_transparency(image):
                raise UnsupportedTransparency('Registration of transparent images is unsupported')
        identity = _build_source_fingerprint(frame, image, cancelled, include_context=True)
        region_img = image[ry0:ry0 + roi[3], rx0:rx0 + roi[2]] if roi is not None else image
        gray, uniform = _gray16_uniform(region_img, cancelled, spillable=low_ram_spill)
        uniform = min(gray.shape) >= 2 and uniform
        del image, region_img
        return _finish_source(identity, gray, uniform, cancelled)

    def iter_prepared():
        if prefetch_workers <= 0:
            for source_index in order:
                _check_cancel(should_cancel)
                yield prepare_source(source_index, should_cancel)
            return
        from core.registration import deferred_warp_threads
        stop = threading.Event()
        cancelled = lambda: stop.is_set() or (should_cancel is not None and should_cancel())

        def prepare_in_worker(index):
            with deferred_warp_threads(1):
                return prepare_source(index, cancelled)

        with ThreadPoolExecutor(max_workers=prefetch_workers, thread_name_prefix='openfocus-align-io') as pool:
            pending = deque()
            next_pos = 0
            try:
                for _ in range(prefetch_workers):
                    _check_cancel(cancelled)
                    pending.append(pool.submit(copy_context().run, prepare_in_worker, order[next_pos]))
                    next_pos += 1
                while pending:
                    _check_cancel(cancelled)
                    if not pending[0].done():
                        wait((pending[0],), timeout=0.05)
                        continue
                    prepared = pending.popleft().result()
                    if next_pos < len(order):
                        pending.append(pool.submit(copy_context().run, prepare_in_worker, order[next_pos]))
                        next_pos += 1
                    yield prepared
                    del prepared
            finally:
                stop.set()
                for fut in pending:
                    fut.cancel()
                pending.clear()

    proxy_scale = max(scale_x, scale_y) if use_proxy_dims else 1.0
    map_x_off = rx0_p if use_proxy_dims else rx0
    map_y_off = ry0_p if use_proxy_dims else ry0
    map_sx = scale_x if use_proxy_dims else 1.0
    map_sy = scale_y if use_proxy_dims else 1.0

    def _identity_source(index, identity, reference):
        transforms[index] = AlignmentTransform(
            index, _IDENTITY_F8, _IDENTITY_F8, identity, reference, 0, '',
        )

    def _choose_anchor(index, identity, gray, curr_pyr):
        """Open the chain at the reference frame's coordinate origin."""
        nonlocal anchor_source, previous, previous_index, prev_pyr
        anchor_source = index
        previous, previous_index, prev_pyr = gray, index, curr_pyr
        _identity_source(index, identity, index)

    def _solve(index, identity, gray, curr_pyr):
        nonlocal previous, anchor, prev_pyr, anchor_pyr, prev_uniform
        pair = np.array(_IDENTITY_F8, np.float32)
        rounds, failure = 0, ''
        if index != anchor_source and active_search and not prev_uniform:
            if not _alignment_pixels_equal(previous, gray, should_cancel):
                if prev_pyr is None:
                    prev_pyr = build_pyramid(previous, 64, should_cancel, spillable=low_ram_spill)
                if has_right_chain and index == ref - 1 and previous_index == ref:
                    anchor_pyr = prev_pyr
                if curr_pyr is None:
                    curr_pyr = build_pyramid(gray, 64, should_cancel, spillable=low_ram_spill)
                init_roi = _map_f8_est(transforms[previous_index].f8, map_x_off, map_y_off, map_sx, map_sy)
                try:
                    pair_roi, rounds = align_pair_wide(
                        previous, gray, h_pct=h_pct, v_pct=v_pct,
                        rot_deg=rotation, mag_pct=magnification,
                        should_cancel=should_cancel, initial_f8=init_roi,
                        _a_pyr=prev_pyr, _b_pyr=curr_pyr, _proxy_scale=proxy_scale,
                    )
                    pair = _map_f8_est(pair_roi, map_x_off, map_y_off, map_sx, map_sy, to_full=True)
                except AlignmentEstimationError as error:
                    if failure_policy == 'fail':
                        failure = RejectedAlignmentFrame('OpenFocus', index, str(error))
                        failure.completed_transforms = tuple(t for t in transforms if t is not None)
                        raise failure from error
                    failure = str(error)
                    pair = np.array(_IDENTITY_F8, np.float32)
        total = pair.copy()
        if not failure and previous_index != anchor_source and transforms[previous_index].failure:
            failure = 'reference alignment fell back'
        transforms[index] = AlignmentTransform(
            index, tuple(float(v) for v in total), tuple(float(v) for v in pair),
            identity, previous_index, rounds, failure,
        )
        if index == order[-1]:
            previous = anchor = prev_pyr = anchor_pyr = None
            return
        warp_f8 = _map_f8_est(total, map_x_off, map_y_off, map_sx, map_sy)
        previous = _warp_alignment(gray, warp_f8, should_cancel, spillable=low_ram_spill)
        prev_pyr = curr_pyr if previous is gray else None
        prev_uniform = False

    with search_threads, closing(iter_prepared()) as prepared_stream:
        for done, index in enumerate(order):
            _check_cancel(should_cancel)
            identity, gray, uniform, curr_pyr = next(prepared_stream)
            if has_right_chain and index == ref + 1 and not ref_uniform:
                previous, previous_index, prev_pyr = anchor, ref, anchor_pyr
                anchor = anchor_pyr = None
            if uniform and index != ref:
                # A bounded gray plane supplies no relative motion: it keeps an
                # identity slot and the chain passes through it unchanged.
                _identity_source(index, identity, previous_index)
                del gray, curr_pyr
                if progress_callback is not None:
                    progress_callback(done + 1, len(sources))
                continue
            if previous is None:
                _choose_anchor(index, identity, gray, curr_pyr)
                ref_uniform = prev_uniform = uniform
                if not uniform:
                    anchor, anchor_pyr = previous, prev_pyr
                del gray, curr_pyr
                if progress_callback is not None:
                    progress_callback(done + 1, len(sources))
                continue
            _solve(index, identity, gray, curr_pyr)
            previous_index = index
            del gray, curr_pyr
            if progress_callback is not None:
                progress_callback(done + 1, len(sources))
    _check_cancel(should_cancel)
    return AlignmentPlan(
        tuple(transforms), ref, order, ratio, needed, failure_policy, rotation, magnification,
        max_shift_x_ratio=None if max_shift_x_ratio is None else rx,
        max_shift_y_ratio=None if max_shift_y_ratio is None else ry,
        auto_crop=bool(auto_crop), interpolation=interpolation, alignment_roi=roi,
    )
