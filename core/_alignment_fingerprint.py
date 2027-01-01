"""Source fingerprint identity for the OpenFocus alignment chain.

Extracted from core.openfocus_alignment; that module re-exports every symbol
defined here because its tests and monkeypatch targets bind on the importer.
References back into the importer stay lazy so either module can load first.
"""
import math
import os
from dataclasses import dataclass
from threading import Semaphore

import numpy as np

from core import resource_policy
from core.registration_errors import RejectedAlignmentFrame

_DIRECT_TIFF_MMAP_SEM = Semaphore(min(12, max(4, (os.cpu_count() or 4) // 2)))


def _build_file_source_fingerprint(frame, should_cancel, *, include_context=True, pre_digest=None):
    """Build a file-backed SourceFingerprint without requiring decoded pixels."""
    from core import frame_resolution_cache
    from core.openfocus_alignment import _file_digest, _source_context, _source_file_identity
    path, page, file_stamp = _source_file_identity(frame)
    context = _source_context(frame) if include_context else ''
    digest = frame_resolution_cache.file_digest(
        frame, (lambda: pre_digest) if pre_digest is not None else (lambda: _file_digest(path, should_cancel)))
    identity = SourceFingerprint(tuple(frame.shape), np.dtype(frame.dtype).str,
                                 digest, path, page, file_stamp, context, digest_kind='file')
    identity.validate_file()
    return identity


def _build_descriptor_source_fingerprint(frame, *, include_context=True):
    """Build a lightweight stat/descriptor SourceFingerprint without hashing file bytes."""
    from core.openfocus_alignment import _source_context, _source_file_identity
    path, page, file_stamp = _source_file_identity(frame)
    context = _source_context(frame) if include_context else ''
    identity = SourceFingerprint(tuple(frame.shape), np.dtype(frame.dtype).str,
                                 '0' * 64, path, page, file_stamp, context, digest_kind='descriptor')
    identity.validate_file()
    return identity


def _plan_alignment_workers(sources, est_h, est_w, decode_peak, needed, host_budget, snapshot, *,
                            use_raw_proxy, use_jpeg_proxy, use_proxy_dims, compute_digest):
    """Compute bounded ``(prefetch_workers, search_threads_ctx)`` for alignment estimation."""
    from contextlib import nullcontext
    import sys
    from core.openfocus_alignment import (
        _HASH_CHUNK_BYTES, _MAX_ALIGNMENT_WORKERS, _alignment_pyramid_bytes, _alignment_workers,
    )
    from core.source_frames import source_cache_growth_bytes

    if len(sources) < 2 or host_budget <= needed:
        return 0, nullcontext()
    reg = sys.modules.get('core.registration')
    var = getattr(reg, '_deferred_warp_threads', None) if reg is not None else None
    explicit_threads = var.get() if var is not None else None
    align_workers = min(_alignment_workers(est_h * est_w, min_items=1),
                        resource_policy.cpu_capacity(snapshot, resource_policy.PREFERENCE_DEFAULT))
    if align_workers <= 1:
        return 0, nullcontext()
    scratch_bytes = (max(2 * _HASH_CHUNK_BYTES, est_w * 512)
                     if not use_raw_proxy and any(np.dtype(f.dtype).kind == 'f' for f in sources)
                     else max(_HASH_CHUNK_BYTES, est_w * 16))
    per_prefetch = max(decode_peak + est_h * est_w * 2 + scratch_bytes,
                       _alignment_pyramid_bytes(est_h, est_w) + est_w * 64)
    cache_growth = 0 if use_proxy_dims else source_cache_growth_bytes(sources)
    fast_prepare = use_jpeg_proxy or use_proxy_dims or (not compute_digest and all(
        getattr(f, '_direct_tiff_hint', None) is not None or getattr(f, '_rgb_tiff_offset', None) is not None
        for f in sources))
    many_cores = int(getattr(snapshot, 'logical_cpus', 0) or 0) >= 20
    prefetch_cap = 8 if use_jpeg_proxy else ((6 if use_raw_proxy and many_cores else 4) if fast_prepare else 16)
    prefetch_workers = max(0, min(prefetch_cap, len(sources) - 1,
                                  max(1, align_workers // 2 if align_workers <= 4 else (align_workers * 3) // 4),
                                  (host_budget - needed - cache_growth) // per_prefetch))
    if not prefetch_workers:
        return 0, nullcontext()
    from core.registration import deferred_warp_threads
    if explicit_threads is not None:
        search_n = max(2, align_workers - min(prefetch_workers, align_workers // 2))
    else:
        logical = max(align_workers, int(getattr(snapshot, 'logical_cpus', align_workers) or align_workers))
        cpu_limit = float(getattr(snapshot, 'cpu_limit', 0) or 0)
        if cpu_limit > 0:
            logical = min(logical, max(1, math.floor(cpu_limit)))
        search_n = min(_MAX_ALIGNMENT_WORKERS, max(align_workers, logical - prefetch_workers))
    return prefetch_workers, deferred_warp_threads(search_n)


def _try_prepare_direct_tiff_gray(frame, roi, compute_digest, cancelled):
    """Prepare ``(identity, gray, uniform)`` via direct RGB TIFF mmap, or return ``None``."""
    from core.openfocus_alignment import (
        _ORIGINAL_FILE_DIGEST, _band_is_uniform, _can_use_file_digest, _check_cancel, _file_digest,
    )
    from core.source_frames import direct_rgb_tiff_gray16
    if not (getattr(frame, '_direct_tiff_hint', None) is not None
            or getattr(frame, '_rgb_tiff_offset', None) is not None):
        return None
    if compute_digest and not (_can_use_file_digest(frame) and _file_digest is _ORIGINAL_FILE_DIGEST):
        return None
    digest_box = [] if compute_digest else None
    gray = direct_rgb_tiff_gray16(frame, roi=roi, depth_color=False, should_cancel=cancelled, digest_out=digest_box)
    if gray is None:
        return None
    rows = max(1, min(128, gray.shape[0]))
    uniform = True
    for start in range(0, len(gray), rows):
        _check_cancel(cancelled)
        if not _band_is_uniform(gray[start:start + rows]):
            uniform = False
            break
    uniform = min(gray.shape) >= 2 and uniform
    identity = (_build_descriptor_source_fingerprint(frame, include_context=True) if not compute_digest
                else _build_file_source_fingerprint(
                    frame, cancelled, include_context=True,
                    pre_digest=(digest_box[0] if digest_box else None)))
    return identity, gray, uniform


def _unrepaired(frame):
    """The photo under an automatic defect repair, which changes a few pixels but moves nothing."""
    from core.source_frames import ProcessedFrame
    from utils.fixed_marks import is_sensor_repair
    return frame.source if type(frame) is ProcessedFrame and is_sensor_repair(frame.processor) else frame


def _decode_jpeg_dct(path, scale, orientation, should_cancel, *, digest_out=None):
    """DCT-scaled grayscale JPEG decode plus the full-path orientation fix; the
    alignment plan consumes one gray channel, so libjpeg skips chroma decoding."""
    import cv2
    import hashlib
    from core.image_loader import _apply_orientation_value
    from core.openfocus_alignment import _check_cancel
    _check_cancel(should_cancel)
    flag = {2: cv2.IMREAD_REDUCED_GRAYSCALE_2, 4: cv2.IMREAD_REDUCED_GRAYSCALE_4, 8: cv2.IMREAD_REDUCED_GRAYSCALE_8}.get(round(1.0 / scale))
    if flag is None: return None
    with open(path, 'rb') as stream:
        raw = stream.read(os.fstat(stream.fileno()).st_size)
    if digest_out is not None: digest_out.append(hashlib.sha256(raw).hexdigest())
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), flag | cv2.IMREAD_IGNORE_ORIENTATION)
    del raw
    _check_cancel(should_cancel)
    return None if img is None else _apply_orientation_value(img, orientation)


def _direct_tiff_alignment_den(sources, w: int, h: int) -> int:
    """Largest strided decimation factor for direct-RGB TIFF alignment."""
    from core.source_frames import SourceFrame

    if len(sources) < 2:
        return 1
    for f in sources:
        if not (type(f) is SourceFrame and not f.transforms and f.scale == 1.0
                and f.orientation == 1 and f.linear_metadata is None
                and f.ndim == 3 and f.shape[2] == 3
                and np.dtype(f.dtype) in (np.uint8, np.uint16)
                and (f._direct_tiff_hint is not None or f._rgb_tiff_offset is not None)):
            return 1
    for den, min_long in ((8, 1920), (4, 1920), (2, 1280)):
        ph, pw = h // den, w // den
        if max(ph, pw) >= min_long and min(ph, pw) >= 512:
            return den
    return 1


def _prepare_direct_tiff_proxy_source(frame, den: int, roi_proxy, compute_digest, low_ram_spill, cancelled):
    """Prepare ``(identity, gray, uniform)`` for a 1/``den`` anti-aliased direct-RGB TIFF proxy."""
    from contextlib import nullcontext
    import cv2
    from core.openfocus_alignment import _alignment_gray16, _check_cancel, _gray16_uniform
    from core.source_frames import resolve_frame, without_source_cache_growth

    if (direct := _try_prepare_direct_tiff_gray_strided(
            frame, den, roi_proxy, compute_digest, cancelled)) is not None:
        return direct
    with without_source_cache_growth() if low_ram_spill else nullcontext():
        image = resolve_frame(frame, should_cancel=cancelled)
    _check_cancel(cancelled)
    full_gray = _alignment_gray16(image, cancelled, spillable=False)
    del image
    oh, ow = full_gray.shape[0] // den, full_gray.shape[1] // den
    from utils.memory import scoped_opencv_threads
    with scoped_opencv_threads(1):
        sub = cv2.resize(full_gray[:oh * den, :ow * den], (ow, oh), interpolation=cv2.INTER_AREA)
    del full_gray
    if roi_proxy is not None:
        rx0_p, ry0_p, rw_p, rh_p = roi_proxy
        region_img = sub[ry0_p:ry0_p + rh_p, rx0_p:rx0_p + rw_p]
    else:
        region_img = sub
    gray, uniform = _gray16_uniform(region_img, cancelled, spillable=low_ram_spill)
    uniform = min(gray.shape) >= 2 and uniform
    del sub, region_img
    fp = (_build_descriptor_source_fingerprint(frame, include_context=True) if not compute_digest
          else _build_file_source_fingerprint(frame, cancelled, include_context=True))
    return fp, gray, uniform


def _direct_rgb_tiff_gray16_downsampled(frame, den: int, *, should_cancel=None):
    """Anti-aliased 1/``den`` banded mmap RGB->gray16 proxy for direct uncompressed RGB TIFFs."""
    import mmap
    import cv2
    from core import _alignment_kernels as _native_kernels
    from core._fast_header_scan import _direct_tiff_mmap_spec
    from core.source_frames import _check_resolution_cancel, _file_generation
    from utils.memory import scoped_opencv_threads

    _check_resolution_cancel(should_cancel)
    den = int(den)
    if den < 2:
        return None
    spec = _direct_tiff_mmap_spec(frame)
    if spec is None:
        return None
    dtype, offset, expected_gen, is_mapped = spec
    with open(frame.path, 'rb') as stream:
        if _file_generation(stream) != expected_gen:
            if is_mapped:
                raise OSError(f'Source changed since it was opened; reopen the stack: {frame.path}')
            return None
        with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            rgb_full = np.ndarray(frame.shape, dtype=dtype, buffer=mm, offset=offset)
            try:
                src_h, src_w = int(rgb_full.shape[0]), int(rgb_full.shape[1])
                out_h, out_w = src_h // den, src_w // den
                if out_h < 2 or out_w < 2:
                    return None
                use_h, use_w = out_h * den, out_w * den
                band_rows = max(den, (128 // den) * den)
                strip = np.empty((min(band_rows, use_h), use_w), dtype=np.uint16)
                gray = np.empty((out_h, out_w), dtype=np.uint16)
                native_ok = _native_kernels.available()
                kernel_rows = (
                    (_native_kernels.gray16_u8_rows if dtype == np.uint8 else _native_kernels.gray16_u16_rows)
                    if native_ok else None
                )
                with scoped_opencv_threads(1):
                    for y0 in range(0, use_h, band_rows):
                        _check_resolution_cancel(should_cancel)
                        y1 = min(use_h, y0 + band_rows)
                        rows = y1 - y0
                        src_band = rgb_full[y0:y1, :use_w]
                        s_view = strip[:rows]
                        if native_ok:
                            if not src_band.flags.c_contiguous:
                                src_band = np.ascontiguousarray(src_band)
                            kernel_rows(src_band, s_view, 0, rows)
                        else:
                            np.floor_divide(src_band.sum(axis=2, dtype=np.uint32), 3, out=s_view, casting='unsafe')
                            if dtype == np.uint8:
                                s_view <<= 8
                        cv2.resize(s_view, (out_w, rows // den), dst=gray[y0 // den:y1 // den], interpolation=cv2.INTER_AREA)
                del strip
            finally:
                del rgb_full
        if _file_generation(stream) != expected_gen:
            raise OSError(f'Source changed since it was opened; reopen the stack: {frame.path}')
    _check_resolution_cancel(should_cancel)
    return gray


def _try_prepare_direct_tiff_gray_strided(frame, den: int, roi_proxy, compute_digest, cancelled):
    """Prepare ``(identity, gray, uniform)`` via anti-aliased 1/``den`` direct RGB TIFF mmap."""
    from core.openfocus_alignment import _band_is_uniform, _check_cancel

    gray = _direct_rgb_tiff_gray16_downsampled(frame, den, should_cancel=cancelled)
    if gray is None:
        return None
    if roi_proxy is not None:
        rx0_p, ry0_p, rw_p, rh_p = roi_proxy
        gray = np.ascontiguousarray(gray[ry0_p:ry0_p + rh_p, rx0_p:rx0_p + rw_p])
    rows = max(1, min(128, gray.shape[0]))
    uniform = True
    for start in range(0, len(gray), rows):
        _check_cancel(cancelled)
        if not _band_is_uniform(gray[start:start + rows]):
            uniform = False
            break
    uniform = min(gray.shape) >= 2 and uniform
    identity = (_build_descriptor_source_fingerprint(frame, include_context=True) if not compute_digest
                else _build_file_source_fingerprint(frame, cancelled, include_context=True))
    return identity, gray, uniform


def _alignment_memory(height, width, decode_peak, plane_limit=None):
    planes = height * width * 16
    if plane_limit is not None:
        planes = min(planes, plane_limit)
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


def _alignment_stack_geometry(sources):
    """Shared (h, w) of one stack; a mismatched frame rejects with its identity."""
    from core.openfocus_alignment import _alignment_geometry, _source_file_name
    if not sources:
        raise ValueError('Alignment requires at least one source')
    h, w = _alignment_geometry(sources[0])[0][:2]
    for index, source in enumerate(sources):
        shape_h, shape_w = _alignment_geometry(source)[0][:2]
        if index and (shape_h, shape_w) != (h, w):
            failure = RejectedAlignmentFrame(
                'OpenFocus', index,
                f'frame dimensions {shape_w}x{shape_h} do not match expected {w}x{h}'
                ' (equal shapes required)')
            failure.source_name = _source_file_name(source)
            raise failure
    return h, w


def estimate_alignment_bytes(sources):
    """Anchor/previous gray, two pyramids, current decode and bounded scoring."""
    from core.openfocus_alignment import _decode_bytes
    h, w = _alignment_stack_geometry(sources)
    return _alignment_memory(h, w, max(_decode_bytes(frame) for frame in sources))


def _build_source_fingerprint(frame, image, should_cancel, *, include_context=True):
    """Build a pixel identity or use encoded bytes for an unmodified file source."""
    from core.openfocus_alignment import (_can_use_file_digest, _pixel_digest,
                                          _source_context, _source_file_identity)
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
        from core.openfocus_alignment import _source_context, _source_file_identity
        return (tuple(source.shape) == self.shape
                and np.dtype(source.dtype).str == self.dtype
                and _source_file_identity(source) == (self.path, self.page, self.file_stamp)
                and (not self.context or _source_context(source) == self.context))

    def _validate_file_digest(self, should_cancel, source=None):
        from core import frame_resolution_cache
        from core.openfocus_alignment import _file_digest
        compute = lambda: _file_digest(self.path, should_cancel)
        digest = compute() if source is None else frame_resolution_cache.file_digest(source, compute)
        if digest != self.sha256:
            raise ValueError('Alignment source pixels changed')
        self.validate_file()

    def _validate_file_descriptor(self, source, should_cancel):
        from core.openfocus_alignment import _can_use_file_digest
        # The context records the load scale, so it and the file bytes identify a downsampled frame.
        # It also records an automatic defect repair, whose pixels follow from it and the same bytes.
        file_source = _unrepaired(source) if self.context else source
        if (not _can_use_file_digest(file_source, allow_mapped_tiff=True, allow_scaled=bool(self.context))
                or not self._matches_descriptor(source)):
            raise ValueError('Alignment source identity changed')
        file_source.validate_source()
        self._validate_file_digest(should_cancel, file_source)

    def validate_direct_source(self, source_frame, should_cancel=None):
        """Validate a direct-mapped RGB TIFF source via render-scope digest if cached."""
        from core import frame_resolution_cache
        from core.openfocus_alignment import _check_cancel
        from core.source_frames import is_direct_rgb_tiff
        _check_cancel(should_cancel)
        if not is_direct_rgb_tiff(source_frame):
            return False
        if not self._matches_descriptor(source_frame):
            raise ValueError('Alignment source identity changed')
        if self.digest_kind == 'descriptor':
            source_frame.validate_source()
            self.validate_file()
            return True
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
        from core.openfocus_alignment import _alignment_pixels_equal, _check_cancel, _pixel_digest
        _check_cancel(should_cancel)
        self.validate_file()
        if tuple(image.shape) != self.shape or np.dtype(image.dtype).str != self.dtype:
            raise ValueError('Alignment source shape or dtype changed')
        if self.digest_kind == 'descriptor':
            if source is not None:
                if not self._matches_descriptor(source):
                    raise ValueError('Alignment source identity changed')
                from core.source_frames import validate_frame_source
                validate_frame_source(source)
            self.validate_file()
            return
        if self.digest_kind == 'file' and self.path:
            if source is not None:
                self._validate_file_descriptor(source, should_cancel)
                return
            from core.image_loader import decode_image, decode_tiff_page
            self._validate_file_digest(should_cancel)
            resource_policy.require_memory(math.prod(self.shape[:2]) * 32 + self.file_stamp[0] * 2)
            gray = len(self.shape) == 2
            has_linear, scale = False, 1.0
            if self.context:
                import json
                try:
                    context = json.loads(self.context)
                    has_linear, scale = bool(context.get('linear_metadata')), float(context.get('scale') or 1.0)
                except (ValueError, TypeError, AttributeError):
                    has_linear, scale = False, 1.0
            if scale != 1.0:
                from core.source_frames import resolve_frame, scan_source
                disk_pixels = resolve_frame(scan_source(self.path, scale=scale)[self.page], should_cancel=should_cancel)
            elif has_linear:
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


def _close_device_item(item):
    """Deterministically close a DevicePyramid or prepared tuple holding one."""
    if item is None:
        return
    obj = item[0] if isinstance(item, tuple) and item else item
    close = getattr(obj, 'close', None)
    if callable(close):
        close()


def _ecc_prepare_direct_tiff(source, roi, downscale_width, gpu_stage1_fn, resize_geometry_fn,
                             reg_gray_fn, should_cancel, *, need_identity, compute_digest):
    """Zero-copy mmap ECC preparation for uncompressed direct RGB TIFFs."""
    import cv2
    from core._fast_header_scan import open_direct_rgb_tiff_mmap
    from core.openfocus_alignment import _can_use_file_digest
    from core.registration import _check_cancel, _perspective_source, _perspective_source_file
    from core.source_frames import SourceFrame

    if (type(source) is not SourceFrame or source.transforms or source.scale != 1.0
            or source.orientation != 1 or source.linear_metadata is not None
            or (source._rgb_tiff_offset is None and source._direct_tiff_hint is None)):
        return None
    _check_cancel(should_cancel)
    identity = None
    if need_identity:
        if not compute_digest:
            identity = _build_descriptor_source_fingerprint(source)
        elif _can_use_file_digest(source):
            identity = _perspective_source_file(source, should_cancel)
    from utils.memory import scoped_opencv_threads
    resized = None
    target_h = target_w = 0
    scale = 1.0
    with _DIRECT_TIFF_MMAP_SEM:
        try:
            source.validate_source()
            mapped = open_direct_rgb_tiff_mmap(source)
        except OSError:
            return None
        if mapped is None:
            return None
        rgb, closer = mapped
        view = None
        try:
            if need_identity and identity is None:
                identity = _perspective_source(source, rgb[..., ::-1], should_cancel)
            view = rgb[roi[1]:roi[1] + roi[3], roi[0]:roi[0] + roi[2]] if roi is not None else rgb
            target_h, target_w, scale = resize_geometry_fn(view.shape, downscale_width)
            if scale < 1.0 and view.nbytes >= 16 * 1024 * 1024:
                _check_cancel(should_cancel)
                with scoped_opencv_threads(1):
                    resized = cv2.resize(view, (target_w, target_h), interpolation=cv2.INTER_AREA)
            elif scale < 1.0:
                device = gpu_stage1_fn(view, target_h, target_w, is_rgb=True)
                if device is not None:
                    return ('device', device, scale, identity)
                with scoped_opencv_threads(1):
                    resized = cv2.resize(view, (target_w, target_h), interpolation=cv2.INTER_AREA)
                return ('gray', reg_gray_fn(resized, is_rgb=True), scale, identity)
            else:
                device = gpu_stage1_fn(view, view.shape[0], view.shape[1], is_rgb=True)
                if device is not None:
                    return ('device', device, scale, identity)
                return ('gray', reg_gray_fn(view, is_rgb=True), scale, identity)
        finally:
            view = None
            rgb = None
            closer()
    _check_cancel(should_cancel)
    device = gpu_stage1_fn(resized, target_h, target_w, is_rgb=True)
    if device is not None:
        return ('device', device, scale, identity)
    return ('gray', reg_gray_fn(resized, is_rgb=True), scale, identity)


@dataclass(frozen=True)
class _JpegEccPreparation:
    size: tuple[int, int]
    scale: float
    flags: int
    encoded_bytes: int
    workspace_bytes: int


def _plan_jpeg_ecc(source, downscale_width, *, metadata_only=False):
    """Plan direct grayscale decoding for a full-size JPEG source."""
    import cv2
    from core.registration import _ecc_resize_geometry
    from core.source_frames import SourceFrame, _jpeg_full_buffer_bytes

    if (type(source) is not SourceFrame or source.transforms or source.linear_metadata is not None
            or source.scale != 1.0 or not source.path or source.dtype != np.uint8
            or os.path.splitext(source.path)[1].lower() not in ('.jpg', '.jpeg', '.jpe', '.jfif')):
        return None
    height, width, scale = _ecc_resize_geometry(source.shape, downscale_width)
    if scale >= 1.0 or min(height, width) < 1:
        return None
    rotated = source.orientation in (5, 6, 7, 8)
    geometry = source.shape[:2][::-1] if rotated else source.shape[:2]
    if metadata_only or source._jpeg_components in (1, 3):
        bands = source._jpeg_components
        if bands not in (1, 3):
            return None
        raw_height, raw_width = geometry
    else:
        from PIL import Image
        try:
            with Image.open(source.path) as header:
                if header.format != 'JPEG' or header.mode not in ('L', 'RGB'):
                    return None
                raw_width, raw_height = header.size
                bands = len(header.getbands())
        except (OSError, Image.DecompressionBombError):
            return None
        if (raw_height, raw_width) != geometry:
            return None
    req_w, req_h = (height, width) if rotated else (width, height)
    selected_flag = cv2.IMREAD_GRAYSCALE
    dec_w, dec_h = raw_width, raw_height
    for divisor, candidate_flag in ((8, cv2.IMREAD_REDUCED_GRAYSCALE_8), (4, cv2.IMREAD_REDUCED_GRAYSCALE_4),
                                    (2, cv2.IMREAD_REDUCED_GRAYSCALE_2), (1, cv2.IMREAD_GRAYSCALE)):
        dec_w, dec_h = (raw_width + divisor - 1) // divisor, (raw_height + divisor - 1) // divisor
        selected_flag = candidate_flag
        if dec_w >= req_w and dec_h >= req_h:
            break
    coefficients = 0 if source._jpeg_single_scan else _jpeg_full_buffer_bytes(raw_width, raw_height, bands)
    encoded = source.fingerprint[0]
    workspace = encoded + coefficients + 2 * dec_w * dec_h + 2 * width * height + 128 * raw_width + 128 * 1024
    return _JpegEccPreparation((width, height), scale, selected_flag, encoded, workspace)


def _decode_jpeg_ecc(source, plan, should_cancel, *, want_identity=True, compute_digest=True, photo=None):
    """Reduced gray pixels of ``source`` and the identity of ``photo``, which may be its repaired version."""
    import cv2
    import hashlib
    from core.registration import _check_cancel, _perspective_source_file
    from core.source_frames import _admit_source_decode, _orient

    photo = source if photo is None else photo
    source.validate_source()
    with _admit_source_decode(plan.workspace_bytes, should_cancel):
        with open(source.path, 'rb') as stream:
            encoded = stream.read(plan.encoded_bytes + 1)
        if len(encoded) != plan.encoded_bytes:
            raise OSError(f'Source changed since it was opened; reopen the stack: {source.path}')
        _check_cancel(should_cancel)
        identity = (
            (_perspective_source_file(photo, should_cancel, sha256=hashlib.sha256(encoded).hexdigest())
             if compute_digest else _build_descriptor_source_fingerprint(photo))
            if want_identity else None
        )
        _check_cancel(should_cancel)
        gray = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8),
                            plan.flags | cv2.IMREAD_IGNORE_ORIENTATION | cv2.IMREAD_ANYDEPTH)
        del encoded
        if gray is None:
            raise ValueError(f'Could not decode source: {source.path}')
        if source.orientation != 1:
            gray = _orient(gray, source.orientation)
        if gray.shape[::-1] != plan.size:
            gray = cv2.resize(gray, plan.size, interpolation=cv2.INTER_AREA)
        _check_cancel(should_cancel)
    return gray, identity
